#include "engine/runtime3d.h"
#include "chrome/gpu.h"
#include "gizmo/gizmo.h"
#include "gpu/exec.h"
#include "lighting/lighting.h"
#include "physics/physics.h"
#include "post/post.h"
#include "ring/ring.h"
#include "scene/scene.h"
#include "texture/texture.h"
#include "vulkan/bda.h"
#include "vulkan/memory.h"
#include <stdio.h>
#include <stdlib.h>

static constexpr VkDeviceSize k_rt_gran_discrete = 16ull * 1024ull * 1024ull;
static constexpr VkDeviceSize k_rt_gran_uma      =  1ull * 1024ull * 1024ull;

static void rt_fail(const char *what, VkResult res) {
    fprintf(stderr, "[Engine3D Error] %s: %s (%d)\n", what, vulkan_vkresult_to_str(res), (int)res);
}

static bool depth_format_ok(const VulkanContext *vk, VkFormat format) {
    VkFormatProperties props = {0};
    vkGetPhysicalDeviceFormatProperties(vk->physical_device, format, &props);
    return (props.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0u;
}

static VkSampleCountFlags image_sample_counts(const VulkanContext *vk, VkFormat format,
                                              VkImageUsageFlags usage) {
    VkImageFormatProperties props = {0};
    if (vkGetPhysicalDeviceImageFormatProperties(vk->physical_device, format, VK_IMAGE_TYPE_2D,
                                                 VK_IMAGE_TILING_OPTIMAL, usage, 0u, &props) != VK_SUCCESS) {
        return 0u;
    }
    return props.sampleCounts;
}

static void pool_free_all(VulkanContext *vk, EngineRtMemSlot *pool) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE) {
        return;
    }
    for (uint32_t i = 0u; i < ENGINE_RT_MAX_SLOTS; ++i) {
        if (pool[i].memory != VK_NULL_HANDLE && !pool[i].live) {
            vkFreeMemory(vk->device, pool[i].memory, nullptr);
        }
        pool[i] = (EngineRtMemSlot){0};
    }
}

static int pool_acquire(VulkanContext *vk, EngineRtMemSlot *pool,
                        const VkMemoryRequirements *reqs, bool allow_lazy,
                        VkDeviceMemory *out) {
    int best_i = -1;
    for (uint32_t i = 0u; i < ENGINE_RT_MAX_SLOTS; ++i) {
        if (pool[i].live || pool[i].memory == VK_NULL_HANDLE) {
            continue;
        }
        if (pool[i].capacity < reqs->size) {
            continue;
        }
        if ((reqs->memoryTypeBits & (1u << pool[i].type_index)) == 0u) {
            continue;
        }
        if (best_i < 0 || pool[i].capacity < pool[best_i].capacity) {
            best_i = (int)i;
        }
    }
    if (best_i >= 0) {
        pool[best_i].live = true;
        *out = pool[best_i].memory;
        return 0;
    }

    int free_i = -1;
    for (uint32_t i = 0u; i < ENGINE_RT_MAX_SLOTS; ++i) {
        if (pool[i].memory == VK_NULL_HANDLE) {
            free_i = (int)i;
            break;
        }
    }
    if (free_i < 0) {
        int evict_i = -1;
        for (uint32_t i = 0u; i < ENGINE_RT_MAX_SLOTS; ++i) {
            if (!pool[i].live && pool[i].memory != VK_NULL_HANDLE) {
                if (evict_i < 0 || pool[i].capacity < pool[evict_i].capacity) {
                    evict_i = (int)i;
                }
            }
        }
        if (evict_i >= 0) {
            vkFreeMemory(vk->device, pool[evict_i].memory, nullptr);
            pool[evict_i] = (EngineRtMemSlot){0};
            free_i = evict_i;
        }
    }
    if (free_i < 0) {
        fprintf(stderr, "[Engine3D Error] Render-target memory pool exhausted\n");
        return -1;
    }

    uint32_t type_index = 0u;
    VulkanResult mem = VULKAN_ERROR_UNKNOWN;
    if (allow_lazy) {
        mem = vulkan_find_memory_type(
            vk, reqs->memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT,
            &type_index);
    }
    if (mem != VULKAN_SUCCESS) {
        mem = vulkan_find_memory_type(
            vk, reqs->memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &type_index);
    }
    if (mem != VULKAN_SUCCESS) {
        mem = vulkan_find_memory_type(vk, reqs->memoryTypeBits, 0u, &type_index);
    }
    if (mem != VULKAN_SUCCESS) {
        return -1;
    }

    VkDeviceSize gran = (vk->device_info.execution_profile == VULKAN_PROFILE_UMA_IGPU)
        ? k_rt_gran_uma
        : k_rt_gran_discrete;
    VkDeviceSize cap = (reqs->size + gran - 1ull) & ~(gran - 1ull);
    if (cap < reqs->size) {
        cap = reqs->size;
    }

    VkMemoryPriorityAllocateInfoEXT prio_info = {0};
    VkMemoryAllocateInfo alloc = {
        .sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext           = vulkan_chain_memory_priority(vk, &prio_info, 1.0f, nullptr),
        .allocationSize  = cap,
        .memoryTypeIndex = type_index,
    };
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkResult res = vkAllocateMemory(vk->device, &alloc, nullptr, &memory);
    if (res != VK_SUCCESS) {
        rt_fail("vkAllocateMemory", res);
        return -1;
    }
    pool[free_i] = (EngineRtMemSlot){
        .memory     = memory,
        .capacity   = cap,
        .type_index = type_index,
        .live       = true,
    };
    *out = memory;
    return 0;
}

static void pool_release(EngineRtMemSlot *pool, VkDeviceMemory memory) {
    if (memory == VK_NULL_HANDLE) {
        return;
    }
    for (uint32_t i = 0u; i < ENGINE_RT_MAX_SLOTS; ++i) {
        if (pool[i].memory == memory) {
            pool[i].live = false;
            return;
        }
    }
}

static void destroy_rt_image(VulkanContext *vk, EngineRtMemSlot *pool, EngineRtImage *img) {
    if (img == nullptr) {
        return;
    }
    if (vk != nullptr && vk->device != VK_NULL_HANDLE) {
        if (img->view != VK_NULL_HANDLE) {
            vkDestroyImageView(vk->device, img->view, nullptr);
        }
        if (img->image != VK_NULL_HANDLE) {
            vkDestroyImage(vk->device, img->image, nullptr);
        }
        pool_release(pool, img->memory);
    }
    *img = (EngineRtImage){0};
}

static int create_rt_image(VulkanContext *vk, EngineRtMemSlot *pool, EngineRtImage *out,
                           uint32_t width, uint32_t height, VkFormat format,
                           VkSampleCountFlagBits samples, VkImageUsageFlags base_usage,
                           VkImageAspectFlags aspect, bool allow_transient) {
    destroy_rt_image(vk, pool, out);
    VkImageUsageFlags try_usage = allow_transient
        ? (base_usage | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT)
        : base_usage;
    VkImageCreateInfo ici = {
        .sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType     = VK_IMAGE_TYPE_2D,
        .format        = format,
        .extent        = { .width = width, .height = height, .depth = 1u },
        .mipLevels     = 1u,
        .arrayLayers   = 1u,
        .samples       = samples,
        .tiling        = VK_IMAGE_TILING_OPTIMAL,
        .usage         = try_usage,
        .sharingMode   = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkResult res = vkCreateImage(vk->device, &ici, nullptr, &out->image);
    if (res != VK_SUCCESS && allow_transient) {
        ici.usage = base_usage;
        res = vkCreateImage(vk->device, &ici, nullptr, &out->image);
    }
    if (res != VK_SUCCESS) {
        rt_fail("vkCreateImage", res);
        destroy_rt_image(vk, pool, out);
        return -1;
    }

    VkImageMemoryRequirementsInfo2 req_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
        .image = out->image,
    };
    VkMemoryRequirements2 reqs2 = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
    };
    vkGetImageMemoryRequirements2(vk->device, &req_info, &reqs2);

    if (pool_acquire(vk, pool, &reqs2.memoryRequirements, allow_transient, &out->memory) != 0) {
        if (!allow_transient || ici.usage == base_usage) {
            destroy_rt_image(vk, pool, out);
            return -1;
        }
        vkDestroyImage(vk->device, out->image, nullptr);
        out->image = VK_NULL_HANDLE;
        ici.usage = base_usage;
        res = vkCreateImage(vk->device, &ici, nullptr, &out->image);
        if (res != VK_SUCCESS) {
            rt_fail("vkCreateImage fallback", res);
            destroy_rt_image(vk, pool, out);
            return -1;
        }
        req_info.image = out->image;
        reqs2 = (VkMemoryRequirements2){ .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2 };
        vkGetImageMemoryRequirements2(vk->device, &req_info, &reqs2);
        if (pool_acquire(vk, pool, &reqs2.memoryRequirements, false, &out->memory) != 0) {
            destroy_rt_image(vk, pool, out);
            return -1;
        }
    }

    VkBindImageMemoryInfo bind = {
        .sType  = VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
        .image  = out->image,
        .memory = out->memory,
    };
    res = vkBindImageMemory2(vk->device, 1u, &bind);
    if (res != VK_SUCCESS) {
        rt_fail("vkBindImageMemory2", res);
        destroy_rt_image(vk, pool, out);
        return -1;
    }

    VkImageViewCreateInfo vci = {
        .sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image    = out->image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format   = format,
        .subresourceRange = {
            .aspectMask     = aspect,
            .baseMipLevel   = 0u,
            .levelCount     = 1u,
            .baseArrayLayer = 0u,
            .layerCount     = 1u,
        },
    };
    res = vkCreateImageView(vk->device, &vci, nullptr, &out->view);
    if (res != VK_SUCCESS) {
        rt_fail("vkCreateImageView", res);
        destroy_rt_image(vk, pool, out);
        return -1;
    }
    return 0;
}

static EngineRtTargetSlot *find_target_slot(Engine3DRuntime *rt, VkImage depth_image) {
    if (rt == nullptr || depth_image == VK_NULL_HANDLE) {
        return nullptr;
    }
    for (uint32_t i = 0u; i < ENGINE_RT_MAX_SLOTS; ++i) {
        if (rt->targets[i].used && rt->targets[i].depth.image == depth_image) {
            return &rt->targets[i];
        }
    }
    return nullptr;
}

int engine_3d_init(Engine3DRuntime *rt, VulkanContext *vk, uint32_t flags) {
    if (rt == nullptr || vk == nullptr || vk->device == VK_NULL_HANDLE ||
        vk->physical_device == VK_NULL_HANDLE) {
        return -1;
    }
    *rt = (Engine3DRuntime){
        .requested_flags = flags,
        .depth_format    = VK_FORMAT_UNDEFINED,
        .hdr_format      = VK_FORMAT_B10G11R11_UFLOAT_PACK32,
        .samples         = VK_SAMPLE_COUNT_1_BIT,
        .target_gen      = 1u,
    };

    if (depth_format_ok(vk, VK_FORMAT_D32_SFLOAT)) {
        rt->depth_format = VK_FORMAT_D32_SFLOAT;
    } else if (depth_format_ok(vk, VK_FORMAT_D24_UNORM_S8_UINT)) {
        rt->depth_format = VK_FORMAT_D24_UNORM_S8_UINT;
    } else if (depth_format_ok(vk, VK_FORMAT_D16_UNORM)) {
        rt->depth_format = VK_FORMAT_D16_UNORM;
    } else {
        fprintf(stderr, "[Engine3D Error] No supported depth attachment format\n");
        return -1;
    }

    if ((flags & ENGINE_3D_GRAPH) != 0u) {
        rg_init(vk);
        rt->active_flags |= ENGINE_3D_GRAPH;
    }
    if ((flags & ENGINE_3D_GPU_EXEC) != 0u) {
        if (gpu_exec_init(vk) != 0) {
            engine_3d_shutdown(rt, vk);
            return -1;
        }
        rt->active_flags |= ENGINE_3D_GPU_EXEC;
    }
    if ((flags & ENGINE_3D_POST) != 0u) {
        if (post_init(vk) != 0) {
            engine_3d_shutdown(rt, vk);
            return -1;
        }
        rt->active_flags |= ENGINE_3D_POST;
        VkFormat phdr = post_hdr_format();
        rt->hdr_format = (phdr != VK_FORMAT_UNDEFINED) ? phdr : VK_FORMAT_R16G16B16A16_SFLOAT;
    } else {
        rt->hdr_format = VK_FORMAT_R16G16B16A16_SFLOAT;
    }

    VkSampleCountFlags color_counts = image_sample_counts(
        vk, rt->hdr_format, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    VkSampleCountFlags depth_counts = image_sample_counts(
        vk, rt->depth_format, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
    rt->samples = engine_3d_resolve_msaa_samples(
        vk->device_info.recommended_msaa, getenv("ENGINE_MSAA"), color_counts & depth_counts);

    if ((flags & ENGINE_3D_GIZMO) != 0u) {
        if (gizmo_gpu_init(vk) != 0) {
            engine_3d_shutdown(rt, vk);
            return -1;
        }
        rt->active_flags |= ENGINE_3D_GIZMO;
    }
    if ((flags & ENGINE_3D_LIGHTING) != 0u) {
        if (lighting_init(vk) != 0) {
            engine_3d_shutdown(rt, vk);
            return -1;
        }
        rt->active_flags |= ENGINE_3D_LIGHTING;
    }
    if ((flags & ENGINE_3D_PHYSICS) != 0u) {
        if (physics_init(vk) != 0) {
            engine_3d_shutdown(rt, vk);
            return -1;
        }
        rt->active_flags |= ENGINE_3D_PHYSICS;
    }
    if ((flags & ENGINE_3D_TEXTURE) != 0u) {
        if (texture_init(vk) != 0) {
            engine_3d_shutdown(rt, vk);
            return -1;
        }
        rt->active_flags |= ENGINE_3D_TEXTURE;
    }
    if ((flags & ENGINE_3D_SCENE) != 0u) {
        if (scene_init(vk, rt->hdr_format, rt->depth_format, rt->samples) != 0) {
            engine_3d_shutdown(rt, vk);
            return -1;
        }
        rt->active_flags |= ENGINE_3D_SCENE;
    }
    if ((flags & ENGINE_3D_CHROME) != 0u) {
        if (chrome_gpu_bind_pass(vk, rt->depth_format, rt->samples) != 0) {
            engine_3d_shutdown(rt, vk);
            return -1;
        }
        rt->active_flags |= ENGINE_3D_CHROME;
    }
    if ((flags & ENGINE_3D_ECS_GPU) != 0u) {
        ecs_gpu_stream_init(&rt->ecs_stream, vk);
        rt->active_flags |= ENGINE_3D_ECS_GPU;
    }

    rt->initialized = true;
    return 0;
}

void engine_3d_shutdown(Engine3DRuntime *rt, VulkanContext *vk) {
    if (rt == nullptr) {
        return;
    }
    for (uint32_t i = 0u; i < ENGINE_RT_MAX_SLOTS; ++i) {
        if (rt->targets[i].used) {
            destroy_rt_image(vk, rt->depth_pool, &rt->targets[i].depth);
            destroy_rt_image(vk, rt->cover_pool, &rt->targets[i].coverage);
            destroy_rt_image(vk, rt->hdr_pool,   &rt->targets[i].hdr);
            rt->targets[i].used = false;
        }
    }
    pool_free_all(vk, rt->depth_pool);
    pool_free_all(vk, rt->cover_pool);
    pool_free_all(vk, rt->hdr_pool);

    if ((rt->active_flags & ENGINE_3D_ECS_GPU) != 0u) {
        ecs_gpu_stream_shutdown(&rt->ecs_stream);
    }
    if ((rt->active_flags & ENGINE_3D_SCENE) != 0u) {
        scene_shutdown(vk);
    }
    if ((rt->active_flags & ENGINE_3D_TEXTURE) != 0u) {
        texture_shutdown(vk);
    }
    if ((rt->active_flags & ENGINE_3D_PHYSICS) != 0u) {
        physics_shutdown(vk);
    }
    if ((rt->active_flags & ENGINE_3D_LIGHTING) != 0u) {
        lighting_shutdown(vk);
    }
    if ((rt->active_flags & ENGINE_3D_GIZMO) != 0u) {
        gizmo_gpu_shutdown(vk);
    }
    if ((rt->active_flags & ENGINE_3D_POST) != 0u) {
        post_shutdown(vk);
    }
    if ((rt->active_flags & ENGINE_3D_GPU_EXEC) != 0u) {
        gpu_exec_shutdown(vk);
    }
    if ((rt->active_flags & ENGINE_3D_GRAPH) != 0u) {
        rg_shutdown(vk);
    }
    *rt = (Engine3DRuntime){0};
}

int engine_3d_create_targets(Engine3DRuntime *rt, VulkanContext *vk,
                             EngineTargets *targets, uint32_t width, uint32_t height) {
    if (rt == nullptr || vk == nullptr || targets == nullptr || width == 0u || height == 0u ||
        rt->depth_format == VK_FORMAT_UNDEFINED) {
        return -1;
    }
    EngineRtTargetSlot *slot = find_target_slot(rt, targets->depth_image);
    if (slot == nullptr) {
        for (uint32_t i = 0u; i < ENGINE_RT_MAX_SLOTS; ++i) {
            if (!rt->targets[i].used) {
                slot = &rt->targets[i];
                break;
            }
        }
    }
    if (slot == nullptr) {
        fprintf(stderr, "[Engine3D Error] No free render-target slot\n");
        return -1;
    }

    if (create_rt_image(vk, rt->depth_pool, &slot->depth, width, height, rt->depth_format,
                        rt->samples, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                        VK_IMAGE_ASPECT_DEPTH_BIT, true) != 0) {
        destroy_rt_image(vk, rt->cover_pool, &slot->coverage);
        destroy_rt_image(vk, rt->hdr_pool, &slot->hdr);
        slot->used = false;
        *targets = (EngineTargets){0};
        return -1;
    }
    if (rt->samples != VK_SAMPLE_COUNT_1_BIT) {
        if (create_rt_image(vk, rt->cover_pool, &slot->coverage, width, height, rt->hdr_format,
                            rt->samples, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                            VK_IMAGE_ASPECT_COLOR_BIT, true) != 0) {
            destroy_rt_image(vk, rt->depth_pool, &slot->depth);
            destroy_rt_image(vk, rt->hdr_pool, &slot->hdr);
            slot->used = false;
            *targets = (EngineTargets){0};
            return -1;
        }
    } else {
        destroy_rt_image(vk, rt->cover_pool, &slot->coverage);
    }
    if (create_rt_image(vk, rt->hdr_pool, &slot->hdr, width, height, rt->hdr_format,
                        VK_SAMPLE_COUNT_1_BIT,
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                        VK_IMAGE_ASPECT_COLOR_BIT, false) != 0) {
        destroy_rt_image(vk, rt->depth_pool, &slot->depth);
        destroy_rt_image(vk, rt->cover_pool, &slot->coverage);
        slot->used = false;
        *targets = (EngineTargets){0};
        return -1;
    }

    slot->width      = width;
    slot->height     = height;
    slot->generation = rt->target_gen++;
    if (rt->target_gen == 0u) {
        rt->target_gen = 1u;
    }
    slot->used = true;

    targets->depth_image    = slot->depth.image;
    targets->depth_view     = slot->depth.view;
    targets->coverage_image = slot->coverage.image;
    targets->coverage_view  = slot->coverage.view;
    targets->hdr_image      = slot->hdr.image;
    targets->hdr_view       = slot->hdr.view;
    targets->depth_format   = rt->depth_format;
    targets->hdr_format     = rt->hdr_format;
    targets->samples        = rt->samples;
    targets->reverse_z      = true;
    return 0;
}

void engine_3d_destroy_targets(Engine3DRuntime *rt, VulkanContext *vk, EngineTargets *targets) {
    if (targets == nullptr) {
        return;
    }
    EngineRtTargetSlot *slot = find_target_slot(rt, targets->depth_image);
    if (slot != nullptr) {
        destroy_rt_image(vk, rt->depth_pool, &slot->depth);
        destroy_rt_image(vk, rt->cover_pool, &slot->coverage);
        destroy_rt_image(vk, rt->hdr_pool,   &slot->hdr);
        slot->used = false;
    }
    *targets = (EngineTargets){0};
}

bool engine_3d_find_target_size(const Engine3DRuntime *rt, VkImage depth_image,
                                uint32_t *out_w, uint32_t *out_h) {
    if (rt == nullptr || depth_image == VK_NULL_HANDLE) {
        return false;
    }
    for (uint32_t i = 0u; i < ENGINE_RT_MAX_SLOTS; ++i) {
        if (rt->targets[i].used && rt->targets[i].depth.image == depth_image) {
            if (out_w != nullptr) {
                *out_w = rt->targets[i].width;
            }
            if (out_h != nullptr) {
                *out_h = rt->targets[i].height;
            }
            return true;
        }
    }
    return false;
}

void engine_3d_target_pool_stats(const Engine3DRuntime *rt,
                                 uint64_t *out_depth_bytes, uint64_t *out_cover_bytes) {
    uint64_t depth_sum = 0u;
    uint64_t cover_sum = 0u;
    if (rt != nullptr) {
        for (uint32_t i = 0u; i < ENGINE_RT_MAX_SLOTS; ++i) {
            if (rt->depth_pool[i].memory != VK_NULL_HANDLE) {
                depth_sum += (uint64_t)rt->depth_pool[i].capacity;
            }
            if (rt->cover_pool[i].memory != VK_NULL_HANDLE) {
                cover_sum += (uint64_t)rt->cover_pool[i].capacity;
            }
            if (rt->hdr_pool[i].memory != VK_NULL_HANDLE) {
                cover_sum += (uint64_t)rt->hdr_pool[i].capacity;
            }
        }
    }
    if (out_depth_bytes != nullptr) {
        *out_depth_bytes = depth_sum;
    }
    if (out_cover_bytes != nullptr) {
        *out_cover_bytes = cover_sum;
    }
}

void engine_3d_claim_frame(Engine3DRuntime *rt, VkSemaphore acquire, uint64_t signal_point) {
    bda_transient_begin_frame(acquire, signal_point);
    if (rt == nullptr) {
        return;
    }
    if ((rt->active_flags & ENGINE_3D_GRAPH) != 0u) {
        rg_claim_frame(acquire, signal_point);
    }
    if ((rt->active_flags & ENGINE_3D_GPU_EXEC) != 0u) {
        gpu_exec_claim_frame(acquire, signal_point);
    }
    if ((rt->active_flags & ENGINE_3D_LIGHTING) != 0u) {
        lighting_claim_frame(acquire, signal_point);
    }
    if ((rt->active_flags & ENGINE_3D_PHYSICS) != 0u) {
        physics_claim_frame(acquire, signal_point);
    }
    if ((rt->active_flags & ENGINE_3D_TEXTURE) != 0u) {
        texture_claim_frame(acquire, signal_point);
    }
    if ((rt->active_flags & ENGINE_3D_SCENE) != 0u) {
        scene_claim_frame(acquire, signal_point);
    }
    if ((rt->active_flags & ENGINE_3D_POST) != 0u) {
        post_claim_frame(acquire, signal_point);
    }
    if ((rt->active_flags & ENGINE_3D_ECS_GPU) != 0u) {
        ecs_gpu_stream_claim_frame(&rt->ecs_stream, acquire, signal_point);
    }
}

void engine_3d_abort_frame(Engine3DRuntime *rt, uint64_t signal_point) {
    bda_transient_abort_frame(signal_point);
    if (rt == nullptr) {
        return;
    }
    if ((rt->active_flags & ENGINE_3D_GRAPH) != 0u) {
        rg_abort_frame(signal_point);
    }
    rt->rg_open = false;
    if ((rt->active_flags & ENGINE_3D_GPU_EXEC) != 0u) {
        gpu_exec_abort_frame(signal_point);
    }
    if ((rt->active_flags & ENGINE_3D_PHYSICS) != 0u) {
        physics_abort_frame(signal_point);
    }
    if ((rt->active_flags & ENGINE_3D_SCENE) != 0u) {
        scene_abort_frame(signal_point);
    }
    if ((rt->active_flags & ENGINE_3D_TEXTURE) != 0u) {
        texture_abort_frame(signal_point);
    }
    if ((rt->active_flags & ENGINE_3D_ECS_GPU) != 0u) {
        ecs_gpu_stream_abort_frame(&rt->ecs_stream, signal_point);
    }
}

RgGraph *engine_3d_begin_graph(Engine3DRuntime *rt) {
    if (rt == nullptr) {
        return nullptr;
    }
    rg_begin_frame(&rt->rg, rt->rg_slot);
    rt->rg_open = true;
    return &rt->rg;
}

void engine_3d_begin_scene_pass(Engine3DRuntime *rt, VkCommandBuffer cmd) {
    if (rt != nullptr && rt->rg_open) {
        rg_begin_external_pass(&rt->rg, cmd, "SceneHDR", RG_PASS_SCENE);
    }
}

void engine_3d_end_scene_pass(Engine3DRuntime *rt, VkCommandBuffer cmd) {
    if (rt != nullptr && rt->rg_open) {
        rg_end_external_pass(&rt->rg, cmd);
    }
}

void engine_3d_post_process(Engine3DRuntime *rt, VkCommandBuffer cmd, uint32_t slot_index,
                            VkImage hdr_image, VkImageView hdr_view,
                            VkImage swap_image, VkImageView swap_view, VkFormat swap_format,
                            uint32_t width, uint32_t height,
                            bool unified_internal, bool unified_swap, bool hdr_active) {
    if (rt == nullptr) {
        return;
    }
    if (!rt->rg_open) {
        rg_begin_frame(&rt->rg, slot_index);
        rt->rg_open = true;
    }

    float dt_s = engine_3d_compute_dt_s(&rt->post_last_ns, ring_mono_ns());

    const VkImageLayout hdr_lay = unified_internal
        ? VK_IMAGE_LAYOUT_GENERAL
        : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    RgResHandle hdr_res = rg_import_image(&rt->rg, "SceneHDR", hdr_image,
                                          VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                                          hdr_lay, nullptr, unified_internal);
    rg_set_prior_access(&rt->rg, hdr_res,
                        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_NONE);
    RgResHandle swap_res = rg_import_image(&rt->rg, "Swapchain", swap_image,
                                           VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                                           VK_IMAGE_LAYOUT_UNDEFINED, nullptr, unified_swap);

    if ((rt->active_flags & ENGINE_3D_LIGHTING) != 0u) {
        lighting_capture_prev_hdr(&rt->rg, hdr_res, hdr_view, width, height, hdr_active);
    }
    if ((rt->active_flags & ENGINE_3D_POST) != 0u) {
        post_add_graph_passes(&rt->rg, hdr_res, hdr_view, swap_res, swap_view, swap_format,
                              width, height, hdr_active, hdr_active, dt_s);
    }
    rg_flush(&rt->rg, cmd);
    rg_end_frame(&rt->rg);
    rt->rg_open = false;
    rt->rg_slot = (rt->rg_slot + 1u) & 3u;
}

uint32_t engine_3d_sync_ecs(Engine3DRuntime *rt, EcsWorld *ecs, bool submit_scene) {
    if (ecs == nullptr) {
        return 0u;
    }
    ecs_propagate_transforms(ecs);
    if (rt != nullptr && (rt->active_flags & ENGINE_3D_ECS_GPU) != 0u) {
        (void)ecs_gpu_stream_sync(&rt->ecs_stream, ecs);
    }
    if (submit_scene) {
        return ecs_gpu_submit_scene(ecs);
    }
    return 0u;
}
