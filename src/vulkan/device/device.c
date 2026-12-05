#include "vulkan/device.h"
#include "vulkan/bda.h"
#include "vulkan/memory.h"
#include "vulkan/pipe.h"
#include "chrome/gpu.h"
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *k_required_device_extensions[] = {
    VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
    VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
    VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME,
    VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME,
    VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
    VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME,
};

typedef struct DeviceExtensionList {
    VkExtensionProperties *items;
    uint32_t count;
} DeviceExtensionList;

typedef struct GpuCandidate {
    VkPhysicalDevice                 device;
    VkPhysicalDeviceProperties       properties;
    VkPhysicalDeviceMemoryProperties memory_properties;
    uint32_t                         score;
    bool                             is_disqualified;
    char                             disqualification_reason[256];
    bool                             queues_probed;
    bool                             features_probed;
    bool                             extensions_probed;

    uint32_t                         graphics_family;
    uint32_t                         compute_family;
    uint32_t                         transfer_family;
    uint32_t                         graphics_queue_count;
    uint32_t                         compute_queue_count;
    uint32_t                         transfer_queue_count;
    uint32_t                         graphics_ts_valid_bits;
    uint32_t                         transfer_ts_valid_bits;
    bool                             has_graphics;
    bool                             graphics_lacks_compute;
    bool                             has_dedicated_compute;
    bool                             has_dedicated_transfer;

    bool                             supports_external_memory_fd;
    bool                             supports_dma_buf;
    bool                             supports_drm_modifiers;
    bool                             supports_syncobj;
    bool                             supports_queue_family_foreign;
    bool                             supports_physical_device_drm;
    bool                             supports_bda;
    bool                             supports_scalar_layout;
    bool                             supports_anisotropy;
    bool                             supports_dyn_render;
    bool                             supports_sync2;
    bool                             supports_pipeline_cache_control;
    bool                             supports_timeline;
    bool                             supports_maintenance5;
    bool                             supports_maintenance6;
    bool                             supports_maintenance4;
    bool                             supports_subgroup_size_control;
    bool                             supports_compute_full_subgroups;
    bool                             supports_shader_integer_dot_product;
    bool                             supports_index_type_uint8;
    bool                             supports_dynamic_rendering_unused_attachments;
    bool                             supports_shader_maximal_reconvergence;
    bool                             supports_shader_fma_f16;
    bool                             supports_shader_fma_f32;
    bool                             supports_shader_fma_f64;
    bool                             supports_push_descriptors;
    bool                             supports_bindless_textures;
    bool                             supports_host_image_copy;
    bool                             supports_dynamic_rendering_local_read;
    bool                             supports_shader_int8;
    bool                             supports_shader_int16;
    bool                             supports_shader_int64;
    bool                             supports_storage_buffer_8bit;
    bool                             supports_storage_buffer_16bit;
    bool                             supports_shader_float16;
    bool                             supports_vulkan_memory_model;
    bool                             supports_vulkan_memory_model_device_scope;
    bool                             supports_fragment_stores_atomics;
    bool                             supports_storage_write_without_format;
    bool                             supports_vertex_stores_atomics;
    bool                             supports_shader_expect_assume;
    bool                             supports_shader_float_controls2;
    bool                             supports_shader_subgroup_rotate;
    bool                             supports_shader_subgroup_rotate_clustered;
    bool                             supports_shader_demote;
    bool                             supports_shader_draw_parameters;
    bool                             supports_multi_draw_indirect;
    bool                             supports_draw_indirect_count;
    bool                             supports_draw_indirect_first_instance;
    bool                             supports_acceleration_structure;
    bool                             supports_ray_query;
    bool                             supports_host_query_reset;
    bool                             supports_memory_budget;
    bool                             supports_memory_priority;
    bool                             supports_pageable_device_memory;
    bool                             supports_unified_image_layouts;
    bool                             supports_device_fault;
    bool                             supports_device_fault_vendor_binary;

    bool                             has_drm_primary;
    bool                             has_drm_render;
    int64_t                          drm_primary_major;
    int64_t                          drm_primary_minor;
    int64_t                          drm_render_major;
    int64_t                          drm_render_minor;

    uint64_t                         device_local_bytes;
    uint64_t                         dedicated_vram_bytes;
    bool                             is_true_uma;
    bool                             has_uma_cached;

    uint32_t                         min_subgroup_size;
    uint32_t                         max_subgroup_size;
    uint32_t                         max_compute_workgroup_subgroups;
    VkShaderStageFlags               required_subgroup_size_stages;
    uint32_t                         max_push_descriptors;
    bool                             local_read_depth_stencil;
    bool                             local_read_multisampled;
    bool                             host_image_copy_identical_mem_reqs;
    bool                             host_copy_dst_shader_read_only;
    bool                             host_copy_dst_transfer_src;
    bool                             host_copy_dst_transfer_dst;
    bool                             host_copy_dst_general;
} GpuCandidate;

static void device_extension_list_free(DeviceExtensionList *list) {
    free(list->items);
    list->items = nullptr;
    list->count = 0;
}

static VulkanResult device_extension_list_load(VkPhysicalDevice device, DeviceExtensionList *list) {
    list->items = nullptr;
    list->count = 0;
    uint32_t count = 0;
    VkResult res = vkEnumerateDeviceExtensionProperties(device, nullptr, &count, nullptr);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "[Vulkan Error] vkEnumerateDeviceExtensionProperties failed: %s (%d)\n",
                vulkan_vkresult_to_str(res), (int)res);
        return vulkan_result_from_vkresult(res);
    }
    if (count == 0) {
        return VULKAN_SUCCESS;
    }

    VkExtensionProperties *items = malloc(sizeof(*items) * count);
    if (items == nullptr) {
        fprintf(stderr, "[Vulkan Error] Out of host memory while probing device extensions\n");
        return VULKAN_ERROR_OUT_OF_HOST_MEMORY;
    }

    res = vkEnumerateDeviceExtensionProperties(device, nullptr, &count, items);
    if (res != VK_SUCCESS) {
        free(items);
        fprintf(stderr, "[Vulkan Error] vkEnumerateDeviceExtensionProperties failed: %s (%d)\n",
                vulkan_vkresult_to_str(res), (int)res);
        return vulkan_result_from_vkresult(res);
    }

    list->items = items;
    list->count = count;
    return VULKAN_SUCCESS;
}

static bool device_extension_list_has(const DeviceExtensionList *list, const char *name) {
    for (uint32_t i = 0; i < list->count; ++i) {
        if (strncmp(list->items[i].extensionName, name, VK_MAX_EXTENSION_NAME_SIZE) == 0) {
            return true;
        }
    }
    return false;
}

static const char *get_vendor_name(uint32_t vendor_id) {
    switch (vendor_id) {
    case 0x10DE: return "NVIDIA";
    case 0x8086: return "Intel";
    case 0x1002: return "AMD";
    case 0x13B5: return "ARM";
    case 0x5143: return "Qualcomm";
    case 0x1010: return "ImgTec";
    case 0x10005: return "Mesa";
    default:     return "Unknown";
    }
}

static const char *get_device_type_str(VkPhysicalDeviceType type) {
    switch (type) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   return "Discrete GPU";
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "Integrated GPU";
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    return "Virtual GPU";
    case VK_PHYSICAL_DEVICE_TYPE_CPU:            return "CPU (Software)";
    default:                                     return "Other";
    }
}

static char ascii_lower(unsigned char c) {
    if (c >= 'A' && c <= 'Z') {
        return (char)(c - 'A' + 'a');
    }
    return (char)c;
}

// ASCII-only. Vulkan device, vendor, and type names used here are ASCII.
static bool ascii_contains_ci(const char *haystack, const char *needle) {
    if (haystack == nullptr || needle == nullptr) {
        return false;
    }
    if (*needle == '\0') {
        return true;
    }
    for (const char *start = haystack; *start != '\0'; ++start) {
        const char *left = start;
        const char *right = needle;
        while (*left != '\0' && *right != '\0' &&
               ascii_lower((unsigned char)*left) == ascii_lower((unsigned char)*right)) {
            ++left;
            ++right;
        }
        if (*right == '\0') {
            return true;
        }
    }
    return false;
}

static bool parse_gpu_index(const char *text, uint32_t *out_index) {
    if (text == nullptr || *text == '\0' || out_index == nullptr) {
        return false;
    }
    errno = 0;
    char *end = nullptr;
    long value = strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || value < 0 || (unsigned long)value > UINT32_MAX) {
        return false;
    }
    *out_index = (uint32_t)value;
    return true;
}

static void disqualify(GpuCandidate *candidate, const char *reason) {
    candidate->is_disqualified = true;
    candidate->score = 0;
    snprintf(candidate->disqualification_reason, sizeof candidate->disqualification_reason,
             "%.255s", reason != nullptr ? reason : "");
}

static void measure_memory(GpuCandidate *candidate) {
    const VkPhysicalDeviceMemoryProperties *mem = &candidate->memory_properties;
    uint64_t device_local = 0;
    uint64_t dedicated = 0;
    uint64_t coherent_local = 0;
    bool     uma_cached = false;
    for (uint32_t heap = 0; heap < mem->memoryHeapCount; ++heap) {
        if ((mem->memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0) {
            continue;
        }
        device_local += mem->memoryHeaps[heap].size;

        bool pure_vram = false;
        bool heap_coherent = false;
        for (uint32_t type = 0; type < mem->memoryTypeCount; ++type) {
            if (mem->memoryTypes[type].heapIndex != heap) {
                continue;
            }
            VkMemoryPropertyFlags flags = mem->memoryTypes[type].propertyFlags;
            if ((flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0 &&
                (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0) {
                pure_vram = true;
            }
            if ((flags & (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
                heap_coherent = true;
                if ((flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0) {
                    uma_cached = true;
                }
            }
        }
        if (heap_coherent) {
            coherent_local += mem->memoryHeaps[heap].size;
        }
        // Integrated and virtual devices expose system RAM as device-local. Only a
        // discrete GPU's non-host-visible heap is dedicated VRAM.
        if (pure_vram && candidate->properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            dedicated += mem->memoryHeaps[heap].size;
        }
    }

    candidate->device_local_bytes   = device_local;
    candidate->dedicated_vram_bytes = dedicated;
    candidate->has_uma_cached       = uma_cached;
    candidate->is_true_uma          = (dedicated == 0ull) &&
                                      (coherent_local >= (512ull * 1024ull * 1024ull)) &&
                                      (candidate->properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);
}

static VulkanResult discover_queue_families(GpuCandidate *candidate) {
    candidate->queues_probed = true;
    candidate->has_graphics = false;
    candidate->graphics_lacks_compute = false;
    candidate->has_dedicated_compute = false;
    candidate->has_dedicated_transfer = false;
    candidate->graphics_family = UINT32_MAX;
    candidate->compute_family = UINT32_MAX;
    candidate->transfer_family = UINT32_MAX;
    candidate->graphics_queue_count = 0;
    candidate->compute_queue_count = 0;
    candidate->transfer_queue_count = 0;
    candidate->graphics_ts_valid_bits = 0;
    candidate->transfer_ts_valid_bits = 0;
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties2(candidate->device, &count, nullptr);
    if (count == 0) {
        return VULKAN_SUCCESS;
    }

    VkQueueFamilyProperties2 *families = malloc(sizeof(*families) * count);
    if (families == nullptr) {
        fprintf(stderr, "[Vulkan Error] Out of host memory while probing queue families\n");
        return VULKAN_ERROR_OUT_OF_HOST_MEMORY;
    }
    for (uint32_t i = 0; i < count; ++i) {
        families[i] = (VkQueueFamilyProperties2){
            .sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2,
        };
    }
    vkGetPhysicalDeviceQueueFamilyProperties2(candidate->device, &count, families);

    bool saw_graphics = false;
    for (uint32_t i = 0; i < count; ++i) {
        VkQueueFlags flags = families[i].queueFamilyProperties.queueFlags;
        uint32_t queue_count = families[i].queueFamilyProperties.queueCount;
        if (queue_count == 0) {
            continue;
        }

        const bool graphics = (flags & VK_QUEUE_GRAPHICS_BIT) != 0;
        const bool compute = (flags & VK_QUEUE_COMPUTE_BIT) != 0;
        if (graphics) {
            saw_graphics = true;
        }
        // The frame command buffer comes from the graphics family and records
        // vkCmdDispatch. A compute-only family cannot satisfy that.
        if (!candidate->has_graphics && graphics && compute) {
            candidate->graphics_family = i;
            candidate->graphics_queue_count = queue_count;
            candidate->has_graphics = true;
        }
        if (!candidate->has_dedicated_compute &&
            (flags & VK_QUEUE_COMPUTE_BIT) != 0 &&
            (flags & VK_QUEUE_GRAPHICS_BIT) == 0) {
            candidate->compute_family = i;
            candidate->compute_queue_count = queue_count;
            candidate->has_dedicated_compute = true;
        }
        if (!candidate->has_dedicated_transfer &&
            (flags & VK_QUEUE_TRANSFER_BIT) != 0 &&
            (flags & VK_QUEUE_GRAPHICS_BIT) == 0 &&
            (flags & VK_QUEUE_COMPUTE_BIT) == 0) {
            candidate->transfer_family = i;
            candidate->transfer_queue_count = queue_count;
            candidate->has_dedicated_transfer = true;
        }
    }

    candidate->graphics_lacks_compute = saw_graphics && !candidate->has_graphics;

    if (candidate->has_graphics && !candidate->has_dedicated_compute) {
        candidate->compute_family = candidate->graphics_family;
        candidate->compute_queue_count = candidate->graphics_queue_count;
    }

    // A pure transfer family was already recorded. Otherwise keep transfer off the
    // graphics queue when some other non-graphics family can do the copies.
    if (candidate->has_graphics && !candidate->has_dedicated_transfer) {
        uint32_t separate_family = UINT32_MAX;
        uint32_t separate_count = 0;
        uint32_t compute_family_transfer = UINT32_MAX;
        uint32_t compute_family_transfer_count = 0;

        for (uint32_t i = 0; i < count; ++i) {
            VkQueueFlags flags = families[i].queueFamilyProperties.queueFlags;
            uint32_t queue_count = families[i].queueFamilyProperties.queueCount;
            if (queue_count == 0 || (flags & VK_QUEUE_GRAPHICS_BIT) != 0) {
                continue;
            }

            const bool can_transfer = (flags & VK_QUEUE_TRANSFER_BIT) != 0 ||
                                      (flags & VK_QUEUE_COMPUTE_BIT) != 0;
            if (!can_transfer) {
                continue;
            }

            if (candidate->compute_family != UINT32_MAX && i == candidate->compute_family) {
                if (compute_family_transfer == UINT32_MAX) {
                    compute_family_transfer = i;
                    compute_family_transfer_count = queue_count;
                }
                continue;
            }

            separate_family = i;
            separate_count = queue_count;
            break;
        }

        if (separate_family != UINT32_MAX) {
            candidate->transfer_family = separate_family;
            candidate->transfer_queue_count = separate_count;
        } else if (compute_family_transfer != UINT32_MAX) {
            candidate->transfer_family = compute_family_transfer;
            candidate->transfer_queue_count = compute_family_transfer_count;
        } else {
            candidate->transfer_family = candidate->graphics_family;
            candidate->transfer_queue_count = candidate->graphics_queue_count;
        }
    }

    if (candidate->graphics_family < count) {
        candidate->graphics_ts_valid_bits =
            families[candidate->graphics_family].queueFamilyProperties.timestampValidBits;
    }
    if (candidate->transfer_family < count) {
        candidate->transfer_ts_valid_bits =
            families[candidate->transfer_family].queueFamilyProperties.timestampValidBits;
    }

    free(families);
    return VULKAN_SUCCESS;
}

static uint32_t score_candidate(const GpuCandidate *candidate) {
    // Discrete stays ahead of integrated. A muxless laptop still presents:
    // the frame is copied into a buffer the compositor's GPU can import, and
    // a present failure opens the next device in this order.
    uint32_t score = 1000;
    switch (candidate->properties.deviceType) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   score += 100000; break;
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: score += 40000; break;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    score += 10000; break;
    default:                                     score += 1000; break;
    }
    if (candidate->has_dedicated_compute)                  score += 1000;
    if (candidate->has_dedicated_transfer)                 score += 500;
    if (candidate->supports_drm_modifiers)                 score += 1000;
    if (candidate->supports_syncobj)                       score += 1000;
    if (candidate->supports_maintenance5)                  score += 500;
    if (candidate->supports_host_image_copy)               score += 500;
    if (candidate->supports_dynamic_rendering_local_read)  score += 500;
    if (candidate->supports_unified_image_layouts)         score += 250;
    if (candidate->supports_pageable_device_memory)        score += 250;

    // Dedicated VRAM can break ties inside a class. It cannot outrank a discrete GPU
    // with system memory that an integrated GPU reports as device-local.
    uint32_t gib = (uint32_t)(candidate->dedicated_vram_bytes / (1024ULL * 1024ULL * 1024ULL));
    if (gib > 200) {
        gib = 200;
    }
    score += gib * 100;
    return score;
}

static VulkanResult evaluate_device(GpuCandidate *candidate) {
    VkPhysicalDeviceProperties2 props2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
    };
    vkGetPhysicalDeviceProperties2(candidate->device, &props2);
    candidate->properties = props2.properties;

    VkPhysicalDeviceMemoryProperties2 mem2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
    };
    vkGetPhysicalDeviceMemoryProperties2(candidate->device, &mem2);
    candidate->memory_properties = mem2.memoryProperties;
    measure_memory(candidate);
    if (candidate->properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
        disqualify(candidate, "Software rasterizer (CPU device) is not used");
        return VULKAN_SUCCESS;
    }

    if (candidate->properties.apiVersion < VK_API_VERSION_1_4) {
        char reason[256];
        snprintf(reason, sizeof reason,
                 "Driver API v%u.%u.%u is below required Vulkan 1.4",
                 VK_API_VERSION_MAJOR(candidate->properties.apiVersion),
                 VK_API_VERSION_MINOR(candidate->properties.apiVersion),
                 VK_API_VERSION_PATCH(candidate->properties.apiVersion));
        disqualify(candidate, reason);
        return VULKAN_SUCCESS;
    }
    if (candidate->properties.limits.maxPushConstantsSize < k_chrome_push_bytes) {
        char reason[256];
        snprintf(reason, sizeof reason,
                 "maxPushConstantsSize %u is below the %u-byte chrome block",
                 candidate->properties.limits.maxPushConstantsSize,
                 k_chrome_push_bytes);
        disqualify(candidate, reason);
        return VULKAN_SUCCESS;
    }

    VulkanResult queues = discover_queue_families(candidate);
    if (queues != VULKAN_SUCCESS) {
        return queues;
    }
    if (!candidate->has_graphics || candidate->graphics_queue_count < 1) {
        if (candidate->graphics_lacks_compute) {
            disqualify(candidate,
                       "Graphics queue family has no compute. The frame command buffer records vkCmdDispatch");
        } else {
            disqualify(candidate, "No queue family supports graphics and compute together");
        }
        return VULKAN_SUCCESS;
    }
    if (candidate->compute_family == UINT32_MAX || candidate->compute_queue_count < 1) {
        disqualify(candidate, "No queue family supports VK_QUEUE_COMPUTE_BIT");
        return VULKAN_SUCCESS;
    }
    if (candidate->transfer_queue_count < 1) {
        disqualify(candidate, "No queue available for transfer work");
        return VULKAN_SUCCESS;
    }

    // Query Vulkan 1.3 and 1.4 core properties (subgroup size control, push
    // descriptors, dynamic rendering local read, and host image copy layouts).
    VkPhysicalDeviceVulkan14Properties props14 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_PROPERTIES,
    };
    VkPhysicalDeviceVulkan13Properties props13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES,
        .pNext = &props14,
    };
    VkPhysicalDeviceProperties2 ext_props2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &props13,
    };
    vkGetPhysicalDeviceProperties2(candidate->device, &ext_props2);

    candidate->min_subgroup_size                  = props13.minSubgroupSize;
    candidate->max_subgroup_size                  = props13.maxSubgroupSize;
    candidate->max_compute_workgroup_subgroups    = props13.maxComputeWorkgroupSubgroups;
    candidate->required_subgroup_size_stages      = props13.requiredSubgroupSizeStages;
    candidate->max_push_descriptors               = props14.maxPushDescriptors;
    candidate->local_read_depth_stencil           = (props14.dynamicRenderingLocalReadDepthStencilAttachments == VK_TRUE);
    candidate->local_read_multisampled            = (props14.dynamicRenderingLocalReadMultisampledAttachments == VK_TRUE);
    candidate->host_image_copy_identical_mem_reqs = (props14.identicalMemoryTypeRequirements == VK_TRUE);

    if (props14.copyDstLayoutCount > 0u) {
        VkImageLayout stack_layouts[64];
        VkImageLayout *dst_layouts = stack_layouts;
        uint32_t dst_count = props14.copyDstLayoutCount;
        bool heap_alloc = false;
        if (dst_count > 64u) {
            dst_layouts = malloc(sizeof(*dst_layouts) * dst_count);
            if (dst_layouts != nullptr) {
                heap_alloc = true;
            } else {
                dst_layouts = stack_layouts;
                dst_count = 64u;
            }
        }
        VkPhysicalDeviceVulkan14Properties props14_lay = {
            .sType              = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_PROPERTIES,
            .copyDstLayoutCount = dst_count,
            .pCopyDstLayouts    = dst_layouts,
        };
        VkPhysicalDeviceProperties2 lay_props2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &props14_lay,
        };
        vkGetPhysicalDeviceProperties2(candidate->device, &lay_props2);
        uint32_t got_count = props14_lay.copyDstLayoutCount < dst_count
            ? props14_lay.copyDstLayoutCount : dst_count;
        for (uint32_t li = 0u; li < got_count; ++li) {
            if (dst_layouts[li] == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                candidate->host_copy_dst_shader_read_only = true;
            } else if (dst_layouts[li] == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
                candidate->host_copy_dst_transfer_src = true;
            } else if (dst_layouts[li] == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
                candidate->host_copy_dst_transfer_dst = true;
            } else if (dst_layouts[li] == VK_IMAGE_LAYOUT_GENERAL) {
                candidate->host_copy_dst_general = true;
            }
        }
        if (heap_alloc) {
            free(dst_layouts);
        }
    }

    VkPhysicalDeviceVulkan14Features feat14 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES,
    };
    VkPhysicalDeviceVulkan13Features feat13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext = &feat14,
    };
    VkPhysicalDeviceVulkan12Features feat12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &feat13,
    };
    VkPhysicalDeviceVulkan11Features feat11 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &feat12,
    };
    VkPhysicalDeviceFeatures2 features2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &feat11,
    };
    vkGetPhysicalDeviceFeatures2(candidate->device, &features2);

    candidate->supports_dyn_render                   = (feat13.dynamicRendering == VK_TRUE);
    candidate->supports_sync2                        = (feat13.synchronization2 == VK_TRUE);
    candidate->supports_pipeline_cache_control       = (feat13.pipelineCreationCacheControl == VK_TRUE);
    candidate->supports_maintenance4                 = (feat13.maintenance4 == VK_TRUE);
    candidate->supports_subgroup_size_control        = (feat13.subgroupSizeControl == VK_TRUE);
    candidate->supports_compute_full_subgroups       = (feat13.computeFullSubgroups == VK_TRUE);
    candidate->supports_shader_integer_dot_product   = (feat13.shaderIntegerDotProduct == VK_TRUE);
    candidate->supports_bda                          = (feat12.bufferDeviceAddress == VK_TRUE);
    candidate->supports_scalar_layout                = (feat12.scalarBlockLayout == VK_TRUE);
    candidate->supports_timeline                     = (feat12.timelineSemaphore == VK_TRUE);
    candidate->supports_anisotropy                   = (features2.features.samplerAnisotropy == VK_TRUE);
    candidate->supports_maintenance5                 = (feat14.maintenance5 == VK_TRUE);
    candidate->supports_maintenance6                 = (feat14.maintenance6 == VK_TRUE);
    candidate->supports_index_type_uint8             = (feat14.indexTypeUint8 == VK_TRUE);
    candidate->supports_push_descriptors             = (feat14.pushDescriptor == VK_TRUE);
    candidate->supports_bindless_textures            =
        (feat12.descriptorIndexing == VK_TRUE) &&
        (feat12.descriptorBindingSampledImageUpdateAfterBind == VK_TRUE) &&
        (feat12.descriptorBindingPartiallyBound == VK_TRUE) &&
        (feat12.shaderSampledImageArrayNonUniformIndexing == VK_TRUE) &&
        (feat12.runtimeDescriptorArray == VK_TRUE);
    candidate->supports_host_image_copy              = (feat14.hostImageCopy == VK_TRUE);
    candidate->supports_dynamic_rendering_local_read = (feat14.dynamicRenderingLocalRead == VK_TRUE);
    candidate->supports_shader_int8                  = (feat12.shaderInt8 == VK_TRUE);
    candidate->supports_shader_int16                 = (features2.features.shaderInt16 == VK_TRUE);
    candidate->supports_shader_int64                 = (features2.features.shaderInt64 == VK_TRUE);
    candidate->supports_storage_buffer_8bit          = (feat12.storageBuffer8BitAccess == VK_TRUE);
    candidate->supports_storage_buffer_16bit         = (feat11.storageBuffer16BitAccess == VK_TRUE);
    candidate->supports_shader_float16               = (feat12.shaderFloat16 == VK_TRUE);
    candidate->supports_vulkan_memory_model          = (feat12.vulkanMemoryModel == VK_TRUE);
    candidate->supports_vulkan_memory_model_device_scope =
        (feat12.vulkanMemoryModelDeviceScope == VK_TRUE);
    candidate->supports_fragment_stores_atomics      =
        (features2.features.fragmentStoresAndAtomics == VK_TRUE);
    candidate->supports_storage_write_without_format =
        (features2.features.shaderStorageImageWriteWithoutFormat == VK_TRUE);
    candidate->supports_vertex_stores_atomics        =
        (features2.features.vertexPipelineStoresAndAtomics == VK_TRUE);
    candidate->supports_shader_expect_assume         = (feat14.shaderExpectAssume == VK_TRUE);
    candidate->supports_shader_float_controls2       = (feat14.shaderFloatControls2 == VK_TRUE);
    candidate->supports_shader_subgroup_rotate       = (feat14.shaderSubgroupRotate == VK_TRUE);
    candidate->supports_shader_subgroup_rotate_clustered =
        (feat14.shaderSubgroupRotateClustered == VK_TRUE);
    candidate->supports_shader_demote                = (feat13.shaderDemoteToHelperInvocation == VK_TRUE);
    candidate->supports_shader_draw_parameters       = (feat11.shaderDrawParameters == VK_TRUE);
    candidate->supports_multi_draw_indirect          = (features2.features.multiDrawIndirect == VK_TRUE);
    candidate->supports_draw_indirect_count          = (feat12.drawIndirectCount == VK_TRUE);
    candidate->supports_draw_indirect_first_instance = (features2.features.drawIndirectFirstInstance == VK_TRUE);
    candidate->supports_host_query_reset             = (feat12.hostQueryReset == VK_TRUE);
    candidate->features_probed                       = true;

    if (!candidate->supports_dyn_render || !candidate->supports_sync2 ||
        !candidate->supports_bda || !candidate->supports_timeline ||
        !candidate->supports_scalar_layout || !candidate->supports_shader_int16 ||
        !candidate->supports_shader_int64 || !candidate->supports_storage_buffer_16bit ||
        !candidate->supports_shader_float16 ||
        !candidate->supports_maintenance5 || !candidate->supports_maintenance6) {
        char reason[384];
        snprintf(reason, sizeof reason,
                 "Missing Vulkan 1.4 core feature (DynRender=%d, Sync2=%d, BDA=%d, Timeline=%d, Scalar=%d, Int16=%d, Int64=%d, Storage16=%d, Float16=%d, Maint5=%d, Maint6=%d)",
                 candidate->supports_dyn_render, candidate->supports_sync2,
                 candidate->supports_bda, candidate->supports_timeline,
                 candidate->supports_scalar_layout, candidate->supports_shader_int16,
                 candidate->supports_shader_int64, candidate->supports_storage_buffer_16bit,
                 candidate->supports_shader_float16,
                 candidate->supports_maintenance5, candidate->supports_maintenance6);
        disqualify(candidate, reason);
        return VULKAN_SUCCESS;
    }

    DeviceExtensionList extensions = {0};
    VulkanResult ext_res = device_extension_list_load(candidate->device, &extensions);
    if (ext_res != VULKAN_SUCCESS) {
        return ext_res;
    }

    candidate->supports_external_memory_fd = device_extension_list_has(
        &extensions, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    candidate->supports_dma_buf = device_extension_list_has(
        &extensions, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
    candidate->supports_drm_modifiers = device_extension_list_has(
        &extensions, VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME);
    candidate->supports_syncobj = device_extension_list_has(
        &extensions, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);
    candidate->supports_queue_family_foreign = device_extension_list_has(
        &extensions, VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME);
    candidate->supports_physical_device_drm = device_extension_list_has(
        &extensions, VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME);
    candidate->supports_memory_budget = device_extension_list_has(
        &extensions, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    if (device_extension_list_has(&extensions, VK_KHR_UNIFIED_IMAGE_LAYOUTS_EXTENSION_NAME)) {
        VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR uil_feat = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFIED_IMAGE_LAYOUTS_FEATURES_KHR,
        };
        VkPhysicalDeviceFeatures2 uil_feat2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = &uil_feat,
        };
        vkGetPhysicalDeviceFeatures2(candidate->device, &uil_feat2);
        candidate->supports_unified_image_layouts = (uil_feat.unifiedImageLayouts == VK_TRUE);
    }
    if (device_extension_list_has(&extensions, VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME)) {
        const bool has_pageable = device_extension_list_has(
            &extensions, VK_EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION_NAME);
        VkPhysicalDevicePageableDeviceLocalMemoryFeaturesEXT page_feat = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT,
        };
        VkPhysicalDeviceMemoryPriorityFeaturesEXT prio_feat = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT,
            .pNext = has_pageable ? (void *)&page_feat : nullptr,
        };
        VkPhysicalDeviceFeatures2 mem_feat2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = &prio_feat,
        };
        vkGetPhysicalDeviceFeatures2(candidate->device, &mem_feat2);
        if (prio_feat.memoryPriority == VK_TRUE) {
            candidate->supports_memory_priority = true;
            candidate->supports_pageable_device_memory =
                has_pageable && (page_feat.pageableDeviceLocalMemory == VK_TRUE);
        }
    }
    if (device_extension_list_has(&extensions, VK_EXT_DEVICE_FAULT_EXTENSION_NAME)) {
        VkPhysicalDeviceFaultFeaturesEXT fault_feat = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT,
        };
        VkPhysicalDeviceFeatures2 fault_feat2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = &fault_feat,
        };
        vkGetPhysicalDeviceFeatures2(candidate->device, &fault_feat2);
        if (fault_feat.deviceFault == VK_TRUE) {
            candidate->supports_device_fault = true;
            candidate->supports_device_fault_vendor_binary =
                (fault_feat.deviceFaultVendorBinary == VK_TRUE);
        }
    }
    bool has_accel_ext = device_extension_list_has(
        &extensions, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
    bool has_rq_ext = device_extension_list_has(
        &extensions, VK_KHR_RAY_QUERY_EXTENSION_NAME);
    bool has_dho_ext = device_extension_list_has(
        &extensions, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
    if (has_accel_ext && has_rq_ext && has_dho_ext) {
        VkPhysicalDeviceRayQueryFeaturesKHR rq_feat = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
        };
        VkPhysicalDeviceAccelerationStructureFeaturesKHR as_feat = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
            .pNext = &rq_feat,
        };
        VkPhysicalDeviceFeatures2 rt_feat2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = &as_feat,
        };
        vkGetPhysicalDeviceFeatures2(candidate->device, &rt_feat2);
        if (as_feat.accelerationStructure == VK_TRUE && rq_feat.rayQuery == VK_TRUE) {
            candidate->supports_acceleration_structure = true;
            candidate->supports_ray_query              = true;
        }
    }
    if (device_extension_list_has(&extensions, VK_EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_EXTENSION_NAME)) {
        VkPhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT unused_feat = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_FEATURES_EXT,
        };
        VkPhysicalDeviceFeatures2 unused_feat2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = &unused_feat,
        };
        vkGetPhysicalDeviceFeatures2(candidate->device, &unused_feat2);
        candidate->supports_dynamic_rendering_unused_attachments =
            (unused_feat.dynamicRenderingUnusedAttachments == VK_TRUE);
    }
    if (device_extension_list_has(&extensions, VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME)) {
        VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR maxrec_feat = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR,
        };
        VkPhysicalDeviceFeatures2 maxrec_feat2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = &maxrec_feat,
        };
        vkGetPhysicalDeviceFeatures2(candidate->device, &maxrec_feat2);
        candidate->supports_shader_maximal_reconvergence =
            (maxrec_feat.shaderMaximalReconvergence == VK_TRUE);
    }
    if (device_extension_list_has(&extensions, VK_KHR_SHADER_FMA_EXTENSION_NAME)) {
        VkPhysicalDeviceShaderFmaFeaturesKHR fma_feat = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FMA_FEATURES_KHR,
        };
        VkPhysicalDeviceFeatures2 fma_feat2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = &fma_feat,
        };
        vkGetPhysicalDeviceFeatures2(candidate->device, &fma_feat2);
        candidate->supports_shader_fma_f16 = (fma_feat.shaderFmaFloat16 == VK_TRUE);
        candidate->supports_shader_fma_f32 = (fma_feat.shaderFmaFloat32 == VK_TRUE);
        candidate->supports_shader_fma_f64 = (fma_feat.shaderFmaFloat64 == VK_TRUE);
    }
    candidate->extensions_probed = true;

    if (candidate->supports_physical_device_drm) {
        VkPhysicalDeviceDrmPropertiesEXT drm_props = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT,
        };
        VkPhysicalDeviceProperties2 props2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &drm_props,
        };
        vkGetPhysicalDeviceProperties2(candidate->device, &props2);
        candidate->has_drm_primary   = (drm_props.hasPrimary == VK_TRUE);
        candidate->has_drm_render    = (drm_props.hasRender == VK_TRUE);
        candidate->drm_primary_major = drm_props.primaryMajor;
        candidate->drm_primary_minor = drm_props.primaryMinor;
        candidate->drm_render_major  = drm_props.renderMajor;
        candidate->drm_render_minor  = drm_props.renderMinor;
    }

    char missing[256];
    size_t used = 0;
    missing[0] = '\0';
    for (size_t i = 0; i < sizeof k_required_device_extensions / sizeof k_required_device_extensions[0]; ++i) {
        if (device_extension_list_has(&extensions, k_required_device_extensions[i])) {
            continue;
        }
        int wrote = snprintf(missing + used, sizeof missing - used, "%s%s",
                             used == 0 ? "" : ", ", k_required_device_extensions[i]);
        if (wrote < 0 || (size_t)wrote >= sizeof missing - used) {
            break;
        }
        used += (size_t)wrote;
    }
    device_extension_list_free(&extensions);

    if (used > 0) {
        char reason[512];
        snprintf(reason, sizeof reason, "Missing required device extension: %s", missing);
        disqualify(candidate, reason);
        return VULKAN_SUCCESS;
    }

    if (!candidate->has_drm_render) {
        disqualify(candidate, "Device lacks Linux DRM render node");
        return VULKAN_SUCCESS;
    }

    // Explicit sync exports a Linux sync_file fd from a binary VkSemaphore on
    // each present submit and imports that fence into the DRM acquire timeline.
    VkSemaphoreTypeCreateInfo binary_type_info = {
        .sType         = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .pNext         = nullptr,
        .semaphoreType = VK_SEMAPHORE_TYPE_BINARY,
        .initialValue  = 0,
    };
    VkPhysicalDeviceExternalSemaphoreInfo ext_info = {
        .sType      = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO,
        .pNext      = &binary_type_info,
        .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
    };
    VkExternalSemaphoreProperties ext_props = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES,
        .pNext = nullptr,
    };
    vkGetPhysicalDeviceExternalSemaphoreProperties(candidate->device, &ext_info, &ext_props);
    if ((ext_props.externalSemaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT) == 0) {
        disqualify(candidate, "Binary semaphore sync-fd export is not supported");
        return VULKAN_SUCCESS;
    }

    candidate->is_disqualified = false;
    candidate->score = score_candidate(candidate);
    return VULKAN_SUCCESS;
}

static void print_candidate(uint32_t index, const GpuCandidate *candidate) {
    char driver_version[64];
    vulkan_format_driver_version(candidate->properties.vendorID,
                                 candidate->properties.driverVersion,
                                 driver_version, sizeof driver_version);
    printf("  [%u] %s (%s | Vendor: %s [0x%04x] | DeviceID: 0x%04x)\n",
           index,
           candidate->properties.deviceName,
           get_device_type_str(candidate->properties.deviceType),
           get_vendor_name(candidate->properties.vendorID),
           candidate->properties.vendorID,
           candidate->properties.deviceID);
    printf("      Driver: v%s | Vulkan API: v%u.%u.%u | Device-local heap: %.2f GiB | Dedicated VRAM: %.2f GiB\n",
           driver_version,
           VK_API_VERSION_MAJOR(candidate->properties.apiVersion),
           VK_API_VERSION_MINOR(candidate->properties.apiVersion),
           VK_API_VERSION_PATCH(candidate->properties.apiVersion),
           (double)candidate->device_local_bytes / (1024.0 * 1024.0 * 1024.0),
           (double)candidate->dedicated_vram_bytes / (1024.0 * 1024.0 * 1024.0));

    if (!candidate->queues_probed) {
        printf("      Queues: not probed\n");
    } else if (!candidate->has_graphics) {
        printf("      Queues: Graphics=no\n");
    } else {
        printf("      Queues: Graphics=family %u x%u",
               candidate->graphics_family, candidate->graphics_queue_count);
        if (candidate->compute_family == UINT32_MAX) {
            printf(", Compute=no");
        } else {
            const char *compute_place = candidate->has_dedicated_compute ? "dedicated"
                : (candidate->compute_family != candidate->graphics_family ? "separate" : "shared");
            printf(", Compute=%s family %u x%u",
                   compute_place,
                   candidate->compute_family, candidate->compute_queue_count);
        }
        if (candidate->transfer_family == UINT32_MAX) {
            printf(", Transfer=no\n");
        } else {
            const char *transfer_place = candidate->has_dedicated_transfer ? "dedicated"
                : (candidate->transfer_family != candidate->graphics_family ? "separate" : "shared");
            printf(", Transfer=%s family %u x%u\n",
                   transfer_place,
                   candidate->transfer_family, candidate->transfer_queue_count);
        }
    }

    if (!candidate->features_probed) {
        printf("      Features: not probed\n");
    } else {
        printf("      Shader: ExpectAssume=%s, FloatControls2=%s, SubgroupRotate=%s, RotateClustered=%s, Demote=%s, DrawParams=%s\n",
               candidate->supports_shader_expect_assume ? "yes" : "no",
               candidate->supports_shader_float_controls2 ? "yes" : "no",
               candidate->supports_shader_subgroup_rotate ? "yes" : "no",
               candidate->supports_shader_subgroup_rotate_clustered ? "yes" : "no",
               candidate->supports_shader_demote ? "yes" : "no",
               candidate->supports_shader_draw_parameters ? "yes" : "no");
        printf("      Features: DynRender=%s, LocalRead=%s, Sync2=%s, BDA=%s, ScalarLayout=%s, Timeline=%s, Anisotropy=%s, Maint5=%s, Maint6=%s, PushDesc=%s, Bindless=%s, HostImageCopy=%s, MultiDrawIndirect=%s, DrawIndirectCount=%s, Int16=%s, Int64=%s, Storage16=%s, Float16=%s\n",
               candidate->supports_dyn_render ? "yes" : "no",
               candidate->supports_dynamic_rendering_local_read ? "yes" : "no",
               candidate->supports_sync2 ? "yes" : "no",
               candidate->supports_bda ? "yes" : "no",
               candidate->supports_scalar_layout ? "yes" : "no",
               candidate->supports_timeline ? "yes" : "no",
               candidate->supports_anisotropy ? "yes" : "no",
               candidate->supports_maintenance5 ? "yes" : "no",
               candidate->supports_maintenance6 ? "yes" : "no",
               candidate->supports_push_descriptors ? "yes" : "no",
               candidate->supports_bindless_textures ? "yes" : "no",
               candidate->supports_host_image_copy ? "yes" : "no",
               candidate->supports_multi_draw_indirect ? "yes" : "no",
               candidate->supports_draw_indirect_count ? "yes" : "no",
               candidate->supports_shader_int16 ? "yes" : "no",
               candidate->supports_shader_int64 ? "yes" : "no",
               candidate->supports_storage_buffer_16bit ? "yes" : "no",
               candidate->supports_shader_float16 ? "yes" : "no");
    }

    if (!candidate->extensions_probed) {
        printf("      Extensions: not probed\n");
    } else {
        char drm_node_info[64];
        if (candidate->has_drm_render) {
            snprintf(drm_node_info, sizeof drm_node_info, "render %lld:%lld",
                     (long long)candidate->drm_render_major,
                     (long long)candidate->drm_render_minor);
        } else if (candidate->has_drm_primary) {
            snprintf(drm_node_info, sizeof drm_node_info, "primary %lld:%lld",
                     (long long)candidate->drm_primary_major,
                     (long long)candidate->drm_primary_minor);
        } else {
            snprintf(drm_node_info, sizeof drm_node_info, "no");
        }

        printf("      Extensions: external-memory-fd=%s, DMA-BUF=%s, DRM-Modifiers=%s, Syncobj=%s, ForeignQueue=%s, UnifiedLayouts=%s, PageableVRAM=%s, RayQuery=%s, DRM-Node=%s\n",
               candidate->supports_external_memory_fd ? "yes" : "no",
               candidate->supports_dma_buf ? "yes" : "no",
               candidate->supports_drm_modifiers ? "yes" : "no",
               candidate->supports_syncobj ? "yes" : "no",
               candidate->supports_queue_family_foreign ? "yes" : "no",
               candidate->supports_unified_image_layouts ? "yes" : "no",
               candidate->supports_pageable_device_memory ? "yes" : "no",
               candidate->supports_ray_query ? "yes" : "no",
               drm_node_info);
    }

    if (candidate->is_disqualified) {
        printf("      Evaluation: \033[1;31mDISQUALIFIED\033[0m (%s) | Score: 0\n",
               candidate->disqualification_reason);
    } else {
        printf("      Evaluation: \033[1;32mELIGIBLE\033[0m | Score: %u\n", candidate->score);
    }
}

typedef struct FamilyPlan {
    uint32_t family;
    uint32_t available;
    uint32_t request;
    uint32_t next_index;
} FamilyPlan;

static int family_plan_find(const FamilyPlan *plans, uint32_t count, uint32_t family) {
    for (uint32_t i = 0; i < count; ++i) {
        if (plans[i].family == family) {
            return (int)i;
        }
    }
    return -1;
}

static bool family_plan_note(FamilyPlan *plans, uint32_t *count, uint32_t capacity,
                             uint32_t family, uint32_t available) {
    int found = family_plan_find(plans, *count, family);
    if (found >= 0) {
        if (available > plans[found].available) {
            plans[found].available = available;
        }
        return true;
    }
    if (*count >= capacity) {
        return false;
    }
    plans[*count] = (FamilyPlan){
        .family = family,
        .available = available,
    };
    *count += 1;
    return true;
}

static uint32_t family_plan_take(FamilyPlan *plans, uint32_t count, uint32_t family) {
    int found = family_plan_find(plans, count, family);
    if (found < 0) {
        return 0;
    }
    FamilyPlan *plan = &plans[found];
    if (plan->next_index < plan->request) {
        return plan->next_index++;
    }
    return 0;
}

enum : uint32_t { k_ranked_cap = 32u };

typedef struct RankedGpu {
    GpuCandidate candidate;
    uint32_t     enum_index;
    const char  *note;
} RankedGpu;

static RankedGpu g_ranked[k_ranked_cap];
static uint32_t  g_ranked_count;
static uint32_t  g_ranked_pos;
static bool      g_ranked_locked;

static void ranked_reset(void) {
    g_ranked_count = 0;
    g_ranked_pos = 0;
    g_ranked_locked = false;
}

static void ranked_push(const GpuCandidate *candidate, uint32_t enum_index, const char *note) {
    if (candidate == nullptr || g_ranked_count >= k_ranked_cap) {
        return;
    }
    for (uint32_t i = 0; i < g_ranked_count; ++i) {
        if (g_ranked[i].enum_index == enum_index) {
            return;
        }
    }
    g_ranked[g_ranked_count].candidate = *candidate;
    g_ranked[g_ranked_count].enum_index = enum_index;
    g_ranked[g_ranked_count].note = note;
    g_ranked_count += 1;
}

static bool ranked_before(const RankedGpu *a, const RankedGpu *b) {
    if (a->candidate.score != b->candidate.score) {
        return a->candidate.score > b->candidate.score;
    }
    return a->enum_index < b->enum_index;
}

static void ranked_sort_range(uint32_t begin, uint32_t end) {
    for (uint32_t i = begin + 1; i < end; ++i) {
        RankedGpu item = g_ranked[i];
        uint32_t j = i;
        while (j > begin && ranked_before(&item, &g_ranked[j - 1])) {
            g_ranked[j] = g_ranked[j - 1];
            j -= 1;
        }
        g_ranked[j] = item;
    }
}

static bool candidate_matches_env(const GpuCandidate *candidate, const char *env_gpu_match) {
    const char *vendor = get_vendor_name(candidate->properties.vendorID);
    const char *type = get_device_type_str(candidate->properties.deviceType);
    const char *name = candidate->properties.deviceName;
    return ascii_contains_ci(vendor, env_gpu_match) ||
           ascii_contains_ci(type, env_gpu_match) ||
           ascii_contains_ci(name, env_gpu_match);
}

static VulkanResult open_candidate(VulkanContext *ctx, const GpuCandidate *chosen,
                                 uint32_t enum_index, const char *note);

static const char *queue_place(uint32_t graphics_family, uint32_t graphics_index,
                               uint32_t family, uint32_t index, bool dedicated) {
    if (family != graphics_family) {
        return dedicated ? "dedicated family" : "separate family";
    }
    if (index != graphics_index) {
        return "distinct queue";
    }
    return "aliased";
}

static bool append_extension(const char **names, uint32_t *count, uint32_t capacity, const char *name) {
    for (uint32_t i = 0; i < *count; ++i) {
        if (strcmp(names[i], name) == 0) {
            return true;
        }
    }
    if (*count >= capacity) {
        return false;
    }
    names[(*count)++] = name;
    return true;
}

VulkanResult vulkan_device_create(VulkanContext *ctx) {
    if (ctx == nullptr || ctx->instance == VK_NULL_HANDLE) {
        return VULKAN_ERROR_INVALID_ARGUMENT;
    }
    uint32_t device_count = 0;
    VkResult enum_res = vkEnumeratePhysicalDevices(ctx->instance, &device_count, nullptr);
    if (enum_res != VK_SUCCESS) {
        fprintf(stderr, "[Vulkan Error] vkEnumeratePhysicalDevices failed: %s (%d)\n",
                vulkan_vkresult_to_str(enum_res), (int)enum_res);
        return vulkan_result_from_vkresult(enum_res);
    }
    if (device_count == 0) {
        fprintf(stderr, "[Vulkan Error] No physical devices found on host system.\n");
        return VULKAN_ERROR_NO_SUITABLE_GPU;
    }

    VkPhysicalDevice *devices = malloc(sizeof(*devices) * device_count);
    if (devices == nullptr) {
        fprintf(stderr, "[Vulkan Error] Out of host memory while enumerating physical devices\n");
        return VULKAN_ERROR_OUT_OF_HOST_MEMORY;
    }
    enum_res = vkEnumeratePhysicalDevices(ctx->instance, &device_count, devices);
    if (enum_res != VK_SUCCESS) {
        free(devices);
        fprintf(stderr, "[Vulkan Error] vkEnumeratePhysicalDevices failed: %s (%d)\n",
                vulkan_vkresult_to_str(enum_res), (int)enum_res);
        return vulkan_result_from_vkresult(enum_res);
    }

    GpuCandidate *candidates = calloc(device_count, sizeof(*candidates));
    if (candidates == nullptr) {
        free(devices);
        fprintf(stderr, "[Vulkan Error] Out of host memory while scoring physical devices\n");
        return VULKAN_ERROR_OUT_OF_HOST_MEMORY;
    }

    printf("[Vulkan Probe] Enumerated %u physical device(s) on host:\n", device_count);
    for (uint32_t i = 0; i < device_count; ++i) {
        candidates[i].device = devices[i];
        VulkanResult eval = evaluate_device(&candidates[i]);
        if (eval != VULKAN_SUCCESS) {
            free(candidates);
            free(devices);
            return eval;
        }
        print_candidate(i, &candidates[i]);
    }

    const char *env_gpu_index = getenv("ENGINE_GPU_INDEX");
    const char *env_gpu_match = getenv("ENGINE_GPU");
    ranked_reset();

    if (env_gpu_index != nullptr) {
        uint32_t idx = 0;
        if (!parse_gpu_index(env_gpu_index, &idx)) {
            fprintf(stderr,
                    "[Vulkan Warn] ENGINE_GPU_INDEX='%s' is not a valid index. Falling back.\n",
                    env_gpu_index);
        } else if (idx >= device_count) {
            fprintf(stderr,
                    "[Vulkan Warn] ENGINE_GPU_INDEX=%u is out of range (0..%u). Falling back.\n",
                    idx, device_count - 1);
        } else if (candidates[idx].is_disqualified) {
            fprintf(stderr,
                    "[Vulkan Warn] ENGINE_GPU_INDEX=%u requested, but device is disqualified (%s). Falling back.\n",
                    idx, candidates[idx].disqualification_reason);
        } else {
            ranked_push(&candidates[idx], idx, " [Forced by ENGINE_GPU_INDEX]");
            g_ranked_locked = true;
        }
    }

    if (!g_ranked_locked && env_gpu_match != nullptr) {
        for (uint32_t i = 0; i < device_count; ++i) {
            if (candidates[i].is_disqualified) {
                continue;
            }
            if (candidate_matches_env(&candidates[i], env_gpu_match)) {
                ranked_push(&candidates[i], i, " [Filtered by ENGINE_GPU]");
            }
        }
        ranked_sort_range(0, g_ranked_count);
    }

    if (!g_ranked_locked) {
        uint32_t matched = g_ranked_count;
        for (uint32_t i = 0; i < device_count; ++i) {
            if (!candidates[i].is_disqualified) {
                ranked_push(&candidates[i], i, "");
            }
        }
        ranked_sort_range(matched, g_ranked_count);
    }

    if (g_ranked_count == 0) {
        fprintf(stderr, "[Vulkan Error] None of the %u available GPUs satisfy engine requirements.\n",
                device_count);
        free(candidates);
        free(devices);
        ranked_reset();
        return VULKAN_ERROR_NO_SUITABLE_GPU;
    }

    free(candidates);
    free(devices);

    while (g_ranked_pos < g_ranked_count) {
        uint32_t slot = g_ranked_pos;
        g_ranked_pos += 1;
        VulkanResult opened = open_candidate(
            ctx, &g_ranked[slot].candidate, g_ranked[slot].enum_index, g_ranked[slot].note);
        if (opened == VULKAN_SUCCESS) {
            return VULKAN_SUCCESS;
        }
        vulkan_device_destroy(ctx);
        if (g_ranked_locked || g_ranked_pos >= g_ranked_count) {
            return opened;
        }
        fprintf(stderr, "[Vulkan] Logical device was not created. Trying the next GPU.\n");
    }
    return VULKAN_ERROR_NO_SUITABLE_GPU;
}

static VulkanResult open_candidate(VulkanContext *ctx, const GpuCandidate *chosen,
                                 uint32_t enum_index, const char *note) {
    GpuCandidate best = *chosen;
    printf("[Vulkan Device] Selected GPU [%u]: %s (%s, Score: %u)%s\n",
           enum_index,
           best.properties.deviceName,
           get_device_type_str(best.properties.deviceType),
           best.score,
           note != nullptr ? note : "");
    ctx->physical_device = best.device;
    ctx->queues.graphics_family_index = best.graphics_family;
    ctx->queues.compute_family_index = best.compute_family;
    ctx->queues.transfer_family_index = best.transfer_family;
    ctx->queues.has_dedicated_compute = best.has_dedicated_compute;
    ctx->queues.has_dedicated_transfer = best.has_dedicated_transfer;

    strncpy(ctx->device_info.name, best.properties.deviceName, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE - 1);
    ctx->device_info.name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE - 1] = '\0';
    ctx->device_info.type = best.properties.deviceType;
    ctx->device_info.vendor_id = best.properties.vendorID;
    ctx->device_info.device_id = best.properties.deviceID;
    ctx->device_info.driver_version = best.properties.driverVersion;
    ctx->device_info.api_version = best.properties.apiVersion;
    memcpy(ctx->device_info.pipeline_cache_uuid, best.properties.pipelineCacheUUID, VK_UUID_SIZE);
    ctx->device_info.limits = best.properties.limits;
    ctx->device_info.graphics_ts_valid_bits = best.graphics_ts_valid_bits;
    ctx->device_info.transfer_ts_valid_bits = best.transfer_ts_valid_bits;
    ctx->device_info.memory_properties = best.memory_properties;
    ctx->device_info.supports_dma_buf = best.supports_dma_buf;
    ctx->device_info.supports_drm_format_modifiers = best.supports_drm_modifiers;
    ctx->device_info.supports_external_syncobj = best.supports_syncobj;
    ctx->device_info.supports_queue_family_foreign = best.supports_queue_family_foreign;
    ctx->device_info.supports_buffer_device_address = best.supports_bda;
    ctx->device_info.supports_scalar_block_layout = best.supports_scalar_layout;
    ctx->device_info.supports_sampler_anisotropy = best.supports_anisotropy;
    ctx->device_info.supports_dynamic_rendering = best.supports_dyn_render;
    ctx->device_info.supports_synchronization2 = best.supports_sync2;
    ctx->device_info.supports_pipeline_cache_control = best.supports_pipeline_cache_control;
    ctx->device_info.supports_timeline_semaphore = best.supports_timeline;
    ctx->device_info.supports_maintenance5 = best.supports_maintenance5;
    ctx->device_info.supports_maintenance6 = best.supports_maintenance6;
    ctx->device_info.supports_maintenance4 = best.supports_maintenance4;
    ctx->device_info.supports_subgroup_size_control = best.supports_subgroup_size_control;
    ctx->device_info.supports_compute_full_subgroups =
        best.supports_subgroup_size_control && best.supports_compute_full_subgroups;
    ctx->device_info.supports_shader_integer_dot_product = best.supports_shader_integer_dot_product;
    ctx->device_info.supports_index_type_uint8 = best.supports_index_type_uint8;
    ctx->device_info.supports_dynamic_rendering_unused_attachments =
        best.supports_dynamic_rendering_unused_attachments;
    ctx->device_info.supports_shader_maximal_reconvergence = best.supports_shader_maximal_reconvergence;
    ctx->device_info.supports_shader_fma_f16 = best.supports_shader_fma_f16;
    ctx->device_info.supports_shader_fma_f32 = best.supports_shader_fma_f32;
    ctx->device_info.supports_shader_fma_f64 = best.supports_shader_fma_f64;
    ctx->device_info.supports_push_descriptors = best.supports_push_descriptors;
    ctx->device_info.supports_bindless_textures = best.supports_bindless_textures;
    ctx->device_info.supports_host_image_copy = best.supports_host_image_copy;
    ctx->device_info.supports_dynamic_rendering_local_read = best.supports_dynamic_rendering_local_read;
    ctx->device_info.min_subgroup_size = best.min_subgroup_size;
    ctx->device_info.max_subgroup_size = best.max_subgroup_size;
    ctx->device_info.max_compute_workgroup_subgroups = best.max_compute_workgroup_subgroups;
    ctx->device_info.required_subgroup_size_stages = best.required_subgroup_size_stages;
    ctx->device_info.max_push_descriptors = best.max_push_descriptors;
    ctx->device_info.local_read_depth_stencil = best.local_read_depth_stencil;
    ctx->device_info.local_read_multisampled = best.local_read_multisampled;
    ctx->device_info.host_image_copy_identical_mem_reqs = best.host_image_copy_identical_mem_reqs;
    ctx->device_info.host_copy_dst_shader_read_only = best.host_copy_dst_shader_read_only;
    ctx->device_info.host_copy_dst_transfer_src = best.host_copy_dst_transfer_src;
    ctx->device_info.host_copy_dst_transfer_dst = best.host_copy_dst_transfer_dst;
    ctx->device_info.host_copy_dst_general = best.host_copy_dst_general;
    ctx->device_info.supports_storage_write_without_format = best.supports_storage_write_without_format;
    ctx->device_info.supports_shader_int16 = best.supports_shader_int16;
    ctx->device_info.supports_shader_int64 = best.supports_shader_int64;
    ctx->device_info.supports_storage_buffer_16bit = best.supports_storage_buffer_16bit;
    ctx->device_info.supports_shader_float16 = best.supports_shader_float16;
    ctx->device_info.supports_shader_expect_assume = best.supports_shader_expect_assume;
    ctx->device_info.supports_shader_float_controls2 = best.supports_shader_float_controls2;
    ctx->device_info.supports_shader_subgroup_rotate = best.supports_shader_subgroup_rotate;
    ctx->device_info.supports_shader_subgroup_rotate_clustered =
        best.supports_shader_subgroup_rotate_clustered;
    ctx->device_info.supports_shader_demote = best.supports_shader_demote;
    ctx->device_info.supports_shader_draw_parameters = best.supports_shader_draw_parameters;
    ctx->device_info.supports_multi_draw_indirect = best.supports_multi_draw_indirect;
    ctx->device_info.supports_draw_indirect_count = best.supports_draw_indirect_count;
    ctx->device_info.supports_draw_indirect_first_instance = best.supports_draw_indirect_first_instance;
    ctx->device_info.supports_acceleration_structure = best.supports_acceleration_structure;
    ctx->device_info.supports_ray_query = best.supports_ray_query;
    ctx->device_info.supports_host_query_reset = best.supports_host_query_reset;
    ctx->device_info.supports_memory_budget = best.supports_memory_budget;
    ctx->device_info.supports_memory_priority = best.supports_memory_priority;
    ctx->device_info.supports_pageable_device_memory = best.supports_pageable_device_memory;
    ctx->device_info.supports_unified_image_layouts = best.supports_unified_image_layouts;
    ctx->device_info.supports_device_fault = best.supports_device_fault;
    ctx->device_info.supports_device_fault_vendor_binary = best.supports_device_fault_vendor_binary;
    ctx->device_info.has_drm_primary_node = best.has_drm_primary;
    ctx->device_info.has_drm_render_node = best.has_drm_render;
    ctx->device_info.drm_primary_major = best.drm_primary_major;
    ctx->device_info.drm_primary_minor = best.drm_primary_minor;
    ctx->device_info.drm_render_major = best.drm_render_major;
    ctx->device_info.drm_render_minor = best.drm_render_minor;

    bool uma_hw = best.is_true_uma ||
                  best.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    VulkanExecutionProfile profile = uma_hw
        ? VULKAN_PROFILE_UMA_IGPU
        : VULKAN_PROFILE_DISCRETE_DIRECT;
    bool profile_locked = false;
    const char *env_prof = getenv("ENGINE_GPU_PROFILE");
    if (env_prof != nullptr && env_prof[0] != '\0' && !ascii_contains_ci(env_prof, "auto")) {
        if (ascii_contains_ci(env_prof, "uma") || ascii_contains_ci(env_prof, "igpu")) {
            profile = VULKAN_PROFILE_UMA_IGPU;
            profile_locked = true;
        } else if (ascii_contains_ci(env_prof, "hybrid") || ascii_contains_ci(env_prof, "prime")) {
            profile = VULKAN_PROFILE_HYBRID_MUXLESS;
            profile_locked = true;
        } else if (ascii_contains_ci(env_prof, "discrete") || ascii_contains_ci(env_prof, "dgpu")) {
            profile = VULKAN_PROFILE_DISCRETE_DIRECT;
            profile_locked = true;
        }
    }
    ctx->device_info.execution_profile = profile;
    ctx->device_info.profile_locked    = profile_locked;
    ctx->device_info.is_true_uma       = best.is_true_uma && (profile == VULKAN_PROFILE_UMA_IGPU);
    ctx->device_info.has_uma_cached    = best.has_uma_cached;
    if (profile == VULKAN_PROFILE_UMA_IGPU) {
        ctx->device_info.recommended_msaa          = 2u;
        ctx->device_info.recommended_bda_slab_mib  = 40u;
        ctx->device_info.recommended_terrain_slots = 96u;
    } else if (profile == VULKAN_PROFILE_HYBRID_MUXLESS) {
        ctx->device_info.recommended_msaa          = 4u;
        ctx->device_info.recommended_bda_slab_mib  = 64u;
        ctx->device_info.recommended_terrain_slots = 256u;
    } else {
        ctx->device_info.recommended_msaa          = 4u;
        ctx->device_info.recommended_bda_slab_mib  = 64u;
        ctx->device_info.recommended_terrain_slots = 341u;
    }

    FamilyPlan plans[3] = {0};
    uint32_t plan_count = 0;
    if (!family_plan_note(plans, &plan_count, 3, best.graphics_family, best.graphics_queue_count) ||
        !family_plan_note(plans, &plan_count, 3, best.compute_family, best.compute_queue_count) ||
        !family_plan_note(plans, &plan_count, 3, best.transfer_family, best.transfer_queue_count)) {
        return VULKAN_ERROR_QUEUE_NOT_FOUND;
    }

    const uint32_t role_families[3] = {
        best.graphics_family,
        best.compute_family,
        best.transfer_family,
    };
    for (uint32_t i = 0; i < 3; ++i) {
        int slot = family_plan_find(plans, plan_count, role_families[i]);
        if (slot >= 0) {
            plans[slot].request += 1;
        }
    }
    for (uint32_t i = 0; i < plan_count; ++i) {
        if (plans[i].available == 0 || plans[i].request == 0) {
            return VULKAN_ERROR_QUEUE_NOT_FOUND;
        }
        if (plans[i].request > plans[i].available) {
            plans[i].request = plans[i].available;
        }
    }

    // One priority per role. A family is asked for at most three queues.
    const float queue_priorities[3] = {1.0f, 1.0f, 1.0f};
    VkDeviceQueueCreateInfo queue_create_infos[3];
    for (uint32_t i = 0; i < plan_count; ++i) {
        queue_create_infos[i] = (VkDeviceQueueCreateInfo){
            .sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .pNext            = nullptr,
            .flags            = 0,
            .queueFamilyIndex = plans[i].family,
            .queueCount       = plans[i].request,
            .pQueuePriorities = queue_priorities,
        };
    }

    const char *device_extensions[32] = {0};
    uint32_t device_extension_count = 0;
    for (size_t i = 0; i < sizeof k_required_device_extensions / sizeof k_required_device_extensions[0]; ++i) {
        if (!append_extension(device_extensions, &device_extension_count, 32, k_required_device_extensions[i])) {
            return VULKAN_ERROR_INITIALIZATION_FAILED;
        }
    }
    if (best.supports_ray_query && best.supports_acceleration_structure) {
        (void)append_extension(device_extensions, &device_extension_count, 32,
                               VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
        (void)append_extension(device_extensions, &device_extension_count, 32,
                               VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        (void)append_extension(device_extensions, &device_extension_count, 32,
                               VK_KHR_RAY_QUERY_EXTENSION_NAME);
    }
    if (best.supports_memory_budget) {
        (void)append_extension(device_extensions, &device_extension_count, 32,
                               VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    }
    if (best.supports_memory_priority) {
        (void)append_extension(device_extensions, &device_extension_count, 32,
                               VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME);
    }
    if (best.supports_pageable_device_memory) {
        (void)append_extension(device_extensions, &device_extension_count, 32,
                               VK_EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION_NAME);
    }
    if (best.supports_unified_image_layouts) {
        (void)append_extension(device_extensions, &device_extension_count, 32,
                               VK_KHR_UNIFIED_IMAGE_LAYOUTS_EXTENSION_NAME);
    }
    if (best.supports_device_fault) {
        (void)append_extension(device_extensions, &device_extension_count, 32,
                               VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
    }
    if (best.supports_dynamic_rendering_unused_attachments) {
        (void)append_extension(device_extensions, &device_extension_count, 32,
                               VK_EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_EXTENSION_NAME);
    }
    if (best.supports_shader_maximal_reconvergence) {
        (void)append_extension(device_extensions, &device_extension_count, 32,
                               VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME);
    }
    const bool enable_fma = best.supports_shader_fma_f16 ||
                            best.supports_shader_fma_f32 ||
                            best.supports_shader_fma_f64;
    if (enable_fma) {
        (void)append_extension(device_extensions, &device_extension_count, 32,
                               VK_KHR_SHADER_FMA_EXTENSION_NAME);
    }

    VkPhysicalDeviceFaultFeaturesEXT fault_feat = {
        .sType                   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT,
        .pNext                   = nullptr,
        .deviceFault             = VK_TRUE,
        .deviceFaultVendorBinary = best.supports_device_fault_vendor_binary ? VK_TRUE : VK_FALSE,
    };
    void *ext_chain = best.supports_device_fault ? (void *)&fault_feat : nullptr;

    VkPhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT unused_att_feat = {
        .sType                             = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_FEATURES_EXT,
        .pNext                             = nullptr,
        .dynamicRenderingUnusedAttachments = VK_TRUE,
    };
    if (best.supports_dynamic_rendering_unused_attachments) {
        unused_att_feat.pNext = ext_chain;
        ext_chain             = &unused_att_feat;
    }

    VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR maxrec_feat = {
        .sType                      = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR,
        .pNext                      = nullptr,
        .shaderMaximalReconvergence = VK_TRUE,
    };
    if (best.supports_shader_maximal_reconvergence) {
        maxrec_feat.pNext = ext_chain;
        ext_chain         = &maxrec_feat;
    }

    VkPhysicalDeviceShaderFmaFeaturesKHR fma_feat = {
        .sType            = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FMA_FEATURES_KHR,
        .pNext            = nullptr,
        .shaderFmaFloat16 = best.supports_shader_fma_f16 ? VK_TRUE : VK_FALSE,
        .shaderFmaFloat32 = best.supports_shader_fma_f32 ? VK_TRUE : VK_FALSE,
        .shaderFmaFloat64 = best.supports_shader_fma_f64 ? VK_TRUE : VK_FALSE,
    };
    if (enable_fma) {
        fma_feat.pNext = ext_chain;
        ext_chain      = &fma_feat;
    }

    VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR uil_feat = {
        .sType               = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFIED_IMAGE_LAYOUTS_FEATURES_KHR,
        .pNext               = nullptr,
        .unifiedImageLayouts = VK_TRUE,
    };
    if (best.supports_unified_image_layouts) {
        uil_feat.pNext = ext_chain;
        ext_chain      = &uil_feat;
    }

    VkPhysicalDevicePageableDeviceLocalMemoryFeaturesEXT page_feat = {
        .sType                     = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT,
        .pNext                     = nullptr,
        .pageableDeviceLocalMemory = VK_TRUE,
    };
    if (best.supports_pageable_device_memory) {
        page_feat.pNext = ext_chain;
        ext_chain       = &page_feat;
    }

    VkPhysicalDeviceMemoryPriorityFeaturesEXT prio_feat = {
        .sType          = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT,
        .pNext          = nullptr,
        .memoryPriority = VK_TRUE,
    };
    if (best.supports_memory_priority) {
        prio_feat.pNext = ext_chain;
        ext_chain       = &prio_feat;
    }

    VkPhysicalDeviceRayQueryFeaturesKHR rq_feat = {
        .sType    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
        .pNext    = ext_chain,
        .rayQuery = VK_TRUE,
    };
    VkPhysicalDeviceAccelerationStructureFeaturesKHR as_feat = {
        .sType                 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
        .pNext                 = &rq_feat,
        .accelerationStructure = VK_TRUE,
    };
    if (best.supports_ray_query && best.supports_acceleration_structure) {
        ext_chain = &as_feat;
    }
    VkPhysicalDeviceVulkan14Features feat14 = {
        .sType                     = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES,
        .pNext                     = ext_chain,
        .maintenance5                  = VK_TRUE,
        .maintenance6                  = VK_TRUE,
        .indexTypeUint8                = best.supports_index_type_uint8 ? VK_TRUE : VK_FALSE,
        .shaderSubgroupRotate          = best.supports_shader_subgroup_rotate ? VK_TRUE : VK_FALSE,
        .shaderSubgroupRotateClustered =
            (best.supports_shader_subgroup_rotate && best.supports_shader_subgroup_rotate_clustered)
                ? VK_TRUE
                : VK_FALSE,
        .shaderFloatControls2          = best.supports_shader_float_controls2 ? VK_TRUE : VK_FALSE,
        .shaderExpectAssume            = best.supports_shader_expect_assume ? VK_TRUE : VK_FALSE,
        .pushDescriptor                = best.supports_push_descriptors ? VK_TRUE : VK_FALSE,
        .hostImageCopy                 = best.supports_host_image_copy ? VK_TRUE : VK_FALSE,
        .dynamicRenderingLocalRead     = best.supports_dynamic_rendering_local_read ? VK_TRUE : VK_FALSE,
    };
    VkPhysicalDeviceVulkan13Features feat13 = {
        .sType                          = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext                          = &feat14,
        .dynamicRendering               = VK_TRUE,
        .synchronization2               = VK_TRUE,
        .pipelineCreationCacheControl   = best.supports_pipeline_cache_control ? VK_TRUE : VK_FALSE,
        .shaderDemoteToHelperInvocation = best.supports_shader_demote ? VK_TRUE : VK_FALSE,
        .subgroupSizeControl            = best.supports_subgroup_size_control ? VK_TRUE : VK_FALSE,
        .computeFullSubgroups           =
            (best.supports_subgroup_size_control && best.supports_compute_full_subgroups)
                ? VK_TRUE
                : VK_FALSE,
        .shaderIntegerDotProduct        = best.supports_shader_integer_dot_product ? VK_TRUE : VK_FALSE,
        .maintenance4                   = best.supports_maintenance4 ? VK_TRUE : VK_FALSE,
    };
    VkPhysicalDeviceVulkan12Features feat12 = {
        .sType                        = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext                        = &feat13,
        .drawIndirectCount            = best.supports_draw_indirect_count ? VK_TRUE : VK_FALSE,
        .storageBuffer8BitAccess      = best.supports_storage_buffer_8bit ? VK_TRUE : VK_FALSE,
        .shaderFloat16                = VK_TRUE,
        .shaderInt8                   = best.supports_shader_int8 ? VK_TRUE : VK_FALSE,
        .descriptorIndexing           = best.supports_bindless_textures ? VK_TRUE : VK_FALSE,
        .shaderSampledImageArrayNonUniformIndexing =
            best.supports_bindless_textures ? VK_TRUE : VK_FALSE,
        .descriptorBindingSampledImageUpdateAfterBind =
            best.supports_bindless_textures ? VK_TRUE : VK_FALSE,
        .descriptorBindingPartiallyBound = best.supports_bindless_textures ? VK_TRUE : VK_FALSE,
        .runtimeDescriptorArray       = best.supports_bindless_textures ? VK_TRUE : VK_FALSE,
        .scalarBlockLayout            = VK_TRUE,
        .hostQueryReset               = best.supports_host_query_reset ? VK_TRUE : VK_FALSE,
        .timelineSemaphore            = VK_TRUE,
        .bufferDeviceAddress          = VK_TRUE,
        .vulkanMemoryModel            = best.supports_vulkan_memory_model ? VK_TRUE : VK_FALSE,
        .vulkanMemoryModelDeviceScope =
            (best.supports_vulkan_memory_model && best.supports_vulkan_memory_model_device_scope)
                ? VK_TRUE
                : VK_FALSE,
    };
    VkPhysicalDeviceVulkan11Features feat11 = {
        .sType                     = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext                     = &feat12,
        .storageBuffer16BitAccess  = VK_TRUE,
        .shaderDrawParameters      = best.supports_shader_draw_parameters ? VK_TRUE : VK_FALSE,
    };
    VkPhysicalDeviceFeatures2 features2 = {
        .sType    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext    = &feat11,
        .features = {
            .multiDrawIndirect              = best.supports_multi_draw_indirect ? VK_TRUE : VK_FALSE,
            .drawIndirectFirstInstance      = best.supports_draw_indirect_first_instance ? VK_TRUE : VK_FALSE,
            .samplerAnisotropy              = best.supports_anisotropy ? VK_TRUE : VK_FALSE,
            .vertexPipelineStoresAndAtomics = best.supports_vertex_stores_atomics ? VK_TRUE : VK_FALSE,
            .fragmentStoresAndAtomics             = best.supports_fragment_stores_atomics ? VK_TRUE : VK_FALSE,
            .shaderStorageImageWriteWithoutFormat = best.supports_storage_write_without_format ? VK_TRUE : VK_FALSE,
            .shaderInt16                    = VK_TRUE,
            .shaderInt64                    = VK_TRUE,
        },
    };

    VkDeviceCreateInfo device_create_info = {
        .sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext                   = &features2,
        .flags                   = 0,
        .queueCreateInfoCount    = plan_count,
        .pQueueCreateInfos       = queue_create_infos,
        .enabledLayerCount       = 0,
        .ppEnabledLayerNames     = nullptr,
        .enabledExtensionCount   = device_extension_count,
        .ppEnabledExtensionNames = device_extensions,
        .pEnabledFeatures        = nullptr,
    };

    VkResult dev_res = vkCreateDevice(ctx->physical_device, &device_create_info, nullptr, &ctx->device);
    if (dev_res != VK_SUCCESS) {
        fprintf(stderr, "[Vulkan Error] vkCreateDevice failed for '%s': %s (%d)\n",
                ctx->device_info.name, vulkan_vkresult_to_str(dev_res), (int)dev_res);
        ctx->device = VK_NULL_HANDLE;
        if (dev_res == VK_ERROR_FEATURE_NOT_PRESENT) {
            return VULKAN_ERROR_REQUIRED_FEATURE_MISSING;
        }
        if (dev_res == VK_ERROR_EXTENSION_NOT_PRESENT) {
            return VULKAN_ERROR_REQUIRED_EXTENSION_MISSING;
        }
        VulkanResult mapped = vulkan_result_from_vkresult(dev_res);
        return mapped == VULKAN_ERROR_UNKNOWN ? VULKAN_ERROR_DEVICE_CREATION_FAILED : mapped;
    }

    ctx->queues.graphics_queue_index = family_plan_take(plans, plan_count, best.graphics_family);
    ctx->queues.compute_queue_index = family_plan_take(plans, plan_count, best.compute_family);
    ctx->queues.transfer_queue_index = family_plan_take(plans, plan_count, best.transfer_family);
    ctx->queues.submission_aliased =
        (ctx->queues.graphics_family_index == ctx->queues.compute_family_index &&
          ctx->queues.graphics_queue_index == ctx->queues.compute_queue_index) ||
        (ctx->queues.graphics_family_index == ctx->queues.transfer_family_index &&
          ctx->queues.graphics_queue_index == ctx->queues.transfer_queue_index) ||
        (ctx->queues.compute_family_index == ctx->queues.transfer_family_index &&
          ctx->queues.compute_queue_index == ctx->queues.transfer_queue_index);

    vkGetDeviceQueue(ctx->device, ctx->queues.graphics_family_index,
                     ctx->queues.graphics_queue_index, &ctx->queues.graphics_queue);
    vkGetDeviceQueue(ctx->device, ctx->queues.compute_family_index,
                     ctx->queues.compute_queue_index, &ctx->queues.compute_queue);
    vkGetDeviceQueue(ctx->device, ctx->queues.transfer_family_index,
                     ctx->queues.transfer_queue_index, &ctx->queues.transfer_queue);

    vulkan_name_object(ctx, VK_OBJECT_TYPE_DEVICE, (uint64_t)ctx->device, "Engine:LogicalDevice");
    vulkan_name_object(ctx, VK_OBJECT_TYPE_QUEUE, (uint64_t)ctx->queues.graphics_queue, "Engine:GraphicsQueue");
    if (ctx->queues.compute_queue != ctx->queues.graphics_queue) {
        vulkan_name_object(ctx, VK_OBJECT_TYPE_QUEUE, (uint64_t)ctx->queues.compute_queue, "Engine:ComputeQueue");
    }
    if (ctx->queues.transfer_queue != ctx->queues.graphics_queue &&
        ctx->queues.transfer_queue != ctx->queues.compute_queue) {
        vulkan_name_object(ctx, VK_OBJECT_TYPE_QUEUE, (uint64_t)ctx->queues.transfer_queue, "Engine:TransferQueue");
    }

    ctx->dispatch.vkGetMemoryFdKHR =
        (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(ctx->device, "vkGetMemoryFdKHR");
    ctx->dispatch.vkGetMemoryFdPropertiesKHR =
        (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(ctx->device, "vkGetMemoryFdPropertiesKHR");
    ctx->dispatch.vkGetImageDrmFormatModifierPropertiesEXT =
        (PFN_vkGetImageDrmFormatModifierPropertiesEXT)vkGetDeviceProcAddr(
            ctx->device, "vkGetImageDrmFormatModifierPropertiesEXT");
    ctx->dispatch.vkGetSemaphoreFdKHR =
        (PFN_vkGetSemaphoreFdKHR)vkGetDeviceProcAddr(ctx->device, "vkGetSemaphoreFdKHR");
    ctx->dispatch.vkImportSemaphoreFdKHR =
        (PFN_vkImportSemaphoreFdKHR)vkGetDeviceProcAddr(ctx->device, "vkImportSemaphoreFdKHR");
    if (ctx->device_info.supports_device_fault) {
        ctx->dispatch.vkGetDeviceFaultInfoEXT =
            (PFN_vkGetDeviceFaultInfoEXT)vkGetDeviceProcAddr(ctx->device, "vkGetDeviceFaultInfoEXT");
    }
    if (ctx->device_info.supports_pageable_device_memory) {
        ctx->dispatch.vkSetDeviceMemoryPriorityEXT =
            (PFN_vkSetDeviceMemoryPriorityEXT)vkGetDeviceProcAddr(
                ctx->device, "vkSetDeviceMemoryPriorityEXT");
    }
    if (ctx->device_info.supports_host_image_copy) {
        ctx->dispatch.vkTransitionImageLayout =
            (PFN_vkTransitionImageLayout)vkGetDeviceProcAddr(ctx->device, "vkTransitionImageLayout");
        if (ctx->dispatch.vkTransitionImageLayout == nullptr) {
            ctx->dispatch.vkTransitionImageLayout =
                (PFN_vkTransitionImageLayout)vkGetDeviceProcAddr(
                    ctx->device, "vkTransitionImageLayoutEXT");
        }
        ctx->dispatch.vkCopyMemoryToImage =
            (PFN_vkCopyMemoryToImage)vkGetDeviceProcAddr(ctx->device, "vkCopyMemoryToImage");
        if (ctx->dispatch.vkCopyMemoryToImage == nullptr) {
            ctx->dispatch.vkCopyMemoryToImage =
                (PFN_vkCopyMemoryToImage)vkGetDeviceProcAddr(
                    ctx->device, "vkCopyMemoryToImageEXT");
        }
    }
    if (ctx->device_info.supports_push_descriptors) {
        ctx->dispatch.vkCmdPushDescriptorSet2 =
            (PFN_vkCmdPushDescriptorSet2)vkGetDeviceProcAddr(ctx->device, "vkCmdPushDescriptorSet2");
        if (ctx->dispatch.vkCmdPushDescriptorSet2 == nullptr) {
            ctx->dispatch.vkCmdPushDescriptorSet2 =
                (PFN_vkCmdPushDescriptorSet2)vkGetDeviceProcAddr(
                    ctx->device, "vkCmdPushDescriptorSet2KHR");
        }
        ctx->dispatch.vkCmdPushDescriptorSet =
            (PFN_vkCmdPushDescriptorSet)vkGetDeviceProcAddr(ctx->device, "vkCmdPushDescriptorSet");
        if (ctx->dispatch.vkCmdPushDescriptorSet == nullptr) {
            ctx->dispatch.vkCmdPushDescriptorSet =
                (PFN_vkCmdPushDescriptorSet)vkGetDeviceProcAddr(
                    ctx->device, "vkCmdPushDescriptorSetKHR");
        }
    }
    ctx->dispatch.vkCmdBindDescriptorSets2 =
        (PFN_vkCmdBindDescriptorSets2)vkGetDeviceProcAddr(ctx->device, "vkCmdBindDescriptorSets2");
    if (ctx->dispatch.vkCmdBindDescriptorSets2 == nullptr) {
        ctx->dispatch.vkCmdBindDescriptorSets2 =
            (PFN_vkCmdBindDescriptorSets2)vkGetDeviceProcAddr(
                ctx->device, "vkCmdBindDescriptorSets2KHR");
    }
    if (ctx->device_info.supports_dynamic_rendering_local_read) {
        ctx->dispatch.vkCmdSetRenderingAttachmentLocations =
            (PFN_vkCmdSetRenderingAttachmentLocations)vkGetDeviceProcAddr(
                ctx->device, "vkCmdSetRenderingAttachmentLocations");
        if (ctx->dispatch.vkCmdSetRenderingAttachmentLocations == nullptr) {
            ctx->dispatch.vkCmdSetRenderingAttachmentLocations =
                (PFN_vkCmdSetRenderingAttachmentLocations)vkGetDeviceProcAddr(
                    ctx->device, "vkCmdSetRenderingAttachmentLocationsKHR");
        }
        ctx->dispatch.vkCmdSetRenderingInputAttachmentIndices =
            (PFN_vkCmdSetRenderingInputAttachmentIndices)vkGetDeviceProcAddr(
                ctx->device, "vkCmdSetRenderingInputAttachmentIndices");
        if (ctx->dispatch.vkCmdSetRenderingInputAttachmentIndices == nullptr) {
            ctx->dispatch.vkCmdSetRenderingInputAttachmentIndices =
                (PFN_vkCmdSetRenderingInputAttachmentIndices)vkGetDeviceProcAddr(
                    ctx->device, "vkCmdSetRenderingInputAttachmentIndicesKHR");
        }
    }

    if (ctx->dispatch.vkGetMemoryFdKHR == nullptr ||
        ctx->dispatch.vkGetImageDrmFormatModifierPropertiesEXT == nullptr ||
        ctx->dispatch.vkGetSemaphoreFdKHR == nullptr ||
        ctx->dispatch.vkImportSemaphoreFdKHR == nullptr) {
        fprintf(stderr,
                "[Vulkan Error] Required device extension dispatch pointers resolved to null\n");
        vulkan_device_destroy(ctx);
        return VULKAN_ERROR_FUNCTION_POINTER_MISSING;
    }

    vulkan_pipe_cache_open(ctx);
    return VULKAN_SUCCESS;
}

void vulkan_device_destroy(VulkanContext *ctx) {
    if (ctx == nullptr || ctx->device == VK_NULL_HANDLE) {
        return;
    }
    vkDeviceWaitIdle(ctx->device);
    bda_system_shutdown(ctx);
    if (ctx->cmd_pool != VK_NULL_HANDLE ||
        ctx->compute_cmd_pool != VK_NULL_HANDLE ||
        ctx->transfer_cmd_pool != VK_NULL_HANDLE) {
        vulkan_command_pool_destroy(ctx);
    }
    vulkan_pipe_cache_close(ctx);
    vkDestroyDevice(ctx->device, nullptr);
    ctx->device = VK_NULL_HANDLE;
    ctx->queues.graphics_queue = VK_NULL_HANDLE;
    ctx->queues.compute_queue = VK_NULL_HANDLE;
    ctx->queues.transfer_queue = VK_NULL_HANDLE;
    ctx->queues.graphics_queue_index = 0;
    ctx->queues.compute_queue_index = 0;
    ctx->queues.transfer_queue_index = 0;
    ctx->queues.submission_aliased = false;

    ctx->dispatch.vkGetMemoryFdKHR = nullptr;
    ctx->dispatch.vkGetMemoryFdPropertiesKHR = nullptr;
    ctx->dispatch.vkGetImageDrmFormatModifierPropertiesEXT = nullptr;
    ctx->dispatch.vkGetSemaphoreFdKHR = nullptr;
    ctx->dispatch.vkImportSemaphoreFdKHR = nullptr;
    ctx->dispatch.vkGetDeviceFaultInfoEXT = nullptr;
    ctx->dispatch.vkSetDeviceMemoryPriorityEXT = nullptr;
    vulkan_timeline_invalidate(ctx, VK_NULL_HANDLE);
    ctx->dispatch.vkCmdPushDescriptorSet = nullptr;
    ctx->dispatch.vkCmdPushDescriptorSet2 = nullptr;
    ctx->dispatch.vkTransitionImageLayout = nullptr;
    ctx->dispatch.vkCopyMemoryToImage = nullptr;
    ctx->dispatch.vkCmdBindDescriptorSets2 = nullptr;
    ctx->dispatch.vkCmdSetRenderingAttachmentLocations = nullptr;
    ctx->dispatch.vkCmdSetRenderingInputAttachmentIndices = nullptr;
}

void vulkan_device_log(const VulkanContext *ctx) {
    if (ctx == nullptr || ctx->device == VK_NULL_HANDLE) {
        return;
    }
    char driver_version[64];
    vulkan_format_driver_version(ctx->device_info.vendor_id, ctx->device_info.driver_version,
                                 driver_version, sizeof driver_version);
    printf("[Vulkan] Hardware: %s (Driver v%s, API v%u.%u.%u)\n",
           ctx->device_info.name,
           driver_version,
           VK_API_VERSION_MAJOR(ctx->device_info.api_version),
           VK_API_VERSION_MINOR(ctx->device_info.api_version),
           VK_API_VERSION_PATCH(ctx->device_info.api_version));
    printf("[Vulkan] Execution Profile: %s | TrueUMA=%s (LLC-Cached=%s) | Defaults: MSAA=%ux, BDA-Slab=%uMiB, TerrainWindow=%u slots\n",
           vulkan_profile_to_str(ctx->device_info.execution_profile),
           ctx->device_info.is_true_uma ? "yes" : "no",
           ctx->device_info.has_uma_cached ? "yes" : "no",
           ctx->device_info.recommended_msaa,
           ctx->device_info.recommended_bda_slab_mib,
           ctx->device_info.recommended_terrain_slots);

    printf("[Vulkan] Queues: Graphics=family %u index %u, Compute=family %u index %u (%s), Transfer=family %u index %u (%s)\n",
           ctx->queues.graphics_family_index,
           ctx->queues.graphics_queue_index,
           ctx->queues.compute_family_index,
           ctx->queues.compute_queue_index,
           queue_place(ctx->queues.graphics_family_index, ctx->queues.graphics_queue_index,
                       ctx->queues.compute_family_index, ctx->queues.compute_queue_index,
                       ctx->queues.has_dedicated_compute),
           ctx->queues.transfer_family_index,
           ctx->queues.transfer_queue_index,
           queue_place(ctx->queues.graphics_family_index, ctx->queues.graphics_queue_index,
                       ctx->queues.transfer_family_index, ctx->queues.transfer_queue_index,
                       ctx->queues.has_dedicated_transfer));

    if (ctx->queues.submission_aliased) {
        fflush(stdout);
        fprintf(stderr,
                "[Vulkan Warn] Two roles share one VkQueue. Concurrent submits on those roles must be externally synchronized.\n");
    }

    printf("[Vulkan] Shader 1.4: ExpectAssume=%s, FloatControls2=%s, SubgroupRotate=%s, RotateClustered=%s, Demote=%s, DrawParams=%s, SubgroupCtrl=%s(%u..%u), FullSubgroups=%s, DP4A=%s, MaxReconv=%s, FMA=%s, Uint8Idx=%s, UnusedAtt=%s\n",
           ctx->device_info.supports_shader_expect_assume ? "yes" : "no",
           ctx->device_info.supports_shader_float_controls2 ? "yes" : "no",
           ctx->device_info.supports_shader_subgroup_rotate ? "yes" : "no",
           ctx->device_info.supports_shader_subgroup_rotate_clustered ? "yes" : "no",
           ctx->device_info.supports_shader_demote ? "yes" : "no",
           ctx->device_info.supports_shader_draw_parameters ? "yes" : "no",
           ctx->device_info.supports_subgroup_size_control ? "yes" : "no",
           ctx->device_info.min_subgroup_size,
           ctx->device_info.max_subgroup_size,
           ctx->device_info.supports_compute_full_subgroups ? "yes" : "no",
           ctx->device_info.supports_shader_integer_dot_product ? "yes" : "no",
           ctx->device_info.supports_shader_maximal_reconvergence ? "yes" : "no",
           (ctx->device_info.supports_shader_fma_f32 || ctx->device_info.supports_shader_fma_f16) ? "yes" : "no",
           ctx->device_info.supports_index_type_uint8 ? "yes" : "no",
           ctx->device_info.supports_dynamic_rendering_unused_attachments ? "yes" : "no");
    printf("[Vulkan] Capabilities: DMA-BUF=%s, DRM-Modifiers=%s, ForeignQueue=%s, Syncobj=%s, BDA=%s, ScalarLayout=%s, Anisotropy=%s, DynRender=%s, LocalRead=%s, Sync2=%s, Timeline=%s, Maint5=%s, Maint6=%s, PushDesc=%s, Bindless=%s, HostImageCopy=%s, MultiDrawIndirect=%s, DrawIndirectCount=%s, RayQuery=%s, Int16=%s, Int64=%s, Storage16=%s, Float16=%s\n",
           ctx->device_info.supports_dma_buf ? "yes" : "no",
           ctx->device_info.supports_drm_format_modifiers ? "yes" : "no",
           ctx->device_info.supports_queue_family_foreign ? "yes" : "no",
           ctx->device_info.supports_external_syncobj ? "yes" : "no",
           ctx->device_info.supports_buffer_device_address ? "yes" : "no",
           ctx->device_info.supports_scalar_block_layout ? "yes" : "no",
           ctx->device_info.supports_sampler_anisotropy ? "yes" : "no",
           ctx->device_info.supports_dynamic_rendering ? "yes" : "no",
           ctx->device_info.supports_dynamic_rendering_local_read ? "yes" : "no",
           ctx->device_info.supports_synchronization2 ? "yes" : "no",
           ctx->device_info.supports_timeline_semaphore ? "yes" : "no",
           ctx->device_info.supports_maintenance5 ? "yes" : "no",
           ctx->device_info.supports_maintenance6 ? "yes" : "no",
           ctx->device_info.supports_push_descriptors ? "yes" : "no",
           ctx->device_info.supports_bindless_textures ? "yes" : "no",
           ctx->device_info.supports_host_image_copy ? "yes" : "no",
           ctx->device_info.supports_multi_draw_indirect ? "yes" : "no",
           ctx->device_info.supports_draw_indirect_count ? "yes" : "no",
           ctx->device_info.supports_ray_query ? "yes" : "no",
           ctx->device_info.supports_shader_int16 ? "yes" : "no",
           ctx->device_info.supports_shader_int64 ? "yes" : "no",
           ctx->device_info.supports_storage_buffer_16bit ? "yes" : "no",
           ctx->device_info.supports_shader_float16 ? "yes" : "no");

    printf("[Vulkan] Telemetry & Residency: HostQueryReset=%s, MemoryBudget=%s, MemoryPriority=%s, PageableVRAM=%s, UnifiedLayouts=%s, DeviceFault=%s\n",
           ctx->device_info.supports_host_query_reset ? "yes" : "no",
           ctx->device_info.supports_memory_budget ? "yes" : "no",
           ctx->device_info.supports_memory_priority ? "yes" : "no",
           ctx->device_info.supports_pageable_device_memory ? "yes" : "no",
           ctx->device_info.supports_unified_image_layouts ? "yes" : "no",
           ctx->device_info.supports_device_fault ? "yes" : "no");

    if (ctx->device_info.has_drm_render_node || ctx->device_info.has_drm_primary_node) {
        printf("[Vulkan] DRM Device Nodes: Primary=%s (%lld:%lld), Render=%s (%lld:%lld)\n",
               ctx->device_info.has_drm_primary_node ? "yes" : "no",
               (long long)ctx->device_info.drm_primary_major,
               (long long)ctx->device_info.drm_primary_minor,
               ctx->device_info.has_drm_render_node ? "yes" : "no",
               (long long)ctx->device_info.drm_render_major,
               (long long)ctx->device_info.drm_render_minor);
    }
}

void vulkan_report_device_fault(const VulkanContext *ctx, const char *where) {
    if (ctx == nullptr || ctx->device == VK_NULL_HANDLE) {
        return;
    }
    fprintf(stderr, "[Vulkan Fault] VK_ERROR_DEVICE_LOST at %s on '%s'\n",
            where != nullptr ? where : "unknown", ctx->device_info.name);
    BdaStats bda = {0};
    bda_get_stats(&bda);
    fprintf(stderr,
            "[Vulkan Fault] BDA Telemetry: dev=%llu/%llu MiB (%u slabs), stg=%llu/%llu MiB (%u slabs), "
            "standalone=%llu KiB (%u bufs), vkAllocs=%u, heapUsage=%llu/%llu MiB\n",
            (unsigned long long)(bda.device_allocated / (1024ull * 1024ull)),
            (unsigned long long)(bda.device_capacity / (1024ull * 1024ull)),
            bda.device_blocks,
            (unsigned long long)(bda.staging_allocated / (1024ull * 1024ull)),
            (unsigned long long)(bda.staging_capacity / (1024ull * 1024ull)),
            bda.staging_blocks,
            (unsigned long long)(bda.standalone_allocated / 1024ull),
            bda.standalone_blocks,
            bda.vk_alloc_count,
            (unsigned long long)(bda.device_heap_usage / (1024ull * 1024ull)),
            (unsigned long long)(bda.device_heap_budget / (1024ull * 1024ull)));

    if (!ctx->device_info.supports_device_fault ||
        ctx->dispatch.vkGetDeviceFaultInfoEXT == nullptr) {
        return;
    }
    VkDeviceFaultCountsEXT counts = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT,
    };
    VkResult r = ctx->dispatch.vkGetDeviceFaultInfoEXT(ctx->device, &counts, nullptr);
    if (r != VK_SUCCESS && r != VK_INCOMPLETE) {
        return;
    }
    if (counts.addressInfoCount > 32u) {
        counts.addressInfoCount = 32u;
    }
    if (counts.vendorInfoCount > 32u) {
        counts.vendorInfoCount = 32u;
    }
    counts.vendorBinarySize = 0u;

    VkDeviceFaultAddressInfoEXT addrs[32] = {0};
    VkDeviceFaultVendorInfoEXT  vendors[32] = {0};
    VkDeviceFaultInfoEXT info = {
        .sType            = VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT,
        .pAddressInfos    = counts.addressInfoCount > 0u ? addrs : nullptr,
        .pVendorInfos     = counts.vendorInfoCount > 0u ? vendors : nullptr,
        .pVendorBinaryData = nullptr,
    };
    r = ctx->dispatch.vkGetDeviceFaultInfoEXT(ctx->device, &counts, &info);
    if (r != VK_SUCCESS && r != VK_INCOMPLETE) {
        return;
    }
    if (info.description[0] != '\0') {
        fprintf(stderr, "[Vulkan Fault] Driver description: %s\n", info.description);
    }
    for (uint32_t i = 0u; i < counts.addressInfoCount; ++i) {
        fprintf(stderr,
                "[Vulkan Fault] Faulting GPU VA [%u]: type=%u addr=0x%016llx (precision=%llu)\n",
                i,
                (unsigned)addrs[i].addressType,
                (unsigned long long)addrs[i].reportedAddress,
                (unsigned long long)addrs[i].addressPrecision);
    }
    for (uint32_t i = 0u; i < counts.vendorInfoCount; ++i) {
        fprintf(stderr,
                "[Vulkan Fault] Vendor fault [%u]: code=0x%llx data=0x%llx '%s'\n",
                i,
                (unsigned long long)vendors[i].vendorFaultCode,
                (unsigned long long)vendors[i].vendorFaultData,
                vendors[i].description);
    }
}

VulkanResult vulkan_device_use_next(VulkanContext *ctx) {
    if (ctx == nullptr) {
        return VULKAN_ERROR_INVALID_ARGUMENT;
    }
    if (g_ranked_locked || g_ranked_pos >= g_ranked_count) {
        return VULKAN_ERROR_NO_SUITABLE_GPU;
    }
    const bool recreate_pools = (ctx->cmd_pool != VK_NULL_HANDLE);
    vulkan_device_destroy(ctx);
    while (g_ranked_pos < g_ranked_count) {
        uint32_t slot = g_ranked_pos;
        g_ranked_pos += 1;
        const RankedGpu *ranked = &g_ranked[slot];
        fprintf(stderr, "[Vulkan] Present path failed. Trying GPU [%u] %s.\n",
                ranked->enum_index, ranked->candidate.properties.deviceName);
        VulkanResult opened = open_candidate(ctx, &ranked->candidate, ranked->enum_index, ranked->note);
        if (opened == VULKAN_SUCCESS && recreate_pools) {
            opened = vulkan_command_pool_create(ctx);
        }
        if (opened == VULKAN_SUCCESS) {
            vulkan_device_log(ctx);
            return VULKAN_SUCCESS;
        }
        vulkan_device_destroy(ctx);
        if (g_ranked_locked) {
            return opened;
        }
    }
    return VULKAN_ERROR_NO_SUITABLE_GPU;
}