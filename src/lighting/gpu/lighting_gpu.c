#include "lighting_gpu_int.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

LightingGpuState g_lt;

alignas(uint32_t) static const unsigned char k_gbuf_comp_spv[] = {
#embed "lighting_gbuf.comp.spv"
};
alignas(uint32_t) static const unsigned char k_hrc_comp_spv[] = {
#embed "lighting_hrc.comp.spv"
};
alignas(uint32_t) static const unsigned char k_ssilvb_comp_spv[] = {
#embed "lighting_ssilvb.comp.spv"
};

static_assert(sizeof k_gbuf_comp_spv % 4u == 0u, "lighting_gbuf.comp.spv align");
static_assert(sizeof k_hrc_comp_spv % 4u == 0u, "lighting_hrc.comp.spv align");
static_assert(sizeof k_ssilvb_comp_spv % 4u == 0u, "lighting_ssilvb.comp.spv align");

static constexpr float k_deg_to_rad = 0.017453292519943295f;
static constexpr float k_rad_to_deg = 57.29577951308232f;

typedef struct SkyPreset {
    const char *name;
    float       elev_deg;
    float       azim_deg;
    float       turbidity;
} SkyPreset;

static const SkyPreset k_sky_presets[4] = {
    { "Studio Daylight",  47.3f,  55.8f, 2.2f },
    { "Golden Hour",      14.0f,  36.0f, 3.4f },
    { "Sunset Twilight",   5.5f,  22.0f, 4.6f },
    { "High Noon",        72.0f, 118.0f, 1.8f },
};

static void ensure_sun_defaults(void) {
    if (g_lt.sun_initialized) {
        return;
    }
    g_lt.sky_preset_idx  = 0u;
    g_lt.sun_elev_rad    = k_sky_presets[0].elev_deg * k_deg_to_rad;
    g_lt.sun_azim_rad    = k_sky_presets[0].azim_deg * k_deg_to_rad;
    g_lt.sky_turbidity   = k_sky_presets[0].turbidity;
    g_lt.ibl_env_dirty   = true;
    g_lt.sun_initialized = true;
}

VkDeviceSize lt_align_up_size(VkDeviceSize v, VkDeviceSize a) {
    return (v + (a - 1u)) & ~(a - 1u);
}

VkImageLayout lt_read_layout(void) {
    return (g_lt.vk != nullptr && g_lt.vk->device_info.supports_unified_image_layouts)
        ? VK_IMAGE_LAYOUT_GENERAL
        : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
}

static void parse_gi_env(void) {
    const char *env = getenv("ENGINE_GI");
    if (env == nullptr || env[0] == '\0') {
        g_lt.gi_user_on = true;
        return;
    }
    if (strcasecmp(env, "0") == 0 || strcasecmp(env, "off") == 0 ||
        strcasecmp(env, "false") == 0 || strcasecmp(env, "no") == 0) {
        g_lt.gi_user_on = false;
    } else {
        g_lt.gi_user_on = true;
    }
}

static void select_profile_params(const VulkanContext *vk) {
    if (vk != nullptr && vk->device_info.execution_profile != VULKAN_PROFILE_UMA_IGPU) {
        g_lt.oracle_mode   = LIGHTING_ORACLE_DISCRETE_HIGH;
        g_lt.ssilvb_slices = 4u;
        g_lt.ssilvb_steps  = 8u;
        g_lt.shadow_dim    = K_LT_ATLAS_DIM_DISC;
    } else {
        g_lt.oracle_mode   = LIGHTING_ORACLE_ANALYTICAL_UMA;
        g_lt.ssilvb_slices = 2u;
        g_lt.ssilvb_steps  = 6u;
        g_lt.shadow_dim    = K_LT_ATLAS_DIM_UMA;
    }
}

static void destroy_gi_image(VulkanContext *vk, VkImage *img, VkDeviceMemory *mem, VkImageView *view) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE) {
        return;
    }
    if (view != nullptr && *view != VK_NULL_HANDLE) {
        vkDestroyImageView(vk->device, *view, nullptr);
        *view = VK_NULL_HANDLE;
    }
    if (img != nullptr && *img != VK_NULL_HANDLE) {
        vkDestroyImage(vk->device, *img, nullptr);
        *img = VK_NULL_HANDLE;
    }
    if (mem != nullptr && *mem != VK_NULL_HANDLE) {
        vkFreeMemory(vk->device, *mem, nullptr);
        *mem = VK_NULL_HANDLE;
    }
}

static bool lt_ensure_gi_sampler(VulkanContext *vk) {
    if (g_lt.gi_sampler != VK_NULL_HANDLE) {
        return true;
    }
    VkSamplerCreateInfo ci = {
        .sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter    = VK_FILTER_LINEAR,
        .minFilter    = VK_FILTER_LINEAR,
        .mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .minLod       = 0.0f,
        .maxLod       = 0.0f,
    };
    if (vkCreateSampler(vk->device, &ci, nullptr, &g_lt.gi_sampler) != VK_SUCCESS) {
        g_lt.gi_sampler = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

static bool lt_create_rgba16f_2d(VulkanContext *vk, uint32_t w, uint32_t h,
                                 VkImageUsageFlags usage, float priority,
                                 VkImage *out_img, VkDeviceMemory *out_mem, VkImageView *out_view) {
    VkImageCreateInfo img_ci = {
        .sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType     = VK_IMAGE_TYPE_2D,
        .format        = VK_FORMAT_R16G16B16A16_SFLOAT,
        .extent        = { .width = w, .height = h, .depth = 1u },
        .mipLevels     = 1u,
        .arrayLayers   = 1u,
        .samples       = VK_SAMPLE_COUNT_1_BIT,
        .tiling        = VK_IMAGE_TILING_OPTIMAL,
        .usage         = usage,
        .sharingMode   = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (vkCreateImage(vk->device, &img_ci, nullptr, out_img) != VK_SUCCESS) {
        *out_img = VK_NULL_HANDLE;
        return false;
    }
    VkImageMemoryRequirementsInfo2 req_in = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
        .image = *out_img,
    };
    VkMemoryRequirements2 req2 = { .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2 };
    vkGetImageMemoryRequirements2(vk->device, &req_in, &req2);

    uint32_t mem_type = 0u;
    if (vulkan_find_memory_type(vk, req2.memoryRequirements.memoryTypeBits,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &mem_type) != VULKAN_SUCCESS) {
        vkDestroyImage(vk->device, *out_img, nullptr);
        *out_img = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryPriorityAllocateInfoEXT prio = {0};
    VkMemoryAllocateInfo alloc_ci = {
        .sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext           = vulkan_chain_memory_priority(vk, &prio, priority, nullptr),
        .allocationSize  = req2.memoryRequirements.size,
        .memoryTypeIndex = mem_type,
    };
    if (vkAllocateMemory(vk->device, &alloc_ci, nullptr, out_mem) != VK_SUCCESS) {
        vkDestroyImage(vk->device, *out_img, nullptr);
        *out_img = VK_NULL_HANDLE;
        *out_mem = VK_NULL_HANDLE;
        return false;
    }
    VkBindImageMemoryInfo bind_ci = {
        .sType        = VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
        .image        = *out_img,
        .memory       = *out_mem,
        .memoryOffset = 0u,
    };
    if (vkBindImageMemory2(vk->device, 1u, &bind_ci) != VK_SUCCESS) {
        destroy_gi_image(vk, out_img, out_mem, nullptr);
        return false;
    }
    VkImageViewCreateInfo view_ci = {
        .sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image    = *out_img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format   = VK_FORMAT_R16G16B16A16_SFLOAT,
        .subresourceRange = {
            .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel   = 0u,
            .levelCount     = 1u,
            .baseArrayLayer = 0u,
            .layerCount     = 1u,
        },
    };
    if (vkCreateImageView(vk->device, &view_ci, nullptr, out_view) != VK_SUCCESS) {
        destroy_gi_image(vk, out_img, out_mem, nullptr);
        *out_view = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

static bool lt_ensure_gi_dummy(void) {
    if (g_lt.gi_dummy_ready && g_lt.gi_dummy_view != VK_NULL_HANDLE && g_lt.gi_sampler != VK_NULL_HANDLE) {
        return true;
    }
    if (g_lt.vk == nullptr || g_lt.vk->device == VK_NULL_HANDLE || !lt_ensure_gi_sampler(g_lt.vk)) {
        return false;
    }
    if (!lt_create_rgba16f_2d(g_lt.vk, 1u, 1u,
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0.25f,
                              &g_lt.gi_dummy_img, &g_lt.gi_dummy_mem, &g_lt.gi_dummy_view)) {
        return false;
    }
    g_lt.gi_dummy_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    g_lt.gi_dummy_ready  = true;
    return true;
}

void lt_reap_retired_slabs(VulkanContext *vk, bool force_all) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE) {
        return;
    }
    for (uint32_t i = 0u; i < K_LT_RETIRE_RING_CAP; ++i) {
        if (!g_lt.retired_gi[i].active) {
            continue;
        }
        if (force_all || g_lt.retired_gi[i].retire_point == 0u ||
            vulkan_timeline_retired(vk, g_lt.acquire_sem, g_lt.retired_gi[i].retire_point)) {
            da_buffer_destroy(vk, &g_lt.retired_gi[i].buf);
            destroy_gi_image(vk, &g_lt.retired_gi[i].img,
                             &g_lt.retired_gi[i].mem, &g_lt.retired_gi[i].view);
            g_lt.retired_gi[i] = (RetiredGiSlab){0};
        }
    }
}

static void lt_retire_gi_resources(VulkanContext *vk, DaBuffer *buf,
                                   VkImage *img, VkDeviceMemory *mem, VkImageView *view,
                                   uint64_t last_point) {
    const bool has_buf = (buf != nullptr && buf->buffer != VK_NULL_HANDLE);
    const bool has_img = (img != nullptr && *img != VK_NULL_HANDLE);
    if (vk == nullptr || (!has_buf && !has_img)) {
        return;
    }
    lt_reap_retired_slabs(vk, false);
    for (uint32_t i = 0u; i < K_LT_RETIRE_RING_CAP; ++i) {
        if (!g_lt.retired_gi[i].active) {
            g_lt.retired_gi[i] = (RetiredGiSlab){
                .buf          = has_buf ? *buf : (DaBuffer){0},
                .img          = has_img ? *img : VK_NULL_HANDLE,
                .mem          = (mem != nullptr) ? *mem : VK_NULL_HANDLE,
                .view         = (view != nullptr) ? *view : VK_NULL_HANDLE,
                .retire_point = last_point,
                .active       = true,
            };
            if (has_buf) *buf = (DaBuffer){0};
            if (img  != nullptr) *img  = VK_NULL_HANDLE;
            if (mem  != nullptr) *mem  = VK_NULL_HANDLE;
            if (view != nullptr) *view = VK_NULL_HANDLE;
            return;
        }
    }
    if (g_lt.acquire_sem != VK_NULL_HANDLE && g_lt.retired_gi[0].retire_point > 0u) {
        VkSemaphoreWaitInfo wi = {
            .sType          = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            .semaphoreCount = 1u,
            .pSemaphores    = &g_lt.acquire_sem,
            .pValues        = &g_lt.retired_gi[0].retire_point,
        };
        (void)vkWaitSemaphores(vk->device, &wi, 3000000000ull);
    }
    da_buffer_destroy(vk, &g_lt.retired_gi[0].buf);
    destroy_gi_image(vk, &g_lt.retired_gi[0].img,
                     &g_lt.retired_gi[0].mem, &g_lt.retired_gi[0].view);
    g_lt.retired_gi[0] = (RetiredGiSlab){
        .buf          = has_buf ? *buf : (DaBuffer){0},
        .img          = has_img ? *img : VK_NULL_HANDLE,
        .mem          = (mem != nullptr) ? *mem : VK_NULL_HANDLE,
        .view         = (view != nullptr) ? *view : VK_NULL_HANDLE,
        .retire_point = last_point,
        .active       = true,
    };
    if (has_buf) *buf = (DaBuffer){0};
    if (img  != nullptr) *img  = VK_NULL_HANDLE;
    if (mem  != nullptr) *mem  = VK_NULL_HANDLE;
    if (view != nullptr) *view = VK_NULL_HANDLE;
}

void lt_retire_slab(VulkanContext *vk, DaBuffer *buf, uint64_t last_point) {
    lt_retire_gi_resources(vk, buf, nullptr, nullptr, nullptr, last_point);
}

void lt_cmd_compute_barrier(VkCommandBuffer cmd, VkPipelineStageFlags2 dst_stage,
                            VkAccessFlags2 dst_access) {
    VkMemoryBarrier2 bar = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask  = dst_stage,
        .dstAccessMask = dst_access,
    };
    VkDependencyInfo dep = {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1u,
        .pMemoryBarriers    = &bar,
    };
    vkCmdPipelineBarrier2(cmd, &dep);
}

void lt_populate_studio_light(LightingShadowBlock *sb) {
    ensure_sun_defaults();
    float sdir[3] = {0};
    float scol[3] = {0};
    lighting_sun_dir_from_angles(g_lt.sun_elev_rad, g_lt.sun_azim_rad, sdir);
    lighting_sun_color_from_elev(g_lt.sun_elev_rad, scol);

    sb->sun_dir[0]     = sdir[0];
    sb->sun_dir[1]     = sdir[1];
    sb->sun_dir[2]     = sdir[2];
    sb->inv_shadow_res = 1.0f / (float)(g_lt.shadow_dim > 0u ? g_lt.shadow_dim : K_LT_ATLAS_DIM_UMA);

    sb->sun_color[0]   = scol[0];
    sb->sun_color[1]   = scol[1];
    sb->sun_color[2]   = scol[2];
    sb->persp          = g_lt.curr_cam.persp;

    sb->sky_top[0]     = 0.34f;
    sb->sky_top[1]     = 0.52f;
    sb->sky_top[2]     = 0.84f;
    sb->prev_persp     = g_lt.prev_cam.persp;

    sb->sky_horizon[0] = 0.62f;
    sb->sky_horizon[1] = 0.70f;
    sb->sky_horizon[2] = 0.80f;
    sb->normal_bias    = 2.0f;

    sb->sky_ground[0]  = 0.16f;
    sb->sky_ground[1]  = 0.19f;
    sb->sky_ground[2]  = 0.25f;
    sb->shadow_enabled = 0u;
}

static bool ensure_env_buffer(void) {
    if (g_lt.env_ready && g_lt.env_buf.buffer != VK_NULL_HANDLE && g_lt.env_buf.map != nullptr) {
        return true;
    }
    if (g_lt.vk == nullptr || g_lt.vk->device == VK_NULL_HANDLE) {
        return false;
    }
    const VkDeviceSize total = (VkDeviceSize)K_LT_ENV_RING_SLOTS * K_LIGHTING_ENV_ALLOC_STRIDE;
    const VkBufferUsageFlags env_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (da_buffer_create(g_lt.vk, total, env_usage, true, &g_lt.env_buf) != 0 ||
        g_lt.env_buf.map == nullptr || g_lt.env_buf.address == 0ull) {
        return false;
    }
    memset(g_lt.env_buf.map, 0, (size_t)total);
    uint8_t *base = (uint8_t *)g_lt.env_buf.map;
    for (uint32_t i = 0u; i < K_LT_ENV_RING_SLOTS; ++i) {
        memcpy(base + (size_t)i * K_LIGHTING_ENV_ALLOC_STRIDE, g_lt.mat_cpu, sizeof g_lt.mat_cpu);
    }
    g_lt.env_ready = true;
    return true;
}

static VkPipeline create_spec_u32_compute_pipe(const void *spv, size_t bytes,
                                               VkPipelineLayout layout, uint32_t spec_val) {
    static const VkSpecializationMapEntry k_entry = {
        .constantID = 0u,
        .offset     = 0u,
        .size       = sizeof(uint32_t),
    };
    const VkSpecializationInfo spec = {
        .mapEntryCount = 1u,
        .pMapEntries   = &k_entry,
        .dataSize      = sizeof spec_val,
        .pData         = &spec_val,
    };
    const VulkanComputePipeEx pex = {
        .spv       = spv,
        .spv_bytes = bytes,
        .layout    = layout,
        .spec      = &spec,
    };
    return vulkan_compute_pipeline_ex(g_lt.vk, &pex);
}

static VkPipeline create_spec_gi_compute_pipe(const void *spv, size_t bytes,
                                              VkPipelineLayout layout, uint32_t gi_variant) {
    static const VkSpecializationMapEntry k_entries[2] = {
        { .constantID = 0u, .offset = 0u, .size = sizeof(uint32_t) },
        { .constantID = 1u, .offset = 4u, .size = sizeof(uint32_t) },
    };
    const uint32_t vals[2] = { (gi_variant & 1u), ((gi_variant >> 1u) & 1u) };
    const VkSpecializationInfo spec = {
        .mapEntryCount = 2u,
        .pMapEntries   = k_entries,
        .dataSize      = sizeof vals,
        .pData         = vals,
    };
    const VulkanComputePipeEx pex = {
        .spv       = spv,
        .spv_bytes = bytes,
        .layout    = layout,
        .spec      = &spec,
    };
    return vulkan_compute_pipeline_ex(g_lt.vk, &pex);
}

static bool ensure_compute_pipelines(uint32_t gi_variant) {
    const uint32_t vi = gi_variant & 3u;
    if (g_lt.pipe_gbuf[vi] != VK_NULL_HANDLE &&
        g_lt.pipe_hrc[vi] != VK_NULL_HANDLE &&
        g_lt.pipe_ssilvb[0] != VK_NULL_HANDLE &&
        g_lt.pipe_ssilvb[1] != VK_NULL_HANDLE) {
        return true;
    }
    if (g_lt.vk == nullptr || g_lt.vk->device == VK_NULL_HANDLE || !lt_ensure_shadow_dsl()) {
        return false;
    }
    VkPushConstantRange range = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset     = 0u,
        .size       = sizeof(LightingComputePush),
    };
    if (g_lt.gbuf_layout == VK_NULL_HANDLE) {
        VkPipelineLayoutCreateInfo info = {
            .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount         = 1u,
            .pSetLayouts            = &g_lt.shadow_dsl,
            .pushConstantRangeCount = 1u,
            .pPushConstantRanges    = &range,
        };
        if (vkCreatePipelineLayout(g_lt.vk->device, &info, nullptr, &g_lt.gbuf_layout) != VK_SUCCESS) {
            g_lt.gbuf_layout = VK_NULL_HANDLE;
            return false;
        }
    }
    if (g_lt.comp_layout == VK_NULL_HANDLE) {
        VkPipelineLayoutCreateInfo info = {
            .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .pushConstantRangeCount = 1u,
            .pPushConstantRanges    = &range,
        };
        if (vkCreatePipelineLayout(g_lt.vk->device, &info, nullptr, &g_lt.comp_layout) != VK_SUCCESS) {
            g_lt.comp_layout = VK_NULL_HANDLE;
            return false;
        }
    }
    if (g_lt.ssilvb_dsl == VK_NULL_HANDLE) {
        VkDescriptorSetLayoutBinding bind0 = {
            .binding         = 0u,
            .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .descriptorCount = 1u,
            .stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT,
        };
        VkDescriptorSetLayoutCreateInfo dsl_ci = {
            .sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .flags        = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
            .bindingCount = 1u,
            .pBindings    = &bind0,
        };
        if (vkCreateDescriptorSetLayout(g_lt.vk->device, &dsl_ci, nullptr, &g_lt.ssilvb_dsl) != VK_SUCCESS) {
            g_lt.ssilvb_dsl = VK_NULL_HANDLE;
            return false;
        }
    }
    if (g_lt.ssilvb_layout == VK_NULL_HANDLE) {
        VkPipelineLayoutCreateInfo info = {
            .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount         = 1u,
            .pSetLayouts            = &g_lt.ssilvb_dsl,
            .pushConstantRangeCount = 1u,
            .pPushConstantRanges    = &range,
        };
        if (vkCreatePipelineLayout(g_lt.vk->device, &info, nullptr, &g_lt.ssilvb_layout) != VK_SUCCESS) {
            g_lt.ssilvb_layout = VK_NULL_HANDLE;
            return false;
        }
    }

    if (g_lt.pipe_gbuf[vi] == VK_NULL_HANDLE) {
        g_lt.pipe_gbuf[vi] = create_spec_gi_compute_pipe(k_gbuf_comp_spv, sizeof k_gbuf_comp_spv, g_lt.gbuf_layout, vi);
    }
    if (g_lt.pipe_hrc[vi] == VK_NULL_HANDLE) {
        g_lt.pipe_hrc[vi] = create_spec_gi_compute_pipe(k_hrc_comp_spv, sizeof k_hrc_comp_spv, g_lt.comp_layout, vi);
    }
    if (g_lt.pipe_ssilvb[0] == VK_NULL_HANDLE) {
        g_lt.pipe_ssilvb[0] = create_spec_u32_compute_pipe(k_ssilvb_comp_spv, sizeof k_ssilvb_comp_spv, g_lt.ssilvb_layout, 0u);
    }
    if (g_lt.pipe_ssilvb[1] == VK_NULL_HANDLE) {
        g_lt.pipe_ssilvb[1] = create_spec_u32_compute_pipe(k_ssilvb_comp_spv, sizeof k_ssilvb_comp_spv, g_lt.ssilvb_layout, 1u);
    }

    return g_lt.pipe_gbuf[vi] != VK_NULL_HANDLE &&
           g_lt.pipe_hrc[vi] != VK_NULL_HANDLE &&
           g_lt.pipe_ssilvb[0] != VK_NULL_HANDLE &&
           g_lt.pipe_ssilvb[1] != VK_NULL_HANDLE;
}

static bool ensure_gi_slab(uint32_t width, uint32_t height) {
    if (g_lt.vk == nullptr || width == 0u || height == 0u) {
        return false;
    }
    uint32_t target_gi_w  = 0u;
    uint32_t target_gi_h  = 0u;
    uint32_t target_hrc_w = 0u;
    uint32_t target_hrc_h = 0u;
    uint32_t hrc_offsets[K_LIGHTING_MAX_CASCADES] = {0};
    const uint32_t ray_off = lighting_compute_hrc_rays(width, height, g_lt.oracle_mode,
                                                       &target_gi_w, &target_gi_h,
                                                       &target_hrc_w, &target_hrc_h,
                                                       hrc_offsets);

    if (g_lt.gi_slab.buffer != VK_NULL_HANDLE &&
        g_lt.gi_tex_view != VK_NULL_HANDLE &&
        g_lt.full_w == width && g_lt.full_h == height &&
        g_lt.gi_w == target_gi_w && g_lt.gi_h == target_gi_h &&
        g_lt.hrc_w0 == target_hrc_w && g_lt.hrc_h0 == target_hrc_h) {
        return true;
    }

    for (uint32_t c = 0u; c < K_LIGHTING_MAX_CASCADES; ++c) {
        g_lt.hrc_offsets[c] = hrc_offsets[c];
    }

    const VkDeviceSize gbuf_bytes  = (VkDeviceSize)target_gi_w * target_gi_h * sizeof(LightingGbufTexel);
    const VkDeviceSize hrc_bytes   = (VkDeviceSize)ray_off * 8u;
    const VkDeviceSize gi_bytes    = (VkDeviceSize)target_gi_w * target_gi_h * sizeof(LightingGiTexel);
    const uint32_t     tile_w      = (target_gi_w + 7u) / 8u;
    const uint32_t     tile_h      = (target_gi_h + 7u) / 8u;
    const uint32_t     max_tiles   = tile_w * tile_h;
    const VkDeviceSize tiles_bytes = 64u + (VkDeviceSize)max_tiles * 8u;

    VkDeviceSize cursor = 0u;
    g_lt.off_gbuf  = cursor;
    cursor         = lt_align_up_size(cursor + gbuf_bytes,  256u);
    g_lt.off_hrc   = cursor;
    cursor         = lt_align_up_size(cursor + hrc_bytes,   256u);
    g_lt.off_gi[0] = cursor;
    cursor         = lt_align_up_size(cursor + gi_bytes,    256u);
    g_lt.off_gi[1] = cursor;
    cursor         = lt_align_up_size(cursor + gi_bytes,    256u);
    g_lt.off_tiles = cursor;
    cursor         = lt_align_up_size(cursor + tiles_bytes, 256u);

    if (g_lt.gi_slab.buffer != VK_NULL_HANDLE || g_lt.gi_tex_img != VK_NULL_HANDLE) {
        lt_retire_gi_resources(g_lt.vk, &g_lt.gi_slab,
                               &g_lt.gi_tex_img, &g_lt.gi_tex_mem, &g_lt.gi_tex_view,
                               g_lt.gi_last_point);
        g_lt.gi_tex_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    }

    const VkBufferUsageFlags gi_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                        VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                        VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (da_buffer_create(g_lt.vk, cursor, gi_usage, false, &g_lt.gi_slab) != 0 ||
        g_lt.gi_slab.address == 0ull) {
        da_buffer_destroy(g_lt.vk, &g_lt.gi_slab);
        return false;
    }
    if (!lt_ensure_gi_sampler(g_lt.vk) ||
        !lt_create_rgba16f_2d(g_lt.vk, target_gi_w, target_gi_h,
                              VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0.75f,
                              &g_lt.gi_tex_img, &g_lt.gi_tex_mem, &g_lt.gi_tex_view)) {
        da_buffer_destroy(g_lt.vk, &g_lt.gi_slab);
        return false;
    }
    g_lt.gi_tex_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    g_lt.gi_tile_max   = max_tiles;

    g_lt.full_w         = width;
    g_lt.full_h         = height;
    g_lt.gi_w           = target_gi_w;
    g_lt.gi_h           = target_gi_h;
    g_lt.hrc_w0         = target_hrc_w;
    g_lt.hrc_h0         = target_hrc_h;
    g_lt.hrc_total_rays = ray_off;
    g_lt.history_valid  = false;
    g_lt.ping_index     = 0u;

    if (!g_lt.logged_gi) {
        printf("[Lighting] 2026 SSILVB (%ux%u, %u slices x %u steps, 10x10 halo denoise) + "
               "4-Level Split HRC (%ux%u C0 probes, %u rays) + %ux%u 4-Cascade CSM Atlas "
               "(oracle=%s, %.2f MiB BDA)\n",
               g_lt.gi_w, g_lt.gi_h, g_lt.ssilvb_slices, g_lt.ssilvb_steps,
               g_lt.hrc_w0, g_lt.hrc_h0, g_lt.hrc_total_rays,
               g_lt.shadow_dim, g_lt.shadow_dim,
               g_lt.oracle_mode == LIGHTING_ORACLE_DISCRETE_HIGH ? "Discrete-High" : "UMA-Analytical+DEM",
               (double)cursor / (1024.0 * 1024.0));
        fflush(stdout);
        g_lt.logged_gi = true;
    }
    return true;
}

int lighting_init(VulkanContext *vk) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE) {
        return -1;
    }
    if (!lighting_self_check()) {
        fprintf(stderr, "[Lighting Error] CPU mathematical, IBL & CSM self-check failed!\n");
        return -1;
    }
    g_lt.vk = vk;
    g_lt.curr_cam = (LightingCameraParams){ .qw = 1.0f, .zoom = 1.0f };
    g_lt.prev_cam = (LightingCameraParams){ .qw = 1.0f, .zoom = 1.0f };
    g_lt.ground_alb[0] = 0.14f;
    g_lt.ground_alb[1] = 0.16f;
    g_lt.ground_alb[2] = 0.20f;
    memset(g_lt.mat_cpu, 0, sizeof g_lt.mat_cpu);
    memset(g_lt.retired_gi, 0, sizeof g_lt.retired_gi);
    ensure_sun_defaults();
    lighting_tier_init_from_env();
    g_lt.last_applied_tier = lighting_get_tier();
    parse_gi_env();
    select_profile_params(vk);
    (void)lt_ensure_shadow_dsl();
    lighting_reset();

    if (!g_lt.logged_init) {
        printf("[Lighting] Core PBR+CSM(4x)+IBL(Oct+SH9)+TiledLights(128)+GI kernel armed "
               "(Tier='%s', GI=%s, Atlas=%ux%u D32_SFLOAT, RayQuery=%s)\n",
               lighting_tier_name(g_lt.last_applied_tier),
               g_lt.gi_user_on ? "on" : "off",
               g_lt.shadow_dim, g_lt.shadow_dim,
               vk->device_info.supports_ray_query ? "supported" : "analytical");
        fflush(stdout);
        g_lt.logged_init = true;
    }
    return 0;
}

void lighting_shutdown(VulkanContext *vk) {
    VulkanContext *ctx = vk != nullptr ? vk : g_lt.vk;
    if (ctx != nullptr && ctx->device != VK_NULL_HANDLE) {
        lt_reap_retired_slabs(ctx, true);
        for (uint32_t i = 0u; i < 4u; ++i) {
            vulkan_pipe_release(ctx, g_lt.pipe_gbuf[i]);
            vulkan_pipe_release(ctx, g_lt.pipe_hrc[i]);
        }
        for (uint32_t i = 0u; i < 2u; ++i) {
            vulkan_pipe_release(ctx, g_lt.pipe_ssilvb[i]);
        }
        if (g_lt.gbuf_layout   != VK_NULL_HANDLE) vkDestroyPipelineLayout(ctx->device, g_lt.gbuf_layout, nullptr);
        if (g_lt.comp_layout   != VK_NULL_HANDLE) vkDestroyPipelineLayout(ctx->device, g_lt.comp_layout, nullptr);
        if (g_lt.ssilvb_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(ctx->device, g_lt.ssilvb_layout, nullptr);
        if (g_lt.ssilvb_dsl    != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(ctx->device, g_lt.ssilvb_dsl, nullptr);
        destroy_gi_image(ctx, &g_lt.gi_tex_img,   &g_lt.gi_tex_mem,   &g_lt.gi_tex_view);
        destroy_gi_image(ctx, &g_lt.gi_dummy_img, &g_lt.gi_dummy_mem, &g_lt.gi_dummy_view);
        if (g_lt.gi_sampler != VK_NULL_HANDLE) vkDestroySampler(ctx->device, g_lt.gi_sampler, nullptr);
        lt_csm_shutdown(ctx);
        lt_ibl_shutdown(ctx);
        lt_light_cull_shutdown(ctx);
        lt_ssr_shutdown(ctx);
        da_buffer_destroy(ctx, &g_lt.gi_slab);
        da_buffer_destroy(ctx, &g_lt.env_buf);
    }
    g_lt = (LightingGpuState){0};
}

void lighting_set_atmosphere_fog(float density, float height_falloff, float base_z,
                                 float sun_scatter, const float color_rgb[3], float max_opacity) {
    g_lt.fog_density        = isfinite(density) ? fmaxf(density, 0.0f) : 0.0f;
    g_lt.fog_height_falloff = isfinite(height_falloff) ? fmaxf(height_falloff, 0.0f) : 0.0f;
    g_lt.fog_base_z         = isfinite(base_z) ? base_z : 0.0f;
    g_lt.fog_sun_scatter    = isfinite(sun_scatter) ? fmaxf(sun_scatter, 0.0f) : 0.0f;
    g_lt.fog_max_opacity    = isfinite(max_opacity) ? fminf(fmaxf(max_opacity, 0.0f), 0.98f) : 0.80f;
    if (color_rgb != nullptr) {
        g_lt.fog_color[0] = isfinite(color_rgb[0]) ? fmaxf(color_rgb[0], 0.0f) : 0.0f;
        g_lt.fog_color[1] = isfinite(color_rgb[1]) ? fmaxf(color_rgb[1], 0.0f) : 0.0f;
        g_lt.fog_color[2] = isfinite(color_rgb[2]) ? fmaxf(color_rgb[2], 0.0f) : 0.0f;
    } else {
        g_lt.fog_color[0] = 0.0f;
        g_lt.fog_color[1] = 0.0f;
        g_lt.fog_color[2] = 0.0f;
    }
}

void lighting_reset(void) {
    memset(g_lt.mat_cpu, 0, sizeof g_lt.mat_cpu);
    g_lt.proxy_count   = 0u;
    g_lt.light_count   = 0u;
    g_lt.has_ground    = false;
    g_lt.terrain_bda   = 0ull;
    g_lt.scene_hiz_bda = 0ull;
    g_lt.scene_geom    = (LightingSceneGeom){0};
    g_lt.history_valid = false;
    g_lt.have_prev_cam = false;
    g_lt.gi_frame_live = false;
    g_lt.frame_index   = 0u;
    g_lt.ping_index    = 0u;
    g_lt.ibl_env_dirty = true;
    lighting_set_atmosphere_fog(0.0f, 0.0f, 0.0f, 0.0f, nullptr, 0.0f);
    lt_ssr_invalidate_history();
    if (g_lt.env_ready && g_lt.env_buf.map != nullptr) {
        uint8_t *base = (uint8_t *)g_lt.env_buf.map;
        for (uint32_t i = 0u; i < K_LT_ENV_RING_SLOTS; ++i) {
            memcpy(base + (size_t)i * K_LIGHTING_ENV_ALLOC_STRIDE, g_lt.mat_cpu, sizeof g_lt.mat_cpu);
        }
    }
}

void lighting_invalidate_history(void) {
    g_lt.history_valid = false;
    lt_ssr_invalidate_history();
}

void lighting_material_set(uint32_t slot, float emit_r, float emit_g, float emit_b, float glow) {
    if (slot >= K_LIGHTING_MAT_SLOTS) {
        return;
    }
    g_lt.mat_cpu[slot] = (LightingMatSlot){
        .emit_r   = emit_r,
        .emit_g   = emit_g,
        .emit_b   = emit_b,
        .glow     = glow,
        .reserved = { 0.0f, 0.0f, 0.0f, 0.0f },
    };
    if (g_lt.env_ready && g_lt.env_buf.map != nullptr) {
        uint8_t *base = (uint8_t *)g_lt.env_buf.map;
        for (uint32_t i = 0u; i < K_LT_ENV_RING_SLOTS; ++i) {
            memcpy(base + (size_t)i * K_LIGHTING_ENV_ALLOC_STRIDE + (size_t)slot * sizeof(LightingMatSlot),
                   &g_lt.mat_cpu[slot], sizeof(LightingMatSlot));
        }
    }
}

void lighting_material_get_emissive(uint32_t slot, float out_emit[3]) {
    if (out_emit == nullptr) {
        return;
    }
    if (slot >= K_LIGHTING_MAT_SLOTS) {
        out_emit[0] = out_emit[1] = out_emit[2] = 0.0f;
        return;
    }
    float g = g_lt.mat_cpu[slot].glow;
    out_emit[0] = g_lt.mat_cpu[slot].emit_r * g;
    out_emit[1] = g_lt.mat_cpu[slot].emit_g * g;
    out_emit[2] = g_lt.mat_cpu[slot].emit_b * g;
}

VkDeviceAddress lighting_env_bda(void) {
    if (!g_lt.env_ready || g_lt.env_buf.address == 0ull) {
        return 0ull;
    }
    return g_lt.env_buf.address + (VkDeviceAddress)g_lt.env_slot * K_LIGHTING_ENV_ALLOC_STRIDE;
}

void lighting_claim_frame(VkSemaphore acquire, uint64_t signal_point) {
    g_lt.acquire_sem = acquire;
    g_lt.cur_point   = signal_point;
    if (g_lt.vk != nullptr) {
        lt_reap_retired_slabs(g_lt.vk, false);
        lt_ssr_claim_frame(g_lt.vk);
    }
}

void lighting_begin_frame(uint32_t width, uint32_t height, const LightingCameraParams *cam) {
    g_lt.proxy_count     = 0u;
    g_lt.light_count     = 0u;
    g_lt.has_ground      = false;
    g_lt.terrain_bda     = 0ull;
    g_lt.scene_hiz_bda   = 0ull;
    g_lt.scene_geom      = (LightingSceneGeom){0};
    g_lt.gi_frame_live   = false;
    g_lt.shadow_rendered = false;
    g_lt.csm_plan_ready  = false;
    g_lt.tile_cull_ran       = false;
    g_lt.has_lit_translucent = false;
    g_lt.ext_cpu             = (LightingExtBlock){0};

    if (width == 0u || height == 0u || cam == nullptr) {
        return;
    }
    if (!ensure_env_buffer()) {
        return;
    }

    g_lt.env_slot = (g_lt.env_slot + 1u) % K_LT_ENV_RING_SLOTS;
    if (g_lt.have_prev_cam) {
        g_lt.prev_cam = g_lt.curr_cam;
    } else {
        g_lt.prev_cam      = *cam;
        g_lt.have_prev_cam = true;
    }
    g_lt.curr_cam = *cam;
    lt_populate_studio_light(&g_lt.shadow_cpu);
}

void lighting_set_ground_plane(bool enabled, float z_height, const float base_albedo[3]) {
    g_lt.has_ground = enabled;
    g_lt.ground_z   = z_height;
    if (base_albedo != nullptr) {
        g_lt.ground_alb[0] = base_albedo[0];
        g_lt.ground_alb[1] = base_albedo[1];
        g_lt.ground_alb[2] = base_albedo[2];
    }
}

void lighting_set_terrain_field(uint64_t terrain_dir_bda, float elev_base_m, float vertical_scale) {
    g_lt.terrain_bda = terrain_dir_bda;
    g_lt.elev_base_m = elev_base_m;
    g_lt.vert_scale  = vertical_scale;
}

void lighting_set_scene_hiz(uint64_t scene_hiz_bda) {
    g_lt.scene_hiz_bda = scene_hiz_bda;
}

void lighting_set_scene_geom(uint64_t meshlets_bda,
                             uint64_t vertices_bda,
                             uint64_t triangles_bda,
                             uint64_t instances_bda,
                             uint32_t inst_count,
                             const float (*inst_bounds)[4]) {
    if (meshlets_bda == 0ull || vertices_bda == 0ull || triangles_bda == 0ull ||
        instances_bda == 0ull || inst_count == 0u || inst_bounds == nullptr) {
        g_lt.scene_geom = (LightingSceneGeom){0};
        return;
    }
    uint32_t clamped = inst_count <= K_LIGHTING_MAX_SCENE_INST ? inst_count : K_LIGHTING_MAX_SCENE_INST;
    g_lt.scene_geom = (LightingSceneGeom){
        .meshlets_bda  = meshlets_bda,
        .vertices_bda  = vertices_bda,
        .triangles_bda = triangles_bda,
        .instances_bda = instances_bda,
        .bounds_bda    = 0ull,
        .inst_count    = clamped,
        .pad0          = 0u,
        .pad1          = 0ull,
    };
    memcpy(g_lt.scene_bounds, inst_bounds, (size_t)clamped * sizeof(g_lt.scene_bounds[0]));
}

void lighting_submit_proxy(const LightingProxy *proxy) {
    if (proxy == nullptr || g_lt.proxy_count >= K_LIGHTING_MAX_PROXIES) {
        return;
    }
    LightingProxy p = *proxy;
    if (p.bound_radius_f16 == 0u || (p.flags & K_LIGHTING_PROXY_FLAG_QUAT) == 0u) {
        const float alb[3] = {
            lighting_f16_to_f32(p.alb_f16[0]),
            lighting_f16_to_f32(p.alb_f16[1]),
            lighting_f16_to_f32(p.alb_f16[2]),
        };
        const float emi[3] = {
            lighting_f16_to_f32(p.emi_f16[0]),
            lighting_f16_to_f32(p.emi_f16[1]),
            lighting_f16_to_f32(p.emi_f16[2]),
        };
        lighting_proxy_fill(&p, p.kind, p.center, p.extents,
                            p.pitch_rad, p.yaw_rad, p.roughness, alb, emi);
    }
    g_lt.proxies[g_lt.proxy_count++] = p;
}

void lighting_submit_light(const LightingLightGpu *light) {
    if (light == nullptr || g_lt.light_count >= K_LIGHTING_MAX_LIGHTS) {
        return;
    }
    g_lt.lights[g_lt.light_count++] = *light;
}

uint32_t lighting_active_light_count(void) {
    return g_lt.light_count;
}

void lighting_set_has_lit_translucent(bool has_lit_blend) {
    g_lt.has_lit_translucent = has_lit_blend;
}

void lighting_set_sun_angles(float elev_rad, float azim_rad) {
    ensure_sun_defaults();
    float el = elev_rad;
    if (el < -0.05f) el = -0.05f;
    if (el > 1.50f)  el = 1.50f;
    float az = fmodf(azim_rad, 6.28318530718f);
    if (az < 0.0f) az += 6.28318530718f;
    if (fabsf(el - g_lt.sun_elev_rad) > 1.0e-4f || fabsf(az - g_lt.sun_azim_rad) > 1.0e-4f) {
        g_lt.sun_elev_rad  = el;
        g_lt.sun_azim_rad  = az;
        g_lt.ibl_env_dirty = true;
        g_lt.history_valid = false;
        lt_ssr_invalidate_history();
    }
}

void lighting_get_sun_angles(float *out_elev_rad, float *out_azim_rad) {
    ensure_sun_defaults();
    if (out_elev_rad != nullptr) *out_elev_rad = g_lt.sun_elev_rad;
    if (out_azim_rad != nullptr) *out_azim_rad = g_lt.sun_azim_rad;
}

void lighting_adjust_sun_angles(float d_elev_deg, float d_azim_deg) {
    ensure_sun_defaults();
    lighting_set_sun_angles(g_lt.sun_elev_rad + d_elev_deg * k_deg_to_rad,
                            g_lt.sun_azim_rad + d_azim_deg * k_deg_to_rad);
    printf("[Sky/IBL] Sun elev=%.1f deg, azim=%.1f deg (IBL+SH9+CSM refreshed)\n",
           (double)(g_lt.sun_elev_rad * k_rad_to_deg),
           (double)(g_lt.sun_azim_rad * k_rad_to_deg));
    fflush(stdout);
}

void lighting_cycle_sky_preset(void) {
    ensure_sun_defaults();
    g_lt.sky_preset_idx = (g_lt.sky_preset_idx + 1u) % 4u;
    const SkyPreset *p = &k_sky_presets[g_lt.sky_preset_idx];
    g_lt.sun_elev_rad  = p->elev_deg * k_deg_to_rad;
    g_lt.sun_azim_rad  = p->azim_deg * k_deg_to_rad;
    g_lt.sky_turbidity = p->turbidity;
    g_lt.ibl_env_dirty = true;
    g_lt.history_valid = false;
    lt_ssr_invalidate_history();
    printf("[Sky/IBL] Preset '%s' (elev=%.1f deg, azim=%.1f deg, turbidity=%.1f)\n",
           p->name, (double)p->elev_deg, (double)p->azim_deg, (double)p->turbidity);
    fflush(stdout);
}

VkDescriptorSetLayout lighting_shadow_set_layout(void) {
    (void)lt_ensure_shadow_dsl();
    return g_lt.shadow_dsl;
}

void lighting_shadow_get_descriptor(VkImageView *out_view, VkSampler *out_sampler,
                                    VkImageLayout *out_layout) {
    VkImageView view = VK_NULL_HANDLE;
    if (g_lt.shadow_ready && g_lt.shadow_view != VK_NULL_HANDLE) {
        view = g_lt.shadow_view;
    } else if (lt_ensure_shadow_fallback()) {
        view = g_lt.shadow_dummy_view;
    }
    if (out_view != nullptr)    *out_view    = view;
    if (out_sampler != nullptr) *out_sampler = g_lt.shadow_sampler;
    if (out_layout != nullptr)  *out_layout  = lt_read_layout();
}

void lighting_shadow_get_raw_descriptor(VkImageView *out_view, VkSampler *out_sampler,
                                        VkImageLayout *out_layout) {
    VkImageView view = VK_NULL_HANDLE;
    if (g_lt.shadow_ready && g_lt.shadow_view != VK_NULL_HANDLE) {
        view = g_lt.shadow_view;
    } else if (lt_ensure_shadow_fallback()) {
        view = g_lt.shadow_dummy_view;
    }
    if (out_view != nullptr)    *out_view    = view;
    if (out_sampler != nullptr) *out_sampler = g_lt.shadow_raw_sampler;
    if (out_layout != nullptr)  *out_layout  = lt_read_layout();
}

void lighting_get_ibl_descriptors(VkImageView *out_env_view, VkSampler *out_env_sampler, VkImageLayout *out_env_layout,
                                  VkImageView *out_lut_view, VkSampler *out_lut_sampler, VkImageLayout *out_lut_layout) {
    (void)lt_ensure_ibl_resources();
    VkImageLayout rl = lt_read_layout();
    if (out_env_view != nullptr)    *out_env_view    = g_lt.ibl_env_view;
    if (out_env_sampler != nullptr) *out_env_sampler = g_lt.ibl_env_sampler;
    if (out_env_layout != nullptr)  *out_env_layout  = rl;
    if (out_lut_view != nullptr)    *out_lut_view    = g_lt.ibl_lut_view;
    if (out_lut_sampler != nullptr) *out_lut_sampler = g_lt.ibl_lut_sampler;
    if (out_lut_layout != nullptr)  *out_lut_layout  = rl;
}

void lighting_get_gi_descriptor(VkImageView *out_view, VkSampler *out_sampler, VkImageLayout *out_layout) {
    (void)lt_ensure_gi_dummy();
    VkImageLayout rl = lt_read_layout();
    VkImageView   v  = (g_lt.gi_frame_live && g_lt.gi_tex_view != VK_NULL_HANDLE && g_lt.gi_tex_layout == rl)
                     ? g_lt.gi_tex_view
                     : g_lt.gi_dummy_view;
    if (out_view    != nullptr) *out_view    = v;
    if (out_sampler != nullptr) *out_sampler = g_lt.gi_sampler;
    if (out_layout  != nullptr) *out_layout  = rl;
}

void lighting_bind_shadow(VkCommandBuffer cmd, VkPipelineBindPoint bind_point,
                          VkPipelineLayout layout) {
    if (cmd == VK_NULL_HANDLE || layout == VK_NULL_HANDLE || g_lt.vk == nullptr ||
        !lt_ensure_ibl_resources() || !lt_ensure_gi_dummy()) {
        return;
    }
    VkImageView sh_view = VK_NULL_HANDLE;
    if (g_lt.shadow_ready && g_lt.shadow_view != VK_NULL_HANDLE) {
        sh_view = g_lt.shadow_view;
    } else if (lt_ensure_shadow_fallback()) {
        sh_view = g_lt.shadow_dummy_view;
    } else {
        return;
    }
    VkImageLayout rl = lt_read_layout();
    // Compute passes (GI-GBuf) bind the 1x1 dummy GI view (zero hazard with GI-SSILVB) and
    // bind the previous frame's 5-mip linear HDR pyramid at binding 5 for infinite multi-bounce GI.
    // Graphics passes bind the live filtered GI texture at binding 4 and half-res SSR at binding 5.
    VkImageView gi_view = (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS &&
                           g_lt.gi_frame_live &&
                           g_lt.gi_tex_view != VK_NULL_HANDLE &&
                           g_lt.gi_tex_layout == rl)
                        ? g_lt.gi_tex_view
                        : g_lt.gi_dummy_view;

    VkImageView   b5_view    = VK_NULL_HANDLE;
    VkSampler     b5_sampler = VK_NULL_HANDLE;
    VkImageLayout b5_layout  = rl;
    if (bind_point == VK_PIPELINE_BIND_POINT_COMPUTE) {
        lt_ssr_get_prev_hdr_descriptor(&b5_view, &b5_sampler, &b5_layout);
    } else {
        lighting_get_ssr_descriptor(&b5_view, &b5_sampler, &b5_layout);
    }
    if (b5_view == VK_NULL_HANDLE || b5_sampler == VK_NULL_HANDLE || g_lt.shadow_raw_sampler == VK_NULL_HANDLE) {
        return;
    }

    VkDescriptorImageInfo infos[6] = {
        { .sampler = g_lt.shadow_sampler,     .imageView = sh_view,          .imageLayout = rl },
        { .sampler = g_lt.ibl_env_sampler,    .imageView = g_lt.ibl_env_view, .imageLayout = rl },
        { .sampler = g_lt.ibl_lut_sampler,    .imageView = g_lt.ibl_lut_view, .imageLayout = rl },
        { .sampler = g_lt.gi_sampler,         .imageView = gi_view,           .imageLayout = rl },
        { .sampler = b5_sampler,              .imageView = b5_view,           .imageLayout = b5_layout },
        { .sampler = g_lt.shadow_raw_sampler, .imageView = sh_view,           .imageLayout = rl },
    };
    VkWriteDescriptorSet writes[6] = {
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1u,
            .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &infos[0],
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2u,
            .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &infos[1],
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3u,
            .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &infos[2],
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4u,
            .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &infos[3],
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5u,
            .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &infos[4],
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 6u,
            .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &infos[5],
        },
    };
    vulkan_cmd_push_descriptors(g_lt.vk, cmd, bind_point, layout, 0u, 6u, writes);
}

static void exec_gi_dummy_init(VkCommandBuffer cmd, void *user) {
    (void)user;
    if (cmd == VK_NULL_HANDLE || g_lt.vk == nullptr || g_lt.gi_dummy_img == VK_NULL_HANDLE) {
        return;
    }
    VkImageLayout dst_clear = g_lt.vk->device_info.supports_unified_image_layouts
                            ? VK_IMAGE_LAYOUT_GENERAL
                            : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    lt_transition_image(cmd, g_lt.gi_dummy_img, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                        g_lt.gi_dummy_layout, dst_clear,
                        VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                        VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkClearColorValue cv = { .float32 = { 0.0f, 0.0f, 0.0f, 1.0f } };
    VkImageSubresourceRange rng = {
        .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
        .baseMipLevel   = 0u,
        .levelCount     = 1u,
        .baseArrayLayer = 0u,
        .layerCount     = 1u,
    };
    vkCmdClearColorImage(cmd, g_lt.gi_dummy_img, dst_clear, &cv, 1u, &rng);
    VkImageLayout rl = lt_read_layout();
    lt_transition_image(cmd, g_lt.gi_dummy_img, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                        dst_clear, rl,
                        VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    g_lt.gi_dummy_layout = rl;
}

static void exec_shadow_init_noop(VkCommandBuffer cmd, void *user) {
    (void)user;
    if (cmd == VK_NULL_HANDLE || g_lt.vk == nullptr || g_lt.shadow_img == VK_NULL_HANDLE ||
        g_lt.shadow_view == VK_NULL_HANDLE || g_lt.shadow_dim == 0u) {
        return;
    }
    VkImageLayout attach_lay = lt_shadow_attach_layout();
    lt_transition_image(cmd, g_lt.shadow_img, VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u,
                        g_lt.shadow_layout, attach_lay,
                        VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
    VkRenderingAttachmentInfo depth_att = {
        .sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView   = g_lt.shadow_view,
        .imageLayout = attach_lay,
        .loadOp      = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp     = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue  = { .depthStencil = { .depth = 1.0f, .stencil = 0u } },
    };
    VkRenderingInfo ri = {
        .sType            = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea       = { .offset = { 0, 0 }, .extent = { g_lt.shadow_dim, g_lt.shadow_dim } },
        .layerCount       = 1u,
        .pDepthAttachment = &depth_att,
    };
    vkCmdBeginRendering(cmd, &ri);
    vkCmdEndRendering(cmd);
    VkImageLayout rl = lt_read_layout();
    lt_transition_image(cmd, g_lt.shadow_img, VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u,
                        attach_lay, rl,
                        VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    g_lt.shadow_layout = rl;
}

static void exec_shadow_fallback_init(VkCommandBuffer cmd, void *user) {
    (void)user;
    if (cmd == VK_NULL_HANDLE || g_lt.vk == nullptr || g_lt.shadow_dummy_img == VK_NULL_HANDLE ||
        g_lt.shadow_dummy_view == VK_NULL_HANDLE) {
        return;
    }
    VkImageLayout attach_lay = lt_shadow_attach_layout();
    lt_transition_image(cmd, g_lt.shadow_dummy_img, VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u,
                        g_lt.shadow_dummy_layout, attach_lay,
                        VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
    VkRenderingAttachmentInfo depth_att = {
        .sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView   = g_lt.shadow_dummy_view,
        .imageLayout = attach_lay,
        .loadOp      = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp     = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue  = { .depthStencil = { .depth = 1.0f, .stencil = 0u } },
    };
    VkRenderingInfo ri = {
        .sType            = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea       = { .offset = { 0, 0 }, .extent = { 1u, 1u } },
        .layerCount       = 1u,
        .pDepthAttachment = &depth_att,
    };
    vkCmdBeginRendering(cmd, &ri);
    vkCmdEndRendering(cmd);
    VkImageLayout read_lay = lt_read_layout();
    lt_transition_image(cmd, g_lt.shadow_dummy_img, VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u,
                        attach_lay, read_lay,
                        VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    g_lt.shadow_dummy_layout = read_lay;
}

static void exec_gi_gbuf(VkCommandBuffer cmd, void *user) {
    const LightingGraphCtx *ctx = (const LightingGraphCtx *)user;
    LightingComputePush push = { .env_bda = ctx->env_bda };
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_lt.pipe_gbuf[ctx->gi_variant & 3u]);
    lighting_bind_shadow(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_lt.gbuf_layout);
    vulkan_cmd_push(cmd, g_lt.gbuf_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof push, &push);
    vkCmdDispatch(cmd, (ctx->gi_w + 7u) / 8u, (ctx->gi_h + 7u) / 8u, 1u);
}

static void exec_gi_hrc(VkCommandBuffer cmd, void *user) {
    const LightingGraphCtx *ctx = (const LightingGraphCtx *)user;
    LightingComputePush push = { .env_bda = ctx->env_bda };
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_lt.pipe_hrc[ctx->gi_variant & 3u]);
    for (int c = (int)K_LIGHTING_MAX_CASCADES - 1; c >= 0; --c) {
        uint32_t uc    = (uint32_t)c;
        uint32_t cw    = ctx->hrc_w0 >> uc;
        uint32_t ch    = ctx->hrc_h0 >> uc;
        if (cw == 0u) cw = 1u;
        if (ch == 0u) ch = 1u;
        uint32_t m_cnt = 4u << uc;
        uint32_t tx    = cw * m_cnt;

        push.cascade_idx = uc;
        vulkan_cmd_push(cmd, g_lt.comp_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof push, &push);
        vkCmdDispatch(cmd, (tx + 7u) / 8u, (ch + 7u) / 8u, 1u);

        if (c > 0) {
            lt_cmd_compute_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                   VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        }
    }
}

static void exec_gi_ssilvb(VkCommandBuffer cmd, void *user) {
    const LightingGraphCtx *ctx = (const LightingGraphCtx *)user;
    LightingComputePush push = { .env_bda = ctx->env_bda };

    // Transition hardware-tiled GI output image to GENERAL for storage write in denoise pass
    lt_transition_image(cmd, g_lt.gi_tex_img, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                        g_lt.gi_tex_layout, VK_IMAGE_LAYOUT_GENERAL,
                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_NONE,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    g_lt.gi_tex_layout = VK_IMAGE_LAYOUT_GENERAL;

    VkDescriptorImageInfo out_info = {
        .sampler     = VK_NULL_HANDLE,
        .imageView   = g_lt.gi_tex_view,
        .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
    };
    VkWriteDescriptorSet out_write = {
        .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstBinding      = 0u,
        .descriptorCount = 1u,
        .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        .pImageInfo      = &out_info,
    };
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_lt.pipe_ssilvb[0]);
    vulkan_cmd_push_descriptors(g_lt.vk, cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                g_lt.ssilvb_layout, 0u, 1u, &out_write);
    push.flags = 0u;
    vulkan_cmd_push(cmd, g_lt.ssilvb_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof push, &push);
    vkCmdDispatch(cmd, (ctx->gi_w + 7u) / 8u, (ctx->gi_h + 7u) / 8u, 1u);

    lt_cmd_compute_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_lt.pipe_ssilvb[1]);
    push.flags = 1u;
    vulkan_cmd_push(cmd, g_lt.ssilvb_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof push, &push);
    vkCmdDispatch(cmd, (ctx->gi_w + 7u) / 8u, (ctx->gi_h + 7u) / 8u, 1u);

    VkImageLayout rl = lt_read_layout();
    lt_transition_image(cmd, g_lt.gi_tex_img, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                        VK_IMAGE_LAYOUT_GENERAL, rl,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    g_lt.gi_tex_layout = rl;

    lt_cmd_compute_barrier(cmd,
                           VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
}

void lighting_prepare(RgGraph *g, uint32_t width, uint32_t height) {
    if (g == nullptr) {
        return;
    }

    // Initialize tiny 1x1 fallback shadow and GI views whenever lighting_prepare is active
    // (including 2D worlds whose plane shader binds the shared lighting descriptor set; empty
    // World 0 bypasses lighting_prepare completely and allocates 0 bytes). 3D worlds with shadow
    // casters lazily allocate the full CSM atlas in lighting_shadow_begin_atlas.
    RgResHandle sh_res = RG_INVALID_RES;
    if (g_lt.vk != nullptr) {
        if (g_lt.shadow_ready && g_lt.shadow_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
            rg_add_pass(g, "ShadowInit", RG_PASS_SHADOW, nullptr, 0u, exec_shadow_init_noop, nullptr);
        } else if (!g_lt.shadow_ready && lt_ensure_shadow_fallback() &&
                   g_lt.shadow_dummy_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
            rg_add_pass(g, "ShadowFallbackInit", RG_PASS_SHADOW, nullptr, 0u,
                        exec_shadow_fallback_init, nullptr);
        }
        if (lt_ensure_gi_dummy() && g_lt.gi_dummy_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
            rg_add_pass(g, "GiFallbackInit", RG_PASS_GI, nullptr, 0u,
                        exec_gi_dummy_init, nullptr);
        }
        lt_ssr_ensure_fallback_in_graph(g);
    }

    const LightingRenderTier cur_tier = lighting_get_tier();
    const LightingTierConfig *tier_cfg = lighting_tier_config(cur_tier);
    if (cur_tier != g_lt.last_applied_tier) {
        g_lt.history_valid     = false;
        lt_ssr_invalidate_history();
        g_lt.last_applied_tier = cur_tier;
    }

    const bool has_3d_content = (g_lt.proxy_count > 0u) || (g_lt.scene_geom.inst_count > 0u) ||
                                (g_lt.terrain_bda != 0ull) || g_lt.has_ground;
    const bool allow_ibl_bake = has_3d_content && (g_lt.terrain_bda == 0ull) && width > 0u && height > 0u;
    lt_ibl_prepare_graph(g, allow_ibl_bake);

    if (!g_lt.env_ready || g_lt.env_buf.map == nullptr || width == 0u || height == 0u) {
        return;
    }

    uint8_t       *slice     = (uint8_t *)g_lt.env_buf.map + (size_t)g_lt.env_slot * K_LIGHTING_ENV_ALLOC_STRIDE;
    VkDeviceAddress slice_bda = lighting_env_bda();

    memcpy(slice, g_lt.mat_cpu, sizeof g_lt.mat_cpu);

    const uint32_t gi_variant     = ((g_lt.terrain_bda != 0ull) ? 1u : 0u) |
                                    ((g_lt.proxy_count > 0u) ? 2u : 0u);
    const bool     has_gi_content = (g_lt.proxy_count > 0u) || (g_lt.scene_geom.inst_count > 0u) || (g_lt.terrain_bda != 0ull);
    const bool     run_gi         = g_lt.gi_user_on && has_gi_content &&
                                    ensure_compute_pipelines(gi_variant) && ensure_gi_slab(width, height);

    if ((g_lt.terrain_bda != 0ull) != (g_lt.prev_terrain_bda != 0ull) || g_lt.has_ground != g_lt.prev_has_ground) {
        g_lt.history_valid = false;
    }
    g_lt.prev_terrain_bda = g_lt.terrain_bda;
    g_lt.prev_has_ground  = g_lt.has_ground;

    // Ensure 16x16 Screen-Tile 128-Bit Compute Light Culler resources before writing LightingExtBlock
    // (actual dispatch is scheduled after GI-GBuf when GI is active so LightCull performs 2.5D Z culling!)
    const bool culled_lights = lt_light_cull_ensure(width, height);
    const bool ibl_live      = (g_lt.ibl_ready || (allow_ibl_bake && g_lt.ibl_res_ready)) &&
                               (g_lt.ibl_sh_buf.address != 0ull);

    const uint32_t curr_ping = g_lt.ping_index & 1u;
    const uint32_t prev_ping = (curr_ping ^ 1u);

    float px_world  = 1.0f / fmaxf(g_lt.curr_cam.zoom, 1.0e-4f);
    float thick_w   = (g_lt.terrain_bda != 0ull) ? fmaxf(px_world * 14.0f, 18.0f)
                                                 : fmaxf(px_world * 20.0f, 32.0f);
    float gi_boost  = (g_lt.terrain_bda != 0ull) ? 0.92f : 1.15f;
    float ao_str    = (g_lt.terrain_bda != 0ull) ? 0.85f : 0.90f;
    float radius_px = (g_lt.oracle_mode == LIGHTING_ORACLE_DISCRETE_HIGH) ? 48.0f : 38.0f;

    const bool has_prev_hdr = lt_ssr_has_valid_prev_hdr(width, height) && (g_lt.terrain_bda == 0ull);
    const bool want_ssr     = run_gi && has_prev_hdr && tier_cfg->enable_ssr;
    const bool wide_gamut   = tier_cfg->wide_gamut_rec2020 && (g_lt.debug_view == LIGHTING_DEBUG_LIT);

    uint32_t scene_flags = (((uint32_t)g_lt.debug_view & 0xFu) << K_LIGHTING_DEBUG_SHIFT) |
                           (((uint32_t)cur_tier & 0x3u) << K_LIGHTING_TIER_SHIFT);
    if (g_lt.shadow_rendered) {
        scene_flags |= K_LIGHTING_FLAG_HAS_SHADOW;
        if (g_lt.ext_cpu.csm_count > 1u) {
            scene_flags |= K_LIGHTING_FLAG_HAS_CSM;
        }
    }
    if (run_gi) {
        scene_flags |= K_LIGHTING_FLAG_FILT_IN_GBUF;
        if (g_lt.gi_tex_view != VK_NULL_HANDLE) {
            scene_flags |= K_LIGHTING_FLAG_HAS_GI_TEX;
        }
    }
    if (ibl_live) {
        scene_flags |= K_LIGHTING_FLAG_HAS_IBL;
    }
    if (wide_gamut) {
        scene_flags |= K_LIGHTING_FLAG_WIDE_GAMUT;
    }
    if (want_ssr) {
        scene_flags |= K_LIGHTING_FLAG_HAS_SSR_TEX;
    }
    if (has_prev_hdr && tier_cfg->enable_prev_hdr_gi) {
        scene_flags |= K_LIGHTING_FLAG_HAS_PREV_HDR;
    }

    LightingFrameHeader hdr = {
        .magic            = K_LIGHTING_MAGIC,
        .gi_enabled       = run_gi ? 1u : 0u,
        .oracle_mode      = g_lt.oracle_mode,
        .frame_index      = g_lt.frame_index,
        .full_width       = width,
        .full_height      = height,
        .gi_width         = run_gi ? g_lt.gi_w : 0u,
        .gi_height        = run_gi ? g_lt.gi_h : 0u,
        .hrc_w0           = run_gi ? g_lt.hrc_w0 : 0u,
        .hrc_h0           = run_gi ? g_lt.hrc_h0 : 0u,
        .proxy_count      = g_lt.proxy_count,
        .has_ground       = g_lt.has_ground ? 1u : 0u,
        .ground_z         = g_lt.ground_z,
        .ground_r         = g_lt.ground_alb[0],
        .ground_g         = g_lt.ground_alb[1],
        .ground_b         = g_lt.ground_alb[2],
        .proxies_bda      = g_lt.proxy_count > 0u ? (slice_bda + K_LIGHTING_PROXIES_OFFSET) : 0ull,
        .gbuf_bda         = run_gi ? (g_lt.gi_slab.address + g_lt.off_gbuf) : 0ull,
        .hrc_bda          = run_gi ? (g_lt.gi_slab.address + g_lt.off_hrc)  : 0ull,
        .gi_curr_bda      = run_gi ? (g_lt.gi_slab.address + g_lt.off_gi[curr_ping]) : 0ull,
        .gi_prev_bda      = (run_gi && g_lt.history_valid) ? (g_lt.gi_slab.address + g_lt.off_gi[prev_ping]) : 0ull,
        .terrain_dir_bda  = g_lt.terrain_bda,
        .scene_hiz_bda    = g_lt.scene_hiz_bda,
        .elev_base_m      = g_lt.elev_base_m,
        .vertical_scale   = g_lt.vert_scale,
        .history_valid    = (run_gi && g_lt.history_valid) ? 1u : 0u,
        .ssilvb_slices    = g_lt.ssilvb_slices,
        .ssilvb_steps     = g_lt.ssilvb_steps,
        .hrc_cascades     = K_LIGHTING_MAX_CASCADES,
        .qx               = g_lt.curr_cam.qx,
        .qy               = g_lt.curr_cam.qy,
        .qz               = g_lt.curr_cam.qz,
        .qw               = g_lt.curr_cam.qw,
        .cam_x            = g_lt.curr_cam.cam_x,
        .cam_y            = g_lt.curr_cam.cam_y,
        .cam_z            = g_lt.curr_cam.cam_z,
        .zoom             = g_lt.curr_cam.zoom,
        .prev_qx          = g_lt.prev_cam.qx,
        .prev_qy          = g_lt.prev_cam.qy,
        .prev_qz          = g_lt.prev_cam.qz,
        .prev_qw          = g_lt.prev_cam.qw,
        .prev_cam_x       = g_lt.prev_cam.cam_x,
        .prev_cam_y       = g_lt.prev_cam.cam_y,
        .prev_cam_z       = g_lt.prev_cam.cam_z,
        .prev_zoom        = g_lt.prev_cam.zoom,
        .gi_intensity     = gi_boost,
        .ao_strength      = ao_str,
        .ssilvb_radius_px = radius_px,
        .thickness_world  = thick_w,
        .hrc_offset_rays  = {
            g_lt.hrc_offsets[0], g_lt.hrc_offsets[1], g_lt.hrc_offsets[2], g_lt.hrc_offsets[3],
        },
        .scene_geom_bda   = (g_lt.scene_geom.inst_count > 0u) ? (slice_bda + K_LIGHTING_SCENE_OFFSET) : 0ull,
        .scene_inst_count = g_lt.scene_geom.inst_count,
        .scene_flags      = scene_flags,
    };

    g_lt.shadow_cpu.persp          = g_lt.curr_cam.persp;
    g_lt.shadow_cpu.prev_persp     = g_lt.prev_cam.persp;
    g_lt.shadow_cpu.shadow_enabled = g_lt.shadow_rendered ? 1u : 0u;

    ensure_sun_defaults();
    g_lt.ext_cpu.ibl_ready        = ibl_live ? 1u : 0u;
    g_lt.ext_cpu.ibl_mip_count    = K_LIGHTING_IBL_ENV_MIPS;
    g_lt.ext_cpu.ibl_sh_bda       = ibl_live ? g_lt.ibl_sh_buf.address : 0ull;
    g_lt.ext_cpu.lights_bda       = g_lt.light_count > 0u ? (slice_bda + K_LIGHTING_LIGHTS_OFFSET) : 0ull;
    g_lt.ext_cpu.tile_mask_bda    = culled_lights ? g_lt.tile_mask_buf.address : 0ull;
    g_lt.ext_cpu.light_count      = g_lt.light_count;
    g_lt.ext_cpu.tile_count_x     = culled_lights ? g_lt.tile_w : 0u;
    g_lt.ext_cpu.tile_count_y     = culled_lights ? g_lt.tile_h : 0u;
    g_lt.ext_cpu.tile_cull_active = culled_lights ? 1u : 0u;
    g_lt.ext_cpu.ibl_intensity    = 1.0f;
    g_lt.ext_cpu.sky_turbidity    = g_lt.sky_turbidity;
    g_lt.ext_cpu.sky_sun_elev_rad = g_lt.sun_elev_rad;
    g_lt.ext_cpu.sky_sun_azim_rad = g_lt.sun_azim_rad;
    g_lt.ext_cpu.ext_magic        = K_LIGHTING_EXT_MAGIC;
    g_lt.ext_cpu.gi_tile_max      = run_gi ? g_lt.gi_tile_max : 0u;
    g_lt.ext_cpu.gi_tiles_bda     = (run_gi && g_lt.gi_tile_max > 0u)
                                  ? (g_lt.gi_slab.address + g_lt.off_tiles) : 0ull;
    g_lt.ext_cpu.ssr_rgh_thresh     = fmaxf(tier_cfg->ssr_roughness_max, 0.25f) + 0.08f;
    g_lt.ext_cpu.fog_density        = g_lt.fog_density;
    g_lt.ext_cpu.fog_height_falloff = g_lt.fog_height_falloff;
    g_lt.ext_cpu.fog_base_z         = g_lt.fog_base_z;
    g_lt.ext_cpu.fog_sun_scatter    = g_lt.fog_sun_scatter;
    g_lt.ext_cpu.fog_color[0]       = g_lt.fog_color[0];
    g_lt.ext_cpu.fog_color[1]       = g_lt.fog_color[1];
    g_lt.ext_cpu.fog_color[2]       = g_lt.fog_color[2];
    g_lt.ext_cpu.fog_max_opacity    = g_lt.fog_max_opacity;

    memcpy(slice + K_LIGHTING_HEADER_OFFSET, &hdr, sizeof hdr);
    memcpy(slice + K_LIGHTING_SHADOW_OFFSET, &g_lt.shadow_cpu, sizeof g_lt.shadow_cpu);
    memcpy(slice + K_LIGHTING_EXT_OFFSET,    &g_lt.ext_cpu, sizeof g_lt.ext_cpu);
    if (g_lt.proxy_count > 0u) {
        memcpy(slice + K_LIGHTING_PROXIES_OFFSET,
               g_lt.proxies, (size_t)g_lt.proxy_count * sizeof(LightingProxy));
    }
    if (g_lt.light_count > 0u) {
        LightingLightGpu *dst_lights = (LightingLightGpu *)(slice + K_LIGHTING_LIGHTS_OFFSET);
        for (uint32_t i = 0u; i < g_lt.light_count; ++i) {
            LightingLightGpu l = g_lt.lights[i];
            // Pre-normalize emission direction once on CPU (eliminates per-pixel normalize() in shader!)
            const float d2 = l.dir[0] * l.dir[0] + l.dir[1] * l.dir[1] + l.dir[2] * l.dir[2];
            if (d2 > 1.0e-10f) {
                const float inv_d = 1.0f / sqrtf(d2);
                l.dir[0] *= inv_d;
                l.dir[1] *= inv_d;
                l.dir[2] *= inv_d;
            }
            // Pre-convert light color to working space (Rec.2020 when wide_gamut, else clamped Rec.709)
            const float cr = fmaxf(l.color[0], 0.0f);
            const float cg = fmaxf(l.color[1], 0.0f);
            const float cb = fmaxf(l.color[2], 0.0f);
            if (wide_gamut) {
                l.color[0] = fmaxf(0.6274038959f * cr + 0.3292830384f * cg + 0.0433130657f * cb, 0.0f);
                l.color[1] = fmaxf(0.0690972894f * cr + 0.9195403951f * cg + 0.0113623156f * cb, 0.0f);
                l.color[2] = fmaxf(0.0163914389f * cr + 0.0880133079f * cg + 0.8955952532f * cb, 0.0f);
            } else {
                l.color[0] = cr;
                l.color[1] = cg;
                l.color[2] = cb;
            }
            l.flags |= K_LIGHTING_LIGHT_PREPROCESSED;
            dst_lights[i] = l;
        }
    }
    if (g_lt.scene_geom.inst_count > 0u) {
        LightingSceneGeom sg = g_lt.scene_geom;
        sg.bounds_bda = slice_bda + K_LIGHTING_BOUNDS_OFFSET;
        memcpy(slice + K_LIGHTING_SCENE_OFFSET, &sg, sizeof sg);
        memcpy(slice + K_LIGHTING_BOUNDS_OFFSET, g_lt.scene_bounds,
               (size_t)g_lt.scene_geom.inst_count * sizeof(g_lt.scene_bounds[0]));
    }

    if (!run_gi) {
        if (culled_lights) {
            lt_light_cull_schedule(g, RG_INVALID_RES, slice_bda, 0u);
        }
        g_lt.gi_frame_live = false;
        g_lt.history_valid = false;
        return;
    }

    g_lt.lg_ctx.env_bda     = slice_bda;
    g_lt.lg_ctx.gi_w        = g_lt.gi_w;
    g_lt.lg_ctx.gi_h        = g_lt.gi_h;
    g_lt.lg_ctx.hrc_w0      = g_lt.hrc_w0;
    g_lt.lg_ctx.hrc_h0      = g_lt.hrc_h0;
    g_lt.lg_ctx.gi_variant  = gi_variant;

    RgResHandle gi_gbuf = rg_import_buffer(g, "GiGbuf", VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE);
    RgResHandle gi_hrc  = rg_import_buffer(g, "GiHrc",  VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE);
    RgResHandle gi_out  = rg_import_buffer(g, "GiOut",  VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE);
    if (g_lt.frame_index > 0u) {
        rg_set_prior_access(g, gi_gbuf,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
    }

    RgAccess acc_gbuf[2] = {
        { gi_gbuf, RG_USE_COMPUTE_WRITE },
        { RG_INVALID_RES, RG_USE_NONE },
    };
    uint32_t acc_gbuf_n = 1u;
    if (sh_res != RG_INVALID_RES) {
        acc_gbuf[acc_gbuf_n++] = (RgAccess){ sh_res, RG_USE_COMPUTE_SAMPLED };
    }
    rg_add_pass(g, "GI-GBuf", RG_PASS_GI, acc_gbuf, acc_gbuf_n, exec_gi_gbuf, &g_lt.lg_ctx);

    // Schedule 2.5D Depth-Bounded LightCull right after GI-GBuf (reads gi_gbuf alongside GI-HRC & SSR!)
    if (culled_lights) {
        const uint32_t lc_flags = 1u | (g_lt.has_lit_translucent ? 2u : 0u);
        lt_light_cull_schedule(g, gi_gbuf, slice_bda, lc_flags);
    }

    RgAccess acc_hrc[] = {
        { gi_gbuf, RG_USE_COMPUTE_READ },
        { gi_hrc,  RG_USE_COMPUTE_WRITE },
    };
    rg_add_pass(g, "GI-HRC", RG_PASS_GI, acc_hrc, 2u, exec_gi_hrc, &g_lt.lg_ctx);

    // Schedule SSR-VNDF alongside GI-HRC (both read gi_gbuf with zero RAW hazard vs GI-SSILVB!)
    if (want_ssr) {
        (void)lt_ssr_prepare_graph(g, gi_gbuf, width, height, g_lt.gi_w, g_lt.gi_h, slice_bda);
    }

    RgAccess acc_ssilvb[] = {
        { gi_gbuf, RG_USE_COMPUTE_RW },
        { gi_hrc,  RG_USE_COMPUTE_READ },
        { gi_out,  RG_USE_COMPUTE_WRITE },
    };
    rg_add_pass(g, "GI-SSILVB", RG_PASS_GI, acc_ssilvb, 3u, exec_gi_ssilvb, &g_lt.lg_ctx);

    g_lt.gi_frame_live = true;
    g_lt.history_valid = true;
    g_lt.gi_last_point = g_lt.cur_point;
    g_lt.ping_index    = prev_ping;
    g_lt.frame_index  += 1u;
}

void lighting_set_gi_enabled(bool enabled) {
    if (g_lt.gi_user_on == enabled) {
        return;
    }
    g_lt.gi_user_on = enabled;
    if (!g_lt.gi_user_on) {
        g_lt.history_valid = false;
        g_lt.gi_frame_live = false;
    }
    printf("[Lighting] Global Illumination (SSILVB + HRC): %s\n",
           g_lt.gi_user_on ? "ON" : "OFF");
    fflush(stdout);
}

bool lighting_toggle_gi(void) {
    lighting_set_gi_enabled(!g_lt.gi_user_on);
    return true;
}

void lighting_get_stats(LightingBenchStats *out_stats) {
    if (out_stats == nullptr) {
        return;
    }
    uint64_t bda_total = 0ull;
    if (g_lt.env_ready) {
        bda_total += (uint64_t)g_lt.env_buf.bytes;
    }
    if (g_lt.gi_slab.buffer != VK_NULL_HANDLE) {
        bda_total += (uint64_t)g_lt.gi_slab.bytes;
    }
    if (g_lt.ibl_sh_buf.buffer != VK_NULL_HANDLE) {
        bda_total += (uint64_t)g_lt.ibl_sh_buf.bytes;
    }
    if (g_lt.tile_mask_buf.buffer != VK_NULL_HANDLE) {
        bda_total += (uint64_t)g_lt.tile_mask_buf.bytes;
    }
    *out_stats = (LightingBenchStats){
        .gi_enabled     = g_lt.gi_user_on && g_lt.gi_frame_live,
        .ibl_ready      = g_lt.ibl_ready,
        .ssr_active     = lighting_tier_config(lighting_get_tier())->enable_ssr && (lt_ssr_vram_bytes() > 0ull),
        .active_tier    = lighting_get_tier(),
        .oracle_mode    = g_lt.oracle_mode,
        .gi_width       = g_lt.gi_frame_live ? g_lt.gi_w : 0u,
        .gi_height      = g_lt.gi_frame_live ? g_lt.gi_h : 0u,
        .hrc_probes_c0  = g_lt.gi_frame_live ? (g_lt.hrc_w0 * g_lt.hrc_h0) : 0u,
        .hrc_total_rays = g_lt.gi_frame_live ? g_lt.hrc_total_rays : 0u,
        .ssilvb_slices  = g_lt.ssilvb_slices,
        .ssilvb_steps   = g_lt.ssilvb_steps,
        .active_proxies = g_lt.proxy_count,
        .active_lights  = g_lt.light_count,
        .csm_cascades   = g_lt.shadow_rendered ? g_lt.ext_cpu.csm_count : 0u,
        .bda_bytes      = bda_total,
        .ssr_vram_bytes = lt_ssr_vram_bytes(),
    };
}

LightingDebugView lighting_debug_view(void) {
    return g_lt.debug_view;
}

const char *lighting_debug_view_name(LightingDebugView view) {
    switch (view) {
    case LIGHTING_DEBUG_LIT:       return "Lit PBR";
    case LIGHTING_DEBUG_ALBEDO:    return "Albedo";
    case LIGHTING_DEBUG_NORMALS:   return "World Normals";
    case LIGHTING_DEBUG_ROUGHNESS: return "Roughness";
    case LIGHTING_DEBUG_DEPTH:     return "Linear Depth";
    case LIGHTING_DEBUG_GI:        return "Indirect GI";
    case LIGHTING_DEBUG_AO:        return "32b VBAO";
    case LIGHTING_DEBUG_SHADOW:    return "Shadow Vis";
    case LIGHTING_DEBUG_MESHLETS:  return "Meshlet IDs";
    case LIGHTING_DEBUG_CASCADES:  return "CSM Cascades";
    case LIGHTING_DEBUG_COUNT:
    default:                       return "Lit PBR";
    }
}

LightingDebugView lighting_cycle_debug_view(bool reset_to_lit) {
    if (reset_to_lit) {
        g_lt.debug_view = LIGHTING_DEBUG_LIT;
    } else {
        uint32_t next   = ((uint32_t)g_lt.debug_view + 1u) % (uint32_t)LIGHTING_DEBUG_COUNT;
        g_lt.debug_view = (LightingDebugView)next;
    }
    printf("[DebugView] %s (%u/%u)\n",
           lighting_debug_view_name(g_lt.debug_view),
           (unsigned)g_lt.debug_view,
           (unsigned)(LIGHTING_DEBUG_COUNT - 1u));
    fflush(stdout);
    return g_lt.debug_view;
}
