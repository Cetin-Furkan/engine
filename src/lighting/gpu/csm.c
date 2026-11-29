#include "lighting_gpu_int.h"
#include <math.h>
#include <string.h>

void lt_transition_image(VkCommandBuffer cmd, VkImage img, VkImageAspectFlags aspect,
                         uint32_t base_mip, uint32_t mip_count,
                         VkImageLayout old_layout, VkImageLayout new_layout,
                         VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                         VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) {
    if (cmd == VK_NULL_HANDLE || img == VK_NULL_HANDLE) {
        return;
    }
    VkImageMemoryBarrier2 bar = {
        .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask        = src_stage,
        .srcAccessMask       = src_access,
        .dstStageMask        = dst_stage,
        .dstAccessMask       = dst_access,
        .oldLayout           = old_layout,
        .newLayout           = new_layout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image               = img,
        .subresourceRange    = {
            .aspectMask     = aspect,
            .baseMipLevel   = base_mip,
            .levelCount     = mip_count,
            .baseArrayLayer = 0u,
            .layerCount     = 1u,
        },
    };
    VkDependencyInfo dep = {
        .sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = 1u,
        .pImageMemoryBarriers    = &bar,
    };
    vkCmdPipelineBarrier2(cmd, &dep);
}

VkImageLayout lt_shadow_attach_layout(void) {
    return (g_lt.vk != nullptr && g_lt.vk->device_info.supports_unified_image_layouts)
        ? VK_IMAGE_LAYOUT_GENERAL
        : VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
}

bool lt_ensure_shadow_dsl(void) {
    if (g_lt.shadow_dsl != VK_NULL_HANDLE) {
        return true;
    }
    if (g_lt.vk == nullptr || g_lt.vk->device == VK_NULL_HANDLE) {
        return false;
    }
    VulkanContext *vk = g_lt.vk;

    // Unified Set 0 push descriptor layout:
    //   binding 1 = 2x2 4-Cascade Shadow Atlas (Sampler2DShadow — hardware PCF)
    //   binding 2 = Octahedral Pre-Filtered Specular IBL Mip-Chain (Sampler2D)
    //   binding 3 = Compute Split-Sum BRDF Integration LUT (Sampler2D)
    //   binding 4 = Hardware-Tiled Filtered RGBA16F GI + VBAO Texture (Sampler2D)
    //   binding 5 = Half-Res Bounded-VNDF SSR (Graphics) / 5-Mip prev_hdr Radiance (GI-GBuf Compute)
    //   binding 6 = 2x2 4-Cascade Raw Depth Alias (Sampler2D — zero-VRAM blocker search for PCSS!)
    VkDescriptorSetLayoutBinding binds[6] = {
        {
            .binding         = 1u,
            .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1u,
            .stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
        },
        {
            .binding         = 2u,
            .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1u,
            .stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
        },
        {
            .binding         = 3u,
            .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1u,
            .stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
        },
        {
            .binding         = 4u,
            .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1u,
            .stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
        },
        {
            .binding         = 5u,
            .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1u,
            .stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
        },
        {
            .binding         = 6u,
            .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1u,
            .stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT,
        },
    };
    VkDescriptorSetLayoutCreateInfo dsl_ci = {
        .sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .flags        = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
        .bindingCount = 6u,
        .pBindings    = binds,
    };
    if (vkCreateDescriptorSetLayout(vk->device, &dsl_ci, nullptr, &g_lt.shadow_dsl) != VK_SUCCESS) {
        g_lt.shadow_dsl = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

static bool lt_ensure_shadow_sampler(VulkanContext *vk) {
    if (g_lt.shadow_sampler == VK_NULL_HANDLE) {
        VkSamplerCreateInfo samp_ci = {
            .sType         = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .magFilter     = VK_FILTER_LINEAR,
            .minFilter     = VK_FILTER_LINEAR,
            .mipmapMode    = VK_SAMPLER_MIPMAP_MODE_NEAREST,
            .addressModeU  = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
            .addressModeV  = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
            .addressModeW  = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
            .compareEnable = VK_TRUE,
            .compareOp     = VK_COMPARE_OP_LESS_OR_EQUAL,
            .minLod        = 0.0f,
            .maxLod        = 1.0f,
            .borderColor   = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
        };
        if (vkCreateSampler(vk->device, &samp_ci, nullptr, &g_lt.shadow_sampler) != VK_SUCCESS) {
            g_lt.shadow_sampler = VK_NULL_HANDLE;
            return false;
        }
    }
    if (g_lt.shadow_raw_sampler == VK_NULL_HANDLE) {
        VkSamplerCreateInfo raw_ci = {
            .sType         = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .magFilter     = VK_FILTER_NEAREST,
            .minFilter     = VK_FILTER_NEAREST,
            .mipmapMode    = VK_SAMPLER_MIPMAP_MODE_NEAREST,
            .addressModeU  = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
            .addressModeV  = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
            .addressModeW  = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
            .compareEnable = VK_FALSE,
            .minLod        = 0.0f,
            .maxLod        = 0.0f,
            .borderColor   = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
        };
        if (vkCreateSampler(vk->device, &raw_ci, nullptr, &g_lt.shadow_raw_sampler) != VK_SUCCESS) {
            g_lt.shadow_raw_sampler = VK_NULL_HANDLE;
            return false;
        }
    }
    return true;
}

static bool lt_create_depth_2d(VulkanContext *vk, uint32_t dim, float priority,
                               VkImage *out_img, VkDeviceMemory *out_mem, VkImageView *out_view) {
    VkImageCreateInfo img_ci = {
        .sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType     = VK_IMAGE_TYPE_2D,
        .format        = VK_FORMAT_D32_SFLOAT,
        .extent        = { .width = dim, .height = dim, .depth = 1u },
        .mipLevels     = 1u,
        .arrayLayers   = 1u,
        .samples       = VK_SAMPLE_COUNT_1_BIT,
        .tiling        = VK_IMAGE_TILING_OPTIMAL,
        .usage         = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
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
        vkFreeMemory(vk->device, *out_mem, nullptr);
        vkDestroyImage(vk->device, *out_img, nullptr);
        *out_img = VK_NULL_HANDLE;
        *out_mem = VK_NULL_HANDLE;
        return false;
    }

    VkImageViewCreateInfo view_ci = {
        .sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image    = *out_img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format   = VK_FORMAT_D32_SFLOAT,
        .subresourceRange = {
            .aspectMask     = VK_IMAGE_ASPECT_DEPTH_BIT,
            .baseMipLevel   = 0u,
            .levelCount     = 1u,
            .baseArrayLayer = 0u,
            .layerCount     = 1u,
        },
    };
    if (vkCreateImageView(vk->device, &view_ci, nullptr, out_view) != VK_SUCCESS) {
        vkFreeMemory(vk->device, *out_mem, nullptr);
        vkDestroyImage(vk->device, *out_img, nullptr);
        *out_img  = VK_NULL_HANDLE;
        *out_mem  = VK_NULL_HANDLE;
        *out_view = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

bool lt_ensure_shadow_fallback(void) {
    if (g_lt.shadow_dummy_ready && g_lt.shadow_dsl != VK_NULL_HANDLE &&
        g_lt.shadow_dummy_view != VK_NULL_HANDLE && g_lt.shadow_sampler != VK_NULL_HANDLE &&
        g_lt.shadow_raw_sampler != VK_NULL_HANDLE) {
        return true;
    }
    if (!lt_ensure_shadow_dsl() || !lt_ensure_shadow_sampler(g_lt.vk)) {
        return false;
    }
    if (g_lt.shadow_dummy_img == VK_NULL_HANDLE) {
        if (!lt_create_depth_2d(g_lt.vk, 1u, 0.25f,
                                &g_lt.shadow_dummy_img, &g_lt.shadow_dummy_mem, &g_lt.shadow_dummy_view)) {
            return false;
        }
        g_lt.shadow_dummy_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    }
    g_lt.shadow_dummy_ready = true;
    return true;
}

bool lt_ensure_shadow_resources(void) {
    if (g_lt.shadow_ready && g_lt.shadow_dsl != VK_NULL_HANDLE &&
        g_lt.shadow_view != VK_NULL_HANDLE && g_lt.shadow_sampler != VK_NULL_HANDLE &&
        g_lt.shadow_raw_sampler != VK_NULL_HANDLE) {
        return true;
    }
    if (!lt_ensure_shadow_dsl() || !lt_ensure_shadow_sampler(g_lt.vk)) {
        return false;
    }
    if (g_lt.shadow_img == VK_NULL_HANDLE) {
        uint32_t dim = g_lt.shadow_dim >= 512u ? g_lt.shadow_dim : K_LT_ATLAS_DIM_UMA;
        g_lt.shadow_dim = dim;
        if (!lt_create_depth_2d(g_lt.vk, dim, 1.0f,
                                &g_lt.shadow_img, &g_lt.shadow_mem, &g_lt.shadow_view)) {
            return false;
        }
        g_lt.shadow_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    }
    g_lt.shadow_ready = true;
    return true;
}

void lt_csm_shutdown(VulkanContext *vk) {
    if (vk != nullptr && vk->device != VK_NULL_HANDLE) {
        if (g_lt.shadow_sampler != VK_NULL_HANDLE) {
            vkDestroySampler(vk->device, g_lt.shadow_sampler, nullptr);
        }
        if (g_lt.shadow_raw_sampler != VK_NULL_HANDLE) {
            vkDestroySampler(vk->device, g_lt.shadow_raw_sampler, nullptr);
        }
        if (g_lt.shadow_view != VK_NULL_HANDLE) {
            vkDestroyImageView(vk->device, g_lt.shadow_view, nullptr);
        }
        if (g_lt.shadow_img != VK_NULL_HANDLE) {
            vkDestroyImage(vk->device, g_lt.shadow_img, nullptr);
        }
        if (g_lt.shadow_mem != VK_NULL_HANDLE) {
            vkFreeMemory(vk->device, g_lt.shadow_mem, nullptr);
        }
        if (g_lt.shadow_dummy_view != VK_NULL_HANDLE) {
            vkDestroyImageView(vk->device, g_lt.shadow_dummy_view, nullptr);
        }
        if (g_lt.shadow_dummy_img != VK_NULL_HANDLE) {
            vkDestroyImage(vk->device, g_lt.shadow_dummy_img, nullptr);
        }
        if (g_lt.shadow_dummy_mem != VK_NULL_HANDLE) {
            vkFreeMemory(vk->device, g_lt.shadow_dummy_mem, nullptr);
        }
        if (g_lt.shadow_dsl != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(vk->device, g_lt.shadow_dsl, nullptr);
        }
    }
    g_lt.shadow_sampler      = VK_NULL_HANDLE;
    g_lt.shadow_raw_sampler  = VK_NULL_HANDLE;
    g_lt.shadow_view         = VK_NULL_HANDLE;
    g_lt.shadow_img          = VK_NULL_HANDLE;
    g_lt.shadow_mem          = VK_NULL_HANDLE;
    g_lt.shadow_dummy_view   = VK_NULL_HANDLE;
    g_lt.shadow_dummy_img    = VK_NULL_HANDLE;
    g_lt.shadow_dummy_mem    = VK_NULL_HANDLE;
    g_lt.shadow_dsl          = VK_NULL_HANDLE;
    g_lt.shadow_layout       = VK_IMAGE_LAYOUT_UNDEFINED;
    g_lt.shadow_dummy_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    g_lt.shadow_ready        = false;
    g_lt.shadow_dummy_ready  = false;
    g_lt.shadow_rendered     = false;
    g_lt.csm_plan_ready      = false;
}

bool lighting_prepare_csm_plan(float out_clip_vps[K_LIGHTING_CSM_CASCADES][16],
                               float out_sun_dir[3],
                               uint32_t *out_cascade_count) {
    if (out_cascade_count != nullptr) {
        *out_cascade_count = 0u;
    }
    if (g_lt.vk == nullptr || g_lt.terrain_bda != 0ull ||
        (g_lt.proxy_count == 0u && g_lt.scene_geom.inst_count == 0u)) {
        return false;
    }
    if (!g_lt.csm_plan_ready) {
        lt_populate_studio_light(&g_lt.shadow_cpu);
        uint32_t dim = g_lt.shadow_dim >= 512u ? g_lt.shadow_dim : K_LT_ATLAS_DIM_UMA;

        // Compute world-space bounding box & sphere enclosing all active 3D casters
        float bmin[3] = {  1.0e30f,  1.0e30f,  1.0e30f };
        float bmax[3] = { -1.0e30f, -1.0e30f, -1.0e30f };
        bool  have_b  = false;

        for (uint32_t i = 0u; i < g_lt.proxy_count; ++i) {
            const float *c = g_lt.proxies[i].center;
            float r = lighting_f16_to_f32(g_lt.proxies[i].bound_radius_f16);
            if (r < 1.0f) r = 120.0f;
            for (int a = 0; a < 3; ++a) {
                if (c[a] - r < bmin[a]) bmin[a] = c[a] - r;
                if (c[a] + r > bmax[a]) bmax[a] = c[a] + r;
            }
            have_b = true;
        }
        for (uint32_t i = 0u; i < g_lt.scene_geom.inst_count; ++i) {
            const float *b = g_lt.scene_bounds[i];
            float r = fmaxf(b[3], 1.0f);
            for (int a = 0; a < 3; ++a) {
                if (b[a] - r < bmin[a]) bmin[a] = b[a] - r;
                if (b[a] + r > bmax[a]) bmax[a] = b[a] + r;
            }
            have_b = true;
        }

        float sc[3] = { g_lt.curr_cam.cam_x, g_lt.curr_cam.cam_y, g_lt.curr_cam.cam_z };
        float sr    = 600.0f;
        if (have_b) {
            float ex = 0.5f * (bmax[0] - bmin[0]);
            float ey = 0.5f * (bmax[1] - bmin[1]);
            float ez = 0.5f * (bmax[2] - bmin[2]);
            sc[0] = 0.5f * (bmin[0] + bmax[0]);
            sc[1] = 0.5f * (bmin[1] + bmax[1]);
            sc[2] = 0.5f * (bmin[2] + bmax[2]);
            sr    = sqrtf(ex * ex + ey * ey + ez * ez);
        }

        lighting_csm_build_plan(g_lt.shadow_cpu.sun_dir, &g_lt.curr_cam, sc, sr,
                                dim, &g_lt.csm_plan);
        g_lt.csm_plan_ready = (g_lt.csm_plan.cascade_count > 0u);
    }
    if (!g_lt.csm_plan_ready || g_lt.csm_plan.cascade_count == 0u) {
        return false;
    }
    if (out_clip_vps != nullptr) {
        memcpy(out_clip_vps, g_lt.csm_plan.clip_vp, sizeof g_lt.csm_plan.clip_vp);
    }
    if (out_sun_dir != nullptr) {
        memcpy(out_sun_dir, g_lt.shadow_cpu.sun_dir, 3u * sizeof(float));
    }
    if (out_cascade_count != nullptr) {
        *out_cascade_count = g_lt.csm_plan.cascade_count;
    }
    return true;
}

bool lighting_shadow_begin_atlas(VkCommandBuffer cmd, uint32_t *out_cascade_count) {
    g_lt.shadow_rendered = false;
    if (out_cascade_count != nullptr) {
        *out_cascade_count = 0u;
    }
    if (cmd == VK_NULL_HANDLE || g_lt.vk == nullptr ||
        g_lt.terrain_bda != 0ull || (g_lt.proxy_count == 0u && g_lt.scene_geom.inst_count == 0u) ||
        !lt_ensure_shadow_resources()) {
        return false;
    }

    if (!lighting_prepare_csm_plan(nullptr, nullptr, nullptr)) {
        return false;
    }

    // Publish all 4 atlas cascade matrices into LightingExtBlock + fallback cascade 0 into ShadowBlock
    memcpy(g_lt.ext_cpu.csm_vp, g_lt.csm_plan.atlas_vp, sizeof g_lt.ext_cpu.csm_vp);
    memcpy(g_lt.ext_cpu.csm_uv_bounds, g_lt.csm_plan.uv_bounds, sizeof g_lt.ext_cpu.csm_uv_bounds);
    memcpy(g_lt.ext_cpu.csm_splits, g_lt.csm_plan.splits, sizeof g_lt.ext_cpu.csm_splits);
    memcpy(g_lt.ext_cpu.csm_bias, g_lt.csm_plan.bias, sizeof g_lt.ext_cpu.csm_bias);
    g_lt.ext_cpu.csm_count      = g_lt.csm_plan.cascade_count;
    g_lt.ext_cpu.csm_blend_frac = 0.12f;

    memcpy(g_lt.shadow_cpu.light_vp, g_lt.csm_plan.atlas_vp[0], sizeof g_lt.shadow_cpu.light_vp);
    g_lt.shadow_cpu.normal_bias    = g_lt.csm_plan.bias[0];
    g_lt.shadow_cpu.shadow_enabled = 1u;

    VkImageLayout attach_lay = lt_shadow_attach_layout();
    lt_transition_image(
        cmd, g_lt.shadow_img, VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u,
        g_lt.shadow_layout, attach_lay,
        g_lt.shadow_layout == VK_IMAGE_LAYOUT_UNDEFINED
            ? VK_PIPELINE_STAGE_2_NONE
            : (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT),
        g_lt.shadow_layout == VK_IMAGE_LAYOUT_UNDEFINED
            ? VK_ACCESS_2_NONE
            : VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
    g_lt.shadow_layout = attach_lay;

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

    g_lt.shadow_rendered = true;
    if (out_cascade_count != nullptr) {
        *out_cascade_count = g_lt.csm_plan.cascade_count;
    }
    return true;
}

bool lighting_shadow_bind_cascade(VkCommandBuffer cmd, uint32_t cascade_idx, float out_light_clip_vp[16]) {
    if (cmd == VK_NULL_HANDLE || out_light_clip_vp == nullptr || !g_lt.shadow_rendered ||
        cascade_idx >= g_lt.csm_plan.cascade_count) {
        return false;
    }
    const uint32_t qdim = g_lt.csm_plan.quad_dim;
    const uint32_t qx   = (cascade_idx & 1u) * qdim;
    const uint32_t qy   = (cascade_idx >> 1u) * qdim;

    VkViewport vp = {
        .x        = (float)qx,
        .y        = (float)qy,
        .width    = (float)qdim,
        .height   = (float)qdim,
        .minDepth = 0.0f,
        .maxDepth = 1.0f,
    };
    VkRect2D sc = {
        .offset = { (int32_t)qx, (int32_t)qy },
        .extent = { qdim, qdim },
    };
    vkCmdSetViewport(cmd, 0u, 1u, &vp);
    vkCmdSetScissor(cmd, 0u, 1u, &sc);
    vkCmdSetDepthBias(cmd, 1.35f, 0.0f, 1.85f);
    memcpy(out_light_clip_vp, g_lt.csm_plan.clip_vp[cascade_idx], 16u * sizeof(float));
    return true;
}

void lighting_shadow_end(VkCommandBuffer cmd) {
    if (cmd == VK_NULL_HANDLE || !g_lt.shadow_rendered) {
        return;
    }
    vkCmdEndRendering(cmd);
    VkImageLayout read_lay = lt_read_layout();
    lt_transition_image(
        cmd, g_lt.shadow_img, VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u,
        g_lt.shadow_layout, read_lay,
        VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    g_lt.shadow_layout = read_lay;
}
