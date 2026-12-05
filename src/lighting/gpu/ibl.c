#include "lighting_gpu_int.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

alignas(uint32_t) static const unsigned char k_ibl_brdf_comp_spv[] = {
#embed "lighting_ibl_brdf.comp.spv"
};
alignas(uint32_t) static const unsigned char k_ibl_env_comp_spv[] = {
#embed "lighting_ibl_env.comp.spv"
};
alignas(uint32_t) static const unsigned char k_ibl_sh_comp_spv[] = {
#embed "lighting_ibl_sh.comp.spv"
};

static_assert(sizeof k_ibl_brdf_comp_spv % 4u == 0u, "lighting_ibl_brdf.comp.spv align");
static_assert(sizeof k_ibl_env_comp_spv % 4u == 0u, "lighting_ibl_env.comp.spv align");
static_assert(sizeof k_ibl_sh_comp_spv % 4u == 0u, "lighting_ibl_sh.comp.spv align");

typedef struct IblBrdfPush {
    uint32_t dim;
    uint32_t samples;
    uint32_t pad0;
    uint32_t pad1;
} IblBrdfPush;

typedef struct IblEnvPush {
    float    sun_dir[3];
    float    turbidity;
    uint32_t dst_dim;
    uint32_t mip_idx;
    uint32_t mip_count;
    float    roughness;
} IblEnvPush;

typedef struct IblShPush {
    uint64_t sh_bda;
    uint32_t src_mip;
    uint32_t pad0;
} IblShPush;

static_assert(sizeof(IblBrdfPush) == 16u, "IblBrdfPush 16B");
static_assert(sizeof(IblEnvPush) == 32u,  "IblEnvPush 32B");
static_assert(sizeof(IblShPush) == 16u,   "IblShPush 16B");

static bool create_2d_image_devlocal(VulkanContext *vk, uint32_t dim, uint32_t mips,
                                     VkFormat fmt, VkImageUsageFlags usage,
                                     VkImage *out_img, VkDeviceMemory *out_mem) {
    VkImageCreateInfo img_ci = {
        .sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType     = VK_IMAGE_TYPE_2D,
        .format        = fmt,
        .extent        = { .width = dim, .height = dim, .depth = 1u },
        .mipLevels     = mips,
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

    VkMemoryAllocateInfo alloc_ci = {
        .sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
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
    return true;
}

static bool create_2d_view(VulkanContext *vk, VkImage img, VkFormat fmt,
                           uint32_t base_mip, uint32_t level_count, VkImageView *out_view) {
    VkImageViewCreateInfo vci = {
        .sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image    = img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format   = fmt,
        .subresourceRange = {
            .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel   = base_mip,
            .levelCount     = level_count,
            .baseArrayLayer = 0u,
            .layerCount     = 1u,
        },
    };
    if (vkCreateImageView(vk->device, &vci, nullptr, out_view) != VK_SUCCESS) {
        *out_view = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

bool lt_ensure_ibl_resources(void) {
    if (g_lt.ibl_res_ready && g_lt.ibl_env_view != VK_NULL_HANDLE &&
        g_lt.ibl_lut_view != VK_NULL_HANDLE) {
        return true;
    }
    if (g_lt.vk == nullptr || g_lt.vk->device == VK_NULL_HANDLE) {
        return false;
    }
    VulkanContext *vk = g_lt.vk;
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

    // 1. Split-Sum GGX BRDF Integration LUT (128x128 R16G16_SFLOAT, 64 KiB)
    if (g_lt.ibl_lut_img == VK_NULL_HANDLE) {
        if (!create_2d_image_devlocal(vk, K_LIGHTING_IBL_LUT_DIM, 1u, VK_FORMAT_R16G16_SFLOAT,
                                      usage, &g_lt.ibl_lut_img, &g_lt.ibl_lut_mem) ||
            !create_2d_view(vk, g_lt.ibl_lut_img, VK_FORMAT_R16G16_SFLOAT, 0u, 1u, &g_lt.ibl_lut_view)) {
            return false;
        }
        g_lt.ibl_lut_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    }

    if (g_lt.ibl_lut_sampler == VK_NULL_HANDLE) {
        VkSamplerCreateInfo sci = {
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
        if (vkCreateSampler(vk->device, &sci, nullptr, &g_lt.ibl_lut_sampler) != VK_SUCCESS) {
            return false;
        }
    }

    // 2. Octahedral Pre-Filtered Specular Environment Mip-Chain (256x256 R16G16B16A16_SFLOAT, 6 mips, ~682 KiB)
    if (g_lt.ibl_env_img == VK_NULL_HANDLE) {
        if (!create_2d_image_devlocal(vk, K_LIGHTING_IBL_ENV_DIM, K_LIGHTING_IBL_ENV_MIPS,
                                      VK_FORMAT_R16G16B16A16_SFLOAT, usage,
                                      &g_lt.ibl_env_img, &g_lt.ibl_env_mem) ||
            !create_2d_view(vk, g_lt.ibl_env_img, VK_FORMAT_R16G16B16A16_SFLOAT,
                            0u, K_LIGHTING_IBL_ENV_MIPS, &g_lt.ibl_env_view) ||
            !create_2d_view(vk, g_lt.ibl_env_img, VK_FORMAT_R16G16B16A16_SFLOAT,
                            0u, 1u, &g_lt.ibl_env_mip0_view)) {
            return false;
        }
        for (uint32_t m = 0u; m < K_LIGHTING_IBL_ENV_MIPS; ++m) {
            if (!create_2d_view(vk, g_lt.ibl_env_img, VK_FORMAT_R16G16B16A16_SFLOAT,
                                m, 1u, &g_lt.ibl_env_mip_views[m])) {
                return false;
            }
        }
        g_lt.ibl_env_img_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    }

    if (g_lt.ibl_env_sampler == VK_NULL_HANDLE) {
        VkSamplerCreateInfo sci = {
            .sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .magFilter    = VK_FILTER_LINEAR,
            .minFilter    = VK_FILTER_LINEAR,
            .mipmapMode   = VK_SAMPLER_MIPMAP_MODE_LINEAR,
            .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .minLod       = 0.0f,
            .maxLod       = (float)(K_LIGHTING_IBL_ENV_MIPS - 1u),
        };
        if (vkCreateSampler(vk->device, &sci, nullptr, &g_lt.ibl_env_sampler) != VK_SUCCESS) {
            return false;
        }
    }

    // Note: ibl_sh_buf (256 B BDA) is allocated lazily in exec_ibl_bake() so World 0 keeps 0.00 MiB BDA!
    // 3. Compute Push-Descriptor Layouts & Pipelines
    if (g_lt.ibl_brdf_dsl == VK_NULL_HANDLE) {
        VkDescriptorSetLayoutBinding b0 = {
            .binding         = 0u,
            .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .descriptorCount = 1u,
            .stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT,
        };
        VkDescriptorSetLayoutCreateInfo ci = {
            .sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .flags        = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
            .bindingCount = 1u,
            .pBindings    = &b0,
        };
        if (vkCreateDescriptorSetLayout(vk->device, &ci, nullptr, &g_lt.ibl_brdf_dsl) != VK_SUCCESS) {
            return false;
        }
        VkPushConstantRange pr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = sizeof(IblBrdfPush) };
        VkPipelineLayoutCreateInfo li = {
            .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount         = 1u,
            .pSetLayouts            = &g_lt.ibl_brdf_dsl,
            .pushConstantRangeCount = 1u,
            .pPushConstantRanges    = &pr,
        };
        if (vkCreatePipelineLayout(vk->device, &li, nullptr, &g_lt.ibl_brdf_layout) != VK_SUCCESS) {
            return false;
        }
        g_lt.pipe_ibl_brdf = vulkan_compute_pipeline(vk, k_ibl_brdf_comp_spv, sizeof k_ibl_brdf_comp_spv,
                                                     g_lt.ibl_brdf_layout);
    }

    if (g_lt.ibl_env_dsl == VK_NULL_HANDLE) {
        VkDescriptorSetLayoutBinding binds[2] = {
            {
                .binding         = 0u,
                .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                .descriptorCount = 1u,
                .stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT,
            },
            {
                .binding         = 1u,
                .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                .descriptorCount = 1u,
                .stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT,
            },
        };
        VkDescriptorSetLayoutCreateInfo ci = {
            .sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .flags        = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
            .bindingCount = 2u,
            .pBindings    = binds,
        };
        if (vkCreateDescriptorSetLayout(vk->device, &ci, nullptr, &g_lt.ibl_env_dsl) != VK_SUCCESS) {
            return false;
        }
        VkPushConstantRange pr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = sizeof(IblEnvPush) };
        VkPipelineLayoutCreateInfo li = {
            .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount         = 1u,
            .pSetLayouts            = &g_lt.ibl_env_dsl,
            .pushConstantRangeCount = 1u,
            .pPushConstantRanges    = &pr,
        };
        if (vkCreatePipelineLayout(vk->device, &li, nullptr, &g_lt.ibl_env_layout) != VK_SUCCESS) {
            return false;
        }
        g_lt.pipe_ibl_env = vulkan_compute_pipeline(vk, k_ibl_env_comp_spv, sizeof k_ibl_env_comp_spv,
                                                    g_lt.ibl_env_layout);
    }

    if (g_lt.ibl_sh_dsl == VK_NULL_HANDLE) {
        VkDescriptorSetLayoutBinding b0 = {
            .binding         = 0u,
            .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1u,
            .stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT,
        };
        VkDescriptorSetLayoutCreateInfo ci = {
            .sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .flags        = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
            .bindingCount = 1u,
            .pBindings    = &b0,
        };
        if (vkCreateDescriptorSetLayout(vk->device, &ci, nullptr, &g_lt.ibl_sh_dsl) != VK_SUCCESS) {
            return false;
        }
        VkPushConstantRange pr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = sizeof(IblShPush) };
        VkPipelineLayoutCreateInfo li = {
            .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount         = 1u,
            .pSetLayouts            = &g_lt.ibl_sh_dsl,
            .pushConstantRangeCount = 1u,
            .pPushConstantRanges    = &pr,
        };
        if (vkCreatePipelineLayout(vk->device, &li, nullptr, &g_lt.ibl_sh_layout) != VK_SUCCESS) {
            return false;
        }
        g_lt.pipe_ibl_sh = vulkan_compute_pipeline(vk, k_ibl_sh_comp_spv, sizeof k_ibl_sh_comp_spv,
                                                   g_lt.ibl_sh_layout);
    }

    g_lt.ibl_res_ready = (g_lt.pipe_ibl_brdf != VK_NULL_HANDLE &&
                          g_lt.pipe_ibl_env  != VK_NULL_HANDLE &&
                          g_lt.pipe_ibl_sh   != VK_NULL_HANDLE);
    return g_lt.ibl_res_ready;
}

static void exec_ibl_init_noop(VkCommandBuffer cmd, void *user) {
    (void)user;
    if (cmd == VK_NULL_HANDLE || g_lt.vk == nullptr) {
        return;
    }
    VkImageLayout read_lay = lt_read_layout();
    if (g_lt.ibl_lut_img != VK_NULL_HANDLE && g_lt.ibl_lut_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        lt_transition_image(cmd, g_lt.ibl_lut_img, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                            VK_IMAGE_LAYOUT_UNDEFINED, read_lay,
                            VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        g_lt.ibl_lut_layout = read_lay;
    }
    if (g_lt.ibl_env_img != VK_NULL_HANDLE && g_lt.ibl_env_img_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        lt_transition_image(cmd, g_lt.ibl_env_img, VK_IMAGE_ASPECT_COLOR_BIT, 0u, K_LIGHTING_IBL_ENV_MIPS,
                            VK_IMAGE_LAYOUT_UNDEFINED, read_lay,
                            VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        g_lt.ibl_env_img_layout = read_lay;
    }
}

static void exec_ibl_bake(VkCommandBuffer cmd, void *user) {
    (void)user;
    if (cmd == VK_NULL_HANDLE || g_lt.vk == nullptr || !lt_ensure_ibl_resources()) {
        return;
    }
    VulkanContext *vk       = g_lt.vk;
    const bool     unified  = vk->device_info.supports_unified_image_layouts;
    const VkImageLayout read_lay = lt_read_layout();

    // 1. One-time Split-Sum GGX BRDF Integration LUT bake (128x128 R16G16_SFLOAT)
    if (!g_lt.ibl_brdf_baked) {
        lt_transition_image(
            cmd, g_lt.ibl_lut_img, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
            g_lt.ibl_lut_layout, VK_IMAGE_LAYOUT_GENERAL,
            g_lt.ibl_lut_layout == VK_IMAGE_LAYOUT_UNDEFINED ? VK_PIPELINE_STAGE_2_NONE : VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            g_lt.ibl_lut_layout == VK_IMAGE_LAYOUT_UNDEFINED ? VK_ACCESS_2_NONE : VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        g_lt.ibl_lut_layout = VK_IMAGE_LAYOUT_GENERAL;

        VkDescriptorImageInfo lut_info = {
            .imageView   = g_lt.ibl_lut_view,
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
        };
        VkWriteDescriptorSet lut_w = {
            .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstBinding      = 0u,
            .descriptorCount = 1u,
            .descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .pImageInfo      = &lut_info,
        };
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_lt.pipe_ibl_brdf);
        vulkan_cmd_push_descriptors(vk, cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_lt.ibl_brdf_layout, 0u, 1u, &lut_w);
        IblBrdfPush bp = { .dim = K_LIGHTING_IBL_LUT_DIM, .samples = 128u };
        vulkan_cmd_push(cmd, g_lt.ibl_brdf_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof bp, &bp);
        vkCmdDispatch(cmd, (K_LIGHTING_IBL_LUT_DIM + 7u) / 8u, (K_LIGHTING_IBL_LUT_DIM + 7u) / 8u, 1u);

        lt_transition_image(
            cmd, g_lt.ibl_lut_img, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
            VK_IMAGE_LAYOUT_GENERAL, read_lay,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        g_lt.ibl_lut_layout = read_lay;
        g_lt.ibl_brdf_baked = true;
    }

    // 2. Physical Sky + GGX Pre-Filtered Specular Octahedral Mip-Chain + Subgroup L2 SH9 Reduction
    if (g_lt.ibl_env_dirty) {
        lt_transition_image(
            cmd, g_lt.ibl_env_img, VK_IMAGE_ASPECT_COLOR_BIT, 0u, K_LIGHTING_IBL_ENV_MIPS,
            g_lt.ibl_env_img_layout, VK_IMAGE_LAYOUT_GENERAL,
            g_lt.ibl_env_img_layout == VK_IMAGE_LAYOUT_UNDEFINED
                ? VK_PIPELINE_STAGE_2_NONE
                : (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT),
            g_lt.ibl_env_img_layout == VK_IMAGE_LAYOUT_UNDEFINED ? VK_ACCESS_2_NONE : VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

        float sun_dir[3] = {0};
        lighting_sun_dir_from_angles(g_lt.sun_elev_rad, g_lt.sun_azim_rad, sun_dir);

        // Pass 2a: Physical Rayleigh+Mie Sky -> Octahedral Mip 0 (256x256)
        VkDescriptorImageInfo out0 = { .imageView = g_lt.ibl_env_mip_views[0], .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
        VkDescriptorImageInfo src0 = {
            .sampler     = g_lt.ibl_env_sampler,
            .imageView   = g_lt.ibl_lut_view, // Unused on mip_idx == 0; valid read-layout view for SyncVal
            .imageLayout = read_lay,
        };
        VkWriteDescriptorSet writes[2] = {
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0u,
                .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &out0,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1u,
                .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &src0,
            },
        };
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_lt.pipe_ibl_env);
        vulkan_cmd_push_descriptors(vk, cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_lt.ibl_env_layout, 0u, 2u, writes);
        IblEnvPush ep = {
            .sun_dir   = { sun_dir[0], sun_dir[1], sun_dir[2] },
            .turbidity = g_lt.sky_turbidity,
            .dst_dim   = K_LIGHTING_IBL_ENV_DIM,
            .mip_idx   = 0u,
            .mip_count = K_LIGHTING_IBL_ENV_MIPS,
            .roughness = 0.0f,
        };
        vulkan_cmd_push(cmd, g_lt.ibl_env_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof ep, &ep);
        vkCmdDispatch(cmd, (K_LIGHTING_IBL_ENV_DIM + 7u) / 8u, (K_LIGHTING_IBL_ENV_DIM + 7u) / 8u, 1u);

        // Publish Mip 0 for sampled reads by GGX pre-filter mips 1..5
        VkImageLayout mip0_src_lay = unified ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        lt_transition_image(
            cmd, g_lt.ibl_env_img, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
            VK_IMAGE_LAYOUT_GENERAL, mip0_src_lay,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

        // Pass 2b: GGX Importance-Sampled Pre-Filter Mips 1..5 (128, 64, 32, 16, 8)
        src0.imageView   = g_lt.ibl_env_mip0_view;
        src0.imageLayout = mip0_src_lay;
        for (uint32_t m = 1u; m < K_LIGHTING_IBL_ENV_MIPS; ++m) {
            uint32_t mdim = K_LIGHTING_IBL_ENV_DIM >> m;
            if (mdim == 0u) mdim = 1u;
            out0.imageView = g_lt.ibl_env_mip_views[m];
            vulkan_cmd_push_descriptors(vk, cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_lt.ibl_env_layout, 0u, 2u, writes);
            ep.dst_dim   = mdim;
            ep.mip_idx   = m;
            ep.roughness = (float)m / (float)(K_LIGHTING_IBL_ENV_MIPS - 1u);
            vulkan_cmd_push(cmd, g_lt.ibl_env_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof ep, &ep);
            vkCmdDispatch(cmd, (mdim + 7u) / 8u, (mdim + 7u) / 8u, 1u);
        }

        // Transition mips 1..5 to read layout (mip 0 is already in read_lay!)
        lt_transition_image(
            cmd, g_lt.ibl_env_img, VK_IMAGE_ASPECT_COLOR_BIT, 1u, K_LIGHTING_IBL_ENV_MIPS - 1u,
            VK_IMAGE_LAYOUT_GENERAL, read_lay,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        g_lt.ibl_env_img_layout = read_lay;

        // Pass 2c: Single-Workgroup Subgroup L2 SH9 Diffuse Irradiance Projection (from mip 3 = 32x32)
        VkDescriptorImageInfo sh_src = {
            .sampler     = g_lt.ibl_env_sampler,
            .imageView   = g_lt.ibl_env_view,
            .imageLayout = read_lay,
        };
        VkWriteDescriptorSet sh_w = {
            .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstBinding      = 0u,
            .descriptorCount = 1u,
            .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo      = &sh_src,
        };
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_lt.pipe_ibl_sh);
        vulkan_cmd_push_descriptors(vk, cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_lt.ibl_sh_layout, 0u, 1u, &sh_w);
        IblShPush shp = { .sh_bda = g_lt.ibl_sh_buf.address, .src_mip = 3u };
        vulkan_cmd_push(cmd, g_lt.ibl_sh_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof shp, &shp);
        vkCmdDispatch(cmd, 1u, 1u, 1u);

        // Publish SH9 BDA buffer to downstream fragment & GI compute passes
        lt_cmd_compute_barrier(cmd,
                               VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                               VK_ACCESS_2_SHADER_STORAGE_READ_BIT);

        g_lt.ibl_env_dirty = false;
        g_lt.ibl_ready     = true;
        if (!g_lt.ibl_logged) {
            printf("[Lighting] Physical Atmospheric Sky + Compute IBL armed (%ux%u x%u Octahedral Env + %ux%u BRDF LUT + Subgroup L2 SH9)\n",
                   K_LIGHTING_IBL_ENV_DIM, K_LIGHTING_IBL_ENV_DIM, K_LIGHTING_IBL_ENV_MIPS,
                   K_LIGHTING_IBL_LUT_DIM, K_LIGHTING_IBL_LUT_DIM);
            fflush(stdout);
            g_lt.ibl_logged = true;
        }
    }
}

void lt_ibl_prepare_graph(RgGraph *g, bool allow_bake) {
    if (g == nullptr || !lt_ensure_ibl_resources()) {
        return;
    }
    if (allow_bake && g_lt.ibl_sh_buf.buffer == VK_NULL_HANDLE && g_lt.vk != nullptr) {
        if (da_buffer_create(g_lt.vk, 256u,
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                             false, &g_lt.ibl_sh_buf) != 0 || g_lt.ibl_sh_buf.address == 0ull) {
            return;
        }
    }
    if (allow_bake && g_lt.ibl_sh_buf.address != 0ull && (!g_lt.ibl_brdf_baked || g_lt.ibl_env_dirty)) {
        rg_add_pass(g, "IblBake", RG_PASS_COMPUTE, nullptr, 0u, exec_ibl_bake, nullptr);
    } else if (g_lt.ibl_lut_layout == VK_IMAGE_LAYOUT_UNDEFINED ||
               g_lt.ibl_env_img_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        rg_add_pass(g, "IblInit", RG_PASS_COMPUTE, nullptr, 0u, exec_ibl_init_noop, nullptr);
    }
}

void lt_ibl_shutdown(VulkanContext *vk) {
    if (vk != nullptr && vk->device != VK_NULL_HANDLE) {
        vulkan_pipe_release(vk, g_lt.pipe_ibl_brdf);
        vulkan_pipe_release(vk, g_lt.pipe_ibl_env);
        vulkan_pipe_release(vk, g_lt.pipe_ibl_sh);
        if (g_lt.ibl_brdf_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, g_lt.ibl_brdf_layout, nullptr);
        if (g_lt.ibl_env_layout  != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, g_lt.ibl_env_layout,  nullptr);
        if (g_lt.ibl_sh_layout   != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, g_lt.ibl_sh_layout,   nullptr);
        if (g_lt.ibl_brdf_dsl    != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(vk->device, g_lt.ibl_brdf_dsl, nullptr);
        if (g_lt.ibl_env_dsl     != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(vk->device, g_lt.ibl_env_dsl,  nullptr);
        if (g_lt.ibl_sh_dsl      != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(vk->device, g_lt.ibl_sh_dsl,   nullptr);
        if (g_lt.ibl_lut_sampler != VK_NULL_HANDLE) vkDestroySampler(vk->device, g_lt.ibl_lut_sampler, nullptr);
        if (g_lt.ibl_lut_view    != VK_NULL_HANDLE) vkDestroyImageView(vk->device, g_lt.ibl_lut_view, nullptr);
        if (g_lt.ibl_lut_img     != VK_NULL_HANDLE) vkDestroyImage(vk->device, g_lt.ibl_lut_img, nullptr);
        if (g_lt.ibl_lut_mem     != VK_NULL_HANDLE) vkFreeMemory(vk->device, g_lt.ibl_lut_mem, nullptr);
        if (g_lt.ibl_env_sampler != VK_NULL_HANDLE) vkDestroySampler(vk->device, g_lt.ibl_env_sampler, nullptr);
        if (g_lt.ibl_env_view    != VK_NULL_HANDLE) vkDestroyImageView(vk->device, g_lt.ibl_env_view, nullptr);
        if (g_lt.ibl_env_mip0_view != VK_NULL_HANDLE) vkDestroyImageView(vk->device, g_lt.ibl_env_mip0_view, nullptr);
        for (uint32_t m = 0u; m < K_LIGHTING_IBL_ENV_MIPS; ++m) {
            if (g_lt.ibl_env_mip_views[m] != VK_NULL_HANDLE) {
                vkDestroyImageView(vk->device, g_lt.ibl_env_mip_views[m], nullptr);
                g_lt.ibl_env_mip_views[m] = VK_NULL_HANDLE;
            }
        }
        if (g_lt.ibl_env_img != VK_NULL_HANDLE) vkDestroyImage(vk->device, g_lt.ibl_env_img, nullptr);
        if (g_lt.ibl_env_mem != VK_NULL_HANDLE) vkFreeMemory(vk->device, g_lt.ibl_env_mem, nullptr);
        da_buffer_destroy(vk, &g_lt.ibl_sh_buf);
    }
    g_lt.pipe_ibl_brdf     = VK_NULL_HANDLE;
    g_lt.pipe_ibl_env      = VK_NULL_HANDLE;
    g_lt.pipe_ibl_sh       = VK_NULL_HANDLE;
    g_lt.ibl_brdf_layout   = VK_NULL_HANDLE;
    g_lt.ibl_env_layout    = VK_NULL_HANDLE;
    g_lt.ibl_sh_layout     = VK_NULL_HANDLE;
    g_lt.ibl_brdf_dsl      = VK_NULL_HANDLE;
    g_lt.ibl_env_dsl       = VK_NULL_HANDLE;
    g_lt.ibl_sh_dsl        = VK_NULL_HANDLE;
    g_lt.ibl_lut_sampler   = VK_NULL_HANDLE;
    g_lt.ibl_lut_view      = VK_NULL_HANDLE;
    g_lt.ibl_lut_img       = VK_NULL_HANDLE;
    g_lt.ibl_lut_mem       = VK_NULL_HANDLE;
    g_lt.ibl_lut_layout    = VK_IMAGE_LAYOUT_UNDEFINED;
    g_lt.ibl_env_sampler   = VK_NULL_HANDLE;
    g_lt.ibl_env_view      = VK_NULL_HANDLE;
    g_lt.ibl_env_mip0_view = VK_NULL_HANDLE;
    g_lt.ibl_env_img       = VK_NULL_HANDLE;
    g_lt.ibl_env_mem       = VK_NULL_HANDLE;
    g_lt.ibl_env_img_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    g_lt.ibl_res_ready     = false;
    g_lt.ibl_brdf_baked    = false;
    g_lt.ibl_env_dirty     = true;
    g_lt.ibl_ready         = false;
}
