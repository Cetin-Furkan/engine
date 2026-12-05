#include "ssr_int.h"
#include <stdio.h>
#include <string.h>

LightingSsrState g_ssr;

alignas(uint32_t) static const unsigned char k_hdr_mip_spv[] = {
#embed "lighting_hdr_mip.comp.spv"
};
alignas(uint32_t) static const unsigned char k_ssr_comp_spv[] = {
#embed "lighting_ssr.comp.spv"
};

static_assert(sizeof k_hdr_mip_spv  % 4u == 0u, "lighting_hdr_mip.comp.spv align");
static_assert(sizeof k_ssr_comp_spv % 4u == 0u, "lighting_ssr.comp.spv align");

static void destroy_ssr_pack_now(VulkanContext *vk, RetiredSsrPack *p) {
    if (p == nullptr || !p->active) {
        return;
    }
    if (vk != nullptr && vk->device != VK_NULL_HANDLE) {
        for (uint32_t m = 0u; m < p->mip_count && m < K_SSR_HDR_MIPS; ++m) {
            if (p->mip_views[m] != VK_NULL_HANDLE) {
                vkDestroyImageView(vk->device, p->mip_views[m], nullptr);
            }
        }
        if (p->full_view != VK_NULL_HANDLE) vkDestroyImageView(vk->device, p->full_view, nullptr);
        if (p->img       != VK_NULL_HANDLE) vkDestroyImage(vk->device, p->img, nullptr);
        if (p->mem       != VK_NULL_HANDLE) vkFreeMemory(vk->device, p->mem, nullptr);
    }
    *p = (RetiredSsrPack){0};
}

void lt_ssr_reap_retired(VulkanContext *vk, bool force_all) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE) {
        return;
    }
    for (uint32_t i = 0u; i < K_SSR_RETIRE_RING_CAP; ++i) {
        if (!g_ssr.retired[i].active) {
            continue;
        }
        if (force_all || g_ssr.retired[i].retire_point == 0ull ||
            vulkan_timeline_retired(vk, g_lt.acquire_sem, g_ssr.retired[i].retire_point)) {
            destroy_ssr_pack_now(vk, &g_ssr.retired[i]);
        }
    }
}

static void retire_ssr_image(VulkanContext *vk,
                             VkImage *img, VkDeviceMemory *mem,
                             VkImageView *full_view,
                             VkImageView *mip_views, uint32_t mip_count,
                             uint64_t last_point) {
    if (vk == nullptr || img == nullptr || *img == VK_NULL_HANDLE) {
        return;
    }
    lt_ssr_reap_retired(vk, false);

    RetiredSsrPack snap = {
        .img          = *img,
        .mem          = mem != nullptr ? *mem : VK_NULL_HANDLE,
        .full_view    = full_view != nullptr ? *full_view : VK_NULL_HANDLE,
        .mip_count    = mip_count > K_SSR_HDR_MIPS ? K_SSR_HDR_MIPS : mip_count,
        .retire_point = last_point,
        .active       = true,
    };
    if (mip_views != nullptr) {
        for (uint32_t m = 0u; m < snap.mip_count; ++m) {
            snap.mip_views[m] = mip_views[m];
            mip_views[m]      = VK_NULL_HANDLE;
        }
    }
    *img = VK_NULL_HANDLE;
    if (mem       != nullptr) *mem       = VK_NULL_HANDLE;
    if (full_view != nullptr) *full_view = VK_NULL_HANDLE;

    for (uint32_t i = 0u; i < K_SSR_RETIRE_RING_CAP; ++i) {
        if (!g_ssr.retired[i].active) {
            g_ssr.retired[i] = snap;
            return;
        }
    }
    if (g_lt.acquire_sem != VK_NULL_HANDLE && g_ssr.retired[0].retire_point > 0ull) {
        VkSemaphoreWaitInfo wi = {
            .sType          = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            .semaphoreCount = 1u,
            .pSemaphores    = &g_lt.acquire_sem,
            .pValues        = &g_ssr.retired[0].retire_point,
        };
        (void)vkWaitSemaphores(vk->device, &wi, 3000000000ull);
    }
    destroy_ssr_pack_now(vk, &g_ssr.retired[0]);
    g_ssr.retired[0] = snap;
}

static bool create_rgba16f_mip_image(VulkanContext *vk,
                                     uint32_t w, uint32_t h, uint32_t mips,
                                     VkImageUsageFlags usage, float priority,
                                     VkImage *out_img, VkDeviceMemory *out_mem,
                                     VkImageView *out_full_view,
                                     VkImageView *out_mip_views,
                                     uint64_t *out_bytes) {
    VkImageCreateInfo img_ci = {
        .sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType     = VK_IMAGE_TYPE_2D,
        .format        = VK_FORMAT_R16G16B16A16_SFLOAT,
        .extent        = { .width = w, .height = h, .depth = 1u },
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

    VkImageViewCreateInfo full_vi = {
        .sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image    = *out_img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format   = VK_FORMAT_R16G16B16A16_SFLOAT,
        .subresourceRange = {
            .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel   = 0u,
            .levelCount     = mips,
            .baseArrayLayer = 0u,
            .layerCount     = 1u,
        },
    };
    if (vkCreateImageView(vk->device, &full_vi, nullptr, out_full_view) != VK_SUCCESS) {
        vkFreeMemory(vk->device, *out_mem, nullptr);
        vkDestroyImage(vk->device, *out_img, nullptr);
        *out_img       = VK_NULL_HANDLE;
        *out_mem       = VK_NULL_HANDLE;
        *out_full_view = VK_NULL_HANDLE;
        return false;
    }

    if (out_mip_views != nullptr) {
        for (uint32_t m = 0u; m < mips; ++m) {
            VkImageViewCreateInfo mvi = full_vi;
            mvi.subresourceRange.baseMipLevel = m;
            mvi.subresourceRange.levelCount   = 1u;
            if (vkCreateImageView(vk->device, &mvi, nullptr, &out_mip_views[m]) != VK_SUCCESS) {
                for (uint32_t j = 0u; j < m; ++j) {
                    vkDestroyImageView(vk->device, out_mip_views[j], nullptr);
                    out_mip_views[j] = VK_NULL_HANDLE;
                }
                vkDestroyImageView(vk->device, *out_full_view, nullptr);
                vkFreeMemory(vk->device, *out_mem, nullptr);
                vkDestroyImage(vk->device, *out_img, nullptr);
                *out_img       = VK_NULL_HANDLE;
                *out_mem       = VK_NULL_HANDLE;
                *out_full_view = VK_NULL_HANDLE;
                return false;
            }
        }
    }
    if (out_bytes != nullptr) {
        *out_bytes = (uint64_t)req2.memoryRequirements.size;
    }
    return true;
}

static bool ensure_samplers(VulkanContext *vk) {
    if (g_ssr.linear_samp == VK_NULL_HANDLE) {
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
        if (vkCreateSampler(vk->device, &ci, nullptr, &g_ssr.linear_samp) != VK_SUCCESS) {
            g_ssr.linear_samp = VK_NULL_HANDLE;
            return false;
        }
    }
    if (g_ssr.trilinear_samp == VK_NULL_HANDLE) {
        VkSamplerCreateInfo ci = {
            .sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .magFilter    = VK_FILTER_LINEAR,
            .minFilter    = VK_FILTER_LINEAR,
            .mipmapMode   = VK_SAMPLER_MIPMAP_MODE_LINEAR,
            .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .minLod       = 0.0f,
            .maxLod       = (float)(K_SSR_HDR_MIPS - 1u),
        };
        if (vkCreateSampler(vk->device, &ci, nullptr, &g_ssr.trilinear_samp) != VK_SUCCESS) {
            g_ssr.trilinear_samp = VK_NULL_HANDLE;
            return false;
        }
    }
    return true;
}

bool lt_ssr_ensure_dummy(void) {
    if (g_ssr.dummy_ready && g_ssr.dummy_view != VK_NULL_HANDLE &&
        g_ssr.linear_samp != VK_NULL_HANDLE && g_ssr.trilinear_samp != VK_NULL_HANDLE) {
        return true;
    }
    if (g_lt.vk == nullptr || g_lt.vk->device == VK_NULL_HANDLE || !ensure_samplers(g_lt.vk)) {
        return false;
    }
    if (!create_rgba16f_mip_image(g_lt.vk, 1u, 1u, 1u,
                                  VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0.25f,
                                  &g_ssr.dummy_img, &g_ssr.dummy_mem, &g_ssr.dummy_view, nullptr, nullptr)) {
        return false;
    }
    g_ssr.dummy_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    g_ssr.dummy_ready  = true;
    return true;
}

bool lt_ssr_ensure_pipelines(void) {
    if (g_ssr.pipes_ready) {
        return true;
    }
    if (g_ssr.pipes_failed || g_lt.vk == nullptr || g_lt.vk->device == VK_NULL_HANDLE) {
        return false;
    }
    VulkanContext *vk = g_lt.vk;
    if (!ensure_samplers(vk)) {
        g_ssr.pipes_failed = true;
        return false;
    }

    // 1. prev_hdr 5-mip SPD Karis pyramid layout (binding 0 = sampled HDR, bindings 1..5 = storage mips 0..4)
    VkDescriptorSetLayoutBinding mip_b[6] = {
        { .binding = 0u, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1u, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        { .binding = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          .descriptorCount = 1u, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        { .binding = 2u, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          .descriptorCount = 1u, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        { .binding = 3u, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          .descriptorCount = 1u, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        { .binding = 4u, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          .descriptorCount = 1u, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        { .binding = 5u, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          .descriptorCount = 1u, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
    };
    VkDescriptorSetLayoutCreateInfo mip_dci = {
        .sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .flags        = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
        .bindingCount = 6u,
        .pBindings    = mip_b,
    };

    // 2. Bounded-VNDF Hi-Z SSR + Spatial/Temporal Reuse layout (bindings 0..2 sampled, binding 3 storage out)
    VkDescriptorSetLayoutBinding ssr_b[4] = {
        { .binding = 0u, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1u, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        { .binding = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1u, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        { .binding = 2u, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1u, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        { .binding = 3u, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          .descriptorCount = 1u, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
    };
    VkDescriptorSetLayoutCreateInfo ssr_dci = {
        .sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .flags        = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
        .bindingCount = 4u,
        .pBindings    = ssr_b,
    };

    if (vkCreateDescriptorSetLayout(vk->device, &mip_dci, nullptr, &g_ssr.hdr_mip_dsl) != VK_SUCCESS ||
        vkCreateDescriptorSetLayout(vk->device, &ssr_dci, nullptr, &g_ssr.ssr_dsl)     != VK_SUCCESS) {
        g_ssr.pipes_failed = true;
        return false;
    }

    VkPushConstantRange mip_pr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = sizeof(HdrMipPush) };
    VkPushConstantRange ssr_pr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = sizeof(SsrComputePush) };

    VkPipelineLayoutCreateInfo mip_pl = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount         = 1u,
        .pSetLayouts            = &g_ssr.hdr_mip_dsl,
        .pushConstantRangeCount = 1u,
        .pPushConstantRanges    = &mip_pr,
    };
    VkPipelineLayoutCreateInfo ssr_pl = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount         = 1u,
        .pSetLayouts            = &g_ssr.ssr_dsl,
        .pushConstantRangeCount = 1u,
        .pPushConstantRanges    = &ssr_pr,
    };

    if (vkCreatePipelineLayout(vk->device, &mip_pl, nullptr, &g_ssr.hdr_mip_layout) != VK_SUCCESS ||
        vkCreatePipelineLayout(vk->device, &ssr_pl, nullptr, &g_ssr.ssr_layout)     != VK_SUCCESS) {
        g_ssr.pipes_failed = true;
        return false;
    }

    const VulkanComputePipeEx mip_pex = {
        .spv                    = k_hdr_mip_spv,
        .spv_bytes              = sizeof k_hdr_mip_spv,
        .layout                 = g_ssr.hdr_mip_layout,
        .require_full_subgroups = true,
    };
    g_ssr.pipe_hdr_mip = vulkan_compute_pipeline_ex(vk, &mip_pex);

    static const VkSpecializationMapEntry k_ssr_entry = {
        .constantID = 0u,
        .offset     = 0u,
        .size       = sizeof(uint32_t),
    };
    const uint32_t ssr_pass0 = 0u;
    const uint32_t ssr_pass1 = 1u;
    const VkSpecializationInfo ssr_spec0 = {
        .mapEntryCount = 1u, .pMapEntries = &k_ssr_entry,
        .dataSize = sizeof ssr_pass0, .pData = &ssr_pass0,
    };
    const VkSpecializationInfo ssr_spec1 = {
        .mapEntryCount = 1u, .pMapEntries = &k_ssr_entry,
        .dataSize = sizeof ssr_pass1, .pData = &ssr_pass1,
    };
    const VulkanComputePipeEx ssr_pex0 = {
        .spv       = k_ssr_comp_spv,
        .spv_bytes = sizeof k_ssr_comp_spv,
        .layout    = g_ssr.ssr_layout,
        .spec      = &ssr_spec0,
    };
    const VulkanComputePipeEx ssr_pex1 = {
        .spv       = k_ssr_comp_spv,
        .spv_bytes = sizeof k_ssr_comp_spv,
        .layout    = g_ssr.ssr_layout,
        .spec      = &ssr_spec1,
    };
    g_ssr.pipe_ssr_trace = vulkan_compute_pipeline_ex(vk, &ssr_pex0);
    g_ssr.pipe_ssr_reuse = vulkan_compute_pipeline_ex(vk, &ssr_pex1);
    if (g_ssr.pipe_hdr_mip == VK_NULL_HANDLE ||
        g_ssr.pipe_ssr_trace == VK_NULL_HANDLE ||
        g_ssr.pipe_ssr_reuse == VK_NULL_HANDLE) {
        g_ssr.pipes_failed = true;
        return false;
    }

    g_ssr.pipes_ready = true;
    return true;
}

bool lt_ssr_ensure_prev_hdr_targets(uint32_t full_w, uint32_t full_h) {
    if (g_lt.vk == nullptr || full_w == 0u || full_h == 0u) {
        return false;
    }
    if (g_ssr.prev_hdr_img != VK_NULL_HANDLE &&
        g_ssr.prev_hdr_src_w == full_w && g_ssr.prev_hdr_src_h == full_h) {
        return true;
    }

    if (g_ssr.prev_hdr_img != VK_NULL_HANDLE) {
        retire_ssr_image(g_lt.vk, &g_ssr.prev_hdr_img, &g_ssr.prev_hdr_mem,
                         &g_ssr.prev_hdr_view, g_ssr.prev_hdr_mips, K_SSR_HDR_MIPS,
                         g_ssr.prev_hdr_last_point);
        g_ssr.prev_hdr_layout = VK_IMAGE_LAYOUT_UNDEFINED;
        g_ssr.prev_hdr_valid  = false;
        g_ssr.prev_hdr_bytes  = 0ull;
    }

    uint32_t mw = (full_w + 1u) / 2u;
    uint32_t mh = (full_h + 1u) / 2u;
    // Ensure base extent satisfies floor(log2(max(mw, mh))) + 1 >= K_SSR_HDR_MIPS (5)
    if (mw < 16u) mw = 16u;
    if (mh < 16u) mh = 16u;
    for (uint32_t m = 0u; m < K_SSR_HDR_MIPS; ++m) {
        uint32_t tw = mw >> m;
        uint32_t th = mh >> m;
        g_ssr.prev_hdr_mw[m] = tw > 0u ? tw : 1u;
        g_ssr.prev_hdr_mh[m] = th > 0u ? th : 1u;
    }

    uint64_t bytes = 0ull;
    if (!create_rgba16f_mip_image(g_lt.vk, g_ssr.prev_hdr_mw[0], g_ssr.prev_hdr_mh[0], K_SSR_HDR_MIPS,
                                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0.75f,
                                  &g_ssr.prev_hdr_img, &g_ssr.prev_hdr_mem,
                                  &g_ssr.prev_hdr_view, g_ssr.prev_hdr_mips, &bytes)) {
        return false;
    }
    g_ssr.prev_hdr_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    g_ssr.prev_hdr_src_w  = full_w;
    g_ssr.prev_hdr_src_h  = full_h;
    g_ssr.prev_hdr_bytes  = bytes;
    g_ssr.prev_hdr_valid  = false;
    return true;
}

bool lt_ssr_ensure_ssr_targets(uint32_t gi_w, uint32_t gi_h) {
    if (g_lt.vk == nullptr || gi_w == 0u || gi_h == 0u) {
        return false;
    }
    if (g_ssr.ssr_raw_img != VK_NULL_HANDLE &&
        g_ssr.ssr_hist_img[0] != VK_NULL_HANDLE &&
        g_ssr.ssr_hist_img[1] != VK_NULL_HANDLE &&
        g_ssr.ssr_w == gi_w && g_ssr.ssr_h == gi_h) {
        return true;
    }

    if (g_ssr.ssr_raw_img != VK_NULL_HANDLE) {
        retire_ssr_image(g_lt.vk, &g_ssr.ssr_raw_img, &g_ssr.ssr_raw_mem,
                         &g_ssr.ssr_raw_view, nullptr, 0u, g_ssr.ssr_last_point);
        g_ssr.ssr_raw_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    }
    for (uint32_t i = 0u; i < 2u; ++i) {
        if (g_ssr.ssr_hist_img[i] != VK_NULL_HANDLE) {
            retire_ssr_image(g_lt.vk, &g_ssr.ssr_hist_img[i], &g_ssr.ssr_hist_mem[i],
                             &g_ssr.ssr_hist_view[i], nullptr, 0u, g_ssr.ssr_last_point);
            g_ssr.ssr_hist_layout[i] = VK_IMAGE_LAYOUT_UNDEFINED;
        }
    }
    g_ssr.ssr_history_valid = false;
    g_ssr.ssr_frame_live    = false;
    g_ssr.ssr_bytes         = 0ull;

    uint64_t b_raw = 0ull, b_h0 = 0ull, b_h1 = 0ull;
    if (!create_rgba16f_mip_image(g_lt.vk, gi_w, gi_h, 1u,
                                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0.70f,
                                  &g_ssr.ssr_raw_img, &g_ssr.ssr_raw_mem, &g_ssr.ssr_raw_view, nullptr, &b_raw) ||
        !create_rgba16f_mip_image(g_lt.vk, gi_w, gi_h, 1u,
                                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0.75f,
                                  &g_ssr.ssr_hist_img[0], &g_ssr.ssr_hist_mem[0], &g_ssr.ssr_hist_view[0], nullptr, &b_h0) ||
        !create_rgba16f_mip_image(g_lt.vk, gi_w, gi_h, 1u,
                                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0.75f,
                                  &g_ssr.ssr_hist_img[1], &g_ssr.ssr_hist_mem[1], &g_ssr.ssr_hist_view[1], nullptr, &b_h1)) {
        return false;
    }
    g_ssr.ssr_raw_layout     = VK_IMAGE_LAYOUT_UNDEFINED;
    g_ssr.ssr_hist_layout[0] = VK_IMAGE_LAYOUT_UNDEFINED;
    g_ssr.ssr_hist_layout[1] = VK_IMAGE_LAYOUT_UNDEFINED;
    g_ssr.ssr_w              = gi_w;
    g_ssr.ssr_h              = gi_h;
    g_ssr.ssr_active_idx     = 0u;
    g_ssr.ssr_bytes          = b_raw + b_h0 + b_h1;

    if (!g_ssr.logged_ssr) {
        printf("[SSR/Feedback] Bounded-VNDF Hi-Z Glossy SSR (%ux%u RGBA16F) + 5-Mip Karis prev_hdr Pyramid (%.2f MiB VRAM)\n",
               gi_w, gi_h, (double)(g_ssr.ssr_bytes + g_ssr.prev_hdr_bytes) / (1024.0 * 1024.0));
        fflush(stdout);
        g_ssr.logged_ssr = true;
    }
    return true;
}

void lt_ssr_shutdown_resources(VulkanContext *vk) {
    if (vk != nullptr && vk->device != VK_NULL_HANDLE) {
        lt_ssr_reap_retired(vk, true);
        vulkan_pipe_release(vk, g_ssr.pipe_hdr_mip);
        vulkan_pipe_release(vk, g_ssr.pipe_ssr_trace);
        vulkan_pipe_release(vk, g_ssr.pipe_ssr_reuse);
        if (g_ssr.hdr_mip_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, g_ssr.hdr_mip_layout, nullptr);
        if (g_ssr.ssr_layout     != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, g_ssr.ssr_layout, nullptr);
        if (g_ssr.hdr_mip_dsl    != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(vk->device, g_ssr.hdr_mip_dsl, nullptr);
        if (g_ssr.ssr_dsl        != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(vk->device, g_ssr.ssr_dsl, nullptr);

        for (uint32_t m = 0u; m < K_SSR_HDR_MIPS; ++m) {
            if (g_ssr.prev_hdr_mips[m] != VK_NULL_HANDLE) vkDestroyImageView(vk->device, g_ssr.prev_hdr_mips[m], nullptr);
        }
        if (g_ssr.prev_hdr_view != VK_NULL_HANDLE) vkDestroyImageView(vk->device, g_ssr.prev_hdr_view, nullptr);
        if (g_ssr.prev_hdr_img  != VK_NULL_HANDLE) vkDestroyImage(vk->device, g_ssr.prev_hdr_img, nullptr);
        if (g_ssr.prev_hdr_mem  != VK_NULL_HANDLE) vkFreeMemory(vk->device, g_ssr.prev_hdr_mem, nullptr);

        if (g_ssr.ssr_raw_view  != VK_NULL_HANDLE) vkDestroyImageView(vk->device, g_ssr.ssr_raw_view, nullptr);
        if (g_ssr.ssr_raw_img   != VK_NULL_HANDLE) vkDestroyImage(vk->device, g_ssr.ssr_raw_img, nullptr);
        if (g_ssr.ssr_raw_mem   != VK_NULL_HANDLE) vkFreeMemory(vk->device, g_ssr.ssr_raw_mem, nullptr);

        for (uint32_t i = 0u; i < 2u; ++i) {
            if (g_ssr.ssr_hist_view[i] != VK_NULL_HANDLE) vkDestroyImageView(vk->device, g_ssr.ssr_hist_view[i], nullptr);
            if (g_ssr.ssr_hist_img[i]  != VK_NULL_HANDLE) vkDestroyImage(vk->device, g_ssr.ssr_hist_img[i], nullptr);
            if (g_ssr.ssr_hist_mem[i]  != VK_NULL_HANDLE) vkFreeMemory(vk->device, g_ssr.ssr_hist_mem[i], nullptr);
        }

        if (g_ssr.dummy_view     != VK_NULL_HANDLE) vkDestroyImageView(vk->device, g_ssr.dummy_view, nullptr);
        if (g_ssr.dummy_img      != VK_NULL_HANDLE) vkDestroyImage(vk->device, g_ssr.dummy_img, nullptr);
        if (g_ssr.dummy_mem      != VK_NULL_HANDLE) vkFreeMemory(vk->device, g_ssr.dummy_mem, nullptr);
        if (g_ssr.linear_samp    != VK_NULL_HANDLE) vkDestroySampler(vk->device, g_ssr.linear_samp, nullptr);
        if (g_ssr.trilinear_samp != VK_NULL_HANDLE) vkDestroySampler(vk->device, g_ssr.trilinear_samp, nullptr);
    }
    g_ssr = (LightingSsrState){0};
}
