#include "ssr_int.h"

static void exec_ssr_dummy_init(VkCommandBuffer cmd, void *user) {
    (void)user;
    if (cmd == VK_NULL_HANDLE || g_lt.vk == nullptr || g_ssr.dummy_img == VK_NULL_HANDLE) {
        return;
    }
    VkImageLayout dst_clear = g_lt.vk->device_info.supports_unified_image_layouts
                            ? VK_IMAGE_LAYOUT_GENERAL
                            : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    lt_transition_image(cmd, g_ssr.dummy_img, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                        g_ssr.dummy_layout, dst_clear,
                        VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                        VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkClearColorValue cv = { .float32 = { 0.0f, 0.0f, 0.0f, 0.0f } };
    VkImageSubresourceRange rng = {
        .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
        .baseMipLevel   = 0u,
        .levelCount     = 1u,
        .baseArrayLayer = 0u,
        .layerCount     = 1u,
    };
    vkCmdClearColorImage(cmd, g_ssr.dummy_img, dst_clear, &cv, 1u, &rng);
    VkImageLayout rl = lt_read_layout();
    lt_transition_image(cmd, g_ssr.dummy_img, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                        dst_clear, rl,
                        VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    g_ssr.dummy_layout = rl;
}

static void exec_hdr_mip_capture(VkCommandBuffer cmd, void *user) {
    const SsrHdrCapCtx *ctx = (const SsrHdrCapCtx *)user;
    if (cmd == VK_NULL_HANDLE || g_lt.vk == nullptr || ctx == nullptr ||
        ctx->hdr_view == VK_NULL_HANDLE || g_ssr.prev_hdr_img == VK_NULL_HANDLE ||
        g_ssr.pipe_hdr_mip == VK_NULL_HANDLE) {
        return;
    }

    const VkImageLayout rl = lt_read_layout();
    lt_transition_image(cmd, g_ssr.prev_hdr_img, VK_IMAGE_ASPECT_COLOR_BIT, 0u, K_SSR_HDR_MIPS,
                        g_ssr.prev_hdr_layout, VK_IMAGE_LAYOUT_GENERAL,
                        g_ssr.prev_hdr_layout == VK_IMAGE_LAYOUT_UNDEFINED
                            ? VK_PIPELINE_STAGE_2_NONE
                            : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_NONE,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    g_ssr.prev_hdr_layout = VK_IMAGE_LAYOUT_GENERAL;

    VkDescriptorImageInfo imgs[6] = {
        { .sampler = g_ssr.linear_samp, .imageView = ctx->hdr_view,          .imageLayout = rl },
        { .imageView = g_ssr.prev_hdr_mips[0], .imageLayout = VK_IMAGE_LAYOUT_GENERAL },
        { .imageView = g_ssr.prev_hdr_mips[1], .imageLayout = VK_IMAGE_LAYOUT_GENERAL },
        { .imageView = g_ssr.prev_hdr_mips[2], .imageLayout = VK_IMAGE_LAYOUT_GENERAL },
        { .imageView = g_ssr.prev_hdr_mips[3], .imageLayout = VK_IMAGE_LAYOUT_GENERAL },
        { .imageView = g_ssr.prev_hdr_mips[4], .imageLayout = VK_IMAGE_LAYOUT_GENERAL },
    };
    VkWriteDescriptorSet writes[6];
    for (uint32_t i = 0u; i < 6u; ++i) {
        writes[i] = (VkWriteDescriptorSet){
            .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstBinding      = i,
            .descriptorCount = 1u,
            .descriptorType  = (i == 0u) ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                         : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .pImageInfo      = &imgs[i],
        };
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_ssr.pipe_hdr_mip);
    vulkan_cmd_push_descriptors(g_lt.vk, cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                g_ssr.hdr_mip_layout, 0u, 6u, writes);

    HdrMipPush push = {
        .src_w      = ctx->width,
        .src_h      = ctx->height,
        .m0_w       = g_ssr.prev_hdr_mw[0], .m0_h = g_ssr.prev_hdr_mh[0],
        .m1_w       = g_ssr.prev_hdr_mw[1], .m1_h = g_ssr.prev_hdr_mh[1],
        .m2_w       = g_ssr.prev_hdr_mw[2], .m2_h = g_ssr.prev_hdr_mh[2],
        .m3_w       = g_ssr.prev_hdr_mw[3], .m3_h = g_ssr.prev_hdr_mh[3],
        .m4_w       = g_ssr.prev_hdr_mw[4], .m4_h = g_ssr.prev_hdr_mh[4],
        .wide_gamut = ctx->wide_gamut ? 1u : 0u,
    };
    vulkan_cmd_push(cmd, g_ssr.hdr_mip_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof push, &push);
    vkCmdDispatch(cmd, (g_ssr.prev_hdr_mw[0] + 15u) / 16u, (g_ssr.prev_hdr_mh[0] + 15u) / 16u, 1u);

    lt_transition_image(cmd, g_ssr.prev_hdr_img, VK_IMAGE_ASPECT_COLOR_BIT, 0u, K_SSR_HDR_MIPS,
                        VK_IMAGE_LAYOUT_GENERAL, rl,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    g_ssr.prev_hdr_layout     = rl;
    g_ssr.prev_hdr_last_point = g_lt.cur_point;
}

static void exec_ssr_trace_and_reuse(VkCommandBuffer cmd, void *user) {
    const SsrExecCtx *ctx = (const SsrExecCtx *)user;
    if (cmd == VK_NULL_HANDLE || g_lt.vk == nullptr || ctx == nullptr ||
        g_ssr.pipe_ssr_trace == VK_NULL_HANDLE || g_ssr.pipe_ssr_reuse == VK_NULL_HANDLE ||
        g_ssr.ssr_raw_img == VK_NULL_HANDLE ||
        g_ssr.prev_hdr_view == VK_NULL_HANDLE || g_ssr.dummy_view == VK_NULL_HANDLE) {
        return;
    }

    const VkImageLayout rl        = lt_read_layout();
    const uint32_t      w_idx     = ctx->write_idx & 1u;
    const uint32_t      r_idx     = ctx->read_idx  & 1u;
    VkImageView         prev_view = (ctx->history_valid &&
                                     g_ssr.ssr_hist_view[r_idx] != VK_NULL_HANDLE &&
                                     g_ssr.ssr_hist_layout[r_idx] == rl)
                                  ? g_ssr.ssr_hist_view[r_idx]
                                  : g_ssr.dummy_view;

    // Pass 0: Half-res Bounded-VNDF Hi-Z Ray March -> ssr_raw_img
    lt_transition_image(cmd, g_ssr.ssr_raw_img, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                        g_ssr.ssr_raw_layout, VK_IMAGE_LAYOUT_GENERAL,
                        g_ssr.ssr_raw_layout == VK_IMAGE_LAYOUT_UNDEFINED
                            ? VK_PIPELINE_STAGE_2_NONE
                            : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_NONE,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    g_ssr.ssr_raw_layout = VK_IMAGE_LAYOUT_GENERAL;

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_ssr.pipe_ssr_trace);

    VkDescriptorImageInfo p0_imgs[4] = {
        { .sampler = g_ssr.trilinear_samp, .imageView = g_ssr.prev_hdr_view, .imageLayout = rl },
        { .sampler = g_ssr.linear_samp,    .imageView = prev_view,           .imageLayout = rl },
        { .sampler = g_ssr.linear_samp,    .imageView = g_ssr.dummy_view,    .imageLayout = rl },
        { .imageView = g_ssr.ssr_raw_view,                                   .imageLayout = VK_IMAGE_LAYOUT_GENERAL },
    };
    VkWriteDescriptorSet p0_writes[4] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0u, .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &p0_imgs[0] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1u, .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &p0_imgs[1] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2u, .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &p0_imgs[2] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3u, .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          .pImageInfo = &p0_imgs[3] },
    };
    vulkan_cmd_push_descriptors(g_lt.vk, cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                g_ssr.ssr_layout, 0u, 4u, p0_writes);

    SsrComputePush push = {
        .env_bda       = ctx->env_bda,
        .pass_mode     = 0u,
        .max_steps     = ctx->max_steps,
        .history_valid = ctx->history_valid ? 1u : 0u,
        .roughness_max = ctx->roughness_max,
    };
    vulkan_cmd_push(cmd, g_ssr.ssr_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof push, &push);
    vkCmdDispatch(cmd, (ctx->gi_w + 7u) / 8u, (ctx->gi_h + 7u) / 8u, 1u);

    // Transition ssr_raw_img -> sampled read, and ssr_hist_img[w_idx] -> GENERAL storage write
    lt_transition_image(cmd, g_ssr.ssr_raw_img, VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                        VK_IMAGE_LAYOUT_GENERAL, rl,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    g_ssr.ssr_raw_layout = rl;

    lt_transition_image(cmd, g_ssr.ssr_hist_img[w_idx], VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                        g_ssr.ssr_hist_layout[w_idx], VK_IMAGE_LAYOUT_GENERAL,
                        g_ssr.ssr_hist_layout[w_idx] == VK_IMAGE_LAYOUT_UNDEFINED
                            ? VK_PIPELINE_STAGE_2_NONE
                            : (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT),
                        VK_ACCESS_2_NONE,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    g_ssr.ssr_hist_layout[w_idx] = VK_IMAGE_LAYOUT_GENERAL;

    // Pass 1: 4-Neighbor BRDF/Bilateral Spatial Reuse + Variance-Clamped Temporal Blend -> ssr_hist_img[w_idx]
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_ssr.pipe_ssr_reuse);
    VkDescriptorImageInfo p1_imgs[4] = {
        { .sampler = g_ssr.trilinear_samp, .imageView = g_ssr.prev_hdr_view,        .imageLayout = rl },
        { .sampler = g_ssr.linear_samp,    .imageView = prev_view,                  .imageLayout = rl },
        { .sampler = g_ssr.linear_samp,    .imageView = g_ssr.ssr_raw_view,         .imageLayout = rl },
        { .imageView = g_ssr.ssr_hist_view[w_idx],                                  .imageLayout = VK_IMAGE_LAYOUT_GENERAL },
    };
    VkWriteDescriptorSet p1_writes[4] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0u, .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &p1_imgs[0] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1u, .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &p1_imgs[1] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2u, .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &p1_imgs[2] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3u, .descriptorCount = 1u, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          .pImageInfo = &p1_imgs[3] },
    };
    vulkan_cmd_push_descriptors(g_lt.vk, cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                g_ssr.ssr_layout, 0u, 4u, p1_writes);

    push.pass_mode = 1u;
    vulkan_cmd_push(cmd, g_ssr.ssr_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof push, &push);
    vkCmdDispatch(cmd, (ctx->gi_w + 7u) / 8u, (ctx->gi_h + 7u) / 8u, 1u);

    lt_transition_image(cmd, g_ssr.ssr_hist_img[w_idx], VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                        VK_IMAGE_LAYOUT_GENERAL, rl,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    g_ssr.ssr_hist_layout[w_idx] = rl;
    g_ssr.ssr_last_point         = g_lt.cur_point;
}

// ------------------------------------------------------------------ Internal hooks called by lighting_gpu.c

void lt_ssr_claim_frame(VulkanContext *vk) {
    lt_ssr_reap_retired(vk, false);
}

void lt_ssr_invalidate_history(void) {
    g_ssr.prev_hdr_valid    = false;
    g_ssr.ssr_history_valid = false;
    g_ssr.ssr_frame_live    = false;
}

void lt_ssr_ensure_fallback_in_graph(RgGraph *g) {
    g_ssr.ssr_frame_live = false;
    if (g == nullptr || g_lt.vk == nullptr) {
        return;
    }
    if (lt_ssr_ensure_dummy() && g_ssr.dummy_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        rg_add_pass(g, "SsrFallbackInit", RG_PASS_GI, nullptr, 0u, exec_ssr_dummy_init, nullptr);
    }
}

bool lt_ssr_has_valid_prev_hdr(uint32_t width, uint32_t height) {
    const LightingTierConfig *cfg = lighting_tier_config(lighting_get_tier());
    if (!cfg->enable_prev_hdr_gi && !cfg->enable_ssr) {
        return false;
    }
    const VkImageLayout rl = lt_read_layout();
    return g_ssr.prev_hdr_valid &&
           g_ssr.prev_hdr_view != VK_NULL_HANDLE &&
           g_ssr.prev_hdr_layout == rl &&
           g_ssr.prev_hdr_src_w == width &&
           g_ssr.prev_hdr_src_h == height;
}

bool lt_ssr_prepare_graph(RgGraph *g, RgResHandle gi_gbuf_res,
                          uint32_t width, uint32_t height,
                          uint32_t gi_w, uint32_t gi_h, uint64_t env_bda) {
    g_ssr.ssr_frame_live = false;
    if (g == nullptr || g_lt.vk == nullptr || g_lt.terrain_bda != 0ull || gi_w == 0u || gi_h == 0u) {
        return false;
    }
    const LightingTierConfig *cfg = lighting_tier_config(lighting_get_tier());
    if (!cfg->enable_ssr || !lt_ssr_has_valid_prev_hdr(width, height)) {
        return false;
    }
    if (!lt_ssr_ensure_dummy() || !lt_ssr_ensure_pipelines() || !lt_ssr_ensure_ssr_targets(gi_w, gi_h)) {
        return false;
    }

    const uint32_t read_idx  = g_ssr.ssr_active_idx & 1u;
    const uint32_t write_idx = read_idx ^ 1u;
    g_ssr.exec_ctx = (SsrExecCtx){
        .env_bda       = env_bda,
        .gi_w          = gi_w,
        .gi_h          = gi_h,
        .max_steps     = cfg->ssr_max_steps,
        .write_idx     = write_idx,
        .read_idx      = read_idx,
        .roughness_max = cfg->ssr_roughness_max,
        .history_valid = g_ssr.ssr_history_valid,
    };

    RgAccess acc[] = { { gi_gbuf_res, RG_USE_COMPUTE_READ } };
    rg_add_pass(g, "SSR-VNDF", RG_PASS_GI, acc, 1u, exec_ssr_trace_and_reuse, &g_ssr.exec_ctx);

    g_ssr.ssr_active_idx    = write_idx;
    g_ssr.ssr_history_valid = true;
    g_ssr.ssr_frame_live    = true;
    return true;
}

void lt_ssr_get_prev_hdr_descriptor(VkImageView *out_view, VkSampler *out_sampler, VkImageLayout *out_layout) {
    (void)lt_ssr_ensure_dummy();
    const VkImageLayout rl = lt_read_layout();
    VkImageView view = (g_ssr.prev_hdr_valid && g_ssr.prev_hdr_view != VK_NULL_HANDLE &&
                        g_ssr.prev_hdr_layout == rl)
                     ? g_ssr.prev_hdr_view
                     : g_ssr.dummy_view;
    if (out_view    != nullptr) *out_view    = view;
    if (out_sampler != nullptr) *out_sampler = g_ssr.trilinear_samp;
    if (out_layout  != nullptr) *out_layout  = rl;
}

void lt_ssr_shutdown(VulkanContext *vk) {
    lt_ssr_shutdown_resources(vk);
}

uint64_t lt_ssr_vram_bytes(void) {
    return g_ssr.prev_hdr_bytes + g_ssr.ssr_bytes;
}

// ------------------------------------------------------------------ Public API (include/lighting/lighting.h)

void lighting_get_ssr_descriptor(VkImageView *out_view, VkSampler *out_sampler, VkImageLayout *out_layout) {
    (void)lt_ssr_ensure_dummy();
    const VkImageLayout rl = lt_read_layout();
    const uint32_t idx = g_ssr.ssr_active_idx & 1u;
    VkImageView view = (g_ssr.ssr_frame_live &&
                        g_ssr.ssr_hist_view[idx] != VK_NULL_HANDLE &&
                        g_ssr.ssr_hist_layout[idx] == rl)
                     ? g_ssr.ssr_hist_view[idx]
                     : g_ssr.dummy_view;
    if (out_view    != nullptr) *out_view    = view;
    if (out_sampler != nullptr) *out_sampler = g_ssr.linear_samp;
    if (out_layout  != nullptr) *out_layout  = rl;
}

void lighting_capture_prev_hdr(RgGraph *g, RgResHandle hdr_res, VkImageView hdr_view,
                               uint32_t width, uint32_t height, bool hdr_active) {
    if (g == nullptr || g_lt.vk == nullptr || hdr_view == VK_NULL_HANDLE ||
        width == 0u || height == 0u || !hdr_active || g_lt.terrain_bda != 0ull) {
        g_ssr.prev_hdr_valid = false;
        return;
    }
    const LightingTierConfig *cfg = lighting_tier_config(lighting_get_tier());
    if (!cfg->enable_prev_hdr_gi && !cfg->enable_ssr) {
        g_ssr.prev_hdr_valid = false;
        return;
    }
    if (!lt_ssr_ensure_pipelines() || !lt_ssr_ensure_prev_hdr_targets(width, height)) {
        g_ssr.prev_hdr_valid = false;
        return;
    }

    g_ssr.cap_ctx = (SsrHdrCapCtx){
        .hdr_view   = hdr_view,
        .width      = width,
        .height     = height,
        .wide_gamut = cfg->wide_gamut_rec2020 && (g_lt.debug_view == LIGHTING_DEBUG_LIT),
    };
    RgAccess acc[] = { { hdr_res, RG_USE_COMPUTE_SAMPLED } };
    rg_add_pass(g, "HdrMipFeed", RG_PASS_POST, acc, 1u, exec_hdr_mip_capture, &g_ssr.cap_ctx);
    g_ssr.prev_hdr_valid = true;
}
