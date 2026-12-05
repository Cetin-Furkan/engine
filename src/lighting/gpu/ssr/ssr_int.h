#ifndef ENGINE_LIGHTING_SSR_INT_H
#define ENGINE_LIGHTING_SSR_INT_H

#include "lighting/gpu/lighting_gpu_int.h"

enum : uint32_t {
    K_SSR_HDR_MIPS        = 5u,
    K_SSR_RETIRE_RING_CAP = 8u,
};

typedef struct HdrMipPush {
    uint32_t src_w, src_h;
    uint32_t m0_w, m0_h;
    uint32_t m1_w, m1_h;
    uint32_t m2_w, m2_h;
    uint32_t m3_w, m3_h;
    uint32_t m4_w, m4_h;
    uint32_t wide_gamut;
    uint32_t pad0, pad1, pad2;
} HdrMipPush;

static_assert(sizeof(HdrMipPush) == 64u, "HdrMipPush must be 64 bytes");

typedef struct SsrComputePush {
    uint64_t env_bda;
    uint32_t pass_mode;
    uint32_t max_steps;
    uint32_t history_valid;
    float    roughness_max;
} SsrComputePush;

static_assert(sizeof(SsrComputePush) == 24u, "SsrComputePush must be 24 bytes");

typedef struct RetiredSsrPack {
    VkImage        img;
    VkDeviceMemory mem;
    VkImageView    full_view;
    VkImageView    mip_views[K_SSR_HDR_MIPS];
    uint32_t       mip_count;
    uint64_t       retire_point;
    bool           active;
} RetiredSsrPack;

typedef struct SsrHdrCapCtx {
    VkImageView hdr_view;
    uint32_t    width;
    uint32_t    height;
    bool        wide_gamut;
} SsrHdrCapCtx;

typedef struct SsrExecCtx {
    uint64_t env_bda;
    uint32_t gi_w;
    uint32_t gi_h;
    uint32_t max_steps;
    uint32_t write_idx;
    uint32_t read_idx;
    float    roughness_max;
    bool     history_valid;
} SsrExecCtx;

typedef struct LightingSsrState {
    // Samplers & Push-Descriptor Layouts / Pipelines (allocated lazily on first Tier >= 2 frame)
    VkSampler             trilinear_samp;
    VkSampler             linear_samp;
    VkDescriptorSetLayout hdr_mip_dsl;
    VkPipelineLayout      hdr_mip_layout;
    VkPipeline            pipe_hdr_mip;
    VkDescriptorSetLayout ssr_dsl;
    VkPipelineLayout      ssr_layout;
    VkPipeline            pipe_ssr_trace;
    VkPipeline            pipe_ssr_reuse;
    bool                  pipes_ready;
    bool                  pipes_failed;

    // 1x1 transparent RGBA16F fallback view (0,0,0,0) for Tier 1 / 2D / Frame 0
    VkImage               dummy_img;
    VkDeviceMemory        dummy_mem;
    VkImageView           dummy_view;
    VkImageLayout         dummy_layout;
    bool                  dummy_ready;

    // Previous-frame 5-mip Karis-weighted linear HDR radiance pyramid (half-res base)
    VkImage               prev_hdr_img;
    VkDeviceMemory        prev_hdr_mem;
    VkImageView           prev_hdr_view;
    VkImageView           prev_hdr_mips[K_SSR_HDR_MIPS];
    VkImageLayout         prev_hdr_layout;
    uint32_t              prev_hdr_src_w;
    uint32_t              prev_hdr_src_h;
    uint32_t              prev_hdr_mw[K_SSR_HDR_MIPS];
    uint32_t              prev_hdr_mh[K_SSR_HDR_MIPS];
    uint64_t              prev_hdr_last_point;
    uint64_t              prev_hdr_bytes;
    bool                  prev_hdr_valid;

    // Half-res SSR raw scratch + ping-pong temporally stabilized RGBA16F history
    VkImage               ssr_raw_img;
    VkDeviceMemory        ssr_raw_mem;
    VkImageView           ssr_raw_view;
    VkImageLayout         ssr_raw_layout;
    VkImage               ssr_hist_img[2];
    VkDeviceMemory        ssr_hist_mem[2];
    VkImageView           ssr_hist_view[2];
    VkImageLayout         ssr_hist_layout[2];
    uint32_t              ssr_w;
    uint32_t              ssr_h;
    uint32_t              ssr_active_idx;
    uint64_t              ssr_last_point;
    uint64_t              ssr_bytes;
    bool                  ssr_history_valid;
    bool                  ssr_frame_live;
    bool                  logged_ssr;

    RetiredSsrPack        retired[K_SSR_RETIRE_RING_CAP];
    SsrHdrCapCtx          cap_ctx;
    SsrExecCtx            exec_ctx;
} LightingSsrState;

extern LightingSsrState g_ssr;

// Internal lifecycle & resource helpers (ssr_resources.c)
bool lt_ssr_ensure_dummy(void);
bool lt_ssr_ensure_pipelines(void);
bool lt_ssr_ensure_prev_hdr_targets(uint32_t full_w, uint32_t full_h);
bool lt_ssr_ensure_ssr_targets(uint32_t gi_w, uint32_t gi_h);
void lt_ssr_reap_retired(VulkanContext *vk, bool force_all);
void lt_ssr_shutdown_resources(VulkanContext *vk);

#endif /* ENGINE_LIGHTING_SSR_INT_H */
