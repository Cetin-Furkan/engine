#ifndef ENGINE_LIGHTING_GPU_INT_H
#define ENGINE_LIGHTING_GPU_INT_H

#include "lighting/lighting.h"
#include "graph/graph.h"
#include "vulkan/bda.h"
#include "vulkan/core.h"
#include "vulkan/memory.h"
#include "vulkan/pipe.h"

enum : uint32_t {
    K_LT_ENV_RING_SLOTS  = 4u,
    K_LT_RETIRE_RING_CAP = 8u,
    K_LT_ATLAS_DIM_UMA   = 2048u,
    K_LT_ATLAS_DIM_DISC  = 4096u,
};

typedef struct LightingComputePush {
    uint64_t env_bda;
    uint32_t cascade_idx;
    uint32_t flags;
} LightingComputePush;

static_assert(sizeof(LightingComputePush) == 16u, "LightingComputePush must be 16 bytes");

typedef struct RetiredGiSlab {
    DaBuffer       buf;
    VkImage        img;
    VkDeviceMemory mem;
    VkImageView    view;
    uint64_t       retire_point;
    bool           active;
} RetiredGiSlab;

typedef struct LightingGraphCtx {
    uint64_t env_bda;
    uint32_t gi_w;
    uint32_t gi_h;
    uint32_t hrc_w0;
    uint32_t hrc_h0;
    uint32_t tile_w;
    uint32_t tile_h;
    uint32_t light_cull_flags;
    uint32_t gi_variant;       // bit 0 = has_terrain, bit 1 = has_proxies
} LightingGraphCtx;

typedef struct LightingGpuState {
    VulkanContext        *vk;

    // Unified Set 0 Push Descriptor Layout:
    //   binding 1=ShadowAtlas, 2=IblEnv, 3=BrdfLut, 4=GiTex, 5=SsrTex/PrevHdr, 6=ShadowDepthRaw
    VkDescriptorSetLayout shadow_dsl;

    // GI compute pipelines & hardware-tiled RGBA16F GI output texture (1-tap bilinear in SceneHDR!)
    VkDescriptorSetLayout ssilvb_dsl;
    VkPipelineLayout      gbuf_layout;
    VkPipelineLayout      comp_layout;
    VkPipelineLayout      ssilvb_layout;
    VkPipeline            pipe_gbuf[4];    // [has_terrain | (has_proxies << 1)]
    VkPipeline            pipe_hrc[4];     // [has_terrain | (has_proxies << 1)]
    VkPipeline            pipe_ssilvb[2];  // [0] = trace,        [1] = denoise

    VkImage               gi_tex_img;
    VkDeviceMemory        gi_tex_mem;
    VkImageView           gi_tex_view;
    VkImageLayout         gi_tex_layout;
    VkImage               gi_dummy_img;
    VkDeviceMemory        gi_dummy_mem;
    VkImageView           gi_dummy_view;
    VkImageLayout         gi_dummy_layout;
    VkSampler             gi_sampler;
    bool                  gi_dummy_ready;

    // 4-Cascade 2x2 Shadow Atlas (D32_SFLOAT, allocated lazily only when 3D casters render)
    // plus a tiny 1x1 D32_SFLOAT fallback view for worlds without CSM (e.g. terrain / empty 3D).
    VkImage               shadow_img;
    VkDeviceMemory        shadow_mem;
    VkImageView           shadow_view;
    VkImage               shadow_dummy_img;
    VkDeviceMemory        shadow_dummy_mem;
    VkImageView           shadow_dummy_view;
    VkSampler             shadow_sampler;
    VkSampler             shadow_raw_sampler;
    VkImageLayout         shadow_layout;
    VkImageLayout         shadow_dummy_layout;
    uint32_t              shadow_dim;
    bool                  shadow_ready;
    bool                  shadow_dummy_ready;
    bool                  shadow_rendered;
    bool                  csm_plan_ready;
    LightingShadowBlock   shadow_cpu;
    LightingExtBlock      ext_cpu;
    LightingCsmPlan       csm_plan;

    // Physical Atmospheric Sky + Compute Octahedral Specular IBL + Split-Sum BRDF LUT + L2 SH9
    VkDescriptorSetLayout ibl_brdf_dsl;
    VkDescriptorSetLayout ibl_env_dsl;
    VkDescriptorSetLayout ibl_sh_dsl;
    VkPipelineLayout      ibl_brdf_layout;
    VkPipelineLayout      ibl_env_layout;
    VkPipelineLayout      ibl_sh_layout;
    VkPipeline            pipe_ibl_brdf;
    VkPipeline            pipe_ibl_env;
    VkPipeline            pipe_ibl_sh;

    VkImage               ibl_lut_img;
    VkDeviceMemory        ibl_lut_mem;
    VkImageView           ibl_lut_view;
    VkSampler             ibl_lut_sampler;
    VkImageLayout         ibl_lut_layout;

    VkImage               ibl_env_img;
    VkDeviceMemory        ibl_env_mem;
    VkImageView           ibl_env_view;
    VkImageView           ibl_env_mip0_view;
    VkImageView           ibl_env_mip_views[K_LIGHTING_IBL_ENV_MIPS];
    VkSampler             ibl_env_sampler;
    VkImageLayout         ibl_env_img_layout;

    DaBuffer              ibl_sh_buf;
    bool                  ibl_res_ready;
    bool                  ibl_brdf_baked;
    bool                  ibl_env_dirty;
    bool                  ibl_ready;
    bool                  ibl_logged;

    // Live physical sky sun angles & preset index
    float                 sun_elev_rad;
    float                 sun_azim_rad;
    float                 sky_turbidity;
    uint32_t              sky_preset_idx;
    bool                  sun_initialized;

    // Analytic exponential height fog + Rayleigh/Mie aerial perspective
    float                 fog_density;
    float                 fog_height_falloff;
    float                 fog_base_z;
    float                 fog_sun_scatter;
    float                 fog_color[3];
    float                 fog_max_opacity;

    // 16x16 Screen-Tile 128-Bit Compute Light Culler
    VkPipelineLayout      light_cull_layout;
    VkPipeline            pipe_light_cull;
    DaBuffer              tile_mask_buf;
    uint64_t              tile_mask_last_point;
    uint32_t              tile_w;
    uint32_t              tile_h;
    bool                  tile_mask_used;
    bool                  tile_cull_ran;
    bool                  has_lit_translucent;

    // BDA Env ring & GI slab
    DaBuffer              env_buf;
    DaBuffer              gi_slab;
    RetiredGiSlab         retired_gi[K_LT_RETIRE_RING_CAP];
    VkSemaphore           acquire_sem;
    uint64_t              cur_point;
    uint64_t              gi_last_point;
    uint32_t              env_slot;
    bool                  env_ready;

    // Per-frame submitted scene lists
    LightingMatSlot       mat_cpu[K_LIGHTING_MAT_SLOTS];
    LightingProxy         proxies[K_LIGHTING_MAX_PROXIES];
    uint32_t              proxy_count;
    LightingLightGpu      lights[K_LIGHTING_MAX_LIGHTS];
    uint32_t              light_count;

    // GI / Oracle / Debug / Render Tier runtime state
    bool                  gi_user_on;
    bool                  gi_frame_live;
    LightingDebugView     debug_view;
    LightingRenderTier    last_applied_tier;
    uint32_t              oracle_mode;
    uint32_t              frame_index;
    uint32_t              ping_index;
    bool                  history_valid;
    bool                  have_prev_cam;
    bool                  logged_init;
    bool                  logged_gi;

    uint32_t              full_w;
    uint32_t              full_h;
    uint32_t              gi_w;
    uint32_t              gi_h;
    uint32_t              hrc_w0;
    uint32_t              hrc_h0;
    uint32_t              hrc_offsets[K_LIGHTING_MAX_CASCADES];
    uint32_t              hrc_total_rays;
    uint32_t              ssilvb_slices;
    uint32_t              ssilvb_steps;

    VkDeviceSize          off_gbuf;
    VkDeviceSize          off_hrc;
    VkDeviceSize          off_gi[2];
    VkDeviceSize          off_tiles;
    uint32_t              gi_tile_max;

    LightingCameraParams  curr_cam;
    LightingCameraParams  prev_cam;

    bool                  has_ground;
    bool                  prev_has_ground;
    float                 ground_z;
    float                 ground_alb[3];

    uint64_t              terrain_bda;
    uint64_t              prev_terrain_bda;
    float                 elev_base_m;
    float                 vert_scale;
    uint64_t              scene_hiz_bda;
    LightingSceneGeom     scene_geom;
    float                 scene_bounds[K_LIGHTING_MAX_SCENE_INST][4];

    LightingGraphCtx      lg_ctx;
} LightingGpuState;

extern LightingGpuState g_lt;

// Shared internal helpers (lighting_gpu.c)
VkDeviceSize  lt_align_up_size(VkDeviceSize v, VkDeviceSize a);
void          lt_reap_retired_slabs(VulkanContext *vk, bool force_all);
void          lt_retire_slab(VulkanContext *vk, DaBuffer *buf, uint64_t last_point);
void          lt_cmd_compute_barrier(VkCommandBuffer cmd, VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access);
VkImageLayout lt_read_layout(void);
void          lt_populate_studio_light(LightingShadowBlock *sb);

// 4-Cascade Shadow Atlas module (csm.c)
bool          lt_ensure_shadow_dsl(void);
bool          lt_ensure_shadow_fallback(void);
bool          lt_ensure_shadow_resources(void);
void          lt_csm_shutdown(VulkanContext *vk);
VkImageLayout lt_shadow_attach_layout(void);
void          lt_transition_image(VkCommandBuffer cmd, VkImage img, VkImageAspectFlags aspect,
                                  uint32_t base_mip, uint32_t mip_count,
                                  VkImageLayout old_layout, VkImageLayout new_layout,
                                  VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                                  VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access);

// Compute Specular IBL + Physical Sky + L2 SH9 module (ibl.c)
bool          lt_ensure_ibl_resources(void);
void          lt_ibl_shutdown(VulkanContext *vk);
void          lt_ibl_prepare_graph(RgGraph *g, bool allow_bake);

// 16x16 Screen-Tile 128-Bit Compute Light Culler module (light_cull.c)
bool          lt_light_cull_ensure(uint32_t width, uint32_t height);
void          lt_light_cull_schedule(RgGraph *g, RgResHandle gi_gbuf_res, uint64_t env_bda, uint32_t flags);
void          lt_light_cull_shutdown(VulkanContext *vk);

// Bounded-VNDF Hi-Z SSR + prev_hdr 5-Mip Karis Feedback module (ssr/ssr_pass.c)
void          lt_ssr_claim_frame(VulkanContext *vk);
void          lt_ssr_invalidate_history(void);
void          lt_ssr_ensure_fallback_in_graph(RgGraph *g);
bool          lt_ssr_has_valid_prev_hdr(uint32_t width, uint32_t height);
bool          lt_ssr_prepare_graph(RgGraph *g, RgResHandle gi_gbuf_res,
                                   uint32_t width, uint32_t height,
                                   uint32_t gi_w, uint32_t gi_h, uint64_t env_bda);
void          lt_ssr_get_prev_hdr_descriptor(VkImageView *out_view, VkSampler *out_sampler, VkImageLayout *out_layout);
void          lt_ssr_shutdown(VulkanContext *vk);
uint64_t      lt_ssr_vram_bytes(void);

#endif /* ENGINE_LIGHTING_GPU_INT_H */
