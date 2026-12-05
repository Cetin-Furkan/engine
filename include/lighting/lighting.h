#ifndef ENGINE_LIGHTING_H
#define ENGINE_LIGHTING_H

#include "lighting/tier.h"
#include "vulkan/types.h"
#include <stddef.h>
#include <stdint.h>

// ============================================================================
// Engine v0.2 Milestone 4: First-Class Global Illumination & Visibility Kernel
// - 2026 SSILVB (Screen-Space Indirect Lighting with 32-Bit Visibility Bitmasks)
// - Split / Holographic Radiance Cascades (HRC, 4-Level Constant Space-Angle)
// - Dual Hardware Oracles (UMA Analytical+HiZ+DEM vs Discrete High-Density/RT)
// - Unified BDA Environment + Material Look Slab (Zero VkDescriptorSets)
// ============================================================================

enum : uint32_t {
    K_LIGHTING_MAGIC            = 0x4C474934u, // "LGI4"
    K_LIGHTING_EXT_MAGIC        = 0x4C455831u, // "LEX1"
    K_LIGHTING_MAT_SLOTS        = 64u,
    K_LIGHTING_MAX_PROXIES      = 128u,
    K_LIGHTING_MAX_SCENE_INST   = 128u,
    K_LIGHTING_MAX_LIGHTS       = 128u,
    K_LIGHTING_MAX_CASCADES     = 4u,
    K_LIGHTING_CSM_CASCADES     = 4u,
    K_LIGHTING_TILE_SIZE        = 16u,
    K_LIGHTING_IBL_ENV_DIM      = 256u,
    K_LIGHTING_IBL_ENV_MIPS     = 6u,
    K_LIGHTING_IBL_LUT_DIM      = 128u,
    K_LIGHTING_HEADER_OFFSET    = 2048u,
    K_LIGHTING_PROXIES_OFFSET   = 2304u,
    K_LIGHTING_SCENE_OFFSET     = 10496u,      // 2304 + 128*64
    K_LIGHTING_BOUNDS_OFFSET    = 10560u,      // 10496 + 64
    K_LIGHTING_ENV_SLICE_SIZE   = 12608u,      // 10560 + 128*16 (preserved ABI)
    K_LIGHTING_SHADOW_OFFSET    = 12608u,      // LightingShadowBlock (144 B)
    K_LIGHTING_EXT_OFFSET       = 12800u,      // LightingExtBlock (512 B, 256B aligned)
    K_LIGHTING_LIGHTS_OFFSET    = 13312u,      // LightingLightGpu[128] (8192 B, 256B aligned)
    K_LIGHTING_ENV_ALLOC_STRIDE = 21504u,      // 256-byte aligned ring stride
};

enum : uint32_t {
    K_LIGHTING_FLAG_HAS_SHADOW   = 1u << 0,
    K_LIGHTING_FLAG_FILT_IN_GBUF = 1u << 1,
    K_LIGHTING_FLAG_HAS_IBL      = 1u << 2,
    K_LIGHTING_FLAG_HAS_CSM      = 1u << 3,
    K_LIGHTING_DEBUG_SHIFT       = 4u,
    K_LIGHTING_DEBUG_MASK        = 0xFu << 4u,
    K_LIGHTING_FLAG_HAS_GI_TEX   = 1u << 8,
    K_LIGHTING_TIER_SHIFT        = 9u,
    K_LIGHTING_TIER_MASK         = 0x3u << 9u,
    K_LIGHTING_FLAG_WIDE_GAMUT   = 1u << 11,
    K_LIGHTING_FLAG_HAS_SSR_TEX  = 1u << 12,
    K_LIGHTING_FLAG_HAS_PREV_HDR = 1u << 13,
};

typedef enum LightingDebugView : uint32_t {
    LIGHTING_DEBUG_LIT       = 0u,
    LIGHTING_DEBUG_ALBEDO    = 1u,
    LIGHTING_DEBUG_NORMALS   = 2u,
    LIGHTING_DEBUG_ROUGHNESS = 3u,
    LIGHTING_DEBUG_DEPTH     = 4u,
    LIGHTING_DEBUG_GI        = 5u,
    LIGHTING_DEBUG_AO        = 6u,
    LIGHTING_DEBUG_SHADOW    = 7u,
    LIGHTING_DEBUG_MESHLETS  = 8u,
    LIGHTING_DEBUG_CASCADES  = 9u,
    LIGHTING_DEBUG_COUNT     = 10u,
} LightingDebugView;

typedef enum LightingLightKind : uint32_t {
    LIGHTING_LIGHT_POINT       = 0u,
    LIGHTING_LIGHT_SPOT        = 1u,
    LIGHTING_LIGHT_DIRECTIONAL = 2u,
} LightingLightKind;

enum : uint32_t {
    K_LIGHTING_LIGHT_ENABLED      = 1u << 0,
    K_LIGHTING_LIGHT_SPECULAR     = 1u << 1,
    K_LIGHTING_LIGHT_PREPROCESSED = 1u << 2,
};

// 64-byte cache-line-aligned analytic Point / Spot / Directional light for Tiled Multi-Light PBR.
typedef struct LightingLightGpu {
    alignas(64) float pos[3];     // World position (Point / Spot)
    float             range;      // Physical cutoff radius (> 0 for local lights)
    float             dir[3];     // Normalized world emission direction (Spot / Directional)
    uint32_t          kind;       // LightingLightKind
    float             color[3];   // Linear HDR color * intensity
    float             inner_cos;  // cos(inner_cone_angle) for Spot
    float             outer_cos;  // cos(outer_cone_angle) for Spot
    float             radius;     // Soft sphere/emitter radius for representative specular
    uint32_t          flags;      // K_LIGHTING_LIGHT_*
    uint32_t          entity_id;  // Optional ECS entity id
} LightingLightGpu;

static_assert(sizeof(LightingLightGpu) == 64u, "LightingLightGpu must be 64 bytes");

// 512-byte Extended Lighting Block at env_bda + 12800 (4-Cascade CSM + Compute IBL + Tiled Lights).
typedef struct LightingExtBlock {
    alignas(64) float csm_vp[4][16];      // World -> (atlas_u, atlas_v, depth, 1) per cascade
    float             csm_uv_bounds[4][4];// [u_min, v_min, u_max, v_max] safe clamp bounds per cascade
    float             csm_splits[4];      // Cascade coverage radii / split distances
    float             csm_bias[4];        // Per-cascade world-space normal bias
    uint32_t          csm_count;          // Active cascade count (0..4)
    float             csm_blend_frac;     // Smooth inter-cascade transition fraction
    uint32_t          ibl_ready;          // 1 when Octahedral IBL + BRDF LUT + SH9 are baked
    uint32_t          ibl_mip_count;      // Number of octahedral roughness mip levels (6)
    uint64_t          ibl_sh_bda;         // BDA of float4[9] cosine-convolved L2 SH9 irradiance
    uint64_t          lights_bda;         // BDA of LightingLightGpu[light_count]
    uint64_t          tile_mask_bda;      // BDA of uint4[tile_count_x * tile_count_y] 128b masks
    uint32_t          light_count;        // Active analytic lights (0..128)
    uint32_t          tile_count_x;       // ceil(full_width / 16)
    uint32_t          tile_count_y;       // ceil(full_height / 16)
    uint32_t          tile_cull_active;   // 1 when 16x16 tile bitmask compute pass ran
    float             ibl_intensity;      // Global IBL radiance multiplier
    float             sky_turbidity;      // Physical Rayleigh+Mie sky turbidity
    float             sky_sun_elev_rad;   // Live sun elevation (radians)
    float             sky_sun_azim_rad;   // Live sun azimuth (radians)
    uint32_t          ext_magic;          // K_LIGHTING_EXT_MAGIC ("LEX1")
    uint32_t          gi_tile_max;        // Max 8x8 GI/SSR tiles (tile_w * tile_h)
    uint64_t          gi_tiles_bda;       // BDA of LightingTileMeta + active GI/SSR tile lists in gi_slab
    float             ssr_rgh_thresh;     // Roughness cutoff for SSR active-tile compaction
    float             fog_density;        // Analytic exponential height fog density (0 = off)
    float             fog_height_falloff; // Height decay rate per world unit above fog_base_z
    float             fog_base_z;         // World Z base height of exponential fog
    float             fog_sun_scatter;    // Forward Mie volumetric sun-glow scattering strength
    float             fog_color[3];       // Linear RGB aerial in-scatter tint (0 => auto sky horizon)
    float             fog_max_opacity;    // Maximum aerial fog opacity [0..1]
    uint32_t          pad[9];
} LightingExtBlock;

static_assert(sizeof(LightingExtBlock) == 512u, "LightingExtBlock must be 512 bytes");
static_assert(offsetof(LightingExtBlock, ibl_sh_bda) == 368u, "ibl_sh_bda offset == 368");
static_assert(offsetof(LightingExtBlock, light_count) == 392u, "light_count offset == 392");
static_assert(offsetof(LightingExtBlock, gi_tiles_bda) == 432u, "gi_tiles_bda offset == 432");
static_assert(K_LIGHTING_EXT_OFFSET + sizeof(LightingExtBlock) == K_LIGHTING_LIGHTS_OFFSET,
              "LightingExtBlock meets K_LIGHTING_LIGHTS_OFFSET");
static_assert(K_LIGHTING_LIGHTS_OFFSET + K_LIGHTING_MAX_LIGHTS * sizeof(LightingLightGpu) == K_LIGHTING_ENV_ALLOC_STRIDE,
              "Lights array fits cleanly in K_LIGHTING_ENV_ALLOC_STRIDE");

// 144-byte directional shadow map + studio sky & perspective block at env_bda + 12608.
typedef struct LightingShadowBlock {
    alignas(16) float light_vp[16]; // Row-major world -> (u, v, depth, 1)
    float             sun_dir[3];
    float             inv_shadow_res;
    float             sun_color[3];
    float             persp;
    float             sky_top[3];
    float             prev_persp;
    float             sky_horizon[3];
    float             normal_bias;
    float             sky_ground[3];
    uint32_t          shadow_enabled;
} LightingShadowBlock;

static_assert(sizeof(LightingShadowBlock) == 144u, "LightingShadowBlock must be 144 bytes");
static_assert(K_LIGHTING_SHADOW_OFFSET + sizeof(LightingShadowBlock) <= K_LIGHTING_ENV_ALLOC_STRIDE,
              "LightingShadowBlock fits in env ring stride");

// 64-byte scene meshlet geometry table pointer block located at K_LIGHTING_SCENE_OFFSET.
typedef struct LightingSceneGeom {
    alignas(16) uint64_t meshlets_bda;
    uint64_t vertices_bda;
    uint64_t triangles_bda;
    uint64_t instances_bda;
    uint64_t bounds_bda;
    uint32_t inst_count;
    uint32_t pad0;
    uint64_t pad1;
} LightingSceneGeom;

static_assert(sizeof(LightingSceneGeom) == 64u, "LightingSceneGeom must be 64 bytes");

enum : uint32_t {
    LIGHTING_PROXY_OBB       = 0u,
    LIGHTING_PROXY_ELLIPSOID = 1u,
    LIGHTING_PROXY_TORUS     = 2u, // extents = { major_R, minor_r, 0 }, local Y symmetry axis
    LIGHTING_PROXY_CYLINDER  = 3u, // extents = { rx, half_h_y, rz }, local Y symmetry axis
    LIGHTING_PROXY_CONE      = 4u, // extents = { rx, half_h_y, rz }, apex +half_h_y, base -half_h_y
};

enum : uint16_t {
    K_LIGHTING_PROXY_FLAG_QUAT  = 1u << 0, // trig_pitch/trig_yaw hold snorm16x4 unit quaternion (qx,qy,qz,qw)
    K_LIGHTING_PROXY_FLAG_SCENE = 1u << 1, // Scene meshlet proxy (Hi-Z depth owns exact shape when active)
};

enum : uint32_t {
    LIGHTING_ORACLE_ANALYTICAL_UMA = 0u,
    LIGHTING_ORACLE_DISCRETE_HIGH  = 1u,
};

// 32-byte material emission slot (binary-identical to shaders/material.slang).
typedef struct LightingMatSlot {
    float emit_r;
    float emit_g;
    float emit_b;
    float glow;
    float reserved[4];
} LightingMatSlot;

static_assert(sizeof(LightingMatSlot) == 32u, "LightingMatSlot must be 32 bytes");

// 64-byte cache-line-aligned 3D analytical occluder & emitter proxy for HRC + G-buffer.
typedef struct LightingProxy {
    alignas(64) float center[3];
    uint32_t kind;          // LIGHTING_PROXY_{OBB,ELLIPSOID,TORUS,CYLINDER,CONE}
    float    extents[3];    // Half-extents (OBB/Cylinder/Cone), semi-axes (Ellipsoid), or (R,r,0) (Torus)
    float    roughness;
    float    pitch_rad;
    float    yaw_rad;
    uint16_t alb_f16[3];    // Linear diffuse reflectance RGB in IEEE fp16
    uint16_t flags;         // K_LIGHTING_PROXY_FLAG_*
    uint16_t emi_f16[3];       // Outgoing emissive + thermal radiance RGB in IEEE fp16
    uint16_t bound_radius_f16; // Tight world-space circumsphere radius in IEEE fp16
    uint32_t trig_pitch;       // snorm16x2 (qx, qy) when K_LIGHTING_PROXY_FLAG_QUAT set; else sin/cos pitch fp16
    uint32_t trig_yaw;         // snorm16x2 (qz, qw) when K_LIGHTING_PROXY_FLAG_QUAT set; else sin/cos yaw   fp16
} LightingProxy;

static_assert(sizeof(LightingProxy) == 64u, "LightingProxy must be 64 bytes");

// 16-byte GI G-buffer texel (128-bit cache-line-divisible load/store).
typedef struct LightingGbufTexel {
    alignas(16) float view_z;     // <= -1.0e20f indicates sky / empty background
    uint32_t oct_nrm_s16;         // View-space unit normal in octahedral snorm16x2
    uint32_t direct_rgb9e5;       // Direct + emissive radiance in shared-exponent RGB9E5
    uint32_t alb_flags;           // R8 | G8<<8 | B8<<16 | flags<<24
} LightingGbufTexel;

static_assert(sizeof(LightingGbufTexel) == 16u, "LightingGbufTexel must be 16 bytes");

// 16-byte temporally & spatially resolved GI texel sampled by surface shaders via BDA.
typedef struct LightingGiTexel {
    alignas(16) float view_z;     // <= -1.0e20f indicates sky / empty background
    uint32_t packed_nrm_bent;     // [15:0] oct_snorm8 view normal, [31:16] oct_snorm8 bent normal
    uint32_t irr_rgb9e5;          // Multi-bounce indirect diffuse irradiance (HRC + SSILVB)
    uint16_t ao_unorm16;          // 32-bit visibility bitmask ambient visibility [0..1] in unorm16
    uint16_t conf_unorm16;        // Temporal accumulation confidence [0..1] in unorm16
} LightingGiTexel;

static_assert(sizeof(LightingGiTexel) == 16u, "LightingGiTexel must be 16 bytes");

// 256-byte BDA frame header located at (env_bda + K_LIGHTING_HEADER_OFFSET).
typedef struct LightingFrameHeader {
    uint32_t magic;
    uint32_t gi_enabled;
    uint32_t oracle_mode;
    uint32_t frame_index;
    uint32_t full_width;
    uint32_t full_height;
    uint32_t gi_width;
    uint32_t gi_height;
    uint32_t hrc_w0;
    uint32_t hrc_h0;
    uint32_t proxy_count;
    uint32_t has_ground;
    float    ground_z;
    float    ground_r;
    float    ground_g;
    float    ground_b;
    uint64_t proxies_bda;
    uint64_t gbuf_bda;
    uint64_t hrc_bda;
    uint64_t gi_curr_bda;
    uint64_t gi_prev_bda;
    uint64_t terrain_dir_bda;
    uint64_t scene_hiz_bda;
    float    elev_base_m;
    float    vertical_scale;
    uint32_t history_valid;
    uint32_t ssilvb_slices;
    uint32_t ssilvb_steps;
    uint32_t hrc_cascades;
    float    qx, qy, qz, qw;
    float    cam_x, cam_y, cam_z, zoom;
    float    prev_qx, prev_qy, prev_qz, prev_qw;
    float    prev_cam_x, prev_cam_y, prev_cam_z, prev_zoom;
    float    gi_intensity;
    float    ao_strength;
    float    ssilvb_radius_px;
    float    thickness_world;
    uint32_t hrc_offset_rays[4];
    uint64_t scene_geom_bda;
    uint32_t scene_inst_count;
    uint32_t scene_flags;
} LightingFrameHeader;

static_assert(offsetof(LightingFrameHeader, proxies_bda) == 64u, "proxies_bda offset");
static_assert(offsetof(LightingFrameHeader, qx) == 144u, "camera quat offset");
static_assert(offsetof(LightingFrameHeader, hrc_offset_rays) == 224u, "hrc offsets");
static_assert(sizeof(LightingFrameHeader) == 256u, "LightingFrameHeader must be 256 bytes");

typedef struct LightingCameraParams {
    float qx, qy, qz, qw;
    float cam_x, cam_y, cam_z;
    float zoom;
    float persp;
} LightingCameraParams;

typedef struct LightingSsilvbSample {
    float delta_view[3]; // Neighbor view-space offset (P_sample - P_center)
    float normal_view[3];// Neighbor view-space unit normal
    float radiance[3];   // Neighbor outgoing direct+emissive radiance
} LightingSsilvbSample;

typedef struct LightingSsilvbSliceResult {
    uint32_t vis_mask;       // Final 32-bit angular sector occlusion bitmask
    float    visibility;     // Unoccluded hemisphere fraction [0..1]
    float    bent_tilt;      // Unoccluded direction bias in [-1..+1] along slice tangent
    float    indirect_rgb[3];// Single-bounce local diffuse irradiance accumulated along slice
} LightingSsilvbSliceResult;

typedef struct LightingBenchStats {
    bool               gi_enabled;
    bool               ibl_ready;
    bool               ssr_active;
    LightingRenderTier active_tier;
    uint32_t           oracle_mode;
    uint32_t           gi_width;
    uint32_t           gi_height;
    uint32_t           hrc_probes_c0;
    uint32_t           hrc_total_rays;
    uint32_t           ssilvb_slices;
    uint32_t           ssilvb_steps;
    uint32_t           active_proxies;
    uint32_t           active_lights;
    uint32_t           csm_cascades;
    uint64_t           bda_bytes;
    uint64_t           ssr_vram_bytes;
} LightingBenchStats;

// ----------------------------------------------------------------------------
// Pure C23 Mathematical, Bitmask & Codec Kernels (CPU + Standalone Testable)
// ----------------------------------------------------------------------------

uint16_t lighting_f32_to_f16(float v);
float    lighting_f16_to_f32(uint16_t h);

uint32_t lighting_pack_rgb9e5(float r, float g, float b);
void     lighting_unpack_rgb9e5(uint32_t packed, float out_rgb[3]);

uint32_t lighting_pack_oct_snorm16(float nx, float ny, float nz);
void     lighting_unpack_oct_snorm16(uint32_t packed, float out_nrm[3]);

uint16_t lighting_pack_oct_snorm8(float nx, float ny, float nz);
void     lighting_unpack_oct_snorm8(uint16_t packed, float out_nrm[3]);

// 2026 SSILVB 32-Bit Visibility Bitmask sector encoder for angular span [alpha_min, alpha_max] in [0, 1].
uint32_t lighting_ssilvb_sector_mask(float alpha_min, float alpha_max);

// Evaluates one horizon slice along tangent (tx, ty, 0) using 32-bit visibility bitmasks.
LightingSsilvbSliceResult lighting_ssilvb_eval_slice(const float center_nrm[3],
                                                     float slice_cos,
                                                     float slice_sin,
                                                     float thickness,
                                                     const LightingSsilvbSample *samples,
                                                     uint32_t sample_count);

// Exact Split / Holographic Radiance Cascade interval merge operator:
// L_c(x, w) = L_near + beta_near * 0.5 * (L_far_a + L_far_b).
void lighting_hrc_merge_ray(const float near_rad[3], float near_beta,
                            const float far_rad_a[3], const float far_rad_b[3],
                            float out_rad[3]);

// Jimenez 2016 / 2026 albedo-preserving multi-bounce ambient occlusion curve.
void lighting_gtao_multibounce(float visibility, const float albedo[3], float out_ao_rgb[3]);

// Analytical world-space ray interval [t_min, t_max] intersection against a 3D LightingProxy.
bool lighting_ray_proxy_interval(const float ro[3], const float rd[3],
                                 float t_min, float t_max,
                                 const LightingProxy *proxy,
                                 float *out_t, float out_nrm[3]);

// Helpers to populate a 64-byte LightingProxy with IEEE fp16 albedo/emissive & exact 3D orientation.
void lighting_proxy_fill(LightingProxy *out, uint32_t kind,
                         const float center[3], const float extents[3],
                         float pitch_rad, float yaw_rad, float roughness,
                         const float albedo[3], const float emissive[3]);
void lighting_proxy_fill_quat(LightingProxy *out, uint32_t kind,
                              const float center[3], const float extents[3],
                              const float rot_q[4], float roughness,
                              const float albedo[3], const float emissive[3]);

// Exact GI resolution, C0 HRC probe grid, cascade offsets, and total HRC ray count
// used by ensure_gi_slab() for a given viewport (width, height) and oracle_mode.
uint32_t lighting_compute_hrc_rays(uint32_t width, uint32_t height,
                                   uint32_t oracle_mode,
                                   uint32_t *out_gi_w, uint32_t *out_gi_h,
                                   uint32_t *out_hrc_w0, uint32_t *out_hrc_h0,
                                   uint32_t out_offsets[K_LIGHTING_MAX_CASCADES]);

// Pure C23 light builders, wrap-safe octahedral env codec, physical sun direction & stabilized 4-cascade CSM solver.
void lighting_light_fill_point(LightingLightGpu *out, const float pos[3], const float color[3],
                               float intensity, float range, float radius, uint32_t entity_id);
void lighting_light_fill_spot(LightingLightGpu *out, const float pos[3], const float dir[3],
                              const float color[3], float intensity, float range,
                              float inner_rad, float outer_rad, float radius, uint32_t entity_id);
void lighting_light_fill_directional(LightingLightGpu *out, const float dir[3],
                                     const float color[3], float intensity, uint32_t entity_id);
void lighting_sun_dir_from_angles(float elev_rad, float azim_rad, float out_dir[3]);
void lighting_sun_color_from_elev(float elev_rad, float out_color[3]);
void lighting_oct_env_encode(const float dir[3], float out_uv[2]);
void lighting_oct_env_decode(float u, float v, float out_dir[3]);

typedef struct LightingCsmPlan {
    float    clip_vp[K_LIGHTING_CSM_CASCADES][16];
    float    atlas_vp[K_LIGHTING_CSM_CASCADES][16];
    float    uv_bounds[K_LIGHTING_CSM_CASCADES][4];
    float    splits[K_LIGHTING_CSM_CASCADES];
    float    bias[K_LIGHTING_CSM_CASCADES];
    uint32_t cascade_count;
    uint32_t quad_dim;
} LightingCsmPlan;

void lighting_csm_build_plan(const float sun_dir[3],
                             const LightingCameraParams *cam,
                             const float scene_center[3],
                             float scene_radius,
                             uint32_t atlas_dim,
                             LightingCsmPlan *out_plan);

[[nodiscard]] bool lighting_self_check(void);

// ----------------------------------------------------------------------------
// Vulkan 1.4 BDA GPU Lighting Runtime (SSILVB + HRC + CSM + Compute IBL + Tiled Lights)
// ----------------------------------------------------------------------------

[[nodiscard]] int lighting_init(VulkanContext *vk);
void lighting_shutdown(VulkanContext *vk);
void lighting_reset(void);
void lighting_invalidate_history(void);

void lighting_material_set(uint32_t slot, float emit_r, float emit_g, float emit_b, float glow);
void lighting_material_get_emissive(uint32_t slot, float out_emit[3]);
VkDeviceAddress lighting_env_bda(void);

void lighting_claim_frame(VkSemaphore acquire, uint64_t signal_point);
void lighting_begin_frame(uint32_t width, uint32_t height, const LightingCameraParams *cam);
void lighting_set_ground_plane(bool enabled, float z_height, const float base_albedo[3]);
void lighting_set_terrain_field(uint64_t terrain_dir_bda, float elev_base_m, float vertical_scale);
void lighting_set_scene_hiz(uint64_t scene_hiz_bda);
void lighting_set_scene_geom(uint64_t meshlets_bda,
                             uint64_t vertices_bda,
                             uint64_t triangles_bda,
                             uint64_t instances_bda,
                             uint32_t inst_count,
                             const float (*inst_bounds)[4]);
void lighting_submit_proxy(const LightingProxy *proxy);
void lighting_submit_light(const LightingLightGpu *light);
uint32_t lighting_active_light_count(void);
void lighting_set_has_lit_translucent(bool has_lit_blend);

// Live Physical Atmospheric Sky + IBL Sun Controls
void lighting_set_sun_angles(float elev_rad, float azim_rad);
void lighting_get_sun_angles(float *out_elev_rad, float *out_azim_rad);
void lighting_adjust_sun_angles(float d_elev_deg, float d_azim_deg);
void lighting_cycle_sky_preset(void);
void lighting_set_atmosphere_fog(float density, float height_falloff, float base_z,
                                 float sun_scatter, const float color_rgb[3], float max_opacity);

// Vulkan 1.4 4-Cascade Shadow Atlas + Octahedral IBL + BRDF LUT + GI + SSR + Raw Depth PCSS (Set 0, bindings 1..6)
[[nodiscard]] VkDescriptorSetLayout lighting_shadow_set_layout(void);
void lighting_bind_shadow(VkCommandBuffer cmd, VkPipelineBindPoint bind_point, VkPipelineLayout layout);
void lighting_shadow_get_descriptor(VkImageView *out_view, VkSampler *out_sampler, VkImageLayout *out_layout);
void lighting_shadow_get_raw_descriptor(VkImageView *out_view, VkSampler *out_sampler, VkImageLayout *out_layout);
void lighting_get_ibl_descriptors(VkImageView *out_env_view, VkSampler *out_env_sampler, VkImageLayout *out_env_layout,
                                  VkImageView *out_lut_view, VkSampler *out_lut_sampler, VkImageLayout *out_lut_layout);
void lighting_get_gi_descriptor(VkImageView *out_view, VkSampler *out_sampler, VkImageLayout *out_layout);
void lighting_get_ssr_descriptor(VkImageView *out_view, VkSampler *out_sampler, VkImageLayout *out_layout);
[[nodiscard]] bool lighting_prepare_csm_plan(float out_clip_vps[K_LIGHTING_CSM_CASCADES][16],
                                             float out_sun_dir[3],
                                             uint32_t *out_cascade_count);
[[nodiscard]] bool lighting_shadow_begin_atlas(VkCommandBuffer cmd, uint32_t *out_cascade_count);
bool lighting_shadow_bind_cascade(VkCommandBuffer cmd, uint32_t cascade_idx, float out_light_clip_vp[16]);
void lighting_shadow_end(VkCommandBuffer cmd);

struct RgGraph;
void lighting_prepare(struct RgGraph *g, uint32_t width, uint32_t height);
void lighting_capture_prev_hdr(struct RgGraph *g, uint32_t hdr_res, VkImageView hdr_view,
                               uint32_t width, uint32_t height, bool hdr_active);

bool lighting_toggle_gi(void);
void lighting_set_gi_enabled(bool enabled);
void lighting_get_stats(LightingBenchStats *out_stats);

LightingDebugView lighting_debug_view(void);
LightingDebugView lighting_cycle_debug_view(bool reset_to_lit);
const char       *lighting_debug_view_name(LightingDebugView view);

#endif /* ENGINE_LIGHTING_H */
