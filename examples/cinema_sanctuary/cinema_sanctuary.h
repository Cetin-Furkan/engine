#ifndef CINEMA_SANCTUARY_H
#define CINEMA_SANCTUARY_H

#include <stdbool.h>
#include <stdint.h>

// Shared ABI between C23 CPU and Slang 2026 GPU shaders for the
// Submerged Tiled Stairwell Sanctuary (Tier 3 Cinema Showcase).

typedef struct CinemaFrameUbo {
    alignas(16) float view_proj[16];     // Reverse-Z infinite/near-far projection * view
    float inv_view_proj[16]; // Inverse view_proj for world reconstruction
    float shadow_vp[16];     // Light-space shadow view-projection (Reverse-Z)
    float cam_pos_time[4];   // xyz = camera world pos, w = time_s
    float cam_fwd_near[4];   // xyz = camera forward, w = near_z
    float cam_right_far[4];  // xyz = camera right, w = far_z
    float cam_up_fov[4];     // xyz = camera up, w = tan(fov_y/2)
    float sun_dir_int[4];    // xyz = direction TOWARD overhead light, w = sun intensity
    float water_params[4];   // x = water_y (4.92), y = wave_amp, z = caustic_int, w = fog_density
    float dof_params[4];     // x = focus_dist, y = aperture_scale, z = max_coc_px, w = dof_enabled
    float post_params[4];    // x = exposure, y = bloom_strength, z = vol_strength, w = vignette
    uint32_t flags[4];       // [0] bit0=vol, bit1=dof, bit2=caustics, bit3=water, bit4=motes, bit5=grade
                             // [1] fb_w, [2] fb_h, [3] frame_idx
} CinemaFrameUbo;

static_assert(sizeof(CinemaFrameUbo) == 336u, "CinemaFrameUbo ABI must match Slang");

typedef struct ArchVertex {
    alignas(16) float pos_mat[4];  // xyz = world pos, w = material_id (0=wall_tile, 1=stair_concrete, 2=handrail_metal, 3=floor_moss, 4=ceiling_dark)
    float nrm_ao[4];   // xyz = normal, w = baked static vertex AO (0..1)
    float uv_misc[4];  // xy = world-scaled UV [m], z = wetness/grime seed, w = rim_boost
} ArchVertex;

static_assert(sizeof(ArchVertex) == 48u, "ArchVertex ABI");

typedef struct FloraVertex {
    alignas(16) float pos_flex[4]; // xyz = local mesh pos, w = sway flexibility (0 at root, 1 at tip)
    float nrm_part[4]; // xyz = local normal, w = part_id (0=stem/grass, 1=petal, 2=pollen_center, 3=calyx/leaf)
    float uv_ao[4];    // xy = local uv, z = local ambient occlusion, w = translucency weight
} FloraVertex;

static_assert(sizeof(FloraVertex) == 48u, "FloraVertex ABI");

typedef struct FloraInstance {
    alignas(16) float pos_scale[4]; // xyz = root world pos, w = uniform scale
    float rot_lean[4];  // x = yaw_rad, y = pitch_lean, z = height_stretch, w = phase_seed
    float petal_rgb[4]; // rgb = blossom linear color, w = species_id (0=grass, 1=marigold, 2=daisy, 3=cosmos_pink, 4=violet, 5=poppy, 6=umbel)
    float stem_misc[4]; // rgb = stem/foliage tint, w = base_ao
} FloraInstance;

static_assert(sizeof(FloraInstance) == 64u, "FloraInstance ABI");

typedef struct WaterVertex {
    alignas(16) float pos_uv[4];    // xy = xz world coords, zw = normalized uv [0..1]
} WaterVertex;

static_assert(sizeof(WaterVertex) == 16u, "WaterVertex ABI");

typedef struct MoteInstance {
    alignas(16) float base_rad[4];  // xyz = home world pos, w = particle radius [m]
    float drift_ph[4];  // xyz = drift amplitudes, w = phase
} MoteInstance;

static_assert(sizeof(MoteInstance) == 32u, "MoteInstance ABI");

typedef struct CinemaSettings {
    bool  volumetrics_on;
    bool  dof_on;
    bool  caustics_on;
    bool  water_on;
    bool  motes_on;
    bool  hiz_cull_on;    // Two-Phase Reverse-Z Hi-Z Occlusion Culling toggle ([O] key)
    bool  show_hud;
    bool  animate;
    float sun_yaw_offset;
    float focus_dist;
    float exposure;
    float body_height;    // Human stature [0.30 .. 2.00] m (default 1.80 m)
    float eye_height;     // Effective eye level above floor (~0.922 * body_height)
    float height_toast_s; // Transient on-screen height pill timer when HUD is hidden
} CinemaSettings;

#endif /* CINEMA_SANCTUARY_H */
