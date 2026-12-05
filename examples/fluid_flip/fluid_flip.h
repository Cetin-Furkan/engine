#ifndef FLUID_FLIP_H
#define FLUID_FLIP_H

#include <stdint.h>

// ============================================================================
// Engine v0.4.0 Standalone Showcase — 100% GPU 3D Position-Based Fluid (PBF)
// Uses Gold Functions (GoldPrefixSumGpu Wave16 3-pass scan, GoldOrbitCam,
// GoldUiContext, GoldFont) + Vulkan 1.4 BDA + Tiger Lake / Iris Xe tuning.
// ============================================================================

typedef enum FluidPreset : uint32_t {
    FLUID_PRESET_DAM_BREAK     = 0u,
    FLUID_PRESET_DOUBLE_SPLASH = 1u,
    FLUID_PRESET_WAVE_TANK     = 2u,
    FLUID_PRESET_SPHERE_PLUNGE = 3u,
    FLUID_PRESET_COUNT         = 4u,
} FluidPreset;

typedef enum FluidVisMode : uint32_t {
    FLUID_VIS_WATER    = 0u,
    FLUID_VIS_VELOCITY = 1u,
    FLUID_VIS_DENSITY  = 2u,
    FLUID_VIS_FOAM     = 3u,
    FLUID_VIS_COUNT    = 4u,
} FluidVisMode;

typedef struct PbfParticle {
    alignas(64) float pos_dens[4];  // xyz = world pos [m], w = rho / rho0
    float             pred_lam[4];  // xyz = predicted pos x*, w = lambda_i
    float             vel_foam[4];  // xyz = vel [m/s], w = foam [0..1]
    float             vort_misc[4]; // xyz = vorticity, w = id/seed
} PbfParticle;

static_assert(sizeof(PbfParticle) == 64u, "PbfParticle must be 64 bytes");

typedef struct PbfParams {
    float    tank_min_h[4];
    float    tank_max_dt[4];
    float    sph_k[4];
    float    scorr_k[4];
    float    wave_piston[4];
    float    obstacle[4];
    float    obstacle_vel[4];
    uint32_t grid_dim_n[4];
} PbfParams;

static_assert(sizeof(PbfParams) == 128u, "PbfParams must be 128 bytes");

typedef struct PbfComputePush {
    uint64_t params_bda;
    uint64_t particles_bda;
    uint64_t sorted_bda;
    uint64_t cell_counts_bda;
    uint64_t cell_offsets_bda;
    uint64_t cell_cursors_bda;
    uint64_t particle_cells_bda;
    uint32_t count;
    uint32_t total_cells;
} PbfComputePush;

static_assert(sizeof(PbfComputePush) == 64u, "PbfComputePush must be 64 bytes");

static inline const char *fluid_preset_name(FluidPreset p) {
    switch (p) {
    case FLUID_PRESET_DAM_BREAK:     return "Dam Break Collapse";
    case FLUID_PRESET_DOUBLE_SPLASH: return "Double Crown Collision";
    case FLUID_PRESET_WAVE_TANK:     return "Harmonic Wave Tank";
    case FLUID_PRESET_SPHERE_PLUNGE: return "Sphere Plunge Splash";
    default:                         return "Dam Break Collapse";
    }
}

static inline const char *fluid_vis_name(FluidVisMode m) {
    switch (m) {
    case FLUID_VIS_WATER:    return "Physical Ocean Water";
    case FLUID_VIS_VELOCITY: return "Velocity Heatmap";
    case FLUID_VIS_DENSITY:  return "Incompressibility Ratio";
    case FLUID_VIS_FOAM:     return "Vorticity & Foam";
    default:                 return "Physical Ocean Water";
    }
}

#endif /* FLUID_FLIP_H */
