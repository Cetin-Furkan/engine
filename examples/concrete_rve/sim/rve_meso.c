#include "sim/rve_meso.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static constexpr float k_pi = 3.14159265358979323846f;

// ============================================================================
// Deterministic PRNG & Vector / Quaternion Helpers
// ============================================================================

static inline uint32_t pcg_hash_u(uint32_t v) {
    uint32_t state = v * 747796405u + 2891336453u;
    uint32_t word  = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

static inline uint32_t pcg_next_u(uint32_t *s) {
    *s = (*s) * 747796405u + 2891336453u;
    uint32_t w = ((*s >> ((*s >> 28u) + 4u)) ^ *s) * 277803737u;
    return (w >> 22u) ^ w;
}

static inline float rand01_f(uint32_t *s) {
    return (float)(pcg_next_u(s) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static inline float rand_range_f(uint32_t *s, float lo, float hi) {
    return lo + (hi - lo) * rand01_f(s);
}

static inline float clamp_f(float x, float lo, float hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

static inline void v3_norm(float v[3]) {
    float l = sqrtf(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
    if (l > 1.0e-7f) {
        v[0] /= l; v[1] /= l; v[2] /= l;
    } else {
        v[0] = 0.0f; v[1] = 1.0f; v[2] = 0.0f;
    }
}

static inline void v3_cross(const float a[3], const float b[3], float out[3]) {
    out[0] = a[1]*b[2] - a[2]*b[1];
    out[1] = a[2]*b[0] - a[0]*b[2];
    out[2] = a[0]*b[1] - a[1]*b[0];
}

static inline float v3_dot(const float a[3], const float b[3]) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

static void quat_rot_cpu(const float q[4], const float v[3], float out[3]) {
    float t[3];
    v3_cross(q, v, t);
    t[0] *= 2.0f; t[1] *= 2.0f; t[2] *= 2.0f;
    float c[3];
    v3_cross(q, t, c);
    out[0] = v[0] + q[3] * t[0] + c[0];
    out[1] = v[1] + q[3] * t[1] + c[1];
    out[2] = v[2] + q[3] * t[2] + c[2];
}

static void quat_inv_rot_cpu(const float q[4], const float v[3], float out[3]) {
    float qc[4] = { -q[0], -q[1], -q[2], q[3] };
    quat_rot_cpu(qc, v, out);
}

static void rand_unit_quat_cpu(uint32_t *s, float q[4]) {
    float u1 = rand01_f(s);
    float u2 = rand01_f(s) * (2.0f * k_pi);
    float u3 = rand01_f(s) * (2.0f * k_pi);
    float s1 = sqrtf(fmaxf(1.0f - u1, 0.0f));
    float s2 = sqrtf(fmaxf(u1, 0.0f));
    q[0] = s1 * sinf(u2);
    q[1] = s1 * cosf(u2);
    q[2] = s2 * sinf(u3);
    q[3] = s2 * cosf(u3);
    float l = sqrtf(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
    if (l > 1.0e-6f) {
        q[0] /= l; q[1] /= l; q[2] /= l; q[3] /= l;
    } else {
        q[0] = 0.0f; q[1] = 0.0f; q[2] = 0.0f; q[3] = 1.0f;
    }
}

// ============================================================================
// Public Contract Helpers (rve_spec.h)
// ============================================================================

void rve_fill_binder_params(RveBinderStrength strength, RveBinderParams *out) {
    if (out == nullptr) return;
    float E_gpa = 18.0f, nu = 0.24f, rho = 2050.0f;
    float sy0 = 0.00038f, mu = 0.24f, hard = 0.18f, Gf = 32.0f, beta = 0.025f;
    if (strength == RVE_BINDER_WEAK) {
        E_gpa = 10.0f; nu = 0.26f; rho = 1950.0f;
        sy0 = 0.00022f; mu = 0.18f; hard = 0.14f; Gf = 16.0f; beta = 0.030f;
    } else if (strength == RVE_BINDER_POWERFUL) {
        E_gpa = 34.0f; nu = 0.21f; rho = 2220.0f;
        sy0 = 0.00075f; mu = 0.32f; hard = 0.26f; Gf = 72.0f; beta = 0.020f;
    } else if (strength == RVE_BINDER_CUSTOM) {
        if (out->bulk_K > 1.0e6f && out->shear_G > 1.0e6f) {
            return; // Keep caller custom fields
        }
    }
    const float E = E_gpa * 1.0e9f;
    out->bulk_K       = E / (3.0f * (1.0f - 2.0f * nu));
    out->shear_G      = E / (2.0f * (1.0f + nu));
    out->density      = rho;
    out->yield_shear  = sy0;
    out->dp_friction  = mu;
    out->hardening    = hard;
    out->fracture_Gf  = Gf;
    out->damping_beta = beta;
}

float rve_adhesion_preset_value(RveAdhesionPreset preset) {
    switch (preset) {
        case RVE_ADHESION_WEAK:   return 0.25f;
        case RVE_ADHESION_STRONG: return 0.95f;
        default:                  return 0.60f;
    }
}

void rve_fill_adhesion_params(float adhesion_sand, float adhesion_stone,
                              const RveBinderParams *binder, RveAdhesionParams *out) {
    if (out == nullptr) return;
    float a_s = isfinite(adhesion_sand)  ? clamp_f(adhesion_sand,  0.05f, 1.00f) : 0.60f;
    float a_g = isfinite(adhesion_stone) ? clamp_f(adhesion_stone, 0.05f, 1.00f) : 0.60f;
    float E_c = (binder != nullptr && isfinite(binder->bulk_K) && isfinite(binder->shear_G) && binder->bulk_K > 1.0e6f)
              ? (9.0f * binder->bulk_K * binder->shear_G) / (3.0f * binder->bulk_K + binder->shear_G)
              : 18.0e9f;
    out->adhesion_sand       = a_s;
    out->adhesion_stone      = a_g;
    out->k_scale_sand        = 0.55f + 0.50f * a_s;
    out->k_scale_stone       = 0.55f + 0.50f * a_g;
    out->friction_post_sand  = 0.60f + 0.40f * a_s;
    out->friction_post_stone = 0.60f + 0.40f * a_g;
    out->tensile_cap_pa      = 2.8e6f * sqrtf(fmaxf(E_c / 18.0e9f, 0.25f));
    out->pad0                = 0.0f;
}

float rve_cfl_dt(const RveBinderParams *binder, float spacing_m) {
    float max_cp = 4500.0f;
    if (binder != nullptr && binder->density > 100.0f) {
        float M = binder->bulk_K + (4.0f / 3.0f) * binder->shear_G;
        float cp = sqrtf(fmaxf(M / binder->density, 1.0e5f));
        if (cp > max_cp) max_cp = cp;
    }
    float dt = 0.14f * (spacing_m / max_cp);
    return clamp_f(dt, 0.04e-6f, 0.14e-6f);
}

void rve_default_spec(RveBinderStrength strength, RveAdhesionPreset adh_sand,
                      RveAdhesionPreset adh_stone, RveLoadMode load, RveSpec *out) {
    if (out == nullptr) return;
    memset(out, 0, sizeof(*out));
    out->box.seed                 = 0x52564501u;
    out->box.box_size_m           = 0.036f;
    out->box.grid_n               = RVE_DEFAULT_GRID_N;
    out->box.sand_count           = RVE_DEFAULT_SAND_CNT;
    out->box.stone_count          = RVE_DEFAULT_STONE_CNT;
    out->box.binder_strength      = strength;
    out->box.adhesion_sand_preset = adh_sand;
    out->box.adhesion_stone_preset= adh_stone;
    out->box.stone_arch_id        = 0u;
    out->box.sand_arch_base       = 0u;

    rve_fill_binder_params(strength, &out->box.binder);
    rve_fill_adhesion_params(rve_adhesion_preset_value(adh_sand),
                             rve_adhesion_preset_value(adh_stone),
                             &out->box.binder, &out->box.adhesion);

    out->load_mode              = load;
    out->confining_pressure_pa  = (load == RVE_LOAD_TRIAXIAL) ? 10.0e6f
                                : (load == RVE_LOAD_DIRECT_SHEAR ? 8.0e6f : 0.0f);
    out->target_axial_stress_pa = (load == RVE_LOAD_HYDROSTATIC) ? 15.0e6f : 25.0e6f;
    out->target_strain          = 0.0045f;
    out->strain_rate_s          = 120.0f;
    out->platen_friction_mu     = 0.35f;
    out->dt_s                   = rve_cfl_dt(&out->box.binder, out->box.box_size_m / (float)out->box.grid_n);
    out->total_steps            = 300u;
    out->export_stride          = 10u;
}

void rve_default_grid(uint32_t nx, uint32_t ny, uint32_t nz, const RveSpec *base,
                      uint32_t heterogeneous, RveGridConfig *out) {
    if (out == nullptr) return;
    memset(out, 0, sizeof(*out));
    out->nx                   = (nx >= 1u && nx <= 3u) ? nx : 1u;
    out->ny                   = (ny >= 1u && ny <= 3u) ? ny : 1u;
    out->nz                   = (nz >= 1u && nz <= 3u) ? nz : 1u;
    out->master_seed          = 0x4D315256u;
    out->interface_seam_scale = 1.0f;
    out->heterogeneous_boxes  = heterogeneous;
    if (base != nullptr) {
        out->base_spec = *base;
    } else {
        rve_default_spec(RVE_BINDER_STANDARD, RVE_ADHESION_STANDARD, RVE_ADHESION_STANDARD,
                         RVE_LOAD_UNIAXIAL_COMP, &out->base_spec);
    }
}

const char *rve_binder_strength_name(RveBinderStrength strength) {
    switch (strength) {
        case RVE_BINDER_WEAK:     return "Weak (10 GPa, Gf=16)";
        case RVE_BINDER_POWERFUL: return "Powerful (34 GPa, Gf=72)";
        case RVE_BINDER_CUSTOM:   return "Custom";
        default:                  return "Standard (18 GPa, Gf=32)";
    }
}

const char *rve_adhesion_preset_name(RveAdhesionPreset preset) {
    switch (preset) {
        case RVE_ADHESION_WEAK:   return "Weak (0.25)";
        case RVE_ADHESION_STRONG: return "Strong (0.95)";
        default:                  return "Standard (0.60)";
    }
}

const char *rve_load_mode_name(RveLoadMode mode) {
    switch (mode) {
        case RVE_LOAD_TRIAXIAL:     return "Triaxial Compression";
        case RVE_LOAD_DIRECT_SHEAR: return "Direct Shear";
        case RVE_LOAD_HYDROSTATIC:  return "Hydrostatic Compression";
        default:                    return "Uniaxial Compression";
    }
}

// ============================================================================
// 10 Real Coarse + 10 Real Sand Geological Archetypes (standalone copy)
// ============================================================================

static RveGranShapeSpecGpu make_archetype_spec(uint32_t arch_id, uint32_t seed) {
    static const RveGranShapeSpecGpu k_coarse[RVE_ARCH_COARSE_COUNT] = {
        { .seed = 0x13579BDFu, .arch_id = 0u, .is_sand = 0u, .plane_count = 16u, .scoop_count = 2u,
          .vert_count = RVE_COARSE_TRIS * 3u, .density = 2850.0f, .friction_mu = 0.65f,
          .zingg_scale = { 1.00f, 0.88f, 0.82f, 0.16f }, .shape_params = { 165.0f, 0.14f, 0.018f, 0.94f },
          .color_a = { 0.075f, 0.084f, 0.102f, 0.70f }, .color_b = { 0.165f, 0.178f, 0.205f, 0.72f },
          .extra = { 0.000f, 0.000f, 0.06f, 0.95f } },
        { .seed = 0x2468ACE1u, .arch_id = 1u, .is_sand = 0u, .plane_count = 14u, .scoop_count = 3u,
          .vert_count = RVE_COARSE_TRIS * 3u, .density = 2660.0f, .friction_mu = 0.64f,
          .zingg_scale = { 1.00f, 0.80f, 0.72f, 0.18f }, .shape_params = { 115.0f, 0.18f, 0.032f, 0.90f },
          .color_a = { 0.380f, 0.310f, 0.275f, 0.62f }, .color_b = { 0.580f, 0.560f, 0.535f, 0.50f },
          .extra = { 0.000f, 0.000f, 0.10f, 0.80f } },
        { .seed = 0x369CF258u, .arch_id = 2u, .is_sand = 0u, .plane_count = 12u, .scoop_count = 2u,
          .vert_count = RVE_COARSE_TRIS * 3u, .density = 2580.0f, .friction_mu = 0.62f,
          .zingg_scale = { 1.00f, 0.66f, 0.82f, 0.16f }, .shape_params = { 72.0f, 0.13f, 0.022f, 0.88f },
          .color_a = { 0.440f, 0.415f, 0.365f, 0.76f }, .color_b = { 0.310f, 0.295f, 0.260f, 0.25f },
          .extra = { 0.016f, 0.000f, 0.05f, 0.75f } },
        { .seed = 0x48C1059Au, .arch_id = 3u, .is_sand = 0u, .plane_count = 15u, .scoop_count = 2u,
          .vert_count = RVE_COARSE_TRIS * 3u, .density = 2720.0f, .friction_mu = 0.58f,
          .zingg_scale = { 1.00f, 0.31f, 0.84f, 0.14f }, .shape_params = { 130.0f, 0.12f, 0.024f, 0.92f },
          .color_a = { 0.115f, 0.138f, 0.172f, 0.52f }, .color_b = { 0.245f, 0.275f, 0.312f, 0.40f },
          .extra = { 0.036f, 0.000f, 0.14f, 0.88f } },
        { .seed = 0x5AE217BCu, .arch_id = 4u, .is_sand = 0u, .plane_count = 13u, .scoop_count = 2u,
          .vert_count = RVE_COARSE_TRIS * 3u, .density = 2900.0f, .friction_mu = 0.66f,
          .zingg_scale = { 1.38f, 0.48f, 0.44f, 0.16f }, .shape_params = { 150.0f, 0.14f, 0.020f, 0.93f },
          .color_a = { 0.112f, 0.126f, 0.110f, 0.66f }, .color_b = { 0.215f, 0.228f, 0.205f, 0.65f },
          .extra = { 0.000f, 0.000f, 0.22f, 0.95f } },
        { .seed = 0x6C0329DEu, .arch_id = 5u, .is_sand = 0u, .plane_count = 14u, .scoop_count = 2u,
          .vert_count = RVE_COARSE_TRIS * 3u, .density = 2650.0f, .friction_mu = 0.64f,
          .zingg_scale = { 1.24f, 0.29f, 0.62f, 0.18f }, .shape_params = { 185.0f, 0.14f, 0.014f, 0.95f },
          .color_a = { 0.460f, 0.480f, 0.505f, 0.42f }, .color_b = { 0.650f, 0.645f, 0.630f, 0.35f },
          .extra = { 0.000f, 0.000f, 0.54f, 0.96f } },
        { .seed = 0x7E243BF0u, .arch_id = 6u, .is_sand = 0u, .plane_count = 12u, .scoop_count = 6u,
          .vert_count = RVE_COARSE_TRIS * 3u, .density = 2620.0f, .friction_mu = 0.52f,
          .zingg_scale = { 1.04f, 0.72f, 0.76f, 0.20f }, .shape_params = { 140.0f, 0.28f, 0.010f, 0.92f },
          .color_a = { 0.068f, 0.074f, 0.084f, 0.26f }, .color_b = { 0.540f, 0.500f, 0.435f, 0.12f },
          .extra = { 0.000f, 0.000f, 0.12f, 0.70f } },
        { .seed = 0x8F454E12u, .arch_id = 7u, .is_sand = 0u, .plane_count = 16u, .scoop_count = 0u,
          .vert_count = RVE_COARSE_TRIS * 3u, .density = 2640.0f, .friction_mu = 0.36f,
          .zingg_scale = { 1.12f, 0.52f, 0.78f, 0.22f }, .shape_params = { 7.5f, 0.00f, 0.020f, 0.45f },
          .color_a = { 0.360f, 0.290f, 0.215f, 0.44f }, .color_b = { 0.195f, 0.190f, 0.185f, 0.22f },
          .extra = { 0.000f, 0.000f, 0.08f, 0.05f } },
        { .seed = 0x91665F34u, .arch_id = 8u, .is_sand = 0u, .plane_count = 15u, .scoop_count = 2u,
          .vert_count = RVE_COARSE_TRIS * 3u, .density = 2650.0f, .friction_mu = 0.48f,
          .zingg_scale = { 1.06f, 0.68f, 0.84f, 0.18f }, .shape_params = { 18.0f, 0.10f, 0.022f, 0.68f },
          .color_a = { 0.265f, 0.258f, 0.248f, 0.64f }, .color_b = { 0.400f, 0.365f, 0.315f, 0.28f },
          .extra = { 0.000f, 0.000f, 0.10f, 0.28f } },
        { .seed = 0xA3876156u, .arch_id = 9u, .is_sand = 0u, .plane_count = 18u, .scoop_count = 4u,
          .vert_count = RVE_COARSE_TRIS * 3u, .density = 1850.0f, .friction_mu = 0.68f,
          .zingg_scale = { 1.04f, 0.78f, 0.82f, 0.12f }, .shape_params = { 62.0f, 0.22f, 0.044f, 0.86f },
          .color_a = { 0.185f, 0.088f, 0.068f, 0.88f }, .color_b = { 0.082f, 0.068f, 0.072f, 0.10f },
          .extra = { 0.000f, 0.155f, 0.12f, 0.35f } },
    };
    static const RveGranShapeSpecGpu k_sand[RVE_ARCH_SAND_COUNT] = {
        { .seed = 0x114477AAu, .arch_id = 10u, .is_sand = 1u, .plane_count = 11u, .scoop_count = 2u,
          .vert_count = RVE_SAND_TRIS * 3u, .density = 2650.0f, .friction_mu = 0.64f,
          .zingg_scale = { 1.00f, 0.84f, 0.78f, 0.16f }, .shape_params = { 175.0f, 0.14f, 0.010f, 0.94f },
          .color_a = { 0.680f, 0.600f, 0.450f, 0.38f }, .color_b = { 0.780f, 0.720f, 0.580f, 0.35f },
          .extra = { 0.000f, 0.000f, 0.10f, 0.90f } },
        { .seed = 0x225588BBu, .arch_id = 11u, .is_sand = 1u, .plane_count = 10u, .scoop_count = 1u,
          .vert_count = RVE_SAND_TRIS * 3u, .density = 2680.0f, .friction_mu = 0.60f,
          .zingg_scale = { 1.00f, 0.76f, 0.84f, 0.15f }, .shape_params = { 90.0f, 0.10f, 0.014f, 0.90f },
          .color_a = { 0.620f, 0.590f, 0.510f, 0.68f }, .color_b = { 0.720f, 0.690f, 0.610f, 0.55f },
          .extra = { 0.000f, 0.000f, 0.06f, 0.72f } },
        { .seed = 0x336699CCu, .arch_id = 12u, .is_sand = 1u, .plane_count = 14u, .scoop_count = 2u,
          .vert_count = RVE_SAND_TRIS * 3u, .density = 2640.0f, .friction_mu = 0.56f,
          .zingg_scale = { 1.04f, 0.76f, 0.82f, 0.16f }, .shape_params = { 42.0f, 0.12f, 0.018f, 0.84f },
          .color_a = { 0.660f, 0.510f, 0.330f, 0.56f }, .color_b = { 0.760f, 0.610f, 0.420f, 0.48f },
          .extra = { 0.000f, 0.000f, 0.12f, 0.55f } },
        { .seed = 0x4477AADDu, .arch_id = 13u, .is_sand = 1u, .plane_count = 14u, .scoop_count = 1u,
          .vert_count = RVE_SAND_TRIS * 3u, .density = 2650.0f, .friction_mu = 0.45f,
          .zingg_scale = { 1.08f, 0.72f, 0.86f, 0.18f }, .shape_params = { 16.0f, 0.07f, 0.015f, 0.66f },
          .color_a = { 0.600f, 0.500f, 0.380f, 0.46f }, .color_b = { 0.690f, 0.590f, 0.460f, 0.42f },
          .extra = { 0.000f, 0.000f, 0.08f, 0.25f } },
        { .seed = 0x5588BBEEu, .arch_id = 14u, .is_sand = 1u, .plane_count = 12u, .scoop_count = 0u,
          .vert_count = RVE_SAND_TRIS * 3u, .density = 2650.0f, .friction_mu = 0.35f,
          .zingg_scale = { 1.16f, 0.64f, 0.80f, 0.20f }, .shape_params = { 6.5f, 0.00f, 0.012f, 0.40f },
          .color_a = { 0.740f, 0.510f, 0.260f, 0.64f }, .color_b = { 0.820f, 0.600f, 0.340f, 0.58f },
          .extra = { 0.000f, 0.000f, 0.10f, 0.05f } },
        { .seed = 0x6699CCFFu, .arch_id = 15u, .is_sand = 1u, .plane_count = 9u, .scoop_count = 0u,
          .vert_count = RVE_SAND_TRIS * 3u, .density = 2820.0f, .friction_mu = 0.50f,
          .zingg_scale = { 1.06f, 0.18f, 0.92f, 0.12f }, .shape_params = { 165.0f, 0.00f, 0.006f, 0.94f },
          .color_a = { 0.660f, 0.630f, 0.540f, 0.22f }, .color_b = { 0.800f, 0.770f, 0.680f, 0.20f },
          .extra = { 0.000f, 0.000f, 0.06f, 0.85f } },
        { .seed = 0x77AADD11u, .arch_id = 16u, .is_sand = 1u, .plane_count = 10u, .scoop_count = 1u,
          .vert_count = RVE_SAND_TRIS * 3u, .density = 2560.0f, .friction_mu = 0.60f,
          .zingg_scale = { 1.56f, 0.44f, 0.40f, 0.15f }, .shape_params = { 155.0f, 0.09f, 0.010f, 0.93f },
          .color_a = { 0.700f, 0.490f, 0.400f, 0.44f }, .color_b = { 0.800f, 0.600f, 0.510f, 0.40f },
          .extra = { 0.000f, 0.000f, 0.14f, 0.88f } },
        { .seed = 0x88BBEE22u, .arch_id = 17u, .is_sand = 1u, .plane_count = 10u, .scoop_count = 0u,
          .vert_count = RVE_SAND_TRIS * 3u, .density = 2710.0f, .friction_mu = 0.56f,
          .zingg_scale = { 1.12f, 0.20f, 0.86f, 0.14f }, .shape_params = { 110.0f, 0.00f, 0.008f, 0.86f },
          .color_a = { 0.760f, 0.710f, 0.620f, 0.48f }, .color_b = { 0.860f, 0.820f, 0.740f, 0.42f },
          .extra = { 0.440f, 0.000f, 0.08f, 0.50f } },
        { .seed = 0x99CCFF33u, .arch_id = 18u, .is_sand = 1u, .plane_count = 14u, .scoop_count = 3u,
          .vert_count = RVE_SAND_TRIS * 3u, .density = 2880.0f, .friction_mu = 0.65f,
          .zingg_scale = { 1.04f, 0.78f, 0.82f, 0.14f }, .shape_params = { 75.0f, 0.16f, 0.026f, 0.88f },
          .color_a = { 0.150f, 0.158f, 0.168f, 0.78f }, .color_b = { 0.240f, 0.248f, 0.258f, 0.70f },
          .extra = { 0.000f, 0.125f, 0.12f, 0.55f } },
        { .seed = 0xAADD1144u, .arch_id = 19u, .is_sand = 1u, .plane_count = 10u, .scoop_count = 1u,
          .vert_count = RVE_SAND_TRIS * 3u, .density = 2650.0f, .friction_mu = 0.66f,
          .zingg_scale = { 1.48f, 0.30f, 0.58f, 0.15f }, .shape_params = { 180.0f, 0.10f, 0.008f, 0.95f },
          .color_a = { 0.720f, 0.700f, 0.660f, 0.34f }, .color_b = { 0.840f, 0.820f, 0.780f, 0.30f },
          .extra = { 0.000f, 0.000f, 0.72f, 0.95f } },
    };
    RveGranShapeSpecGpu s = (arch_id < 10u) ? k_coarse[arch_id] : k_sand[(arch_id - 10u) % 10u];
    s.seed ^= seed;
    return s;
}

// ============================================================================
// CPU Polyhedral Surface / SDF / Seed Synthesis (Exact Mirror of Slang)
// ============================================================================

static void hull_dir_26_cpu(uint32_t k, float out[3]) {
    static const float k_dirs[26][3] = {
        { 1, 0, 0}, {-1, 0, 0}, { 0, 1, 0}, { 0,-1, 0}, { 0, 0, 1}, { 0, 0,-1},
        { 1, 1, 0}, { 1,-1, 0}, {-1, 1, 0}, {-1,-1, 0},
        { 1, 0, 1}, { 1, 0,-1}, {-1, 0, 1}, {-1, 0,-1},
        { 0, 1, 1}, { 0, 1,-1}, { 0,-1, 1}, { 0,-1,-1},
        { 1, 1, 1}, { 1, 1,-1}, { 1,-1, 1}, { 1,-1,-1},
        {-1, 1, 1}, {-1, 1,-1}, {-1,-1, 1}, {-1,-1,-1},
    };
    out[0] = k_dirs[k][0];
    out[1] = k_dirs[k][1];
    out[2] = k_dirs[k][2];
    v3_norm(out);
}

static float smoothstep_f(float e0, float e1, float x) {
    float t = clamp_f((x - e0) / fmaxf(e1 - e0, 1.0e-6f), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

static float eval_poly_radius_cpu(const RveGranShapeSpecGpu *sp, const RveGranRecipeGpu *rc,
                                  const float u[3]) {
    uint32_t pcnt = (sp->plane_count < RVE_MAX_PLANES) ? sp->plane_count : RVE_MAX_PLANES;
    float beta = fmaxf(sp->shape_params[0], 4.0f);

    float q_max1 = 0.25f;
    for (uint32_t k = 0u; k < pcnt; ++k) {
        const float *pl = rc->planes[k];
        float q = fmaxf(v3_dot(u, pl), 0.0f) / fmaxf(pl[3], 0.15f);
        if (q > q_max1) q_max1 = q;
    }

    float lse_sum = 0.0f;
    for (uint32_t k = 0u; k < pcnt; ++k) {
        const float *pl = rc->planes[k];
        float q = fmaxf(v3_dot(u, pl), 0.0f) / fmaxf(pl[3], 0.15f);
        float ex = beta * (q - q_max1);
        if (ex > -24.0f) {
            lse_sum += expf(ex);
        }
    }
    float inv_r = q_max1 + logf(fmaxf(lse_sum, 1.0f)) / beta;
    float r = 1.0f / fmaxf(inv_r, 0.25f);

    uint32_t scnt = (sp->scoop_count < RVE_MAX_SCOOPS) ? sp->scoop_count : RVE_MAX_SCOOPS;
    float scoop_depth = sp->shape_params[1];
    float seed_f = (float)(sp->seed & 255u) * 0.37f;
    if (scnt > 0u && scoop_depth > 0.001f) {
        float r_poly = r;
        for (uint32_t m = 0u; m < scnt; ++m) {
            const float *sc = rc->scoops[m];
            float dx = u[0] - sc[0], dy = u[1] - sc[1], dz = u[2] - sc[2];
            float chord = sqrtf(dx*dx + dy*dy + dz*dz);
            float mf = (float)m * 2.17f + seed_f;
            float warp = 0.13f * sinf(u[0] * 7.3f + mf) * cosf(u[1] * 6.7f - mf);
            float ww = sc[3] * (1.0f + warp);
            if (chord < ww) {
                float t = 1.0f - (chord / fmaxf(ww, 0.08f));
                float prof = t * t * (3.0f - 2.0f * t);
                r -= r_poly * scoop_depth * prof;
            }
        }
    }

    float micro = sp->shape_params[2];
    if (micro > 0.001f) {
        float m_w = sinf(u[0]*11.3f + seed_f) * cosf(u[1]*10.7f - seed_f) * sinf(u[2]*12.1f + seed_f*0.5f);
        r += micro * m_w;
    }
    if (sp->extra[1] > 0.001f) {
        float v1 = sinf(u[0]*19.0f + seed_f) * sinf(u[1]*21.0f - seed_f) * sinf(u[2]*17.0f + seed_f);
        float pit = smoothstep_f(0.35f, 0.92f, v1);
        r -= sp->extra[1] * pit;
    }
    return fmaxf(r, 0.18f);
}

static void eval_gran_surface_raw_cpu(const RveGranShapeSpecGpu *sp, const RveGranRecipeGpu *rc,
                                      const float u[3], float out_pos_raw[3]) {
    float r = eval_poly_radius_cpu(sp, rc, u);
    float p[3] = { u[0]*r, u[1]*r, u[2]*r };

    float wedge = sp->extra[2];
    if (fabsf(wedge) > 0.001f) {
        float along = v3_dot(u, rc->taper_axis);
        float tfac = clamp_f(1.0f + wedge * along, 0.20f, 1.48f);
        p[1] *= tfac;
        p[2] *= (1.0f + (tfac - 1.0f) * 0.45f);
    }

    p[0] *= sp->zingg_scale[0];
    p[1] *= sp->zingg_scale[1];
    p[2] *= sp->zingg_scale[2];

    if (sp->arch_id == 17u && fabsf(sp->extra[0]) > 0.001f) {
        float r2 = p[0]*p[0] + 0.52f*p[2]*p[2];
        p[1] += sp->extra[0] * (r2 - 0.28f);
    } else if (sp->extra[0] > 0.001f) {
        float side = clamp_f(1.15f - fabsf(u[1]) * 1.15f, 0.0f, 1.0f);
        float d = sp->extra[0] * sinf(p[1]*32.0f + (float)(sp->seed & 63u)) * side;
        p[0] += u[0] * d;
        p[1] += u[1] * d;
        p[2] += u[2] * d;
    }

    out_pos_raw[0] = p[0];
    out_pos_raw[1] = p[1];
    out_pos_raw[2] = p[2];
}

void rve_cpu_synth_grain_seed(const RveGranShapeSpecGpu *sp, uint32_t grain_idx,
                              RveGranRecipeGpu *out_rc, RveGranHullGpu *out_hl) {
    memset(out_rc, 0, sizeof(*out_rc));
    memset(out_hl, 0, sizeof(*out_hl));

    uint32_t rng = pcg_hash_u(sp->seed ^ (grain_idx * 0x9E3779B9u + 0x517CC1B7u));
    uint32_t arch = sp->arch_id;

    float ta = rand_range_f(&rng, -0.35f, 0.35f);
    float tax[3] = { cosf(ta), 0.08f * rand_range_f(&rng, -1.0f, 1.0f), sinf(ta) };
    v3_norm(tax);
    out_rc->taper_axis[0] = tax[0];
    out_rc->taper_axis[1] = tax[1];
    out_rc->taper_axis[2] = tax[2];
    out_rc->taper_axis[3] = sp->extra[2];

    uint32_t pcnt = sp->plane_count;
    if (pcnt < 8u) pcnt = 8u;
    if (pcnt > RVE_MAX_PLANES) pcnt = RVE_MAX_PLANES;

    for (uint32_t k = 0u; k < pcnt; ++k) {
        float n[3] = { 0.0f, 1.0f, 0.0f };
        float d = 0.85f;
        if (arch == 2u && k < 6u) {
            static const float k_box[6][3] = {
                {1,0,0}, {-1,0,0}, {0,1,0}, {0,-1,0}, {0,0,1}, {0,0,-1}
            };
            n[0] = k_box[k][0] + rand_range_f(&rng, -0.20f, 0.20f);
            n[1] = k_box[k][1] + rand_range_f(&rng, -0.15f, 0.15f);
            n[2] = k_box[k][2] + rand_range_f(&rng, -0.20f, 0.20f);
            v3_norm(n);
            d = rand_range_f(&rng, 0.72f, 0.94f);
        } else if (arch == 11u && k < 6u) {
            static const float k_rh[6][3] = {
                { 0.96f, 0.22f, 0.16f}, {-0.96f,-0.22f,-0.16f},
                {-0.18f, 0.97f, 0.15f}, { 0.18f,-0.97f,-0.15f},
                { 0.14f,-0.20f, 0.97f}, {-0.14f, 0.20f,-0.97f}
            };
            n[0] = k_rh[k][0] + rand_range_f(&rng, -0.14f, 0.14f);
            n[1] = k_rh[k][1] + rand_range_f(&rng, -0.14f, 0.14f);
            n[2] = k_rh[k][2] + rand_range_f(&rng, -0.14f, 0.14f);
            v3_norm(n);
            d = rand_range_f(&rng, 0.72f, 0.94f);
        } else if ((arch == 3u || arch == 15u || arch == 17u) && k < 2u) {
            float sgn = (k == 0u) ? 1.0f : -1.0f;
            n[0] = rand_range_f(&rng, -0.06f, 0.06f);
            n[1] = sgn;
            n[2] = rand_range_f(&rng, -0.06f, 0.06f);
            v3_norm(n);
            d = rand_range_f(&rng, 0.74f, 0.84f);
        } else if (arch == 3u || arch == 15u || arch == 17u) {
            float denom = (pcnt > 2u) ? (float)(pcnt - 2u) : 1.0f;
            float ang = ((float)(k - 2u) / denom) * (2.0f * k_pi) + rand_range_f(&rng, -0.25f, 0.25f);
            float tilt = rand_range_f(&rng, -0.32f, 0.32f);
            n[0] = cosf(ang); n[1] = tilt; n[2] = sinf(ang);
            v3_norm(n);
            d = rand_range_f(&rng, 0.68f, 1.02f);
        } else if ((arch == 4u || arch == 19u) && k < 6u) {
            float ang = ((float)k / 6.0f) * (2.0f * k_pi) + rand_range_f(&rng, -0.30f, 0.30f);
            n[0] = rand_range_f(&rng, -0.18f, 0.18f); n[1] = cosf(ang); n[2] = sinf(ang);
            v3_norm(n);
            d = rand_range_f(&rng, 0.70f, 0.96f);
        } else if (arch == 16u && k < 4u) {
            static const float k_lt[4][3] = {
                {0, 1, 0.04f}, {0,-1,-0.04f}, {0, 0.04f, 1}, {0,-0.04f,-1}
            };
            n[0] = k_lt[k][0] + rand_range_f(&rng, -0.08f, 0.08f);
            n[1] = k_lt[k][1] + rand_range_f(&rng, -0.10f, 0.10f);
            n[2] = k_lt[k][2] + rand_range_f(&rng, -0.10f, 0.10f);
            v3_norm(n);
            d = rand_range_f(&rng, 0.74f, 0.94f);
        } else if (arch == 4u || arch == 16u || arch == 19u) {
            float sgn = ((k & 1u) == 0u) ? 1.0f : -1.0f;
            n[0] = sgn * rand_range_f(&rng, 0.74f, 1.0f);
            n[1] = rand_range_f(&rng, -0.55f, 0.55f);
            n[2] = rand_range_f(&rng, -0.55f, 0.55f);
            v3_norm(n);
            d = rand_range_f(&rng, 0.72f, 0.98f);
        } else if (arch == 5u && k < 4u) {
            float sgnY = ((k & 1u) == 0u) ? 1.0f : -1.0f;
            float sgnZ = (k < 2u) ? 0.50f : -0.30f;
            n[0] = rand_range_f(&rng, -0.22f, 0.22f);
            n[1] = sgnY;
            n[2] = sgnZ + rand_range_f(&rng, -0.16f, 0.16f);
            v3_norm(n);
            d = rand_range_f(&rng, 0.66f, 0.90f);
        } else {
            float t = ((float)k + 0.5f) / (float)pcnt;
            float phi = acosf(clamp_f(1.0f - 2.0f * t, -1.0f, 1.0f)) + rand_range_f(&rng, -0.32f, 0.32f);
            float th = 2.39996323f * (float)k + rand_range_f(&rng, -0.46f, 0.46f);
            n[0] = sinf(phi) * cosf(th); n[1] = cosf(phi); n[2] = sinf(phi) * sinf(th);
            v3_norm(n);
            float spread = (arch == 7u || arch == 14u) ? 0.14f : 0.28f;
            d = rand_range_f(&rng, 0.86f - spread, 0.86f + spread * 0.72f);
        }
        out_rc->planes[k][0] = n[0];
        out_rc->planes[k][1] = n[1];
        out_rc->planes[k][2] = n[2];
        out_rc->planes[k][3] = d;
    }

    uint32_t scnt = (sp->scoop_count < RVE_MAX_SCOOPS) ? sp->scoop_count : RVE_MAX_SCOOPS;
    for (uint32_t m = 0u; m < scnt; ++m) {
        float t = ((float)m + 0.5f) / (float)(scnt > 0u ? scnt : 1u);
        float phi = acosf(clamp_f(1.0f - 2.0f * t, -1.0f, 1.0f)) + rand_range_f(&rng, -0.35f, 0.35f);
        float th = 2.39996323f * (float)m + rand_range_f(&rng, 0.0f, 2.0f * k_pi);
        float sd[3] = { sinf(phi) * cosf(th), cosf(phi), sinf(phi) * sinf(th) };
        v3_norm(sd);
        float cw = (arch == 6u) ? rand_range_f(&rng, 0.54f, 0.80f) : rand_range_f(&rng, 0.34f, 0.54f);
        out_rc->scoops[m][0] = sd[0];
        out_rc->scoops[m][1] = sd[1];
        out_rc->scoops[m][2] = sd[2];
        out_rc->scoops[m][3] = cw;
    }

    float raw_pts[RVE_HULL_PTS][3];
    float max_r = 0.10f;
    for (uint32_t k = 0u; k < RVE_HULL_PTS; ++k) {
        float u[3];
        hull_dir_26_cpu(k, u);
        eval_gran_surface_raw_cpu(sp, out_rc, u, raw_pts[k]);
        float rl = sqrtf(v3_dot(raw_pts[k], raw_pts[k]));
        if (rl > max_r) max_r = rl;
    }

    float norm_s = 1.0f / fmaxf(max_r * 1.03f, 0.10f);
    for (uint32_t k = 0u; k < RVE_HULL_PTS; ++k) {
        out_hl->pts[k][0] = raw_pts[k][0] * norm_s;
        out_hl->pts[k][1] = raw_pts[k][1] * norm_s;
        out_hl->pts[k][2] = raw_pts[k][2] * norm_s;
        out_hl->pts[k][3] = 1.0f;
    }

    // 128-point Fibonacci sphere quadrature for volume (divergence theorem), surface area (norm_info.z), sphericity & inertia
    float vol_sum  = 0.0f;
    float area_sum = 0.0f;
    float sum_sq[3] = { 0.0f, 0.0f, 0.0f };
    const float eps = 0.012f;

    for (uint32_t q = 0u; q < 128u; ++q) {
        float y_f = 1.0f - (2.0f * ((float)q + 0.5f)) / 128.0f;
        float rad = sqrtf(fmaxf(1.0f - y_f * y_f, 0.0f));
        float th  = 2.39996323f * (float)q;
        float uf[3] = { cosf(th) * rad, y_f, sinf(th) * rad };

        float p0[3];
        eval_gran_surface_raw_cpu(sp, out_rc, uf, p0);
        p0[0] *= norm_s; p0[1] *= norm_s; p0[2] *= norm_s;

        // Surface area & divergence-theorem volume Jacobian via two tangent directions on S^2
        float ref_v[3] = { 0.0f, 1.0f, 0.0f };
        if (fabsf(uf[1]) > 0.9f) { ref_v[0] = 1.0f; ref_v[1] = 0.0f; ref_v[2] = 0.0f; }
        float t1[3], t2[3];
        v3_cross(ref_v, uf, t1); v3_norm(t1);
        v3_cross(uf, t1, t2);    v3_norm(t2);

        float u1[3] = { uf[0] + eps * t1[0], uf[1] + eps * t1[1], uf[2] + eps * t1[2] };
        float u2[3] = { uf[0] + eps * t2[0], uf[1] + eps * t2[1], uf[2] + eps * t2[2] };
        v3_norm(u1); v3_norm(u2);

        float p1[3], p2[3];
        eval_gran_surface_raw_cpu(sp, out_rc, u1, p1);
        eval_gran_surface_raw_cpu(sp, out_rc, u2, p2);
        p1[0] *= norm_s; p1[1] *= norm_s; p1[2] *= norm_s;
        p2[0] *= norm_s; p2[1] *= norm_s; p2[2] *= norm_s;

        float d1[3] = { p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2] };
        float d2[3] = { p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2] };
        float cr[3];
        v3_cross(d1, d2, cr);
        float inv_eps2 = 1.0f / (eps * eps);
        float dv_q     = fabsf(v3_dot(p0, cr)) * inv_eps2;
        vol_sum  += v3_dot(p0, cr) * inv_eps2;
        area_sum += sqrtf(v3_dot(cr, cr)) * inv_eps2;
        sum_sq[0] += p0[0] * p0[0] * dv_q;
        sum_sq[1] += p0[1] * p0[1] * dv_q;
        sum_sq[2] += p0[2] * p0[2] * dv_q;
    }

    float unit_vol  = clamp_f((4.0f * k_pi / (3.0f * 128.0f)) * fabsf(vol_sum), 0.05f, 4.18f);
    float unit_area = clamp_f(4.0f * k_pi * (area_sum / 128.0f), 0.60f, 14.0f);
    float sphericity = clamp_f(cbrtf(36.0f * k_pi * unit_vol * unit_vol) / unit_area, 0.25f, 1.0f);

    float vol_wt_sum = fmaxf(fabsf(vol_sum), 1.0e-8f);
    float var_x = (sum_sq[0] / vol_wt_sum) * 0.60f;
    float var_y = (sum_sq[1] / vol_wt_sum) * 0.60f;
    float var_z = (sum_sq[2] / vol_wt_sum) * 0.60f;
    float Ix = fmaxf(var_y + var_z, 0.015f);
    float Iy = fmaxf(var_x + var_z, 0.015f);
    float Iz = fmaxf(var_x + var_y, 0.015f);

    out_rc->norm_info[0] = norm_s;
    out_rc->norm_info[1] = unit_vol;
    out_rc->norm_info[2] = unit_area;
    out_rc->norm_info[3] = sphericity;
    out_rc->inv_inertia_unit[0] = 1.0f / Ix;
    out_rc->inv_inertia_unit[1] = 1.0f / Iy;
    out_rc->inv_inertia_unit[2] = 1.0f / Iz;
    out_rc->inv_inertia_unit[3] = max_r;
}

void rve_cpu_eval_sdf_unit(const RveGranShapeSpecGpu *sp, const RveGranRecipeGpu *rc,
                           const float p_unit[3], float *out_sd_unit, float out_n_local[3]) {
    *out_sd_unit = 1.0f;
    out_n_local[0] = 0.0f; out_n_local[1] = 1.0f; out_n_local[2] = 0.0f;
    if (v3_dot(p_unit, p_unit) > 1.04f) {
        return;
    }

    float norm_s = fmaxf(rc->norm_info[0], 0.05f);
    float p_raw[3] = { p_unit[0] / norm_s, p_unit[1] / norm_s, p_unit[2] / norm_s };

    bool is_shell = (sp->arch_id == 17u && fabsf(sp->extra[0]) > 0.001f);
    float bend_dx = 0.0f, bend_dz = 0.0f;
    if (is_shell) {
        float r2 = p_raw[0]*p_raw[0] + 0.52f*p_raw[2]*p_raw[2];
        bend_dx = 2.0f * sp->extra[0] * p_raw[0];
        bend_dz = 1.04f * sp->extra[0] * p_raw[2];
        p_raw[1] -= sp->extra[0] * (r2 - 0.28f);
    }

    float zsx = fmaxf(sp->zingg_scale[0], 0.10f);
    float zsy = fmaxf(sp->zingg_scale[1], 0.10f);
    float zsz = fmaxf(sp->zingg_scale[2], 0.10f);
    float p_un[3] = { p_raw[0] / zsx, p_raw[1] / zsy, p_raw[2] / zsz };

    float wedge = sp->extra[2];
    float tfac  = 1.0f;
    if (fabsf(wedge) > 0.001f) {
        float u_est[3] = { p_un[0] + 1.0e-5f, p_un[1], p_un[2] };
        v3_norm(u_est);
        tfac = clamp_f(1.0f + wedge * v3_dot(u_est, rc->taper_axis), 0.20f, 1.48f);
        float p_est[3] = { p_un[0] + 1.0e-5f, p_un[1] / tfac, p_un[2] / (1.0f + (tfac - 1.0f) * 0.45f) };
        v3_norm(p_est);
        tfac = clamp_f(1.0f + wedge * v3_dot(p_est, rc->taper_axis), 0.20f, 1.48f);
        p_un[1] /= tfac;
        p_un[2] /= (1.0f + (tfac - 1.0f) * 0.45f);
    }

    float scoop_cut = 0.0f;
    uint32_t scnt = (sp->scoop_count < RVE_MAX_SCOOPS) ? sp->scoop_count : RVE_MAX_SCOOPS;
    float scoop_depth = sp->shape_params[1];
    if (scnt > 0u && scoop_depth > 0.001f) {
        float seed_f = (float)(sp->seed & 255u) * 0.37f;
        float u_s[3] = { p_un[0] + 1.0e-5f, p_un[1], p_un[2] };
        v3_norm(u_s);
        for (uint32_t m = 0u; m < scnt; ++m) {
            const float *sc = rc->scoops[m];
            float dx = u_s[0] - sc[0], dy = u_s[1] - sc[1], dz = u_s[2] - sc[2];
            float chord = sqrtf(dx*dx + dy*dy + dz*dz);
            float mf = (float)m * 2.17f + seed_f;
            float warp = 0.13f * sinf(u_s[0] * 7.3f + mf) * cosf(u_s[1] * 6.7f - mf);
            float ww = sc[3] * (1.0f + warp);
            if (chord < ww) {
                float t = 1.0f - (chord / fmaxf(ww, 0.08f));
                float prof = t * t * (3.0f - 2.0f * t);
                scoop_cut += scoop_depth * prof;
            }
        }
    }
    float scoop_scale = fmaxf(1.0f - scoop_cut, 0.35f);
    p_un[0] /= scoop_scale;
    p_un[1] /= scoop_scale;
    p_un[2] /= scoop_scale;

    uint32_t pcnt = (sp->plane_count < RVE_MAX_PLANES) ? sp->plane_count : RVE_MAX_PLANES;
    float beta = fmaxf(sp->shape_params[0], 4.0f);
    float round_pad = (beta < 25.0f) ? (0.24f / beta) : 0.0f;

    float sd_max = -1.0e9f;
    float n_best[3] = { 0.0f, 1.0f, 0.0f };
    for (uint32_t k = 0u; k < pcnt; ++k) {
        const float *pl = rc->planes[k];
        float d_k = v3_dot(p_un, pl) - (pl[3] - round_pad);
        if (d_k > sd_max) {
            sd_max = d_k;
            n_best[0] = pl[0]; n_best[1] = pl[1]; n_best[2] = pl[2];
        }
    }
    if (sd_max >= 0.0f) {
        return;
    }

    float eff_sx = zsx * scoop_scale;
    float eff_sy = zsy * tfac * scoop_scale;
    float eff_sz = zsz * (1.0f + (tfac - 1.0f) * 0.45f) * scoop_scale;
    float n_raw[3] = { n_best[0] / eff_sx, n_best[1] / eff_sy, n_best[2] / eff_sz };
    if (is_shell) {
        n_raw[0] -= bend_dx * n_raw[1];
        n_raw[2] -= bend_dz * n_raw[1];
    }
    float n_len = fmaxf(sqrtf(v3_dot(n_raw, n_raw)), 1.0e-5f);
    *out_sd_unit = (sd_max * norm_s) / n_len;
    out_n_local[0] = n_raw[0] / n_len;
    out_n_local[1] = n_raw[1] / n_len;
    out_n_local[2] = n_raw[2] / n_len;
}

static bool point_inside_grain_world(const RveGrainGpu *g, const RveGranShapeSpecGpu *sp,
                                     const RveGranRecipeGpu *rc, const float p_world[3]) {
    float rel[3] = { p_world[0] - g->pos[0], p_world[1] - g->pos[1], p_world[2] - g->pos[2] };
    if (v3_dot(rel, rel) > g->radius * g->radius * 1.04f) {
        return false;
    }
    float p_loc[3];
    quat_inv_rot_cpu(g->quat, rel, p_loc);
    float inv_r = 1.0f / fmaxf(g->radius, 1.0e-5f);
    float p_unit[3] = { p_loc[0] * inv_r, p_loc[1] * inv_r, p_loc[2] * inv_r };
    float sd = 1.0f;
    float nl[3];
    rve_cpu_eval_sdf_unit(sp, rc, p_unit, &sd, nl);
    return sd < 0.0f;
}

// ============================================================================
// Mesostructure Builder (Level 0 & Level 1 Seamless Multi-Box)
// ============================================================================

typedef struct TempBondPair {
    uint32_t j;
    float    rest_len;
    float    weight_vol;
    float    eff_scale;
} TempBondPair;

int rve_meso_build(const RveGridConfig *cfg, RveMesostructure *out) {
    if (cfg == nullptr || out == nullptr) return -1;
    memset(out, 0, sizeof(*out));
    out->cfg = *cfg;

    uint32_t nx = (cfg->nx >= 1u && cfg->nx <= 3u) ? cfg->nx : 1u;
    uint32_t ny = (cfg->ny >= 1u && cfg->ny <= 3u) ? cfg->ny : 1u;
    uint32_t nz = (cfg->nz >= 1u && cfg->nz <= 3u) ? cfg->nz : 1u;
    uint32_t box_count = nx * ny * nz;
    if (box_count > RVE_MAX_BOXES) return -1;

    uint32_t grid_n = (cfg->base_spec.box.grid_n >= 8u && cfg->base_spec.box.grid_n <= 24u)
                    ? cfg->base_spec.box.grid_n : RVE_DEFAULT_GRID_N;
    float box_size_m = (cfg->base_spec.box.box_size_m > 0.01f) ? cfg->base_spec.box.box_size_m : 0.036f;
    float h = box_size_m / (float)grid_n;
    float delta = 2.02f * h;
    float p_vol = h * h * h;

    uint32_t gx = nx * grid_n;
    uint32_t gy = ny * grid_n;
    uint32_t gz = nz * grid_n;
    uint32_t node_count = gx * gy * gz;

    out->box_count    = box_count;
    out->nx           = nx;
    out->ny           = ny;
    out->nz           = nz;
    out->grid_n       = grid_n;
    out->gx           = gx;
    out->gy           = gy;
    out->gz           = gz;
    out->node_count   = node_count;
    out->box_size_m   = box_size_m;
    out->spacing_m    = h;
    out->horizon_m    = delta;
    out->particle_vol = p_vol;
    out->cell_size_m  = fminf(0.012f, 2.0f * h); // <= 2h ensures <= 8 rest nodes/cell (max ~27 compressed < RVE_CELL_CAP=64)
    float Lx = (float)nx * box_size_m;
    float Ly = (float)ny * box_size_m;
    float Lz = (float)nz * box_size_m;
    out->grid_cx = (uint32_t)ceilf(Lx / out->cell_size_m) + 2u;
    out->grid_cy = (uint32_t)ceilf(Ly / out->cell_size_m) + 2u;
    out->grid_cz = (uint32_t)ceilf(Lz / out->cell_size_m) + 2u;

    // Reference full-sphere m_ref on ideal infinite cubic lattice
    double m_ref_d = 0.0;
    for (int dx = -2; dx <= 2; ++dx) {
        for (int dy = -2; dy <= 2; ++dy) {
            for (int dz = -2; dz <= 2; ++dz) {
                if (dx == 0 && dy == 0 && dz == 0) continue;
                float r = sqrtf((float)(dx*dx + dy*dy + dz*dz)) * h;
                if (r <= delta) {
                    float q = fmaxf(1.0f - r / delta, 0.05f);
                    float w = q * q;
                    m_ref_d += (double)w * (double)p_vol * (double)(r * r);
                }
            }
        }
    }
    out->m_ref = (float)m_ref_d;

    // Resolve per-box configs & count grains
    RveBoxConfig box_cfgs[RVE_MAX_BOXES];
    uint32_t total_grains = 0u;
    uint32_t total_anchors = 0u;
    float max_cp_global = 2500.0f;

    for (uint32_t b = 0u; b < box_count; ++b) {
        if (cfg->box_overrides != nullptr) {
            box_cfgs[b] = cfg->box_overrides[b];
        } else {
            box_cfgs[b] = cfg->base_spec.box;
            box_cfgs[b].seed = cfg->master_seed ^ (b * 0x9E3779B9u + 0x243F6A88u);
            if (cfg->heterogeneous_boxes != 0u) {
                box_cfgs[b].stone_arch_id  = (cfg->base_spec.box.stone_arch_id + b * 3u) % RVE_ARCH_COARSE_COUNT;
                box_cfgs[b].sand_arch_base = (cfg->base_spec.box.sand_arch_base + b * 2u) % RVE_ARCH_SAND_COUNT;
            }
        }
        if (box_cfgs[b].stone_count == 0u) box_cfgs[b].stone_count = 1u;
        if (box_cfgs[b].stone_count > 1u)  box_cfgs[b].stone_count = 1u;
        if (box_cfgs[b].sand_count < 1u)   box_cfgs[b].sand_count = 1u;
        if (box_cfgs[b].sand_count > RVE_MAX_SAND_PER_BOX) box_cfgs[b].sand_count = RVE_MAX_SAND_PER_BOX;

        rve_fill_binder_params(box_cfgs[b].binder_strength, &box_cfgs[b].binder);
        float adh_sa = (box_cfgs[b].adhesion.adhesion_sand > 0.0f)
                     ? box_cfgs[b].adhesion.adhesion_sand
                     : rve_adhesion_preset_value(box_cfgs[b].adhesion_sand_preset);
        float adh_st = (box_cfgs[b].adhesion.adhesion_stone > 0.0f)
                     ? box_cfgs[b].adhesion.adhesion_stone
                     : rve_adhesion_preset_value(box_cfgs[b].adhesion_stone_preset);
        rve_fill_adhesion_params(adh_sa, adh_st, &box_cfgs[b].binder, &box_cfgs[b].adhesion);
        total_grains  += box_cfgs[b].stone_count + box_cfgs[b].sand_count;
        total_anchors += box_cfgs[b].stone_count * RVE_STONE_ANCHORS + box_cfgs[b].sand_count * RVE_SAND_ANCHORS;
    }

    out->grain_count  = total_grains;
    out->anchor_count = total_anchors;

    // Allocate core arrays
    out->nodes     = calloc(node_count, sizeof(RveNodeGpu));
    out->fields    = calloc(node_count, sizeof(RveFieldGpu));
    out->bonds     = calloc((size_t)node_count * RVE_MAX_BINDER_NBRS, sizeof(RveBondGpu));
    out->anchors   = calloc(total_anchors, sizeof(RveGrainAnchorGpu));
    out->grains    = calloc(total_grains, sizeof(RveGrainGpu));
    out->specs     = calloc(total_grains, sizeof(RveGranShapeSpecGpu));
    out->recipes   = calloc(total_grains, sizeof(RveGranRecipeGpu));
    out->hulls     = calloc(total_grains, sizeof(RveGranHullGpu));
    out->box_mats  = calloc(box_count, sizeof(RveBoxMatGpu));
    out->box_meta  = calloc(box_count, sizeof(RveBoxMetaGpu));

    if (!out->nodes || !out->fields || !out->bonds || !out->anchors || !out->grains ||
        !out->specs || !out->recipes || !out->hulls || !out->box_mats || !out->box_meta) {
        rve_meso_free(out);
        return -1;
    }

    // 1. Pack 1 unique stone + 4..8 unique sand grains per box & synthesize polyhedra
    uint32_t g_cursor = 0u;
    uint32_t a_cursor = 0u;
    for (uint32_t by = 0u; by < ny; ++by) {
        for (uint32_t bz = 0u; bz < nz; ++bz) {
            for (uint32_t bx = 0u; bx < nx; ++bx) {
                uint32_t b = bx + nx * (bz + nz * by);
                const RveBoxConfig *bc = &box_cfgs[b];
                uint32_t rng = pcg_hash_u(bc->seed ^ (b * 0x85EBCA6Bu + 1u));

                // Box material
                const RveBinderParams *bp = &bc->binder;
                float cp = sqrtf((bp->bulk_K + (4.0f / 3.0f) * bp->shear_G) / bp->density);
                float cs = sqrtf(bp->shear_G / bp->density);
                if (cp > max_cp_global) max_cp_global = cp;
                out->box_mats[b] = (RveBoxMatGpu){
                    .bulk_K              = bp->bulk_K,
                    .shear_G             = bp->shear_G,
                    .density             = bp->density,
                    .c_p                 = cp,
                    .c_s                 = cs,
                    .yield_shear         = bp->yield_shear,
                    .dp_friction         = bp->dp_friction,
                    .hardening           = bp->hardening,
                    .fracture_Gf         = bp->fracture_Gf,
                    .damping_beta        = bp->damping_beta,
                    .adhesion_sand       = bc->adhesion.adhesion_sand,
                    .adhesion_stone      = bc->adhesion.adhesion_stone,
                    .k_scale_sand        = bc->adhesion.k_scale_sand,
                    .k_scale_stone       = bc->adhesion.k_scale_stone,
                    .friction_post_sand  = bc->adhesion.friction_post_sand,
                    .friction_post_stone = bc->adhesion.friction_post_stone,
                };

                float cx0 = -Lx * 0.5f + ((float)bx + 0.5f) * box_size_m;
                float cy0 = ((float)by + 0.5f) * box_size_m;
                float cz0 = -Lz * 0.5f + ((float)bz + 0.5f) * box_size_m;

                // Keep outer ~0.95*h shell binder-only so loading platens contact intact binder cap
                float wall_margin = 1.05f * h;
                uint32_t box_g_start = g_cursor;
                float stone_vol_sum = 0.0f;
                float sand_vol_sum  = 0.0f;
                float sph_sum       = 0.0f;

                // Stone aggregate (1 per box)
                {
                    uint32_t gi = g_cursor++;
                    uint32_t arch = bc->stone_arch_id % RVE_ARCH_COARSE_COUNT;
                    uint32_t g_seed = pcg_next_u(&rng);
                    out->specs[gi] = make_archetype_spec(arch, g_seed);
                    rve_cpu_synth_grain_seed(&out->specs[gi], gi, &out->recipes[gi], &out->hulls[gi]);

                    float r_stone = box_size_m * rand_range_f(&rng, 0.23f, 0.27f); // ~8.3..9.7 mm
                    float max_off = fmaxf(box_size_m * 0.5f - wall_margin - r_stone, 0.001f);
                    float px = cx0 + rand_range_f(&rng, -max_off * 0.45f, max_off * 0.45f);
                    float py = cy0 + rand_range_f(&rng, -max_off * 0.45f, max_off * 0.45f);
                    float pz = cz0 + rand_range_f(&rng, -max_off * 0.45f, max_off * 0.45f);

                    float vol = out->recipes[gi].norm_info[1] * (r_stone * r_stone * r_stone);
                    float mass = fmaxf(out->specs[gi].density * vol, 1.0e-5f);
                    stone_vol_sum += vol;
                    sph_sum += out->recipes[gi].norm_info[3];

                    // Real basalt/granite elastic constants
                    float Eg = 72.0e9f, nug = 0.20f;
                    float Kg = Eg / (3.0f * (1.0f - 2.0f * nug));
                    float Gg = Eg / (2.0f * (1.0f + nug));

                    RveGrainGpu gr = {
                        .pos             = { px, py, pz },
                        .radius          = r_stone,
                        .inv_mass        = 1.0f / mass,
                        .bulk_K          = Kg,
                        .shear_G         = Gg,
                        .young_E         = Eg,
                        .poisson_nu      = nug,
                        .friction_mu     = out->specs[gi].friction_mu,
                        .shape_id        = gi,
                        .arch_id         = arch,
                        .is_sand         = 0u,
                        .box_id          = b,
                        .anchor_off      = a_cursor,
                        .anchor_cnt      = RVE_STONE_ANCHORS,
                        .fracture_Gf     = 340.0f,
                        .yield_shear     = 0.0028f,
                        .itz_intact_frac = 1.0f,
                        .dp_friction     = 0.58f,
                    };
                    rand_unit_quat_cpu(&rng, gr.quat);
                    out->grains[gi] = gr;

                    float area_g = out->recipes[gi].norm_info[2] * (r_stone * r_stone);
                    float patch_v = clamp_f((area_g / (float)RVE_STONE_ANCHORS) * (0.5f * delta),
                                            0.35f * p_vol, 1.80f * p_vol);
                    float norm_s = out->recipes[gi].norm_info[0];
                    for (uint32_t q = 0u; q < RVE_STONE_ANCHORS; ++q) {
                        float y_f = 1.0f - (2.0f * ((float)q + 0.5f)) / (float)RVE_STONE_ANCHORS;
                        float rad = sqrtf(fmaxf(1.0f - y_f * y_f, 0.0f));
                        float th  = 2.39996323f * (float)q;
                        float u[3] = { cosf(th) * rad, y_f, sinf(th) * rad };
                        float praw[3];
                        eval_gran_surface_raw_cpu(&out->specs[gi], &out->recipes[gi], u, praw);
                        float pu[3] = { praw[0] * norm_s, praw[1] * norm_s, praw[2] * norm_s };
                        float lp[3] = { pu[0] * r_stone, pu[1] * r_stone, pu[2] * r_stone };
                        float rw[3];
                        quat_rot_cpu(gr.quat, lp, rw);
                        out->anchors[a_cursor++] = (RveGrainAnchorGpu){
                            .local_pos  = { pu[0], pu[1], pu[2] },
                            .patch_vol  = patch_v,
                            .world_pos  = { px + rw[0], py + rw[1], pz + rw[2] },
                            .grain_id   = gi,
                        };
                    }
                }

                // Sand grains (4..8 per box) packed around the stone with clearance
                for (uint32_t s = 0u; s < bc->sand_count; ++s) {
                    uint32_t gi = g_cursor++;
                    uint32_t arch = 10u + ((bc->sand_arch_base + s) % RVE_ARCH_SAND_COUNT);
                    uint32_t g_seed = pcg_next_u(&rng);
                    out->specs[gi] = make_archetype_spec(arch, g_seed);
                    rve_cpu_synth_grain_seed(&out->specs[gi], gi, &out->recipes[gi], &out->hulls[gi]);

                    float r_sand = box_size_m * rand_range_f(&rng, 0.105f, 0.145f); // ~3.8..5.2 mm
                    float max_off = fmaxf(box_size_m * 0.5f - wall_margin - r_sand, 0.002f);

                    float px = cx0, py = cy0, pz = cz0;
                    bool placed = false;
                    for (uint32_t att = 0u; att < 600u; ++att) {
                        float tx = cx0 + rand_range_f(&rng, -max_off, max_off);
                        float ty = cy0 + rand_range_f(&rng, -max_off, max_off);
                        float tz = cz0 + rand_range_f(&rng, -max_off, max_off);
                        bool hit = false;
                        for (uint32_t prev = box_g_start; prev < gi; ++prev) {
                            float dx = out->grains[prev].pos[0] - tx;
                            float dy = out->grains[prev].pos[1] - ty;
                            float dz = out->grains[prev].pos[2] - tz;
                            float md = (out->grains[prev].radius + r_sand) * 1.05f + 0.0005f;
                            if (dx*dx + dy*dy + dz*dz < md*md) { hit = true; break; }
                        }
                        if (!hit) { px = tx; py = ty; pz = tz; placed = true; break; }
                    }
                    if (!placed) {
                        // Deterministic fallback octant & sub-grid search around stone with clearance check
                        bool fb_ok = false;
                        for (uint32_t pass = 0u; pass < 3u && !fb_ok; ++pass) {
                            float r_try = (pass == 0u) ? r_sand : ((pass == 1u) ? (r_sand * 0.85f) : (r_sand * 0.72f));
                            float off_try = fmaxf(box_size_m * 0.5f - wall_margin - r_try, 0.002f);
                            for (uint32_t oct = 0u; oct < 27u && !fb_ok; ++oct) {
                                uint32_t idx_o = (s * 7u + oct) % 27u;
                                int ix_o = (int)(idx_o % 3u) - 1;
                                int iy_o = (int)((idx_o / 3u) % 3u) - 1;
                                int iz_o = (int)(idx_o / 9u) - 1;
                                if (ix_o == 0 && iy_o == 0 && iz_o == 0) continue;
                                float tx = cx0 + (float)ix_o * off_try * 0.88f;
                                float ty = cy0 + (float)iy_o * off_try * 0.88f;
                                float tz = cz0 + (float)iz_o * off_try * 0.88f;
                                bool hit = false;
                                for (uint32_t prev = box_g_start; prev < gi; ++prev) {
                                    float dx = out->grains[prev].pos[0] - tx;
                                    float dy = out->grains[prev].pos[1] - ty;
                                    float dz = out->grains[prev].pos[2] - tz;
                                    float md = (out->grains[prev].radius + r_try) * 1.02f + 0.0003f;
                                    if (dx*dx + dy*dy + dz*dz < md*md) { hit = true; break; }
                                }
                                if (!hit) {
                                    px = tx; py = ty; pz = tz;
                                    r_sand = r_try;
                                    fb_ok = true;
                                }
                            }
                        }
                        if (!fb_ok) {
                            float sx = ((s & 1u) ? 1.0f : -1.0f) * max_off * 0.90f;
                            float sy = ((s & 2u) ? 1.0f : -1.0f) * max_off * 0.90f;
                            float sz = ((s & 4u) ? 1.0f : -1.0f) * max_off * 0.90f;
                            px = cx0 + sx; py = cy0 + sy; pz = cz0 + sz;
                        }
                    }

                    float vol = out->recipes[gi].norm_info[1] * (r_sand * r_sand * r_sand);
                    float mass = fmaxf(out->specs[gi].density * vol, 1.0e-6f);
                    sand_vol_sum += vol;
                    sph_sum += out->recipes[gi].norm_info[3];

                    float Es = 44.0e9f, nus = 0.22f;
                    float Ks = Es / (3.0f * (1.0f - 2.0f * nus));
                    float Gs = Es / (2.0f * (1.0f + nus));

                    RveGrainGpu gr = {
                        .pos             = { px, py, pz },
                        .radius          = r_sand,
                        .inv_mass        = 1.0f / mass,
                        .bulk_K          = Ks,
                        .shear_G         = Gs,
                        .young_E         = Es,
                        .poisson_nu      = nus,
                        .friction_mu     = out->specs[gi].friction_mu,
                        .shape_id        = gi,
                        .arch_id         = arch,
                        .is_sand         = 1u,
                        .box_id          = b,
                        .anchor_off      = a_cursor,
                        .anchor_cnt      = RVE_SAND_ANCHORS,
                        .fracture_Gf     = 110.0f,
                        .yield_shear     = 0.0011f,
                        .itz_intact_frac = 1.0f,
                        .dp_friction     = 0.38f,
                    };
                    rand_unit_quat_cpu(&rng, gr.quat);
                    out->grains[gi] = gr;

                    float area_g = out->recipes[gi].norm_info[2] * (r_sand * r_sand);
                    float patch_v = clamp_f((area_g / (float)RVE_SAND_ANCHORS) * (0.5f * delta),
                                            0.35f * p_vol, 1.80f * p_vol);
                    for (uint32_t q = 0u; q < RVE_SAND_ANCHORS; ++q) {
                        const float *pu = out->hulls[gi].pts[q];
                        float lp[3] = { pu[0] * r_sand, pu[1] * r_sand, pu[2] * r_sand };
                        float rw[3];
                        quat_rot_cpu(gr.quat, lp, rw);
                        out->anchors[a_cursor++] = (RveGrainAnchorGpu){
                            .local_pos = { pu[0], pu[1], pu[2] },
                            .patch_vol = patch_v,
                            .world_pos = { px + rw[0], py + rw[1], pz + rw[2] },
                            .grain_id  = gi,
                        };
                    }
                }

                float bvol = box_size_m * box_size_m * box_size_m;
                out->box_meta[b] = (RveBoxMetaGpu){
                    .center             = { cx0, cy0, cz0 },
                    .box_size_m         = box_size_m,
                    .ref_m              = out->m_ref,
                    .grid_ox            = bx * grid_n,
                    .grid_oy            = by * grid_n,
                    .grid_oz            = bz * grid_n,
                    .grid_n             = grid_n,
                    .stone_arch_id      = bc->stone_arch_id % RVE_ARCH_COARSE_COUNT,
                    .dominant_sand_arch = 10u + (bc->sand_arch_base % RVE_ARCH_SAND_COUNT),
                    .binder_class       = (uint32_t)bc->binder_strength,
                    .stone_vol_frac     = stone_vol_sum / bvol,
                    .sand_vol_frac      = sand_vol_sum  / bvol,
                    .mean_sphericity    = sph_sum / (float)(1u + bc->sand_count),
                };
            }
        }
    }

    // 2. Populate Lattice Nodes, Classify IN_GRAIN vs BINDER, Compute Box M_inv
    double box_m_diag[RVE_MAX_BOXES][3] = {0};
    for (uint32_t iy = 0u; iy < gy; ++iy) {
        for (uint32_t iz = 0u; iz < gz; ++iz) {
            for (uint32_t ix = 0u; ix < gx; ++ix) {
                uint32_t idx = ix + gx * (iz + gz * iy);
                uint32_t bx = ix / grid_n;
                uint32_t by = iy / grid_n;
                uint32_t bz = iz / grid_n;
                uint32_t b  = bx + nx * (bz + nz * by);

                uint32_t bmask = 0u;
                if (ix == 0u)      bmask |= RVE_BMASK_X_NEG;
                if (ix == gx - 1u) bmask |= RVE_BMASK_X_POS;
                if (iy == 0u)      bmask |= RVE_BMASK_Y_NEG;
                if (iy == gy - 1u) bmask |= RVE_BMASK_Y_POS;
                if (iz == 0u)      bmask |= RVE_BMASK_Z_NEG;
                if (iz == gz - 1u) bmask |= RVE_BMASK_Z_POS;
                if (bmask & RVE_BMASK_Y_POS) out->top_count++;
                if (bmask & RVE_BMASK_Y_NEG) out->bot_count++;

                float px = -Lx * 0.5f + ((float)ix + 0.5f) * h;
                float py = ((float)iy + 0.5f) * h;
                float pz = -Lz * 0.5f + ((float)iz + 0.5f) * h;
                if (bmask == 0u) {
                    uint32_t jr = pcg_hash_u(idx ^ cfg->master_seed ^ 0x517CC1B7u);
                    px += rand_range_f(&jr, -0.06f * h, 0.06f * h);
                    py += rand_range_f(&jr, -0.06f * h, 0.06f * h);
                    pz += rand_range_f(&jr, -0.06f * h, 0.06f * h);
                }

                float p_w[3] = { px, py, pz };
                uint32_t owner_g = UINT32_MAX;
                for (uint32_t g = 0u; g < total_grains; ++g) {
                    if (point_inside_grain_world(&out->grains[g], &out->specs[g], &out->recipes[g], p_w)) {
                        owner_g = g;
                        break;
                    }
                }

                uint32_t ntype = (owner_g == UINT32_MAX) ? RVE_NODE_BINDER : RVE_NODE_IN_GRAIN;
                float rho_b = out->box_mats[b].density;
                float inv_m = (ntype == RVE_NODE_BINDER) ? (1.0f / (rho_b * p_vol)) : 0.0f;

                out->nodes[idx] = (RveNodeGpu){
                    .pos         = { px, py, pz },
                    .radius      = 0.54f * h,
                    .inv_mass    = inv_m,
                    .rest_pos    = { px, py, pz },
                    .weighted_m  = 0.0f,
                    .box_id      = b,
                    .node_type   = ntype,
                    .bmask       = bmask,
                    .owner_grain = owner_g,
                };

                if (ntype == RVE_NODE_BINDER) {
                    out->active_node_count++;
                    out->box_meta[b].active_node_count++;
                    float dx = px - out->box_meta[b].center[0];
                    float dy = py - out->box_meta[b].center[1];
                    float dz = pz - out->box_meta[b].center[2];
                    box_m_diag[b][0] += (double)dx * (double)dx;
                    box_m_diag[b][1] += (double)dy * (double)dy;
                    box_m_diag[b][2] += (double)dz * (double)dz;
                }
            }
        }
    }

    for (uint32_t b = 0u; b < box_count; ++b) {
        for (uint32_t ax = 0u; ax < 3u; ++ax) {
            out->box_meta[b].m_inv_diag[ax] = (box_m_diag[b][ax] > 1.0e-12)
                                            ? (float)(1.0 / box_m_diag[b][ax]) : 0.0f;
        }
    }

    // 3. Build 100% Symmetric Ray-Blocked Binder-Binder Bond Graph
    float seam_s = (cfg->interface_seam_scale > 0.01f) ? cfg->interface_seam_scale : 1.0f;
    for (uint32_t iy = 0u; iy < gy; ++iy) {
        for (uint32_t iz = 0u; iz < gz; ++iz) {
            for (uint32_t ix = 0u; ix < gx; ++ix) {
                uint32_t i = ix + gx * (iz + gz * iy);
                if (out->nodes[i].node_type != RVE_NODE_BINDER) continue;

                for (int dy = -2; dy <= 2; ++dy) {
                    int ny_i = (int)iy + dy;
                    if (ny_i < 0 || ny_i >= (int)gy) continue;
                    for (int dz = -2; dz <= 2; ++dz) {
                        int nz_i = (int)iz + dz;
                        if (nz_i < 0 || nz_i >= (int)gz) continue;
                        for (int dx = -2; dx <= 2; ++dx) {
                            int nx_i = (int)ix + dx;
                            if (nx_i < 0 || nx_i >= (int)gx) continue;
                            uint32_t j = (uint32_t)nx_i + gx * ((uint32_t)nz_i + gz * (uint32_t)ny_i);
                            if (j <= i) continue; // Process each undirected pair once for 100% symmetry!
                            if (out->nodes[j].node_type != RVE_NODE_BINDER) continue;

                            float rx = out->nodes[j].rest_pos[0] - out->nodes[i].rest_pos[0];
                            float ry = out->nodes[j].rest_pos[1] - out->nodes[i].rest_pos[1];
                            float rz = out->nodes[j].rest_pos[2] - out->nodes[i].rest_pos[2];
                            float xi = sqrtf(rx*rx + ry*ry + rz*rz);
                            if (xi <= 1.0e-7f || xi > delta) continue;

                            // Ray-block: suppress bond if segment intersects any grain interior
                            bool blocked = false;
                            for (uint32_t g = 0u; g < total_grains; ++g) {
                                // Fast segment-sphere reject
                                float gx_c = out->grains[g].pos[0] - out->nodes[i].rest_pos[0];
                                float gy_c = out->grains[g].pos[1] - out->nodes[i].rest_pos[1];
                                float gz_c = out->grains[g].pos[2] - out->nodes[i].rest_pos[2];
                                float rg = out->grains[g].radius + xi * 0.55f;
                                if (gx_c*gx_c + gy_c*gy_c + gz_c*gz_c > (rg + xi)*(rg + xi)) continue;
                                static const float k_ts[5] = { 0.16f, 0.33f, 0.50f, 0.67f, 0.84f };
                                for (uint32_t s = 0u; s < 5u; ++s) {
                                    float pt[3] = {
                                        out->nodes[i].rest_pos[0] + rx * k_ts[s],
                                        out->nodes[i].rest_pos[1] + ry * k_ts[s],
                                        out->nodes[i].rest_pos[2] + rz * k_ts[s],
                                    };
                                    if (point_inside_grain_world(&out->grains[g], &out->specs[g], &out->recipes[g], pt)) {
                                        blocked = true;
                                        break;
                                    }
                                }
                                if (blocked) break;
                            }
                            if (blocked) continue;

                            if (out->nodes[i].bond_count >= RVE_MAX_BINDER_NBRS ||
                                out->nodes[j].bond_count >= RVE_MAX_BINDER_NBRS) {
                                continue;
                            }

                            float q = fmaxf(1.0f - xi / delta, 0.05f);
                            float wv = q * q * p_vol;
                            float eff = (out->nodes[i].box_id == out->nodes[j].box_id) ? 1.0f : seam_s;

                            uint32_t ci = out->nodes[i].bond_count++;
                            uint32_t cj = out->nodes[j].bond_count++;
                            out->bonds[(size_t)i * RVE_MAX_BINDER_NBRS + ci] = (RveBondGpu){
                                .nbr_idx = j, .rest_len = xi, .weight_vol = wv, .eff_scale = eff,
                            };
                            out->bonds[(size_t)j * RVE_MAX_BINDER_NBRS + cj] = (RveBondGpu){
                                .nbr_idx = i, .rest_len = xi, .weight_vol = wv, .eff_scale = eff,
                            };
                            out->nodes[i].weighted_m += wv * xi * xi;
                            out->nodes[j].weighted_m += wv * xi * xi;
                            out->box_meta[out->nodes[i].box_id].binder_bond_cnt++;
                            out->box_meta[out->nodes[j].box_id].binder_bond_cnt++;
                            out->total_binder_bonds += 2u;
                        }
                    }
                }
            }
        }
    }

    // 4. Discover & Build Canonical ITZ Bonds + CSR Indices (Binder Node <-> Grain Anchor)
    uint32_t itz_cap = total_anchors * 16u + 256u;
    RveItzBondGpu *tmp_itz = calloc(itz_cap, sizeof(RveItzBondGpu));
    if (tmp_itz == nullptr) { rve_meso_free(out); return -1; }
    uint32_t itz_n = 0u;

    for (uint32_t i = 0u; i < node_count; ++i) {
        if (out->nodes[i].node_type != RVE_NODE_BINDER) continue;
        const float *ni_p = out->nodes[i].rest_pos;
        uint32_t b_i = out->nodes[i].box_id;
        const RveBoxMatGpu *bm = &out->box_mats[b_i];

        for (uint32_t g = 0u; g < total_grains; ++g) {
            const RveGrainGpu *gr = &out->grains[g];
            float dx = gr->pos[0] - ni_p[0];
            float dy = gr->pos[1] - ni_p[1];
            float dz = gr->pos[2] - ni_p[2];
            float r_reach = gr->radius + delta + 0.001f;
            if (dx*dx + dy*dy + dz*dz > r_reach * r_reach) continue;

            float adh     = (gr->is_sand != 0u) ? bm->adhesion_sand      : bm->adhesion_stone;
            float k_sc    = (gr->is_sand != 0u) ? bm->k_scale_sand       : bm->k_scale_stone;
            float mu_post = gr->friction_mu * ((gr->is_sand != 0u) ? bm->friction_post_sand : bm->friction_post_stone);

            for (uint32_t ak = 0u; ak < gr->anchor_cnt; ++ak) {
                uint32_t a_idx = gr->anchor_off + ak;
                const RveGrainAnchorGpu *an = &out->anchors[a_idx];
                float ax = an->world_pos[0] - ni_p[0];
                float ay = an->world_pos[1] - ni_p[1];
                float az = an->world_pos[2] - ni_p[2];
                float dist = sqrtf(ax*ax + ay*ay + az*az);
                if (dist > delta || dist < 1.0e-6f) continue;

                if (itz_n >= itz_cap) {
                    uint32_t new_cap = itz_cap * 2u;
                    RveItzBondGpu *grown = realloc(tmp_itz, (size_t)new_cap * sizeof(RveItzBondGpu));
                    if (grown == nullptr) { free(tmp_itz); rve_meso_free(out); return -1; }
                    tmp_itz = grown;
                    itz_cap = new_cap;
                }

                float q = fmaxf(1.0f - dist / delta, 0.05f);
                float w = q * q;
                float wv_node   = w * an->patch_vol;
                float wv_anchor = w * p_vol;

                tmp_itz[itz_n++] = (RveItzBondGpu){
                    .node_idx          = i,
                    .grain_id          = g,
                    .anchor_idx        = a_idx,
                    .rest_len          = dist,
                    .weight_vol_node   = wv_node,
                    .weight_vol_anchor = wv_anchor,
                    .eff_scale         = adh,
                    .k_scale           = k_sc,
                    .adhesion          = adh,
                    .mu_post           = mu_post,
                };

                out->nodes[i].weighted_m += wv_node * dist * dist;
                out->anchors[a_idx].weighted_m += wv_anchor * dist * dist;
                out->nodes[i].itz_cnt++;
                out->grains[g].itz_cnt++;
                out->anchors[a_idx].itz_cnt++;
                if (gr->is_sand != 0u) out->box_meta[b_i].itz_sand_cnt++;
                else                   out->box_meta[b_i].itz_stone_cnt++;
            }
        }
    }

    // Clamp binder & anchor weighted_m to avoid surface-boundary half-sphere over-stiffening
    float min_m = 0.58f * out->m_ref;
    for (uint32_t i = 0u; i < node_count; ++i) {
        if (out->nodes[i].node_type == RVE_NODE_BINDER && out->nodes[i].weighted_m < min_m) {
            out->nodes[i].weighted_m = min_m;
        }
    }
    float min_m_anchor = 0.58f * out->m_ref;
    for (uint32_t a = 0u; a < total_anchors; ++a) {
        if (out->anchors[a].weighted_m < min_m_anchor) {
            out->anchors[a].weighted_m = min_m_anchor;
        }
    }

    out->itz_count      = itz_n;
    out->itz_bonds      = tmp_itz;
    out->node_itz_idx   = calloc((itz_n > 0u) ? itz_n : 1u, sizeof(uint32_t));
    out->grain_itz_idx  = calloc((itz_n > 0u) ? itz_n : 1u, sizeof(uint32_t));
    out->anchor_itz_idx = calloc((itz_n > 0u) ? itz_n : 1u, sizeof(uint32_t));
    if (!out->node_itz_idx || !out->grain_itz_idx || !out->anchor_itz_idx) {
        rve_meso_free(out);
        return -1;
    }

    // Build CSR offsets and populate index tables
    {
        uint32_t off = 0u;
        for (uint32_t i = 0u; i < node_count; ++i) {
            out->nodes[i].itz_off = off;
            off += out->nodes[i].itz_cnt;
            out->nodes[i].itz_cnt = 0u;
        }
        off = 0u;
        for (uint32_t g = 0u; g < total_grains; ++g) {
            out->grains[g].itz_off = off;
            off += out->grains[g].itz_cnt;
            out->grains[g].itz_cnt = 0u;
        }
        off = 0u;
        for (uint32_t a = 0u; a < total_anchors; ++a) {
            out->anchors[a].itz_off = off;
            off += out->anchors[a].itz_cnt;
            out->anchors[a].itz_cnt = 0u;
        }
        for (uint32_t b = 0u; b < itz_n; ++b) {
            uint32_t ni = tmp_itz[b].node_idx;
            uint32_t gi = tmp_itz[b].grain_id;
            uint32_t ai = tmp_itz[b].anchor_idx;
            out->node_itz_idx[out->nodes[ni].itz_off + (out->nodes[ni].itz_cnt++)]       = b;
            out->grain_itz_idx[out->grains[gi].itz_off + (out->grains[gi].itz_cnt++)]    = b;
            out->anchor_itz_idx[out->anchors[ai].itz_off + (out->anchors[ai].itz_cnt++)] = b;
        }
    }

    // Compute exact CFL timestep including binder acoustic speed and grain ITZ stability
    float dt_binder = 0.14f * (h / max_cp_global);
    float dt_grain = dt_binder;
    for (uint32_t g = 0u; g < total_grains; ++g) {
        float m_g = 1.0f / fmaxf(out->grains[g].inv_mass, 1.0e-8f);
        uint32_t b = out->grains[g].box_id;
        float K_eff = 15.0f * (out->box_mats[b].bulk_K + out->box_mats[b].shear_G) / fmaxf(out->m_ref, 1.0e-18f);
        float k_est = fmaxf((float)out->grains[g].itz_cnt, 1.0f) * K_eff * (0.35f * p_vol) * p_vol;
        if (k_est > 1.0f) {
            float dt_g = 0.32f * sqrtf(m_g / k_est);
            if (dt_g < dt_grain) dt_grain = dt_g;
        }
    }
    out->dt_s = clamp_f(fminf(dt_binder, dt_grain), 0.04e-6f, 0.14e-6f);
    return 0;
}

void rve_meso_free(RveMesostructure *m) {
    if (m == nullptr) return;
    free(m->nodes);
    free(m->fields);
    free(m->bonds);
    free(m->itz_bonds);
    free(m->node_itz_idx);
    free(m->grain_itz_idx);
    free(m->anchor_itz_idx);
    free(m->anchors);
    free(m->grains);
    free(m->specs);
    free(m->recipes);
    free(m->hulls);
    free(m->box_mats);
    free(m->box_meta);
    memset(m, 0, sizeof(*m));
}
