#include "concrete.h"
#include <math.h>

static ConcreteMatGpu make_material(float young_E_gpa, float poisson_nu, float density_kg_m3,
                                    float yield_shear, float dp_friction, float hardening,
                                    float fracture_Gf, float damping_beta,
                                    float r, float g, float b) {
    const float E  = young_E_gpa * 1.0e9f;
    const float nu = poisson_nu;
    const float K  = E / (3.0f * (1.0f - 2.0f * nu));
    const float G  = E / (2.0f * (1.0f + nu));
    // Exact 3D continuum elastic longitudinal (P-wave) and shear (S-wave) velocities!
    const float M  = K + (4.0f / 3.0f) * G;
    const float cp = sqrtf(M / density_kg_m3);
    const float cs = sqrtf(G / density_kg_m3);

    return (ConcreteMatGpu){
        .bulk_K       = K,
        .shear_G      = G,
        .density      = density_kg_m3,
        .c_p          = cp,
        .c_s          = cs,
        .yield_shear  = yield_shear,
        .dp_friction  = dp_friction,
        .hardening    = hardening,
        .fracture_Gf  = fracture_Gf,
        .damping_beta = damping_beta,
        .poisson_nu   = nu,
        .young_E      = E,
        .base_rgb     = { r, g, b },
    };
}

void concrete_fill_preset_materials(ConcretePreset preset, ConcreteMatGpu out_mats[PHASE_COUNT]) {
    if (out_mats == nullptr) {
        return;
    }
    if (preset == PRESET_HIGH_CONTRAST) {
        // Soft plastic lime-cement mortar + very stiff angular basalt gravel -> huge wave-speed contrast!
        // Cement c_p ~ 2,520 m/s | Sand c_p ~ 4,320 m/s | Gravel c_p ~ 6,080 m/s (2.41x faster!)
        out_mats[PHASE_CEMENT] = make_material(11.0f, 0.26f, 1980.0f, 0.00026f, 0.20f, 0.14f,  20.0f, 0.030f, 0.56f, 0.55f, 0.52f);
        out_mats[PHASE_SAND]   = make_material(42.0f, 0.22f, 2580.0f, 0.00090f, 0.36f, 0.24f,  95.0f, 0.018f, 0.76f, 0.67f, 0.50f);
        out_mats[PHASE_GRAVEL] = make_material(92.0f, 0.19f, 2760.0f, 0.00280f, 0.58f, 0.35f, 380.0f, 0.012f, 0.31f, 0.34f, 0.38f);
    } else if (preset == PRESET_HIGH_STRENGTH) {
        // Ultra-high-performance silica-fume concrete (C80+)
        // Cement c_p ~ 4,040 m/s | Sand c_p ~ 4,940 m/s | Gravel c_p ~ 5,970 m/s
        out_mats[PHASE_CEMENT] = make_material(30.0f, 0.22f, 2180.0f, 0.00062f, 0.28f, 0.22f,  58.0f, 0.022f, 0.54f, 0.56f, 0.57f);
        out_mats[PHASE_SAND]   = make_material(56.0f, 0.21f, 2620.0f, 0.00140f, 0.42f, 0.28f, 145.0f, 0.018f, 0.74f, 0.66f, 0.52f);
        out_mats[PHASE_GRAVEL] = make_material(88.0f, 0.19f, 2750.0f, 0.00320f, 0.62f, 0.38f, 440.0f, 0.012f, 0.29f, 0.32f, 0.36f);
    } else {
        // Standard C30 structural concrete (real mesoscale laboratory properties!)
        // Cement c_p ~ 3,215 m/s | Sand c_p ~ 4,394 m/s | Gravel c_p ~ 5,672 m/s (1.76x faster!)
        out_mats[PHASE_CEMENT] = make_material(18.0f, 0.24f, 2050.0f, 0.00034f, 0.22f, 0.18f,  28.0f, 0.025f, 0.58f, 0.57f, 0.54f);
        out_mats[PHASE_SAND]   = make_material(44.0f, 0.22f, 2600.0f, 0.00110f, 0.38f, 0.25f, 110.0f, 0.018f, 0.78f, 0.68f, 0.51f);
        out_mats[PHASE_GRAVEL] = make_material(78.0f, 0.20f, 2700.0f, 0.00280f, 0.58f, 0.35f, 360.0f, 0.012f, 0.33f, 0.36f, 0.40f);
    }
}

float concrete_cfl_dt(const ConcreteMatGpu mats[PHASE_COUNT], float spacing_m) {
    float max_cp = 1000.0f;
    for (uint32_t i = 0u; i < PHASE_COUNT; ++i) {
        if (mats[i].c_p > max_cp) {
            max_cp = mats[i].c_p;
        }
    }
    // Conservative acoustic CFL factor (0.18 * h / c_p_max) ensures exact dispersion & ultra-stiff anvil stability
    float dt = 0.18f * (spacing_m / max_cp);
    if (dt > 0.25e-6f) dt = 0.25e-6f;
    if (dt < 0.08e-6f) dt = 0.08e-6f;
    return dt;
}

const char *concrete_preset_name(ConcretePreset preset) {
    switch (preset) {
        case PRESET_HIGH_CONTRAST: return "High-Contrast (Hard Basalt + Plastic Mortar)";
        case PRESET_HIGH_STRENGTH: return "UHPC High-Strength Silica Concrete";
        default:                   return "Standard C30 Structural Concrete";
    }
}

const char *concrete_load_mode_name(ConcreteLoadMode mode) {
    switch (mode) {
        case LOAD_ACOUSTIC_PULSE: return "Acoustic Pulse (10->100->10 kN Echo)";
        case LOAD_CRUSH_1200KN:   return "Progressive Crush (10->1200 kN)";
        default:                  return "Top Press Ramp (10->100 kN)";
    }
}

const char *concrete_vis_mode_name(ConcreteVisMode mode) {
    switch (mode) {
        case VIS_PHASE_WAVE:    return "2: Phase (Gravel/Sand/Cement) + Wave";
        case VIS_SHEAR_PLASTIC: return "3: Shear Stress & Plastic Yield";
        case VIS_DAMAGE_CRACKS: return "4: ITZ Micro-Cracks & Bond Damage";
        case VIS_PARTICLE_VEL:  return "5: Particle Velocity (Bounce Wave)";
        default:                return "1: Acoustic Pressure Wave (MPa)";
    }
}

const char *concrete_solver_name(ConcreteSolverMode solver) {
    switch (solver) {
        case CONCRETE_SOLVER_MLA_QUANT:  return "mla_quant";
        case CONCRETE_SOLVER_ENGRAM_NSA: return "engram_nsa";
        default:                         return "exact";
    }
}
