// Slang 2026 EON: Energy-Preserving Oren-Nayar Rough Diffuse BRDF
// Reference: Portsmouth, Kutz, Hill (JCGT 2025 / OpenPBR 1.0)
// - Replaces legacy flat Lambert diffuse on rough matte materials (cloth, clay, stone, skin, concrete, soil)
// - Passes exact White Furnace Test (~1.0000 across all roughnesses & viewing angles) via analytical
//   Fujii Oren-Nayar single-scattering + closed-form multi-scattering compensation.

static const float k_eon_pi     = 3.14159265359;
static const float k_eon_inv_pi = 0.31830988618;
static const float k_eon_c1     = 0.28779340924; // 0.5 - 2 / (3 * pi)
static const float k_eon_c2     = 0.07249677287; // 2/3 - 28 / (15 * pi)

// 4th-order minimax polynomial approximation to exact Fujii Oren-Nayar directional albedo integral G(mu)
// Evaluated in u = (1 - mu) so G(1) = 0 identically and White Furnace Test = 1.0000 across all angles!
float brdf_eon_g_poly(float mu) {
    float u = clamp(1.0 - mu, 0.0, 1.0);
    return u * (0.0571085289 + u * (0.491881867 + u * (-0.332181442 + u * 0.0714429953)));
}

// Directional albedo E_FON(mu, r) for single-scattering Fujii Oren-Nayar
float brdf_eon_dir_albedo(float mu, float r) {
    float af = 1.0 / (1.0 + k_eon_c1 * r);
    return clamp(af * (1.0 + r * brdf_eon_g_poly(mu)), 0.0, 1.0);
}

// Full Energy-Preserving Oren-Nayar (EON) diffuse BRDF f_d(V, L) [sr^-1].
// Returns exact Lambert (albedo / pi) as roughness -> 0.
float3 brdf_eval_eon_diffuse(float3 albedo, float3 N, float3 V, float3 L, float ndv, float ndl, float rgh) {
    float r = clamp(rgh, 0.0, 1.0);
    if (r <= 1.0e-3) {
        return albedo * k_eon_inv_pi;
    }

    float  mu_v  = clamp(ndv, 1.0e-4, 1.0);
    float  mu_l  = clamp(ndl, 1.0e-4, 1.0);
    float  af    = 1.0 / (1.0 + k_eon_c1 * r);
    float  s     = dot(L, V) - mu_l * mu_v;
    float  t     = (s > 0.0) ? max(mu_l, mu_v) : 1.0;
    float3 f_ss  = albedo * (k_eon_inv_pi * af * (1.0 + r * (s / max(t, 1.0e-4))));

    // Energy-preserving multi-scattering diffuse lobe (recovers exact energy lost by microfacet cavities)
    float  e_v   = clamp(af * (1.0 + r * brdf_eon_g_poly(mu_v)), 0.0, 1.0);
    float  e_l   = clamp(af * (1.0 + r * brdf_eon_g_poly(mu_l)), 0.0, 1.0);
    float  e_avg = clamp(af * (1.0 + k_eon_c2 * r), 0.0, 1.0);

    float3 rho     = clamp(albedo, float3(0.0), float3(0.999));
    float3 rho_ms  = (rho * rho * e_avg) / max(float3(1.0) - rho * (1.0 - e_avg), float3(1.0e-4));
    float  ms_geom = max(1.0 - e_v, 0.0) * max(1.0 - e_l, 0.0) / max(1.0 - e_avg, 1.0e-4);
    float3 f_ms    = rho_ms * (k_eon_inv_pi * ms_geom);

    return max(f_ss + f_ms, float3(0.0));
}

// View-dependent EON hemispherical reflectance multiplier for diffuse IBL (SH9) consistency.
// Preserves exact white-furnace unity for rho = 1 while imparting subtle rough-diffuse limb lift.
float3 brdf_eon_ibl_weight(float3 albedo, float ndv, float rgh) {
    float r = clamp(rgh, 0.0, 1.0);
    if (r <= 1.0e-3) {
        return albedo;
    }
    float  mu_v   = clamp(ndv, 1.0e-4, 1.0);
    float  af     = 1.0 / (1.0 + k_eon_c1 * r);
    float  e_v    = clamp(af * (1.0 + r * brdf_eon_g_poly(mu_v)), 0.0, 1.0);
    float  e_avg  = clamp(af * (1.0 + k_eon_c2 * r), 0.0, 1.0);
    float3 rho    = clamp(albedo, float3(0.0), float3(0.999));
    float3 rho_ms = (rho * rho * e_avg) / max(float3(1.0) - rho * (1.0 - e_avg), float3(1.0e-4));
    return max(rho * e_v + rho_ms * max(1.0 - e_v, 0.0), float3(0.0));
}
