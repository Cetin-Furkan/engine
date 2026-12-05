// Slang 2026 EON: Energy-Preserving Oren-Nayar Rough Diffuse BRDF
// Reference: Portsmouth, Kutz, Hill (JCGT 2025 / OpenPBR 1.0)
// - Compact 4-float EonSurfaceCache (af + pre-scaled rho_ms_pi) minimizes VGPR pressure
//   across multi-light loops while preserving exact White Furnace unity (~1.0000).

static const float k_eon_pi     = 3.14159265359;
static const float k_eon_inv_pi = 0.31830988618;
static const float k_eon_c1     = 0.28779340924; // 0.5 - 2 / (3 * pi)
static const float k_eon_c2     = 0.07249677287; // 2/3 - 28 / (15 * pi)

float brdf_eon_g_poly(float mu) {
    float u = saturate(1.0 - mu);
    return u * (0.0571085289 + u * (0.491881867 + u * (-0.332181442 + u * 0.0714429953)));
}

float brdf_eon_dir_albedo(float mu, float r) {
    float af = rcp(1.0 + k_eon_c1 * r);
    return saturate(af * (1.0 + r * brdf_eon_g_poly(mu)));
}

// Compact 4-float per-fragment EON cache (reuses caller's ndv & rgh -> half the VGPRs!)
struct EonSurfaceCache {
    float  af;
    float3 rho_ms_pi; // rho_ms * (k_eon_inv_pi * (1 - e_v) / (1 - e_avg))
};

EonSurfaceCache brdf_eon_prepare(float3 albedo, float ndv, float rgh) {
    EonSurfaceCache ec;
    float  r     = saturate(rgh);
    float  mu_v  = clamp(ndv, 1.0e-4, 1.0);
    float  af    = rcp(1.0 + k_eon_c1 * r);
    float  e_v   = saturate(af * (1.0 + r * brdf_eon_g_poly(mu_v)));
    float  e_avg = saturate(af * (1.0 + k_eon_c2 * r));
    float3 rho   = clamp(albedo, float3(0.0), float3(0.999));
    float3 rho_ms = (rho * rho * e_avg) * rcp(max(float3(1.0) - rho * (1.0 - e_avg), float3(1.0e-4)));
    float  ms_sc  = k_eon_inv_pi * max(1.0 - e_v, 0.0) * rcp(max(1.0 - e_avg, 1.0e-4));

    ec.af        = af;
    ec.rho_ms_pi = rho_ms * ms_sc;
    return ec;
}

float3 brdf_eval_eon_diffuse_cached(EonSurfaceCache ec, float3 albedo, float3 V, float3 L, float ndv, float ndl, float rgh) {
    if (rgh <= 1.0e-3) {
        return albedo * k_eon_inv_pi;
    }
    float  r    = saturate(rgh);
    float  mu_v = clamp(ndv, 1.0e-4, 1.0);
    float  mu_l = clamp(ndl, 1.0e-4, 1.0);
    float  s    = dot(L, V) - mu_l * mu_v;
    float  t    = (s > 0.0) ? max(mu_l, mu_v) : 1.0;
    float3 f_ss = albedo * (k_eon_inv_pi * ec.af * (1.0 + r * (s * rcp(max(t, 1.0e-4)))));
    float  e_l  = saturate(ec.af * (1.0 + r * brdf_eon_g_poly(mu_l)));
    float3 f_ms = ec.rho_ms_pi * max(1.0 - e_l, 0.0);
    return max(f_ss + f_ms, float3(0.0));
}

float3 brdf_eon_ibl_weight(float3 albedo, float ndv, float rgh) {
    float r = saturate(rgh);
    if (r <= 1.0e-3) {
        return max(albedo, float3(0.0));
    }
    float  mu_v   = clamp(ndv, 1.0e-4, 1.0);
    float  af     = rcp(1.0 + k_eon_c1 * r);
    float  e_v    = saturate(af * (1.0 + r * brdf_eon_g_poly(mu_v)));
    float  e_avg  = saturate(af * (1.0 + k_eon_c2 * r));
    float3 rho    = clamp(albedo, float3(0.0), float3(0.999));
    float3 rho_ms = (rho * rho * e_avg) * rcp(max(float3(1.0) - rho * (1.0 - e_avg), float3(1.0e-4)));
    return max(rho * e_v + rho_ms * max(1.0 - e_v, 0.0), float3(0.0));
}

float3 brdf_eval_eon_diffuse(float3 albedo, float3 N, float3 V, float3 L, float ndv, float ndl, float rgh) {
    EonSurfaceCache ec = brdf_eon_prepare(albedo, ndv, rgh);
    return brdf_eval_eon_diffuse_cached(ec, albedo, V, L, ndv, ndl, rgh);
}
