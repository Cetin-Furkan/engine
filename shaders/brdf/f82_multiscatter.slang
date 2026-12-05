// Slang 2026 OpenPBR F82-Tint Conductor Fresnel + Exact Multi-Scatter Direct & Indirect GGX Compensation
// References:
//   - Hoffman (2019) / OpenPBR 1.0: F82-Tint artistic & physical metallic grazing dip
//   - Turquin (2019) / Fdez-Aguera (2019): Exact multi-scattering microfacet energy compensation
//     using the already-bound split-sum GGX BRDF integration LUT (zero extra texture memory!).

// Precompute per-fragment Hoffman F82 conductor dip coefficient once outside light loops
float3 brdf_f82_prepare_coeff(float3 f0, float metallic) {
    if (metallic <= 1.0e-3) {
        return float3(0.0);
    }
    static const float k_cos_bar_om5 = 0.462664366;
    static const float k_inv_denom   = 17.65138457; // 1.0 / ((1/7) * (6/7)^6)
    float3 f82_metal = clamp(f0 * 0.72 + float3(0.28), float3(0.0), float3(1.0));
    float3 f82_tint  = lerp(float3(1.0), f82_metal, saturate(metallic));
    float3 f_bar     = f0 + (float3(1.0) - f0) * k_cos_bar_om5;
    return (f_bar - f_bar * f82_tint) * k_inv_denom;
}

// Branchless exact OpenPBR F82-Tint Fresnel using precomputed f82_coeff (1 FMA over Schlick!)
float3 brdf_fresnel_f82_fast(float cos_theta, float3 f0, float3 f82_coeff) {
    float  u   = saturate(cos_theta);
    float  om  = 1.0 - u;
    float  om2 = om * om;
    float  om5 = om2 * om2 * om;
    float3 f_s = f0 + (float3(1.0) - f0) * om5;
    return saturate(f_s - f82_coeff * (u * om5 * om));
}

// OpenPBR F82-Tint Fresnel:
//   - For dielectrics (metallic == 0), reduces identically to exact Schlick Fresnel.
//   - For conductors (metallic > 0), reproduces the physical ~82-degree metallic grazing dip
//     seen on real gold, copper, aluminum, and steel before rising to 1.0 at 90 degrees.
float3 brdf_fresnel_f82(float cos_theta, float3 f0, float metallic) {
    return brdf_fresnel_f82_fast(cos_theta, f0, brdf_f82_prepare_coeff(f0, metallic));
}

// Exact Turquin (2019) direct-light Multi-Scatter GGX energy compensation factor from split-sum BRDF LUT.
// Restores 100% of lost microfacet multiple-bounce radiance on rough metals and rough glossy dielectrics!
float3 brdf_ggx_multiscatter_comp(float3 f0, float2 dfg) {
    float ess = clamp(dfg.x + dfg.y, 0.05, 1.0);
    float ems = max(1.0 - ess, 0.0);
    return float3(1.0) + f0 * (ems / ess);
}

// Exact Fdez-Aguera (2019) multi-scattering specular reflectance weight for IBL & SSR compositing
// (separates directional-albedo weighting from environment radiance so SSR + IBL share identical physics!).
void brdf_ggx_ibl_weights(
    float3     f0,
    float2     dfg,
    out float3 out_spec_weight,
    out float3 out_kD_energy)
{
    float3 fss_ess = f0 * dfg.x + float3(dfg.y);
    float  ess     = clamp(dfg.x + dfg.y, 0.0, 1.0);
    float  ems     = max(1.0 - ess, 0.0);
    float3 favg    = f0 + (float3(1.0) - f0) * (1.0 / 21.0);
    float3 fms     = (fss_ess * favg) / max(float3(1.0) - ems * favg, float3(1.0e-4));
    float3 edss    = fss_ess + fms * ems;
    out_spec_weight = max(edss, float3(0.0));
    out_kD_energy   = clamp(float3(1.0) - edss, float3(0.0), float3(1.0));
}
