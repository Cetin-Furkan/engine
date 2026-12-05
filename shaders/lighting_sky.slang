// Shared Slang 2026 Physical Atmospheric Sky, Octahedral Environment Codec,
// L2 Spherical Harmonics (SH9) Diffuse IBL & Fdez-Aguera Multi-Scattering Specular IBL.

static const float k_sky_pi = 3.14159265359;

// Equal-area octahedral sphere <-> [0, 1]^2 UV codec (matches C23 lighting_oct_env_encode/decode)
float2 lighting_oct_env_encode(float3 dir) {
    float len = length(dir);
    if (len < 1.0e-8) {
        return float2(0.5, 0.5);
    }
    float3 n = dir / len;
    float  inv_l1 = 1.0 / (abs(n.x) + abs(n.y) + abs(n.z));
    float2 e = n.xy * inv_l1;
    if (n.z < 0.0) {
        float2 s = float2(e.x >= 0.0 ? 1.0 : -1.0, e.y >= 0.0 ? 1.0 : -1.0);
        e = (float2(1.0) - abs(e.yx)) * s;
    }
    return clamp(e * 0.5 + float2(0.5), float2(0.0), float2(1.0));
}

float3 lighting_oct_env_decode(float2 uv, out float out_p_len) {
    float2 e = uv * 2.0 - float2(1.0);
    float  z = 1.0 - abs(e.x) - abs(e.y);
    float2 xy = e;
    if (z < 0.0) {
        float2 s = float2(e.x >= 0.0 ? 1.0 : -1.0, e.y >= 0.0 ? 1.0 : -1.0);
        xy = (float2(1.0) - abs(e.yx)) * s;
    }
    float3 p = float3(xy.x, xy.y, z);
    out_p_len = max(length(p), 1.0e-6);
    return p / out_p_len;
}

// Upper-hemisphere Rayleigh + Mie + Ozone Single-Scattering Atmospheric Sky (non-recursive).
float3 lighting_eval_sky_upper(float3 rd, float3 sun, float turb, bool with_sun_disc) {
    // Physical scattering coefficients (km^-1 scaled for crisp earth-like atmosphere)
    const float3 beta_r  = float3(5.8e-3, 13.5e-3, 33.1e-3);
    const float3 beta_o3 = float3(0.65e-3, 1.88e-3, 0.085e-3);
    const float  beta_m  = 2.6e-3 * (0.45 + 0.35 * turb);

    // Curved-atmosphere optical airmass (Kasten-Young formula with elevation angle in degrees)
    float mu_v = clamp(rd.z, 0.008, 1.0);
    float mu_s = clamp(sun.z, -0.08, 1.0);

    float el_v = asin(mu_v) * 57.29578;
    float m_v  = 1.0 / (mu_v + 0.15 * pow(el_v + 3.885, -1.253));
    float ms_c = max(mu_s, 0.012);
    float el_s = asin(ms_c) * 57.29578;
    float m_s  = 1.0 / (ms_c + 0.15 * pow(el_s + 3.885, -1.253));

    // Optical depth along view (scale heights: H_R = 8 km, H_M = 1.2 km)
    float  od_r_v  = 8.0 * m_v;
    float  od_m_v  = 1.4 * m_v;
    float  od_r_s  = 8.0 * m_s;
    float  od_m_s  = 1.4 * m_s;

    float3 tau_v   = beta_r * od_r_v + beta_o3 * (od_r_v * 0.55) + float3(beta_m * 1.11 * od_m_v);
    float3 tau_s   = beta_r * od_r_s + beta_o3 * (od_r_s * 0.55) + float3(beta_m * 1.11 * od_m_s);

    float3 trans_v = exp(-tau_v);
    float3 trans_s = exp(-tau_s);

    // Phase functions: Rayleigh + Cornette-Shanks Mie (g = 0.76)
    float cos_th = dot(rd, sun);
    float ph_r   = (3.0 / (16.0 * k_sky_pi)) * (1.0 + cos_th * cos_th);
    const float g  = 0.76;
    const float g2 = g * g;
    float denom_m  = pow(max(1.0 + g2 - 2.0 * g * cos_th, 1.0e-4), 1.5);
    float ph_m     = (3.0 / (8.0 * k_sky_pi)) * ((1.0 - g2) * (1.0 + cos_th * cos_th)) / ((2.0 + g2) * denom_m);

    // Analytic in-scattered integral over view optical depth
    float3 scatter_r = beta_r * ph_r * (1.0 - trans_v) / max(beta_r + float3(beta_m), float3(1.0e-4));
    float3 scatter_m = float3(beta_m) * ph_m * (1.0 - exp(-beta_m * 1.11 * od_m_v)) / max(beta_r * 0.5 + float3(beta_m), float3(1.0e-4));

    float  day_vis = smoothstep(-0.08, 0.08, sun.z);
    float3 sun_rad = float3(13.5, 12.8, 11.8) * day_vis;
    float3 sky     = (scatter_r + scatter_m * 0.85) * trans_s * sun_rad;

    // Multi-scattering isotropic sky lift (prevents cold/black zenith & enriches horizon luminance)
    float3 ms_zenith  = float3(0.085, 0.155, 0.285);
    float3 ms_horizon = lerp(float3(0.32, 0.18, 0.10), float3(0.24, 0.29, 0.36), smoothstep(0.02, 0.38, sun.z));
    float3 ms_col     = lerp(ms_horizon, ms_zenith, pow(mu_v, 0.45));
    sky += ms_col * (0.45 + 0.55 * day_vis);

    // Twilight / pre-dawn deep blue floor when sun dips near horizon
    sky += float3(0.014, 0.022, 0.044) * (1.0 - day_vis);

    // Limb-darkened physical solar disc (only for direct sky backdrop, omitted from IBL mip0 to prevent fireflies)
    if (with_sun_disc && sun.z > -0.02) {
        float disc = smoothstep(0.99945, 0.99985, cos_th);
        sky += trans_s * float3(28.0, 24.5, 19.5) * (disc * day_vis);
    }

    return max(sky, float3(0.0));
}

// Physical Rayleigh + Mie + Ozone Single-Scattering Atmospheric Sky (Z-up world space).
// Smoothly transitions from zenith daylight -> golden hour -> sunset twilight at any sun elevation.
float3 lighting_eval_physical_sky(float3 world_dir, float3 sun_dir_in, float turbidity, bool with_sun_disc) {
    float3 rd   = normalize(world_dir);
    float3 sun  = normalize(sun_dir_in);
    float  turb = clamp(turbidity, 1.0, 8.0);

    // Lower hemisphere: smooth horizon-continuous illuminated ground bounce reflecting sky & sun
    if (rd.z < 0.0) {
        float  sun_up   = clamp(sun.z, 0.0, 1.0);
        float  nadir_t  = smoothstep(0.0, 0.42, -rd.z);
        float3 horiz_rd = normalize(float3(rd.x, rd.y, 0.008));
        float3 horiz_c  = lighting_eval_sky_upper(horiz_rd, sun, turb, false);
        float3 ground_c = lerp(float3(0.055, 0.062, 0.078), float3(0.145, 0.165, 0.205), pow(sun_up, 0.45));
        float  sun_bnc  = pow(max(dot(float3(rd.x, rd.y, 0.0), float3(sun.x, sun.y, 0.0)), 0.0), 2.0) * sun_up;
        ground_c += float3(0.12, 0.10, 0.08) * sun_bnc;
        return lerp(horiz_c, ground_c, nadir_t);
    }

    return lighting_eval_sky_upper(rd, sun, turb, with_sun_disc);
}

// L2 Spherical Harmonics (9 bands, pre-multiplied by cosine-lobe A_l / pi) diffuse irradiance evaluation
float3 lighting_eval_sh9(uint64_t sh_bda, float3 n_in) {
    if (sh_bda == 0ull) {
        return float3(0.0);
    }
    float3 n = normalize(n_in);
    float4 *sh = (float4 *)sh_bda;

    // Real spherical harmonic basis constants (Z-up standard orthonormal basis)
    float3 res = sh[0].rgb * 0.282094792;
    res += sh[1].rgb * (0.488602512 * n.y);
    res += sh[2].rgb * (0.488602512 * n.z);
    res += sh[3].rgb * (0.488602512 * n.x);
    res += sh[4].rgb * (1.092548431 * n.x * n.y);
    res += sh[5].rgb * (1.092548431 * n.y * n.z);
    res += sh[6].rgb * (0.315391565 * (3.0 * n.z * n.z - 1.0));
    res += sh[7].rgb * (1.092548431 * n.x * n.z);
    res += sh[8].rgb * (0.546274215 * (n.x * n.x - n.y * n.y));
    return max(res, float3(0.0));
}

// Fdez-Aguera (2019) Energy-Conserving Multi-Scattering Specular IBL over Octahedral Mip Chain
float3 lighting_eval_ibl_specular(
    Sampler2D ibl_env,
    Sampler2D brdf_lut,
    float3    refl_world,
    float     ndv,
    float     roughness,
    float3    f0,
    uint      mip_count,
    float     spec_occ,
    float     ibl_intensity)
{
    float  max_mip = max(float(mip_count) - 1.0, 0.0);
    // Perceptual roughness-to-mip curve matching quadratic GGX lobe growth
    float  lod     = clamp(roughness * (1.25 - 0.25 * roughness) * max_mip, 0.0, max_mip);
    float2 env_uv  = lighting_oct_env_encode(refl_world);
    float3 env_rad = ibl_env.SampleLevel(env_uv, lod).rgb * ibl_intensity;

    float2 brdf    = brdf_lut.SampleLevel(float2(clamp(ndv, 0.004, 0.996), clamp(roughness, 0.004, 0.996)), 0.0).rg;
    float3 FssEss  = f0 * brdf.x + float3(brdf.y);
    float  Ess     = clamp(brdf.x + brdf.y, 0.0, 1.0);
    float  Ems     = max(1.0 - Ess, 0.0);
    float3 Favg    = f0 + (float3(1.0) - f0) * (1.0 / 21.0);
    float3 Fms     = (FssEss * Favg) / max(float3(1.0) - Ems * Favg, float3(1.0e-4));
    return max(env_rad * (FssEss + Fms * Ems) * spec_occ, float3(0.0));
}
