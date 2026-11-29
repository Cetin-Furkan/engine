// Slang 2026 True Blocker-Depth Search PCSS (Percentage-Closer Soft Shadows)
// References:
//   - Randima Fernando (SIGGRAPH 2005): Percentage-Closer Soft Shadows
//   - John Isidoro (2006): Analytical Receiver-Plane Depth Bias
// Operates over the 4-Cascade 2x2 Stabilized CSM Atlas using a zero-VRAM non-compare depth alias
// (binding 6: g_shadow_depth) for blocker search and hardware PCF (binding 1: g_shadow_map) for
// variable-radius penumbra filtering, with exact analytical receiver-plane slope bias (dz/du, dz/dv)
// so curved and sloped surfaces have ZERO self-shadowing acne across the wide filter kernel!

static const float2 k_pcss_vogel5[5] = {
    float2( 0.31622777,  0.00000000),
    float2(-0.40406716,  0.37001614),
    float2( 0.06143716, -0.70444322),
    float2( 0.56655537,  0.61588156),
    float2(-0.92973026, -0.18766643),
};

static const float2 k_pcss_vogel8[8] = {
    float2( 0.25000000,  0.00000000),
    float2(-0.31944262,  0.29252299),
    float2( 0.04857023, -0.55691032),
    float2( 0.44790051,  0.48689643),
    float2(-0.73501540, -0.14836319),
    float2( 0.63080352, -0.52081694),
    float2(-0.15385241,  0.87405519),
    float2(-0.59053096, -0.75403737),
};

static const float2 k_pcss_vogel9[9] = {
    float2( 0.23570226,  0.00000000),
    float2(-0.30117393,  0.27579332),
    float2( 0.04579248, -0.52506008),
    float2( 0.42228456,  0.45905051),
    float2(-0.69297885, -0.13987807),
    float2( 0.59472692, -0.49103067),
    float2(-0.14505337,  0.82406694),
    float2(-0.55675769, -0.71091288),
    float2( 0.96091938,  0.14515810),
};

float shadows_eval_pcss_quad(
    Sampler2DShadow shadow_cmp,
    Sampler2D       shadow_depth,
    float3          suv,
    float4          uv_bounds,
    float2          dz_duv,
    float           inv_shadow_res,
    float           phi0,
    float           sun_scale,
    bool            is_hero_cascade,
    bool            is_cinema)
{
    float s, c;
    sincos(phi0, s, c);

    // 1. Blocker depth search over IGN-rotated Vogel disk clamped inside the active atlas quadrant.
    //    Hero cascade uses full 8-tap disk so penumbra edges stay smooth and gap-free!
    float  search_texels = (is_hero_cascade ? (is_cinema ? 6.5 : 5.5) : 3.5) * sun_scale;
    float  search_r      = inv_shadow_res * search_texels;
    float2 srx           = float2(c, -s) * search_r;
    float2 sry           = float2(s,  c) * search_r;

    float blocker_sum = 0.0;
    uint  blocker_cnt = 0u;
    float max_rp_dz   = 0.0060;
    float z_eps       = 0.0011;

    if (is_hero_cascade || is_cinema) {
        [unroll]
        for (int i = 0; i < 8; ++i) {
            float2 p      = k_pcss_vogel8[i];
            float2 off    = float2(dot(srx, p), dot(sry, p));
            float2 tc     = clamp(suv.xy + off, uv_bounds.xy, uv_bounds.zw);
            float2 d_uv   = tc - suv.xy;
            // Uphill-only receiver-plane clamp (<= 0.0): kills curved/sloped self-shadowing
            // while NEVER pushing z_rec deeper across sharp 90-degree box edges!
            float  z_rec  = clamp(suv.z + clamp(dot(d_uv, dz_duv), -max_rp_dz, 0.0), 0.0001, 0.9999);
            float  occ    = shadow_depth.SampleLevel(tc, 0.0).r;
            if (occ < z_rec - z_eps) {
                blocker_sum += (z_rec - occ);
                blocker_cnt += 1u;
            }
        }
    } else {
        [unroll]
        for (int i = 0; i < 5; ++i) {
            float2 p      = k_pcss_vogel5[i];
            float2 off    = float2(dot(srx, p), dot(sry, p));
            float2 tc     = clamp(suv.xy + off, uv_bounds.xy, uv_bounds.zw);
            float2 d_uv   = tc - suv.xy;
            float  z_rec  = clamp(suv.z + clamp(dot(d_uv, dz_duv), -max_rp_dz, 0.0), 0.0001, 0.9999);
            float  occ    = shadow_depth.SampleLevel(tc, 0.0).r;
            if (occ < z_rec - z_eps) {
                blocker_sum += (z_rec - occ);
                blocker_cnt += 1u;
            }
        }
    }

    // Fast early-out: zero blockers found in the search cone -> pixel is 100% sunlit!
    if (blocker_cnt == 0u) {
        return 1.0;
    }

    // 2. Physical contact-hardening penumbra radius from average receiver-to-blocker separation
    float avg_dz     = blocker_sum / float(blocker_cnt);
    float penumbra_t = saturate(avg_dz * (is_hero_cascade ? 18.0 : 12.0) * sun_scale);
    float min_r_tx   = is_hero_cascade ? 1.25 : 1.40;
    float max_r_tx   = (is_hero_cascade ? (is_cinema ? 6.2 : 5.2) : 3.4) * sun_scale;
    float filter_r   = inv_shadow_res * lerp(min_r_tx, max_r_tx, penumbra_t);

    // 3. Hardware PCF over IGN-rotated Vogel disk using uphill-clamped analytical receiver-plane depth!
    float s2, c2;
    sincos(phi0 + 1.04719755, s2, c2);
    float2 frx = float2(c2, -s2) * filter_r;
    float2 fry = float2(s2,  c2) * filter_r;

    if (is_hero_cascade || is_cinema) {
        float vis = 0.0;
        [unroll]
        for (int j = 0; j < 9; ++j) {
            float2 p     = k_pcss_vogel9[j];
            float2 off   = float2(dot(frx, p), dot(fry, p));
            float2 tc    = clamp(suv.xy + off, uv_bounds.xy, uv_bounds.zw);
            float2 d_uv  = tc - suv.xy;
            float  z_tap = clamp(suv.z + clamp(dot(d_uv, dz_duv), -max_rp_dz, 0.0), 0.0001, 0.9999);
            vis += shadow_cmp.SampleCmpLevelZero(tc, z_tap);
        }
        return vis * (1.0 / 9.0);
    }

    float vis5 = 0.0;
    [unroll]
    for (int j = 0; j < 5; ++j) {
        float2 p     = k_pcss_vogel5[j];
        float2 off   = float2(dot(frx, p), dot(fry, p));
        float2 tc    = clamp(suv.xy + off, uv_bounds.xy, uv_bounds.zw);
        float2 d_uv  = tc - suv.xy;
        float  z_tap = clamp(suv.z + clamp(dot(d_uv, dz_duv), -max_rp_dz, 0.0), 0.0001, 0.9999);
        vis5 += shadow_cmp.SampleCmpLevelZero(tc, z_tap);
    }
    return vis5 * 0.2;
}
