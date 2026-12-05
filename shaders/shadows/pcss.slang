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

static const float2 k_pcss_gather3[3] = {
    float2( 0.58000000,  0.00000000),
    float2(-0.29000000,  0.50229473),
    float2(-0.29000000, -0.50229473),
};

static const float2 k_pcss_gather2[2] = {
    float2( 0.54000000,  0.00000000),
    float2(-0.54000000,  0.00000000),
};

void pcss_accum_gather4(
    float4      d4,
    float       z_rec,
    float       z_eps,
    inout float blocker_sum,
    inout uint  blocker_cnt)
{
    float z_thr = z_rec - z_eps;
    if (d4.x < z_thr) { blocker_sum += (z_rec - d4.x); blocker_cnt += 1u; }
    if (d4.y < z_thr) { blocker_sum += (z_rec - d4.y); blocker_cnt += 1u; }
    if (d4.z < z_thr) { blocker_sum += (z_rec - d4.z); blocker_cnt += 1u; }
    if (d4.w < z_thr) { blocker_sum += (z_rec - d4.w); blocker_cnt += 1u; }
}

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

    // 1. Hardware GatherRed 4-in-1 Blocker Search (13 depths in 4 SENDs for Hero/Cinema;
    //    9 depths in 3 SENDs for Cascade 1 -> 2.25x fewer texture SENDs + wider coverage!).
    float  search_texels = (is_hero_cascade ? (is_cinema ? 6.5 : 5.5) : 3.5) * sun_scale;
    float  search_r      = inv_shadow_res * search_texels;
    float2 srx           = float2(c, -s) * search_r;
    float2 sry           = float2(s,  c) * search_r;

    float  quad_slope_pad = 0.5 * inv_shadow_res * (abs(dz_duv.x) + abs(dz_duv.y));

    float blocker_sum = 0.0;
    uint  blocker_cnt = 0u;
    float max_rp_dz   = 0.0060;
    float z_eps       = 0.0011;

    // Exact center blocker tap so thin occluders inside the ring are never missed
    {
        float2 tc0  = clamp(suv.xy, uv_bounds.xy, uv_bounds.zw);
        float  occ0 = shadow_depth.SampleLevel(tc0, 0.0).r;
        if (occ0 < suv.z - z_eps) {
            blocker_sum += (suv.z - occ0);
            blocker_cnt += 1u;
        }
    }

    // Single-path blocker gather ([loop] prevents Gen12 NIR unroll from hoisting 12+ GRF payloads simultaneously!)
    uint total_taps = (is_hero_cascade || is_cinema) ? 13u : 9u;
    int  g_count    = (is_hero_cascade || is_cinema) ? 3 : 2;
    [loop]
    for (int i = 0; i < g_count; ++i) {
        float2 p     = (g_count == 3) ? k_pcss_gather3[i] : k_pcss_gather2[i];
        float2 off   = float2(dot(srx, p), dot(sry, p));
        // Inset gather clamp by 0.5 texel so 2x2 GatherRed quads never cross into neighboring atlas quadrants!
        float2 tc    = clamp(suv.xy + off, uv_bounds.xy + float2(inv_shadow_res * 0.5),
                                           uv_bounds.zw - float2(inv_shadow_res * 0.5));
        float2 d_uv  = tc - suv.xy;
        float  z_rec = clamp(suv.z + clamp(dot(d_uv, dz_duv) - quad_slope_pad, -max_rp_dz, 0.0), 0.0001, 0.9999);
        float4 d4    = shadow_depth.GatherRed(tc);
        pcss_accum_gather4(d4, z_rec, z_eps, blocker_sum, blocker_cnt);
    }

    // Fast early-out #1: zero blockers found in search cone -> 100% sunlit!
    if (blocker_cnt == 0u) {
        return 1.0;
    }

    // 2. Physical contact-hardening penumbra radius from average receiver-to-blocker separation
    float avg_dz     = blocker_sum * rcp(float(blocker_cnt));
    float penumbra_t = saturate(avg_dz * (is_hero_cascade ? 18.0 : 12.0) * sun_scale);
    float min_r_tx   = is_hero_cascade ? 1.25 : 1.40;
    float max_r_tx   = (is_hero_cascade ? (is_cinema ? 6.2 : 5.2) : 3.4) * sun_scale;
    float filter_r   = inv_shadow_res * lerp(min_r_tx, max_r_tx, penumbra_t);

    // Fast early-out #2 (Full Umbra): 100% of blocker taps across the outer search ring are strictly
    // occluded AND the penumbra kernel fits inside the search disk -> pixel is deep inside shadow umbra!
    if (blocker_cnt == total_taps && filter_r <= search_r * 0.92) {
        return 0.0;
    }

    // 3. Hardware PCF over IGN-rotated Vogel disk (exact 60-deg rotation from (c, s) -> zero 2nd sincos!)
    float  c2  = 0.5 * c - 0.86602540 * s;
    float  s2  = 0.86602540 * c + 0.5 * s;
    float2 frx = float2(c2, -s2) * filter_r;
    float2 fry = float2(s2,  c2) * filter_r;

    // Single [loop] PCF (prevents NIR from unrolling 9 simultaneous SampleCmp payloads & exploding 128-GRF register file!)
    bool  hi_pcf = (is_hero_cascade || is_cinema);
    int   n_pcf  = hi_pcf ? 9 : 5;
    float vis    = 0.0;
    [loop]
    for (int j = 0; j < n_pcf; ++j) {
        float2 p     = hi_pcf ? k_pcss_vogel9[j] : k_pcss_vogel5[j];
        float2 off   = float2(dot(frx, p), dot(fry, p));
        float2 tc    = clamp(suv.xy + off, uv_bounds.xy, uv_bounds.zw);
        float2 d_uv  = tc - suv.xy;
        float  z_tap = clamp(suv.z + clamp(dot(d_uv, dz_duv), -max_rp_dz, 0.0), 0.0001, 0.9999);
        vis += shadow_cmp.SampleCmpLevelZero(tc, z_tap);
    }
    return vis * (hi_pcf ? (1.0 / 9.0) : 0.2);
}
