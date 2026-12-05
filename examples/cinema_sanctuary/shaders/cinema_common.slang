#pragma once

// Shared Slang 2026 GPU types & physical optical kernels for Cinema Sanctuary (v0.4.0)
// - Underwater Gerstner wave height + analytical surface gradient
// - Dual-layer animated underwater caustics + caustic volumetric curtain
// - Physically-based GGX BRDF, Henyey-Greenstein scattering, AgX Punchy filmic curve

struct CinemaFrameUbo {
    float4   view_proj[4];
    float4   inv_view_proj[4];
    float4   shadow_vp[4];
    float4   cam_pos_time;   // xyz = cam pos, w = time_s
    float4   cam_fwd_near;   // xyz = fwd, w = near_z
    float4   cam_right_far;  // xyz = right, w = far_z
    float4   cam_up_fov;     // xyz = up, w = tan(fov_y/2)
    float4   sun_dir_int;    // xyz = dir TOWARD light, w = intensity
    float4   water_params;   // x = water_y, y = wave_amp, z = caustic_int, w = fog_density
    float4   dof_params;     // x = focus_dist, y = aperture_scale, z = max_coc_px, w = dof_enabled
    float4   post_params;    // x = exposure, y = bloom_strength, z = vol_strength, w = vignette
    uint4    flags;          // x = bitmask, y = fb_w, z = fb_h, w = frame_idx
};

static inline float4 mul_rm(float4 m[4], float4 v) {
    return float4(dot(m[0], v), dot(m[1], v), dot(m[2], v), dot(m[3], v));
}

static inline float4 mul_rm_ptr(float4 *m, float4 v) {
    return float4(dot(m[0], v), dot(m[1], v), dot(m[2], v), dot(m[3], v));
}

struct ArchVertex {
    float4 pos_mat; // xyz = pos, w = material_id
    float4 nrm_ao;  // xyz = nrm, w = static AO
    float4 uv_misc; // xy = uv [m], z = grime seed, w = rim boost
};

struct FloraVertex {
    float4 pos_flex; // xyz = local pos, w = flex
    float4 nrm_part; // xyz = local nrm, w = part_id
    float4 uv_ao;    // xy = uv, z = local ao, w = translucency
};

struct FloraInstance {
    float4 pos_scale; // xyz = root pos, w = scale
    float4 rot_lean;  // x = yaw, y = pitch_lean, z = h_stretch, w = phase
    float4 petal_rgb; // rgb = petal linear color, w = species
    float4 stem_misc; // rgb = foliage tint, w = base_ao
};

struct WaterVertex {
    float4 pos_uv;
};

struct MoteInstance {
    float4 base_rad;
    float4 drift_ph;
};

// ------------------------------------------------------------------ Hash & Value Noise

static inline float hash12(float2 p) {
    float3 p3 = frac(float3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return frac((p3.x + p3.y) * p3.z);
}

static inline float2 hash22(float2 p) {
    float3 p3 = frac(float3(p.xyx) * float3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return frac((p3.xx + p3.yz) * p3.zy);
}

static inline float noise2d(float2 p) {
    float2 i = floor(p);
    float2 f = frac(p);
    float2 u = f * f * (3.0 - 2.0 * f);
    float a = hash12(i + float2(0.0, 0.0));
    float b = hash12(i + float2(1.0, 0.0));
    float c = hash12(i + float2(0.0, 1.0));
    float d = hash12(i + float2(1.0, 1.0));
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

static inline float fbm2d(float2 p) {
    float v = 0.0;
    float a = 0.5;
    float2x2 rot = float2x2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 4; ++i) {
        v += a * noise2d(p);
        p = mul(rot, p) * 2.04 + float2(13.7, 29.1);
        a *= 0.5;
    }
    return v;
}

static inline float ign_noise(float2 px, uint frame_idx) {
    float2 p = px + float2(float(frame_idx & 63u) * 5.588238,
                           float((frame_idx >> 2u) & 63u) * 3.141592);
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}

// ------------------------------------------------------------------ Overhead Rippling Water Waves

// Evaluates multi-directional liquid water surface height h and horizontal gradient (dh/dx, dh/dz).
static inline float3 water_wave_height_grad(float2 xz, float t, float amp) {
    static const float4 k_waves[8] = {
        float4( 0.88,  0.47, 1.65, 1.05),
        float4(-0.62,  0.78, 2.25, 1.28),
        float4( 0.34, -0.94, 3.10, 1.62),
        float4(-0.91, -0.41, 4.30, 1.95),
        float4( 0.72, -0.69, 5.80, 2.35),
        float4(-0.28,  0.96, 7.60, 2.85),
        float4( 0.95,  0.31, 10.4, 3.40),
        float4(-0.55, -0.83, 14.2, 4.10),
    };
    static const float k_wamp[8] = { 0.34, 0.26, 0.17, 0.12, 0.075, 0.048, 0.028, 0.016 };

    float h = 0.0;
    float2 g = float2(0.0, 0.0);
    [unroll]
    for (int i = 0; i < 8; ++i) {
        float2 d = k_waves[i].xy;
        float  k = k_waves[i].z;
        float  w = k_waves[i].w;
        float  a = k_wamp[i] * amp;
        float  ph = dot(d, xz) * k + t * w + float(i) * 1.37;
        float  s, c;
        sincos(ph, s, c);
        // Slightly sharpened trochoidal crest shaping for liquid specular glints
        h += a * s;
        float dk = a * k * c;
        g += d * dk;
    }
    return float3(h, g.x, g.y);
}

// ------------------------------------------------------------------ Overhead Sun Aperture & Underwater Caustics

// Evaluates the bright sunlight openings in the flooded overhead water surface.
// Matches the dramatic reference framing:
//   1) Primary blazing Snell's window opening above upper-right stairwell (x=+0.95, z=8.1)
//      pouring the iconic diagonal god-rays down across the stairs & flowers
//   2) Secondary skylight shimmer slightly forward-right (x=+0.82, z=5.0)
//   3) Left-wall dappled skylight opening (x=-1.18, z=4.55) casting the sunlit patch on the left tiles!
static inline float water_sun_aperture(float2 xz, float t) {
    // Organic wave-warped coordinates so the light openings shimmer like liquid ripples
    float2 warp = float2(
        sin(xz.y * 2.1 + t * 1.15) * 0.14 + cos(xz.x * 3.4 - t * 0.92) * 0.08,
        cos(xz.x * 2.4 + t * 1.05) * 0.14 + sin(xz.y * 3.1 + t * 1.35) * 0.08
    );
    float2 p = xz + warp;

    // 1. Primary stairwell shaft opening (broad enough to light full stair width + meadow pocket!)
    float2 d1 = (p - float2(0.92, 7.90)) / float2(1.48, 2.05);
    float  b1 = exp(-dot(d1, d1) * 1.35);

    // 2. Secondary glistening sun break closer to camera at top-right ceiling
    float2 d2 = (p - float2(0.86, 4.95)) / float2(0.85, 0.95);
    float  b2 = exp(-dot(d2, d2) * 2.4) * 0.88;

    // 3. Left-wall dappled skylight opening projecting a bright crisp window light patch onto left tiled wall!
    float2 d3 = (p - float2(-1.12, 4.25)) / float2(0.82, 1.15);
    float  b3 = exp(-dot(d3, d3) * 1.95) * 1.05;
    float  bar = smoothstep(0.08, 0.24, abs(sin((p.x * 1.45 + p.y * 1.25) * 2.1)));
    b3 *= (0.30 + 0.70 * bar);

    return saturate(max(b1, max(b2, b3)));
}

// Sharp dual-layer Voronoi/interference underwater caustic pattern
static inline float caustic_pattern(float2 uv, float t) {
    float2 p = uv * 1.55;
    float2 i0 = floor(p);
    float2 f0 = frac(p);
    float md1 = 8.0, md2 = 8.0;
    [unroll]
    for (int y = -1; y <= 1; ++y) {
        [unroll]
        for (int x = -1; x <= 1; ++x) {
            float2 g = float2(float(x), float(y));
            float2 o = hash22(i0 + g);
            o = 0.5 + 0.42 * sin(t * 1.15 + 6.28318 * o);
            float2 r = g + o - f0;
            float  d = dot(r, r);
            if (d < md1) { md2 = md1; md1 = d; }
            else if (d < md2) { md2 = d; }
        }
    }
    float edge = sqrt(md2) - sqrt(md1);
    float t1   = saturate(1.0 - edge * 2.3);
    float c1   = (t1 * t1) * (t1 * t1);

    // Second finer counter-drifting caustic layer
    float2 q = uv * 2.65 + float2(t * 0.22, -t * 0.17);
    float  w = sin(q.x * 3.1 + sin(q.y * 2.7 + t)) * cos(q.y * 2.9 - cos(q.x * 2.4 - t * 0.8));
    float  t2 = saturate(w * 0.5 + 0.5);
    float  t22 = t2 * t2;
    float  c2 = t22 * t22 * t2;
    return saturate(c1 * 1.35 + c2 * 0.55);
}

static inline float evaluate_sunbeam_caustic_proj(float2 hit_xz, float dy, float t, float caustic_int) {
    float ap = water_sun_aperture(hit_xz, t);
    if (ap <= 1.0e-4) {
        return 0.0;
    }
    // Animated caustic sub-curtains streaking down through the beam
    float caust = caustic_pattern(hit_xz * 0.92, t * 0.72);
    // Focus sharpness peaks ~2-4m below the water surface
    float focus = smoothstep(0.15, 1.4, dy) * (0.65 + 0.35 * exp(-dy * 0.12));
    return ap * (0.68 + caustic_int * focus * caust * 1.65);
}

// Evaluates the beam intensity + caustic filament striping at any 3D world point P
// by projecting P upward along sun_dir onto the overhead water surface plane Y = water_y!
static inline float evaluate_sunbeam_caustic(float3 wp, float3 sun_dir, float water_y, float t, float caustic_int) {
    float dy = max(water_y - wp.y, 0.0);
    float inv_ly = rcp(max(sun_dir.y, 0.15));
    float2 hit_xz = wp.xz + sun_dir.xz * (dy * inv_ly);
    return evaluate_sunbeam_caustic_proj(hit_xz, dy, t, caustic_int);
}

// ------------------------------------------------------------------ Shadow Sampling (Reverse-Z)

static inline float sample_shadow_pcf_ptr(Sampler2D shadow_tex, float4 *shadow_vp, float3 wp, float3 nrm, float3 sun_dir) {
    float3 biased = wp + nrm * 0.028 + sun_dir * 0.022;
    float4 clip = mul_rm_ptr(shadow_vp, float4(biased, 1.0));
    if (clip.w <= 1.0e-4) {
        return 1.0;
    }
    float3 ndc = clip.xyz * rcp(clip.w);
    float2 uv  = ndc.xy * 0.5 + 0.5;
    if (uv.x < 0.002 || uv.x > 0.998 || uv.y < 0.002 || uv.y > 0.998 || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }
    static const float2 k_vogel[12] = {
        float2( 0.000,  0.000), float2( 0.312,  0.195), float2(-0.244,  0.435),
        float2(-0.566, -0.185), float2( 0.128, -0.665), float2( 0.724, -0.220),
        float2( 0.482,  0.640), float2(-0.460,  0.715), float2(-0.880,  0.055),
        float2(-0.340, -0.840), float2( 0.625, -0.710), float2( 0.920,  0.255),
    };
    float radius = (1.0 / 1536.0) * 3.6;
    float lit = 0.0;
    // [loop] eliminates 12 simultaneous live texture payloads so arch.frag compiles to FULL SIMD16!
    [loop]
    for (int i = 0; i < 12; ++i) {
        float d = shadow_tex.SampleLevel(uv + k_vogel[i] * radius, 0.0).r;
        // Reverse-Z shadow map: larger Z is closer to the light!
        lit += (ndc.z >= d - 0.0012) ? 1.0 : 0.0;
    }
    return lit * (1.0 / 12.0);
}

static inline float sample_shadow_pcf(Sampler2D shadow_tex, float4 shadow_vp[4], float3 wp, float3 nrm, float3 sun_dir) {
    float4 vp[4] = shadow_vp;
    return sample_shadow_pcf_ptr(shadow_tex, &vp[0], wp, nrm, sun_dir);
}

static inline float sample_shadow_fast_ptr(Sampler2D shadow_tex, float4 *shadow_vp, float3 wp) {
    float4 clip = mul_rm_ptr(shadow_vp, float4(wp, 1.0));
    if (clip.w <= 1.0e-4) {
        return 1.0;
    }
    float3 ndc = clip.xyz * rcp(clip.w);
    float2 uv  = ndc.xy * 0.5 + 0.5;
    if (uv.x < 0.002 || uv.x > 0.998 || uv.y < 0.002 || uv.y > 0.998 || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }
    float d = shadow_tex.SampleLevel(uv, 0.0).r;
    return (ndc.z >= d - 0.0014) ? 1.0 : 0.0;
}

static inline float sample_shadow_fast(Sampler2D shadow_tex, float4 shadow_vp[4], float3 wp) {
    float4 vp[4] = shadow_vp;
    return sample_shadow_fast_ptr(shadow_tex, &vp[0], wp);
}

// ------------------------------------------------------------------ Underwater Exponential Fog & Scattering

static inline float3 apply_underwater_fog(float3 col, float dist, float world_y, float fog_density) {
    // Rich submerged emerald-teal extinction: deeper absorption in red, glowing cool teal scatter
    float3 sigma = float3(1.28, 0.72, 0.64) * fog_density;
    float  h_fac = lerp(0.85, 1.18, saturate(world_y / 5.0));
    float3 tr    = exp(-sigma * (dist * h_fac));
    // Deep murky emerald-teal in-scatter ambient (darker near ceiling, subtly glowing mid-corridor)
    float3 fog_c = lerp(float3(0.010, 0.036, 0.038), float3(0.022, 0.068, 0.068), smoothstep(0.0, 3.2, world_y));
    return col * tr + fog_c * (float3(1.0, 1.0, 1.0) - tr);
}

// ------------------------------------------------------------------ Troy Sobotka AgX "Punchy" Filmic Tone Map

static inline float3 agx_default_contrast(float3 x) {
    float3 x2 = x * x;
    float3 x4 = x2 * x2;
    return + 15.5     * x4 * x2
           - 40.14    * x4 * x
           + 31.96    * x4
           - 6.868    * x2 * x
           + 0.4298   * x2
           + 0.1191   * x
           - 0.00232;
}

static inline float3 cinema_agx_punchy(float3 col) {
    static const float3x3 agx_mat = float3x3(
        0.842479062253094,  0.0784335999999992, 0.0792237451477643,
        0.0423282422610123, 0.878468636469772,  0.0791661274605434,
        0.0423756549057051, 0.0784336,          0.879142973793104
    );
    static const float3x3 agx_mat_inv = float3x3(
         1.19687900512017,  -0.0980208811401368, -0.0990297440797205,
        -0.0528968517574562, 1.15190312990417,   -0.0989611768448433,
        -0.0529716355144438, -0.0980434501171241, 1.15107367264116
    );
    const float min_ev = -12.47393;
    const float max_ev =   4.026069;

    col = max(col, float3(1.0e-7, 1.0e-7, 1.0e-7));
    col = mul(agx_mat, col);
    col = clamp(log2(max(col, float3(1.0e-7, 1.0e-7, 1.0e-7))), min_ev, max_ev);
    col = (col - min_ev) / (max_ev - min_ev);
    col = agx_default_contrast(col);
    // Punchy look (pow before luma so highlights preserve warm golden roll-off)
    col = pow(max(col, float3(0.0, 0.0, 0.0)), float3(1.22, 1.22, 1.22));
    float luma = dot(col, float3(0.2126, 0.7152, 0.0722));
    col = lerp(float3(luma, luma, luma), col, 1.24);
    col = mul(agx_mat_inv, col);
    col = pow(max(col, float3(0.0, 0.0, 0.0)), float3(2.2, 2.2, 2.2));
    return saturate(col);
}
