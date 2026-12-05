struct BgPush {
    float  time_s;
    float  earth_t;
    float  dawn_t;
    float  shake_x;
    float  shake_y;
    float  aspect;
    uint   fb_w;
    uint   fb_h;
};
[[vk::push_constant]] BgPush pc;

float hash21(float2 p) {
    p = frac(p * float2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return frac(p.x * p.y);
}

float srgb_to_lin(float c) {
    c = saturate(c);
    return (c <= 0.04045) ? (c / 12.92) : pow((c + 0.055) / 1.055, 2.4);
}

float3 srgb3(float3 c) {
    return float3(srgb_to_lin(c.r), srgb_to_lin(c.g), srgb_to_lin(c.b));
}

[shader("fragment")]
float4 main([[vk::location(0)]] float2 uv : TEXCOORD0) : SV_Target0 {
    // Apply impact screen shake to backdrop UV (+Y down in Vulkan NDC)
    float2 inv_fb = float2(1.0 / max(float(pc.fb_w), 1.0), 1.0 / max(float(pc.fb_h), 1.0));
    uv = saturate(uv - float2(pc.shake_x, pc.shake_y) * inv_fb);
    float2 p = float2((uv.x - 0.5) * pc.aspect, 0.5 - uv.y);
    float  y_up = 1.0 - uv.y;

    // 1. Sky gradient blending Mars Year 418 -> Quiet Earth -> Golden Dawn
    float3 mars_top  = float3(0.08, 0.04, 0.06);
    float3 mars_mid  = float3(0.24, 0.10, 0.08);
    float3 mars_hor  = float3(0.46, 0.19, 0.11);

    float3 earth_top = float3(0.03, 0.06, 0.11);
    float3 earth_mid = float3(0.05, 0.14, 0.20);
    float3 earth_hor = float3(0.09, 0.27, 0.30);

    float3 dawn_top  = float3(0.11, 0.26, 0.48);
    float3 dawn_mid  = float3(0.32, 0.54, 0.68);
    float3 dawn_hor  = float3(0.92, 0.68, 0.36);

    float3 top_c = lerp(lerp(mars_top, earth_top, pc.earth_t), dawn_top, pc.dawn_t);
    float3 mid_c = lerp(lerp(mars_mid, earth_mid, pc.earth_t), dawn_mid, pc.dawn_t);
    float3 hor_c = lerp(lerp(mars_hor, earth_hor, pc.earth_t), dawn_hor, pc.dawn_t);

    float3 col = lerp(hor_c, mid_c, smoothstep(0.05, 0.52, y_up));
    col        = lerp(col,   top_c, smoothstep(0.46, 0.96, y_up));

    // Soft radial focus behind the central card
    float center_glow = exp(-dot(p * float2(1.1, 1.3), p * float2(1.1, 1.3)) * 2.4);
    float3 glow_tint  = lerp(lerp(float3(0.55, 0.22, 0.10), float3(0.10, 0.42, 0.48), pc.earth_t),
                             float3(0.95, 0.72, 0.34), pc.dawn_t);
    col += glow_tint * center_glow * 0.22;

    // 2. Subtle twinkling starfield in upper sky
    float2 sg = floor(uv * float2(150.0, 82.0));
    float  sr = hash21(sg);
    if (sr > 0.986 && y_up > 0.38) {
        float2 sf = frac(uv * float2(150.0, 82.0)) - 0.5;
        float  tw = 0.55 + 0.45 * sin(pc.time_s * (1.8 + frac(sr * 37.0) * 3.0) + sr * 80.0);
        float  st = smoothstep(0.34, 0.06, length(sf)) * tw * smoothstep(0.38, 0.72, y_up) * (1.0 - 0.65 * pc.dawn_t);
        col += float3(0.85, 0.92, 1.0) * st * 0.65;
    }

    // 3. Celestial body: Mars twin moons (Phobos/Deimos) OR Earth pale moon / rising sun
    float2 moon1_p = p - float2(-0.56, 0.29);
    float  m1      = smoothstep(0.048, 0.043, length(moon1_p));
    float  m1_sh   = smoothstep(-0.02, 0.035, moon1_p.x * 0.8 + moon1_p.y * 0.5);
    float3 m1_col  = lerp(float3(0.76, 0.54, 0.42), float3(0.76, 0.86, 0.92), pc.earth_t);
    col = lerp(col, m1_col * (0.45 + 0.55 * m1_sh), m1 * (1.0 - pc.dawn_t));

    // Tiny second moon Phobos on Mars
    float2 moon2_p = p - float2(-0.45, 0.34);
    float  m2      = smoothstep(0.017, 0.014, length(moon2_p));
    col = lerp(col, float3(0.66, 0.44, 0.34), m2 * (1.0 - pc.earth_t) * (1.0 - pc.dawn_t));

    // Rising golden sun disc on True Ending
    if (pc.dawn_t > 0.01) {
        float2 sun_p = p - float2(0.0, -0.05);
        float  sun_g = exp(-length(sun_p) * 3.8);
        col += float3(1.0, 0.82, 0.45) * sun_g * pc.dawn_t * 0.55;
    }

    // 4. Distant architectural horizon silhouette (Mars Domes vs Earth Sleeper Monoliths)
    float ridge_mars  = 0.16 + 0.035 * sin(uv.x * 11.0 + 0.7) + 0.018 * sin(uv.x * 29.0);
    float dome_h      = max(0.0, 0.085 - abs(uv.x - 0.15) * 0.95);
    float dome_h2     = max(0.0, 0.060 - abs(uv.x - 0.84) * 1.15);
    float mars_sil    = max(ridge_mars, 0.16 + sqrt(max(dome_h, 0.0)) * 0.22 + sqrt(max(dome_h2, 0.0)) * 0.18);

    float tower_col   = floor(uv.x * 26.0);
    float tower_rnd   = hash21(float2(tower_col, 7.0));
    float tower_h     = (tower_rnd > 0.52) ? (0.17 + 0.16 * frac(tower_rnd * 13.7)) : 0.13;
    float earth_sil   = tower_h;

    float sil_h = lerp(mars_sil, earth_sil, pc.earth_t);
    if (y_up < sil_h) {
        float3 sil_col = lerp(float3(0.07, 0.03, 0.04), float3(0.025, 0.06, 0.085), pc.earth_t);
        sil_col = lerp(sil_col, float3(0.09, 0.17, 0.13), pc.dawn_t);
        col = sil_col;

        // Tiny gently pulsing cyan Sleeper Vault lights on Earth towers
        if (pc.earth_t > 0.15) {
            float2 wuv = frac(uv * float2(104.0, 56.0)) - 0.5;
            float2 wid = floor(uv * float2(104.0, 56.0));
            float  wr  = hash21(wid + 19.0);
            if (wr > 0.78 && y_up < sil_h - 0.015) {
                float pulse = 0.5 + 0.5 * sin(pc.time_s * 1.6 + wr * 40.0);
                float win   = smoothstep(0.24, 0.08, max(abs(wuv.x), abs(wuv.y)));
                float3 lcol = lerp(float3(0.18, 0.85, 0.96), float3(0.98, 0.84, 0.42), pc.dawn_t);
                col += lcol * win * pulse * pc.earth_t * 0.55;
            }
        }
    }

    // 5. Drifting atmospheric dust / cryo-mist motes
    for (int i = 0; i < 2; ++i) {
        float  sc   = (i == 0) ? 14.0 : 24.0;
        float2 flow = float2(pc.time_s * (0.14 + float(i) * 0.08), -pc.time_s * (0.04 + float(i) * 0.03));
        float2 duv  = uv * float2(sc * pc.aspect, sc) + flow;
        float2 did  = floor(duv);
        float2 df   = frac(duv) - 0.5;
        float  dr   = hash21(did + float(i) * 31.0);
        if (dr > 0.86) {
            float2 off = float2(frac(dr * 17.3) - 0.5, frac(dr * 43.1) - 0.5) * 0.5;
            float  dot_m = smoothstep(0.16, 0.02, length(df - off));
            float3 mcol  = lerp(float3(0.95, 0.56, 0.34), float3(0.45, 0.92, 0.98), pc.earth_t);
            col += mcol * dot_m * 0.18;
        }
    }

    // Subtle cinematic edge vignette
    float vig = smoothstep(1.32, 0.25, length(p * float2(0.85, 1.15)));
    col *= (0.62 + 0.38 * vig);

    return float4(srgb3(col), 1.0);
}
