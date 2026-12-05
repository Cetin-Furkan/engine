// Cinematic Golden-Hour Physical Atmospheric Sky (Rayleigh + Mie + Ozone)
// with sunlit layered clouds, forward Mie silver-lining, and distant volcanic mountain vista.
#include "camera.slang"
#include "lighting_sky.slang"
#include "brdf/color_space.slang"

struct GameSkyPush {
    uint  width;
    uint  height;
    float zoom;
    float persp;
    float qx, qy, qz, qw;
    float sun_x, sun_y, sun_z, turbidity;
    uint  flags; // bit 0 = Rec.2020 wide-gamut working space active
    float time_s;
    float pad1, pad2;
};

[[vk::push_constant]]
ConstantBuffer<GameSkyPush> pc;

float sky_hash21(float2 p) {
    float h = dot(p, float2(127.1, 311.7));
    return frac(sin(h) * 43758.5453123);
}

float sky_noise2(float2 p) {
    float2 i = floor(p);
    float2 f = frac(p);
    float2 u = f * f * (3.0 - 2.0 * f);
    float a = sky_hash21(i);
    float b = sky_hash21(i + float2(1.0, 0.0));
    float c = sky_hash21(i + float2(0.0, 1.0));
    float d = sky_hash21(i + float2(1.0, 1.0));
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

float sky_fbm(float2 p) {
    float v = 0.0;
    float a = 0.5;
    float2x2 rot = float2x2(0.80, -0.60, 0.60, 0.80);
    for (int k = 0; k < 5; ++k) {
        v += a * sky_noise2(p);
        p  = mul(rot, p) * 2.03 + float2(17.1, 31.7);
        a *= 0.50;
    }
    return v;
}

float sky_ridge1d(float x) {
    float n1 = sin(x * 2.3 + 0.4) * 0.5 + 0.5;
    float n2 = abs(sin(x * 5.7 - 1.1));
    float n3 = abs(sin(x * 13.1 + 2.7));
    float n4 = abs(sin(x * 29.0 - 0.8));
    return 0.032 + 0.055 * (1.0 - n2) * (0.65 + 0.35 * n1)
                 + 0.022 * (1.0 - n3)
                 + 0.008 * (1.0 - n4);
}

[shader("fragment")]
float4 main(float4 frag_pos : SV_Position) : SV_Target0 {
    float2 half_res = float2(max(float(pc.width), 1.0), max(float(pc.height), 1.0)) * 0.5;
    float  sx = (frag_pos.x - half_res.x) / max(pc.zoom, 1.0e-5);
    float  sy = (half_res.y - frag_pos.y) / max(pc.zoom, 1.0e-5);
    float  d_cam = 1.0 / max(pc.persp, 1.0e-5);

    float3 rd_view = normalize(float3(sx, sy, -d_cam));
    float4 q_inv   = float4(-pc.qx, -pc.qy, -pc.qz, pc.qw);
    float3 rd_w    = normalize(view_rotate(q_inv, rd_view));

    float3 sun = normalize(float3(pc.sun_x, pc.sun_y, pc.sun_z));
    float3 sky = lighting_eval_physical_sky(rd_w, sun, pc.turbidity, true);

    float cos_sun = dot(rd_w, sun);
    float sun_warmth = smoothstep(-0.08, 0.38, sun.z) * (1.0 - 0.65 * smoothstep(0.32, 0.78, sun.z));

    // 1. Multi-layer golden-hour atmospheric cloud deck (planar dome projection above horizon)
    if (rd_w.z > 0.015) {
        float inv_z = 1.0 / (rd_w.z + 0.14);
        float2 uv_c = rd_w.xy * inv_z * 1.35 + float2(pc.time_s * 0.0085, pc.time_s * 0.0032);
        float  f1   = sky_fbm(uv_c);
        float  f2   = sky_fbm(uv_c * 2.4 + float2(f1 * 1.4, -f1 * 0.9));
        float  dens = smoothstep(0.47, 0.80, f1 * 0.68 + f2 * 0.32);

        // Fade cloud layer cleanly into distant horizon haze
        float horiz_fade = smoothstep(0.015, 0.19, rd_w.z);
        dens *= horiz_fade * 0.76;

        // Directional cloud self-shadow + forward Mie golden silver lining toward the sun
        float2 sun_step = sun.xy * 0.14;
        float  f_lit    = sky_fbm(uv_c + sun_step);
        float  lit_edge = saturate((f1 - f_lit) * 3.8 + 0.55);
        float  hg_fwd   = pow(saturate(cos_sun), 8.0) * 1.85 + pow(saturate(cos_sun), 36.0) * 2.6;

        float3 cloud_dark = lerp(float3(0.20, 0.24, 0.34), float3(0.32, 0.22, 0.24), sun_warmth);
        float3 cloud_lit  = lerp(float3(1.15, 1.12, 1.06), float3(1.85, 1.18, 0.62), sun_warmth);
        float3 cloud_col  = lerp(cloud_dark, cloud_lit, lit_edge)
                          + float3(1.65, 0.95, 0.42) * hg_fwd * (0.25 + 0.75 * (1.0 - dens));

        sky = lerp(sky, cloud_col, dens);
    }

    // 2. Distant layered volcanic mountain silhouettes + golden aerial perspective mist
    float az = atan2(rd_w.y, rd_w.x);
    float ridge_far  = sky_ridge1d(az * 1.05 + 0.35);
    float ridge_near = sky_ridge1d(az * 1.65 + 2.40) * 0.68 - 0.008;

    float3 haze_col = lerp(float3(0.55, 0.68, 0.86), float3(1.32, 0.78, 0.42), sun_warmth)
                    + float3(1.10, 0.62, 0.26) * pow(saturate(cos_sun), 6.0) * 0.65;

    if (rd_w.z < ridge_far) {
        float h_frac = saturate((ridge_far - rd_w.z) / max(ridge_far + 0.02, 0.02));
        float3 mtn_far = lerp(haze_col * 0.62, float3(0.14, 0.16, 0.23), 0.32 + 0.38 * h_frac);
        float  edge_aa = smoothstep(ridge_far, ridge_far - 0.004, rd_w.z);
        sky = lerp(sky, mtn_far, edge_aa);
    }
    if (rd_w.z < ridge_near) {
        float h_frac = saturate((ridge_near - rd_w.z) / max(ridge_near + 0.02, 0.02));
        float3 mtn_near = lerp(haze_col * 0.42, float3(0.08, 0.09, 0.13), 0.48 + 0.40 * h_frac);
        float  edge_aa  = smoothstep(ridge_near, ridge_near - 0.003, rd_w.z);
        sky = lerp(sky, mtn_near, edge_aa);
    }

    // Warm horizon mist band blending courtyard edge seamlessly into the vista
    float band = exp(-abs(rd_w.z - 0.01) * 26.0);
    sky += haze_col * (band * (0.14 + 0.18 * pow(saturate(cos_sun), 4.0)));

    sky = brdf_to_working_space(sky, (pc.flags & 1u) != 0u);
    return float4(sky, 1.0);
}
