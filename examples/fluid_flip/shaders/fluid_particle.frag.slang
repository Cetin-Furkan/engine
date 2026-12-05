#include "pbf_common.slang"

struct FluidDrawPush {
    uint64_t particles_bda;
    float4   eye_fl;
    float4   right_asp;
    float4   up_near;
    float4   fwd_rad;
    uint     vis_mode;
    float    time_s;
    float    pad0;
    float    pad1;
};
[[vk::push_constant]] FluidDrawPush pc;

struct FragOut {
    float4 color : SV_Target0;
    float  depth : SV_Depth;
};

static inline float3 turbo_ramp(float t) {
    t = saturate(t);
    float3 c0 = float3(0.11, 0.22, 0.56);
    float3 c1 = float3(0.08, 0.72, 0.78);
    float3 c2 = float3(0.95, 0.82, 0.22);
    float3 c3 = float3(0.96, 0.24, 0.14);
    if (t < 0.35) return lerp(c0, c1, t / 0.35);
    if (t < 0.70) return lerp(c1, c2, (t - 0.35) / 0.35);
    return lerp(c2, c3, (t - 0.70) / 0.30);
}

[shader("fragment")]
FragOut main(
    [[vk::location(0)]] float2 quad_uv  : TEXCOORD0,
    [[vk::location(1)]] float3 view_pos : TEXCOORD1,
    [[vk::location(2)]] float4 metrics  : TEXCOORD2)
{
    float r2 = dot(quad_uv, quad_uv);
    if (r2 > 1.0) {
        discard;
    }

    // Analytical sphere normal in view space (camera looks down +Z, +Y up, +X right)
    float nz = sqrt(max(1.0 - r2, 0.0));
    float3 nv = float3(quad_uv.x, quad_uv.y, -nz);

    // Transform view normal back to world space for physically consistent lighting
    float3 nw = normalize(pc.right_asp.xyz * nv.x + pc.up_near.xyz * nv.y + pc.fwd_rad.xyz * nv.z);
    float3 vw = normalize(-(pc.right_asp.xyz * view_pos.x + pc.up_near.xyz * view_pos.y + pc.fwd_rad.xyz * view_pos.z));

    float rad    = pc.fwd_rad.w * (1.0 + 0.16 * metrics.z);
    float hit_vz = max(view_pos.z - nz * rad, pc.up_near.w);

    // Reverse-Z depth
    FragOut o;
    o.depth = saturate(pc.up_near.w / hit_vz);

    float3 sun_dir = normalize(float3(0.58, 0.72, 0.38));
    float  ndotl   = max(dot(nw, sun_dir), 0.0);
    float  ndotv   = max(dot(nw, vw), 0.0);
    float3 hvec    = normalize(sun_dir + vw);
    float  ndoth   = max(dot(nw, hvec), 0.0);

    float speed = metrics.x;
    float dens  = metrics.y;
    float foam  = saturate(metrics.z);
    float wy    = metrics.w;

    float3 col;
    if (pc.vis_mode == 0u) {
        // Physical Refractive / Fresnel Ocean Water + Beer-Lambert Depth Absorption + Aerated Foam
        float depth_t    = saturate(1.12 - wy * 0.62);
        float3 shallow_c = float3(0.03, 0.56, 0.68);
        float3 deep_c    = float3(0.008, 0.11, 0.28);
        float3 body_c    = lerp(shallow_c, deep_c, depth_t);

        // Subsurface forward sun scatter through thin crests
        float sss = pow(saturate(dot(vw, -sun_dir + nw * 0.45)), 2.5) * (0.34 + 0.55 * (1.0 - depth_t));
        body_c += float3(0.04, 0.68, 0.64) * sss;

        // Schlick Fresnel reflection of golden-hour studio sky
        float f0 = 0.02;
        float fres = f0 + (1.0 - f0) * pow(1.0 - ndotv, 5.0);
        float3 refl_d = reflect(-vw, nw);
        float  sky_t  = saturate(refl_d.y * 0.5 + 0.5);
        float3 sky_c  = lerp(float3(0.08, 0.18, 0.30), float3(0.48, 0.76, 0.98), sky_t);
        sky_c += float3(1.25, 0.92, 0.56) * pow(max(dot(refl_d, sun_dir), 0.0), 20.0);

        // Sharp GGX water specular glint
        float spec = pow(ndoth, 110.0) * 2.1;
        float3 lit = body_c * (0.36 + 0.78 * ndotl) + sky_c * (fres * 0.78) + float3(1.0, 0.94, 0.82) * spec;

        // White-water foam ONLY on high-energy surface spray & crashing crests
        float foam_mask = smoothstep(0.28, 0.88, foam);
        float3 foam_c   = float3(0.86, 0.94, 0.99) * (0.48 + 0.52 * ndotl);
        col = lerp(lit, foam_c, foam_mask * 0.82);
    } else if (pc.vis_mode == 1u) {
        // Velocity magnitude turbo heatmap
        float3 base = turbo_ramp(speed / 5.5);
        col = base * (0.35 + 0.65 * ndotl) + float3(0.35) * pow(ndoth, 48.0);
    } else if (pc.vis_mode == 2u) {
        // Density / pressure ratio heatmap (1.0 = incompressible rest density)
        float3 base = turbo_ramp((dens - 0.55) / 0.85);
        col = base * (0.35 + 0.65 * ndotl) + float3(0.28) * pow(ndoth, 40.0);
    } else {
        // Foam / turbulence diagnostics
        float3 base = lerp(float3(0.02, 0.14, 0.28), float3(0.95, 0.98, 1.0), foam);
        col = base * (0.35 + 0.65 * ndotl) + float3(0.20, 0.85, 0.95) * pow(1.0 - ndotv, 3.0) * 0.5;
    }

    // Soft sphere rim AO + gentle ACES-like filmic curve for sRGB swapchain
    col *= (0.82 + 0.18 * nz);
    col = col / (col + float3(0.75, 0.75, 0.75)) * 1.48;
    o.color = float4(saturate(col), 1.0);
    return o;
}
