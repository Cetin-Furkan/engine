#include "sand_common.slang"

struct SandDrawPush {
    uint64_t verts_bda;
    uint64_t specs_bda;
    uint     vis_mode;
    int      focused_grain;
    float    turntable_angle;
    float    pad0;
    float4   cam_right;
    float4   cam_up;
    float4   cam_fwd;
    float4   cam_pos;
};
[[vk::push_constant]] SandDrawPush pc;

// Deliberately simple, crisp, shape-first studio shader (zero heavy textures or fragment noise!)
[shader("fragment")]
float4 main(
    [[vk::location(0)]] float3 world_p   : TEXCOORD0,
    [[vk::location(1)]] float3 world_n   : TEXCOORD1,
    [[vk::location(2)]] float3 bary      : TEXCOORD2,
    [[vk::location(3)]] float  edge_fac  : TEXCOORD3,
    [[vk::location(4)]] float  cavity_ao : TEXCOORD4,
    [[vk::location(5)]] nointerpolation uint grain_idx : TEXCOORD5) : SV_Target0
{
    float3 n = normalize(world_n);
    float3 v = normalize(pc.cam_pos.xyz - world_p);
    if (dot(n, v) < 0.0) {
        n = -n;
    }

    // View 3: World Normals + GPU Triangle Wireframe
    if (pc.vis_mode == 2u) {
        float3 db   = fwidth(bary);
        float3 a3   = smoothstep(float3(0.0), db * 1.15, bary);
        float  edge = 1.0 - min(a3.x, min(a3.y, a3.z));
        float3 ncol = (n * 0.5 + 0.5) * (0.50 + 0.50 * cavity_ao);
        return float4(lerp(ncol, float3(0.04, 0.06, 0.09), edge * 0.60), 1.0);
    }

    SandSpecGpu sp = ((SandSpecGpu *)pc.specs_bda)[grain_idx];
    float3 base_c  = (pc.vis_mode == 1u) ? float3(0.39, 0.40, 0.42) : sp.base_tint.rgb;
    float  rough   = (pc.vis_mode == 1u) ? 0.62 : sp.base_tint.w;

    // Subtle crisp edge lift along sharp fracture ridges so 3D facets read cleanly
    base_c = lerp(base_c, base_c * 1.32 + float3(0.05), saturate(edge_fac) * 0.45);

    // Clean 2-light + grazing rim studio lighting
    float3 l_key  = normalize(float3( 0.62,  0.76,  0.50));
    float3 l_fill = normalize(float3(-0.74,  0.46,  0.25));
    float3 l_rim  = normalize(float3(-0.15,  0.52, -0.84));

    float ndl_k = max(dot(n, l_key),  0.0);
    float ndl_f = max(dot(n, l_fill), 0.0);
    float ndl_r = max(dot(n, l_rim),  0.0);
    float ndv   = max(dot(n, v),      0.001);

    float3 h_k  = normalize(l_key + v);
    float  shin = lerp(96.0, 14.0, rough);
    float  spec = pow(max(dot(n, h_k), 0.0), shin) * lerp(0.32, 0.05, rough);
    float  rim  = pow(1.0 - ndv, 3.0) * ndl_r * 0.24;

    float hemi  = 0.5 + 0.5 * n.y;
    float fl_ao = smoothstep(0.0, 0.025, world_p.y);
    float ao    = cavity_ao * (0.66 + 0.34 * fl_ao);

    float3 diff = base_c * (float3(0.95, 0.91, 0.85) * ndl_k * 0.92 +
                            float3(0.32, 0.38, 0.46) * ndl_f * 0.55 +
                            lerp(float3(0.11, 0.12, 0.14), float3(0.20, 0.23, 0.28), hemi));
    float3 col  = (diff + float3(spec) + float3(0.75, 0.82, 0.95) * rim) * ao;

    // Simple smooth filmic curve (prevents highlight clipping)
    col = col / (col + float3(0.72));
    return float4(saturate(col * 1.18), 1.0);
}
