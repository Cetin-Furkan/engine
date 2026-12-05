#include "rve_common.slang"

struct RveGrainDrawPush {
    uint64_t verts_bda;
    uint64_t grains_bda;
    uint64_t specs_bda;
    uint     grain_count;
    uint     vis_mode;
    uint     slice_axis;
    float    slice_pos;
    float4   cam_right;
    float4   cam_up;
    float4   cam_fwd;
    float4   cam_pos;
};
[[vk::push_constant]] RveGrainDrawPush pc;

[shader("fragment")]
float4 main(
    [[vk::location(0)]] float3 world_p   : TEXCOORD0,
    [[vk::location(1)]] float3 world_n   : TEXCOORD1,
    [[vk::location(2)]] float  edge_fac  : TEXCOORD2,
    [[vk::location(3)]] float  cavity_ao : TEXCOORD3,
    [[vk::location(4)]] nointerpolation uint  shape_id   : TEXCOORD4,
    [[vk::location(5)]] nointerpolation uint  is_sand    : TEXCOORD5,
    [[vk::location(6)]] nointerpolation float contact_ld : TEXCOORD6,
    [[vk::location(7)]] nointerpolation float itz_intact : TEXCOORD7) : SV_Target0
{
    float3 n = normalize(world_n);
    float3 v = normalize(pc.cam_pos.xyz - world_p);
    if (dot(n, v) < 0.0) n = -n;

    RveGranShapeSpecGpu sp = ((RveGranShapeSpecGpu *)pc.specs_bda)[shape_id];
    float grain_mix = saturate(edge_fac * 0.65 + (1.0 - cavity_ao) * 0.35);
    float3 base_c   = lerp(sp.color_a.rgb, sp.color_b.rgb, grain_mix * 0.55);
    base_c = lerp(base_c, base_c * 1.30 + float3(0.04), saturate(edge_fac) * 0.42);

    if (pc.vis_mode == 2u) {
        // ITZ debonding overlay on grain surface
        float debond = saturate(1.0 - itz_intact);
        base_c = lerp(base_c * 0.65, float3(1.0, 0.24, 0.08), debond);
    } else if (pc.vis_mode == 1u) {
        float t = saturate(log2(1.0 + contact_ld * 0.4) * 0.25);
        base_c = lerp(base_c * 0.55, float3(1.0, 0.72, 0.16), t);
    }

    float3 l_key  = normalize(float3( 0.58,  0.78,  0.46));
    float3 l_fill = normalize(float3(-0.72,  0.44,  0.30));
    float  ndl_k  = max(dot(n, l_key),  0.0);
    float  ndl_f  = max(dot(n, l_fill), 0.0);
    float  hemi   = 0.5 + 0.5 * n.y;
    float  rough  = sp.color_a.w;
    float3 h_k    = normalize(l_key + v);
    float  spec   = pow(max(dot(n, h_k), 0.0), lerp(92.0, 14.0, rough)) * lerp(0.30, 0.04, rough);

    float3 col = base_c * (float3(0.96, 0.92, 0.86) * ndl_k * 0.95 +
                           float3(0.32, 0.39, 0.48) * ndl_f * 0.50 +
                           lerp(float3(0.12, 0.13, 0.16), float3(0.24, 0.27, 0.32), hemi)) * cavity_ao
                 + float3(spec);
    col = col / (col + float3(0.68));
    return float4(saturate(col * 1.15), 1.0);
}
