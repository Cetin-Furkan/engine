#include "rve_common.slang"

struct RveBinderDrawPush {
    uint64_t nodes_bda;
    uint64_t fields_bda;
    uint     node_count;
    uint     vis_mode;
    uint     slice_axis;
    float    slice_pos;
    float    vis_scale_pa;
    uint     pad0;
    float4   cam_right;
    float4   cam_up;
    float4   cam_fwd;
    float4   cam_pos;
};
[[vk::push_constant]] RveBinderDrawPush pc;

struct FragOut {
    float4 color : SV_Target0;
    float  depth : SV_Depth;
};

[shader("fragment")]
FragOut main(
    [[vk::location(0)]] float2 local_uv  : TEXCOORD0,
    [[vk::location(1)]] float3 world_ctr : TEXCOORD1,
    [[vk::location(2)]] float  radius    : TEXCOORD2,
    [[vk::location(3)]] nointerpolation float pressure_pa : TEXCOORD3,
    [[vk::location(4)]] nointerpolation float shear_pa    : TEXCOORD4,
    [[vk::location(5)]] nointerpolation float damage      : TEXCOORD5,
    [[vk::location(6)]] nointerpolation uint  box_id      : TEXCOORD6)
{
    float r2 = dot(local_uv, local_uv);
    if (r2 > 1.0) discard;
    float  nz     = sqrt(max(1.0 - r2, 0.0));
    float3 n_view = normalize(float3(local_uv.x, local_uv.y, nz));
    float3 nw     = normalize(pc.cam_right.xyz * n_view.x + pc.cam_up.xyz * n_view.y - pc.cam_fwd.xyz * n_view.z);
    float3 hw     = world_ctr + nw * radius;
    float  vz     = dot(hw - pc.cam_pos.xyz, pc.cam_fwd.xyz);
    if (vz <= pc.cam_fwd.w) discard;

    float3 alb = float3(0.46, 0.48, 0.47) * (0.94 + 0.06 * float(box_id & 3u));
    float  p_n = saturate(max(pressure_pa, 0.0) / max(pc.vis_scale_pa, 1.0e5));
    float  d_n = saturate(damage * 2.5);

    if (pc.vis_mode == 1u) {
        alb = lerp(float3(0.08, 0.16, 0.34), float3(0.98, 0.62, 0.14), pow(p_n, 0.65));
    } else if (pc.vis_mode == 2u) {
        alb = lerp(alb * 0.55, float3(1.0, 0.18, 0.10), d_n);
    } else if (pc.vis_mode == 3u) {
        float s_n = saturate(shear_pa / max(pc.vis_scale_pa * 0.7, 1.0e5));
        alb = lerp(float3(0.10, 0.12, 0.22), float3(0.86, 0.24, 0.78), pow(s_n, 0.65));
    } else {
        alb = lerp(alb, float3(0.95, 0.25, 0.12), d_n * 0.85);
    }

    float3 sun = normalize(float3(0.55, 0.78, 0.42));
    float  ndl = max(dot(nw, sun), 0.0);
    float3 lit = alb * (0.34 + 0.66 * ndl) * (0.72 + 0.28 * nz);

    FragOut o;
    o.color = float4(saturate(lit), 1.0);
    o.depth = pc.cam_fwd.w / vz;
    return o;
}
