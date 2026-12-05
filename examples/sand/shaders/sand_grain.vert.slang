#include "sand_common.slang"

struct SandDrawPush {
    uint64_t verts_bda;
    uint64_t specs_bda;
    uint     vis_mode;
    int      focused_grain;
    float    turntable_angle;
    float    pad0;
    float4   cam_right; // offset 32 (16B aligned!)
    float4   cam_up;
    float4   cam_fwd;
    float4   cam_pos;
};
[[vk::push_constant]] SandDrawPush pc;

struct VsOut {
    float4 pos : SV_Position;
    [[vk::location(0)]] float3 world_p   : TEXCOORD0;
    [[vk::location(1)]] float3 world_n   : TEXCOORD1;
    [[vk::location(2)]] float3 bary      : TEXCOORD2;
    [[vk::location(3)]] float  edge_fac  : TEXCOORD3;
    [[vk::location(4)]] float  cavity_ao : TEXCOORD4;
    [[vk::location(5)]] nointerpolation uint grain_idx : TEXCOORD5;
};

[shader("vertex")]
VsOut main(uint vid : SV_VertexID) {
    SandVertGpu v = ((SandVertGpu *)pc.verts_bda)[vid];
    uint  g  = uint(floor(max(v.nrm_stone.w, 0.0)));
    float ao = saturate(frac(max(v.nrm_stone.w, 0.0)) / 0.90);

    SandSpecGpu sp = ((SandSpecGpu *)pc.specs_bda)[g];
    float3 wp = v.pos_edge.xyz;
    float3 wn = v.nrm_stone.xyz;

    if (abs(pc.turntable_angle) > 1.0e-5) {
        float ca = cos(pc.turntable_angle);
        float sa = sin(pc.turntable_angle);
        float3 ctr = float3(sp.stage_pos.x, 0.0, sp.stage_pos.z);
        float3 d   = wp - ctr;
        wp = ctr + float3(d.x * ca + d.z * sa, d.y, -d.x * sa + d.z * ca);
        wn = float3(wn.x * ca + wn.z * sa, wn.y, -wn.x * sa + wn.z * ca);
    }

    float3 rel = wp - pc.cam_pos.xyz;
    float  vz  = dot(rel, pc.cam_fwd.xyz);
    float  vx  = dot(rel, pc.cam_right.xyz);
    float  vy  = dot(rel, pc.cam_up.xyz);

    VsOut o;
    o.pos       = float4(vx / (pc.cam_right.w * pc.cam_up.w),
                         -vy / pc.cam_right.w,
                         pc.cam_fwd.w, vz);
    o.world_p   = wp;
    o.world_n   = wn;
    uint m      = vid % 3u;
    o.bary      = float3(m == 0u ? 1.0 : 0.0, m == 1u ? 1.0 : 0.0, m == 2u ? 1.0 : 0.0);
    o.edge_fac  = v.pos_edge.w;
    o.cavity_ao = ao;
    o.grain_idx = g;
    return o;
}
