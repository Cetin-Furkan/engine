#include "agg_common.slang"

struct RockDrawPush {
    uint64_t verts_bda;
    uint64_t specs_bda;
    uint64_t stats_bda;
    uint     vis_mode;
    int      focused_stone;
    float    turntable_angle;
    float    pad0;
    float    pad1;
    float    pad2;
    float4   cam_right; // xyz = right, w = tan_half_fov (offset 48, 16B aligned!)
    float4   cam_up;    // xyz = up,    w = aspect
    float4   cam_fwd;   // xyz = fwd,   w = near_z
    float4   cam_pos;   // xyz = eye,   w = clock_s
};
[[vk::push_constant]] RockDrawPush pc;

struct VsOut {
    float4 pos : SV_Position;
    [[vk::location(0)]] float3 world_p    : TEXCOORD0;
    [[vk::location(1)]] float3 world_n    : TEXCOORD1;
    [[vk::location(2)]] float3 local_p    : TEXCOORD2;
    [[vk::location(3)]] float3 bary       : TEXCOORD3;
    [[vk::location(4)]] float  edge_wear  : TEXCOORD4;
    [[vk::location(5)]] float  cavity_ao  : TEXCOORD5;
    [[vk::location(6)]] nointerpolation uint stone_idx : TEXCOORD6;
};

[shader("vertex")]
VsOut main(uint vid : SV_VertexID) {
    AggregateVertGpu v = ((AggregateVertGpu *)pc.verts_bda)[vid];
    uint s = uint(round(v.local_stone.w));
    AggregateSpecGpu sp = ((AggregateSpecGpu *)pc.specs_bda)[s];

    float3 wp = v.pos_edge.xyz;
    float3 wn = v.nrm_ao.xyz;

    // Optional live turntable rotation in-place around each stone's stage center!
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
    VsOut o    = (VsOut)0;

    float vx    = dot(rel, pc.cam_right.xyz);
    float vy    = dot(rel, pc.cam_up.xyz);
    float tan_h = pc.cam_right.w;
    float asp   = pc.cam_up.w;

    // True Vulkan Reverse-Z clip-space (w = vz -> hardware near-plane clipping & exact perspective interpolation!)
    o.pos       = float4(vx / (tan_h * asp), -vy / tan_h, pc.cam_fwd.w, vz);
    o.world_p   = wp;
    o.world_n   = wn;
    o.local_p   = v.local_stone.xyz;
    uint m      = vid % 3u;
    o.bary      = float3(m == 0u ? 1.0 : 0.0, m == 1u ? 1.0 : 0.0, m == 2u ? 1.0 : 0.0);
    o.edge_wear = v.pos_edge.w;
    o.cavity_ao = v.nrm_ao.w;
    o.stone_idx = s;
    return o;
}
