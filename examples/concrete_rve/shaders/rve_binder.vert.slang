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

struct VsOut {
    float4 pos : SV_Position;
    [[vk::location(0)]] float2 local_uv  : TEXCOORD0;
    [[vk::location(1)]] float3 world_ctr : TEXCOORD1;
    [[vk::location(2)]] float  radius    : TEXCOORD2;
    [[vk::location(3)]] nointerpolation float pressure_pa : TEXCOORD3;
    [[vk::location(4)]] nointerpolation float shear_pa    : TEXCOORD4;
    [[vk::location(5)]] nointerpolation float damage      : TEXCOORD5;
    [[vk::location(6)]] nointerpolation uint  box_id      : TEXCOORD6;
};

[shader("vertex")]
VsOut main(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    VsOut o = (VsOut)0;
    if (iid >= pc.node_count) {
        o.pos = float4(2.0, 2.0, 0.0, 1.0);
        return o;
    }

    RveNodeGpu n = ((RveNodeGpu *)pc.nodes_bda)[iid];
    if (n.node_type != RVE_NODE_BINDER) {
        o.pos = float4(2.0, 2.0, 0.0, 1.0);
        return o;
    }

    if (pc.slice_axis < 3u) {
        float c = (pc.slice_axis == 0u) ? n.pos.z : ((pc.slice_axis == 1u) ? n.pos.x : n.pos.y);
        if (c > pc.slice_pos + n.radius * 0.2) {
            o.pos = float4(2.0, 2.0, 0.0, 1.0);
            return o;
        }
    }

    RveFieldGpu f = ((RveFieldGpu *)pc.fields_bda)[iid];
    static const float2 k_q[6] = {
        float2(-1.0, -1.0), float2( 1.0, -1.0), float2( 1.0,  1.0),
        float2(-1.0, -1.0), float2( 1.0,  1.0), float2(-1.0,  1.0),
    };
    float2 q     = k_q[vid % 6u];
    float  r_vis = n.radius * 0.65;
    float3 wp    = n.pos + pc.cam_right.xyz * (q.x * r_vis) + pc.cam_up.xyz * (q.y * r_vis);

    float3 rel = wp - pc.cam_pos.xyz;
    float  vz  = dot(rel, pc.cam_fwd.xyz);
    if (vz <= pc.cam_fwd.w) {
        o.pos = float4(2.0, 2.0, 0.0, 1.0);
        return o;
    }
    float vx = dot(rel, pc.cam_right.xyz);
    float vy = dot(rel, pc.cam_up.xyz);

    // True projective Reverse-Z clip-space (w = vz)
    o.pos         = float4(vx / (pc.cam_right.w * pc.cam_up.w), -vy / pc.cam_right.w, pc.cam_fwd.w, vz);
    o.local_uv    = q;
    o.world_ctr   = n.pos;
    o.radius      = r_vis;
    o.pressure_pa = f.pressure_pa;
    o.shear_pa    = f.shear_pa;
    o.damage      = f.damage;
    o.box_id      = n.box_id;
    return o;
}
