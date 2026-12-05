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

struct VsOut {
    float4 pos : SV_Position;
    [[vk::location(0)]] float3 world_p   : TEXCOORD0;
    [[vk::location(1)]] float3 world_n   : TEXCOORD1;
    [[vk::location(2)]] float  edge_fac  : TEXCOORD2;
    [[vk::location(3)]] float  cavity_ao : TEXCOORD3;
    [[vk::location(4)]] nointerpolation uint  shape_id   : TEXCOORD4;
    [[vk::location(5)]] nointerpolation uint  is_sand    : TEXCOORD5;
    [[vk::location(6)]] nointerpolation float contact_ld : TEXCOORD6;
    [[vk::location(7)]] nointerpolation float itz_intact : TEXCOORD7;
};

[shader("vertex")]
VsOut main(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    VsOut o = (VsOut)0;
    if (iid >= pc.grain_count) {
        o.pos = float4(2.0, 2.0, 0.0, 1.0);
        return o;
    }

    RveGrainGpu g = ((RveGrainGpu *)pc.grains_bda)[iid];
    if (pc.slice_axis < 3u) {
        float c = (pc.slice_axis == 0u) ? g.pos.z : ((pc.slice_axis == 1u) ? g.pos.x : g.pos.y);
        if (c > pc.slice_pos + g.radius * 0.5) {
            o.pos = float4(2.0, 2.0, 0.0, 1.0);
            return o;
        }
    }

    RveGranShapeSpecGpu sp = ((RveGranShapeSpecGpu *)pc.specs_bda)[g.shape_id];
    if (vid >= sp.vert_count) {
        o.pos = float4(2.0, 2.0, 0.0, 1.0);
        return o;
    }

    uint vidx = g.shape_id * RVE_MAX_VERTS_PER_SHAPE + vid;
    RveGranMeshVertGpu v = ((RveGranMeshVertGpu *)pc.verts_bda)[vidx];

    float3 wp = g.pos + quat_rot(g.quat, v.pos_edge.xyz * g.radius);
    float3 wn = normalize(quat_rot(g.quat, v.nrm_ao.xyz));

    float3 rel = wp - pc.cam_pos.xyz;
    float  vz  = dot(rel, pc.cam_fwd.xyz);
    if (vz <= pc.cam_fwd.w) {
        o.pos = float4(2.0, 2.0, 0.0, 1.0);
        return o;
    }
    float vx = dot(rel, pc.cam_right.xyz);
    float vy = dot(rel, pc.cam_up.xyz);

    o.pos        = float4(vx / (pc.cam_right.w * pc.cam_up.w), -vy / pc.cam_right.w, pc.cam_fwd.w, vz);
    o.world_p    = wp;
    o.world_n    = wn;
    o.edge_fac   = v.pos_edge.w;
    o.cavity_ao  = v.nrm_ao.w;
    o.shape_id   = g.shape_id;
    o.is_sand    = g.is_sand;
    o.contact_ld = g.contact_load;
    o.itz_intact = g.itz_intact_frac;
    return o;
}
