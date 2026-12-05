#include "gran_common.slang"

struct GranBodyDrawPush {
    uint64_t verts_bda;     // 0
    uint64_t bodies_bda;    // 8
    uint64_t specs_bda;     // 16
    uint     body_offset;   // 24
    uint     vis_mode;      // 28
    float    slice_z;       // 32
    uint     slice_active;  // 36
    uint     is_mla;        // 40 (0 = GranBodyGpu, 1 = GranBodyMlaGpu)
    uint     pad1;          // 44
    float4   cam_right;     // 48 (16B aligned!)
    float4   cam_up;        // 64
    float4   cam_fwd;       // 80
    float4   cam_pos;       // 96
};
[[vk::push_constant]] GranBodyDrawPush pc;

struct VsOut {
    float4 pos : SV_Position;
    [[vk::location(0)]] float3 world_p   : TEXCOORD0;
    [[vk::location(1)]] float3 world_n   : TEXCOORD1;
    [[vk::location(2)]] float  edge_fac  : TEXCOORD2;
    [[vk::location(3)]] float  cavity_ao : TEXCOORD3;
    [[vk::location(4)]] nointerpolation uint   shape_id     : TEXCOORD4;
    [[vk::location(5)]] nointerpolation uint   is_sand      : TEXCOORD5;
    [[vk::location(6)]] nointerpolation float  contact_load : TEXCOORD6;
    [[vk::location(7)]] nointerpolation uint   contact_cnt  : TEXCOORD7;
};

[shader("vertex")]
VsOut main(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    uint body_idx = pc.body_offset + iid;

    float3 b_pos;
    float  b_rad;
    float4 b_quat;
    uint   b_shape;
    uint   b_sand;
    float  b_load;
    uint   b_cnt;

    if (pc.is_mla != 0u) {
        GranBodyMlaGpu m = ((GranBodyMlaGpu *)pc.bodies_bda)[body_idx];
        b_pos   = m.pos;
        b_rad   = unpack_r20_q(m.rad_q);
        b_quat  = m.quat;
        b_shape = (m.meta_q >> 24u) & 0x3Fu;
        b_sand  = (m.meta_q >> 30u) & 1u;
        uint ld_q  = (m.rad_q >> 31u) | (((m.meta_q >> 31u) & 1u) << 1u);
        float ld_s = float(ld_q) * 2.0;
        b_load  = ld_s * ld_s;
        b_cnt   = (m.rad_q >> 28u) & 7u;
    } else {
        GranBodyGpu b = ((GranBodyGpu *)pc.bodies_bda)[body_idx];
        b_pos   = b.pos;
        b_rad   = b.radius;
        b_quat  = b.quat;
        b_shape = b.shape_id;
        b_sand  = b.is_sand;
        b_load  = b.contact_load;
        b_cnt   = b.contact_cnt;
    }

    VsOut o;
    if (pc.slice_active != 0u && b_pos.z > pc.slice_z) {
        o.pos          = float4(2.0, 2.0, 0.0, 1.0);
        o.world_p      = float3(0.0);
        o.world_n      = float3(0.0, 1.0, 0.0);
        o.edge_fac     = 0.0;
        o.cavity_ao    = 1.0;
        o.shape_id     = 0u;
        o.is_sand      = 0u;
        o.contact_load = 0.0;
        o.contact_cnt  = 0u;
        return o;
    }

    uint vidx = b_shape * GRAN_MAX_VERTS_PER_SHAPE + vid;
    GranMeshVertGpu v = ((GranMeshVertGpu *)pc.verts_bda)[vidx];

    float3 wp = b_pos + quat_rot(b_quat, v.pos_edge.xyz * b_rad);
    float3 wn = normalize(quat_rot(b_quat, v.nrm_ao.xyz));

    float3 rel = wp - pc.cam_pos.xyz;
    float  vz  = dot(rel, pc.cam_fwd.xyz);
    float  vx  = dot(rel, pc.cam_right.xyz);
    float  vy  = dot(rel, pc.cam_up.xyz);

    o.pos = float4(vx / (pc.cam_right.w * pc.cam_up.w),
                   -vy / pc.cam_right.w,
                   pc.cam_fwd.w, vz);
    o.world_p      = wp;
    o.world_n      = wn;
    o.edge_fac     = v.pos_edge.w;
    o.cavity_ao    = v.nrm_ao.w;
    o.shape_id     = b_shape;
    o.is_sand      = b_sand;
    o.contact_load = b_load;
    o.contact_cnt  = b_cnt;
    return o;
}
