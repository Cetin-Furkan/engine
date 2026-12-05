#include "cinema_common.slang"

struct ArchPush {
    uint64_t ubo_bda;
    uint64_t verts_bda;
};
[[vk::push_constant]] ArchPush pc;

struct VsOut {
    float4 pos       : SV_Position;
    [[vk::location(0)]] float3 world_pos : TEXCOORD0;
    [[vk::location(1)]] float3 world_nrm : TEXCOORD1;
    [[vk::location(2)]] float4 uv_misc   : TEXCOORD2; // xy=uv [m], z=grime seed, w=rim boost
    [[vk::location(3)]] float2 mat_ao    : TEXCOORD3; // x=mat_id, y=static AO
};

[shader("vertex")]
VsOut main(uint vid : SV_VertexID) {
    CinemaFrameUbo *ubo = (CinemaFrameUbo *)pc.ubo_bda;
    ArchVertex     *v   = &((ArchVertex *)pc.verts_bda)[vid];
    float4 pm = v->pos_mat;
    float4 na = v->nrm_ao;
    VsOut o;
    o.pos       = mul_rm_ptr(&ubo->view_proj[0], float4(pm.xyz, 1.0));
    o.world_pos = pm.xyz;
    o.world_nrm = normalize(na.xyz);
    o.uv_misc   = v->uv_misc;
    o.mat_ao    = float2(pm.w, na.w);
    return o;
}
