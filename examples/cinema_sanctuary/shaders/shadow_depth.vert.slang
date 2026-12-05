#include "cinema_common.slang"

struct ShadowPush {
    uint64_t ubo_bda;
    uint64_t verts_bda;
};
[[vk::push_constant]] ShadowPush pc;

[shader("vertex")]
float4 main(uint vid : SV_VertexID) : SV_Position {
    CinemaFrameUbo *ubo = (CinemaFrameUbo *)pc.ubo_bda;
    ArchVertex     *v   = &((ArchVertex *)pc.verts_bda)[vid];
    return mul_rm_ptr(&ubo->shadow_vp[0], float4(v->pos_mat.xyz, 1.0));
}
