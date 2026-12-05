#include "rve_meta_common.slang"

[[vk::push_constant]] RveMetaPush pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RveMetaUniformsGpu *u = (RveMetaUniformsGpu *)pc.uniforms_bda;
    uint i = tid.x;
    if (i < u->anchor_count && pc.step_idx > 0u) {
        RveGrainAnchorGpu *anchors = (RveGrainAnchorGpu *)u->anchors_bda;
        RveGrainGpu       *grains  = (RveGrainGpu       *)pc.grains_in_bda;
        RveGrainAnchorGpu  an      = anchors[i];
        RveGrainGpu        gr      = grains[an.grain_id];
        float3 rw = quat_rot(gr.quat, an.local_pos * gr.radius);
        anchors[i].world_pos = gr.pos + rw;
        anchors[i].world_vel = gr.vel + cross(gr.omega, rw);
    }
}
