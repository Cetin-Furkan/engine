#include "rve_common.slang"

[[vk::push_constant]] RvePush pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RveUniformsGpu *u = (RveUniformsGpu *)pc.uniforms_bda;
    uint i = tid.x;

    // 1. Insert active binder nodes into spatial grid cells
    if (i < u->node_count) {
        RveNodeGpu *nodes = (RveNodeGpu *)u->nodes_bda;
        RveNodeGpu  ni    = nodes[i];
        if (ni.node_type == RVE_NODE_BINDER) {
            int3  c        = world_to_cell(u, ni.pos);
            uint  cidx     = cell_linear_idx(u, c);
            uint *grid_cnt = (uint *)u->grid_cnt_bda;
            uint *grid_ids = (uint *)u->grid_ids_bda;

            uint slot = 0u;
            InterlockedAdd(grid_cnt[cidx], 1u, slot);
            if (slot < u->cell_cap) {
                grid_ids[cidx * u->cell_cap + slot] = i;
            }
        }
    }

    // 2. Refresh grain surface anchor world positions & velocities from grains_in (keep exact CPU rest coords on step 0)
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
