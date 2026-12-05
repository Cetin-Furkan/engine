#include "rve_common.slang"

[[vk::push_constant]] RvePush pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RveUniformsGpu *u = (RveUniformsGpu *)pc.uniforms_bda;
    uint idx = tid.x;

    if (idx == 0u) {
        RveSimStateGpu *st = (RveSimStateGpu *)u->state_bda;
        st->top_force_n_i         = 0;
        st->bot_force_n_i         = 0;
        st->active_contacts_u     = 0u;
        st->broken_binder_u       = 0u;
        st->broken_itz_u          = 0u;
        st->active_force_chains_u = 0u;
    }

    uint total_cells = u->grid_cx * u->grid_cy * u->grid_cz;
    if (idx < total_cells) {
        uint *grid_cnt = (uint *)u->grid_cnt_bda;
        grid_cnt[idx] = 0u;
    }

    if (idx < u->box_count) {
        RveBoxMetaGpu *metas = (RveBoxMetaGpu *)u->box_meta_bda;
        metas[idx].itz_sand_dmg_fp  = 0u;
        metas[idx].itz_stone_dmg_fp = 0u;
    }
}
