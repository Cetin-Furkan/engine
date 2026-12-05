#include "gran_common.slang"

[[vk::push_constant]] GranDeepSeekPush pc;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    GranDeepSeekUniformsGpu *u = (GranDeepSeekUniformsGpu *)pc.uniforms_bda;
    uint idx = gid.x;

    uint *fine_cnt   = (uint *)u->fine_cnt_bda;
    uint *coarse_cnt = (uint *)u->coarse_cnt_bda;

    if (idx < u->fine_cells && u->fine_cnt_bda != 0u) {
        fine_cnt[idx] = 0u;
    }
    if (idx < u->coarse_cells && u->coarse_cnt_bda != 0u) {
        coarse_cnt[idx] = 0u;
    }
    if (idx < u->body_count && u->body_edge_cnt_bda != 0u) {
        uint *edge_cnt = (uint *)u->body_edge_cnt_bda;
        edge_cnt[idx] = 0u;
    }
    if (idx < u->body_count && u->solver_mode == GRAN_SOLVER_MLA) {
        uint64_t mla_out = ds_mla_out_bda(u, pc);
        if (mla_out != 0u) {
            GranMlaAccumGpu *acc = (GranMlaAccumGpu *)mla_out;
            acc[idx] = (GranMlaAccumGpu)0;
        }
    }
    bool is_final = ds_is_final(pc);
    if (is_final && u->wg_reduce_bda != 0u) {
        uint wg_div = (u->solver_mode == GRAN_SOLVER_MLA || u->solver_mode == GRAN_SOLVER_NSA) ? 64u : 16u;
        uint wgr_n  = max((u->body_count + wg_div - 1u) / wg_div, 1u);
        if (idx < wgr_n) {
            GranWgReduceGpu *wgr = (GranWgReduceGpu *)u->wg_reduce_bda;
            wgr[idx] = (GranWgReduceGpu)0;
        }
    }
    if (idx == 0u) {
        if (u->counters_bda != 0u) {
            uint *cnt = (uint *)u->counters_bda;
            cnt[0] = 0u; // pair_cnt
            cnt[1] = 0u; // edge_ref_cnt
            cnt[2] = 0u; // pruned_pairs
            cnt[3] = 0u; // substep overflow_pairs
            cnt[4] = 1u; // VkDispatchIndirectCommand #1 .x
            cnt[5] = 1u; // VkDispatchIndirectCommand #1 .y
            cnt[6] = 1u; // VkDispatchIndirectCommand #1 .z
            cnt[7] = 0u; // substep dropped_pairs
            cnt[8] = 0u; // VkDispatchIndirectCommand #2 .x (mla_overflow)
            cnt[9] = 1u; // VkDispatchIndirectCommand #2 .y
            cnt[10] = 1u; // VkDispatchIndirectCommand #2 .z
        }
        if (is_final && u->telem_bda != 0u) {
            uint sub_f = ds_substeps_frame(pc);
            if (sub_f == 0u) sub_f = u->substeps_frame;
            GranTelemGpu *tm = (GranTelemGpu *)u->telem_bda;
            tm->step_counter   += sub_f;
            tm->sim_time_s     += u->dt_s * float(sub_f);
            tm->vibe_phase      = ds_vibe_phase(pc);
            tm->total_contacts  = 0u;
            tm->gg_contacts     = 0u;
            tm->gs_contacts     = 0u;
            tm->ss_contacts     = 0u;
            tm->wall_contacts   = 0u;
            tm->bodies_in_box   = 0u;
            tm->solid_vol_mm3_u = 0u;
            tm->ke_uj_u         = 0u;
            tm->max_h_mm_u      = 0u;
            tm->active_bodies   = 0u;
            tm->vol_y_moment_u  = 0u;
            [loop]
            for (uint c = 0u; c < 16u; ++c) {
                tm->col_h_mm[c] = 0u;
            }
        }
    }
}
