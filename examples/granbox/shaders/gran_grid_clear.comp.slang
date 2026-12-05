#include "gran_common.slang"

[[vk::push_constant]] GranDemPush pc;

// Lightweight 1-thread telemetry counter & frame-accumulator reset before final substep!
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x == 0u) {
        uint substeps_n = pc.pad0 & 0xFFFFu;
        GranTelemGpu *tm = (GranTelemGpu *)pc.telem_bda;
        tm->step_counter   += substeps_n;
        tm->sim_time_s     += pc.dt_s * float(substeps_n);
        tm->vibe_phase      = pc.vibe_phase;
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
