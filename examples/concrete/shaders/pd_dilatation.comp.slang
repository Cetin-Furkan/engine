#include "pd_common.slang"

[[vk::push_constant]] PdPush pc;

// Pass 0:
//  - Lane 0 snapshots finalized sensor totals from the previous substep into the
//    GPU oscilloscope history ring and detects exact microsecond bottom wave arrival,
//    then resets the per-substep integer accumulators cleanly (zero cross-WG races!).
//  - All lanes compute exact 3D Ordinary State-Based Peridynamics weighted volumetric
//    dilatation theta_i and hydrostatic pressure p_i = -K_i * theta_i across each
//    particle's non-local horizon H_i.

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;

    if (i == 0u) {
        ConcreteSensorGpu *sen = (ConcreteSensorGpu *)pc.sensor_bda;
        uint cur_step = sen->step_counter;
        if (cur_step > 0u) {
            float top_kn = float(sen->top_force_n_i) * 0.001;
            float bot_kn = float(sen->bot_force_n_i) * 0.001;
            // Record exact microsecond step when reflected bottom anvil reaction exceeds 0.45 kN
            if (sen->arrival_step_u == 0u && bot_kn >= 0.45) {
                sen->arrival_step_u = cur_step;
            }
            if (pc.record_hist != 0u) {
                float gb_avg = (sen->gravel_bot_cnt_u > 0u)
                    ? (float(sen->gravel_bot_kpa_u) / float(sen->gravel_bot_cnt_u)) : 0.0;
                float mm_avg = (sen->mortar_mid_cnt_u > 0u)
                    ? (float(sen->mortar_mid_kpa_u) / float(sen->mortar_mid_cnt_u)) : 0.0;
                float lead = (mm_avg > 15.0) ? clamp(gb_avg / mm_avg, 0.2, 4.0) : 1.0;

                uint slot = sen->hist_head % k_history_len;
                ConcreteHistSample *hist = (ConcreteHistSample *)pc.hist_bda;
                hist[slot].time_us           = sen->sim_time_s * 1.0e6;
                hist[slot].top_kn            = top_kn;
                hist[slot].bot_kn            = bot_kn;
                hist[slot].gravel_lead_ratio = lead;
                sen->hist_head = sen->hist_head + 1u;
            }
        }
        // Reset per-substep accumulators BEFORE Pass 1 & Pass 2 (separated by Sync2 barrier!)
        sen->step_counter       = cur_step + 1u;
        sen->sim_time_s         = sen->sim_time_s + pc.dt_s;
        sen->top_force_n_i      = 0;
        sen->bot_force_n_i      = 0;
        sen->broken_bonds_u     = 0u;
        sen->yielded_bonds_u    = 0u;
        sen->max_pressure_kpa_u = 0u;
        sen->gravel_bot_kpa_u   = 0u;
        sen->gravel_bot_cnt_u   = 0u;
        sen->mortar_mid_kpa_u   = 0u;
        sen->mortar_mid_cnt_u   = 0u;
    }

    if (i >= pc.particle_count) {
        return;
    }

    ConcreteParticleGpu *parts  = (ConcreteParticleGpu *)pc.particles_bda;
    ConcreteFieldGpu    *fields = (ConcreteFieldGpu *)pc.fields_bda;
    ConcreteBondGpu     *bonds  = (ConcreteBondGpu *)pc.bonds_bda;
    ConcreteMatGpu      *mats   = (ConcreteMatGpu *)pc.mats_bda;
    float4              *disp   = (float4 *)pc.disp_bda;

    ConcreteParticleGpu pi = parts[i];
    float3 ui     = disp[i].xyz;
    uint   base_b = i * k_max_neighbors;
    uint   bcnt   = min(pi.bond_count, k_max_neighbors);

    float theta_num = 0.0;
    for (uint k = 0u; k < bcnt; ++k) {
        ConcreteBondGpu b = bonds[base_b + k];
        ConcreteParticleGpu pjp = parts[b.nbr_idx];
        float3 d0 = pjp.rest_pos - pi.rest_pos;
        float3 du = disp[b.nbr_idx].xyz - ui;
        float  xi = length(d0);
        float  yl = length(d0 + du);
        float  e  = (2.0 * dot(d0, du) + dot(du, du)) / max(yl + xi, 1.0e-12);
        // Broken bonds only contribute to volumetric compression (unilateral crushed-rubble contact)
        float eff_e = (b.damage >= 0.99) ? min(e, 0.0) : (e * (1.0 - b.damage) + min(e, 0.0) * b.damage);
        theta_num += b.weight_vol * xi * eff_e;
    }

    float theta = (3.0 / max(pi.weighted_m, 1.0e-18)) * theta_num;
    theta = clamp(theta, -0.25, 0.25);

    ConcreteMatGpu mi = mats[min(pi.phase, 2u)];
    fields[i].dilatation  = theta;
    fields[i].pressure_pa = -mi.bulk_K * theta; // Positive = compressive pressure [Pa]
}
