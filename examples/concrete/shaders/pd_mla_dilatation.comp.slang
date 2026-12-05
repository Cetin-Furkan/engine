#include "pd_common.slang"

[[vk::push_constant]] ConcreteDsPush pc;

// Pass 0 (MLA-PD):
// - Lane 0 snapshots finalized sensor totals into oscilloscope ring + arrival detection
// - Reconstructs j via 9-bit lattice delta, computes exact FP32 rest_len & weight_vol
//   from rest_pos (zero pre-strain error!), unpacks damage from 8B ConcreteBondMlaGpu,
//   and accumulates volumetric dilatation theta_i in strict FP32.

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    ConcreteDeepSeekUniformsGpu *u = (ConcreteDeepSeekUniformsGpu *)pc.uniforms_bda;
    uint i = tid.x;

    if (i == 0u) {
        ConcreteSensorGpu *sen = (ConcreteSensorGpu *)u->sensor_bda;
        uint cur_step = sen->step_counter;
        if (cur_step > 0u) {
            float top_kn = float(sen->top_force_n_i) * 0.001;
            float bot_kn = float(sen->bot_force_n_i) * 0.001;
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
                ConcreteHistSample *hist = (ConcreteHistSample *)u->hist_bda;
                hist[slot].time_us           = sen->sim_time_s * 1.0e6;
                hist[slot].top_kn            = top_kn;
                hist[slot].bot_kn            = bot_kn;
                hist[slot].gravel_lead_ratio = lead;
                sen->hist_head = sen->hist_head + 1u;
            }
        }
        sen->step_counter       = cur_step + 1u;
        sen->sim_time_s         = sen->sim_time_s + u->dt_s;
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

    if (i >= u->particle_count) {
        return;
    }

    ConcreteParticleGpu *parts  = (ConcreteParticleGpu *)u->particles_bda;
    ConcreteFieldGpu    *fields = (ConcreteFieldGpu    *)u->fields_bda;
    ConcreteBondMlaGpu  *bonds  = (ConcreteBondMlaGpu  *)u->bonds_bda;
    ConcreteMatGpu      *mats   = (ConcreteMatGpu      *)u->mats_bda;
    float4              *disp   = (float4              *)u->disp_bda;

    ConcreteParticleGpu pi = parts[i];
    float3 ui     = disp[i].xyz;
    uint   base_b = i * k_mla_neighbors;
    uint   bcnt   = min(pi.bond_count, k_mla_neighbors);

    bool fp16_acc     = (u->ablation_flags & k_ablation_fp16_accum) != 0u;
    bool coarse_quant = (u->ablation_flags & k_ablation_coarse_quant) != 0u;
    uint  gn          = u->grid_n;
    float horizon_m   = u->horizon_m;
    float inv_horizon = 1.0 / horizon_m;
    float spacing_m   = u->spacing_m;
    float p_vol       = u->particle_vol;

    float theta_num = 0.0;
    [loop]
    for (uint k = 0u; k < bcnt; ++k) {
        ConcreteBondMlaGpu b = bonds[base_b + k];
        uint j = decode_mla_nbr_idx(i, gn, b.pk_topo);

        float3 d0 = parts[j].rest_pos - pi.rest_pos;
        float  xi = 0.0;
        float  e  = 0.0;
        if (coarse_quant) {
            uint rq = (b.pk_topo >> 26u) & 0x3Fu;
            xi = max((float(rq) * (1.0 / 63.0)) * horizon_m, spacing_m * 0.5);
            e  = length(parts[j].pos - pi.pos) - xi;
        } else {
            float3 du = disp[j].xyz - ui;
            xi = length(d0);
            float yl = length(d0 + du);
            e  = (2.0 * dot(d0, du) + dot(du, du)) / max(yl + xi, 1.0e-12);
        }
        float q = max(1.0 - (xi * inv_horizon), 0.05);
        float wv = (q * q) * p_vol;

        float eff_e = e;
        if (b.pk_state != 0u) {
            float pl_ed = 0.0, dmg = 0.0;
            unpack_bond_state(b.pk_state, horizon_m, coarse_quant, pl_ed, dmg);
            eff_e = (dmg >= 0.99) ? min(e, 0.0) : (e * (1.0 - dmg) + min(e, 0.0) * dmg);
        }
        float term  = wv * xi * eff_e;
        if (fp16_acc) {
            theta_num = quant_fp16_val(theta_num + quant_fp16_val(term));
        } else {
            theta_num += term;
        }
    }

    float theta = (3.0 / max(pi.weighted_m, 1.0e-18)) * theta_num;
    theta = clamp(theta, -0.25, 0.25);

    ConcreteMatGpu mi = mats[min(pi.phase, 2u)];
    fields[i].dilatation  = theta;
    fields[i].pressure_pa = -mi.bulk_K * theta;
    fields[i].pad1        = pi.weighted_m;
}
