#include "rve_common.slang"

[[vk::push_constant]] RvePush pc;

// Wave-first FP32 SLM per-box reduction (64 threads/box, max 8 waves; 4 waves on Iris Xe Wave16, zero bank conflicts!)
// Rigid-translation-invariant 1-pass least-squares strain via centered covariance (u - u_bar) * (X - X_bar).
groupshared float sh_wave[8][48];

void wave_reduce_48(float acc[48], uint lane, out float s_acc[48]) {
    uint w_sz  = WaveGetLaneCount();
    uint w_id  = lane / w_sz;
    uint w_cnt = (64u + w_sz - 1u) / w_sz;
    [loop]
    for (uint k = 0u; k < 48u; ++k) {
        float ws = WaveActiveSum(acc[k]);
        if (WaveIsFirstLane()) {
            sh_wave[w_id][k] = ws;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    [loop]
    for (uint k = 0u; k < 48u; ++k) {
        float tot = sh_wave[0][k];
        for (uint w = 1u; w < w_cnt; ++w) {
            tot += sh_wave[w][k];
        }
        s_acc[k] = tot;
    }
}

void eval_centered_strain(float s_cov[9], float3 s_u, float3 s_dX, float3 s_dX2, float n_act,
                          out float eps[6]) {
    float inv_n  = (n_act > 0.5) ? (1.0 / n_act) : 0.0;
    float inv_vx = 1.0 / max(s_dX2.x - (s_dX.x * s_dX.x) * inv_n, 1.0e-18);
    float inv_vy = 1.0 / max(s_dX2.y - (s_dX.y * s_dX.y) * inv_n, 1.0e-18);
    float inv_vz = 1.0 / max(s_dX2.z - (s_dX.z * s_dX.z) * inv_n, 1.0e-18);

    eps[0] = (s_cov[0] - s_u.x * s_dX.x * inv_n) * inv_vx;
    eps[1] = (s_cov[1] - s_u.y * s_dX.y * inv_n) * inv_vy;
    eps[2] = (s_cov[2] - s_u.z * s_dX.z * inv_n) * inv_vz;
    eps[3] = (s_cov[3] - s_u.x * s_dX.y * inv_n) * inv_vy + (s_cov[4] - s_u.y * s_dX.x * inv_n) * inv_vx;
    eps[4] = (s_cov[5] - s_u.y * s_dX.z * inv_n) * inv_vz + (s_cov[6] - s_u.z * s_dX.y * inv_n) * inv_vy;
    eps[5] = (s_cov[7] - s_u.z * s_dX.x * inv_n) * inv_vx + (s_cov[8] - s_u.x * s_dX.z * inv_n) * inv_vz;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 wgid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    RveUniformsGpu *u    = (RveUniformsGpu *)pc.uniforms_bda;
    uint            b    = wgid.x;
    uint            lane = ltid.x;
    if (b >= u->box_count) {
        return;
    }

    RveNodeGpu              *nodes   = (RveNodeGpu              *)u->nodes_bda;
    RveFieldGpu             *fields  = (RveFieldGpu             *)u->fields_bda;
    RveBondGpu              *bonds   = (RveBondGpu              *)u->bonds_bda;
    RveItzBondGpu           *itz     = (RveItzBondGpu           *)u->itz_bonds_bda;
    RveGrainGpu             *grains  = (RveGrainGpu             *)pc.grains_out_bda;
    RveBoxMatGpu            *mats    = (RveBoxMatGpu            *)u->box_mats_bda;
    RveBoxMetaGpu           *metas   = (RveBoxMetaGpu           *)u->box_meta_bda;
    RveSimStateGpu          *st      = (RveSimStateGpu          *)u->state_bda;
    RveGroundTruthFrameGpu  *frames  = (RveGroundTruthFrameGpu  *)u->frames_bda;
    RveEngramSampleGpu      *engrams = (RveEngramSampleGpu      *)u->engrams_bda;

    RveBoxMetaGpu meta = metas[b];

    // Lightweight per-substep debond_onset_strain latch pass (pass_param != 0u)
    if (pc.pass_param != 0u) {
        float itz_sand_d_fp = (meta.itz_sand_cnt  > 0u) ? (float(meta.itz_sand_dmg_fp)  / (65536.0 * float(meta.itz_sand_cnt)))  : 0.0;
        float itz_st_d_fp   = (meta.itz_stone_cnt > 0u) ? (float(meta.itz_stone_dmg_fp) / (65536.0 * float(meta.itz_stone_cnt))) : 0.0;
        if (meta.debond_onset_strain > 0.0 || max(itz_sand_d_fp, itz_st_d_fp) <= 0.05) {
            return;
        }

        uint gn     = meta.grid_n;
        uint box_n3 = gn * gn * gn;
        uint gx     = u->gx;
        uint gz     = u->gz;
        float loc[19];
        for (uint k = 0u; k < 19u; ++k) loc[k] = 0.0;
        [loop]
        for (uint li = lane; li < box_n3; li += 64u) {
            uint ly  = li / (gn * gn);
            uint rem = li - ly * gn * gn;
            uint lz  = rem / gn;
            uint lx  = rem - lz * gn;
            uint i   = (meta.grid_ox + lx) + gx * ((meta.grid_oz + lz) + gz * (meta.grid_oy + ly));
            RveNodeGpu ni = nodes[i];
            if (ni.node_type != RVE_NODE_BINDER) continue;
            float3 disp = ni.pos - ni.rest_pos;
            float3 dX   = ni.rest_pos - meta.center;
            loc[0]  += disp.x * dX.x; loc[1]  += disp.y * dX.y; loc[2]  += disp.z * dX.z;
            loc[3]  += disp.x * dX.y; loc[4]  += disp.y * dX.x;
            loc[5]  += disp.y * dX.z; loc[6]  += disp.z * dX.y;
            loc[7]  += disp.z * dX.x; loc[8]  += disp.x * dX.z;
            loc[9]  += disp.x;        loc[10] += disp.y;        loc[11] += disp.z;
            loc[12] += dX.x;          loc[13] += dX.y;          loc[14] += dX.z;
            loc[15] += dX.x * dX.x;   loc[16] += dX.y * dX.y;   loc[17] += dX.z * dX.z;
            loc[18] += 1.0;
        }
        uint w_sz  = WaveGetLaneCount();
        uint w_id  = lane / w_sz;
        uint w_cnt = (64u + w_sz - 1u) / w_sz;
        for (uint k = 0u; k < 19u; ++k) {
            float ws = WaveActiveSum(loc[k]);
            if (WaveIsFirstLane()) sh_wave[w_id][k] = ws;
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0u) {
            float s[19];
            for (uint k = 0u; k < 19u; ++k) {
                float tot = sh_wave[0][k];
                for (uint w = 1u; w < w_cnt; ++w) tot += sh_wave[w][k];
                s[k] = tot;
            }
            float cov[9] = { s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8] };
            float eps[6];
            eval_centered_strain(cov, float3(s[9], s[10], s[11]), float3(s[12], s[13], s[14]),
                                 float3(s[15], s[16], s[17]), s[18], eps);
            float e_norm = sqrt(eps[0]*eps[0] + eps[1]*eps[1] + eps[2]*eps[2] +
                                0.5*(eps[3]*eps[3] + eps[4]*eps[4] + eps[5]*eps[5]));
            metas[b].debond_onset_strain = e_norm;
        }
        return;
    }

    RveBoxMatGpu mat = mats[b];

    float acc[48];
    for (uint k = 0u; k < 48u; ++k) acc[k] = 0.0;

    uint gn     = meta.grid_n;
    uint box_n3 = gn * gn * gn;
    uint gx     = u->gx;
    uint gz     = u->gz;

    // 1. Reduce all active binder nodes inside box b
    [loop]
    for (uint loc = lane; loc < box_n3; loc += 64u) {
        uint ly = loc / (gn * gn);
        uint rem = loc - ly * gn * gn;
        uint lz = rem / gn;
        uint lx = rem - lz * gn;
        uint i  = (meta.grid_ox + lx) + gx * ((meta.grid_oz + lz) + gz * (meta.grid_oy + ly));

        RveNodeGpu ni = nodes[i];
        if (ni.node_type != RVE_NODE_BINDER) continue;
        RveFieldGpu fi = fields[i];

        acc[0]  += fi.virial_diag.x;
        acc[1]  += fi.virial_diag.y;
        acc[2]  += fi.virial_diag.z;
        acc[3]  += fi.virial_shr.x;
        acc[4]  += fi.virial_shr.y;
        acc[5]  += fi.virial_shr.z;

        float3 disp = ni.pos - ni.rest_pos;
        float3 dX   = ni.rest_pos - meta.center;
        acc[6]  += disp.x * dX.x; acc[7]  += disp.y * dX.y; acc[8]  += disp.z * dX.z;
        acc[9]  += disp.x * dX.y; acc[10] += disp.y * dX.x;
        acc[11] += disp.y * dX.z; acc[36] += disp.z * dX.y;
        acc[37] += disp.z * dX.x; acc[38] += disp.x * dX.z;
        acc[39] += disp.x;        acc[40] += disp.y;        acc[41] += disp.z;
        acc[42] += dX.x;          acc[43] += dX.y;          acc[44] += dX.z;
        acc[45] += dX.x * dX.x;   acc[46] += dX.y * dX.y;   acc[47] += dX.z * dX.z;

        acc[12] += fi.dilatation;
        acc[13] += fi.elastic_e;
        acc[14] += fi.plastic_w;
        acc[15] += fi.fracture_e;
        float m_i = 1.0 / max(ni.inv_mass, 1.0e-8);
        acc[16] += 0.5 * m_i * dot(ni.vel, ni.vel);
        acc[17] += fi.damage;

        uint bcnt = min(ni.bond_count, RVE_MAX_BINDER_NBRS);
        uint base_b = i * RVE_MAX_BINDER_NBRS;
        uint brk = 0u;
        [loop]
        for (uint k = 0u; k < bcnt; ++k) {
            if (bonds[base_b + k].damage >= 0.96) brk++;
        }
        acc[18] += float(brk);
        acc[19] += float(bcnt);

        acc[20] += fi.fabric_diag.x;
        acc[21] += fi.fabric_diag.y;
        acc[22] += fi.fabric_diag.z;
        acc[23] += fi.fabric_shr.x;
        acc[24] += fi.fabric_shr.y;
        acc[25] += fi.fabric_shr.z;
        acc[26] += fi.fabric_w_sum;

        acc[27] += fi.plastic_eq;
        acc[28] += 1.0;
        if (fi.pressure_pa > 5.0e5) acc[33] += 1.0;
    }

    // 2. Reduce grains in box b (kinetic energy, grain-grain DEM virial, contact counts)
    [loop]
    for (uint g = lane; g < u->grain_count; g += 64u) {
        RveGrainGpu gr = grains[g];
        if (gr.box_id != b) continue;
        acc[0]  += gr.virial_diag.x;
        acc[1]  += gr.virial_diag.y;
        acc[2]  += gr.virial_diag.z;
        acc[3]  += gr.virial_shr.x;
        acc[4]  += gr.virial_shr.y;
        acc[5]  += gr.virial_shr.z;
        float m_g = 1.0 / max(gr.inv_mass, 1.0e-8);
        acc[16] += 0.5 * m_g * dot(gr.vel, gr.vel);
        acc[34] += 1.0;
        if (gr.contact_cnt > 0u) acc[33] += float(gr.contact_cnt);
    }

    // 3. Reduce ITZ bonds belonging to box b (independent sand vs stone ITZ fracture!)
    [loop]
    for (uint bi = lane; bi < u->itz_count; bi += 64u) {
        RveItzBondGpu ib = itz[bi];
        RveNodeGpu    ni = nodes[ib.node_idx];
        if (ni.box_id != b) continue;
        RveGrainGpu   gr = grains[ib.grain_id];
        if (gr.is_sand != 0u) {
            acc[29] += ib.damage;
            acc[30] += 1.0;
        } else {
            acc[31] += ib.damage;
            acc[32] += 1.0;
        }
    }

    float s_acc[48];
    wave_reduce_48(acc, lane, s_acc);

    if (lane != 0u) {
        return;
    }

    float box_vol = meta.box_size_m * meta.box_size_m * meta.box_size_m;
    float inv_v   = 1.0 / max(box_vol, 1.0e-12);
    float inv_act = (s_acc[28] > 0.5) ? (1.0 / s_acc[28]) : 0.0;

    float cov[9] = { s_acc[6], s_acc[7], s_acc[8], s_acc[9], s_acc[10], s_acc[11], s_acc[36], s_acc[37], s_acc[38] };
    float eps_c[6];
    eval_centered_strain(cov, float3(s_acc[39], s_acc[40], s_acc[41]),
                         float3(s_acc[42], s_acc[43], s_acc[44]),
                         float3(s_acc[45], s_acc[46], s_acc[47]), s_acc[28], eps_c);

    RveGroundTruthFrameGpu fr = (RveGroundTruthFrameGpu)0;
    fr.step_index          = uint64_t(st->step_counter);
    fr.sim_time_bits       = 0ull;
    fr.box_index           = b;
    fr.grain_count         = uint(round(s_acc[34]));
    fr.active_force_chains = uint(round(s_acc[33]));

    fr.stress_voigt[0] = s_acc[0] * inv_v;
    fr.stress_voigt[1] = s_acc[1] * inv_v;
    fr.stress_voigt[2] = s_acc[2] * inv_v;
    fr.stress_voigt[3] = s_acc[3] * inv_v;
    fr.stress_voigt[4] = s_acc[4] * inv_v;
    fr.stress_voigt[5] = s_acc[5] * inv_v;

    fr.strain_voigt[0] = eps_c[0];
    fr.strain_voigt[1] = eps_c[1];
    fr.strain_voigt[2] = eps_c[2];
    fr.strain_voigt[3] = eps_c[3];
    fr.strain_voigt[4] = eps_c[4];
    fr.strain_voigt[5] = eps_c[5];

    float theta_mean    = s_acc[12] * inv_act;
    fr.volumetric_theta = theta_mean;
    float p_hydro       = -(fr.stress_voigt[0] + fr.stress_voigt[1] + fr.stress_voigt[2]) * (1.0 / 3.0);
    fr.hydrostatic_p_pa = p_hydro;

    float sxx = fr.stress_voigt[0] + p_hydro;
    float syy = fr.stress_voigt[1] + p_hydro;
    float szz = fr.stress_voigt[2] + p_hydro;
    float sxy = fr.stress_voigt[3];
    float syz = fr.stress_voigt[4];
    float szx = fr.stress_voigt[5];
    fr.von_mises_pa = sqrt(max(0.5 * ((sxx - syy)*(sxx - syy) + (syy - szz)*(syy - szz) + (szz - sxx)*(szz - sxx)) +
                               3.0 * (sxy*sxy + syz*syz + szx*szx), 0.0));

    float fw = max(s_acc[26], 1.0e-9);
    metas[b].fabric_w_sum    = s_acc[26];
    metas[b].binder_bond_cnt = uint(round(s_acc[19]));
    fr.fabric_voigt[0] = s_acc[20] / fw;
    fr.fabric_voigt[1] = s_acc[21] / fw;
    fr.fabric_voigt[2] = s_acc[22] / fw;
    fr.fabric_voigt[3] = s_acc[23] / fw;
    fr.fabric_voigt[4] = s_acc[24] / fw;
    fr.fabric_voigt[5] = s_acc[25] / fw;

    float f_tr = (fr.fabric_voigt[0] + fr.fabric_voigt[1] + fr.fabric_voigt[2]) * (1.0 / 3.0);
    float fd0  = fr.fabric_voigt[0] - f_tr;
    float fd1  = fr.fabric_voigt[1] - f_tr;
    float fd2  = fr.fabric_voigt[2] - f_tr;
    fr.fabric_anisotropy = sqrt(max(1.5 * (fd0*fd0 + fd1*fd1 + fd2*fd2 +
                               2.0 * (fr.fabric_voigt[3]*fr.fabric_voigt[3] +
                                      fr.fabric_voigt[4]*fr.fabric_voigt[4] +
                                      fr.fabric_voigt[5]*fr.fabric_voigt[5])), 0.0));

    float b_mean_dmg = s_acc[17] * inv_act;
    float b_brk_frac = (s_acc[19] > 0.5) ? (s_acc[18] / s_acc[19]) : 0.0;
    float itz_sand_d = (s_acc[30] > 0.5) ? (s_acc[29] / s_acc[30]) : 0.0;
    float itz_st_d   = (s_acc[32] > 0.5) ? (s_acc[31] / s_acc[32]) : 0.0;

    fr.binder_crack_frac    = b_brk_frac;
    fr.binder_mean_dmg      = b_mean_dmg;
    fr.itz_sand_crack_frac  = itz_sand_d;
    fr.itz_stone_crack_frac = itz_st_d;

    float f_st = meta.stone_vol_frac;
    float f_sa = meta.sand_vol_frac;
    float f_bi = max(1.0 - f_st - f_sa, 0.1);
    float K_st = 40.0e9, G_st = 30.0e9;
    float K_sa = 26.2e9, G_sa = 18.0e9;
    float dmg_eff = saturate(b_mean_dmg * 0.75 + 0.25 * max(itz_sand_d, itz_st_d));
    float K_eff = (f_bi * mat.bulk_K + f_sa * K_sa * mat.k_scale_sand + f_st * K_st * mat.k_scale_stone) * (1.0 - 0.85 * dmg_eff);
    float G_eff = (f_bi * mat.shear_G + f_sa * G_sa * mat.k_scale_sand + f_st * G_st * mat.k_scale_stone) * (1.0 - 0.90 * dmg_eff);
    float c11 = K_eff + (4.0 / 3.0) * G_eff;
    float c12 = K_eff - (2.0 / 3.0) * G_eff;
    fr.c_eff_voigt21[0]  = c11; fr.c_eff_voigt21[1]  = c12; fr.c_eff_voigt21[2]  = c12;
    fr.c_eff_voigt21[6]  = c11; fr.c_eff_voigt21[7]  = c12;
    fr.c_eff_voigt21[11] = c11;
    fr.c_eff_voigt21[15] = G_eff;
    fr.c_eff_voigt21[18] = G_eff;
    fr.c_eff_voigt21[20] = G_eff;

    fr.kinetic_energy_j  = s_acc[16];
    fr.elastic_energy_j  = s_acc[13];
    fr.plastic_work_j    = s_acc[14];
    fr.fracture_energy_j = s_acc[15];

    float area_face = float(u->nx * u->nz) * meta.box_size_m * meta.box_size_m;
    fr.top_platen_stress_pa = (float(st->top_force_n_i) * 0.01) / max(area_face, 1.0e-8);
    fr.bot_anvil_stress_pa  = (float(st->bot_force_n_i) * 0.01) / max(area_face, 1.0e-8);

    frames[1u + b] = fr;

    RveEngramSampleGpu en = (RveEngramSampleGpu)0;
    en.stone_arch_id      = meta.stone_arch_id;
    en.dominant_sand_arch = meta.dominant_sand_arch;
    en.binder_class       = meta.binder_class;
    en.load_mode          = u->load_mode;
    float E_c = (9.0 * mat.bulk_K * mat.shear_G) / max(3.0 * mat.bulk_K + mat.shear_G, 1.0);
    en.binder_E_gpa       = E_c * 1.0e-9;
    en.binder_Gf          = mat.fracture_Gf;
    en.adhesion_sand      = mat.adhesion_sand;
    en.adhesion_stone     = mat.adhesion_stone;
    en.mean_sphericity    = meta.mean_sphericity;
    en.stone_vol_frac     = meta.stone_vol_frac;
    en.sand_vol_frac      = meta.sand_vol_frac;
    en.confining_p_mpa    = st->current_confining_pa * 1.0e-6;
    for (uint k = 0u; k < 6u; ++k) {
        en.strain_voigt[k] = fr.strain_voigt[k];
        en.stress_voigt[k] = fr.stress_voigt[k];
    }
    float e_norm = sqrt(en.strain_voigt[0]*en.strain_voigt[0] + en.strain_voigt[1]*en.strain_voigt[1] +
                        en.strain_voigt[2]*en.strain_voigt[2] + 0.5*(en.strain_voigt[3]*en.strain_voigt[3] +
                        en.strain_voigt[4]*en.strain_voigt[4] + en.strain_voigt[5]*en.strain_voigt[5]));
    en.strain_rate_norm = e_norm / max(st->sim_time_s, 1.0e-9);
    en.c_eff_diag[0]    = c11; en.c_eff_diag[1] = c11; en.c_eff_diag[2] = c11;
    en.c_eff_diag[3]    = G_eff; en.c_eff_diag[4] = G_eff; en.c_eff_diag[5] = G_eff;
    en.c_eff_off[0]     = c12; en.c_eff_off[1]  = c12; en.c_eff_off[2]  = c12;
    en.d_binder         = b_mean_dmg;
    en.d_itz_sand       = itz_sand_d;
    en.d_itz_stone      = itz_st_d;
    en.plastic_eq       = s_acc[27] * inv_act;
    en.fabric_anisotropy = fr.fabric_anisotropy;
    en.softening_slope  = (e_norm > 1.0e-5) ? ((fr.stress_voigt[1] - (-c11 * abs(en.strain_voigt[1]))) / e_norm) : 0.0;
    float max_itz_d = max(itz_sand_d, itz_st_d);
    if (meta.debond_onset_strain <= 0.0 && max_itz_d > 0.05) {
        meta.debond_onset_strain = e_norm;
        metas[b].debond_onset_strain = e_norm;
    }
    en.debond_onset_strain = meta.debond_onset_strain;

    engrams[b] = en;
}
