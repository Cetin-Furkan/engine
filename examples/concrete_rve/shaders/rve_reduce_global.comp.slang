#include "rve_common.slang"

[[vk::push_constant]] RvePush pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x != 0u) {
        return;
    }

    RveUniformsGpu         *u      = (RveUniformsGpu         *)pc.uniforms_bda;
    RveGroundTruthFrameGpu *frames = (RveGroundTruthFrameGpu *)u->frames_bda;
    RveBoxMetaGpu          *metas  = (RveBoxMetaGpu          *)u->box_meta_bda;
    uint nb = max(u->box_count, 1u);

    RveGroundTruthFrameGpu gf = frames[1u];
    gf.box_index = 0xFFFFFFFFu;

    if (nb == 1u) {
        frames[0] = gf;
        return;
    }

    float inv_nb = 1.0 / float(nb);
    for (uint k = 0u; k < 6u; ++k) {
        gf.stress_voigt[k] = 0.0;
        gf.strain_voigt[k] = 0.0;
        gf.fabric_voigt[k] = 0.0;
    }
    for (uint k = 0u; k < 21u; ++k) {
        gf.c_eff_voigt21[k] = 0.0;
    }
    gf.grain_count          = 0u;
    gf.active_force_chains  = 0u;
    gf.volumetric_theta     = 0.0;
    gf.binder_crack_frac    = 0.0;
    gf.binder_mean_dmg      = 0.0;
    gf.itz_sand_crack_frac  = 0.0;
    gf.itz_stone_crack_frac = 0.0;
    gf.kinetic_energy_j     = 0.0;
    gf.elastic_energy_j     = 0.0;
    gf.plastic_work_j       = 0.0;
    gf.fracture_energy_j    = 0.0;

    float fab_w_tot  = 0.0;
    float act_tot    = 0.0;
    float bb_tot     = 0.0;
    float itz_sa_tot = 0.0;
    float itz_st_tot = 0.0;
    [loop]
    for (uint b = 0u; b < nb; ++b) {
        RveGroundTruthFrameGpu bf = frames[1u + b];
        float bw   = (metas[b].fabric_w_sum > 1.0e-9) ? metas[b].fabric_w_sum : 0.0;
        float actw = float(metas[b].active_node_count);
        float bbw  = float(metas[b].binder_bond_cnt);
        float saw  = float(metas[b].itz_sand_cnt);
        float stw  = float(metas[b].itz_stone_cnt);
        fab_w_tot  += bw;
        act_tot    += actw;
        bb_tot     += bbw;
        itz_sa_tot += saw;
        itz_st_tot += stw;
        gf.grain_count         += bf.grain_count;
        gf.active_force_chains += bf.active_force_chains;
        for (uint k = 0u; k < 6u; ++k) {
            gf.stress_voigt[k] += bf.stress_voigt[k] * inv_nb;
            gf.strain_voigt[k] += bf.strain_voigt[k] * inv_nb;
            gf.fabric_voigt[k] += bf.fabric_voigt[k] * bw;
        }
        for (uint k = 0u; k < 21u; ++k) {
            gf.c_eff_voigt21[k] += bf.c_eff_voigt21[k] * inv_nb;
        }
        gf.volumetric_theta     += bf.volumetric_theta     * actw;
        gf.binder_crack_frac    += bf.binder_crack_frac    * bbw;
        gf.binder_mean_dmg      += bf.binder_mean_dmg      * actw;
        gf.itz_sand_crack_frac  += bf.itz_sand_crack_frac  * saw;
        gf.itz_stone_crack_frac += bf.itz_stone_crack_frac * stw;
        gf.kinetic_energy_j     += bf.kinetic_energy_j;
        gf.elastic_energy_j     += bf.elastic_energy_j;
        gf.plastic_work_j       += bf.plastic_work_j;
        gf.fracture_energy_j    += bf.fracture_energy_j;
    }

    float inv_fw = (fab_w_tot > 1.0e-9) ? (1.0 / fab_w_tot) : 0.0;
    for (uint k = 0u; k < 6u; ++k) {
        gf.fabric_voigt[k] *= inv_fw;
    }
    gf.volumetric_theta     = (act_tot    > 0.5) ? (gf.volumetric_theta     / act_tot)    : 0.0;
    gf.binder_crack_frac    = (bb_tot     > 0.5) ? (gf.binder_crack_frac    / bb_tot)     : 0.0;
    gf.binder_mean_dmg      = (act_tot    > 0.5) ? (gf.binder_mean_dmg      / act_tot)    : 0.0;
    gf.itz_sand_crack_frac  = (itz_sa_tot > 0.5) ? (gf.itz_sand_crack_frac  / itz_sa_tot) : 0.0;
    gf.itz_stone_crack_frac = (itz_st_tot > 0.5) ? (gf.itz_stone_crack_frac / itz_st_tot) : 0.0;

    float p_hydro = -(gf.stress_voigt[0] + gf.stress_voigt[1] + gf.stress_voigt[2]) * (1.0 / 3.0);
    gf.hydrostatic_p_pa = p_hydro;

    float sxx = gf.stress_voigt[0] + p_hydro;
    float syy = gf.stress_voigt[1] + p_hydro;
    float szz = gf.stress_voigt[2] + p_hydro;
    float sxy = gf.stress_voigt[3];
    float syz = gf.stress_voigt[4];
    float szx = gf.stress_voigt[5];
    gf.von_mises_pa = sqrt(max(0.5 * ((sxx - syy)*(sxx - syy) + (syy - szz)*(syy - szz) + (szz - sxx)*(szz - sxx)) +
                               3.0 * (sxy*sxy + syz*syz + szx*szx), 0.0));

    float f_tr = (gf.fabric_voigt[0] + gf.fabric_voigt[1] + gf.fabric_voigt[2]) * (1.0 / 3.0);
    float fd0  = gf.fabric_voigt[0] - f_tr;
    float fd1  = gf.fabric_voigt[1] - f_tr;
    float fd2  = gf.fabric_voigt[2] - f_tr;
    gf.fabric_anisotropy = sqrt(max(1.5 * (fd0*fd0 + fd1*fd1 + fd2*fd2 +
                               2.0 * (gf.fabric_voigt[3]*gf.fabric_voigt[3] +
                                      gf.fabric_voigt[4]*gf.fabric_voigt[4] +
                                      gf.fabric_voigt[5]*gf.fabric_voigt[5])), 0.0));

    frames[0] = gf;
}
