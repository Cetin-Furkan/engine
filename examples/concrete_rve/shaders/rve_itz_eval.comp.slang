#include "rve_common.slang"

[[vk::push_constant]] RvePush pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RveUniformsGpu    *u       = (RveUniformsGpu    *)pc.uniforms_bda;
    uint               b_idx   = tid.x;
    if (b_idx >= u->itz_count) {
        return;
    }

    RveNodeGpu        *nodes   = (RveNodeGpu        *)u->nodes_bda;
    RveFieldGpu       *fields  = (RveFieldGpu       *)u->fields_bda;
    RveItzBondGpu     *itz     = (RveItzBondGpu     *)u->itz_bonds_bda;
    RveGrainAnchorGpu *anchors = (RveGrainAnchorGpu *)u->anchors_bda;
    RveGrainGpu       *grains  = (RveGrainGpu       *)pc.grains_in_bda;
    RveBoxMatGpu      *mats    = (RveBoxMatGpu      *)u->box_mats_bda;

    RveItzBondGpu     b  = itz[b_idx];
    RveNodeGpu        ni = nodes[b.node_idx];
    RveGrainAnchorGpu an = anchors[b.anchor_idx];
    RveGrainGpu       gr = grains[b.grain_id];
    RveBoxMatGpu      mi = mats[ni.box_id];

    float3 yv = an.world_pos - ni.pos;
    float  yl = length(yv);
    if (yl < 1.0e-7) {
        itz[b_idx].force_on_binder = float3(0.0);
        itz[b_idx].f_normal        = 0.0;
        return;
    }
    float3 dir      = yv / yl;
    float  xi       = b.rest_len;
    float  xi_stiff = max(xi, 0.55 * u->spacing_m);
    float  e        = yl - xi;
    float  s        = e / xi_stiff;

    float theta_i = fields[b.node_idx].dilatation;
    float p_i     = fields[b.node_idx].pressure_pa;
    float inv_mi  = 1.0 / max(ni.weighted_m, 1.0e-18);

    float theta_a = an.dilatation;
    float p_a     = an.pressure_pa;
    float inv_ma  = 1.0 / max(an.weighted_m, 1.0e-18);

    float ed_i = e - (theta_i * (1.0 / 3.0)) * xi;
    float ed_a = e - (theta_a * (1.0 / 3.0)) * xi;

    float K_ij    = (2.0 * mi.bulk_K  * gr.bulk_K)  / max(mi.bulk_K  + gr.bulk_K,  1.0);
    float G_ij    = (2.0 * mi.shear_G * gr.shear_G) / max(mi.shear_G + gr.shear_G, 1.0);
    float Gf_ij   = min(mi.fracture_Gf, gr.fracture_Gf) * b.eff_scale;
    float sy0_ij  = min(mi.yield_shear, gr.yield_shear) * b.eff_scale;
    float mu_ij   = 0.5 * (mi.dp_friction + gr.dp_friction);
    float hard_ij = mi.hardening;

    // 1. Drucker-Prager pressure-dependent ITZ shear yield
    float ed_avg = 0.5 * (ed_i + ed_a);
    float ed_tr  = ed_avg - b.plastic_ed;
    float p_conf = max(0.5 * (p_i + p_a), 0.0);
    float sy_eff = sy0_ij + mu_ij * (p_conf / max(G_ij, 1.0e6));
    float ed_lim = sy_eff * xi_stiff;

    float pl_ed = b.plastic_ed;
    float dmg   = b.damage;
    if (dmg < 0.99 && abs(ed_tr) > ed_lim) {
        float excess = abs(ed_tr) - ed_lim;
        pl_ed += sign(ed_tr) * excess * (1.0 - hard_ij);
        pl_ed  = clamp(pl_ed, -0.06 * xi_stiff, 0.06 * xi_stiff);
    }

    // 2. Silling-Askari G_f cohesive tensile & shear fracture (scaled by adhesion_sand / adhesion_stone)
    float s0        = sqrt(max((5.0 * Gf_ij) / max(9.0 * K_ij * u->horizon_m, 1.0), 1.0e-10));
    float s_pl      = abs(pl_ed) / xi_stiff;
    float s_pl_crit = sy0_ij * 2.2;
    if (dmg < 1.0) {
        float d_tens = (s > s0) ? saturate((s - s0) / max(s0 * 1.25, 1.0e-5)) : 0.0;
        float d_shr  = (s_pl > s_pl_crit) ? saturate((s_pl - s_pl_crit) / max(s_pl_crit * 1.4, 1.0e-5)) : 0.0;
        float d_new  = max(dmg, max(d_tens, d_shr));
        if (d_new >= 0.96) d_new = 1.0;
        dmg = d_new;
    }

    // 3. Antisymmetric dual force density (t_i + t_a) scaled by k_scale
    float ed_e_i = ed_i - pl_ed;
    float ed_e_a = ed_a - pl_ed;
    float t_i = ((3.0 * mi.bulk_K  * theta_i * inv_mi) * xi + (15.0 * mi.shear_G * inv_mi) * ed_e_i);
    float t_a = ((3.0 * gr.bulk_K  * theta_a * inv_ma) * xi + (15.0 * gr.shear_G * inv_ma) * ed_e_a);
    float t_intact = (t_i + t_a) * b.k_scale * (1.0 - dmg);

    // Unilateral broken-bond compression (scaled by b.k_scale & min bulk modulus so debonded weak ITZ stays softer than intact)
    float t_comp = 0.0;
    if (dmg > 0.001 && e < 0.0) {
        float K_comp = min(mi.bulk_K, gr.bulk_K);
        float c_bond = (18.0 * K_comp / max(3.14159265 * pow(u->horizon_m, 4.0), 1.0e-18));
        t_comp = dmg * b.k_scale * c_bond * (e / xi_stiff);
    }

    // Kelvin-Voigt rate damping
    float3 v_rel_vec = an.world_vel - ni.vel;
    float  v_rel_n   = dot(v_rel_vec, dir);
    float  cp_g      = sqrt((gr.bulk_K + (4.0 / 3.0) * gr.shear_G) / 2650.0);
    float  cp_ij     = 0.5 * (mi.c_p + cp_g);
    float  rho_ij    = 0.5 * (mi.density + 2650.0);
    float  c_damp    = mi.damping_beta * rho_ij * cp_ij * (3.0 * (inv_mi + inv_ma) * 0.5 * xi * xi);
    float  t_damp    = c_damp * v_rel_n * ((e < 0.0) ? 1.0 : (1.0 - dmg));

    float  f_mag = (t_intact + t_comp + t_damp) * b.weight_vol_node * u->particle_vol;
    float3 f_vec = dir * f_mag;

    // Post-debond tangential Coulomb friction under compression
    if (dmg > 0.01 && e < 0.0 && f_mag < 0.0) {
        float  fn_comp = -f_mag;
        float3 vt      = v_rel_vec - dir * v_rel_n;
        float  vt_ln   = length(vt);
        if (vt_ln > 1.0e-5) {
            float m_node = 1.0 / max(ni.inv_mass, 1.0e-8);
            float kt     = 0.18 * m_node / max(u->dt_s, 1.0e-9);
            float fm     = min(b.mu_post * fn_comp * dmg, kt * vt_ln);
            f_vec += (vt / vt_ln) * fm;
        }
    }

    itz[b_idx].plastic_ed      = pl_ed;
    itz[b_idx].damage          = dmg;
    itz[b_idx].force_on_binder = f_vec;
    itz[b_idx].f_normal        = -f_mag; // positive in compression

    uint dmg_fp = uint(round(saturate(dmg) * 65536.0));
    if (dmg_fp > 0u) {
        RveBoxMetaGpu *metas = (RveBoxMetaGpu *)u->box_meta_bda;
        if (gr.is_sand != 0u) InterlockedAdd(metas[ni.box_id].itz_sand_dmg_fp,  dmg_fp);
        else                  InterlockedAdd(metas[ni.box_id].itz_stone_dmg_fp, dmg_fp);
    }
}
