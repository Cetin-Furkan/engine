#include "rve_common.slang"

[[vk::push_constant]] RvePush pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RveUniformsGpu      *u       = (RveUniformsGpu      *)pc.uniforms_bda;
    uint                 i       = tid.x;
    if (i >= u->node_count) {
        return;
    }

    RveNodeGpu          *nodes   = (RveNodeGpu          *)u->nodes_bda;
    RveFieldGpu         *fields  = (RveFieldGpu         *)u->fields_bda;
    RveBondGpu          *bonds   = (RveBondGpu          *)u->bonds_bda;
    RveItzBondGpu       *itz     = (RveItzBondGpu       *)u->itz_bonds_bda;
    uint                *n_itz   = (uint                *)u->node_itz_idx_bda;
    RveGrainGpu         *grains  = (RveGrainGpu         *)pc.grains_in_bda;
    RveGranShapeSpecGpu *specs   = (RveGranShapeSpecGpu *)u->specs_bda;
    RveGranRecipeGpu    *recipes = (RveGranRecipeGpu    *)u->recipes_bda;
    RveBoxMatGpu        *mats    = (RveBoxMatGpu        *)u->box_mats_bda;
    RveSimStateGpu      *st      = (RveSimStateGpu      *)u->state_bda;

    RveNodeGpu ni = nodes[i];
    if (ni.node_type != RVE_NODE_BINDER) {
        fields[i].force        = float3(0.0);
        fields[i].shear_pa     = 0.0;
        fields[i].plastic_eq   = 0.0;
        fields[i].damage       = 0.0;
        fields[i].virial_diag  = float3(0.0);
        fields[i].virial_shr   = float3(0.0);
        fields[i].elastic_e    = 0.0;
        fields[i].plastic_w    = 0.0;
        fields[i].fracture_e   = 0.0;
        fields[i].fabric_diag  = float3(0.0);
        fields[i].fabric_shr   = float3(0.0);
        fields[i].fabric_w_sum = 0.0;
        return;
    }

    RveBoxMatGpu mi = mats[ni.box_id];
    float theta_i = fields[i].dilatation;
    float p_i     = fields[i].pressure_pa;
    float inv_mi  = 1.0 / max(ni.weighted_m, 1.0e-18);

    uint base_b = i * RVE_MAX_BINDER_NBRS;
    uint bcnt   = min(ni.bond_count, RVE_MAX_BINDER_NBRS);

    float3 f_total     = float3(0.0);
    float3 vir_diag    = float3(0.0);
    float3 vir_shr     = float3(0.0);
    float3 fab_diag    = float3(0.0);
    float3 fab_shr     = float3(0.0);
    float  fab_w_sum   = 0.0;
    float  shear_acc   = 0.0;
    float  plastic_acc = 0.0;
    float  dmg_acc     = 0.0;
    float  elast_acc   = 0.0;
    float  plast_w_acc = 0.0;
    float  fract_e_acc = 0.0;
    uint   broken_loc  = 0u;

    // 1. Binder-Binder OSB-PD Forces (exact antisymmetric dual force + DP + Silling-Askari G_f)
    [loop]
    for (uint k = 0u; k < bcnt; ++k) {
        RveBondGpu   b  = bonds[base_b + k];
        RveNodeGpu   nj = nodes[b.nbr_idx];
        RveBoxMatGpu mj = mats[nj.box_id];

        float theta_j = fields[b.nbr_idx].dilatation;
        float p_j     = fields[b.nbr_idx].pressure_pa;
        float inv_mj  = 1.0 / max(nj.weighted_m, 1.0e-18);

        float3 yv = nj.pos - ni.pos;
        float  yl = length(yv);
        if (yl < 1.0e-7) continue;
        float3 dir = yv / yl;
        float  xi  = b.rest_len;
        float  e   = yl - xi;
        float  s   = e / xi;

        float ed_i = e - (theta_i * (1.0 / 3.0)) * xi;
        float ed_j = e - (theta_j * (1.0 / 3.0)) * xi;

        float K_ij    = (2.0 * mi.bulk_K  * mj.bulk_K)  / max(mi.bulk_K  + mj.bulk_K,  1.0);
        float G_ij    = (2.0 * mi.shear_G * mj.shear_G) / max(mi.shear_G + mj.shear_G, 1.0);
        float Gf_ij   = min(mi.fracture_Gf, mj.fracture_Gf) * b.eff_scale;
        float sy0_ij  = min(mi.yield_shear, mj.yield_shear) * b.eff_scale;
        float mu_ij   = 0.5 * (mi.dp_friction + mj.dp_friction);
        float hard_ij = 0.5 * (mi.hardening   + mj.hardening);

        float ed_avg = 0.5 * (ed_i + ed_j);
        float ed_tr  = ed_avg - b.plastic_ed;
        float p_conf = max(0.5 * (p_i + p_j), 0.0);
        float sy_eff = sy0_ij + mu_ij * (p_conf / max(G_ij, 1.0e6));
        float ed_lim = sy_eff * xi;

        float pl_ed     = b.plastic_ed;
        float dmg       = b.damage;
        float d_pl_step = 0.0;
        if (dmg < 0.99 && abs(ed_tr) > ed_lim) {
            float excess = abs(ed_tr) - ed_lim;
            float inc    = sign(ed_tr) * excess * (1.0 - hard_ij);
            float prev   = pl_ed;
            pl_ed        = clamp(pl_ed + inc, -0.06 * xi, 0.06 * xi);
            d_pl_step    = abs(pl_ed - prev);
        }

        float s0        = sqrt(max((5.0 * Gf_ij) / max(9.0 * K_ij * u->horizon_m, 1.0), 1.0e-10));
        float s_pl      = abs(pl_ed) / xi;
        float s_pl_crit = sy0_ij * 2.2;
        if (dmg < 1.0) {
            float d_tens = (s > s0) ? saturate((s - s0) / max(s0 * 1.25, 1.0e-5)) : 0.0;
            float d_shr  = (s_pl > s_pl_crit) ? saturate((s_pl - s_pl_crit) / max(s_pl_crit * 1.4, 1.0e-5)) : 0.0;
            float d_new  = max(dmg, max(d_tens, d_shr));
            if (d_new >= 0.96) d_new = 1.0;
            dmg = d_new;
        }
        if (dmg >= 0.96) broken_loc++;

        if (pl_ed != b.plastic_ed || dmg != b.damage) {
            bonds[base_b + k].plastic_ed = pl_ed;
            bonds[base_b + k].damage     = dmg;
        }

        float ed_e_i = ed_i - pl_ed;
        float ed_e_j = ed_j - pl_ed;
        float k_scale = (b.eff_scale < 0.80) ? 0.88 : min(b.eff_scale, 1.08);

        float t_i = ((3.0 * mi.bulk_K * theta_i * inv_mi) * xi + (15.0 * mi.shear_G * inv_mi) * ed_e_i);
        float t_j = ((3.0 * mj.bulk_K * theta_j * inv_mj) * xi + (15.0 * mj.shear_G * inv_mj) * ed_e_j);
        float t_intact = (t_i + t_j) * k_scale * (1.0 - dmg);

        float t_comp = 0.0;
        if (dmg > 0.001 && e < 0.0) {
            float c_bond = (18.0 * K_ij / max(3.14159265 * pow(u->horizon_m, 4.0), 1.0e-18));
            t_comp = dmg * c_bond * (e / xi);
        }

        float3 dv_vec = nj.vel - ni.vel;
        float  v_rel  = dot(dv_vec, dir);
        float  beta   = 0.5 * (mi.damping_beta + mj.damping_beta);
        float  cp_ij  = 0.5 * (mi.c_p + mj.c_p);
        float  rho_ij = 0.5 * (mi.density + mj.density);
        float  c_damp = beta * rho_ij * cp_ij * (3.0 * (inv_mi + inv_mj) * 0.5 * xi * xi);
        float  t_damp = c_damp * v_rel * ((e < 0.0) ? 1.0 : (1.0 - dmg));

        float  f_mag = (t_intact + t_comp + t_damp) * b.weight_vol * u->particle_vol;
        float3 f_vec = dir * f_mag;

        // Post-crack tangential Coulomb friction under compression (symmetric for Newton's 3rd law)
        if (dmg > 0.01 && e < 0.0 && f_mag < 0.0) {
            float  fn_comp = -f_mag;
            float3 vt      = dv_vec - dir * v_rel;
            float  vt_ln   = length(vt);
            if (vt_ln > 1.0e-5) {
                float m_i   = 1.0 / max(ni.inv_mass, 1.0e-8);
                float m_j   = 1.0 / max(nj.inv_mass, 1.0e-8);
                float m_sym = 0.5 * (m_i + m_j);
                float kt    = 0.18 * m_sym / max(u->dt_s, 1.0e-9);
                float mu_bb = 0.65 + 0.50 * mu_ij;
                float fm    = min(mu_bb * fn_comp * dmg, kt * vt_ln);
                f_vec += (vt / vt_ln) * fm;
            }
        }
        f_total += f_vec;

        // Half-bond Virial tensor: 0.5 * f_on_i (outer) (x_j - x_i)
        vir_diag += 0.5 * (f_vec * yv);
        vir_shr  += 0.5 * float3(f_vec.x * yv.y, f_vec.y * yv.z, f_vec.z * yv.x);

        if (f_mag < 0.0) {
            float wc = -0.5 * f_mag;
            fab_diag  += wc * (dir * dir);
            fab_shr   += wc * float3(dir.x * dir.y, dir.y * dir.z, dir.z * dir.x);
            fab_w_sum += wc;
        }

        elast_acc   += 0.25 * abs((t_intact + t_comp) * b.weight_vol * u->particle_vol * e);
        plast_w_acc += 0.5 * abs(t_intact * b.weight_vol * u->particle_vol) * d_pl_step;
        fract_e_acc += 0.5 * dmg * Gf_ij * (b.weight_vol / max(xi, 1.0e-5));

        shear_acc   += abs(ed_e_i / xi) * (2.0 * mi.shear_G) * (1.0 - dmg);
        plastic_acc += s_pl;
        dmg_acc     += dmg;
    }

    // 2. Gather +f_b from Canonical ITZ Bonds (bit-exact Newton's 3rd Law with grain step!)
    [loop]
    for (uint k = 0u; k < ni.itz_cnt; ++k) {
        uint          bi = n_itz[ni.itz_off + k];
        RveItzBondGpu ib = itz[bi];
        RveGrainGpu   gr = grains[ib.grain_id];
        f_total += ib.force_on_binder;

        // Telescoped ITZ Virial: f_on_i (outer) (x_grain - x_i)
        float3 rg = gr.pos - ni.pos;
        vir_diag += ib.force_on_binder * rg;
        vir_shr  += float3(ib.force_on_binder.x * rg.y,
                           ib.force_on_binder.y * rg.z,
                           ib.force_on_binder.z * rg.x);

        if (ib.f_normal > 0.0) {
            float  rl  = max(length(rg), 1.0e-6);
            float3 dir = rg / rl;
            fab_diag  += ib.f_normal * (dir * dir);
            fab_shr   += ib.f_normal * float3(dir.x * dir.y, dir.y * dir.z, dir.z * dir.x);
            fab_w_sum += ib.f_normal;
        }
    }

    // 3. Unilateral Binder-vs-Grain SDF Contact (exact mirror of rve_grain_step!)
    float m_node    = 1.0 / max(ni.inv_mass, 1.0e-8);
    float kn_bg_mat = (mi.bulk_K + (4.0 / 3.0) * mi.shear_G) * u->spacing_m * 0.85;

    [loop]
    for (uint g = 0u; g < u->grain_count; ++g) {
        RveGrainGpu gr  = grains[g];
        float3      rel = ni.pos - gr.pos;
        float       rc  = gr.radius + ni.radius * 0.5;
        if (dot(rel, rel) >= rc * rc) continue;

        float3 p_unit = quat_inv_rot(gr.quat, rel) / max(gr.radius, 1.0e-5);
        RveGranSdfRes sd = eval_gran_sdf_unit(&specs[gr.shape_id], &recipes[gr.shape_id], p_unit);
        if (sd.sd_unit < 0.0) {
            RveGranRecipeGpu rc_g = recipes[gr.shape_id];
            float inv_I_max_u = max(rc_g.inv_inertia_unit.x, max(rc_g.inv_inertia_unit.y, rc_g.inv_inertia_unit.z));
            float m_rot_g     = 1.0 / max(inv_I_max_u * gr.inv_mass, 1.0e-8);
            float m_c_bg      = min(m_node, m_rot_g);
            float kn_bg_g     = min(kn_bg_mat, m_c_bg * (0.060 / max(u->dt_s * u->dt_s, 1.0e-18)));
            float cn_bg_g     = 2.0 * 0.55 * sqrt(kn_bg_g * m_c_bg);

            float  pen   = min(-sd.sd_unit * gr.radius, gr.radius * 0.30);
            float3 nw    = normalize(quat_rot(gr.quat, sd.n_local));
            float3 v_rel = ni.vel - (gr.vel + cross(gr.omega, rel));
            float  mu_c  = gr.friction_mu * ((gr.is_sand != 0u) ? mi.friction_post_sand : mi.friction_post_stone);
            float  fn    = 0.0;
            float3 fc    = eval_contact_force(pen, nw, v_rel, kn_bg_g, cn_bg_g, mu_c, u->dt_s, fn);
            f_total += fc;

            float3 rg = gr.pos - ni.pos;
            vir_diag += fc * rg;
            vir_shr  += float3(fc.x * rg.y, fc.y * rg.z, fc.z * rg.x);
            if (fn > 0.0) {
                fab_diag  += fn * (nw * nw);
                fab_shr   += fn * float3(nw.x * nw.y, nw.y * nw.z, nw.z * nw.x);
                fab_w_sum += fn;
            }
        }
    }

    float inv_cnt = (bcnt > 0u) ? (1.0 / float(bcnt)) : 0.0;
    fields[i].force        = f_total;
    fields[i].shear_pa     = shear_acc * inv_cnt * 1.45;
    fields[i].plastic_eq   = plastic_acc * inv_cnt;
    fields[i].damage       = dmg_acc * inv_cnt;
    fields[i].virial_diag  = vir_diag;
    fields[i].virial_shr   = vir_shr;
    fields[i].elastic_e    = elast_acc;
    fields[i].plastic_w    = plast_w_acc;
    fields[i].fracture_e   = fract_e_acc;
    fields[i].fabric_diag  = fab_diag;
    fields[i].fabric_shr   = fab_shr;
    fields[i].fabric_w_sum = fab_w_sum;

    if (broken_loc > 0u) {
        InterlockedAdd(st->broken_binder_u, broken_loc);
    }
}
