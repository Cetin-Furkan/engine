#include "rve_meta_common.slang"

[[vk::push_constant]] RveMetaPush pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RveMetaUniformsGpu *u = (RveMetaUniformsGpu *)pc.uniforms_bda;
    uint i = tid.x;
    if (i >= u->node_count) {
        return;
    }

    RveNodeGpu          *nodes   = (RveNodeGpu          *)u->nodes_bda;
    RveFieldGpu         *fields  = (RveFieldGpu         *)u->fields_bda;
    RveMlaBondGpu       *bonds   = (RveMlaBondGpu       *)u->bonds_bda;
    RveItzBondGpu       *itz     = (RveItzBondGpu       *)u->itz_bonds_bda;
    uint                *n_itz   = (uint                *)u->node_itz_idx_bda;
    RveGrainGpu         *grains  = (RveGrainGpu         *)pc.grains_in_bda;
    RveGranShapeSpecGpu *specs   = (RveGranShapeSpecGpu *)u->specs_bda;
    RveGranRecipeGpu    *recipes = (RveGranRecipeGpu    *)u->recipes_bda;
    RveBoxMatGpu        *mats    = (RveBoxMatGpu        *)u->box_mats_bda;
    RveSimStateGpu      *st      = (RveSimStateGpu      *)u->state_bda;
    RveMetaBoxStateGpu  *mboxes  = (RveMetaBoxStateGpu  *)u->meta_boxes_bda;
    uint                *lg_ids  = (uint                *)u->local_grain_ids_bda;

    RveNodeGpu ni = nodes[i];
    bool slot_idle = false;
    if (u->pad_u0 == 1u) {
        RveL2PromoSlotGpu pslot = ((RveL2PromoSlotGpu *)u->macro_boxes_bda)[ni.box_id];
        slot_idle = (pslot.active == 0u);
    }
    if (slot_idle || ni.node_type != RVE_NODE_BINDER) {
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

    RveBoxMatGpu       mi   = mats[ni.box_id];
    RveMetaBoxStateGpu mbi  = mboxes[ni.box_id];
    float theta_i = fields[i].dilatation;
    float p_i     = fields[i].pressure_pa;
    float inv_mi  = 1.0 / max(ni.pad0, 1.0e-18);

    uint base_b = i * RVE_MLA_BINDER_NBRS;
    uint bcnt   = min(ni.bond_count, RVE_MLA_BINDER_NBRS);

    uint gx = u->gx, gz = u->gz, gxz = gx * gz;
    uint iy = i / gxz;
    uint rem = i - iy * gxz;
    uint iz = rem / gx;
    uint ix = rem - iz * gx;

    bool fp16_acc     = (u->ablation_flags & RVE_ABLATION_FP16_ACCUM) != 0u;
    bool coarse_quant = (u->ablation_flags & RVE_ABLATION_COARSE_QUANT) != 0u;
    bool no_absorb    = (u->ablation_flags & RVE_ABLATION_NO_MATRIX_ABSORB) != 0u;
    bool no_gate      = (u->ablation_flags & RVE_ABLATION_NO_ENGRAM_GATE) != 0u;
    bool need_telem   = (pc.pass_param == 0u);
    bool use_nsa      = (u->solver_mode == RVE_SOLVER_ENGRAM_NSA || u->solver_mode == RVE_SOLVER_META);
    bool slc_i        = (!use_nsa) || ((mbi.flags_meta & 1u) != 0u);
    uint gn_loc       = u->grid_n;
    uint lx_i = ix % gn_loc, ly_i = iy % gn_loc, lz_i = iz % gn_loc;
    bool on_seam_i    = (lx_i < 2u || lx_i + 2u >= gn_loc || ly_i < 2u || ly_i + 2u >= gn_loc || lz_i < 2u || lz_i + 2u >= gn_loc);
    bool halo_i       = (!use_nsa) || (on_seam_i && ((mbi.flags_meta & 2u) != 0u));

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
    uint   eval_cnt    = 0u;

    float h4_pi = 1.0 / max(3.14159265 * pow(u->horizon_m, 4.0), 1.0e-18);

    // 1. Quantized Binder-Binder OSB-PD Forces
    [loop]
    for (uint k = 0u; k < bcnt; ++k) {
        RveMlaBondGpu b = bonds[base_b + k];
        bool is_win = ((b.pk_topo >> 9u) & 1u) != 0u;
        if (use_nsa && !is_win && !slc_i && !halo_i) {
            break;
        }
        int dx = int(b.pk_topo & 7u) - 2;
        int dy = int((b.pk_topo >> 3u) & 7u) - 2;
        int dz = int((b.pk_topo >> 6u) & 7u) - 2;
        if (use_nsa && !is_win && !slc_i) {
            int nbx = int(lx_i) + dx;
            int nby = int(ly_i) + dy;
            int nbz = int(lz_i) + dz;
            if (nbx >= 0 && nbx < int(gn_loc) && nby >= 0 && nby < int(gn_loc) && nbz >= 0 && nbz < int(gn_loc)) {
                continue;
            }
        }
        uint j = uint(int(ix) + dx) + gx * (uint(int(iz) + dz) + gz * uint(int(iy) + dy));
        RveNodeGpu nj = nodes[j];
        RveMetaBoxStateGpu mbj = (nj.box_id == ni.box_id) ? mbi : mboxes[nj.box_id];
        bool slc_j    = (!use_nsa) || ((mbj.flags_meta & 1u) != 0u);
        bool slc_pair = slc_i || slc_j;
        if (use_nsa && !is_win && !slc_pair) {
            continue;
        }
        eval_cnt++;

        RveBoxMatGpu mj = (nj.box_id == ni.box_id) ? mi : mats[nj.box_id];
        float theta_j = fields[j].dilatation;
        float p_j     = fields[j].pressure_pa;
        float inv_mj  = 1.0 / max(nj.pad0, 1.0e-18);

        float3 yv = nj.pos - ni.pos;
        float  yl = length(yv);
        if (yl < 1.0e-7) continue;
        float3 dir = yv / yl;

        float xi = coarse_quant
            ? max((float((b.pk_topo >> 26u) & 0x3Fu) / 63.0) * u->horizon_m, u->spacing_m * 0.5)
            : length(nj.rest_pos - ni.rest_pos);
        float q  = max(1.0 - (xi / u->horizon_m), 0.05);
        float wv = (q * q) * u->particle_vol;

        float eff_scale = rve_unpack_bond_eff(b.pk_topo, coarse_quant);
        float pl_ed_old = 0.0, dmg_old = 0.0;
        if (b.pk_state != 0u) {
            rve_unpack_bond_state(b.pk_state, u->horizon_m, coarse_quant, pl_ed_old, dmg_old);
        }

        float e = yl - xi;
        float s = e / max(xi, 1.0e-7);

        float ed_i = e - (theta_i * (1.0 / 3.0)) * xi;
        float ed_j = e - (theta_j * (1.0 / 3.0)) * xi;

        float K_ij    = (2.0 * mi.bulk_K  * mj.bulk_K)  / max(mi.bulk_K  + mj.bulk_K,  1.0);
        float G_ij    = (2.0 * mi.shear_G * mj.shear_G) / max(mi.shear_G + mj.shear_G, 1.0);
        float Gf_ij   = min(mi.fracture_Gf, mj.fracture_Gf) * eff_scale;
        float sy0_ij  = min(mi.yield_shear, mj.yield_shear) * eff_scale;
        float mu_ij   = 0.5 * (mi.dp_friction + mj.dp_friction);
        float hard_ij = 0.5 * (mi.hardening   + mj.hardening);

        float pl_ed     = pl_ed_old;
        float dmg       = dmg_old;
        float d_pl_step = 0.0;

        if (slc_pair) {
            float ed_avg = 0.5 * (ed_i + ed_j);
            float ed_tr  = ed_avg - pl_ed_old;
            float p_conf = max(0.5 * (p_i + p_j), 0.0);
            float sy_eff = sy0_ij + mu_ij * (p_conf / max(G_ij, 1.0e6));
            float ed_lim = sy_eff * xi;

            if (dmg < 0.99 && abs(ed_tr) > ed_lim) {
                float excess = abs(ed_tr) - ed_lim;
                float inc    = sign(ed_tr) * excess * (1.0 - hard_ij);
                float prev   = pl_ed;
                pl_ed        = clamp(pl_ed + inc, -0.06 * xi, 0.06 * xi);
                d_pl_step    = abs(pl_ed - prev);
            }

            float s0        = sqrt(max((5.0 * Gf_ij) / max(9.0 * K_ij * u->horizon_m, 1.0), 1.0e-10));
            float s_pl      = abs(pl_ed) / max(xi, 1.0e-7);
            float s_pl_crit = sy0_ij * 2.2;
            if (dmg < 1.0) {
                float d_tens = (s > s0) ? saturate((s - s0) / max(s0 * 1.25, 1.0e-5)) : 0.0;
                float d_shr  = (s_pl > s_pl_crit) ? saturate((s_pl - s_pl_crit) / max(s_pl_crit * 1.4, 1.0e-5)) : 0.0;
                float d_new  = max(dmg, max(d_tens, d_shr));
                if (d_new >= 0.96) d_new = 1.0;
                dmg = d_new;
            }
            if (pl_ed != pl_ed_old || dmg != dmg_old) {
                bonds[base_b + k].pk_state = rve_pack_bond_state(pl_ed, dmg, u->horizon_m);
            }
        }
        if (dmg >= 0.96) broken_loc++;

        float ed_e_i  = ed_i - pl_ed;
        float ed_e_j  = ed_j - pl_ed;
        float k_scale = no_absorb ? 1.0 : ((eff_scale < 0.80) ? 0.88 : min(eff_scale, 1.08));

        float Ki_use = mi.bulk_K, Gi_use = mi.shear_G;
        float Kj_use = mj.bulk_K, Gj_use = mj.shear_G;
        if (use_nsa && (!slc_pair || no_gate) && !no_absorb) {
            float win_g_cal = (!slc_pair && !no_gate) ? 0.90 : 1.0;
            Ki_use *= mbi.k_eff_scale; Gi_use *= mbi.g_eff_scale * win_g_cal;
            Kj_use *= mbj.k_eff_scale; Gj_use *= mbj.g_eff_scale * win_g_cal;
        } else if (no_absorb) {
            Ki_use *= 0.65; Gi_use *= 0.65;
            Kj_use *= 0.65; Gj_use *= 0.65;
        }

        float t_i = ((3.0 * Ki_use * theta_i * inv_mi) * xi + (15.0 * Gi_use * inv_mi) * ed_e_i);
        float t_j = ((3.0 * Kj_use * theta_j * inv_mj) * xi + (15.0 * Gj_use * inv_mj) * ed_e_j);
        float t_intact = (t_i + t_j) * k_scale * (1.0 - dmg);

        float t_comp = 0.0;
        if (dmg > 0.001 && e < 0.0) {
            float c_bond = 18.0 * K_ij * h4_pi;
            t_comp = dmg * c_bond * s;
        }

        float3 dv_vec = nj.vel - ni.vel;
        float  v_rel  = dot(dv_vec, dir);
        float  beta   = 0.5 * (mi.damping_beta + mj.damping_beta);
        float  cp_ij  = 0.5 * (mi.c_p + mj.c_p);
        float  rho_ij = 0.5 * (mi.density + mj.density);
        float  c_damp = beta * rho_ij * cp_ij * (3.0 * (inv_mi + inv_mj) * 0.5 * xi * xi);
        float  t_damp = c_damp * v_rel * ((e < 0.0) ? 1.0 : (1.0 - dmg));

        float  f_mag = (t_intact + t_comp + t_damp) * wv * u->particle_vol;
        float3 f_vec = dir * f_mag;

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
        if (fp16_acc) {
            f_total = rve_quant_fp16_v3(f_total + rve_quant_fp16_v3(f_vec));
        } else {
            f_total += f_vec;
        }

        if (need_telem) {
            vir_diag += 0.5 * (f_vec * yv);
            vir_shr  += 0.5 * float3(f_vec.x * yv.y, f_vec.y * yv.z, f_vec.z * yv.x);
            if (f_mag < 0.0) {
                float wc = -0.5 * f_mag;
                fab_diag  += wc * (dir * dir);
                fab_shr   += wc * float3(dir.x * dir.y, dir.y * dir.z, dir.z * dir.x);
                fab_w_sum += wc;
            }
            elast_acc   += 0.25 * abs((t_intact + t_comp) * wv * u->particle_vol * e);
            plast_w_acc += 0.5 * abs(t_intact * wv * u->particle_vol) * d_pl_step;
            fract_e_acc += 0.5 * dmg * Gf_ij * (wv / max(xi, 1.0e-5));
            plastic_acc += abs(pl_ed) / max(xi, 1.0e-7);
        }
        shear_acc   += abs(ed_e_i / max(xi, 1.0e-7)) * (2.0 * Gi_use) * (1.0 - dmg);
        dmg_acc     += dmg;
    }

    // 2. Gather +f_b from Canonical ITZ Bonds
    [loop]
    for (uint k = 0u; k < ni.itz_cnt; ++k) {
        uint          bi = n_itz[ni.itz_off + k];
        RveItzBondGpu ib = itz[bi];
        RveGrainGpu   gr = grains[ib.grain_id];
        if (fp16_acc) {
            f_total = rve_quant_fp16_v3(f_total + rve_quant_fp16_v3(ib.force_on_binder));
        } else {
            f_total += ib.force_on_binder;
        }
        if (need_telem) {
            float3 rg = gr.pos - ni.pos;
            vir_diag += ib.force_on_binder * rg;
            vir_shr  += float3(ib.force_on_binder.x * rg.y, ib.force_on_binder.y * rg.z, ib.force_on_binder.z * rg.x);
            if (ib.f_normal > 0.0) {
                float  rl  = max(length(rg), 1.0e-6);
                float3 dir = rg / rl;
                fab_diag  += ib.f_normal * (dir * dir);
                fab_shr   += ib.f_normal * float3(dir.x * dir.y, dir.y * dir.z, dir.z * dir.x);
                fab_w_sum += ib.f_normal;
            }
        }
    }

    // 3. Unilateral Binder-vs-Grain SDF Contact (LOCAL grain neighborhood only — O(N * G_local)!)
    float m_node    = 1.0 / max(ni.inv_mass, 1.0e-8);
    float kn_bg_mat = (mi.bulk_K + (4.0 / 3.0) * mi.shear_G) * u->spacing_m * 0.85;
    uint  lg_off    = mbi.local_grain_off;
    uint  lg_cnt    = mbi.local_grain_cnt;

    [loop]
    for (uint lg = 0u; lg < lg_cnt; ++lg) {
        uint        g   = lg_ids[lg_off + lg];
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
            if (fp16_acc) {
                f_total = rve_quant_fp16_v3(f_total + rve_quant_fp16_v3(fc));
            } else {
                f_total += fc;
            }

            if (need_telem) {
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
    }

    float inv_cnt = (eval_cnt > 0u) ? (1.0 / float(eval_cnt)) : 0.0;
    fields[i].force        = f_total;
    fields[i].shear_pa     = shear_acc * inv_cnt * 1.45;
    fields[i].damage       = dmg_acc * inv_cnt;
    if (need_telem) {
        fields[i].plastic_eq   = plastic_acc * inv_cnt;
        fields[i].virial_diag  = vir_diag;
        fields[i].virial_shr   = vir_shr;
        fields[i].elastic_e    = elast_acc;
        fields[i].plastic_w    = plast_w_acc;
        fields[i].fracture_e   = fract_e_acc;
        fields[i].fabric_diag  = fab_diag;
        fields[i].fabric_shr   = fab_shr;
        fields[i].fabric_w_sum = fab_w_sum;
    }

    if (broken_loc > 0u) {
        InterlockedAdd(st->broken_binder_u, broken_loc);
    }
}
