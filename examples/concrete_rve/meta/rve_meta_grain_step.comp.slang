#include "rve_meta_common.slang"

[[vk::push_constant]] RveMetaPush pc;

[shader("compute")]
[numthreads(16, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RveMetaUniformsGpu *u = (RveMetaUniformsGpu *)pc.uniforms_bda;
    uint g = tid.x;
    if (g >= u->grain_count) {
        return;
    }

    RveNodeGpu          *nodes  = (RveNodeGpu          *)u->nodes_bda;
    RveItzBondGpu       *itz    = (RveItzBondGpu       *)u->itz_bonds_bda;
    uint                *g_itz  = (uint                *)u->grain_itz_idx_bda;
    RveGrainAnchorGpu   *anchors= (RveGrainAnchorGpu   *)u->anchors_bda;
    RveGrainGpu         *g_in   = (RveGrainGpu         *)pc.grains_in_bda;
    RveGrainGpu         *g_out  = (RveGrainGpu         *)pc.grains_out_bda;
    RveGranShapeSpecGpu *specs  = (RveGranShapeSpecGpu *)u->specs_bda;
    RveGranRecipeGpu    *recipes= (RveGranRecipeGpu    *)u->recipes_bda;
    RveGranHullGpu      *hulls  = (RveGranHullGpu      *)u->hulls_bda;
    RveBoxMatGpu        *mats   = (RveBoxMatGpu        *)u->box_mats_bda;
    RveBoxMetaGpu       *metas  = (RveBoxMetaGpu       *)u->box_meta_bda;
    RveMetaBoxStateGpu  *mboxes = (RveMetaBoxStateGpu  *)u->meta_boxes_bda;
    uint                *lg_ids = (uint                *)u->local_grain_ids_bda;
    RveSimStateGpu      *st     = (RveSimStateGpu      *)u->state_bda;

    RveGrainGpu         gi    = g_in[g];
    if (u->pad_u0 == 1u) {
        RveL2PromoSlotGpu pslot = ((RveL2PromoSlotGpu *)u->macro_boxes_bda)[gi.box_id];
        if (pslot.active == 0u) {
            g_out[g] = gi;
            return;
        }
    }
    RveGranShapeSpecGpu *sp_i = &specs[gi.shape_id];
    RveGranRecipeGpu    *rc_i = &recipes[gi.shape_id];
    RveGranHullGpu      *hl_i = &hulls[gi.shape_id];
    float               dt    = u->dt_s;

    float3 f_total   = float3(0.0);
    float3 tau_total = float3(0.0);
    float3 gkr       = float3(0.0);
    float3 gcr       = float3(0.0);
    float3 vir_diag  = float3(0.0);
    float3 vir_shr   = float3(0.0);
    float  load_sum  = 0.0;
    uint   c_cnt     = 0u;
    float  intact_s  = 0.0;
    uint   broken_g  = 0u;

    // 1. Gather -f_b & -r x f_b from Canonical ITZ Bonds
    [loop]
    for (uint k = 0u; k < gi.itz_cnt; ++k) {
        uint              bi = g_itz[gi.itz_off + k];
        RveItzBondGpu     ib = itz[bi];
        RveGrainAnchorGpu an = anchors[ib.anchor_idx];
        float3            fg = -ib.force_on_binder;
        float3            rw = an.world_pos - gi.pos;
        f_total   += fg;
        tau_total += cross(rw, fg);
        load_sum  += abs(ib.f_normal);
        intact_s  += (1.0 - ib.damage);
        if (ib.damage >= 0.96) broken_g++;

        RveNodeGpu ni_itz = nodes[ib.node_idx];
        float3     yv     = an.world_pos - ni_itz.pos;
        float      yl     = length(yv);
        if (yl > 1.0e-7) {
            RveBoxMatGpu mi_itz   = mats[ni_itz.box_id];
            float3       dir      = yv / yl;
            float        xi_stiff = max(ib.rest_len, 0.55 * u->spacing_m);
            float        inv_mi   = 1.0 / max(ni_itz.pad0, 1.0e-18);
            float        inv_ma   = 1.0 / max(an.weighted_m, 1.0e-18);
            float        K_comp   = min(mi_itz.bulk_K, gi.bulk_K);
            float        c_bond   = 18.0 * K_comp / max(3.14159265 * pow(u->horizon_m, 4.0), 1.0e-18);
            float        k_intact = 15.0 * (mi_itz.shear_G * inv_mi + gi.shear_G * inv_ma) * ib.k_scale * (1.0 - ib.damage);
            float        k_comp   = (ib.damage > 0.001 && ib.f_normal > 0.0) ? (ib.damage * ib.k_scale * c_bond / xi_stiff) : 0.0;
            float        k_n_itz  = (k_intact + k_comp) * ib.weight_vol_node * u->particle_vol;
            float        m_node_b = 1.0 / max(ni_itz.inv_mass, 1.0e-8);
            float        act_w    = (ib.f_normal > 0.0) ? 1.0 : 0.35 * (1.0 - ib.damage);
            float        c_t_itz  = act_w * 0.080 * (m_node_b / max(dt, 1.0e-9));

            float3 rloc = quat_inv_rot(gi.quat, rw);
            float3 dloc = quat_inv_rot(gi.quat, dir);
            float3 lloc = cross(rloc, dloc);
            float  r2   = dot(rloc, rloc);
            float3 ln2  = lloc * lloc;
            float3 lt2  = max(float3(r2) - rloc * rloc - ln2, float3(0.0));
            gkr += k_n_itz * ln2;
            gcr += c_t_itz * lt2;
        }
    }
    float itz_intact_frac = (gi.itz_cnt > 0u) ? (intact_s / float(gi.itz_cnt)) : 1.0;

    // 2. Mirror Binder-vs-Grain SDF Contact over exact deformed AABB neighborhood (O(1) per grain!)
    float inv_ri       = 1.0 / max(gi.radius, 1.0e-5);
    float inv_I_max_ui = max(rc_i->inv_inertia_unit.x, max(rc_i->inv_inertia_unit.y, rc_i->inv_inertia_unit.z));
    float m_rot_gi     = 1.0 / max(inv_I_max_ui * gi.inv_mass, 1.0e-8);

    float hx    = 0.5 * float(u->nx) * u->box_size_m;
    float hz    = 0.5 * float(u->nz) * u->box_size_m;
    float inv_h = 1.0 / max(u->spacing_m, 1.0e-6);
    float r_pad = gi.radius + 2.5 * u->spacing_m;
    int gx0 = clamp(int(floor(((gi.pos.x - r_pad) + hx) * inv_h)), 0, int(u->gx) - 1);
    int gx1 = clamp(int(floor(((gi.pos.x + r_pad) + hx) * inv_h)), 0, int(u->gx) - 1);
    int gy0 = clamp(int(floor((gi.pos.y - r_pad) * inv_h)),        0, int(u->gy) - 1);
    int gy1 = clamp(int(floor((gi.pos.y + r_pad) * inv_h)),        0, int(u->gy) - 1);
    int gz0 = clamp(int(floor(((gi.pos.z - r_pad) + hz) * inv_h)), 0, int(u->gz) - 1);
    int gz1 = clamp(int(floor(((gi.pos.z + r_pad) + hz) * inv_h)), 0, int(u->gz) - 1);

    for (int gy = gy0; gy <= gy1; ++gy) {
        for (int gz = gz0; gz <= gz1; ++gz) {
            for (int gx = gx0; gx <= gx1; ++gx) {
                uint ni_idx = uint(gx) + u->gx * (uint(gz) + u->gz * uint(gy));
                RveNodeGpu ni = nodes[ni_idx];
                if (ni.node_type != RVE_NODE_BINDER) continue;
                if (u->pad_u0 == 1u && ni.box_id != gi.box_id) continue;
                float3 rel  = ni.pos - gi.pos;
                float  rc_s = gi.radius + ni.radius * 0.5;
                if (dot(rel, rel) >= rc_s * rc_s) continue;

                float3 p_unit = quat_inv_rot(gi.quat, rel) * inv_ri;
                RveGranSdfRes sd = eval_gran_sdf_unit(sp_i, rc_i, p_unit);
                if (sd.sd_unit < 0.0) {
                    RveBoxMatGpu m_node_b = mats[ni.box_id];
                    float m_node    = 1.0 / max(ni.inv_mass, 1.0e-8);
                    float kn_bg_mat = (m_node_b.bulk_K + (4.0 / 3.0) * m_node_b.shear_G) * u->spacing_m * 0.85;
                    float m_c_bg    = min(m_node, m_rot_gi);
                    float kn_bg_g   = min(kn_bg_mat, m_c_bg * (0.060 / max(dt * dt, 1.0e-18)));
                    float cn_bg_g   = 2.0 * 0.55 * sqrt(kn_bg_g * m_c_bg);
                    float mu_bg     = gi.friction_mu * ((gi.is_sand != 0u) ? m_node_b.friction_post_sand : m_node_b.friction_post_stone);

                    float  pen   = min(-sd.sd_unit * gi.radius, gi.radius * 0.30);
                    float3 nw    = normalize(quat_rot(gi.quat, sd.n_local));
                    float3 v_rel = ni.vel - (gi.vel + cross(gi.omega, rel));
                    float  fn    = 0.0;
                    float3 fc    = eval_contact_force(pen, nw, v_rel, kn_bg_g, cn_bg_g, mu_bg, dt, fn);
                    float3 fg    = -fc;
                    f_total   += fg;
                    tau_total += cross(rel, fg);
                    load_sum  += fn;
                    c_cnt++;

                    float  kt_bg = 0.55 * kn_bg_g;
                    float  ct_bg = (fn > 0.0) ? (1.10 * kn_bg_g * dt) : 0.0;
                    float3 rloc  = quat_inv_rot(gi.quat, -rel);
                    float3 dloc  = quat_inv_rot(gi.quat, nw);
                    float3 lloc  = cross(rloc, dloc);
                    float  r2    = dot(rloc, rloc);
                    float3 ln2   = lloc * lloc;
                    float3 lt2   = max(float3(r2) - rloc * rloc - ln2, float3(0.0));
                    gkr += kn_bg_g * ln2 + kt_bg * lt2;
                    gcr += cn_bg_g * ln2 + ct_bg * lt2;
                }
            }
        }
    }

    // 3. Grain-vs-Grain Symmetric DEM over LOCAL grain list only
    float ri2 = gi.radius * gi.radius * 1.02;
    RveMetaBoxStateGpu mb_self = mboxes[gi.box_id];
    [loop]
    for (uint lg = 0u; lg < mb_self.local_grain_cnt; ++lg) {
        uint j = lg_ids[mb_self.local_grain_off + lg];
        if (j == g) continue;
        RveGrainGpu gj   = g_in[j];
        float3      d_ji = gj.pos - gi.pos;
        float       r_sum = gi.radius + gj.radius;
        if (dot(d_ji, d_ji) >= r_sum * r_sum * 1.02) continue;

        RveGranShapeSpecGpu *sp_j = &specs[gj.shape_id];
        RveGranRecipeGpu    *rc_j = &recipes[gj.shape_id];
        RveGranHullGpu      *hl_j = &hulls[gj.shape_id];

        float m_eff    = 1.0 / max(gi.inv_mass + gj.inv_mass, 1.0e-6);
        float inv_I_uj = max(rc_j->inv_inertia_unit.x, max(rc_j->inv_inertia_unit.y, rc_j->inv_inertia_unit.z));
        float m_c_gg   = min(m_eff, min(m_rot_gi, 1.0 / max(inv_I_uj * gj.inv_mass, 1.0e-8)));
        float E_star   = 1.0 / ((1.0 - gi.poisson_nu * gi.poisson_nu) / max(gi.young_E, 1.0e6) +
                                (1.0 - gj.poisson_nu * gj.poisson_nu) / max(gj.young_E, 1.0e6));
        float R_eff    = (gi.radius * gj.radius) / max(gi.radius + gj.radius, 1.0e-5);
        float kn_cap   = m_c_gg * (0.060 / max(dt * dt, 1.0e-18));
        float mu_pair  = 0.5 * (gi.friction_mu + gj.friction_mu);
        float pen_cap  = min(gi.radius, gj.radius) * 0.35;

        float3 fp_acc = float3(0.0), tp_acc = float3(0.0), kri_acc = float3(0.0), cri_acc = float3(0.0);
        uint   p_hits = 0u;
        float  p_load = 0.0;

        float  inv_rj  = 1.0 / max(gj.radius, 1.0e-5);
        float  rj2     = gj.radius * gj.radius * 1.02;
        float3 cj_in_i = quat_inv_rot(gi.quat, d_ji);
        [loop]
        for (uint k = 0u; k < RVE_HULL_PTS; ++k) {
            float3 p_loc_i = hl_i->pts[k].xyz * gi.radius;
            float3 d_ij_l  = p_loc_i - cj_in_i;
            if (dot(d_ij_l, d_ij_l) >= rj2) continue;
            float3 rw       = quat_rot(gi.quat, p_loc_i);
            float3 pw_rel_j = rw - d_ji;
            float3 p_in_j   = quat_inv_rot(gj.quat, pw_rel_j) * inv_rj;
            RveGranSdfRes sd = eval_gran_sdf_unit(sp_j, rc_j, p_in_j);
            if (sd.sd_unit < 0.0) {
                float  pen  = min(-sd.sd_unit * gj.radius, pen_cap);
                float  kn_h = min((4.0 / 3.0) * E_star * sqrt(R_eff * max(pen, 1.0e-6)), kn_cap);
                float  cn_h = 2.0 * 0.58 * sqrt(kn_h * m_c_gg);
                float3 nw   = normalize(quat_rot(gj.quat, sd.n_local));
                float3 vr   = (gi.vel + cross(gi.omega, rw)) - (gj.vel + cross(gj.omega, pw_rel_j));
                float  fn   = 0.0;
                float3 fc   = eval_contact_force(pen, nw, vr, kn_h, cn_h, mu_pair, dt, fn);
                fp_acc += fc; tp_acc += cross(rw, fc); p_load += fn; p_hits++;

                float3 rloc = quat_inv_rot(gi.quat, rw);
                float3 dloc = quat_inv_rot(gi.quat, nw);
                float3 lloc = cross(rloc, dloc);
                float  r2   = dot(rloc, rloc);
                float3 ln2  = lloc * lloc;
                float3 lt2  = max(float3(r2) - rloc * rloc - ln2, float3(0.0));
                kri_acc += kn_h * ln2 + (0.55 * kn_h) * lt2;
                cri_acc += cn_h * ln2 + ((fn > 0.0) ? (1.10 * kn_h * dt) : 0.0) * lt2;
            }
        }

        float3 ci_in_j = quat_inv_rot(gj.quat, -d_ji);
        [loop]
        for (uint k = 0u; k < RVE_HULL_PTS; ++k) {
            float3 p_loc_j = hl_j->pts[k].xyz * gj.radius;
            float3 d_ji_l  = p_loc_j - ci_in_j;
            if (dot(d_ji_l, d_ji_l) >= ri2) continue;
            float3 rj     = quat_rot(gj.quat, p_loc_j);
            float3 ri     = rj + d_ji;
            float3 p_in_i = quat_inv_rot(gi.quat, ri) * inv_ri;
            RveGranSdfRes sd = eval_gran_sdf_unit(sp_i, rc_i, p_in_i);
            if (sd.sd_unit < 0.0) {
                float  pen     = min(-sd.sd_unit * gi.radius, pen_cap);
                float  kn_h    = min((4.0 / 3.0) * E_star * sqrt(R_eff * max(pen, 1.0e-6)), kn_cap);
                float  cn_h    = 2.0 * 0.58 * sqrt(kn_h * m_c_gg);
                float3 nw_on_i = -normalize(quat_rot(gi.quat, sd.n_local));
                float3 vr      = (gi.vel + cross(gi.omega, ri)) - (gj.vel + cross(gj.omega, rj));
                float  fn      = 0.0;
                float3 fc      = eval_contact_force(pen, nw_on_i, vr, kn_h, cn_h, mu_pair, dt, fn);
                fp_acc += fc; tp_acc += cross(ri, fc); p_load += fn; p_hits++;

                float3 rloc = quat_inv_rot(gi.quat, ri);
                float3 dloc = quat_inv_rot(gi.quat, nw_on_i);
                float3 lloc = cross(rloc, dloc);
                float  r2   = dot(rloc, rloc);
                float3 ln2  = lloc * lloc;
                float3 lt2  = max(float3(r2) - rloc * rloc - ln2, float3(0.0));
                kri_acc += kn_h * ln2 + (0.55 * kn_h) * lt2;
                cri_acc += cn_h * ln2 + ((fn > 0.0) ? (1.10 * kn_h * dt) : 0.0) * lt2;
            }
        }

        if (p_hits > 0u) {
            float  p_norm = 1.0 / (1.0 + 0.55 * float(p_hits - 1u));
            float3 f_dem  = fp_acc * p_norm;
            f_total   += f_dem;
            tau_total += tp_acc * p_norm;
            gkr       += kri_acc * p_norm;
            gcr       += cri_acc * p_norm;
            load_sum  += p_load * p_norm;
            c_cnt++;
            vir_diag += 0.5 * (f_dem * d_ji);
            vir_shr  += 0.5 * float3(f_dem.x * d_ji.y, f_dem.y * d_ji.z, f_dem.z * d_ji.x);
        }
    }

    // 4. Principal-Frame Semi-Implicit Newmark 6-DOF Rigid-Body Integration
    float3 inv_I_loc = rc_i->inv_inertia_unit.xyz * (gi.inv_mass / max(gi.radius * gi.radius, 1.0e-6));
    float3 tau_loc   = quat_inv_rot(gi.quat, tau_total);
    float3 w_loc     = quat_inv_rot(gi.quat, gi.omega);
    float3 wr        = sqrt(max(gkr * inv_I_loc, float3(0.0))) * dt;
    float3 denom     = float3(1.0) + (2.0 * 0.85) * wr + gcr * inv_I_loc * dt + wr * wr;
    float3 w_loc_n   = (w_loc + (tau_loc * inv_I_loc) * dt) / denom;

    float3 vel_n   = gi.vel + (f_total * gi.inv_mass) * dt;
    float3 omega_n = quat_rot(gi.quat, w_loc_n);
    float  v_mag   = length(vel_n);
    if (v_mag > 40.0) vel_n *= (40.0 / v_mag);
    float  w_mag   = length(omega_n);
    if (w_mag > 600.0) omega_n *= (600.0 / w_mag);

    float3 pos_n  = gi.pos + vel_n * dt;
    float4 quat_n = quat_integrate(gi.quat, omega_n, dt);

    float y_min = gi.radius * 0.20;
    if (pos_n.y < y_min) {
        pos_n.y = y_min;
        if (vel_n.y < 0.0) vel_n.y = 0.0;
    }

    RveGrainGpu go     = gi;
    go.pos             = pos_n;
    go.quat            = quat_n;
    go.vel             = vel_n;
    go.omega           = omega_n;
    go.contact_load    = load_sum;
    go.contact_cnt     = c_cnt;
    go.virial_diag     = vir_diag;
    go.virial_shr      = vir_shr;
    go.itz_intact_frac = itz_intact_frac;
    g_out[g]           = go;

    if (pc.record_flag != 0u && u->pad_u0 == 0u && u->macro_boxes_bda != 0ull) {
        float4 *g_forces = (float4 *)u->macro_boxes_bda;
        g_forces[g] = float4(f_total, 0.0);
    }

    if (c_cnt > 0u) InterlockedAdd(st->active_contacts_u, c_cnt);
    if (broken_g > 0u) InterlockedAdd(st->broken_itz_u, broken_g);
}
