#include "sim/rve_exact.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static constexpr float k_pi = 3.14159265358979323846f;

static inline float clamp_f(float x, float lo, float hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

static inline float sat_f(float x) {
    return clamp_f(x, 0.0f, 1.0f);
}

static inline float v3_dot(const float a[3], const float b[3]) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

static inline float v3_len(const float a[3]) {
    return sqrtf(v3_dot(a, a));
}

static inline void v3_cross(const float a[3], const float b[3], float out[3]) {
    out[0] = a[1]*b[2] - a[2]*b[1];
    out[1] = a[2]*b[0] - a[0]*b[2];
    out[2] = a[0]*b[1] - a[1]*b[0];
}

static void quat_rot(const float q[4], const float v[3], float out[3]) {
    float t[3];
    v3_cross(q, v, t);
    t[0] *= 2.0f; t[1] *= 2.0f; t[2] *= 2.0f;
    float c[3];
    v3_cross(q, t, c);
    out[0] = v[0] + q[3] * t[0] + c[0];
    out[1] = v[1] + q[3] * t[1] + c[1];
    out[2] = v[2] + q[3] * t[2] + c[2];
}

static void quat_inv_rot(const float q[4], const float v[3], float out[3]) {
    float qc[4] = { -q[0], -q[1], -q[2], q[3] };
    quat_rot(qc, v, out);
}

static void quat_integrate(float q[4], const float omega[3], float dt) {
    float w_len = v3_len(omega);
    if (w_len < 1.0e-7f) return;
    float half_a = 0.5f * w_len * dt;
    float s = sinf(half_a) / w_len;
    float c = cosf(half_a);
    float dq[4] = { omega[0]*s, omega[1]*s, omega[2]*s, c };
    float nq[4] = {
        dq[3]*q[0] + dq[0]*q[3] + dq[1]*q[2] - dq[2]*q[1],
        dq[3]*q[1] - dq[0]*q[2] + dq[1]*q[3] + dq[2]*q[0],
        dq[3]*q[2] + dq[0]*q[1] - dq[1]*q[0] + dq[2]*q[3],
        dq[3]*q[3] - dq[0]*q[0] - dq[1]*q[1] - dq[2]*q[2],
    };
    float len = sqrtf(nq[0]*nq[0] + nq[1]*nq[1] + nq[2]*nq[2] + nq[3]*nq[3]);
    if (len > 1.0e-7f) {
        q[0] = nq[0]/len; q[1] = nq[1]/len; q[2] = nq[2]/len; q[3] = nq[3]/len;
    }
}

static void eval_contact_force_cpu(float pen, const float n_out[3], const float v_rel[3],
                                   float kn, float cn, float mu, float dt,
                                   float out_fc[3], float *out_fn) {
    float vn = v3_dot(v_rel, n_out);
    float fn = fmaxf(kn * pen - cn * vn, 0.0f);
    *out_fn = fn;

    float vt[3] = {
        v_rel[0] - n_out[0] * vn,
        v_rel[1] - n_out[1] * vn,
        v_rel[2] - n_out[2] * vn,
    };
    float vt_ln = v3_len(vt);
    float ft[3] = { 0.0f, 0.0f, 0.0f };
    if (vt_ln > 1.0e-5f && fn > 0.0f) {
        float kt = kn * 0.55f;
        float fm = fminf(mu * fn, kt * vt_ln * dt * 2.0f);
        ft[0] = -(vt[0] / vt_ln) * fm;
        ft[1] = -(vt[1] / vt_ln) * fm;
        ft[2] = -(vt[2] / vt_ln) * fm;
    }
    out_fc[0] = n_out[0] * fn + ft[0];
    out_fc[1] = n_out[1] * fn + ft[1];
    out_fc[2] = n_out[2] * fn + ft[2];
}

static float smooth_ramp(uint32_t step, uint32_t total) {
    float t = (total > 0u) ? sat_f((float)(step + 1u) / (float)total) : 1.0f;
    return t * t * (3.0f - 2.0f * t);
}

static float confine_ramp(uint32_t step, uint32_t total) {
    float denom = fmaxf((float)total * 0.25f, 1.0f);
    float t = sat_f((float)(step + 1u) / denom);
    return t * t * (3.0f - 2.0f * t);
}

static float shear_ramp(uint32_t step, uint32_t total) {
    if (total == 0u) return 1.0f;
    float tf = sat_f((float)(step + 1u) / (float)total);
    float t  = sat_f((tf - 0.25f) / 0.75f);
    return t * t * (3.0f - 2.0f * t);
}

int rve_exact_init(const RveGridConfig *cfg, RveExactSolver *out) {
    if (cfg == nullptr || out == nullptr) return -1;
    memset(out, 0, sizeof(*out));
    if (rve_meso_build(cfg, &out->meso) != 0) return -1;
    out->total_steps = (cfg->base_spec.total_steps > 0u) ? cfg->base_spec.total_steps : 300u;
    out->state.platen_y = (float)out->meso.ny * out->meso.box_size_m;
    return 0;
}

void rve_exact_free(RveExactSolver *sim) {
    if (sim == nullptr) return;
    rve_meso_free(&sim->meso);
    memset(sim, 0, sizeof(*sim));
}

void rve_exact_step(RveExactSolver *sim) {
    if (sim == nullptr) return;
    RveMesostructure *m = &sim->meso;
    float dt = (m->cfg.base_spec.dt_s > 1.0e-10f) ? m->cfg.base_spec.dt_s : m->dt_s;

    // 1. Update grain surface anchor world positions & velocities (keep exact meso rest coords on step 0)
    if (sim->step_idx > 0u) {
        for (uint32_t a = 0u; a < m->anchor_count; ++a) {
            RveGrainAnchorGpu *an = &m->anchors[a];
            const RveGrainGpu *gr = &m->grains[an->grain_id];
            float lp[3] = { an->local_pos[0]*gr->radius, an->local_pos[1]*gr->radius, an->local_pos[2]*gr->radius };
            float rw[3];
            quat_rot(gr->quat, lp, rw);
            float wcr[3];
            v3_cross(gr->omega, rw, wcr);
            an->world_pos[0] = gr->pos[0] + rw[0];
            an->world_pos[1] = gr->pos[1] + rw[1];
            an->world_pos[2] = gr->pos[2] + rw[2];
            an->world_vel[0] = gr->vel[0] + wcr[0];
            an->world_vel[1] = gr->vel[1] + wcr[1];
            an->world_vel[2] = gr->vel[2] + wcr[2];
        }
    }

    // 2. Compute binder & anchor dilatations
    for (uint32_t i = 0u; i < m->node_count; ++i) {
        const RveNodeGpu *ni = &m->nodes[i];
        if (ni->node_type != RVE_NODE_BINDER) {
            m->fields[i].dilatation = 0.0f;
            m->fields[i].pressure_pa = 0.0f;
            continue;
        }
        float theta_num = 0.0f;
        uint32_t base_b = i * RVE_MAX_BINDER_NBRS;
        for (uint32_t k = 0u; k < ni->bond_count; ++k) {
            const RveBondGpu *b = &m->bonds[base_b + k];
            const float *pj = m->nodes[b->nbr_idx].pos;
            float d[3] = { pj[0]-ni->pos[0], pj[1]-ni->pos[1], pj[2]-ni->pos[2] };
            float yl = v3_len(d);
            float e  = yl - b->rest_len;
            float eff_e = (b->damage >= 0.99f) ? fminf(e, 0.0f) : (e*(1.0f - b->damage) + fminf(e, 0.0f)*b->damage);
            theta_num += b->weight_vol * b->rest_len * eff_e;
        }
        for (uint32_t k = 0u; k < ni->itz_cnt; ++k) {
            const RveItzBondGpu *ib = &m->itz_bonds[m->node_itz_idx[ni->itz_off + k]];
            const float *pa = m->anchors[ib->anchor_idx].world_pos;
            float d[3] = { pa[0]-ni->pos[0], pa[1]-ni->pos[1], pa[2]-ni->pos[2] };
            float yl = v3_len(d);
            float e  = yl - ib->rest_len;
            float eff_e = (ib->damage >= 0.99f) ? fminf(e, 0.0f) : (e*(1.0f - ib->damage) + fminf(e, 0.0f)*ib->damage);
            theta_num += ib->weight_vol_node * ib->rest_len * eff_e;
        }
        float theta = clamp_f((3.0f / fmaxf(ni->weighted_m, 1.0e-18f)) * theta_num, -0.25f, 0.25f);
        m->fields[i].dilatation  = theta;
        m->fields[i].pressure_pa = -m->box_mats[ni->box_id].bulk_K * theta;
    }

    for (uint32_t a = 0u; a < m->anchor_count; ++a) {
        RveGrainAnchorGpu *an = &m->anchors[a];
        float theta_num = 0.0f;
        for (uint32_t k = 0u; k < an->itz_cnt; ++k) {
            const RveItzBondGpu *ib = &m->itz_bonds[m->anchor_itz_idx[an->itz_off + k]];
            const float *pi = m->nodes[ib->node_idx].pos;
            float d[3] = { an->world_pos[0]-pi[0], an->world_pos[1]-pi[1], an->world_pos[2]-pi[2] };
            float yl = v3_len(d);
            float e  = yl - ib->rest_len;
            float eff_e = (ib->damage >= 0.99f) ? fminf(e, 0.0f) : (e*(1.0f - ib->damage) + fminf(e, 0.0f)*ib->damage);
            theta_num += ib->weight_vol_anchor * ib->rest_len * eff_e;
        }
        float ma      = fmaxf(an->weighted_m, 1.0e-18f);
        float theta_a = clamp_f((3.0f / ma) * theta_num, -0.25f, 0.25f);
        an->dilatation  = theta_a;
        an->pressure_pa = -m->grains[an->grain_id].bulk_K * theta_a;
    }

    // 3. Evaluate canonical ITZ bonds once
    uint32_t broken_itz = 0u;
    for (uint32_t b_idx = 0u; b_idx < m->itz_count; ++b_idx) {
        RveItzBondGpu *b = &m->itz_bonds[b_idx];
        const RveNodeGpu        *ni = &m->nodes[b->node_idx];
        const RveGrainAnchorGpu *an = &m->anchors[b->anchor_idx];
        const RveGrainGpu       *gr = &m->grains[b->grain_id];
        const RveBoxMatGpu      *mi = &m->box_mats[ni->box_id];

        float yv[3] = { an->world_pos[0]-ni->pos[0], an->world_pos[1]-ni->pos[1], an->world_pos[2]-ni->pos[2] };
        float yl = v3_len(yv);
        if (yl < 1.0e-7f) {
            b->force_on_binder[0] = b->force_on_binder[1] = b->force_on_binder[2] = 0.0f;
            b->f_normal = 0.0f;
            continue;
        }
        float dir[3] = { yv[0]/yl, yv[1]/yl, yv[2]/yl };
        float xi = b->rest_len;
        float xi_stiff = fmaxf(xi, 0.55f * m->spacing_m);
        float e = yl - xi;
        float s = e / xi_stiff;

        float theta_i = m->fields[b->node_idx].dilatation;
        float p_i     = m->fields[b->node_idx].pressure_pa;
        float inv_mi  = 1.0f / fmaxf(ni->weighted_m, 1.0e-18f);
        float theta_a = an->dilatation;
        float p_a     = an->pressure_pa;
        float inv_ma  = 1.0f / fmaxf(an->weighted_m, 1.0e-18f);

        float ed_i = e - (theta_i * (1.0f / 3.0f)) * xi;
        float ed_a = e - (theta_a * (1.0f / 3.0f)) * xi;

        float K_ij    = (2.0f * mi->bulk_K  * gr->bulk_K)  / fmaxf(mi->bulk_K  + gr->bulk_K,  1.0f);
        float G_ij    = (2.0f * mi->shear_G * gr->shear_G) / fmaxf(mi->shear_G + gr->shear_G, 1.0f);
        float Gf_ij   = fminf(mi->fracture_Gf, gr->fracture_Gf) * b->eff_scale;
        float sy0_ij  = fminf(mi->yield_shear, gr->yield_shear) * b->eff_scale;
        float mu_ij   = 0.5f * (mi->dp_friction + gr->dp_friction);

        float ed_avg = 0.5f * (ed_i + ed_a);
        float ed_tr  = ed_avg - b->plastic_ed;
        float p_conf = fmaxf(0.5f * (p_i + p_a), 0.0f);
        float sy_eff = sy0_ij + mu_ij * (p_conf / fmaxf(G_ij, 1.0e6f));
        float ed_lim = sy_eff * xi_stiff;

        float pl_ed = b->plastic_ed;
        float dmg   = b->damage;
        if (dmg < 0.99f && fabsf(ed_tr) > ed_lim) {
            float excess = fabsf(ed_tr) - ed_lim;
            float sgn = (ed_tr >= 0.0f) ? 1.0f : -1.0f;
            pl_ed = clamp_f(pl_ed + sgn * excess * (1.0f - mi->hardening), -0.06f * xi_stiff, 0.06f * xi_stiff);
        }

        float s0 = sqrtf(fmaxf((5.0f * Gf_ij) / fmaxf(9.0f * K_ij * m->horizon_m, 1.0f), 1.0e-10f));
        float s_pl = fabsf(pl_ed) / xi_stiff;
        float s_pl_crit = sy0_ij * 2.2f;
        if (dmg < 1.0f) {
            float d_tens = (s > s0) ? sat_f((s - s0) / fmaxf(s0 * 1.25f, 1.0e-5f)) : 0.0f;
            float d_shr  = (s_pl > s_pl_crit) ? sat_f((s_pl - s_pl_crit) / fmaxf(s_pl_crit * 1.4f, 1.0e-5f)) : 0.0f;
            float d_new  = fmaxf(dmg, fmaxf(d_tens, d_shr));
            if (d_new >= 0.96f) d_new = 1.0f;
            dmg = d_new;
        }
        if (dmg >= 0.96f) broken_itz++;

        float ed_e_i = ed_i - pl_ed;
        float ed_e_a = ed_a - pl_ed;
        float t_i = (3.0f * mi->bulk_K  * theta_i * inv_mi) * xi + (15.0f * mi->shear_G * inv_mi) * ed_e_i;
        float t_a = (3.0f * gr->bulk_K  * theta_a * inv_ma) * xi + (15.0f * gr->shear_G * inv_ma) * ed_e_a;
        float t_intact = (t_i + t_a) * b->k_scale * (1.0f - dmg);

        float t_comp = 0.0f;
        if (dmg > 0.001f && e < 0.0f) {
            float K_comp = fminf(mi->bulk_K, gr->bulk_K);
            float c_bond = 18.0f * K_comp / fmaxf(k_pi * powf(m->horizon_m, 4.0f), 1.0e-18f);
            t_comp = dmg * b->k_scale * c_bond * (e / xi_stiff);
        }

        float v_rel[3] = { an->world_vel[0]-ni->vel[0], an->world_vel[1]-ni->vel[1], an->world_vel[2]-ni->vel[2] };
        float v_rel_n = v3_dot(v_rel, dir);
        float cp_g = sqrtf((gr->bulk_K + (4.0f/3.0f)*gr->shear_G) / 2650.0f);
        float cp_ij = 0.5f * (mi->c_p + cp_g);
        float rho_ij = 0.5f * (mi->density + 2650.0f);
        float c_damp = mi->damping_beta * rho_ij * cp_ij * (3.0f * (inv_mi + inv_ma) * 0.5f * xi * xi);
        float t_damp = c_damp * v_rel_n * ((e < 0.0f) ? 1.0f : (1.0f - dmg));

        float f_mag = (t_intact + t_comp + t_damp) * b->weight_vol_node * m->particle_vol;
        float f_vec[3] = { dir[0]*f_mag, dir[1]*f_mag, dir[2]*f_mag };

        if (dmg > 0.01f && e < 0.0f && f_mag < 0.0f) {
            float fn_comp = -f_mag;
            float vt[3] = { v_rel[0] - dir[0]*v_rel_n, v_rel[1] - dir[1]*v_rel_n, v_rel[2] - dir[2]*v_rel_n };
            float vt_ln = v3_len(vt);
            if (vt_ln > 1.0e-5f) {
                float m_node = 1.0f / fmaxf(ni->inv_mass, 1.0e-8f);
                float kt = 0.18f * m_node / fmaxf(dt, 1.0e-9f);
                float fm = fminf(b->mu_post * fn_comp * dmg, kt * vt_ln);
                f_vec[0] += (vt[0]/vt_ln) * fm;
                f_vec[1] += (vt[1]/vt_ln) * fm;
                f_vec[2] += (vt[2]/vt_ln) * fm;
            }
        }
        b->plastic_ed = pl_ed;
        b->damage     = dmg;
        b->force_on_binder[0] = f_vec[0];
        b->force_on_binder[1] = f_vec[1];
        b->force_on_binder[2] = f_vec[2];
        b->f_normal = -f_mag;
    }

    // 4. Binder forces (binder-binder + ITZ gather + binder-grain SDF contact)
    uint32_t broken_binder = 0u;
    for (uint32_t i = 0u; i < m->node_count; ++i) {
        const RveNodeGpu *ni = &m->nodes[i];
        RveFieldGpu *fi = &m->fields[i];
        if (ni->node_type != RVE_NODE_BINDER) {
            memset(fi->force, 0, sizeof(fi->force));
            continue;
        }
        const RveBoxMatGpu *mi = &m->box_mats[ni->box_id];
        float theta_i = fi->dilatation;
        float p_i     = fi->pressure_pa;
        float inv_mi  = 1.0f / fmaxf(ni->weighted_m, 1.0e-18f);

        float f_tot[3] = {0}, vir_d[3] = {0}, vir_s[3] = {0}, fab_d[3] = {0}, fab_s[3] = {0};
        float fab_w = 0.0f, shear_acc = 0.0f, pl_acc = 0.0f, dmg_acc = 0.0f;
        float el_acc = 0.0f, pw_acc = 0.0f, fe_acc = 0.0f;

        uint32_t base_b = i * RVE_MAX_BINDER_NBRS;
        for (uint32_t k = 0u; k < ni->bond_count; ++k) {
            RveBondGpu *b = &m->bonds[base_b + k];
            const RveNodeGpu *nj = &m->nodes[b->nbr_idx];
            const RveBoxMatGpu *mj = &m->box_mats[nj->box_id];
            float theta_j = m->fields[b->nbr_idx].dilatation;
            float p_j     = m->fields[b->nbr_idx].pressure_pa;
            float inv_mj  = 1.0f / fmaxf(nj->weighted_m, 1.0e-18f);

            float yv[3] = { nj->pos[0]-ni->pos[0], nj->pos[1]-ni->pos[1], nj->pos[2]-ni->pos[2] };
            float yl = v3_len(yv);
            if (yl < 1.0e-7f) continue;
            float dir[3] = { yv[0]/yl, yv[1]/yl, yv[2]/yl };
            float xi = b->rest_len;
            float e  = yl - xi;
            float s  = e / xi;

            float ed_i = e - (theta_i * (1.0f/3.0f)) * xi;
            float ed_j = e - (theta_j * (1.0f/3.0f)) * xi;

            float K_ij    = (2.0f * mi->bulk_K  * mj->bulk_K)  / fmaxf(mi->bulk_K  + mj->bulk_K,  1.0f);
            float G_ij    = (2.0f * mi->shear_G * mj->shear_G) / fmaxf(mi->shear_G + mj->shear_G, 1.0f);
            float Gf_ij   = fminf(mi->fracture_Gf, mj->fracture_Gf) * b->eff_scale;
            float sy0_ij  = fminf(mi->yield_shear, mj->yield_shear) * b->eff_scale;
            float mu_ij   = 0.5f * (mi->dp_friction + mj->dp_friction);
            float hard_ij = 0.5f * (mi->hardening   + mj->hardening);

            float ed_avg = 0.5f * (ed_i + ed_j);
            float ed_tr  = ed_avg - b->plastic_ed;
            float p_conf = fmaxf(0.5f * (p_i + p_j), 0.0f);
            float sy_eff = sy0_ij + mu_ij * (p_conf / fmaxf(G_ij, 1.0e6f));
            float ed_lim = sy_eff * xi;

            float pl_ed = b->plastic_ed;
            float dmg   = b->damage;
            float d_pl_step = 0.0f;
            if (dmg < 0.99f && fabsf(ed_tr) > ed_lim) {
                float excess = fabsf(ed_tr) - ed_lim;
                float sgn = (ed_tr >= 0.0f) ? 1.0f : -1.0f;
                float prev = pl_ed;
                pl_ed = clamp_f(pl_ed + sgn * excess * (1.0f - hard_ij), -0.06f * xi, 0.06f * xi);
                d_pl_step = fabsf(pl_ed - prev);
            }

            float s0 = sqrtf(fmaxf((5.0f * Gf_ij) / fmaxf(9.0f * K_ij * m->horizon_m, 1.0f), 1.0e-10f));
            float s_pl = fabsf(pl_ed) / xi;
            float s_pl_crit = sy0_ij * 2.2f;
            if (dmg < 1.0f) {
                float d_tens = (s > s0) ? sat_f((s - s0) / fmaxf(s0 * 1.25f, 1.0e-5f)) : 0.0f;
                float d_shr  = (s_pl > s_pl_crit) ? sat_f((s_pl - s_pl_crit) / fmaxf(s_pl_crit * 1.4f, 1.0e-5f)) : 0.0f;
                float d_new  = fmaxf(dmg, fmaxf(d_tens, d_shr));
                if (d_new >= 0.96f) d_new = 1.0f;
                dmg = d_new;
            }
            if (dmg >= 0.96f) broken_binder++;

            b->plastic_ed = pl_ed;
            b->damage     = dmg;

            float ed_e_i = ed_i - pl_ed;
            float ed_e_j = ed_j - pl_ed;
            float k_scale = (b->eff_scale < 0.80f) ? 0.88f : fminf(b->eff_scale, 1.08f);
            float t_i = (3.0f * mi->bulk_K * theta_i * inv_mi) * xi + (15.0f * mi->shear_G * inv_mi) * ed_e_i;
            float t_j = (3.0f * mj->bulk_K * theta_j * inv_mj) * xi + (15.0f * mj->shear_G * inv_mj) * ed_e_j;
            float t_intact = (t_i + t_j) * k_scale * (1.0f - dmg);

            float t_comp = 0.0f;
            if (dmg > 0.001f && e < 0.0f) {
                float c_bond = 18.0f * K_ij / fmaxf(k_pi * powf(m->horizon_m, 4.0f), 1.0e-18f);
                t_comp = dmg * c_bond * (e / xi);
            }

            float dv[3] = { nj->vel[0]-ni->vel[0], nj->vel[1]-ni->vel[1], nj->vel[2]-ni->vel[2] };
            float v_rel = v3_dot(dv, dir);
            float beta = 0.5f * (mi->damping_beta + mj->damping_beta);
            float cp_ij = 0.5f * (mi->c_p + mj->c_p);
            float rho_ij = 0.5f * (mi->density + mj->density);
            float c_damp = beta * rho_ij * cp_ij * (3.0f * (inv_mi + inv_mj) * 0.5f * xi * xi);
            float t_damp = c_damp * v_rel * ((e < 0.0f) ? 1.0f : (1.0f - dmg));

            float f_mag = (t_intact + t_comp + t_damp) * b->weight_vol * m->particle_vol;
            float fv[3] = { dir[0]*f_mag, dir[1]*f_mag, dir[2]*f_mag };

            // Post-crack tangential Coulomb friction under compression (matches GPU rve_binder_force)
            if (dmg > 0.01f && e < 0.0f && f_mag < 0.0f) {
                float fn_comp = -f_mag;
                float vt[3] = { dv[0] - dir[0]*v_rel, dv[1] - dir[1]*v_rel, dv[2] - dir[2]*v_rel };
                float vt_ln = v3_len(vt);
                if (vt_ln > 1.0e-5f) {
                    float m_i   = 1.0f / fmaxf(ni->inv_mass, 1.0e-8f);
                    float m_j   = 1.0f / fmaxf(nj->inv_mass, 1.0e-8f);
                    float m_sym = 0.5f * (m_i + m_j);
                    float kt    = 0.18f * m_sym / fmaxf(dt, 1.0e-9f);
                    float mu_bb = 0.65f + 0.50f * mu_ij;
                    float fm    = fminf(mu_bb * fn_comp * dmg, kt * vt_ln);
                    fv[0] += (vt[0] / vt_ln) * fm;
                    fv[1] += (vt[1] / vt_ln) * fm;
                    fv[2] += (vt[2] / vt_ln) * fm;
                }
            }
            f_tot[0] += fv[0]; f_tot[1] += fv[1]; f_tot[2] += fv[2];

            vir_d[0] += 0.5f * fv[0] * yv[0];
            vir_d[1] += 0.5f * fv[1] * yv[1];
            vir_d[2] += 0.5f * fv[2] * yv[2];
            vir_s[0] += 0.5f * fv[0] * yv[1];
            vir_s[1] += 0.5f * fv[1] * yv[2];
            vir_s[2] += 0.5f * fv[2] * yv[0];

            if (f_mag < 0.0f) {
                float wc = -0.5f * f_mag;
                fab_d[0] += wc * dir[0]*dir[0];
                fab_d[1] += wc * dir[1]*dir[1];
                fab_d[2] += wc * dir[2]*dir[2];
                fab_s[0] += wc * dir[0]*dir[1];
                fab_s[1] += wc * dir[1]*dir[2];
                fab_s[2] += wc * dir[2]*dir[0];
                fab_w += wc;
            }
            el_acc += 0.25f * fabsf((t_intact + t_comp) * b->weight_vol * m->particle_vol * e);
            pw_acc += 0.5f * fabsf(t_intact * b->weight_vol * m->particle_vol) * d_pl_step;
            fe_acc += 0.5f * dmg * Gf_ij * (b->weight_vol / fmaxf(xi, 1.0e-5f));
            shear_acc += fabsf(ed_e_i / xi) * (2.0f * mi->shear_G) * (1.0f - dmg);
            pl_acc += s_pl;
            dmg_acc += dmg;
        }

        for (uint32_t k = 0u; k < ni->itz_cnt; ++k) {
            const RveItzBondGpu *ib = &m->itz_bonds[m->node_itz_idx[ni->itz_off + k]];
            const RveGrainGpu   *gr = &m->grains[ib->grain_id];
            f_tot[0] += ib->force_on_binder[0];
            f_tot[1] += ib->force_on_binder[1];
            f_tot[2] += ib->force_on_binder[2];
            float rg[3] = { gr->pos[0]-ni->pos[0], gr->pos[1]-ni->pos[1], gr->pos[2]-ni->pos[2] };
            vir_d[0] += ib->force_on_binder[0] * rg[0];
            vir_d[1] += ib->force_on_binder[1] * rg[1];
            vir_d[2] += ib->force_on_binder[2] * rg[2];
            vir_s[0] += ib->force_on_binder[0] * rg[1];
            vir_s[1] += ib->force_on_binder[1] * rg[2];
            vir_s[2] += ib->force_on_binder[2] * rg[0];
            if (ib->f_normal > 0.0f) {
                float rl = fmaxf(v3_len(rg), 1.0e-6f);
                float d[3] = { rg[0]/rl, rg[1]/rl, rg[2]/rl };
                fab_d[0] += ib->f_normal * d[0]*d[0];
                fab_d[1] += ib->f_normal * d[1]*d[1];
                fab_d[2] += ib->f_normal * d[2]*d[2];
                fab_s[0] += ib->f_normal * d[0]*d[1];
                fab_s[1] += ib->f_normal * d[1]*d[2];
                fab_s[2] += ib->f_normal * d[2]*d[0];
                fab_w += ib->f_normal;
            }
        }

        float inv_cnt = (ni->bond_count > 0u) ? (1.0f / (float)ni->bond_count) : 0.0f;
        fi->force[0] = f_tot[0]; fi->force[1] = f_tot[1]; fi->force[2] = f_tot[2];
        fi->shear_pa     = shear_acc * inv_cnt * 1.45f;
        fi->plastic_eq   = pl_acc * inv_cnt;
        fi->damage       = dmg_acc * inv_cnt;
        fi->virial_diag[0] = vir_d[0]; fi->virial_diag[1] = vir_d[1]; fi->virial_diag[2] = vir_d[2];
        fi->virial_shr[0]  = vir_s[0]; fi->virial_shr[1]  = vir_s[1]; fi->virial_shr[2]  = vir_s[2];
        fi->elastic_e  = el_acc;
        fi->plastic_w  = pw_acc;
        fi->fracture_e = fe_acc;
        fi->fabric_diag[0] = fab_d[0]; fi->fabric_diag[1] = fab_d[1]; fi->fabric_diag[2] = fab_d[2];
        fi->fabric_shr[0]  = fab_s[0]; fi->fabric_shr[1]  = fab_s[1]; fi->fabric_shr[2]  = fab_s[2];
        fi->fabric_w_sum   = fab_w;
    }

    // 5. Symmetric Binder-vs-Grain SDF Contact (both node i and grain g get exact +/- f_c)
    float (*grain_f)[3]   = calloc(m->grain_count, sizeof(float[3]));
    float (*grain_tau)[3] = calloc(m->grain_count, sizeof(float[3]));
    float (*grain_kr)[3]  = calloc(m->grain_count, sizeof(float[3]));
    float (*grain_cr)[3]  = calloc(m->grain_count, sizeof(float[3]));
    float (*grain_vd)[3]  = calloc(m->grain_count, sizeof(float[3]));
    float (*grain_vs)[3]  = calloc(m->grain_count, sizeof(float[3]));
    uint32_t *grain_cc    = calloc(m->grain_count, sizeof(uint32_t));
    float    *grain_ld    = calloc(m->grain_count, sizeof(float));

    for (uint32_t i = 0u; i < m->node_count; ++i) {
        const RveNodeGpu *ni = &m->nodes[i];
        if (ni->node_type != RVE_NODE_BINDER) continue;
        const RveBoxMatGpu *mi = &m->box_mats[ni->box_id];
        float m_node    = 1.0f / fmaxf(ni->inv_mass, 1.0e-8f);
        float kn_bg_mat = (mi->bulk_K + (4.0f/3.0f)*mi->shear_G) * m->spacing_m * 0.85f;

        for (uint32_t g = 0u; g < m->grain_count; ++g) {
            const RveGrainGpu *gr = &m->grains[g];
            float rel[3] = { ni->pos[0]-gr->pos[0], ni->pos[1]-gr->pos[1], ni->pos[2]-gr->pos[2] };
            float rc = gr->radius + ni->radius * 0.5f;
            if (v3_dot(rel, rel) >= rc*rc) continue;

            float loc[3];
            quat_inv_rot(gr->quat, rel, loc);
            float inv_r = 1.0f / fmaxf(gr->radius, 1.0e-5f);
            float pu[3] = { loc[0]*inv_r, loc[1]*inv_r, loc[2]*inv_r };
            float sd = 1.0f, nl[3];
            rve_cpu_eval_sdf_unit(&m->specs[gr->shape_id], &m->recipes[gr->shape_id], pu, &sd, nl);
            if (sd < 0.0f) {
                const RveGranRecipeGpu *rc_g = &m->recipes[gr->shape_id];
                float inv_I_max_u = fmaxf(rc_g->inv_inertia_unit[0],
                                          fmaxf(rc_g->inv_inertia_unit[1], rc_g->inv_inertia_unit[2]));
                float m_rot_g = 1.0f / fmaxf(inv_I_max_u * gr->inv_mass, 1.0e-8f);
                float m_c_bg  = fminf(m_node, m_rot_g);
                float kn_bg_g = fminf(kn_bg_mat, m_c_bg * (0.060f / fmaxf(dt*dt, 1.0e-18f)));
                float cn_bg_g = 2.0f * 0.55f * sqrtf(kn_bg_g * m_c_bg);

                float pen = fminf(-sd * gr->radius, gr->radius * 0.30f);
                float nw[3];
                quat_rot(gr->quat, nl, nw);
                float nlen = fmaxf(v3_len(nw), 1.0e-6f);
                nw[0]/=nlen; nw[1]/=nlen; nw[2]/=nlen;
                float wcr[3];
                v3_cross(gr->omega, rel, wcr);
                float v_rel[3] = { ni->vel[0]-(gr->vel[0]+wcr[0]), ni->vel[1]-(gr->vel[1]+wcr[1]), ni->vel[2]-(gr->vel[2]+wcr[2]) };
                float mu_c = gr->friction_mu * ((gr->is_sand != 0u) ? mi->friction_post_sand : mi->friction_post_stone);
                float fc[3], fn = 0.0f;
                eval_contact_force_cpu(pen, nw, v_rel, kn_bg_g, cn_bg_g, mu_c, dt, fc, &fn);

                m->fields[i].force[0] += fc[0];
                m->fields[i].force[1] += fc[1];
                m->fields[i].force[2] += fc[2];

                float rg[3] = { -rel[0], -rel[1], -rel[2] };
                m->fields[i].virial_diag[0] += fc[0]*rg[0];
                m->fields[i].virial_diag[1] += fc[1]*rg[1];
                m->fields[i].virial_diag[2] += fc[2]*rg[2];
                m->fields[i].virial_shr[0]  += fc[0]*rg[1];
                m->fields[i].virial_shr[1]  += fc[1]*rg[2];
                m->fields[i].virial_shr[2]  += fc[2]*rg[0];
                if (fn > 0.0f) {
                    m->fields[i].fabric_diag[0] += fn * nw[0] * nw[0];
                    m->fields[i].fabric_diag[1] += fn * nw[1] * nw[1];
                    m->fields[i].fabric_diag[2] += fn * nw[2] * nw[2];
                    m->fields[i].fabric_shr[0]  += fn * nw[0] * nw[1];
                    m->fields[i].fabric_shr[1]  += fn * nw[1] * nw[2];
                    m->fields[i].fabric_shr[2]  += fn * nw[2] * nw[0];
                    m->fields[i].fabric_w_sum   += fn;
                }

                float fg[3] = { -fc[0], -fc[1], -fc[2] };
                float tq[3];
                v3_cross(rel, fg, tq);
                grain_f[g][0] += fg[0]; grain_f[g][1] += fg[1]; grain_f[g][2] += fg[2];
                grain_tau[g][0] += tq[0]; grain_tau[g][1] += tq[1]; grain_tau[g][2] += tq[2];
                grain_ld[g] += fn;
                grain_cc[g]++;

                float kt_bg = 0.55f * kn_bg_g;
                float ct_bg = (fn > 0.0f) ? (1.10f * kn_bg_g * dt) : 0.0f;
                float rloc[3], dloc[3], lloc[3];
                quat_inv_rot(gr->quat, rg, rloc);
                quat_inv_rot(gr->quat, nw, dloc);
                v3_cross(rloc, dloc, lloc);
                float r2 = v3_dot(rloc, rloc);
                for (int a = 0; a < 3; ++a) {
                    float ln2 = lloc[a] * lloc[a];
                    float lt2 = fmaxf((r2 - rloc[a] * rloc[a]) - ln2, 0.0f);
                    grain_kr[g][a] += kn_bg_g * ln2 + kt_bg * lt2;
                    grain_cr[g][a] += cn_bg_g * ln2 + ct_bg * lt2;
                }
            }
        }
    }

    // 6. Grain ITZ gather + Grain-Grain Polyhedral DEM
    for (uint32_t g = 0u; g < m->grain_count; ++g) {
        const RveGrainGpu *gi = &m->grains[g];
        const RveGranRecipeGpu *rc_i_gg = &m->recipes[gi->shape_id];
        float inv_I_ui = fmaxf(rc_i_gg->inv_inertia_unit[0],
                               fmaxf(rc_i_gg->inv_inertia_unit[1], rc_i_gg->inv_inertia_unit[2]));
        float m_rot_gi = 1.0f / fmaxf(inv_I_ui * gi->inv_mass, 1.0e-8f);
        float intact_s = 0.0f;
        for (uint32_t k = 0u; k < gi->itz_cnt; ++k) {
            const RveItzBondGpu *ib = &m->itz_bonds[m->grain_itz_idx[gi->itz_off + k]];
            const RveGrainAnchorGpu *an = &m->anchors[ib->anchor_idx];
            float fg[3] = { -ib->force_on_binder[0], -ib->force_on_binder[1], -ib->force_on_binder[2] };
            float rw[3] = { an->world_pos[0]-gi->pos[0], an->world_pos[1]-gi->pos[1], an->world_pos[2]-gi->pos[2] };
            float tq[3];
            v3_cross(rw, fg, tq);
            grain_f[g][0] += fg[0]; grain_f[g][1] += fg[1]; grain_f[g][2] += fg[2];
            grain_tau[g][0] += tq[0]; grain_tau[g][1] += tq[1]; grain_tau[g][2] += tq[2];
            grain_ld[g] += fabsf(ib->f_normal);
            intact_s += (1.0f - ib->damage);

            const RveNodeGpu *ni_itz = &m->nodes[ib->node_idx];
            float yv[3] = { an->world_pos[0]-ni_itz->pos[0], an->world_pos[1]-ni_itz->pos[1], an->world_pos[2]-ni_itz->pos[2] };
            float yl = v3_len(yv);
            if (yl > 1.0e-7f) {
                const RveBoxMatGpu *mi_itz = &m->box_mats[ni_itz->box_id];
                float dir[3]   = { yv[0]/yl, yv[1]/yl, yv[2]/yl };
                float xi_stiff = fmaxf(ib->rest_len, 0.55f * m->spacing_m);
                float inv_mi   = 1.0f / fmaxf(ni_itz->weighted_m, 1.0e-18f);
                float inv_ma   = 1.0f / fmaxf(an->weighted_m, 1.0e-18f);
                float K_comp   = fminf(mi_itz->bulk_K, gi->bulk_K);
                float c_bond   = 18.0f * K_comp / fmaxf(k_pi * powf(m->horizon_m, 4.0f), 1.0e-18f);
                float k_intact = 15.0f * (mi_itz->shear_G * inv_mi + gi->shear_G * inv_ma) * ib->k_scale * (1.0f - ib->damage);
                float k_comp   = (ib->damage > 0.001f && ib->f_normal > 0.0f) ? (ib->damage * ib->k_scale * c_bond / xi_stiff) : 0.0f;
                float k_n_itz  = (k_intact + k_comp) * ib->weight_vol_node * m->particle_vol;
                float m_node_b = 1.0f / fmaxf(ni_itz->inv_mass, 1.0e-8f);
                float act_w    = (ib->f_normal > 0.0f) ? 1.0f : 0.35f * (1.0f - ib->damage);
                float c_t_itz  = act_w * 0.080f * (m_node_b / fmaxf(dt, 1.0e-9f));

                float rloc[3], dloc[3], lloc[3];
                quat_inv_rot(gi->quat, rw, rloc);
                quat_inv_rot(gi->quat, dir, dloc);
                v3_cross(rloc, dloc, lloc);
                float r2 = v3_dot(rloc, rloc);
                for (int a = 0; a < 3; ++a) {
                    float ln2 = lloc[a] * lloc[a];
                    float lt2 = fmaxf((r2 - rloc[a] * rloc[a]) - ln2, 0.0f);
                    grain_kr[g][a] += k_n_itz * ln2;
                    grain_cr[g][a] += c_t_itz * lt2;
                }
            }
        }
        m->grains[g].itz_intact_frac = (gi->itz_cnt > 0u) ? (intact_s / (float)gi->itz_cnt) : 1.0f;

        for (uint32_t j = g + 1u; j < m->grain_count; ++j) {
            const RveGrainGpu *gj = &m->grains[j];
            float d_ji[3] = { gj->pos[0]-gi->pos[0], gj->pos[1]-gi->pos[1], gj->pos[2]-gi->pos[2] };
            float r_sum = gi->radius + gj->radius;
            if (v3_dot(d_ji, d_ji) >= r_sum * r_sum * 1.02f) continue;

            float m_eff = 1.0f / fmaxf(gi->inv_mass + gj->inv_mass, 1.0e-6f);
            const RveGranRecipeGpu *rc_j_gg = &m->recipes[gj->shape_id];
            float inv_I_uj = fmaxf(rc_j_gg->inv_inertia_unit[0],
                                   fmaxf(rc_j_gg->inv_inertia_unit[1], rc_j_gg->inv_inertia_unit[2]));
            float m_c_gg = fminf(m_eff, fminf(m_rot_gi, 1.0f / fmaxf(inv_I_uj * gj->inv_mass, 1.0e-8f)));
            float E_star = 1.0f / ((1.0f - gi->poisson_nu*gi->poisson_nu)/fmaxf(gi->young_E, 1.0e6f) +
                                   (1.0f - gj->poisson_nu*gj->poisson_nu)/fmaxf(gj->young_E, 1.0e6f));
            float R_eff = (gi->radius * gj->radius) / fmaxf(gi->radius + gj->radius, 1.0e-5f);
            float kn_cap = m_c_gg * (0.060f / fmaxf(dt*dt, 1.0e-18f));
            float mu_pair = 0.5f * (gi->friction_mu + gj->friction_mu);
            float pen_cap = fminf(gi->radius, gj->radius) * 0.35f;

            float fp[3] = {0}, tp[3] = {0}, pl = 0.0f;
            float kri_acc[3] = {0}, cri_acc[3] = {0};
            float krj_acc[3] = {0}, crj_acc[3] = {0};
            uint32_t hits = 0u;
            float inv_ri = 1.0f / fmaxf(gi->radius, 1.0e-5f);
            float inv_rj = 1.0f / fmaxf(gj->radius, 1.0e-5f);

            for (uint32_t k = 0u; k < RVE_HULL_PTS; ++k) {
                float p_loc_i[3] = { m->hulls[gi->shape_id].pts[k][0]*gi->radius,
                                     m->hulls[gi->shape_id].pts[k][1]*gi->radius,
                                     m->hulls[gi->shape_id].pts[k][2]*gi->radius };
                float rw[3]; quat_rot(gi->quat, p_loc_i, rw);
                float pw_rel_j[3] = { rw[0]-d_ji[0], rw[1]-d_ji[1], rw[2]-d_ji[2] };
                float p_in_j[3]; quat_inv_rot(gj->quat, pw_rel_j, p_in_j);
                p_in_j[0]*=inv_rj; p_in_j[1]*=inv_rj; p_in_j[2]*=inv_rj;
                float sd = 1.0f, nl[3];
                rve_cpu_eval_sdf_unit(&m->specs[gj->shape_id], &m->recipes[gj->shape_id], p_in_j, &sd, nl);
                if (sd < 0.0f) {
                    float pen = fminf(-sd * gj->radius, pen_cap);
                    float kn_h = fminf((4.0f/3.0f)*E_star*sqrtf(R_eff*fmaxf(pen, 1.0e-6f)), kn_cap);
                    float cn_h = 2.0f * 0.58f * sqrtf(kn_h * m_c_gg);
                    float nw[3]; quat_rot(gj->quat, nl, nw);
                    float nlen = fmaxf(v3_len(nw), 1.0e-6f); nw[0]/=nlen; nw[1]/=nlen; nw[2]/=nlen;
                    float wci[3], wcj[3];
                    v3_cross(gi->omega, rw, wci); v3_cross(gj->omega, pw_rel_j, wcj);
                    float vr[3] = { (gi->vel[0]+wci[0])-(gj->vel[0]+wcj[0]),
                                    (gi->vel[1]+wci[1])-(gj->vel[1]+wcj[1]),
                                    (gi->vel[2]+wci[2])-(gj->vel[2]+wcj[2]) };
                    float fc[3], fn = 0.0f;
                    eval_contact_force_cpu(pen, nw, vr, kn_h, cn_h, mu_pair, dt, fc, &fn);
                    float tq[3]; v3_cross(rw, fc, tq);
                    fp[0]+=fc[0]; fp[1]+=fc[1]; fp[2]+=fc[2];
                    tp[0]+=tq[0]; tp[1]+=tq[1]; tp[2]+=tq[2];
                    pl += fn; hits++;

                    float kt_h = 0.55f * kn_h;
                    float ct_h = (fn > 0.0f) ? (1.10f * kn_h * dt) : 0.0f;
                    float rloc[3], dloc[3], lloc[3];
                    quat_inv_rot(gi->quat, rw, rloc);
                    quat_inv_rot(gi->quat, nw, dloc);
                    v3_cross(rloc, dloc, lloc);
                    float r2i = v3_dot(rloc, rloc);
                    for (int a = 0; a < 3; ++a) {
                        float ln2 = lloc[a] * lloc[a];
                        float lt2 = fmaxf((r2i - rloc[a] * rloc[a]) - ln2, 0.0f);
                        kri_acc[a] += kn_h * ln2 + kt_h * lt2;
                        cri_acc[a] += cn_h * ln2 + ct_h * lt2;
                    }
                    quat_inv_rot(gj->quat, pw_rel_j, rloc);
                    quat_inv_rot(gj->quat, nw, dloc);
                    v3_cross(rloc, dloc, lloc);
                    float r2j = v3_dot(rloc, rloc);
                    for (int a = 0; a < 3; ++a) {
                        float ln2 = lloc[a] * lloc[a];
                        float lt2 = fmaxf((r2j - rloc[a] * rloc[a]) - ln2, 0.0f);
                        krj_acc[a] += kn_h * ln2 + kt_h * lt2;
                        crj_acc[a] += cn_h * ln2 + ct_h * lt2;
                    }
                }
            }
            for (uint32_t k = 0u; k < RVE_HULL_PTS; ++k) {
                float p_loc_j[3] = { m->hulls[gj->shape_id].pts[k][0]*gj->radius,
                                     m->hulls[gj->shape_id].pts[k][1]*gj->radius,
                                     m->hulls[gj->shape_id].pts[k][2]*gj->radius };
                float rj[3]; quat_rot(gj->quat, p_loc_j, rj);
                float ri[3] = { rj[0]+d_ji[0], rj[1]+d_ji[1], rj[2]+d_ji[2] };
                float p_in_i[3]; quat_inv_rot(gi->quat, ri, p_in_i);
                p_in_i[0]*=inv_ri; p_in_i[1]*=inv_ri; p_in_i[2]*=inv_ri;
                float sd = 1.0f, nl[3];
                rve_cpu_eval_sdf_unit(&m->specs[gi->shape_id], &m->recipes[gi->shape_id], p_in_i, &sd, nl);
                if (sd < 0.0f) {
                    float pen = fminf(-sd * gi->radius, pen_cap);
                    float kn_h = fminf((4.0f/3.0f)*E_star*sqrtf(R_eff*fmaxf(pen, 1.0e-6f)), kn_cap);
                    float cn_h = 2.0f * 0.58f * sqrtf(kn_h * m_c_gg);
                    float nw[3]; quat_rot(gi->quat, nl, nw);
                    float nlen = fmaxf(v3_len(nw), 1.0e-6f);
                    float nw_i[3] = { -nw[0]/nlen, -nw[1]/nlen, -nw[2]/nlen };
                    float wci[3], wcj[3];
                    v3_cross(gi->omega, ri, wci); v3_cross(gj->omega, rj, wcj);
                    float vr[3] = { (gi->vel[0]+wci[0])-(gj->vel[0]+wcj[0]),
                                    (gi->vel[1]+wci[1])-(gj->vel[1]+wcj[1]),
                                    (gi->vel[2]+wci[2])-(gj->vel[2]+wcj[2]) };
                    float fc[3], fn = 0.0f;
                    eval_contact_force_cpu(pen, nw_i, vr, kn_h, cn_h, mu_pair, dt, fc, &fn);
                    float tq[3]; v3_cross(ri, fc, tq);
                    fp[0]+=fc[0]; fp[1]+=fc[1]; fp[2]+=fc[2];
                    tp[0]+=tq[0]; tp[1]+=tq[1]; tp[2]+=tq[2];
                    pl += fn; hits++;

                    float kt_h = 0.55f * kn_h;
                    float ct_h = (fn > 0.0f) ? (1.10f * kn_h * dt) : 0.0f;
                    float rloc[3], dloc[3], lloc[3];
                    quat_inv_rot(gi->quat, ri, rloc);
                    quat_inv_rot(gi->quat, nw_i, dloc);
                    v3_cross(rloc, dloc, lloc);
                    float r2i = v3_dot(rloc, rloc);
                    for (int a = 0; a < 3; ++a) {
                        float ln2 = lloc[a] * lloc[a];
                        float lt2 = fmaxf((r2i - rloc[a] * rloc[a]) - ln2, 0.0f);
                        kri_acc[a] += kn_h * ln2 + kt_h * lt2;
                        cri_acc[a] += cn_h * ln2 + ct_h * lt2;
                    }
                    quat_inv_rot(gj->quat, rj, rloc);
                    quat_inv_rot(gj->quat, nw_i, dloc);
                    v3_cross(rloc, dloc, lloc);
                    float r2j = v3_dot(rloc, rloc);
                    for (int a = 0; a < 3; ++a) {
                        float ln2 = lloc[a] * lloc[a];
                        float lt2 = fmaxf((r2j - rloc[a] * rloc[a]) - ln2, 0.0f);
                        krj_acc[a] += kn_h * ln2 + kt_h * lt2;
                        crj_acc[a] += cn_h * ln2 + ct_h * lt2;
                    }
                }
            }

            if (hits > 0u) {
                float p_norm = 1.0f / (1.0f + 0.55f * (float)(hits - 1u));
                float fd[3] = { fp[0]*p_norm, fp[1]*p_norm, fp[2]*p_norm };
                float td[3] = { tp[0]*p_norm, tp[1]*p_norm, tp[2]*p_norm };
                grain_f[g][0] += fd[0]; grain_f[g][1] += fd[1]; grain_f[g][2] += fd[2];
                grain_tau[g][0] += td[0]; grain_tau[g][1] += td[1]; grain_tau[g][2] += td[2];
                grain_kr[g][0] += kri_acc[0]*p_norm; grain_kr[g][1] += kri_acc[1]*p_norm; grain_kr[g][2] += kri_acc[2]*p_norm;
                grain_cr[g][0] += cri_acc[0]*p_norm; grain_cr[g][1] += cri_acc[1]*p_norm; grain_cr[g][2] += cri_acc[2]*p_norm;
                grain_ld[g] += pl * p_norm; grain_cc[g]++;

                // Exact Newton's 3rd law on grain j
                grain_f[j][0] -= fd[0]; grain_f[j][1] -= fd[1]; grain_f[j][2] -= fd[2];
                float c_arm[3]; v3_cross(d_ji, fd, c_arm);
                grain_tau[j][0] -= (td[0] - c_arm[0]);
                grain_tau[j][1] -= (td[1] - c_arm[1]);
                grain_tau[j][2] -= (td[2] - c_arm[2]);
                grain_kr[j][0] += krj_acc[0]*p_norm; grain_kr[j][1] += krj_acc[1]*p_norm; grain_kr[j][2] += krj_acc[2]*p_norm;
                grain_cr[j][0] += crj_acc[0]*p_norm; grain_cr[j][1] += crj_acc[1]*p_norm; grain_cr[j][2] += crj_acc[2]*p_norm;
                grain_ld[j] += pl * p_norm; grain_cc[j]++;

                grain_vd[g][0] += 0.5f * fd[0] * d_ji[0];
                grain_vd[g][1] += 0.5f * fd[1] * d_ji[1];
                grain_vd[g][2] += 0.5f * fd[2] * d_ji[2];
                grain_vs[g][0] += 0.5f * fd[0] * d_ji[1];
                grain_vs[g][1] += 0.5f * fd[1] * d_ji[2];
                grain_vs[g][2] += 0.5f * fd[2] * d_ji[0];
                grain_vd[j][0] += 0.5f * fd[0] * d_ji[0];
                grain_vd[j][1] += 0.5f * fd[1] * d_ji[1];
                grain_vd[j][2] += 0.5f * fd[2] * d_ji[2];
                grain_vs[j][0] += 0.5f * fd[0] * d_ji[1];
                grain_vs[j][1] += 0.5f * fd[1] * d_ji[2];
                grain_vs[j][2] += 0.5f * fd[2] * d_ji[0];
            }
        }
    }

    // Record exact pre-integration Newton's 3rd Law internal balance (all binder + grain forces & torques)
    {
        double nf[3] = {0}, nt[3] = {0};
        for (uint32_t i = 0u; i < m->node_count; ++i) {
            if (m->nodes[i].node_type != RVE_NODE_BINDER) continue;
            const float *f = m->fields[i].force;
            nf[0] += f[0]; nf[1] += f[1]; nf[2] += f[2];
            float cq[3]; v3_cross(m->nodes[i].pos, f, cq);
            nt[0] += cq[0]; nt[1] += cq[1]; nt[2] += cq[2];
        }
        for (uint32_t g = 0u; g < m->grain_count; ++g) {
            const float *f = grain_f[g];
            nf[0] += f[0]; nf[1] += f[1]; nf[2] += f[2];
            float cq[3]; v3_cross(m->grains[g].pos, f, cq);
            nt[0] += cq[0] + grain_tau[g][0];
            nt[1] += cq[1] + grain_tau[g][1];
            nt[2] += cq[2] + grain_tau[g][2];
        }
        sim->last_net_force[0]  = (float)nf[0];
        sim->last_net_force[1]  = (float)nf[1];
        sim->last_net_force[2]  = (float)nf[2];
        sim->last_net_torque[0] = (float)nt[0];
        sim->last_net_torque[1] = (float)nt[1];
        sim->last_net_torque[2] = (float)nt[2];
    }

    // 7. Integrate Grains (Principal-Frame Semi-Implicit Newmark 6-DOF)
    for (uint32_t g = 0u; g < m->grain_count; ++g) {
        RveGrainGpu *gr = &m->grains[g];
        const RveGranRecipeGpu *rc = &m->recipes[gr->shape_id];
        float inv_r2 = 1.0f / fmaxf(gr->radius * gr->radius, 1.0e-6f);
        float inv_I[3] = {
            rc->inv_inertia_unit[0] * gr->inv_mass * inv_r2,
            rc->inv_inertia_unit[1] * gr->inv_mass * inv_r2,
            rc->inv_inertia_unit[2] * gr->inv_mass * inv_r2,
        };
        float tau_loc[3]; quat_inv_rot(gr->quat, grain_tau[g], tau_loc);
        float w_loc[3];   quat_inv_rot(gr->quat, gr->omega, w_loc);
        float w_loc_n[3];
        for (int a = 0; a < 3; ++a) {
            float wr    = sqrtf(fmaxf(grain_kr[g][a] * inv_I[a], 0.0f)) * dt;
            float denom = 1.0f + (2.0f * 0.85f) * wr + grain_cr[g][a] * inv_I[a] * dt + wr * wr;
            w_loc_n[a]  = (w_loc[a] + (tau_loc[a] * inv_I[a]) * dt) / denom;
        }
        quat_rot(gr->quat, w_loc_n, gr->omega);

        gr->vel[0] += grain_f[g][0] * gr->inv_mass * dt;
        gr->vel[1] += grain_f[g][1] * gr->inv_mass * dt;
        gr->vel[2] += grain_f[g][2] * gr->inv_mass * dt;

        float vm = v3_len(gr->vel); if (vm > 40.0f) { float s = 40.0f/vm; gr->vel[0]*=s; gr->vel[1]*=s; gr->vel[2]*=s; }
        float wm = v3_len(gr->omega); if (wm > 600.0f) { float s = 600.0f/wm; gr->omega[0]*=s; gr->omega[1]*=s; gr->omega[2]*=s; }

        gr->pos[0] += gr->vel[0] * dt;
        gr->pos[1] += gr->vel[1] * dt;
        gr->pos[2] += gr->vel[2] * dt;
        quat_integrate(gr->quat, gr->omega, dt);

        if (gr->pos[1] < gr->radius * 0.20f) {
            gr->pos[1] = gr->radius * 0.20f;
            if (gr->vel[1] < 0.0f) gr->vel[1] = 0.0f;
        }
        gr->contact_load = grain_ld[g];
        gr->contact_cnt  = grain_cc[g];
        gr->virial_diag[0] = grain_vd[g][0]; gr->virial_diag[1] = grain_vd[g][1]; gr->virial_diag[2] = grain_vd[g][2];
        gr->virial_shr[0]  = grain_vs[g][0]; gr->virial_shr[1]  = grain_vs[g][1]; gr->virial_shr[2]  = grain_vs[g][2];
    }

    free(grain_f); free(grain_tau); free(grain_kr); free(grain_cr); free(grain_vd); free(grain_vs); free(grain_cc); free(grain_ld);

    // 8. Integrate Binder Nodes & Apply Boundary Loading
    float h   = m->spacing_m;
    float A_n = h * h;
    float Ly  = (float)m->ny * m->box_size_m;
    uint32_t lmode = (uint32_t)m->cfg.base_spec.load_mode;
    float rm   = smooth_ramp(sim->step_idx, sim->total_steps);
    float rc_f = (lmode == RVE_LOAD_DIRECT_SHEAR)
               ? smooth_ramp(sim->step_idx, (sim->total_steps / 5u > 0u) ? (sim->total_steps / 5u) : 1u)
               : confine_ramp(sim->step_idx, sim->total_steps);
    float rs   = shear_ramp(sim->step_idx, sim->total_steps);
    float disp_y = m->cfg.base_spec.target_strain * Ly * rm;
    float p_conf = m->cfg.base_spec.confining_pressure_pa * rc_f;
    float p_ax   = m->cfg.base_spec.target_axial_stress_pa * rm;

    double top_sum = 0.0, bot_sum = 0.0;
    for (uint32_t i = 0u; i < m->node_count; ++i) {
        RveNodeGpu *n = &m->nodes[i];
        if (n->node_type != RVE_NODE_BINDER) continue;
        float f[3] = { m->fields[i].force[0], m->fields[i].force[1], m->fields[i].force[2] };

        if (lmode == RVE_LOAD_UNIAXIAL_COMP) {
            if (n->bmask & RVE_BMASK_Y_POS) {
                float yt = n->rest_pos[1] - disp_y;
                float f_up = fmaxf(f[1], 0.0f);
                if (f_up > 0.005f) top_sum += f_up;
                n->vel[1] = (yt - n->pos[1]) / fmaxf(dt, 1.0e-12f);
                n->pos[1] = yt;
                f[1] = 0.0f;
                f[0] -= n->vel[0] * m->cfg.base_spec.platen_friction_mu * 30.0f;
                f[2] -= n->vel[2] * m->cfg.base_spec.platen_friction_mu * 30.0f;
            }
        } else if (lmode == RVE_LOAD_TRIAXIAL) {
            if (n->bmask & RVE_BMASK_X_NEG) f[0] += p_conf * A_n;
            if (n->bmask & RVE_BMASK_X_POS) f[0] -= p_conf * A_n;
            if (n->bmask & RVE_BMASK_Z_NEG) f[2] += p_conf * A_n;
            if (n->bmask & RVE_BMASK_Z_POS) f[2] -= p_conf * A_n;
            if (n->bmask & RVE_BMASK_Y_POS) {
                float yt = n->rest_pos[1] - disp_y;
                float f_up = fmaxf(f[1], 0.0f);
                if (f_up > 0.005f) top_sum += f_up;
                n->vel[1] = (yt - n->pos[1]) / fmaxf(dt, 1.0e-12f);
                n->pos[1] = yt;
                f[1] = 0.0f;
                f[0] -= n->vel[0] * m->cfg.base_spec.platen_friction_mu * 25.0f;
                f[2] -= n->vel[2] * m->cfg.base_spec.platen_friction_mu * 25.0f;
            }
        } else if (lmode == RVE_LOAD_DIRECT_SHEAR) {
            float disp_x = m->cfg.base_spec.target_strain * Ly * 1.5f * rs;
            bool is_side = (n->bmask & (RVE_BMASK_X_NEG | RVE_BMASK_X_POS | RVE_BMASK_Z_NEG | RVE_BMASK_Z_POS)) != 0u;
            if (n->rest_pos[1] >= 0.55f * Ly) {
                if (n->bmask & RVE_BMASK_Y_POS) {
                    f[1] -= p_conf * A_n;
                }
                if ((n->bmask & RVE_BMASK_Y_POS) || is_side) {
                    float xt = n->rest_pos[0] + disp_x;
                    float f_shear = fmaxf(-f[0], 0.0f);
                    if (f_shear > 0.005f) top_sum += f_shear;
                    n->vel[0] = (xt - n->pos[0]) / fmaxf(dt, 1.0e-12f);
                    n->pos[0] = xt;
                    f[0] = 0.0f;
                    n->vel[2] = 0.0f;
                    n->pos[2] = n->rest_pos[2];
                    f[2] = 0.0f;
                }
            } else if (n->rest_pos[1] <= 0.45f * Ly && (n->bmask & RVE_BMASK_Y_NEG) == 0u && is_side) {
                float f_react = fmaxf(f[0], 0.0f);
                if (f_react > 0.005f) bot_sum += f_react;
                n->vel[0] = 0.0f;
                n->pos[0] = n->rest_pos[0];
                f[0] = 0.0f;
                n->vel[2] = 0.0f;
                n->pos[2] = n->rest_pos[2];
                f[2] = 0.0f;
            }
        } else {
            float p_iso = (m->cfg.base_spec.target_axial_stress_pa > 1.0e3f) ? p_ax : p_conf;
            if (n->bmask & RVE_BMASK_X_NEG) f[0] += p_iso * A_n;
            if (n->bmask & RVE_BMASK_X_POS) f[0] -= p_iso * A_n;
            if (n->bmask & RVE_BMASK_Z_NEG) f[2] += p_iso * A_n;
            if (n->bmask & RVE_BMASK_Z_POS) f[2] -= p_iso * A_n;
            if (n->bmask & RVE_BMASK_Y_NEG) f[1] += p_iso * A_n;
            if (n->bmask & RVE_BMASK_Y_POS) { f[1] -= p_iso * A_n; top_sum += p_iso * A_n; }
        }

        n->vel[0] = (n->vel[0] + f[0] * n->inv_mass * dt) * (1.0f - 0.0025f);
        n->vel[1] = (n->vel[1] + f[1] * n->inv_mass * dt) * (1.0f - 0.0025f);
        n->vel[2] = (n->vel[2] + f[2] * n->inv_mass * dt) * (1.0f - 0.0025f);
        if (lmode == RVE_LOAD_DIRECT_SHEAR && (n->bmask & RVE_BMASK_Y_POS)) {
            n->vel[1] *= (rs <= 0.0f) ? 0.960f : 0.980f;
        }
        float vm = v3_len(n->vel);
        if (vm > 60.0f) { float s = 60.0f/vm; n->vel[0]*=s; n->vel[1]*=s; n->vel[2]*=s; }

        if (lmode == RVE_LOAD_DIRECT_SHEAR &&
            (((n->rest_pos[1] >= 0.55f * Ly) && ((n->bmask & (RVE_BMASK_Y_POS | RVE_BMASK_X_NEG | RVE_BMASK_X_POS | RVE_BMASK_Z_NEG | RVE_BMASK_Z_POS)) != 0u)) ||
             ((n->rest_pos[1] <= 0.45f * Ly) && ((n->bmask & RVE_BMASK_Y_NEG) == 0u) && ((n->bmask & (RVE_BMASK_X_NEG | RVE_BMASK_X_POS | RVE_BMASK_Z_NEG | RVE_BMASK_Z_POS)) != 0u)))) {
            n->pos[1] += n->vel[1] * dt;
        } else if ((lmode == RVE_LOAD_UNIAXIAL_COMP || lmode == RVE_LOAD_TRIAXIAL) && (n->bmask & RVE_BMASK_Y_POS)) {
            n->pos[0] += n->vel[0] * dt; n->pos[2] += n->vel[2] * dt;
        } else {
            n->pos[0] += n->vel[0] * dt; n->pos[1] += n->vel[1] * dt; n->pos[2] += n->vel[2] * dt;
        }

        if (lmode == RVE_LOAD_DIRECT_SHEAR && (n->bmask & RVE_BMASK_Y_NEG)) {
            float f_react = fmaxf(f[0], 0.0f);
            if (f_react > 0.005f) bot_sum += f_react;
            n->pos[0] = n->rest_pos[0]; n->pos[1] = n->rest_pos[1]; n->pos[2] = n->rest_pos[2];
            n->vel[0] = n->vel[1] = n->vel[2] = 0.0f;
        } else if (lmode != RVE_LOAD_HYDROSTATIC && (n->bmask & RVE_BMASK_Y_NEG)) {
            float f_react = fmaxf(-f[1], 0.0f);
            if (f_react > 0.005f) bot_sum += f_react;
            n->pos[1] = n->rest_pos[1];
            if (n->vel[1] < 0.0f) n->vel[1] = 0.0f;
            n->vel[0] *= 0.85f; n->vel[2] *= 0.85f;
        } else if (lmode == RVE_LOAD_HYDROSTATIC && n->pos[1] < 0.0f) {
            n->pos[1] = 0.0f;
            if (n->vel[1] < 0.0f) n->vel[1] = 0.0f;
        }
    }

    sim->step_idx++;
    sim->state.step_counter = sim->step_idx;
    sim->state.sim_time_s  += dt;
    sim->state.top_force_n_i = (int32_t)llround(top_sum * 100.0);
    sim->state.bot_force_n_i = (int32_t)llround(bot_sum * 100.0);
    sim->state.broken_binder_u = broken_binder;
    sim->state.broken_itz_u    = broken_itz;
    sim->state.platen_y = (lmode == RVE_LOAD_UNIAXIAL_COMP || lmode == RVE_LOAD_TRIAXIAL) ? (Ly - disp_y) : Ly;
    sim->state.platen_x = (lmode == RVE_LOAD_DIRECT_SHEAR) ? (m->cfg.base_spec.target_strain * Ly * 1.5f * rs) : 0.0f;
    sim->state.current_confining_pa = p_conf;
    sim->state.current_axial_pa     = (lmode == RVE_LOAD_HYDROSTATIC) ? ((m->cfg.base_spec.target_axial_stress_pa > 1.0e3f) ? p_ax : p_conf) : p_ax;
    sim->state.current_strain       = m->cfg.base_spec.target_strain * ((lmode == RVE_LOAD_DIRECT_SHEAR) ? rs : rm);

    // Helper math: rigid-translation-invariant centered least-squares strain per box
    // matches GPU rve_reduce_boxes.comp.slang / rve_meta_reduce_boxes.comp.slang identically.
    for (uint32_t b = 0u; b < m->box_count; ++b) {
        if (m->box_meta[b].debond_onset_strain > 0.0f) continue;
        double sa_d = 0.0, st_d = 0.0;
        uint32_t sa_n = 0u, st_n = 0u;
        for (uint32_t bi = 0u; bi < m->itz_count; ++bi) {
            const RveItzBondGpu *ib = &m->itz_bonds[bi];
            if (m->nodes[ib->node_idx].box_id != b) continue;
            if (m->grains[ib->grain_id].is_sand != 0u) { sa_d += ib->damage; sa_n++; }
            else                                       { st_d += ib->damage; st_n++; }
        }
        float d_sa = (sa_n > 0u) ? (float)(sa_d / sa_n) : 0.0f;
        float d_st = (st_n > 0u) ? (float)(st_d / st_n) : 0.0f;
        if (fmaxf(d_sa, d_st) > 0.05f) {
            double cov[9] = {0}, su[3] = {0}, sdx[3] = {0}, sdx2[3] = {0};
            uint32_t n_act = 0u;
            const RveBoxMetaGpu *bm = &m->box_meta[b];
            for (uint32_t i = 0u; i < m->node_count; ++i) {
                const RveNodeGpu *ni = &m->nodes[i];
                if (ni->node_type != RVE_NODE_BINDER || ni->box_id != b) continue;
                double disp[3] = { ni->pos[0]-ni->rest_pos[0], ni->pos[1]-ni->rest_pos[1], ni->pos[2]-ni->rest_pos[2] };
                double dX[3]   = { ni->rest_pos[0]-bm->center[0], ni->rest_pos[1]-bm->center[1], ni->rest_pos[2]-bm->center[2] };
                cov[0] += disp[0]*dX[0]; cov[1] += disp[1]*dX[1]; cov[2] += disp[2]*dX[2];
                cov[3] += disp[0]*dX[1]; cov[4] += disp[1]*dX[0];
                cov[5] += disp[1]*dX[2]; cov[6] += disp[2]*dX[1];
                cov[7] += disp[2]*dX[0]; cov[8] += disp[0]*dX[2];
                su[0]  += disp[0];       su[1]  += disp[1];       su[2]  += disp[2];
                sdx[0] += dX[0];         sdx[1] += dX[1];         sdx[2] += dX[2];
                sdx2[0] += dX[0]*dX[0];  sdx2[1] += dX[1]*dX[1];  sdx2[2] += dX[2]*dX[2];
                n_act++;
            }
            double inv_n  = (n_act > 0u) ? (1.0 / (double)n_act) : 0.0;
            double inv_vx = 1.0 / fmax(sdx2[0] - (sdx[0]*sdx[0])*inv_n, 1.0e-18);
            double inv_vy = 1.0 / fmax(sdx2[1] - (sdx[1]*sdx[1])*inv_n, 1.0e-18);
            double inv_vz = 1.0 / fmax(sdx2[2] - (sdx[2]*sdx[2])*inv_n, 1.0e-18);
            double eps[6] = {
                (cov[0] - su[0]*sdx[0]*inv_n) * inv_vx,
                (cov[1] - su[1]*sdx[1]*inv_n) * inv_vy,
                (cov[2] - su[2]*sdx[2]*inv_n) * inv_vz,
                (cov[3] - su[0]*sdx[1]*inv_n) * inv_vy + (cov[4] - su[1]*sdx[0]*inv_n) * inv_vx,
                (cov[5] - su[1]*sdx[2]*inv_n) * inv_vz + (cov[6] - su[2]*sdx[1]*inv_n) * inv_vy,
                (cov[7] - su[2]*sdx[0]*inv_n) * inv_vx + (cov[8] - su[0]*sdx[2]*inv_n) * inv_vz,
            };
            float e_norm = sqrtf((float)(eps[0]*eps[0] + eps[1]*eps[1] + eps[2]*eps[2] +
                                         0.5 * (eps[3]*eps[3] + eps[4]*eps[4] + eps[5]*eps[5])));
            m->box_meta[b].debond_onset_strain = e_norm;
        }
    }
}

static void compute_box_ceff(const RveMesostructure *m, uint32_t b,
                             float *out_c11, float *out_c12, float *out_g_eff, float *out_pl_eq) {
    double b_dmg = 0.0, pl_eq = 0.0, sa_d = 0.0, st_d = 0.0;
    uint32_t act = 0u, sa_n = 0u, st_n = 0u;
    for (uint32_t i = 0u; i < m->node_count; ++i) {
        const RveNodeGpu *ni = &m->nodes[i];
        if (ni->node_type != RVE_NODE_BINDER || ni->box_id != b) continue;
        b_dmg += m->fields[i].damage;
        pl_eq += m->fields[i].plastic_eq;
        act++;
    }
    for (uint32_t bi = 0u; bi < m->itz_count; ++bi) {
        const RveItzBondGpu *ib = &m->itz_bonds[bi];
        if (m->nodes[ib->node_idx].box_id != b) continue;
        if (m->grains[ib->grain_id].is_sand != 0u) { sa_d += ib->damage; sa_n++; }
        else                                       { st_d += ib->damage; st_n++; }
    }
    float b_mean_dmg = (act > 0u) ? (float)(b_dmg / act) : 0.0f;
    float itz_sand_d = (sa_n > 0u) ? (float)(sa_d / sa_n) : 0.0f;
    float itz_st_d   = (st_n > 0u) ? (float)(st_d / st_n) : 0.0f;

    const RveBoxMetaGpu *meta = &m->box_meta[b];
    const RveBoxMatGpu  *mat  = &m->box_mats[b];
    float f_st = meta->stone_vol_frac;
    float f_sa = meta->sand_vol_frac;
    float f_bi = fmaxf(1.0f - f_st - f_sa, 0.1f);
    float K_st = 40.0e9f, G_st = 30.0e9f;
    float K_sa = 26.2e9f, G_sa = 18.0e9f;
    float dmg_eff = sat_f(b_mean_dmg * 0.75f + 0.25f * fmaxf(itz_sand_d, itz_st_d));
    float K_eff = (f_bi * mat->bulk_K + f_sa * K_sa * mat->k_scale_sand + f_st * K_st * mat->k_scale_stone) * (1.0f - 0.85f * dmg_eff);
    float G_eff = (f_bi * mat->shear_G + f_sa * G_sa * mat->k_scale_sand + f_st * G_st * mat->k_scale_stone) * (1.0f - 0.90f * dmg_eff);
    *out_c11   = K_eff + (4.0f / 3.0f) * G_eff;
    *out_c12   = K_eff - (2.0f / 3.0f) * G_eff;
    *out_g_eff = G_eff;
    *out_pl_eq = (act > 0u) ? (float)(pl_eq / act) : 0.0f;
}

void rve_exact_extract_frame(const RveExactSolver *sim, uint32_t box_index, RveGroundTruthFrame *out_frame) {
    if (sim == nullptr || out_frame == nullptr) return;
    memset(out_frame, 0, sizeof(*out_frame));
    const RveMesostructure *m = &sim->meso;

    bool all_boxes = (box_index == UINT32_MAX || box_index >= m->box_count);
    uint32_t b_lo = all_boxes ? 0u : box_index;
    uint32_t b_hi = all_boxes ? m->box_count : (box_index + 1u);

    double vir_d[3] = {0}, vir_s[3] = {0}, eps[6] = {0}, fab_d[3] = {0}, fab_s[3] = {0};
    double theta_s = 0.0, el_e = 0.0, pl_w = 0.0, fr_e = 0.0, ke = 0.0;
    double b_dmg_s = 0.0, itz_sa_d = 0.0, itz_st_d = 0.0, fab_w = 0.0;
    uint32_t act_cnt = 0u, brk_b = 0u, tot_b = 0u, itz_sa_n = 0u, itz_st_n = 0u, chains = 0u, gcnt = 0u;

    uint32_t nb = b_hi - b_lo;
    double (*box_cov)[9]  = (double (*)[9])calloc(nb, sizeof(*box_cov));
    double (*box_su)[3]   = (double (*)[3])calloc(nb, sizeof(*box_su));
    double (*box_sdx)[3]  = (double (*)[3])calloc(nb, sizeof(*box_sdx));
    double (*box_sdx2)[3] = (double (*)[3])calloc(nb, sizeof(*box_sdx2));
    uint32_t *box_nact    = (uint32_t *)calloc(nb, sizeof(*box_nact));

    for (uint32_t i = 0u; i < m->node_count; ++i) {
        const RveNodeGpu *ni = &m->nodes[i];
        if (ni->node_type != RVE_NODE_BINDER) continue;
        if (ni->box_id < b_lo || ni->box_id >= b_hi) continue;
        const RveFieldGpu *fi = &m->fields[i];
        const RveBoxMetaGpu *bm = &m->box_meta[ni->box_id];

        for (int k = 0; k < 3; ++k) {
            vir_d[k] += fi->virial_diag[k];
            vir_s[k] += fi->virial_shr[k];
            fab_d[k] += fi->fabric_diag[k];
            fab_s[k] += fi->fabric_shr[k];
        }
        uint32_t bi_loc = ni->box_id - b_lo;
        double disp[3] = { ni->pos[0]-ni->rest_pos[0], ni->pos[1]-ni->rest_pos[1], ni->pos[2]-ni->rest_pos[2] };
        double dX[3]   = { ni->rest_pos[0]-bm->center[0], ni->rest_pos[1]-bm->center[1], ni->rest_pos[2]-bm->center[2] };
        box_cov[bi_loc][0]  += disp[0]*dX[0]; box_cov[bi_loc][1]  += disp[1]*dX[1]; box_cov[bi_loc][2]  += disp[2]*dX[2];
        box_cov[bi_loc][3]  += disp[0]*dX[1]; box_cov[bi_loc][4]  += disp[1]*dX[0];
        box_cov[bi_loc][5]  += disp[1]*dX[2]; box_cov[bi_loc][6]  += disp[2]*dX[1];
        box_cov[bi_loc][7]  += disp[2]*dX[0]; box_cov[bi_loc][8]  += disp[0]*dX[2];
        box_su[bi_loc][0]   += disp[0];       box_su[bi_loc][1]   += disp[1];       box_su[bi_loc][2]   += disp[2];
        box_sdx[bi_loc][0]  += dX[0];         box_sdx[bi_loc][1]  += dX[1];         box_sdx[bi_loc][2]  += dX[2];
        box_sdx2[bi_loc][0] += dX[0]*dX[0];   box_sdx2[bi_loc][1] += dX[1]*dX[1];   box_sdx2[bi_loc][2] += dX[2]*dX[2];
        box_nact[bi_loc]++;

        theta_s += fi->dilatation;
        el_e += fi->elastic_e; pl_w += fi->plastic_w; fr_e += fi->fracture_e;
        float m_i = 1.0f / fmaxf(ni->inv_mass, 1.0e-8f);
        ke += 0.5 * m_i * v3_dot(ni->vel, ni->vel);
        b_dmg_s += fi->damage;
        fab_w += fi->fabric_w_sum;
        act_cnt++;
        if (fi->pressure_pa > 5.0e5f) chains++;

        uint32_t base_b = i * RVE_MAX_BINDER_NBRS;
        for (uint32_t k = 0u; k < ni->bond_count; ++k) {
            if (m->bonds[base_b + k].damage >= 0.96f) brk_b++;
            tot_b++;
        }
    }
    double inv_nb_d = 1.0 / (double)nb;
    for (uint32_t bi_loc = 0u; bi_loc < nb; ++bi_loc) {
        double inv_n  = (box_nact[bi_loc] > 0u) ? (1.0 / (double)box_nact[bi_loc]) : 0.0;
        double inv_vx = 1.0 / fmax(box_sdx2[bi_loc][0] - (box_sdx[bi_loc][0]*box_sdx[bi_loc][0])*inv_n, 1.0e-18);
        double inv_vy = 1.0 / fmax(box_sdx2[bi_loc][1] - (box_sdx[bi_loc][1]*box_sdx[bi_loc][1])*inv_n, 1.0e-18);
        double inv_vz = 1.0 / fmax(box_sdx2[bi_loc][2] - (box_sdx[bi_loc][2]*box_sdx[bi_loc][2])*inv_n, 1.0e-18);
        eps[0] += ((box_cov[bi_loc][0] - box_su[bi_loc][0]*box_sdx[bi_loc][0]*inv_n) * inv_vx) * inv_nb_d;
        eps[1] += ((box_cov[bi_loc][1] - box_su[bi_loc][1]*box_sdx[bi_loc][1]*inv_n) * inv_vy) * inv_nb_d;
        eps[2] += ((box_cov[bi_loc][2] - box_su[bi_loc][2]*box_sdx[bi_loc][2]*inv_n) * inv_vz) * inv_nb_d;
        eps[3] += ((box_cov[bi_loc][3] - box_su[bi_loc][0]*box_sdx[bi_loc][1]*inv_n) * inv_vy +
                   (box_cov[bi_loc][4] - box_su[bi_loc][1]*box_sdx[bi_loc][0]*inv_n) * inv_vx) * inv_nb_d;
        eps[4] += ((box_cov[bi_loc][5] - box_su[bi_loc][1]*box_sdx[bi_loc][2]*inv_n) * inv_vz +
                   (box_cov[bi_loc][6] - box_su[bi_loc][2]*box_sdx[bi_loc][1]*inv_n) * inv_vy) * inv_nb_d;
        eps[5] += ((box_cov[bi_loc][7] - box_su[bi_loc][2]*box_sdx[bi_loc][0]*inv_n) * inv_vx +
                   (box_cov[bi_loc][8] - box_su[bi_loc][0]*box_sdx[bi_loc][2]*inv_n) * inv_vz) * inv_nb_d;
    }
    free(box_cov); free(box_su); free(box_sdx); free(box_sdx2); free(box_nact);

    for (uint32_t g = 0u; g < m->grain_count; ++g) {
        const RveGrainGpu *gr = &m->grains[g];
        if (gr->box_id < b_lo || gr->box_id >= b_hi) continue;
        for (int k = 0; k < 3; ++k) {
            vir_d[k] += gr->virial_diag[k];
            vir_s[k] += gr->virial_shr[k];
        }
        float mg = 1.0f / fmaxf(gr->inv_mass, 1.0e-8f);
        ke += 0.5 * mg * v3_dot(gr->vel, gr->vel);
        gcnt++;
        chains += gr->contact_cnt;
    }

    for (uint32_t b = 0u; b < m->itz_count; ++b) {
        const RveItzBondGpu *ib = &m->itz_bonds[b];
        uint32_t bid = m->nodes[ib->node_idx].box_id;
        if (bid < b_lo || bid >= b_hi) continue;
        if (m->grains[ib->grain_id].is_sand != 0u) { itz_sa_d += ib->damage; itz_sa_n++; }
        else                                       { itz_st_d += ib->damage; itz_st_n++; }
    }

    double bvol = (double)m->box_size_m * m->box_size_m * m->box_size_m * (double)(b_hi - b_lo);
    double inv_v = 1.0 / fmax(bvol, 1.0e-12);

    out_frame->step_index = sim->state.step_counter;
    out_frame->sim_time_s = (double)sim->state.sim_time_s;
    out_frame->box_index  = all_boxes ? UINT32_MAX : box_index;
    out_frame->grain_count = gcnt;
    out_frame->active_force_chains = chains;
    for (int k = 0; k < 3; ++k) {
        out_frame->stress_voigt[k]     = (float)(vir_d[k] * inv_v);
        out_frame->stress_voigt[3 + k] = (float)(vir_s[k] * inv_v);
    }
    for (int k = 0; k < 6; ++k) out_frame->strain_voigt[k] = (float)eps[k];

    out_frame->volumetric_theta = (act_cnt > 0u) ? (float)(theta_s / act_cnt) : 0.0f;
    float p_h = -(out_frame->stress_voigt[0] + out_frame->stress_voigt[1] + out_frame->stress_voigt[2]) / 3.0f;
    out_frame->hydrostatic_p_pa = p_h;
    float s0 = out_frame->stress_voigt[0]+p_h, s1 = out_frame->stress_voigt[1]+p_h, s2 = out_frame->stress_voigt[2]+p_h;
    float t0 = out_frame->stress_voigt[3], t1 = out_frame->stress_voigt[4], t2 = out_frame->stress_voigt[5];
    out_frame->von_mises_pa = sqrtf(fmaxf(0.5f*((s0-s1)*(s0-s1)+(s1-s2)*(s1-s2)+(s2-s0)*(s2-s0)) + 3.0f*(t0*t0+t1*t1+t2*t2), 0.0f));

    double fw = fmax(fab_w, 1.0e-9);
    for (int k = 0; k < 3; ++k) {
        out_frame->fabric_voigt[k]     = (float)(fab_d[k] / fw);
        out_frame->fabric_voigt[3 + k] = (float)(fab_s[k] / fw);
    }
    float ftr = (out_frame->fabric_voigt[0] + out_frame->fabric_voigt[1] + out_frame->fabric_voigt[2]) / 3.0f;
    float fd0 = out_frame->fabric_voigt[0]-ftr, fd1 = out_frame->fabric_voigt[1]-ftr, fd2 = out_frame->fabric_voigt[2]-ftr;
    out_frame->fabric_anisotropy = sqrtf(fmaxf(1.5f*(fd0*fd0+fd1*fd1+fd2*fd2 + 2.0f*(out_frame->fabric_voigt[3]*out_frame->fabric_voigt[3] + out_frame->fabric_voigt[4]*out_frame->fabric_voigt[4] + out_frame->fabric_voigt[5]*out_frame->fabric_voigt[5])), 0.0f));

    out_frame->binder_crack_frac    = (tot_b > 0u) ? ((float)brk_b / (float)tot_b) : 0.0f;
    out_frame->binder_mean_dmg      = (act_cnt > 0u) ? (float)(b_dmg_s / act_cnt) : 0.0f;
    out_frame->itz_sand_crack_frac  = (itz_sa_n > 0u) ? (float)(itz_sa_d / itz_sa_n) : 0.0f;
    out_frame->itz_stone_crack_frac = (itz_st_n > 0u) ? (float)(itz_st_d / itz_st_n) : 0.0f;

    double c11_acc = 0.0, c12_acc = 0.0, geff_acc = 0.0;
    for (uint32_t b = b_lo; b < b_hi; ++b) {
        float c11_b = 0.0f, c12_b = 0.0f, geff_b = 0.0f, pl_b = 0.0f;
        compute_box_ceff(m, b, &c11_b, &c12_b, &geff_b, &pl_b);
        c11_acc += c11_b; c12_acc += c12_b; geff_acc += geff_b;
    }
    float inv_nb_c = 1.0f / (float)(b_hi - b_lo);
    float c11 = (float)c11_acc * inv_nb_c;
    float c12 = (float)c12_acc * inv_nb_c;
    float G_eff = (float)geff_acc * inv_nb_c;
    out_frame->c_eff_voigt21[0]  = c11; out_frame->c_eff_voigt21[1]  = c12; out_frame->c_eff_voigt21[2]  = c12;
    out_frame->c_eff_voigt21[6]  = c11; out_frame->c_eff_voigt21[7]  = c12;
    out_frame->c_eff_voigt21[11] = c11;
    out_frame->c_eff_voigt21[15] = G_eff;
    out_frame->c_eff_voigt21[18] = G_eff;
    out_frame->c_eff_voigt21[20] = G_eff;

    out_frame->kinetic_energy_j     = (float)ke;
    out_frame->elastic_energy_j     = (float)el_e;
    out_frame->plastic_work_j       = (float)pl_w;
    out_frame->fracture_energy_j    = (float)fr_e;
    float area_face = (float)(m->nx * m->nz) * m->box_size_m * m->box_size_m;
    out_frame->top_platen_stress_pa = ((float)sim->state.top_force_n_i * 0.01f) / fmaxf(area_face, 1.0e-8f);
    out_frame->bot_anvil_stress_pa  = ((float)sim->state.bot_force_n_i * 0.01f) / fmaxf(area_face, 1.0e-8f);
}

void rve_exact_extract_engram(const RveExactSolver *sim, uint32_t box_index, RveEngramSample *out_engram) {
    if (sim == nullptr || out_engram == nullptr || box_index >= sim->meso.box_count) return;
    RveGroundTruthFrame fr;
    rve_exact_extract_frame(sim, box_index, &fr);
    const RveBoxMetaGpu *meta = &sim->meso.box_meta[box_index];
    const RveBoxMatGpu  *mat  = &sim->meso.box_mats[box_index];

    float c11 = 0.0f, c12 = 0.0f, G_eff = 0.0f, pl_eq = 0.0f;
    compute_box_ceff(&sim->meso, box_index, &c11, &c12, &G_eff, &pl_eq);

    memset(out_engram, 0, sizeof(*out_engram));
    out_engram->stone_arch_id      = meta->stone_arch_id;
    out_engram->dominant_sand_arch = meta->dominant_sand_arch;
    out_engram->binder_class       = meta->binder_class;
    out_engram->load_mode          = (uint32_t)sim->meso.cfg.base_spec.load_mode;
    float E_c = (9.0f * mat->bulk_K * mat->shear_G) / fmaxf(3.0f * mat->bulk_K + mat->shear_G, 1.0f);
    out_engram->binder_E_gpa       = E_c * 1.0e-9f;
    out_engram->binder_Gf          = mat->fracture_Gf;
    out_engram->adhesion_sand      = mat->adhesion_sand;
    out_engram->adhesion_stone     = mat->adhesion_stone;
    out_engram->mean_sphericity    = meta->mean_sphericity;
    out_engram->stone_vol_frac     = meta->stone_vol_frac;
    out_engram->sand_vol_frac      = meta->sand_vol_frac;
    out_engram->confining_p_mpa    = sim->state.current_confining_pa * 1.0e-6f;
    for (int k = 0; k < 6; ++k) {
        out_engram->strain_voigt[k] = fr.strain_voigt[k];
        out_engram->stress_voigt[k] = fr.stress_voigt[k];
    }
    float e_norm = sqrtf(out_engram->strain_voigt[0]*out_engram->strain_voigt[0] +
                         out_engram->strain_voigt[1]*out_engram->strain_voigt[1] +
                         out_engram->strain_voigt[2]*out_engram->strain_voigt[2] +
                         0.5f * (out_engram->strain_voigt[3]*out_engram->strain_voigt[3] +
                                 out_engram->strain_voigt[4]*out_engram->strain_voigt[4] +
                                 out_engram->strain_voigt[5]*out_engram->strain_voigt[5]));
    out_engram->strain_rate_norm   = e_norm / fmaxf(sim->state.sim_time_s, 1.0e-9f);
    out_engram->c_eff_diag[0]      = c11;   out_engram->c_eff_diag[1] = c11;   out_engram->c_eff_diag[2] = c11;
    out_engram->c_eff_diag[3]      = G_eff; out_engram->c_eff_diag[4] = G_eff; out_engram->c_eff_diag[5] = G_eff;
    out_engram->c_eff_off[0]       = c12;   out_engram->c_eff_off[1]  = c12;   out_engram->c_eff_off[2]  = c12;
    out_engram->d_binder           = fr.binder_mean_dmg;
    out_engram->d_itz_sand         = fr.itz_sand_crack_frac;
    out_engram->d_itz_stone        = fr.itz_stone_crack_frac;
    out_engram->plastic_eq         = pl_eq;
    out_engram->fabric_anisotropy  = fr.fabric_anisotropy;
    out_engram->softening_slope    = (e_norm > 1.0e-5f)
                                   ? ((fr.stress_voigt[1] - (-c11 * fabsf(out_engram->strain_voigt[1]))) / e_norm)
                                   : 0.0f;
    out_engram->debond_onset_strain = meta->debond_onset_strain;
}

void rve_exact_extract_kinematics(const RveExactSolver *sim, RveGrainKinematics *out_kin) {
    if (sim == nullptr || out_kin == nullptr) return;
    for (uint32_t g = 0u; g < sim->meso.grain_count; ++g) {
        const RveGrainGpu *gr = &sim->meso.grains[g];
        out_kin[g] = (RveGrainKinematics){
            .grain_id        = g,
            .arch_id         = gr->arch_id,
            .is_sand         = gr->is_sand,
            .box_index       = gr->box_id,
            .pos             = { gr->pos[0], gr->pos[1], gr->pos[2] },
            .radius          = gr->radius,
            .quat            = { gr->quat[0], gr->quat[1], gr->quat[2], gr->quat[3] },
            .vel             = { gr->vel[0], gr->vel[1], gr->vel[2] },
            .contact_load    = gr->contact_load,
            .omega           = { gr->omega[0], gr->omega[1], gr->omega[2] },
            .itz_intact_frac = gr->itz_intact_frac,
        };
    }
}

void rve_exact_measure_internal_balance(const RveExactSolver *sim,
                                        float out_net_force[3], float out_net_torque[3]) {
    if (sim == nullptr) {
        out_net_force[0] = out_net_force[1] = out_net_force[2] = 0.0f;
        out_net_torque[0] = out_net_torque[1] = out_net_torque[2] = 0.0f;
        return;
    }
    out_net_force[0]  = sim->last_net_force[0];
    out_net_force[1]  = sim->last_net_force[1];
    out_net_force[2]  = sim->last_net_force[2];
    out_net_torque[0] = sim->last_net_torque[0];
    out_net_torque[1] = sim->last_net_torque[1];
    out_net_torque[2] = sim->last_net_torque[2];
}
