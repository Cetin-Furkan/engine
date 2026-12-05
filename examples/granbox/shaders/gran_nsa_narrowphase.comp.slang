#include "gran_common.slang"

[[vk::push_constant]] GranDeepSeekPush pc;

// NSA-DEM Pass 4: Indirect Narrowphase over canonical pairs (slc: 26-pt exact SDF, win: 14-pt Zingg hull)
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    GranDeepSeekUniformsGpu *u = (GranDeepSeekUniformsGpu *)pc.uniforms_bda;
    uint *counters = (uint *)u->counters_bda;
    uint  pair_cnt = counters[0];
    uint  e        = gid.x;
    if (e >= pair_cnt) {
        return;
    }

    GranPairEdgeGpu  *pairs   = (GranPairEdgeGpu  *)u->pairs_bda;
    GranBodyGpu      *b_in    = (GranBodyGpu      *)ds_bodies_in_bda(u, pc);
    GranShapeSpecGpu *specs   = (GranShapeSpecGpu *)u->specs_bda;
    GranRecipeGpu    *recipes = (GranRecipeGpu    *)u->recipes_bda;
    GranHullGpu      *hulls   = (GranHullGpu      *)u->hulls_bda;

    GranPairEdgeGpu edge = pairs[e];
    uint a      = edge.a;
    uint b      = edge.b;
    bool is_slc = (edge.flags & 4u) != 0u;
    uint hull_pts = is_slc ? GRAN_HULL_PTS : GRAN_HULL_PTS_14;

    GranBodyGpu ba = b_in[a];
    GranBodyGpu bb = b_in[b];

    GranShapeSpecGpu *sp_a = &specs[ba.shape_id];
    GranRecipeGpu    *rc_a = &recipes[ba.shape_id];
    GranHullGpu      *hl_a = &hulls[ba.shape_id];

    GranShapeSpecGpu *sp_b = &specs[bb.shape_id];
    GranRecipeGpu    *rc_b = &recipes[bb.shape_id];
    GranHullGpu      *hl_b = &hulls[bb.shape_id];

    float dt     = u->dt_s;
    float vol_a  = rc_a->norm_info.y * (ba.radius * ba.radius * ba.radius);
    float inv_ma = 1.0 / max(sp_a->density * vol_a, 1.0e-8);
    float vol_b  = rc_b->norm_info.y * (bb.radius * bb.radius * bb.radius);
    float inv_mb = 1.0 / max(sp_b->density * vol_b, 1.0e-8);

    float m_eff   = 1.0 / max(inv_ma + inv_mb, 1.0e-8);
    float kn_c    = gran_kn_coeff(u->r_max_coarse, u->r_max_sand);
    float zeta_p  = (kn_c > 0.10) ? 0.72 : 0.62;
    float kn_pair = m_eff * (kn_c / (dt * dt));
    float cn_pair = 2.0 * zeta_p * sqrt(kn_pair * m_eff);
    float mu_pair = 0.5 * (sp_a->friction_mu + sp_b->friction_mu);
    float pen_cap = min(ba.radius, bb.radius) * ((kn_c > 0.10) ? 0.55 : 0.40);

    float3 d_ba      = bb.pos - ba.pos;
    float3 f_ab_acc  = float3(0.0);
    float3 tau_a_acc = float3(0.0);
    float3 tau_b_acc = float3(0.0);
    uint   p_hits    = 0u;
    float  p_load    = 0.0;

    float  inv_rb  = 1.0 / max(bb.radius, 1.0e-4);
    float  rb2     = bb.radius * bb.radius * 1.02;
    float3 cb_in_a = quat_inv_rot(ba.quat, d_ba);
    [loop]
    for (uint hk = 0u; hk < hull_pts; ++hk) {
        uint   k       = is_slc ? hk : hull_idx_14(hk);
        float3 p_loc_a = hl_a->pts[k].xyz * ba.radius;
        float3 d_ab_l  = p_loc_a - cb_in_a;
        if (dot(d_ab_l, d_ab_l) >= rb2) continue;
        float3 ra       = quat_rot(ba.quat, p_loc_a);
        float3 pw_rel_b = ra - d_ba;
        float3 p_in_b   = quat_inv_rot(bb.quat, pw_rel_b) * inv_rb;
        GranSdfRes sd   = eval_gran_sdf_unit(sp_b, rc_b, p_in_b);
        if (sd.sd_unit < 0.0) {
            float  pen = min(-sd.sd_unit * bb.radius, pen_cap);
            float3 nw  = normalize(quat_rot(bb.quat, sd.n_local));
            float3 vr  = (ba.vel + cross(ba.omega, ra)) - (bb.vel + cross(bb.omega, pw_rel_b));
            float  fn  = 0.0;
            float3 fc  = eval_contact_force(pen, nw, vr, kn_pair, cn_pair, mu_pair, dt, fn);
            f_ab_acc  += fc;
            tau_a_acc += cross(ra, fc);
            tau_b_acc += cross(pw_rel_b, -fc);
            p_load    += fn;
            p_hits++;
        }
    }

    float  inv_ra  = 1.0 / max(ba.radius, 1.0e-4);
    float  ra2     = ba.radius * ba.radius * 1.02;
    float3 ca_in_b = quat_inv_rot(bb.quat, -d_ba);
    [loop]
    for (uint hk = 0u; hk < hull_pts; ++hk) {
        uint   k       = is_slc ? hk : hull_idx_14(hk);
        float3 p_loc_b = hl_b->pts[k].xyz * bb.radius;
        float3 d_ba_l  = p_loc_b - ca_in_b;
        if (dot(d_ba_l, d_ba_l) >= ra2) continue;
        float3 rb     = quat_rot(bb.quat, p_loc_b);
        float3 ra     = rb + d_ba;
        float3 p_in_a = quat_inv_rot(ba.quat, ra) * inv_ra;
        GranSdfRes sd = eval_gran_sdf_unit(sp_a, rc_a, p_in_a);
        if (sd.sd_unit < 0.0) {
            float  pen     = min(-sd.sd_unit * ba.radius, pen_cap);
            float3 nw_on_a = -normalize(quat_rot(ba.quat, sd.n_local));
            float3 vr      = (ba.vel + cross(ba.omega, ra)) - (bb.vel + cross(bb.omega, rb));
            float  fn      = 0.0;
            float3 fc      = eval_contact_force(pen, nw_on_a, vr, kn_pair, cn_pair, mu_pair, dt, fn);
            f_ab_acc  += fc;
            tau_a_acc += cross(ra, fc);
            tau_b_acc += cross(rb, -fc);
            p_load    += fn;
            p_hits++;
        }
    }

    if (p_hits > 0u) {
        float p_norm = 1.0 / (1.0 + 0.55 * float(p_hits - 1u));
        edge.f_ab    = f_ab_acc  * p_norm;
        edge.tau_a   = tau_a_acc * p_norm;
        edge.tau_b   = tau_b_acc * p_norm;
        edge.fn_load = p_load    * p_norm;
        edge.flags  |= 8u;
    } else {
        edge.f_ab    = float3(0.0);
        edge.tau_a   = float3(0.0);
        edge.tau_b   = float3(0.0);
        edge.fn_load = 0.0;
    }
    pairs[e] = edge;

    uint *edge_cnt  = (uint *)u->body_edge_cnt_bda;
    uint *edge_off  = (uint *)u->body_edge_off_bda;
    uint *edge_refs = (uint *)u->body_edge_refs_bda;

    uint sa = 0u;
    InterlockedAdd(edge_cnt[a], 1u, sa);
    edge_refs[edge_off[a] + sa] = (e << 1u) | 0u;
    uint sb = 0u;
    InterlockedAdd(edge_cnt[b], 1u, sb);
    edge_refs[edge_off[b] + sb] = (e << 1u) | 1u;
}
