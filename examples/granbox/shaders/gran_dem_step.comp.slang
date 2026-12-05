#include "gran_common.slang"

[[vk::push_constant]] GranDemPush pc;

groupshared float4 sh_sph[16];
groupshared float4 sh_f_sum[16];

// ============================================================================
// BASELINE EXACT TILED POLYHEDRAL 6-DOF DEM
//   - 26 Zingg-aligned real feature points vs exact covariant cleavage SDF
//   - Preserves zero-g flag (pc.pad0 >> 16) and optional wg_reduce (pc.grid_cnt_bda)
// ============================================================================
[shader("compute")]
[numthreads(16, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID, uint3 ltid : SV_GroupThreadID, uint3 wgid : SV_GroupID) {
    uint i      = gid.x;
    uint lane   = ltid.x;
    bool active = (i < pc.body_count);
    bool zero_g = ((pc.pad0 >> 16u) & 1u) != 0u;

    GranBodyGpu      *b_in    = (GranBodyGpu      *)pc.bodies_in_bda;
    GranBodyGpu      *b_out   = (GranBodyGpu      *)pc.bodies_out_bda;
    GranShapeSpecGpu *specs   = (GranShapeSpecGpu *)pc.specs_bda;
    GranRecipeGpu    *recipes = (GranRecipeGpu    *)pc.recipes_bda;
    GranHullGpu      *hulls   = (GranHullGpu      *)pc.hulls_bda;

    GranBodyGpu bi = (GranBodyGpu)0;
    uint sp_idx_i  = 0u;
    if (active) {
        bi       = b_in[i];
        sp_idx_i = bi.shape_id;
    }
    GranShapeSpecGpu *sp_i = &specs[sp_idx_i];
    GranRecipeGpu    *rc_i = &recipes[sp_idx_i];
    GranHullGpu      *hl_i = &hulls[sp_idx_i];

    float vol_i      = rc_i->norm_info.y * (bi.radius * bi.radius * bi.radius);
    float mass_i     = max(sp_i->density * vol_i, 1.0e-8);
    float inv_mass_i = 1.0 / mass_i;
    float dt         = pc.dt_s;
    float r_est      = (pc.body_count > GRAN_BODY_COUNT) ? (0.026 * max(pow(float(GRAN_BODY_COUNT) / float(pc.body_count), 1.0 / 3.0), 0.12)) : 0.026;
    float r_max_c    = (pc.grid_ids_bda != 0u) ? asfloat(uint(pc.grid_ids_bda & 0xFFFFFFFFu)) : r_est;
    float r_max_s    = (pc.grid_ids_bda != 0u) ? asfloat(uint(pc.grid_ids_bda >> 32u))        : (r_est * 0.3);
    float kn_c       = gran_kn_coeff(r_max_c, r_max_s);
    float zeta_p     = (kn_c > 0.10) ? 0.72 : 0.62;
    float zeta_w     = (kn_c > 0.10) ? 0.74 : 0.64;

    float3 f_total    = zero_g ? float3(0.0) : float3(0.0, -9.81 * mass_i, 0.0);
    float3 f_internal = float3(0.0);
    float3 tau_total  = float3(0.0);
    float  load_sum   = 0.0;

    uint c_wall = 0u;
    uint c_gg   = 0u;
    uint c_gs   = 0u;
    uint c_ss   = 0u;
    uint c_nbrs = 0u;

    float  y_floor = pc.vibe_amp * sin(pc.vibe_phase);
    float3 v_floor = float3(pc.vibe_amp * 210.0 * cos(pc.vibe_phase),
                            pc.vibe_amp * 251.3 * cos(pc.vibe_phase),
                            pc.vibe_amp * 155.0 * sin(pc.vibe_phase * 0.73));

    float x_lim = GRAN_BOX_HALF;
    float z_lim = GRAN_BOX_HALF;

    if (active && !zero_g) {
        bool near_wall = (bi.pos.y - bi.radius < y_floor + 0.002) ||
                         (abs(bi.pos.x) + bi.radius > x_lim - 0.002) ||
                         (abs(bi.pos.z) + bi.radius > z_lim - 0.002);
        if (near_wall) {
            float kn_wall = mass_i * (kn_c / (dt * dt));
            float cn_wall = 2.0 * zeta_w * sqrt(kn_wall * mass_i);
            float mu_wall = sp_i->friction_mu * 0.92;

            float3 fw_acc = float3(0.0);
            float3 tw_acc = float3(0.0);
            uint   w_hits = 0u;
            float  w_load = 0.0;

            [loop]
            for (uint k = 0u; k < GRAN_HULL_PTS; ++k) {
                float3 rw = quat_rot(bi.quat, hl_i->pts[k].xyz * bi.radius);
                float3 pw = bi.pos + rw;
                if (pw.y >= y_floor && abs(pw.x) <= x_lim && abs(pw.z) <= z_lim) {
                    continue;
                }
                float3 vp = bi.vel + cross(bi.omega, rw);

                if (pw.y < y_floor) {
                    float pen = min(y_floor - pw.y, bi.radius * 0.35);
                    float fn  = 0.0;
                    float3 fc = eval_contact_force(pen, float3(0.0, 1.0, 0.0), vp - v_floor, kn_wall, cn_wall, mu_wall, dt, fn);
                    fw_acc += fc; tw_acc += cross(rw, fc); w_load += fn; w_hits++;
                }
                if (pw.x < -x_lim) {
                    float pen = min(-x_lim - pw.x, bi.radius * 0.35);
                    float fn  = 0.0;
                    float3 fc = eval_contact_force(pen, float3(1.0, 0.0, 0.0), vp - v_floor, kn_wall, cn_wall, mu_wall * 0.75, dt, fn);
                    fw_acc += fc; tw_acc += cross(rw, fc); w_load += fn; w_hits++;
                } else if (pw.x > x_lim) {
                    float pen = min(pw.x - x_lim, bi.radius * 0.35);
                    float fn  = 0.0;
                    float3 fc = eval_contact_force(pen, float3(-1.0, 0.0, 0.0), vp - v_floor, kn_wall, cn_wall, mu_wall * 0.75, dt, fn);
                    fw_acc += fc; tw_acc += cross(rw, fc); w_load += fn; w_hits++;
                }
                if (pw.z < -z_lim) {
                    float pen = min(-z_lim - pw.z, bi.radius * 0.35);
                    float fn  = 0.0;
                    float3 fc = eval_contact_force(pen, float3(0.0, 0.0, 1.0), vp - v_floor, kn_wall, cn_wall, mu_wall * 0.75, dt, fn);
                    fw_acc += fc; tw_acc += cross(rw, fc); w_load += fn; w_hits++;
                } else if (pw.z > z_lim) {
                    float pen = min(pw.z - z_lim, bi.radius * 0.35);
                    float fn  = 0.0;
                    float3 fc = eval_contact_force(pen, float3(0.0, 0.0, -1.0), vp - v_floor, kn_wall, cn_wall, mu_wall * 0.75, dt, fn);
                    fw_acc += fc; tw_acc += cross(rw, fc); w_load += fn; w_hits++;
                }
            }
            if (w_hits > 0u) {
                float w_norm = 1.0 / (1.0 + 0.55 * float(w_hits - 1u));
                f_total   += fw_acc * w_norm;
                tau_total += tw_acc * w_norm;
                load_sum  += w_load * w_norm;
                c_wall     = 1u;
            }
        }
    }

    float inv_ri    = 1.0 / max(bi.radius, 1.0e-4);
    float ri2       = bi.radius * bi.radius * 1.02;
    uint  num_tiles = (pc.body_count + 15u) / 16u;

    [loop]
    for (uint tile = 0u; tile < num_tiles; ++tile) {
        uint j_load = tile * 16u + lane;
        if (j_load < pc.body_count) {
            GranBodyGpu tmp = b_in[j_load];
            sh_sph[lane] = float4(tmp.pos, tmp.radius);
        } else {
            sh_sph[lane] = float4(1.0e5, 1.0e5, 1.0e5, 0.0);
        }
        GroupMemoryBarrierWithGroupSync();

        if (active) {
            uint tile_base = tile * 16u;
            uint tile_end  = min(16u, pc.body_count - tile_base);
            [loop]
            for (uint t = 0u; t < tile_end; ++t) {
                uint j = tile_base + t;
                if (j == i) {
                    continue;
                }
                float4 sph_j = sh_sph[t];
                float3 d_ji  = sph_j.xyz - bi.pos;
                float  r_sum = bi.radius + sph_j.w;
                if (dot(d_ji, d_ji) >= r_sum * r_sum * 1.02) {
                    continue;
                }

                GranBodyGpu       bj   = b_in[j];
                GranShapeSpecGpu *sp_j = &specs[bj.shape_id];
                GranRecipeGpu    *rc_j = &recipes[bj.shape_id];
                GranHullGpu      *hl_j = &hulls[bj.shape_id];

                float vol_j      = rc_j->norm_info.y * (bj.radius * bj.radius * bj.radius);
                float inv_mass_j = 1.0 / max(sp_j->density * vol_j, 1.0e-8);
                float m_eff      = 1.0 / max(inv_mass_i + inv_mass_j, 1.0e-8);
                float kn_pair    = m_eff * (kn_c / (dt * dt));
                float cn_pair    = 2.0 * zeta_p * sqrt(kn_pair * m_eff);
                float mu_pair    = 0.5 * (sp_i->friction_mu + sp_j->friction_mu);
                float pen_cap    = min(bi.radius, bj.radius) * ((kn_c > 0.10) ? 0.55 : 0.40);

                float3 fp_acc = float3(0.0);
                float3 tp_acc = float3(0.0);
                uint   p_hits = 0u;
                float  p_load = 0.0;

                float  inv_rj  = 1.0 / max(bj.radius, 1.0e-4);
                float  rj2     = bj.radius * bj.radius * 1.02;
                float3 cj_in_i = quat_inv_rot(bi.quat, d_ji);
                [loop]
                for (uint k = 0u; k < GRAN_HULL_PTS; ++k) {
                    float3 p_loc_i = hl_i->pts[k].xyz * bi.radius;
                    float3 d_ij_l  = p_loc_i - cj_in_i;
                    if (dot(d_ij_l, d_ij_l) >= rj2) {
                        continue;
                    }
                    float3 rw       = quat_rot(bi.quat, p_loc_i);
                    float3 pw_rel_j = rw - d_ji;
                    float3 p_in_j   = quat_inv_rot(bj.quat, pw_rel_j) * inv_rj;
                    GranSdfRes sd   = eval_gran_sdf_unit(sp_j, rc_j, p_in_j);
                    if (sd.sd_unit < 0.0) {
                        float  pen = min(-sd.sd_unit * bj.radius, pen_cap);
                        float3 nw  = normalize(quat_rot(bj.quat, sd.n_local));
                        float3 vr  = (bi.vel + cross(bi.omega, rw)) - (bj.vel + cross(bj.omega, pw_rel_j));
                        float  fn  = 0.0;
                        float3 fc  = eval_contact_force(pen, nw, vr, kn_pair, cn_pair, mu_pair, dt, fn);
                        fp_acc += fc;
                        tp_acc += cross(rw, fc);
                        p_load += fn;
                        p_hits++;
                    }
                }

                float3 ci_in_j = quat_inv_rot(bj.quat, -d_ji);
                [loop]
                for (uint k = 0u; k < GRAN_HULL_PTS; ++k) {
                    float3 p_loc_j = hl_j->pts[k].xyz * bj.radius;
                    float3 d_ji_l  = p_loc_j - ci_in_j;
                    if (dot(d_ji_l, d_ji_l) >= ri2) {
                        continue;
                    }
                    float3 rj     = quat_rot(bj.quat, p_loc_j);
                    float3 ri     = rj + d_ji;
                    float3 p_in_i = quat_inv_rot(bi.quat, ri) * inv_ri;
                    GranSdfRes sd = eval_gran_sdf_unit(sp_i, rc_i, p_in_i);
                    if (sd.sd_unit < 0.0) {
                        float  pen     = min(-sd.sd_unit * bi.radius, pen_cap);
                        float3 nw_on_i = -normalize(quat_rot(bi.quat, sd.n_local));
                        float3 vr      = (bi.vel + cross(bi.omega, ri)) - (bj.vel + cross(bj.omega, rj));
                        float  fn      = 0.0;
                        float3 fc      = eval_contact_force(pen, nw_on_i, vr, kn_pair, cn_pair, mu_pair, dt, fn);
                        fp_acc += fc;
                        tp_acc += cross(ri, fc);
                        p_load += fn;
                        p_hits++;
                    }
                }

                if (p_hits > 0u) {
                    float p_norm = 1.0 / (1.0 + 0.55 * float(p_hits - 1u));
                    float3 f_ij  = fp_acc * p_norm;
                    f_internal += f_ij;
                    f_total    += f_ij;
                    tau_total  += tp_acc * p_norm;
                    load_sum   += p_load * p_norm;
                    c_nbrs++;
                    if (bi.is_sand == 0u && bj.is_sand == 0u) c_gg++;
                    else if (bi.is_sand != 0u && bj.is_sand != 0u) c_ss++;
                    else c_gs++;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (pc.final_substep != 0u && pc.grid_cnt_bda != 0u) {
        sh_f_sum[lane] = active ? float4(f_internal, length(f_internal)) : float4(0.0);
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0u) {
            float4 tot = float4(0.0);
            [unroll]
            for (uint t = 0u; t < 16u; ++t) {
                tot += sh_f_sum[t];
            }
            GranWgReduceGpu *wgr = (GranWgReduceGpu *)pc.grid_cnt_bda;
            wgr[wgid.x].f_int         = tot.xyz;
            wgr[wgid.x].f_abs_sum     = tot.w;
            wgr[wgid.x].tau_int       = float3(0.0);
            wgr[wgid.x].contact_pairs = 0u;
        }
    }

    if (!active) {
        return;
    }

    float3 inv_I_loc = rc_i->inv_inertia_unit.xyz * (inv_mass_i / max(bi.radius * bi.radius, 1.0e-6));
    float3 tau_loc   = quat_inv_rot(bi.quat, tau_total);
    float3 alpha_w   = quat_rot(bi.quat, tau_loc * inv_I_loc);

    float3 vel_n   = bi.vel   + (f_total * inv_mass_i) * dt;
    float3 omega_n = bi.omega + alpha_w * dt;

    uint tot_c = c_nbrs + c_wall;
    if (!zero_g) {
        float lin_damp = (tot_c > 0u) ? (1.0 - 5.5 * dt)  : (1.0 - 0.30 * dt);
        float ang_damp = (tot_c > 0u) ? (1.0 - 11.0 * dt) : (1.0 - 0.50 * dt);
        vel_n   *= clamp(lin_damp, 0.88, 1.0);
        omega_n *= clamp(ang_damp, 0.84, 1.0);
    }

    float v_mag = length(vel_n);
    if (v_mag > 3.0) vel_n *= (3.0 / v_mag);
    float w_mag = length(omega_n);
    if (w_mag > 20.0) omega_n *= (20.0 / w_mag);

    if (!zero_g && pc.vibe_amp < 1.0e-6 && tot_c >= 1u && v_mag < 0.015 && w_mag < 0.25) {
        vel_n   *= 0.80;
        omega_n *= 0.72;
    }

    float3 pos_n  = bi.pos + vel_n * dt;
    float4 quat_n = quat_integrate(bi.quat, omega_n, dt);

    if (!zero_g) {
        pos_n.x = clamp(pos_n.x, -GRAN_BOX_HALF + bi.radius * 0.08, GRAN_BOX_HALF - bi.radius * 0.08);
        pos_n.z = clamp(pos_n.z, -GRAN_BOX_HALF + bi.radius * 0.08, GRAN_BOX_HALF - bi.radius * 0.08);
        if (pos_n.y < y_floor + bi.radius * 0.07) {
            pos_n.y = y_floor + bi.radius * 0.07;
            if (vel_n.y < 0.0) vel_n.y = 0.0;
        }
    }

    GranBodyGpu bo  = bi;
    bo.pos          = pos_n;
    bo.quat         = quat_n;
    bo.vel          = vel_n;
    bo.inv_mass     = inv_mass_i;
    bo.omega        = omega_n;
    bo.contact_load = lerp(bi.contact_load, load_sum, 0.35);
    bo.contact_cnt  = tot_c;
    b_out[i]        = bo;

    if (pc.final_substep != 0u) {
        GranTelemGpu *tm = (GranTelemGpu *)pc.telem_bda;
        emit_body_telemetry(tm, pos_n, bi.radius, vol_i, mass_i, vel_n, omega_n,
                            c_nbrs, c_gg, c_gs, c_ss, c_wall);
    }
}
