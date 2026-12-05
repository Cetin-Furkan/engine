#include "gran_common.slang"

[[vk::push_constant]] GranDeepSeekPush pc;

groupshared float4 sh_wgr[8];

float sigmoid(float x) {
    return 1.0 / (1.0 + exp(-clamp(x, -12.0, 12.0)));
}

// NSA-DEM Pass 5: CSR gather of (slc + win) edges + 2nd-ring cmp cell pressure + SE(3) integration
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID, uint3 ltid : SV_GroupThreadID, uint3 wgid : SV_GroupID) {
    GranDeepSeekUniformsGpu *u = (GranDeepSeekUniformsGpu *)pc.uniforms_bda;
    uint i      = gid.x;
    bool active = (i < u->body_count);
    bool zero_g = (u->ablation_flags & GRAN_ABLATION_ZERO_G) != 0u;

    bool is_final = ds_is_final(pc);
    float vibe_phase = ds_vibe_phase(pc);

    GranBodyGpu       *b_in    = (GranBodyGpu       *)ds_bodies_in_bda(u, pc);
    GranBodyGpu       *b_out   = (GranBodyGpu       *)ds_bodies_out_bda(u, pc);
    GranShapeSpecGpu  *specs   = (GranShapeSpecGpu  *)u->specs_bda;
    GranRecipeGpu     *recipes = (GranRecipeGpu     *)u->recipes_bda;
    GranHullGpu       *hulls   = (GranHullGpu       *)u->hulls_bda;
    GranNsaCellCmpGpu *cells   = (GranNsaCellCmpGpu *)u->nsa_cells_bda;

    GranBodyGpu bi = (GranBodyGpu)0;
    uint sp_idx_i  = 0u;
    if (active) {
        bi       = b_in[i];
        sp_idx_i = bi.shape_id;
    }
    GranShapeSpecGpu *sp_i = &specs[sp_idx_i];
    GranRecipeGpu    *rc_i = &recipes[sp_idx_i];
    GranHullGpu      *hl_i = &hulls[sp_idx_i];

    float dt         = u->dt_s;
    float vol_i      = rc_i->norm_info.y * (bi.radius * bi.radius * bi.radius);
    float mass_i     = max(sp_i->density * vol_i, 1.0e-8);
    float inv_mass_i = 1.0 / mass_i;

    float3 f_win_acc = float3(0.0), t_win_acc = float3(0.0);
    float3 f_slc_acc = float3(0.0), t_slc_acc = float3(0.0);
    float3 f_cmp_acc = float3(0.0);
    float3 f_wall    = float3(0.0), t_wall    = float3(0.0);
    float  load_sum  = 0.0;

    uint c_wall = 0u, c_gg = 0u, c_gs = 0u, c_ss = 0u, c_nbrs = 0u;

    float  y_floor = u->vibe_amp * sin(vibe_phase);
    float3 v_floor = float3(u->vibe_amp * 210.0 * cos(vibe_phase),
                            u->vibe_amp * 251.3 * cos(vibe_phase),
                            u->vibe_amp * 155.0 * sin(vibe_phase * 0.73));
    float x_lim = GRAN_BOX_HALF;
    float z_lim = GRAN_BOX_HALF;

    if (active && !zero_g) {
        bool near_wall = (bi.pos.y - bi.radius < y_floor + 0.002) ||
                         (abs(bi.pos.x) + bi.radius > x_lim - 0.002) ||
                         (abs(bi.pos.z) + bi.radius > z_lim - 0.002);
        if (near_wall) {
            float kn_c    = gran_kn_coeff(u->r_max_coarse, u->r_max_sand);
            float zeta_w  = (kn_c > 0.10) ? 0.74 : 0.64;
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
                f_wall   = fw_acc * w_norm;
                t_wall   = tw_acc * w_norm;
                load_sum += w_load * w_norm;
                c_wall   = 1u;
            }
        }
    }

    float p_cmp_i = 0.0;
    if (active) {
        uint *edge_cnt  = (uint *)u->body_edge_cnt_bda;
        uint *edge_off  = (uint *)u->body_edge_off_bda;
        uint *edge_refs = (uint *)u->body_edge_refs_bda;
        GranPairEdgeGpu *pairs = (GranPairEdgeGpu *)u->pairs_bda;

        uint cnt_e = edge_cnt[i];
        uint off_e = edge_off[i];
        [loop]
        for (uint m = 0u; m < cnt_e; ++m) {
            uint ref = edge_refs[off_e + m];
            GranPairEdgeGpu pe = pairs[ref >> 1u];
            if ((pe.flags & 8u) == 0u) {
                continue;
            }
            bool is_b = (ref & 1u) != 0u;
            float3 f_ij = is_b ? -pe.f_ab : pe.f_ab;
            float3 t_ij = is_b ?  pe.tau_b : pe.tau_a;

            if ((pe.flags & 4u) != 0u) {
                f_slc_acc += f_ij;
                t_slc_acc += t_ij;
            } else {
                f_win_acc += f_ij;
                t_win_acc += t_ij;
            }
            load_sum += pe.fn_load;
            c_nbrs++;
            uint pt = pe.flags & 3u;
            if (pt == 0u)      c_gg++;
            else if (pt == 2u) c_ss++;
            else               c_gs++;
        }

        // Branch 1 (cmp): coarse 2nd-ring cell-averaged bulk pressure for coarse force chains
        if (!zero_g && bi.is_sand == 0u) {
            int3 cc_i = pos_to_cell_coord(bi.pos, u->coarse_origin_x, u->grid_origin_y, u->coarse_origin_z,
                                          u->coarse_cell_m, u->coarse_gx, u->coarse_gy, u->coarse_gz);
            uint cidx_i = brick_z_cell(cc_i, u->coarse_gx, u->coarse_gy, u->coarse_gz);
            GranNsaCellCmpGpu ci_tok = cells[cidx_i];
            p_cmp_i = ci_tok.p_cmp;
            if (ci_tok.count > 0u && ci_tok.stress_pa > 0.0 && ci_tok.p_cmp > 2.0) {
                float g_cmp_i = max((ci_tok.p_cmp - 2.0) / (ci_tok.p_cmp + 0.50), 0.0);
                float w_frac  = mass_i / max(ci_tok.mass_sum, 1.0e-6);
                int3 nmin = max(cc_i - int3(2, 2, 2), int3(0, 0, 0));
                int3 nmax = min(cc_i + int3(2, 2, 2), int3(int(u->coarse_gx) - 1, int(u->coarse_gy) - 1, int(u->coarse_gz) - 1));
                [loop]
                for (int ny = nmin.y; ny <= nmax.y; ++ny) {
                    [loop]
                    for (int nz = nmin.z; nz <= nmax.z; ++nz) {
                        [loop]
                        for (int nx = nmin.x; nx <= nmax.x; ++nx) {
                            int3 d = int3(nx, ny, nz) - cc_i;
                            if (abs(d.x) <= 1 && abs(d.y) <= 1 && abs(d.z) <= 1) continue;
                            uint cidx_j = brick_z_cell(int3(nx, ny, nz), u->coarse_gx, u->coarse_gy, u->coarse_gz);
                            GranNsaCellCmpGpu cj_tok = cells[cidx_j];
                            if (cj_tok.count == 0u || cj_tok.stress_pa <= 0.0 || cj_tok.p_cmp <= 2.0) continue;

                            float3 d_ij = ci_tok.com - cj_tok.com;
                            float  dist = length(d_ij);
                            if (dist > 1.0e-4 && dist < 2.6 * u->coarse_cell_m) {
                                float g_cmp_j = max((cj_tok.p_cmp - 2.0) / (cj_tok.p_cmp + 0.50), 0.0);
                                float p_sym   = 0.5 * (ci_tok.stress_pa + cj_tok.stress_pa);
                                float area_c  = u->coarse_cell_m * u->coarse_cell_m;
                                float f_mag   = 0.0004 * p_sym * area_c * g_cmp_i * g_cmp_j;
                                f_cmp_acc += w_frac * (d_ij / dist) * f_mag;
                            }
                        }
                    }
                }
            }
        }
    }

    float g_slc_blend = (c_nbrs > 0u) ? 1.0 : sigmoid((p_cmp_i - 0.15) * 6.0);
    float g_win_blend = 1.0;
    float3 f_internal = g_win_blend * f_win_acc + g_slc_blend * f_slc_acc + f_cmp_acc;
    float3 tau_total  = t_wall + g_win_blend * t_win_acc + g_slc_blend * t_slc_acc;
    float3 f_grav     = zero_g ? float3(0.0) : float3(0.0, -9.81 * mass_i, 0.0);
    float3 f_total    = f_grav + f_wall + f_internal;

    if (is_final && u->wg_reduce_bda != 0u) {
        float4 my_v  = active ? float4(f_internal, length(f_internal)) : float4(0.0);
        float4 w_sum = WaveActiveSum(my_v);
        uint   w_sz  = WaveGetLaneCount();
        uint   w_id  = ltid.x / w_sz;
        uint   w_cnt = (64u + w_sz - 1u) / w_sz;
        if (WaveIsFirstLane()) {
            sh_wgr[w_id] = w_sum;
        }
        GroupMemoryBarrierWithGroupSync();
        if (ltid.x == 0u) {
            float4 tot = float4(0.0);
            [loop]
            for (uint w = 0u; w < w_cnt; ++w) {
                tot += sh_wgr[w];
            }
            GranWgReduceGpu *wgr = (GranWgReduceGpu *)u->wg_reduce_bda;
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

    float vibe_amp_val = u->vibe_amp;
    if (!zero_g && vibe_amp_val < 1.0e-6 && tot_c >= 1u && v_mag < 0.015 && w_mag < 0.25) {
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

    if (is_final && u->telem_bda != 0u) {
        GranTelemGpu *tm = (GranTelemGpu *)u->telem_bda;
        emit_body_telemetry(tm, pos_n, bi.radius, vol_i, mass_i, vel_n, omega_n,
                            c_nbrs, c_gg, c_gs, c_ss, c_wall);
    }
}
