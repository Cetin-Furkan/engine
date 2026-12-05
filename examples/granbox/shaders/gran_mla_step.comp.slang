#include "gran_common.slang"

[[vk::push_constant]] GranDeepSeekPush pc;

groupshared float4 sh_wgr[8];

// MLA-DEM Pass 3 (v3 Canonical): Body Integration + Wall Contact + Telemetry
//   - Reads GranMlaAccumGpu FIRST from ds_mla_out_bda(u, pc) before writing GranBodyMlaGpu.
//   - Unconditionally dispatched at wg_64 (only sh_wgr[8] SLM, zero sh_nbrs).
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID, uint3 ltid : SV_GroupThreadID, uint3 wgid : SV_GroupID) {
    GranDeepSeekUniformsGpu *u = (GranDeepSeekUniformsGpu *)pc.uniforms_bda;
    uint i        = gid.x;
    bool active   = (i < u->body_count);
    bool zero_g   = (u->ablation_flags & GRAN_ABLATION_ZERO_G) != 0u;
    bool ab_pose  = (u->ablation_flags & GRAN_ABLATION_COUPLED_POSE) != 0u;
    bool ab_fp16  = (u->ablation_flags & GRAN_ABLATION_FP16_ACCUM) != 0u;
    bool is_final = ds_is_final(pc);
    float vibe_phase = ds_vibe_phase(pc);

    GranBodyMlaGpu  *b_in       = (GranBodyMlaGpu  *)ds_mla_in_bda(u, pc);
    GranBodyMlaGpu  *b_out      = (GranBodyMlaGpu  *)ds_mla_out_bda(u, pc);
    GranMlaShapeGpu *mla_shapes = (GranMlaShapeGpu *)u->mla_shapes_bda;

    // Read accumulated pair forces/torques BEFORE overwriting b_out[i]
    GranMlaAccumGpu acc = active ? ((GranMlaAccumGpu *)b_out)[i] : (GranMlaAccumGpu)0;

    GranBodyMlaGpu mi  = (GranBodyMlaGpu)0;
    uint           sid = 0u;
    if (active) {
        mi  = b_in[i];
        sid = (mi.meta_q >> 24u) & 0x3Fu;
    }
    GranMlaShapeGpu *sh_i = &mla_shapes[sid];
    GranBodyGpu      bi   = active ? unpack_mla_body(mi, sh_i) : (GranBodyGpu)0;

    float  vol_i      = max(sh_i->inv_I_vol.w, 0.10) * (bi.radius * bi.radius * bi.radius);
    float  mass_i     = max(max(sh_i->params_q.x, 100.0) * vol_i, 1.0e-8);
    float  inv_mass_i = 1.0 / mass_i;
    float  mu_i       = sh_i->params_q.y;
    float  dt         = u->dt_s;

    float f_scale = mla_force_scale(u->r_max_coarse, u->r_max_sand);
    float t_scale = mla_torque_scale(f_scale, u->r_max_coarse, u->r_max_sand);

    float3 f_internal = float3(float(acc.fx), float(acc.fy), float(acc.fz)) / f_scale;
    float3 tau_total  = float3(float(acc.tx), float(acc.ty), float(acc.tz)) / t_scale;
    float  load_sum   = float(acc.load_q) / f_scale;

    uint c_gg   =  acc.cnt_pk         & 0x3FFu;
    uint c_gs   = (acc.cnt_pk >> 10u) & 0x3FFu;
    uint c_ss   = (acc.cnt_pk >> 20u) & 0x3FFu;
    uint c_nbrs = c_gg + c_gs + c_ss;
    uint c_wall = 0u;

    float3 f_grav  = zero_g ? float3(0.0) : float3(0.0, -9.81 * mass_i, 0.0);
    float3 f_total = (ab_fp16 ? float3(float16_t3(f_grav)) : f_grav) + f_internal;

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
            float mu_wall = mu_i * 0.92;

            float3 fw_acc = float3(0.0);
            float3 tw_acc = float3(0.0);
            uint   w_hits = 0u;
            float  w_load = 0.0;

            [loop]
            for (uint k = 0u; k < GRAN_HULL_PTS; ++k) {
                float3 rw = quat_rot(bi.quat, eval_mla_hull_pt(sh_i, k) * bi.radius);
                float3 pw = bi.pos + rw;
                if (pw.y >= y_floor && abs(pw.x) <= x_lim && abs(pw.z) <= z_lim) {
                    continue;
                }
                float3 vp = bi.vel + cross(bi.omega, rw);

                if (pw.y < y_floor) {
                    float pen = min(y_floor - pw.y, bi.radius * 0.35);
                    float fn  = 0.0;
                    float3 fc = ab_fp16
                        ? eval_contact_force_fp16(pen, float3(0.0, 1.0, 0.0), vp - v_floor, kn_wall, cn_wall, mu_wall, dt, fn)
                        : eval_contact_force(pen, float3(0.0, 1.0, 0.0), vp - v_floor, kn_wall, cn_wall, mu_wall, dt, fn);
                    if (ab_fp16) { fw_acc = float3(float16_t3(fw_acc) + float16_t3(fc)); tw_acc = float3(float16_t3(tw_acc) + float16_t3(cross(rw, fc))); }
                    else         { fw_acc += fc;                                         tw_acc += cross(rw, fc); }
                    w_load += fn; w_hits++;
                }
                if (pw.x < -x_lim) {
                    float pen = min(-x_lim - pw.x, bi.radius * 0.35);
                    float fn  = 0.0;
                    float3 fc = ab_fp16
                        ? eval_contact_force_fp16(pen, float3(1.0, 0.0, 0.0), vp - v_floor, kn_wall, cn_wall, mu_wall * 0.75, dt, fn)
                        : eval_contact_force(pen, float3(1.0, 0.0, 0.0), vp - v_floor, kn_wall, cn_wall, mu_wall * 0.75, dt, fn);
                    if (ab_fp16) { fw_acc = float3(float16_t3(fw_acc) + float16_t3(fc)); tw_acc = float3(float16_t3(tw_acc) + float16_t3(cross(rw, fc))); }
                    else         { fw_acc += fc;                                         tw_acc += cross(rw, fc); }
                    w_load += fn; w_hits++;
                } else if (pw.x > x_lim) {
                    float pen = min(pw.x - x_lim, bi.radius * 0.35);
                    float fn  = 0.0;
                    float3 fc = ab_fp16
                        ? eval_contact_force_fp16(pen, float3(-1.0, 0.0, 0.0), vp - v_floor, kn_wall, cn_wall, mu_wall * 0.75, dt, fn)
                        : eval_contact_force(pen, float3(-1.0, 0.0, 0.0), vp - v_floor, kn_wall, cn_wall, mu_wall * 0.75, dt, fn);
                    if (ab_fp16) { fw_acc = float3(float16_t3(fw_acc) + float16_t3(fc)); tw_acc = float3(float16_t3(tw_acc) + float16_t3(cross(rw, fc))); }
                    else         { fw_acc += fc;                                         tw_acc += cross(rw, fc); }
                    w_load += fn; w_hits++;
                }
                if (pw.z < -z_lim) {
                    float pen = min(-z_lim - pw.z, bi.radius * 0.35);
                    float fn  = 0.0;
                    float3 fc = ab_fp16
                        ? eval_contact_force_fp16(pen, float3(0.0, 0.0, 1.0), vp - v_floor, kn_wall, cn_wall, mu_wall * 0.75, dt, fn)
                        : eval_contact_force(pen, float3(0.0, 0.0, 1.0), vp - v_floor, kn_wall, cn_wall, mu_wall * 0.75, dt, fn);
                    if (ab_fp16) { fw_acc = float3(float16_t3(fw_acc) + float16_t3(fc)); tw_acc = float3(float16_t3(tw_acc) + float16_t3(cross(rw, fc))); }
                    else         { fw_acc += fc;                                         tw_acc += cross(rw, fc); }
                    w_load += fn; w_hits++;
                } else if (pw.z > z_lim) {
                    float pen = min(pw.z - z_lim, bi.radius * 0.35);
                    float fn  = 0.0;
                    float3 fc = ab_fp16
                        ? eval_contact_force_fp16(pen, float3(0.0, 0.0, -1.0), vp - v_floor, kn_wall, cn_wall, mu_wall * 0.75, dt, fn)
                        : eval_contact_force(pen, float3(0.0, 0.0, -1.0), vp - v_floor, kn_wall, cn_wall, mu_wall * 0.75, dt, fn);
                    if (ab_fp16) { fw_acc = float3(float16_t3(fw_acc) + float16_t3(fc)); tw_acc = float3(float16_t3(tw_acc) + float16_t3(cross(rw, fc))); }
                    else         { fw_acc += fc;                                         tw_acc += cross(rw, fc); }
                    w_load += fn; w_hits++;
                }
            }
            if (w_hits > 0u) {
                float w_norm = 1.0 / (1.0 + 0.55 * float(w_hits - 1u));
                if (ab_fp16) {
                    f_total   = float3(float16_t3(f_total)   + float16_t3(fw_acc * w_norm));
                    tau_total = float3(float16_t3(tau_total) + float16_t3(tw_acc * w_norm));
                } else {
                    f_total   += fw_acc * w_norm;
                    tau_total += tw_acc * w_norm;
                }
                load_sum += w_load * w_norm;
                c_wall    = 1u;
            }
        }
    }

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

    float3 inv_I_loc = sh_i->inv_I_vol.xyz * (inv_mass_i / max(bi.radius * bi.radius, 1.0e-6));
    float3 tau_loc   = quat_inv_rot(bi.quat, tau_total);
    float3 alpha_w   = quat_rot(bi.quat, tau_loc * inv_I_loc);

    float3 vel_n;
    float3 omega_n;
    if (ab_fp16) {
        float16_t3 v0    = float16_t3(bi.vel) + float16_t3((f_grav * inv_mass_i) * dt);
        float16_t3 dv_w  = float16_t3(((f_total - f_internal - f_grav) * inv_mass_i) * dt);
        float16_t3 dv_c  = float16_t3((f_internal * inv_mass_i) * dt);
        vel_n   = float3((v0 + dv_w) + dv_c);
        omega_n = float3(float16_t3(bi.omega) + float16_t3(alpha_w * dt));
    } else {
        vel_n   = bi.vel   + (f_total * inv_mass_i) * dt;
        omega_n = bi.omega + alpha_w * dt;
    }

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

    if (ab_pose) {
        float2 pxy = unpack_f16x2(pack_f16x2(pos_n.x, pos_n.y));
        float  pz  = f16tof32(f32tof16(pos_n.z));
        pos_n = float3(pxy.x, pxy.y, pz);
        float2 qxy = unpack_f16x2(pack_f16x2(quat_n.x, quat_n.y));
        float2 qzw = unpack_f16x2(pack_f16x2(quat_n.z, quat_n.w));
        quat_n = float4(qxy.x, qxy.y, qzw.x, qzw.y);
    }

    if (!zero_g) {
        pos_n.x = clamp(pos_n.x, -GRAN_BOX_HALF + bi.radius * 0.08, GRAN_BOX_HALF - bi.radius * 0.08);
        pos_n.z = clamp(pos_n.z, -GRAN_BOX_HALF + bi.radius * 0.08, GRAN_BOX_HALF - bi.radius * 0.08);
        if (pos_n.y < y_floor + bi.radius * 0.07) {
            pos_n.y = y_floor + bi.radius * 0.07;
            if (vel_n.y < 0.0) vel_n.y = 0.0;
        }
    }

    if (ab_fp16) {
        vel_n   = float3(float16_t3(vel_n));
        omega_n = float3(float16_t3(omega_n));
    }

    float smoothed_load = lerp(bi.contact_load, load_sum, 0.35);

    b_out[i] = pack_mla_body(pos_n, bi.radius, quat_n, vel_n, omega_n, smoothed_load,
                             bi.shape_id, bi.is_sand, tot_c);

    if (is_final && u->telem_bda != 0u) {
        GranTelemGpu *tm = (GranTelemGpu *)u->telem_bda;
        emit_body_telemetry(tm, pos_n, bi.radius, vol_i, mass_i, vel_n, omega_n,
                            c_nbrs, c_gg, c_gs, c_ss, c_wall);
    }

    if (i == 0u && u->counters_bda != 0u) {
        uint *counters = (uint *)u->counters_bda;
        InterlockedMax(counters[12], counters[0]);
        if (is_final && u->telem_bda != 0u) {
            GranTelemGpu *tm = (GranTelemGpu *)u->telem_bda;
            tm->pad1 = counters[11];
            tm->pad2 = counters[13];
        }
    }
}
