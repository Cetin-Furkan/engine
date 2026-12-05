#include "rve_meta_common.slang"

[[vk::push_constant]] RveMetaPush pc;

// Level-2 Macro Continuum + Physics Engram + Sparse Micro-Promotion Solver:
//   pass_arg0 == 0: 26-neighbor continuum/Engram box forces (read-only neighbor mboxes)
//   pass_arg0 == 4: 4-head ENGR0001 constitutive update + promo blend + Lightning Indexer (local mboxes[b] only)
//   pass_arg0 == 1: Integrate macro boxes
//   pass_arg0 == 2: Reduce global RveGroundTruthFrameGpu
//   pass_arg0 == 3: Lightning Indexer slot promotion

// Wave-first SLM reduction (max 8 waves for 64 threads; 4 waves on Intel Iris Xe Wave16, zero bank conflicts!)
groupshared float sh_l2[8][16];

float4 compute_macro_box_strain(RveMetaUniformsGpu *u, RveMacroBoxGpu *mboxes, uint b) {
    RveMacroBoxGpu mb = mboxes[b];
    uint bx = b % u->nx;
    uint bz = (b / u->nx) % u->nz;
    uint by = b / (u->nx * u->nz);
    float3 du_self = mb.pos - mb.rest_pos;

    float exx = 0.0, eyy = 0.0, ezz = 0.0, gxy = 0.0;
    float cx = 0.0, cy = 0.0, cz = 0.0;
    for (int s = -1; s <= 1; s += 2) {
        int nxi = int(bx) + s;
        if (nxi >= 0 && nxi < int(u->nx)) {
            uint nb = uint(nxi) + u->nx * (bz + u->nz * by);
            RveMacroBoxGpu mj = mboxes[nb];
            float dX = mj.rest_pos.x - mb.rest_pos.x;
            if (abs(dX) > 1.0e-6) {
                exx += ((mj.pos.x - mj.rest_pos.x) - du_self.x) / dX;
                cx += 1.0;
            }
        }
        int nyi = int(by) + s;
        if (nyi >= 0 && nyi < int(u->ny)) {
            uint nb = bx + u->nx * (bz + u->nz * uint(nyi));
            RveMacroBoxGpu mj = mboxes[nb];
            float dY = mj.rest_pos.y - mb.rest_pos.y;
            if (abs(dY) > 1.0e-6) {
                float3 ddu = (mj.pos - mj.rest_pos) - du_self;
                eyy += ddu.y / dY;
                gxy += ddu.x / dY;
                cy += 1.0;
            }
        }
        int nzi = int(bz) + s;
        if (nzi >= 0 && nzi < int(u->nz)) {
            uint nb = bx + u->nx * (uint(nzi) + u->nz * by);
            RveMacroBoxGpu mj = mboxes[nb];
            float dZ = mj.rest_pos.z - mb.rest_pos.z;
            if (abs(dZ) > 1.0e-6) {
                ezz += ((mj.pos.z - mj.rest_pos.z) - du_self.z) / dZ;
                cz += 1.0;
            }
        }
    }
    return float4(
        (cx > 0.5) ? (exx / cx) : 0.0,
        (cy > 0.5) ? (eyy / cy) : 0.0,
        (cz > 0.5) ? (ezz / cz) : 0.0,
        (cy > 0.5) ? (gxy / cy) : 0.0
    );
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 ltid : SV_GroupThreadID) {
    RveMetaUniformsGpu *u      = (RveMetaUniformsGpu *)pc.uniforms_bda;
    RveMacroBoxGpu     *mboxes = (RveMacroBoxGpu     *)u->macro_boxes_bda;
    RveBoxMatGpu       *mats   = (RveBoxMatGpu       *)u->box_mats_bda;
    RveEngramEntryGpu  *engram = (RveEngramEntryGpu  *)u->engram_table_bda;
    RveSimStateGpu     *st     = (RveSimStateGpu     *)u->state_bda;

    uint b    = tid.x;
    uint lane = ltid.x;

    if (pc.pass_param == 0u) {
        if (b == 0u) {
            st->top_force_n_i = 0;
            st->bot_force_n_i = 0;
        }
        if (b >= u->box_count) return;

        RveMacroBoxGpu mb  = mboxes[b];
        RveBoxMatGpu   mat = mats[0];
        uint bx = b % u->nx;
        uint bz = (b / u->nx) % u->nz;
        uint by = b / (u->nx * u->nz);

        float K_0 = mat.bulk_K * (1.0 + 0.35 * mat.adhesion_stone);
        float G_0 = mat.shear_G * (1.0 + 0.35 * mat.adhesion_sand);
        float L_b = mb.box_size_m;
        float V_b = L_b * L_b * L_b;

        float3 f_sum   = float3(0.0);
        float  th_num  = 0.0;
        float  w_sum   = 0.0;
        float  sxx     = 0.0, syy = 0.0, szz = 0.0, sxy = 0.0;
        float  max_str = 0.0;
        float3 fab_d   = float3(0.0);
        float  fab_w   = 0.0;

        for (int dy = -1; dy <= 1; ++dy) {
            int ny_i = int(by) + dy;
            if (ny_i < 0 || ny_i >= int(u->ny)) continue;
            for (int dz = -1; dz <= 1; ++dz) {
                int nz_i = int(bz) + dz;
                if (nz_i < 0 || nz_i >= int(u->nz)) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    int nx_i = int(bx) + dx;
                    if (nx_i < 0 || nx_i >= int(u->nx) || (dx == 0 && dy == 0 && dz == 0)) continue;

                    uint nb = uint(nx_i) + u->nx * (uint(nz_i) + u->nz * uint(ny_i));
                    RveMacroBoxGpu mj = mboxes[nb];

                    float3 dX  = mj.rest_pos - mb.rest_pos;
                    float3 dyv = mj.pos - mb.pos;
                    float  xi  = length(dX);
                    float  yl  = length(dyv);
                    if (xi < 1.0e-6 || yl < 1.0e-6) continue;
                    float3 dir = dyv / yl;
                    float  e   = yl - xi;
                    float  s   = e / xi;

                    float w = 1.0 / max(float(dx*dx + dy*dy + dz*dz), 1.0);
                    th_num += w * s;
                    w_sum  += w;

                    float dmg = max(mb.d_binder, mj.d_binder);
                    float k_e = 0.5 * (mb.k_eff + mj.k_eff);
                    float g_e = 0.5 * (mb.g_eff + mj.g_eff);
                    float E_eff = (9.0 * k_e * g_e) / max(3.0 * k_e + g_e, 1.0);
                    float A_eff = (V_b / max(xi, 1.0e-5)) * (w / 3.2);
                    float f_mag = E_eff * A_eff * s * (1.0 - 0.85 * dmg);

                    // Rate damping across macro boxes
                    float v_rel = dot(mj.vel - mb.vel, dir);
                    float c_dmp = mat.damping_beta * mat.density * mat.c_p * A_eff * 2.5;
                    f_mag += c_dmp * v_rel;

                    float3 fv = dir * f_mag;
                    f_sum += fv;

                    sxx += 0.5 * fv.x * dyv.x;
                    syy += 0.5 * fv.y * dyv.y;
                    szz += 0.5 * fv.z * dyv.z;
                    sxy += 0.5 * fv.x * dyv.y;
                    max_str = max(max_str, abs(s) / max(mat.yield_shear, 1.0e-5));
                    if (f_mag < 0.0) {
                        float wc = -0.5 * f_mag;
                        fab_d += wc * (dir * dir);
                        fab_w += wc;
                    }
                }
            }
        }

        float theta = clamp((w_sum > 0.0) ? (3.0 * th_num / w_sum) : 0.0, -0.25, 0.25);

        float f_an_pre = -1.0;
        if (fab_w > 1.0e-9) {
            float3 fn = fab_d / fab_w;
            float  ft = (fn.x + fn.y + fn.z) * (1.0 / 3.0);
            float3 fd = fn - float3(ft);
            f_an_pre = sqrt(max(1.5 * dot(fd, fd), 0.0));
        }

        mboxes[b].force           = f_sum;
        mboxes[b].vol_theta       = theta;
        mboxes[b].stress_voigt[0] = sxx / max(V_b, 1.0e-12);
        mboxes[b].stress_voigt[1] = syy / max(V_b, 1.0e-12);
        mboxes[b].stress_voigt[2] = szz / max(V_b, 1.0e-12);
        mboxes[b].stress_voigt[3] = sxy / max(V_b, 1.0e-12);
        mboxes[b].fabric_aniso    = f_an_pre;
        mboxes[b].lightning_score = max_str;
    } else if (pc.pass_param == 4u) {
        if (b >= u->box_count) return;

        RveMacroBoxGpu mb  = mboxes[b];
        RveBoxMatGpu   mat = mats[0];

        float K_0      = mat.bulk_K * (1.0 + 0.35 * mat.adhesion_stone);
        float G_0      = mat.shear_G * (1.0 + 0.35 * mat.adhesion_sand);
        float theta    = mb.vol_theta;
        float max_str  = mb.lightning_score;
        float f_an_pre = mb.fabric_aniso;

        // Query 4-head ENGR0001 Physics Engram table for Level-0 calibrated constitutive parameters
        bool no_gate = (u->ablation_flags & RVE_ABLATION_NO_ENGRAM_GATE) != 0u;
        float E_pa   = (9.0 * mat.bulk_K * mat.shear_G) / max(3.0 * mat.bulk_K + mat.shear_G, 1.0);
        uint  q0     = (u->binder_class & 3u) | ((u->load_mode & 3u) << 4u);
        uint  q1     = min(uint(abs(theta) / 0.0005), 15u);
        uint  q2     = min(uint(mb.d_binder / 0.12), 7u);
        uint  q3     = uint(round(clamp(E_pa * 1.0e-9, 1.0, 60.0)));
        uint  sig    = rve_engram_tag_sig(q0, q1, q2, q3);

        float ek_sum = 0.0, eg_sum = 0.0, db_sum = 0.0, di_sum = 0.0, fab_e_sum = 0.0, hit_w = 0.0;
        for (uint h = 0u; h < 4u; ++h) {
            uint p_h  = (h == 0u) ? u->engram_primes.x  : ((h == 1u) ? u->engram_primes.y  : ((h == 2u) ? u->engram_primes.z  : u->engram_primes.w));
            uint o_h  = (h == 0u) ? u->engram_offsets.x : ((h == 1u) ? u->engram_offsets.y : ((h == 2u) ? u->engram_offsets.z : u->engram_offsets.w));
            uint base = rve_engram_head_slot(h, u->engram_primes, u->engram_offsets, q0, q1, q2, q3) - o_h;
            for (uint probe = 0u; probe < 4u; ++probe) {
                uint slot = o_h + ((base + probe) % p_h);
                RveEngramEntryGpu en = engram[slot];
                if (en.count_w == 0u) break;
                if (no_gate ? true : (en.tag_sig == sig)) {
                    float2 sk = rve_unpack_f16x2(en.stiff_pk);
                    float2 dk = rve_unpack_f16x2(en.dmg_pk);
                    float2 tk = rve_unpack_f16x2(en.thresh_pk);
                    float  w  = float(min(en.count_w, 16u));
                    ek_sum    += clamp(sk.x, 0.25, 1.65) * w;
                    eg_sum    += clamp(sk.y, 0.20, 1.65) * w;
                    db_sum    += saturate(dk.x) * w;
                    di_sum    += saturate(dk.y) * w;
                    fab_e_sum += clamp(tk.y, 0.0, 1.0) * w;
                    hit_w     += w;
                    break;
                }
            }
        }
        if (hit_w == 0.0 && (u->pad_u0 & 4u) != 0u) {
            uint q3_cal = max(u->bot_count, 1u);
            for (uint pass_q = 0u; pass_q < 2u && hit_w == 0.0; ++pass_q) {
                uint q1_p = (pass_q == 0u) ? q1 : 0u;
                uint q2_p = (pass_q == 0u) ? q2 : 0u;
                for (uint cls = 0u; cls < 4u && hit_w == 0.0; ++cls) {
                    uint q0_p  = (cls & 3u) | ((u->load_mode & 3u) << 4u);
                    uint sig_p = rve_engram_tag_sig(q0_p, q1_p, q2_p, q3_cal);
                    for (uint h = 0u; h < 4u; ++h) {
                        uint p_h  = (h == 0u) ? u->engram_primes.x  : ((h == 1u) ? u->engram_primes.y  : ((h == 2u) ? u->engram_primes.z  : u->engram_primes.w));
                        uint o_h  = (h == 0u) ? u->engram_offsets.x : ((h == 1u) ? u->engram_offsets.y : ((h == 2u) ? u->engram_offsets.z : u->engram_offsets.w));
                        uint base = rve_engram_head_slot(h, u->engram_primes, u->engram_offsets, q0_p, q1_p, q2_p, q3_cal) - o_h;
                        for (uint probe = 0u; probe < 4u; ++probe) {
                            uint slot = o_h + ((base + probe) % p_h);
                            RveEngramEntryGpu en = engram[slot];
                            if (en.count_w == 0u) break;
                            if (en.tag_sig == sig_p) {
                                float2 sk = rve_unpack_f16x2(en.stiff_pk);
                                float2 dk = rve_unpack_f16x2(en.dmg_pk);
                                float2 tk = rve_unpack_f16x2(en.thresh_pk);
                                float  w  = float(min(en.count_w, 16u));
                                ek_sum    += clamp(sk.x, 0.25, 1.65) * w;
                                eg_sum    += clamp(sk.y, 0.20, 1.65) * w;
                                db_sum    += saturate(dk.x) * w;
                                di_sum    += saturate(dk.y) * w;
                                fab_e_sum += clamp(tk.y, 0.0, 1.0) * w;
                                hit_w     += w;
                                break;
                            }
                        }
                    }
                }
            }
        }

        float ek = (hit_w > 0.0) ? (ek_sum / hit_w) : 1.0;
        float eg = (hit_w > 0.0) ? (eg_sum / hit_w) : 1.0;
        float ed = (hit_w > 0.0) ? (db_sum / hit_w) : 0.0;
        float ei = (hit_w > 0.0) ? (di_sum / hit_w) : 0.0;

        float gate  = no_gate ? 1.0 : (1.0 / (1.0 + exp(-clamp(3.0 - 4.0 * max_str, -12.0, 12.0))));
        float e_cal = ((u->pad_u0 & 4u) != 0u) ? clamp(u->seam_scale, 0.5, 2.0) : 1.0;
        float k_base = K_0 * lerp(1.0, e_cal, 0.45);
        float g_base = G_0 * lerp(1.0, e_cal, 0.45);

        mb.k_eff           = k_base * lerp(1.0, ek, 0.30 + 0.25 * gate);
        mb.g_eff           = g_base * lerp(1.0, eg, 0.30 + 0.25 * gate);

        float s_crit_scale = max(60.0 + 1.5 * mat.fracture_Gf, 30.0);
        float d_macro      = saturate(max(max_str - 2.0, 0.0) / s_crit_scale);
        mb.d_binder        = max(mb.d_binder, max(ed * 0.25, d_macro));
        mb.d_itz_sand      = max(mb.d_itz_sand,  saturate(ei * 0.35 * (1.1 - mat.adhesion_sand)));
        mb.d_itz_stone     = max(mb.d_itz_stone, saturate(ei * 0.45 * (1.1 - mat.adhesion_stone)));

        float f_an = (f_an_pre >= 0.0) ? f_an_pre : ((hit_w > 0.0) ? (fab_e_sum / hit_w) : 0.0);
        mb.fabric_aniso = f_an;

        if (mb.promo_slot < 16u) {
            RveGroundTruthFrameGpu *frames = (RveGroundTruthFrameGpu *)u->frames_bda;
            RveGroundTruthFrameGpu pf = frames[1u + mb.promo_slot];
            if (pf.step_index > 0ull) {
                float pk_eff = max(pf.c_eff_voigt21[0] - (4.0 / 3.0) * pf.c_eff_voigt21[15], 1.0e6);
                mb.k_eff           = 0.4 * mb.k_eff + 0.6 * pk_eff;
                mb.g_eff           = 0.4 * mb.g_eff + 0.6 * max(pf.c_eff_voigt21[15], 1.0e6);
                mb.d_binder        = pf.binder_mean_dmg;
                mb.d_itz_sand      = pf.itz_sand_crack_frac;
                mb.d_itz_stone     = pf.itz_stone_crack_frac;
                mb.fabric_aniso    = pf.fabric_anisotropy;
                mb.stress_voigt[0] = 0.5 * mb.stress_voigt[0] + 0.5 * pf.stress_voigt[0];
                mb.stress_voigt[1] = 0.5 * mb.stress_voigt[1] + 0.5 * pf.stress_voigt[1];
                mb.stress_voigt[2] = 0.5 * mb.stress_voigt[2] + 0.5 * pf.stress_voigt[2];
                mb.stress_voigt[3] = 0.5 * mb.stress_voigt[3] + 0.5 * pf.stress_voigt[3];
            }
        }

        float score = 1.2 * max(max_str - 0.20, 0.0) +
                      4.0 * mb.d_binder +
                      2.0 * max(mb.d_itz_sand, mb.d_itz_stone);
        mb.engram_alpha    = gate;
        mb.lightning_score = score;
        mboxes[b] = mb;
    } else if (pc.pass_param == 1u) {
        // pass_param == 1: integrate macro boxes
        float dt  = u->dt_s;
        float Ly  = float(u->ny) * u->box_size_m;
        float ramp_main  = eval_smooth_ramp(pc.step_idx, pc.total_steps);
        float ramp_shear = eval_shear_ramp(pc.step_idx, pc.total_steps);
        float disp_y_top = u->target_strain * Ly * ramp_main;
        float disp_x_top = u->target_strain * Ly * 1.5 * ramp_shear;
        float A_b        = u->box_size_m * u->box_size_m;

        if (b == 0u) {
            st->step_counter   = st->step_counter + 1u;
            st->sim_time_s     = st->sim_time_s + dt;
            st->platen_y       = Ly - disp_y_top;
            st->current_strain = u->target_strain * ((u->load_mode == RVE_LOAD_DIRECT_SHEAR) ? ramp_shear : ramp_main);
        }

        if (b < u->box_count) {
            RveMacroBoxGpu mb = mboxes[b];
            float3 f = mb.force;
            if (u->load_mode == RVE_LOAD_TRIAXIAL || u->load_mode == RVE_LOAD_HYDROSTATIC) {
                float p_c = (u->load_mode == RVE_LOAD_HYDROSTATIC) ? (u->target_axial_pa * ramp_main) : (u->confining_pa * ramp_main);
                if ((mb.bmask & RVE_BMASK_X_NEG) != 0u) f.x += p_c * A_b;
                if ((mb.bmask & RVE_BMASK_X_POS) != 0u) f.x -= p_c * A_b;
                if ((mb.bmask & RVE_BMASK_Z_NEG) != 0u) f.z += p_c * A_b;
                if ((mb.bmask & RVE_BMASK_Z_POS) != 0u) f.z -= p_c * A_b;
                if (u->load_mode == RVE_LOAD_HYDROSTATIC) {
                    if ((mb.bmask & RVE_BMASK_Y_NEG) != 0u) f.y += p_c * A_b;
                    if ((mb.bmask & RVE_BMASK_Y_POS) != 0u) {
                        f.y -= p_c * A_b;
                        InterlockedAdd(st->top_force_n_i, int(round(p_c * A_b * 100.0)));
                    }
                }
            }

            if (u->load_mode != RVE_LOAD_HYDROSTATIC && (mb.bmask & RVE_BMASK_Y_POS) != 0u) {
                if (u->load_mode == RVE_LOAD_DIRECT_SHEAR) {
                    float xt = mb.rest_pos.x + disp_x_top;
                    float fs = max(-f.x, 0.0);
                    mb.vel.x = (xt - mb.pos.x) / max(dt, 1.0e-12);
                    mb.pos.x = xt;
                    f.x = 0.0;
                    InterlockedAdd(st->top_force_n_i, int(round(fs * 100.0)));
                } else {
                    float yt = mb.rest_pos.y - disp_y_top;
                    float fu = max(f.y, 0.0);
                    mb.vel.y = (yt - mb.pos.y) / max(dt, 1.0e-12);
                    mb.pos.y = yt;
                    f.y = 0.0;
                    InterlockedAdd(st->top_force_n_i, int(round(fu * 100.0)));
                }
            }

            mb.vel += (f * mb.inv_mass) * dt;
            mb.vel *= (1.0 - 0.005);
            if (!(u->load_mode != RVE_LOAD_HYDROSTATIC && (mb.bmask & RVE_BMASK_Y_POS) != 0u)) {
                mb.pos += mb.vel * dt;
            } else if (u->load_mode == RVE_LOAD_DIRECT_SHEAR) {
                mb.pos.y += mb.vel.y * dt;
            } else {
                mb.pos.x += mb.vel.x * dt;
                mb.pos.z += mb.vel.z * dt;
            }

            if (u->load_mode != RVE_LOAD_HYDROSTATIC && (mb.bmask & RVE_BMASK_Y_NEG) != 0u) {
                float fr_b = (u->load_mode == RVE_LOAD_DIRECT_SHEAR) ? max(f.x, 0.0) : max(-f.y, 0.0);
                mb.pos.y = mb.rest_pos.y;
                if (mb.vel.y < 0.0) mb.vel.y = 0.0;
                if (u->load_mode == RVE_LOAD_DIRECT_SHEAR) {
                    mb.pos = mb.rest_pos;
                    mb.vel = float3(0.0);
                }
                InterlockedAdd(st->bot_force_n_i, int(round(fr_b * 100.0)));
            }
            mboxes[b] = mb;
        }
    } else if (pc.pass_param == 2u) {
        if (pc.record_flag != 0u) {
            float loc[16];
            for (uint k = 0u; k < 16u; ++k) loc[k] = 0.0;
            [loop]
            for (uint idx = lane; idx < u->box_count; idx += 64u) {
                RveMacroBoxGpu mb = mboxes[idx];
                // Pass 4 already blended promoted micro-box stress/damage once into mboxes[idx] (no double-blend!)
                float4 eps_b = compute_macro_box_strain(u, mboxes, idx);
                loc[0]  += mb.stress_voigt[0];
                loc[1]  += mb.stress_voigt[1];
                loc[2]  += mb.stress_voigt[2];
                loc[3]  += mb.stress_voigt[3];
                loc[4]  += mb.vol_theta;
                loc[5]  += mb.d_binder;
                loc[6]  += mb.d_itz_sand;
                loc[7]  += mb.d_itz_stone;
                loc[8]  += mb.fabric_aniso;
                loc[9]  += mb.k_eff + (4.0 / 3.0) * mb.g_eff;
                loc[10] += mb.g_eff;
                loc[11] += eps_b.x;
                loc[12] += eps_b.y;
                loc[13] += eps_b.z;
                loc[14] += eps_b.w;
            }

            uint w_sz  = WaveGetLaneCount();
            uint w_id  = lane / w_sz;
            uint w_cnt = (64u + w_sz - 1u) / w_sz;
            for (uint k = 0u; k < 15u; ++k) {
                float ws = WaveActiveSum(loc[k]);
                if (WaveIsFirstLane()) {
                    sh_l2[w_id][k] = ws;
                }
            }
            GroupMemoryBarrierWithGroupSync();

            if (tid.x == 0u) {
                float sum[15];
                for (uint k = 0u; k < 15u; ++k) sum[k] = sh_l2[0][k];
                for (uint w = 1u; w < w_cnt; ++w) {
                    for (uint k = 0u; k < 15u; ++k) sum[k] += sh_l2[w][k];
                }
                float inv_nb = 1.0 / max(float(u->box_count), 1.0);
                RveGroundTruthFrameGpu *frames = (RveGroundTruthFrameGpu *)u->frames_bda;
                RveGroundTruthFrameGpu gf = (RveGroundTruthFrameGpu)0;
                gf.step_index = uint64_t(st->step_counter);
                gf.box_index  = 0xFFFFFFFFu;
                gf.stress_voigt[0] = sum[0] * inv_nb;
                gf.stress_voigt[1] = sum[1] * inv_nb;
                gf.stress_voigt[2] = sum[2] * inv_nb;
                gf.stress_voigt[3] = sum[3] * inv_nb;
                gf.volumetric_theta     = sum[4] * inv_nb;
                gf.hydrostatic_p_pa     = -(gf.stress_voigt[0] + gf.stress_voigt[1] + gf.stress_voigt[2]) * (1.0 / 3.0);
                gf.binder_mean_dmg      = sum[5] * inv_nb;
                gf.binder_crack_frac    = gf.binder_mean_dmg;
                gf.itz_sand_crack_frac  = sum[6] * inv_nb;
                gf.itz_stone_crack_frac = sum[7] * inv_nb;
                gf.fabric_anisotropy    = sum[8] * inv_nb;
                gf.c_eff_voigt21[0]     = sum[9] * inv_nb;
                gf.c_eff_voigt21[6]     = sum[9] * inv_nb;
                gf.c_eff_voigt21[11]    = sum[9] * inv_nb;
                gf.c_eff_voigt21[15]    = sum[10] * inv_nb;
                gf.strain_voigt[0]      = sum[11] * inv_nb;
                gf.strain_voigt[1]      = sum[12] * inv_nb;
                gf.strain_voigt[2]      = sum[13] * inv_nb;
                gf.strain_voigt[3]      = sum[14] * inv_nb;

                float area_face = float(u->nx * u->nz) * u->box_size_m * u->box_size_m;
                gf.top_platen_stress_pa = (float(st->top_force_n_i) * 0.01) / max(area_face, 1.0e-8);
                gf.bot_anvil_stress_pa  = (float(st->bot_force_n_i) * 0.01) / max(area_face, 1.0e-8);
                frames[0] = gf;
            }
        }
    } else if (pc.pass_param == 3u) {
        if (tid.x == 0u) {
            RveL2PromoSlotGpu *pslots = (RveL2PromoSlotGpu *)u->local_grain_ids_bda;
            uint promo_cap = min(u->top_count, 16u);
            for (uint s = 0u; s < promo_cap; ++s) {
                if (pslots[s].active != 0u && pslots[s].macro_box_id < u->box_count) {
                    uint mb_id = pslots[s].macro_box_id;
                    pslots[s].eps_macro = compute_macro_box_strain(u, mboxes, mb_id);
                    pslots[s].score     = mboxes[mb_id].lightning_score;
                }
            }
            for (uint s = 0u; s < promo_cap; ++s) {
                if (pslots[s].active != 0u) {
                    continue;
                }
                uint  best_b     = 0xFFFFFFFFu;
                float best_score = 0.05;
                for (uint idx = 0u; idx < u->box_count; ++idx) {
                    RveMacroBoxGpu mb = mboxes[idx];
                    if (mb.promo_slot == 0xFFFFFFFFu && mb.lightning_score > best_score) {
                        best_score = mb.lightning_score;
                        best_b     = idx;
                    }
                }
                if (best_b == 0xFFFFFFFFu) {
                    break;
                }
                mboxes[best_b].promo_slot = s;
                pslots[s].macro_box_id    = best_b;
                pslots[s].active          = 1u;
                pslots[s].score           = best_score;
                pslots[s].init_step       = pc.step_idx;
                pslots[s].eps_macro       = compute_macro_box_strain(u, mboxes, best_b);
            }
        }
    }
}
