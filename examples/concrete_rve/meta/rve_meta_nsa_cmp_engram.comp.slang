#include "rve_meta_common.slang"

[[vk::push_constant]] RveMetaPush pc;

// Physics Engram + NSA cmp + Acoustic/Damage Lightning Indexer for RVE boxes:
//   pass_arg0 == 0: Parallel 64-thread/box reduction -> 4-head ENGR0001 lookup -> context gate alpha_b
//                   -> Lightning Indexer I_b setting slc_core (bit0)
//   pass_arg0 == 1: 6-neighbor box win smoothing + 3x3x3 box halo setting any_27_nbr_core (bit1)

// Wave-first SLM reduction (max 8 waves for 64 threads; 4 waves on Iris Xe Wave16, zero bank conflicts!)
groupshared float sh_cmp[8][7];

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 wgid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    RveMetaUniformsGpu *u = (RveMetaUniformsGpu *)pc.uniforms_bda;

    RveMetaBoxStateGpu *mboxes = (RveMetaBoxStateGpu *)u->meta_boxes_bda;
    RveBoxMetaGpu      *metas  = (RveBoxMetaGpu      *)u->box_meta_bda;
    RveBoxMatGpu       *mats   = (RveBoxMatGpu       *)u->box_mats_bda;
    RveNodeGpu         *nodes  = (RveNodeGpu         *)u->nodes_bda;
    RveFieldGpu        *fields = (RveFieldGpu        *)u->fields_bda;
    RveEngramEntryGpu  *engram = (RveEngramEntryGpu  *)u->engram_table_bda;

    if (pc.pass_param == 0u) {
        uint b    = wgid.x;
        uint lane = ltid.x;
        if (b >= u->box_count) {
            return;
        }

        RveBoxMetaGpu meta = metas[b];
        RveBoxMatGpu  mat  = mats[b];
        uint by = b / (u->nx * u->nz);

        uint gn = meta.grid_n;
        uint box_n3 = gn * gn * gn;
        float theta_sum = 0.0, dmg_sum = 0.0, str_sum = 0.0, max_str = 0.0;
        float p_min = 1.0e20, p_max = -1.0e20, act = 0.0;
        float inv_sh_norm = 1.0 / max(2.0 * mat.shear_G * mat.yield_shear, 1.0);
        float inv_dl_norm = 1.0 / max(mat.yield_shear * 2.5, 1.0e-5);

        [loop]
        for (uint loc = lane; loc < box_n3; loc += 64u) {
            uint ly  = loc / (gn * gn);
            uint rem = loc - ly * gn * gn;
            uint lz  = rem / gn;
            uint lx  = rem - lz * gn;
            uint i   = (meta.grid_ox + lx) + u->gx * ((meta.grid_oz + lz) + u->gz * (meta.grid_oy + ly));
            RveNodeGpu ni = nodes[i];
            if (ni.node_type != RVE_NODE_BINDER) continue;
            RveFieldGpu fi = fields[i];
            theta_sum += fi.dilatation;
            dmg_sum   += fi.damage;
            p_min      = min(p_min, fi.pressure_pa);
            p_max      = max(p_max, fi.pressure_pa);
            float dil_eq = (fi.dilatation > 0.0) ? fi.dilatation : (-0.15 * fi.dilatation);
            float str_eq = (fi.shear_pa * inv_sh_norm) + (dil_eq * inv_dl_norm);
            str_sum   += str_eq;
            max_str    = max(max_str, str_eq);
            act       += 1.0;
        }

        uint w_sz  = WaveGetLaneCount();
        uint w_id  = lane / w_sz;
        uint w_cnt = (64u + w_sz - 1u) / w_sz;
        float w_th  = WaveActiveSum(theta_sum);
        float w_dm  = WaveActiveSum(dmg_sum);
        float w_st  = WaveActiveSum(str_sum);
        float w_ac  = WaveActiveSum(act);
        float w_pmn = WaveActiveMin(p_min);
        float w_pmx = WaveActiveMax(p_max);
        float w_ms  = WaveActiveMax(max_str);
        if (WaveIsFirstLane()) {
            sh_cmp[w_id][0] = w_th;
            sh_cmp[w_id][1] = w_dm;
            sh_cmp[w_id][2] = w_st;
            sh_cmp[w_id][3] = w_ac;
            sh_cmp[w_id][4] = w_pmn;
            sh_cmp[w_id][5] = w_pmx;
            sh_cmp[w_id][6] = w_ms;
        }
        GroupMemoryBarrierWithGroupSync();

        if (lane != 0u) {
            return;
        }

        RveMetaBoxStateGpu mb = mboxes[b];
        theta_sum = sh_cmp[0][0];
        dmg_sum   = sh_cmp[0][1];
        str_sum   = sh_cmp[0][2];
        act       = sh_cmp[0][3];
        p_min     = sh_cmp[0][4];
        p_max     = sh_cmp[0][5];
        max_str   = sh_cmp[0][6];
        for (uint w = 1u; w < w_cnt; ++w) {
            theta_sum += sh_cmp[w][0];
            dmg_sum   += sh_cmp[w][1];
            str_sum   += sh_cmp[w][2];
            act       += sh_cmp[w][3];
            p_min      = min(p_min, sh_cmp[w][4]);
            p_max      = max(p_max, sh_cmp[w][5]);
            max_str    = max(max_str, sh_cmp[w][6]);
        }

        float inv_a      = (act > 0.5) ? (1.0 / act) : 0.0;
        float theta_mean = theta_sum * inv_a;
        float dmg_mean   = dmg_sum * inv_a;
        float str_mean   = str_sum * inv_a;
        float grad_p     = (act > 0.5) ? max(p_max - p_min, 0.0) : 0.0;

        float itz_sa_d = (meta.itz_sand_cnt  > 0u) ? (float(meta.itz_sand_dmg_fp)  / (65536.0 * float(meta.itz_sand_cnt)))  : 0.0;
        float itz_st_d = (meta.itz_stone_cnt > 0u) ? (float(meta.itz_stone_dmg_fp) / (65536.0 * float(meta.itz_stone_cnt))) : 0.0;

        bool no_gate    = (u->ablation_flags & RVE_ABLATION_NO_ENGRAM_GATE) != 0u;
        bool no_promote = (u->ablation_flags & RVE_ABLATION_NO_CRACK_PROMOTE) != 0u;

        float E_pa  = (9.0 * mat.bulk_K * mat.shear_G) / max(3.0 * mat.bulk_K + mat.shear_G, 1.0);
        uint  q0    = (meta.binder_class & 3u) | ((u->load_mode & 3u) << 4u);
        uint  q1    = min(uint(abs(theta_mean) / 0.0005), 15u);
        uint  q2    = min(uint(max(dmg_mean, max(itz_sa_d, itz_st_d)) / 0.12), 7u);
        uint  q3    = uint(round(clamp(E_pa * 1.0e-9, 1.0, 60.0)));
        uint  sig   = rve_engram_tag_sig(q0, q1, q2, q3);

        float ek_sum = 0.0, eg_sum = 0.0, hit_w = 0.0;
        for (uint h = 0u; h < 4u; ++h) {
            uint p_h  = (h == 0u) ? u->engram_primes.x  : ((h == 1u) ? u->engram_primes.y  : ((h == 2u) ? u->engram_primes.z  : u->engram_primes.w));
            uint o_h  = (h == 0u) ? u->engram_offsets.x : ((h == 1u) ? u->engram_offsets.y : ((h == 2u) ? u->engram_offsets.z : u->engram_offsets.w));
            uint base = rve_engram_head_slot(h, u->engram_primes, u->engram_offsets, q0, q1, q2, q3) - o_h;
            for (uint probe = 0u; probe < 4u; ++probe) {
                uint slot = o_h + ((base + probe) % p_h);
                RveEngramEntryGpu e = engram[slot];
                if (e.count_w == 0u) break;
                bool match = no_gate ? true : (e.tag_sig == sig);
                if (match) {
                    float2 sk = rve_unpack_f16x2(e.stiff_pk);
                    float  w  = float(min(e.count_w, 16u));
                    ek_sum += clamp(sk.x, 0.25, 1.65) * w;
                    eg_sum += clamp(sk.y, 0.20, 1.65) * w;
                    hit_w  += w;
                    break;
                }
            }
        }
        uint q3_cal = (u->binder_class >> 8u) & 0xFFu;
        if (hit_w == 0.0 && q3_cal > 0u) {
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
                            RveEngramEntryGpu e = engram[slot];
                            if (e.count_w == 0u) break;
                            if (e.tag_sig == sig_p) {
                                float2 sk = rve_unpack_f16x2(e.stiff_pk);
                                float  w  = float(min(e.count_w, 16u));
                                ek_sum += clamp(sk.x, 0.25, 1.65) * w;
                                eg_sum += clamp(sk.y, 0.20, 1.65) * w;
                                hit_w  += w;
                                break;
                            }
                        }
                    }
                }
            }
        }
        float ek = (hit_w > 0.0) ? (ek_sum / hit_w) : 1.0;
        float eg = (hit_w > 0.0) ? (eg_sum / hit_w) : 1.0;
        float sig_match = (hit_w > 0.0) ? 1.0 : 0.0;

        float grad_rel = grad_p / max(u->ref_pressure_pa, 1.0e5);
        float alpha    = 1.0;
        float k_scale  = 1.0;
        float g_scale  = 1.0;
        if (no_gate) {
            alpha   = 1.0;
            k_scale = (hit_w > 0.0) ? (ek * 0.65) : 0.65;
            g_scale = (hit_w > 0.0) ? (eg * 0.60) : 0.60;
        } else {
            float gate_z = 3.0 - 4.0 * grad_rel - 6.0 * dmg_mean - 5.0 * max(max_str - 0.85, 0.0);
            alpha   = sig_match * (1.0 / (1.0 + exp(-clamp(gate_z, -12.0, 12.0))));
            k_scale = lerp(1.0, ek, 0.12 * alpha);
            g_scale = lerp(1.0, eg, 0.12 * alpha);
        }

        float max_itz_d = max(itz_sa_d, itz_st_d);
        float score = 1.6 * max(str_mean - 0.40, 0.0) +
                      0.6 * max(max_str  - 1.25, 0.0) +
                      5.0 * max(dmg_mean - 0.07, 0.0) +
                      4.5 * max(max_itz_d - 0.09, 0.0) +
                      1.0 * max(grad_rel - 0.45, 0.0);

        bool slc_core = false;
        if (u->solver_mode == RVE_SOLVER_MLA_QUANT) {
            slc_core = true;
        } else if (!no_promote) {
            bool is_top_seed = (by + 1u == u->ny) && (pc.step_idx < 16u) && (u->load_mode != RVE_LOAD_HYDROSTATIC);
            slc_core = is_top_seed ||
                       (dmg_mean  > 0.148) ||
                       (max_itz_d > 0.180) ||
                       (str_mean  > 0.92) ||
                       (max_str   > 2.25 && grad_rel > 0.55) ||
                       (score     > 1.75);
        }

        uint  slc_bit      = slc_core ? 1u : 0u;
        mb.theta_mean      = theta_mean;
        mb.dmg_mean        = dmg_mean;
        mb.max_stretch     = max_str;
        mb.grad_p          = grad_p;
        mb.k_eff_scale     = k_scale;
        mb.g_eff_scale     = g_scale;
        mb.engram_alpha    = alpha;
        mb.lightning_score = score;
        mb.flags_meta      = slc_bit;
        mb.d_itz_sand_est  = k_scale;
        mb.d_itz_stone_est = g_scale;
        mb.ceff_pk[0]      = slc_bit;
        mboxes[b]          = mb;
    } else {
        uint b = tid.x;
        if (b >= u->box_count) {
            return;
        }
        uint bx = b % u->nx;
        uint bz = (b / u->nx) % u->nz;
        uint by = b / (u->nx * u->nz);

        float k_self = mboxes[b].d_itz_sand_est;
        float g_self = mboxes[b].d_itz_stone_est;
        uint  slc_b  = mboxes[b].ceff_pk[0] & 1u;

        bool no_gate = (u->ablation_flags & RVE_ABLATION_NO_ENGRAM_GATE) != 0u;
        if (!no_gate) {
            float ks = k_self, gs = g_self, ncnt = 1.0;
            const int3 offs[6] = {
                int3(-1,0,0), int3(1,0,0), int3(0,-1,0), int3(0,1,0), int3(0,0,-1), int3(0,0,1)
            };
            for (uint d = 0u; d < 6u; ++d) {
                int ox = int(bx) + offs[d].x;
                int oy = int(by) + offs[d].y;
                int oz = int(bz) + offs[d].z;
                if (ox >= 0 && ox < int(u->nx) && oy >= 0 && oy < int(u->ny) && oz >= 0 && oz < int(u->nz)) {
                    uint nb = uint(ox) + u->nx * (uint(oz) + u->nz * uint(oy));
                    ks += mboxes[nb].d_itz_sand_est;
                    gs += mboxes[nb].d_itz_stone_est;
                    ncnt += 1.0;
                }
            }
            mboxes[b].k_eff_scale = 0.5 * k_self + 0.5 * (ks / ncnt);
            mboxes[b].g_eff_scale = 0.5 * g_self + 0.5 * (gs / ncnt);
        }

        uint any_nbr_core = 0u;
        int x0 = max(int(bx) - 1, 0), x1 = min(int(bx) + 1, int(u->nx) - 1);
        int y0 = max(int(by) - 1, 0), y1 = min(int(by) + 1, int(u->ny) - 1);
        int z0 = max(int(bz) - 1, 0), z1 = min(int(bz) + 1, int(u->nz) - 1);
        for (int ny = y0; ny <= y1 && any_nbr_core == 0u; ++ny) {
            for (int nz = z0; nz <= z1 && any_nbr_core == 0u; ++nz) {
                for (int nx = x0; nx <= x1; ++nx) {
                    uint nb = uint(nx) + u->nx * (uint(nz) + u->nz * uint(ny));
                    if ((mboxes[nb].ceff_pk[0] & 1u) != 0u) {
                        any_nbr_core = 1u;
                        break;
                    }
                }
            }
        }
        mboxes[b].flags_meta = slc_b | ((any_nbr_core != 0u) ? 2u : 0u);
    }
}
