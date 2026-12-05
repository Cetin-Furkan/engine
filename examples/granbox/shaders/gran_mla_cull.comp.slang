#include "gran_common.slang"

[[vk::push_constant]] GranDeepSeekPush pc;

// MLA-DEM Pass 1 (v3 Canonical): Symmetric 3x3x3 Brick-Z Broadphase + SAT Ellipsoid Reject
//   - Coarse scans coarse 3x3x3 (j > i); Sand scans coarse 3x3x3 (all) + fine 3x3x3 (j > i).
//   - Emits canonical packed pairs min(i,j) | (max(i,j) << 16u) into (uint *)topk_ids_bda (0..65535 all valid).
//   - Sets counters[4] indirect dispatch workgroup count via WaveActiveMax + InterlockedMax.
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    GranDeepSeekUniformsGpu *u = (GranDeepSeekUniformsGpu *)pc.uniforms_bda;
    uint sorted_i = gid.x;
    bool in_range = (sorted_i < u->body_count);

    GranBodyMlaGpu  *b_in       = (GranBodyMlaGpu  *)ds_mla_in_bda(u, pc);
    GranMlaShapeGpu *mla_shapes = (GranMlaShapeGpu *)u->mla_shapes_bda;
    uint            *sorted_ids = (uint            *)u->sorted_ids_bda;
    uint            *pairs_mla  = (uint            *)u->topk_ids_bda;
    uint            *counters   = (uint            *)u->counters_bda;

    uint max_e_seen   = 0u;
    uint pruned_local = 0u;
    uint local_k      = 0u;
    bool has_ovf      = false;
    uint ovf_start_k  = 0u;
    uint ovf_local    = 0u;

    if (in_range) {
        uint           i_orig  = sorted_ids[sorted_i];
        GranBodyMlaGpu mi      = b_in[i_orig];
        float3         pos_i   = mi.pos;
        float          r_i     = unpack_r20_q(mi.rad_q);
        uint           sid_i   = (mi.meta_q >> 24u) & 0x3Fu;
        uint           is_sand = (mi.meta_q >> 30u) & 1u;

        GranMlaShapeGpu *sh_i = &mla_shapes[sid_i];
        float2 exy_i = unpack_f16x2(sh_i->pad0);
        float2 rez_i = unpack_f16x2(sh_i->c_sh_pk[13]);
        float3 ell_i = max(float3(exy_i.x, exy_i.y, rez_i.y), float3(0.05));

        if (u->coarse_count > 0u) {
            uint *coarse_cnt = (uint *)u->coarse_cnt_bda;
            uint *coarse_off = (uint *)u->coarse_off_bda;
            int3 cc   = pos_to_cell_coord(pos_i, u->coarse_origin_x, u->grid_origin_y, u->coarse_origin_z,
                                          u->coarse_cell_m, u->coarse_gx, u->coarse_gy, u->coarse_gz);
            int3 cmin = max(cc - int3(1, 1, 1), int3(0, 0, 0));
            int3 cmax = min(cc + int3(1, 1, 1), int3(int(u->coarse_gx) - 1, int(u->coarse_gy) - 1, int(u->coarse_gz) - 1));
            [loop]
            for (int cy = cmin.y; cy <= cmax.y; ++cy) {
                [loop]
                for (int cz = cmin.z; cz <= cmax.z; ++cz) {
                    [loop]
                    for (int cx = cmin.x; cx <= cmax.x; ++cx) {
                        uint cidx  = brick_z_cell(int3(cx, cy, cz), u->coarse_gx, u->coarse_gy, u->coarse_gz);
                        uint c_cnt = coarse_cnt[cidx];
                        if (c_cnt == 0u) continue;
                        uint c_off = coarse_off[cidx];
                        [loop]
                        for (uint t = 0u; t < c_cnt; ++t) {
                            uint j_orig = sorted_ids[c_off + t];
                            if (is_sand == 0u) {
                                if (j_orig <= i_orig) continue;
                            } else {
                                if (j_orig == i_orig) continue;
                            }
                            GranBodyMlaGpu mj   = b_in[j_orig];
                            float3         d_ji = mj.pos - pos_i;
                            float          rj   = unpack_r20_q(mj.rad_q);
                            float          rs   = r_i + rj;
                            float          d2   = dot(d_ji, d_ji);
                            if (d2 >= rs * rs * 1.02) continue;

                            uint sid_j = (mj.meta_q >> 24u) & 0x3Fu;
                            GranMlaShapeGpu *sh_j = &mla_shapes[sid_j];
                            float2 exy_j = unpack_f16x2(sh_j->pad0);
                            float2 rez_j = unpack_f16x2(sh_j->c_sh_pk[13]);
                            float3 ell_j = max(float3(exy_j.x, exy_j.y, rez_j.y), float3(0.05));

                            float dist = sqrt(max(d2, 1.0e-12));
                            if (!mla_cull_pair_accept(mi, mj, r_i, rj, d_ji, dist, ell_i, ell_j, sh_i, sh_j)) {
                                pruned_local++;
                                continue;
                            }

                            uint e_idx = 0u;
                            InterlockedAdd(counters[0], 1u, e_idx);
                            if (e_idx < u->max_pairs) {
                                pairs_mla[e_idx] = min(i_orig, j_orig) | (max(i_orig, j_orig) << 16u);
                                max_e_seen = e_idx + 1u;
                            } else {
                                if (!has_ovf) {
                                    has_ovf = true;
                                    ovf_start_k = local_k;
                                }
                                ovf_local++;
                            }
                            local_k++;
                        }
                    }
                }
            }
        }

        if (is_sand != 0u && u->body_count > u->coarse_count) {
            uint *fine_cnt = (uint *)u->fine_cnt_bda;
            uint *fine_off = (uint *)u->fine_off_bda;
            int3 fc   = pos_to_cell_coord(pos_i, u->fine_origin_x, u->grid_origin_y, u->fine_origin_z,
                                          u->fine_cell_m, u->fine_gx, u->fine_gy, u->fine_gz);
            int3 fmin = max(fc - int3(1, 1, 1), int3(0, 0, 0));
            int3 fmax = min(fc + int3(1, 1, 1), int3(int(u->fine_gx) - 1, int(u->fine_gy) - 1, int(u->fine_gz) - 1));
            [loop]
            for (int fy = fmin.y; fy <= fmax.y; ++fy) {
                [loop]
                for (int fz = fmin.z; fz <= fmax.z; ++fz) {
                    [loop]
                    for (int fx = fmin.x; fx <= fmax.x; ++fx) {
                        uint cidx  = brick_z_cell(int3(fx, fy, fz), u->fine_gx, u->fine_gy, u->fine_gz);
                        uint c_cnt = fine_cnt[cidx];
                        if (c_cnt == 0u) continue;
                        uint c_off = fine_off[cidx];
                        [loop]
                        for (uint t = 0u; t < c_cnt; ++t) {
                            uint j_orig = sorted_ids[c_off + t];
                            if (j_orig <= i_orig) continue;
                            GranBodyMlaGpu mj   = b_in[j_orig];
                            float3         d_ji = mj.pos - pos_i;
                            float          rj   = unpack_r20_q(mj.rad_q);
                            float          rs   = r_i + rj;
                            float          d2   = dot(d_ji, d_ji);
                            if (d2 >= rs * rs * 1.02) continue;

                            uint sid_j = (mj.meta_q >> 24u) & 0x3Fu;
                            GranMlaShapeGpu *sh_j = &mla_shapes[sid_j];
                            float2 exy_j = unpack_f16x2(sh_j->pad0);
                            float2 rez_j = unpack_f16x2(sh_j->c_sh_pk[13]);
                            float3 ell_j = max(float3(exy_j.x, exy_j.y, rez_j.y), float3(0.05));

                            float dist = sqrt(max(d2, 1.0e-12));
                            if (!mla_cull_pair_accept(mi, mj, r_i, rj, d_ji, dist, ell_i, ell_j, sh_i, sh_j)) {
                                pruned_local++;
                                continue;
                            }

                            uint e_idx = 0u;
                            InterlockedAdd(counters[0], 1u, e_idx);
                            if (e_idx < u->max_pairs) {
                                pairs_mla[e_idx] = min(i_orig, j_orig) | (max(i_orig, j_orig) << 16u);
                                max_e_seen = e_idx + 1u;
                            } else {
                                if (!has_ovf) {
                                    has_ovf = true;
                                    ovf_start_k = local_k;
                                }
                                ovf_local++;
                            }
                            local_k++;
                        }
                    }
                }
            }
        }

        if (has_ovf) {
            GranMlaAccumGpu *acc = (GranMlaAccumGpu *)ds_mla_out_bda(u, pc);
            acc[i_orig].pad0 = ovf_start_k + 1u;
        }
    }

    uint wg_max_e  = WaveActiveMax(max_e_seen);
    uint pruned_wg = WaveActiveSum(pruned_local);
    uint ovf_wg    = WaveActiveSum(ovf_local);
    if (WaveIsFirstLane()) {
        if (wg_max_e > 0u) {
            uint wgs = (wg_max_e + 63u) / 64u;
            InterlockedMax(counters[4], wgs);
        }
        if (pruned_wg > 0u) {
            InterlockedAdd(counters[2], pruned_wg);
        }
        if (ovf_wg > 0u) {
            InterlockedAdd(counters[3], ovf_wg);
            InterlockedAdd(counters[11], ovf_wg);
            uint ovf_wgs = (u->body_count + 63u) / 64u;
            InterlockedMax(counters[8], ovf_wgs);
        }
    }
}
