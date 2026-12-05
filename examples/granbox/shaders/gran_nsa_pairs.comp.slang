#include "gran_common.slang"

[[vk::push_constant]] GranDeepSeekPush pc;

void nsa_emit_pair(uint a, uint b, uint pt, bool is_slc, float p_sum,
                   GranDeepSeekUniformsGpu *u, GranPairEdgeGpu *pairs,
                   uint *counters, uint *edge_cnt) {
    uint e_idx = 0u;
    InterlockedAdd(counters[0], 1u, e_idx);
    if (e_idx >= u->max_pairs) {
        InterlockedAdd(counters[7], 1u);
        InterlockedAdd(counters[13], 1u);
        return;
    }
    GranPairEdgeGpu edge = (GranPairEdgeGpu)0;
    edge.a       = a;
    edge.b       = b;
    edge.flags   = (pt & 3u) | (is_slc ? 4u : 0u);
    edge.pad0    = p_sum;
    pairs[e_idx] = edge;

    InterlockedAdd(edge_cnt[a], 1u);
    InterlockedAdd(edge_cnt[b], 1u);
}

// NSA-DEM Pass 2: Lightweight Brick-Z canonical pair finder + p_cmp -> p_slc classifier
// Coarse scans coarse 3x3x3 (i < j); Sand scans coarse 3x3x3 (emits (coarse_j, sand_i)) + fine 3x3x3 (i < j).
// Zero 343-cell coarse-in-fine loops!
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    GranDeepSeekUniformsGpu *u = (GranDeepSeekUniformsGpu *)pc.uniforms_bda;
    uint sorted_i = gid.x;
    if (sorted_i >= u->body_count) {
        return;
    }

    uint              *sorted_ids = (uint              *)u->sorted_ids_bda;
    GranBodyGpu       *b_in       = (GranBodyGpu       *)ds_bodies_in_bda(u, pc);
    GranNsaCellCmpGpu *cells      = (GranNsaCellCmpGpu *)u->nsa_cells_bda;
    GranPairEdgeGpu   *pairs      = (GranPairEdgeGpu   *)u->pairs_bda;
    uint              *counters   = (uint              *)u->counters_bda;
    uint              *edge_cnt   = (uint              *)u->body_edge_cnt_bda;

    uint        i_orig = sorted_ids[sorted_i];
    GranBodyGpu bi     = b_in[i_orig];

    int3 cc_i = pos_to_cell_coord(bi.pos, u->coarse_origin_x, u->grid_origin_y, u->coarse_origin_z,
                                  u->coarse_cell_m, u->coarse_gx, u->coarse_gy, u->coarse_gz);
    uint  cidx_i  = brick_z_cell(cc_i, u->coarse_gx, u->coarse_gy, u->coarse_gz);
    float p_cmp_i = cells[cidx_i].p_cmp;

    // 1. Coarse 3x3x3 around body i
    if (u->coarse_count > 0u) {
        uint *coarse_cnt = (uint *)u->coarse_cnt_bda;
        uint *coarse_off = (uint *)u->coarse_off_bda;
        int3 cmin = max(cc_i - int3(1, 1, 1), int3(0, 0, 0));
        int3 cmax = min(cc_i + int3(1, 1, 1), int3(int(u->coarse_gx) - 1, int(u->coarse_gy) - 1, int(u->coarse_gz) - 1));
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
                        if (bi.is_sand == 0u) {
                            if (j_orig <= i_orig) continue; // canonical coarse-coarse
                        } else {
                            if (j_orig == i_orig) continue;
                        }
                        GranBodyGpu bj = b_in[j_orig];
                        float3 d_ji  = bj.pos - bi.pos;
                        float  r_sum = bi.radius + bj.radius;
                        if (dot(d_ji, d_ji) >= r_sum * r_sum * 1.02) continue;

                        uint a = min(i_orig, j_orig);
                        uint b = max(i_orig, j_orig);
                        uint pt = (bi.is_sand == 0u && bj.is_sand == 0u) ? 0u : 1u;
                        float p_cmp_j = cells[cidx].p_cmp;
                        float v_rel_m = length(bi.vel - bj.vel);
                        bool  is_slc  = (p_cmp_i + p_cmp_j > 0.0001) || (v_rel_m > 0.005) || (bi.is_sand != bj.is_sand) || (bi.contact_cnt >= 1u || bj.contact_cnt >= 1u);
                        nsa_emit_pair(a, b, pt, is_slc, p_cmp_i + p_cmp_j, u, pairs, counters, edge_cnt);
                    }
                }
            }
        }
    }

    // 2. Fine 3x3x3 around sand body i (sand-sand canonical i < j)
    if (bi.is_sand != 0u && u->body_count > u->coarse_count) {
        uint *fine_cnt = (uint *)u->fine_cnt_bda;
        uint *fine_off = (uint *)u->fine_off_bda;
        int3 fc   = pos_to_cell_coord(bi.pos, u->fine_origin_x, u->grid_origin_y, u->fine_origin_z,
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
                        GranBodyGpu bj = b_in[j_orig];
                        float3 d_ji  = bj.pos - bi.pos;
                        float  r_sum = bi.radius + bj.radius;
                        if (dot(d_ji, d_ji) >= r_sum * r_sum * 1.02) continue;

                        int3 ccj = pos_to_cell_coord(bj.pos, u->coarse_origin_x, u->grid_origin_y, u->coarse_origin_z,
                                                     u->coarse_cell_m, u->coarse_gx, u->coarse_gy, u->coarse_gz);
                        uint  cidx_j  = brick_z_cell(ccj, u->coarse_gx, u->coarse_gy, u->coarse_gz);
                        float p_cmp_j = cells[cidx_j].p_cmp;
                        float v_rel_m = length(bi.vel - bj.vel);
                        bool  is_slc  = (p_cmp_i + p_cmp_j > 0.0001) || (v_rel_m > 0.005) || (bi.contact_cnt >= 1u || bj.contact_cnt >= 1u);
                        nsa_emit_pair(i_orig, j_orig, 2u, is_slc, p_cmp_i + p_cmp_j, u, pairs, counters, edge_cnt);
                    }
                }
            }
        }
    }
}
