#include "gran_common.slang"

[[vk::push_constant]] GranDeepSeekPush pc;

void score_candidate(uint j_sorted, uint i_orig, float3 pos_i, float r_i,
                     uint i_ax0, uint i_ax1, uint i_ax2, uint i_vel_i8, float3 a_i,
                     float r_min_scale, uint k_cap, GranBodyPackedGpu *packed,
                     inout uint top_id[GRAN_DSA_TOPK], inout float top_sc[GRAN_DSA_TOPK],
                     inout uint top_n, inout uint pruned_local) {
    GranBodyPackedGpu pk_j = packed[j_sorted];
    uint j_orig = pk_j.orig_id;
    if (j_orig == i_orig) {
        return;
    }
    float3 d_ji  = pk_j.pos - pos_i;
    float  r_sum = r_i + pk_j.radius;
    float  d2    = dot(d_ji, d_ji);
    if (d2 >= r_sum * r_sum * 1.02) {
        return;
    }

    float  dist  = sqrt(max(d2, 1.0e-12));
    float3 d_hat = d_ji / dist;
    uint   d_i8  = pack_i8x4(d_hat, 0.0);

    // DP4a Head 1: Directional Zingg Ellipsoid Support Margin in FP16 + dot4add_i8packed
    int dp_i0 = dot4add_i8packed(i_ax0, d_i8, 0);
    int dp_i1 = dot4add_i8packed(i_ax1, d_i8, 0);
    int dp_i2 = dot4add_i8packed(i_ax2, d_i8, 0);

    int dp_j0 = dot4add_i8packed(pk_j.axes_i8[0], d_i8, 0);
    int dp_j1 = dot4add_i8packed(pk_j.axes_i8[1], d_i8, 0);
    int dp_j2 = dot4add_i8packed(pk_j.axes_i8[2], d_i8, 0);

    float16_t inv127sq = float16_t(1.0 / 16129.0);
    float16_t3 si = float16_t3(float16_t(dp_i0), float16_t(dp_i1), float16_t(dp_i2)) * inv127sq;
    float16_t3 sj = float16_t3(float16_t(dp_j0), float16_t(dp_j1), float16_t(dp_j2)) * inv127sq;

    float2 aj_xy = unpack_f16x2(pk_j.zingg_f16_xy);
    float2 aj_za = unpack_f16x2(pk_j.zingg_f16_z_ang);
    float16_t3 a_j   = float16_t3(float16_t(aj_xy.x), float16_t(aj_xy.y), float16_t(aj_za.x));
    float16_t3 a_i16 = float16_t3(a_i);

    float16_t3 ei = a_i16 * si;
    float16_t3 ej = a_j   * sj;
    float16_t r_ell_i = sqrt(max(dot(ei, ei), float16_t(1.0e-8)));
    float16_t r_ell_j = sqrt(max(dot(ej, ej), float16_t(1.0e-8)));

    float r_min_pair = min(r_i, pk_j.radius);
    float ell_bound  = min(r_sum * 1.005, max(0.999 * r_sum, 1.85 * float(r_ell_i + r_ell_j) + 0.30 * r_min_pair));

    // DP4a Head 2: Closing Velocity
    int v_i_proj = dot4add_i8packed(i_vel_i8,    d_i8, 0);
    int v_j_proj = dot4add_i8packed(pk_j.vel_i8, d_i8, 0);
    float v_close = float(v_i_proj - v_j_proj) * (4.0 / 16129.0);

    float h1 = max((ell_bound - dist) / max(r_min_pair, 1.0e-4), 0.0);
    float h2 = (v_close > 0.0 && dist < r_sum * 1.005) ? (0.25 * v_close) : 0.0;
    float score = h1 + h2;

    if (score <= 0.0) {
        pruned_local++;
        return;
    }
    score += 1.0e-4 * r_min_scale;

    if (top_n < k_cap) {
        top_id[top_n] = j_orig;
        top_sc[top_n] = score;
        top_n++;
    } else {
        uint  min_m  = 0u;
        float min_sc = top_sc[0];
        [loop]
        for (uint m = 1u; m < k_cap; ++m) {
            if (top_sc[m] < min_sc) {
                min_sc = top_sc[m];
                min_m  = m;
            }
        }
        if (score > min_sc) {
            top_id[min_m] = j_orig;
            top_sc[min_m] = score;
        }
    }
}

[shader("compute")]
[numthreads(16, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID, uint3 ltid : SV_GroupThreadID) {
    GranDeepSeekUniformsGpu *u = (GranDeepSeekUniformsGpu *)pc.uniforms_bda;
    uint sorted_i = gid.x;
    if (sorted_i >= u->body_count) {
        return;
    }

    GranBodyPackedGpu *packed = (GranBodyPackedGpu *)u->sorted_packed_bda;
    GranBodyPackedGpu pk_i    = packed[sorted_i];

    uint   i_orig   = pk_i.orig_id;
    float3 pos_i    = pk_i.pos;
    float  r_i      = pk_i.radius;
    uint   i_ax0    = pk_i.axes_i8[0];
    uint   i_ax1    = pk_i.axes_i8[1];
    uint   i_ax2    = pk_i.axes_i8[2];
    uint   i_vel_i8 = pk_i.vel_i8;
    float2 ai_xy    = unpack_f16x2(pk_i.zingg_f16_xy);
    float2 ai_za    = unpack_f16x2(pk_i.zingg_f16_z_ang);
    float3 a_i      = float3(ai_xy.x, ai_xy.y, ai_za.x);
    uint   is_sand  = (pk_i.shape_meta >> 8u) & 1u;
    float  r_min_scale = 1.0 / max(r_i, 1.0e-4);

    uint  top_id[GRAN_DSA_TOPK];
    float top_sc[GRAN_DSA_TOPK];
    [unroll]
    for (uint m = 0u; m < GRAN_DSA_TOPK; ++m) {
        top_id[m] = 0u;
        top_sc[m] = 0.0;
    }
    uint  top_n = 0u;
    uint  pruned_local = 0u;

    bool onesided = (u->ablation_flags & GRAN_ABLATION_ONESIDED_TOPK) != 0u;
    uint k_cap = onesided ? 1u : GRAN_DSA_TOPK;

    uint *coarse_cnt = (uint *)u->coarse_cnt_bda;
    uint *coarse_off = (uint *)u->coarse_off_bda;
    uint *fine_cnt   = (uint *)u->fine_cnt_bda;
    uint *fine_off   = (uint *)u->fine_off_bda;

    // 1. Check Coarse 3x3x3 around body i (guaranteed to cover r_i + r_max_coarse)
    if (u->coarse_count > 0u) {
        int3 cc = pos_to_cell_coord(pos_i, u->coarse_origin_x, u->grid_origin_y, u->coarse_origin_z,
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
                        score_candidate(c_off + t, i_orig, pos_i, r_i, i_ax0, i_ax1, i_ax2,
                                        i_vel_i8, a_i, r_min_scale, k_cap, packed,
                                        top_id, top_sc, top_n, pruned_local);
                    }
                }
            }
        }
    }

    // 2. Check Fine cells (3x3x3 for sand, or exact sphere-overlap AABB for coarse)
    if (u->body_count > u->coarse_count) {
        float reach = (is_sand != 0u) ? u->fine_cell_m : ((r_i + u->r_max_sand) * 1.02);
        int3 fmin = pos_to_cell_coord(pos_i - float3(reach), u->fine_origin_x, u->grid_origin_y, u->fine_origin_z,
                                      u->fine_cell_m, u->fine_gx, u->fine_gy, u->fine_gz);
        int3 fmax = pos_to_cell_coord(pos_i + float3(reach), u->fine_origin_x, u->grid_origin_y, u->fine_origin_z,
                                      u->fine_cell_m, u->fine_gx, u->fine_gy, u->fine_gz);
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
                        score_candidate(c_off + t, i_orig, pos_i, r_i, i_ax0, i_ax1, i_ax2,
                                        i_vel_i8, a_i, r_min_scale, k_cap, packed,
                                        top_id, top_sc, top_n, pruned_local);
                    }
                }
            }
        }
    }

    uint *tk_ids = (uint *)u->topk_ids_bda;
    uint *tk_cnt = (uint *)u->topk_cnt_bda;
    uint  base   = i_orig * GRAN_DSA_TOPK;
    [loop]
    for (uint m = 0u; m < top_n; ++m) {
        tk_ids[base + m] = top_id[m];
    }
    tk_cnt[i_orig] = top_n;

    uint pruned_wg = WaveActiveSum(pruned_local);
    if (WaveIsFirstLane() && pruned_wg > 0u && u->counters_bda != 0u) {
        InterlockedAdd(((uint *)u->counters_bda)[2], pruned_wg);
    }
}
