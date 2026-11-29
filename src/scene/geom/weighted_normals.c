#include "scene/geom/geom_int.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static float corner_angle_rad(const float p[3], const float pa[3], const float pb[3]) {
    float ea[3] = { pa[0] - p[0], pa[1] - p[1], pa[2] - p[2] };
    float eb[3] = { pb[0] - p[0], pb[1] - p[1], pb[2] - p[2] };
    if (geom_norm3(ea) <= 1.0e-12f || geom_norm3(eb) <= 1.0e-12f) {
        return 0.0f;
    }
    return acosf(geom_clampf(geom_dot3(ea, eb), -1.0f, 1.0f));
}

int scene_geom_compute_weighted_normals(ScenePbrCorner *corners, uint32_t corner_count,
                                        const SceneWeightedNormalSpec *spec) {
    const uint32_t tri_count = corner_count / 3u;
    if (corners == nullptr || tri_count == 0u) {
        return 0;
    }
    const float crease_deg = (spec != nullptr && spec->crease_angle_deg > 0.0f)
                                 ? spec->crease_angle_deg
                                 : 55.0f;
    const float area_pow   = (spec != nullptr && spec->area_power >= 0.0f)
                                 ? spec->area_power
                                 : 2.0f;
    const bool do_tangents = (spec != nullptr) ? spec->recompute_tangents : true;
    const float cos_crease = cosf(geom_clampf(crease_deg, 1.0f, 179.0f) * k_geom_deg_to_rad);

    GeomTopology topo = {0};
    if (geom_topology_build(corners, corner_count, 0.0f, &topo) != 0) {
        return -1;
    }

    const uint32_t used = topo.corner_count;
    float *corner_weight = malloc((size_t)used * sizeof(*corner_weight));
    float (*out_nrm)[3]  = malloc((size_t)used * sizeof(*out_nrm));
    if (corner_weight == nullptr || out_nrm == nullptr) {
        free(corner_weight);
        free(out_nrm);
        geom_topology_free(&topo);
        return -1;
    }

    // 1. Precompute per-corner interior angle * area^area_pow (Mikkelsen / Insomniac FWN).
    for (uint32_t t = 0u; t < tri_count; ++t) {
        const float *p0 = topo.pos_xyz[topo.corner_pos[t * 3u + 0u]];
        const float *p1 = topo.pos_xyz[topo.corner_pos[t * 3u + 1u]];
        const float *p2 = topo.pos_xyz[topo.corner_pos[t * 3u + 2u]];
        float a = fmaxf(topo.tri_area[t], 1.0e-12f);
        float aw = (area_pow == 0.0f) ? 1.0f
                 : (area_pow == 1.0f) ? a
                 : (area_pow == 2.0f) ? (a * a)
                                      : powf(a, area_pow);
        corner_weight[t * 3u + 0u] = corner_angle_rad(p0, p1, p2) * aw;
        corner_weight[t * 3u + 1u] = corner_angle_rad(p1, p2, p0) * aw;
        corner_weight[t * 3u + 2u] = corner_angle_rad(p2, p0, p1) * aw;
    }

    // 2. Accumulate face-weighted smooth normals per corner, respecting hard crease angle.
    for (uint32_t c = 0u; c < used; ++c) {
        const uint32_t t0   = c / 3u;
        const uint32_t pid  = topo.corner_pos[c];
        const float   *fn0  = topo.tri_nrm[t0];
        const uint32_t head = topo.pos_tri_head[pid];
        const uint32_t cnt  = topo.pos_tri_cnt[pid];

        float sum[3] = {
            fn0[0] * fmaxf(corner_weight[c], 1.0e-12f),
            fn0[1] * fmaxf(corner_weight[c], 1.0e-12f),
            fn0[2] * fmaxf(corner_weight[c], 1.0e-12f),
        };
        for (uint32_t k = 0u; k < cnt; ++k) {
            uint32_t oc = topo.pos_corner_list[head + k];
            if (oc == c) {
                continue;
            }
            uint32_t ot = oc / 3u;
            const float *fn = topo.tri_nrm[ot];
            if (geom_dot3(fn0, fn) >= cos_crease) {
                float w = corner_weight[oc];
                sum[0] += fn[0] * w;
                sum[1] += fn[1] * w;
                sum[2] += fn[2] * w;
            }
        }
        if (geom_norm3(sum) <= 1.0e-12f) {
            sum[0] = fn0[0];
            sum[1] = fn0[1];
            sum[2] = fn0[2];
        }
        out_nrm[c][0] = sum[0];
        out_nrm[c][1] = sum[1];
        out_nrm[c][2] = sum[2];
    }

    for (uint32_t c = 0u; c < used; ++c) {
        corners[c].nx = out_nrm[c][0];
        corners[c].ny = out_nrm[c][1];
        corners[c].nz = out_nrm[c][2];
    }

    // 3. Recompute continuous Lengyel / MikkTSpace-consistent tangents smoothed across UV-continuous fans.
    if (do_tangents) {
        float (*tri_tan)[3]   = calloc(tri_count, sizeof(*tri_tan));
        float (*tri_bitan)[3] = calloc(tri_count, sizeof(*tri_bitan));
        uint8_t *tri_valid_uv = calloc(tri_count, sizeof(*tri_valid_uv));
        if (tri_tan != nullptr && tri_bitan != nullptr && tri_valid_uv != nullptr) {
            for (uint32_t t = 0u; t < tri_count; ++t) {
                const ScenePbrCorner *c0 = &corners[t * 3u + 0u];
                const ScenePbrCorner *c1 = &corners[t * 3u + 1u];
                const ScenePbrCorner *c2 = &corners[t * 3u + 2u];
                float x1 = c1->x - c0->x, y1 = c1->y - c0->y, z1 = c1->z - c0->z;
                float x2 = c2->x - c0->x, y2 = c2->y - c0->y, z2 = c2->z - c0->z;
                float s1 = c1->u - c0->u, t1 = c1->v - c0->v;
                float s2 = c2->u - c0->u, t2 = c2->v - c0->v;
                float denom = s1 * t2 - s2 * t1;
                if (fabsf(denom) > 1.0e-10f) {
                    float inv = 1.0f / denom;
                    float w   = fmaxf(topo.tri_area[t], 1.0e-10f);
                    // Area-weighted unnormalized tangent basis before Gram-Schmidt smoothing.
                    tri_tan[t][0]   = (t2 * x1 - t1 * x2) * inv * w;
                    tri_tan[t][1]   = (t2 * y1 - t1 * y2) * inv * w;
                    tri_tan[t][2]   = (t2 * z1 - t1 * z2) * inv * w;
                    tri_bitan[t][0] = (s1 * x2 - s2 * x1) * inv * w;
                    tri_bitan[t][1] = (s1 * y2 - s2 * y1) * inv * w;
                    tri_bitan[t][2] = (s1 * z2 - s2 * z1) * inv * w;
                    tri_valid_uv[t] = 1u;
                }
            }

            for (uint32_t c = 0u; c < used; ++c) {
                const uint32_t pid  = topo.corner_pos[c];
                const uint32_t head = topo.pos_tri_head[pid];
                const uint32_t cnt  = topo.pos_tri_cnt[pid];
                const float    n[3] = { corners[c].nx, corners[c].ny, corners[c].nz };

                float tsum[3] = { 0.0f, 0.0f, 0.0f };
                float bsum[3] = { 0.0f, 0.0f, 0.0f };
                bool  any_uv  = false;
                for (uint32_t k = 0u; k < cnt; ++k) {
                    uint32_t oc = topo.pos_corner_list[head + k];
                    uint32_t ot = oc / 3u;
                    if (!tri_valid_uv[ot]) {
                        continue;
                    }
                    // Smooth tangent only across compatible normal & UV islands (no mirrored seam cancel).
                    const float on[3] = { corners[oc].nx, corners[oc].ny, corners[oc].nz };
                    if (geom_dot3(n, on) < cos_crease) {
                        continue;
                    }
                    if (fabsf(corners[oc].u - corners[c].u) > 0.25f ||
                        fabsf(corners[oc].v - corners[c].v) > 0.25f) {
                        continue;
                    }
                    if (any_uv && geom_dot3(tsum, tri_tan[ot]) < 0.0f) {
                        continue;
                    }
                    tsum[0] += tri_tan[ot][0];
                    tsum[1] += tri_tan[ot][1];
                    tsum[2] += tri_tan[ot][2];
                    bsum[0] += tri_bitan[ot][0];
                    bsum[1] += tri_bitan[ot][1];
                    bsum[2] += tri_bitan[ot][2];
                    any_uv   = true;
                }

                float tan_out[3] = { 1.0f, 0.0f, 0.0f };
                float tw = 1.0f;
                if (any_uv && geom_dot3(tsum, tsum) > 1.0e-18f) {
                    geom_orthonormal_tangent(n, tsum, tan_out, nullptr);
                    float cross_nb[3];
                    geom_cross3(n, tan_out, cross_nb);
                    tw = geom_dot3(cross_nb, bsum) < 0.0f ? -1.0f : 1.0f;
                } else {
                    const float pref[3] = { 1.0f, 0.0f, 0.0f };
                    geom_orthonormal_tangent(n, pref, tan_out, &tw);
                }
                corners[c].tx = tan_out[0];
                corners[c].ty = tan_out[1];
                corners[c].tz = tan_out[2];
                corners[c].tw = tw;
            }
        }
        free(tri_tan);
        free(tri_bitan);
        free(tri_valid_uv);
    }

    free(corner_weight);
    free(out_nrm);
    geom_topology_free(&topo);
    return 0;
}
