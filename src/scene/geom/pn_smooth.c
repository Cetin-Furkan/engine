#include "scene/geom/geom_int.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct SkinBoneWt {
    uint32_t bone;
    float    wt;
} SkinBoneWt;

static uint32_t lerp_skin_packed_half(uint32_t sa, uint32_t sb) {
    const bool ha = (sa & 0x80000000u) != 0u;
    const bool hb = (sb & 0x80000000u) != 0u;
    if (!ha && !hb) {
        return 0u;
    }
    if (ha && !hb) {
        return sa;
    }
    if (!ha && hb) {
        return sb;
    }
    if (sa == sb) {
        return sa;
    }

    SkinBoneWt acc[6];
    uint32_t   n = 0u;
    const uint32_t words[2] = { sa, sb };
    for (int s = 0; s < 2; ++s) {
        uint32_t w = words[s];
        uint32_t b[3] = {
            w & 0x7Fu,
            (w >>  7u) & 0x7Fu,
            (w >> 14u) & 0x7Fu,
        };
        float q0 = (float)((w >> 21u) & 0x1Fu) * (1.0f / 31.0f);
        float q1 = (float)((w >> 26u) & 0x1Fu) * (1.0f / 31.0f);
        float q2 = fmaxf(1.0f - q0 - q1, 0.0f);
        float wt[3] = { 0.5f * q0, 0.5f * q1, 0.5f * q2 };

        for (int k = 0; k < 3; ++k) {
            if (wt[k] <= 1.0e-6f) {
                continue;
            }
            bool merged = false;
            for (uint32_t j = 0u; j < n; ++j) {
                if (acc[j].bone == b[k]) {
                    acc[j].wt += wt[k];
                    merged = true;
                    break;
                }
            }
            if (!merged && n < 6u) {
                acc[n++] = (SkinBoneWt){ .bone = b[k], .wt = wt[k] };
            }
        }
    }
    if (n == 0u) {
        return sa;
    }

    // Insertion-sort descending by bone weight and repack top 3 bones renormalized to sum == 1.
    for (uint32_t i = 1u; i < n; ++i) {
        SkinBoneWt key = acc[i];
        uint32_t j = i;
        while (j > 0u && acc[j - 1u].wt < key.wt) {
            acc[j] = acc[j - 1u];
            --j;
        }
        acc[j] = key;
    }

    uint32_t jb[4] = { 0u, 0u, 0u, 0u };
    float    jw[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    uint32_t take  = n < 3u ? n : 3u;
    float    wsum  = 0.0f;
    for (uint32_t i = 0u; i < take; ++i) {
        jb[i] = acc[i].bone;
        jw[i] = acc[i].wt;
        wsum += acc[i].wt;
    }
    if (wsum > 1.0e-6f) {
        float inv = 1.0f / wsum;
        for (uint32_t i = 0u; i < take; ++i) {
            jw[i] *= inv;
        }
    } else {
        jb[0] = acc[0].bone;
        jw[0] = 1.0f;
    }
    return scene_pack_skin3(jb[0], jb[1], jb[2], jw[0], jw[1]);
}

static ScenePbrCorner eval_pn_midpoint(const ScenePbrCorner *a, const ScenePbrCorner *b,
                                       uint32_t pid_a, uint32_t pid_b,
                                       const float pos_a[3], const float pos_b[3],
                                       const float pn_a[3], const float pn_b[3],
                                       bool curved, float curv_strength) {
    // Symmetric canonical ordering (min pid first) guarantees bit-identical position across UV seams!
    const float *pa = pos_a;
    const float *pb = pos_b;
    const float *na = pn_a;
    const float *nb = pn_b;
    if (pid_a > pid_b) {
        pa = pos_b; pb = pos_a;
        na = pn_b;  nb = pn_a;
    }

    float mp[3] = {
        0.5f * (pa[0] + pb[0]),
        0.5f * (pa[1] + pb[1]),
        0.5f * (pa[2] + pb[2]),
    };

    if (curved && curv_strength > 1.0e-5f) {
        float ab[3] = { pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2] };
        float ba[3] = { -ab[0], -ab[1], -ab[2] };
        float da = geom_dot3(ab, na);
        float db = geom_dot3(ba, nb);
        // Exact Vlachos 2001 cubic PN-Triangle / Boubekeur-Alexa Phong midpoint formula:
        // p_mid = 0.5*(pa + pb) + (alpha / 8) * [ ((pa-pb).na)*na + ((pb-pa).nb)*nb ]
        const float k = 0.125f * curv_strength;
        mp[0] += k * (da * na[0] + db * nb[0]);
        mp[1] += k * (da * na[1] + db * nb[1]);
        mp[2] += k * (da * na[2] + db * nb[2]);
    }

    // Vlachos quadratic PN normal evaluation (captures S-curve inflections cleanly).
    float n_lin[3] = { a->nx + b->nx, a->ny + b->ny, a->nz + b->nz };
    float mn[3]    = { n_lin[0], n_lin[1], n_lin[2] };
    if (curved) {
        float e[3] = { pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2] };
        float e2   = geom_dot3(e, e);
        if (e2 > 1.0e-12f) {
            float v_ab = 2.0f * geom_dot3(e, n_lin) / e2;
            float qn[3] = {
                n_lin[0] - v_ab * e[0],
                n_lin[1] - v_ab * e[1],
                n_lin[2] - v_ab * e[2],
            };
            if (geom_norm3(qn) > 1.0e-8f) {
                float nl_copy[3] = { n_lin[0], n_lin[1], n_lin[2] };
                (void)geom_norm3(nl_copy);
                // Guard against inflection overshoot on degenerate sliver triangles.
                // Exact quadratic Bezier midpoint normal: N(0.5) = 0.25*(n_a + n_b) + 0.5*n_110.
                if (geom_dot3(qn, nl_copy) > 0.35f) {
                    mn[0] = 0.25f * (na[0] + nb[0]) + 0.5f * qn[0];
                    mn[1] = 0.25f * (na[1] + nb[1]) + 0.5f * qn[1];
                    mn[2] = 0.25f * (na[2] + nb[2]) + 0.5f * qn[2];
                }
            }
        }
    }
    (void)geom_norm3(mn);

    float mt[3] = { a->tx + b->tx, a->ty + b->ty, a->tz + b->tz };
    float out_t[3];
    geom_orthonormal_tangent(mn, mt, out_t, nullptr);
    float tw = (a->tw + b->tw) < 0.0f ? -1.0f : 1.0f;

    return (ScenePbrCorner){
        .x  = mp[0], .y  = mp[1], .z  = mp[2],
        .nx = mn[0], .ny = mn[1], .nz = mn[2],
        .tx = out_t[0], .ty = out_t[1], .tz = out_t[2], .tw = tw,
        .u  = 0.5f * (a->u + b->u),
        .v  = 0.5f * (a->v + b->v),
        .r  = 0.5f * (a->r + b->r),
        .g  = 0.5f * (a->g + b->g),
        .b  = 0.5f * (a->b + b->b),
        .a  = 0.5f * (a->a + b->a),
    };
}

static float dist2_corners(const ScenePbrCorner *a, const ScenePbrCorner *b) {
    float dx = a->x - b->x;
    float dy = a->y - b->y;
    float dz = a->z - b->z;
    return dx * dx + dy * dy + dz * dz;
}

static int refine_pass_once(const ScenePbrCorner *src_c, const uint32_t *src_sk,
                            uint32_t src_corners, const SceneSmoothSpec *spec,
                            ScenePbrCorner **out_c, uint32_t **out_sk, uint32_t *out_corners) {
    const uint32_t tri_count = src_corners / 3u;
    const uint32_t used      = tri_count * 3u;

    const float crease_deg = (spec != nullptr && spec->crease_angle_deg > 0.0f)
                                 ? spec->crease_angle_deg : 52.0f;
    const float cos_crease = cosf(geom_clampf(crease_deg, 5.0f, 175.0f) * k_geom_deg_to_rad);
    const float min_curv_d = (spec != nullptr && spec->min_curve_deg >= 0.0f)
                                 ? spec->min_curve_deg : 7.0f;
    const float cos_curv   = (min_curv_d <= 0.01f)
                                 ? 2.0f // Split all smooth edges uniformly!
                                 : cosf(geom_clampf(min_curv_d, 0.1f, 89.0f) * k_geom_deg_to_rad);
    const float min_elen   = (spec != nullptr && spec->min_edge_len > 0.0f) ? spec->min_edge_len : 0.0f;
    const float curv_str   = (spec != nullptr && spec->curvature_strength >= 0.0f)
                                 ? geom_clampf(spec->curvature_strength, 0.0f, 1.0f)
                                 : 0.90f;
    const uint32_t max_out_tris = (spec != nullptr && spec->max_output_tris > 0u)
                                      ? spec->max_output_tris : 120000u;

    GeomTopology topo = {0};
    if (geom_topology_build(src_c, used, 0.0f, &topo) != 0) {
        return -1;
    }

    // 1. Compute canonical welded smooth normal per welded position (guarantees 0-crack UV seams!).
    float   (*pos_smooth_n)[3] = calloc(topo.pos_count, sizeof(*pos_smooth_n));
    uint8_t  *pos_has_crease   = calloc(topo.pos_count, sizeof(*pos_has_crease));
    uint8_t  *edge_split       = calloc(topo.edge_count, sizeof(*edge_split));
    uint8_t  *edge_curved      = calloc(topo.edge_count, sizeof(*edge_curved));
    if (pos_smooth_n == nullptr || pos_has_crease == nullptr ||
        edge_split == nullptr || edge_curved == nullptr) {
        free(pos_smooth_n);
        free(pos_has_crease);
        free(edge_split);
        free(edge_curved);
        geom_topology_free(&topo);
        return -1;
    }

    for (uint32_t p = 0u; p < topo.pos_count; ++p) {
        const uint32_t head = topo.pos_tri_head[p];
        const uint32_t cnt  = topo.pos_tri_cnt[p];
        float sum[3] = { 0.0f, 0.0f, 0.0f };
        for (uint32_t i = 0u; i < cnt; ++i) {
            uint32_t cidx = topo.pos_corner_list[head + i];
            uint32_t tid  = cidx / 3u;
            float w = fmaxf(topo.tri_area[tid], 1.0e-10f);
            float cn[3] = { src_c[cidx].nx, src_c[cidx].ny, src_c[cidx].nz };
            if (geom_norm3(cn) <= 1.0e-6f) {
                cn[0] = topo.tri_nrm[tid][0];
                cn[1] = topo.tri_nrm[tid][1];
                cn[2] = topo.tri_nrm[tid][2];
            }
            sum[0] += cn[0] * w;
            sum[1] += cn[1] * w;
            sum[2] += cn[2] * w;
        }
        (void)geom_norm3(sum);
        pos_smooth_n[p][0] = sum[0];
        pos_smooth_n[p][1] = sum[1];
        pos_smooth_n[p][2] = sum[2];

        // Detect if corners meeting at position `p` have a sharp normal split (> crease_deg).
        for (uint32_t i = 0u; i < cnt; ++i) {
            uint32_t cidx = topo.pos_corner_list[head + i];
            float cn[3] = { src_c[cidx].nx, src_c[cidx].ny, src_c[cidx].nz };
            if (geom_norm3(cn) > 1.0e-6f && geom_dot3(cn, sum) < cos_crease) {
                pos_has_crease[p] = 1u;
                break;
            }
        }
    }

    // 2. Classify each undirected welded edge: split iff curved enough & longer than min_edge_len.
    //    Decision depends strictly on undirected welded edge (p0, p1) => 0 T-junctions mathematically!
    const float min_elen2 = min_elen * min_elen;
    uint32_t est_extra_tris = 0u;
    for (uint32_t e = 0u; e < topo.edge_count; ++e) {
        const GeomEdgeRec *er = &topo.edges[e];
        const float *pa = topo.pos_xyz[er->p0];
        const float *pb = topo.pos_xyz[er->p1];
        float dv[3] = { pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2] };
        float len2  = geom_dot3(dv, dv);
        if (len2 <= 1.0e-12f || len2 < min_elen2) {
            continue;
        }

        // Check hard dihedral crease across manifold shared edge.
        bool is_hard_crease = false;
        if (er->use_count == 2u && er->tri1 != UINT32_MAX) {
            if (geom_dot3(topo.tri_nrm[er->tri0], topo.tri_nrm[er->tri1]) < cos_crease) {
                is_hard_crease = true;
            }
        }

        float ndot = geom_dot3(pos_smooth_n[er->p0], pos_smooth_n[er->p1]);
        if (ndot < cos_curv) {
            if (tri_count + est_extra_tris + 2u > max_out_tris) {
                break;
            }
            edge_split[e]  = 1u;
            // Hard creases keep crisp straight edge lines (no rounding across sharp armor joints!).
            edge_curved[e] = (!is_hard_crease &&
                              pos_has_crease[er->p0] == 0u &&
                              pos_has_crease[er->p1] == 0u) ? 1u : 0u;
            est_extra_tris += (er->use_count == 2u) ? 2u : 1u;
        }
    }

    // 3. Count exact output triangles and allocate flat buffers.
    uint32_t total_out_tris = 0u;
    for (uint32_t t = 0u; t < tri_count; ++t) {
        uint32_t s0 = edge_split[topo.tri_edge[t * 3u + 0u]];
        uint32_t s1 = edge_split[topo.tri_edge[t * 3u + 1u]];
        uint32_t s2 = edge_split[topo.tri_edge[t * 3u + 2u]];
        total_out_tris += 1u + s0 + s1 + s2;
    }

    ScenePbrCorner *dst_c  = malloc((size_t)total_out_tris * 3u * sizeof(*dst_c));
    uint32_t       *dst_sk = src_sk != nullptr
                                 ? malloc((size_t)total_out_tris * 3u * sizeof(*dst_sk))
                                 : nullptr;
    if (dst_c == nullptr || (src_sk != nullptr && dst_sk == nullptr)) {
        free(dst_c);
        free(dst_sk);
        free(pos_smooth_n);
        free(pos_has_crease);
        free(edge_split);
        free(edge_curved);
        geom_topology_free(&topo);
        return -1;
    }

    uint32_t w = 0u;
    #define EMIT_TRI(ca, cb, cc, sa, sb, sc) \
        do {                                 \
            dst_c[w + 0u] = (ca);            \
            dst_c[w + 1u] = (cb);            \
            dst_c[w + 2u] = (cc);            \
            if (dst_sk != nullptr) {         \
                dst_sk[w + 0u] = (sa);       \
                dst_sk[w + 1u] = (sb);       \
                dst_sk[w + 2u] = (sc);       \
            }                                \
            w += 3u;                         \
        } while (0)

    // 4. Red-Green T-Junction-Free 1/2/3/4-triangle emission with exact curved PN midpoints.
    for (uint32_t t = 0u; t < tri_count; ++t) {
        const ScenePbrCorner v[3] = {
            src_c[t * 3u + 0u],
            src_c[t * 3u + 1u],
            src_c[t * 3u + 2u],
        };
        const uint32_t sk[3] = {
            src_sk != nullptr ? src_sk[t * 3u + 0u] : 0u,
            src_sk != nullptr ? src_sk[t * 3u + 1u] : 0u,
            src_sk != nullptr ? src_sk[t * 3u + 2u] : 0u,
        };
        const uint32_t pid[3] = {
            topo.corner_pos[t * 3u + 0u],
            topo.corner_pos[t * 3u + 1u],
            topo.corner_pos[t * 3u + 2u],
        };
        const uint32_t e[3] = {
            topo.tri_edge[t * 3u + 0u], // 0 -> 1
            topo.tri_edge[t * 3u + 1u], // 1 -> 2
            topo.tri_edge[t * 3u + 2u], // 2 -> 0
        };
        const uint32_t sp[3] = { edge_split[e[0]], edge_split[e[1]], edge_split[e[2]] };
        const uint32_t mask  = (sp[0] << 0u) | (sp[1] << 1u) | (sp[2] << 2u);

        if (mask == 0u) {
            EMIT_TRI(v[0], v[1], v[2], sk[0], sk[1], sk[2]);
            continue;
        }

        ScenePbrCorner mid[3];
        uint32_t       msk[3] = { 0u, 0u, 0u };
        for (uint32_t k = 0u; k < 3u; ++k) {
            if (sp[k] == 0u) {
                continue;
            }
            uint32_t kn = (k + 1u) % 3u;
            mid[k] = eval_pn_midpoint(&v[k], &v[kn], pid[k], pid[kn],
                                      topo.pos_xyz[pid[k]], topo.pos_xyz[pid[kn]],
                                      pos_smooth_n[pid[k]], pos_smooth_n[pid[kn]],
                                      edge_curved[e[k]] != 0u, curv_str);
            if (dst_sk != nullptr) {
                msk[k] = lerp_skin_packed_half(sk[k], sk[kn]);
            }
        }

        if (mask == 7u) {
            // Red 1 -> 4 subdivision
            EMIT_TRI(v[0],   mid[0], mid[2], sk[0],  msk[0], msk[2]);
            EMIT_TRI(mid[0], v[1],   mid[1], msk[0], sk[1],  msk[1]);
            EMIT_TRI(mid[2], mid[1], v[2],   msk[2], msk[1], sk[2]);
            EMIT_TRI(mid[0], mid[1], mid[2], msk[0], msk[1], msk[2]);
        } else if (mask == 1u || mask == 2u || mask == 4u) {
            // Green 1 -> 2 split on single edge k0
            uint32_t k0 = (mask == 1u) ? 0u : ((mask == 2u) ? 1u : 2u);
            uint32_t k1 = (k0 + 1u) % 3u;
            uint32_t k2 = (k0 + 2u) % 3u;
            EMIT_TRI(v[k0],   mid[k0], v[k2], sk[k0],  msk[k0], sk[k2]);
            EMIT_TRI(mid[k0], v[k1],   v[k2], msk[k0], sk[k1],  sk[k2]);
        } else {
            // Green 1 -> 3 split: identify the single UNSPLIT edge ku (mask is 3, 5, or 6)
            uint32_t ku = (sp[0] == 0u) ? 0u : ((sp[1] == 0u) ? 1u : 2u);
            // Vertex opposite the unsplit edge (ku -> k1) is k2 = (ku + 2) % 3.
            // Split edges are k1 -> k2 (edge k1) and k2 -> ku (edge k2).
            uint32_t k0 = ku;
            uint32_t k1 = (ku + 1u) % 3u;
            uint32_t k2 = (ku + 2u) % 3u;
            // Corner triangle at k2: (mid[k1], v[k2], mid[k2])
            EMIT_TRI(mid[k1], v[k2], mid[k2], msk[k1], sk[k2], msk[k2]);
            // Split remaining quad (v[k0], v[k1], mid[k1], mid[k2]) along shorter diagonal!
            if (dist2_corners(&v[k0], &mid[k1]) <= dist2_corners(&v[k1], &mid[k2])) {
                EMIT_TRI(v[k0], v[k1],   mid[k1], sk[k0], sk[k1],  msk[k1]);
                EMIT_TRI(v[k0], mid[k1], mid[k2], sk[k0], msk[k1], msk[k2]);
            } else {
                EMIT_TRI(v[k0], v[k1],   mid[k2], sk[k0], sk[k1],  msk[k2]);
                EMIT_TRI(v[k1], mid[k1], mid[k2], sk[k1], msk[k1], msk[k2]);
            }
        }
    }
    #undef EMIT_TRI

    free(pos_smooth_n);
    free(pos_has_crease);
    free(edge_split);
    free(edge_curved);
    geom_topology_free(&topo);

    *out_c       = dst_c;
    *out_sk      = dst_sk;
    *out_corners = w;
    return 0;
}

int scene_geom_refine_pn_smooth(const ScenePbrCorner *in_corners,
                                const uint32_t *in_skin,
                                uint32_t in_count,
                                const SceneSmoothSpec *spec,
                                SceneGeomMesh *out) {
    if (out == nullptr) {
        return -1;
    }
    *out = (SceneGeomMesh){0};
    const uint32_t tri_count = in_count / 3u;
    if (in_corners == nullptr || tri_count == 0u) {
        return 0;
    }

    uint32_t iters = (spec != nullptr && spec->iterations > 0u) ? spec->iterations : 1u;
    if (iters > 2u) iters = 2u;

    ScenePbrCorner *cur_c  = nullptr;
    uint32_t       *cur_sk = nullptr;
    uint32_t        cur_n  = tri_count * 3u;

    for (uint32_t it = 0u; it < iters; ++it) {
        const ScenePbrCorner *src_c  = (it == 0u) ? in_corners : cur_c;
        const uint32_t       *src_sk = (it == 0u) ? in_skin    : cur_sk;
        ScenePbrCorner *next_c  = nullptr;
        uint32_t       *next_sk = nullptr;
        uint32_t        next_n  = 0u;
        if (refine_pass_once(src_c, src_sk, cur_n, spec, &next_c, &next_sk, &next_n) != 0) {
            free(cur_c);
            free(cur_sk);
            return -1;
        }
        free(cur_c);
        free(cur_sk);
        cur_c  = next_c;
        cur_sk = next_sk;
        cur_n  = next_n;
    }

    if (spec != nullptr && spec->recompute_normals && cur_c != nullptr && cur_n >= 3u) {
        SceneWeightedNormalSpec wspec = {
            .crease_angle_deg   = spec->crease_angle_deg > 0.0f ? spec->crease_angle_deg : 52.0f,
            .area_power         = spec->normal_area_power >= 0.0f ? spec->normal_area_power : 1.0f,
            .recompute_tangents = true,
        };
        if (scene_geom_compute_weighted_normals(cur_c, cur_n, &wspec) != 0) {
            free(cur_c);
            free(cur_sk);
            return -1;
        }
    }

    out->corners      = cur_c;
    out->skin_packed  = cur_sk;
    out->corner_count = cur_n;
    out->has_uv       = true;
    out->has_tangent  = true;
    geom_compute_bounds(cur_c, cur_n, out->local_min, out->local_max);
    return 0;
}
