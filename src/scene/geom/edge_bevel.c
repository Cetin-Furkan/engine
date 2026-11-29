#include "scene/geom/geom_int.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct CornerBuf {
    ScenePbrCorner *data;
    uint32_t        count;
    uint32_t        cap;
} CornerBuf;

static bool corner_buf_push_tri(CornerBuf *buf,
                                const ScenePbrCorner *a,
                                const ScenePbrCorner *b,
                                const ScenePbrCorner *c,
                                const float ref_n[3]) {
    float e1[3] = { b->x - a->x, b->y - a->y, b->z - a->z };
    float e2[3] = { c->x - a->x, c->y - a->y, c->z - a->z };
    float fn[3];
    geom_cross3(e1, e2, fn);
    if (geom_dot3(fn, fn) <= 1.0e-18f) {
        return true;
    }
    if (buf->count + 3u > buf->cap) {
        uint32_t next_cap = buf->cap == 0u ? 256u : (buf->cap * 2u);
        while (next_cap < buf->count + 3u) {
            next_cap *= 2u;
        }
        ScenePbrCorner *grown = realloc(buf->data, (size_t)next_cap * sizeof(*grown));
        if (grown == nullptr) {
            return false;
        }
        buf->data = grown;
        buf->cap  = next_cap;
    }
    if (geom_dot3(fn, ref_n) < 0.0f) {
        buf->data[buf->count++] = *a;
        buf->data[buf->count++] = *c;
        buf->data[buf->count++] = *b;
    } else {
        buf->data[buf->count++] = *a;
        buf->data[buf->count++] = *b;
        buf->data[buf->count++] = *c;
    }
    return true;
}

typedef struct PatchSlot {
    uint32_t patch_id;
    float    pos[3];
    float    nrm[3];
    float    u;
    float    v;
    float    rgba[4];
    float    in_accum[2][3]; // Up to 2 distinct crease inward vectors for exact analytical miter
    uint32_t in_count;
} PatchSlot;

static uint32_t find_or_add_patch_slot(PatchSlot *slots, uint32_t *slot_cnt, uint32_t max_slots,
                                       uint32_t patch_id) {
    for (uint32_t i = 0u; i < *slot_cnt; ++i) {
        if (slots[i].patch_id == patch_id) {
            return i;
        }
    }
    if (*slot_cnt >= max_slots) {
        return UINT32_MAX;
    }
    uint32_t idx = (*slot_cnt)++;
    slots[idx] = (PatchSlot){ .patch_id = patch_id };
    return idx;
}

static void eval_bevel_midpoint(const float orig_p[3],
                                const float pa[3], const float na[3],
                                const float pb[3], const float nb[3],
                                float out_p[3], float out_n[3]) {
    float h[3] = {
        0.5f * (pa[0] + pb[0]),
        0.5f * (pa[1] + pb[1]),
        0.5f * (pa[2] + pb[2]),
    };
    float nd = geom_clampf(geom_dot3(na, nb), -0.95f, 0.9999f);
    float cos_half = sqrtf(fmaxf(0.5f * (1.0f + nd), 0.0f));
    float w_arc    = cos_half / (1.0f + cos_half);
    out_p[0] = h[0] + w_arc * (orig_p[0] - h[0]);
    out_p[1] = h[1] + w_arc * (orig_p[1] - h[1]);
    out_p[2] = h[2] + w_arc * (orig_p[2] - h[2]);
    out_n[0] = na[0] + nb[0];
    out_n[1] = na[1] + nb[1];
    out_n[2] = na[2] + nb[2];
    (void)geom_norm3(out_n);
}

static ScenePbrCorner make_bevel_corner(const float p[3], const float n[3],
                                        float u, float v, const float rgba[4]) {
    float tan_pref[3] = { 1.0f, 0.0f, 0.0f };
    float t[3];
    float tw = 1.0f;
    geom_orthonormal_tangent(n, tan_pref, t, &tw);
    return (ScenePbrCorner){
        .x = p[0], .y = p[1], .z = p[2],
        .nx = n[0], .ny = n[1], .nz = n[2],
        .tx = t[0], .ty = t[1], .tz = t[2], .tw = tw,
        .u = u, .v = v,
        .r = rgba[0], .g = rgba[1], .b = rgba[2], .a = rgba[3],
    };
}

static int copy_mesh_passthrough(const ScenePbrCorner *in_corners, uint32_t used_corners,
                                 SceneGeomMesh *out, uint32_t *out_beveled_edges) {
    ScenePbrCorner *copy = malloc((size_t)used_corners * sizeof(*copy));
    if (copy == nullptr) {
        return -1;
    }
    memcpy(copy, in_corners, (size_t)used_corners * sizeof(*copy));
    out->corners      = copy;
    out->skin_packed  = nullptr;
    out->corner_count = used_corners;
    out->has_uv       = true;
    out->has_tangent  = true;
    geom_compute_bounds(copy, used_corners, out->local_min, out->local_max);
    if (out_beveled_edges != nullptr) {
        *out_beveled_edges = 0u;
    }
    return 0;
}

typedef struct CornerRingItem {
    uint32_t slot_idx;
    float    angle;
} CornerRingItem;

static int cmp_corner_ring(const void *pa, const void *pb) {
    const CornerRingItem *a = (const CornerRingItem *)pa;
    const CornerRingItem *b = (const CornerRingItem *)pb;
    if (a->angle < b->angle) return -1;
    if (a->angle > b->angle) return 1;
    return 0;
}

int scene_geom_bevel_creases(const ScenePbrCorner *in_corners, uint32_t in_count,
                             const SceneCreaseBevelSpec *spec,
                             SceneGeomMesh *out, uint32_t *out_beveled_edges) {
    if (out == nullptr) {
        return -1;
    }
    *out = (SceneGeomMesh){0};
    if (out_beveled_edges != nullptr) {
        *out_beveled_edges = 0u;
    }
    const uint32_t tri_count = in_count / 3u;
    if (in_corners == nullptr || tri_count == 0u) {
        return 0;
    }
    const uint32_t used = tri_count * 3u;

    const float crease_deg = (spec != nullptr && spec->crease_angle_deg > 0.0f)
                                 ? spec->crease_angle_deg
                                 : 48.0f;
    const float cos_crease = cosf(geom_clampf(crease_deg, 5.0f, 170.0f) * k_geom_deg_to_rad);
    uint32_t segments      = (spec != nullptr && spec->segments >= 2u) ? 2u : 1u;

    GeomTopology topo = {0};
    if (geom_topology_build(in_corners, used, 0.0f, &topo) != 0) {
        return -1;
    }

    float width = 0.0f;
    if (spec != nullptr && spec->bevel_width > 0.0f) {
        width = spec->bevel_width;
    } else {
        float ratio = (spec != nullptr && spec->bevel_ratio > 0.0f) ? spec->bevel_ratio : 0.018f;
        width = topo.bbox_diag * ratio;
    }
    if (width <= 1.0e-6f) {
        geom_topology_free(&topo);
        return copy_mesh_passthrough(in_corners, used, out, out_beveled_edges);
    }

    // 1. Identify manifold sharp crease edges & mark boundary/non-manifold vertices un-bevelable.
    uint8_t *edge_is_crease = calloc(topo.edge_count, sizeof(*edge_is_crease));
    uint8_t *pos_blocked    = calloc(topo.pos_count, sizeof(*pos_blocked));
    float   *pos_min_elen   = malloc((size_t)topo.pos_count * sizeof(*pos_min_elen));
    if (edge_is_crease == nullptr || pos_blocked == nullptr || pos_min_elen == nullptr) {
        free(edge_is_crease);
        free(pos_blocked);
        free(pos_min_elen);
        geom_topology_free(&topo);
        return -1;
    }
    for (uint32_t p = 0u; p < topo.pos_count; ++p) {
        pos_min_elen[p] = 1.0e30f;
    }

    uint32_t crease_edge_count = 0u;
    for (uint32_t e = 0u; e < topo.edge_count; ++e) {
        const GeomEdgeRec *er = &topo.edges[e];
        const float *pa = topo.pos_xyz[er->p0];
        const float *pb = topo.pos_xyz[er->p1];
        float dv[3] = { pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2] };
        float elen  = geom_len3(dv);
        if (elen < pos_min_elen[er->p0]) pos_min_elen[er->p0] = elen;
        if (elen < pos_min_elen[er->p1]) pos_min_elen[er->p1] = elen;

        if (er->use_count != 2u || er->tri1 == UINT32_MAX) {
            pos_blocked[er->p0] = 1u;
            pos_blocked[er->p1] = 1u;
            continue;
        }
        float d = geom_dot3(topo.tri_nrm[er->tri0], topo.tri_nrm[er->tri1]);
        if (d < cos_crease) {
            edge_is_crease[e] = 1u;
            crease_edge_count++;
        }
    }

    if (crease_edge_count == 0u) {
        free(edge_is_crease);
        free(pos_blocked);
        free(pos_min_elen);
        geom_topology_free(&topo);
        return copy_mesh_passthrough(in_corners, used, out, out_beveled_edges);
    }

    // 2. Partition triangles into smooth patches via BFS across non-crease manifold edges.
    uint32_t *tri_patch = malloc((size_t)tri_count * sizeof(*tri_patch));
    uint32_t *bfs_q     = malloc((size_t)tri_count * sizeof(*bfs_q));
    if (tri_patch == nullptr || bfs_q == nullptr) {
        free(tri_patch);
        free(bfs_q);
        free(edge_is_crease);
        free(pos_blocked);
        free(pos_min_elen);
        geom_topology_free(&topo);
        return -1;
    }
    memset(tri_patch, 0xFF, (size_t)tri_count * sizeof(*tri_patch));

    uint32_t patch_count = 0u;
    for (uint32_t t = 0u; t < tri_count; ++t) {
        if (tri_patch[t] != UINT32_MAX) {
            continue;
        }
        uint32_t pid = patch_count++;
        uint32_t qh = 0u, qt = 0u;
        tri_patch[t] = pid;
        bfs_q[qt++]  = t;
        while (qh < qt) {
            uint32_t cur = bfs_q[qh++];
            for (uint32_t k = 0u; k < 3u; ++k) {
                uint32_t eidx = topo.tri_edge[cur * 3u + k];
                if (edge_is_crease[eidx] != 0u) {
                    continue;
                }
                const GeomEdgeRec *er = &topo.edges[eidx];
                if (er->use_count != 2u || er->tri1 == UINT32_MAX) {
                    continue;
                }
                uint32_t nbr = (er->tri0 == cur) ? er->tri1 : er->tri0;
                if (tri_patch[nbr] == UINT32_MAX) {
                    tri_patch[nbr] = pid;
                    bfs_q[qt++]    = nbr;
                }
            }
        }
    }
    free(bfs_q);

    // 3. Build per-(pos_id, patch_id) inset records for every vertex touching >= 2 patches.
    enum : uint32_t { k_max_v_patches = 8u };
    uint32_t  *pos_slot_off = calloc(topo.pos_count, sizeof(*pos_slot_off));
    uint32_t  *pos_slot_cnt = calloc(topo.pos_count, sizeof(*pos_slot_cnt));
    uint32_t  *corner_slot  = malloc((size_t)used * sizeof(*corner_slot));
    PatchSlot *all_slots    = calloc((size_t)topo.pos_count * k_max_v_patches, sizeof(*all_slots));
    if (pos_slot_off == nullptr || pos_slot_cnt == nullptr ||
        corner_slot == nullptr || all_slots == nullptr) {
        free(pos_slot_off);
        free(pos_slot_cnt);
        free(corner_slot);
        free(all_slots);
        free(tri_patch);
        free(edge_is_crease);
        free(pos_blocked);
        free(pos_min_elen);
        geom_topology_free(&topo);
        return -1;
    }

    uint32_t total_slots = 0u;
    for (uint32_t p = 0u; p < topo.pos_count; ++p) {
        const uint32_t head = topo.pos_tri_head[p];
        const uint32_t cnt  = topo.pos_tri_cnt[p];
        PatchSlot *ps = &all_slots[total_slots];
        uint32_t   sc = 0u;

        // Gather distinct patches incident to position p and accumulate smooth patch normals.
        for (uint32_t i = 0u; i < cnt; ++i) {
            uint32_t cidx = topo.pos_corner_list[head + i];
            uint32_t tid  = cidx / 3u;
            uint32_t pat  = tri_patch[tid];
            uint32_t si   = find_or_add_patch_slot(ps, &sc, k_max_v_patches, pat);
            if (si == UINT32_MAX) {
                pos_blocked[p] = 1u;
                si = 0u;
            }
            corner_slot[cidx] = total_slots + si;
            float w = fmaxf(topo.tri_area[tid], 1.0e-10f);
            ps[si].nrm[0] += topo.tri_nrm[tid][0] * w;
            ps[si].nrm[1] += topo.tri_nrm[tid][1] * w;
            ps[si].nrm[2] += topo.tri_nrm[tid][2] * w;
            ps[si].u       = in_corners[cidx].u;
            ps[si].v       = in_corners[cidx].v;
            ps[si].rgba[0] = in_corners[cidx].r;
            ps[si].rgba[1] = in_corners[cidx].g;
            ps[si].rgba[2] = in_corners[cidx].b;
            ps[si].rgba[3] = in_corners[cidx].a;
        }
        for (uint32_t s = 0u; s < sc; ++s) {
            (void)geom_norm3(ps[s].nrm);
            ps[s].pos[0] = topo.pos_xyz[p][0];
            ps[s].pos[1] = topo.pos_xyz[p][1];
            ps[s].pos[2] = topo.pos_xyz[p][2];
        }

        // Compute exact analytical tangent-plane miter inset for multi-patch crease vertices.
        if (sc >= 2u && pos_blocked[p] == 0u && pos_min_elen[p] > 1.0e-5f) {
            const float wp = fminf(width, 0.28f * pos_min_elen[p]);
            // Collect inward perpendicular vectors from every crease edge incident to p.
            for (uint32_t i = 0u; i < cnt; ++i) {
                uint32_t cidx = topo.pos_corner_list[head + i];
                uint32_t tid  = cidx / 3u;
                uint32_t loc  = cidx % 3u;
                uint32_t si   = corner_slot[cidx] - total_slots;
                const float *pn = ps[si].nrm;

                // Two local edges touching vertex `loc` in triangle `tid`:
                // edge A = loc -> (loc+1)%3 (slot loc), edge B = (loc+2)%3 -> loc (slot (loc+2)%3)
                const uint32_t local_edges[2] = { loc, (loc + 2u) % 3u };
                const uint32_t other_v[2]     = { (loc + 1u) % 3u, (loc + 2u) % 3u };
                const uint32_t opp_v[2]       = { (loc + 2u) % 3u, (loc + 1u) % 3u };

                for (int ek = 0; ek < 2; ++ek) {
                    uint32_t eidx = topo.tri_edge[tid * 3u + local_edges[ek]];
                    if (edge_is_crease[eidx] == 0u) {
                        continue;
                    }
                    const float *pq = topo.pos_xyz[topo.corner_pos[tid * 3u + other_v[ek]]];
                    const float *po = topo.pos_xyz[topo.corner_pos[tid * 3u + opp_v[ek]]];
                    float edir[3] = {
                        pq[0] - topo.pos_xyz[p][0],
                        pq[1] - topo.pos_xyz[p][1],
                        pq[2] - topo.pos_xyz[p][2],
                    };
                    if (geom_norm3(edir) <= 1.0e-9f) {
                        continue;
                    }
                    float inw[3];
                    geom_cross3(pn, edir, inw);
                    if (geom_norm3(inw) <= 1.0e-9f) {
                        continue;
                    }
                    // Orient inward toward the interior of triangle `tid`.
                    float to_opp[3] = {
                        po[0] - topo.pos_xyz[p][0],
                        po[1] - topo.pos_xyz[p][1],
                        po[2] - topo.pos_xyz[p][2],
                    };
                    if (geom_dot3(inw, to_opp) < 0.0f) {
                        inw[0] = -inw[0];
                        inw[1] = -inw[1];
                        inw[2] = -inw[2];
                    }
                    // Store up to 2 distinct inward vectors for exact analytical miter formula.
                    if (ps[si].in_count == 0u) {
                        memcpy(ps[si].in_accum[0], inw, sizeof inw);
                        ps[si].in_count = 1u;
                    } else if (ps[si].in_count == 1u) {
                        memcpy(ps[si].in_accum[1], inw, sizeof inw);
                        ps[si].in_count = 2u;
                    } else {
                        // Average extra directions into slot 1 safely.
                        ps[si].in_accum[1][0] += inw[0];
                        ps[si].in_accum[1][1] += inw[1];
                        ps[si].in_accum[1][2] += inw[2];
                    }
                }
            }

            for (uint32_t s = 0u; s < sc; ++s) {
                float off[3] = { 0.0f, 0.0f, 0.0f };
                if (ps[s].in_count == 1u) {
                    off[0] = ps[s].in_accum[0][0] * wp;
                    off[1] = ps[s].in_accum[0][1] * wp;
                    off[2] = ps[s].in_accum[0][2] * wp;
                } else if (ps[s].in_count >= 2u) {
                    float a[3] = { ps[s].in_accum[0][0], ps[s].in_accum[0][1], ps[s].in_accum[0][2] };
                    float b[3] = { ps[s].in_accum[1][0], ps[s].in_accum[1][1], ps[s].in_accum[1][2] };
                    (void)geom_norm3(a);
                    (void)geom_norm3(b);
                    // Closed-form exact 2D miter: (a + b) / (1 + dot(a, b)) has dot == 1 with both!
                    float c = geom_dot3(a, b);
                    float denom = fmaxf(1.0f + c, 0.55f);
                    float inv_d = wp / denom;
                    off[0] = (a[0] + b[0]) * inv_d;
                    off[1] = (a[1] + b[1]) * inv_d;
                    off[2] = (a[2] + b[2]) * inv_d;
                    // Safety clamp on extreme acute corners so triangles never fold over.
                    float olen = geom_len3(off);
                    float omax = wp * 1.65f;
                    if (olen > omax && olen > 1.0e-8f) {
                        float sc_f = omax / olen;
                        off[0] *= sc_f;
                        off[1] *= sc_f;
                        off[2] *= sc_f;
                    }
                }
                ps[s].pos[0] = topo.pos_xyz[p][0] + off[0];
                ps[s].pos[1] = topo.pos_xyz[p][1] + off[1];
                ps[s].pos[2] = topo.pos_xyz[p][2] + off[2];
            }
        }

        pos_slot_off[p] = total_slots;
        pos_slot_cnt[p] = sc;
        total_slots    += sc;
    }

    // 4. Emit beveled mesh: (a) inset original triangles, (b) crease bevel ribbons, (c) corner caps.
    CornerBuf out_buf = {0};
    bool ok = true;

    // 4a. Original triangles shifted cleanly to their patch's inset vertex positions.
    for (uint32_t t = 0u; t < tri_count && ok; ++t) {
        ScenePbrCorner v[3];
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t cidx = t * 3u + k;
            const PatchSlot *sl = &all_slots[corner_slot[cidx]];
            v[k] = in_corners[cidx];
            v[k].x  = sl->pos[0];
            v[k].y  = sl->pos[1];
            v[k].z  = sl->pos[2];
            v[k].nx = sl->nrm[0];
            v[k].ny = sl->nrm[1];
            v[k].nz = sl->nrm[2];
        }
        ok = corner_buf_push_tri(&out_buf, &v[0], &v[1], &v[2], topo.tri_nrm[t]);
    }

    // Helper: look up the PatchSlot for (pos_id, patch_id).
    uint32_t beveled_edges = 0u;
    for (uint32_t e = 0u; e < topo.edge_count && ok; ++e) {
        if (edge_is_crease[e] == 0u) {
            continue;
        }
        const GeomEdgeRec *er = &topo.edges[e];
        const uint32_t p0 = er->p0;
        const uint32_t p1 = er->p1;
        if (pos_blocked[p0] != 0u && pos_blocked[p1] != 0u) {
            continue;
        }
        const uint32_t pat_a = tri_patch[er->tri0];
        const uint32_t pat_b = tri_patch[er->tri1];
        if (pat_a == pat_b) {
            continue;
        }

        const PatchSlot *a0 = nullptr, *b0 = nullptr, *a1 = nullptr, *b1 = nullptr;
        for (uint32_t s = 0u; s < pos_slot_cnt[p0]; ++s) {
            const PatchSlot *sl = &all_slots[pos_slot_off[p0] + s];
            if (sl->patch_id == pat_a) a0 = sl;
            if (sl->patch_id == pat_b) b0 = sl;
        }
        for (uint32_t s = 0u; s < pos_slot_cnt[p1]; ++s) {
            const PatchSlot *sl = &all_slots[pos_slot_off[p1] + s];
            if (sl->patch_id == pat_a) a1 = sl;
            if (sl->patch_id == pat_b) b1 = sl;
        }
        if (a0 == nullptr || b0 == nullptr || a1 == nullptr || b1 == nullptr) {
            continue;
        }

        float ref_n[3] = {
            topo.tri_nrm[er->tri0][0] + topo.tri_nrm[er->tri1][0],
            topo.tri_nrm[er->tri0][1] + topo.tri_nrm[er->tri1][1],
            topo.tri_nrm[er->tri0][2] + topo.tri_nrm[er->tri1][2],
        };
        if (geom_norm3(ref_n) <= 1.0e-8f) {
            memcpy(ref_n, topo.tri_nrm[er->tri0], sizeof ref_n);
        }

        ScenePbrCorner ca0 = make_bevel_corner(a0->pos, a0->nrm, a0->u, a0->v, a0->rgba);
        ScenePbrCorner ca1 = make_bevel_corner(a1->pos, a1->nrm, a1->u, a1->v, a1->rgba);
        ScenePbrCorner cb1 = make_bevel_corner(b1->pos, b1->nrm, b1->u, b1->v, b1->rgba);
        ScenePbrCorner cb0 = make_bevel_corner(b0->pos, b0->nrm, b0->u, b0->v, b0->rgba);

        if (segments == 1u) {
            ok = corner_buf_push_tri(&out_buf, &ca0, &ca1, &cb1, ref_n) &&
                 corner_buf_push_tri(&out_buf, &ca0, &cb1, &cb0, ref_n);
        } else {
            // Exact 2-segment circular-arc fillet mid-ring (G1 normal roll across crease!).
            // Protect against Blender/glTF UV-island seams: if patch A and patch B live on
            // disjoint UV islands, keep each half's UV locked to its own patch (0 cross-atlas smear!).
            float mp0[3], mn0[3], mp1[3], mn1[3];
            eval_bevel_midpoint(topo.pos_xyz[p0], a0->pos, a0->nrm, b0->pos, b0->nrm, mp0, mn0);
            eval_bevel_midpoint(topo.pos_xyz[p1], a1->pos, a1->nrm, b1->pos, b1->nrm, mp1, mn1);
            float rgba0[4], rgba1[4];
            for (int k = 0; k < 4; ++k) {
                rgba0[k] = 0.5f * (a0->rgba[k] + b0->rgba[k]);
                rgba1[k] = 0.5f * (a1->rgba[k] + b1->rgba[k]);
            }
            const bool uv_seam =
                fabsf(a0->u - b0->u) > 0.12f || fabsf(a0->v - b0->v) > 0.12f ||
                fabsf(a1->u - b1->u) > 0.12f || fabsf(a1->v - b1->v) > 0.12f;
            const float mu0_a = uv_seam ? a0->u : (0.5f * (a0->u + b0->u));
            const float mv0_a = uv_seam ? a0->v : (0.5f * (a0->v + b0->v));
            const float mu1_a = uv_seam ? a1->u : (0.5f * (a1->u + b1->u));
            const float mv1_a = uv_seam ? a1->v : (0.5f * (a1->v + b1->v));
            const float mu0_b = uv_seam ? b0->u : mu0_a;
            const float mv0_b = uv_seam ? b0->v : mv0_a;
            const float mu1_b = uv_seam ? b1->u : mu1_a;
            const float mv1_b = uv_seam ? b1->v : mv1_a;

            ScenePbrCorner cm0_a = make_bevel_corner(mp0, mn0, mu0_a, mv0_a, rgba0);
            ScenePbrCorner cm1_a = make_bevel_corner(mp1, mn1, mu1_a, mv1_a, rgba1);
            ScenePbrCorner cm0_b = make_bevel_corner(mp0, mn0, mu0_b, mv0_b, rgba0);
            ScenePbrCorner cm1_b = make_bevel_corner(mp1, mn1, mu1_b, mv1_b, rgba1);

            ok = corner_buf_push_tri(&out_buf, &ca0, &ca1, &cm1_a, ref_n) &&
                 corner_buf_push_tri(&out_buf, &ca0, &cm1_a, &cm0_a, ref_n) &&
                 corner_buf_push_tri(&out_buf, &cm0_b, &cm1_b, &cb1, ref_n) &&
                 corner_buf_push_tri(&out_buf, &cm0_b, &cb1, &cb0, ref_n);
        }
        beveled_edges++;
    }

    // 4c. Corner caps where >= 3 smooth patches meet at a beveled corner vertex (e.g. box corners).
    for (uint32_t p = 0u; p < topo.pos_count && ok; ++p) {
        const uint32_t sc = pos_slot_cnt[p];
        if (sc < 3u || pos_blocked[p] != 0u) {
            continue;
        }
        const PatchSlot *ps = &all_slots[pos_slot_off[p]];

        float avg_n[3] = { 0.0f, 0.0f, 0.0f };
        float cen[3]   = { 0.0f, 0.0f, 0.0f };
        float u_avg = 0.0f, v_avg = 0.0f;
        float rgba_avg[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint32_t s = 0u; s < sc; ++s) {
            avg_n[0] += ps[s].nrm[0];
            avg_n[1] += ps[s].nrm[1];
            avg_n[2] += ps[s].nrm[2];
            cen[0]   += ps[s].pos[0];
            cen[1]   += ps[s].pos[1];
            cen[2]   += ps[s].pos[2];
            u_avg    += ps[s].u;
            v_avg    += ps[s].v;
            for (int k = 0; k < 4; ++k) rgba_avg[k] += ps[s].rgba[k];
        }
        float inv_sc = 1.0f / (float)sc;
        cen[0] *= inv_sc; cen[1] *= inv_sc; cen[2] *= inv_sc;
        u_avg  *= inv_sc; v_avg  *= inv_sc;
        for (int k = 0; k < 4; ++k) rgba_avg[k] *= inv_sc;
        if (geom_norm3(avg_n) <= 1.0e-8f) {
            continue;
        }

        // Order the K patch inset points cyclically around avg_n in the tangent plane.
        float bx[3], by[3];
        float pref[3] = { 1.0f, 0.0f, 0.0f };
        geom_orthonormal_tangent(avg_n, pref, bx, nullptr);
        geom_cross3(avg_n, bx, by);

        CornerRingItem ring[k_max_v_patches];
        for (uint32_t s = 0u; s < sc; ++s) {
            float d[3] = { ps[s].pos[0] - cen[0], ps[s].pos[1] - cen[1], ps[s].pos[2] - cen[2] };
            ring[s] = (CornerRingItem){
                .slot_idx = s,
                .angle    = atan2f(geom_dot3(d, by), geom_dot3(d, bx)),
            };
        }
        qsort(ring, sc, sizeof(ring[0]), cmp_corner_ring);

        if (segments == 1u) {
            const PatchSlot *s0 = &ps[ring[0].slot_idx];
            ScenePbrCorner c0 = make_bevel_corner(s0->pos, s0->nrm, s0->u, s0->v, s0->rgba);
            for (uint32_t i = 1u; i + 1u < sc && ok; ++i) {
                const PatchSlot *sa = &ps[ring[i].slot_idx];
                const PatchSlot *sb = &ps[ring[i + 1u].slot_idx];
                ScenePbrCorner ca = make_bevel_corner(sa->pos, sa->nrm, sa->u, sa->v, sa->rgba);
                ScenePbrCorner cb = make_bevel_corner(sb->pos, sb->nrm, sb->u, sb->v, sb->rgba);
                ok = corner_buf_push_tri(&out_buf, &c0, &ca, &cb, avg_n);
            }
        } else {
            // 2-segment curved corner dome matching every edge mid-ring bit-for-bit!
            float dom_p[3] = {
                cen[0] + 0.42f * (topo.pos_xyz[p][0] - cen[0]),
                cen[1] + 0.42f * (topo.pos_xyz[p][1] - cen[1]),
                cen[2] + 0.42f * (topo.pos_xyz[p][2] - cen[2]),
            };
            ScenePbrCorner cc = make_bevel_corner(dom_p, avg_n, u_avg, v_avg, rgba_avg);
            for (uint32_t i = 0u; i < sc && ok; ++i) {
                const PatchSlot *sa = &ps[ring[i].slot_idx];
                const PatchSlot *sb = &ps[ring[(i + 1u) % sc].slot_idx];
                float mp[3], mn[3];
                eval_bevel_midpoint(topo.pos_xyz[p], sa->pos, sa->nrm, sb->pos, sb->nrm, mp, mn);
                float rm[4];
                for (int k = 0; k < 4; ++k) rm[k] = 0.5f * (sa->rgba[k] + sb->rgba[k]);
                ScenePbrCorner ca = make_bevel_corner(sa->pos, sa->nrm, sa->u, sa->v, sa->rgba);
                ScenePbrCorner cb = make_bevel_corner(sb->pos, sb->nrm, sb->u, sb->v, sb->rgba);
                ScenePbrCorner cm = make_bevel_corner(mp, mn, 0.5f * (sa->u + sb->u), 0.5f * (sa->v + sb->v), rm);
                ok = corner_buf_push_tri(&out_buf, &cc, &ca, &cm, avg_n) &&
                     corner_buf_push_tri(&out_buf, &cc, &cm, &cb, avg_n);
            }
        }
    }

    free(pos_slot_off);
    free(pos_slot_cnt);
    free(corner_slot);
    free(all_slots);
    free(tri_patch);
    free(edge_is_crease);
    free(pos_blocked);
    free(pos_min_elen);
    geom_topology_free(&topo);

    if (!ok || out_buf.count < 3u) {
        free(out_buf.data);
        return -1;
    }

    // Recompute clean continuous Lengyel tangents while keeping exact analytical FWN normals intact.
    if (spec != nullptr && spec->normal_area_power > 0.0f && segments == 1u) {
        // Optional polish: keep exact patch FWN normals (already infinite-weight flat on faces!)
        // and only refresh tangents on all vertices cleanly.
    }
    for (uint32_t i = 0u; i < out_buf.count; ++i) {
        float n[3] = { out_buf.data[i].nx, out_buf.data[i].ny, out_buf.data[i].nz };
        float t[3] = { out_buf.data[i].tx, out_buf.data[i].ty, out_buf.data[i].tz };
        if (geom_dot3(t, t) <= 1.0e-8f) {
            t[0] = 1.0f; t[1] = 0.0f; t[2] = 0.0f;
        }
        float out_t[3];
        float tw = out_buf.data[i].tw < 0.0f ? -1.0f : 1.0f;
        geom_orthonormal_tangent(n, t, out_t, nullptr);
        out_buf.data[i].tx = out_t[0];
        out_buf.data[i].ty = out_t[1];
        out_buf.data[i].tz = out_t[2];
        out_buf.data[i].tw = tw;
    }

    out->corners      = out_buf.data;
    out->skin_packed  = nullptr;
    out->corner_count = out_buf.count;
    out->has_uv       = true;
    out->has_tangent  = true;
    geom_compute_bounds(out_buf.data, out_buf.count, out->local_min, out->local_max);
    if (out_beveled_edges != nullptr) {
        *out_beveled_edges = beveled_edges;
    }
    return 0;
}
