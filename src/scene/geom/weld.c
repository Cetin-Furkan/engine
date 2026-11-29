#include "scene/geom/geom_int.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

void scene_geom_free(SceneGeomMesh *mesh) {
    if (mesh == nullptr) {
        return;
    }
    free(mesh->corners);
    free(mesh->skin_packed);
    *mesh = (SceneGeomMesh){0};
}

void geom_topology_free(GeomTopology *topo) {
    if (topo == nullptr) {
        return;
    }
    free(topo->corner_pos);
    free(topo->pos_xyz);
    free(topo->tri_nrm);
    free(topo->tri_area);
    free(topo->pos_tri_head);
    free(topo->pos_tri_cnt);
    free(topo->pos_corner_list);
    free(topo->edges);
    free(topo->tri_edge);
    *topo = (GeomTopology){0};
}

static uint64_t hash_cell3(int64_t ix, int64_t iy, int64_t iz) {
    uint64_t h = 1469598103934665603ull;
    h ^= (uint64_t)ix * 0x9E3779B97F4A7C15ull;
    h *= 1099511628211ull;
    h ^= (uint64_t)iy * 0xBF58476D1CE4E5B9ull;
    h *= 1099511628211ull;
    h ^= (uint64_t)iz * 0x94D049BB133111EBull;
    h *= 1099511628211ull;
    return h ^ (h >> 32u);
}

static uint64_t hash_edge_pair(uint32_t a, uint32_t b) {
    uint64_t key = ((uint64_t)a << 32u) | (uint64_t)b;
    key ^= key >> 33u;
    key *= 0xFF51AFD7ED558CCDull;
    key ^= key >> 33u;
    key *= 0xC4CEB9FE1A85EC53ull;
    return key ^ (key >> 33u);
}

int geom_topology_build(const ScenePbrCorner *corners, uint32_t corner_count,
                        float pos_eps, GeomTopology *out) {
    if (out == nullptr) {
        return -1;
    }
    *out = (GeomTopology){0};
    const uint32_t tri_count = corner_count / 3u;
    if (corners == nullptr || tri_count == 0u) {
        return 0;
    }
    const uint32_t used_corners = tri_count * 3u;
    geom_compute_bounds(corners, used_corners, out->bbox_min, out->bbox_max);
    float dx = out->bbox_max[0] - out->bbox_min[0];
    float dy = out->bbox_max[1] - out->bbox_min[1];
    float dz = out->bbox_max[2] - out->bbox_min[2];
    out->bbox_diag = sqrtf(dx * dx + dy * dy + dz * dz);
    if (out->bbox_diag < 1.0e-6f) {
        out->bbox_diag = 1.0f;
    }

    float eps = pos_eps > 0.0f ? pos_eps : (out->bbox_diag * 1.0e-5f);
    if (eps < 1.0e-6f) {
        eps = 1.0e-6f;
    }
    const float eps2     = eps * eps;
    const float inv_cell = 1.0f / eps;

    // 1. Spatial-hash 3x3x3-neighborhood position welding (guaranteed grid-boundary invariant).
    uint32_t bucket_cap = 64u;
    while (bucket_cap < used_corners * 2u && bucket_cap < (1u << 24u)) {
        bucket_cap <<= 1u;
    }
    const uint32_t bmask = bucket_cap - 1u;

    uint32_t *buckets    = malloc((size_t)bucket_cap * sizeof(*buckets));
    uint32_t *next_pos   = malloc((size_t)used_corners * sizeof(*next_pos));
    uint32_t *corner_pos = malloc((size_t)used_corners * sizeof(*corner_pos));
    float   (*pos_xyz)[3]= malloc((size_t)used_corners * sizeof(*pos_xyz));
    if (buckets == nullptr || next_pos == nullptr || corner_pos == nullptr || pos_xyz == nullptr) {
        free(buckets);
        free(next_pos);
        free(corner_pos);
        free(pos_xyz);
        return -1;
    }
    memset(buckets, 0xFF, (size_t)bucket_cap * sizeof(*buckets));

    uint32_t pos_count = 0u;
    for (uint32_t i = 0u; i < used_corners; ++i) {
        const float px = corners[i].x;
        const float py = corners[i].y;
        const float pz = corners[i].z;
        const int64_t cx = (int64_t)floorf(px * inv_cell);
        const int64_t cy = (int64_t)floorf(py * inv_cell);
        const int64_t cz = (int64_t)floorf(pz * inv_cell);

        uint32_t found = UINT32_MAX;
        float    best_d2 = eps2 + 1.0f;
        for (int ox = -1; ox <= 1; ++ox) {
            for (int oy = -1; oy <= 1; ++oy) {
                for (int oz = -1; oz <= 1; ++oz) {
                    uint32_t b = (uint32_t)hash_cell3(cx + ox, cy + oy, cz + oz) & bmask;
                    for (uint32_t pid = buckets[b]; pid != UINT32_MAX; pid = next_pos[pid]) {
                        float ex = pos_xyz[pid][0] - px;
                        float ey = pos_xyz[pid][1] - py;
                        float ez = pos_xyz[pid][2] - pz;
                        float d2 = ex * ex + ey * ey + ez * ez;
                        if (d2 <= eps2 && d2 < best_d2) {
                            best_d2 = d2;
                            found   = pid;
                        }
                    }
                }
            }
        }
        if (found == UINT32_MAX) {
            found = pos_count++;
            pos_xyz[found][0] = px;
            pos_xyz[found][1] = py;
            pos_xyz[found][2] = pz;
            uint32_t b = (uint32_t)hash_cell3(cx, cy, cz) & bmask;
            next_pos[found] = buckets[b];
            buckets[b]      = found;
        }
        corner_pos[i] = found;
    }
    free(buckets);
    free(next_pos);

    // 2. Per-triangle face normals & areas + CSR corner lists per welded position.
    float   (*tri_nrm)[3]     = malloc((size_t)tri_count * sizeof(*tri_nrm));
    float    *tri_area        = malloc((size_t)tri_count * sizeof(*tri_area));
    uint32_t *pos_tri_head    = calloc(pos_count, sizeof(*pos_tri_head));
    uint32_t *pos_tri_cnt     = calloc(pos_count, sizeof(*pos_tri_cnt));
    uint32_t *pos_corner_list = malloc((size_t)used_corners * sizeof(*pos_corner_list));
    uint32_t *write_cur       = calloc(pos_count, sizeof(*write_cur));
    if (tri_nrm == nullptr || tri_area == nullptr || pos_tri_head == nullptr ||
        pos_tri_cnt == nullptr || pos_corner_list == nullptr || write_cur == nullptr) {
        free(corner_pos);
        free(pos_xyz);
        free(tri_nrm);
        free(tri_area);
        free(pos_tri_head);
        free(pos_tri_cnt);
        free(pos_corner_list);
        free(write_cur);
        return -1;
    }

    for (uint32_t i = 0u; i < used_corners; ++i) {
        pos_tri_cnt[corner_pos[i]]++;
    }
    uint32_t running = 0u;
    for (uint32_t p = 0u; p < pos_count; ++p) {
        pos_tri_head[p] = running;
        write_cur[p]    = running;
        running        += pos_tri_cnt[p];
    }
    for (uint32_t i = 0u; i < used_corners; ++i) {
        uint32_t pid = corner_pos[i];
        pos_corner_list[write_cur[pid]++] = i;
    }
    free(write_cur);

    for (uint32_t t = 0u; t < tri_count; ++t) {
        const float *p0 = pos_xyz[corner_pos[t * 3u + 0u]];
        const float *p1 = pos_xyz[corner_pos[t * 3u + 1u]];
        const float *p2 = pos_xyz[corner_pos[t * 3u + 2u]];
        float e1[3] = { p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2] };
        float e2[3] = { p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2] };
        float cr[3];
        geom_cross3(e1, e2, cr);
        float len = geom_norm3(cr);
        tri_nrm[t][0] = cr[0];
        tri_nrm[t][1] = cr[1];
        tri_nrm[t][2] = cr[2];
        tri_area[t]   = 0.5f * len;
    }

    // 3. Undirected geometric edge adjacency table (open-addressed power-of-two hash).
    uint32_t max_edges = tri_count * 3u;
    uint32_t ehash_cap = 64u;
    while (ehash_cap < max_edges * 2u && ehash_cap < (1u << 25u)) {
        ehash_cap <<= 1u;
    }
    const uint32_t emask = ehash_cap - 1u;
    uint32_t    *ehash    = malloc((size_t)ehash_cap * sizeof(*ehash));
    GeomEdgeRec *edges    = malloc((size_t)max_edges * sizeof(*edges));
    uint32_t    *tri_edge = malloc((size_t)max_edges * sizeof(*tri_edge));
    if (ehash == nullptr || edges == nullptr || tri_edge == nullptr) {
        free(ehash);
        free(edges);
        free(tri_edge);
        free(corner_pos);
        free(pos_xyz);
        free(tri_nrm);
        free(tri_area);
        free(pos_tri_head);
        free(pos_tri_cnt);
        free(pos_corner_list);
        return -1;
    }
    memset(ehash, 0xFF, (size_t)ehash_cap * sizeof(*ehash));

    uint32_t edge_count = 0u;
    for (uint32_t t = 0u; t < tri_count; ++t) {
        uint32_t vp[3] = {
            corner_pos[t * 3u + 0u],
            corner_pos[t * 3u + 1u],
            corner_pos[t * 3u + 2u],
        };
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t a = vp[k];
            uint32_t b = vp[(k + 1u) % 3u];
            if (a > b) {
                uint32_t tmp = a;
                a = b;
                b = tmp;
            }
            uint32_t slot = (uint32_t)hash_edge_pair(a, b) & emask;
            uint32_t eidx = UINT32_MAX;
            while (ehash[slot] != UINT32_MAX) {
                uint32_t cand = ehash[slot];
                if (edges[cand].p0 == a && edges[cand].p1 == b) {
                    eidx = cand;
                    break;
                }
                slot = (slot + 1u) & emask;
            }
            if (eidx == UINT32_MAX) {
                eidx = edge_count++;
                edges[eidx] = (GeomEdgeRec){
                    .p0        = a,
                    .p1        = b,
                    .tri0      = t,
                    .tri1      = UINT32_MAX,
                    .edge0     = (uint8_t)k,
                    .edge1     = 0u,
                    .use_count = 1u,
                };
                ehash[slot] = eidx;
            } else {
                if (edges[eidx].use_count == 1u) {
                    edges[eidx].tri1  = t;
                    edges[eidx].edge1 = (uint8_t)k;
                } else {
                    edges[eidx].tri1 = UINT32_MAX; // Non-manifold (>2 incident tris)
                }
                if (edges[eidx].use_count < 255u) {
                    edges[eidx].use_count++;
                }
            }
            tri_edge[t * 3u + k] = eidx;
        }
    }
    free(ehash);

    out->corner_count    = used_corners;
    out->tri_count       = tri_count;
    out->pos_count       = pos_count;
    out->corner_pos      = corner_pos;
    out->pos_xyz         = pos_xyz;
    out->tri_nrm         = tri_nrm;
    out->tri_area        = tri_area;
    out->pos_tri_head    = pos_tri_head;
    out->pos_tri_cnt     = pos_tri_cnt;
    out->pos_corner_list = pos_corner_list;
    out->edges           = edges;
    out->edge_count      = edge_count;
    out->tri_edge        = tri_edge;
    return 0;
}
