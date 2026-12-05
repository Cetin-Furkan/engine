#include "scene/mesh_stream.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

// ============================================================================
// Engine v0.3.4: Optimal 7x7 Grid-Aligned Meshlet Builder, .hpack Archive
// Integrity Helpers, Exact Camera Visibility/LOD Scorer, and Timeline-Guarded
// Bounded LRU VRAM Cache
// ============================================================================

uint32_t hpack_fnv1a_32(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t h = 2166136261u;
    if (p == nullptr) {
        return h;
    }
    for (size_t i = 0u; i < len; ++i) {
        h ^= (uint32_t)p[i];
        h *= 16777619u;
    }
    return h;
}

uint64_t hpack_fnv1a_64(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ull;
    if (p == nullptr) {
        return h;
    }
    for (size_t i = 0u; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ull;
    }
    return h;
}

uint32_t hpack_payload_bytes(uint32_t ml_cnt, uint32_t vx_cnt, uint32_t tr_cnt) {
    return ml_cnt * (uint32_t)sizeof(SceneMeshlet) +
           vx_cnt * (uint32_t)sizeof(ScenePackedVertex) +
           tr_cnt * (uint32_t)sizeof(uint32_t);
}

bool hpack_validate_header(const HpackHeader *hdr,
                           uint64_t expected_recipe_hash,
                           uint64_t actual_file_bytes) {
    if (hdr == nullptr) {
        return false;
    }
    if (hdr->magic != K_HPACK_MAGIC || hdr->version != K_HPACK_VERSION) {
        return false;
    }
    if (hdr->patch_count == 0u || hdr->patch_count > K_HPACK_MAX_PATCHES ||
        hdr->part_count == 0u) {
        return false;
    }
    if (expected_recipe_hash != 0ull && hdr->content_hash != expected_recipe_hash) {
        return false;
    }
    if (actual_file_bytes != 0ull && hdr->file_bytes != actual_file_bytes) {
        return false;
    }
    if (hdr->toc_offset < sizeof(HpackHeader) ||
        hdr->toc_offset + (uint64_t)hdr->patch_count * sizeof(HpackPatchEntry) > hdr->file_bytes) {
        return false;
    }
    if (hdr->max_lod2_meshlets == 0u || hdr->max_lod2_verts == 0u ||
        hdr->max_lod2_tris == 0u || hdr->max_lod2_payload_bytes == 0u) {
        return false;
    }
    return true;
}

static bool tri_face_normal_p(const float p0[3], const float p1[3], const float p2[3],
                              float out_n[3]) {
    const float e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
    const float e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
    const float cx = e1y * e2z - e1z * e2y;
    const float cy = e1z * e2x - e1x * e2z;
    const float cz = e1x * e2y - e1y * e2x;
    const float l2 = cx * cx + cy * cy + cz * cz;
    if (l2 <= 1.0e-18f) {
        out_n[0] = 0.0f;
        out_n[1] = 0.0f;
        out_n[2] = 1.0f;
        return false;
    }
    const float inv = 1.0f / sqrtf(l2);
    out_n[0] = cx * inv;
    out_n[1] = cy * inv;
    out_n[2] = cz * inv;
    return true;
}

static void finalize_indexed_meshlet(const ScenePbrCorner *verts,
                                     const uint32_t *skin_packed,
                                     const uint32_t *local_gverts, uint32_t vc,
                                     const uint32_t *local_tris, uint32_t tc,
                                     uint32_t meshlet_flags, bool has_uv, bool has_tangent,
                                     SceneMeshlet *out_ml,
                                     ScenePackedVertex *out_vx,
                                     uint32_t *out_tr,
                                     uint32_t v_base, uint32_t t_base) {
    float bmin[3] = {  1.0e30f,  1.0e30f,  1.0e30f };
    float bmax[3] = { -1.0e30f, -1.0e30f, -1.0e30f };
    for (uint32_t k = 0u; k < vc; ++k) {
        const ScenePbrCorner *c = &verts[local_gverts[k]];
        if (c->x < bmin[0]) bmin[0] = c->x;
        if (c->y < bmin[1]) bmin[1] = c->y;
        if (c->z < bmin[2]) bmin[2] = c->z;
        if (c->x > bmax[0]) bmax[0] = c->x;
        if (c->y > bmax[1]) bmax[1] = c->y;
        if (c->z > bmax[2]) bmax[2] = c->z;
    }
    const float scale[3] = {
        fmaxf(bmax[0] - bmin[0], 1.0e-6f),
        fmaxf(bmax[1] - bmin[1], 1.0e-6f),
        fmaxf(bmax[2] - bmin[2], 1.0e-6f),
    };

    float deq[K_SCENE_MESHLET_MAX_VERTS][3];
    for (uint32_t k = 0u; k < vc; ++k) {
        const uint32_t gv = local_gverts[k];
        const ScenePbrCorner *c = &verts[gv];
        const float pos[3] = { c->x, c->y, c->z };
        uint16_t qpos[3] = {0};
        scene_quantize_pos16(pos, bmin, scale, qpos);
        scene_dequantize_pos16(qpos, bmin, scale, deq[k]);

        int16_t oct_n[2] = {0};
        scene_oct_encode_snorm16(c->nx, c->ny, c->nz, oct_n);
        int16_t  oct_t[2] = {0};
        uint16_t tflags   = has_uv ? SCENE_VERT_FLAG_HAS_UV : 0u;
        if (has_tangent) {
            const float tl2 = c->tx * c->tx + c->ty * c->ty + c->tz * c->tz;
            if (tl2 > 1.0e-8f) {
                scene_oct_encode_snorm16(c->tx, c->ty, c->tz, oct_t);
                tflags |= SCENE_VERT_FLAG_HAS_TANGENT;
                if (c->tw < 0.0f) {
                    tflags |= SCENE_VERT_FLAG_TAN_NEG_SIGN;
                }
            }
        }
        out_vx[k] = (ScenePackedVertex){
            .px        = qpos[0],
            .py        = qpos[1],
            .pz        = qpos[2],
            .tan_flags = tflags,
            .oct_nx    = oct_n[0],
            .oct_ny    = oct_n[1],
            .oct_tx    = oct_t[0],
            .oct_ty    = oct_t[1],
            .u         = has_uv ? c->u : 0.0f,
            .v         = has_uv ? c->v : 0.0f,
            .rgba8     = scene_pack_rgba8(c->r, c->g, c->b, c->a),
            .pad0      = skin_packed != nullptr ? skin_packed[gv] : 0u,
        };
    }

    float  fn_buf[K_SCENE_MESHLET_MAX_TRIS][3];
    double avg_n[3] = { 0.0, 0.0, 0.0 };
    uint32_t valid_n = 0u;
    for (uint32_t t = 0u; t < tc; ++t) {
        const uint32_t pt = local_tris[t];
        out_tr[t] = pt;
        const uint32_t i0 =  pt         & 0xFFu;
        const uint32_t i1 = (pt >>  8u) & 0xFFu;
        const uint32_t i2 = (pt >> 16u) & 0xFFu;
        float fn[3];
        if (tri_face_normal_p(deq[i0], deq[i1], deq[i2], fn)) {
            fn_buf[valid_n][0] = fn[0];
            fn_buf[valid_n][1] = fn[1];
            fn_buf[valid_n][2] = fn[2];
            avg_n[0] += (double)fn[0];
            avg_n[1] += (double)fn[1];
            avg_n[2] += (double)fn[2];
            valid_n++;
        }
    }

    float cx = 0.0f, cy = 0.0f, cz = 0.0f;
    const float inv_vc = 1.0f / (float)vc;
    for (uint32_t k = 0u; k < vc; ++k) {
        cx += deq[k][0];
        cy += deq[k][1];
        cz += deq[k][2];
    }
    cx *= inv_vc; cy *= inv_vc; cz *= inv_vc;
    float max_r2 = 0.0f;
    for (uint32_t k = 0u; k < vc; ++k) {
        const float dx = deq[k][0] - cx;
        const float dy = deq[k][1] - cy;
        const float dz = deq[k][2] - cz;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > max_r2) max_r2 = d2;
    }

    int16_t cone_oct[2] = { 0, 0 };
    int16_t cone_cut    = -32768;
    const double alen = sqrt(avg_n[0] * avg_n[0] + avg_n[1] * avg_n[1] + avg_n[2] * avg_n[2]);
    if (alen > 1.0e-6 && valid_n > 0u) {
        const float ax = (float)(avg_n[0] / alen);
        const float ay = (float)(avg_n[1] / alen);
        const float az = (float)(avg_n[2] / alen);
        scene_oct_encode_snorm16(ax, ay, az, cone_oct);
        float dec_axis[3];
        scene_oct_decode_snorm16(cone_oct, dec_axis);
        float min_dot = 1.0f;
        for (uint32_t t = 0u; t < valid_n; ++t) {
            const float d = fn_buf[t][0] * dec_axis[0] +
                            fn_buf[t][1] * dec_axis[1] +
                            fn_buf[t][2] * dec_axis[2];
            if (d < min_dot) min_dot = d;
        }
        if (min_dot > 0.08f) {
            const float sin_a = sqrtf(fmaxf(0.0f, 1.0f - min_dot * min_dot));
            const float cut   = -(sin_a + 0.015f);
            if (cut > -0.999f) {
                int32_t q = (int32_t)lroundf(cut * 32767.0f);
                if (q < -32767) q = -32767;
                if (q >  32767) q =  32767;
                cone_cut = (int16_t)q;
            }
        }
    }

    uint32_t final_flags = meshlet_flags;
    if (skin_packed != nullptr && vc > 0u) {
        uint8_t  bone_votes[128] = {0};
        uint32_t best_bone = 0u;
        uint32_t best_cnt  = 0u;
        for (uint32_t k = 0u; k < vc; ++k) {
            uint32_t b = skin_packed[local_gverts[k]] & 0x7Fu;
            uint32_t cnt = ++bone_votes[b];
            if (cnt > best_cnt) {
                best_cnt  = cnt;
                best_bone = b;
            }
        }
        final_flags = (meshlet_flags & ~0x7Fu) | (best_bone & 0x7Fu);
    }

    *out_ml = (SceneMeshlet){
        .origin          = { bmin[0], bmin[1], bmin[2] },
        .vert_offset     = v_base,
        .scale           = { scale[0], scale[1], scale[2] },
        .tri_offset      = t_base,
        .center          = { cx, cy, cz },
        .radius          = sqrtf(max_r2) + 1.0e-4f,
        .cone_axis_oct   = { cone_oct[0], cone_oct[1] },
        .cone_cutoff_s16 = cone_cut,
        .vert_count      = (uint8_t)vc,
        .tri_count       = (uint8_t)tc,
        .mesh_id         = 0u,
        .flags           = final_flags,
    };
}

int scene_build_meshlets_indexed_skinned_pbr(
    const ScenePbrCorner *verts, const uint32_t *skin_packed, uint32_t vert_count,
    const uint32_t *indices, uint32_t index_count,
    uint32_t meshlet_flags, bool has_uv, bool has_tangent,
    SceneMeshletBuild *out_build) {
    if (out_build == nullptr) {
        return -1;
    }
    *out_build = (SceneMeshletBuild){0};
    const uint32_t tri_total = index_count / 3u;
    if (verts == nullptr || indices == nullptr || vert_count == 0u || tri_total == 0u) {
        return 0;
    }

    uint32_t ml_cap = (tri_total + 31u) / 32u + 8u;
    uint32_t vx_cap = ml_cap * K_SCENE_MESHLET_MAX_VERTS;
    uint32_t tr_cap = tri_total;

    SceneMeshlet      *meshlets  = aligned_alloc(alignof(SceneMeshlet),
                                                 (size_t)ml_cap * sizeof(*meshlets));
    ScenePackedVertex *vertices  = malloc((size_t)vx_cap * sizeof(*vertices));
    uint32_t          *triangles = malloc((size_t)tr_cap * sizeof(*triangles));
    uint32_t          *v_epoch   = calloc(vert_count, sizeof(*v_epoch));
    uint8_t           *v_local   = calloc(vert_count, sizeof(*v_local));
    if (meshlets == nullptr || vertices == nullptr || triangles == nullptr ||
        v_epoch == nullptr || v_local == nullptr) {
        free(meshlets); free(vertices); free(triangles); free(v_epoch); free(v_local);
        return -1;
    }

    uint32_t ml_out = 0u, vx_out = 0u, tr_out = 0u;
    uint32_t cur_gverts[K_SCENE_MESHLET_MAX_VERTS];
    uint32_t cur_tris[K_SCENE_MESHLET_MAX_TRIS];
    uint32_t cur_vc = 0u, cur_tc = 0u;
    uint32_t epoch  = 1u;

    for (uint32_t t = 0u; t < tri_total; ++t) {
        const uint32_t g0 = indices[t * 3u + 0u];
        const uint32_t g1 = indices[t * 3u + 1u];
        const uint32_t g2 = indices[t * 3u + 2u];
        if (g0 >= vert_count || g1 >= vert_count || g2 >= vert_count ||
            g0 == g1 || g1 == g2 || g2 == g0) {
            continue;
        }
        uint32_t add = 0u;
        if (v_epoch[g0] != epoch) add++;
        if (v_epoch[g1] != epoch && g1 != g0) add++;
        if (v_epoch[g2] != epoch && g2 != g0 && g2 != g1) add++;

        if (cur_tc > 0u &&
            (cur_tc >= K_SCENE_MESHLET_MAX_TRIS || cur_vc + add > K_SCENE_MESHLET_MAX_VERTS)) {
            if (ml_out >= ml_cap) {
                uint32_t old_cap = ml_cap;
                ml_cap *= 2u;
                SceneMeshlet *nm = aligned_alloc(alignof(SceneMeshlet),
                                                 (size_t)ml_cap * sizeof(*meshlets));
                if (nm == nullptr) {
                    free(meshlets); free(vertices); free(triangles); free(v_epoch); free(v_local);
                    return -1;
                }
                memcpy(nm, meshlets, (size_t)old_cap * sizeof(*meshlets));
                free(meshlets);
                meshlets = nm;
            }
            if (vx_out + cur_vc > vx_cap) {
                vx_cap = (vx_out + cur_vc) * 2u;
                ScenePackedVertex *nv = realloc(vertices, (size_t)vx_cap * sizeof(*vertices));
                if (nv == nullptr) {
                    free(meshlets); free(vertices); free(triangles); free(v_epoch); free(v_local);
                    return -1;
                }
                vertices = nv;
            }
            finalize_indexed_meshlet(verts, skin_packed, cur_gverts, cur_vc, cur_tris, cur_tc,
                                     meshlet_flags, has_uv, has_tangent,
                                     &meshlets[ml_out], &vertices[vx_out], &triangles[tr_out],
                                     vx_out, tr_out);
            ml_out++;
            vx_out += cur_vc;
            tr_out += cur_tc;
            cur_vc = 0u;
            cur_tc = 0u;
            epoch++;
            if (epoch == 0u) {
                memset(v_epoch, 0, (size_t)vert_count * sizeof(*v_epoch));
                epoch = 1u;
            }
        }

        const uint32_t gs[3] = { g0, g1, g2 };
        uint32_t ls[3] = { 0u, 0u, 0u };
        for (uint32_t k = 0u; k < 3u; ++k) {
            const uint32_t g = gs[k];
            if (v_epoch[g] != epoch) {
                v_epoch[g]         = epoch;
                v_local[g]         = (uint8_t)cur_vc;
                cur_gverts[cur_vc] = g;
                ls[k]              = cur_vc++;
            } else {
                ls[k] = v_local[g];
            }
        }
        cur_tris[cur_tc++] = ls[0] | (ls[1] << 8u) | (ls[2] << 16u);
    }

    if (cur_tc > 0u) {
        if (ml_out >= ml_cap) {
            uint32_t old_cap = ml_cap;
            ml_cap++;
            SceneMeshlet *nm = aligned_alloc(alignof(SceneMeshlet),
                                             (size_t)ml_cap * sizeof(*meshlets));
            if (nm == nullptr) {
                free(meshlets); free(vertices); free(triangles); free(v_epoch); free(v_local);
                return -1;
            }
            memcpy(nm, meshlets, (size_t)old_cap * sizeof(*meshlets));
            free(meshlets);
            meshlets = nm;
        }
        if (vx_out + cur_vc > vx_cap) {
            vx_cap = vx_out + cur_vc;
            ScenePackedVertex *nv = realloc(vertices, (size_t)vx_cap * sizeof(*vertices));
            if (nv == nullptr) {
                free(meshlets); free(vertices); free(triangles); free(v_epoch); free(v_local);
                return -1;
            }
            vertices = nv;
        }
        finalize_indexed_meshlet(verts, skin_packed, cur_gverts, cur_vc, cur_tris, cur_tc,
                                 meshlet_flags, has_uv, has_tangent,
                                 &meshlets[ml_out], &vertices[vx_out], &triangles[tr_out],
                                 vx_out, tr_out);
        ml_out++;
        vx_out += cur_vc;
        tr_out += cur_tc;
    }

    free(v_epoch);
    free(v_local);

    out_build->meshlets       = meshlets;
    out_build->meshlet_count  = ml_out;
    out_build->vertices       = vertices;
    out_build->vertex_count   = vx_out;
    out_build->triangles      = triangles;
    out_build->triangle_count = tr_out;
    return 0;
}

void hpack_compute_patch_bounds(const SceneMeshletBuild *build,
                                float out_center[3], float *out_radius,
                                float out_axis[3], float *out_cos_cutoff) {
    if (out_center != nullptr) {
        out_center[0] = out_center[1] = out_center[2] = 0.0f;
    }
    if (out_radius != nullptr) *out_radius = 1.0f;
    if (out_axis != nullptr) {
        out_axis[0] = 0.0f; out_axis[1] = -1.0f; out_axis[2] = 0.0f;
    }
    if (out_cos_cutoff != nullptr) *out_cos_cutoff = -1.1f;
    if (build == nullptr || build->meshlet_count == 0u) {
        return;
    }

    float bmin[3] = {  1.0e30f,  1.0e30f,  1.0e30f };
    float bmax[3] = { -1.0e30f, -1.0e30f, -1.0e30f };
    double sum_n[3] = { 0.0, 0.0, 0.0 };

    for (uint32_t m = 0u; m < build->meshlet_count; ++m) {
        const SceneMeshlet *ml = &build->meshlets[m];
        for (int a = 0; a < 3; ++a) {
            float lo = ml->origin[a];
            float hi = ml->origin[a] + ml->scale[a];
            if (lo < bmin[a]) bmin[a] = lo;
            if (hi > bmax[a]) bmax[a] = hi;
        }
        float n[3];
        scene_oct_decode_snorm16(ml->cone_axis_oct, n);
        const double w = (double)ml->tri_count;
        sum_n[0] += (double)n[0] * w;
        sum_n[1] += (double)n[1] * w;
        sum_n[2] += (double)n[2] * w;
    }

    const float c[3] = {
        0.5f * (bmin[0] + bmax[0]),
        0.5f * (bmin[1] + bmax[1]),
        0.5f * (bmin[2] + bmax[2]),
    };
    float max_r = 0.0f;
    for (uint32_t m = 0u; m < build->meshlet_count; ++m) {
        const SceneMeshlet *ml = &build->meshlets[m];
        const float dx = ml->center[0] - c[0];
        const float dy = ml->center[1] - c[1];
        const float dz = ml->center[2] - c[2];
        const float r  = sqrtf(dx * dx + dy * dy + dz * dz) + ml->radius;
        if (r > max_r) {
            max_r = r;
        }
    }
    if (out_center != nullptr) {
        out_center[0] = c[0];
        out_center[1] = c[1];
        out_center[2] = c[2];
    }
    if (out_radius != nullptr) {
        *out_radius = fmaxf(max_r, 0.5f);
    }

    const double alen = sqrt(sum_n[0] * sum_n[0] + sum_n[1] * sum_n[1] + sum_n[2] * sum_n[2]);
    if (alen > 1.0e-6) {
        const float ax = (float)(sum_n[0] / alen);
        const float ay = (float)(sum_n[1] / alen);
        const float az = (float)(sum_n[2] / alen);
        if (out_axis != nullptr) {
            out_axis[0] = ax;
            out_axis[1] = ay;
            out_axis[2] = az;
        }
        float max_half_angle = 0.0f;
        bool  cone_valid     = true;
        for (uint32_t m = 0u; m < build->meshlet_count; ++m) {
            const SceneMeshlet *ml = &build->meshlets[m];
            if (ml->cone_cutoff_s16 <= -32767) {
                cone_valid = false;
                break;
            }
            float n[3];
            scene_oct_decode_snorm16(ml->cone_axis_oct, n);
            float d = n[0] * ax + n[1] * ay + n[2] * az;
            if (d < -1.0f) d = -1.0f;
            if (d >  1.0f) d =  1.0f;
            const float axis_ang = acosf(d);
            float sin_ml = -(float)ml->cone_cutoff_s16 * (1.0f / 32767.0f);
            if (sin_ml < 0.0f) sin_ml = 0.0f;
            if (sin_ml > 1.0f) sin_ml = 1.0f;
            const float ml_half = asinf(sin_ml);
            if (axis_ang + ml_half > max_half_angle) {
                max_half_angle = axis_ang + ml_half;
            }
        }
        if (out_cos_cutoff != nullptr) {
            if (cone_valid && max_half_angle < 1.42f) {
                const float sin_half = sinf(max_half_angle);
                // Conservative backface cutoff: a curved patch can only face away
                // completely when dot(axis, to_eye) < -sin(max_half_angle) - safety margin.
                *out_cos_cutoff = -(sin_half + 0.06f);
            } else {
                *out_cos_cutoff = -1.1f;
            }
        }
    }
}

static void view_rotate_q(const float q[4], const float v[3], float out[3]) {
    const float tx = 2.0f * (q[1] * v[2] - q[2] * v[1]);
    const float ty = 2.0f * (q[2] * v[0] - q[0] * v[2]);
    const float tz = 2.0f * (q[0] * v[1] - q[1] * v[0]);
    out[0] = v[0] + q[3] * tx + (q[1] * tz - q[2] * ty);
    out[1] = v[1] + q[3] * ty + (q[2] * tx - q[0] * tz);
    out[2] = v[2] + q[3] * tz + (q[0] * ty - q[1] * tx);
}

static float mat3x4_max_col_scale(const float m[12]) {
    const float s0 = m[0] * m[0] + m[4] * m[4] + m[8]  * m[8];
    const float s1 = m[1] * m[1] + m[5] * m[5] + m[9]  * m[9];
    const float s2 = m[2] * m[2] + m[6] * m[6] + m[10] * m[10];
    return sqrtf(fmaxf(fmaxf(s0, fmaxf(s1, s2)), 1.0e-8f));
}

float scene_stream_score_patch(const HpackPatchEntry *patch,
                               const float world_m[12],
                               const SceneViewParams *view,
                               uint32_t viewport_w, uint32_t viewport_h,
                               float extra_radius_pad,
                               float min_px_diam,
                               bool already_resident) {
    if (patch == nullptr || world_m == nullptr || view == nullptr ||
        viewport_w == 0u || viewport_h == 0u) {
        return 0.0f;
    }

    // 1. World-space bounding sphere center & radius
    const float lx = patch->center[0];
    const float ly = patch->center[1];
    const float lz = patch->center[2];
    const float wc[3] = {
        world_m[0] * lx + world_m[1] * ly + world_m[2]  * lz + world_m[3],
        world_m[4] * lx + world_m[5] * ly + world_m[6]  * lz + world_m[7],
        world_m[8] * lx + world_m[9] * ly + world_m[10] * lz + world_m[11],
    };
    const float scl     = mat3x4_max_col_scale(world_m);
    const float world_r = (patch->radius + extra_radius_pad) * scl;

    // 2. Transform into camera view space (exact camera.slang convention)
    const float rel[3] = { wc[0] - view->cam_x, wc[1] - view->cam_y, wc[2] - view->cam_z };
    const float q[4]   = { view->qx, view->qy, view->qz, view->qw };
    float vc[3];
    view_rotate_q(q, rel, vc);

    const bool  is_persp = view->persp > 1.0e-7f;
    const float w_clip   = is_persp ? (1.0f - vc[2] * view->persp) : 1.0f;
    if (is_persp && (w_clip + world_r * view->persp) < 0.08f) {
        return 0.0f; // Completely behind near plane
    }
    const float safe_w = fmaxf(w_clip, 0.08f);

    // 3. Conservative screen-space frustum culling
    const float half_w = 0.5f * (float)viewport_w;
    const float half_h = 0.5f * (float)viewport_h;
    const float px_r   = (world_r * view->zoom) / safe_w;
    const float ndc_x  = (vc[0] * view->zoom) / (half_w * safe_w);
    const float ndc_y  = (-vc[1] * view->zoom) / (half_h * safe_w);
    const float ndc_rx = px_r / half_w;
    const float ndc_ry = px_r / half_h;
    if (fabsf(ndc_x) > (1.05f + ndc_rx) || fabsf(ndc_y) > (1.05f + ndc_ry)) {
        return 0.0f; // Outside camera frustum
    }

    const float px_diam = 2.0f * px_r;
    if (px_diam < min_px_diam) {
        return 0.0f; // Too small on screen -> LOD0 base cage is pixel-accurate
    }

    // 4. Patch-level outward normal cone front-facing check (cofactor = inverse-transpose * det)
    const float a00 = world_m[0], a01 = world_m[1], a02 = world_m[2];
    const float a10 = world_m[4], a11 = world_m[5], a12 = world_m[6];
    const float a20 = world_m[8], a21 = world_m[9], a22 = world_m[10];
    const float c00 = a11 * a22 - a12 * a21, c01 = a12 * a20 - a10 * a22, c02 = a10 * a21 - a11 * a20;
    const float c10 = a02 * a21 - a01 * a22, c11 = a00 * a22 - a02 * a20, c12 = a01 * a20 - a00 * a21;
    const float c20 = a01 * a12 - a02 * a11, c21 = a02 * a10 - a00 * a12, c22 = a00 * a11 - a01 * a10;
    const float det = a00 * c00 + a01 * c01 + a02 * c02;
    const float sgn = det < 0.0f ? -1.0f : 1.0f;
    const float wn[3] = {
        sgn * (c00 * patch->cone_axis[0] + c01 * patch->cone_axis[1] + c02 * patch->cone_axis[2]),
        sgn * (c10 * patch->cone_axis[0] + c11 * patch->cone_axis[1] + c12 * patch->cone_axis[2]),
        sgn * (c20 * patch->cone_axis[0] + c21 * patch->cone_axis[1] + c22 * patch->cone_axis[2]),
    };
    const float wn_len = sqrtf(wn[0] * wn[0] + wn[1] * wn[1] + wn[2] * wn[2]);
    float facing_w = 1.0f;
    if (wn_len > 1.0e-6f) {
        const float wn_unit[3] = { wn[0] / wn_len, wn[1] / wn_len, wn[2] / wn_len };
        float vn[3];
        view_rotate_q(q, wn_unit, vn);

        float to_eye[3] = { 0.0f, 0.0f, 1.0f };
        if (is_persp) {
            const float eye_z = 1.0f / view->persp;
            to_eye[0] = -vc[0];
            to_eye[1] = -vc[1];
            to_eye[2] = eye_z - vc[2];
            const float el = sqrtf(to_eye[0] * to_eye[0] + to_eye[1] * to_eye[1] + to_eye[2] * to_eye[2]);
            if (el > 1.0e-6f) {
                to_eye[0] /= el;
                to_eye[1] /= el;
                to_eye[2] /= el;
            }
        }
        const float front_dot = vn[0] * to_eye[0] + vn[1] * to_eye[1] + vn[2] * to_eye[2];
        if (front_dot < patch->cone_cos_cutoff) {
            return 0.0f; // Entire patch faces away from viewer -> skip LOD2 streaming
        }
        // Favor direct front-facing surfaces over grazing silhouettes so limited LRU VRAM
        // slots lock tightly onto what the viewer is actually looking at.
        const float front_pos = fmaxf(front_dot, 0.0f);
        facing_w = 0.45f + 0.55f * front_pos;
    }

    // 5. Foveated screen-center + hero region + hysteresis score
    const float center_r2 = ndc_x * ndc_x + ndc_y * ndc_y;
    const float fovea_w   = 1.0f + 0.35f / (1.0f + center_r2);
    const float hero_w    = (patch->region_flags & HPACK_REGION_HERO_FACE) != 0u ? 1.22f : 1.0f;
    const float hyst_w    = already_resident ? 1.12f : 1.0f;

    return px_diam * facing_w * fovea_w * hero_w * hyst_w;
}

void scene_stream_cache_init(SceneStreamCache *c, uint32_t slot_count,
                             const uint32_t *slot_mesh_ids) {
    if (c == nullptr) {
        return;
    }
    memset(c, 0, sizeof(*c));
    if (slot_count > K_HPACK_MAX_CACHE_SLOTS) {
        slot_count = K_HPACK_MAX_CACHE_SLOTS;
    }
    c->slot_count = slot_count;
    for (uint32_t s = 0u; s < slot_count; ++s) {
        c->slots[s] = (SceneStreamSlot){
            .mesh_id         = slot_mesh_ids != nullptr ? slot_mesh_ids[s] : K_SCENE_INVALID_MESH,
            .patch_id        = K_HPACK_INVALID_PATCH,
            .last_touch_tick = 0ull,
            .pinned          = false,
        };
    }
}

void scene_stream_cache_begin_frame(SceneStreamCache *c) {
    if (c == nullptr) {
        return;
    }
    c->tick++;
    for (uint32_t s = 0u; s < c->slot_count; ++s) {
        c->slots[s].pinned = false;
    }
}

int scene_stream_cache_find(const SceneStreamCache *c, uint32_t patch_id) {
    if (c == nullptr || patch_id == K_HPACK_INVALID_PATCH) {
        return -1;
    }
    for (uint32_t s = 0u; s < c->slot_count; ++s) {
        if (c->slots[s].patch_id == patch_id) {
            return (int)s;
        }
    }
    return -1;
}

void scene_stream_cache_pin(SceneStreamCache *c, uint32_t slot_idx) {
    if (c == nullptr || slot_idx >= c->slot_count) {
        return;
    }
    c->slots[slot_idx].pinned          = true;
    c->slots[slot_idx].last_touch_tick = c->tick;
}

uint32_t scene_stream_cache_release_unpinned(SceneStreamCache *c) {
    if (c == nullptr) {
        return 0u;
    }
    uint32_t released = 0u;
    for (uint32_t s = 0u; s < c->slot_count; ++s) {
        if (c->slots[s].patch_id != K_HPACK_INVALID_PATCH && !c->slots[s].pinned) {
            c->slots[s].patch_id = K_HPACK_INVALID_PATCH;
            c->evictions_total++;
            released++;
        }
    }
    return released;
}

int scene_stream_cache_acquire_retired(SceneStreamCache *c,
                                       SceneSlotRetiredFn is_retired,
                                       void *user) {
    if (c == nullptr || is_retired == nullptr) {
        return -1;
    }
    // 1. Prefer a detached / free slot whose GPU timeline has already retired (oldest first)
    int      best_free = -1;
    uint64_t best_tick = UINT64_MAX;
    for (uint32_t s = 0u; s < c->slot_count; ++s) {
        if (c->slots[s].patch_id == K_HPACK_INVALID_PATCH &&
            is_retired(c->slots[s].mesh_id, user)) {
            if (c->slots[s].last_touch_tick < best_tick) {
                best_tick = c->slots[s].last_touch_tick;
                best_free = (int)s;
            }
        }
    }
    if (best_free >= 0) {
        return best_free;
    }

    // 2. Otherwise evict the least-recently-used unpinned slot that is GPU-retired
    int      best_lru = -1;
    uint64_t lru_tick = UINT64_MAX;
    for (uint32_t s = 0u; s < c->slot_count; ++s) {
        if (!c->slots[s].pinned && is_retired(c->slots[s].mesh_id, user)) {
            if (c->slots[s].last_touch_tick < lru_tick) {
                lru_tick = c->slots[s].last_touch_tick;
                best_lru = (int)s;
            }
        }
    }
    if (best_lru >= 0) {
        if (c->slots[best_lru].patch_id != K_HPACK_INVALID_PATCH) {
            c->slots[best_lru].patch_id = K_HPACK_INVALID_PATCH;
            c->evictions_total++;
        }
    }
    return best_lru;
}

void scene_stream_cache_bind(SceneStreamCache *c, uint32_t slot_idx, uint32_t patch_id) {
    if (c == nullptr || slot_idx >= c->slot_count) {
        return;
    }
    c->slots[slot_idx].patch_id        = patch_id;
    c->slots[slot_idx].last_touch_tick = c->tick;
    c->slots[slot_idx].pinned          = true;
}

uint32_t scene_stream_cache_resident_count(const SceneStreamCache *c) {
    if (c == nullptr) {
        return 0u;
    }
    uint32_t n = 0u;
    for (uint32_t s = 0u; s < c->slot_count; ++s) {
        if (c->slots[s].patch_id != K_HPACK_INVALID_PATCH) {
            n++;
        }
    }
    return n;
}
