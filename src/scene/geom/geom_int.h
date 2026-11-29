#pragma once

#include "scene/geom.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>

static constexpr float k_geom_pi         = 3.14159265358979323846f;
static constexpr float k_geom_half_pi    = 1.57079632679489661923f;
static constexpr float k_geom_tau        = 6.28318530717958647692f;
static constexpr float k_geom_deg_to_rad = 0.01745329251994329577f;

static inline float geom_clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline float geom_dot3(const float a[3], const float b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static inline void geom_cross3(const float a[3], const float b[3], float out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

static inline float geom_len3(const float v[3]) {
    return sqrtf(geom_dot3(v, v));
}

static inline float geom_norm3(float v[3]) {
    float l2 = geom_dot3(v, v);
    if (l2 <= 1.0e-20f) {
        v[0] = 0.0f;
        v[1] = 0.0f;
        v[2] = 1.0f;
        return 0.0f;
    }
    float l = sqrtf(l2);
    float inv = 1.0f / l;
    v[0] *= inv;
    v[1] *= inv;
    v[2] *= inv;
    return l;
}

static inline void geom_orthonormal_tangent(const float n[3], const float pref_t[3],
                                            float out_t[3], float *out_tw) {
    float d = geom_dot3(n, pref_t);
    out_t[0] = pref_t[0] - n[0] * d;
    out_t[1] = pref_t[1] - n[1] * d;
    out_t[2] = pref_t[2] - n[2] * d;
    if (geom_dot3(out_t, out_t) <= 1.0e-10f) {
        float fallback[3] = {
            fabsf(n[2]) < 0.9f ? 0.0f : 1.0f,
            fabsf(n[2]) < 0.9f ? 0.0f : 0.0f,
            fabsf(n[2]) < 0.9f ? 1.0f : 0.0f,
        };
        geom_cross3(fallback, n, out_t);
    }
    (void)geom_norm3(out_t);
    if (out_tw != nullptr) {
        *out_tw = 1.0f;
    }
}

static inline void geom_resolve_rgba(const float in_rgba[4], float out_rgba[4]) {
    if (in_rgba == nullptr ||
        (in_rgba[0] == 0.0f && in_rgba[1] == 0.0f && in_rgba[2] == 0.0f && in_rgba[3] == 0.0f)) {
        out_rgba[0] = 1.0f;
        out_rgba[1] = 1.0f;
        out_rgba[2] = 1.0f;
        out_rgba[3] = 1.0f;
    } else {
        out_rgba[0] = in_rgba[0];
        out_rgba[1] = in_rgba[1];
        out_rgba[2] = in_rgba[2];
        out_rgba[3] = in_rgba[3];
    }
}

static inline void geom_compute_bounds(const ScenePbrCorner *corners, uint32_t count,
                                       float out_min[3], float out_max[3]) {
    if (corners == nullptr || count == 0u) {
        out_min[0] = out_min[1] = out_min[2] = 0.0f;
        out_max[0] = out_max[1] = out_max[2] = 0.0f;
        return;
    }
    out_min[0] = out_min[1] = out_min[2] =  1.0e30f;
    out_max[0] = out_max[1] = out_max[2] = -1.0e30f;
    for (uint32_t i = 0u; i < count; ++i) {
        if (corners[i].x < out_min[0]) out_min[0] = corners[i].x;
        if (corners[i].y < out_min[1]) out_min[1] = corners[i].y;
        if (corners[i].z < out_min[2]) out_min[2] = corners[i].z;
        if (corners[i].x > out_max[0]) out_max[0] = corners[i].x;
        if (corners[i].y > out_max[1]) out_max[1] = corners[i].y;
        if (corners[i].z > out_max[2]) out_max[2] = corners[i].z;
    }
}

// ---- Spatial position weld + undirected manifold edge adjacency (weld.c) ----

typedef struct GeomEdgeRec {
    uint32_t p0;        // Smaller welded position index
    uint32_t p1;        // Larger welded position index
    uint32_t tri0;      // First incident triangle
    uint32_t tri1;      // Second incident triangle (UINT32_MAX if boundary or non-manifold)
    uint8_t  edge0;     // Local edge slot 0..2 in tri0
    uint8_t  edge1;     // Local edge slot 0..2 in tri1
    uint8_t  use_count; // 1 = boundary, 2 = manifold, >2 = non-manifold
    uint8_t  pad0;
} GeomEdgeRec;

typedef struct GeomTopology {
    uint32_t     corner_count;
    uint32_t     tri_count;
    uint32_t     pos_count;    // Unique welded 3D positions
    uint32_t    *corner_pos;   // [corner_count] -> welded position ID
    float      (*pos_xyz)[3];  // [pos_count][3] -> canonical welded position
    float      (*tri_nrm)[3];  // [tri_count][3] -> unit face normal
    float       *tri_area;     // [tri_count]    -> triangle area
    uint32_t    *pos_tri_head; // [pos_count]    -> CSR start offset into pos_tri_list
    uint32_t    *pos_tri_cnt;  // [pos_count]    -> number of incident corners
    uint32_t    *pos_corner_list; // [corner_count] -> corner indices grouped by pos_id
    GeomEdgeRec *edges;        // [edge_count]   -> unique undirected geometric edges
    uint32_t     edge_count;
    uint32_t    *tri_edge;     // [tri_count * 3] -> edge index for each local triangle edge (01, 12, 20)
    float        bbox_min[3];
    float        bbox_max[3];
    float        bbox_diag;
} GeomTopology;

[[nodiscard]] int geom_topology_build(const ScenePbrCorner *corners, uint32_t corner_count,
                                      float pos_eps, GeomTopology *out);
void              geom_topology_free(GeomTopology *topo);
