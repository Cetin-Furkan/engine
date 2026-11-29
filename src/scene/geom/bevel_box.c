#include "scene/geom/geom_int.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static ScenePbrCorner make_corner(const float p[3], const float n[3],
                                  const float t[3], float tw,
                                  float u, float v, const float rgba[4]) {
    return (ScenePbrCorner){
        .x = p[0], .y = p[1], .z = p[2],
        .nx = n[0], .ny = n[1], .nz = n[2],
        .tx = t[0], .ty = t[1], .tz = t[2], .tw = tw,
        .u = u, .v = v,
        .r = rgba[0], .g = rgba[1], .b = rgba[2], .a = rgba[3],
    };
}

static void emit_tri_outward(ScenePbrCorner *dst, uint32_t *cursor,
                             const ScenePbrCorner *a,
                             const ScenePbrCorner *b,
                             const ScenePbrCorner *c) {
    float e1[3] = { b->x - a->x, b->y - a->y, b->z - a->z };
    float e2[3] = { c->x - a->x, c->y - a->y, c->z - a->z };
    float fn[3];
    geom_cross3(e1, e2, fn);
    if (geom_dot3(fn, fn) <= 1.0e-18f) {
        return;
    }
    float avg_n[3] = { a->nx + b->nx + c->nx, a->ny + b->ny + c->ny, a->nz + b->nz + c->nz };
    if (geom_dot3(fn, avg_n) < 0.0f) {
        dst[(*cursor)++] = *a;
        dst[(*cursor)++] = *c;
        dst[(*cursor)++] = *b;
    } else {
        dst[(*cursor)++] = *a;
        dst[(*cursor)++] = *b;
        dst[(*cursor)++] = *c;
    }
}

static void emit_quad_outward(ScenePbrCorner *dst, uint32_t *cursor,
                              const ScenePbrCorner *p00,
                              const ScenePbrCorner *p10,
                              const ScenePbrCorner *p11,
                              const ScenePbrCorner *p01) {
    emit_tri_outward(dst, cursor, p00, p10, p11);
    emit_tri_outward(dst, cursor, p00, p11, p01);
}

static float pick_axis_extent(const float vec[3], const float c[3]) {
    return fabsf(vec[0]) * c[0] + fabsf(vec[1]) * c[1] + fabsf(vec[2]) * c[2];
}

int scene_geom_build_bevel_box(const SceneBevelBoxSpec *spec, SceneGeomMesh *out) {
    if (spec == nullptr || out == nullptr) {
        return -1;
    }
    *out = (SceneGeomMesh){0};
    if (spec->size[0] <= 1.0e-5f || spec->size[1] <= 1.0e-5f || spec->size[2] <= 1.0e-5f) {
        return -1;
    }

    const float hx = 0.5f * spec->size[0];
    const float hy = 0.5f * spec->size[1];
    const float hz = 0.5f * spec->size[2];
    const bool  flat_bot = spec->flat_bottom;
    const float min_h = flat_bot ? fminf(fminf(hx, hy), 2.0f * hz) : fminf(hx, fminf(hy, hz));
    const float max_s = fmaxf(spec->size[0], fmaxf(spec->size[1], spec->size[2]));

    float r = spec->bevel_radius;
    if (r < 0.0f) {
        r = 0.0f;
    }
    if (r > min_h * 0.45f) {
        r = min_h * 0.45f;
    }

    uint32_t seg = spec->bevel_segments;
    if (seg < 1u) seg = 1u;
    if (seg > 8u) seg = 8u;

    const float uv_scale = spec->uv_world_scale > 0.0f ? spec->uv_world_scale : (1.0f / max_s);
    float rgba[4];
    geom_resolve_rgba(spec->rgba, rgba);

    const bool has_bevel = r > 1.0e-5f;
    const uint32_t max_tris = has_bevel
                                  ? (20u + 24u * seg + 8u * seg * seg)
                                  : 12u;
    ScenePbrCorner *corners = malloc((size_t)max_tris * 3u * sizeof(*corners));
    if (corners == nullptr) {
        return -1;
    }
    uint32_t cursor = 0u;

    const float cx = has_bevel ? (hx - r) : hx;
    const float cy = has_bevel ? (hy - r) : hy;
    const float z_top_core = has_bevel ? (hz - r) : hz;
    const float z_bot_core = (has_bevel && !flat_bot) ? (-hz + r) : (-hz);
    const float c_xy[3]    = { cx, cy, z_top_core };

    // 1. Six optically flat interior faces (exact face normals => zero pillowing).
    static const float k_face_n[6][3] = {
        {  0.0f,  0.0f,  1.0f }, // 0: +Z top
        {  0.0f,  0.0f, -1.0f }, // 1: -Z bottom
        {  1.0f,  0.0f,  0.0f }, // 2: +X right
        { -1.0f,  0.0f,  0.0f }, // 3: -X left
        {  0.0f,  1.0f,  0.0f }, // 4: +Y front
        {  0.0f, -1.0f,  0.0f }, // 5: -Y back
    };
    static const float k_face_u[6][3] = {
        {  1.0f,  0.0f,  0.0f },
        {  1.0f,  0.0f,  0.0f },
        {  0.0f,  1.0f,  0.0f },
        {  0.0f, -1.0f,  0.0f },
        { -1.0f,  0.0f,  0.0f },
        {  1.0f,  0.0f,  0.0f },
    };
    static const float k_face_v[6][3] = {
        {  0.0f,  1.0f,  0.0f },
        {  0.0f, -1.0f,  0.0f },
        {  0.0f,  0.0f,  1.0f },
        {  0.0f,  0.0f,  1.0f },
        {  0.0f,  0.0f,  1.0f },
        {  0.0f,  0.0f,  1.0f },
    };

    for (uint32_t f = 0u; f < 6u; ++f) {
        if (has_bevel && flat_bot && f == 1u) {
            continue; // Flush rounded-rectangle bottom cap emitted cleanly below.
        }
        const float *fn = k_face_n[f];
        const float *fu = k_face_u[f];
        const float *fv = k_face_v[f];

        float cross_nu[3];
        geom_cross3(fn, fu, cross_nu);
        const float tw = geom_dot3(cross_nu, fv) < 0.0f ? -1.0f : 1.0f;

        const float cn = (f == 0u || f == 1u) ? hz : pick_axis_extent(fn, (float[3]){ hx, hy, hz });
        const float cu = pick_axis_extent(fu, c_xy);
        float v_lo, v_hi;
        if (f >= 2u) {
            // Vertical side faces span [z_bot_core .. z_top_core] along +Z.
            v_lo = z_bot_core;
            v_hi = z_top_core;
        } else {
            const float cv = pick_axis_extent(fv, c_xy);
            v_lo = -cv;
            v_hi =  cv;
        }

        const float su[4] = { -cu,  cu,  cu, -cu };
        const float sv[4] = { v_lo, v_lo, v_hi, v_hi };
        ScenePbrCorner q[4];
        for (uint32_t k = 0u; k < 4u; ++k) {
            float p[3] = {
                fn[0] * cn + fu[0] * su[k] + fv[0] * sv[k],
                fn[1] * cn + fu[1] * su[k] + fv[1] * sv[k],
                fn[2] * cn + fu[2] * su[k] + fv[2] * sv[k],
            };
            q[k] = make_corner(p, fn, fu, tw,
                               (su[k] + cu) * uv_scale,
                               (sv[k] - v_lo) * uv_scale,
                               rgba);
        }
        emit_quad_outward(corners, &cursor, &q[0], &q[1], &q[2], &q[3]);
    }

    if (has_bevel) {
        // 2. Cylindrical circular-arc edge ribbons (12 for full box; 8 when flat_bottom = true).
        static const uint8_t k_edge_faces[12][2] = {
            // 0..3: 4 top (+Z) edges
            { 0u, 2u }, { 0u, 3u }, { 0u, 4u }, { 0u, 5u },
            // 4..7: 4 bottom (-Z) edges (skipped when flat_bottom = true)
            { 1u, 2u }, { 1u, 3u }, { 1u, 4u }, { 1u, 5u },
            // 8..11: 4 vertical edges
            { 2u, 4u }, { 4u, 3u }, { 3u, 5u }, { 5u, 2u },
        };

        for (uint32_t e = 0u; e < 12u; ++e) {
            if (flat_bot && e >= 4u && e < 8u) {
                continue;
            }
            const float *n0 = k_face_n[k_edge_faces[e][0]];
            const float *n1 = k_face_n[k_edge_faces[e][1]];
            float d[3];
            geom_cross3(n0, n1, d);
            (void)geom_norm3(d);

            const float c0 = pick_axis_extent(n0, c_xy);
            const float c1 = pick_axis_extent(n1, c_xy);
            float d_lo, d_hi;
            if (e >= 8u) {
                // Vertical ribbon along +Z (d = (0,0,1)) spans [z_bot_core .. z_top_core].
                d_lo = z_bot_core;
                d_hi = z_top_core;
            } else {
                const float cd = pick_axis_extent(d, c_xy);
                d_lo = -cd;
                d_hi =  cd;
            }

            for (uint32_t s = 0u; s < seg; ++s) {
                const float a0 = ((float)s / (float)seg) * k_geom_half_pi;
                const float a1 = ((float)(s + 1u) / (float)seg) * k_geom_half_pi;
                const float ca0 = cosf(a0), sa0 = sinf(a0);
                const float ca1 = cosf(a1), sa1 = sinf(a1);

                const float nm0[3] = {
                    ca0 * n0[0] + sa0 * n1[0],
                    ca0 * n0[1] + sa0 * n1[1],
                    ca0 * n0[2] + sa0 * n1[2],
                };
                const float nm1[3] = {
                    ca1 * n0[0] + sa1 * n1[0],
                    ca1 * n0[1] + sa1 * n1[1],
                    ca1 * n0[2] + sa1 * n1[2],
                };
                const float b0[3] = {
                    -sa0 * n0[0] + ca0 * n1[0],
                    -sa0 * n0[1] + ca0 * n1[1],
                    -sa0 * n0[2] + ca0 * n1[2],
                };
                const float b1[3] = {
                    -sa1 * n0[0] + ca1 * n1[0],
                    -sa1 * n0[1] + ca1 * n1[1],
                    -sa1 * n0[2] + ca1 * n1[2],
                };
                float cr0[3], cr1[3];
                geom_cross3(nm0, d, cr0);
                geom_cross3(nm1, d, cr1);
                const float tw0 = geom_dot3(cr0, b0) < 0.0f ? -1.0f : 1.0f;
                const float tw1 = geom_dot3(cr1, b1) < 0.0f ? -1.0f : 1.0f;

                const float v0 = (r * a0) * uv_scale;
                const float v1 = (r * a1) * uv_scale;
                const float u_lo = 0.0f;
                const float u_hi = (d_hi - d_lo) * uv_scale;

                float p00[3], p10[3], p11[3], p01[3];
                for (int k = 0; k < 3; ++k) {
                    const float base0 = c0 * n0[k] + c1 * n1[k] + r * nm0[k];
                    const float base1 = c0 * n0[k] + c1 * n1[k] + r * nm1[k];
                    p00[k] = base0 + d_lo * d[k];
                    p10[k] = base0 + d_hi * d[k];
                    p11[k] = base1 + d_hi * d[k];
                    p01[k] = base1 + d_lo * d[k];
                }
                ScenePbrCorner q00 = make_corner(p00, nm0, d, tw0, u_lo, v0, rgba);
                ScenePbrCorner q10 = make_corner(p10, nm0, d, tw0, u_hi, v0, rgba);
                ScenePbrCorner q11 = make_corner(p11, nm1, d, tw1, u_hi, v1, rgba);
                ScenePbrCorner q01 = make_corner(p01, nm1, d, tw1, u_lo, v1, rgba);
                emit_quad_outward(corners, &cursor, &q00, &q10, &q11, &q01);
            }
        }

        // 3. Pole-free triangular octant spherical corners (all 8 for full box; top 4 for flat_bottom).
        const uint32_t stride = seg + 1u;
        ScenePbrCorner grid[9u * 9u];
        for (uint32_t oct = 0u; oct < 8u; ++oct) {
            const float sx = (oct & 1u) ? 1.0f : -1.0f;
            const float sy = (oct & 2u) ? 1.0f : -1.0f;
            const float sz = (oct & 4u) ? 1.0f : -1.0f;
            if (flat_bot && sz < 0.0f) {
                continue;
            }
            const float cc[3] = { sx * cx, sy * cy, sz * z_top_core };

            for (uint32_t i = 0u; i <= seg; ++i) {
                for (uint32_t j = 0u; j <= seg - i; ++j) {
                    const uint32_t k = seg - i - j;
                    const float wx = sinf(((float)i / (float)seg) * k_geom_half_pi);
                    const float wy = sinf(((float)j / (float)seg) * k_geom_half_pi);
                    const float wz = sinf(((float)k / (float)seg) * k_geom_half_pi);
                    float n[3] = { sx * wx, sy * wy, sz * wz };
                    (void)geom_norm3(n);

                    float p[3] = {
                        cc[0] + r * n[0],
                        cc[1] + r * n[1],
                        cc[2] + r * n[2],
                    };
                    float tan_pref[3] = { -sy * wy, sx * wx, 0.0f };
                    if (geom_dot3(tan_pref, tan_pref) <= 1.0e-8f) {
                        tan_pref[0] = 1.0f;
                        tan_pref[1] = 0.0f;
                        tan_pref[2] = 0.0f;
                    }
                    float tvec[3];
                    float tw = 1.0f;
                    geom_orthonormal_tangent(n, tan_pref, tvec, &tw);
                    float u_coord = (atan2f(wy, wx) * r) * uv_scale;
                    float v_coord = (asinf(geom_clampf(wz, 0.0f, 1.0f)) * r) * uv_scale;
                    grid[i * stride + j] = make_corner(p, n, tvec, tw, u_coord, v_coord, rgba);
                }
            }

            for (uint32_t i = 0u; i < seg; ++i) {
                for (uint32_t j = 0u; j < seg - i; ++j) {
                    const ScenePbrCorner *v00 = &grid[i * stride + j];
                    const ScenePbrCorner *v10 = &grid[(i + 1u) * stride + j];
                    const ScenePbrCorner *v01 = &grid[i * stride + (j + 1u)];
                    emit_tri_outward(corners, &cursor, v00, v10, v01);
                    if (i + j + 1u < seg) {
                        const ScenePbrCorner *v11 = &grid[(i + 1u) * stride + (j + 1u)];
                        emit_tri_outward(corners, &cursor, v10, v11, v01);
                    }
                }
            }
        }

        // 4. Watertight flush rounded-rectangle bottom cap at z = -hz when flat_bottom = true.
        if (flat_bot) {
            const float bn[3] = { 0.0f,  0.0f, -1.0f };
            const float bt[3] = { 1.0f,  0.0f,  0.0f };
            #define BOT_CORNER(px, py) \
                make_corner((const float[3]){ (px), (py), -hz }, bn, bt, 1.0f, \
                            ((px) + hx) * uv_scale, (-(py) + hy) * uv_scale, rgba)

            // Center flat core quad [-cx, cx] x [-cy, cy]
            ScenePbrCorner c00 = BOT_CORNER(-cx, -cy);
            ScenePbrCorner c10 = BOT_CORNER( cx, -cy);
            ScenePbrCorner c11 = BOT_CORNER( cx,  cy);
            ScenePbrCorner c01 = BOT_CORNER(-cx,  cy);
            emit_quad_outward(corners, &cursor, &c00, &c01, &c11, &c10);

            // 4 rectangular edge skirts matching the bottom of all 4 flat side faces bit-for-bit
            // +X skirt
            ScenePbrCorner rx0 = BOT_CORNER(hx, -cy);
            ScenePbrCorner rx1 = BOT_CORNER(hx,  cy);
            emit_quad_outward(corners, &cursor, &c10, &c11, &rx1, &rx0);
            // -X skirt
            ScenePbrCorner lx0 = BOT_CORNER(-hx, -cy);
            ScenePbrCorner lx1 = BOT_CORNER(-hx,  cy);
            emit_quad_outward(corners, &cursor, &lx0, &lx1, &c01, &c00);
            // +Y skirt
            ScenePbrCorner fy0 = BOT_CORNER(-cx, hy);
            ScenePbrCorner fy1 = BOT_CORNER( cx, hy);
            emit_quad_outward(corners, &cursor, &c01, &fy0, &fy1, &c11);
            // -Y skirt
            ScenePbrCorner by0 = BOT_CORNER(-cx, -hy);
            ScenePbrCorner by1 = BOT_CORNER( cx, -hy);
            emit_quad_outward(corners, &cursor, &by0, &c00, &c10, &by1);

            // 4 quarter-circle corner fans matching the bottom arcs of the 4 vertical bevel ribbons!
            static const float k_qsigns[4][2] = {
                {  1.0f,  1.0f }, { -1.0f,  1.0f }, { -1.0f, -1.0f }, {  1.0f, -1.0f },
            };
            for (uint32_t q = 0u; q < 4u; ++q) {
                const float qx = k_qsigns[q][0];
                const float qy = k_qsigns[q][1];
                ScenePbrCorner cen = BOT_CORNER(qx * cx, qy * cy);
                for (uint32_t s = 0u; s < seg; ++s) {
                    const float a0 = ((float)s / (float)seg) * k_geom_half_pi;
                    const float a1 = ((float)(s + 1u) / (float)seg) * k_geom_half_pi;
                    ScenePbrCorner p0 = BOT_CORNER(qx * (cx + r * cosf(a0)), qy * (cy + r * sinf(a0)));
                    ScenePbrCorner p1 = BOT_CORNER(qx * (cx + r * cosf(a1)), qy * (cy + r * sinf(a1)));
                    emit_tri_outward(corners, &cursor, &cen, &p0, &p1);
                }
            }
            #undef BOT_CORNER
        }
    }

    out->corners      = corners;
    out->skin_packed  = nullptr;
    out->corner_count = cursor;
    out->has_uv       = true;
    out->has_tangent  = true;
    geom_compute_bounds(corners, cursor, out->local_min, out->local_max);
    return 0;
}
