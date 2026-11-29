#include "scene/geom/geom_int.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct LatheRing {
    float r;
    float z;
    float mr; // Outward meridian normal radial component
    float mz; // Outward meridian normal Z component
    float v;  // Normalized vertical arc-length coordinate
} LatheRing;

static float wrap_pi(float a) {
    while (a >  k_geom_pi) a -= k_geom_tau;
    while (a < -k_geom_pi) a += k_geom_tau;
    return a;
}

static bool push_ring(LatheRing **arr, uint32_t *count, uint32_t *cap, LatheRing ring) {
    if (*count >= *cap) {
        uint32_t next_cap = (*cap == 0u) ? 64u : (*cap * 2u);
        LatheRing *grown  = realloc(*arr, (size_t)next_cap * sizeof(*grown));
        if (grown == nullptr) {
            return false;
        }
        *arr = grown;
        *cap = next_cap;
    }
    (*arr)[(*count)++] = ring;
    return true;
}

static ScenePbrCorner eval_lathe_corner(const LatheRing *ring, float phi, float u_coord,
                                        float v_tile, const float rgba[4]) {
    const float cp = cosf(phi);
    const float sp = sinf(phi);
    const float r  = fmaxf(ring->r, 0.0f);
    const float px = r * cp;
    const float py = r * sp;
    const float pz = ring->z;

    float n[3] = { ring->mr * cp, ring->mr * sp, ring->mz };
    (void)geom_norm3(n);

    // Circumferential tangent T = (-sin phi, cos phi, 0) is everywhere orthogonal to N.
    float t[3] = { -sp, cp, 0.0f };
    if (r <= 1.0e-5f) {
        // Pole cap: constant flat basis to avoid swirling tangent singularity at center.
        t[0] = 1.0f;
        t[1] = 0.0f;
        t[2] = 0.0f;
    }
    // Check handedness against meridian tangent (dR/ds * cos, dR/ds * sin, dZ/ds) = (-mz * cos, -mz * sin, mr).
    float dm[3] = { -ring->mz * cp, -ring->mz * sp, ring->mr };
    float cr[3];
    geom_cross3(n, t, cr);
    float tw = (r > 1.0e-5f && geom_dot3(cr, dm) < 0.0f) ? -1.0f : 1.0f;

    return (ScenePbrCorner){
        .x = px, .y = py, .z = pz,
        .nx = n[0], .ny = n[1], .nz = n[2],
        .tx = t[0], .ty = t[1], .tz = t[2], .tw = tw,
        .u = u_coord, .v = ring->v * v_tile,
        .r = rgba[0], .g = rgba[1], .b = rgba[2], .a = rgba[3],
    };
}

static void emit_lathe_tri(ScenePbrCorner *dst, uint32_t *cursor,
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

int scene_geom_build_bevel_lathe(const float (*profile_rz)[2], uint32_t pt_count,
                                 const SceneBevelLatheSpec *spec, SceneGeomMesh *out) {
    if (profile_rz == nullptr || pt_count < 2u || spec == nullptr || out == nullptr) {
        return -1;
    }
    *out = (SceneGeomMesh){0};

    uint32_t rseg = spec->radial_segments;
    if (rseg < 12u) rseg = 44u;
    if (rseg > 128u) rseg = 128u;
    uint32_t bseg = spec->bevel_segments;
    if (bseg < 1u) bseg = 1u;
    if (bseg > 8u) bseg = 8u;
    const float bevel_r = spec->bevel_radius > 0.0f ? spec->bevel_radius : 0.0f;
    const float u_tile  = spec->u_tile > 0.0f ? spec->u_tile : 2.0f;
    const float v_tile  = spec->v_tile > 0.0f ? spec->v_tile : 1.0f;
    float rgba[4];
    geom_resolve_rgba(spec->rgba, rgba);

    // 1. Clean consecutive duplicate profile vertices.
    float (*pts)[2] = malloc((size_t)pt_count * sizeof(*pts));
    if (pts == nullptr) {
        return -1;
    }
    uint32_t npts = 0u;
    for (uint32_t i = 0u; i < pt_count; ++i) {
        float r = fmaxf(profile_rz[i][0], 0.0f);
        float z = profile_rz[i][1];
        if (npts > 0u) {
            float dr = r - pts[npts - 1u][0];
            float dz = z - pts[npts - 1u][1];
            if (dr * dr + dz * dz <= 1.0e-10f) {
                continue;
            }
        }
        pts[npts][0] = r;
        pts[npts][1] = z;
        npts++;
    }
    if (npts < 2u) {
        free(pts);
        return -1;
    }

    // 2. Expand polyline corners into exact G1 circular-arc fillets (convex & concave!).
    LatheRing *rings = nullptr;
    uint32_t ring_cnt = 0u;
    uint32_t ring_cap = 0u;

    for (uint32_t i = 0u; i < npts; ++i) {
        if (i == 0u) {
            float dr = pts[1][0] - pts[0][0];
            float dz = pts[1][1] - pts[0][1];
            float L  = sqrtf(dr * dr + dz * dz);
            float mr = L > 1.0e-7f ? (dz / L) : 0.0f;
            float mz = L > 1.0e-7f ? (-dr / L) : -1.0f;
            if (!push_ring(&rings, &ring_cnt, &ring_cap,
                           (LatheRing){ .r = pts[0][0], .z = pts[0][1], .mr = mr, .mz = mz })) {
                free(pts);
                free(rings);
                return -1;
            }
            continue;
        }
        if (i == npts - 1u) {
            float dr = pts[i][0] - pts[i - 1u][0];
            float dz = pts[i][1] - pts[i - 1u][1];
            float L  = sqrtf(dr * dr + dz * dz);
            float mr = L > 1.0e-7f ? (dz / L) : 0.0f;
            float mz = L > 1.0e-7f ? (-dr / L) : 1.0f;
            if (!push_ring(&rings, &ring_cnt, &ring_cap,
                           (LatheRing){ .r = pts[i][0], .z = pts[i][1], .mr = mr, .mz = mz })) {
                free(pts);
                free(rings);
                return -1;
            }
            continue;
        }

        // Interior vertex i between segment (i-1 -> i) and segment (i -> i+1).
        float d0r = pts[i][0] - pts[i - 1u][0];
        float d0z = pts[i][1] - pts[i - 1u][1];
        float L0  = sqrtf(d0r * d0r + d0z * d0z);
        float d1r = pts[i + 1u][0] - pts[i][0];
        float d1z = pts[i + 1u][1] - pts[i][1];
        float L1  = sqrtf(d1r * d1r + d1z * d1z);
        if (L0 <= 1.0e-6f || L1 <= 1.0e-6f) {
            continue;
        }
        d0r /= L0; d0z /= L0;
        d1r /= L1; d1z /= L1;

        float m0r =  d0z, m0z = -d0r;
        float m1r =  d1z, m1z = -d1r;
        float dot = geom_clampf(d0r * d1r + d0z * d1z, -1.0f, 1.0f);
        float turn = acosf(dot); // Turning angle in [0, pi]

        if (bevel_r <= 1.0e-5f || turn < 2.5f * k_geom_deg_to_rad || turn > 175.0f * k_geom_deg_to_rad ||
            pts[i][0] <= 1.0e-4f) {
            // Nearly collinear or zero-bevel: emit split pair if sharp, single averaged if smooth.
            if (turn >= 25.0f * k_geom_deg_to_rad) {
                if (!push_ring(&rings, &ring_cnt, &ring_cap,
                               (LatheRing){ .r = pts[i][0], .z = pts[i][1], .mr = m0r, .mz = m0z }) ||
                    !push_ring(&rings, &ring_cnt, &ring_cap,
                               (LatheRing){ .r = pts[i][0], .z = pts[i][1], .mr = m1r, .mz = m1z })) {
                    free(pts);
                    free(rings);
                    return -1;
                }
            } else {
                float ar = m0r + m1r;
                float az = m0z + m1z;
                float al = sqrtf(ar * ar + az * az);
                if (al > 1.0e-6f) { ar /= al; az /= al; }
                if (!push_ring(&rings, &ring_cnt, &ring_cap,
                               (LatheRing){ .r = pts[i][0], .z = pts[i][1], .mr = ar, .mz = az })) {
                    free(pts);
                    free(rings);
                    return -1;
                }
            }
            continue;
        }

        // Exact inscribed circular-arc fillet tangent to both segments!
        float tan_half = tanf(0.5f * turn);
        float max_pull = 0.42f * fminf(L0, L1);
        float pull     = fminf(bevel_r * tan_half, max_pull);
        float rf       = pull / fmaxf(tan_half, 1.0e-5f);

        float ar = pts[i][0] - pull * d0r;
        float az = pts[i][1] - pull * d0z;
        float det = d0r * d1z - d0z * d1r;
        float sgn = (det >= 0.0f) ? 1.0f : -1.0f;

        float or_c = ar - sgn * rf * m0r;
        float oz_c = az - sgn * rf * m0z;
        float ang0 = atan2f(m0z, m0r);
        float ang1 = atan2f(m1z, m1r);
        float da   = wrap_pi(ang1 - ang0);

        for (uint32_t k = 0u; k <= bseg; ++k) {
            float t = (float)k / (float)bseg;
            float a = ang0 + da * t;
            float mr = cosf(a);
            float mz = sinf(a);
            float qr = fmaxf(or_c + sgn * rf * mr, 0.0f);
            float qz = oz_c + sgn * rf * mz;
            if (!push_ring(&rings, &ring_cnt, &ring_cap,
                           (LatheRing){ .r = qr, .z = qz, .mr = mr, .mz = mz })) {
                free(pts);
                free(rings);
                return -1;
            }
        }
    }
    free(pts);

    if (ring_cnt < 2u) {
        free(rings);
        return -1;
    }

    // 3. Assign continuous normalized arc-length V coordinate along the meridian.
    float total_arc = 0.0f;
    rings[0].v = 0.0f;
    for (uint32_t k = 1u; k < ring_cnt; ++k) {
        float dr = rings[k].r - rings[k - 1u].r;
        float dz = rings[k].z - rings[k - 1u].z;
        total_arc += sqrtf(dr * dr + dz * dz);
        rings[k].v = total_arc;
    }
    if (total_arc > 1.0e-6f) {
        float inv_arc = 1.0f / total_arc;
        for (uint32_t k = 0u; k < ring_cnt; ++k) {
            rings[k].v *= inv_arc;
        }
    }

    // 4. Revolve rings around +Z into watertight PBR triangle soup.
    const uint32_t max_tris = (ring_cnt - 1u) * rseg * 2u;
    ScenePbrCorner *corners = malloc((size_t)max_tris * 3u * sizeof(*corners));
    if (corners == nullptr) {
        free(rings);
        return -1;
    }
    uint32_t cursor = 0u;

    for (uint32_t k = 0u; k + 1u < ring_cnt; ++k) {
        const LatheRing *ra = &rings[k];
        const LatheRing *rb = &rings[k + 1u];
        float dr = rb->r - ra->r;
        float dz = rb->z - ra->z;
        if (dr * dr + dz * dz <= 1.0e-12f) {
            // Hard normal split ring at identical (r, z): zero-area bridge skipped cleanly.
            continue;
        }
        const bool pole_a = ra->r <= 1.0e-5f;
        const bool pole_b = rb->r <= 1.0e-5f;
        if (pole_a && pole_b) {
            continue;
        }

        for (uint32_t s = 0u; s < rseg; ++s) {
            const float u0   = ((float)s / (float)rseg) * u_tile;
            const float u1   = ((float)(s + 1u) / (float)rseg) * u_tile;
            const float phi0 = ((float)s / (float)rseg) * k_geom_tau;
            const float phi1 = (s + 1u == rseg) ? 0.0f : (((float)(s + 1u) / (float)rseg) * k_geom_tau);

            ScenePbrCorner a0 = eval_lathe_corner(ra, phi0, u0, v_tile, rgba);
            ScenePbrCorner a1 = eval_lathe_corner(ra, phi1, u1, v_tile, rgba);
            ScenePbrCorner b0 = eval_lathe_corner(rb, phi0, u0, v_tile, rgba);
            ScenePbrCorner b1 = eval_lathe_corner(rb, phi1, u1, v_tile, rgba);

            if (pole_a) {
                // Bottom cap fan with center a0
                a0.u = 0.5f * (u0 + u1);
                emit_lathe_tri(corners, &cursor, &a0, &b1, &b0);
            } else if (pole_b) {
                // Top cap fan with center b0
                b0.u = 0.5f * (u0 + u1);
                emit_lathe_tri(corners, &cursor, &a0, &a1, &b0);
            } else {
                emit_lathe_tri(corners, &cursor, &a0, &a1, &b1);
                emit_lathe_tri(corners, &cursor, &a0, &b1, &b0);
            }
        }
    }
    free(rings);

    out->corners      = corners;
    out->skin_packed  = nullptr;
    out->corner_count = cursor;
    out->has_uv       = true;
    out->has_tangent  = true;
    geom_compute_bounds(corners, cursor, out->local_min, out->local_max);
    return 0;
}

int scene_geom_build_bevel_cylinder(const SceneBevelCylSpec *spec, SceneGeomMesh *out) {
    if (spec == nullptr || out == nullptr || spec->radius <= 1.0e-5f || spec->height <= 1.0e-5f) {
        return -1;
    }
    const float z0 = spec->center_z ? (-0.5f * spec->height) : 0.0f;
    const float z1 = spec->center_z ? ( 0.5f * spec->height) : spec->height;
    const float r  = spec->radius;
    const float max_b = 0.42f * fminf(r, 0.5f * spec->height);
    const float br = geom_clampf(spec->bevel_radius, 0.0f, max_b);

    const float prof[4][2] = {
        { 0.0f, z0 },
        { r,    z0 },
        { r,    z1 },
        { 0.0f, z1 },
    };

    const float uv_scale = spec->uv_world_scale > 0.0f
                               ? spec->uv_world_scale
                               : (1.0f / fmaxf(spec->height, 2.0f * r));
    const float circum   = k_geom_tau * r;
    const float meridian = 2.0f * r + spec->height;
    SceneBevelLatheSpec lspec = {
        .bevel_radius    = br,
        .radial_segments = spec->radial_segments > 0u ? spec->radial_segments : 40u,
        .bevel_segments  = spec->bevel_segments  > 0u ? spec->bevel_segments  : 4u,
        .u_tile          = fmaxf(roundf(circum * uv_scale), 1.0f),
        .v_tile          = fmaxf(meridian * uv_scale, 0.5f),
        .rgba            = { spec->rgba[0], spec->rgba[1], spec->rgba[2], spec->rgba[3] },
    };
    return scene_geom_build_bevel_lathe(prof, 4u, &lspec, out);
}
