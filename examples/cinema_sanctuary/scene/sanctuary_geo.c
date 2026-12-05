#include "scene/sanctuary_geo.h"
#include "scene/sanctuary_flora.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

// Deterministic xorshift64* PRNG for repeatable organic mote placement
static uint64_t rng_next(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ull;
}

static float rng_f01(uint64_t *st) {
    return (float)((rng_next(st) >> 40) & 0xFFFFFFu) / 16777216.0f;
}

static float rng_range(uint64_t *st, float lo, float hi) {
    return lo + (hi - lo) * rng_f01(st);
}

// ------------------------------------------------------------------ Dynamic Vertex Buffers

typedef struct ArchBuf {
    ArchVertex *data;
    uint32_t    count;
    uint32_t    cap;
} ArchBuf;

static void arch_push_tri(ArchBuf *b, ArchVertex v0, ArchVertex v1, ArchVertex v2) {
    if (b->count + 3u > b->cap) {
        uint32_t ncap = b->cap ? b->cap * 2u : 4096u;
        ArchVertex *nd = realloc(b->data, (size_t)ncap * sizeof(ArchVertex));
        if (nd == nullptr) return;
        b->data = nd;
        b->cap  = ncap;
    }
    b->data[b->count++] = v0;
    b->data[b->count++] = v1;
    b->data[b->count++] = v2;
}

static void arch_push_quad(ArchBuf *b,
                           const float p0[3], const float p1[3],
                           const float p2[3], const float p3[3],
                           const float nrm[3],
                           const float uv0[2], const float uv1[2],
                           const float uv2[2], const float uv3[2],
                           const float ao4[4],
                           float mat_id, float grime_seed, float rim_boost) {
    ArchVertex v[4];
    const float *ps[4]  = { p0, p1, p2, p3 };
    const float *uvs[4] = { uv0, uv1, uv2, uv3 };
    for (int i = 0; i < 4; ++i) {
        v[i] = (ArchVertex){
            .pos_mat = { ps[i][0], ps[i][1], ps[i][2], mat_id },
            .nrm_ao  = { nrm[0], nrm[1], nrm[2], ao4[i] },
            .uv_misc = { uvs[i][0], uvs[i][1], grime_seed, rim_boost },
        };
    }
    arch_push_tri(b, v[0], v[1], v[2]);
    arch_push_tri(b, v[0], v[2], v[3]);
}

static void arch_push_box(ArchBuf *b,
                          float x0, float y0, float z0,
                          float x1, float y1, float z1,
                          float mat_id, float grime, float ao_bot, float ao_top, float rim_top) {
    const float p000[3] = { x0, y0, z0 }, p100[3] = { x1, y0, z0 };
    const float p110[3] = { x1, y1, z0 }, p010[3] = { x0, y1, z0 };
    const float p001[3] = { x0, y0, z1 }, p101[3] = { x1, y0, z1 };
    const float p111[3] = { x1, y1, z1 }, p011[3] = { x0, y1, z1 };

    const float nx0[3] = { -1, 0, 0 }, nx1[3] = { 1, 0, 0 };
    const float ny0[3] = { 0, -1, 0 }, ny1[3] = { 0, 1, 0 };
    const float nz0[3] = { 0, 0, -1 }, nz1[3] = { 0, 0, 1 };

    const float ao_vert[4] = { ao_bot, ao_bot, ao_top, ao_top };
    const float ao_t[4]    = { ao_top, ao_top, ao_top, ao_top };
    const float ao_b[4]    = { ao_bot, ao_bot, ao_bot, ao_bot };

    // Front (-Z facing camera)
    {
        float u0[2] = { x0, y0 }, u1[2] = { x1, y0 }, u2[2] = { x1, y1 }, u3[2] = { x0, y1 };
        arch_push_quad(b, p000, p100, p110, p010, nz0, u0, u1, u2, u3, ao_vert, mat_id, grime, rim_top * 0.45f);
    }
    // Back (+Z)
    {
        float u0[2] = { x1, y0 }, u1[2] = { x0, y0 }, u2[2] = { x0, y1 }, u3[2] = { x1, y1 };
        arch_push_quad(b, p101, p001, p011, p111, nz1, u0, u1, u2, u3, ao_vert, mat_id, grime, 0.0f);
    }
    // Left (-X)
    {
        float u0[2] = { z1, y0 }, u1[2] = { z0, y0 }, u2[2] = { z0, y1 }, u3[2] = { z1, y1 };
        arch_push_quad(b, p001, p000, p010, p011, nx0, u0, u1, u2, u3, ao_vert, mat_id, grime, 0.0f);
    }
    // Right (+X)
    {
        float u0[2] = { z0, y0 }, u1[2] = { z1, y0 }, u2[2] = { z1, y1 }, u3[2] = { z0, y1 };
        arch_push_quad(b, p100, p101, p111, p110, nx1, u0, u1, u2, u3, ao_vert, mat_id, grime, 0.0f);
    }
    // Top (+Y)
    {
        float u0[2] = { x0, z0 }, u1[2] = { x1, z0 }, u2[2] = { x1, z1 }, u3[2] = { x0, z1 };
        arch_push_quad(b, p010, p110, p111, p011, ny1, u0, u1, u2, u3, ao_t, mat_id, grime, rim_top);
    }
    // Bottom (-Y)
    {
        float u0[2] = { x0, z1 }, u1[2] = { x1, z1 }, u2[2] = { x1, z0 }, u3[2] = { x0, z0 };
        arch_push_quad(b, p001, p101, p100, p000, ny0, u0, u1, u2, u3, ao_b, mat_id, grime, 0.0f);
    }
}

// Push a sloped rectangular prism (for handrail & upper stair flight soffit!)
static void arch_push_sloped_beam(ArchBuf *b,
                                  const float a[3], const float c[3],
                                  float half_w, float half_h,
                                  float mat_id, float grime, float ao, float rim) {
    float dx = c[0] - a[0], dy = c[1] - a[1], dz = c[2] - a[2];
    float len = sqrtf(dx * dx + dy * dy + dz * dz);
    if (len < 1e-4f) return;
    // Local cross section: right = (1, 0, 0), up_perp perpendicular to (0, dy, dz)
    float seg_yz = sqrtf(dy * dy + dz * dz);
    float up_y = (seg_yz > 1e-4f) ? (fabsf(dz) / seg_yz) : 1.0f;
    float up_z = (seg_yz > 1e-4f) ? (-dy * (dz >= 0.0f ? 1.0f : -1.0f) / seg_yz) : 0.0f;
    // Ensure up_y >= 0
    if (up_y < 0.0f) { up_y = -up_y; up_z = -up_z; }

    float a00[3] = { a[0] - half_w, a[1] - half_h * up_y, a[2] - half_h * up_z };
    float a10[3] = { a[0] + half_w, a[1] - half_h * up_y, a[2] - half_h * up_z };
    float a11[3] = { a[0] + half_w, a[1] + half_h * up_y, a[2] + half_h * up_z };
    float a01[3] = { a[0] - half_w, a[1] + half_h * up_y, a[2] + half_h * up_z };

    float c00[3] = { c[0] - half_w, c[1] - half_h * up_y, c[2] - half_h * up_z };
    float c10[3] = { c[0] + half_w, c[1] - half_h * up_y, c[2] - half_h * up_z };
    float c11[3] = { c[0] + half_w, c[1] + half_h * up_y, c[2] + half_h * up_z };
    float c01[3] = { c[0] - half_w, c[1] + half_h * up_y, c[2] + half_h * up_z };

    float n_top[3] = { 0.0f,  up_y,  up_z };
    float n_bot[3] = { 0.0f, -up_y, -up_z };
    float n_l[3]   = { -1.0f, 0.0f,  0.0f };
    float n_r[3]   = {  1.0f, 0.0f,  0.0f };

    float u0[2] = { 0.0f, 0.0f }, u1[2] = { 2.0f * half_w, 0.0f }, u2[2] = { 2.0f * half_w, len }, u3[2] = { 0.0f, len };
    float ao4[4] = { ao, ao, ao, ao };

    arch_push_quad(b, a01, a11, c11, c01, n_top, u0, u1, u2, u3, ao4, mat_id, grime, rim);
    arch_push_quad(b, a10, a00, c00, c10, n_bot, u0, u1, u2, u3, ao4, mat_id, grime, 0.0f);
    arch_push_quad(b, a00, a01, c01, c00, n_l,   u0, u1, u2, u3, ao4, mat_id, grime, rim * 0.5f);
    arch_push_quad(b, a11, a10, c10, c11, n_r,   u0, u1, u2, u3, ao4, mat_id, grime, rim * 0.7f);
}

static void build_architecture(ArchBuf *b) {
    const float wall_l = -2.42f;
    const float wall_r =  2.42f;
    const float z_min  = -1.80f;
    const float z_back = 12.20f;
    const float h_wall =  5.45f;

    // 1. Subdivided Left & Right Glazed Ceramic-Tiled Corridor Walls (mat = 0)
    const int nz = 24, ny = 12;
    for (int iz = 0; iz < nz; ++iz) {
        float za = z_min + (z_back - z_min) * (float)iz / (float)nz;
        float zb = z_min + (z_back - z_min) * (float)(iz + 1) / (float)nz;
        for (int iy = 0; iy < ny; ++iy) {
            float ya = h_wall * (float)iy / (float)ny;
            float yb = h_wall * (float)(iy + 1) / (float)ny;

            // Baked corner/floor/ceiling AO for rich grounded shadows
            float ao_ya = 0.42f + 0.58f * fminf(1.0f, ya / 0.85f);
            float ao_yb = 0.42f + 0.58f * fminf(1.0f, yb / 0.85f);
            // Darken slightly near top ceiling seam
            ao_ya *= (1.0f - 0.35f * fmaxf(0.0f, (ya - 4.1f) / 1.35f));
            ao_yb *= (1.0f - 0.35f * fmaxf(0.0f, (yb - 4.1f) / 1.35f));
            // Darken near back corner
            float az_a = 1.0f - 0.30f * fmaxf(0.0f, (za - 11.2f) / 1.0f);
            float az_b = 1.0f - 0.30f * fmaxf(0.0f, (zb - 11.2f) / 1.0f);

            // Left wall (normal +X)
            {
                float p0[3] = { wall_l, ya, za }, p1[3] = { wall_l, ya, zb };
                float p2[3] = { wall_l, yb, zb }, p3[3] = { wall_l, yb, za };
                float n[3]  = { 1.0f, 0.0f, 0.0f };
                float u0[2] = { za, ya }, u1[2] = { zb, ya }, u2[2] = { zb, yb }, u3[2] = { za, yb };
                float ao[4] = { ao_ya * az_a, ao_ya * az_b, ao_yb * az_b, ao_yb * az_a };
                arch_push_quad(b, p0, p1, p2, p3, n, u0, u1, u2, u3, ao, 0.0f, 1.3f, 0.0f);
            }
            // Right wall (normal -X)
            {
                float p0[3] = { wall_r, ya, zb }, p1[3] = { wall_r, ya, za };
                float p2[3] = { wall_r, yb, za }, p3[3] = { wall_r, yb, zb };
                float n[3]  = { -1.0f, 0.0f, 0.0f };
                float u0[2] = { zb, ya }, u1[2] = { za, ya }, u2[2] = { za, yb }, u3[2] = { zb, yb };
                float ao[4] = { ao_ya * az_b, ao_ya * az_a, ao_yb * az_a, ao_yb * az_b };
                arch_push_quad(b, p0, p1, p2, p3, n, u0, u1, u2, u3, ao, 0.0f, 2.7f, 0.0f);
            }
        }
    }

    // 2. Back Tiled Landing Wall (Z = z_back, normal -Z, mat = 0)
    const int nx = 14;
    for (int ix = 0; ix < nx; ++ix) {
        float xa = wall_l + (wall_r - wall_l) * (float)ix / (float)nx;
        float xb = wall_l + (wall_r - wall_l) * (float)(ix + 1) / (float)nx;
        for (int iy = 0; iy < ny; ++iy) {
            float ya = h_wall * (float)iy / (float)ny;
            float yb = h_wall * (float)(iy + 1) / (float)ny;
            float ax_a = 0.65f + 0.35f * (1.0f - fabsf(xa) / wall_r);
            float ax_b = 0.65f + 0.35f * (1.0f - fabsf(xb) / wall_r);
            float p0[3] = { xa, ya, z_back }, p1[3] = { xb, ya, z_back };
            float p2[3] = { xb, yb, z_back }, p3[3] = { xa, yb, z_back };
            float n[3]  = { 0.0f, 0.0f, -1.0f };
            float u0[2] = { xa + 4.0f, ya }, u1[2] = { xb + 4.0f, ya };
            float u2[2] = { xb + 4.0f, yb }, u3[2] = { xa + 4.0f, yb };
            float ao[4] = { ax_a * 0.85f, ax_b * 0.85f, ax_b * 0.85f, ax_a * 0.85f };
            arch_push_quad(b, p0, p1, p2, p3, n, u0, u1, u2, u3, ao, 0.0f, 4.1f, 0.0f);
        }
    }

    // 2b. Rear Tiled Entry Wall behind opening camera (Z = z_min, normal +Z, mat = 0)
    //     Closes the corridor so turning around 360 deg from the stairs is completely seamless!
    for (int ix = 0; ix < nx; ++ix) {
        float xa = wall_l + (wall_r - wall_l) * (float)ix / (float)nx;
        float xb = wall_l + (wall_r - wall_l) * (float)(ix + 1) / (float)nx;
        for (int iy = 0; iy < ny; ++iy) {
            float ya = h_wall * (float)iy / (float)ny;
            float yb = h_wall * (float)(iy + 1) / (float)ny;
            float ax_a = 0.55f + 0.35f * (1.0f - fabsf(xa) / wall_r);
            float ax_b = 0.55f + 0.35f * (1.0f - fabsf(xb) / wall_r);
            float p0[3] = { xb, ya, z_min }, p1[3] = { xa, ya, z_min };
            float p2[3] = { xa, yb, z_min }, p3[3] = { xb, yb, z_min };
            float n[3]  = { 0.0f, 0.0f, 1.0f };
            float u0[2] = { xb + 4.0f, ya }, u1[2] = { xa + 4.0f, ya };
            float u2[2] = { xa + 4.0f, yb }, u3[2] = { xb + 4.0f, yb };
            float ao[4] = { ax_b * 0.72f, ax_a * 0.72f, ax_a * 0.72f, ax_b * 0.72f };
            arch_push_quad(b, p0, p1, p2, p3, n, u0, u1, u2, u3, ao, 0.0f, 5.3f, 0.0f);
        }
    }

    // 3. Submerged Mossy Stone Floor (Y = 0.0, mat = 3) with slight raised outer flower-bank berms
    const int fnx = 18, fnz = 22;
    for (int iz = 0; iz < fnz; ++iz) {
        float za = z_min + (6.6f - z_min) * (float)iz / (float)fnz;
        float zb = z_min + (6.6f - z_min) * (float)(iz + 1) / (float)fnz;
        for (int ix = 0; ix < fnx; ++ix) {
            float xa = wall_l + (wall_r - wall_l) * (float)ix / (float)fnx;
            float xb = wall_l + (wall_r - wall_l) * (float)(ix + 1) / (float)fnx;
            // Subtle organic mound rising along outer edges where wildflowers grow, dipping to a dark cleft in center
            float ya0 = 0.22f * fmaxf(0.0f, fabsf(xa) - 0.45f) * fmaxf(0.0f, 1.0f - za / 6.8f);
            float yb0 = 0.22f * fmaxf(0.0f, fabsf(xb) - 0.45f) * fmaxf(0.0f, 1.0f - za / 6.8f);
            float ya1 = 0.22f * fmaxf(0.0f, fabsf(xa) - 0.45f) * fmaxf(0.0f, 1.0f - zb / 6.8f);
            float yb1 = 0.22f * fmaxf(0.0f, fabsf(xb) - 0.45f) * fmaxf(0.0f, 1.0f - zb / 6.8f);

            float p0[3] = { xa, ya0, za }, p1[3] = { xb, yb0, za };
            float p2[3] = { xb, yb1, zb }, p3[3] = { xa, ya1, zb };
            float n[3]  = { 0.0f, 1.0f, 0.0f };
            float u0[2] = { xa, za }, u1[2] = { xb, za }, u2[2] = { xb, zb }, u3[2] = { xa, zb };
            float ao[4] = { 0.45f, 0.45f, 0.45f, 0.45f };
            arch_push_quad(b, p0, p1, p2, p3, n, u0, u1, u2, u3, ao, 3.0f, 0.5f, 0.0f);
        }
    }

    // 4. Central Ascending Concrete Staircase (16 Beveled Wet Steps + Rim-Lit Nosings, mat = 1)
    const int   n_steps   = 16;
    const float st_x0     = -0.82f;
    const float st_x1     =  1.18f;
    const float st_z0     =  4.85f;
    const float st_dz     =  0.335f;
    const float st_dy     =  0.192f;

    for (int s = 0; s < n_steps; ++s) {
        float y_bot = (float)s * st_dy;
        float y_top = (float)(s + 1) * st_dy;
        float z_f   = st_z0 + (float)s * st_dz;
        float z_b   = z_f + st_dz + 0.03f;

        // Main concrete step body
        arch_push_box(b, st_x0, y_bot - 0.02f, z_f, st_x1, y_top - 0.022f, z_b,
                      1.0f, (float)s * 0.37f, 0.52f, 0.88f, 0.25f);
        // Prominent beveled concrete nosing strip at the front lip catching piercing rim light!
        arch_push_box(b, st_x0 - 0.01f, y_top - 0.026f, z_f - 0.022f, st_x1 + 0.01f, y_top, z_f + 0.075f,
                      1.0f, (float)s * 0.71f, 0.72f, 1.00f, 1.00f);
        // Remaining flat wet tread behind nosing
        arch_push_box(b, st_x0, y_top - 0.024f, z_f + 0.072f, st_x1, y_top, z_b,
                      1.0f, (float)s * 0.43f, 0.65f, 0.88f, 0.32f);
    }

    // Solid concrete stringers framing left & right edges of lower stairs
    const float land_y = (float)n_steps * st_dy; // ~3.07 m
    const float land_z = st_z0 + (float)n_steps * st_dz; // ~10.21 m
    {
        float aL[3] = { st_x0 - 0.07f, 0.08f, st_z0 - 0.05f };
        float cL[3] = { st_x0 - 0.07f, land_y + 0.06f, land_z };
        arch_push_sloped_beam(b, aL, cL, 0.075f, 0.22f, 1.0f, 1.1f, 0.65f, 0.65f);

        float aR[3] = { st_x1 + 0.07f, 0.08f, st_z0 - 0.05f };
        float cR[3] = { st_x1 + 0.07f, land_y + 0.06f, land_z };
        arch_push_sloped_beam(b, aR, cR, 0.075f, 0.22f, 1.0f, 1.9f, 0.58f, 0.45f);
    }

    // Right side low mossy concrete curb wall between stairs and right tiled wall
    arch_push_box(b, st_x1 + 0.12f, 0.0f, st_z0 + 0.2f, wall_r + 0.05f, 0.65f, land_z,
                  1.0f, 2.3f, 0.35f, 0.55f, 0.15f);

    // 5. Mid-Landing Slab (Z = land_z..z_back, Y = land_y)
    arch_push_box(b, wall_l - 0.05f, land_y - 0.35f, land_z - 0.02f, wall_r + 0.05f, land_y, z_back + 0.05f,
                  1.0f, 3.1f, 0.32f, 0.82f, 0.45f);

    // 6. Upper Return Stair Flight (ascending BACKWARD from landing up-left into shadow! X = -2.42..-0.86)
    //    Creates the exact dramatic dark staircase silhouette on the upper-left of the reference photo!
    const int n_upper = 13;
    const float up_x0 = wall_l;
    const float up_x1 = st_x0 - 0.04f;
    for (int s = 0; s < n_upper; ++s) {
        float y_bot = land_y + (float)s * 0.195f;
        float y_top = land_y + (float)(s + 1) * 0.195f;
        float z_f   = land_z - (float)s * 0.35f;
        float z_b   = z_f - 0.37f;
        arch_push_box(b, up_x0, y_bot - 0.16f, z_b, up_x1, y_top, z_f,
                      4.0f, (float)s * 0.29f, 0.18f, 0.38f, 0.20f);
    }
    // Sloped underside soffit slab beneath the upper return flight (casts deep shadow!)
    {
        float sA[3] = { (up_x0 + up_x1) * 0.5f, land_y - 0.20f, land_z };
        float sC[3] = { (up_x0 + up_x1) * 0.5f, land_y + (float)n_upper * 0.195f - 0.20f, land_z - (float)n_upper * 0.35f };
        arch_push_sloped_beam(b, sA, sC, (up_x1 - up_x0) * 0.52f, 0.18f, 4.0f, 0.8f, 0.16f, 0.05f);
    }

    // 7. Upper-Left Overhanging Dark Ceiling Slab & Concrete Structural Beams (framing the water surface!)
    //    Matches the dark overhanging ceiling slab & beams on the top-left of the reference photo,
    //    while leaving the overhead water opening wide and clean over the stairs & right corridor!
    arch_push_box(b, wall_l - 0.1f, 4.78f, z_min, -0.78f, 5.25f, 4.65f,
                  4.0f, 0.3f, 0.14f, 0.24f, 0.0f);
    // Transverse ceiling beam right at the front-left of the water opening
    arch_push_box(b, wall_l - 0.1f, 4.70f, 1.65f, -0.58f, 5.18f, 1.92f,
                  4.0f, 0.9f, 0.16f, 0.26f, 0.0f);
    // Thin diagonal roof truss shadow-casters HIGH above Y = 5.4 (invisible to camera, cast crisp
    // dappled diagonal shadow bars onto the left tiled wall sunlight patch!)
    {
        float barA[3] = { -1.65f, 5.55f, 3.60f };
        float barB[3] = { -0.75f, 5.55f, 4.55f };
        arch_push_sloped_beam(b, barA, barB, 0.08f, 0.06f, 4.0f, 0.0f, 0.2f, 0.0f);
        float barC[3] = { -1.55f, 5.55f, 4.45f };
        float barD[3] = { -0.65f, 5.55f, 5.35f };
        arch_push_sloped_beam(b, barC, barD, 0.07f, 0.06f, 4.0f, 0.0f, 0.2f, 0.0f);
    }

    // 8. Sculpted Wet Metal Handrail + Balusters + Newel Posts along Left Edge of Lower & Upper Stairs (mat = 2)
    const float rail_x = st_x0 - 0.06f;
    const float rail_h = 0.88f;
    // Lower flight main handrail (catches razor-sharp silver-cyan rim light!)
    {
        float rA[3] = { rail_x, 0.08f + rail_h, st_z0 - 0.12f };
        float rC[3] = { rail_x, land_y + rail_h, land_z + 0.02f };
        arch_push_sloped_beam(b, rA, rC, 0.036f, 0.028f, 2.0f, 0.5f, 0.85f, 1.00f);
        // Secondary mid-bar parallel to handrail
        float mA[3] = { rail_x, 0.08f + rail_h * 0.52f, st_z0 - 0.10f };
        float mC[3] = { rail_x, land_y + rail_h * 0.52f, land_z + 0.02f };
        arch_push_sloped_beam(b, mA, mC, 0.016f, 0.014f, 2.0f, 0.9f, 0.72f, 0.65f);
    }
    // Lower flight vertical balusters & bottom/top newel posts
    for (int s = 0; s <= n_steps; s += 2) {
        float y0 = (float)s * st_dy;
        float z0 = st_z0 + (float)s * st_dz;
        float bw = (s == 0 || s == n_steps) ? 0.034f : 0.015f;
        arch_push_box(b, rail_x - bw, y0 - 0.05f, z0 - bw, rail_x + bw, y0 + rail_h + 0.02f, z0 + bw,
                      2.0f, (float)s * 0.3f, 0.55f, 0.90f, 0.75f);
    }
    // Upper return flight handrail ascending back-left into shadow (vertical dark silhouette!)
    {
        float uA[3] = { rail_x, land_y + rail_h, land_z + 0.02f };
        float uC[3] = { rail_x, land_y + (float)n_upper * 0.195f + rail_h, land_z - (float)n_upper * 0.35f };
        arch_push_sloped_beam(b, uA, uC, 0.036f, 0.028f, 2.0f, 1.5f, 0.38f, 0.80f);
    }
    for (int s = 1; s < n_upper; s += 2) {
        float y0 = land_y + (float)s * 0.195f;
        float z0 = land_z - (float)s * 0.35f;
        arch_push_box(b, rail_x - 0.015f, y0 - 0.05f, z0 - 0.015f, rail_x + 0.015f, y0 + rail_h, z0 + 0.015f,
                      2.0f, (float)s * 0.4f, 0.25f, 0.45f, 0.45f);
    }
}


// ------------------------------------------------------------------ Overhead Rippling Water Grid (96 x 144)

static void build_water_grid(SanctuaryGeometry *geo) {
    const uint32_t nx = 96u;
    const uint32_t nz = 144u;
    const uint32_t vcount = nx * nz * 6u;
    geo->water_verts = malloc((size_t)vcount * sizeof(WaterVertex));
    if (geo->water_verts == nullptr) {
        return;
    }
    geo->water_vert_count = vcount;

    const float x0 = -2.55f, x1 =  2.55f;
    const float z0 = -1.80f, z1 = 12.35f;
    uint32_t k = 0u;
    for (uint32_t iz = 0u; iz < nz; ++iz) {
        float v0 = (float)iz / (float)nz;
        float v1 = (float)(iz + 1u) / (float)nz;
        float za = z0 + (z1 - z0) * v0;
        float zb = z0 + (z1 - z0) * v1;
        for (uint32_t ix = 0u; ix < nx; ++ix) {
            float u0 = (float)ix / (float)nx;
            float u1 = (float)(ix + 1u) / (float)nx;
            float xa = x0 + (x1 - x0) * u0;
            float xb = x0 + (x1 - x0) * u1;

            WaterVertex p00 = { { xa, za, u0, v0 } };
            WaterVertex p10 = { { xb, za, u1, v0 } };
            WaterVertex p11 = { { xb, zb, u1, v1 } };
            WaterVertex p01 = { { xa, zb, u0, v1 } };
            geo->water_verts[k++] = p00;
            geo->water_verts[k++] = p10;
            geo->water_verts[k++] = p11;
            geo->water_verts[k++] = p00;
            geo->water_verts[k++] = p11;
            geo->water_verts[k++] = p01;
        }
    }
}

// ------------------------------------------------------------------ 900 Illuminated Underwater Motes

static void build_motes(SanctuaryGeometry *geo, uint64_t *rng) {
    const uint32_t n = 900u;
    geo->mote_insts = malloc((size_t)n * sizeof(MoteInstance));
    if (geo->mote_insts == nullptr) {
        return;
    }
    geo->mote_inst_count = n;
    for (uint32_t i = 0u; i < n; ++i) {
        float x, y, z;
        if (i < 550u) {
            // Concentrated inside the stairwell & volumetric god-ray cone!
            x = rng_range(rng, -1.65f, 1.55f);
            y = rng_range(rng,  0.65f, 4.65f);
            z = rng_range(rng,  1.60f, 9.20f);
        } else {
            // Drifting through foreground wildflowers
            x = rng_range(rng, -2.15f, 2.15f);
            y = rng_range(rng,  0.35f, 2.65f);
            z = rng_range(rng,  0.90f, 5.80f);
        }
        geo->mote_insts[i] = (MoteInstance){
            .base_rad = { x, y, z, rng_range(rng, 0.0055f, 0.0155f) },
            .drift_ph = { rng_range(rng, 0.04f, 0.14f), rng_range(rng, 0.03f, 0.11f),
                          rng_range(rng, 0.04f, 0.13f), rng_range(rng, 0.0f, 6.283f) },
        };
    }
}

int sanctuary_geo_build(SanctuaryGeometry *out) {
    if (out == nullptr) {
        return -1;
    }
    *out = (SanctuaryGeometry){0};

    ArchBuf ab = {0};
    build_architecture(&ab);
    if (ab.data == nullptr || ab.count == 0u) {
        free(ab.data);
        return -1;
    }
    out->arch_verts      = ab.data;
    out->arch_vert_count = ab.count;

    uint64_t rng = 0x5A1C70A120260401ull;
    if (sanctuary_flora_build_all(out, &rng) != 0) {
        sanctuary_geo_free(out);
        return -1;
    }
    build_water_grid(out);
    build_motes(out, &rng);

    if (out->flora_insts == nullptr || out->flora_cull == nullptr ||
        out->water_verts == nullptr || out->mote_insts == nullptr) {
        sanctuary_geo_free(out);
        return -1;
    }
    return 0;
}

void sanctuary_geo_free(SanctuaryGeometry *geo) {
    if (geo == nullptr) {
        return;
    }
    free(geo->arch_verts);
    free(geo->flora_verts);
    free(geo->flora_insts);
    free(geo->flora_cull);
    free(geo->water_verts);
    free(geo->mote_insts);
    *geo = (SanctuaryGeometry){0};
}
