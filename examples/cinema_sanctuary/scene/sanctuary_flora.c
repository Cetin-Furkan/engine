#include "scene/sanctuary_flora.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const float k_pi = 3.14159265358979323846f;

// Deterministic xorshift64* PRNG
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

static void v3_norm(float v[3]) {
    float l = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (l > 1.0e-6f) {
        float inv = 1.0f / l;
        v[0] *= inv; v[1] *= inv; v[2] *= inv;
    } else {
        v[0] = 0.0f; v[1] = 1.0f; v[2] = 0.0f;
    }
}

typedef struct FloraVBuf {
    FloraVertex *data;
    uint32_t     count;
    uint32_t     cap;
} FloraVBuf;

static void fv_push_tri(FloraVBuf *b, FloraVertex v0, FloraVertex v1, FloraVertex v2) {
    if (b->count + 3u > b->cap) {
        uint32_t ncap = b->cap ? b->cap * 2u : 8192u;
        FloraVertex *nd = realloc(b->data, (size_t)ncap * sizeof(FloraVertex));
        if (nd == nullptr) return;
        b->data = nd;
        b->cap  = ncap;
    }
    b->data[b->count++] = v0;
    b->data[b->count++] = v1;
    b->data[b->count++] = v2;
}

static void fv_push_quad(FloraVBuf *b, FloraVertex v0, FloraVertex v1, FloraVertex v2, FloraVertex v3) {
    fv_push_tri(b, v0, v1, v2);
    fv_push_tri(b, v0, v2, v3);
}

static void rot_tilt_x(const float in[3], float ct, float st, float out[3]) {
    out[0] = in[0];
    out[1] = in[1] * ct - in[2] * st;
    out[2] = in[1] * st + in[2] * ct;
}

// ------------------------------------------------------------------ True 3D Volumetric Botanical Primitives

// 1. True Closed 3D Tubular Curved Stem (5-sided smooth cylinder LOD0, 3-sided prism LOD1)
//    + Optional solid tapered 3D green calyx cup seamlessly supporting the flower head!
static void add_tubular_stem(FloraVBuf *b, float stem_h, float r_bot, float r_top,
                             float arch_z, uint32_t lod, bool add_calyx) {
    const int sides = (lod == 0u) ? 5 : 3;
    const int segs  = (lod == 0u) ? 5 : 2;

    for (int i = 0; i < segs; ++i) {
        float t0 = (float)i / (float)segs;
        float t1 = (float)(i + 1) / (float)segs;
        float y0 = t0 * stem_h, y1 = t1 * stem_h;
        float z0 = t0 * t0 * arch_z, z1 = t1 * t1 * arch_z;
        float r0 = r_bot + (r_top - r_bot) * t0;
        float r1 = r_bot + (r_top - r_bot) * t1;
        float ao0 = 0.24f + 0.68f * t0, ao1 = 0.24f + 0.68f * t1;

        for (int s = 0; s < sides; ++s) {
            float a0 = 2.0f * k_pi * (float)s / (float)sides;
            float a1 = 2.0f * k_pi * (float)(s + 1) / (float)sides;
            float c0 = cosf(a0), s0 = sinf(a0);
            float c1 = cosf(a1), s1 = sinf(a1);
            float u0 = (float)s / (float)sides;
            float u1 = (float)(s + 1) / (float)sides;

            FloraVertex v0 = { { c0 * r0, y0, z0 + s0 * r0, t0 }, { c0, 0.12f, s0, 0.0f }, { u0, t0, ao0, 0.42f } };
            FloraVertex v1 = { { c1 * r0, y0, z0 + s1 * r0, t0 }, { c1, 0.12f, s1, 0.0f }, { u1, t0, ao0, 0.42f } };
            FloraVertex v2 = { { c1 * r1, y1, z1 + s1 * r1, t1 }, { c1, 0.12f, s1, 0.0f }, { u1, t1, ao1, 0.52f } };
            FloraVertex v3 = { { c0 * r1, y1, z1 + s0 * r1, t1 }, { c0, 0.12f, s0, 0.0f }, { u0, t1, ao1, 0.52f } };
            fv_push_quad(b, v0, v1, v2, v3);
        }
    }

    if (add_calyx && lod == 0u) {
        // Solid 3D tapered calyx cup swelling into the flower receptacle (LOD0 close-up sculpture)
        const int cs = 5;
        float cy0 = stem_h - 0.016f;
        float cy1 = stem_h + 0.006f;
        float cz  = arch_z;
        float cr0 = r_top * 0.95f;
        float cr1 = r_top * 2.65f;
        for (int s = 0; s < cs; ++s) {
            float a0 = 2.0f * k_pi * (float)s / (float)cs;
            float a1 = 2.0f * k_pi * (float)(s + 1) / (float)cs;
            float c0 = cosf(a0), s0 = sinf(a0), c1 = cosf(a1), s1 = sinf(a1);
            FloraVertex q0 = { { c0 * cr0, cy0, cz + s0 * cr0, 0.96f }, { c0 * 0.85f, -0.52f, s0 * 0.85f, 3.0f }, { 0.0f, 0.1f, 0.62f, 0.55f } };
            FloraVertex q1 = { { c1 * cr0, cy0, cz + s1 * cr0, 0.96f }, { c1 * 0.85f, -0.52f, s1 * 0.85f, 3.0f }, { 1.0f, 0.1f, 0.62f, 0.55f } };
            FloraVertex q2 = { { c1 * cr1, cy1, cz + s1 * cr1, 1.00f }, { c1 * 0.92f, -0.38f, s1 * 0.92f, 3.0f }, { 1.0f, 0.9f, 0.84f, 0.72f } };
            FloraVertex q3 = { { c0 * cr1, cy1, cz + s0 * cr1, 1.00f }, { c0 * 0.92f, -0.38f, s0 * 0.92f, 3.0f }, { 0.0f, 0.9f, 0.84f, 0.72f } };
            fv_push_quad(b, q0, q1, q2, q3);
        }
    }
}

// 2. True 3D V-Cambered Leaf (central midrib spine + arched left/right wings -> real 3D cross-section!)
static void add_volumetric_leaf(FloraVBuf *b, float ly, float lz, float yaw,
                                float len, float half_w, float rise_y, float droop_y,
                                float flex_base, uint32_t lod) {
    const float ca = cosf(yaw), sa = sinf(yaw);
    const float tx = -sa,       tz = ca;
    const int   segs = (lod == 0u) ? 3 : 1;
    const float v_cup = half_w * 0.34f; // 3D V-trough height between midrib and leaf rims

    FloraVertex row[4][3];
    for (int r = 0; r <= segs; ++r) {
        float t  = (float)r / (float)segs;
        float d  = t * len;
        float y  = ly + sinf(t * 1.9f) * rise_y - t * t * droop_y;
        float w  = half_w * sinf(t * k_pi * 0.88f + 0.18f) * (1.0f - 0.18f * t);
        if (r == segs) w = 0.0012f;
        float cup = v_cup * (1.0f - t * 0.75f);
        float fl  = fminf(1.0f, flex_base + t * 0.22f);
        float ao  = 0.58f + 0.38f * t;

        float bx = ca * d, bz = lz + sa * d;
        float nL[3] = { -tx * 0.42f + ca * 0.15f, 0.88f, -tz * 0.42f + sa * 0.15f };
        float nM[3] = { ca * 0.18f,               0.98f,  sa * 0.18f              };
        float nR[3] = {  tx * 0.42f + ca * 0.15f, 0.88f,  tz * 0.42f + sa * 0.15f };
        v3_norm(nL); v3_norm(nM); v3_norm(nR);

        row[r][0] = (FloraVertex){ { bx - tx * w, y + cup, bz - tz * w, fl }, { nL[0], nL[1], nL[2], 3.0f }, { 0.0f, t, ao, 0.88f } };
        row[r][1] = (FloraVertex){ { bx,          y,       bz,          fl }, { nM[0], nM[1], nM[2], 3.0f }, { 0.5f, t, ao * 0.90f, 0.78f } };
        row[r][2] = (FloraVertex){ { bx + tx * w, y + cup, bz + tz * w, fl }, { nR[0], nR[1], nR[2], 3.0f }, { 1.0f, t, ao, 0.88f } };
    }
    for (int r = 0; r < segs; ++r) {
        fv_push_quad(b, row[r][0], row[r][1], row[r + 1][1], row[r + 1][0]);
        fv_push_quad(b, row[r][1], row[r][2], row[r + 1][2], row[r + 1][1]);
    }
}

static void add_stem_with_leaves(FloraVBuf *b, float stem_h, float r_bot, float arch_z,
                                 uint32_t lod, bool add_calyx) {
    add_tubular_stem(b, stem_h, r_bot, r_bot * 0.68f, arch_z, lod, add_calyx);
    float ly0 = stem_h * 0.34f, lz0 = (0.34f * 0.34f) * arch_z;
    float ly1 = stem_h * 0.54f, lz1 = (0.54f * 0.54f) * arch_z;
    add_volumetric_leaf(b, ly0, lz0,  0.35f, 0.105f, 0.022f, 0.048f, 0.022f, 0.34f, lod);
    add_volumetric_leaf(b, ly1, lz1, -2.75f, 0.095f, 0.020f, 0.044f, 0.020f, 0.54f, lod);
}

// 3. TRUE 3D WATERTIGHT SOLID VOLUMETRIC PETAL!
//    LOD0: Closed 4-face lenticular/cupped 3D solid shell (concave cupped top face, raised curved
//          left/right rims, plump rounded underside keel, pinched 3D apex tip) -> real physical thickness
//          from EVERY angle (top, edge-on, underneath at 0.30 m!).
//    LOD1: Streamlined 3-column cupped V-cambered 3D petal (zero flat 2D panels, ~2.5x fewer tris!).
static void add_solid_petal(FloraVBuf *b, const float cen[3], float tilt_x, float ang,
                            const float pr[4], const float py[4], const float pw[4],
                            float base_thick, float cup_depth,
                            float flex, float part_id, float sss_w, float crinkle_amp, uint32_t lod) {
    const float ct = cosf(tilt_x), st = sinf(tilt_x);
    const float ca = cosf(ang),    sa = sinf(ang);
    const float tx = -sa,          tz = ca;

    static const float k_v[4]  = { 0.0f, 0.34f, 0.72f, 1.0f };
    static const float k_ao[4] = { 0.56f, 0.84f, 0.96f, 1.00f };
    static const float k_th[4] = { 1.00f, 0.85f, 0.52f, 0.15f };
    static const float k_cp[4] = { 0.25f, 1.00f, 0.92f, 0.35f };

    if (lod == 0u) {
        // 4 perimeter vertices per ring: [0]=top_center, [1]=right_rim, [2]=bot_keel, [3]=left_rim
        FloraVertex ring[4][4];
        for (int r = 0; r < 4; ++r) {
            int r0 = (r > 0) ? (r - 1) : 0;
            int r1 = (r < 3) ? (r + 1) : 3;
            float dr = pr[r1] - pr[r0];
            float dy = py[r1] - py[r0];
            // Local upward normal perpendicular to petal spine
            float unx = -ca * dy, uny = dr + 0.015f, unz = -sa * dy;
            float unl = sqrtf(unx * unx + uny * uny + unz * unz);
            if (unl < 1.0e-5f) { unx = 0.0f; uny = 1.0f; unz = 0.0f; unl = 1.0f; }
            unx /= unl; uny /= unl; unz /= unl;

            float w   = pw[r];
            float th  = base_thick * k_th[r];
            float cup = cup_depth  * k_cp[r];
            float crk = (r >= 2 && crinkle_amp > 0.0f) ? crinkle_amp * sinf(ang * 5.0f + (float)r * 2.1f) : 0.0f;

            float lp[4][3] = {
                // [0] Concave cupped upper center
                { ca * pr[r] + unx * (th * 0.45f - cup * 0.35f),
                  py[r]      + uny * (th * 0.45f - cup * 0.35f) + crk * 0.3f,
                  sa * pr[r] + unz * (th * 0.45f - cup * 0.35f) },
                // [1] Raised right curved lip
                { ca * pr[r] + tx * w + unx * cup,
                  py[r]      + uny * cup + crk,
                  sa * pr[r] + tz * w + unz * cup },
                // [2] Plump rounded underside keel
                { ca * pr[r] - unx * (th * 0.85f + cup * 0.25f),
                  py[r]      - uny * (th * 0.85f + cup * 0.25f),
                  sa * pr[r] - unz * (th * 0.85f + cup * 0.25f) },
                // [3] Raised left curved lip
                { ca * pr[r] - tx * w + unx * cup,
                  py[r]      + uny * cup - crk,
                  sa * pr[r] - tz * w + unz * cup },
            };
            float ln[4][3] = {
                { unx,                    uny,                    unz                    }, // top center
                { unx * 0.35f + tx * 0.94f, uny * 0.35f,          unz * 0.35f + tz * 0.94f }, // right rim
                { -unx,                   -uny,                   -unz                   }, // underside keel
                { unx * 0.35f - tx * 0.94f, uny * 0.35f,          unz * 0.35f - tz * 0.94f }, // left rim
            };
            static const float k_u[4] = { 0.50f, 0.96f, 0.50f, 0.04f };
            float ao_mul[4] = { 1.00f, 1.00f, 0.78f, 1.00f }; // subtle underside ambient occlusion!

            for (int k = 0; k < 4; ++k) {
                v3_norm(ln[k]);
                float wp[3], wn[3];
                rot_tilt_x(lp[k], ct, st, wp);
                rot_tilt_x(ln[k], ct, st, wn);
                ring[r][k] = (FloraVertex){
                    .pos_flex = { cen[0] + wp[0], cen[1] + wp[1], cen[2] + wp[2], flex },
                    .nrm_part = { wn[0], wn[1], wn[2], part_id },
                    .uv_ao    = { k_u[k], k_v[r], k_ao[r] * ao_mul[k], sss_w },
                };
            }
        }
        for (int r = 0; r < 3; ++r) {
            for (int k = 0; k < 4; ++k) {
                int kn = (k + 1) & 3;
                fv_push_quad(b, ring[r][k], ring[r][kn], ring[r + 1][kn], ring[r + 1][k]);
            }
        }
        // Close rounded 3D tip apex seamlessly
        fv_push_tri(b, ring[3][0], ring[3][1], ring[3][2]);
        fv_push_tri(b, ring[3][0], ring[3][2], ring[3][3]);
        return;
    }

    // LOD1: Ultra-lean 3D cupped sculpted diamond-cup petal (base -> 3-col cupped mid -> pointed tip = ONLY 4 tris / 12 verts!)
    // Still genuinely 3D V-cupped with curved radial & transverse normals — 3x faster than 36-vert strip!
    {
        float dr = pr[3] - pr[0];
        float dy = py[3] - py[0];
        float unx = -ca * dy, uny = dr + 0.015f, unz = -sa * dy;
        float unl = sqrtf(unx * unx + uny * uny + unz * unz);
        if (unl < 1.0e-5f) { unx = 0.0f; uny = 1.0f; unz = 0.0f; unl = 1.0f; }
        unx /= unl; uny /= unl; unz /= unl;

        float r_mid = 0.5f * (pr[1] + pr[2]);
        float y_mid = 0.5f * (py[1] + py[2]);
        float w_mid = fmaxf(pw[1], pw[2]);
        float cup   = cup_depth * 0.95f;

        float lp[5][3] = {
            { ca * pr[0],                              py[0],                       sa * pr[0] },
            { ca * r_mid - tx * w_mid + unx * cup,     y_mid + uny * cup,           sa * r_mid - tz * w_mid + unz * cup },
            { ca * r_mid - unx * (cup * 0.35f),        y_mid - uny * (cup * 0.35f), sa * r_mid - unz * (cup * 0.35f) },
            { ca * r_mid + tx * w_mid + unx * cup,     y_mid + uny * cup,           sa * r_mid + tz * w_mid + unz * cup },
            { ca * pr[3] + unx * (cup * 0.25f),        py[3] + uny * (cup * 0.25f), sa * pr[3] + unz * (cup * 0.25f) },
        };
        float ln[5][3] = {
            { unx,                      uny,         unz                      },
            { unx * 0.85f + tx * 0.52f, uny * 0.85f, unz * 0.85f + tz * 0.52f },
            { unx,                      uny,         unz                      },
            { unx * 0.85f - tx * 0.52f, uny * 0.85f, unz * 0.85f - tz * 0.52f },
            { unx,                      uny,         unz                      },
        };
        static const float ku5[5]  = { 0.50f, 0.05f, 0.50f, 0.95f, 0.50f };
        static const float kv5[5]  = { 0.00f, 0.54f, 0.54f, 0.54f, 1.00f };
        static const float kao5[5] = { 0.58f, 0.92f, 0.84f, 0.92f, 1.00f };
        FloraVertex v5[5];
        for (int k = 0; k < 5; ++k) {
            v3_norm(ln[k]);
            float wp[3], wn[3];
            rot_tilt_x(lp[k], ct, st, wp);
            rot_tilt_x(ln[k], ct, st, wn);
            v5[k] = (FloraVertex){
                .pos_flex = { cen[0] + wp[0], cen[1] + wp[1], cen[2] + wp[2], flex },
                .nrm_part = { wn[0], wn[1], wn[2], part_id },
                .uv_ao    = { ku5[k], kv5[k], kao5[k], sss_w },
            };
        }
        fv_push_tri(b, v5[0], v5[1], v5[2]);
        fv_push_tri(b, v5[0], v5[2], v5[3]);
        fv_push_tri(b, v5[1], v5[4], v5[2]);
        fv_push_tri(b, v5[2], v5[4], v5[3]);
    }
}

// 4. Solid 3D Geodesic Dome / Cone / Seed Receptacle (multi-ring closed hemisphere or coneflower dome!)
static void add_solid_dome(FloraVBuf *b, const float cen[3], float tilt_x,
                           float r_base, float h_dome, float top_flat,
                           int sides, int rings, float flex, float part_id, float sss_w) {
    const float ct = cosf(tilt_x), st = sinf(tilt_x);
    for (int r = 0; r < rings; ++r) {
        float t0 = (float)r / (float)rings;
        float t1 = (float)(r + 1) / (float)rings;
        float rad0 = r_base * cosf(t0 * (k_pi * 0.5f * (1.0f - top_flat)));
        float rad1 = (r + 1 == rings && top_flat <= 0.01f)
            ? 0.0f
            : r_base * cosf(t1 * (k_pi * 0.5f * (1.0f - top_flat)));
        float y0 = h_dome * sinf(t0 * (k_pi * 0.5f));
        float y1 = h_dome * sinf(t1 * (k_pi * 0.5f));

        for (int s = 0; s < sides; ++s) {
            float a0 = 2.0f * k_pi * (float)s / (float)sides;
            float a1 = 2.0f * k_pi * (float)(s + 1) / (float)sides;
            float c0 = cosf(a0), s0 = sinf(a0), c1 = cosf(a1), s1 = sinf(a1);

            float p[4][3] = {
                { c0 * rad0, y0, s0 * rad0 },
                { c1 * rad0, y0, s1 * rad0 },
                { c1 * rad1, y1, s1 * rad1 },
                { c0 * rad1, y1, s0 * rad1 },
            };
            float n[4][3] = {
                { c0 * (1.0f - 0.5f * t0), 0.35f + 0.65f * t0, s0 * (1.0f - 0.5f * t0) },
                { c1 * (1.0f - 0.5f * t0), 0.35f + 0.65f * t0, s1 * (1.0f - 0.5f * t0) },
                { c1 * (1.0f - 0.5f * t1), 0.35f + 0.65f * t1, s1 * (1.0f - 0.5f * t1) },
                { c0 * (1.0f - 0.5f * t1), 0.35f + 0.65f * t1, s0 * (1.0f - 0.5f * t1) },
            };
            FloraVertex v[4];
            for (int k = 0; k < 4; ++k) {
                v3_norm(n[k]);
                float wp[3], wn[3];
                rot_tilt_x(p[k], ct, st, wp);
                rot_tilt_x(n[k], ct, st, wn);
                v[k] = (FloraVertex){
                    .pos_flex = { cen[0] + wp[0], cen[1] + wp[1], cen[2] + wp[2], flex },
                    .nrm_part = { wn[0], wn[1], wn[2], part_id },
                    .uv_ao    = { 0.5f + 0.5f * p[k][0] / fmaxf(r_base, 1e-4f),
                                  0.5f + 0.5f * p[k][2] / fmaxf(r_base, 1e-4f),
                                  0.72f + 0.28f * ((k >= 2) ? t1 : t0), sss_w },
                };
            }
            if (rad1 < 1.0e-5f) {
                fv_push_tri(b, v[0], v[1], v[2]);
            } else {
                fv_push_quad(b, v[0], v[1], v[2], v[3]);
            }
        }
    }
    if (top_flat > 0.01f) {
        // Close flat lotus seed receptacle top
        float rad = r_base * cosf(k_pi * 0.5f * (1.0f - top_flat));
        float top_c[3] = { 0.0f, h_dome, 0.0f }, wn_t[3];
        float n_up[3] = { 0.0f, 1.0f, 0.0f }, wp_c[3];
        rot_tilt_x(top_c, ct, st, wp_c);
        rot_tilt_x(n_up, ct, st, wn_t);
        FloraVertex vc = { { cen[0] + wp_c[0], cen[1] + wp_c[1], cen[2] + wp_c[2], flex }, { wn_t[0], wn_t[1], wn_t[2], part_id }, { 0.5f, 0.5f, 1.0f, sss_w } };
        for (int s = 0; s < sides; ++s) {
            float a0 = 2.0f * k_pi * (float)s / (float)sides;
            float a1 = 2.0f * k_pi * (float)(s + 1) / (float)sides;
            float l0[3] = { cosf(a0) * rad, h_dome, sinf(a0) * rad };
            float l1[3] = { cosf(a1) * rad, h_dome, sinf(a1) * rad };
            float w0[3], w1[3];
            rot_tilt_x(l0, ct, st, w0); rot_tilt_x(l1, ct, st, w1);
            FloraVertex v0 = { { cen[0] + w0[0], cen[1] + w0[1], cen[2] + w0[2], flex }, { wn_t[0], wn_t[1], wn_t[2], part_id }, { 0.5f + 0.5f * cosf(a0), 0.5f + 0.5f * sinf(a0), 0.96f, sss_w } };
            FloraVertex v1 = { { cen[0] + w1[0], cen[1] + w1[1], cen[2] + w1[2], flex }, { wn_t[0], wn_t[1], wn_t[2], part_id }, { 0.5f + 0.5f * cosf(a1), 0.5f + 0.5f * sinf(a1), 0.96f, sss_w } };
            fv_push_tri(b, vc, v0, v1);
        }
    }
}

// 5. True 3D Double-Walled Thick-Rimmed Bell (Bluebell & Foxglove!)
//    LOD0 builds outer bell shell + thick rolled lip ring + recessed inner wall so looking up
//    inside a bell at 0.30 m reveals genuine wall thickness and speckled inner throat!
static void add_solid_bell(FloraVBuf *b, const float attach[3], const float dir_in[3],
                           float length, float r_base, float r_mid, float r_mouth,
                           float wall_t, float flare_tip, float flex, float part_id, uint32_t lod) {
    float d[3] = { dir_in[0], dir_in[1], dir_in[2] };
    v3_norm(d);
    float ref[3] = { (fabsf(d[0]) < 0.85f) ? 1.0f : 0.0f, 0.0f, (fabsf(d[0]) < 0.85f) ? 0.0f : 1.0f };
    float u[3] = { d[1] * ref[2] - d[2] * ref[1], d[2] * ref[0] - d[0] * ref[2], d[0] * ref[1] - d[1] * ref[0] };
    v3_norm(u);
    float v[3] = { d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0] };

    const int sides = (lod == 0u) ? 7 : 5;
    const int rings = (lod == 0u) ? 3 : 2;
    const float t_ring[4] = { 0.0f, 0.42f, 0.78f, 1.0f };
    const float r_ring[4] = { r_base, r_mid, r_mouth, r_mouth * flare_tip };
    const float ao_ring[4]= { 0.54f, 0.82f, 0.96f, 1.00f };

    for (int i = 0; i < sides; ++i) {
        float a0 = 2.0f * k_pi * (float)i / (float)sides;
        float a1 = 2.0f * k_pi * (float)(i + 1) / (float)sides;
        float c0 = cosf(a0), s0 = sinf(a0), c1 = cosf(a1), s1 = sinf(a1);
        float u0 = (float)i / (float)sides, u1 = (float)(i + 1) / (float)sides;
        float n0[3] = { u[0] * c0 + v[0] * s0, u[1] * c0 + v[1] * s0, u[2] * c0 + v[2] * s0 };
        float n1[3] = { u[0] * c1 + v[0] * s1, u[1] * c1 + v[1] * s1, u[2] * c1 + v[2] * s1 };

        // Outer sculpted bell wall
        for (int k = 0; k < rings; ++k) {
            int ka = (rings == 2 && k == 1) ? 1 : k;
            int kb = (rings == 2 && k == 1) ? 3 : (k + 1);
            float radA = r_ring[ka], radB = r_ring[kb];
            float lenA = t_ring[ka] * length, lenB = t_ring[kb] * length;
            float sc0  = (kb == 3) ? 1.10f : 1.0f;
            float sc1  = (kb == 3) ? 0.92f : 1.0f;
            float rB0  = radB * sc0, rB1 = radB * sc1;

            FloraVertex q0 = { { attach[0] + d[0] * lenA + n0[0] * radA, attach[1] + d[1] * lenA + n0[1] * radA, attach[2] + d[2] * lenA + n0[2] * radA, flex }, { n0[0], n0[1], n0[2], part_id }, { u0, t_ring[ka], ao_ring[ka], 1.0f } };
            FloraVertex q1 = { { attach[0] + d[0] * lenA + n1[0] * radA, attach[1] + d[1] * lenA + n1[1] * radA, attach[2] + d[2] * lenA + n1[2] * radA, flex }, { n1[0], n1[1], n1[2], part_id }, { u1, t_ring[ka], ao_ring[ka], 1.0f } };
            FloraVertex q2 = { { attach[0] + d[0] * lenB + n1[0] * rB1,  attach[1] + d[1] * lenB + n1[1] * rB1,  attach[2] + d[2] * lenB + n1[2] * rB1,  flex }, { n1[0], n1[1], n1[2], part_id }, { u1, t_ring[kb], ao_ring[kb], 1.0f } };
            FloraVertex q3 = { { attach[0] + d[0] * lenB + n0[0] * rB0,  attach[1] + d[1] * lenB + n0[1] * rB0,  attach[2] + d[2] * lenB + n0[2] * rB0,  flex }, { n0[0], n0[1], n0[2], part_id }, { u0, t_ring[kb], ao_ring[kb], 1.0f } };
            fv_push_quad(b, q0, q1, q2, q3);
        }

        if (lod == 0u) {
            // Thick rolled lip rim + recessed inner bell throat wall (true physical 3D wall thickness!)
            float r_out0 = r_ring[3] * 1.10f, r_out1 = r_ring[3] * 0.92f;
            float r_in0  = fmaxf(0.002f, r_out0 - wall_t);
            float r_in1  = fmaxf(0.002f, r_out1 - wall_t);
            float r_deep = fmaxf(0.002f, r_mid * 0.72f);
            float l_lip  = length;
            float l_deep = length * 0.24f;

            // Thick mouth lip facing forward along bell axis `d`
            FloraVertex m0 = { { attach[0] + d[0] * l_lip + n0[0] * r_out0, attach[1] + d[1] * l_lip + n0[1] * r_out0, attach[2] + d[2] * l_lip + n0[2] * r_out0, flex }, { d[0], d[1], d[2], part_id }, { u0, 1.0f, 1.00f, 1.0f } };
            FloraVertex m1 = { { attach[0] + d[0] * l_lip + n1[0] * r_out1, attach[1] + d[1] * l_lip + n1[1] * r_out1, attach[2] + d[2] * l_lip + n1[2] * r_out1, flex }, { d[0], d[1], d[2], part_id }, { u1, 1.0f, 1.00f, 1.0f } };
            FloraVertex m2 = { { attach[0] + d[0] * l_lip + n1[0] * r_in1,  attach[1] + d[1] * l_lip + n1[1] * r_in1,  attach[2] + d[2] * l_lip + n1[2] * r_in1,  flex }, { d[0], d[1], d[2], part_id }, { u1, 0.95f, 0.92f, 1.0f } };
            FloraVertex m3 = { { attach[0] + d[0] * l_lip + n0[0] * r_in0,  attach[1] + d[1] * l_lip + n0[1] * r_in0,  attach[2] + d[2] * l_lip + n0[2] * r_in0,  flex }, { d[0], d[1], d[2], part_id }, { u0, 0.95f, 0.92f, 1.0f } };
            fv_push_quad(b, m0, m1, m2, m3);

            // Recessed inner throat wall (inward-facing normals!)
            FloraVertex t0 = { { attach[0] + d[0] * l_lip  + n0[0] * r_in0,  attach[1] + d[1] * l_lip  + n0[1] * r_in0,  attach[2] + d[2] * l_lip  + n0[2] * r_in0,  flex }, { -n0[0], -n0[1], -n0[2], part_id }, { u0, 0.90f, 0.85f, 1.0f } };
            FloraVertex t1 = { { attach[0] + d[0] * l_lip  + n1[0] * r_in1,  attach[1] + d[1] * l_lip  + n1[1] * r_in1,  attach[2] + d[2] * l_lip  + n1[2] * r_in1,  flex }, { -n1[0], -n1[1], -n1[2], part_id }, { u1, 0.90f, 0.85f, 1.0f } };
            FloraVertex t2 = { { attach[0] + d[0] * l_deep + n1[0] * r_deep, attach[1] + d[1] * l_deep + n1[1] * r_deep, attach[2] + d[2] * l_deep + n1[2] * r_deep, flex }, { -n1[0], -n1[1], -n1[2], part_id }, { u1, 0.25f, 0.42f, 0.85f } };
            FloraVertex t3 = { { attach[0] + d[0] * l_deep + n0[0] * r_deep, attach[1] + d[1] * l_deep + n0[1] * r_deep, attach[2] + d[2] * l_deep + n0[2] * r_deep, flex }, { -n0[0], -n0[1], -n0[2], part_id }, { u0, 0.25f, 0.42f, 0.85f } };
            fv_push_quad(b, t0, t1, t2, t3);
        }
    }
}

// 6. True 3D Solid Spindle / Teardrop Floret Bud (closed 4-sided 3D diamond-spindle for Lavender & buds!)
static void add_solid_bud(FloraVBuf *b, const float base[3], const float dir_in[3],
                          float len, float rad, float flex, float part_id) {
    float d[3] = { dir_in[0], dir_in[1], dir_in[2] };
    v3_norm(d);
    float ref[3] = { (fabsf(d[0]) < 0.85f) ? 1.0f : 0.0f, 0.0f, (fabsf(d[0]) < 0.85f) ? 0.0f : 1.0f };
    float u[3] = { d[1] * ref[2] - d[2] * ref[1], d[2] * ref[0] - d[0] * ref[2], d[0] * ref[1] - d[1] * ref[0] };
    v3_norm(u);
    float v[3] = { d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0] };

    float mid[3] = { base[0] + d[0] * (len * 0.48f), base[1] + d[1] * (len * 0.48f), base[2] + d[2] * (len * 0.48f) };
    float tip[3] = { base[0] + d[0] * len,           base[1] + d[1] * len,           base[2] + d[2] * len           };

    FloraVertex vb = { { base[0], base[1], base[2], flex }, { -d[0], -d[1], -d[2], part_id }, { 0.5f, 0.0f, 0.58f, 0.90f } };
    FloraVertex vt = { { tip[0],  tip[1],  tip[2],  flex }, {  d[0],  d[1],  d[2], part_id }, { 0.5f, 1.0f, 1.00f, 1.00f } };
    FloraVertex eq[4];
    for (int k = 0; k < 4; ++k) {
        float a = (float)k * (k_pi * 0.5f);
        float c = cosf(a), s = sinf(a);
        float n[3] = { u[0] * c + v[0] * s, u[1] * c + v[1] * s, u[2] * c + v[2] * s };
        eq[k] = (FloraVertex){
            .pos_flex = { mid[0] + n[0] * rad, mid[1] + n[1] * rad, mid[2] + n[2] * rad, flex },
            .nrm_part = { n[0], n[1], n[2], part_id },
            .uv_ao    = { (float)k * 0.25f, 0.52f, 0.88f, 0.98f },
        };
    }
    for (int k = 0; k < 4; ++k) {
        int kn = (k + 1) & 3;
        fv_push_tri(b, vb, eq[kn], eq[k]);
        fv_push_tri(b, eq[k], eq[kn], vt);
    }
}

// 7. True 3D Curved Filament + Plump 3D Pollen Anther Capsule (Lilies, Tulips, Poppies!)
static void add_solid_stamen(FloraVBuf *b, const float cen[3], float tilt_x, float ang,
                             float r_tip, float y_tip, float r_fil, float anth_len, float anth_rad,
                             float flex, float part_id) {
    const float ct = cosf(tilt_x), st = sinf(tilt_x);
    const float ca = cosf(ang),    sa = sinf(ang);
    float l0[3] = { ca * 0.004f, 0.008f, sa * 0.004f };
    float l1[3] = { ca * r_tip,  y_tip,  sa * r_tip  };
    float w0[3], w1[3];
    rot_tilt_x(l0, ct, st, w0); rot_tilt_x(l1, ct, st, w1);
    float p0[3] = { cen[0] + w0[0], cen[1] + w0[1], cen[2] + w0[2] };
    float p1[3] = { cen[0] + w1[0], cen[1] + w1[1], cen[2] + w1[2] };
    float dir[3] = { p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2] };
    float flen = sqrtf(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    // Slender 3D stalk spindle + plump 3D pollen anther capsule at tip
    add_solid_bud(b, p0, dir, flen, r_fil, flex, part_id);
    float anth_dir[3] = { -sa, 0.35f, ca };
    float abase[3] = { p1[0] - anth_dir[0] * anth_len * 0.5f, p1[1] - anth_dir[1] * anth_len * 0.5f, p1[2] - anth_dir[2] * anth_len * 0.5f };
    add_solid_bud(b, abase, anth_dir, anth_len, anth_rad, flex, part_id);
}

// ------------------------------------------------------------------ All 14 Dual-LOD Volumetric 3D Meshes

// Mesh 0: True 3D V-Creased Arched Grass / Mossy Reed Blade
static void build_mesh_grass(FloraVBuf *b, uint32_t lod) {
    const int   segs = (lod == 0u) ? 4 : 2;
    const float h    = 0.56f;
    const float w0   = 0.020f;
    if (lod == 0u) {
        // 3-column V-creased 3D blade profile (central ridge + sloped wings)
        FloraVertex row[5][3];
        for (int i = 0; i <= segs; ++i) {
            float t  = (float)i / (float)segs;
            float y  = t * h;
            float z  = t * t * 0.16f;
            float hw = w0 * (1.0f - t * 0.90f);
            float kr = hw * 0.42f; // 3D central V-crease depth
            float ao = 0.22f + 0.78f * t;
            row[i][0] = (FloraVertex){ { -hw,  y, z + kr, t }, { -0.55f, 0.32f, -0.77f, 0.0f }, { 0.0f, t, ao, 0.82f } };
            row[i][1] = (FloraVertex){ { 0.0f, y, z,      t }, {  0.00f, 0.38f, -0.92f, 0.0f }, { 0.5f, t, ao * 0.92f, 0.72f } };
            row[i][2] = (FloraVertex){ {  hw,  y, z + kr, t }, {  0.55f, 0.32f, -0.77f, 0.0f }, { 1.0f, t, ao, 0.82f } };
        }
        for (int i = 0; i < segs; ++i) {
            fv_push_quad(b, row[i][0], row[i][1], row[i + 1][1], row[i + 1][0]);
            fv_push_quad(b, row[i][1], row[i][2], row[i + 1][2], row[i + 1][1]);
        }
        return;
    }
    // LOD1: lean arched tapered blade (6 tris)
    for (int i = 0; i < segs; ++i) {
        float t0 = (float)i / (float)segs, t1 = (float)(i + 1) / (float)segs;
        float y0 = t0 * h, y1 = t1 * h;
        float z0 = t0 * t0 * 0.16f, z1 = t1 * t1 * 0.16f;
        float hw0 = w0 * (1.0f - t0 * 0.92f), hw1 = w0 * (1.0f - t1 * 0.92f);
        float ao0 = 0.22f + 0.78f * t0, ao1 = 0.22f + 0.78f * t1;
        FloraVertex a0 = { { -hw0, y0, z0, t0 }, { -0.25f, 0.35f, -0.90f, 0.0f }, { 0.0f, t0, ao0, 0.75f } };
        FloraVertex b0 = { {  hw0, y0, z0, t0 }, {  0.25f, 0.35f, -0.90f, 0.0f }, { 1.0f, t0, ao0, 0.75f } };
        FloraVertex b1 = { {  hw1, y1, z1, t1 }, {  0.25f, 0.45f, -0.85f, 0.0f }, { 1.0f, t1, ao1, 0.90f } };
        FloraVertex a1 = { { -hw1, y1, z1, t1 }, { -0.25f, 0.45f, -0.85f, 0.0f }, { 0.0f, t1, ao1, 0.90f } };
        fv_push_quad(b, a0, b0, b1, a1);
    }
}

// Mesh 1: Classic Oxeye Daisy / Cosmos (tubular stem + calyx + solid 3D dome + 11 volumetric cupped petals)
static void build_mesh_daisy(FloraVBuf *b, uint32_t lod) {
    const float h = 0.62f, az = -0.06f;
    add_stem_with_leaves(b, h, 0.0072f, az, lod, true);
    const float cen[3] = { 0.0f, h, az };
    add_solid_dome(b, cen, -0.62f, 0.022f, 0.015f, 0.0f, (lod == 0u) ? 8 : 6, (lod == 0u) ? 2 : 1, 1.0f, 2.0f, 0.25f);
    const int n_p = (lod == 0u) ? 11 : 9;
    const float pr[4] = { 0.014f, 0.036f, 0.062f, 0.078f };
    const float py[4] = { 0.001f, 0.008f, 0.014f, 0.013f };
    const float pw[4] = { 0.005f, 0.015f, 0.016f, 0.005f };
    for (int i = 0; i < n_p; ++i) {
        add_solid_petal(b, cen, -0.62f, 2.0f * k_pi * (float)i / (float)n_p,
                        pr, py, pw, 0.0038f, 0.0045f, 1.0f, 1.0f, 1.0f, 0.0f, lod);
    }
}

// Mesh 2: Lush Double-Layer Rosette (Marigold / Ranunculus — 2 staggered rings of plump solid 3D petals!)
static void build_mesh_rosette(FloraVBuf *b, uint32_t lod) {
    const float h = 0.56f, az = -0.05f;
    add_stem_with_leaves(b, h, 0.0076f, az, lod, true);
    const float cen[3] = { 0.0f, h, az };
    add_solid_dome(b, cen, -0.56f, 0.019f, 0.016f, 0.0f, (lod == 0u) ? 8 : 6, (lod == 0u) ? 2 : 1, 1.0f, 2.0f, 0.25f);
    const int n1 = (lod == 0u) ? 9 : 7;
    const float pr1[4] = { 0.012f, 0.034f, 0.056f, 0.070f };
    const float py1[4] = { 0.000f, 0.012f, 0.022f, 0.020f };
    const float pw1[4] = { 0.007f, 0.019f, 0.020f, 0.007f };
    for (int i = 0; i < n1; ++i) {
        add_solid_petal(b, cen, -0.56f, 2.0f * k_pi * (float)i / (float)n1,
                        pr1, py1, pw1, 0.0048f, 0.0070f, 1.0f, 1.0f, 1.0f, 0.0f, lod);
    }
    const int n2 = (lod == 0u) ? 7 : 5;
    const float cen2[3] = { 0.0f, h + 0.010f, az - 0.006f };
    const float pr2[4] = { 0.008f, 0.024f, 0.040f, 0.048f };
    const float py2[4] = { 0.004f, 0.018f, 0.030f, 0.028f };
    const float pw2[4] = { 0.006f, 0.015f, 0.015f, 0.005f };
    for (int i = 0; i < n2; ++i) {
        add_solid_petal(b, cen2, -0.56f, 2.0f * k_pi * (float)i / (float)n2 + k_pi / (float)n2,
                        pr2, py2, pw2, 0.0042f, 0.0075f, 1.0f, 1.0f, 1.0f, 0.0f, lod);
    }
}

// Mesh 3: Airy Wild Meadow Umbel (slender tubular stem + 6 3D branched pedicels + 3D cupped starry florets)
static void build_mesh_umbel(FloraVBuf *b, uint32_t lod) {
    const float h = 0.86f, az = -0.04f;
    add_stem_with_leaves(b, h * 0.88f, 0.0052f, az, lod, false);
    static const float k_off[6][3] = {
        {  0.000f, 0.115f,  0.000f },
        {  0.038f, 0.072f,  0.022f },
        { -0.036f, 0.082f,  0.018f },
        {  0.026f, 0.052f, -0.032f },
        { -0.030f, 0.042f, -0.026f },
        {  0.006f, 0.018f,  0.036f },
    };
    const float stem_top[3] = { 0.0f, h * 0.88f, az };
    const int nf = (lod == 0u) ? 6 : 4;
    const float pr[4] = { 0.003f, 0.008f, 0.014f, 0.018f };
    const float py[4] = { 0.000f, 0.003f, 0.005f, 0.004f };
    const float pw[4] = { 0.002f, 0.005f, 0.005f, 0.0015f };
    for (int i = 0; i < nf; ++i) {
        float cen[3] = { k_off[i][0], h * 0.88f + k_off[i][1], az + k_off[i][2] };
        float pdir[3] = { cen[0] - stem_top[0], cen[1] - stem_top[1], cen[2] - stem_top[2] };
        float plen = sqrtf(pdir[0] * pdir[0] + pdir[1] * pdir[1] + pdir[2] * pdir[2]);
        add_solid_bud(b, stem_top, pdir, plen, 0.0022f, 0.95f, 0.0f);
        add_solid_dome(b, cen, -0.45f, 0.006f, 0.004f, 0.0f, 5, 1, 1.0f, 2.0f, 0.30f);
        for (int p = 0; p < 5; ++p) {
            add_solid_petal(b, cen, -0.45f, (float)p * (2.0f * k_pi / 5.0f) + (float)i,
                            pr, py, pw, 0.0020f, 0.0020f, 1.0f, 1.0f, 1.0f, 0.0f, 1u);
        }
    }
}

// Mesh 4: Velvet Cup Tulip (thick tubular stem + broad clasping 3D leaves + 6 fleshy cupped goblet petals + 3D stamens!)
static void build_mesh_tulip(FloraVBuf *b, uint32_t lod) {
    const float h = 0.56f, az = -0.04f;
    add_tubular_stem(b, h, 0.0095f, 0.0075f, az, lod, true);
    // 2 broad upright sheathing 3D tulip leaves clasping lower stem
    add_volumetric_leaf(b, 0.04f, 0.0f,  0.35f, 0.34f, 0.036f, 0.24f, 0.03f, 0.38f, lod);
    add_volumetric_leaf(b, 0.06f, 0.0f,  3.15f, 0.30f, 0.032f, 0.22f, 0.03f, 0.42f, lod);

    const float cup[3] = { 0.0f, h - 0.01f, az };
    const float out_r[4] = { 0.007f, 0.040f, 0.044f, 0.030f };
    const float out_y[4] = { 0.000f, 0.036f, 0.086f, 0.118f };
    const float out_w[4] = { 0.011f, 0.031f, 0.028f, 0.007f };
    for (int i = 0; i < 3; ++i) {
        add_solid_petal(b, cup, -0.26f, (float)i * (2.0f * k_pi / 3.0f) + 0.35f,
                        out_r, out_y, out_w, 0.0065f, 0.012f, 1.0f, 1.0f, 1.0f, 0.0f, lod);
    }
    const float in_r[4]  = { 0.005f, 0.032f, 0.035f, 0.022f };
    const float in_y[4]  = { 0.004f, 0.040f, 0.090f, 0.122f };
    const float in_w[4]  = { 0.010f, 0.027f, 0.024f, 0.006f };
    for (int i = 0; i < 3; ++i) {
        add_solid_petal(b, cup, -0.26f, (float)i * (2.0f * k_pi / 3.0f) + 0.35f + k_pi / 3.0f,
                        in_r, in_y, in_w, 0.0058f, 0.011f, 1.0f, 1.0f, 1.0f, 0.0f, lod);
    }
    if (lod == 0u) {
        for (int i = 0; i < 3; ++i) {
            add_solid_stamen(b, cup, -0.26f, (float)i * 2.094f, 0.010f, 0.072f, 0.0028f, 0.016f, 0.0045f, 1.0f, 2.0f);
        }
    }
}

// Mesh 5: Starlight Trumpet Lily (tubular stem + 3 lance leaves + 6 fleshy recurved solid 3D tepals + 6 3D anther stamens!)
static void build_mesh_lily(FloraVBuf *b, uint32_t lod) {
    const float h = 0.74f, az = -0.07f;
    add_stem_with_leaves(b, h, 0.0085f, az, lod, true);
    const float cen[3] = { 0.0f, h, az };
    const float tep_r[4] = { 0.008f, 0.046f, 0.100f, 0.135f };
    const float tep_y[4] = { 0.000f, 0.044f, 0.064f, 0.036f };
    const float tep_w[4] = { 0.009f, 0.024f, 0.027f, 0.003f };
    for (int i = 0; i < 6; ++i) {
        float ang = (float)i * (k_pi / 3.0f) + 0.20f;
        float stg = (i % 2 == 0) ? 0.0f : 0.006f;
        float rm[4] = { tep_r[0], tep_r[1] + stg, tep_r[2] + stg, tep_r[3] + stg };
        add_solid_petal(b, cen, -0.78f, ang, rm, tep_y, tep_w, 0.0055f, 0.0095f, 1.0f, 1.0f, 1.0f, 0.004f, lod);
    }
    const int n_st = (lod == 0u) ? 6 : 3;
    for (int i = 0; i < n_st; ++i) {
        float ang = (float)i * (2.0f * k_pi / (float)n_st) + 0.52f;
        add_solid_stamen(b, cen, -0.78f, ang, 0.038f, 0.098f, 0.0022f, 0.018f, 0.0052f, 1.0f, 2.0f);
    }
}

// Mesh 6: Tall Spire Lavender (tubular stem + 9 dense spiral tiers of solid 3D spindle florets!)
static void build_mesh_lavender(FloraVBuf *b, uint32_t lod) {
    const float h = 0.84f, az = -0.05f;
    add_stem_with_leaves(b, h * 0.94f, 0.0055f, az, lod, false);
    const int tiers = (lod == 0u) ? 9 : 6;
    for (int t = 0; t < tiers; ++t) {
        float ft    = (float)t / (float)(tiers - 1);
        float fy    = 0.54f + ft * 0.32f;
        float fz    = (fy / h) * (fy / h) * az;
        float taper = 1.0f - 0.52f * ft;
        float flex  = fminf(1.0f, fy / h);
        const int florets = (t == tiers - 1) ? 3 : ((lod == 0u) ? 5 : 4);
        for (int k = 0; k < florets; ++k) {
            float ang = (float)k * (2.0f * k_pi / (float)florets) + (float)t * 0.72f;
            float base[3] = { cosf(ang) * 0.005f, fy, fz + sinf(ang) * 0.005f };
            float dir[3]  = { cosf(ang) * 0.62f, 0.78f, sinf(ang) * 0.62f };
            add_solid_bud(b, base, dir, 0.036f * taper, 0.0105f * taper, flex, 1.0f);
        }
    }
}

// Mesh 7: Nodding Woodland Bluebell (curved 3D tubular shepherd's-crook stem + 5 double-walled 3D lantern bells!)
static void build_mesh_bluebell(FloraVBuf *b, uint32_t lod) {
    const int sides = (lod == 0u) ? 5 : 3;
    const int segs  = (lod == 0u) ? 6 : 4;
    const float r_s = 0.0052f;
    for (int i = 0; i < segs; ++i) {
        float t0 = (float)i / (float)segs, t1 = (float)(i + 1) / (float)segs;
        float y0 = 0.62f * sinf(t0 * 1.72f), y1 = 0.62f * sinf(t1 * 1.72f);
        float z0 = -0.22f * t0 * t0,         z1 = -0.22f * t1 * t1;
        float r0 = r_s * (1.0f - 0.32f * t0), r1 = r_s * (1.0f - 0.32f * t1);
        float ao0 = 0.30f + 0.62f * t0, ao1 = 0.30f + 0.62f * t1;
        for (int s = 0; s < sides; ++s) {
            float a0 = 2.0f * k_pi * (float)s / (float)sides, a1 = 2.0f * k_pi * (float)(s + 1) / (float)sides;
            float c0 = cosf(a0), s0 = sinf(a0), c1 = cosf(a1), s1 = sinf(a1);
            FloraVertex v0 = { { c0 * r0, y0, z0 + s0 * r0, t0 }, { c0, 0.15f, s0, 0.0f }, { 0.0f, t0, ao0, 0.55f } };
            FloraVertex v1 = { { c1 * r0, y0, z0 + s1 * r0, t0 }, { c1, 0.15f, s1, 0.0f }, { 1.0f, t0, ao0, 0.55f } };
            FloraVertex v2 = { { c1 * r1, y1, z1 + s1 * r1, t1 }, { c1, 0.15f, s1, 0.0f }, { 1.0f, t1, ao1, 0.65f } };
            FloraVertex v3 = { { c0 * r1, y1, z1 + s0 * r1, t1 }, { c0, 0.15f, s0, 0.0f }, { 0.0f, t1, ao1, 0.65f } };
            fv_push_quad(b, v0, v1, v2, v3);
        }
    }
    add_volumetric_leaf(b, 0.02f, 0.0f, 0.70f, 0.22f, 0.015f, 0.18f, 0.10f, 0.35f, lod);
    add_volumetric_leaf(b, 0.02f, 0.0f, 2.40f, 0.20f, 0.014f, 0.16f, 0.09f, 0.35f, lod);

    static const float k_bt[5] = { 0.48f, 0.62f, 0.75f, 0.88f, 0.99f };
    const int nb = (lod == 0u) ? 5 : 4;
    for (int i = 0; i < nb; ++i) {
        float t  = k_bt[i];
        float sx = ((i % 2 == 0) ? 1.0f : -1.0f) * 0.016f;
        float sy = 0.62f * sinf(t * 1.72f);
        float sz = -0.22f * t * t - 0.012f;
        float sc = 1.10f - 0.30f * (float)i / 4.0f;
        float att[3] = { sx, sy, sz };
        float dir[3] = { sx * 1.8f, -0.92f, -0.38f };
        add_solid_bell(b, att, dir, 0.070f * sc, 0.0055f * sc, 0.017f * sc,
                       0.025f * sc, 0.0038f * sc, 1.32f, t, 1.0f, lod);
    }
}

// Mesh 8: Silken Bowl Wild Poppy (tubular stem + calyx + velvet 3D seed crown + 4 crinkled volumetric saucer petals!)
static void build_mesh_poppy(FloraVBuf *b, uint32_t lod) {
    const float h = 0.64f, az = -0.07f;
    add_stem_with_leaves(b, h, 0.0068f, az, lod, true);
    const float cen[3] = { 0.0f, h, az };
    add_solid_dome(b, cen, -0.58f, 0.025f, 0.022f, 0.15f, (lod == 0u) ? 8 : 6, (lod == 0u) ? 2 : 1, 1.0f, 2.0f, 0.20f);
    const float pr[4] = { 0.011f, 0.045f, 0.080f, 0.096f };
    const float py[4] = { 0.002f, 0.024f, 0.045f, 0.048f };
    const float pw[4] = { 0.014f, 0.049f, 0.058f, 0.036f };
    for (int i = 0; i < 4; ++i) {
        float ang   = (float)i * (k_pi * 0.5f) + 0.38f;
        float y_off = (i % 2 == 0) ? 0.0f : 0.006f;
        float pym[4] = { py[0] + y_off, py[1] + y_off, py[2] + y_off, py[3] + y_off };
        add_solid_petal(b, cen, -0.58f, ang, pr, pym, pw, 0.0046f, 0.011f, 1.0f, 1.0f, 1.0f, 0.007f, lod);
    }
    if (lod == 0u) {
        for (int i = 0; i < 6; ++i) {
            add_solid_stamen(b, cen, -0.58f, (float)i * (k_pi / 3.0f), 0.026f, 0.030f, 0.0018f, 0.009f, 0.0035f, 1.0f, 2.0f);
        }
    }
}

// Mesh 9: Cathedral Foxglove Spire (tall tubular stalk + 10 graduated double-walled 3D bells + solid apex buds!)
static void build_mesh_foxglove(FloraVBuf *b, uint32_t lod) {
    const float h = 0.96f, az = -0.05f;
    add_stem_with_leaves(b, h * 0.96f, 0.0090f, az, lod, false);
    const int n_bells = (lod == 0u) ? 10 : 7;
    for (int i = 0; i < n_bells; ++i) {
        float ft  = (float)i / (float)(n_bells - 1);
        float y   = 0.44f + ft * 0.48f;
        float z   = (y / h) * (y / h) * az;
        float ang = (float)i * 1.45f - 1.1f;
        float dx  = sinf(ang) * 0.45f;
        float dz  = -fabsf(cosf(ang)) * 0.82f - 0.15f;
        float sc  = 1.15f - 0.62f * ft;
        float att[3] = { dx * 0.022f, y, z + dz * 0.022f };
        float dir[3] = { dx, -0.58f, dz };
        if (i >= n_bells - 2) {
            // Closed solid 3D buds at spire tip!
            add_solid_bud(b, att, dir, 0.052f * sc, 0.016f * sc, fminf(1.0f, y / h), 1.0f);
        } else {
            add_solid_bell(b, att, dir, 0.088f * sc, 0.0065f * sc, 0.022f * sc,
                           0.026f * sc, 0.0040f * sc, 1.12f, fminf(1.0f, y / h), 1.0f, lod);
        }
    }
}

// Mesh 10: Submerged Sacred Water Lotus (tubular aquatic stalk + thick 3D rimmed lily pad + 3 fleshy tiers of solid 3D boat petals!)
static void build_mesh_lotus(FloraVBuf *b, uint32_t lod) {
    const float h = 0.26f;
    add_tubular_stem(b, h, 0.011f, 0.010f, 0.0f, lod, true);

    // Thick 3D rimmed scalloped lily pad (upper dome + vertical 3D rolled rim edge!)
    const int pad_s = (lod == 0u) ? 10 : 7;
    const float pad_r = 0.148f;
    const float pad_t = 0.010f;
    for (int i = 0; i < pad_s; ++i) {
        float a0 = 0.30f + (2.0f * k_pi - 0.60f) * (float)i / (float)pad_s;
        float a1 = 0.30f + (2.0f * k_pi - 0.60f) * (float)(i + 1) / (float)pad_s;
        float c0 = cosf(a0), s0 = sinf(a0), c1 = cosf(a1), s1 = sinf(a1);
        FloraVertex vc = { { 0.0f, 0.048f, 0.0f, 0.12f }, { 0.0f, 1.0f, 0.0f, 3.0f }, { 0.5f, 0.0f, 0.55f, 0.65f } };
        FloraVertex p0 = { { c0 * pad_r, 0.066f, s0 * pad_r, 0.25f }, { c0 * 0.15f, 0.98f, s0 * 0.15f, 3.0f }, { 0.0f, 1.0f, 0.88f, 0.78f } };
        FloraVertex p1 = { { c1 * pad_r, 0.066f, s1 * pad_r, 0.25f }, { c1 * 0.15f, 0.98f, s1 * 0.15f, 3.0f }, { 1.0f, 1.0f, 0.88f, 0.78f } };
        fv_push_tri(b, vc, p0, p1);
        if (lod == 0u) {
            FloraVertex e0 = { { c0 * pad_r, 0.066f - pad_t, s0 * pad_r, 0.25f }, { c0, -0.15f, s0, 3.0f }, { 0.0f, 0.8f, 0.62f, 0.65f } };
            FloraVertex e1 = { { c1 * pad_r, 0.066f - pad_t, s1 * pad_r, 0.25f }, { c1, -0.15f, s1, 3.0f }, { 1.0f, 0.8f, 0.62f, 0.65f } };
            fv_push_quad(b, p0, e0, e1, p1);
        }
    }

    const float cen[3] = { 0.0f, h, 0.0f };
    add_solid_dome(b, cen, -0.30f, 0.030f, 0.024f, 0.55f, (lod == 0u) ? 8 : 6, (lod == 0u) ? 2 : 1, 0.85f, 2.0f, 0.25f);

    const int n_o = (lod == 0u) ? 8 : 6;
    const float o_r[4] = { 0.015f, 0.058f, 0.106f, 0.134f };
    const float o_y[4] = { 0.000f, 0.014f, 0.032f, 0.040f };
    const float o_w[4] = { 0.012f, 0.029f, 0.025f, 0.003f };
    for (int i = 0; i < n_o; ++i) {
        add_solid_petal(b, cen, -0.30f, (float)i * (2.0f * k_pi / (float)n_o),
                        o_r, o_y, o_w, 0.0068f, 0.010f, 0.90f, 1.0f, 1.0f, 0.0f, lod);
    }
    const int n_m = (lod == 0u) ? 8 : 6;
    const float m_r[4] = { 0.012f, 0.049f, 0.084f, 0.100f };
    const float m_y[4] = { 0.004f, 0.030f, 0.065f, 0.086f };
    const float m_w[4] = { 0.011f, 0.027f, 0.023f, 0.003f };
    for (int i = 0; i < n_m; ++i) {
        add_solid_petal(b, cen, -0.30f, (float)i * (2.0f * k_pi / (float)n_m) + k_pi / (float)n_m,
                        m_r, m_y, m_w, 0.0062f, 0.011f, 0.95f, 1.0f, 1.0f, 0.0f, lod);
    }
    const int n_i = (lod == 0u) ? 6 : 4;
    const float i_r[4] = { 0.008f, 0.030f, 0.046f, 0.044f };
    const float i_y[4] = { 0.008f, 0.036f, 0.068f, 0.088f };
    const float i_w[4] = { 0.008f, 0.020f, 0.017f, 0.003f };
    for (int i = 0; i < n_i; ++i) {
        add_solid_petal(b, cen, -0.30f, (float)i * (2.0f * k_pi / (float)n_i) + 0.15f,
                        i_r, i_y, i_w, 0.0052f, 0.010f, 1.0f, 1.0f, 1.0f, 0.0f, lod);
    }
}

// Mesh 11: Dew / Moth Orchid Spray (arching tubular stem + 3 sculpted solid 3D winged blossoms + glowing 3D labellum!)
static void build_mesh_orchid(FloraVBuf *b, uint32_t lod) {
    const float h = 0.72f, az = -0.14f;
    add_stem_with_leaves(b, h, 0.0064f, az, lod, false);
    static const float k_ot[3] = { 0.70f, 0.86f, 1.00f };
    static const float k_ox[3] = { -0.024f, 0.026f, -0.006f };
    const int n_bl = (lod == 0u) ? 3 : 2;
    for (int k = 0; k < n_bl; ++k) {
        float t = k_ot[k], sc = 1.08f - 0.16f * (float)k;
        float cen[3] = { k_ox[k], t * h, t * t * az - 0.018f };
        float tilt = -1.05f;
        const float w_r[4] = { 0.005f * sc, 0.028f * sc, 0.056f * sc, 0.072f * sc };
        const float w_y[4] = { 0.000f,      0.012f * sc, 0.016f * sc, 0.010f * sc };
        const float w_w[4] = { 0.008f * sc, 0.027f * sc, 0.033f * sc, 0.014f * sc };
        add_solid_petal(b, cen, tilt, 0.10f,        w_r, w_y, w_w, 0.0052f * sc, 0.008f * sc, t, 1.0f, 1.0f, 0.0f, lod);
        add_solid_petal(b, cen, tilt, k_pi - 0.10f, w_r, w_y, w_w, 0.0052f * sc, 0.008f * sc, t, 1.0f, 1.0f, 0.0f, lod);

        const float s_r[4] = { 0.005f * sc, 0.026f * sc, 0.050f * sc, 0.066f * sc };
        const float s_y[4] = { -0.004f * sc, 0.002f,     0.005f * sc, 0.002f };
        const float s_w[4] = { 0.007f * sc, 0.016f * sc, 0.014f * sc, 0.002f };
        add_solid_petal(b, cen, tilt,  k_pi * 0.5f,  s_r, s_y, s_w, 0.0042f * sc, 0.005f * sc, t, 1.0f, 0.95f, 0.0f, lod);
        add_solid_petal(b, cen, tilt, -0.78f,        s_r, s_y, s_w, 0.0042f * sc, 0.005f * sc, t, 1.0f, 0.95f, 0.0f, lod);
        add_solid_petal(b, cen, tilt, -k_pi + 0.78f, s_r, s_y, s_w, 0.0042f * sc, 0.005f * sc, t, 1.0f, 0.95f, 0.0f, lod);

        // Sculpted plump 3D central Orchid Labellum (part_id = 4!)
        const float l_r[4] = { 0.004f * sc, 0.016f * sc, 0.029f * sc, 0.036f * sc };
        const float l_y[4] = { 0.008f * sc, 0.022f * sc, 0.024f * sc, 0.014f * sc };
        const float l_w[4] = { 0.008f * sc, 0.016f * sc, 0.014f * sc, 0.006f * sc };
        add_solid_petal(b, cen, tilt, -k_pi * 0.5f,  l_r, l_y, l_w, 0.0065f * sc, 0.010f * sc, t, 4.0f, 0.92f, 0.0f, lod);
    }
}

// Mesh 12: Golden Meadow Coneflower / Rudbeckia (tall multi-ring solid 3D espresso cone + 13 solid reflexed golden petals!)
static void build_mesh_sunflower(FloraVBuf *b, uint32_t lod) {
    const float h = 0.76f, az = -0.06f;
    add_stem_with_leaves(b, h, 0.0088f, az, lod, true);
    const float cen[3] = { 0.0f, h, az };
    add_solid_dome(b, cen, -0.68f, 0.027f, 0.044f, 0.0f, (lod == 0u) ? 10 : 7, (lod == 0u) ? 3 : 2, 1.0f, 2.0f, 0.20f);
    const int n_p = (lod == 0u) ? 13 : 9;
    const float pr[4] = { 0.021f, 0.054f, 0.090f, 0.114f };
    const float py[4] = { 0.002f, -0.004f, -0.019f, -0.034f };
    const float pw[4] = { 0.007f, 0.016f, 0.015f, 0.004f };
    for (int i = 0; i < n_p; ++i) {
        add_solid_petal(b, cen, -0.68f, 2.0f * k_pi * (float)i / (float)n_p,
                        pr, py, pw, 0.0044f, 0.0055f, 1.0f, 1.0f, 1.0f, 0.0f, lod);
    }
}

// Mesh 13: Luminous Seed-Puff Dandelion Clock (tubular stem + solid green receptacle + 3D geodesic sphere of solid seed stars!)
static void build_mesh_dandelion(FloraVBuf *b, uint32_t lod) {
    const float h = 0.58f, az = -0.03f;
    add_stem_with_leaves(b, h, 0.0052f, az, lod, true);
    const float cen[3] = { 0.0f, h + 0.016f, az };
    add_solid_dome(b, cen, 0.0f, 0.012f, 0.010f, 0.0f, 6, 1, 1.0f, 3.0f, 0.35f);

    const int n_seeds = (lod == 0u) ? 24 : 12;
    const float golden = 2.39996323f;
    const float rad    = 0.058f;
    for (int i = 0; i < n_seeds; ++i) {
        float y = 1.0f - (2.0f * ((float)i + 0.5f) / (float)n_seeds);
        if (y < -0.78f) continue;
        float r_xz = sqrtf(fmaxf(0.0f, 1.0f - y * y));
        float th   = golden * (float)i;
        float dir[3] = { cosf(th) * r_xz, y, sinf(th) * r_xz };
        // Slender 3D radiating conical seed stalk
        float base[3] = { cen[0] + dir[0] * 0.008f, cen[1] + dir[1] * 0.008f, cen[2] + dir[2] * 0.008f };
        add_solid_bud(b, base, dir, rad - 0.008f, 0.0020f, 1.0f, 4.0f);
        // 3D cupped mini-umbrella pappus crown at outer spherical shell
        float tip[3] = { cen[0] + dir[0] * (rad - 0.006f), cen[1] + dir[1] * (rad - 0.006f), cen[2] + dir[2] * (rad - 0.006f) };
        add_solid_bud(b, tip, dir, 0.014f, 0.0125f, 1.0f, 4.0f);
    }
}

// ------------------------------------------------------------------ Meadow Floor & Palette Helpers

static float bank_floor_y(float x, float z) {
    if (z >= 10.21f) {
        return 3.072f;
    }
    if (z >= 4.95f && x > 1.24f) {
        return 0.65f;
    }
    return 0.22f * fmaxf(0.0f, fabsf(x) - 0.45f) * fmaxf(0.0f, 1.0f - fmaxf(0.0f, z) / 6.8f);
}

static float aisle_center_x(float z) {
    return 0.08f + 0.16f * sinf(z * 0.72f - 0.5f);
}

static float aisle_half_width(float z) {
    return 0.24f + 0.24f * fminf(1.0f, fmaxf(0.0f, (z - 1.2f) / 4.2f));
}

static void pick_species_color(uint64_t *rng, int species, float out_rgb[3]) {
    float jitter = rng_range(rng, 0.86f, 1.14f);
    switch (species) {
        case 1: out_rgb[0] = 0.94f * jitter; out_rgb[1] = rng_range(rng, 0.56f, 0.78f); out_rgb[2] = 0.04f; break;
        case 2: out_rgb[0] = 0.92f * jitter; out_rgb[1] = 0.95f * jitter; out_rgb[2] = 0.90f * jitter; break;
        case 3: out_rgb[0] = 0.92f * jitter; out_rgb[1] = rng_range(rng, 0.34f, 0.58f); out_rgb[2] = rng_range(rng, 0.54f, 0.74f); break;
        case 4: out_rgb[0] = rng_range(rng, 0.26f, 0.48f); out_rgb[1] = rng_range(rng, 0.14f, 0.28f); out_rgb[2] = rng_range(rng, 0.76f, 0.96f); break;
        case 5: out_rgb[0] = rng_range(rng, 0.76f, 0.95f); out_rgb[1] = rng_range(rng, 0.14f, 0.28f); out_rgb[2] = rng_range(rng, 0.05f, 0.12f); break;
        case 6: out_rgb[0] = 0.84f * jitter; out_rgb[1] = 0.88f * jitter; out_rgb[2] = 0.78f * jitter; break;
        case 7: {
            uint64_t v = rng_next(rng) % 3u;
            if (v == 0u)      { out_rgb[0] = rng_range(rng, 0.85f, 0.98f); out_rgb[1] = rng_range(rng, 0.12f, 0.26f); out_rgb[2] = rng_range(rng, 0.18f, 0.32f); }
            else if (v == 1u) { out_rgb[0] = rng_range(rng, 0.95f, 1.00f); out_rgb[1] = rng_range(rng, 0.44f, 0.64f); out_rgb[2] = rng_range(rng, 0.18f, 0.30f); }
            else              { out_rgb[0] = rng_range(rng, 0.58f, 0.78f); out_rgb[1] = rng_range(rng, 0.10f, 0.22f); out_rgb[2] = rng_range(rng, 0.48f, 0.68f); }
            break;
        }
        case 8:
            if (rng_f01(rng) < 0.62f) { out_rgb[0] = 0.94f * jitter; out_rgb[1] = 0.95f * jitter; out_rgb[2] = 0.92f * jitter; }
            else                      { out_rgb[0] = 0.94f * jitter; out_rgb[1] = rng_range(rng, 0.52f, 0.72f); out_rgb[2] = rng_range(rng, 0.66f, 0.84f); }
            break;
        case 9:  out_rgb[0] = rng_range(rng, 0.42f, 0.58f); out_rgb[1] = rng_range(rng, 0.22f, 0.38f); out_rgb[2] = rng_range(rng, 0.82f, 0.98f); break;
        case 10: out_rgb[0] = rng_range(rng, 0.16f, 0.32f); out_rgb[1] = rng_range(rng, 0.36f, 0.58f); out_rgb[2] = rng_range(rng, 0.88f, 1.00f); break;
        case 11: out_rgb[0] = rng_range(rng, 0.88f, 1.00f); out_rgb[1] = rng_range(rng, 0.08f, 0.20f); out_rgb[2] = rng_range(rng, 0.04f, 0.10f); break;
        case 12:
            if (rng_f01(rng) < 0.78f) { out_rgb[0] = rng_range(rng, 0.78f, 0.94f); out_rgb[1] = rng_range(rng, 0.26f, 0.46f); out_rgb[2] = rng_range(rng, 0.56f, 0.76f); }
            else                      { out_rgb[0] = 0.92f * jitter; out_rgb[1] = 0.86f * jitter; out_rgb[2] = 0.82f * jitter; }
            break;
        case 13: out_rgb[0] = rng_range(rng, 0.92f, 1.00f); out_rgb[1] = rng_range(rng, 0.58f, 0.78f); out_rgb[2] = rng_range(rng, 0.74f, 0.90f); break;
        case 14:
            if (rng_f01(rng) < 0.55f) { out_rgb[0] = 0.96f * jitter; out_rgb[1] = 0.92f * jitter; out_rgb[2] = 0.95f * jitter; }
            else                      { out_rgb[0] = rng_range(rng, 0.72f, 0.90f); out_rgb[1] = rng_range(rng, 0.36f, 0.54f); out_rgb[2] = rng_range(rng, 0.82f, 0.96f); }
            break;
        case 15: out_rgb[0] = rng_range(rng, 0.96f, 1.00f); out_rgb[1] = rng_range(rng, 0.64f, 0.82f); out_rgb[2] = rng_range(rng, 0.04f, 0.12f); break;
        case 16: out_rgb[0] = 0.94f * jitter; out_rgb[1] = 0.97f * jitter; out_rgb[2] = 0.95f * jitter; break;
        default: out_rgb[0] = 0.88f; out_rgb[1] = 0.88f; out_rgb[2] = 0.82f; break;
    }
}

typedef struct SpeciesSpec {
    uint32_t mesh_id;
    uint32_t main_cnt;    // main front corridor (balanced cinema density!)
    uint32_t fg_bokeh;    // close-up lens foreground subset of main_cnt
    uint32_t rear_cnt;    // rear corridor behind camera (frustum culled at opening!)
    uint32_t stair_cnt;   // stair curbs & under-stair shadow beds (Hi-Z occluded from front!)
    uint32_t landing_cnt; // hidden upper mid-landing sanctuary (Hi-Z occluded behind stairs!)
    int      species_id;
    float    base_h, base_w;
    float    scale_lo, scale_hi;
    float    hstr_lo,  hstr_hi;
    float    lean_lo,  lean_hi;
    float    aisle_bias;
    float    left_prob;
    float    lod_bias;
    float    stem_r, stem_g, stem_b;
} SpeciesSpec;

static void write_instance_and_cull(SanctuaryGeometry *geo, uint32_t idx,
                                    uint32_t mesh_id, float x, float y, float z,
                                    float scale, float yaw, float lean, float h_str, float phase,
                                    const float rgb[3], int species,
                                    float sr, float sg, float sb, float ao,
                                    float base_h, float base_w,
                                    float lod_bias, float min_px, uint32_t cull_flags) {
    geo->flora_insts[idx] = (FloraInstance){
        .pos_scale = { x, y, z, scale },
        .rot_lean  = { yaw, lean, h_str, phase },
        .petal_rgb = { rgb[0], rgb[1], rgb[2], (float)species },
        .stem_misc = { sr, sg, sb, ao },
    };
    const float H       = base_h * h_str * scale;
    const float half_y  = fmaxf(0.035f, H * 0.50f + 0.015f);
    const float half_xz = fmaxf(0.025f, base_w * scale + 0.055f * H + 0.015f);
    uint32_t q_px = (uint32_t)(fmaxf(0.0f, fminf(63.75f, min_px)) * 4.0f + 0.5f);
    if (q_px > 255u) q_px = 255u;
    geo->flora_cull[idx] = (GoldCullInstance){
        .center_half_y = { x, y + H * 0.50f, z, half_y },
        .mesh_id       = mesh_id,
        .half_xz       = half_xz,
        .lod_bias      = lod_bias,
        .flags         = (q_px & 0xFFu) | cull_flags,
    };
}

// ------------------------------------------------------------------ Build All 28 Buckets + 102,400 Instances

int sanctuary_flora_build_all(SanctuaryGeometry *out, uint64_t *rng) {
    if (out == nullptr || rng == nullptr) {
        return -1;
    }

    typedef void (*FloraBuilderFn)(FloraVBuf *, uint32_t lod);
    static const FloraBuilderFn k_builders[FLORA_MESH_COUNT] = {
        [FLORA_MESH_GRASS]     = build_mesh_grass,
        [FLORA_MESH_DAISY]     = build_mesh_daisy,
        [FLORA_MESH_ROSETTE]   = build_mesh_rosette,
        [FLORA_MESH_UMBEL]     = build_mesh_umbel,
        [FLORA_MESH_TULIP]     = build_mesh_tulip,
        [FLORA_MESH_LILY]      = build_mesh_lily,
        [FLORA_MESH_LAVENDER]  = build_mesh_lavender,
        [FLORA_MESH_BLUEBELL]  = build_mesh_bluebell,
        [FLORA_MESH_POPPY]     = build_mesh_poppy,
        [FLORA_MESH_FOXGLOVE]  = build_mesh_foxglove,
        [FLORA_MESH_LOTUS]     = build_mesh_lotus,
        [FLORA_MESH_ORCHID]    = build_mesh_orchid,
        [FLORA_MESH_SUNFLOWER] = build_mesh_sunflower,
        [FLORA_MESH_DANDELION] = build_mesh_dandelion,
    };

    FloraVBuf fb = {0};
    for (uint32_t m = 0u; m < FLORA_MESH_COUNT; ++m) {
        for (uint32_t lod = 0u; lod < FLORA_LOD_COUNT; ++lod) {
            out->flora_ranges[m].lod_vert_offset[lod] = fb.count;
            k_builders[m](&fb, lod);
            out->flora_ranges[m].lod_vert_count[lod]  = fb.count - out->flora_ranges[m].lod_vert_offset[lod];
        }
    }
    if (fb.data == nullptr || fb.count == 0u) {
        free(fb.data);
        return -1;
    }
    out->flora_verts      = fb.data;
    out->flora_vert_count = fb.count;

    // 13 sculptural volumetric 3D flower species totaling 16,400 blooms + 86,000 grass/moss = 102,400 instances!
    static const SpeciesSpec k_specs[FLORA_MESH_COUNT - 1u] = {
        // mesh_id              main   fg   rear  stair land  sp   bH     bW     sLo    sHi    hLo    hHi    lLo    lHi    bias   lProb  lodB   stem_rgb
        { FLORA_MESH_DAISY,      620u, 30u, 580u, 520u, 480u,  0, 0.70f, 0.14f, 0.72f, 1.18f, 0.72f, 1.24f, 0.06f, 0.32f,  0.00f, 0.54f, 1.05f, 0.068f, 0.215f, 0.065f },
        { FLORA_MESH_ROSETTE,    500u, 26u, 480u, 440u, 380u,  0, 0.66f, 0.13f, 0.72f, 1.16f, 0.70f, 1.22f, 0.05f, 0.30f,  0.00f, 0.44f, 1.05f, 0.068f, 0.205f, 0.062f },
        { FLORA_MESH_UMBEL,      300u,  8u, 280u, 280u, 240u,  6, 0.96f, 0.12f, 0.76f, 1.12f, 0.85f, 1.20f, 0.04f, 0.22f,  0.18f, 0.54f, 0.95f, 0.065f, 0.190f, 0.075f },
        { FLORA_MESH_TULIP,      360u, 18u, 360u, 360u, 320u,  7, 0.70f, 0.14f, 0.78f, 1.20f, 0.78f, 1.18f, 0.04f, 0.24f,  0.04f, 0.48f, 1.28f, 0.060f, 0.205f, 0.088f },
        { FLORA_MESH_LILY,       220u, 10u, 260u, 260u, 260u,  8, 0.88f, 0.20f, 0.74f, 1.12f, 0.80f, 1.14f, 0.06f, 0.28f,  0.14f, 0.56f, 1.32f, 0.058f, 0.210f, 0.072f },
        { FLORA_MESH_LAVENDER,   320u, 14u, 340u, 360u, 280u,  9, 0.92f, 0.12f, 0.76f, 1.18f, 0.82f, 1.20f, 0.05f, 0.26f,  0.22f, 0.52f, 1.05f, 0.082f, 0.185f, 0.115f },
        { FLORA_MESH_BLUEBELL,   340u, 18u, 360u, 380u, 320u, 10, 0.68f, 0.26f, 0.74f, 1.18f, 0.74f, 1.14f, 0.08f, 0.34f, -0.04f, 0.60f, 1.25f, 0.055f, 0.195f, 0.075f },
        { FLORA_MESH_POPPY,      360u, 18u, 360u, 380u, 300u, 11, 0.74f, 0.18f, 0.76f, 1.20f, 0.76f, 1.20f, 0.06f, 0.32f,  0.02f, 0.42f, 1.30f, 0.062f, 0.195f, 0.060f },
        { FLORA_MESH_FOXGLOVE,   200u,  4u, 240u, 260u, 200u, 12, 1.02f, 0.18f, 0.74f, 1.12f, 0.84f, 1.18f, 0.04f, 0.18f,  0.34f, 0.50f, 1.25f, 0.056f, 0.185f, 0.066f },
        { FLORA_MESH_LOTUS,      160u, 10u, 200u, 220u, 220u, 13, 0.38f, 0.24f, 0.78f, 1.20f, 0.74f, 1.08f, 0.02f, 0.12f, -0.18f, 0.52f, 1.35f, 0.050f, 0.175f, 0.085f },
        { FLORA_MESH_ORCHID,     180u, 10u, 240u, 240u, 240u, 14, 0.78f, 0.22f, 0.74f, 1.14f, 0.78f, 1.14f, 0.06f, 0.26f,  0.10f, 0.54f, 1.30f, 0.052f, 0.188f, 0.078f },
        { FLORA_MESH_SUNFLOWER,  260u, 14u, 320u, 340u, 280u, 15, 0.84f, 0.18f, 0.74f, 1.16f, 0.76f, 1.16f, 0.06f, 0.28f,  0.06f, 0.44f, 1.28f, 0.068f, 0.205f, 0.055f },
        { FLORA_MESH_DANDELION,  200u, 12u, 280u, 260u, 260u, 16, 0.68f, 0.14f, 0.76f, 1.18f, 0.74f, 1.18f, 0.04f, 0.24f,  0.00f, 0.60f, 1.25f, 0.066f, 0.195f, 0.068f },
    };

    const uint32_t n_grass = 86000u;
    uint32_t total = n_grass;
    for (uint32_t s = 0u; s < FLORA_MESH_COUNT - 1u; ++s) {
        total += k_specs[s].main_cnt + k_specs[s].rear_cnt + k_specs[s].stair_cnt + k_specs[s].landing_cnt;
    }

    out->flora_insts = calloc(total, sizeof(FloraInstance));
    out->flora_cull  = calloc(total, sizeof(GoldCullInstance));
    if (out->flora_insts == nullptr || out->flora_cull == nullptr) {
        return -1;
    }
    out->flora_inst_count = total;

    // Assign disjoint instance slices and build all 28 GPU-driven GoldMeshLodBucket entries!
    uint32_t inst_off = 0u;
    uint32_t vis_off  = 0u;

    out->flora_ranges[FLORA_MESH_GRASS].inst_offset = inst_off;
    out->flora_ranges[FLORA_MESH_GRASS].inst_count  = n_grass;
    inst_off += n_grass;
    for (uint32_t s = 0u; s < FLORA_MESH_COUNT - 1u; ++s) {
        const uint32_t mid = k_specs[s].mesh_id;
        const uint32_t cnt = k_specs[s].main_cnt + k_specs[s].rear_cnt + k_specs[s].stair_cnt + k_specs[s].landing_cnt;
        out->flora_ranges[mid].inst_offset = inst_off;
        out->flora_ranges[mid].inst_count  = cnt;
        inst_off += cnt;
    }
    for (uint32_t m = 0u; m < FLORA_MESH_COUNT; ++m) {
        const uint32_t cap = out->flora_ranges[m].inst_count;
        for (uint32_t lod = 0u; lod < FLORA_LOD_COUNT; ++lod) {
            const uint32_t b = m * FLORA_LOD_COUNT + lod;
            out->flora_buckets[b] = (GoldMeshLodBucket){
                .first_vertex   = out->flora_ranges[m].lod_vert_offset[lod],
                .vertex_count   = out->flora_ranges[m].lod_vert_count[lod],
                .first_instance = vis_off,
                .capacity       = cap,
            };
            vis_off += cap;
        }
    }

    // Colony anchors for main meadow organic flower drifts
    enum { k_clusters = 42 };
    float cl_x[k_clusters], cl_z[k_clusters];
    int   cl_sp[k_clusters];
    for (int c = 0; c < k_clusters; ++c) {
        float side = (c % 2 == 0) ? -1.0f : 1.0f;
        cl_z[c] = rng_range(rng, 0.85f, 5.45f);
        float aw = aisle_half_width(cl_z[c]);
        cl_x[c] = fmaxf(-2.32f, fminf(2.32f, aisle_center_x(cl_z[c]) + side * rng_range(rng, aw + 0.10f, 2.15f)));
        static const int k_left_sp[8]  = { 2, 1, 3, 4, 2, 1, 3, 2 };
        static const int k_right_sp[8] = { 1, 5, 4, 1, 2, 5, 3, 1 };
        cl_sp[c] = (side < 0.0f) ? k_left_sp[(c / 2) % 8] : k_right_sp[(c / 2) % 8];
    }

    // 1. Multi-Strata 3D Grass, Mossy Micro-Turf & Reeds (86,000 instances!)
    //    [0..57,999]     : Velvety mossy micro-turf carpet (8..22 cm) across whole corridor, curbs & landing!
    //    [58,000..75,999]: Lush mid-height emerald meadow grass (front corridor z = 0.40..5.90)
    //    [76,000..85,999]: Rear-corridor (z = -1.70..0.40) + stair-flank & landing emerald reeds
    const float grass_rgb[3] = { 0.10f, 0.25f, 0.08f };
    for (uint32_t i = 0u; i < n_grass; ++i) {
        float x, y, z, scale, h_str, lean, min_px;
        uint32_t gflags = 0u;
        if (i < 58000u) {
            // Low velvety 3D mossy micro-turf shoots carpeting floor, curbs, stair cracks & landing!
            gflags = 0x200u; // Smooth GPU distance density LOD beyond 2.5m (100% dense up close!)
            uint32_t zone = i % 10u;
            if (zone < 5u) {
                // Main corridor mossy banks & aisle edges
                z = rng_range(rng, 0.35f, 5.80f);
                x = rng_range(rng, -2.38f, 2.38f);
                if (z > 4.78f && x > -0.88f && x < 1.24f) {
                    x = (rng_f01(rng) < 0.5f) ? rng_range(rng, -2.36f, -0.92f) : rng_range(rng, 1.26f, 2.36f);
                }
                y = bank_floor_y(x, z) - 0.025f;
            } else if (zone < 7u) {
                // Rear corridor behind camera (frustum-culled on opening view!)
                z = rng_range(rng, -1.72f, 0.40f);
                x = rng_range(rng, -2.38f, 2.38f);
                y = bank_floor_y(x, z) - 0.025f;
            } else if (zone < 9u) {
                // Right concrete curb & left under-stair moss alcove (Hi-Z occluded!)
                z = rng_range(rng, 4.95f, 10.15f);
                if (rng_f01(rng) < 0.55f) {
                    x = rng_range(rng, 1.28f, 2.36f);
                    y = 0.63f;
                } else {
                    x = rng_range(rng, -2.36f, -0.94f);
                    y = 0.02f;
                }
            } else {
                // Upper mid-landing damp mossy margins (100% Hi-Z occluded behind stairs!)
                z = rng_range(rng, 10.28f, 12.10f);
                x = rng_range(rng, -2.36f, 2.36f);
                y = 3.055f;
            }
            scale  = rng_range(rng, 0.24f, 0.44f);
            h_str  = rng_range(rng, 0.32f, 0.65f);
            lean   = rng_range(rng, 0.12f, 0.44f);
            min_px = 18.0f; // Distant micro-turf shoots cull cleanly, snap crisp up close at 0.30 m!
        } else if (i < 76000u) {
            // Lush mid-height front-corridor meadow grass framing the winding aisle (keeps 0.30m aisle clean!)
            if ((i & 1u) != 0u) gflags = 0x200u; // 100% ultra-lush within 2.2m, smooth thin-out to ~9.5k far!
            z = 0.65f + powf(rng_f01(rng), 0.92f) * 5.25f;
            float side = (rng_f01(rng) < 0.50f) ? -1.0f : 1.0f;
            float ac   = aisle_center_x(z);
            float aw   = aisle_half_width(z);
            x = fmaxf(-2.38f, fminf(2.38f, ac + side * rng_range(rng, aw + 0.04f, 2.38f)));
            if (z > 4.78f && x > -0.88f && x < 1.24f) {
                x = (side < 0.0f) ? rng_range(rng, -2.35f, -0.92f) : rng_range(rng, 1.26f, 2.35f);
            }
            y = bank_floor_y(x, z) - 0.03f;
            float bank_t = fminf(1.0f, fmaxf(0.0f, (fabsf(x - ac) - aw) / 1.55f));
            scale  = rng_range(rng, 0.66f, 1.15f) * (0.76f + 0.34f * bank_t);
            h_str  = rng_range(rng, 0.74f, 1.28f);
            lean   = rng_range(rng, 0.08f, 0.40f);
            min_px = 3.0f;
        } else {
            // Rear corridor & stair-flank/landing lush reeds
            uint32_t sub = i % 3u;
            if (sub == 0u) {
                z = rng_range(rng, -1.70f, 0.45f);
                float side = (rng_f01(rng) < 0.5f) ? -1.0f : 1.0f;
                x = fmaxf(-2.36f, fminf(2.36f, side * rng_range(rng, 0.28f, 2.36f)));
                y = bank_floor_y(x, z) - 0.03f;
            } else if (sub == 1u) {
                z = rng_range(rng, 4.95f, 10.12f);
                if (rng_f01(rng) < 0.55f) { x = rng_range(rng, 1.28f, 2.34f); y = 0.63f; }
                else                      { x = rng_range(rng, -2.34f, -0.94f); y = 0.01f; }
            } else {
                z = rng_range(rng, 10.30f, 12.08f);
                float side = (rng_f01(rng) < 0.5f) ? -1.0f : 1.0f;
                x = (side < 0.0f) ? rng_range(rng, -2.34f, -1.05f) : rng_range(rng, 1.18f, 2.34f);
                y = 3.055f;
            }
            scale  = rng_range(rng, 0.64f, 1.12f);
            h_str  = rng_range(rng, 0.72f, 1.24f);
            lean   = rng_range(rng, 0.08f, 0.38f);
            min_px = 3.2f;
        }

        float gv = rng_range(rng, 0.66f, 1.22f);
        write_instance_and_cull(out, out->flora_ranges[FLORA_MESH_GRASS].inst_offset + i,
                                FLORA_MESH_GRASS, x, y, z, scale,
                                rng_range(rng, 0.0f, 2.0f * k_pi), lean, h_str, rng_range(rng, 0.0f, 6.28f),
                                grass_rgb, 0,
                                0.072f * gv, 0.222f * gv, 0.070f * gv, rng_range(rng, 0.64f, 1.0f),
                                0.56f, 0.055f, 0.62f, min_px, gflags);
    }

    // 2. All 13 Distinct Sculptural Volumetric 3D Flower Species (16,400 blooms across 4 spatial zones!)
    for (uint32_t s = 0u; s < FLORA_MESH_COUNT - 1u; ++s) {
        const SpeciesSpec *sp   = &k_specs[s];
        const uint32_t     base = out->flora_ranges[sp->mesh_id].inst_offset;
        const uint32_t     cnt  = out->flora_ranges[sp->mesh_id].inst_count;

        float sp_cx[6], sp_cz[6];
        for (int k = 0; k < 6; ++k) {
            float side = (rng_f01(rng) < sp->left_prob) ? -1.0f : 1.0f;
            sp_cz[k]   = rng_range(rng, 1.05f, 5.55f);
            float aw   = aisle_half_width(sp_cz[k]);
            float d_lo = fmaxf(0.05f, aw + sp->aisle_bias);
            float d_hi = (sp->aisle_bias < 0.0f) ? (aw + 0.85f) : 2.18f;
            sp_cx[k]   = fmaxf(-2.30f, fminf(2.30f, aisle_center_x(sp_cz[k]) + side * rng_range(rng, d_lo, d_hi)));
        }

        const uint32_t z1_end = sp->main_cnt;
        const uint32_t z2_end = z1_end + sp->rear_cnt;
        const uint32_t z3_end = z2_end + sp->stair_cnt;

        for (uint32_t i = 0u; i < cnt; ++i) {
            float x, y, z, scale, h_str;
            int species = sp->species_id;
            uint32_t cflags = 0u;

            if (i < sp->fg_bokeh) {
                // Foreground 50mm f/1.4 bokeh & 0.30m close-up macro hero blooms!
                float side  = (i % 2u == 0u) ? -1.0f : 1.0f;
                z           = rng_range(rng, 0.98f, 2.10f);
                float d_min = (sp->aisle_bias < 0.0f) ? 0.24f : 0.36f;
                x           = side * rng_range(rng, d_min, 1.78f);
                y           = bank_floor_y(x, z) - 0.02f;
                scale       = rng_range(rng, sp->scale_lo * 0.98f, sp->scale_hi * 1.12f);
                h_str       = rng_range(rng, sp->hstr_lo * 0.84f,  sp->hstr_hi * 0.96f);
                cflags      = 0x100u; // hero flag: never sub-pixel cull foreground hero blooms!
                if (species == 0) {
                    static const int k_fl[6] = { 4, 2, 1, 3, 4, 2 };
                    static const int k_fr[6] = { 1, 5, 4, 1, 5, 2 };
                    species = (side < 0.0f) ? k_fl[i % 6u] : k_fr[i % 6u];
                }
            } else if (i < z1_end) {
                // Main corridor photographic wildflower colonies (balanced density & rich emerald contrast!)
                if (species == 0) {
                    int c = (int)(rng_next(rng) % (uint64_t)k_clusters);
                    float r = sqrtf(rng_f01(rng)) * rng_range(rng, 0.25f, 0.98f);
                    float a = rng_range(rng, 0.0f, 2.0f * k_pi);
                    x = fmaxf(-2.34f, fminf(2.34f, cl_x[c] + cosf(a) * r));
                    z = fmaxf( 1.15f, fminf(5.70f, cl_z[c] + sinf(a) * r));
                    species = (rng_f01(rng) < 0.76f) ? cl_sp[c] : (1 + (int)(rng_next(rng) % 5u));
                } else {
                    if (rng_f01(rng) < 0.72f) {
                        int k = (int)(rng_next(rng) % 6u);
                        float r = sqrtf(rng_f01(rng)) * rng_range(rng, 0.18f, 0.78f);
                        float a = rng_range(rng, 0.0f, 2.0f * k_pi);
                        x = fmaxf(-2.32f, fminf(2.32f, sp_cx[k] + cosf(a) * r));
                        z = fmaxf( 1.05f, fminf(5.65f, sp_cz[k] + sinf(a) * r));
                    } else {
                        float side = (rng_f01(rng) < sp->left_prob) ? -1.0f : 1.0f;
                        z = rng_range(rng, 1.05f, 5.65f);
                        float aw = aisle_half_width(z);
                        float d_lo = fmaxf(0.06f, aw + sp->aisle_bias);
                        float d_hi = (sp->aisle_bias < 0.0f) ? (aw + 0.95f) : 2.24f;
                        x = fmaxf(-2.32f, fminf(2.32f, aisle_center_x(z) + side * rng_range(rng, d_lo, d_hi)));
                    }
                }
                float ac = aisle_center_x(z), aw = aisle_half_width(z);
                float min_aw = (sp->mesh_id == FLORA_MESH_LOTUS) ? (aw * 0.62f) : aw;
                if (fabsf(x - ac) < min_aw) {
                    x = ac + ((x < ac) ? -1.0f : 1.0f) * (min_aw + rng_range(rng, 0.04f, 0.34f));
                }
                if (z > 4.76f && x > -0.88f && x < 1.24f) {
                    x = (x < 0.15f) ? rng_range(rng, -2.30f, -0.92f) : rng_range(rng, 1.26f, 2.30f);
                }
                y = bank_floor_y(x, z) - 0.02f;
                float bank_t = fminf(1.0f, fmaxf(0.0f, (fabsf(x - ac) - aw) / 1.55f));
                scale = rng_range(rng, sp->scale_lo, sp->scale_hi) * (0.78f + 0.32f * bank_t);
                h_str = rng_range(rng, sp->hstr_lo,  sp->hstr_hi)  * (0.80f + 0.30f * bank_t);
            } else if (i < z2_end) {
                // Rear corridor behind opening camera (frustum-culled at opening -> lush 360-degree garden!)
                z = rng_range(rng, -1.68f, 0.85f);
                float side = (rng_f01(rng) < sp->left_prob) ? -1.0f : 1.0f;
                x = fmaxf(-2.32f, fminf(2.32f, side * rng_range(rng, 0.28f, 2.30f)));
                y = bank_floor_y(x, z) - 0.02f;
                scale = rng_range(rng, sp->scale_lo, sp->scale_hi);
                h_str = rng_range(rng, sp->hstr_lo,  sp->hstr_hi);
                if (species == 0) species = 1 + (int)(rng_next(rng) % 5u);
            } else if (i < z3_end) {
                // Left under-stair shadow alcove & recessed right stair curb (genuinely tucked behind stairs/banks!)
                z = rng_range(rng, 5.45f, 10.10f);
                if (rng_f01(rng) < 0.72f) {
                    x = rng_range(rng, -2.32f, -0.98f);
                    y = 0.00f;
                } else {
                    x = rng_range(rng, 1.36f, 2.30f);
                    y = 0.635f;
                }
                scale = rng_range(rng, sp->scale_lo * 0.78f, sp->scale_hi * 0.96f);
                h_str = rng_range(rng, sp->hstr_lo * 0.72f,  sp->hstr_hi * 0.90f);
                if (species == 0) species = 1 + (int)(rng_next(rng) % 5u);
            } else {
                // Hidden Upper Mid-Landing Rooftop Flower Alcoves tucked low beneath upper stairs (Hi-Z occluded from ground!)
                z = rng_range(rng, 10.55f, 12.02f);
                float side = (rng_f01(rng) < 0.72f) ? -1.0f : 1.0f;
                x = (side < 0.0f) ? rng_range(rng, -2.32f, -1.10f) : rng_range(rng, 1.35f, 2.32f);
                y = 3.058f;
                scale = rng_range(rng, sp->scale_lo * 0.68f, sp->scale_hi * 0.86f);
                h_str = rng_range(rng, sp->hstr_lo * 0.56f,  sp->hstr_hi * 0.74f);
                if (species == 0) species = 1 + (int)(rng_next(rng) % 5u);
            }

            float rgb[3];
            pick_species_color(rng, species, rgb);
            float yaw  = atan2f(-x * 0.45f, -(z + 0.5f)) + rng_range(rng, -1.35f, 1.35f);
            float lean = rng_range(rng, sp->lean_lo, sp->lean_hi);
            float gv   = rng_range(rng, 0.78f, 1.18f);

            write_instance_and_cull(out, base + i,
                                    sp->mesh_id, x, y, z, scale, yaw, lean, h_str, rng_range(rng, 0.0f, 6.28f),
                                    rgb, species,
                                    sp->stem_r * gv, sp->stem_g * gv, sp->stem_b * gv, rng_range(rng, 0.78f, 1.0f),
                                    sp->base_h, sp->base_w, sp->lod_bias, 1.8f, cflags);
        }
    }
    return 0;
}
