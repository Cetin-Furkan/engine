#include "texture/relief/relief_int.h"
#include <math.h>
#include <stdlib.h>

typedef struct FlagstoneCtx {
    float   *h;
    uint8_t *alb;
    uint8_t *mr;
    uint32_t dim;
    uint32_t seed;
} FlagstoneCtx;

static void build_flagstone_rows(uint32_t y0, uint32_t y1, void *vctx) {
    const FlagstoneCtx *ctx = (const FlagstoneCtx *)vctx;
    float   *h    = ctx->h;
    uint8_t *alb  = ctx->alb;
    uint8_t *mr   = ctx->mr;
    const uint32_t dim  = ctx->dim;
    const uint32_t seed = ctx->seed;
    const float inv_dim = 1.0f / (float)dim;

    constexpr int32_t k_rows = 4;
    constexpr int32_t k_cols = 4;

    for (uint32_t y = y0; y < y1; ++y) {
        const float v = (float)y * inv_dim;
        float   *h_row   = h   + (size_t)y * dim;
        uint8_t *alb_row = alb + ((size_t)y * dim) * 4u;
        uint8_t *mr_row  = mr  + ((size_t)y * dim) * 4u;
        for (uint32_t x = 0u; x < dim; ++x) {
            const float u = (float)x * inv_dim;

            // Subtle domain warp breaks synthetic straight CG grid lines into hand-cut stone edges.
            const float wx = (rel_periodic_fbm(u, v, 8, 8, 3u, seed + 11u) - 0.5f) * 0.016f;
            const float wy = (rel_periodic_fbm(u, v, 8, 8, 3u, seed + 29u) - 0.5f) * 0.016f;
            const float uw = u + wx;
            const float vw = v + wy;

            // Running-bond offset rows (stagger odd rows by half a stone!).
            float gy = vw * (float)k_rows;
            int32_t iy = (int32_t)floorf(gy);
            int32_t ry = iy & (k_rows - 1);
            float   ly = gy - (float)iy; // [0..1] within stone row

            float row_off = (ry & 1) ? 0.5f : 0.0f;
            float gx = uw * (float)k_cols + row_off;
            int32_t ix = (int32_t)floorf(gx);
            int32_t rx = ix & (k_cols - 1);
            float   lx = gx - (float)ix; // [0..1] within stone column

            // Signed distance inside stone interior (smooth rounded corners via superellipse norm).
            const float dx = fminf(lx, 1.0f - lx);
            const float dy = fminf(ly, 1.0f - ly);
            const float edge_chip = (rel_periodic_fbm(u, v, 24, 24, 3u, seed + 71u) - 0.5f) * 0.022f;
            const float corner_r  = 0.085f;
            const float cx = fmaxf(corner_r - dx, 0.0f);
            const float cy = fmaxf(corner_r - dy, 0.0f);
            const float dist_edge = (cx > 0.0f && cy > 0.0f)
                                        ? (corner_r - sqrtf(cx * cx + cy * cy))
                                        : fminf(dx, dy);

            // Stone height profile: deep recessed mortar bed [0.06..0.16] -> chiseled shoulder -> top face [0.76..0.96]
            const float mortar_half = 0.044f;
            const float bevel_span  = 0.072f;
            const float d_adj       = dist_edge + edge_chip;
            const float shoulder_t  = rel_smoothstep(mortar_half, mortar_half + bevel_span, d_adj);
            // Convex stone bevel profile (skip expensive powf on flat faces/mortar where shoulder_t is 0 or 1!)
            const float stone_mask  = (shoulder_t > 0.0f && shoulder_t < 1.0f) ? powf(shoulder_t, 0.66f) : shoulder_t;

            // Per-slab subtle variation: height offset, slight planar micro-tilt, warm/cool slate shift.
            const float h_var  = (rel_hash2f(rx, ry, seed + 101u) - 0.5f) * 0.085f;
            const float tilt_x = (rel_hash2f(rx, ry, seed + 137u) - 0.5f) * 0.065f;
            const float tilt_y = (rel_hash2f(rx, ry, seed + 173u) - 0.5f) * 0.065f;
            const float tilt   = (lx - 0.5f) * tilt_x + (ly - 0.5f) * tilt_y;

            // Natural sedimentary strata + fine mineral micro-pitting on stone face, coarse sand in mortar.
            const float strata = rel_periodic_fbm(u, v, 12, 6, 4u, seed + 211u);
            const float micro  = rel_periodic_fbm(u, v, 32, 32, 3u, seed + 257u);
            const float grain  = rel_periodic_vnoise(u, v, 96, 96, seed + 313u);
            float f1 = 0.0f, f2 = 0.0f;
            rel_periodic_worley(u, v, 16, seed + 389u, &f1, &f2);
            const float pitting = rel_smoothstep(0.18f, 0.0f, f1) * 0.055f;

            const float mortar_h = 0.08f + 0.09f * micro + 0.04f * grain;
            const float face_h   = 0.85f + h_var + tilt + (strata - 0.5f) * 0.09f
                                 + (micro - 0.5f) * 0.045f - pitting;
            const float height_v = rel_clampf(mortar_h + (face_h - mortar_h) * stone_mask, 0.02f, 0.99f);
            h_row[x] = height_v;

            // Physically coupled sandstone-slate albedo + edge-wear highlight + dark earthy mortar.
            const bool  alt_tile = ((rx + ry) & 1) != 0;
            const float tone_var = (rel_hash2f(rx, ry, seed + 431u) - 0.5f) * 0.095f;
            const float warm_var = (rel_hash2f(rx, ry, seed + 467u) - 0.5f) * 0.05f;
            const float edge_wear = shoulder_t * (1.0f - shoulder_t) * 4.0f; // Peaks along chiseled shoulder!

            float base_l = (alt_tile ? 0.40f : 0.34f) + tone_var
                         + (strata - 0.5f) * 0.075f + (grain - 0.5f) * 0.035f
                         + edge_wear * 0.045f - pitting * 0.65f;
            float sr = base_l * (1.04f + warm_var);
            float sg = base_l * 1.00f;
            float sb = base_l * (0.95f - warm_var * 0.8f);

            const float mortar_l = 0.14f + 0.06f * micro + 0.03f * grain;
            const float mr_col = mortar_l * 1.02f;
            const float mg_col = mortar_l * 0.99f;
            const float mb_col = mortar_l * 0.94f;

            const float ar = mr_col + (sr - mr_col) * stone_mask;
            const float ag = mg_col + (sg - mg_col) * stone_mask;
            const float ab = mb_col + (sb - mb_col) * stone_mask;

            // Roughness contrast: honed traffic-worn stone tops (0.50..0.68) vs matte sandy mortar (0.94).
            const float stone_rgh = rel_clampf(0.56f + (0.5f - strata) * 0.16f + pitting * 1.8f - edge_wear * 0.06f,
                                               0.42f, 0.82f);
            const float final_rgh = 0.94f + (stone_rgh - 0.94f) * stone_mask;

            const size_t ox = (size_t)x * 4u;
            alb_row[ox + 0u] = rel_u8(ar);
            alb_row[ox + 1u] = rel_u8(ag);
            alb_row[ox + 2u] = rel_u8(ab);
            alb_row[ox + 3u] = 255u;

            mr_row[ox + 0u] = 255u;
            mr_row[ox + 1u] = rel_u8(final_rgh);
            mr_row[ox + 2u] = rel_u8(0.03f * stone_mask); // Subtle mineral dielectric sheen
            mr_row[ox + 3u] = 255u;
        }
    }
}

int texture_relief_build_flagstone(uint32_t dim, uint32_t seed, TextureReliefPack *out) {
    if (out == nullptr || dim < 16u) {
        return -1;
    }
    *out = (TextureReliefPack){0};

    const size_t npix   = (size_t)dim * (size_t)dim;
    const size_t nbytes = npix * 4u;
    float   *h   = malloc(npix * sizeof(float));
    uint8_t *alb = malloc(nbytes);
    uint8_t *mr  = malloc(nbytes);
    if (h == nullptr || alb == nullptr || mr == nullptr) {
        free(h);
        free(alb);
        free(mr);
        return -1;
    }

    FlagstoneCtx ctx = { .h = h, .alb = alb, .mr = mr, .dim = dim, .seed = seed };
    rel_parallel_rows(dim, build_flagstone_rows, &ctx);

    uint8_t *nh  = nullptr;
    uint8_t *occ = nullptr;
    if (texture_relief_bake_nh_from_height(h, dim, 5.2f, &nh, &occ) != 0) {
        free(h);
        free(alb);
        free(mr);
        return -1;
    }
    free(h);

    out->dim         = dim;
    out->albedo_rgba = alb;
    out->nh_rgba     = nh;
    out->mr_rgba     = mr;
    out->occ_rgba    = occ;
    return 0;
}
