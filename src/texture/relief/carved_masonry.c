#include "texture/relief/relief_int.h"
#include <math.h>
#include <stdlib.h>

typedef struct MasonryCtx {
    float   *h;
    uint8_t *alb;
    uint8_t *mr;
    uint32_t dim;
    uint32_t seed;
} MasonryCtx;

static void build_masonry_rows(uint32_t y0, uint32_t y1, void *vctx) {
    const MasonryCtx *ctx = (const MasonryCtx *)vctx;
    float   *h    = ctx->h;
    uint8_t *alb  = ctx->alb;
    uint8_t *mr   = ctx->mr;
    const uint32_t dim  = ctx->dim;
    const uint32_t seed = ctx->seed;
    const float inv_dim = 1.0f / (float)dim;

    // Coursed temple limestone / travertine ashlar blocks (4 horizontal courses x 2 long blocks)
    constexpr int32_t k_rows = 4;
    constexpr int32_t k_cols = 2;

    for (uint32_t y = y0; y < y1; ++y) {
        const float v = (float)y * inv_dim;
        float   *h_row   = h   + (size_t)y * dim;
        uint8_t *alb_row = alb + ((size_t)y * dim) * 4u;
        uint8_t *mr_row  = mr  + ((size_t)y * dim) * 4u;
        for (uint32_t x = 0u; x < dim; ++x) {
            const float u = (float)x * inv_dim;

            const float wx = (rel_periodic_fbm(u, v, 8, 8, 2u, seed + 19u) - 0.5f) * 0.008f;
            const float wy = (rel_periodic_fbm(u, v, 8, 8, 2u, seed + 37u) - 0.5f) * 0.008f;

            float gy = (v + wy) * (float)k_rows;
            int32_t iy = (int32_t)floorf(gy);
            int32_t ry = iy & (k_rows - 1);
            float   ly = gy - (float)iy;

            float row_off = (ry & 1) ? 0.5f : 0.0f;
            float gx = (u + wx) * (float)k_cols + row_off;
            int32_t ix = (int32_t)floorf(gx);
            int32_t rx = ix & (k_cols - 1);
            float   lx = gx - (float)ix;

            // Physical aspect-equal seam width (horizontal course seam vs vertical head joint).
            const float dy = fminf(ly, 1.0f - ly) * (1.0f / (float)k_rows);
            const float dx = fminf(lx, 1.0f - lx) * (1.0f / (float)k_cols);
            const float d_seam = fminf(dx, dy);

            // Crisp architectural V-chamfered ashlar seam (skip powf on ~90% flat block interiors!).
            const float seam_t    = rel_smoothstep(0.006f, 0.022f, d_seam);
            const float block_msk = (seam_t > 0.0f && seam_t < 1.0f) ? powf(seam_t, 0.72f) : seam_t;

            // Travertine horizontal mineral veins + fine mason chisel striations + micro-pores.
            const float strata  = rel_periodic_fbm(u, v, 4, 16, 4u, seed + 83u);
            const float chisel  = sinf((u * 42.0f + strata * 1.8f) * k_rel_tau) * 0.5f + 0.5f;
            const float pores_n = rel_periodic_vnoise(u, v, 48, 48, seed + 149u);
            const float pores   = rel_smoothstep(0.76f, 0.96f, pores_n) * 0.14f;
            const float fine    = rel_periodic_fbm(u, v, 24, 24, 3u, seed + 199u);
            const float blk_h   = (rel_hash2f(rx, ry, seed + 233u) - 0.5f) * 0.055f;

            const float groove_h = 0.18f + 0.06f * fine;
            const float face_h   = 0.87f + blk_h + (strata - 0.5f) * 0.08f
                                 + (chisel - 0.5f) * 0.025f + (fine - 0.5f) * 0.035f - pores;
            const float hv = rel_clampf(groove_h + (face_h - groove_h) * block_msk, 0.05f, 0.99f);
            h_row[x] = hv;

            // Bright honed limestone/travertine albedo (neutral-warm so material base_color_factor tints cleanly).
            const float blk_tone = (rel_hash2f(rx, ry, seed + 281u) - 0.5f) * 0.075f;
            const float wear     = seam_t * (1.0f - seam_t) * 4.0f;
            const float stone_l  = rel_clampf(0.86f + blk_tone + (strata - 0.5f) * 0.09f
                                            + wear * 0.04f - pores * 0.55f, 0.52f, 0.99f);
            const float seam_l   = 0.42f + 0.08f * fine;
            const float lum      = seam_l + (stone_l - seam_l) * block_msk;

            const float rgh_face = rel_clampf(0.56f + (0.5f - strata) * 0.14f + pores * 1.4f - wear * 0.05f,
                                              0.42f, 0.80f);
            const float rgh_out  = 0.90f + (rgh_face - 0.90f) * block_msk;

            const size_t ox = (size_t)x * 4u;
            alb_row[ox + 0u] = rel_u8(lum * 1.02f);
            alb_row[ox + 1u] = rel_u8(lum * 1.00f);
            alb_row[ox + 2u] = rel_u8(lum * 0.96f);
            alb_row[ox + 3u] = 255u;

            mr_row[ox + 0u] = 255u;
            mr_row[ox + 1u] = rel_u8(rgh_out);
            mr_row[ox + 2u] = rel_u8(0.04f * block_msk);
            mr_row[ox + 3u] = 255u;
        }
    }
}

int texture_relief_build_masonry(uint32_t dim, uint32_t seed, TextureReliefPack *out) {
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

    MasonryCtx ctx = { .h = h, .alb = alb, .mr = mr, .dim = dim, .seed = seed };
    rel_parallel_rows(dim, build_masonry_rows, &ctx);

    uint8_t *nh  = nullptr;
    uint8_t *occ = nullptr;
    if (texture_relief_bake_nh_from_height(h, dim, 4.4f, &nh, &occ) != 0) {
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
