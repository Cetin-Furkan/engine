#include "texture/relief/relief_int.h"
#include <math.h>
#include <stdlib.h>

typedef struct BrushedMetalCtx {
    float   *h;
    uint8_t *alb;
    uint8_t *mr;
    uint32_t dim;
    uint32_t seed;
    bool     panel_seams;
} BrushedMetalCtx;

static void build_brushed_metal_rows(uint32_t y0, uint32_t y1, void *vctx) {
    const BrushedMetalCtx *ctx = (const BrushedMetalCtx *)vctx;
    float   *h    = ctx->h;
    uint8_t *alb  = ctx->alb;
    uint8_t *mr   = ctx->mr;
    const uint32_t dim         = ctx->dim;
    const uint32_t seed        = ctx->seed;
    const bool     panel_seams = ctx->panel_seams;
    const float    inv_dim     = 1.0f / (float)dim;

    for (uint32_t y = y0; y < y1; ++y) {
        const float v = (float)y * inv_dim;
        float   *h_row   = h   + (size_t)y * dim;
        uint8_t *alb_row = alb + ((size_t)y * dim) * 4u;
        uint8_t *mr_row  = mr  + ((size_t)y * dim) * 4u;
        for (uint32_t x = 0u; x < dim; ++x) {
            const float u = (float)x * inv_dim;

            // Anisotropic directional brushed machining grooves along U.
            const float s1    = rel_periodic_vnoise(u, v, 4, 48, seed + 13u);
            const float s2    = rel_periodic_vnoise(u, v, 8, 96, seed + 47u);
            const float s3    = 0.5f + 0.5f * sinf(v * k_rel_tau * 36.0f + s1 * 1.4f);
            const float fine  = rel_periodic_fbm(u, v, 16, 16, 3u, seed + 97u);
            const float brush = 0.44f * s1 + 0.34f * s2 + 0.22f * s3;

            float panel_mask = 1.0f;
            float rivet_dip  = 0.0f;
            float panel_var  = 0.0f;

            if (panel_seams) {
                // 2x2 machined architectural armor/slate plates with recessed expansion channels & rivets.
                float gx = u * 2.0f;
                float gy = v * 2.0f;
                int32_t px = (int32_t)floorf(gx) & 1;
                int32_t py = (int32_t)floorf(gy) & 1;
                float lx = gx - floorf(gx);
                float ly = gy - floorf(gy);
                float de = fminf(fminf(lx, 1.0f - lx), fminf(ly, 1.0f - ly));
                panel_mask = rel_smoothstep(0.014f, 0.038f, de);
                panel_var  = (rel_hash2f(px, py, seed + 157u) - 0.5f) * 0.06f;

                // Subtle countersunk corner fastener recesses near each plate corner.
                float cx = fminf(fabsf(lx - 0.09f), fabsf(lx - 0.91f));
                float cy = fminf(fabsf(ly - 0.09f), fabsf(ly - 0.91f));
                float cr2 = cx * cx + cy * cy;
                if (cr2 < 0.032f * 0.032f) {
                    float cr   = sqrtf(cr2);
                    float rim  = rel_smoothstep(0.032f, 0.022f, cr) * (1.0f - rel_smoothstep(0.020f, 0.012f, cr));
                    float hole = rel_smoothstep(0.022f, 0.010f, cr);
                    rivet_dip  = hole * 0.42f - rim * 0.08f;
                }
            }

            const float groove_h = 0.16f + 0.06f * fine;
            // For seam-free studio brushed metal, utilize a wider [0..1] height span for 4x better 8-bit NH precision.
            const float face_h   = panel_seams
                ? (0.80f + (brush - 0.5f) * 0.16f + (fine - 0.5f) * 0.04f - rivet_dip)
                : (0.56f + (brush - 0.5f) * 0.62f + (fine - 0.5f) * 0.10f);
            const float hv       = rel_clampf(groove_h + (face_h - groove_h) * panel_mask, 0.04f, 0.99f);
            h_row[x] = hv;

            const float edge_glint = panel_mask * (1.0f - panel_mask) * 4.0f;
            const float face_l = rel_clampf(0.84f + panel_var + (brush - 0.5f) * 0.10f
                                          + edge_glint * 0.09f - rivet_dip * 0.35f, 0.45f, 1.0f);
            const float seam_l = 0.30f + 0.06f * fine;
            const float lum    = seam_l + (face_l - seam_l) * panel_mask;

            // Brushed faces stay crisp glossy-satin while recessed channels & bolt holes go rough.
            const float rgh_face = rel_clampf(0.36f + (0.5f - brush) * 0.14f + rivet_dip * 0.45f - edge_glint * 0.08f,
                                              0.20f, 0.72f);
            const float rgh_out  = 0.84f + (rgh_face - 0.84f) * panel_mask;
            const float met_out  = panel_seams ? (0.32f + 0.58f * panel_mask) : 0.95f;

            const size_t ox = (size_t)x * 4u;
            alb_row[ox + 0u] = rel_u8(lum * 0.97f);
            alb_row[ox + 1u] = rel_u8(lum * 1.00f);
            alb_row[ox + 2u] = rel_u8(lum * 1.04f);
            alb_row[ox + 3u] = 255u;

            mr_row[ox + 0u] = 255u;
            mr_row[ox + 1u] = rel_u8(rgh_out);
            mr_row[ox + 2u] = rel_u8(met_out);
            mr_row[ox + 3u] = 255u;
        }
    }
}

int texture_relief_build_brushed_metal(uint32_t dim, uint32_t seed,
                                       bool panel_seams, TextureReliefPack *out) {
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

    BrushedMetalCtx ctx = {
        .h = h, .alb = alb, .mr = mr, .dim = dim, .seed = seed, .panel_seams = panel_seams
    };
    rel_parallel_rows(dim, build_brushed_metal_rows, &ctx);

    uint8_t *nh  = nullptr;
    uint8_t *occ = nullptr;
    const float n_str = panel_seams ? 4.2f : 1.05f;
    if (texture_relief_bake_nh_from_height(h, dim, n_str, &nh, &occ) != 0) {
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
