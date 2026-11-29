#include "texture/relief/relief_int.h"
#include <math.h>
#include <stdlib.h>

int texture_relief_build_basalt(uint32_t dim, uint32_t seed,
                                bool carved_bands, TextureReliefPack *out) {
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

    for (uint32_t y = 0u; y < dim; ++y) {
        const float v = (float)y / (float)dim;
        for (uint32_t x = 0u; x < dim; ++x) {
            const float u = (float)x / (float)dim;

            // Multi-scale volcanic basalt grain + cellular mineral fracture fissures.
            const float fbm1 = rel_periodic_fbm(u, v, 8, 8, 4u, seed + 17u);
            const float fbm2 = rel_periodic_fbm(u, v, 32, 32, 3u, seed + 61u);
            float f1 = 0.0f, f2 = 0.0f;
            rel_periodic_worley(u, v, 10, seed + 113u, &f1, &f2);
            const float crack = rel_smoothstep(0.08f, 0.0f, f2 - f1);

            float band_mask = 1.0f;
            if (carved_bands) {
                // Carved architectural horizontal relief channels for perimeter walls & plinths.
                float by = v * 3.0f;
                float ly = by - floorf(by);
                float dy = fminf(ly, 1.0f - ly);
                band_mask = rel_smoothstep(0.025f, 0.085f, dy);
            }

            const float base_h = 0.78f + (fbm1 - 0.5f) * 0.22f + (fbm2 - 0.5f) * 0.10f - crack * 0.24f;
            const float ch_h   = 0.22f + 0.08f * fbm2;
            const float hv     = rel_clampf(ch_h + (base_h - ch_h) * band_mask, 0.05f, 0.99f);
            h[(size_t)y * dim + x] = hv;

            const float edge_l = band_mask * (1.0f - band_mask) * 4.0f;
            const float face_l = rel_clampf(0.82f + (fbm1 - 0.5f) * 0.16f + (fbm2 - 0.5f) * 0.08f
                                          + edge_l * 0.08f - crack * 0.28f, 0.32f, 1.0f);
            const float ch_l   = 0.40f + 0.08f * fbm2;
            const float lum    = ch_l + (face_l - ch_l) * band_mask;

            const float rgh_face = rel_clampf(0.62f + (0.5f - fbm1) * 0.18f + crack * 0.26f - edge_l * 0.08f,
                                              0.42f, 0.92f);
            const float rgh_out  = 0.92f + (rgh_face - 0.92f) * band_mask;

            const size_t o = ((size_t)y * dim + x) * 4u;
            alb[o + 0u] = rel_u8(lum * 0.96f);
            alb[o + 1u] = rel_u8(lum * 0.99f);
            alb[o + 2u] = rel_u8(lum * 1.04f);
            alb[o + 3u] = 255u;

            mr[o + 0u] = 255u;
            mr[o + 1u] = rel_u8(rgh_out);
            mr[o + 2u] = rel_u8(0.08f * band_mask);
            mr[o + 3u] = 255u;
        }
    }

    uint8_t *nh  = nullptr;
    uint8_t *occ = nullptr;
    const float n_str = carved_bands ? 4.0f : 2.8f;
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
