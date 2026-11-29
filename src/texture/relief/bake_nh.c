#include "texture/relief/relief_int.h"
#include <math.h>
#include <stdlib.h>

void texture_relief_free_pack(TextureReliefPack *pack) {
    if (pack == nullptr) {
        return;
    }
    free(pack->albedo_rgba);
    free(pack->nh_rgba);
    free(pack->mr_rgba);
    free(pack->occ_rgba);
    *pack = (TextureReliefPack){0};
}

int texture_relief_bake_nh_from_height(const float *height, uint32_t dim,
                                       float normal_strength,
                                       uint8_t **out_nh_rgba,
                                       uint8_t **out_occ_rgba) {
    if (height == nullptr || dim < 4u || out_nh_rgba == nullptr) {
        return -1;
    }
    const size_t nbytes = (size_t)dim * (size_t)dim * 4u;
    uint8_t *nh  = malloc(nbytes);
    uint8_t *occ = (out_occ_rgba != nullptr) ? malloc(nbytes) : nullptr;
    if (nh == nullptr || (out_occ_rgba != nullptr && occ == nullptr)) {
        free(nh);
        free(occ);
        return -1;
    }

    // Scale normal slope proportionally to texture resolution so physical slope is dim-invariant.
    const float slope_scale = normal_strength * ((float)dim * (1.0f / 256.0f));
    const int32_t idim = (int32_t)dim;

    // 8-direction multi-ring horizon occlusion offsets for realistic micro-cavity AO.
    static const int32_t k_dirs[8][2] = {
        { 1, 0 }, { -1, 0 }, { 0, 1 }, { 0, -1 },
        { 1, 1 }, { -1, 1 }, { 1, -1 }, { -1, -1 },
    };

    for (int32_t y = 0; y < idim; ++y) {
        const int32_t ym = (y + idim - 1) % idim;
        const int32_t yp = (y + 1) % idim;
        for (int32_t x = 0; x < idim; ++x) {
            const int32_t xm = (x + idim - 1) % idim;
            const int32_t xp = (x + 1) % idim;

            const float h00 = height[ym * idim + xm];
            const float h10 = height[ym * idim + x];
            const float h20 = height[ym * idim + xp];
            const float h01 = height[y  * idim + xm];
            const float hc  = height[y  * idim + x];
            const float h21 = height[y  * idim + xp];
            const float h02 = height[yp * idim + xm];
            const float h12 = height[yp * idim + x];
            const float h22 = height[yp * idim + xp];

            // Rotationally isotropic 3x3 Scharr gradient (eliminates diagonal stair-stepping).
            const float dhdx = ((3.0f * (h20 - h00) + 10.0f * (h21 - h01) + 3.0f * (h22 - h02)) * (1.0f / 32.0f)) * slope_scale;
            const float dhdy = ((3.0f * (h02 - h00) + 10.0f * (h12 - h10) + 3.0f * (h22 - h20)) * (1.0f / 32.0f)) * slope_scale;

            float nx = -dhdx;
            float ny = -dhdy;
            float nz = 1.0f;
            const float inv = 1.0f / sqrtf(nx * nx + ny * ny + nz * nz);
            nx *= inv;
            ny *= inv;
            nz *= inv;

            const size_t o = ((size_t)y * (size_t)dim + (size_t)x) * 4u;
            nh[o + 0u] = rel_u8(nx * 0.5f + 0.5f);
            nh[o + 1u] = rel_u8(ny * 0.5f + 0.5f);
            nh[o + 2u] = rel_u8(nz * 0.5f + 0.5f);
            nh[o + 3u] = rel_u8(hc);

            if (occ != nullptr) {
                // Multi-ring horizon-angle micro-cavity AO (2 concentric rings across 8 azimuths).
                const int32_t r1 = dim >= 256u ? 2 : 1;
                const int32_t r2 = dim >= 256u ? 6 : 3;
                float occ_acc = 0.0f;
                for (int d = 0; d < 8; ++d) {
                    const float diag_len = (d < 4) ? 1.0f : 1.41421356f;
                    int32_t x1 = (x + k_dirs[d][0] * r1 + idim * 4) % idim;
                    int32_t y1 = (y + k_dirs[d][1] * r1 + idim * 4) % idim;
                    int32_t x2 = (x + k_dirs[d][0] * r2 + idim * 4) % idim;
                    int32_t y2 = (y + k_dirs[d][1] * r2 + idim * 4) % idim;
                    float dh1 = fmaxf(height[y1 * idim + x1] - hc, 0.0f) / ((float)r1 * diag_len);
                    float dh2 = fmaxf(height[y2 * idim + x2] - hc, 0.0f) / ((float)r2 * diag_len);
                    float slope = fmaxf(dh1, dh2 * 1.4f) * (slope_scale * 0.55f);
                    // Horizon solid-angle cosine occlusion: sin(atan(s)) = s / sqrt(1 + s^2)
                    occ_acc += slope / sqrtf(1.0f + slope * slope);
                }
                float cavity = 1.0f - rel_clampf(occ_acc * (1.0f / 8.0f) * 1.15f, 0.0f, 0.72f);
                // Blend subtle absolute-depth groove darkening into micro-cavity AO.
                float ao_val = rel_clampf(cavity * (0.68f + 0.32f * sqrtf(rel_clampf(hc, 0.0f, 1.0f))), 0.22f, 1.0f);
                uint8_t ao_u8 = rel_u8(ao_val);
                occ[o + 0u] = ao_u8;
                occ[o + 1u] = ao_u8;
                occ[o + 2u] = ao_u8;
                occ[o + 3u] = 255u;
            }
        }
    }

    *out_nh_rgba = nh;
    if (out_occ_rgba != nullptr) {
        *out_occ_rgba = occ;
    }
    return 0;
}
