#pragma once

#include "texture/relief.h"
#include <math.h>
#include <stdint.h>

static constexpr float k_rel_tau = 6.28318530717958647692f;

static inline float rel_clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline float rel_smoothstep(float e0, float e1, float x) {
    float t = rel_clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

static inline uint8_t rel_u8(float x) {
    int32_t v = (int32_t)(rel_clampf(x, 0.0f, 1.0f) * 255.0f + 0.5f);
    return (uint8_t)v;
}

static inline uint32_t rel_hash2i(int32_t x, int32_t y, uint32_t seed) {
    uint32_t h = (uint32_t)x * 374761393u + (uint32_t)y * 668265263u + seed * 1442695041u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

static inline float rel_hash2f(int32_t x, int32_t y, uint32_t seed) {
    return (float)(rel_hash2i(x, y, seed) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

static inline float rel_periodic_vnoise(float u, float v, int32_t px, int32_t py, uint32_t seed) {
    float fx = u * (float)px;
    float fy = v * (float)py;
    int32_t ix = (int32_t)floorf(fx);
    int32_t iy = (int32_t)floorf(fy);
    float tx = fx - (float)ix;
    float ty = fy - (float)iy;
    // Quintic C2 Hermite fade eliminates derivative ridges in Scharr normal maps!
    tx = tx * tx * tx * (tx * (tx * 6.0f - 15.0f) + 10.0f);
    ty = ty * ty * ty * (ty * (ty * 6.0f - 15.0f) + 10.0f);

    int32_t x0 = ((ix % px) + px) % px;
    int32_t y0 = ((iy % py) + py) % py;
    int32_t x1 = (x0 + 1) % px;
    int32_t y1 = (y0 + 1) % py;

    float v00 = rel_hash2f(x0, y0, seed);
    float v10 = rel_hash2f(x1, y0, seed);
    float v01 = rel_hash2f(x0, y1, seed);
    float v11 = rel_hash2f(x1, y1, seed);
    float a = v00 + (v10 - v00) * tx;
    float b = v01 + (v11 - v01) * tx;
    return a + (b - a) * ty;
}

static inline float rel_periodic_fbm(float u, float v, int32_t px, int32_t py,
                                     uint32_t octaves, uint32_t seed) {
    float sum = 0.0f;
    float amp = 0.5f;
    float norm = 0.0f;
    int32_t cx = px;
    int32_t cy = py;
    for (uint32_t o = 0u; o < octaves; ++o) {
        sum  += amp * rel_periodic_vnoise(u, v, cx, cy, seed + o * 53u);
        norm += amp;
        cx *= 2;
        cy *= 2;
        amp *= 0.5f;
    }
    return norm > 1.0e-6f ? (sum / norm) : 0.0f;
}

// Periodic seamless Worley cellular distance (returns f1 = nearest, f2 = second nearest).
static inline void rel_periodic_worley(float u, float v, int32_t cells, uint32_t seed,
                                       float *out_f1, float *out_f2) {
    float fx = u * (float)cells;
    float fy = v * (float)cells;
    int32_t ix = (int32_t)floorf(fx);
    int32_t iy = (int32_t)floorf(fy);
    float f1 = 10.0f;
    float f2 = 10.0f;
    for (int32_t oy = -1; oy <= 1; ++oy) {
        for (int32_t ox = -1; ox <= 1; ++ox) {
            int32_t cx = ix + ox;
            int32_t cy = iy + oy;
            int32_t wx = ((cx % cells) + cells) % cells;
            int32_t wy = ((cy % cells) + cells) % cells;
            float jx = 0.15f + 0.70f * rel_hash2f(wx, wy, seed + 17u);
            float jy = 0.15f + 0.70f * rel_hash2f(wx, wy, seed + 89u);
            float dx = ((float)cx + jx) - fx;
            float dy = ((float)cy + jy) - fy;
            float d  = sqrtf(dx * dx + dy * dy);
            if (d < f1) {
                f2 = f1;
                f1 = d;
            } else if (d < f2) {
                f2 = d;
            }
        }
    }
    *out_f1 = f1;
    *out_f2 = f2;
}
