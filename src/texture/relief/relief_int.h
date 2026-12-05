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

static inline int32_t rel_wrap(int32_t i, int32_t p) {
    if ((p & (p - 1)) == 0) {
        return i & (p - 1);
    }
    if ((uint32_t)i < (uint32_t)p) {
        return i;
    }
    int32_t r = i % p;
    return r < 0 ? (r + p) : r;
}

static inline int32_t rel_wrap_near(int32_t i, int32_t p) {
    if (i < 0) return i + p;
    if (i >= p) return i - p;
    return i;
}

static inline int32_t rel_floori(float x) {
    int32_t i = (int32_t)x;
    return i - (x < (float)i);
}

static inline float rel_periodic_vnoise(float u, float v, int32_t px, int32_t py, uint32_t seed) {
    float fx = u * (float)px;
    float fy = v * (float)py;
    int32_t ix = rel_floori(fx);
    int32_t iy = rel_floori(fy);
    float tx = fx - (float)ix;
    float ty = fy - (float)iy;
    // Quintic C2 Hermite fade eliminates derivative ridges in Scharr normal maps!
    tx = tx * tx * tx * (tx * (tx * 6.0f - 15.0f) + 10.0f);
    ty = ty * ty * ty * (ty * (ty * 6.0f - 15.0f) + 10.0f);

    int32_t x0 = rel_wrap(ix, px);
    int32_t y0 = rel_wrap(iy, py);
    int32_t x1 = (x0 + 1 == px) ? 0 : (x0 + 1);
    int32_t y1 = (y0 + 1 == py) ? 0 : (y0 + 1);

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
        cx <<= 1;
        cy <<= 1;
        amp *= 0.5f;
    }
    return norm > 1.0e-6f ? (sum / norm) : 0.0f;
}

// Periodic seamless Worley cellular distance (returns f1 = nearest, f2 = second nearest).
// Uses squared distances inside the 3x3 cell loop (2 sqrtf instead of 9 -> bit-exact!) and
// zero signed idiv instructions via hoisted near-wrap indices.
static inline void rel_periodic_worley(float u, float v, int32_t cells, uint32_t seed,
                                       float *out_f1, float *out_f2) {
    float fx = u * (float)cells;
    float fy = v * (float)cells;
    int32_t ix = rel_floori(fx);
    int32_t iy = rel_floori(fy);
    int32_t bx = rel_wrap(ix, cells);
    int32_t by = rel_wrap(iy, cells);

    float f1_sq = 100.0f;
    float f2_sq = 100.0f;
    for (int32_t oy = -1; oy <= 1; ++oy) {
        int32_t cy = iy + oy;
        int32_t wy = rel_wrap_near(by + oy, cells);
        for (int32_t ox = -1; ox <= 1; ++ox) {
            int32_t cx = ix + ox;
            int32_t wx = rel_wrap_near(bx + ox, cells);
            float jx = 0.15f + 0.70f * rel_hash2f(wx, wy, seed + 17u);
            float jy = 0.15f + 0.70f * rel_hash2f(wx, wy, seed + 89u);
            float dx = ((float)cx + jx) - fx;
            float dy = ((float)cy + jy) - fy;
            float d2 = dx * dx + dy * dy;
            if (d2 < f1_sq) {
                f2_sq = f1_sq;
                f1_sq = d2;
            } else if (d2 < f2_sq) {
                f2_sq = d2;
            }
        }
    }
    *out_f1 = sqrtf(f1_sq);
    *out_f2 = sqrtf(f2_sq);
}

typedef void (*RelRowRangeFn)(uint32_t y0, uint32_t y1, void *ctx);

void rel_parallel_rows(uint32_t rows, RelRowRangeFn fn, void *ctx);
