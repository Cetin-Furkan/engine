#include "mesostructure/mesostructure.h"
#include <math.h>

static uint32_t xorshift32(uint32_t *s) {
    uint32_t x = *s;
    if (x == 0u) x = 0x20C04E71u;
    x ^= x << 13u;
    x ^= x >> 17u;
    x ^= x << 5u;
    *s = x;
    return x;
}

static float rand_f01(uint32_t *s) {
    return (float)(xorshift32(s) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static float rand_range(uint32_t *s, float lo, float hi) {
    return lo + (hi - lo) * rand_f01(s);
}

void concrete_gravel_generate(uint32_t seed, float domain_size_m,
                              ConcreteGravelStone *out_stones, uint32_t max_stones,
                              uint32_t *out_count) {
    if (out_stones == nullptr || out_count == nullptr || max_stones == 0u) {
        return;
    }
    *out_count = 0u;
    uint32_t rng = seed != 0u ? seed : 0xC04C8E7Eu;

    // Fuller aggregate grading curve: place largest angular stones first, then medium, then smaller gravel!
    // Inside a 20 cm (0.20 m) cube, realistic coarse aggregate runs from 14 mm to 44 mm diameter (r = 7..22 mm).
    const float half = domain_size_m * 0.5f;
    uint32_t placed = 0u;

    // 3 size tiers for realistic structural concrete coarse-aggregate gradation (~32..36% volume)
    static const struct {
        uint32_t target;
        float    r_min;
        float    r_max;
    } k_tiers[3] = {
        { 14u, 0.022f, 0.030f }, // Large angular crushed basalt stones (44..60 mm span — crisp wave highways!)
        { 26u, 0.015f, 0.021f }, // Medium angular gravel (30..42 mm)
        { 36u, 0.010f, 0.014f }, // Small coarse aggregate (20..28 mm)
    };

    for (uint32_t tier = 0u; tier < 3u && placed < max_stones; ++tier) {
        uint32_t tier_placed = 0u;
        for (uint32_t attempt = 0u; attempt < 1400u && tier_placed < k_tiers[tier].target && placed < max_stones; ++attempt) {
            float r = rand_range(&rng, k_tiers[tier].r_min, k_tiers[tier].r_max);
            // Keep a thin mortar cover near top/bottom so the wave visibly enters mortar->gravel->mortar->anvil!
            float pad_xz = r * 0.65f + 0.004f;
            float pad_y  = r * 0.78f + 0.010f;
            float c[3] = {
                rand_range(&rng, -half + pad_xz, half - pad_xz),
                rand_range(&rng, pad_y, domain_size_m - pad_y),
                rand_range(&rng, -half + pad_xz, half - pad_xz),
            };

            // Minimum mortar film separation between gravel stones (real concrete paste coat)
            bool overlap = false;
            for (uint32_t j = 0u; j < placed; ++j) {
                float dx = c[0] - out_stones[j].center[0];
                float dy = c[1] - out_stones[j].center[1];
                float dz = c[2] - out_stones[j].center[2];
                float min_d = (r + out_stones[j].radius) * 0.88f + 0.004f;
                if (dx * dx + dy * dy + dz * dz < min_d * min_d) {
                    overlap = true;
                    break;
                }
            }
            if (overlap) {
                continue;
            }

            // Generate 8..10 random angular polyhedral clipping planes (gives true crushed-rock facets!)
            ConcreteGravelStone st = {
                .center      = { c[0], c[1], c[2] },
                .radius      = r,
                .plane_count = 8u + (xorshift32(&rng) % 3u),
                .grain_id    = placed + 1u,
            };
            // Random anisotropic rock elongation (flat/elongated crushed stone ratios!)
            float ax = rand_range(&rng, 0.78f, 1.22f);
            float ay = rand_range(&rng, 0.76f, 1.24f);
            float az = rand_range(&rng, 0.78f, 1.22f);

            for (uint32_t p = 0u; p < st.plane_count; ++p) {
                // Fibonacci-jittered sphere directions so every stone is closed & convex
                float t   = ((float)p + 0.5f) / (float)st.plane_count;
                float phi = acosf(1.0f - 2.0f * t) + rand_range(&rng, -0.25f, 0.25f);
                float th  = 2.39996323f * (float)p + rand_range(&rng, -0.35f, 0.35f);
                float nx  = sinf(phi) * cosf(th);
                float ny  = cosf(phi);
                float nz  = sinf(phi) * sinf(th);
                float len = sqrtf(nx * nx + ny * ny + nz * nz);
                if (len < 1.0e-5f) { nx = 0.0f; ny = 1.0f; nz = 0.0f; len = 1.0f; }
                nx /= len; ny /= len; nz /= len;

                float dir_scale = sqrtf((nx * ax) * (nx * ax) + (ny * ay) * (ny * ay) + (nz * az) * (nz * az));
                float d = r * dir_scale * rand_range(&rng, 0.80f, 1.08f);
                st.planes[p][0] = nx;
                st.planes[p][1] = ny;
                st.planes[p][2] = nz;
                st.planes[p][3] = d;
            }
            out_stones[placed++] = st;
            tier_placed++;
        }
    }
    *out_count = placed;
}

bool concrete_gravel_contains(const ConcreteGravelStone *stone, const float p[3]) {
    float dx = p[0] - stone->center[0];
    float dy = p[1] - stone->center[1];
    float dz = p[2] - stone->center[2];
    float r_hi = stone->radius * 1.30f;
    if (dx * dx + dy * dy + dz * dz > r_hi * r_hi) {
        return false;
    }
    for (uint32_t k = 0u; k < stone->plane_count; ++k) {
        float proj = dx * stone->planes[k][0] + dy * stone->planes[k][1] + dz * stone->planes[k][2];
        if (proj > stone->planes[k][3]) {
            return false;
        }
    }
    return true;
}
