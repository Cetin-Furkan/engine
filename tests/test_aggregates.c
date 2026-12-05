#include "aggregates.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static int s_fails = 0;

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
        s_fails++; \
    } \
} while (0)

static void test_archetypes_distinct(void) {
    AggregateSpecGpu specs[AGG_STONE_COUNT];
    agg_fill_ten_archetypes(1u, specs);

    bool seen_geo[AGG_STONE_COUNT] = {0};
    bool has_equant = false, has_flaky = false, has_elongated = false, has_bladed = false;
    bool has_concave_scoop = false, has_vesicles = false, has_rounded = false;

    for (uint32_t i = 0u; i < AGG_STONE_COUNT; ++i) {
        CHECK(specs[i].geology_kind < AGG_STONE_COUNT);
        CHECK(!seen_geo[specs[i].geology_kind]);
        seen_geo[specs[i].geology_kind] = true;

        CHECK(specs[i].plane_count >= 10u && specs[i].plane_count <= AGG_MAX_PLANES);
        CHECK(specs[i].scoop_count <= AGG_MAX_SCOOPS);
        CHECK(specs[i].zingg_scale[0] > 0.1f && specs[i].zingg_scale[1] > 0.1f && specs[i].zingg_scale[2] > 0.1f);
        CHECK(specs[i].stage_pos[3] >= 20.0f && specs[i].stage_pos[3] <= 60.0f);

        // Sort target Zingg ratios (L >= I >= S)
        float d0 = specs[i].zingg_scale[0], d1 = specs[i].zingg_scale[1], d2 = specs[i].zingg_scale[2];
        float L = fmaxf(d0, fmaxf(d1, d2));
        float S = fminf(d0, fminf(d1, d2));
        float I = d0 + d1 + d2 - L - S;
        float il = I / L;
        float si = S / I;
        const char *cls = agg_zingg_class_name(il, si);
        if (strcmp(cls, "Equant / Cubical") == 0)        has_equant = true;
        if (strcmp(cls, "Oblate / Flaky") == 0)          has_flaky = true;
        if (strcmp(cls, "Prolate / Elongated") == 0)     has_elongated = true;
        if (strcmp(cls, "Bladed / Flat-Elongated") == 0) has_bladed = true;

        if (specs[i].scoop_count >= 4u && specs[i].shape_params[1] >= 0.30f) has_concave_scoop = true;
        if (specs[i].extra[1] >= 0.10f)                                      has_vesicles = true;
        if (specs[i].shape_params[0] <= 10.0f)                               has_rounded = true;

        // Every stone has a unique non-overlapping stage slot
        for (uint32_t j = 0u; j < i; ++j) {
            float dx = specs[i].stage_pos[0] - specs[j].stage_pos[0];
            float dz = specs[i].stage_pos[2] - specs[j].stage_pos[2];
            CHECK(dx * dx + dz * dz >= 0.20f * 0.20f);
        }
    }

    // All 4 ASTM Zingg classes + concave conchoidal + vesicular + water-worn rounded MUST be represented!
    CHECK(has_equant);
    CHECK(has_flaky);
    CHECK(has_elongated);
    CHECK(has_bladed);
    CHECK(has_concave_scoop);
    CHECK(has_vesicles);
    CHECK(has_rounded);

    // Distinct master seeds must produce distinct GPU stone seeds!
    AggregateSpecGpu specs2[AGG_STONE_COUNT];
    agg_fill_ten_archetypes(2u, specs2);
    for (uint32_t i = 0u; i < AGG_STONE_COUNT; ++i) {
        CHECK(specs[i].seed != specs2[i].seed);
    }
}

static void test_gpu_subdivision_math(void) {
    // Verify AGG_TRIS_PER_STONE is an exact multiple of workgroup size 64
    // (guarantees zero cross-stone shared-memory reduction interference!)
    CHECK((AGG_TRIS_PER_STONE % 64u) == 0u);
    CHECK(AGG_TRIS_PER_STONE == 11520u);
    CHECK(AGG_TOTAL_TRIS == 115200u);
    CHECK(AGG_TOTAL_VERTS == 345600u);

    // Verify exact integer row/col bijection for every sub-triangle in [0..575]
    const uint32_t n = AGG_ICO_SUBDIV * AGG_ICO_SUBDIV;
    uint32_t count = 0u;
    for (uint32_t t = 0u; t < n; ++t) {
        uint32_t row = (uint32_t)floorf(sqrtf((float)t));
        if ((row + 1u) * (row + 1u) <= t) row++;
        if (row * row > t) row--;
        CHECK(row < AGG_ICO_SUBDIV);
        CHECK(row * row <= t && t < (row + 1u) * (row + 1u));
        uint32_t col = t - row * row;
        CHECK(col <= 2u * row);
        count++;
    }
    CHECK(count == n);
}

int main(void) {
    test_archetypes_distinct();
    test_gpu_subdivision_math();
    if (s_fails == 0) {
        printf("test_aggregates: all checks passed (10 GPU coarse aggregate archetypes, 4 Zingg classes, 115200 tris)\n");
        return 0;
    }
    fprintf(stderr, "test_aggregates: %d check(s) failed\n", s_fails);
    return 1;
}
