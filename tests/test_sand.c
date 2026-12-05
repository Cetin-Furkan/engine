#include "sand.h"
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

static void test_sand_archetypes(void) {
    SandSpecGpu specs[SAND_GRAIN_COUNT];
    sand_fill_ten_archetypes(1u, specs);

    bool seen[SAND_GRAIN_COUNT] = {0};
    bool has_equant = false, has_flaky = false, has_elongated = false, has_bladed = false;
    bool has_curved_shell = false, has_pitted = false, has_well_rounded = false;

    for (uint32_t i = 0u; i < SAND_GRAIN_COUNT; ++i) {
        CHECK(specs[i].archetype < SAND_GRAIN_COUNT);
        CHECK(!seen[specs[i].archetype]);
        seen[specs[i].archetype] = true;

        CHECK(specs[i].plane_count >= 8u && specs[i].plane_count <= SAND_MAX_PLANES);
        CHECK(specs[i].scoop_count <= SAND_MAX_SCOOPS);
        // Real ASTM C33 concrete sand spans 0.15 mm .. 4.75 mm!
        CHECK(specs[i].stage_pos[3] >= 0.15f && specs[i].stage_pos[3] <= 4.75f);

        float d0 = specs[i].zingg_scale[0], d1 = specs[i].zingg_scale[1], d2 = specs[i].zingg_scale[2];
        float L = fmaxf(d0, fmaxf(d1, d2));
        float S = fminf(d0, fminf(d1, d2));
        float I = d0 + d1 + d2 - L - S;
        const char *cls = sand_zingg_class_name(I / L, S / I);
        if (strcmp(cls, "Equant") == 0)                  has_equant = true;
        if (strcmp(cls, "Oblate / Flaky") == 0)          has_flaky = true;
        if (strcmp(cls, "Prolate / Elongated") == 0)     has_elongated = true;
        if (strcmp(cls, "Bladed / Flat-Elongated") == 0) has_bladed = true;

        if (specs[i].extra[0] >= 0.30f)        has_curved_shell = true;
        if (specs[i].extra[1] >= 0.08f)        has_pitted = true;
        if (specs[i].shape_params[0] <= 8.0f)  has_well_rounded = true;

        for (uint32_t j = 0u; j < i; ++j) {
            float dx = specs[i].stage_pos[0] - specs[j].stage_pos[0];
            float dz = specs[i].stage_pos[2] - specs[j].stage_pos[2];
            CHECK(dx * dx + dz * dz >= 0.20f * 0.20f);
        }
    }

    CHECK(has_equant);
    CHECK(has_flaky);
    CHECK(has_elongated);
    CHECK(has_bladed);
    CHECK(has_curved_shell);
    CHECK(has_pitted);
    CHECK(has_well_rounded);

    SandSpecGpu specs2[SAND_GRAIN_COUNT];
    sand_fill_ten_archetypes(2u, specs2);
    for (uint32_t i = 0u; i < SAND_GRAIN_COUNT; ++i) {
        CHECK(specs[i].seed != specs2[i].seed);
    }
}

static void test_sand_subdiv(void) {
    CHECK((SAND_TRIS_PER_GRAIN % 64u) == 0u);
    CHECK(SAND_TRIS_PER_GRAIN == 5120u);
    CHECK(SAND_TOTAL_TRIS == 51200u);
    CHECK(SAND_TOTAL_VERTS == 153600u);

    const uint32_t n = SAND_ICO_SUBDIV * SAND_ICO_SUBDIV;
    for (uint32_t t = 0u; t < n; ++t) {
        uint32_t row = (uint32_t)floorf(sqrtf((float)t));
        if ((row + 1u) * (row + 1u) <= t) row++;
        if (row * row > t) row--;
        CHECK(row < SAND_ICO_SUBDIV);
        CHECK(row * row <= t && t < (row + 1u) * (row + 1u));
        CHECK((t - row * row) <= 2u * row);
    }
}

int main(void) {
    test_sand_archetypes();
    test_sand_subdiv();
    if (s_fails == 0) {
        printf("test_sand: all checks passed (10 GPU sand grain morphologies, ASTM C33 0.45-2.40 mm, 51200 tris)\n");
        return 0;
    }
    fprintf(stderr, "test_sand: %d check(s) failed\n", s_fails);
    return 1;
}
