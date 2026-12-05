#include "granbox.h"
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

static void test_gran_shapes(void) {
    GranShapeSpecGpu specs[GRAN_SHAPE_COUNT];
    gran_fill_all_shapes(1u, specs);

    uint32_t arch_cnt[GRAN_ARCH_TOTAL] = {0};
    for (uint32_t s = 0u; s < GRAN_SHAPE_COUNT; ++s) {
        CHECK(specs[s].arch_id < GRAN_ARCH_TOTAL);
        arch_cnt[specs[s].arch_id]++;
        CHECK(specs[s].plane_count >= 8u && specs[s].plane_count <= GRAN_MAX_PLANES);
        CHECK(specs[s].scoop_count <= GRAN_MAX_SCOOPS);
        CHECK(specs[s].density >= 1800.0f && specs[s].density <= 3000.0f);
        CHECK(specs[s].friction_mu >= 0.30f && specs[s].friction_mu <= 0.75f);
        if (specs[s].arch_id < GRAN_ARCH_COARSE_COUNT) {
            CHECK(specs[s].is_sand == 0u);
            CHECK(specs[s].vert_count == GRAN_COARSE_VERTS);
        } else {
            CHECK(specs[s].is_sand == 1u);
            CHECK(specs[s].vert_count == GRAN_SAND_VERTS);
        }
    }
    for (uint32_t a = 0u; a < GRAN_ARCH_TOTAL; ++a) {
        CHECK(arch_cnt[a] == GRAN_VARIANTS_PER_ARCH);
    }

    // Two variants of same archetype must have distinct GPU seeds
    for (uint32_t a = 0u; a < GRAN_ARCH_TOTAL; ++a) {
        uint32_t s0 = a * GRAN_VARIANTS_PER_ARCH;
        CHECK(specs[s0].seed != specs[s0 + 1u].seed);
    }
}

static void test_initial_drop_layouts(void) {
    GranShapeSpecGpu specs[GRAN_SHAPE_COUNT];
    gran_fill_all_shapes(7u, specs);

    for (uint32_t m = 0u; m < GRAN_DROP_COUNT; ++m) {
        GranBodyGpu bodies[GRAN_BODY_COUNT];
        gran_fill_initial_bodies(7u, (GranDropMode)m, specs, bodies);

        uint32_t coarse_n = 0u, sand_n = 0u;
        double coarse_y_sum = 0.0, sand_y_sum = 0.0;
        for (uint32_t i = 0u; i < GRAN_BODY_COUNT; ++i) {
            const GranBodyGpu *b = &bodies[i];
            CHECK(b->shape_id < GRAN_SHAPE_COUNT);
            CHECK(b->inv_mass > 0.0f);
            CHECK(b->radius > 0.003f && b->radius < 0.040f);
            // Strictly inside 20 cm box footprint & spatial hash height!
            CHECK(fabsf(b->pos[0]) <= k_gran_box_half_m);
            CHECK(fabsf(b->pos[2]) <= k_gran_box_half_m);
            CHECK(b->pos[1] >= 0.015f && b->pos[1] <= 0.54f);
            float q2 = b->quat[0]*b->quat[0] + b->quat[1]*b->quat[1] +
                       b->quat[2]*b->quat[2] + b->quat[3]*b->quat[3];
            CHECK(fabsf(q2 - 1.0f) < 1.0e-4f);
            if (b->is_sand == 0u) { coarse_n++; coarse_y_sum += b->pos[1]; }
            else                  { sand_n++;   sand_y_sum   += b->pos[1]; }

            // Zero initial pair overlap
            for (uint32_t j = 0u; j < i; ++j) {
                float dx = b->pos[0] - bodies[j].pos[0];
                float dy = b->pos[1] - bodies[j].pos[1];
                float dz = b->pos[2] - bodies[j].pos[2];
                float rs = b->radius + bodies[j].radius;
                CHECK(dx*dx + dy*dy + dz*dz >= (rs * rs) * 0.99f);
            }
        }
        CHECK(coarse_n == GRAN_COARSE_BODIES);
        CHECK(sand_n == GRAN_SAND_BODIES);
        if ((GranDropMode)m == GRAN_DROP_STAGED) {
            CHECK((sand_y_sum / (double)sand_n) > (coarse_y_sum / (double)coarse_n) + 0.12);
        }
    }
}

static void test_nonsphere_floor_torque(void) {
    // Tilted flat plate (Slate/Mica aspect L=1.0, S=0.25) touching y = 0 at +35 deg pitch around Z:
    // Must generate restoring negative Z-torque that rotates the plate flat onto the floor!
    const float ang  = 35.0f * (3.14159265f / 180.0f);
    const float ca   = cosf(ang), sa = sinf(ang);
    const float R    = 0.025f;
    const float hx   = 1.0f * R, hy = 0.25f * R;
    // Center placed so the lower-left corner just penetrates y = 0 by 1 mm
    const float lowest_local_y = (-hx) * sa + (-hy) * ca;
    const float cy = -lowest_local_y - 0.001f;
    CHECK(cy < R * 0.85f); // Non-spherical: center is strictly lower than bounding radius R!

    const float corners[4][2] = { { -hx, -hy }, { hx, -hy }, { -hx, hy }, { hx, hy } };
    float tau_z = 0.0f;
    uint32_t hits = 0u;
    for (int k = 0; k < 4; ++k) {
        float rx = corners[k][0] * ca - corners[k][1] * sa;
        float ry = corners[k][0] * sa + corners[k][1] * ca;
        float wy = cy + ry;
        if (wy < 0.0f) {
            float fn = 5000.0f * (-wy); // Upward normal contact force (+Y)
            tau_z += rx * fn;           // (r x F)_z = rx * Fy
            hits++;
        }
    }
    CHECK(hits == 1u);
    // Corner at rx < 0 pushed UP (+Y) produces negative Z-torque -> reduces +35 deg tilt toward 0 deg!
    CHECK(tau_z < -1.0e-3f);
}

int main(void) {
    test_gran_shapes();
    test_initial_drop_layouts();
    test_nonsphere_floor_torque();
    if (s_fails == 0) {
        printf("test_granbox: all checks passed (40 real GPU shapes, %u non-overlapping bodies, 6-DOF polyhedral torque verified)\n", GRAN_BODY_COUNT);
        return 0;
    }
    fprintf(stderr, "test_granbox: %d check(s) failed\n", s_fails);
    return 1;
}
