#include "granbox.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

// ============================================================================
// ALL 10 Real Coarse Aggregate Archetypes + ALL 10 Real Sand Morphologies!
//   CPU defines geological recipe parameters ONLY — the GPU synthesizes every
//   cleavage plane, concave scar, 26-pt real collision hull, inertia tensor,
//   and 3D watertight triangle mesh (plus MLA Degree-4 SH radial latent)!
// ============================================================================

static uint32_t pcg_step(uint32_t *state) {
    *state = (*state) * 747796405u + 2891336453u;
    uint32_t w = ((*state >> ((*state >> 28u) + 4u)) ^ *state) * 277803737u;
    return (w >> 22u) ^ w;
}

static float rand01(uint32_t *state) {
    return (float)(pcg_step(state) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static float rand_range(uint32_t *state, float lo, float hi) {
    return lo + (hi - lo) * rand01(state);
}

static void rand_unit_quat(uint32_t *state, float q[4]) {
    float u1 = rand01(state);
    float u2 = rand01(state) * 6.283185307f;
    float u3 = rand01(state) * 6.283185307f;
    float s1 = sqrtf(fmaxf(1.0f - u1, 0.0f));
    float s2 = sqrtf(fmaxf(u1, 0.0f));
    q[0] = s1 * sinf(u2);
    q[1] = s1 * cosf(u2);
    q[2] = s2 * sinf(u3);
    q[3] = s2 * cosf(u3);
    float len = sqrtf(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
    if (len > 1.0e-6f) {
        q[0] /= len; q[1] /= len; q[2] /= len; q[3] /= len;
    } else {
        q[0] = 0.0f; q[1] = 0.0f; q[2] = 0.0f; q[3] = 1.0f;
    }
}

void gran_fill_all_shapes(uint32_t master_seed, GranShapeSpecGpu out_shapes[GRAN_SHAPE_COUNT]) {
    if (out_shapes == nullptr) {
        return;
    }
    const uint32_t base_s = (master_seed != 0u) ? master_seed : 0x6B042026u;

    // 10 Real Coarse Aggregate Templates (arch_id 0..9)
    static const GranShapeSpecGpu k_coarse[GRAN_ARCH_COARSE_COUNT] = {
        // #0 Crushed Basalt (Angular Cubical)
        { .seed = 0x13579BDFu, .arch_id = 0u, .is_sand = 0u, .plane_count = 16u, .scoop_count = 2u,
          .vert_count = GRAN_COARSE_VERTS, .density = 2850.0f, .friction_mu = 0.65f,
          .zingg_scale  = { 1.00f, 0.88f, 0.82f, 0.16f },
          .shape_params = { 165.0f, 0.14f, 0.018f, 0.94f },
          .color_a      = { 0.075f, 0.084f, 0.102f, 0.70f },
          .color_b      = { 0.165f, 0.178f, 0.205f, 0.72f },
          .extra        = { 0.000f, 0.000f, 0.06f, 0.95f } },
        // #1 Crushed Granite (Coarse Polyhedral)
        { .seed = 0x2468ACE1u, .arch_id = 1u, .is_sand = 0u, .plane_count = 14u, .scoop_count = 3u,
          .vert_count = GRAN_COARSE_VERTS, .density = 2660.0f, .friction_mu = 0.64f,
          .zingg_scale  = { 1.00f, 0.80f, 0.72f, 0.18f },
          .shape_params = { 115.0f, 0.18f, 0.032f, 0.90f },
          .color_a      = { 0.380f, 0.310f, 0.275f, 0.62f },
          .color_b      = { 0.580f, 0.560f, 0.535f, 0.50f },
          .extra        = { 0.000f, 0.000f, 0.10f, 0.80f } },
        // #2 Jaw-Crushed Limestone (Blocky Prism)
        { .seed = 0x369CF258u, .arch_id = 2u, .is_sand = 0u, .plane_count = 12u, .scoop_count = 2u,
          .vert_count = GRAN_COARSE_VERTS, .density = 2580.0f, .friction_mu = 0.62f,
          .zingg_scale  = { 1.00f, 0.66f, 0.82f, 0.16f },
          .shape_params = { 72.0f, 0.13f, 0.022f, 0.88f },
          .color_a      = { 0.440f, 0.415f, 0.365f, 0.76f },
          .color_b      = { 0.310f, 0.295f, 0.260f, 0.25f },
          .extra        = { 0.016f, 0.000f, 0.05f, 0.75f } },
        // #3 Flaky Slate / Gneiss Chip (Oblate Laminar Plate)
        { .seed = 0x48C1059Au, .arch_id = 3u, .is_sand = 0u, .plane_count = 15u, .scoop_count = 2u,
          .vert_count = GRAN_COARSE_VERTS, .density = 2720.0f, .friction_mu = 0.58f,
          .zingg_scale  = { 1.00f, 0.31f, 0.84f, 0.14f },
          .shape_params = { 130.0f, 0.12f, 0.024f, 0.92f },
          .color_a      = { 0.115f, 0.138f, 0.172f, 0.52f },
          .color_b      = { 0.245f, 0.275f, 0.312f, 0.40f },
          .extra        = { 0.036f, 0.000f, 0.14f, 0.88f } },
        // #4 Elongated Traprock Rod (Prolate Prism)
        { .seed = 0x5AE217BCu, .arch_id = 4u, .is_sand = 0u, .plane_count = 13u, .scoop_count = 2u,
          .vert_count = GRAN_COARSE_VERTS, .density = 2900.0f, .friction_mu = 0.66f,
          .zingg_scale  = { 1.38f, 0.48f, 0.44f, 0.16f },
          .shape_params = { 150.0f, 0.14f, 0.020f, 0.93f },
          .color_a      = { 0.112f, 0.126f, 0.110f, 0.66f },
          .color_b      = { 0.215f, 0.228f, 0.205f, 0.65f },
          .extra        = { 0.000f, 0.000f, 0.22f, 0.95f } },
        // #5 Bladed Quartzite Shard (Sharp Wedge)
        { .seed = 0x6C0329DEu, .arch_id = 5u, .is_sand = 0u, .plane_count = 14u, .scoop_count = 2u,
          .vert_count = GRAN_COARSE_VERTS, .density = 2650.0f, .friction_mu = 0.64f,
          .zingg_scale  = { 1.24f, 0.29f, 0.62f, 0.18f },
          .shape_params = { 185.0f, 0.14f, 0.014f, 0.95f },
          .color_a      = { 0.460f, 0.480f, 0.505f, 0.42f },
          .color_b      = { 0.650f, 0.645f, 0.630f, 0.35f },
          .extra        = { 0.000f, 0.000f, 0.54f, 0.96f } },
        // #6 Conchoidal Flint / Chert (Concave Fracture)
        { .seed = 0x7E243BF0u, .arch_id = 6u, .is_sand = 0u, .plane_count = 12u, .scoop_count = 6u,
          .vert_count = GRAN_COARSE_VERTS, .density = 2620.0f, .friction_mu = 0.52f,
          .zingg_scale  = { 1.04f, 0.72f, 0.76f, 0.20f },
          .shape_params = { 140.0f, 0.28f, 0.010f, 0.92f },
          .color_a      = { 0.068f, 0.074f, 0.084f, 0.26f },
          .color_b      = { 0.540f, 0.500f, 0.435f, 0.12f },
          .extra        = { 0.000f, 0.000f, 0.12f, 0.70f } },
        // #7 River-Tumbled Gravel Cobble (Rounded Stream Stone)
        { .seed = 0x8F454E12u, .arch_id = 7u, .is_sand = 0u, .plane_count = 16u, .scoop_count = 0u,
          .vert_count = GRAN_COARSE_VERTS, .density = 2640.0f, .friction_mu = 0.36f,
          .zingg_scale  = { 1.12f, 0.52f, 0.78f, 0.22f },
          .shape_params = { 7.5f, 0.00f, 0.020f, 0.45f },
          .color_a      = { 0.360f, 0.290f, 0.215f, 0.44f },
          .color_b      = { 0.195f, 0.190f, 0.185f, 0.22f },
          .extra        = { 0.000f, 0.000f, 0.08f, 0.05f } },
        // #8 Sub-Rounded Glacial Gravel
        { .seed = 0x91665F34u, .arch_id = 8u, .is_sand = 0u, .plane_count = 15u, .scoop_count = 2u,
          .vert_count = GRAN_COARSE_VERTS, .density = 2650.0f, .friction_mu = 0.48f,
          .zingg_scale  = { 1.06f, 0.68f, 0.84f, 0.18f },
          .shape_params = { 18.0f, 0.10f, 0.022f, 0.68f },
          .color_a      = { 0.265f, 0.258f, 0.248f, 0.64f },
          .color_b      = { 0.400f, 0.365f, 0.315f, 0.28f },
          .extra        = { 0.000f, 0.000f, 0.10f, 0.28f } },
        // #9 Vesicular Volcanic Scoria (Porous Lightweight Lava)
        { .seed = 0xA3876156u, .arch_id = 9u, .is_sand = 0u, .plane_count = 18u, .scoop_count = 4u,
          .vert_count = GRAN_COARSE_VERTS, .density = 1850.0f, .friction_mu = 0.68f,
          .zingg_scale  = { 1.04f, 0.78f, 0.82f, 0.12f },
          .shape_params = { 62.0f, 0.22f, 0.044f, 0.86f },
          .color_a      = { 0.185f, 0.088f, 0.068f, 0.88f },
          .color_b      = { 0.082f, 0.068f, 0.072f, 0.10f },
          .extra        = { 0.000f, 0.155f, 0.12f, 0.35f } },
    };

    // 10 Real Sand Grain Templates (arch_id 10..19)
    static const GranShapeSpecGpu k_sand[GRAN_ARCH_SAND_COUNT] = {
        // #10 Crushed Quartz M-Sand (Very Angular)
        { .seed = 0x114477AAu, .arch_id = 10u, .is_sand = 1u, .plane_count = 11u, .scoop_count = 2u,
          .vert_count = GRAN_SAND_VERTS, .density = 2650.0f, .friction_mu = 0.64f,
          .zingg_scale  = { 1.00f, 0.84f, 0.78f, 0.16f },
          .shape_params = { 175.0f, 0.14f, 0.010f, 0.94f },
          .color_a      = { 0.680f, 0.600f, 0.450f, 0.38f },
          .color_b      = { 0.780f, 0.720f, 0.580f, 0.35f },
          .extra        = { 0.000f, 0.000f, 0.10f, 0.90f } },
        // #11 Crushed Limestone M-Sand (Rhombohedral)
        { .seed = 0x225588BBu, .arch_id = 11u, .is_sand = 1u, .plane_count = 10u, .scoop_count = 1u,
          .vert_count = GRAN_SAND_VERTS, .density = 2680.0f, .friction_mu = 0.60f,
          .zingg_scale  = { 1.00f, 0.76f, 0.84f, 0.15f },
          .shape_params = { 90.0f, 0.10f, 0.014f, 0.90f },
          .color_a      = { 0.620f, 0.590f, 0.510f, 0.68f },
          .color_b      = { 0.720f, 0.690f, 0.610f, 0.55f },
          .extra        = { 0.000f, 0.000f, 0.06f, 0.72f } },
        // #12 Sharp Pit / Glacial Concrete Sand (Sub-Angular)
        { .seed = 0x336699CCu, .arch_id = 12u, .is_sand = 1u, .plane_count = 14u, .scoop_count = 2u,
          .vert_count = GRAN_SAND_VERTS, .density = 2640.0f, .friction_mu = 0.56f,
          .zingg_scale  = { 1.04f, 0.76f, 0.82f, 0.16f },
          .shape_params = { 42.0f, 0.12f, 0.018f, 0.84f },
          .color_a      = { 0.660f, 0.510f, 0.330f, 0.56f },
          .color_b      = { 0.760f, 0.610f, 0.420f, 0.48f },
          .extra        = { 0.000f, 0.000f, 0.12f, 0.55f } },
        // #13 Alluvial River Silica Sand (Sub-Rounded)
        { .seed = 0x4477AADDu, .arch_id = 13u, .is_sand = 1u, .plane_count = 14u, .scoop_count = 1u,
          .vert_count = GRAN_SAND_VERTS, .density = 2650.0f, .friction_mu = 0.45f,
          .zingg_scale  = { 1.08f, 0.72f, 0.86f, 0.18f },
          .shape_params = { 16.0f, 0.07f, 0.015f, 0.66f },
          .color_a      = { 0.600f, 0.500f, 0.380f, 0.46f },
          .color_b      = { 0.690f, 0.590f, 0.460f, 0.42f },
          .extra        = { 0.000f, 0.000f, 0.08f, 0.25f } },
        // #14 Aeolian Desert Dune Sand (Well-Rounded Ovoid)
        { .seed = 0x5588BBEEu, .arch_id = 14u, .is_sand = 1u, .plane_count = 12u, .scoop_count = 0u,
          .vert_count = GRAN_SAND_VERTS, .density = 2650.0f, .friction_mu = 0.35f,
          .zingg_scale  = { 1.16f, 0.64f, 0.80f, 0.20f },
          .shape_params = { 6.5f, 0.00f, 0.012f, 0.40f },
          .color_a      = { 0.740f, 0.510f, 0.260f, 0.64f },
          .color_b      = { 0.820f, 0.600f, 0.340f, 0.58f },
          .extra        = { 0.000f, 0.000f, 0.10f, 0.05f } },
        // #15 Platy Mica Flake (Ultra-Thin Sheet)
        { .seed = 0x6699CCFFu, .arch_id = 15u, .is_sand = 1u, .plane_count = 9u, .scoop_count = 0u,
          .vert_count = GRAN_SAND_VERTS, .density = 2820.0f, .friction_mu = 0.50f,
          .zingg_scale  = { 1.06f, 0.18f, 0.92f, 0.12f },
          .shape_params = { 165.0f, 0.00f, 0.006f, 0.94f },
          .color_a      = { 0.660f, 0.630f, 0.540f, 0.22f },
          .color_b      = { 0.800f, 0.770f, 0.680f, 0.20f },
          .extra        = { 0.000f, 0.000f, 0.06f, 0.85f } },
        // #16 Elongated Feldspar Lath (Monoclinic Bar)
        { .seed = 0x77AADD11u, .arch_id = 16u, .is_sand = 1u, .plane_count = 10u, .scoop_count = 1u,
          .vert_count = GRAN_SAND_VERTS, .density = 2560.0f, .friction_mu = 0.60f,
          .zingg_scale  = { 1.56f, 0.44f, 0.40f, 0.15f },
          .shape_params = { 155.0f, 0.09f, 0.010f, 0.93f },
          .color_a      = { 0.700f, 0.490f, 0.400f, 0.44f },
          .color_b      = { 0.800f, 0.600f, 0.510f, 0.40f },
          .extra        = { 0.000f, 0.000f, 0.14f, 0.88f } },
        // #17 Biogenic Carbonate Shell Fragment (Curved Concave!)
        { .seed = 0x88BBEE22u, .arch_id = 17u, .is_sand = 1u, .plane_count = 10u, .scoop_count = 0u,
          .vert_count = GRAN_SAND_VERTS, .density = 2710.0f, .friction_mu = 0.56f,
          .zingg_scale  = { 1.12f, 0.20f, 0.86f, 0.14f },
          .shape_params = { 110.0f, 0.00f, 0.008f, 0.86f },
          .color_a      = { 0.760f, 0.710f, 0.620f, 0.48f },
          .color_b      = { 0.860f, 0.820f, 0.740f, 0.42f },
          .extra        = { 0.440f, 0.000f, 0.08f, 0.50f } },
        // #18 Volcanic Black Sand (Pitted Irregular)
        { .seed = 0x99CCFF33u, .arch_id = 18u, .is_sand = 1u, .plane_count = 14u, .scoop_count = 3u,
          .vert_count = GRAN_SAND_VERTS, .density = 2880.0f, .friction_mu = 0.65f,
          .zingg_scale  = { 1.04f, 0.78f, 0.82f, 0.14f },
          .shape_params = { 75.0f, 0.16f, 0.026f, 0.88f },
          .color_a      = { 0.150f, 0.158f, 0.168f, 0.78f },
          .color_b      = { 0.240f, 0.248f, 0.258f, 0.70f },
          .extra        = { 0.000f, 0.125f, 0.12f, 0.55f } },
        // #19 Crushed Silica Splinter (Acicular Shard)
        { .seed = 0xAADD1144u, .arch_id = 19u, .is_sand = 1u, .plane_count = 10u, .scoop_count = 1u,
          .vert_count = GRAN_SAND_VERTS, .density = 2650.0f, .friction_mu = 0.66f,
          .zingg_scale  = { 1.48f, 0.30f, 0.58f, 0.15f },
          .shape_params = { 180.0f, 0.10f, 0.008f, 0.95f },
          .color_a      = { 0.720f, 0.700f, 0.660f, 0.34f },
          .color_b      = { 0.840f, 0.820f, 0.780f, 0.30f },
          .extra        = { 0.000f, 0.000f, 0.72f, 0.95f } },
    };

    // Build all 40 unique GPU shape recipes: 0..19 = 10 Coarse x 2 variants, 20..39 = 10 Sand x 2 variants
    for (uint32_t a = 0u; a < GRAN_ARCH_COARSE_COUNT; ++a) {
        for (uint32_t v = 0u; v < GRAN_VARIANTS_PER_ARCH; ++v) {
            uint32_t idx = a * GRAN_VARIANTS_PER_ARCH + v;
            GranShapeSpecGpu s = k_coarse[a];
            s.seed = (s.seed ^ base_s) + v * 0x9E3779B9u;
            out_shapes[idx] = s;
        }
    }
    for (uint32_t a = 0u; a < GRAN_ARCH_SAND_COUNT; ++a) {
        for (uint32_t v = 0u; v < GRAN_VARIANTS_PER_ARCH; ++v) {
            uint32_t idx = (GRAN_ARCH_COARSE_COUNT + a) * GRAN_VARIANTS_PER_ARCH + v;
            GranShapeSpecGpu s = k_sand[a];
            s.seed = (s.seed ^ base_s) + v * 0x85EBCA6Bu;
            out_shapes[idx] = s;
        }
    }
}

void gran_split_body_counts(uint32_t total_bodies, uint32_t *out_coarse, uint32_t *out_sand) {
    uint32_t c = 0u;
    uint32_t s = 0u;
    if (total_bodies == 1u) {
        c = 1u;
        s = 0u;
    } else if (total_bodies == 2u) {
        c = 1u;
        s = 1u;
    } else if (total_bodies >= 3u) {
        c = (total_bodies * GRAN_COARSE_BODIES + (GRAN_BODY_COUNT / 2u)) / GRAN_BODY_COUNT;
        if (c < 1u) c = 1u;
        if (c >= total_bodies) c = total_bodies - 1u;
        s = total_bodies - c;
    }
    if (out_coarse != nullptr) *out_coarse = c;
    if (out_sand != nullptr)   *out_sand   = s;
}

static bool overlaps_existing(const GranBodyGpu *bodies, uint32_t count,
                              float x, float y, float z, float r) {
    for (uint32_t k = 0u; k < count; ++k) {
        float dx = bodies[k].pos[0] - x;
        float dy = bodies[k].pos[1] - y;
        float dz = bodies[k].pos[2] - z;
        float min_d = (bodies[k].radius + r) * 1.015f;
        if (dx*dx + dy*dy + dz*dz < min_d * min_d) {
            return true;
        }
    }
    return false;
}

typedef struct CpuHashGrid {
    int32_t *head;
    int32_t *next;
    uint32_t gx, gy, gz;
    float    cell_m;
    float    ox, oy, oz;
} CpuHashGrid;

static uint32_t cpu_hash_cell(const CpuHashGrid *g, float x, float y, float z,
                              int32_t *ocx, int32_t *ocy, int32_t *ocz) {
    int32_t cx = (int32_t)floorf((x - g->ox) / g->cell_m);
    int32_t cy = (int32_t)floorf((y - g->oy) / g->cell_m);
    int32_t cz = (int32_t)floorf((z - g->oz) / g->cell_m);
    if (cx < 0) cx = 0; else if ((uint32_t)cx >= g->gx) cx = (int32_t)g->gx - 1;
    if (cy < 0) cy = 0; else if ((uint32_t)cy >= g->gy) cy = (int32_t)g->gy - 1;
    if (cz < 0) cz = 0; else if ((uint32_t)cz >= g->gz) cz = (int32_t)g->gz - 1;
    *ocx = cx; *ocy = cy; *ocz = cz;
    return ((uint32_t)cy * g->gz + (uint32_t)cz) * g->gx + (uint32_t)cx;
}

static bool overlaps_hash(const CpuHashGrid *g, const GranBodyGpu *bodies,
                          float x, float y, float z, float r) {
    int32_t cx, cy, cz;
    (void)cpu_hash_cell(g, x, y, z, &cx, &cy, &cz);
    int32_t x0 = (cx > 0) ? (cx - 1) : 0;
    int32_t y0 = (cy > 0) ? (cy - 1) : 0;
    int32_t z0 = (cz > 0) ? (cz - 1) : 0;
    int32_t x1 = ((uint32_t)(cx + 1) < g->gx) ? (cx + 1) : ((int32_t)g->gx - 1);
    int32_t y1 = ((uint32_t)(cy + 1) < g->gy) ? (cy + 1) : ((int32_t)g->gy - 1);
    int32_t z1 = ((uint32_t)(cz + 1) < g->gz) ? (cz + 1) : ((int32_t)g->gz - 1);

    for (int32_t yy = y0; yy <= y1; ++yy) {
        for (int32_t zz = z0; zz <= z1; ++zz) {
            for (int32_t xx = x0; xx <= x1; ++xx) {
                uint32_t cidx = ((uint32_t)yy * g->gz + (uint32_t)zz) * g->gx + (uint32_t)xx;
                for (int32_t k = g->head[cidx]; k >= 0; k = g->next[k]) {
                    float dx = bodies[k].pos[0] - x;
                    float dy = bodies[k].pos[1] - y;
                    float dz = bodies[k].pos[2] - z;
                    float min_d = (bodies[k].radius + r) * 1.015f;
                    if (dx*dx + dy*dy + dz*dz < min_d * min_d) {
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

static void insert_hash(CpuHashGrid *g, uint32_t idx, float x, float y, float z) {
    int32_t cx, cy, cz;
    uint32_t cidx = cpu_hash_cell(g, x, y, z, &cx, &cy, &cz);
    g->next[idx] = g->head[cidx];
    g->head[cidx] = (int32_t)idx;
}

static float approx_inv_mass(const GranShapeSpecGpu *sp, float radius) {
    float lx = sp->zingg_scale[0];
    float ly = sp->zingg_scale[1];
    float lz = sp->zingg_scale[2];
    float m  = fmaxf(lx, fmaxf(ly, lz));
    if (m < 0.1f) m = 1.0f;
    float unit_vol = 2.6f * (lx / m) * (ly / m) * (lz / m);
    if (unit_vol < 0.20f) unit_vol = 0.20f;
    float mass = sp->density * unit_vol * radius * radius * radius;
    return 1.0f / fmaxf(mass, 1.0e-8f);
}

static void fill_baseline_500(uint32_t master_seed, GranDropMode mode,
                              const GranShapeSpecGpu shapes[GRAN_SHAPE_COUNT],
                              GranBodyGpu *out_bodies) {
    memset(out_bodies, 0, GRAN_BODY_COUNT * sizeof(GranBodyGpu));
    uint32_t rng = (master_seed != 0u ? master_seed : 0x6B042026u) ^ 0xA5A55A5Au;

    uint32_t placed = 0u;
    for (uint32_t i = 0u; i < GRAN_COARSE_BODIES; ++i) {
        uint32_t shape_id = i % (GRAN_ARCH_COARSE_COUNT * GRAN_VARIANTS_PER_ARCH);
        const GranShapeSpecGpu *sp = &shapes[shape_id];

        float u = rand01(&rng);
        float r = 0.0175f + 0.0085f * sqrtf(u);
        if (sp->arch_id == 3u || sp->arch_id == 4u || sp->arch_id == 5u) {
            r *= 1.12f;
        }

        float lim = k_gran_box_half_m - r * 0.96f - 0.002f;
        if (lim < 0.015f) lim = 0.015f;

        float y_lo = (mode == GRAN_DROP_STAGED) ? 0.030f : 0.035f;
        float y_hi = (mode == GRAN_DROP_STAGED) ? 0.270f : 0.340f;

        float px = 0.0f, py = y_lo, pz = 0.0f;
        bool ok = false;
        for (uint32_t attempt = 0u; attempt < 2400u; ++attempt) {
            float y_band;
            if (attempt < 600u) {
                y_band = y_lo + (y_hi - y_lo) * ((float)i / (float)GRAN_COARSE_BODIES) * 0.78f
                       + rand_range(&rng, 0.0f, 0.085f);
            } else {
                float grow = (float)(attempt - 600u) * 0.00012f;
                y_band = rand_range(&rng, y_lo, fminf(y_hi + grow, 0.48f));
            }
            float cx = rand_range(&rng, -lim, lim);
            float cz = rand_range(&rng, -lim, lim);
            if (!overlaps_existing(out_bodies, placed, cx, y_band, cz, r)) {
                px = cx; py = y_band; pz = cz;
                ok = true;
                break;
            }
        }
        if (!ok) {
            float y_top = y_hi;
            for (uint32_t k = 0u; k < placed; ++k) {
                if (out_bodies[k].pos[1] + out_bodies[k].radius > y_top) {
                    y_top = out_bodies[k].pos[1] + out_bodies[k].radius;
                }
            }
            px = 0.0f; pz = 0.0f; py = fminf(y_top + r * 1.05f, 0.52f);
        }

        GranBodyGpu b = {
            .pos          = { px, py, pz },
            .radius       = r,
            .vel          = { rand_range(&rng, -0.08f, 0.08f), rand_range(&rng, -0.25f, -0.05f), rand_range(&rng, -0.08f, 0.08f) },
            .inv_mass     = approx_inv_mass(sp, r),
            .omega        = { rand_range(&rng, -2.5f, 2.5f), rand_range(&rng, -2.5f, 2.5f), rand_range(&rng, -2.5f, 2.5f) },
            .shape_id     = shape_id,
            .arch_id      = sp->arch_id,
            .is_sand      = 0u,
            .contact_load = 0.0f,
            .contact_cnt  = 0u,
        };
        rand_unit_quat(&rng, b.quat);
        out_bodies[placed++] = b;
    }

    for (uint32_t i = 0u; i < GRAN_SAND_BODIES; ++i) {
        uint32_t shape_id = (GRAN_ARCH_COARSE_COUNT * GRAN_VARIANTS_PER_ARCH) +
                            (i % (GRAN_ARCH_SAND_COUNT * GRAN_VARIANTS_PER_ARCH));
        const GranShapeSpecGpu *sp = &shapes[shape_id];

        float u = rand01(&rng);
        float r = 0.0052f + 0.0030f * u;
        if (sp->arch_id == 15u || sp->arch_id == 16u || sp->arch_id == 17u || sp->arch_id == 19u) {
            r *= 1.14f;
        }

        float lim = k_gran_box_half_m - r * 0.96f - 0.002f;
        float y_lo = (mode == GRAN_DROP_STAGED) ? 0.315f : 0.025f;
        float y_hi = (mode == GRAN_DROP_STAGED) ? 0.515f : 0.445f;

        float px = 0.0f, py = y_lo, pz = 0.0f;
        bool ok = false;
        for (uint32_t attempt = 0u; attempt < 1600u; ++attempt) {
            float y_max = (attempt > 400u) ? fminf(y_hi + (float)(attempt - 400u) * 0.00008f, 0.530f) : y_hi;
            float cy = rand_range(&rng, y_lo, y_max);
            float cx = rand_range(&rng, -lim, lim);
            float cz = rand_range(&rng, -lim, lim);
            if (!overlaps_existing(out_bodies, placed, cx, cy, cz, r)) {
                px = cx; py = cy; pz = cz;
                ok = true;
                break;
            }
        }
        if (!ok) {
            float y_top = y_hi;
            for (uint32_t k = 0u; k < placed; ++k) {
                if (out_bodies[k].pos[1] + out_bodies[k].radius > y_top) {
                    y_top = out_bodies[k].pos[1] + out_bodies[k].radius;
                }
            }
            px = 0.0f; pz = 0.0f; py = fminf(y_top + r * 1.05f, 0.535f);
        }

        GranBodyGpu b = {
            .pos          = { px, py, pz },
            .radius       = r,
            .vel          = { rand_range(&rng, -0.10f, 0.10f), rand_range(&rng, -0.35f, -0.05f), rand_range(&rng, -0.10f, 0.10f) },
            .inv_mass     = approx_inv_mass(sp, r),
            .omega        = { rand_range(&rng, -4.0f, 4.0f), rand_range(&rng, -4.0f, 4.0f), rand_range(&rng, -4.0f, 4.0f) },
            .shape_id     = shape_id,
            .arch_id      = sp->arch_id,
            .is_sand      = 1u,
            .contact_load = 0.0f,
            .contact_cnt  = 0u,
        };
        rand_unit_quat(&rng, b.quat);
        out_bodies[placed++] = b;
    }
}

void gran_fill_initial_bodies_n(uint32_t master_seed, GranDropMode mode,
                                const GranShapeSpecGpu shapes[GRAN_SHAPE_COUNT],
                                uint32_t body_count, GranBodyGpu *out_bodies) {
    if (shapes == nullptr || out_bodies == nullptr || body_count == 0u) {
        return;
    }
    if (body_count == GRAN_BODY_COUNT) {
        fill_baseline_500(master_seed, mode, shapes, out_bodies);
        return;
    }

    memset(out_bodies, 0, (size_t)body_count * sizeof(GranBodyGpu));
    uint32_t coarse_n = 0u, sand_n = 0u;
    gran_split_body_counts(body_count, &coarse_n, &sand_n);

    uint32_t rng = (master_seed != 0u ? master_seed : 0x6B042026u) ^ 0xA5A55A5Au;
    const float r_scale = (body_count > GRAN_BODY_COUNT)
        ? fmaxf(cbrtf((float)GRAN_BODY_COUNT / (float)body_count), 0.12f)
        : 1.0f;

    // O(N) CPU spatial hash sized >= 2 * r_max_coarse
    const float cell_m = fmaxf(0.060f * r_scale, 0.008f);
    CpuHashGrid grid = {
        .gx     = (uint32_t)ceilf(0.24f / cell_m),
        .gy     = (uint32_t)ceilf(0.58f / cell_m),
        .gz     = (uint32_t)ceilf(0.24f / cell_m),
        .cell_m = cell_m,
        .ox     = -0.12f,
        .oy     = -0.01f,
        .oz     = -0.12f,
    };
    if (grid.gx < 4u) grid.gx = 4u;
    if (grid.gy < 8u) grid.gy = 8u;
    if (grid.gz < 4u) grid.gz = 4u;
    const uint32_t total_cells = grid.gx * grid.gy * grid.gz;
    grid.head = malloc((size_t)total_cells * sizeof(int32_t));
    grid.next = malloc((size_t)body_count * sizeof(int32_t));
    if (grid.head == nullptr || grid.next == nullptr) {
        free(grid.head);
        free(grid.next);
        return;
    }
    for (uint32_t c = 0u; c < total_cells; ++c) grid.head[c] = -1;
    for (uint32_t i = 0u; i < body_count; ++i)  grid.next[i] = -1;

    uint32_t placed = 0u;

    // 1. Place coarse_n stones in stratified lower/mid bands using O(1) spatial hash
    for (uint32_t i = 0u; i < coarse_n; ++i) {
        uint32_t shape_id = i % (GRAN_ARCH_COARSE_COUNT * GRAN_VARIANTS_PER_ARCH);
        const GranShapeSpecGpu *sp = &shapes[shape_id];

        float u = rand01(&rng);
        float r = (0.0175f + 0.0085f * sqrtf(u)) * r_scale;
        if (sp->arch_id == 3u || sp->arch_id == 4u || sp->arch_id == 5u) {
            r *= 1.12f;
        }
        float lim = k_gran_box_half_m - r * 0.96f - 0.002f;
        if (lim < 0.015f) lim = 0.015f;

        float y_lo = fmaxf(0.018f, 0.032f * r_scale);
        float y_hi = (mode == GRAN_DROP_STAGED) ? 0.265f : 0.340f;
        if (y_hi < y_lo + 0.04f) y_hi = y_lo + 0.04f;

        float px = 0.0f, py = y_lo, pz = 0.0f;
        bool ok = false;
        const float frac = (coarse_n > 1u) ? ((float)i / (float)coarse_n) : 0.0f;
        for (uint32_t attempt = 0u; attempt < 900u; ++attempt) {
            float y_band;
            if (attempt < 240u) {
                y_band = y_lo + (y_hi - y_lo) * frac * 0.85f + rand_range(&rng, 0.0f, 0.060f);
            } else {
                float grow = (float)(attempt - 240u) * 0.00025f;
                y_band = rand_range(&rng, y_lo, fminf(y_hi + grow, 0.50f));
            }
            float cx = rand_range(&rng, -lim, lim);
            float cz = rand_range(&rng, -lim, lim);
            if (!overlaps_hash(&grid, out_bodies, cx, y_band, cz, r)) {
                px = cx; py = y_band; pz = cz;
                ok = true;
                break;
            }
        }
        if (!ok) {
            // Deterministic jittered fallback scan upward
            for (uint32_t g = 0u; g < 1000u && !ok; ++g) {
                float cx = rand_range(&rng, -lim, lim);
                float cz = rand_range(&rng, -lim, lim);
                float cy = 0.025f + (float)g * 0.0005f;
                if (cy > 0.53f) cy = 0.53f;
                if (!overlaps_hash(&grid, out_bodies, cx, cy, cz, r)) {
                    px = cx; py = cy; pz = cz;
                    ok = true;
                }
            }
            if (!ok) {
                px = rand_range(&rng, -lim, lim);
                pz = rand_range(&rng, -lim, lim);
                py = 0.52f;
            }
        }

        GranBodyGpu b = {
            .pos          = { px, py, pz },
            .radius       = r,
            .vel          = { rand_range(&rng, -0.08f, 0.08f), rand_range(&rng, -0.25f, -0.05f), rand_range(&rng, -0.08f, 0.08f) },
            .inv_mass     = approx_inv_mass(sp, r),
            .omega        = { rand_range(&rng, -2.5f, 2.5f), rand_range(&rng, -2.5f, 2.5f), rand_range(&rng, -2.5f, 2.5f) },
            .shape_id     = shape_id,
            .arch_id      = sp->arch_id,
            .is_sand      = 0u,
            .contact_load = 0.0f,
            .contact_cnt  = 0u,
        };
        rand_unit_quat(&rng, b.quat);
        uint32_t idx = placed++;
        out_bodies[idx] = b;
        insert_hash(&grid, idx, px, py, pz);
    }

    // 2. Place sand_n grains using O(1) spatial hash
    for (uint32_t i = 0u; i < sand_n; ++i) {
        uint32_t shape_id = (GRAN_ARCH_COARSE_COUNT * GRAN_VARIANTS_PER_ARCH) +
                            (i % (GRAN_ARCH_SAND_COUNT * GRAN_VARIANTS_PER_ARCH));
        const GranShapeSpecGpu *sp = &shapes[shape_id];

        float u = rand01(&rng);
        float r = (0.0052f + 0.0030f * u) * r_scale;
        if (sp->arch_id == 15u || sp->arch_id == 16u || sp->arch_id == 17u || sp->arch_id == 19u) {
            r *= 1.14f;
        }
        float lim = k_gran_box_half_m - r * 0.96f - 0.002f;
        if (lim < 0.015f) lim = 0.015f;

        float y_lo = (mode == GRAN_DROP_STAGED) ? 0.295f : fmaxf(0.016f, 0.025f * r_scale);
        float y_hi = (mode == GRAN_DROP_STAGED) ? 0.515f : 0.445f;

        float px = 0.0f, py = y_lo, pz = 0.0f;
        bool ok = false;
        const float frac = (sand_n > 1u) ? ((float)i / (float)sand_n) : 0.0f;
        for (uint32_t attempt = 0u; attempt < 900u; ++attempt) {
            float y_max = (attempt > 200u)
                ? fminf(y_hi + (float)(attempt - 200u) * 0.00018f, 0.535f)
                : y_hi;
            float cy = (attempt < 150u)
                ? (y_lo + (y_max - y_lo) * frac * 0.88f + rand_range(&rng, 0.0f, 0.055f))
                : rand_range(&rng, y_lo, y_max);
            if (cy > y_max) cy = rand_range(&rng, y_lo, y_max);
            float cx = rand_range(&rng, -lim, lim);
            float cz = rand_range(&rng, -lim, lim);
            if (!overlaps_hash(&grid, out_bodies, cx, cy, cz, r)) {
                px = cx; py = cy; pz = cz;
                ok = true;
                break;
            }
        }
        if (!ok) {
            px = rand_range(&rng, -lim, lim);
            pz = rand_range(&rng, -lim, lim);
            py = rand_range(&rng, 0.48f, 0.535f);
        }

        GranBodyGpu b = {
            .pos          = { px, py, pz },
            .radius       = r,
            .vel          = { rand_range(&rng, -0.10f, 0.10f), rand_range(&rng, -0.35f, -0.05f), rand_range(&rng, -0.10f, 0.10f) },
            .inv_mass     = approx_inv_mass(sp, r),
            .omega        = { rand_range(&rng, -4.0f, 4.0f), rand_range(&rng, -4.0f, 4.0f), rand_range(&rng, -4.0f, 4.0f) },
            .shape_id     = shape_id,
            .arch_id      = sp->arch_id,
            .is_sand      = 1u,
            .contact_load = 0.0f,
            .contact_cnt  = 0u,
        };
        rand_unit_quat(&rng, b.quat);
        uint32_t idx = placed++;
        out_bodies[idx] = b;
        insert_hash(&grid, idx, px, py, pz);
    }

    free(grid.head);
    free(grid.next);
}

void gran_fill_initial_bodies(uint32_t master_seed, GranDropMode mode,
                              const GranShapeSpecGpu shapes[GRAN_SHAPE_COUNT],
                              GranBodyGpu out_bodies[GRAN_BODY_COUNT]) {
    gran_fill_initial_bodies_n(master_seed, mode, shapes, GRAN_BODY_COUNT, out_bodies);
}

const char *gran_vis_mode_name(GranVisMode mode) {
    switch (mode) {
        case GRAN_VIS_CLAY_PURE:    return "2: Pure Clay (3D Shape Inspection)";
        case GRAN_VIS_CONTACT_LOAD: return "3: Force-Chain / Contact Load";
        default:                    return "1: Realistic Coarse + Sand Mix";
    }
}

const char *gran_drop_mode_name(GranDropMode mode) {
    switch (mode) {
        case GRAN_DROP_STAGED: return "Staged (Gravel -> Sand Percolation)";
        default:               return "Mixed Pour (10 Coarse + 10 Sand)";
    }
}

const char *gran_solver_mode_name(GranSolverMode mode) {
    switch (mode) {
        case GRAN_SOLVER_DSA: return "DSA-DEM (Brick-Z + DP4a Indexer)";
        case GRAN_SOLVER_MLA: return "MLA-Shape (L4 SH + Decoupled SE3)";
        case GRAN_SOLVER_NSA: return "NSA-DEM (3-Branch cmp/slc/win)";
        default:              return "EXACT (Tiled 26-pt Polyhedral)";
    }
}
