#include "aggregates.h"

// ============================================================================
// 10 Distinct Real-World Coarse Aggregate Parameter Recipes (CPU = Specs ONLY!)
//   The CPU NEVER creates a vertex, plane, normal, or triangle.
//   It only supplies geological seed/proportion parameters for the GPU shaders!
// ============================================================================

void agg_fill_ten_archetypes(uint32_t master_seed, AggregateSpecGpu out_specs[AGG_STONE_COUNT]) {
    if (out_specs == nullptr) {
        return;
    }
    const uint32_t base_s = (master_seed != 0u) ? master_seed : 0xA662026u;

    // 2 rows x 5 columns clean museum-grade specimen layout on y = 0 studio tabletop
    // Front row (z = +0.20 m): #1..#5 | Back row (z = -0.20 m): #6..#10
    static const float k_stage_xz[AGG_STONE_COUNT][2] = {
        { -0.56f,  0.19f }, // #1 Crushed Basalt (Cubical)
        { -0.28f,  0.19f }, // #2 Crushed Granite (Coarse Angular)
        {  0.00f,  0.19f }, // #3 Blocky Limestone (Sedimentary)
        {  0.28f,  0.19f }, // #4 Flaky Slate / Gneiss Chip
        {  0.56f,  0.19f }, // #5 Elongated Traprock Rod
        { -0.56f, -0.19f }, // #6 Bladed Quartzite Shard
        { -0.28f, -0.19f }, // #7 Conchoidal Flint / Chert
        {  0.00f, -0.19f }, // #8 River-Tumbled Cobble
        {  0.28f, -0.19f }, // #9 Sub-Rounded Glacial Gravel
        {  0.56f, -0.19f }, // #10 Vesicular Volcanic Scoria
    };

    // Note: color_a/color_b are Linear-space PBR albedos!
    // shape_params = { poly_sharpness(beta), scoop_depth, micro_relief, crease_cos }
    // extra        = { bedding_step, vesicle_amp, wedge_taper, edge_wear }

    // #1: Crushed Basalt — Razor-sharp cubical quarry aggregate (Zingg: Equant)
    out_specs[0] = (AggregateSpecGpu){
        .seed         = base_s ^ 0x13579BDFu,
        .geology_kind = AGG_GEO_BASALT_CUBICAL,
        .plane_count  = 16u,
        .scoop_count  = 2u,
        .zingg_scale  = { 1.00f, 0.88f, 0.82f, 0.082f },
        .shape_params = { 165.0f, 0.14f, 0.018f, 0.94f },
        .stage_pos    = { k_stage_xz[0][0], 0.0f, k_stage_xz[0][1], 36.0f },
        .color_a      = { 0.055f, 0.062f, 0.075f, 0.70f }, // Dense blue-charcoal basalt
        .color_b      = { 0.115f, 0.125f, 0.145f, 0.75f },
        .extra        = { 0.000f, 0.000f, 0.06f, 0.95f },
    };

    // #2: Crushed Granite — Bold angular crystalline rock with interlocking facets
    out_specs[1] = (AggregateSpecGpu){
        .seed         = base_s ^ 0x2468ACE1u,
        .geology_kind = AGG_GEO_GRANITE_ANGULAR,
        .plane_count  = 14u,
        .scoop_count  = 3u,
        .zingg_scale  = { 1.00f, 0.80f, 0.72f, 0.084f },
        .shape_params = { 115.0f, 0.18f, 0.032f, 0.90f },
        .stage_pos    = { k_stage_xz[1][0], 0.0f, k_stage_xz[1][1], 38.0f },
        .color_a      = { 0.360f, 0.300f, 0.270f, 0.62f }, // Warm feldspar
        .color_b      = { 0.560f, 0.550f, 0.530f, 0.50f }, // Pale quartz
        .extra        = { 0.000f, 0.000f, 0.10f, 0.80f },
    };

    // #3: Jaw-Crushed Limestone — Orthogonal sedimentary blocky prism
    out_specs[2] = (AggregateSpecGpu){
        .seed         = base_s ^ 0x369CF258u,
        .geology_kind = AGG_GEO_LIMESTONE_BLOCKY,
        .plane_count  = 12u,
        .scoop_count  = 2u,
        .zingg_scale  = { 1.00f, 0.66f, 0.82f, 0.084f },
        .shape_params = { 72.0f, 0.13f, 0.022f, 0.88f },
        .stage_pos    = { k_stage_xz[2][0], 0.0f, k_stage_xz[2][1], 40.0f },
        .color_a      = { 0.420f, 0.395f, 0.345f, 0.78f }, // Warm pale limestone buff
        .color_b      = { 0.300f, 0.285f, 0.250f, 0.15f },
        .extra        = { 0.016f, 0.000f, 0.05f, 0.75f },
    };

    // #4: Flaky Slate / Gneiss Chip — Classic ASTM Oblate / Flaky flat aggregate!
    out_specs[3] = (AggregateSpecGpu){
        .seed         = base_s ^ 0x48C1059Au,
        .geology_kind = AGG_GEO_SLATE_FLAKY,
        .plane_count  = 15u,
        .scoop_count  = 2u,
        .zingg_scale  = { 1.00f, 0.31f, 0.84f, 0.092f },
        .shape_params = { 130.0f, 0.12f, 0.024f, 0.92f },
        .stage_pos    = { k_stage_xz[3][0], 0.0f, k_stage_xz[3][1], 44.0f },
        .color_a      = { 0.095f, 0.112f, 0.138f, 0.52f }, // Deep slate blue-grey
        .color_b      = { 0.210f, 0.235f, 0.268f, 0.40f },
        .extra        = { 0.042f, 0.000f, 0.14f, 0.88f },
    };

    // #5: Elongated Traprock Rod — Classic ASTM Prolate / Elongated crushed rod!
    out_specs[4] = (AggregateSpecGpu){
        .seed         = base_s ^ 0x5AE217BCu,
        .geology_kind = AGG_GEO_TRAPROCK_ROD,
        .plane_count  = 13u,
        .scoop_count  = 2u,
        .zingg_scale  = { 1.38f, 0.48f, 0.44f, 0.098f },
        .shape_params = { 150.0f, 0.14f, 0.020f, 0.93f },
        .stage_pos    = { k_stage_xz[4][0], 0.0f, k_stage_xz[4][1], 48.0f },
        .color_a      = { 0.088f, 0.096f, 0.086f, 0.66f }, // Dark olive-charcoal diabase
        .color_b      = { 0.175f, 0.185f, 0.170f, 0.65f },
        .extra        = { 0.000f, 0.000f, 0.22f, 0.95f },
    };

    // #6: Bladed Quartzite Shard — Sharp Zingg Bladed wedge with acute cutting bevel!
    out_specs[5] = (AggregateSpecGpu){
        .seed         = base_s ^ 0x6C0329DEu,
        .geology_kind = AGG_GEO_QUARTZITE_BLADE,
        .plane_count  = 14u,
        .scoop_count  = 2u,
        .zingg_scale  = { 1.24f, 0.29f, 0.62f, 0.094f },
        .shape_params = { 185.0f, 0.14f, 0.014f, 0.95f },
        .stage_pos    = { k_stage_xz[5][0], 0.0f, k_stage_xz[5][1], 42.0f },
        .color_a      = { 0.450f, 0.465f, 0.485f, 0.42f }, // Frosted pale crystalline quartzite
        .color_b      = { 0.640f, 0.635f, 0.620f, 0.35f },
        .extra        = { 0.000f, 0.000f, 0.56f, 0.96f },
    };

    // #7: Conchoidal Flint / Chert — Deep concave shell-like fracture scoops + chalky cortex!
    out_specs[6] = (AggregateSpecGpu){
        .seed         = base_s ^ 0x7E243BF0u,
        .geology_kind = AGG_GEO_FLINT_CONCHOIDAL,
        .plane_count  = 12u,
        .scoop_count  = 6u,
        .zingg_scale  = { 1.04f, 0.72f, 0.76f, 0.086f },
        .shape_params = { 140.0f, 0.30f, 0.010f, 0.92f },
        .stage_pos    = { k_stage_xz[6][0], 0.0f, k_stage_xz[6][1], 36.0f },
        .color_a      = { 0.042f, 0.046f, 0.052f, 0.24f }, // Glossy dark flint core
        .color_b      = { 0.580f, 0.540f, 0.465f, 0.08f }, // Matte chalky outer cortex
        .extra        = { 0.000f, 0.000f, 0.12f, 0.70f },
    };

    // #8: River-Tumbled Gravel Cobble — Smooth water-worn asymmetric stream stone!
    out_specs[7] = (AggregateSpecGpu){
        .seed         = base_s ^ 0x8F454E12u,
        .geology_kind = AGG_GEO_RIVER_COBBLE,
        .plane_count  = 16u,
        .scoop_count  = 0u,
        .zingg_scale  = { 1.12f, 0.52f, 0.78f, 0.088f },
        .shape_params = { 7.5f, 0.00f, 0.022f, 0.45f },
        .stage_pos    = { k_stage_xz[7][0], 0.0f, k_stage_xz[7][1], 38.0f },
        .color_a      = { 0.340f, 0.275f, 0.205f, 0.44f }, // Warm ochre-brown river stone
        .color_b      = { 0.165f, 0.160f, 0.155f, 0.20f }, // Slate mineral bands
        .extra        = { 0.000f, 0.000f, 0.08f, 0.00f },
    };

    // #9: Sub-Rounded Glacial Gravel — Partially abraded residual facets & softened ridges!
    out_specs[8] = (AggregateSpecGpu){
        .seed         = base_s ^ 0x91665F34u,
        .geology_kind = AGG_GEO_GLACIAL_SUBROUND,
        .plane_count  = 15u,
        .scoop_count  = 2u,
        .zingg_scale  = { 1.06f, 0.68f, 0.84f, 0.086f },
        .shape_params = { 18.0f, 0.10f, 0.024f, 0.68f },
        .stage_pos    = { k_stage_xz[8][0], 0.0f, k_stage_xz[8][1], 37.0f },
        .color_a      = { 0.235f, 0.230f, 0.220f, 0.64f }, // Abraded greywacke/granite
        .color_b      = { 0.375f, 0.340f, 0.295f, 0.25f },
        .extra        = { 0.000f, 0.000f, 0.10f, 0.28f },
    };

    // #10: Vesicular Volcanic Scoria — Jagged porous pyroclastic rock with real 3D gas cavities!
    out_specs[9] = (AggregateSpecGpu){
        .seed         = base_s ^ 0xA3876156u,
        .geology_kind = AGG_GEO_SCORIA_VESICULAR,
        .plane_count  = 18u,
        .scoop_count  = 4u,
        .zingg_scale  = { 1.04f, 0.78f, 0.82f, 0.086f },
        .shape_params = { 62.0f, 0.22f, 0.048f, 0.86f },
        .stage_pos    = { k_stage_xz[9][0], 0.0f, k_stage_xz[9][1], 39.0f },
        .color_a      = { 0.135f, 0.068f, 0.052f, 0.88f }, // Iron-rich dark reddish lava
        .color_b      = { 0.055f, 0.045f, 0.048f, 0.05f }, // Charcoal volcanic crust
        .extra        = { 0.000f, 0.165f, 0.12f, 0.35f },
    };
}

const char *agg_geology_name(uint32_t idx) {
    static const char *k_names[AGG_STONE_COUNT] = {
        "#1 Crushed Basalt (Angular Cubical)",
        "#2 Crushed Granite (Coarse Polyhedral)",
        "#3 Jaw-Crushed Limestone (Blocky Prism)",
        "#4 Flaky Slate / Gneiss (Laminar Plate)",
        "#5 Elongated Traprock (Prismatic Rod)",
        "#6 Bladed Quartzite (Sharp Wedge Shard)",
        "#7 Conchoidal Flint / Chert (Concave)",
        "#8 River-Tumbled Gravel (Rounded Cobble)",
        "#9 Glacial Gravel (Sub-Rounded Faceted)",
        "#10 Volcanic Scoria (Vesicular Porous)",
    };
    return (idx < AGG_STONE_COUNT) ? k_names[idx] : "Unknown Aggregate";
}

const char *agg_geology_short(uint32_t idx) {
    static const char *k_short[AGG_STONE_COUNT] = {
        "1: Basalt",
        "2: Granite",
        "3: Limestone",
        "4: Slate",
        "5: Traprock",
        "6: Quartzite",
        "7: Flint",
        "8: River",
        "9: Glacial",
        "10: Scoria",
    };
    return (idx < AGG_STONE_COUNT) ? k_short[idx] : "?";
}

const char *agg_zingg_class_name(float il, float si) {
    const bool high_il = (il >= 0.67f);
    const bool high_si = (si >= 0.67f);
    if (high_il && high_si) return "Equant / Cubical";
    if (!high_il && high_si) return "Prolate / Elongated";
    if (high_il && !high_si) return "Oblate / Flaky";
    return "Bladed / Flat-Elongated";
}

const char *agg_vis_mode_name(AggVisMode mode) {
    switch (mode) {
        case AGG_VIS_CLAY_PURE: return "2: Matte Clay (Pure 3D Geometry)";
        case AGG_VIS_NORM_WIRE: return "3: Normals + GPU Mesh Wireframe";
        default:                return "1: Studio Rock PBR";
    }
}
