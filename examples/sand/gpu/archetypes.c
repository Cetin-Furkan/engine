#include "sand.h"

// ============================================================================
// 10 Distinct Real-World 3D Sand Grain Recipes (CPU = Parameters ONLY!)
//   Zero vertices, triangles, cleavage planes, or normals are built on CPU.
//   Covers ASTM C33 / Powers (1953) Roundness & Zingg Shape spectrum!
// ============================================================================

void sand_fill_ten_archetypes(uint32_t master_seed, SandSpecGpu out_specs[SAND_GRAIN_COUNT]) {
    if (out_specs == nullptr) {
        return;
    }
    const uint32_t base_s = (master_seed != 0u) ? master_seed : 0x5A4D2026u;

    // 2 rows x 5 columns clean specimen showcase on y = 0 tabletop
    static const float k_stage_xz[SAND_GRAIN_COUNT][2] = {
        { -0.56f,  0.19f }, // #1 Crushed Quartz M-Sand (Very Angular)
        { -0.28f,  0.19f }, // #2 Crushed Limestone M-Sand (Angular Rhomb)
        {  0.00f,  0.19f }, // #3 Sharp Pit / Glacial Sand (Sub-Angular)
        {  0.28f,  0.19f }, // #4 Alluvial River Silica (Sub-Rounded)
        {  0.56f,  0.19f }, // #5 Aeolian Desert Dune (Well-Rounded Ovoid)
        { -0.56f, -0.19f }, // #6 Platy Mica Flake (Ultra-Thin Sheet)
        { -0.28f, -0.19f }, // #7 Elongated Feldspar Lath (Monoclinic Bar)
        {  0.00f, -0.19f }, // #8 Biogenic Shell Shard (Curved Concave)
        {  0.28f, -0.19f }, // #9 Volcanic Black Sand (Pitted Irregular)
        {  0.56f, -0.19f }, // #10 Silica Splinter (Bladed / Acicular)
    };

    // shape_params = { beta, scoop_depth, micro_rough, crease_cos }
    // extra        = { shell_bend, pit_amp, wedge_taper, edge_highlight }

    // #1: Manufactured Crushed Quartz M-Sand — Very Angular sharp quartz fracture faces
    out_specs[0] = (SandSpecGpu){
        .seed         = base_s ^ 0x114477AAu,
        .archetype    = SAND_CRUSHED_QUARTZ,
        .plane_count  = 11u,
        .scoop_count  = 2u,
        .zingg_scale  = { 1.00f, 0.84f, 0.78f, 0.082f },
        .shape_params = { 175.0f, 0.14f, 0.010f, 0.94f },
        .stage_pos    = { k_stage_xz[0][0], 0.0f, k_stage_xz[0][1], 1.80f },
        .base_tint    = { 0.62f, 0.57f, 0.48f, 0.38f }, // Translucent warm quartz-cream
        .extra        = { 0.00f, 0.00f, 0.10f, 0.90f },
    };

    // #2: Crushed Limestone M-Sand — Angular skewed rhombohedral calcite cleavage prism
    out_specs[1] = (SandSpecGpu){
        .seed         = base_s ^ 0x225588BBu,
        .archetype    = SAND_LIMESTONE_MSAND,
        .plane_count  = 10u,
        .scoop_count  = 1u,
        .zingg_scale  = { 1.00f, 0.76f, 0.84f, 0.082f },
        .shape_params = { 90.0f, 0.10f, 0.014f, 0.90f },
        .stage_pos    = { k_stage_xz[1][0], 0.0f, k_stage_xz[1][1], 2.40f },
        .base_tint    = { 0.56f, 0.54f, 0.48f, 0.68f }, // Matte pale limestone dust
        .extra        = { 0.00f, 0.00f, 0.06f, 0.72f },
    };

    // #3: Sharp Pit / Glacial Concrete Sand — Sub-Angular worn facets + chipped shoulder
    out_specs[2] = (SandSpecGpu){
        .seed         = base_s ^ 0x336699CCu,
        .archetype    = SAND_SHARP_PIT,
        .plane_count  = 14u,
        .scoop_count  = 2u,
        .zingg_scale  = { 1.04f, 0.76f, 0.82f, 0.082f },
        .shape_params = { 42.0f, 0.12f, 0.018f, 0.84f },
        .stage_pos    = { k_stage_xz[2][0], 0.0f, k_stage_xz[2][1], 1.40f },
        .base_tint    = { 0.58f, 0.47f, 0.34f, 0.58f }, // Classic golden-tan pit concrete sand
        .extra        = { 0.00f, 0.00f, 0.12f, 0.55f },
    };

    // #4: Alluvial River Silica Sand — Sub-Rounded stream-abraded concrete sand
    out_specs[3] = (SandSpecGpu){
        .seed         = base_s ^ 0x4477AADDu,
        .archetype    = SAND_RIVER_SILICA,
        .plane_count  = 14u,
        .scoop_count  = 1u,
        .zingg_scale  = { 1.08f, 0.72f, 0.86f, 0.082f },
        .shape_params = { 16.0f, 0.07f, 0.015f, 0.66f },
        .stage_pos    = { k_stage_xz[3][0], 0.0f, k_stage_xz[3][1], 1.20f },
        .base_tint    = { 0.52f, 0.45f, 0.36f, 0.46f }, // Warm river-tumbled silica
        .extra        = { 0.00f, 0.00f, 0.08f, 0.25f },
    };

    // #5: Aeolian Desert Dune Sand — Well-Rounded frosted asymmetric ovoid/bean (NOT a sphere!)
    out_specs[4] = (SandSpecGpu){
        .seed         = base_s ^ 0x5588BBEEu,
        .archetype    = SAND_DESERT_DUNE,
        .plane_count  = 12u,
        .scoop_count  = 0u,
        .zingg_scale  = { 1.16f, 0.64f, 0.80f, 0.084f },
        .shape_params = { 6.5f, 0.00f, 0.012f, 0.40f },
        .stage_pos    = { k_stage_xz[4][0], 0.0f, k_stage_xz[4][1], 0.45f },
        .base_tint    = { 0.66f, 0.46f, 0.26f, 0.66f }, // Wind-frosted iron-oxide Sahara dune ochre
        .extra        = { 0.00f, 0.00f, 0.10f, 0.05f },
    };

    // #6: Platy Mica / Muscovite Flake — Ultra-thin pseudo-hexagonal sheet (extreme S_s!)
    out_specs[5] = (SandSpecGpu){
        .seed         = base_s ^ 0x6699CCFFu,
        .archetype    = SAND_MICA_FLAKE,
        .plane_count  = 9u,
        .scoop_count  = 0u,
        .zingg_scale  = { 1.06f, 0.14f, 0.92f, 0.090f },
        .shape_params = { 165.0f, 0.00f, 0.006f, 0.94f },
        .stage_pos    = { k_stage_xz[5][0], 0.0f, k_stage_xz[5][1], 1.60f },
        .base_tint    = { 0.58f, 0.56f, 0.50f, 0.22f }, // Silvery-bronze pearlescent mica sheen
        .extra        = { 0.00f, 0.00f, 0.06f, 0.85f },
    };

    // #7: Elongated Feldspar Lath — Monoclinic rectangular cleavage bar (ASTM Elongated!)
    out_specs[6] = (SandSpecGpu){
        .seed         = base_s ^ 0x77AADD11u,
        .archetype    = SAND_FELDSPAR_LATH,
        .plane_count  = 10u,
        .scoop_count  = 1u,
        .zingg_scale  = { 1.56f, 0.44f, 0.40f, 0.096f },
        .shape_params = { 155.0f, 0.09f, 0.010f, 0.93f },
        .stage_pos    = { k_stage_xz[6][0], 0.0f, k_stage_xz[6][1], 2.00f },
        .base_tint    = { 0.62f, 0.45f, 0.39f, 0.44f }, // Salmon-pink orthoclase feldspar lath
        .extra        = { 0.00f, 0.00f, 0.14f, 0.88f },
    };

    // #8: Biogenic Carbonate Shell Fragment — Curved concave/convex thin marine shell shard!
    out_specs[7] = (SandSpecGpu){
        .seed         = base_s ^ 0x88BBEE22u,
        .archetype    = SAND_SHELL_SHARD,
        .plane_count  = 10u,
        .scoop_count  = 0u,
        .zingg_scale  = { 1.12f, 0.16f, 0.86f, 0.090f },
        .shape_params = { 110.0f, 0.00f, 0.008f, 0.86f },
        .stage_pos    = { k_stage_xz[7][0], 0.0f, k_stage_xz[7][1], 2.20f },
        .base_tint    = { 0.68f, 0.64f, 0.57f, 0.48f }, // Pale ivory carbonate shell
        .extra        = { 0.46f, 0.00f, 0.08f, 0.50f }, // Strong parabolic concave shell cup!
    };

    // #9: Volcanic Basaltic Black Sand — Jagged angular grain with micro-vesicle pits
    out_specs[8] = (SandSpecGpu){
        .seed         = base_s ^ 0x99CCFF33u,
        .archetype    = SAND_VOLCANIC_BLACK,
        .plane_count  = 14u,
        .scoop_count  = 3u,
        .zingg_scale  = { 1.04f, 0.78f, 0.82f, 0.084f },
        .shape_params = { 75.0f, 0.16f, 0.028f, 0.88f },
        .stage_pos    = { k_stage_xz[8][0], 0.0f, k_stage_xz[8][1], 1.10f },
        .base_tint    = { 0.12f, 0.13f, 0.14f, 0.78f }, // Dark charcoal basaltic volcanic sand
        .extra        = { 0.00f, 0.13f, 0.12f, 0.55f },
    };

    // #10: Crushed Silica Splinter — Sharp bladed/acicular crushed quartz micro-shard!
    out_specs[9] = (SandSpecGpu){
        .seed         = base_s ^ 0xAADD1144u,
        .archetype    = SAND_SILICA_SPLINTER,
        .plane_count  = 10u,
        .scoop_count  = 1u,
        .zingg_scale  = { 1.48f, 0.30f, 0.58f, 0.094f },
        .shape_params = { 180.0f, 0.10f, 0.008f, 0.95f },
        .stage_pos    = { k_stage_xz[9][0], 0.0f, k_stage_xz[9][1], 0.85f },
        .base_tint    = { 0.64f, 0.63f, 0.60f, 0.34f }, // Crisp frosted silica shard
        .extra        = { 0.00f, 0.00f, 0.74f, 0.95f }, // Sharp asymmetric acicular taper!
    };
}

const char *sand_archetype_name(uint32_t idx) {
    static const char *k_names[SAND_GRAIN_COUNT] = {
        "#1 Crushed Quartz M-Sand (Very Angular)",
        "#2 Crushed Limestone M-Sand (Rhombohedral)",
        "#3 Sharp Pit / Glacial Sand (Sub-Angular)",
        "#4 Alluvial River Silica (Sub-Rounded)",
        "#5 Aeolian Desert Dune (Well-Rounded Ovoid)",
        "#6 Platy Mica Flake (Ultra-Thin Basal Sheet)",
        "#7 Elongated Feldspar Lath (Monoclinic Bar)",
        "#8 Biogenic Shell Fragment (Curved Concave)",
        "#9 Volcanic Black Sand (Micro-Pitted Basalt)",
        "#10 Crushed Silica Splinter (Acicular Shard)",
    };
    return (idx < SAND_GRAIN_COUNT) ? k_names[idx] : "Unknown Sand Grain";
}

const char *sand_archetype_short(uint32_t idx) {
    static const char *k_short[SAND_GRAIN_COUNT] = {
        "1: Crushed Qtz",
        "2: Limestone",
        "3: Sharp Pit",
        "4: River Sand",
        "5: Dune Ovoid",
        "6: Mica Flake",
        "7: Feldspar",
        "8: Shell Shard",
        "9: Volcanic",
        "10: Splinter",
    };
    return (idx < SAND_GRAIN_COUNT) ? k_short[idx] : "?";
}

const char *sand_powers_roundness(uint32_t idx) {
    static const char *k_pwr[SAND_GRAIN_COUNT] = {
        "Very Angular",
        "Angular",
        "Sub-Angular",
        "Sub-Rounded",
        "Well-Rounded",
        "Platy / Tabular",
        "Angular Prism",
        "Concave Biogenic",
        "Pitted Angular",
        "Very Angular Shard",
    };
    return (idx < SAND_GRAIN_COUNT) ? k_pwr[idx] : "Unknown";
}

const char *sand_zingg_class_name(float il, float si) {
    const bool high_il = (il >= 0.67f);
    const bool high_si = (si >= 0.67f);
    if (high_il && high_si) return "Equant";
    if (!high_il && high_si) return "Prolate / Elongated";
    if (high_il && !high_si) return "Oblate / Flaky";
    return "Bladed / Flat-Elongated";
}

const char *sand_vis_mode_name(SandVisMode mode) {
    switch (mode) {
        case SAND_VIS_CLAY:      return "2: Matte Clay (Pure 3D Shape)";
        case SAND_VIS_NORM_WIRE: return "3: Normals + GPU Wireframe";
        default:                 return "1: Simple Studio Sand";
    }
}
