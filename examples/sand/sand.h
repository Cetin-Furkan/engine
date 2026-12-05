#ifndef SAND_H
#define SAND_H

#include <stddef.h>
#include <stdint.h>

// ============================================================================
// 100% GPU 3D Sand Grain Shape Generator (10 Distinct Real Sand Morphologies)
//   - Zero CPU vertices, triangles, cleavage planes, or normals!
//   - Covers full ASTM C33 / Powers (1953) Roundness & Zingg Shape spectrum
//   - Computes exact GPU Volume [mm^3], Surface Area [mm^2], Specific Surface
//     Area S_s = A/V [mm^-1], Wadell Sphericity Psi, and Zingg L:I:S!
// ============================================================================

enum : uint32_t {
    SAND_GRAIN_COUNT      = 10u,
    SAND_ICO_SUBDIV       = 16u,                                         // 16x16 sub-tris per icosahedron face
    SAND_TRIS_PER_GRAIN   = 20u * SAND_ICO_SUBDIV * SAND_ICO_SUBDIV,     // 5,120 triangles per grain (80 * 64!)
    SAND_VERTS_PER_GRAIN  = SAND_TRIS_PER_GRAIN * 3u,                    // 15,360 crease-preserving vertices/grain
    SAND_TOTAL_TRIS       = SAND_GRAIN_COUNT * SAND_TRIS_PER_GRAIN,      // 51,200 triangles total
    SAND_TOTAL_VERTS      = SAND_GRAIN_COUNT * SAND_VERTS_PER_GRAIN,     // 153,600 vertices total
    SAND_MAX_PLANES       = 24u,
    SAND_MAX_SCOOPS       = 6u,
    SAND_STATS_RING_SLOTS = 4u,
};

typedef enum SandArchetype : uint32_t {
    SAND_CRUSHED_QUARTZ   = 0u, // 1: Very Angular manufactured crushed quartz M-sand
    SAND_LIMESTONE_MSAND  = 1u, // 2: Angular rhombohedral crushed limestone sand
    SAND_SHARP_PIT        = 2u, // 3: Sub-Angular sharp pit / glacial concrete sand
    SAND_RIVER_SILICA     = 3u, // 4: Sub-Rounded alluvial river silica sand
    SAND_DESERT_DUNE      = 4u, // 5: Well-Rounded aeolian wind-frosted ovoid dune sand
    SAND_MICA_FLAKE       = 5u, // 6: Ultra-thin hexagonal/platy muscovite mica flake
    SAND_FELDSPAR_LATH    = 6u, // 7: Elongated monoclinic feldspar cleavage lath
    SAND_SHELL_SHARD      = 7u, // 8: Curved concave/convex biogenic carbonate shell shard
    SAND_VOLCANIC_BLACK   = 8u, // 9: Jagged micro-pitted basaltic volcanic sand
    SAND_SILICA_SPLINTER  = 9u, // 10: Sharp bladed/acicular crushed quartz micro-splinter
} SandArchetype;

typedef enum SandVisMode : uint32_t {
    SAND_VIS_SIMPLE    = 0u, // 1: Clean matte/satin studio sand tint (lightweight, shape-first!)
    SAND_VIS_CLAY      = 1u, // 2: Neutral matte grey clay (pure 3D geometry inspection)
    SAND_VIS_NORM_WIRE = 2u, // 3: World normals + GPU triangle mesh wireframe
    SAND_VIS_COUNT     = 3u,
} SandVisMode;

// 128-byte lightweight per-grain GPU generator recipe (CPU supplies ONLY params & seeds!)
typedef struct SandSpecGpu {
    uint32_t seed;
    uint32_t archetype;        // SandArchetype (0..9)
    uint32_t plane_count;      // 8..20 cleavage/abrasion half-spaces
    uint32_t scoop_count;      // 0..4 micro-chip / conchoidal dimples

    float    zingg_scale[4];   // xyz = target (L, I, S) ratios, w = display radius on stage [m]
    float    shape_params[4];  // x = poly_sharpness (beta), y = scoop_depth, z = micro_rough, w = crease_cos
    float    stage_pos[4];     // xyz = floor slot (x, 0, z), w = nominal real grain length L [mm] (0.45..2.4 mm)
    float    base_tint[4];     // Simple clean studio sand RGB (linear) + roughness
    float    extra[4];         // x = shell_bend, y = pit_amp, z = wedge_taper, w = edge_highlight
    float    pad0[4];
    float    pad1[4];
} SandSpecGpu;

// 544-byte GPU-generated cleavage planes, scoops & orientation (written ONLY by sand_seed.comp!)
typedef struct SandRecipeGpu {
    float    rot_col0[4];
    float    rot_col1[4];
    float    rot_col2[4];
    float    taper_axis[4];
    float    planes[SAND_MAX_PLANES][4];
    float    scoops[SAND_MAX_SCOOPS][4];
} SandRecipeGpu;

// 32-byte compact GPU-generated vertex (153,600 * 32B = 4.69 MiB total!)
typedef struct SandVertGpu {
    float    pos_edge[4];      // xyz = world position [m], w = ridge/edge factor [0..1]
    float    nrm_stone[4];     // xyz = crease-preserving normal, w = packed (stone_idx + ao*0.5)
} SandVertGpu;

// 128-byte GPU-computed exact sand grain morphometry
typedef struct SandStatsGpu {
    int32_t  min_x_i;
    int32_t  max_x_i;
    int32_t  min_y_i;
    int32_t  max_y_i;
    int32_t  min_z_i;
    int32_t  max_z_i;
    int32_t  vol_acc_i;        // Signed volume * 1e7
    uint32_t area_acc_u;       // Surface area  * 1e6

    int32_t  cx_acc_i;
    int32_t  cy_acc_i;
    int32_t  cz_acc_i;
    uint32_t ready_flag;

    // Finalized micro-scale SI morphometry [mm, mm^2, mm^3, mm^-1]!
    float    volume_mm3;       // Exact grain volume [mm^3]
    float    area_mm2;         // Exact grain surface area [mm^2]
    float    specific_surf;    // Exact Specific Surface Area S_s = A / V [mm^-1]!
    float    sphericity;       // Exact Wadell True Sphericity Psi in (0..1]

    float    dim_L_mm;         // Longest axis L [mm]
    float    dim_I_mm;         // Intermediate axis I [mm]
    float    dim_S_mm;         // Shortest axis S [mm]
    float    zingg_IL;         // I / L

    float    zingg_SI;         // S / I
    float    equiv_diam_mm;    // Equivalent sphere diameter d_eq [mm]
    float    scale_to_stage;
    float    pad_s0;

    float    center_stage[4];  // xyz = stage center, w = display bounding radius [m]
    int32_t  min_ly_i;         // Local-space principal Y min * 1e6 (exact rotation-invariant Zingg L:I:S)
    int32_t  max_ly_i;         // Local-space principal Y max * 1e6
    int32_t  pad_s1_2;
    int32_t  pad_s1_3;
} SandStatsGpu;

typedef struct SandDrawIndirectGpu {
    uint32_t vertex_count;
    uint32_t instance_count;
    uint32_t first_vertex;
    uint32_t first_instance;
} SandDrawIndirectGpu;

static_assert(sizeof(SandSpecGpu)         == 128u, "SandSpecGpu must be 128 bytes");
static_assert(sizeof(SandRecipeGpu)       == 544u, "SandRecipeGpu must be 544 bytes");
static_assert(sizeof(SandVertGpu)         == 32u,  "SandVertGpu must be 32 bytes");
static_assert(sizeof(SandStatsGpu)        == 128u, "SandStatsGpu must be 128 bytes");
static_assert(sizeof(SandDrawIndirectGpu) == 16u,  "SandDrawIndirectGpu must be 16 bytes");

typedef struct SandCamera {
    float yaw;
    float pitch;
    float dist;
    float target[3];
    float goal_yaw;
    float goal_pitch;
    float goal_dist;
    float goal_target[3];
} SandCamera;

typedef struct SandAppConfig {
    uint32_t    master_seed;
    int32_t     focused_grain; // -1 = all 10 grains, 0..9 = close-up inspection
    SandVisMode vis_mode;
    bool        turntable;
    float       turntable_angle;
} SandAppConfig;

void        sand_fill_ten_archetypes(uint32_t master_seed, SandSpecGpu out_specs[SAND_GRAIN_COUNT]);
const char *sand_archetype_name(uint32_t idx);
const char *sand_archetype_short(uint32_t idx);
const char *sand_powers_roundness(uint32_t idx);
const char *sand_zingg_class_name(float il, float si);
const char *sand_vis_mode_name(SandVisMode mode);

#endif /* SAND_H */
