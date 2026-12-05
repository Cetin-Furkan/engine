#ifndef AGGREGATES_H
#define AGGREGATES_H

#include <stddef.h>
#include <stdint.h>

// ============================================================================
// GPU Coarse Aggregate Shape Generator (10 Distinct Real 3D Rock Archetypes)
//   - 100% GPU Compute Mesh Generation (Zero CPU vertices/triangles/planes!)
//   - Dual Reciprocal Polyhedral Cleavage + Concave Quarry Spalls + Zingg Tensor
//   - GPU Exact Signed Volume, Surface Area, Wadell Sphericity & DrawIndirect
// ============================================================================

enum : uint32_t {
    AGG_STONE_COUNT       = 10u,
    AGG_ICO_SUBDIV        = 24u,                                         // 24x24 sub-tris per icosahedron face
    AGG_TRIS_PER_STONE    = 20u * AGG_ICO_SUBDIV * AGG_ICO_SUBDIV,       // 11,520 triangles per stone!
    AGG_VERTS_PER_STONE   = AGG_TRIS_PER_STONE * 3u,                     // 34,560 crease-preserving vertices/stone
    AGG_TOTAL_TRIS        = AGG_STONE_COUNT * AGG_TRIS_PER_STONE,        // 115,200 triangles total
    AGG_TOTAL_VERTS       = AGG_STONE_COUNT * AGG_VERTS_PER_STONE,       // 345,600 vertices total
    AGG_MAX_PLANES        = 32u,
    AGG_MAX_SCOOPS        = 8u,
    AGG_STATS_RING_SLOTS  = 4u,
};

typedef enum AggGeologyKind : uint32_t {
    AGG_GEO_BASALT_CUBICAL    = 0u, // 1: Angular cubical crushed basalt
    AGG_GEO_GRANITE_ANGULAR   = 1u, // 2: Coarse crystalline angular granite
    AGG_GEO_LIMESTONE_BLOCKY  = 2u, // 3: Sub-angular sedimentary blocky limestone
    AGG_GEO_SLATE_FLAKY       = 3u, // 4: Flat flaky laminated slate/gneiss chip
    AGG_GEO_TRAPROCK_ROD      = 4u, // 5: Prolate elongated traprock rod
    AGG_GEO_QUARTZITE_BLADE   = 5u, // 6: Sharp bladed wedge quartzite shard
    AGG_GEO_FLINT_CONCHOIDAL  = 6u, // 7: Deep concave conchoidal flint/chert
    AGG_GEO_RIVER_COBBLE      = 7u, // 8: Water-worn smooth rounded river cobble
    AGG_GEO_GLACIAL_SUBROUND  = 8u, // 9: Abraded sub-rounded glacial gravel
    AGG_GEO_SCORIA_VESICULAR  = 9u, // 10: Deeply porous vesicular volcanic scoria
} AggGeologyKind;

typedef enum AggVisMode : uint32_t {
    AGG_VIS_PBR_STUDIO = 0u, // 1: Physically-based 3D mineral petrology + studio lighting
    AGG_VIS_CLAY_PURE  = 1u, // 2: Neutral matte grey clay (pure 3D shape inspection!)
    AGG_VIS_NORM_WIRE  = 2u, // 3: World normals + GPU triangle mesh wireframe overlay
    AGG_VIS_COUNT      = 3u,
} AggVisMode;

// 128-byte per-stone GPU generator specification (ONLY lightweight seed + rock recipe from CPU!)
typedef struct AggregateSpecGpu {
    uint32_t seed;
    uint32_t geology_kind;     // AggGeologyKind (0..9)
    uint32_t plane_count;      // 10..28 cleavage/crusher half-spaces
    uint32_t scoop_count;      // 0..8 concave quarry spalls / conchoidal chips

    float    zingg_scale[4];   // xyz = target (L, I, S) axis ratios, w = target display radius [m]
    float    shape_params[4];  // x = poly_sharpness (beta), y = scoop_depth, z = micro_relief, w = crease_cos
    float    stage_pos[4];     // xyz = gallery floor slot (x, 0, z), w = nominal real diameter [mm]
    float    color_a[4];       // Primary rock RGB + base roughness
    float    color_b[4];       // Secondary mineral/vein/cortex RGB + spec/metallic hint
    float    extra[4];         // x = bedding_step, y = vesicle_amp, z = wedge_taper, w = edge_wear
    float    pad0[4];          // Clean 128-byte stride
} AggregateSpecGpu;

// 640-byte GPU-generated fracture cleavage & spall geometry state (written ONLY by agg_seed.comp.slang!)
typedef struct AggregateRecipeGpu {
    float    rot_col0[4];                 // Random 3D quarry orientation basis X
    float    rot_col1[4];                 // Random 3D quarry orientation basis Y
    float    rot_col2[4];                 // Random 3D quarry orientation basis Z
    float    taper_axis[4];               // xyz = wedge taper dir, w = wedge amount
    float    planes[AGG_MAX_PLANES][4];   // xyz = cleavage unit normal, w = support distance d_k
    float    scoops[AGG_MAX_SCOOPS][4];   // xyz = concave spall center, w = spall radius
} AggregateRecipeGpu;

// 48-byte GPU-generated vertex (written ONLY by agg_mesh.comp + agg_finalize.comp!)
typedef struct AggregateVertGpu {
    float    pos_edge[4];      // xyz = world position [m], w = fracture ridge edge-wear [0..1]
    float    nrm_ao[4];        // xyz = crease-preserving normal, w = cavity/vesicle AO [0..1]
    float    local_stone[4];   // xyz = normalized local rock coords (for 3D mineralogy), w = stone_idx
} AggregateVertGpu;

// 128-byte GPU-computed exact rock morphometry & bounding stats (written ONLY by GPU!)
typedef struct AggregateStatsGpu {
    // Fixed-point atomic accumulators (scaled integers for exact race-free WG reduction)
    int32_t  min_x_i;
    int32_t  max_x_i;
    int32_t  min_y_i;
    int32_t  max_y_i;
    int32_t  min_z_i;
    int32_t  max_z_i;
    int32_t  vol_acc_i;        // Signed volume * 1e7
    uint32_t area_acc_u;       // Surface area  * 1e6

    int32_t  cx_acc_i;         // Volume-weighted centroid X * 1e7
    int32_t  cy_acc_i;         // Volume-weighted centroid Y * 1e7
    int32_t  cz_acc_i;         // Volume-weighted centroid Z * 1e7
    uint32_t ready_flag;

    // Finalized SI morphometry (computed by agg_finalize.comp.slang!)
    float    volume_cm3;       // Real coarse aggregate volume [cm^3]
    float    area_cm2;         // Real surface area [cm^2]
    float    sphericity;       // Exact Wadell True Sphericity Psi in (0..1]
    float    equiv_diam_mm;    // Equivalent spherical diameter d_eq [mm]

    float    dim_L_mm;         // Longest AABB/principal axis L [mm]
    float    dim_I_mm;         // Intermediate axis I [mm]
    float    dim_S_mm;         // Shortest axis S [mm]
    float    zingg_IL;         // Elongation ratio I/L

    float    zingg_SI;         // Flatness ratio S/I
    float    scale_to_stage;   // Display normalization scale applied on GPU
    float    centroid_raw[2];  // Stored raw centroid XZ for debug

    float    center_stage[4];  // xyz = finalized world center on studio floor, w = bounding radius [m]
    int32_t  min_ly_i;         // Local-space principal Y min * 1e6 (for exact rotation-invariant Zingg L:I:S!)
    int32_t  max_ly_i;         // Local-space principal Y max * 1e6
    int32_t  pad1_2;
    int32_t  pad1_3;
} AggregateStatsGpu;

// 16-byte standard Vulkan VkDrawIndirectCommand written directly by GPU!
typedef struct AggDrawIndirectGpu {
    uint32_t vertex_count;
    uint32_t instance_count;
    uint32_t first_vertex;
    uint32_t first_instance;
} AggDrawIndirectGpu;

static_assert(sizeof(AggregateSpecGpu)   == 128u, "AggregateSpecGpu must be 128 bytes");
static_assert(sizeof(AggregateRecipeGpu) == 704u, "AggregateRecipeGpu must be 704 bytes");
static_assert(sizeof(AggregateVertGpu)   == 48u,  "AggregateVertGpu must be 48 bytes");
static_assert(sizeof(AggregateStatsGpu)  == 128u, "AggregateStatsGpu must be 128 bytes");
static_assert(sizeof(AggDrawIndirectGpu) == 16u,  "AggDrawIndirectGpu must be 16 bytes");

typedef struct AggCamera {
    float yaw;
    float pitch;
    float dist;
    float target[3];
    float goal_yaw;
    float goal_pitch;
    float goal_dist;
    float goal_target[3];
} AggCamera;

typedef struct AggAppConfig {
    uint32_t   master_seed;
    int32_t    focused_stone;  // -1 = Full 10-stone gallery, 0..9 = close-up inspection of stone #k
    AggVisMode vis_mode;
    bool       turntable;
    float      turntable_angle;
    bool       regen_requested;
} AggAppConfig;

void        agg_fill_ten_archetypes(uint32_t master_seed, AggregateSpecGpu out_specs[AGG_STONE_COUNT]);
const char *agg_geology_name(uint32_t idx);
const char *agg_geology_short(uint32_t idx);
const char *agg_zingg_class_name(float il, float si);
const char *agg_vis_mode_name(AggVisMode mode);

#endif /* AGGREGATES_H */
