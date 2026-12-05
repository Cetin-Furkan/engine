#ifndef GRANBOX_H
#define GRANBOX_H

#include <stddef.h>
#include <stdint.h>

// ============================================================================
// 100% GPU Real-Shape Granular Packing & Polyhedral DEM Box Simulator
//   - Drops ALL 10 Real Coarse Aggregate Shapes + ALL 10 Real Sand Morphologies
//     into a 20 x 20 x 20 cm glass-walled steel test box!
//   - Baseline Exact + DeepSeek-Inspired Solvers:
//       * EXACT: O(N^2) tiled 26-pt Zingg hull vs covariant polyhedral SDF
//       * DSA:   Two-tier Brick-Z CSR + SIMD16 DP4a/FP16 Lightning Indexer +
//                symmetric-union canonical pair narrowphase
//       * MLA:   Degree-4 Spherical Harmonics radial latent + Decoupled SE(3) +
//                FP16-packed state + tile-scaled neighbor cache + FP32 accum
//       * NSA:   3-branch hierarchical (cmp 2nd-ring + slc force-chain 26-pt +
//                win local 14-pt) fused with physical stress/velocity gates
// ============================================================================

enum : uint32_t {
    GRAN_ARCH_COARSE_COUNT   = 10u,
    GRAN_ARCH_SAND_COUNT     = 10u,
    GRAN_ARCH_TOTAL          = 20u,  // 0..9 = 10 Coarse Aggregates, 10..19 = 10 Sand Grains
    GRAN_VARIANTS_PER_ARCH   = 2u,   // 2 unique GPU-synthesized rock/grain shapes per archetype
    GRAN_SHAPE_COUNT         = GRAN_ARCH_TOTAL * GRAN_VARIANTS_PER_ARCH, // 40 unique 3D GPU shapes!

    // Mesh resolutions (watertight subdivided icosahedra; exact multiples for clean dispatch!)
    GRAN_COARSE_SUBDIV       = 8u,   // 20 * 8 * 8  = 1,280 tris/coarse stone (3,840 verts)
    GRAN_SAND_SUBDIV         = 4u,   // 20 * 4 * 4  =   320 tris/sand grain   (  960 verts)
    GRAN_COARSE_TRIS         = 20u * GRAN_COARSE_SUBDIV * GRAN_COARSE_SUBDIV, // 1,280
    GRAN_SAND_TRIS           = 20u * GRAN_SAND_SUBDIV   * GRAN_SAND_SUBDIV,   //   320
    GRAN_COARSE_VERTS        = GRAN_COARSE_TRIS * 3u,                         // 3,840
    GRAN_SAND_VERTS          = GRAN_SAND_TRIS   * 3u,                         //   960
    GRAN_MAX_VERTS_PER_SHAPE = GRAN_COARSE_VERTS,                            // Uniform stride = 3,840 verts/shape

    GRAN_HULL_PTS            = 26u,  // 6 principal Zingg faces + 12 edge bevels + 8 octant corners!
    GRAN_MAX_PLANES          = 24u,
    GRAN_MAX_SCOOPS          = 6u,

    // Baseline 20 x 20 x 20 cm box contents: 80 real coarse aggregates + 420 real sand grains = 500 rigid bodies!
    GRAN_COARSE_BODIES       = 80u,
    GRAN_SAND_BODIES         = 420u,
    GRAN_BODY_COUNT          = GRAN_COARSE_BODIES + GRAN_SAND_BODIES, // 500 baseline bodies
    GRAN_MAX_BODIES          = 65536u,

    // 3D Spatial Hash Grid covering [-0.12..+0.12] x [0.0..0.56] x [-0.12..+0.12] (cell = 2.0 cm)
    GRAN_GRID_X              = 12u,
    GRAN_GRID_Y              = 28u,
    GRAN_GRID_Z              = 12u,
    GRAN_GRID_CELLS          = GRAN_GRID_X * GRAN_GRID_Y * GRAN_GRID_Z, // 4,032 cells
    GRAN_CELL_CAP            = 36u,
    GRAN_TELEM_RING_SLOTS    = 4u,

    GRAN_DSA_TOPK            = 32u,
    GRAN_MLA_SH_COEFFS       = 25u, // Degree L <= 4 real spherical harmonics
};

static constexpr float k_gran_box_size_m  = 0.20f; // Exact 20 cm x 20 cm x 20 cm interior test box!
static constexpr float k_gran_box_half_m  = 0.10f; // x, z in [-0.10, +0.10] m; y >= 0.0 m
static constexpr float k_gran_cell_size_m = 0.02f; // 2.0 cm spatial hash cells

typedef enum GranVisMode : uint32_t {
    GRAN_VIS_REAL_MIX     = 0u, // 1: Realistic rock + sand colors
    GRAN_VIS_CLAY_PURE    = 1u, // 2: Matte clay (pure 3D polyhedral shape inspection!)
    GRAN_VIS_CONTACT_LOAD = 2u, // 3: Live Force-Chain / Contact Coordination Heatmap
    GRAN_VIS_COUNT        = 3u,
} GranVisMode;

typedef enum GranDropMode : uint32_t {
    GRAN_DROP_MIXED  = 0u, // Coarse aggregates + sand pour & mix together
    GRAN_DROP_STAGED = 1u, // Coarse aggregates settle first, then sand cascades into the voids!
    GRAN_DROP_COUNT  = 2u,
} GranDropMode;

typedef enum GranSolverMode : uint32_t {
    GRAN_SOLVER_EXACT = 0u,
    GRAN_SOLVER_DSA   = 1u,
    GRAN_SOLVER_MLA   = 2u,
    GRAN_SOLVER_NSA   = 3u,
    GRAN_SOLVER_COUNT = 4u,
} GranSolverMode;

typedef enum GranAblationFlags : uint32_t {
    GRAN_ABLATION_NONE          = 0u,
    GRAN_ABLATION_ONESIDED_TOPK = 1u << 0,
    GRAN_ABLATION_COUPLED_POSE  = 1u << 1,
    GRAN_ABLATION_FP16_ACCUM    = 1u << 2,
    GRAN_ABLATION_ZERO_G        = 1u << 3,
} GranAblationFlags;

// 112-byte per-shape GPU generator recipe (40 unique shapes = 20 coarse + 20 sand!)
typedef struct GranShapeSpecGpu {
    uint32_t seed;
    uint32_t arch_id;         // 0..9 = Coarse Aggregate, 10..19 = Sand Grain
    uint32_t is_sand;         // 0 = coarse (1280 tris), 1 = sand (320 tris)
    uint32_t plane_count;

    uint32_t scoop_count;
    uint32_t vert_count;      // 3840 (coarse) or 960 (sand)
    float    density;         // Real mineral density [kg/m^3]
    float    friction_mu;     // Real Coulomb sliding friction

    float    zingg_scale[4];  // xyz = (L, I, S), w = restitution e
    float    shape_params[4]; // x = beta, y = scoop_depth, z = micro_rough, w = crease_cos
    float    color_a[4];      // Primary linear RGB + roughness
    float    color_b[4];      // Secondary linear RGB + spec hint
    float    extra[4];        // x = bedding_or_bend, y = vesicle_or_pit, z = wedge_taper, w = edge_wear
} GranShapeSpecGpu;

// 544-byte GPU-generated cleavage planes, scoops & normalization
typedef struct GranRecipeGpu {
    float    norm_info[4];               // x = norm_scale (makes max_r == 1.0), y = unit_volume, z = unit_area, w = sphericity
    float    inv_inertia_unit[4];        // xyz = principal 1/I for unit mass & unit radius, w = max_r_raw
    float    taper_axis[4];              // xyz = wedge taper axis, w = wedge amount
    float    pad_r0[4];
    float    planes[GRAN_MAX_PLANES][4]; // xyz = unit cleavage normal, w = d_k
    float    scoops[GRAN_MAX_SCOOPS][4]; // xyz = unit scoop dir, w = chord half-width
} GranRecipeGpu;

// 416-byte GPU-generated 26-point Zingg-aligned extreme surface feature hull
typedef struct GranHullGpu {
    float    pts[GRAN_HULL_PTS][4];      // xyz = unit-normalized surface vertex, w = local curvature weight
} GranHullGpu;

// 32-byte compact GPU-generated canonical shape mesh vertex
typedef struct GranMeshVertGpu {
    float    pos_edge[4];                // xyz = unit local position (max_r == 1.0), w = edge_wear
    float    nrm_ao[4];                  // xyz = crease-preserving local normal, w = cavity_ao
} GranMeshVertGpu;

// 80-byte live 6-DOF rigid body particle state
typedef struct GranBodyGpu {
    float    pos[3];          // World center of mass [m]
    float    radius;          // Physical bounding radius R [m]

    float    quat[4];         // Unit orientation quaternion (x, y, z, w)

    float    vel[3];          // Linear velocity [m/s]
    float    inv_mass;        // 1 / mass [1/kg]

    float    omega[3];        // Angular velocity [rad/s]
    uint32_t shape_id;        // Index into 40 GPU-generated shapes [0..39]

    uint32_t arch_id;         // Archetype [0..19]
    uint32_t is_sand;         // 0 = coarse aggregate, 1 = sand grain
    float    contact_load;    // Smoothed contact force intensity [N]
    uint32_t contact_cnt;     // Live active contact count
} GranBodyGpu;

// 128-byte live autonomous GPU granular packing telemetry
typedef struct GranTelemGpu {
    uint32_t total_contacts;
    uint32_t gg_contacts;
    uint32_t gs_contacts;
    uint32_t ss_contacts;

    uint32_t wall_contacts;
    uint32_t bodies_in_box;
    uint32_t solid_vol_mm3_u;
    uint32_t ke_uj_u;

    uint32_t max_h_mm_u;
    uint32_t active_bodies;
    uint32_t step_counter;
    float    sim_time_s;

    float    vibe_phase;
    uint32_t vol_y_moment_u;
    uint32_t pad1;            // cumulative overflow_pairs (MLA spillover)
    uint32_t pad2;            // cumulative dropped_pairs (DSA/NSA cap overflow)

    uint32_t col_h_mm[16];
} GranTelemGpu;

static_assert(sizeof(GranShapeSpecGpu) == 112u, "GranShapeSpecGpu must be 112B");
static_assert(sizeof(GranRecipeGpu)    == 544u, "GranRecipeGpu must be 544B");
static_assert(sizeof(GranHullGpu)      == 416u, "GranHullGpu must be 416B");
static_assert(sizeof(GranMeshVertGpu)  == 32u,  "GranMeshVertGpu must be 32B");
static_assert(sizeof(GranBodyGpu)      == 80u,  "GranBodyGpu must be 80B");
static_assert(sizeof(GranTelemGpu)     == 128u, "GranTelemGpu must be 128B");

// ============================================================================
// DeepSeek-Inspired 16-Byte-Aligned GPU BDA Structs (M2)
// ============================================================================

// 288-byte MLA-Shape degree-4 real SH radial latent + int16 SNORM 26-pt hull (3.33x smaller than 960B Recipe+Hull!)
typedef struct GranMlaShapeGpu {
    uint16_t c_sh[28];        //  56 B: [0..24] FP16 SH (L<=4), [25]=delta_34 FP16, [26]=r_max_un FP16, [27]=ell_z FP16
    uint32_t arch_flags;      //   4 B: arch_id | (is_sand << 8)
    uint32_t pad0;            //   4 B: packed FP16 (ell_x, ell_y) unit-space bounding ellipsoid
    float    zingg_norm[4];   //  16 B: FP32 (L, I, S, norm_scale)
    float    inv_I_vol[4];    //  16 B: FP32 (inv_Ix, inv_Iy, inv_Iz, unit_vol)
    float    params_q[4];     //  16 B: FP32 (density, friction_mu, shell_bend, wedge_amt)
    float    taper_q[4];      //  16 B: FP32 (taper_x, taper_y, taper_z, round_pad)
    uint32_t hull_i16_pk[40]; // 160 B: 26 int16 SNORM unit hull vertices (78 int16s packed 2/uint)
} GranMlaShapeGpu;

// 48-byte Decoupled SE(3) + 20-bit Block-Quantized Body State (40% smaller than 80B GranBodyGpu)
typedef struct GranBodyMlaGpu {
    float    pos[3];          // 12 B: UNCOMPRESSED FP32 world position
    uint32_t rad_q;           //  4 B: 0..19 r20 (4-bit exp + 16-bit mant), 20..23 exp_v, 24..27 exp_w, 28..30 cc, 31 load0
    float    quat[4];         // 16 B: UNCOMPRESSED FP32 SE(3) quaternion
    uint32_t vq0;             //  4 B: 20-bit qvx + low 12-bit qvy
    uint32_t vq1;             //  4 B: high 8-bit qvy + 20-bit qvz + low 4-bit qwx
    uint32_t wq0;             //  4 B: high 16-bit qwx + low 16-bit qwy
    uint32_t meta_q;          //  4 B: 0..3 qwy_hi, 4..23 qwz, 24..29 shape_id, 30 is_sand, 31 load1
} GranBodyMlaGpu;

// 64-byte Canonical Symmetric Pair Record for DSA-DEM
typedef struct GranPairEdgeGpu {
    uint32_t a;               //  4 B: body index a (or sorted index)
    uint32_t b;               //  4 B: body index b
    uint32_t flags;           //  4 B: bit0..1=pair_type(0=gg,1=gs,2=ss), bit2=is_slc, bit3=has_contact, bit31=onesided_only_a
    float    fn_load;         //  4 B: total normal force magnitude
    float    f_ab[3];         // 12 B: exact pair force on a (force on b = -f_ab)
    float    pad0;            //  4 B
    float    tau_a[3];        // 12 B: exact torque on a
    float    pad1;            //  4 B
    float    tau_b[3];        // 12 B: exact torque on b
    float    pad2;            //  4 B
} GranPairEdgeGpu;

// 48-byte NSA Coarse Cell Compressed Summary Token
typedef struct GranNsaCellCmpGpu {
    float    com[3];          // 12 B: mass-weighted center of mass
    float    mass_sum;        //  4 B
    float    vel_avg[3];      // 12 B: mass-weighted velocity
    float    stress_pa;       //  4 B: cell mean stress proxy
    float    r_eff;           //  4 B: effective mean radius
    float    p_cmp;           //  4 B: zero-cost NSA compression importance score
    uint32_t count;           //  4 B: bodies in coarse cell
    uint32_t coarse_cnt;      //  4 B
} GranNsaCellCmpGpu;

// 64-byte DSA Compact Brick-Z Sorted Particle Cache (DP4a-ready rotated Zingg axes)
typedef struct GranBodyPackedGpu {
    float    pos[3];          // 12 B
    float    radius;          //  4 B
    float    quat[4];         // 16 B
    uint32_t axes_i8[3];      // 12 B: 3 rotated Zingg axes packed as int8x4
    uint32_t vel_i8;          //  4 B: velocity packed as int8x4 (relative to 4.0 m/s)
    uint32_t orig_id;         //  4 B: canonical [0..N-1] index
    uint32_t shape_meta;      //  4 B: shape_id | (is_sand << 8) | (arch_id << 16)
    uint32_t zingg_f16_xy;    //  4 B: packed f16(a_x), f16(a_y)
    uint32_t zingg_f16_z_ang; //  4 B: packed f16(a_z), f16(angularity)
} GranBodyPackedGpu;

// 32-byte Workgroup Reduction Slot for FP32 Newton's 3rd Law Residual Verification
typedef struct GranWgReduceGpu {
    float    f_int[3];        // 12 B: sum of internal pair forces in WG
    float    f_abs_sum;       //  4 B: sum of |f_int_i| in WG
    float    tau_int[3];      // 12 B: sum of internal moments in WG
    uint32_t contact_pairs;   //  4 B: active pair count
} GranWgReduceGpu;

// 304-byte Compute Uniforms BDA Buffer
typedef struct GranDeepSeekUniformsGpu {
    uint64_t bodies_in_bda;
    uint64_t bodies_out_bda;
    uint64_t bodies_mla_in_bda;
    uint64_t bodies_mla_out_bda;
    uint64_t specs_bda;
    uint64_t recipes_bda;
    uint64_t hulls_bda;
    uint64_t mla_shapes_bda;
    uint64_t fine_cnt_bda;
    uint64_t fine_off_bda;
    uint64_t coarse_cnt_bda;
    uint64_t coarse_off_bda;
    uint64_t sorted_ids_bda;
    uint64_t sorted_packed_bda;
    uint64_t topk_ids_bda;
    uint64_t topk_cnt_bda;
    uint64_t pairs_bda;
    uint64_t body_edge_cnt_bda;
    uint64_t body_edge_off_bda;
    uint64_t body_edge_refs_bda;
    uint64_t nsa_cells_bda;
    uint64_t telem_bda;
    uint64_t counters_bda;    // [0]=pair_cnt, [1]=edge_ref_cnt, [2]=pruned_pairs, [3]=ovf_pairs_substep, [4..6]=indirect1, [7]=dropped_substep, [8..10]=indirect2 (mla_overflow), [11]=cum_ovf, [12]=max_pairs_seen, [13]=cum_dropped
    uint64_t wg_reduce_bda;

    uint32_t body_count;
    uint32_t coarse_count;
    uint32_t fine_gx;
    uint32_t fine_gy;

    uint32_t fine_gz;
    uint32_t fine_cells;
    uint32_t coarse_gx;
    uint32_t coarse_gy;

    uint32_t coarse_gz;
    uint32_t coarse_cells;
    float    fine_cell_m;
    float    coarse_cell_m;

    float    r_max_sand;
    float    r_max_coarse;
    float    dt_s;
    float    vibe_amp;

    float    vibe_phase;
    uint32_t solver_mode;     // 0=exact, 1=dsa, 2=mla, 3=nsa
    uint32_t ablation_flags;  // bit0=onesided_topk, bit1=coupled_pose, bit2=fp16_accum, bit3=zero_g
    uint32_t final_substep;

    uint32_t substeps_frame;
    uint32_t max_pairs;
    float    fine_origin_x;
    float    fine_origin_z;

    float    coarse_origin_x;
    float    coarse_origin_z;
    float    grid_origin_y;
    uint32_t pad_u0;
} GranDeepSeekUniformsGpu;

static_assert(sizeof(GranMlaShapeGpu)         == 288u, "GranMlaShapeGpu must be 288B");
static_assert(sizeof(GranBodyMlaGpu)          == 48u,  "GranBodyMlaGpu must be 48B");
static_assert(sizeof(GranPairEdgeGpu)         == 64u,  "GranPairEdgeGpu must be 64B");
static_assert(sizeof(GranNsaCellCmpGpu)       == 48u,  "GranNsaCellCmpGpu must be 48B");
static_assert(sizeof(GranBodyPackedGpu)       == 64u,  "GranBodyPackedGpu must be 64B");
static_assert(sizeof(GranWgReduceGpu)         == 32u,  "GranWgReduceGpu must be 32B");
static_assert(sizeof(GranDeepSeekUniformsGpu) == 304u, "GranDeepSeekUniformsGpu must be 304B");

typedef struct GranCamera {
    float yaw;
    float pitch;
    float dist;
    float target[3];
} GranCamera;

typedef struct GranConfig {
    uint32_t       seed;
    GranVisMode    vis_mode;
    GranDropMode   drop_mode;
    GranSolverMode solver;
    uint32_t       body_count;
    uint32_t       ablation_flags;
    uint32_t       substeps_per_frame;
    bool           paused;
    bool           vibrate;      // 40 Hz concrete shake-table compaction!
    uint32_t       wall_mode;    // 0 = glass + frame, 1 = wireframe only, 2 = open
    bool           slice_active; // Real-time 3D Z cutaway
    float          slice_z;
} GranConfig;

void        gran_fill_all_shapes(uint32_t master_seed, GranShapeSpecGpu out_shapes[GRAN_SHAPE_COUNT]);
void        gran_split_body_counts(uint32_t total_bodies, uint32_t *out_coarse, uint32_t *out_sand);
void        gran_fill_initial_bodies(uint32_t master_seed, GranDropMode mode,
                                     const GranShapeSpecGpu shapes[GRAN_SHAPE_COUNT],
                                     GranBodyGpu out_bodies[GRAN_BODY_COUNT]);
void        gran_fill_initial_bodies_n(uint32_t master_seed, GranDropMode mode,
                                       const GranShapeSpecGpu shapes[GRAN_SHAPE_COUNT],
                                       uint32_t body_count, GranBodyGpu *out_bodies);
const char *gran_vis_mode_name(GranVisMode mode);
const char *gran_drop_mode_name(GranDropMode mode);
const char *gran_solver_mode_name(GranSolverMode mode);

#endif /* GRANBOX_H */
