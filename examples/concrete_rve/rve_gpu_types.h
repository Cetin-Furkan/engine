#ifndef RVE_GPU_TYPES_H
#define RVE_GPU_TYPES_H

#include "rve_spec.h"
#include <stddef.h>
#include <stdint.h>

// ============================================================================
// 16-Byte Aligned GPU BDA Structs for Vulkan 1.4 Compute & Rendering
// Layout matches examples/concrete_rve/shaders/rve_common.slang byte-for-byte.
// ============================================================================

enum : uint32_t {
    RVE_ARCH_COARSE_COUNT   = 10u,
    RVE_ARCH_SAND_COUNT     = 10u,
    RVE_ARCH_TOTAL          = 20u,
    RVE_HULL_PTS            = 26u,
    RVE_STONE_ANCHORS       = 64u,
    RVE_SAND_ANCHORS        = 26u,
    RVE_MAX_PLANES          = 24u,
    RVE_MAX_SCOOPS          = 6u,

    RVE_COARSE_SUBDIV       = 8u,
    RVE_SAND_SUBDIV         = 4u,
    RVE_COARSE_TRIS         = 20u * RVE_COARSE_SUBDIV * RVE_COARSE_SUBDIV, // 1,280
    RVE_SAND_TRIS           = 20u * RVE_SAND_SUBDIV   * RVE_SAND_SUBDIV,   //   320
    RVE_MAX_VERTS_PER_SHAPE = RVE_COARSE_TRIS * 3u,                        // 3,840

    RVE_MAX_BINDER_NBRS     = 36u,
    RVE_NODE_IN_GRAIN       = 0u,
    RVE_NODE_BINDER         = 1u,

    RVE_BMASK_X_NEG         = 1u << 0,
    RVE_BMASK_X_POS         = 1u << 1,
    RVE_BMASK_Y_NEG         = 1u << 2,
    RVE_BMASK_Y_POS         = 1u << 3,
    RVE_BMASK_Z_NEG         = 1u << 4,
    RVE_BMASK_Z_POS         = 1u << 5,

    RVE_CELL_CAP            = 64u,
    RVE_RING_SLOTS          = 4u,
};

// 112-byte per-grain shape recipe (binary-compatible with GranShapeSpecGpu)
typedef struct RveGranShapeSpecGpu {
    uint32_t seed;
    uint32_t arch_id;
    uint32_t is_sand;
    uint32_t plane_count;

    uint32_t scoop_count;
    uint32_t vert_count;
    float    density;
    float    friction_mu;

    float    zingg_scale[4];
    float    shape_params[4];
    float    color_a[4];
    float    color_b[4];
    float    extra[4];
} RveGranShapeSpecGpu;
static_assert(sizeof(RveGranShapeSpecGpu) == 112u, "RveGranShapeSpecGpu must be 112B");

// 544-byte synthesized cleavage planes, scoops & quadrature (norm_info.z = unit_area!)
typedef struct RveGranRecipeGpu {
    float norm_info[4];               // x=norm_scale, y=unit_vol, z=unit_area, w=sphericity
    float inv_inertia_unit[4];        // xyz=1/I_unit, w=max_r_raw
    float taper_axis[4];              // xyz=axis, w=wedge
    float pad_r0[4];
    float planes[RVE_MAX_PLANES][4];
    float scoops[RVE_MAX_SCOOPS][4];
} RveGranRecipeGpu;
static_assert(sizeof(RveGranRecipeGpu) == 544u, "RveGranRecipeGpu must be 544B");

// 416-byte 26-point Zingg extreme surface feature hull
typedef struct RveGranHullGpu {
    float pts[RVE_HULL_PTS][4];
} RveGranHullGpu;
static_assert(sizeof(RveGranHullGpu) == 416u, "RveGranHullGpu must be 416B");

// 32-byte canonical watertight mesh vertex for 3D rendering
typedef struct RveGranMeshVertGpu {
    float pos_edge[4];
    float nrm_ao[4];
} RveGranMeshVertGpu;
static_assert(sizeof(RveGranMeshVertGpu) == 32u, "RveGranMeshVertGpu must be 32B");

// 64-byte per-box binder & ITZ material table
typedef struct RveBoxMatGpu {
    float bulk_K;
    float shear_G;
    float density;
    float c_p;

    float c_s;
    float yield_shear;
    float dp_friction;
    float hardening;

    float fracture_Gf;
    float damping_beta;
    float adhesion_sand;
    float adhesion_stone;

    float k_scale_sand;
    float k_scale_stone;
    float friction_post_sand;
    float friction_post_stone;
} RveBoxMatGpu;
static_assert(sizeof(RveBoxMatGpu) == 64u, "RveBoxMatGpu must be 64B");

// 80-byte per-node OSB-PD state (16B aligned)
typedef struct RveNodeGpu {
    float    pos[3];
    float    radius;

    float    vel[3];
    float    inv_mass;

    float    rest_pos[3];
    float    weighted_m;

    uint32_t box_id;
    uint32_t node_type;   // 0=IN_GRAIN, 1=BINDER
    uint32_t bmask;
    uint32_t bond_count;

    uint32_t itz_off;
    uint32_t itz_cnt;
    uint32_t owner_grain; // UINT32_MAX if BINDER, else interior grain index
    float    pad0;
} RveNodeGpu;
static_assert(sizeof(RveNodeGpu) == 80u, "RveNodeGpu must be 80B");

// 96-byte per-node continuum field & Virial/Fabric accumulators (16B aligned)
typedef struct RveFieldGpu {
    float force[3];
    float dilatation;

    float pressure_pa;
    float shear_pa;
    float plastic_eq;
    float damage;

    float virial_diag[3]; // xx, yy, zz [N*m]
    float elastic_e;      // [J]

    float virial_shr[3];  // xy, yz, zx [N*m]
    float plastic_w;      // [J]

    float fabric_diag[3]; // nx^2, ny^2, nz^2 weighted
    float fracture_e;     // [J]

    float fabric_shr[3];  // nx*ny, ny*nz, nz*nx weighted
    float fabric_w_sum;   // total compressive weight
} RveFieldGpu;
static_assert(sizeof(RveFieldGpu) == 96u, "RveFieldGpu must be 96B");

// 24-byte directed binder-binder bond (6 scalar 4B fields, matches ConcreteBondGpu)
typedef struct RveBondGpu {
    uint32_t nbr_idx;
    float    rest_len;
    float    weight_vol;
    float    eff_scale;
    float    plastic_ed;
    float    damage;
} RveBondGpu;
static_assert(sizeof(RveBondGpu) == 24u, "RveBondGpu must be 24B");

// 64-byte surface anchor attached rigidly to a polyhedral grain (16B aligned)
typedef struct RveGrainAnchorGpu {
    float    local_pos[3]; // unit-frame local position (scaled by grain.radius at runtime)
    float    patch_vol;

    float    world_pos[3];
    float    dilatation;

    float    world_vel[3];
    float    pressure_pa;

    uint32_t grain_id;
    uint32_t itz_off;
    uint32_t itz_cnt;
    float    weighted_m;
} RveGrainAnchorGpu;
static_assert(sizeof(RveGrainAnchorGpu) == 64u, "RveGrainAnchorGpu must be 64B");

// 64-byte canonical shared-record ITZ bond (evaluated once, gathered +/- bit-exactly)
typedef struct RveItzBondGpu {
    uint32_t node_idx;
    uint32_t grain_id;
    uint32_t anchor_idx;
    float    rest_len;

    float    weight_vol_node;   // w * V_anchor
    float    weight_vol_anchor; // w * V_node
    float    eff_scale;         // adhesion_sand or adhesion_stone
    float    k_scale;           // 0.55 + 0.50 * eff_scale

    float    plastic_ed;
    float    damage;
    float    adhesion;
    float    mu_post;

    float    force_on_binder[3];
    float    f_normal;          // signed normal force (+ compression, - tension)
} RveItzBondGpu;
static_assert(sizeof(RveItzBondGpu) == 64u, "RveItzBondGpu must be 64B");

// 160-byte 6-DOF polyhedral grain state (16B aligned)
typedef struct RveGrainGpu {
    float    pos[3];
    float    radius;

    float    quat[4];

    float    vel[3];
    float    inv_mass;

    float    omega[3];
    float    bulk_K;

    float    shear_G;
    float    young_E;
    float    poisson_nu;
    float    friction_mu;

    uint32_t shape_id;
    uint32_t arch_id;
    uint32_t is_sand;
    uint32_t box_id;

    uint32_t anchor_off;
    uint32_t anchor_cnt;
    uint32_t itz_off;
    uint32_t itz_cnt;

    float    contact_load;
    uint32_t contact_cnt;
    float    fracture_Gf;
    float    yield_shear;

    float    virial_diag[3];
    float    itz_intact_frac;

    float    virial_shr[3];
    float    dp_friction;
} RveGrainGpu;
static_assert(sizeof(RveGrainGpu) == 160u, "RveGrainGpu must be 160B");

// 64-byte autonomous GPU simulation state & boundary sensor accumulators
typedef struct RveSimStateGpu {
    int32_t  top_force_n_i;
    int32_t  bot_force_n_i;
    uint32_t active_contacts_u;
    uint32_t step_counter;

    float    sim_time_s;
    float    platen_y;
    float    platen_x;
    float    current_axial_pa;

    float    current_confining_pa;
    float    current_strain;
    uint32_t broken_binder_u;
    uint32_t broken_itz_u;

    uint32_t active_force_chains_u;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
} RveSimStateGpu;
static_assert(sizeof(RveSimStateGpu) == 64u, "RveSimStateGpu must be 64B");

// 112-byte per-box metadata for exact least-squares strain, debond latching, & Engram reduction
typedef struct RveBoxMetaGpu {
    float    center[3];
    float    box_size_m;

    float    m_inv_diag[3]; // 1 / sum((X_i - center)^2) per axis
    float    ref_m;

    uint32_t grid_ox;
    uint32_t grid_oy;
    uint32_t grid_oz;
    uint32_t grid_n;

    uint32_t stone_arch_id;
    uint32_t dominant_sand_arch;
    uint32_t binder_class;
    uint32_t active_node_count;

    float    stone_vol_frac;
    float    sand_vol_frac;
    float    mean_sphericity;
    float    debond_onset_strain;

    float    fabric_w_sum;
    uint32_t itz_sand_dmg_fp;
    uint32_t itz_stone_dmg_fp;
    uint32_t itz_sand_cnt;

    uint32_t itz_stone_cnt;
    uint32_t binder_bond_cnt;
    uint32_t pad_m1;
    uint32_t pad_m2;
} RveBoxMetaGpu;
static_assert(sizeof(RveBoxMetaGpu) == 112u, "RveBoxMetaGpu must be 112B");

// 256-byte GPU-resident uniform & BDA pointer table (16B aligned)
typedef struct RveUniformsGpu {
    uint64_t nodes_bda;
    uint64_t fields_bda;
    uint64_t bonds_bda;
    uint64_t itz_bonds_bda;

    uint64_t node_itz_idx_bda;
    uint64_t grain_itz_idx_bda;
    uint64_t anchors_bda;
    uint64_t specs_bda;

    uint64_t recipes_bda;
    uint64_t hulls_bda;
    uint64_t anchor_itz_idx_bda;
    uint64_t box_mats_bda;

    uint64_t box_meta_bda;
    uint64_t state_bda;
    uint64_t frames_bda;      // [0] = global, [1..box_count] = per-box frames
    uint64_t engrams_bda;     // [0..box_count-1] = per-box Engram samples

    uint64_t grid_cnt_bda;
    uint64_t grid_ids_bda;

    uint32_t node_count;
    uint32_t grain_count;
    uint32_t anchor_count;
    uint32_t itz_count;

    uint32_t box_count;
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;

    uint32_t grid_n;
    uint32_t gx;
    uint32_t gy;
    uint32_t gz;

    uint32_t load_mode;
    uint32_t total_steps;
    float    dt_s;
    float    spacing_m;

    float    horizon_m;
    float    particle_vol;
    float    target_strain;
    float    target_axial_pa;

    float    confining_pa;
    float    platen_mu;
    float    box_size_m;
    float    cell_size_m;

    float    m_ref;
    float    seam_scale;
    uint32_t grid_cx;
    uint32_t grid_cy;

    uint32_t grid_cz;
    uint32_t cell_cap;
    uint32_t top_count;
    uint32_t bot_count;
} RveUniformsGpu;
static_assert(sizeof(RveUniformsGpu) == 272u, "RveUniformsGpu must be 272B");

// 40-byte compact push constants (well below 232B hardware minimum)
typedef struct RvePush {
    uint64_t uniforms_bda;
    uint64_t grains_in_bda;
    uint64_t grains_out_bda;
    uint32_t step_idx;
    uint32_t total_steps;
    uint32_t record_flag;
    uint32_t pass_param;
} RvePush;
static_assert(sizeof(RvePush) == 40u, "RvePush must be 40B");

#endif /* RVE_GPU_TYPES_H */
