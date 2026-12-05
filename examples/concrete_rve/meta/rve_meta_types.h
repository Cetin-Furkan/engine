#ifndef RVE_META_TYPES_H
#define RVE_META_TYPES_H

#include "rve_gpu_types.h"
#include <stddef.h>
#include <stdint.h>

typedef enum RveSolverMode : uint32_t {
    RVE_SOLVER_EXACT      = 0u,
    RVE_SOLVER_MLA_QUANT  = 1u,
    RVE_SOLVER_ENGRAM_NSA = 2u,
    RVE_SOLVER_META       = 3u,
    RVE_SOLVER_COUNT      = 4u,
} RveSolverMode;

typedef enum RveMetaAblation : uint32_t {
    RVE_ABLATION_NONE             = 0u,
    RVE_ABLATION_FP16_ACCUM       = 1u << 0u,
    RVE_ABLATION_NO_CRACK_PROMOTE = 1u << 1u,
    RVE_ABLATION_NO_ENGRAM_GATE   = 1u << 2u,
    RVE_ABLATION_COARSE_QUANT     = 1u << 3u,
    RVE_ABLATION_NO_MATRIX_ABSORB = 1u << 4u,
} RveMetaAblation;

enum : uint32_t {
    RVE_MLA_BINDER_NBRS   = 32u,    // 32 * 8B = 256 B/node (0.296x exact 864 B/node)
    RVE_ENGRAM_HEADS      = 4u,
    RVE_ENGRAM_TOTAL      = 4140u,  // 1021 + 1031 + 1039 + 1049
    RVE_MAX_LOCAL_GRAINS  = 32u,    // Max local/neighbor grains per box
    RVE_L2_MAX_BOXES      = 512u,   // Up to 8x8x8 macro boxes
    RVE_L2_PROMO_SLOTS    = 16u,    // Sparse Level-2 micro-promotion pool slots
};

// Shared binary ENGR0001 header (64 B) — identical ABI to ConcreteEngramHeader
typedef struct RveEngramFileHeader {
    char     magic[8];        // "ENGR0001"
    uint32_t version;         // 1u
    uint32_t num_heads;       // 4u
    uint32_t table_primes[4]; // { 1021u, 1031u, 1039u, 1049u }
    uint32_t total_entries;   // 4140u
    uint32_t sample_count;
    uint32_t flags;           // bit0 = calibrated_from_rve
    float    default_E_gpa;
    float    default_Gf;
    float    default_adh_sand;
    float    default_adh_stone;
    uint32_t checksum_fnv1a;
} RveEngramFileHeader;
static_assert(sizeof(RveEngramFileHeader) == 64u, "RveEngramFileHeader must be 64B");

// Shared 32-byte Physics Engram table entry — identical ABI to ConcreteEngramEntryGpu
typedef struct RveEngramEntryGpu {
    uint32_t tag_sig;
    uint32_t count_w;
    uint32_t stiff_pk;     // f16x2: (K_eff/K_0, G_eff/G_0)
    uint32_t dmg_pk;       // f16x2: (d_binder, max(d_itz_sand, d_itz_stone))
    uint32_t plast_pk;     // f16x2: (plastic_eq, softening_slope)
    uint32_t thresh_pk;    // f16x2: (debond_onset_strain, fabric_anisotropy)
    uint32_t stress_pk[2]; // 4xf16: (delta_p_ratio, delta_q_ratio, itz_slip_fac, gate_conf)
} RveEngramEntryGpu;
static_assert(sizeof(RveEngramEntryGpu) == 32u, "RveEngramEntryGpu must be 32B");

// 8-byte quantized binder bond (reconstructs j via (dx,dy,dz) and FP32 xi/wv from rest_pos)
typedef struct RveMlaBondGpu {
    uint32_t pk_topo;  // [0..2]=dx+2, [3..5]=dy+2, [6..8]=dz+2, [9]=is_win, [10..25]=eff_u16, [26..31]=rest_q6
    uint32_t pk_state; // [0..15]=plastic_ed_i16, [16..31]=damage_u16
} RveMlaBondGpu;
static_assert(sizeof(RveMlaBondGpu) == 8u, "RveMlaBondGpu must be 8B");

// 96-byte per-box MLA/NSA state + local grain list metadata (16B aligned)
typedef struct RveMetaBoxStateGpu {
    float    theta_mean;
    float    dmg_mean;
    float    max_stretch;
    float    grad_p;

    float    k_eff_scale;
    float    g_eff_scale;
    float    engram_alpha;
    float    lightning_score;

    uint32_t flags_meta;    // bit0=slc_core, bit1=any_27_nbr_core, bit2=has_itz
    uint32_t local_grain_off;
    uint32_t local_grain_cnt;
    uint32_t promo_slot;

    float    d_itz_sand_est;
    float    d_itz_stone_est;
    float    fabric_est;
    float    pad0;

    uint32_t ceff_pk[4];
    float    strain_voigt[4];
} RveMetaBoxStateGpu;
static_assert(sizeof(RveMetaBoxStateGpu) == 96u, "RveMetaBoxStateGpu must be 96B");

// 128-byte Level-2 Macro Continuum Box node (16B aligned)
typedef struct RveMacroBoxGpu {
    float    pos[3];
    float    inv_mass;

    float    vel[3];
    float    box_size_m;

    float    rest_pos[3];
    uint32_t bmask;

    float    force[3];
    float    vol_theta;

    float    stress_voigt[6];
    float    d_binder;
    float    d_itz_sand;

    float    d_itz_stone;
    float    fabric_aniso;
    float    k_eff;
    float    g_eff;

    float    engram_alpha;
    float    lightning_score;
    uint32_t promo_slot; // UINT32_MAX if macro-only, else [0..RVE_L2_PROMO_SLOTS-1]
    uint32_t flags_meta;
} RveMacroBoxGpu;
static_assert(sizeof(RveMacroBoxGpu) == 128u, "RveMacroBoxGpu must be 128B");

// 32-byte Level-2 Sparse Micro-Promotion Slot descriptor (16B aligned)
typedef struct RveL2PromoSlotGpu {
    uint32_t macro_box_id; // UINT32_MAX if unassigned
    uint32_t active;       // 0 = idle, 1 = actively simulated
    float    score;
    uint32_t init_step;
    float    eps_macro[4]; // (eps_xx, eps_yy, eps_zz, gamma_xy)
} RveL2PromoSlotGpu;
static_assert(sizeof(RveL2PromoSlotGpu) == 32u, "RveL2PromoSlotGpu must be 32B");

// 320-byte GPU uniforms for RVE Meta-Solvers (16B aligned)
typedef struct RveMetaUniformsGpu {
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
    uint64_t frames_bda;
    uint64_t engrams_bda;

    uint64_t meta_boxes_bda;
    uint64_t engram_table_bda;
    uint64_t local_grain_ids_bda;
    uint64_t macro_boxes_bda;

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
    uint32_t solver_mode;
    uint32_t ablation_flags;

    float    dt_s;
    float    spacing_m;
    float    horizon_m;
    float    particle_vol;

    float    target_strain;
    float    target_axial_pa;
    float    confining_pa;
    float    platen_mu;

    float    box_size_m;
    float    m_ref;
    float    seam_scale;
    float    ref_pressure_pa;

    uint32_t top_count;
    uint32_t bot_count;
    uint32_t binder_class;
    uint32_t pad_u0;

    uint32_t engram_primes[4];
    uint32_t engram_offsets[4];
} RveMetaUniformsGpu;
static_assert(sizeof(RveMetaUniformsGpu) == 320u, "RveMetaUniformsGpu must be 320B");

typedef struct RveMetaPush {
    uint64_t uniforms_bda;
    uint64_t grains_in_bda;
    uint64_t grains_out_bda;
    uint32_t step_idx;
    uint32_t total_steps;
    uint32_t record_flag;
    uint32_t pass_param;
} RveMetaPush;
static_assert(sizeof(RveMetaPush) == 40u, "RveMetaPush must be 40B");

#endif /* RVE_META_TYPES_H */
