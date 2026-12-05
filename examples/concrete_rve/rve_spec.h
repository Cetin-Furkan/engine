#ifndef RVE_SPEC_H
#define RVE_SPEC_H

#include <stdint.h>

// ============================================================================
// Multi-Scale Concrete RVE Protocol — Public M1 <-> M3 Interface Contract
// Zero Vulkan dependency; strict ISO C23 POD structs with exact byte sizes.
//
// Level 0: Smallest exact Micro-RVE closed box (1 unique polyhedral stone +
//          4..8 unique polyhedral sand grains + OSB-PD binder + independent
//          surface-anchored sand/stone ITZ adhesion).
// Level 1: Nx * Ny * Nz seamless composed closed multi-box assembly running
//          100% non-shortened coupled physics and exporting trajectories &
//          Physics Engram samples for M3 meta-solvers.
// ============================================================================

enum : uint32_t {
    RVE_MAX_BOXES         = 27u,  // Up to 3x3x3 Level-1 composed boxes
    RVE_DEFAULT_GRID_N    = 12u,  // 12^3 = 1,728 nodes per Level-0 box (h = 3.0 mm)
    RVE_DEFAULT_SAND_CNT  = 6u,   // Default 6 unique sand grains per box (range 4..8)
    RVE_DEFAULT_STONE_CNT = 1u,   // 1 unique coarse stone aggregate per box
    RVE_MAX_SAND_PER_BOX  = 8u,
    RVE_MAX_GRAINS_PER_BOX = 9u,  // 1 stone + up to 8 sand grains
};

typedef enum RveLevel : uint32_t {
    RVE_LEVEL_0_MICRO = 0u, // Single 1x1x1 Micro-RVE box
    RVE_LEVEL_1_MULTI = 1u, // Nx x Ny x Nz composed closed multi-box assembly
    RVE_LEVEL_2_MACRO = 2u, // Macro continuum grid with sparse Level-0 micro promotion + Physics Engram
} RveLevel;

typedef enum RveBinderStrength : uint32_t {
    RVE_BINDER_WEAK     = 0u, // E = 10 GPa, Gf = 16 J/m^2, sy0 = 2.2e-4
    RVE_BINDER_STANDARD = 1u, // E = 18 GPa, Gf = 32 J/m^2, sy0 = 3.8e-4
    RVE_BINDER_POWERFUL = 2u, // E = 34 GPa, Gf = 72 J/m^2, sy0 = 7.5e-4
    RVE_BINDER_CUSTOM   = 3u, // Caller-supplied RveBinderParams
} RveBinderStrength;

typedef enum RveAdhesionPreset : uint32_t {
    RVE_ADHESION_WEAK     = 0u, // 0.25 (slippery / weak ITZ)
    RVE_ADHESION_STANDARD = 1u, // 0.60 (moderate ITZ)
    RVE_ADHESION_STRONG   = 2u, // 0.95 (sticky / strong ITZ)
} RveAdhesionPreset;

typedef enum RveLoadMode : uint32_t {
    RVE_LOAD_UNIAXIAL_COMP = 0u, // Rigid bottom anvil, ramped top compression, free sides
    RVE_LOAD_TRIAXIAL      = 1u, // Constant lateral confinement p_conf + ramped axial compression
    RVE_LOAD_DIRECT_SHEAR  = 2u, // Constant normal stress + split-box horizontal +X shear
    RVE_LOAD_HYDROSTATIC   = 3u, // Equal isotropic pressure on all 6 faces
    RVE_LOAD_COUNT         = 4u,
} RveLoadMode;

typedef struct RveBinderParams {
    float bulk_K;       // Bulk modulus K [Pa]
    float shear_G;      // Shear modulus G [Pa]
    float density;      // Density rho [kg/m^3]
    float yield_shear;  // Initial deviatoric shear yield stretch s_y0
    float dp_friction;  // Drucker-Prager pressure-hardening friction slope mu_DP
    float hardening;    // Plastic hardening ratio [0..1]
    float fracture_Gf;  // Cohesive fracture energy G_f [J/m^2]
    float damping_beta; // Kelvin-Voigt viscoelastic rate damping
} RveBinderParams;
static_assert(sizeof(RveBinderParams) == 32u, "RveBinderParams must be 32B");

typedef struct RveAdhesionParams {
    float adhesion_sand;       // [0.05..1.0]
    float adhesion_stone;      // [0.05..1.0]
    float k_scale_sand;        // 0.55 + 0.50 * adhesion_sand
    float k_scale_stone;       // 0.55 + 0.50 * adhesion_stone
    float friction_post_sand;  // Post-debond Coulomb friction scale
    float friction_post_stone; // Post-debond Coulomb friction scale
    float tensile_cap_pa;      // Reference cohesive tensile strength [Pa]
    float pad0;
} RveAdhesionParams;
static_assert(sizeof(RveAdhesionParams) == 32u, "RveAdhesionParams must be 32B");

typedef struct RveBoxConfig {
    uint32_t          seed;
    float             box_size_m;            // default 0.036f (36 mm)
    uint32_t          grid_n;                // default 12u (12^3 = 1,728 pts)
    uint32_t          sand_count;            // default 6u (4..8)
    uint32_t          stone_count;           // default 1u
    RveBinderStrength binder_strength;
    RveAdhesionPreset adhesion_sand_preset;
    RveAdhesionPreset adhesion_stone_preset;
    uint32_t          stone_arch_id;         // 0..9 (granbox coarse archetypes)
    uint32_t          sand_arch_base;        // 0..9 (granbox sand archetypes cycling)
    uint32_t          pad0[2];
    RveBinderParams   binder;                // 32 B
    RveAdhesionParams adhesion;              // 32 B
} RveBoxConfig;
static_assert(sizeof(RveBoxConfig) == 112u, "RveBoxConfig must be 112B");

typedef struct RveSpec {
    RveBoxConfig box;                        // 112 B
    RveLoadMode  load_mode;
    float        confining_pressure_pa;
    float        target_axial_stress_pa;
    float        target_strain;
    float        strain_rate_s;
    float        platen_friction_mu;
    float        dt_s;
    uint32_t     total_steps;
    uint32_t     export_stride;
    uint32_t     pad0[11];
} RveSpec;
static_assert(sizeof(RveSpec) == 192u, "RveSpec must be 192B");

typedef struct RveGridConfig {
    uint32_t            nx;
    uint32_t            ny;
    uint32_t            nz;
    uint32_t            master_seed;
    float               interface_seam_scale; // 1.0f = seamless cross-box physics
    uint32_t            heterogeneous_boxes;  // 0 = uniform, 1 = per-box seed/preset variation
    uint32_t            pad0[2];
    RveSpec             base_spec;            // 192 B
    const RveBoxConfig *box_overrides;        // optional [nx*ny*nz], nullptr = auto
} RveGridConfig;

typedef struct RveGrainKinematics {
    uint32_t grain_id;
    uint32_t arch_id;
    uint32_t is_sand;
    uint32_t box_index;
    float    pos[3];
    float    radius;
    float    quat[4];
    float    vel[3];
    float    contact_load;
    float    omega[3];
    float    itz_intact_frac;
} RveGrainKinematics;
static_assert(sizeof(RveGrainKinematics) == 80u, "RveGrainKinematics must be 80B");

typedef struct RveGroundTruthFrame {
    uint64_t step_index;
    double   sim_time_s;
    uint32_t box_index;          // UINT32_MAX = whole specimen, else [0..nx*ny*nz-1]
    uint32_t grain_count;
    uint32_t active_force_chains;
    uint32_t pad0;
    float    stress_voigt[6];    // xx, yy, zz, xy, yz, zx [Pa] (tension-positive)
    float    strain_voigt[6];    // xx, yy, zz, gxy, gyz, gzx
    float    volumetric_theta;
    float    hydrostatic_p_pa;
    float    von_mises_pa;
    float    fabric_anisotropy;
    float    fabric_voigt[6];
    float    c_eff_voigt21[21];  // upper-tri 6x6 effective tangent [Pa]
    float    binder_crack_frac;
    float    binder_mean_dmg;
    float    itz_sand_crack_frac;
    float    itz_stone_crack_frac;
    float    kinetic_energy_j;
    float    elastic_energy_j;
    float    plastic_work_j;
    float    fracture_energy_j;
    float    top_platen_stress_pa;
    float    bot_anvil_stress_pa;
    float    pad1[3];
} RveGroundTruthFrame;
static_assert(sizeof(RveGroundTruthFrame) == 256u, "RveGroundTruthFrame must be 256B");

typedef struct RveEngramSample {
    uint32_t stone_arch_id;
    uint32_t dominant_sand_arch;
    uint32_t binder_class;
    uint32_t load_mode;
    float    binder_E_gpa;
    float    binder_Gf;
    float    adhesion_sand;
    float    adhesion_stone;
    float    mean_sphericity;
    float    stone_vol_frac;
    float    sand_vol_frac;
    float    confining_p_mpa;
    float    strain_voigt[6];
    float    strain_rate_norm;
    float    stress_voigt[6];
    float    c_eff_diag[6];      // C11, C22, C33, C44, C55, C66
    float    c_eff_off[3];       // C12, C13, C23
    float    d_binder;
    float    d_itz_sand;
    float    d_itz_stone;
    float    plastic_eq;
    float    fabric_anisotropy;
    float    softening_slope;
    float    debond_onset_strain;
    float    pad0[7];
} RveEngramSample;
static_assert(sizeof(RveEngramSample) == 192u, "RveEngramSample must be 192B");

// Analytical specification helpers (implemented in sim/rve_meso.c)
void rve_fill_binder_params(RveBinderStrength strength, RveBinderParams *out);
void rve_fill_adhesion_params(float adhesion_sand, float adhesion_stone,
                              const RveBinderParams *binder, RveAdhesionParams *out);
float rve_adhesion_preset_value(RveAdhesionPreset preset);
void rve_default_spec(RveBinderStrength strength, RveAdhesionPreset adh_sand,
                      RveAdhesionPreset adh_stone, RveLoadMode load, RveSpec *out);
void rve_default_grid(uint32_t nx, uint32_t ny, uint32_t nz, const RveSpec *base,
                      uint32_t heterogeneous, RveGridConfig *out);
float rve_cfl_dt(const RveBinderParams *binder, float spacing_m);
const char *rve_binder_strength_name(RveBinderStrength strength);
const char *rve_adhesion_preset_name(RveAdhesionPreset preset);
const char *rve_load_mode_name(RveLoadMode mode);

#endif /* RVE_SPEC_H */
