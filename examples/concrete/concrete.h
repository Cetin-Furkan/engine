#ifndef CONCRETE_SIM_H
#define CONCRETE_SIM_H

#include <stdint.h>

// ============================================================================
// 3D Mesoscale Concrete Elastodynamics & Acoustic Stress-Wave Simulator
// Ordinary State-Based Peridynamics (OSB-PD) + Drucker-Prager Plasticity +
// Cohesive Fracture Energy (G_f) + 3-Phase Heterogeneous Concrete (Gravel,
// Sand, Cement Paste, Interfacial Transition Zone) — 100% GPU-Driven BDA.
//
// Physical Domain: Exact 20 cm x 20 cm x 20 cm (0.20 m) concrete block
// resting on an ultra-high-impedance immovable bottom anvil under top press.
// ============================================================================

typedef enum ConcretePhase : uint32_t {
    PHASE_CEMENT = 0u, // Hydrated cement paste (softer, plastic, c_p ~ 3215 m/s)
    PHASE_SAND   = 1u, // Fine silica aggregate (varied surface area, c_p ~ 4394 m/s)
    PHASE_GRAVEL = 2u, // Coarse angular basalt/granite stones (stiffest, c_p ~ 5672 m/s)
    PHASE_COUNT  = 3u,
} ConcretePhase;

typedef enum ConcreteLoadMode : uint32_t {
    LOAD_RAMP_10_100KN   = 0u, // Continuous ramp 10 kN -> 100 kN (clean wave + reflection)
    LOAD_ACOUSTIC_PULSE  = 1u, // Sharp 10 -> 100 -> 10 kN acoustic pulse (clear echo bounces!)
    LOAD_CRUSH_1200KN    = 2u, // Progressive 10 kN -> 1,200 kN (30 MPa full plasticity & fracture)
    LOAD_MODE_COUNT      = 3u,
} ConcreteLoadMode;

typedef enum ConcreteVisMode : uint32_t {
    VIS_PRESSURE_WAVE = 0u, // Acoustic compressive/tensile pressure heatmap (MPa)
    VIS_PHASE_WAVE    = 1u, // Realistic 3-phase gravel/sand/cement + glowing stress wave overlay
    VIS_SHEAR_PLASTIC = 2u, // Von Mises shear stress & permanent plastic yielding
    VIS_DAMAGE_CRACKS = 3u, // Bond fracture damage & ITZ micro-cracking
    VIS_PARTICLE_VEL  = 4u, // Acoustic particle velocity wave (shows upward bottom reflection!)
    VIS_MODE_COUNT    = 5u,
} ConcreteVisMode;

typedef enum ConcretePreset : uint32_t {
    PRESET_STANDARD      = 0u, // Standard C30 structural concrete (Basalt gravel + quartz sand + OPC)
    PRESET_HIGH_CONTRAST = 1u, // Hard basalt gravel + softer plastic mortar (dramatic gravel wave-lead!)
    PRESET_HIGH_STRENGTH = 2u, // Ultra-high-performance silica concrete (higher wave speed & toughness)
    PRESET_COUNT         = 3u,
} ConcretePreset;

typedef enum ConcreteSolverMode : uint32_t {
    CONCRETE_SOLVER_EXACT      = 0u, // Full 36-slot FP32 OSB-PD baseline
    CONCRETE_SOLVER_MLA_QUANT  = 1u, // MLA-PD + Matrix Absorption + 8B quantized bonds w/ FP32 accum
    CONCRETE_SOLVER_ENGRAM_NSA = 2u, // Physics Engram (ENGR0001) + NSA 3-Branch + Acoustic/Damage Lightning Indexer
    CONCRETE_SOLVER_COUNT      = 3u,
} ConcreteSolverMode;

typedef enum ConcreteAblationFlags : uint32_t {
    CONCRETE_ABLATION_NONE             = 0u,
    CONCRETE_ABLATION_FP16_ACCUM       = 1u << 0u, // Disable FP32 accumulators (use FP16 accum)
    CONCRETE_ABLATION_NO_CRACK_PROMOTE = 1u << 1u, // Disable NSA Lightning Indexer slc promotion
    CONCRETE_ABLATION_NO_ENGRAM_GATE   = 1u << 2u, // Disable Engram tag_sig check & context gate
    CONCRETE_ABLATION_COARSE_QUANT     = 1u << 3u, // Quantize rest_len & unscaled plastic_ed
    CONCRETE_ABLATION_NO_MATRIX_ABSORB = 1u << 4u, // Disable absorbed K_eff/G_eff tangent correction
} ConcreteAblationFlags;

enum : uint32_t {
    CONCRETE_GRID_N         = 24u,                            // Default 24x24x24 = 13,824 3D material points (h = 8.33 mm)
    CONCRETE_MIN_GRID_N     = 8u,
    CONCRETE_MAX_GRID_N     = 64u,
    CONCRETE_MAX_PARTICLES  = CONCRETE_GRID_N * CONCRETE_GRID_N * CONCRETE_GRID_N,
    CONCRETE_MAX_NEIGHBORS  = 36u,                            // Exact baseline horizon <= 2.15h
    CONCRETE_MLA_NEIGHBORS  = 32u,                            // Quantized MLA/NSA horizon <= 2.02h (32 * 8B = 256B/pt)
    CONCRETE_HISTORY_LEN    = 256u,                           // Live GPU oscilloscope ring samples
    CONCRETE_SENSOR_RING    = 4u,                             // Timeline-guarded zero-stall telemetry ring
    CONCRETE_ENGRAM_HEADS   = 4u,
    CONCRETE_ENGRAM_TOTAL   = 4140u,                          // 1021 + 1031 + 1039 + 1049 prime tables
};

static constexpr float k_concrete_size_m  = 0.20f; // Exact 20 cm cube (0.20 m)
static constexpr float k_concrete_area_m2 = 0.04f; // 0.20 * 0.20 = 0.04 m^2

// Per-phase physical SI properties (strictly 64 bytes for GPU BDA scalar/std430 layout)
typedef struct ConcreteMatGpu {
    float bulk_K;        // Bulk modulus K [Pa]
    float shear_G;       // Shear modulus G [Pa]
    float density;       // Density rho [kg/m^3]
    float c_p;           // Analytical P-wave speed sqrt((K + 4/3 G)/rho) [m/s]

    float c_s;           // Analytical S-wave speed sqrt(G/rho) [m/s]
    float yield_shear;   // Initial deviatoric shear yield stretch s_y0
    float dp_friction;   // Drucker-Prager pressure-hardening friction slope mu_DP
    float hardening;     // Kinematic/isotropic plastic hardening ratio [0..1]

    float fracture_Gf;   // Cohesive fracture energy G_f [J/m^2]
    float damping_beta;  // Kelvin-Voigt viscoelastic rate damping
    float poisson_nu;    // Poisson's ratio nu
    float young_E;       // Young's modulus E [Pa]

    float base_rgb[3];   // Realistic base sRGB color
    float pad0;
} ConcreteMatGpu;

static_assert(sizeof(ConcreteMatGpu) == 64u, "ConcreteMatGpu must be 64 bytes");

// Per-particle GPU kinematic & material state (64 bytes, 16B aligned)
typedef struct ConcreteParticleGpu {
    float    pos[3];      // Current 3D position [m], x,z in [-0.10..0.10], y in [0..0.20]
    float    radius;      // Effective visual/grain radius [m]
    float    vel[3];      // Current velocity [m/s]
    float    inv_mass;    // 1 / (rho_i * V_i) [1/kg]
    float    rest_pos[3]; // Initial reference position [m]
    float    weighted_m;  // Exact OSB-PD weighted volume m_i [m^5]
    uint32_t phase;       // ConcretePhase (0=Cement, 1=Sand, 2=Gravel)
    uint32_t grain_id;    // Unique gravel stone ID or sand grain hash
    float    surf_area;   // Normalized surface-area / angularity bond factor [0.85..1.35]
    uint32_t bond_count;  // Number of active non-local bonds in [0..CONCRETE_MAX_NEIGHBORS]
} ConcreteParticleGpu;

static_assert(sizeof(ConcreteParticleGpu) == 64u, "ConcreteParticleGpu must be 64 bytes");

// Per-particle GPU elastodynamic field outputs (64 bytes, written by GPU compute, read by 3D renderer)
typedef struct ConcreteFieldGpu {
    float force[3];       // Net force density / force [N]
    float dilatation;     // OSB-PD weighted volumetric dilatation theta_i (dimensionless)
    float pressure_pa;    // Hydrostatic compressive pressure p_i = -K_i * theta_i [Pa] (positive = compression)
    float shear_pa;       // Deviatoric von Mises equivalent stress [Pa]
    float plastic_eq;     // Accumulated equivalent plastic strain (permanent shape change!)
    float damage;         // Average broken-bond damage fraction [0..1]
    float wave_front;     // Instantaneous signed acoustic wave intensity (pressure + velocity impedance term)
    float grav_contrast;  // Local grain visual tint / angularity seed [0..1]
    float pad0;
    float pad1;
} ConcreteFieldGpu;

static_assert(sizeof(ConcreteFieldGpu) == 48u, "ConcreteFieldGpu must be 48 bytes");

// Per-directed-bond GPU state (24 bytes, tightly packed for L3 LLC cache fit on Iris Xe)
// Stored as [particle_i * CONCRETE_MAX_NEIGHBORS + k]
typedef struct ConcreteBondGpu {
    uint32_t nbr_idx;     // Neighbor particle index j
    float    rest_len;    // Rest bond length xi_ij [m]
    float    weight_vol;  // Precomputed omega(xi_ij) * V_j [m^3]
    float    eff_scale;   // Interface strength/stiffness factor (ITZ < 1.0, sand surface area, etc.)
    float    plastic_ed;  // Persistent deviatoric plastic bond extension e^{d,p}_{ij} [m]
    float    damage;      // Cohesive bond fracture damage D_{ij} in [0..1]
} ConcreteBondGpu;

static_assert(sizeof(ConcreteBondGpu) == 24u, "ConcreteBondGpu must be 24 bytes");

// Quantized 8-byte bond for MLA-PD / Engram-NSA (stride 32 * 8 = 256 B/particle = 0.296x exact!)
// Reconstructs j via 9-bit lattice delta (dx+2, dy+2, dz+2) and FP32 rest_len/weight_vol from rest_pos.
typedef struct ConcreteBondMlaGpu {
    uint32_t pk_topo;  // [0..2]=dx+2, [3..5]=dy+2, [6..8]=dz+2, [9]=is_win, [10..25]=eff_scale_u16([0..2.0]), [26..31]=rest_q6
    uint32_t pk_state; // [0..15]=plastic_ed_i16 (scaled 0.06*horizon), [16..31]=damage_u16
} ConcreteBondMlaGpu;

static_assert(sizeof(ConcreteBondMlaGpu) == 8u, "ConcreteBondMlaGpu must be 8 bytes");

// 64-byte per-brick (2x2x2 particles) MLA-PD Latent + Matrix Absorption + NSA Lightning Indexer state
typedef struct ConcreteMlaBrickGpu {
    float    theta_mean;
    float    dmg_mean;
    float    max_stretch;
    float    grad_p;

    uint32_t ceff_pk[4];  // Absorbed (K_eff, G_eff, C12_eff, eta_shear, engram_alpha, engram_dmg, d_itz, gate_conf) as 8x f16
    uint32_t flags_meta;  // bit0=slc_core, bit1=any_27_nbr_core, bit2=has_itz, bit3=elastic_fast, bits8..31=active_cnt
    float    k_eff_scale; // Smoothed Engram + Matrix-Absorbed stiffness multiplier
    float    g_eff_scale; // Smoothed Engram + Matrix-Absorbed shear multiplier
    float    engram_alpha;// Context gate alpha in [0, 1]
    uint32_t edev_pk[3];  // Packed deviatoric strain summary
    uint32_t pad0;
} ConcreteMlaBrickGpu;

static_assert(sizeof(ConcreteMlaBrickGpu) == 64u, "ConcreteMlaBrickGpu must be 64 bytes");

// Shared ENGR0001 Binary Engram Header (64 B) & Entry (32 B)
typedef struct ConcreteEngramHeader {
    char     magic[8];        // "ENGR0001"
    uint32_t version;         // 1u
    uint32_t num_heads;       // 4u
    uint32_t table_primes[4]; // { 1021u, 1031u, 1039u, 1049u } -> 4,140 entries
    uint32_t total_entries;   // 4140u
    uint32_t sample_count;
    uint32_t flags;
    float    default_E_gpa;
    float    default_Gf;
    float    default_adh_sand;
    float    default_adh_stone;
    uint32_t checksum_fnv1a;
} ConcreteEngramHeader;

static_assert(sizeof(ConcreteEngramHeader) == 64u, "ConcreteEngramHeader must be 64 bytes");

typedef struct ConcreteEngramEntryGpu {
    uint32_t tag_sig;
    uint32_t count_w;
    uint32_t stiff_pk;     // f16x2: (K_eff/K_0, G_eff/G_0)
    uint32_t dmg_pk;       // f16x2: (d_binder, max(d_itz_sand, d_itz_stone))
    uint32_t plast_pk;     // f16x2: (plastic_eq, softening_slope)
    uint32_t thresh_pk;    // f16x2: (debond_onset_strain, fabric_anisotropy)
    uint32_t stress_pk[2]; // 4xf16: (delta_p_ratio, delta_q_ratio, itz_slip_fac, gate_conf)
} ConcreteEngramEntryGpu;

static_assert(sizeof(ConcreteEngramEntryGpu) == 32u, "ConcreteEngramEntryGpu must be 32 bytes");

// 160-byte GPU-resident uniform & BDA pointer table for MLA/Engram-NSA shaders (16B aligned)
typedef struct ConcreteDeepSeekUniformsGpu {
    uint64_t particles_bda;
    uint64_t fields_bda;
    uint64_t bonds_bda;
    uint64_t mats_bda;

    uint64_t sensor_bda;
    uint64_t hist_bda;
    uint64_t gmask_bda;
    uint64_t bricks_bda;

    uint64_t engram_bda;
    uint64_t disp_bda;
    uint32_t particle_count;
    uint32_t top_count;
    uint32_t grid_n;
    uint32_t brick_nx;

    uint32_t brick_count;
    uint32_t solver_mode;
    uint32_t ablation_flags;
    uint32_t load_mode;

    float    dt_s;
    float    spacing_m;
    float    horizon_m;
    float    particle_vol;

    float    start_kn;
    float    target_kn;
    float    anvil_stiffness;
    uint32_t record_hist;

    uint32_t engram_primes[4];
    uint32_t engram_offsets[4];

    // Pre-absorbed 3x3 phase-pair constants uploaded once (Matrix Absorption!)
    float    pair_K[9];
    float    pair_G[9];
    float    pair_mu[9];
    float    pair_hard[9];
    float    pair_cp[9];
    float    pair_rho[9];
    float    pair_s0_base[9];
    float    pair_sy0_base[9];
    float    inv_horizon4_pi;
    float    ref_pressure_pa;
    uint32_t preset_id;
    uint32_t pad_u0;
} ConcreteDeepSeekUniformsGpu;

static_assert(sizeof(ConcreteDeepSeekUniformsGpu) % 16u == 0u, "ConcreteDeepSeekUniformsGpu must be 16B aligned");

// GPU-owned live acoustic sensor & state block (updated 100% autonomously on GPU, zero CPU stalls!)
typedef struct ConcreteSensorGpu {
    // Fixed-point integer accumulators cleared by GPU each substep (atomicAdd safe everywhere!)
    int32_t  top_force_n_i;       // Summed top platen force [N]
    int32_t  bot_force_n_i;       // Summed bottom anvil reflected reaction force [N]
    uint32_t broken_bonds_u;      // Count of directed bonds with damage >= 0.95
    uint32_t yielded_bonds_u;     // Count of plastically yielded bonds
    uint32_t max_pressure_kpa_u;  // Peak compressive pressure [kPa] across entire block
    uint32_t gravel_bot_kpa_u;    // Summed pressure [kPa] right beneath gravel bottoms (mid-height band)
    uint32_t gravel_bot_cnt_u;    // Particle count in gravel-bottom probe band
    uint32_t mortar_mid_kpa_u;    // Summed pressure [kPa] in surrounding mortar at same height
    uint32_t mortar_mid_cnt_u;    // Particle count in surrounding mortar band
    uint32_t arrival_step_u;      // First substep index where bottom anvil stress >= threshold (0 = not yet!)
    uint32_t step_counter;        // Total explicit microsecond substeps executed
    uint32_t hist_head;           // Ring head in [0..CONCRETE_HISTORY_LEN-1]
    float    platen_y;            // Current physical top platen Y position [m] (starts at 0.20 m)
    float    platen_vy;           // Current top platen vertical velocity [m/s]
    float    applied_load_n;      // Current target top load [N]
    float    sim_time_s;          // Current physical simulation time [s]
} ConcreteSensorGpu;

static_assert(sizeof(ConcreteSensorGpu) == 64u, "ConcreteSensorGpu must be 64 bytes");

// One oscilloscope waveform sample recorded directly on GPU!
typedef struct ConcreteHistSample {
    float time_us;
    float top_kn;
    float bot_kn;
    float gravel_lead_ratio; // (pressure under gravel bottom) / (surrounding mortar pressure)
} ConcreteHistSample;

static_assert(sizeof(ConcreteHistSample) == 16u, "ConcreteHistSample must be 16 bytes");

// Runtime simulation parameters & interactive controls
typedef struct ConcreteConfig {
    ConcretePreset     preset;
    ConcreteLoadMode   load_mode;
    ConcreteVisMode    vis_mode;
    ConcreteSolverMode solver;
    uint32_t           grid_n;
    uint32_t           ablation_flags;
    float              start_kn;         // Default: 10.0 kN
    float              target_kn;        // Default: 100.0 kN (adjustable up to 1200 kN!)
    float              dt_s;             // Physical CFL substep [s] (default ~0.25 us)
    uint32_t           substeps_per_frame; // 4..32 slow-motion factor
    bool               paused;
    uint32_t           slice_axis;       // 0=Z-front cutaway (default!), 1=X cutaway, 2=Y top-down, 3=Full 3D
    float              slice_pos;        // Cut plane coordinate in [-0.10..+0.10] (0.0 = exact center slice!)
    float              horizon_m;        // Non-local horizon radius delta [m]
    float              anvil_stiffness;  // Ultra-stiff immovable bottom anvil stiffness [N/m]
    float              gravel_vol_frac;  // Measured gravel volume fraction
    float              sand_vol_frac;    // Measured sand volume fraction
    float              cement_vol_frac;  // Measured cement volume fraction
    uint32_t           total_bonds;      // Total directed non-local bonds
} ConcreteConfig;

// Analytical material table & wave-speed helpers
void concrete_fill_preset_materials(ConcretePreset preset, ConcreteMatGpu out_mats[PHASE_COUNT]);
const char *concrete_preset_name(ConcretePreset preset);
const char *concrete_load_mode_name(ConcreteLoadMode mode);
const char *concrete_vis_mode_name(ConcreteVisMode mode);
const char *concrete_solver_name(ConcreteSolverMode solver);
float concrete_cfl_dt(const ConcreteMatGpu mats[PHASE_COUNT], float spacing_m);

#endif /* CONCRETE_SIM_H */
