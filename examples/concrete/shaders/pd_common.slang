// Shared GPU BDA ABI for 3D Mesoscale Concrete Ordinary State-Based Peridynamics (OSB-PD).
// Matches examples/concrete/concrete.h byte-for-byte.

static const uint k_phase_cement = 0u;
static const uint k_phase_sand   = 1u;
static const uint k_phase_gravel = 2u;

static const uint k_max_neighbors = 36u;
static const uint k_history_len   = 256u;

static const uint k_load_ramp_100  = 0u;
static const uint k_load_pulse     = 1u;
static const uint k_load_crush     = 2u;

struct ConcreteMatGpu {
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
    float poisson_nu;
    float young_E;

    float3 base_rgb;
    float  pad0;
};

struct ConcreteParticleGpu {
    float3 pos;
    float  radius;
    float3 vel;
    float  inv_mass;
    float3 rest_pos;
    float  weighted_m;
    uint   phase;
    uint   grain_id;
    float  surf_area;
    uint   bond_count;
};

struct ConcreteFieldGpu {
    float3 force;
    float  dilatation;
    float  pressure_pa;
    float  shear_pa;
    float  plastic_eq;
    float  damage;
    float  wave_front;
    float  grav_contrast;
    float  pad0;
    float  pad1;
};

struct ConcreteBondGpu {
    uint  nbr_idx;
    float rest_len;
    float weight_vol;
    float eff_scale;
    float plastic_ed;
    float damage;
};

struct ConcreteSensorGpu {
    int   top_force_n_i;
    int   bot_force_n_i;
    uint  broken_bonds_u;
    uint  yielded_bonds_u;
    uint  max_pressure_kpa_u;
    uint  gravel_bot_kpa_u;
    uint  gravel_bot_cnt_u;
    uint  mortar_mid_kpa_u;
    uint  mortar_mid_cnt_u;
    uint  arrival_step_u;
    uint  step_counter;
    uint  hist_head;
    float platen_y;
    float platen_vy;
    float applied_load_n;
    float sim_time_s;
};

struct ConcreteHistSample {
    float time_us;
    float top_kn;
    float bot_kn;
    float gravel_lead_ratio;
};

struct PdPush {
    uint64_t particles_bda;
    uint64_t fields_bda;
    uint64_t bonds_bda;
    uint64_t mats_bda;
    uint64_t sensor_bda;
    uint64_t hist_bda;
    uint64_t gmask_bda;
    uint     particle_count;
    uint     top_count;
    uint     load_mode;
    float    dt_s;
    float    spacing_m;
    float    horizon_m;
    float    particle_vol;
    float    start_kn;
    float    target_kn;
    float    anvil_stiffness;
    uint     record_hist; // 1 on final substep of frame (or every 2 substeps)
};
