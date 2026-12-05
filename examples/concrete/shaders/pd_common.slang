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
    uint     pad_push0;
    uint64_t disp_bda;
};

// ============================================================================
// DeepSeek Multi-Scale Solvers (MLA-PD + Physics Engram + NSA 3-Branch)
// ============================================================================

static const uint k_mla_neighbors       = 32u;
static const uint k_solver_exact        = 0u;
static const uint k_solver_mla_quant    = 1u;
static const uint k_solver_engram_nsa   = 2u;

static const uint k_ablation_fp16_accum       = 1u << 0u;
static const uint k_ablation_no_crack_promote = 1u << 1u;
static const uint k_ablation_no_engram_gate   = 1u << 2u;
static const uint k_ablation_coarse_quant     = 1u << 3u;
static const uint k_ablation_no_matrix_absorb = 1u << 4u;

struct ConcreteBondMlaGpu {
    uint pk_topo;  // [0..2]=dx+2, [3..5]=dy+2, [6..8]=dz+2, [9]=is_win, [10..25]=eff_u16, [26..31]=rest_q6
    uint pk_state; // [0..15]=plastic_ed_i16, [16..31]=damage_u16
};

struct ConcreteMlaBrickGpu {
    float theta_mean;
    float dmg_mean;
    float max_stretch;
    float grad_p;

    uint4 ceff_pk;
    uint  flags_meta;
    float k_eff_scale;
    float g_eff_scale;
    float engram_alpha;
    uint3 edev_pk;
    uint  pad0;
};

struct PhysicsEngramEntryGpu {
    uint  tag_sig;
    uint  count_w;
    uint  stiff_pk;
    uint  dmg_pk;
    uint  plast_pk;
    uint  thresh_pk;
    uint2 stress_pk;
};

struct ConcreteDeepSeekUniformsGpu {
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
    uint     particle_count;
    uint     top_count;
    uint     grid_n;
    uint     brick_nx;

    uint     brick_count;
    uint     solver_mode;
    uint     ablation_flags;
    uint     load_mode;

    float    dt_s;
    float    spacing_m;
    float    horizon_m;
    float    particle_vol;

    float    start_kn;
    float    target_kn;
    float    anvil_stiffness;
    uint     record_hist;

    uint4    engram_primes;
    uint4    engram_offsets;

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
    uint     preset_id;
    uint     pad_u0;
};

struct ConcreteDsPush {
    uint64_t uniforms_bda;
    uint     pass_arg0;
    uint     record_hist;
};

float2 unpack_f16x2_u(uint pk) {
    return float2(f16tof32(pk & 0xFFFFu), f16tof32(pk >> 16u));
}

float quant_fp16_val(float x) {
    uint u     = asuint(x);
    uint sign  = u & 0x80000000u;
    uint abs_u = u & 0x7FFFFFFFu;

    if (abs_u > 0x7F800000u) {
        return asfloat(u | 0x00400000u); // preserve quiet NaN
    }
    if (abs_u > 0x477FE000u) {
        return asfloat(sign | 0x477FE000u); // clamp |x| > 65504.0f to +-65504.0f
    }
    if (abs_u <= 0x33000000u) {
        return asfloat(sign); // underflow (<= 2^-25) -> +-0.0f
    }
    if (abs_u < 0x38800000u) {
        // Subnormal binary16 [2^-24 .. 2^-14) with RNE
        uint exp32     = abs_u >> 23u;
        uint mant24    = (abs_u & 0x007FFFFFu) | 0x00800000u;
        uint shift     = 126u - exp32;
        uint half_mant = mant24 >> shift;
        uint rem       = mant24 & ((1u << shift) - 1u);
        uint half_bit  = 1u << (shift - 1u);
        if (rem > half_bit || (rem == half_bit && (half_mant & 1u) != 0u)) {
            half_mant += 1u;
        }
        if (half_mant == 0u) {
            return asfloat(sign);
        }
        if (half_mant >= 1024u) {
            return asfloat(sign | 0x38800000u);
        }
        uint msb      = firstbithigh(half_mant);
        uint exp_sub  = 103u + msb;
        uint mant_sub = (half_mant << (23u - msb)) & 0x007FFFFFu;
        return asfloat(sign | (exp_sub << 23u) | mant_sub);
    }
    // Normal binary16: round 23-bit mantissa to 10-bit mantissa (RNE)
    uint lsb     = (abs_u >> 13u) & 1u;
    uint rounded = abs_u + (0x00000FFFu + lsb);
    uint out_abs = rounded & 0xFFFFE000u;
    if (out_abs > 0x477FE000u) {
        out_abs = 0x477FE000u;
    }
    return asfloat(sign | out_abs);
}

float3 quant_fp16_vec3(float3 v) {
    return float3(quant_fp16_val(v.x), quant_fp16_val(v.y), quant_fp16_val(v.z));
}

uint decode_mla_nbr_idx(uint i, uint grid_n, uint pk_topo) {
    uint ix = i % grid_n;
    uint iz = (i / grid_n) % grid_n;
    uint iy = i / (grid_n * grid_n);
    int  dx = int(pk_topo & 7u) - 2;
    int  dy = int((pk_topo >> 3u) & 7u) - 2;
    int  dz = int((pk_topo >> 6u) & 7u) - 2;
    uint jx = uint(int(ix) + dx);
    uint jy = uint(int(iy) + dy);
    uint jz = uint(int(iz) + dz);
    return (jy * grid_n + jz) * grid_n + jx;
}

uint particle_brick_idx(uint i, uint grid_n, uint brick_nx) {
    uint ix = i % grid_n;
    uint iz = (i / grid_n) % grid_n;
    uint iy = i / (grid_n * grid_n);
    uint bx = ix >> 1u;
    uint by = iy >> 1u;
    uint bz = iz >> 1u;
    return (by * brick_nx + bz) * brick_nx + bx;
}

float unpack_bond_eff(uint pk_topo, bool coarse_quant) {
    if (coarse_quant) {
        uint q = (pk_topo >> 22u) & 0xFu;
        return (float(q) / 15.0) * 2.0;
    }
    return float((pk_topo >> 10u) & 0xFFFFu) * (2.0 / 65535.0);
}

void unpack_bond_state(uint pk_state, float horizon_m, bool coarse_quant,
                       out float plastic_ed, out float damage) {
    if (pk_state == 0u) {
        plastic_ed = 0.0;
        damage     = 0.0;
        return;
    }
    int  pl_i16 = int(pk_state << 16u) >> 16;
    uint dm_u16 = pk_state >> 16u;
    if (coarse_quant) {
        int pl_c   = (pl_i16 >> 8);
        plastic_ed = float(pl_c) * (0.002 * horizon_m);
        damage     = float(dm_u16 >> 10u) / 63.0;
    } else {
        plastic_ed = (float(pl_i16) * (1.0 / 32767.0)) * (0.06 * horizon_m);
        damage     = float(dm_u16) * (1.0 / 65535.0);
    }
}

uint pack_bond_state(float plastic_ed, float damage, float horizon_m) {
    float pl_norm = clamp(plastic_ed / max(0.06 * horizon_m, 1.0e-12), -1.0, 1.0);
    int   pl_i16  = int(round(pl_norm * 32767.0));
    uint  pl_u16  = uint(pl_i16) & 0xFFFFu;
    uint  dm_u16  = uint(round(saturate(damage) * 65535.0)) & 0xFFFFu;
    return pl_u16 | (dm_u16 << 16u);
}

uint engram_tag_sig_gpu(uint q0, uint q1, uint q2, uint q3) {
    uint h = q0 * 0x9E3779B1u ^ q1 * 0x85EBCA77u ^ q2 * 0xC2B2AE3Du ^ q3 * 0x27D4EB2Fu;
    h ^= h >> 16u;
    h *= 0x7FEB352Du;
    h ^= h >> 15u;
    return h | 1u;
}

uint engram_head_slot_gpu(uint head, uint4 primes, uint4 offsets, uint q0, uint q1, uint q2, uint q3) {
    static const uint4 m0 = uint4(0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du, 0x27D4EB2Fu);
    static const uint4 m1 = uint4(0x165667B1u, 0xD3A2646Cu, 0xFD7046C5u, 0xB55A4F09u);
    static const uint4 m2 = uint4(0x517CC1B7u, 0x27220A95u, 0x94D049BBu, 0xBF58476Du);
    static const uint4 m3 = uint4(0x369DEA0Fu, 0x8F14293Du, 0x6C8E9CF5u, 0xE121E235u);
    uint4 m = (head == 0u) ? m0 : ((head == 1u) ? m1 : ((head == 2u) ? m2 : m3));
    uint h = (q0 * m.x) ^ (q1 * m.y) ^ (q2 * m.z) ^ (q3 * m.w);
    h ^= h >> 15u;
    uint p = (head == 0u) ? primes.x  : ((head == 1u) ? primes.y  : ((head == 2u) ? primes.z  : primes.w));
    uint o = (head == 0u) ? offsets.x : ((head == 1u) ? offsets.y : ((head == 2u) ? offsets.z : offsets.w));
    return o + (h % p);
}
