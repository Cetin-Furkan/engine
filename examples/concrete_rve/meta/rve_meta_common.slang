#ifndef RVE_META_COMMON_SLANG
#define RVE_META_COMMON_SLANG

#include "../shaders/rve_common.slang"

static const uint RVE_MLA_BINDER_NBRS = 32u;
static const uint RVE_SOLVER_EXACT      = 0u;
static const uint RVE_SOLVER_MLA_QUANT  = 1u;
static const uint RVE_SOLVER_ENGRAM_NSA = 2u;
static const uint RVE_SOLVER_META       = 3u;

static const uint RVE_ABLATION_FP16_ACCUM       = 1u << 0u;
static const uint RVE_ABLATION_NO_CRACK_PROMOTE = 1u << 1u;
static const uint RVE_ABLATION_NO_ENGRAM_GATE   = 1u << 2u;
static const uint RVE_ABLATION_COARSE_QUANT     = 1u << 3u;
static const uint RVE_ABLATION_NO_MATRIX_ABSORB = 1u << 4u;

struct RveEngramEntryGpu {
    uint  tag_sig;
    uint  count_w;
    uint  stiff_pk;
    uint  dmg_pk;
    uint  plast_pk;
    uint  thresh_pk;
    uint2 stress_pk;
};

struct RveMlaBondGpu {
    uint pk_topo;
    uint pk_state;
};

struct RveMetaBoxStateGpu {
    float theta_mean;
    float dmg_mean;
    float max_stretch;
    float grad_p;

    float k_eff_scale;
    float g_eff_scale;
    float engram_alpha;
    float lightning_score;

    uint  flags_meta;
    uint  local_grain_off;
    uint  local_grain_cnt;
    uint  promo_slot;

    float d_itz_sand_est;
    float d_itz_stone_est;
    float fabric_est;
    float pad0;

    uint4  ceff_pk;
    float4 strain_voigt;
};

struct RveMacroBoxGpu {
    float3 pos;
    float  inv_mass;

    float3 vel;
    float  box_size_m;

    float3 rest_pos;
    uint   bmask;

    float3 force;
    float  vol_theta;

    float  stress_voigt[6];
    float  d_binder;
    float  d_itz_sand;

    float  d_itz_stone;
    float  fabric_aniso;
    float  k_eff;
    float  g_eff;

    float  engram_alpha;
    float  lightning_score;
    uint   promo_slot;
    uint   flags_meta;
};

struct RveL2PromoSlotGpu {
    uint   macro_box_id;
    uint   active;
    float  score;
    uint   init_step;
    float4 eps_macro;
};

struct RveMetaUniformsGpu {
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

    uint     node_count;
    uint     grain_count;
    uint     anchor_count;
    uint     itz_count;

    uint     box_count;
    uint     nx;
    uint     ny;
    uint     nz;

    uint     grid_n;
    uint     gx;
    uint     gy;
    uint     gz;

    uint     load_mode;
    uint     total_steps;
    uint     solver_mode;
    uint     ablation_flags;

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

    uint     top_count;
    uint     bot_count;
    uint     binder_class;
    uint     pad_u0;

    uint4    engram_primes;
    uint4    engram_offsets;
};

struct RveMetaPush {
    uint64_t uniforms_bda;
    uint64_t grains_in_bda;
    uint64_t grains_out_bda;
    uint     step_idx;
    uint     total_steps;
    uint     record_flag;
    uint     pass_param;
};

float2 rve_unpack_f16x2(uint pk) {
    return float2(f16tof32(pk & 0xFFFFu), f16tof32(pk >> 16u));
}

float rve_quant_fp16(float x) {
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

float3 rve_quant_fp16_v3(float3 v) {
    return float3(rve_quant_fp16(v.x), rve_quant_fp16(v.y), rve_quant_fp16(v.z));
}

uint decode_rve_mla_nbr_idx(uint i, uint gx, uint gz, uint pk_topo) {
    // RVE indexing: i = ix + gx * (iz + gz * iy)
    uint ix = i % gx;
    uint iz = (i / gx) % gz;
    uint iy = i / (gx * gz);
    int  dx = int(pk_topo & 7u) - 2;
    int  dy = int((pk_topo >> 3u) & 7u) - 2;
    int  dz = int((pk_topo >> 6u) & 7u) - 2;
    uint jx = uint(int(ix) + dx);
    uint jy = uint(int(iy) + dy);
    uint jz = uint(int(iz) + dz);
    return jx + gx * (jz + gz * jy);
}

float rve_unpack_bond_eff(uint pk_topo, bool coarse_quant) {
    if (coarse_quant) {
        uint q = (pk_topo >> 22u) & 0xFu;
        return (float(q) / 15.0) * 2.0;
    }
    return float((pk_topo >> 10u) & 0xFFFFu) * (2.0 / 65535.0);
}

void rve_unpack_bond_state(uint pk_state, float horizon_m, bool coarse_quant,
                           out float plastic_ed, out float damage) {
    int  pl_i16 = int(pk_state << 16u) >> 16;
    uint dm_u16 = pk_state >> 16u;
    if (coarse_quant) {
        int pl_c = (pl_i16 >> 8);
        plastic_ed = float(pl_c) * (0.002 * horizon_m);
        damage     = float(dm_u16 >> 10u) / 63.0;
    } else {
        plastic_ed = float(pl_i16) * ((0.06 * horizon_m) / 32767.0);
        damage     = float(dm_u16) * (1.0 / 65535.0);
    }
}

uint rve_pack_bond_state(float plastic_ed, float damage, float horizon_m) {
    float pl_norm = clamp(plastic_ed / max(0.06 * horizon_m, 1.0e-12), -1.0, 1.0);
    int   pl_i16  = int(round(pl_norm * 32767.0));
    uint  pl_u16  = uint(pl_i16) & 0xFFFFu;
    uint  dm_u16  = uint(round(saturate(damage) * 65535.0)) & 0xFFFFu;
    return pl_u16 | (dm_u16 << 16u);
}

uint rve_engram_tag_sig(uint q0, uint q1, uint q2, uint q3) {
    uint h = q0 * 0x9E3779B1u ^ q1 * 0x85EBCA77u ^ q2 * 0xC2B2AE3Du ^ q3 * 0x27D4EB2Fu;
    h ^= h >> 16u;
    h *= 0x7FEB352Du;
    h ^= h >> 15u;
    return h | 1u;
}

uint rve_engram_head_slot(uint head, uint4 primes, uint4 offsets, uint q0, uint q1, uint q2, uint q3) {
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

#endif /* RVE_META_COMMON_SLANG */
