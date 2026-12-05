#ifndef GRAN_COMMON_SLANG
#define GRAN_COMMON_SLANG

static const uint GRAN_SHAPE_COUNT         = 40u;
static const uint GRAN_COARSE_SUBDIV       = 8u;
static const uint GRAN_SAND_SUBDIV         = 4u;
static const uint GRAN_COARSE_TRIS         = 1280u;
static const uint GRAN_SAND_TRIS           = 320u;
static const uint GRAN_COARSE_VERTS        = 3840u;
static const uint GRAN_SAND_VERTS          = 960u;
static const uint GRAN_MAX_VERTS_PER_SHAPE = 3840u;
static const uint GRAN_HULL_PTS            = 26u;
static const uint GRAN_HULL_PTS_14         = 14u;
static const uint GRAN_MAX_PLANES          = 24u;
static const uint GRAN_MAX_SCOOPS          = 6u;
static const uint GRAN_BODY_COUNT          = 500u;

static const uint GRAN_DSA_TOPK            = 32u;

static const uint  GRAN_GRID_X             = 12u;
static const uint  GRAN_GRID_Y             = 28u;
static const uint  GRAN_GRID_Z             = 12u;
static const uint  GRAN_GRID_CELLS         = 4032u;
static const uint  GRAN_CELL_CAP           = 36u;

static const float GRAN_BOX_SIZE           = 0.20;
static const float GRAN_BOX_HALF           = 0.10;
static const float GRAN_CELL_SIZE          = 0.02;

static const uint GRAN_SOLVER_EXACT        = 0u;
static const uint GRAN_SOLVER_DSA          = 1u;
static const uint GRAN_SOLVER_MLA          = 2u;
static const uint GRAN_SOLVER_NSA          = 3u;

static const uint GRAN_ABLATION_ONESIDED_TOPK = 1u << 0u;
static const uint GRAN_ABLATION_COUPLED_POSE  = 1u << 1u;
static const uint GRAN_ABLATION_FP16_ACCUM    = 1u << 2u;
static const uint GRAN_ABLATION_ZERO_G        = 1u << 3u;

struct GranShapeSpecGpu {
    uint   seed;
    uint   arch_id;
    uint   is_sand;
    uint   plane_count;

    uint   scoop_count;
    uint   vert_count;
    float  density;
    float  friction_mu;

    float4 zingg_scale;   // xyz = (L, I, S), w = restitution e
    float4 shape_params;  // x = beta, y = scoop_depth, z = micro_rough, w = crease_cos
    float4 color_a;
    float4 color_b;
    float4 extra;         // x = bedding_or_bend, y = vesicle_or_pit, z = wedge_taper, w = edge_wear
};

struct GranRecipeGpu {
    float4 norm_info;        // x = norm_scale, y = unit_vol, z = unit_area, w = sphericity
    float4 inv_inertia_unit; // xyz = 1/I_unit, w = max_r_raw
    float4 taper_axis;
    float4 pad_r0;
    float4 planes[GRAN_MAX_PLANES];
    float4 scoops[GRAN_MAX_SCOOPS];
};

struct GranHullGpu {
    float4 pts[GRAN_HULL_PTS];
};

struct GranMeshVertGpu {
    float4 pos_edge;
    float4 nrm_ao;
};

struct GranBodyGpu {
    float3 pos;
    float  radius;

    float4 quat;

    float3 vel;
    float  inv_mass;

    float3 omega;
    uint   shape_id;

    uint   arch_id;
    uint   is_sand;
    float  contact_load;
    uint   contact_cnt;
};

struct GranTelemGpu {
    uint  total_contacts;
    uint  gg_contacts;
    uint  gs_contacts;
    uint  ss_contacts;

    uint  wall_contacts;
    uint  bodies_in_box;
    uint  solid_vol_mm3_u;
    uint  ke_uj_u;

    uint  max_h_mm_u;
    uint  active_bodies;
    uint  step_counter;
    float sim_time_s;

    float vibe_phase;
    uint  vol_y_moment_u;
    uint  pad1;
    uint  pad2;

    uint  col_h_mm[16];
};

struct GranGenPush {
    uint64_t specs_bda;
    uint64_t recipes_bda;
    uint64_t hulls_bda;
    uint64_t verts_bda;
    uint64_t mla_shapes_bda;
    uint     shape_count;
    uint     pad0;
    uint     pad1;
    uint     pad2;
};

struct GranDemPush {
    uint64_t bodies_in_bda;
    uint64_t bodies_out_bda;
    uint64_t specs_bda;
    uint64_t recipes_bda;
    uint64_t hulls_bda;
    uint64_t grid_cnt_bda;
    uint64_t grid_ids_bda;
    uint64_t telem_bda;
    uint     body_count;
    float    dt_s;
    float    vibe_amp;
    float    vibe_phase;
    uint     final_substep;
    uint     pad0;
};

// ============================================================================
// DeepSeek-Inspired 16-Byte-Aligned GPU BDA Structs (M2)
// ============================================================================

struct GranMlaShapeGpu {
    uint   c_sh_pk[14];      //  56 B: 25 FP16 SH radial coeffs (L <= 4) + delta_34 + r_max_un + ell_z
    uint   arch_flags;       //   4 B: arch_id | (is_sand << 8)
    uint   pad0;             //   4 B: packed FP16 (ell_x, ell_y) unit-space bounding ellipsoid
    float4 zingg_norm;       //  16 B: FP32 (L, I, S, norm_scale)
    float4 inv_I_vol;        //  16 B: FP32 (inv_Ix, inv_Iy, inv_Iz, unit_vol)
    float4 params_q;         //  16 B: FP32 (density, friction_mu, shell_bend, wedge_amt)
    float4 taper_q;          //  16 B: FP32 (taper_x, taper_y, taper_z, round_pad)
    uint   hull_i16_pk[40];  // 160 B: 26 int16 SNORM unit hull vertices (78 int16s packed 2/uint)
};

struct GranMlaAccumGpu {
    int  fx;      //  0..3
    int  fy;      //  4..7
    int  fz;      //  8..11
    int  tx;      // 12..15
    int  ty;      // 16..19
    int  tz;      // 20..23
    uint load_q;  // 24..27
    uint cnt_pk;  // 28..31: c_gg[0..9] | c_gs[10..19] | c_ss[20..29]
    uint pad0;    // 32..35
    uint pad1;    // 36..39
    uint pad2;    // 40..43
    uint pad3;    // 44..47
};

struct GranBodyMlaGpu {
    float3 pos;            // 12 B: UNCOMPRESSED FP32 world position
    uint   rad_q;          //  4 B: 0..19 r20 (4-bit exp + 16-bit mant), 20..23 exp_v, 24..27 exp_w, 28..30 cc, 31 load0
    float4 quat;           // 16 B: UNCOMPRESSED FP32 SE(3) quaternion
    uint   vq0;            //  4 B: 20-bit qvx + low 12-bit qvy
    uint   vq1;            //  4 B: high 8-bit qvy + 20-bit qvz + low 4-bit qwx
    uint   wq0;            //  4 B: high 16-bit qwx + low 16-bit qwy
    uint   meta_q;         //  4 B: 0..3 qwy_hi, 4..23 qwz, 24..29 shape_id, 30 is_sand, 31 load1
};

uint pack_r20_q(float radius) {
    float rc   = clamp(radius, 0.0005, 15.0);
    uint  rb   = asuint(rc) + 0x40u;
    uint  rexp = clamp(int((rb >> 23u) & 0xFFu) - 115, 0, 15);
    uint  rmnt = (rb >> 7u) & 0xFFFFu;
    return rmnt | (rexp << 16u);
}

float unpack_r20_q(uint rad_q) {
    uint rmnt = rad_q & 0xFFFFu;
    uint rexp = ((rad_q >> 16u) & 0xFu) + 115u;
    return asfloat((rexp << 23u) | (rmnt << 7u));
}

float3 mla_pos(GranBodyMlaGpu m)  { return m.pos; }
float4 mla_quat(GranBodyMlaGpu m) { return m.quat; }

struct GranPairEdgeGpu {
    uint   a;
    uint   b;
    uint   flags;
    float  fn_load;
    float3 f_ab;
    float  pad0;
    float3 tau_a;
    float  pad1;
    float3 tau_b;
    float  pad2;
};

struct GranNsaCellCmpGpu {
    float3 com;
    float  mass_sum;
    float3 vel_avg;
    float  stress_pa;
    float  r_eff;
    float  p_cmp;
    uint   count;
    uint   coarse_cnt;
};

struct GranBodyPackedGpu {
    float3 pos;
    float  radius;
    float4 quat;
    uint   axes_i8[3];
    uint   vel_i8;
    uint   orig_id;
    uint   shape_meta;
    uint   zingg_f16_xy;
    uint   zingg_f16_z_ang;
};

struct GranWgReduceGpu {
    float3 f_int;
    float  f_abs_sum;
    float3 tau_int;
    uint   contact_pairs;
};

struct GranDeepSeekUniformsGpu {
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
    uint64_t counters_bda;
    uint64_t wg_reduce_bda;

    uint   body_count;
    uint   coarse_count;
    uint   fine_gx;
    uint   fine_gy;

    uint   fine_gz;
    uint   fine_cells;
    uint   coarse_gx;
    uint   coarse_gy;

    uint   coarse_gz;
    uint   coarse_cells;
    float  fine_cell_m;
    float  coarse_cell_m;

    float  r_max_sand;
    float  r_max_coarse;
    float  dt_s;
    float  vibe_amp;

    float  vibe_phase;
    uint   solver_mode;
    uint   ablation_flags;
    uint   final_substep;

    uint   substeps_frame;
    uint   max_pairs;
    float  fine_origin_x;
    float  fine_origin_z;

    float  coarse_origin_x;
    float  coarse_origin_z;
    float  grid_origin_y;
    uint   pad_u0;
};

struct GranDeepSeekPush {
    uint64_t uniforms_bda;
    uint     pass_arg0;
    uint     pass_arg1;
};

uint64_t ds_bodies_in_bda(GranDeepSeekUniformsGpu *u, GranDeepSeekPush pc) {
    return ((pc.pass_arg0 & 1u) == 0u) ? u->bodies_in_bda : u->bodies_out_bda;
}

uint64_t ds_bodies_out_bda(GranDeepSeekUniformsGpu *u, GranDeepSeekPush pc) {
    return ((pc.pass_arg0 & 1u) == 0u) ? u->bodies_out_bda : u->bodies_in_bda;
}

uint64_t ds_mla_in_bda(GranDeepSeekUniformsGpu *u, GranDeepSeekPush pc) {
    return ((pc.pass_arg0 & 1u) == 0u) ? u->bodies_mla_in_bda : u->bodies_mla_out_bda;
}

uint64_t ds_mla_out_bda(GranDeepSeekUniformsGpu *u, GranDeepSeekPush pc) {
    return ((pc.pass_arg0 & 1u) == 0u) ? u->bodies_mla_out_bda : u->bodies_mla_in_bda;
}

bool ds_is_final(GranDeepSeekPush pc) {
    return (pc.pass_arg0 & 2u) != 0u;
}

uint ds_substeps_frame(GranDeepSeekPush pc) {
    return pc.pass_arg0 >> 16u;
}

float ds_vibe_phase(GranDeepSeekPush pc) {
    return asfloat(pc.pass_arg1);
}

float gran_kn_coeff(float r_max_c, float r_max_s) {
    // Baseline N=500 (r_max_c ~ 0.029 m): exact 0.060 (bit-for-bit preserved).
    // Scaled N=4k..65k (r_max_c ~ 0.0057 m): smoothly ramps to 0.36 for zero-overlap stiff DEM packing.
    float r_ref = max(r_max_c, r_max_s);
    float t     = clamp((0.020 - r_ref) / 0.014, 0.0, 1.0);
    return lerp(0.060, 0.360, t * t * (3.0 - 2.0 * t));
}

float mla_force_scale(float r_max_c, float r_max_s) {
    float r_ref = max(r_max_c, r_max_s);
    float rn    = clamp(r_ref / 0.025, 0.10, 4.0);
    return 1.0e5 / (rn * rn);
}

float mla_torque_scale(float f_scale, float r_max_c, float r_max_s) {
    float r_ref = max(max(r_max_c, r_max_s), 0.002);
    return f_scale / r_ref;
}

// ============================================================================
// FP16 / Int8 Packing Helpers
// ============================================================================

uint pack_f16x2(float a, float b) {
    uint ha = f32tof16(clamp(a, -65000.0, 65000.0)) & 0xFFFFu;
    uint hb = f32tof16(clamp(b, -65000.0, 65000.0)) & 0xFFFFu;
    return ha | (hb << 16u);
}

float2 unpack_f16x2(uint pk) {
    return float2(f16tof32(pk & 0xFFFFu), f16tof32(pk >> 16u));
}

uint pack_i8x4(float3 v, float scale_w) {
    int ix = clamp(int(round(v.x * 127.0)), -127, 127);
    int iy = clamp(int(round(v.y * 127.0)), -127, 127);
    int iz = clamp(int(round(v.z * 127.0)), -127, 127);
    int iw = clamp(int(round(scale_w)),     -127, 127);
    return (uint(ix) & 0xFFu) |
           ((uint(iy) & 0xFFu) << 8u) |
           ((uint(iz) & 0xFFu) << 16u) |
           ((uint(iw) & 0xFFu) << 24u);
}

uint pack_i20_q(float a, float inv_scale) {
    int ia = clamp(int(round(a * inv_scale * 524287.0)), -524287, 524287);
    return uint(ia) & 0xFFFFFu;
}

GranBodyMlaGpu pack_mla_body(float3 pos, float radius, float4 quat,
                             float3 vel, float3 omega, float contact_load,
                             uint shape_id, uint is_sand, uint contact_cnt) {
    float max_v  = max(max(abs(vel.x), abs(vel.y)), max(abs(vel.z), 1.0e-6));
    uint  exp_v  = uint(clamp(int(ceil(log2(max_v))) + 12, 0, 15));
    float inv_sv = exp2(12.0 - float(exp_v));

    float max_w  = max(max(abs(omega.x), abs(omega.y)), max(abs(omega.z), 1.0e-6));
    uint  exp_w  = uint(clamp(int(ceil(log2(max_w))) + 9, 0, 15));
    float inv_sw = exp2(9.0 - float(exp_w));

    uint qvx = pack_i20_q(vel.x, inv_sv);
    uint qvy = pack_i20_q(vel.y, inv_sv);
    uint qvz = pack_i20_q(vel.z, inv_sv);
    uint qwx = pack_i20_q(omega.x, inv_sw);
    uint qwy = pack_i20_q(omega.y, inv_sw);
    uint qwz = pack_i20_q(omega.z, inv_sw);

    uint r20    = pack_r20_q(radius);
    uint load_q = uint(clamp(round(sqrt(max(contact_load, 0.0)) * 0.5), 0.0, 3.0));
    uint cc     = min(contact_cnt, 7u);

    GranBodyMlaGpu bo;
    bo.pos    = pos;
    bo.rad_q  = r20 | (exp_v << 20u) | (exp_w << 24u) | (cc << 28u) | ((load_q & 1u) << 31u);
    bo.quat   = quat;
    bo.vq0    = qvx | ((qvy & 0xFFFu) << 20u);
    bo.vq1    = (qvy >> 12u) | (qvz << 8u) | ((qwx & 0xFu) << 28u);
    bo.wq0    = (qwx >> 4u) | ((qwy & 0xFFFFu) << 16u);
    bo.meta_q = (qwy >> 16u) | (qwz << 4u) | ((shape_id & 0x3Fu) << 24u) |
                ((is_sand & 1u) << 30u) | (((load_q >> 1u) & 1u) << 31u);
    return bo;
}

GranBodyGpu unpack_mla_body(GranBodyMlaGpu m, GranMlaShapeGpu *sh) {
    uint  exp_v = (m.rad_q >> 20u) & 0xFu;
    uint  exp_w = (m.rad_q >> 24u) & 0xFu;
    uint  cc    = (m.rad_q >> 28u) & 7u;
    uint  ld_q  = (m.rad_q >> 31u) | (((m.meta_q >> 31u) & 1u) << 1u);
    uint  sid   = (m.meta_q >> 24u) & 0x3Fu;
    uint  snd   = (m.meta_q >> 30u) & 1u;

    float rad = unpack_r20_q(m.rad_q);
    float sv  = exp2(float(exp_v) - 12.0) / 524287.0;
    float sw  = exp2(float(exp_w) - 9.0)  / 524287.0;
    uint  vy_u = (m.vq0 >> 20u) | ((m.vq1 & 0xFFu) << 12u);
    uint  wx_u = (m.vq1 >> 28u) | ((m.wq0 & 0xFFFFu) << 4u);
    uint  wy_u = (m.wq0 >> 16u) | ((m.meta_q & 0xFu) << 16u);
    uint  wz_u = (m.meta_q >> 4u) & 0xFFFFFu;
    float3 vel = float3(float(int(m.vq0 << 12u) >> 12),
                        float(int(vy_u  << 12u) >> 12),
                        float(int(m.vq1 << 4u)  >> 12)) * sv;
    float3 omg = float3(float(int(wx_u << 12u) >> 12),
                        float(int(wy_u << 12u) >> 12),
                        float(int(wz_u << 12u) >> 12)) * sw;
    float ld_s = float(ld_q) * 2.0;

    float  dens = max(sh->params_q.x, 100.0);
    float  vol  = max(sh->inv_I_vol.w, 0.06) * (rad * rad * rad);

    GranBodyGpu b = (GranBodyGpu)0;
    b.pos          = m.pos;
    b.radius       = rad;
    b.quat         = m.quat;
    b.vel          = vel;
    b.inv_mass     = 1.0 / max(dens * vol, 1.0e-8);
    b.omega        = omg;
    b.shape_id     = sid;
    b.arch_id      = sh->arch_flags & 0xFFu;
    b.is_sand      = snd;
    b.contact_load = ld_s * ld_s;
    b.contact_cnt  = cc;
    return b;
}

// ============================================================================
// Brick-Z-Order 4x4x4 Spatial Indexing (Coherent SIMD16 Neighborhoods)
// ============================================================================

uint morton3d_6bit(uint x, uint y, uint z) {
    // x, y, z in [0..3]: 2 bits each -> 6-bit local Morton code
    uint mx = ((x & 2u) << 2u) | (x & 1u);
    uint my = ((y & 2u) << 3u) | ((y & 1u) << 1u);
    uint mz = ((z & 2u) << 4u) | ((z & 1u) << 2u);
    return mx | my | mz;
}

uint brick_z_cell(int3 c, uint gx, uint gy, uint gz) {
    uint ux = uint(clamp(c.x, 0, int(gx) - 1));
    uint uy = uint(clamp(c.y, 0, int(gy) - 1));
    uint uz = uint(clamp(c.z, 0, int(gz) - 1));
    uint bx = gx >> 2u;
    uint bz = gz >> 2u;
    uint brick_idx = ((uy >> 2u) * bz + (uz >> 2u)) * bx + (ux >> 2u);
    uint local_z   = morton3d_6bit(ux & 3u, uy & 3u, uz & 3u);
    return (brick_idx << 6u) | local_z;
}

int3 pos_to_cell_coord(float3 p, float ox, float oy, float oz, float cell_m, uint gx, uint gy, uint gz) {
    int cx = int(floor((p.x - ox) / cell_m));
    int cy = int(floor((p.y - oy) / cell_m));
    int cz = int(floor((p.z - oz) / cell_m));
    return int3(clamp(cx, 0, int(gx) - 1),
                clamp(cy, 0, int(gy) - 1),
                clamp(cz, 0, int(gz) - 1));
}

// ============================================================================
// Quaternion Math (Exact 6-DOF Rigid-Body Orientation & Rotation)
// ============================================================================

float3 quat_rot(float4 q, float3 v) {
    float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

float3 quat_inv_rot(float4 q, float3 v) {
    float4 qc = float4(-q.xyz, q.w);
    return quat_rot(qc, v);
}

float4 quat_mul(float4 a, float4 b) {
    return float4(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    );
}

float4 quat_integrate(float4 q, float3 omega, float dt) {
    float w_len = length(omega);
    if (w_len < 1.0e-6) {
        return q;
    }
    float  half_a = 0.5 * w_len * dt;
    float3 axis   = omega / w_len;
    float4 dq     = float4(axis * sin(half_a), cos(half_a));
    return normalize(quat_mul(dq, q));
}

// ============================================================================
// GPU PRNG & Canonical Icosahedron + 26-pt / 14-pt Zingg Feature Directions
// ============================================================================

uint pcg_hash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word  = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

uint pcg_next(inout uint s) {
    s = s * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

float rand01(inout uint s) {
    return float(pcg_next(s) & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

float rand_range(inout uint s, float lo, float hi) {
    return lo + (hi - lo) * rand01(s);
}

float3 ico_vertex(uint idx) {
    static const float PHI = 1.61803398875;
    static const float3 k_v[12] = {
        float3(-1.0,  PHI,  0.0), float3( 1.0,  PHI,  0.0), float3(-1.0, -PHI,  0.0), float3( 1.0, -PHI,  0.0),
        float3( 0.0, -1.0,  PHI), float3( 0.0,  1.0,  PHI), float3( 0.0, -1.0, -PHI), float3( 0.0,  1.0, -PHI),
        float3( PHI,  0.0, -1.0), float3( PHI,  0.0,  1.0), float3(-PHI,  0.0, -1.0), float3(-PHI,  0.0,  1.0),
    };
    return normalize(k_v[idx]);
}

uint3 ico_face(uint f) {
    static const uint3 k_f[20] = {
        uint3( 0, 11,  5), uint3( 0,  5,  1), uint3( 0,  1,  7), uint3( 0,  7, 10), uint3( 0, 10, 11),
        uint3( 1,  5,  9), uint3( 5, 11,  4), uint3(11, 10,  2), uint3(10,  7,  6), uint3( 7,  1,  8),
        uint3( 3,  9,  4), uint3( 3,  4,  2), uint3( 3,  2,  6), uint3( 3,  6,  8), uint3( 3,  8,  9),
        uint3( 4,  9,  5), uint3( 2,  4, 11), uint3( 6,  2, 10), uint3( 8,  6,  7), uint3( 9,  8,  1),
    };
    return k_f[f];
}

float3 hull_dir_26(uint k) {
    static const float3 k_dirs[26] = {
        float3( 1, 0, 0), float3(-1, 0, 0),
        float3( 0, 1, 0), float3( 0,-1, 0),
        float3( 0, 0, 1), float3( 0, 0,-1),
        float3( 1, 1, 0), float3( 1,-1, 0), float3(-1, 1, 0), float3(-1,-1, 0),
        float3( 1, 0, 1), float3( 1, 0,-1), float3(-1, 0, 1), float3(-1, 0,-1),
        float3( 0, 1, 1), float3( 0, 1,-1), float3( 0,-1, 1), float3( 0,-1,-1),
        float3( 1, 1, 1), float3( 1, 1,-1), float3( 1,-1, 1), float3( 1,-1,-1),
        float3(-1, 1, 1), float3(-1, 1,-1), float3(-1,-1, 1), float3(-1,-1,-1),
    };
    return normalize(k_dirs[k]);
}

uint hull_idx_14(uint k) {
    // 6 principal Zingg faces (0..5) + 8 octant 3D corners (18..25)
    return (k < 6u) ? k : (k + 12u);
}

float3 ico_subdiv_dir(uint face_idx, uint subdiv, uint r, uint c) {
    uint3  fi = ico_face(face_idx);
    float3 A  = ico_vertex(fi.x);
    float3 B  = ico_vertex(fi.y);
    float3 C  = ico_vertex(fi.z);
    return normalize(A * float(subdiv - r) + B * float(r - c) + C * float(c));
}

// ============================================================================
// Unified Fast Polyhedral Radius + Analytical Gradient + Exact Covariant SDF!
// ============================================================================

struct PolyRadiusRes {
    float  r;
    float3 n_unscaled;
    float  edge_wear;
    float  cavity_ao;
};

PolyRadiusRes eval_poly_radius(GranShapeSpecGpu *sp, GranRecipeGpu *rc, float3 u) {
    uint  pcnt = min(sp->plane_count, GRAN_MAX_PLANES);
    float beta = max(sp->shape_params.x, 4.0);

    float q_max1 = -1.0e9;
    float q_max2 = -1.0e9;
    [loop]
    for (uint k = 0u; k < pcnt; ++k) {
        float4 pl = rc->planes[k];
        float  q  = max(dot(u, pl.xyz), 0.0) / max(pl.w, 0.15);
        if (q > q_max1) {
            q_max2 = q_max1;
            q_max1 = q;
        } else if (q > q_max2) {
            q_max2 = q;
        }
    }

    float  lse_sum = 0.0;
    float3 n_acc   = float3(0.0);
    [loop]
    for (uint k = 0u; k < pcnt; ++k) {
        float4 pl  = rc->planes[k];
        float  d_u = dot(u, pl.xyz);
        float  q   = max(d_u, 0.0) / max(pl.w, 0.15);
        float  ex  = beta * (q - q_max1);
        if (ex > -24.0) {
            float w = exp(ex);
            lse_sum += w;
            if (d_u > 0.0) {
                n_acc += (w / max(pl.w, 0.15)) * pl.xyz;
            }
        }
    }
    float inv_r = q_max1 + log(max(lse_sum, 1.0)) / beta;
    float r     = 1.0 / max(inv_r, 0.25);

    float gap       = max(q_max1 - q_max2, 0.0) / max(q_max1, 0.1);
    float edge_wear = exp(-16.0 * gap) * sp->extra.w;
    float cavity_ao = 1.0;

    uint  scnt        = min(sp->scoop_count, GRAN_MAX_SCOOPS);
    float scoop_depth = sp->shape_params.y;
    uint  sd          = sp->seed;
    float seed_f      = float(sd & 255u) * 0.37;
    if (scnt > 0u && scoop_depth > 0.001) {
        float r_poly = r;
        [loop]
        for (uint m = 0u; m < scnt; ++m) {
            float4 sc    = rc->scoops[m];
            float  chord = length(u - sc.xyz);
            float  mf    = float(m) * 2.17 + seed_f;
            float  warp  = 0.13 * sin(u.x * 7.3 + mf) * cos(u.y * 6.7 - mf);
            float  ww    = sc.w * (1.0 + warp);
            if (chord < ww) {
                float t    = 1.0 - (chord / max(ww, 0.08));
                float prof = t * t * (3.0 - 2.0 * t);
                r         -= r_poly * scoop_depth * prof;
                cavity_ao *= saturate(1.0 - prof * 0.38);
                edge_wear  = max(edge_wear, smoothstep(0.0, 0.16, t) * smoothstep(0.36, 0.12, t) * sp->extra.w * 0.80);
            }
        }
    }

    float micro = sp->shape_params.z;
    if (micro > 0.001) {
        float m_w = sin(u.x * 11.3 + seed_f) * cos(u.y * 10.7 - seed_f) * sin(u.z * 12.1 + seed_f * 0.5);
        r += micro * m_w;
        cavity_ao *= saturate(1.0 - 0.16 * saturate(-m_w));
    }
    if (sp->extra.y > 0.001) {
        float v1 = sin(u.x * 19.0 + seed_f) * sin(u.y * 21.0 - seed_f) * sin(u.z * 17.0 + seed_f);
        float pit = smoothstep(0.35, 0.92, v1);
        r -= sp->extra.y * pit;
        cavity_ao *= saturate(1.0 - pit * 0.55);
    }

    float n_len = length(n_acc);
    PolyRadiusRes out_p;
    out_p.r          = max(r, 0.18);
    out_p.n_unscaled = (n_len > 1.0e-5) ? (n_acc / n_len) : u;
    out_p.edge_wear  = saturate(edge_wear);
    out_p.cavity_ao  = clamp(cavity_ao, 0.30, 1.0);
    return out_p;
}

struct GranSurfacePt {
    float3 pos_raw;
    float  edge_wear;
    float  cavity_ao;
};

GranSurfacePt eval_gran_surface_raw(GranShapeSpecGpu *sp, GranRecipeGpu *rc, float3 u) {
    PolyRadiusRes pr = eval_poly_radius(sp, rc, u);
    float3 p = u * pr.r;

    float wedge = sp->extra.z;
    if (abs(wedge) > 0.001) {
        float along = dot(u, rc->taper_axis.xyz);
        float tfac  = clamp(1.0 + wedge * along, 0.20, 1.48);
        p.y *= tfac;
        p.z *= lerp(1.0, tfac, 0.45);
    }

    p *= sp->zingg_scale.xyz;

    if (sp->arch_id == 17u && abs(sp->extra.x) > 0.001) {
        float r2 = p.x * p.x + 0.52 * p.z * p.z;
        p.y += sp->extra.x * (r2 - 0.28);
    } else if (sp->extra.x > 0.001) {
        float side = saturate(1.15 - abs(u.y) * 1.15);
        p += u * (sp->extra.x * sin(p.y * 32.0 + float(sp->seed & 63u)) * side);
    }

    GranSurfacePt res;
    res.pos_raw   = p;
    res.edge_wear = pr.edge_wear;
    res.cavity_ao = pr.cavity_ao;
    return res;
}

PolyRadiusRes eval_poly_radius_val(GranShapeSpecGpu sp, GranRecipeGpu rc, float3 u) {
    uint  pcnt = min(sp.plane_count, GRAN_MAX_PLANES);
    float beta = max(sp.shape_params.x, 4.0);

    float q_max1 = -1.0e9;
    float q_max2 = -1.0e9;
    [loop]
    for (uint k = 0u; k < pcnt; ++k) {
        float4 pl = rc.planes[k];
        float  q  = max(dot(u, pl.xyz), 0.0) / max(pl.w, 0.15);
        if (q > q_max1) {
            q_max2 = q_max1;
            q_max1 = q;
        } else if (q > q_max2) {
            q_max2 = q;
        }
    }

    float  lse_sum = 0.0;
    float3 n_acc   = float3(0.0);
    [loop]
    for (uint k = 0u; k < pcnt; ++k) {
        float4 pl  = rc.planes[k];
        float  d_u = dot(u, pl.xyz);
        float  q   = max(d_u, 0.0) / max(pl.w, 0.15);
        float  ex  = beta * (q - q_max1);
        if (ex > -24.0) {
            float w = exp(ex);
            lse_sum += w;
            if (d_u > 0.0) {
                n_acc += (w / max(pl.w, 0.15)) * pl.xyz;
            }
        }
    }
    float inv_r = q_max1 + log(max(lse_sum, 1.0)) / beta;
    float r     = 1.0 / max(inv_r, 0.25);

    float gap       = max(q_max1 - q_max2, 0.0) / max(q_max1, 0.1);
    float edge_wear = exp(-16.0 * gap) * sp.extra.w;
    float cavity_ao = 1.0;

    uint  scnt        = min(sp.scoop_count, GRAN_MAX_SCOOPS);
    float scoop_depth = sp.shape_params.y;
    uint  sd          = sp.seed;
    float seed_f      = float(sd & 255u) * 0.37;
    if (scnt > 0u && scoop_depth > 0.001) {
        float r_poly = r;
        [loop]
        for (uint m = 0u; m < scnt; ++m) {
            float4 sc    = rc.scoops[m];
            float  chord = length(u - sc.xyz);
            float  mf    = float(m) * 2.17 + seed_f;
            float  warp  = 0.13 * sin(u.x * 7.3 + mf) * cos(u.y * 6.7 - mf);
            float  ww    = sc.w * (1.0 + warp);
            if (chord < ww) {
                float t    = 1.0 - (chord / max(ww, 0.08));
                float prof = t * t * (3.0 - 2.0 * t);
                r         -= r_poly * scoop_depth * prof;
                cavity_ao *= saturate(1.0 - prof * 0.38);
                edge_wear  = max(edge_wear, smoothstep(0.0, 0.16, t) * smoothstep(0.36, 0.12, t) * sp.extra.w * 0.80);
            }
        }
    }

    float micro = sp.shape_params.z;
    if (micro > 0.001) {
        float m_w = sin(u.x * 11.3 + seed_f) * cos(u.y * 10.7 - seed_f) * sin(u.z * 12.1 + seed_f * 0.5);
        r += micro * m_w;
        cavity_ao *= saturate(1.0 - 0.16 * saturate(-m_w));
    }
    if (sp.extra.y > 0.001) {
        float v1 = sin(u.x * 19.0 + seed_f) * sin(u.y * 21.0 - seed_f) * sin(u.z * 17.0 + seed_f);
        float pit = smoothstep(0.35, 0.92, v1);
        r -= sp.extra.y * pit;
        cavity_ao *= saturate(1.0 - pit * 0.55);
    }

    float n_len = length(n_acc);
    PolyRadiusRes out_p;
    out_p.r          = max(r, 0.18);
    out_p.n_unscaled = (n_len > 1.0e-5) ? (n_acc / n_len) : u;
    out_p.edge_wear  = saturate(edge_wear);
    out_p.cavity_ao  = clamp(cavity_ao, 0.30, 1.0);
    return out_p;
}

GranSurfacePt eval_gran_surface_raw_val(GranShapeSpecGpu sp, GranRecipeGpu rc, float3 u) {
    PolyRadiusRes pr = eval_poly_radius_val(sp, rc, u);
    float3 p = u * pr.r;

    float wedge = sp.extra.z;
    if (abs(wedge) > 0.001) {
        float along = dot(u, rc.taper_axis.xyz);
        float tfac  = clamp(1.0 + wedge * along, 0.20, 1.48);
        p.y *= tfac;
        p.z *= lerp(1.0, tfac, 0.45);
    }

    p *= sp.zingg_scale.xyz;

    if (sp.arch_id == 17u && abs(sp.extra.x) > 0.001) {
        float r2 = p.x * p.x + 0.52 * p.z * p.z;
        p.y += sp.extra.x * (r2 - 0.28);
    } else if (sp.extra.x > 0.001) {
        float side = saturate(1.15 - abs(u.y) * 1.15);
        p += u * (sp.extra.x * sin(p.y * 32.0 + float(sp.seed & 63u)) * side);
    }

    GranSurfacePt res;
    res.pos_raw   = p;
    res.edge_wear = pr.edge_wear;
    res.cavity_ao = pr.cavity_ao;
    return res;
}

struct GranSdfRes {
    float  sd_unit;
    float3 n_local;
};

GranSdfRes eval_gran_sdf_unit(GranShapeSpecGpu *sp, GranRecipeGpu *rc, float3 p_unit) {
    GranSdfRes out_s;
    out_s.sd_unit = 1.0;
    out_s.n_local = float3(0.0, 1.0, 0.0);

    if (dot(p_unit, p_unit) > 1.04) {
        return out_s;
    }

    float norm_s = max(rc->norm_info.x, 0.05);
    float3 p_raw = p_unit / norm_s;

    bool is_shell = (sp->arch_id == 17u && abs(sp->extra.x) > 0.001);
    float bend_dx = 0.0, bend_dz = 0.0;
    if (is_shell) {
        float r2 = p_raw.x * p_raw.x + 0.52 * p_raw.z * p_raw.z;
        bend_dx  = 2.0 * sp->extra.x * p_raw.x;
        bend_dz  = 1.04 * sp->extra.x * p_raw.z;
        p_raw.y -= sp->extra.x * (r2 - 0.28);
    }

    float3 zs   = max(sp->zingg_scale.xyz, float3(0.10));
    float3 p_un = p_raw / zs;

    float wedge = sp->extra.z;
    float tfac  = 1.0;
    if (abs(wedge) > 0.001) {
        float3 u_est = normalize(p_un + float3(1.0e-5, 0.0, 0.0));
        tfac = clamp(1.0 + wedge * dot(u_est, rc->taper_axis.xyz), 0.20, 1.48);
        p_un.y /= tfac;
        p_un.z /= lerp(1.0, tfac, 0.45);
    }

    uint  pcnt = min(sp->plane_count, GRAN_MAX_PLANES);
    float beta = max(sp->shape_params.x, 4.0);
    float round_pad = (beta < 25.0) ? (0.48 / beta) : 0.0;

    float  sd_max = -1.0e9;
    float3 n_best = float3(0.0, 1.0, 0.0);
    [loop]
    for (uint k = 0u; k < pcnt; ++k) {
        float4 pl  = rc->planes[k];
        float  d_k = dot(p_un, pl.xyz) - (pl.w - round_pad);
        if (d_k > sd_max) {
            sd_max = d_k;
            n_best = pl.xyz;
        }
    }
    if (sd_max >= 0.0) {
        return out_s;
    }

    float3 eff_s = zs * float3(1.0, tfac, lerp(1.0, tfac, 0.45));
    float3 n_raw = n_best / eff_s;
    if (is_shell) {
        n_raw = float3(n_raw.x - bend_dx * n_raw.y, n_raw.y, n_raw.z - bend_dz * n_raw.y);
    }
    float n_len = max(length(n_raw), 1.0e-5);
    out_s.sd_unit = (sd_max * norm_s) / n_len;
    out_s.n_local = n_raw / n_len;
    return out_s;
}

// ============================================================================
// MLA-Shape: Degree-4 Orthonormal Real Spherical Harmonics Basis & SDF
// ============================================================================

void eval_sh_l4_basis(float3 u, out float Y[25]) {
    float x = u.x, y = u.y, z = u.z;
    float x2 = x * x, y2 = y * y, z2 = z * z;

    // l = 0
    Y[0] = 0.2820947918;

    // l = 1
    Y[1] = 0.4886025119 * y;
    Y[2] = 0.4886025119 * z;
    Y[3] = 0.4886025119 * x;

    // l = 2
    Y[4] = 1.0925484306 * x * y;
    Y[5] = 1.0925484306 * y * z;
    Y[6] = 0.3153915653 * (2.0 * z2 - x2 - y2);
    Y[7] = 1.0925484306 * x * z;
    Y[8] = 0.5462742153 * (x2 - y2);

    // l = 3
    Y[9]  = 0.5900435899 * y * (3.0 * x2 - y2);
    Y[10] = 2.8906114426 * x * y * z;
    Y[11] = 0.4570457995 * y * (5.0 * z2 - 1.0);
    Y[12] = 0.3731763326 * z * (5.0 * z2 - 3.0);
    Y[13] = 0.4570457995 * x * (5.0 * z2 - 1.0);
    Y[14] = 1.4453057213 * z * (x2 - y2);
    Y[15] = 0.5900435899 * x * (x2 - 3.0 * y2);

    // l = 4
    Y[16] = 2.5033429418 * x * y * (x2 - y2);
    Y[17] = 1.7701307698 * z * y * (3.0 * x2 - y2);
    Y[18] = 0.9461746958 * x * y * (7.0 * z2 - 1.0);
    Y[19] = 0.6690465436 * y * z * (7.0 * z2 - 3.0);
    Y[20] = 0.1057855469 * (35.0 * z2 * z2 - 30.0 * z2 + 3.0);
    Y[21] = 0.6690465436 * x * z * (7.0 * z2 - 3.0);
    Y[22] = 0.4730873479 * (x2 - y2) * (7.0 * z2 - 1.0);
    Y[23] = 1.7701307698 * z * x * (x2 - 3.0 * y2);
    Y[24] = 0.6258357354 * (x2 * x2 - 6.0 * x2 * y2 + y2 * y2);
}

float eval_mla_sh_radius(GranMlaShapeGpu *sh, float3 u) {
    float x = u.x, y = u.y, z = u.z;
    float x2 = x * x, y2 = y * y, z2 = z * z;
    float2 p;

    p = unpack_f16x2(sh->c_sh_pk[0]);
    float r = p.x * 0.2820947918 + p.y * (0.4886025119 * y);

    p = unpack_f16x2(sh->c_sh_pk[1]);
    r += p.x * (0.4886025119 * z) + p.y * (0.4886025119 * x);

    p = unpack_f16x2(sh->c_sh_pk[2]);
    r += p.x * (1.0925484306 * x * y) + p.y * (1.0925484306 * y * z);

    p = unpack_f16x2(sh->c_sh_pk[3]);
    r += p.x * (0.3153915653 * (2.0 * z2 - x2 - y2)) + p.y * (1.0925484306 * x * z);

    p = unpack_f16x2(sh->c_sh_pk[4]);
    r += p.x * (0.5462742153 * (x2 - y2)) + p.y * (0.5900435899 * y * (3.0 * x2 - y2));

    p = unpack_f16x2(sh->c_sh_pk[5]);
    r += p.x * (2.8906114426 * x * y * z) + p.y * (0.4570457995 * y * (5.0 * z2 - 1.0));

    p = unpack_f16x2(sh->c_sh_pk[6]);
    r += p.x * (0.3731763326 * z * (5.0 * z2 - 3.0)) + p.y * (0.4570457995 * x * (5.0 * z2 - 1.0));

    p = unpack_f16x2(sh->c_sh_pk[7]);
    r += p.x * (1.4453057213 * z * (x2 - y2)) + p.y * (0.5900435899 * x * (x2 - 3.0 * y2));

    p = unpack_f16x2(sh->c_sh_pk[8]);
    r += p.x * (2.5033429418 * x * y * (x2 - y2)) + p.y * (1.7701307698 * z * y * (3.0 * x2 - y2));

    p = unpack_f16x2(sh->c_sh_pk[9]);
    r += p.x * (0.9461746958 * x * y * (7.0 * z2 - 1.0)) + p.y * (0.6690465436 * y * z * (7.0 * z2 - 3.0));

    p = unpack_f16x2(sh->c_sh_pk[10]);
    r += p.x * (0.1057855469 * (35.0 * z2 * z2 - 30.0 * z2 + 3.0)) + p.y * (0.6690465436 * x * z * (7.0 * z2 - 3.0));

    p = unpack_f16x2(sh->c_sh_pk[11]);
    r += p.x * (0.4730873479 * (x2 - y2) * (7.0 * z2 - 1.0)) + p.y * (1.7701307698 * z * x * (x2 - 3.0 * y2));

    float c24 = f16tof32(sh->c_sh_pk[12] & 0xFFFFu);
    r += c24 * (0.6258357354 * (x2 * x2 - 6.0 * x2 * y2 + y2 * y2));
    return max(r, 0.18);
}

float3 eval_mla_sh_grad(GranMlaShapeGpu *sh, float3 u) {
    float x = u.x, y = u.y, z = u.z;
    float x2 = x * x, y2 = y * y, z2 = z * z;
    float x3 = x2 * x, y3 = y2 * y, z3 = z2 * z;

    float2 p0  = unpack_f16x2(sh->c_sh_pk[0]);
    float2 p1  = unpack_f16x2(sh->c_sh_pk[1]);
    float2 p2  = unpack_f16x2(sh->c_sh_pk[2]);
    float2 p3  = unpack_f16x2(sh->c_sh_pk[3]);
    float2 p4  = unpack_f16x2(sh->c_sh_pk[4]);
    float2 p5  = unpack_f16x2(sh->c_sh_pk[5]);
    float2 p6  = unpack_f16x2(sh->c_sh_pk[6]);
    float2 p7  = unpack_f16x2(sh->c_sh_pk[7]);
    float2 p8  = unpack_f16x2(sh->c_sh_pk[8]);
    float2 p9  = unpack_f16x2(sh->c_sh_pk[9]);
    float2 p10 = unpack_f16x2(sh->c_sh_pk[10]);
    float2 p11 = unpack_f16x2(sh->c_sh_pk[11]);
    float  c24 = f16tof32(sh->c_sh_pk[12] & 0xFFFFu);

    float3 g = float3(0.0);
    g.x += p1.y * 0.4886025119;
    g.y += p0.y * 0.4886025119;
    g.z += p1.x * 0.4886025119;

    g.x += p2.x * (1.0925484306 * y) - p3.x * (0.6307831305 * x) + p3.y * (1.0925484306 * z) + p4.x * (1.0925484306 * x);
    g.y += p2.x * (1.0925484306 * x) + p2.y * (1.0925484306 * z) - p3.x * (0.6307831305 * y) - p4.x * (1.0925484306 * y);
    g.z += p2.y * (1.0925484306 * y) + p3.x * (1.2615662610 * z) + p3.y * (1.0925484306 * x);

    g.x += p4.y * (3.5402615394 * x * y) +
           p5.x * (2.8906114426 * y * z) +
           p6.y * (0.4570457995 * (5.0 * z2 - 1.0)) +
           p7.x * (2.8906114426 * x * z) +
           p7.y * (1.7701307698 * (x2 - y2));
    g.y += p4.y * (1.7701307698 * (x2 - y2)) +
           p5.x * (2.8906114426 * x * z) +
           p5.y * (0.4570457995 * (5.0 * z2 - 1.0)) -
           p7.x * (2.8906114426 * y * z) -
           p7.y * (3.5402615394 * x * y);
    g.z += p5.x * (2.8906114426 * x * y) +
           p5.y * (4.5704579948 * y * z) +
           p6.x * (1.1195289978 * (5.0 * z2 - 1.0)) +
           p6.y * (4.5704579948 * x * z) +
           p7.x * (1.4453057213 * (x2 - y2));

    g.x += p8.x  * (2.5033429418 * y * (3.0 * x2 - y2)) +
           p8.y  * (10.6207846188 * x * y * z) +
           p9.x  * (0.9461746958 * y * (7.0 * z2 - 1.0)) +
           p10.y * (0.6690465436 * z * (7.0 * z2 - 3.0)) +
           p11.x * (0.9461746958 * x * (7.0 * z2 - 1.0)) +
           p11.y * (5.3103923093 * z * (x2 - y2)) +
           c24   * (2.5033429418 * (x3 - 3.0 * x * y2));
    g.y += p8.x  * (2.5033429418 * x * (x2 - 3.0 * y2)) +
           p8.y  * (5.3103923093 * z * (x2 - y2)) +
           p9.x  * (0.9461746958 * x * (7.0 * z2 - 1.0)) +
           p9.y  * (0.6690465436 * z * (7.0 * z2 - 3.0)) -
           p11.x * (0.9461746958 * y * (7.0 * z2 - 1.0)) -
           p11.y * (10.6207846188 * x * y * z) +
           c24   * (2.5033429418 * (y3 - 3.0 * x2 * y));
    g.z += p8.y  * (1.7701307698 * y * (3.0 * x2 - y2)) +
           p9.x  * (13.2464457410 * x * y * z) +
           p9.y  * (0.6690465436 * y * (21.0 * z2 - 3.0)) +
           p10.x * (0.1057855469 * (140.0 * z3 - 60.0 * z)) +
           p10.y * (0.6690465436 * x * (21.0 * z2 - 3.0)) +
           p11.x * (6.6232228705 * z * (x2 - y2)) +
           p11.y * (1.7701307698 * x * (x2 - 3.0 * y2));
    return g;
}

float3 eval_mla_hull_pt(GranMlaShapeGpu *sh, uint k) {
    uint b0 = 3u * k;
    uint w0 = sh->hull_i16_pk[b0 >> 1u];
    uint w1 = sh->hull_i16_pk[(b0 >> 1u) + 1u];
    int  ix, iy, iz;
    if ((b0 & 1u) == 0u) {
        ix = int(w0 << 16u) >> 16;
        iy = int(w0) >> 16;
        iz = int(w1 << 16u) >> 16;
    } else {
        ix = int(w0) >> 16;
        iy = int(w1 << 16u) >> 16;
        iz = int(w1) >> 16;
    }
    return float3(float(ix), float(iy), float(iz)) * (1.0 / 32767.0);
}

GranSdfRes eval_mla_sdf_unit(GranMlaShapeGpu *sh, float3 p_unit) {
    GranSdfRes out_s;
    out_s.sd_unit = 1.0;
    out_s.n_local = float3(0.0, 1.0, 0.0);

    if (dot(p_unit, p_unit) > 1.04) {
        return out_s;
    }

    float norm_s = max(sh->zingg_norm.w, 0.05);
    float3 p_raw = p_unit / norm_s;

    uint arch_id  = sh->arch_flags & 0xFFu;
    bool is_shell = (arch_id == 17u && abs(sh->params_q.z) > 0.001);
    float bend_dx = 0.0, bend_dz = 0.0;
    if (is_shell) {
        float r2 = p_raw.x * p_raw.x + 0.52 * p_raw.z * p_raw.z;
        bend_dx  = 2.0 * sh->params_q.z * p_raw.x;
        bend_dz  = 1.04 * sh->params_q.z * p_raw.z;
        p_raw.y -= sh->params_q.z * (r2 - 0.28);
    }

    float3 zs   = max(sh->zingg_norm.xyz, float3(0.10));
    float3 p_un = p_raw / zs;

    float wedge = sh->params_q.w;
    float tfac  = 1.0;
    if (abs(wedge) > 0.001) {
        float3 taper_ax = sh->taper_q.xyz;
        float3 u_est    = normalize(p_un + float3(1.0e-5, 0.0, 0.0));
        tfac = clamp(1.0 + wedge * dot(u_est, taper_ax), 0.20, 1.48);
        p_un.y /= tfac;
        p_un.z /= lerp(1.0, tfac, 0.45);
    }

    float rho_sq   = dot(p_un, p_un);
    float r_max_un = f16tof32(sh->c_sh_pk[13] & 0xFFFFu);
    if (r_max_un > 0.1 && rho_sq >= r_max_un * r_max_un) {
        return out_s;
    }

    float  rho = sqrt(rho_sq);
    float3 u   = (rho > 1.0e-5) ? (p_un / rho) : float3(0.0, 1.0, 0.0);

    float r_surf = eval_mla_sh_radius(sh, u);
    float sd_rad = rho - r_surf;
    if (sd_rad >= 0.0) {
        return out_s;
    }

    float3 grad_u   = eval_mla_sh_grad(sh, u);
    float3 grad_tan = grad_u - dot(u, grad_u) * u;
    float3 n_un     = u - grad_tan / max(r_surf, 0.18);
    float  nun_len  = max(length(n_un), 0.25);
    float  sd_poly  = sd_rad / nun_len;
    float3 n_best   = n_un / nun_len;

    float3 eff_s = zs * float3(1.0, tfac, lerp(1.0, tfac, 0.45));
    float3 n_raw = n_best / eff_s;
    if (is_shell) {
        n_raw = float3(n_raw.x - bend_dx * n_raw.y, n_raw.y, n_raw.z - bend_dz * n_raw.y);
    }
    float n_len = max(length(n_raw), 1.0e-5);
    out_s.sd_unit = (sd_poly * norm_s) / n_len;
    out_s.n_local = n_raw / n_len;
    return out_s;
}

GranSdfRes eval_mla_sdf_fast(GranMlaShapeGpu *sh, float3 p_unit) {
    GranSdfRes out_s;
    out_s.sd_unit = 1.0;
    out_s.n_local = float3(0.0, 1.0, 0.0);

    float2 exy  = unpack_f16x2(sh->pad0);
    float2 r_ez = unpack_f16x2(sh->c_sh_pk[13]);
    float3 pe   = p_unit / max(float3(exy.x, exy.y, r_ez.y), float3(0.05));
    if (dot(pe, pe) > 1.0) {
        return out_s;
    }

    float norm_s = max(sh->zingg_norm.w, 0.05);
    float3 p_raw = p_unit / norm_s;

    uint arch_id  = sh->arch_flags & 0xFFu;
    bool is_shell = (arch_id == 17u && abs(sh->params_q.z) > 0.001);
    float bend_dx = 0.0, bend_dz = 0.0;
    if (is_shell) {
        float r2 = p_raw.x * p_raw.x + 0.52 * p_raw.z * p_raw.z;
        bend_dx  = 2.0 * sh->params_q.z * p_raw.x;
        bend_dz  = 1.04 * sh->params_q.z * p_raw.z;
        p_raw.y -= sh->params_q.z * (r2 - 0.28);
    }

    float3 zs   = max(sh->zingg_norm.xyz, float3(0.10));
    float3 p_un = p_raw / zs;

    float wedge = sh->params_q.w;
    float tfac  = 1.0;
    if (abs(wedge) > 0.001) {
        float3 taper_ax = sh->taper_q.xyz;
        float3 u_est    = normalize(p_un + float3(1.0e-5, 0.0, 0.0));
        tfac = clamp(1.0 + wedge * dot(u_est, taper_ax), 0.20, 1.48);
        p_un.y /= tfac;
        p_un.z /= lerp(1.0, tfac, 0.45);
    }

    float rho_sq = dot(p_un, p_un);
    if (r_ez.x > 0.1 && rho_sq >= r_ez.x * r_ez.x) {
        return out_s;
    }

    float  rho = sqrt(rho_sq);
    float3 u   = (rho > 1.0e-5) ? (p_un / rho) : float3(0.0, 1.0, 0.0);
    float  x = u.x, y = u.y, z = u.z;
    float  x2 = x * x, y2 = y * y, z2 = z * z;

    // Stage 1: L <= 2 SH pre-rejection using Unsöld bound delta_34 (p12.y)
    float2 p0  = unpack_f16x2(sh->c_sh_pk[0]);
    float2 p1  = unpack_f16x2(sh->c_sh_pk[1]);
    float2 p2  = unpack_f16x2(sh->c_sh_pk[2]);
    float2 p3  = unpack_f16x2(sh->c_sh_pk[3]);
    float2 p4  = unpack_f16x2(sh->c_sh_pk[4]);
    float2 p12 = unpack_f16x2(sh->c_sh_pk[12]);

    float r_l2 = p0.x * 0.2820947918 + p0.y * (0.4886025119 * y) +
                 p1.x * (0.4886025119 * z) + p1.y * (0.4886025119 * x) +
                 p2.x * (1.0925484306 * x * y) + p2.y * (1.0925484306 * y * z) +
                 p3.x * (0.3153915653 * (2.0 * z2 - x2 - y2)) + p3.y * (1.0925484306 * x * z) +
                 p4.x * (0.5462742153 * (x2 - y2));

    if (rho >= max(r_l2 + p12.y, 0.18)) {
        return out_s;
    }

    // Stage 2: L = 3, 4 SH terms
    float2 p5  = unpack_f16x2(sh->c_sh_pk[5]);
    float2 p6  = unpack_f16x2(sh->c_sh_pk[6]);
    float2 p7  = unpack_f16x2(sh->c_sh_pk[7]);
    float2 p8  = unpack_f16x2(sh->c_sh_pk[8]);
    float2 p9  = unpack_f16x2(sh->c_sh_pk[9]);
    float2 p10 = unpack_f16x2(sh->c_sh_pk[10]);
    float2 p11 = unpack_f16x2(sh->c_sh_pk[11]);

    float r_34 = p4.y  * (0.5900435899 * y * (3.0 * x2 - y2)) +
                 p5.x  * (2.8906114426 * x * y * z) + p5.y * (0.4570457995 * y * (5.0 * z2 - 1.0)) +
                 p6.x  * (0.3731763326 * z * (5.0 * z2 - 3.0)) + p6.y * (0.4570457995 * x * (5.0 * z2 - 1.0)) +
                 p7.x  * (1.4453057213 * z * (x2 - y2)) + p7.y * (0.5900435899 * x * (x2 - 3.0 * y2)) +
                 p8.x  * (2.5033429418 * x * y * (x2 - y2)) + p8.y * (1.7701307698 * z * y * (3.0 * x2 - y2)) +
                 p9.x  * (0.9461746958 * x * y * (7.0 * z2 - 1.0)) + p9.y * (0.6690465436 * y * z * (7.0 * z2 - 3.0)) +
                 p10.x * (0.1057855469 * (35.0 * z2 * z2 - 30.0 * z2 + 3.0)) + p10.y * (0.6690465436 * x * z * (7.0 * z2 - 3.0)) +
                 p11.x * (0.4730873479 * (x2 - y2) * (7.0 * z2 - 1.0)) + p11.y * (1.7701307698 * z * x * (x2 - 3.0 * y2)) +
                 p12.x * (0.6258357354 * (x2 * x2 - 6.0 * x2 * y2 + y2 * y2));

    float r_surf = max(r_l2 + r_34, 0.18);
    float sd_rad = rho - r_surf;
    if (sd_rad >= 0.0) {
        return out_s;
    }

    // Stage 3: Inline analytical SH gradient reusing p0..p12.x in registers
    float x3 = x2 * x, y3 = y2 * y, z3 = z2 * z;
    float c24 = p12.x;
    float3 grad_u = float3(0.0);
    grad_u.x += p1.y * 0.4886025119;
    grad_u.y += p0.y * 0.4886025119;
    grad_u.z += p1.x * 0.4886025119;

    grad_u.x += p2.x * (1.0925484306 * y) - p3.x * (0.6307831305 * x) + p3.y * (1.0925484306 * z) + p4.x * (1.0925484306 * x);
    grad_u.y += p2.x * (1.0925484306 * x) + p2.y * (1.0925484306 * z) - p3.x * (0.6307831305 * y) - p4.x * (1.0925484306 * y);
    grad_u.z += p2.y * (1.0925484306 * y) + p3.x * (1.2615662610 * z) + p3.y * (1.0925484306 * x);

    grad_u.x += p4.y * (3.5402615394 * x * y) +
                p5.x * (2.8906114426 * y * z) +
                p6.y * (0.4570457995 * (5.0 * z2 - 1.0)) +
                p7.x * (2.8906114426 * x * z) +
                p7.y * (1.7701307698 * (x2 - y2));
    grad_u.y += p4.y * (1.7701307698 * (x2 - y2)) +
                p5.x * (2.8906114426 * x * z) +
                p5.y * (0.4570457995 * (5.0 * z2 - 1.0)) -
                p7.x * (2.8906114426 * y * z) -
                p7.y * (3.5402615394 * x * y);
    grad_u.z += p5.x * (2.8906114426 * x * y) +
                p5.y * (4.5704579948 * y * z) +
                p6.x * (1.1195289978 * (5.0 * z2 - 1.0)) +
                p6.y * (4.5704579948 * x * z) +
                p7.x * (1.4453057213 * (x2 - y2));

    grad_u.x += p8.x  * (2.5033429418 * y * (3.0 * x2 - y2)) +
                p8.y  * (10.6207846188 * x * y * z) +
                p9.x  * (0.9461746958 * y * (7.0 * z2 - 1.0)) +
                p10.y * (0.6690465436 * z * (7.0 * z2 - 3.0)) +
                p11.x * (0.9461746958 * x * (7.0 * z2 - 1.0)) +
                p11.y * (5.3103923093 * z * (x2 - y2)) +
                c24   * (2.5033429418 * (x3 - 3.0 * x * y2));
    grad_u.y += p8.x  * (2.5033429418 * x * (x2 - 3.0 * y2)) +
                p8.y  * (5.3103923093 * z * (x2 - y2)) +
                p9.x  * (0.9461746958 * x * (7.0 * z2 - 1.0)) +
                p9.y  * (0.6690465436 * z * (7.0 * z2 - 3.0)) -
                p11.x * (0.9461746958 * y * (7.0 * z2 - 1.0)) -
                p11.y * (10.6207846188 * x * y * z) +
                c24   * (2.5033429418 * (y3 - 3.0 * x2 * y));
    grad_u.z += p8.y  * (1.7701307698 * y * (3.0 * x2 - y2)) +
                p9.x  * (13.2464457410 * x * y * z) +
                p9.y  * (0.6690465436 * y * (21.0 * z2 - 3.0)) +
                p10.x * (0.1057855469 * (140.0 * z3 - 60.0 * z)) +
                p10.y * (0.6690465436 * x * (21.0 * z2 - 3.0)) +
                p11.x * (6.6232228705 * z * (x2 - y2)) +
                p11.y * (1.7701307698 * x * (x2 - 3.0 * y2));

    float3 grad_tan = grad_u - dot(u, grad_u) * u;
    float3 n_un     = u - grad_tan / max(r_surf, 0.18);
    float  nun_len  = max(length(n_un), 0.25);
    float  sd_poly  = sd_rad / nun_len;
    float3 n_best   = n_un / nun_len;

    float3 eff_s = zs * float3(1.0, tfac, lerp(1.0, tfac, 0.45));
    float3 n_raw = n_best / eff_s;
    if (is_shell) {
        n_raw = float3(n_raw.x - bend_dx * n_raw.y, n_raw.y, n_raw.z - bend_dz * n_raw.y);
    }
    float n_len = max(length(n_raw), 1.0e-5);
    out_s.sd_unit = (sd_poly * norm_s) / n_len;
    out_s.n_local = n_raw / n_len;
    return out_s;
}

// ============================================================================
// Shared Contact Force & Telemetry Helpers
// ============================================================================

float3 eval_contact_force(float pen, float3 n_out, float3 v_rel,
                          float kn, float cn, float mu, float dt, out float fn_mag) {
    float vn = dot(v_rel, n_out);
    float fn = max(kn * pen - cn * vn, 0.0);
    fn_mag = fn;

    float3 vt    = v_rel - n_out * vn;
    float  vt_ln = length(vt);
    float3 ft    = float3(0.0);
    if (vt_ln > 1.0e-5 && fn > 0.0) {
        float kt = kn * 0.55;
        float fm = min(mu * fn, kt * vt_ln * dt * 2.0);
        ft = -(vt / vt_ln) * fm;
    }
    return n_out * fn + ft;
}

float3 eval_contact_force_fp16(float pen, float3 n_out, float3 v_rel,
                               float kn, float cn, float mu, float dt, out float fn_mag) {
    float16_t  pen_h = float16_t(pen);
    float16_t3 n_h   = float16_t3(n_out);
    float16_t3 vr_h  = float16_t3(v_rel);
    float16_t  kn_h  = float16_t(min(kn, 65000.0));
    float16_t  cn_h  = float16_t(min(cn, 65000.0));
    float16_t  vn_h  = dot(vr_h, n_h);
    float16_t  fn_h  = max(kn_h * pen_h - cn_h * vn_h, float16_t(0.0));
    fn_mag = float(fn_h);

    float16_t3 vt_h  = vr_h - n_h * vn_h;
    float16_t  vtl_h = length(vt_h);
    float16_t3 ft_h  = float16_t3(0.0);
    if (float(vtl_h) > 1.0e-5 && float(fn_h) > 0.0) {
        float16_t kt_h = kn_h * float16_t(0.55);
        float16_t fm_h = min(float16_t(mu) * fn_h, kt_h * vtl_h * float16_t(dt * 2.0));
        ft_h = -(vt_h / vtl_h) * fm_h;
    }
    return float3(n_h * fn_h + ft_h);
}

void emit_body_telemetry(GranTelemGpu *tm, float3 pos_n, float radius, float vol_i,
                         float mass_i, float3 vel_n, float3 omega_n,
                         uint c_nbrs, uint c_gg, uint c_gs, uint c_ss, uint c_wall) {
    uint tot_c = c_nbrs + c_wall;
    if (c_nbrs > 0u) InterlockedAdd(tm->total_contacts, c_nbrs);
    if (c_gg   > 0u) InterlockedAdd(tm->gg_contacts,    c_gg);
    if (c_gs   > 0u) InterlockedAdd(tm->gs_contacts,    c_gs);
    if (c_ss   > 0u) InterlockedAdd(tm->ss_contacts,    c_ss);
    if (c_wall > 0u) InterlockedAdd(tm->wall_contacts,  c_wall);

    if (pos_n.y <= GRAN_BOX_SIZE) {
        InterlockedAdd(tm->bodies_in_box, 1u);
        uint vol_mm3 = uint(round(vol_i * 1.0e9));
        InterlockedAdd(tm->solid_vol_mm3_u, vol_mm3);
        uint vol_01cm3 = max(uint(round(vol_i * 1.0e7)), 1u);
        uint y_mm      = uint(round(max(pos_n.y, 0.0) * 1000.0));
        InterlockedAdd(tm->vol_y_moment_u, vol_01cm3 * y_mm);
        uint top_mm = uint(round((pos_n.y + radius * 0.72) * 1000.0));
        InterlockedMax(tm->max_h_mm_u, top_mm);
        if (tot_c > 0u) {
            uint cx = uint(clamp(int(floor((pos_n.x + GRAN_BOX_HALF) / 0.05)), 0, 3));
            uint cz = uint(clamp(int(floor((pos_n.z + GRAN_BOX_HALF) / 0.05)), 0, 3));
            InterlockedMax(tm->col_h_mm[cz * 4u + cx], top_mm);
        }
    }
    float ke_j = 0.5 * mass_i * dot(vel_n, vel_n);
    uint ke_uj = uint(round(ke_j * 1.0e6));
    if (ke_uj > 0u) InterlockedAdd(tm->ke_uj_u, ke_uj);
    if (length(vel_n) > 0.020 || length(omega_n) > 0.30) {
        InterlockedAdd(tm->active_bodies, 1u);
    }
}

// ============================================================================
// MLA Shared Broadphase Cull (16-Axis Ellipsoid SAT + 26-Hull-in-Ellipsoid)
// & Shared Canonical Pair Narrowphase (Used by gran_mla_step_fast & overflow)
// ============================================================================

bool mla_cull_pair_accept(GranBodyMlaGpu mi, GranBodyMlaGpu mj,
                          float r_i, float r_j, float3 d_ji, float dist,
                          float3 ell_i, float3 ell_j,
                          GranMlaShapeGpu *sh_i, GranMlaShapeGpu *sh_j) {
    float3 a_i = r_i * ell_i;
    float3 a_j = r_j * ell_j;
    float  eps = 1.0e-6 * (r_i + r_j);

    float3 d_in_i = quat_inv_rot(mi.quat, d_ji);
    float3 d_in_j = quat_inv_rot(mj.quat, d_ji);

    // Stage A: 16-axis Ellipsoid SAT
    // Axis 0: center-to-center d_hat
    float3 ui      = d_in_i / dist;
    float3 uj      = d_in_j / dist;
    float  r_ell_i = length(a_i * ui);
    float  r_ell_j = length(a_j * uj);
    if (dist > (r_ell_i + r_ell_j) * 1.002 + eps) {
        return false;
    }

    // Relative rotation M = R(q_i)^T * R(q_j)
    float4 q_rel = quat_mul(float4(-mi.quat.xyz, mi.quat.w), mj.quat);
    float  qx = q_rel.x, qy = q_rel.y, qz = q_rel.z, qw = q_rel.w;
    float3 c0 = float3(1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy + qw * qz),       2.0 * (qx * qz - qw * qy));
    float3 c1 = float3(2.0 * (qx * qy - qw * qz),       1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz + qw * qx));
    float3 c2 = float3(2.0 * (qx * qz + qw * qy),       2.0 * (qy * qz - qw * qx),       1.0 - 2.0 * (qx * qx + qy * qy));

    float3 r0 = float3(c0.x, c1.x, c2.x);
    float3 r1 = float3(c0.y, c1.y, c2.y);
    float3 r2 = float3(c0.z, c1.z, c2.z);

    // Axes 1..3: local axes of i
    if (abs(d_in_i.x) > (a_i.x + length(a_j * r0)) * 1.002 + eps) return false;
    if (abs(d_in_i.y) > (a_i.y + length(a_j * r1)) * 1.002 + eps) return false;
    if (abs(d_in_i.z) > (a_i.z + length(a_j * r2)) * 1.002 + eps) return false;

    // Axes 4..6: local axes of j
    if (abs(d_in_j.x) > (length(a_i * c0) + a_j.x) * 1.002 + eps) return false;
    if (abs(d_in_j.y) > (length(a_i * c1) + a_j.y) * 1.002 + eps) return false;
    if (abs(d_in_j.z) > (length(a_i * c2) + a_j.z) * 1.002 + eps) return false;

    // Axes 7..15: 9 cross axes e_p x c_q (unnormalized; 0-vector safe via eps)
    {
        float3 vi0 = float3(0.0, -c0.z, c0.y);
        float3 vj0 = float3(0.0,  r0.z, -r0.y);
        if (abs(dot(vi0, d_in_i)) > (length(a_i * vi0) + length(a_j * vj0)) * 1.002 + eps) return false;
        float3 vi1 = float3(0.0, -c1.z, c1.y);
        float3 vj1 = float3(-r0.z, 0.0, r0.x);
        if (abs(dot(vi1, d_in_i)) > (length(a_i * vi1) + length(a_j * vj1)) * 1.002 + eps) return false;
        float3 vi2 = float3(0.0, -c2.z, c2.y);
        float3 vj2 = float3(r0.y, -r0.x, 0.0);
        if (abs(dot(vi2, d_in_i)) > (length(a_i * vi2) + length(a_j * vj2)) * 1.002 + eps) return false;
    }
    {
        float3 vi0 = float3(c0.z, 0.0, -c0.x);
        float3 vj0 = float3(0.0,  r1.z, -r1.y);
        if (abs(dot(vi0, d_in_i)) > (length(a_i * vi0) + length(a_j * vj0)) * 1.002 + eps) return false;
        float3 vi1 = float3(c1.z, 0.0, -c1.x);
        float3 vj1 = float3(-r1.z, 0.0, r1.x);
        if (abs(dot(vi1, d_in_i)) > (length(a_i * vi1) + length(a_j * vj1)) * 1.002 + eps) return false;
        float3 vi2 = float3(c2.z, 0.0, -c2.x);
        float3 vj2 = float3(r1.y, -r1.x, 0.0);
        if (abs(dot(vi2, d_in_i)) > (length(a_i * vi2) + length(a_j * vj2)) * 1.002 + eps) return false;
    }
    {
        float3 vi0 = float3(-c0.y, c0.x, 0.0);
        float3 vj0 = float3(0.0,  r2.z, -r2.y);
        if (abs(dot(vi0, d_in_i)) > (length(a_i * vi0) + length(a_j * vj0)) * 1.002 + eps) return false;
        float3 vi1 = float3(-c1.y, c1.x, 0.0);
        float3 vj1 = float3(-r2.z, 0.0, r2.x);
        if (abs(dot(vi1, d_in_i)) > (length(a_i * vi1) + length(a_j * vj1)) * 1.002 + eps) return false;
        float3 vi2 = float3(-c2.y, c2.x, 0.0);
        float3 vj2 = float3(r2.y, -r2.x, 0.0);
        if (abs(dot(vi2, d_in_i)) > (length(a_i * vi2) + length(a_j * vj2)) * 1.002 + eps) return false;
    }

    // Stage B: 26-hull-in-ellipsoid (matches gran_mla_step_fast + eval_mla_sdf_fast)
    float  inv_ri = 1.0 / max(r_i, 1.0e-4);
    float  inv_rj = 1.0 / max(r_j, 1.0e-4);
    float3 inv_ei = 1.0 / ell_i;
    float3 inv_ej = 1.0 / ell_j;

    float  s_ij  = r_i * inv_rj;
    float3 R_ij0 = r0 * s_ij, R_ij1 = r1 * s_ij, R_ij2 = r2 * s_ij;
    float3 t_inj = -d_in_j * inv_rj;
    [loop]
    for (uint k = 0u; k < GRAN_HULL_PTS; ++k) {
        float3 u_k   = eval_mla_hull_pt(sh_i, k);
        float3 p_inj = R_ij0 * u_k.x + R_ij1 * u_k.y + R_ij2 * u_k.z + t_inj;
        if (dot(p_inj, p_inj) <= 1.02) {
            float3 pe = p_inj * inv_ej;
            if (dot(pe, pe) <= 1.0) {
                return true;
            }
        }
    }

    float  s_ji  = r_j * inv_ri;
    float3 R_ji0 = c0 * s_ji, R_ji1 = c1 * s_ji, R_ji2 = c2 * s_ji;
    float3 t_ini = d_in_i * inv_ri;
    [loop]
    for (uint k = 0u; k < GRAN_HULL_PTS; ++k) {
        float3 u_k   = eval_mla_hull_pt(sh_j, k);
        float3 p_ini = R_ji0 * u_k.x + R_ji1 * u_k.y + R_ji2 * u_k.z + t_ini;
        if (dot(p_ini, p_ini) <= 1.02) {
            float3 pe = p_ini * inv_ei;
            if (dot(pe, pe) <= 1.0) {
                return true;
            }
        }
    }

    return false;
}

void mla_eval_pair_narrowphase(uint a, uint b,
                               GranDeepSeekUniformsGpu *u,
                               GranBodyMlaGpu *b_in,
                               GranMlaAccumGpu *acc,
                               GranMlaShapeGpu *mla_shapes) {
    GranBodyMlaGpu ma   = b_in[a];
    GranBodyMlaGpu mb   = b_in[b];
    uint           sida = (ma.meta_q >> 24u) & 0x3Fu;
    uint           sidb = (mb.meta_q >> 24u) & 0x3Fu;
    GranMlaShapeGpu *sh_a = &mla_shapes[sida];
    GranMlaShapeGpu *sh_b = &mla_shapes[sidb];
    GranBodyGpu      ba   = unpack_mla_body(ma, sh_a);
    GranBodyGpu      bb   = unpack_mla_body(mb, sh_b);

    bool  ab_fp16 = (u->ablation_flags & GRAN_ABLATION_FP16_ACCUM) != 0u;
    bool  zero_g  = (u->ablation_flags & GRAN_ABLATION_ZERO_G) != 0u;
    float dt      = u->dt_s;

    float m_eff   = 1.0 / max(ba.inv_mass + bb.inv_mass, 1.0e-8);
    float kn_c    = gran_kn_coeff(u->r_max_coarse, u->r_max_sand);
    float zeta_p  = (kn_c > 0.10) ? 0.72 : 0.62;
    float kn_pair = m_eff * (kn_c / (dt * dt));
    float cn_pair = 2.0 * zeta_p * sqrt(kn_pair * m_eff);
    float mu_pair = 0.5 * (sh_a->params_q.y + sh_b->params_q.y);
    float pen_cap = min(ba.radius, bb.radius) * ((kn_c > 0.10) ? 0.55 : 0.40);

    float3 d_ba      = bb.pos - ba.pos;
    float3 f_ab_acc  = float3(0.0);
    float3 tau_a_acc = float3(0.0);
    float3 tau_b_acc = float3(0.0);
    uint   p_hits    = 0u;
    float  p_load    = 0.0;

    // Precompute 3x3 rotation matrix columns of q_rel = conj(bb.quat) * ba.quat
    float4 q_rel = quat_mul(float4(-bb.quat.xyz, bb.quat.w), ba.quat);
    float  qx = q_rel.x, qy = q_rel.y, qz = q_rel.z, qw = q_rel.w;
    float3 c0 = float3(1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy + qw * qz),       2.0 * (qx * qz - qw * qy));
    float3 c1 = float3(2.0 * (qx * qy - qw * qz),       1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz + qw * qx));
    float3 c2 = float3(2.0 * (qx * qz + qw * qy),       2.0 * (qy * qz - qw * qx),       1.0 - 2.0 * (qx * qx + qy * qy));

    float inv_ra = 1.0 / max(ba.radius, 1.0e-4);
    float inv_rb = 1.0 / max(bb.radius, 1.0e-4);

    [loop]
    for (uint side = 0u; side < 2u; ++side) {
        float  r_src  = (side == 0u) ? ba.radius : bb.radius;
        float  r_dst  = (side == 0u) ? bb.radius : ba.radius;
        float4 q_src  = (side == 0u) ? ba.quat   : bb.quat;
        float4 q_dst  = (side == 0u) ? bb.quat   : ba.quat;
        GranMlaShapeGpu *sh_src = (side == 0u) ? sh_a : sh_b;
        GranMlaShapeGpu *sh_dst = (side == 0u) ? sh_b : sh_a;

        float  scale_sd = (side == 0u) ? (ba.radius * inv_rb) : (bb.radius * inv_ra);
        float3 R0 = ((side == 0u) ? c0 : float3(c0.x, c1.x, c2.x)) * scale_sd;
        float3 R1 = ((side == 0u) ? c1 : float3(c0.y, c1.y, c2.y)) * scale_sd;
        float3 R2 = ((side == 0u) ? c2 : float3(c0.z, c1.z, c2.z)) * scale_sd;

        float3 d_src = (side == 0u) ? d_ba : -d_ba;
        float3 t_d   = quat_inv_rot(q_dst, -d_src) * ((side == 0u) ? inv_rb : inv_ra);
        float3 cd_u  = quat_inv_rot(q_src,  d_src) * ((side == 0u) ? inv_ra : inv_rb);
        float  rd2_u = (r_dst / max(r_src, 1.0e-4));
        rd2_u = rd2_u * rd2_u * 1.02;

        [loop]
        for (uint k = 0u; k < GRAN_HULL_PTS; ++k) {
            float3 u_k  = eval_mla_hull_pt(sh_src, k);
            float3 d_sl = u_k - cd_u;
            if (dot(d_sl, d_sl) >= rd2_u) continue;

            float3 p_in_d = R0 * u_k.x + R1 * u_k.y + R2 * u_k.z + t_d;
            GranSdfRes sd = eval_mla_sdf_fast(sh_dst, p_in_d);
            if (sd.sd_unit < 0.0) {
                float  pen    = min(-sd.sd_unit * r_dst, pen_cap);
                float3 r_s    = quat_rot(q_src, u_k * r_src);
                float3 nw_dst = normalize(quat_rot(q_dst, sd.n_local));
                float3 nw_a   = (side == 0u) ? nw_dst : -nw_dst;
                float3 ra     = (side == 0u) ? r_s          : (r_s + d_ba);
                float3 rb     = (side == 0u) ? (r_s - d_ba) : r_s;
                float3 vr     = (ba.vel + cross(ba.omega, ra)) - (bb.vel + cross(bb.omega, rb));
                float  fn     = 0.0;
                float3 fc     = ab_fp16 ? eval_contact_force_fp16(pen, nw_a, vr, kn_pair, cn_pair, mu_pair, dt, fn)
                                        : eval_contact_force(pen, nw_a, vr, kn_pair, cn_pair, mu_pair, dt, fn);
                if (ab_fp16) {
                    f_ab_acc  = float3(float16_t3(f_ab_acc)  + float16_t3(fc));
                    tau_a_acc = float3(float16_t3(tau_a_acc) + float16_t3(cross(ra, fc)));
                    tau_b_acc = float3(float16_t3(tau_b_acc) + float16_t3(cross(rb, -fc)));
                } else {
                    f_ab_acc  += fc;
                    tau_a_acc += cross(ra, fc);
                    tau_b_acc += cross(rb, -fc);
                }
                p_load += fn;
                p_hits++;
            }
        }
    }

    if (p_hits > 0u) {
        float  p_norm  = 1.0 / (1.0 + 0.55 * float(p_hits - 1u));
        float3 f_ab    = f_ab_acc  * p_norm;
        float3 tau_a   = tau_a_acc * p_norm;
        float3 tau_b   = tau_b_acc * p_norm;
        float  f_scale = mla_force_scale(u->r_max_coarse, u->r_max_sand);
        float  t_scale = mla_torque_scale(f_scale, u->r_max_coarse, u->r_max_sand);

        if (ab_fp16) {
            float3 fg_a = zero_g ? float3(0.0) : float3(0.0, -9.81 / max(ba.inv_mass, 1.0e-5), 0.0);
            float3 fg_b = zero_g ? float3(0.0) : float3(0.0, -9.81 / max(bb.inv_mass, 1.0e-5), 0.0);
            float3 fa_q = float3(float16_t3(fg_a) + float16_t3(f_ab)) - float3(float16_t3(fg_a));
            float3 fb_q = float3(float16_t3(fg_b) - float16_t3(f_ab)) - float3(float16_t3(fg_b));
            int3 qfa = int3(round(clamp(fa_q * f_scale, -4.0e7, 4.0e7)));
            int3 qfb = int3(round(clamp(fb_q * f_scale, -4.0e7, 4.0e7)));
            if (qfa.x != 0) InterlockedAdd(acc[a].fx, qfa.x);
            if (qfa.y != 0) InterlockedAdd(acc[a].fy, qfa.y);
            if (qfa.z != 0) InterlockedAdd(acc[a].fz, qfa.z);
            if (qfb.x != 0) InterlockedAdd(acc[b].fx, qfb.x);
            if (qfb.y != 0) InterlockedAdd(acc[b].fy, qfb.y);
            if (qfb.z != 0) InterlockedAdd(acc[b].fz, qfb.z);
        } else {
            int3 qf = int3(round(clamp(f_ab * f_scale, -8.0e7, 8.0e7)));
            if (qf.x != 0) { InterlockedAdd(acc[a].fx, qf.x); InterlockedAdd(acc[b].fx, -qf.x); }
            if (qf.y != 0) { InterlockedAdd(acc[a].fy, qf.y); InterlockedAdd(acc[b].fy, -qf.y); }
            if (qf.z != 0) { InterlockedAdd(acc[a].fz, qf.z); InterlockedAdd(acc[b].fz, -qf.z); }
        }

        int3 qta = int3(round(clamp(tau_a * t_scale, -8.0e7, 8.0e7)));
        int3 qtb = int3(round(clamp(tau_b * t_scale, -8.0e7, 8.0e7)));
        if (qta.x != 0) InterlockedAdd(acc[a].tx, qta.x);
        if (qta.y != 0) InterlockedAdd(acc[a].ty, qta.y);
        if (qta.z != 0) InterlockedAdd(acc[a].tz, qta.z);
        if (qtb.x != 0) InterlockedAdd(acc[b].tx, qtb.x);
        if (qtb.y != 0) InterlockedAdd(acc[b].ty, qtb.y);
        if (qtb.z != 0) InterlockedAdd(acc[b].tz, qtb.z);

        uint qload = uint(round(clamp(p_load * p_norm * f_scale, 0.0, 8.0e7)));
        if (qload > 0u) {
            InterlockedAdd(acc[a].load_q, qload);
            InterlockedAdd(acc[b].load_q, qload);
        }
        uint cnt_bit = (ba.is_sand == 0u && bb.is_sand == 0u) ? 1u :
                       ((ba.is_sand != 0u && bb.is_sand != 0u) ? (1u << 20u) : (1u << 10u));
        InterlockedAdd(acc[a].cnt_pk, cnt_bit);
        InterlockedAdd(acc[b].cnt_pk, cnt_bit);
    }
}

#endif /* GRAN_COMMON_SLANG */
