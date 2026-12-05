#ifndef RVE_COMMON_SLANG
#define RVE_COMMON_SLANG

static const uint RVE_HULL_PTS            = 26u;
static const uint RVE_MAX_PLANES          = 24u;
static const uint RVE_MAX_SCOOPS          = 6u;
static const uint RVE_COARSE_SUBDIV       = 8u;
static const uint RVE_SAND_SUBDIV         = 4u;
static const uint RVE_COARSE_TRIS         = 1280u;
static const uint RVE_SAND_TRIS           = 320u;
static const uint RVE_MAX_VERTS_PER_SHAPE = 3840u;

static const uint RVE_MAX_BINDER_NBRS     = 36u;
static const uint RVE_NODE_IN_GRAIN       = 0u;
static const uint RVE_NODE_BINDER         = 1u;

static const uint RVE_BMASK_X_NEG         = 1u << 0;
static const uint RVE_BMASK_X_POS         = 1u << 1;
static const uint RVE_BMASK_Y_NEG         = 1u << 2;
static const uint RVE_BMASK_Y_POS         = 1u << 3;
static const uint RVE_BMASK_Z_NEG         = 1u << 4;
static const uint RVE_BMASK_Z_POS         = 1u << 5;

static const uint RVE_LOAD_UNIAXIAL_COMP  = 0u;
static const uint RVE_LOAD_TRIAXIAL       = 1u;
static const uint RVE_LOAD_DIRECT_SHEAR   = 2u;
static const uint RVE_LOAD_HYDROSTATIC    = 3u;

static const uint RVE_CELL_CAP            = 64u;

struct RveGranShapeSpecGpu {
    uint   seed;
    uint   arch_id;
    uint   is_sand;
    uint   plane_count;

    uint   scoop_count;
    uint   vert_count;
    float  density;
    float  friction_mu;

    float4 zingg_scale;
    float4 shape_params;
    float4 color_a;
    float4 color_b;
    float4 extra;
};

struct RveGranRecipeGpu {
    float4 norm_info;        // x=norm_scale, y=unit_vol, z=unit_area, w=sphericity
    float4 inv_inertia_unit; // xyz=1/I_unit, w=max_r_raw
    float4 taper_axis;
    float4 pad_r0;
    float4 planes[RVE_MAX_PLANES];
    float4 scoops[RVE_MAX_SCOOPS];
};

struct RveGranHullGpu {
    float4 pts[RVE_HULL_PTS];
};

struct RveGranMeshVertGpu {
    float4 pos_edge;
    float4 nrm_ao;
};

struct RveBoxMatGpu {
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
};

struct RveNodeGpu {
    float3 pos;
    float  radius;

    float3 vel;
    float  inv_mass;

    float3 rest_pos;
    float  weighted_m;

    uint   box_id;
    uint   node_type;
    uint   bmask;
    uint   bond_count;

    uint   itz_off;
    uint   itz_cnt;
    uint   owner_grain;
    float  pad0;
};

struct RveFieldGpu {
    float3 force;
    float  dilatation;

    float  pressure_pa;
    float  shear_pa;
    float  plastic_eq;
    float  damage;

    float3 virial_diag;
    float  elastic_e;

    float3 virial_shr;
    float  plastic_w;

    float3 fabric_diag;
    float  fracture_e;

    float3 fabric_shr;
    float  fabric_w_sum;
};

struct RveBondGpu {
    uint  nbr_idx;
    float rest_len;
    float weight_vol;
    float eff_scale;
    float plastic_ed;
    float damage;
};

struct RveGrainAnchorGpu {
    float3 local_pos;
    float  patch_vol;

    float3 world_pos;
    float  dilatation;

    float3 world_vel;
    float  pressure_pa;

    uint   grain_id;
    uint   itz_off;
    uint   itz_cnt;
    float  weighted_m;
};

struct RveItzBondGpu {
    uint   node_idx;
    uint   grain_id;
    uint   anchor_idx;
    float  rest_len;

    float  weight_vol_node;
    float  weight_vol_anchor;
    float  eff_scale;
    float  k_scale;

    float  plastic_ed;
    float  damage;
    float  adhesion;
    float  mu_post;

    float3 force_on_binder;
    float  f_normal;
};

struct RveGrainGpu {
    float3 pos;
    float  radius;

    float4 quat;

    float3 vel;
    float  inv_mass;

    float3 omega;
    float  bulk_K;

    float  shear_G;
    float  young_E;
    float  poisson_nu;
    float  friction_mu;

    uint   shape_id;
    uint   arch_id;
    uint   is_sand;
    uint   box_id;

    uint   anchor_off;
    uint   anchor_cnt;
    uint   itz_off;
    uint   itz_cnt;

    float  contact_load;
    uint   contact_cnt;
    float  fracture_Gf;
    float  yield_shear;

    float3 virial_diag;
    float  itz_intact_frac;

    float3 virial_shr;
    float  dp_friction;
};

struct RveSimStateGpu {
    int   top_force_n_i;
    int   bot_force_n_i;
    uint  active_contacts_u;
    uint  step_counter;

    float sim_time_s;
    float platen_y;
    float platen_x;
    float current_axial_pa;

    float current_confining_pa;
    float current_strain;
    uint  broken_binder_u;
    uint  broken_itz_u;

    uint  active_force_chains_u;
    uint  pad0;
    uint  pad1;
    uint  pad2;
};

struct RveBoxMetaGpu {
    float3 center;
    float  box_size_m;

    float3 m_inv_diag;
    float  ref_m;

    uint   grid_ox;
    uint   grid_oy;
    uint   grid_oz;
    uint   grid_n;

    uint   stone_arch_id;
    uint   dominant_sand_arch;
    uint   binder_class;
    uint   active_node_count;

    float  stone_vol_frac;
    float  sand_vol_frac;
    float  mean_sphericity;
    float  debond_onset_strain;

    float  fabric_w_sum;
    uint   itz_sand_dmg_fp;
    uint   itz_stone_dmg_fp;
    uint   itz_sand_cnt;

    uint   itz_stone_cnt;
    uint   binder_bond_cnt;
    uint   pad_m1;
    uint   pad_m2;
};

struct RveGroundTruthFrameGpu {
    uint64_t step_index;
    uint64_t sim_time_bits; // Avoids Float64 capability in SPIR-V; populated on host or kept 0
    uint     box_index;
    uint     grain_count;
    uint     active_force_chains;
    uint     pad0;
    float    stress_voigt[6];
    float    strain_voigt[6];
    float    volumetric_theta;
    float    hydrostatic_p_pa;
    float    von_mises_pa;
    float    fabric_anisotropy;
    float    fabric_voigt[6];
    float    c_eff_voigt21[21];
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
};

struct RveEngramSampleGpu {
    uint  stone_arch_id;
    uint  dominant_sand_arch;
    uint  binder_class;
    uint  load_mode;
    float binder_E_gpa;
    float binder_Gf;
    float adhesion_sand;
    float adhesion_stone;
    float mean_sphericity;
    float stone_vol_frac;
    float sand_vol_frac;
    float confining_p_mpa;
    float strain_voigt[6];
    float strain_rate_norm;
    float stress_voigt[6];
    float c_eff_diag[6];
    float c_eff_off[3];
    float d_binder;
    float d_itz_sand;
    float d_itz_stone;
    float plastic_eq;
    float fabric_anisotropy;
    float softening_slope;
    float debond_onset_strain;
    float pad0[7];
};

struct RveUniformsGpu {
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

    uint64_t grid_cnt_bda;
    uint64_t grid_ids_bda;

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
    uint     grid_cx;
    uint     grid_cy;

    uint     grid_cz;
    uint     cell_cap;
    uint     top_count;
    uint     bot_count;
};

struct RvePush {
    uint64_t uniforms_bda;
    uint64_t grains_in_bda;
    uint64_t grains_out_bda;
    uint     step_idx;
    uint     total_steps;
    uint     record_flag;
    uint     pass_param;
};

struct RveMeshGenPush {
    uint64_t specs_bda;
    uint64_t recipes_bda;
    uint64_t hulls_bda;
    uint64_t verts_bda;
    uint     grain_count;
    uint     pad0;
};

// ============================================================================
// Quaternion & PRNG Math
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
    if (w_len < 1.0e-7) {
        return q;
    }
    float  half_a = 0.5 * w_len * dt;
    float3 axis   = omega / w_len;
    float4 dq     = float4(axis * sin(half_a), cos(half_a));
    return normalize(quat_mul(dq, q));
}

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

float3 ico_subdiv_dir(uint face_idx, uint subdiv, uint r, uint c) {
    uint3  fi = ico_face(face_idx);
    float3 A  = ico_vertex(fi.x);
    float3 B  = ico_vertex(fi.y);
    float3 C  = ico_vertex(fi.z);
    return normalize(A * float(subdiv - r) + B * float(r - c) + C * float(c));
}

// ============================================================================
// Polyhedral Shape Synthesis & Exact Covariant Cleavage SDF
// ============================================================================

struct PolyRadiusRes {
    float  r;
    float3 n_unscaled;
    float  edge_wear;
    float  cavity_ao;
};

PolyRadiusRes eval_poly_radius(RveGranShapeSpecGpu *sp, RveGranRecipeGpu *rc, float3 u) {
    uint  pcnt = min(sp->plane_count, RVE_MAX_PLANES);
    float beta = max(sp->shape_params.x, 4.0);

    float q_max1 = 0.25;
    float q_max2 = 0.0;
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

    uint  scnt        = min(sp->scoop_count, RVE_MAX_SCOOPS);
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
        float v1  = sin(u.x * 19.0 + seed_f) * sin(u.y * 21.0 - seed_f) * sin(u.z * 17.0 + seed_f);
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

struct RveGranSurfacePt {
    float3 pos_raw;
    float  edge_wear;
    float  cavity_ao;
};

RveGranSurfacePt eval_gran_surface_raw(RveGranShapeSpecGpu *sp, RveGranRecipeGpu *rc, float3 u) {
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

    RveGranSurfacePt res;
    res.pos_raw   = p;
    res.edge_wear = pr.edge_wear;
    res.cavity_ao = pr.cavity_ao;
    return res;
}

struct RveGranSdfRes {
    float  sd_unit;
    float3 n_local;
};

RveGranSdfRes eval_gran_sdf_unit(RveGranShapeSpecGpu *sp, RveGranRecipeGpu *rc, float3 p_unit) {
    RveGranSdfRes out_s;
    out_s.sd_unit = 1.0;
    out_s.n_local = float3(0.0, 1.0, 0.0);

    if (dot(p_unit, p_unit) > 1.04) {
        return out_s;
    }

    float  norm_s = max(rc->norm_info.x, 0.05);
    float3 p_raw  = p_unit / norm_s;

    bool  is_shell = (sp->arch_id == 17u && abs(sp->extra.x) > 0.001);
    float bend_dx  = 0.0, bend_dz = 0.0;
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
        float3 p_est = float3(p_un.x, p_un.y / tfac, p_un.z / lerp(1.0, tfac, 0.45));
        u_est = normalize(p_est + float3(1.0e-5, 0.0, 0.0));
        tfac = clamp(1.0 + wedge * dot(u_est, rc->taper_axis.xyz), 0.20, 1.48);
        p_un.y /= tfac;
        p_un.z /= lerp(1.0, tfac, 0.45);
    }

    float scoop_cut = 0.0;
    uint scnt = min(sp->scoop_count, RVE_MAX_SCOOPS);
    float scoop_depth = sp->shape_params.y;
    if (scnt > 0u && scoop_depth > 0.001) {
        float  seed_f = float(sp->seed & 255u) * 0.37;
        float3 u_s    = normalize(p_un + float3(1.0e-5, 0.0, 0.0));
        [loop]
        for (uint m = 0u; m < scnt; ++m) {
            float4 sc    = rc->scoops[m];
            float  chord = length(u_s - sc.xyz);
            float  mf    = float(m) * 2.17 + seed_f;
            float  warp  = 0.13 * sin(u_s.x * 7.3 + mf) * cos(u_s.y * 6.7 - mf);
            float  ww    = sc.w * (1.0 + warp);
            if (chord < ww) {
                float t    = 1.0 - (chord / max(ww, 0.08));
                float prof = t * t * (3.0 - 2.0 * t);
                scoop_cut += scoop_depth * prof;
            }
        }
    }
    float scoop_scale = max(1.0 - scoop_cut, 0.35);
    p_un /= scoop_scale;

    uint  pcnt      = min(sp->plane_count, RVE_MAX_PLANES);
    float beta      = max(sp->shape_params.x, 4.0);
    float round_pad = (beta < 25.0) ? (0.24 / beta) : 0.0;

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

    float3 eff_s = zs * float3(1.0, tfac, lerp(1.0, tfac, 0.45)) * scoop_scale;
    float3 n_raw = n_best / eff_s;
    if (is_shell) {
        n_raw = float3(n_raw.x - bend_dx * n_raw.y, n_raw.y, n_raw.z - bend_dz * n_raw.y);
    }
    float n_len   = max(length(n_raw), 1.0e-5);
    out_s.sd_unit = (sd_max * norm_s) / n_len;
    out_s.n_local = n_raw / n_len;
    return out_s;
}

// Symmetric Hertzian/Coulomb contact force used identically by binder-SDF & grain-grain DEM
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

// Spatial grid coordinates covering [-Lx/2..+Lx/2] x [0..Ly] x [-Lz/2..+Lz/2]
int3 world_to_cell(RveUniformsGpu *u, float3 p) {
    float hx = 0.5 * float(u->nx) * u->box_size_m;
    float hz = 0.5 * float(u->nz) * u->box_size_m;
    float inv_c = 1.0 / max(u->cell_size_m, 1.0e-4);
    int cx = clamp(int(floor((p.x + hx) * inv_c)) + 1, 0, int(u->grid_cx) - 1);
    int cy = clamp(int(floor(p.y        * inv_c)) + 1, 0, int(u->grid_cy) - 1);
    int cz = clamp(int(floor((p.z + hz) * inv_c)) + 1, 0, int(u->grid_cz) - 1);
    return int3(cx, cy, cz);
}

uint cell_linear_idx(RveUniformsGpu *u, int3 c) {
    return uint(c.x) + u->grid_cx * (uint(c.z) + u->grid_cz * uint(c.y));
}

// Boundary load profile ramp & stress/displacement helpers
float eval_smooth_ramp(uint step_idx, uint total_steps) {
    float t = (total_steps > 0u) ? saturate(float(step_idx + 1u) / float(total_steps)) : 1.0;
    return t * t * (3.0 - 2.0 * t);
}

float eval_confine_ramp(uint step_idx, uint total_steps) {
    float denom = max(float(total_steps) * 0.25, 1.0);
    float t = saturate(float(step_idx + 1u) / denom);
    return t * t * (3.0 - 2.0 * t);
}

float eval_shear_ramp(uint step_idx, uint total_steps) {
    if (total_steps == 0u) return 1.0;
    float tf = saturate(float(step_idx + 1u) / float(total_steps));
    float t  = saturate((tf - 0.25) / 0.75);
    return t * t * (3.0 - 2.0 * t);
}

#endif /* RVE_COMMON_SLANG */
