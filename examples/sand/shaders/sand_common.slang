#ifndef SAND_COMMON_SLANG
#define SAND_COMMON_SLANG

static const uint SAND_GRAIN_COUNT     = 10u;
static const uint SAND_ICO_SUBDIV      = 16u;
static const uint SAND_TRIS_PER_GRAIN  = 5120u;  // 20 * 16 * 16 = 80 * 64!
static const uint SAND_VERTS_PER_GRAIN = 15360u;
static const uint SAND_TOTAL_TRIS      = 51200u;
static const uint SAND_TOTAL_VERTS     = 153600u;
static const uint SAND_MAX_PLANES      = 24u;
static const uint SAND_MAX_SCOOPS      = 6u;

static const uint SAND_CRUSHED_QUARTZ  = 0u;
static const uint SAND_LIMESTONE_MSAND = 1u;
static const uint SAND_SHARP_PIT       = 2u;
static const uint SAND_RIVER_SILICA    = 3u;
static const uint SAND_DESERT_DUNE     = 4u;
static const uint SAND_MICA_FLAKE      = 5u;
static const uint SAND_FELDSPAR_LATH   = 6u;
static const uint SAND_SHELL_SHARD     = 7u;
static const uint SAND_VOLCANIC_BLACK  = 8u;
static const uint SAND_SILICA_SPLINTER = 9u;

struct SandSpecGpu {
    uint   seed;
    uint   archetype;
    uint   plane_count;
    uint   scoop_count;

    float4 zingg_scale;   // xyz = (L, I, S), w = stage display radius [m]
    float4 shape_params;  // x = beta, y = scoop_depth, z = micro_rough, w = crease_cos
    float4 stage_pos;     // xyz = floor slot (x, 0, z), w = nominal real length L [mm]
    float4 base_tint;     // Simple linear sand RGB + roughness
    float4 extra;         // x = shell_bend, y = pit_amp, z = wedge_taper, w = edge_highlight
    float4 pad0;
    float4 pad1;
};

struct SandRecipeGpu {
    float4 rot_col0;
    float4 rot_col1;
    float4 rot_col2;
    float4 taper_axis;
    float4 planes[SAND_MAX_PLANES];
    float4 scoops[SAND_MAX_SCOOPS];
};

struct SandVertGpu {
    float4 pos_edge;  // xyz = world position, w = ridge/edge factor [0..1]
    float4 nrm_stone; // xyz = crease-preserving normal, w = float(grain_idx) + ao_frac (0.05..0.95)
};

struct SandStatsGpu {
    int   min_x_i;
    int   max_x_i;
    int   min_y_i;
    int   max_y_i;
    int   min_z_i;
    int   max_z_i;
    int   vol_acc_i;
    uint  area_acc_u;

    int   cx_acc_i;
    int   cy_acc_i;
    int   cz_acc_i;
    uint  ready_flag;

    float volume_mm3;
    float area_mm2;
    float specific_surf;
    float sphericity;

    float dim_L_mm;
    float dim_I_mm;
    float dim_S_mm;
    float zingg_IL;

    float zingg_SI;
    float equiv_diam_mm;
    float scale_to_stage;
    float pad_s0;

    float4 center_stage;
    int    min_ly_i;
    int    max_ly_i;
    int    pad_s1_2;
    int    pad_s1_3;
};

struct SandDrawIndirectGpu {
    uint vertex_count;
    uint instance_count;
    uint first_vertex;
    uint first_instance;
};

struct SandGenPush {
    uint64_t specs_bda;
    uint64_t recipes_bda;
    uint64_t verts_bda;
    uint64_t stats_bda;
    uint64_t indirect_bda;
    uint     grain_count;
    uint     pad0;
};

// ============================================================================
// Lightweight GPU PRNG & Compact 3D Noise (Strictly [loop] -> Tiny Fast SPIR-V!)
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

float3 hash33(float3 p) {
    uint3 q = uint3(int3(floor(p))) * uint3(1597334673u, 3812015801u, 2798796415u);
    uint  h = (q.x ^ q.y ^ q.z) * 1597334673u;
    uint3 r = uint3(h, pcg_hash(h + 1013u), pcg_hash(h + 7919u));
    return float3(r & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

float vnoise3(float3 p) {
    float3 i = floor(p);
    float3 f = frac(p);
    float3 u = f * f * (3.0 - 2.0 * f);

    float n000 = hash33(i + float3(0,0,0)).x;
    float n100 = hash33(i + float3(1,0,0)).x;
    float n010 = hash33(i + float3(0,1,0)).x;
    float n110 = hash33(i + float3(1,1,0)).x;
    float n001 = hash33(i + float3(0,0,1)).x;
    float n101 = hash33(i + float3(1,0,1)).x;
    float n011 = hash33(i + float3(0,1,1)).x;
    float n111 = hash33(i + float3(1,1,1)).x;

    float nx00 = lerp(n000, n100, u.x);
    float nx10 = lerp(n010, n110, u.x);
    float nx01 = lerp(n001, n101, u.x);
    float nx11 = lerp(n011, n111, u.x);
    return lerp(lerp(nx00, nx10, u.y), lerp(nx01, nx11, u.y), u.z);
}

float fbm3_fast(float3 p) {
    float sum = 0.0;
    float amp = 0.55;
    [loop]
    for (int k = 0; k < 3; ++k) {
        sum += amp * (vnoise3(p) * 2.0 - 1.0);
        p    = p * 2.09 + float3(13.7, 29.3, 7.9);
        amp *= 0.46;
    }
    return sum;
}

float2 worley3d_f1(float3 p) {
    float3 ip = floor(p);
    float3 fp = frac(p);
    float  d1 = 10.0;
    float  id = 0.0;
    [loop]
    for (int dz = -1; dz <= 1; ++dz) {
        [loop]
        for (int dy = -1; dy <= 1; ++dy) {
            [loop]
            for (int dx = -1; dx <= 1; ++dx) {
                float3 o  = float3(float(dx), float(dy), float(dz));
                float3 h  = hash33(ip + o);
                float3 dv = o + (0.14 + 0.72 * h) - fp;
                float  dd = dot(dv, dv);
                if (dd < d1) {
                    d1 = dd;
                    id = h.x;
                }
            }
        }
    }
    return float2(sqrt(d1), id);
}

// ============================================================================
// Canonical Unit Icosahedron (16x16 Subdiv, 100% Watertight Shared Edges!)
// ============================================================================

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

float3 ico_subdiv_dir(uint face_idx, uint r, uint c) {
    uint3  fi = ico_face(face_idx);
    float3 A  = ico_vertex(fi.x);
    float3 B  = ico_vertex(fi.y);
    float3 C  = ico_vertex(fi.z);
    return normalize(A * float(SAND_ICO_SUBDIV - r) + B * float(r - c) + C * float(c));
}

// ============================================================================
// Core GPU Real Sand Grain Surface Evaluator (BDA Pointers -> Zero Stack Spills!)
// ============================================================================

struct SandEval {
    float3 pos_world;
    float3 local_norm;
    float  edge_factor;
    float  cavity_ao;
};

SandEval eval_sand_grain(SandSpecGpu *sp, SandRecipeGpu *rc, float3 u) {
    uint  pcnt = min(sp->plane_count, SAND_MAX_PLANES);
    float beta = max(sp->shape_params.x, 4.0);
    uint  arch = sp->archetype;
    uint  sd   = sp->seed;

    // 1. Dual-Reciprocal Polyhedral Cleavage (handles Very Angular -> Well-Rounded seamlessly!)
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

    float lse_sum = 0.0;
    [loop]
    for (uint k = 0u; k < pcnt; ++k) {
        float4 pl = rc->planes[k];
        float  q  = max(dot(u, pl.xyz), 0.0) / max(pl.w, 0.15);
        float  ex = beta * (q - q_max1);
        if (ex > -30.0) {
            lse_sum += exp(ex);
        }
    }
    float inv_r = q_max1 + log(max(lse_sum, 1.0)) / beta;
    float r     = 1.0 / max(inv_r, 0.25);

    float gap       = max(q_max1 - q_max2, 0.0) / max(q_max1, 0.1);
    float edge_fac  = exp(-16.0 * gap) * sp->extra.w;
    float cavity_ao = 1.0;

    float3 seed_off = float3(float(sd & 255u) * 0.37,
                             float((sd >> 8u) & 255u) * 0.29,
                             float((sd >> 16u) & 255u) * 0.43);

    // 2. Concave Micro-Chips / Conchoidal Fracture Dimples (finite-slope irregular scars!)
    uint  scnt        = min(sp->scoop_count, SAND_MAX_SCOOPS);
    float scoop_depth = sp->shape_params.y;
    if (scnt > 0u && scoop_depth > 0.001) {
        float r_poly = r;
        [loop]
        for (uint m = 0u; m < scnt; ++m) {
            float4 sc    = rc->scoops[m];
            float  chord = length(u - sc.xyz);
            float  mf    = float(m) * 2.31 + seed_off.x;
            float  warp  = 0.14 * sin(u.x * 7.1 + mf) * cos(u.y * 6.3 - mf)
                         + 0.10 * sin(u.z * 8.9 + u.x * 4.9);
            float  ww    = sc.w * (1.0 + warp);
            if (chord < ww) {
                float t    = 1.0 - (chord / max(ww, 0.08));
                float prof = t * t * (3.0 - 2.0 * t);
                r         -= r_poly * scoop_depth * prof;
                cavity_ao *= saturate(1.0 - prof * 0.36);
                edge_fac   = max(edge_fac, smoothstep(0.0, 0.18, t) * smoothstep(0.38, 0.14, t) * sp->extra.w * 0.75);
            }
        }
    }

    float3 p_n = u * r + seed_off;

    // 3. Volcanic Black Sand Micro-Vesicle Pitting
    if (sp->extra.y > 0.001) {
        float2 w = worley3d_f1(p_n * 5.8);
        float  p_cut = smoothstep(0.42, 0.08, w.x) * step(0.36, w.y);
        r         -= sp->extra.y * p_cut;
        cavity_ao *= saturate(1.0 - p_cut * 0.52);
    }

    // 4. Subtle Sand Surface Micro-Roughness (frosted wind texture vs sharp fracture grain)
    float micro = sp->shape_params.z;
    if (micro > 0.0005) {
        float d = fbm3_fast(p_n * 3.4);
        r += micro * d;
        cavity_ao *= saturate(1.0 - 0.12 * saturate(-d) * saturate(micro * 18.0));
    }

    float3 p = u * max(r, 0.16);

    // Desert Dune Sand: subtle asymmetric bean/ovoid wind-worn eccentricity (NOT a ball!)
    if (arch == SAND_DESERT_DUNE) {
        p.y -= 0.09 * p.x * p.x;
        p.z += 0.11 * sin(p.x * 1.9 + seed_off.x);
    }

    // 5. Asymmetric Wedge / Point Taper (gives #10 Crushed Silica Splinter a true needle/wedge tip!)
    float wedge = sp->extra.z;
    if (abs(wedge) > 0.001) {
        float along = dot(normalize(p + float3(1.0e-5)), rc->taper_axis.xyz);
        float tfac  = clamp(1.0 + wedge * along, 0.16, 1.48);
        p.y *= tfac;
        p.z *= lerp(1.0, tfac, 0.55);
    }

    // 6. Zingg Shape Tensor (L : I : S)
    p *= sp->zingg_scale.xyz;

    // 7. Curved Concave/Convex Biogenic Shell Bend (#8 Carbonate Shell Shard!)
    float bend = sp->extra.x;
    if (abs(bend) > 0.001) {
        // Parabolic shell cup: creates genuine concave bowl underside + convex shell dome!
        float r2 = p.x * p.x + 0.52 * p.z * p.z;
        p.y += bend * (r2 - 0.28);
        // Subtle natural radial shell ribs on the curved surface (pole-safe: avoid atan2(0,0) NaN!)
        float r_xz2 = p.x * p.x + p.z * p.z;
        float rib   = (r_xz2 > 1.0e-8) ? (0.014 * sin(atan2(p.z, p.x) * 14.0)) : 0.0;
        p.y += rib * saturate(r2 * 1.8);
    }

    // Record pre-rotation local extents for rotation-invariant ASTM Zingg L:I:S!
    float3 p_local = p;

    // 8. Random 3D resting pose
    float3 p_rot = rc->rot_col0.xyz * p.x + rc->rot_col1.xyz * p.y + rc->rot_col2.xyz * p.z;

    SandEval out_s;
    out_s.pos_world   = p_rot;
    out_s.local_norm  = p_local;
    out_s.edge_factor = saturate(edge_fac);
    out_s.cavity_ao   = clamp(cavity_ao, 0.30, 1.0);
    return out_s;
}

#endif /* SAND_COMMON_SLANG */
