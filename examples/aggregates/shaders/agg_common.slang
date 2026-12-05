#ifndef AGG_COMMON_SLANG
#define AGG_COMMON_SLANG

static const uint AGG_STONE_COUNT     = 10u;
static const uint AGG_ICO_SUBDIV      = 24u;
static const uint AGG_TRIS_PER_STONE  = 11520u; // 20 * 24 * 24
static const uint AGG_VERTS_PER_STONE = 34560u;
static const uint AGG_TOTAL_TRIS      = 115200u;
static const uint AGG_TOTAL_VERTS     = 345600u;
static const uint AGG_MAX_PLANES      = 32u;
static const uint AGG_MAX_SCOOPS      = 8u;

static const uint AGG_GEO_BASALT_CUBICAL   = 0u;
static const uint AGG_GEO_GRANITE_ANGULAR  = 1u;
static const uint AGG_GEO_LIMESTONE_BLOCKY = 2u;
static const uint AGG_GEO_SLATE_FLAKY      = 3u;
static const uint AGG_GEO_TRAPROCK_ROD     = 4u;
static const uint AGG_GEO_QUARTZITE_BLADE  = 5u;
static const uint AGG_GEO_FLINT_CONCHOIDAL = 6u;
static const uint AGG_GEO_RIVER_COBBLE     = 7u;
static const uint AGG_GEO_GLACIAL_SUBROUND = 8u;
static const uint AGG_GEO_SCORIA_VESICULAR = 9u;

struct AggregateSpecGpu {
    uint   seed;
    uint   geology_kind;
    uint   plane_count;
    uint   scoop_count;

    float4 zingg_scale;   // xyz = (L, I, S), w = target display radius [m]
    float4 shape_params;  // x = poly_sharpness (beta), y = scoop_depth, z = micro_relief, w = crease_cos
    float4 stage_pos;     // xyz = floor slot (x, 0, z), w = nominal real diam [mm]
    float4 color_a;       // Primary RGB + base roughness
    float4 color_b;       // Secondary RGB + spec hint
    float4 extra;         // x = bedding_step, y = vesicle_amp, z = wedge_taper, w = edge_wear
    float4 pad0;
};

struct AggregateRecipeGpu {
    float4 rot_col0;
    float4 rot_col1;
    float4 rot_col2;
    float4 taper_axis;
    float4 planes[AGG_MAX_PLANES];
    float4 scoops[AGG_MAX_SCOOPS];
};

struct AggregateVertGpu {
    float4 pos_edge;    // xyz = world position, w = ridge/edge wear [0..1] (or <0 if fresh conchoidal fracture!)
    float4 nrm_ao;      // xyz = crease-preserving normal, w = cavity/vesicle AO [0..1]
    float4 local_stone; // xyz = normalized local rock coords, w = stone_idx
};

struct AggregateStatsGpu {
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

    float volume_cm3;
    float area_cm2;
    float sphericity;
    float equiv_diam_mm;

    float dim_L_mm;
    float dim_I_mm;
    float dim_S_mm;
    float zingg_IL;

    float zingg_SI;
    float scale_to_stage;
    float centroid_raw_x;
    float centroid_raw_z;

    float4 center_stage;
    int    min_ly_i;
    int    max_ly_i;
    int    pad1_2;
    int    pad1_3;
};

struct AggDrawIndirectGpu {
    uint vertex_count;
    uint instance_count;
    uint first_vertex;
    uint first_instance;
};

struct AggGenPush {
    uint64_t specs_bda;
    uint64_t recipes_bda;
    uint64_t verts_bda;
    uint64_t stats_bda;
    uint64_t indirect_bda;
    uint     stone_count;
    uint     pad0;
};

// ============================================================================
// GPU PRNG & 3D Procedural Rock Noise (PCG + Smooth Gradient + 3D Worley)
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
    uint h  = (q.x ^ q.y ^ q.z) * 1597334673u;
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

float fbm3(float3 p) {
    float sum = 0.0;
    float amp = 0.5;
    [loop]
    for (int k = 0; k < 4; ++k) {
        sum += amp * (vnoise3(p) * 2.0 - 1.0);
        p = p * 2.07 + float3(17.3, 31.1, 11.7);
        amp *= 0.48;
    }
    return sum;
}

// Returns float3(f1_dist, f2_dist, cell_hash01)
float3 worley3d(float3 p) {
    float3 ip = floor(p);
    float3 fp = frac(p);
    float  d1 = 10.0;
    float  d2 = 10.0;
    float  id = 0.0;
    [loop]
    for (int dz = -1; dz <= 1; ++dz) {
        [loop]
        for (int dy = -1; dy <= 1; ++dy) {
            [loop]
            for (int dx = -1; dx <= 1; ++dx) {
                float3 o  = float3(float(dx), float(dy), float(dz));
                float3 h  = hash33(ip + o);
                float3 dv = o + (0.12 + 0.76 * h) - fp;
                float  dd = dot(dv, dv);
                if (dd < d1) {
                    d2 = d1;
                    d1 = dd;
                    id = h.x;
                } else if (dd < d2) {
                    d2 = dd;
                }
            }
        }
    }
    return float3(sqrt(d1), sqrt(d2), id);
}

// ============================================================================
// Canonical Unit Icosahedron (100% GPU Mathematical Evaluation, Zero CPU Mesh!)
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
    // 20 outward CCW faces verified on the unit sphere (dot(cross(B-A, C-A), A) > 0)
    static const uint3 k_f[20] = {
        uint3( 0, 11,  5), uint3( 0,  5,  1), uint3( 0,  1,  7), uint3( 0,  7, 10), uint3( 0, 10, 11),
        uint3( 1,  5,  9), uint3( 5, 11,  4), uint3(11, 10,  2), uint3(10,  7,  6), uint3( 7,  1,  8),
        uint3( 3,  9,  4), uint3( 3,  4,  2), uint3( 3,  2,  6), uint3( 3,  6,  8), uint3( 3,  8,  9),
        uint3( 4,  9,  5), uint3( 2,  4, 11), uint3( 6,  2, 10), uint3( 8,  6,  7), uint3( 9,  8,  1),
    };
    return k_f[f];
}

// Exact bit-identical shared-edge subdivision direction on S^2!
float3 ico_subdiv_dir(uint face_idx, uint r, uint c) {
    uint3 fi = ico_face(face_idx);
    float3 A = ico_vertex(fi.x);
    float3 B = ico_vertex(fi.y);
    float3 C = ico_vertex(fi.z);
    float wA = float(AGG_ICO_SUBDIV - r);
    float wB = float(r - c);
    float wC = float(c);
    // Commutative linear blend guarantees identical float3 on shared edges between adjacent faces!
    return normalize(A * wA + B * wB + C * wC);
}

// ============================================================================
// Core GPU Real Coarse Aggregate Surface Evaluator
//   Evaluates dual-space polyhedral cleavage + concave quarry spall scoops
//   + geological bedding/vesicles/micro-relief + Zingg anisotropy & quarry pose!
// ============================================================================

struct RockEval {
    float3 pos_world;  // Oriented raw rock position before stage grounding
    float3 local_norm; // Local rock coords for 3D petrology
    float  edge_wear;  // [0..1] ridge wear, or negative if inside fresh conchoidal fracture scoop!
    float  cavity_ao;  // [0.25..1.0] concave/vesicle occlusion
};

float smin_cubic(float a, float b, float k) {
    float h = max(k - abs(a - b), 0.0) / max(k, 1.0e-5);
    return min(a, b) - h * h * h * k * (1.0 / 6.0);
}

RockEval eval_rock_surface(AggregateSpecGpu *sp, AggregateRecipeGpu *rc, float3 u) {
    uint pcnt = min(sp->plane_count, AGG_MAX_PLANES);
    float beta = max(sp->shape_params.x, 4.0);

    // 1. Dual Reciprocal Polyhedral Cleavage: inv_r(u) = smax_k( max(dot(u, n_k), 0) / d_k )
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

    // Edge / dihedral ridge proximity (high along sharp cleavage intersections!)
    float gap       = max(q_max1 - q_max2, 0.0) / max(q_max1, 0.1);
    float edge_wear = exp(-18.0 * gap) * sp->extra.w;
    float cavity_ao = 1.0;

    // 2. Concave Quarry Spalls & Conchoidal Fracture Scars (finite-slope irregular scars -> ZERO cliff tearing!)
    uint scnt = min(sp->scoop_count, AGG_MAX_SCOOPS);
    float scoop_depth = sp->shape_params.y;
    float conch_hit   = 0.0;
    uint  s_seed      = sp->seed;
    uint  gkind       = sp->geology_kind;
    float3 seed_off = float3(float(s_seed & 255u) * 0.37,
                             float((s_seed >> 8u) & 255u) * 0.29,
                             float((s_seed >> 16u) & 255u) * 0.43);
    if (scnt > 0u && scoop_depth > 0.001) {
        float r_poly = r;
        [loop]
        for (uint m = 0u; m < scnt; ++m) {
            float4 sc    = rc->scoops[m]; // xyz = unit scoop center dir, w = angular chord half-width [0.32..0.72]
            float  chord = length(u - sc.xyz);
            // Fast trigonometric rock-fracture warp (keeps shader compile instant & scars organically irregular!)
            float  mf    = float(m) * 2.17 + seed_off.x;
            float  warp  = 0.14 * sin(u.x * 7.3 + mf) * cos(u.y * 6.7 - mf)
                         + 0.10 * sin(u.z * 9.1 + u.x * 5.3 + mf * 0.7);
            float  w_warp = sc.w * (1.0 + warp);
            if (chord < w_warp) {
                float t = 1.0 - (chord / max(w_warp, 0.08)); // 0 at lip -> 1 at scoop center
                // Flint gets crisper conchoidal dish profile; quarry rock gets smoother shallow flake spall
                float profile = (gkind == AGG_GEO_FLINT_CONCHOIDAL)
                              ? (t * t * (2.1 - 1.1 * t))
                              : (t * t * (3.0 - 2.0 * t));
                float cut = r_poly * scoop_depth * profile;
                // Concentric conchoidal wave ripples radiating gently inside Flint flake scars!
                if (gkind == AGG_GEO_FLINT_CONCHOIDAL) {
                    cut += r_poly * 0.012 * sin(chord * 42.0) * t * (1.0 - t * 0.5);
                }
                r -= cut;
                cavity_ao *= saturate(1.0 - profile * 0.42);
                conch_hit  = max(conch_hit, smoothstep(0.08, 0.45, t));
                // Subtle bright chipped edge right along the spall lip!
                float lip = smoothstep(0.0, 0.16, t) * smoothstep(0.35, 0.12, t);
                edge_wear = max(edge_wear, lip * sp->extra.w * 0.85);
            }
        }
    }

    // 3. Geological Micro-Geometry (Bedding Steps, Cellular Micro-Fractures, Volcanic Vesicles)
    float3 p_n = u * r + seed_off;

    // 3a. Laminar slate/limestone stepped cleavage terraces along local Y bedding axis
    if (sp->extra.x > 0.001) {
        float y_bed = u.y * r;
        float freq  = (gkind == AGG_GEO_SLATE_FLAKY) ? 26.0 : 12.0;
        float ph    = y_bed * freq + 0.55 * fbm3(p_n * 2.4);
        float step_wave = sin(ph) + 0.35 * sin(2.0 * ph);
        // Stronger step ledges along the broken side rims (where |u.y| is smaller!)
        float side_mask = saturate(1.15 - abs(u.y) * 1.15);
        r += sp->extra.x * step_wave * side_mask;
        cavity_ao *= (1.0 - 0.22 * saturate(-step_wave) * side_mask * saturate(sp->extra.x * 18.0));
    }

    // 3b. 3D Volcanic Gas Vesicles (actual deep 3D cavities in Scoria!)
    if (sp->extra.y > 0.001) {
        float3 w_big = worley3d(p_n * 5.2);
        float3 w_sml = worley3d(p_n * 11.5 + float3(5.1, 2.7, 8.3));
        float pore1  = smoothstep(0.46, 0.07, w_big.x);
        float pore2  = smoothstep(0.42, 0.08, w_sml.x);
        // Only open pores on ~65% of cells so ridges remain between volcanic cavities!
        float mask1  = step(0.32, w_big.z);
        float mask2  = step(0.40, w_sml.z);
        float v_cut  = sp->extra.y * (pore1 * mask1 * 0.85 + pore2 * mask2 * 0.48);
        r -= v_cut;
        cavity_ao *= saturate(1.0 - (pore1 * mask1 * 0.65 + pore2 * mask2 * 0.45));
    }

    // 3c. Crystalline / Quarry Fracture Micro-Relief
    float micro = sp->shape_params.z;
    if (micro > 0.0005) {
        float3 wc = worley3d(p_n * 4.6);
        float ridge = saturate(wc.y - wc.x); // Sharp cellular rock micro-facets
        float f_det = fbm3(p_n * 3.8);
        // River cobble uses ultra-smooth low-frequency water-worn undulation instead of sharp ridges
        if (gkind == AGG_GEO_RIVER_COBBLE) {
            r += micro * (0.65 * fbm3(p_n * 1.6) + 0.25 * f_det);
        } else {
            r += micro * (0.55 * (ridge * 2.0 - 0.6) + 0.45 * f_det);
            cavity_ao *= saturate(1.0 - 0.16 * (1.0 - ridge) * saturate(micro * 16.0));
        }
    }

    // Slight natural flattened resting bias on River Cobble (real river stones settle oblate-flat!)
    float3 p = u * max(r, 0.18);
    if (gkind == AGG_GEO_RIVER_COBBLE) {
        // Gentle asymmetric kidney/streamline curvature
        p.y -= 0.07 * p.x * p.x;
        p.z += 0.08 * sin(p.x * 2.1 + seed_off.x);
    }

    // 4. Anisotropic Zingg Shape Tensor (L : I : S) + Asymmetric Wedge Taper
    float wedge = sp->extra.z;
    if (abs(wedge) > 0.001) {
        float along = dot(normalize(p + float3(1.0e-5)), rc->taper_axis.xyz);
        float tfac  = clamp(1.0 + wedge * along, 0.24, 1.48);
        // Taper thickness axis (Y) & slight width taper to create true sharp blades/wedges!
        p.y *= tfac;
        p.z *= lerp(1.0, tfac, 0.35);
    }

    p *= sp->zingg_scale.xyz;

    // Store normalized pre-rotation local coords for seamless 3D mineral crystal shading!
    float3 p_local = p;

    // 5. Rotate into random 3D quarry/resting pose
    float3 p_rot = rc->rot_col0.xyz * p.x + rc->rot_col1.xyz * p.y + rc->rot_col2.xyz * p.z;

    RockEval out_r;
    out_r.pos_world  = p_rot;
    out_r.local_norm = p_local;
    // Encode fresh conchoidal fracture scoop as negative edge_wear for Flint's glossy interior vs chalky cortex!
    out_r.edge_wear  = (gkind == AGG_GEO_FLINT_CONCHOIDAL && conch_hit > 0.22)
                     ? -conch_hit
                     : saturate(edge_wear);
    out_r.cavity_ao  = clamp(cavity_ao, 0.22, 1.0);
    return out_r;
}

#endif /* AGG_COMMON_SLANG */
