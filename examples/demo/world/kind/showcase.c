#include "world/world_int.h"
#include "world/kind/human_sdf.h"
#include "world/kind/human_stream.h"
#include "world/kind/soft_human.h"
#include "lighting/lighting.h"
#include "scene/geom.h"
#include "scene/scene.h"
#include "texture/relief.h"
#include "texture/texture.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ============================================================================
// Stage 1 PBR Material & Articulated Humanoid Figure Showcase
// - 4 seamless 128x128 procedural PBR textures (brushed grooves, skin pores,
//   domain-warped marble/jade veining, micro-grain basalt slate)
// - 11 curated physical material presets showcasing SSS, KHR_materials_clearcoat,
//   KHR_materials_anisotropy, and emissive GI bounce
// - Analytic C-infinity smooth parametric PBR meshes with exact per-vertex
//   tangents (shaderball, (2,3) torusknot, double-walled amphora vase,
//   classical anatomical bust, dense UV sphere, beveled museum pedestal)
// - Articulated ECS parent-child sculpted humanoid figure in classical
//   contrapposto pose with warm SSS skin, wet clearcoat eyes, and brushed
//   anisotropic titanium collar (every joint selectable & gizmo-poseable)
// ============================================================================

static constexpr float k_pi         = 3.14159265358979323846f;
static constexpr float k_tau        = 6.28318530717958647692f;
static constexpr float k_deg_to_rad = 0.01745329251994329577f;

enum : uint32_t {
    k_showcase_node_cap = 128u,
    k_showcase_prim_cap = 160u,
    k_tex_dim           = 128u,
};

typedef enum ShowcaseMatId : uint32_t {
    SHM_SKIN = 0u,
    SHM_JADE,
    SHM_MARBLE,
    SHM_CARPAINT,
    SHM_COBALT,
    SHM_GOLD,
    SHM_TITANIUM,
    SHM_COPPER,
    SHM_PORCELAIN,
    SHM_WAX,
    SHM_NEON,
    SHM_EYE_WET,
    SHM_PLINTH_DARK,
    SHM_FLAGSTONE,
    SHM_MASONRY,
    SHM_COUNT,
} ShowcaseMatId;

typedef enum ShowcaseShapeId : uint32_t {
    SHS_SPHERE = 0u,
    SHS_TORUSKNOT,
    SHS_SHADERBALL,
    SHS_VASE,
    SHS_BUST,
    SHS_PEDESTAL,
    SHS_BOX,
    SHS_CYLINDER,
    SHS_FIG_PLINTH,
    SHS_FIG_TORSO,
    SHS_FIG_COLLAR,
    SHS_FIG_HEAD,
    SHS_FIG_EYES,
    SHS_FIG_UPPER_ARM_L,
    SHS_FIG_UPPER_ARM_R,
    SHS_FIG_FOREARM_L,
    SHS_FIG_FOREARM_R,
    SHS_FIG_THIGH_L,
    SHS_FIG_THIGH_R,
    SHS_FIG_SHIN_L,
    SHS_FIG_SHIN_R,
    SHS_COUNT,
} ShowcaseShapeId;

typedef struct ShowcaseMeshCache {
    uint32_t mesh_id;
    uint32_t vert_count;
    float    local_min[3];
    float    local_max[3];
} ShowcaseMeshCache;

typedef struct ShowcasePrimSlot {
    uint32_t scene_mesh_id;
    uint32_t pbr_mat_id;
    uint32_t inst_flags;
    uint32_t vert_count;
} ShowcasePrimSlot;

typedef struct ShowcaseNode {
    bool     used;
    char     name[48];
    uint32_t first_prim;
    uint32_t prim_count;
    uint32_t total_verts;
    bool     spinning;
    float    spin_speed_rad_s;
    uint32_t last_time_ms;
    bool     have_time;
    int32_t  soft_part;      // -1 = rigid; 0..SOFT_PART_COUNT-1 = GPU RBF deformable body part
    bool     is_soft_driver; // True on Figure_Torso to step unified GPU AVBD soft lattice once/tick
    bool     streamed_human; // True when rendered via Stage 3 out-of-core .hpack io_uring streamer
} ShowcaseNode;

static ShowcaseNode      s_nodes[k_showcase_node_cap];
static uint32_t          s_node_count = 0u;
static ShowcasePrimSlot  s_prims[k_showcase_prim_cap];
static uint32_t          s_prim_count = 0u;
static ShowcaseMeshCache s_meshes[SHS_COUNT];
static uint32_t          s_mats[SHM_COUNT];
static bool              s_mat_ready[SHM_COUNT];
static uint32_t          s_tex_brushed_nrm = K_TEX_INVALID;
static uint32_t          s_tex_skin_nrm    = K_TEX_INVALID;
static uint32_t          s_tex_marble_base = K_TEX_INVALID;
static uint32_t          s_tex_slate_nrm   = K_TEX_INVALID;
static uint32_t          s_tex_slate_occ   = K_TEX_INVALID;
static bool              s_assets_ready    = false;
static const WorldOps    s_ops;

// ---------------------------------------------------------------------------
// Math & Periodic Noise Utilities
// ---------------------------------------------------------------------------

static float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static float smoothstepf(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

static float gaussf(float x, float center, float sigma) {
    float d = (x - center) / sigma;
    return expf(-0.5f * d * d);
}

static float wrap_angle_diff(float a, float b) {
    float d = a - b;
    while (d >  k_pi) d -= k_tau;
    while (d < -k_pi) d += k_tau;
    return d;
}

static uint32_t hash2i(int32_t x, int32_t y, uint32_t seed) {
    uint32_t h = (uint32_t)x * 374761393u + (uint32_t)y * 668265263u + seed * 1442695041u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

static float hash2f(int32_t x, int32_t y, uint32_t seed) {
    return (float)(hash2i(x, y, seed) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

static float periodic_vnoise(float u, float v, int32_t period_x, int32_t period_y, uint32_t seed) {
    float fx = u * (float)period_x;
    float fy = v * (float)period_y;
    int32_t ix = (int32_t)floorf(fx);
    int32_t iy = (int32_t)floorf(fy);
    float tx = fx - (float)ix;
    float ty = fy - (float)iy;
    tx = tx * tx * (3.0f - 2.0f * tx);
    ty = ty * ty * (3.0f - 2.0f * ty);

    int32_t x0 = ((ix % period_x) + period_x) % period_x;
    int32_t y0 = ((iy % period_y) + period_y) % period_y;
    int32_t x1 = (x0 + 1) % period_x;
    int32_t y1 = (y0 + 1) % period_y;

    float v00 = hash2f(x0, y0, seed);
    float v10 = hash2f(x1, y0, seed);
    float v01 = hash2f(x0, y1, seed);
    float v11 = hash2f(x1, y1, seed);
    float a = v00 + (v10 - v00) * tx;
    float b = v01 + (v11 - v01) * tx;
    return a + (b - a) * ty;
}

static float periodic_fbm(float u, float v, int32_t base_p, uint32_t seed) {
    float sum = 0.0f;
    float amp = 0.5f;
    int32_t p = base_p;
    for (uint32_t oct = 0u; oct < 4u; ++oct) {
        sum += amp * periodic_vnoise(u, v, p, p, seed + oct * 31u);
        p *= 2;
        amp *= 0.5f;
    }
    return sum;
}

static uint8_t to_u8(float x) {
    int32_t v = (int32_t)(clampf(x, 0.0f, 1.0f) * 255.0f + 0.5f);
    return (uint8_t)v;
}

static uint32_t build_nh_tex_from_height(const float *h, uint32_t dim, float strength) {
    uint8_t *nh = nullptr;
    if (texture_relief_bake_nh_from_height(h, dim, strength, &nh, nullptr) != 0 || nh == nullptr) {
        return K_TEX_FLAT_NORMAL;
    }
    uint32_t tid = texture_create_rgba8(nh, dim, dim, false);
    free(nh);
    return tid != K_TEX_INVALID ? tid : K_TEX_FLAT_NORMAL;
}

static void init_procedural_textures(void) {
    // 1. Directional brushed-metal micro-grooves (Scharr NH Normal+Height pack)
    {
        TextureReliefPack bp = {0};
        if (texture_relief_build_brushed_metal(256u, 101u, false, &bp) == 0 && bp.nh_rgba != nullptr) {
            uint32_t t = texture_create_rgba8(bp.nh_rgba, bp.dim, bp.dim, false);
            s_tex_brushed_nrm = (t != K_TEX_INVALID) ? t : K_TEX_FLAT_NORMAL;
        } else {
            s_tex_brushed_nrm = K_TEX_FLAT_NORMAL;
        }
        texture_relief_free_pack(&bp);
    }

    // 2. Organic human skin micro-pore dimples + fine epidermal Scharr NH relief
    float *h = malloc((size_t)k_tex_dim * (size_t)k_tex_dim * sizeof(float));
    if (h != nullptr) {
        for (uint32_t y = 0u; y < k_tex_dim; ++y) {
            float v = (float)y / (float)k_tex_dim;
            for (uint32_t x = 0u; x < k_tex_dim; ++x) {
                float u = (float)x / (float)k_tex_dim;
                float f1 = periodic_vnoise(u, v, 16, 16, 303u);
                float f2 = periodic_vnoise(u, v, 32, 32, 409u);
                float f3 = periodic_vnoise(u, v, 64, 64, 521u);
                float pores = f3 * f3;
                h[y * k_tex_dim + x] = clampf(0.48f + 0.30f * (f1 - 0.5f) + 0.28f * (f2 - 0.5f) - 0.30f * pores, 0.05f, 0.98f);
            }
        }
        s_tex_skin_nrm = build_nh_tex_from_height(h, k_tex_dim, 1.35f);
        free(h);
    } else {
        s_tex_skin_nrm = K_TEX_FLAT_NORMAL;
    }

    // 3. Honed dark volcanic basalt / slate micro-grain + cavity AO relief pack
    {
        TextureReliefPack sp = {0};
        if (texture_relief_build_basalt(256u, 709u, false, &sp) == 0 && sp.nh_rgba != nullptr) {
            uint32_t tn = texture_create_rgba8(sp.nh_rgba, sp.dim, sp.dim, false);
            s_tex_slate_nrm = (tn != K_TEX_INVALID) ? tn : K_TEX_FLAT_NORMAL;
            if (sp.occ_rgba != nullptr) {
                uint32_t to = texture_create_rgba8(sp.occ_rgba, sp.dim, sp.dim, false);
                s_tex_slate_occ = (to != K_TEX_INVALID) ? to : K_TEX_WHITE_LINEAR;
            } else {
                s_tex_slate_occ = K_TEX_WHITE_LINEAR;
            }
        } else {
            s_tex_slate_nrm = K_TEX_FLAT_NORMAL;
            s_tex_slate_occ = K_TEX_WHITE_LINEAR;
        }
        texture_relief_free_pack(&sp);
    }

    // 4. Domain-warped Carrara marble / Imperial jade veining (sRGB base texture)
    uint8_t *rgba = malloc((size_t)k_tex_dim * (size_t)k_tex_dim * 4u);
    if (rgba != nullptr) {
        for (uint32_t y = 0u; y < k_tex_dim; ++y) {
            float v = (float)y / (float)k_tex_dim;
            for (uint32_t x = 0u; x < k_tex_dim; ++x) {
                float u = (float)x / (float)k_tex_dim;
                float w1 = periodic_fbm(u, v, 4, 811u);
                float w2 = periodic_fbm(u + 0.35f * w1, v + 0.35f * w1, 4, 919u);
                float band = sinf((u * 2.0f + v * 1.0f) * k_tau + 5.2f * w2);
                float vein = powf(clampf(1.0f - fabsf(band), 0.0f, 1.0f), 6.0f);
                float cloud = 0.86f + 0.14f * w1;
                float lum   = clampf(cloud * (1.0f - 0.34f * vein), 0.42f, 1.0f);
                size_t o = ((size_t)y * (size_t)k_tex_dim + (size_t)x) * 4u;
                rgba[o + 0u] = to_u8(lum);
                rgba[o + 1u] = to_u8(lum * (1.0f - 0.02f * vein));
                rgba[o + 2u] = to_u8(clampf(lum * (1.0f + 0.03f * vein), 0.0f, 1.0f));
                rgba[o + 3u] = 255u;
            }
        }
        s_tex_marble_base = texture_create_rgba8(rgba, k_tex_dim, k_tex_dim, true);
        free(rgba);
    }
    if (s_tex_marble_base == K_TEX_INVALID) {
        s_tex_marble_base = K_TEX_WHITE_SRGB;
    }
}

static void init_materials(void) {
    const uint32_t samp_rep = texture_sampler_index(TEX_WRAP_REPEAT, TEX_WRAP_REPEAT, TEX_FILTER_LINEAR);

    // 0. SHM_SKIN: Warm human skin (SSS + micro-pores + gentle lipid clearcoat)
    {
        PbrMaterialGpu m = texture_pbr_material_default();
        m.base_color_factor[0] = 0.68f;
        m.base_color_factor[1] = 0.44f;
        m.base_color_factor[2] = 0.34f;
        m.metallic_factor      = 0.0f;
        m.roughness_factor     = 0.44f;
        m.ior                  = 1.40f;
        m.normal_scale         = 0.32f;
        m.tex_normal           = s_tex_skin_nrm;
        m.samp_normal          = samp_rep;
        m.uv_scale[0]          = 4.0f;
        m.uv_scale[1]          = 4.0f;
        m.flags                = PBR_MAT_FLAG_HAS_TANGENTS | PBR_MAT_FLAG_HAS_NORMAL |
                                 PBR_MAT_FLAG_HAS_SSS | PBR_MAT_FLAG_HAS_CLEARCOAT;
        m.coat_aniso_packed    = texture_pbr_pack_coat_aniso(0.14f, 0.36f, 0.0f, 0.0f);
        m.sss_packed           = texture_pbr_pack_sss(0.96f, 0.24f, 0.11f, 0.85f);
        s_mats[SHM_SKIN]       = texture_register_material(&m);
    }

    // 1. SHM_JADE: Imperial translucent emerald jade (strong backlit SSS + glossy wax polish)
    {
        PbrMaterialGpu m = texture_pbr_material_default();
        m.base_color_factor[0] = 0.13f;
        m.base_color_factor[1] = 0.56f;
        m.base_color_factor[2] = 0.28f;
        m.metallic_factor      = 0.0f;
        m.roughness_factor     = 0.18f;
        m.ior                  = 1.66f;
        m.tex_base             = s_tex_marble_base;
        m.samp_base            = samp_rep;
        m.uv_scale[0]          = 2.0f;
        m.uv_scale[1]          = 2.0f;
        m.flags                = PBR_MAT_FLAG_HAS_TANGENTS | PBR_MAT_FLAG_HAS_BASE_TEX |
                                 PBR_MAT_FLAG_HAS_SSS | PBR_MAT_FLAG_HAS_CLEARCOAT;
        m.coat_aniso_packed    = texture_pbr_pack_coat_aniso(0.62f, 0.07f, 0.0f, 0.0f);
        m.sss_packed           = texture_pbr_pack_sss(0.24f, 0.96f, 0.45f, 0.94f);
        s_mats[SHM_JADE]       = texture_register_material(&m);
    }

    // 2. SHM_MARBLE: Classical Carrara sculptural marble (veined + warm subsurface)
    {
        PbrMaterialGpu m = texture_pbr_material_default();
        m.base_color_factor[0] = 0.88f;
        m.base_color_factor[1] = 0.85f;
        m.base_color_factor[2] = 0.80f;
        m.metallic_factor      = 0.0f;
        m.roughness_factor     = 0.22f;
        m.ior                  = 1.50f;
        m.normal_scale         = 0.12f;
        m.tex_base             = s_tex_marble_base;
        m.samp_base            = samp_rep;
        m.tex_normal           = s_tex_slate_nrm;
        m.samp_normal          = samp_rep;
        m.uv_scale[0]          = 2.0f;
        m.uv_scale[1]          = 2.0f;
        m.flags                = PBR_MAT_FLAG_HAS_TANGENTS | PBR_MAT_FLAG_HAS_BASE_TEX |
                                 PBR_MAT_FLAG_HAS_NORMAL | PBR_MAT_FLAG_HAS_SSS |
                                 PBR_MAT_FLAG_HAS_CLEARCOAT;
        m.coat_aniso_packed    = texture_pbr_pack_coat_aniso(0.30f, 0.12f, 0.0f, 0.0f);
        m.sss_packed           = texture_pbr_pack_sss(0.95f, 0.76f, 0.56f, 0.68f);
        s_mats[SHM_MARBLE]     = texture_register_material(&m);
    }

    // 3. SHM_CARPAINT: Candy crimson metallic base + mirror dielectric clearcoat
    {
        PbrMaterialGpu m = texture_pbr_material_default();
        m.base_color_factor[0] = 0.62f;
        m.base_color_factor[1] = 0.025f;
        m.base_color_factor[2] = 0.045f;
        m.metallic_factor      = 0.82f;
        m.roughness_factor     = 0.34f;
        m.ior                  = 1.52f;
        m.flags                = PBR_MAT_FLAG_HAS_TANGENTS | PBR_MAT_FLAG_HAS_CLEARCOAT;
        m.coat_aniso_packed    = texture_pbr_pack_coat_aniso(1.0f, 0.035f, 0.0f, 0.0f);
        s_mats[SHM_CARPAINT]   = texture_register_material(&m);
    }

    // 4. SHM_COBALT: Deep sapphire metallic clearcoat
    {
        PbrMaterialGpu m = texture_pbr_material_default();
        m.base_color_factor[0] = 0.035f;
        m.base_color_factor[1] = 0.16f;
        m.base_color_factor[2] = 0.68f;
        m.metallic_factor      = 0.86f;
        m.roughness_factor     = 0.30f;
        m.ior                  = 1.52f;
        m.flags                = PBR_MAT_FLAG_HAS_TANGENTS | PBR_MAT_FLAG_HAS_CLEARCOAT;
        m.coat_aniso_packed    = texture_pbr_pack_coat_aniso(1.0f, 0.030f, 0.0f, 0.0f);
        s_mats[SHM_COBALT]     = texture_register_material(&m);
    }

    // 5. SHM_GOLD: Brushed 24K anisotropic gold
    {
        PbrMaterialGpu m = texture_pbr_material_default();
        m.base_color_factor[0] = 0.98f;
        m.base_color_factor[1] = 0.74f;
        m.base_color_factor[2] = 0.28f;
        m.metallic_factor      = 1.0f;
        m.roughness_factor     = 0.26f;
        m.normal_scale         = 0.26f;
        m.tex_normal           = s_tex_brushed_nrm;
        m.samp_normal          = samp_rep;
        m.uv_scale[0]          = 6.0f;
        m.uv_scale[1]          = 2.0f;
        m.flags                = PBR_MAT_FLAG_HAS_TANGENTS | PBR_MAT_FLAG_HAS_NORMAL |
                                 PBR_MAT_FLAG_HAS_ANISOTROPY | texture_pbr_pack_pom_flags(0.008f, 0.65f);
        m.coat_aniso_packed    = texture_pbr_pack_coat_aniso(0.0f, 0.0f, 0.84f, 0.0f);
        s_mats[SHM_GOLD]       = texture_register_material(&m);
    }

    // 6. SHM_TITANIUM: Machined brushed cool titanium
    {
        PbrMaterialGpu m = texture_pbr_material_default();
        m.base_color_factor[0] = 0.58f;
        m.base_color_factor[1] = 0.62f;
        m.base_color_factor[2] = 0.68f;
        m.metallic_factor      = 1.0f;
        m.roughness_factor     = 0.28f;
        m.normal_scale         = 0.28f;
        m.tex_normal           = s_tex_brushed_nrm;
        m.samp_normal          = samp_rep;
        m.uv_scale[0]          = 6.0f;
        m.uv_scale[1]          = 2.0f;
        m.flags                = PBR_MAT_FLAG_HAS_TANGENTS | PBR_MAT_FLAG_HAS_NORMAL |
                                 PBR_MAT_FLAG_HAS_ANISOTROPY | texture_pbr_pack_pom_flags(0.008f, 0.65f);
        m.coat_aniso_packed    = texture_pbr_pack_coat_aniso(0.0f, 0.0f, 0.86f, 0.0f);
        s_mats[SHM_TITANIUM]   = texture_register_material(&m);
    }

    // 7. SHM_COPPER: Spun rose copper (orthogonal anisotropy)
    {
        PbrMaterialGpu m = texture_pbr_material_default();
        m.base_color_factor[0] = 0.94f;
        m.base_color_factor[1] = 0.46f;
        m.base_color_factor[2] = 0.31f;
        m.metallic_factor      = 1.0f;
        m.roughness_factor     = 0.24f;
        m.normal_scale         = 0.22f;
        m.tex_normal           = s_tex_brushed_nrm;
        m.samp_normal          = samp_rep;
        m.uv_scale[0]          = 4.0f;
        m.uv_scale[1]          = 4.0f;
        m.flags                = PBR_MAT_FLAG_HAS_TANGENTS | PBR_MAT_FLAG_HAS_NORMAL |
                                 PBR_MAT_FLAG_HAS_ANISOTROPY | texture_pbr_pack_pom_flags(0.007f, 0.60f);
        m.coat_aniso_packed    = texture_pbr_pack_coat_aniso(0.0f, 0.0f, -0.82f, 0.0f);
        s_mats[SHM_COPPER]     = texture_register_material(&m);
    }

    // 8. SHM_PORCELAIN: Glazed obsidian ceramic
    {
        PbrMaterialGpu m = texture_pbr_material_default();
        m.base_color_factor[0] = 0.038f;
        m.base_color_factor[1] = 0.045f;
        m.base_color_factor[2] = 0.062f;
        m.metallic_factor      = 0.0f;
        m.roughness_factor     = 0.30f;
        m.ior                  = 1.54f;
        m.normal_scale         = 0.14f;
        m.tex_normal           = s_tex_slate_nrm;
        m.samp_normal          = samp_rep;
        m.uv_scale[0]          = 3.0f;
        m.uv_scale[1]          = 3.0f;
        m.flags                = PBR_MAT_FLAG_HAS_TANGENTS | PBR_MAT_FLAG_HAS_NORMAL |
                                 PBR_MAT_FLAG_HAS_CLEARCOAT;
        m.coat_aniso_packed    = texture_pbr_pack_coat_aniso(0.96f, 0.045f, 0.0f, 0.0f);
        s_mats[SHM_PORCELAIN]  = texture_register_material(&m);
    }

    // 9. SHM_WAX: Translucent golden beeswax / amber candle
    {
        PbrMaterialGpu m = texture_pbr_material_default();
        m.base_color_factor[0] = 0.86f;
        m.base_color_factor[1] = 0.56f;
        m.base_color_factor[2] = 0.22f;
        m.metallic_factor      = 0.0f;
        m.roughness_factor     = 0.35f;
        m.ior                  = 1.44f;
        m.flags                = PBR_MAT_FLAG_HAS_TANGENTS | PBR_MAT_FLAG_HAS_SSS |
                                 PBR_MAT_FLAG_HAS_CLEARCOAT;
        m.coat_aniso_packed    = texture_pbr_pack_coat_aniso(0.24f, 0.22f, 0.0f, 0.0f);
        m.sss_packed           = texture_pbr_pack_sss(1.0f, 0.45f, 0.08f, 0.96f);
        s_mats[SHM_WAX]        = texture_register_material(&m);
    }

    // 10. SHM_NEON: Bioluminescent cyan-teal GI emitter orb
    {
        PbrMaterialGpu m = texture_pbr_material_default();
        m.base_color_factor[0] = 0.14f;
        m.base_color_factor[1] = 0.85f;
        m.base_color_factor[2] = 1.0f;
        m.emissive_factor[0]   = 0.75f;
        m.emissive_factor[1]   = 3.40f;
        m.emissive_factor[2]   = 4.60f;
        m.metallic_factor      = 0.0f;
        m.roughness_factor     = 0.16f;
        m.flags                = PBR_MAT_FLAG_HAS_TANGENTS | PBR_MAT_FLAG_HAS_CLEARCOAT;
        m.coat_aniso_packed    = texture_pbr_pack_coat_aniso(0.88f, 0.04f, 0.0f, 0.0f);
        s_mats[SHM_NEON]       = texture_register_material(&m);
    }

    // 11. SHM_EYE_WET: Glossy dark cornea with mirror clearcoat catchlight
    {
        PbrMaterialGpu m = texture_pbr_material_default();
        m.base_color_factor[0] = 0.025f;
        m.base_color_factor[1] = 0.038f;
        m.base_color_factor[2] = 0.048f;
        m.metallic_factor      = 0.0f;
        m.roughness_factor     = 0.08f;
        m.ior                  = 1.38f;
        m.flags                = PBR_MAT_FLAG_HAS_TANGENTS | PBR_MAT_FLAG_HAS_CLEARCOAT;
        m.coat_aniso_packed    = texture_pbr_pack_coat_aniso(1.0f, 0.015f, 0.0f, 0.0f);
        s_mats[SHM_EYE_WET]    = texture_register_material(&m);
    }

    // 12. SHM_PLINTH_DARK: Honed dark basalt/graphite museum pedestal with micro-relief POM
    {
        PbrMaterialGpu m = texture_pbr_material_default();
        m.base_color_factor[0] = 0.088f;
        m.base_color_factor[1] = 0.098f;
        m.base_color_factor[2] = 0.118f;
        m.metallic_factor      = 0.56f;
        m.roughness_factor     = 0.34f;
        m.normal_scale         = 0.42f;
        m.occlusion_strength   = 0.85f;
        m.tex_normal           = s_tex_slate_nrm;
        m.samp_normal          = samp_rep;
        m.tex_occ              = s_tex_slate_occ;
        m.samp_occ             = samp_rep;
        m.uv_scale[0]          = 3.0f;
        m.uv_scale[1]          = 2.0f;
        m.flags                = PBR_MAT_FLAG_HAS_TANGENTS | PBR_MAT_FLAG_HAS_NORMAL |
                                 PBR_MAT_FLAG_HAS_OCC |
                                 PBR_MAT_FLAG_HAS_ANISOTROPY | PBR_MAT_FLAG_HAS_CLEARCOAT |
                                 texture_pbr_pack_pom_flags(0.014f, 0.78f);
        m.coat_aniso_packed    = texture_pbr_pack_coat_aniso(0.30f, 0.14f, 0.48f, 0.0f);
        s_mats[SHM_PLINTH_DARK] = texture_register_material(&m);
    }

    for (uint32_t i = 0u; i <= (uint32_t)SHM_PLINTH_DARK; ++i) {
        s_mat_ready[i] = true;
    }
}

static uint32_t upload_showcase_relief_mat(const TextureReliefPack *p,
                                           float uv_sx, float uv_sy,
                                           float normal_scale, float occ_strength,
                                           float pom_depth, float pom_shadow) {
    const uint32_t samp_rep = texture_sampler_index(TEX_WRAP_REPEAT, TEX_WRAP_REPEAT, TEX_FILTER_LINEAR);
    PbrMaterialGpu m = texture_pbr_material_default();
    uint32_t flags = PBR_MAT_FLAG_HAS_TANGENTS;
    if (p->albedo_rgba != nullptr) {
        uint32_t t = texture_create_rgba8(p->albedo_rgba, p->dim, p->dim, true);
        if (t != K_TEX_INVALID) { m.tex_base = t; m.samp_base = samp_rep; flags |= PBR_MAT_FLAG_HAS_BASE_TEX; }
    }
    if (p->mr_rgba != nullptr) {
        uint32_t t = texture_create_rgba8(p->mr_rgba, p->dim, p->dim, false);
        if (t != K_TEX_INVALID) { m.tex_mr = t; m.samp_mr = samp_rep; flags |= PBR_MAT_FLAG_HAS_MR_TEX; }
    }
    if (p->nh_rgba != nullptr) {
        uint32_t t = texture_create_rgba8(p->nh_rgba, p->dim, p->dim, false);
        if (t != K_TEX_INVALID) { m.tex_normal = t; m.samp_normal = samp_rep; flags |= PBR_MAT_FLAG_HAS_NORMAL; }
    }
    if (p->occ_rgba != nullptr) {
        uint32_t t = texture_create_rgba8(p->occ_rgba, p->dim, p->dim, false);
        if (t != K_TEX_INVALID) { m.tex_occ = t; m.samp_occ = samp_rep; flags |= PBR_MAT_FLAG_HAS_OCC; }
    }
    m.metallic_factor  = 1.0f;
    m.roughness_factor = 1.0f;
    m.normal_scale       = normal_scale;
    m.occlusion_strength = occ_strength;
    m.uv_scale[0]      = uv_sx;
    m.uv_scale[1]      = uv_sy;
    m.flags            = flags | texture_pbr_pack_pom_flags(pom_depth, pom_shadow);
    return texture_register_material(&m);
}

static uint32_t ensure_showcase_mat(ShowcaseMatId id) {
    if ((uint32_t)id >= (uint32_t)SHM_COUNT) {
        return s_mats[SHM_PLINTH_DARK];
    }
    if (s_mat_ready[id]) {
        return s_mats[id];
    }
    if (id == SHM_FLAGSTONE) {
        TextureReliefPack p = {0};
        if (texture_relief_build_flagstone(256u, 1103u, &p) == 0) {
            s_mats[id] = upload_showcase_relief_mat(&p, 2.0f, 2.0f, 1.0f, 0.90f, 0.032f, 0.90f);
        } else {
            s_mats[id] = s_mats[SHM_PLINTH_DARK];
        }
        texture_relief_free_pack(&p);
        s_mat_ready[id] = true;
    } else if (id == SHM_MASONRY) {
        TextureReliefPack p = {0};
        if (texture_relief_build_masonry(256u, 1217u, &p) == 0) {
            s_mats[id] = upload_showcase_relief_mat(&p, 2.0f, 2.0f, 0.95f, 0.88f, 0.022f, 0.86f);
        } else {
            s_mats[id] = s_mats[SHM_PLINTH_DARK];
        }
        texture_relief_free_pack(&p);
        s_mat_ready[id] = true;
    }
    return s_mats[id];
}

static void ensure_assets_ready(void) {
    if (s_assets_ready) {
        return;
    }
    world_scene_assets_acquire_mark();
    (void)texture_ensure_ready();
    init_procedural_textures();
    init_materials();
    for (uint32_t i = 0u; i < SHS_COUNT; ++i) {
        s_meshes[i].mesh_id = K_SCENE_INVALID_MESH;
    }
    s_assets_ready = true;
}

// ---------------------------------------------------------------------------
// Generic Analytic Smooth Parametric Surface -> PBR Meshlet Builder
// ---------------------------------------------------------------------------

typedef void (*ParamSurfFn)(float u, float v, float out_p[3], const void *ctx);

static void eval_grid_vertex(ParamSurfFn fn, const void *ctx,
                             float u, float v, bool wrap_u,
                             float u_tile, float v_tile,
                             ScenePbrCorner *out) {
    float p[3];
    fn(u, v, p, ctx);

    const float eu = 0.0020f;
    const float ev = 0.0020f;
    float um = u - eu;
    float up = u + eu;
    if (wrap_u) {
        if (um < 0.0f) um += 1.0f;
        if (up > 1.0f) up -= 1.0f;
    } else {
        um = clampf(um, 0.0f, 1.0f);
        up = clampf(up, 0.0f, 1.0f);
    }
    float vm = clampf(v - ev, 0.0f, 1.0f);
    float vp = clampf(v + ev, 0.0f, 1.0f);

    // Avoid degenerate pole derivative by nudging v slightly inward for tangents
    float v_tan = clampf(v, 0.004f, 0.996f);
    float p_um[3], p_up[3], p_vm[3], p_vp[3];
    fn(um, v_tan, p_um, ctx);
    fn(up, v_tan, p_up, ctx);
    fn(u, vm, p_vm, ctx);
    fn(u, vp, p_vp, ctx);

    float du[3] = { p_up[0] - p_um[0], p_up[1] - p_um[1], p_up[2] - p_um[2] };
    float dv[3] = { p_vp[0] - p_vm[0], p_vp[1] - p_vm[1], p_vp[2] - p_vm[2] };

    float nx = du[1] * dv[2] - du[2] * dv[1];
    float ny = du[2] * dv[0] - du[0] * dv[2];
    float nz = du[0] * dv[1] - du[1] * dv[0];
    float nlen = sqrtf(nx * nx + ny * ny + nz * nz);
    if (nlen > 1.0e-9f) {
        nx /= nlen; ny /= nlen; nz /= nlen;
    } else {
        nx = 0.0f; ny = 0.0f; nz = (v < 0.5f) ? -1.0f : 1.0f;
    }

    // Orthonormal smooth per-vertex tangent aligned with dP/du
    float ndu = nx * du[0] + ny * du[1] + nz * du[2];
    float tx = du[0] - nx * ndu;
    float ty = du[1] - ny * ndu;
    float tz = du[2] - nz * ndu;
    float tlen = sqrtf(tx * tx + ty * ty + tz * tz);
    if (tlen > 1.0e-8f) {
        tx /= tlen; ty /= tlen; tz /= tlen;
    } else {
        float ax = fabsf(nx) < 0.9f ? 1.0f : 0.0f;
        float ay = fabsf(nx) < 0.9f ? 0.0f : 1.0f;
        tx = ny * 0.0f - nz * ay;
        ty = nz * ax   - nx * 0.0f;
        tz = nx * ay   - ny * ax;
        tlen = sqrtf(tx * tx + ty * ty + tz * tz);
        if (tlen > 1.0e-8f) {
            tx /= tlen; ty /= tlen; tz /= tlen;
        } else {
            tx = 1.0f; ty = 0.0f; tz = 0.0f;
        }
    }
    float bx = ny * tz - nz * ty;
    float by = nz * tx - nx * tz;
    float bz = nx * ty - ny * tx;
    float tw = (bx * dv[0] + by * dv[1] + bz * dv[2]) < 0.0f ? -1.0f : 1.0f;

    *out = (ScenePbrCorner){
        .x = p[0], .y = p[1], .z = p[2],
        .nx = nx, .ny = ny, .nz = nz,
        .tx = tx, .ty = ty, .tz = tz, .tw = tw,
        .u = u * u_tile, .v = v * v_tile,
        .r = 1.0f, .g = 1.0f, .b = 1.0f, .a = 1.0f,
    };
}

static bool tri_non_degenerate(const ScenePbrCorner *a, const ScenePbrCorner *b, const ScenePbrCorner *c) {
    float e1x = b->x - a->x, e1y = b->y - a->y, e1z = b->z - a->z;
    float e2x = c->x - a->x, e2y = c->y - a->y, e2z = c->z - a->z;
    float cx = e1y * e2z - e1z * e2y;
    float cy = e1z * e2x - e1x * e2z;
    float cz = e1x * e2y - e1y * e2x;
    return (cx * cx + cy * cy + cz * cz) > 1.0e-10f;
}

static ShowcaseMeshCache build_parametric_mesh(ParamSurfFn fn, const void *ctx,
                                               uint32_t nu, uint32_t nv, bool wrap_u,
                                               float u_tile, float v_tile,
                                               uint32_t proxy_kind) {
    ShowcaseMeshCache res = { .mesh_id = K_SCENE_INVALID_MESH };
    const uint32_t stride = nu + 1u;
    ScenePbrCorner *grid  = malloc((size_t)stride * (size_t)(nv + 1u) * sizeof(ScenePbrCorner));
    ScenePbrCorner *tris  = malloc((size_t)nu * (size_t)nv * 6u * sizeof(ScenePbrCorner));
    if (grid == nullptr || tris == nullptr) {
        free(grid);
        free(tris);
        return res;
    }

    res.local_min[0] = res.local_min[1] = res.local_min[2] =  1.0e30f;
    res.local_max[0] = res.local_max[1] = res.local_max[2] = -1.0e30f;

    for (uint32_t j = 0u; j <= nv; ++j) {
        float v = (float)j / (float)nv;
        for (uint32_t i = 0u; i <= nu; ++i) {
            float u = (float)i / (float)nu;
            ScenePbrCorner *c = &grid[j * stride + i];
            eval_grid_vertex(fn, ctx, u, v, wrap_u, u_tile, v_tile, c);
            if (c->x < res.local_min[0]) res.local_min[0] = c->x;
            if (c->y < res.local_min[1]) res.local_min[1] = c->y;
            if (c->z < res.local_min[2]) res.local_min[2] = c->z;
            if (c->x > res.local_max[0]) res.local_max[0] = c->x;
            if (c->y > res.local_max[1]) res.local_max[1] = c->y;
            if (c->z > res.local_max[2]) res.local_max[2] = c->z;
        }
    }

    uint32_t out_n = 0u;
    for (uint32_t j = 0u; j < nv; ++j) {
        for (uint32_t i = 0u; i < nu; ++i) {
            const ScenePbrCorner *p00 = &grid[j * stride + i];
            const ScenePbrCorner *p10 = &grid[j * stride + i + 1u];
            const ScenePbrCorner *p11 = &grid[(j + 1u) * stride + i + 1u];
            const ScenePbrCorner *p01 = &grid[(j + 1u) * stride + i];
            if (tri_non_degenerate(p00, p10, p11)) {
                tris[out_n++] = *p00;
                tris[out_n++] = *p10;
                tris[out_n++] = *p11;
            }
            if (tri_non_degenerate(p00, p11, p01)) {
                tris[out_n++] = *p00;
                tris[out_n++] = *p11;
                tris[out_n++] = *p01;
            }
        }
    }

    res.mesh_id    = scene_register_mesh_pbr(tris, out_n, true, true);
    res.vert_count = out_n;
    if (res.mesh_id != K_SCENE_INVALID_MESH) {
        const float half_ext[3] = {
            fmaxf(0.5f * (res.local_max[0] - res.local_min[0]), 2.0f),
            fmaxf(0.5f * (res.local_max[1] - res.local_min[1]), 2.0f),
            fmaxf(0.5f * (res.local_max[2] - res.local_min[2]), 2.0f),
        };
        scene_set_mesh_proxy_shape(res.mesh_id, proxy_kind, half_ext);
    }

    free(grid);
    free(tris);
    return res;
}

// ---------------------------------------------------------------------------
// Parametric Sculpted Showcase Surfaces (Z-up, front faces -Y)
// ---------------------------------------------------------------------------

// 1. High-resolution UV sphere (r = 68, resting on z = 0)
static void eval_sphere(float u, float v, float out_p[3], const void *ctx) {
    (void)ctx;
    constexpr float r = 68.0f;
    float phi   = u * k_tau;
    float theta = (v - 0.5f) * k_pi;
    float ct    = cosf(theta);
    out_p[0]    = r * ct * cosf(phi);
    out_p[1]    = r * ct * sinf(phi);
    out_p[2]    = r + r * sinf(theta);
}

// 2. (2, 3) Trefoil Torus Knot (anisotropic brushed-metal showcase, resting on z = 0)
static void knot_centerline(float t, float out_c[3]) {
    constexpr float R = 48.0f;
    constexpr float a = 21.0f;
    float c2 = cosf(2.0f * t);
    float s2 = sinf(2.0f * t);
    float c3 = cosf(3.0f * t);
    float s3 = sinf(3.0f * t);
    float r  = R + a * c3;
    out_c[0] = r * c2;
    out_c[1] = r * s2;
    out_c[2] = 30.0f * s3 + 52.0f;
}

static ShowcaseMeshCache build_torusknot_mesh(void) {
    constexpr uint32_t nu = 96u;
    constexpr uint32_t nv = 18u;
    constexpr float tube_r = 15.5f;

    ShowcaseMeshCache res = { .mesh_id = K_SCENE_INVALID_MESH };
    const uint32_t stride = nu + 1u;
    ScenePbrCorner *grid  = malloc((size_t)stride * (size_t)(nv + 1u) * sizeof(ScenePbrCorner));
    ScenePbrCorner *tris  = malloc((size_t)nu * (size_t)nv * 6u * sizeof(ScenePbrCorner));
    if (grid == nullptr || tris == nullptr) {
        free(grid);
        free(tris);
        return res;
    }

    // Parallel-transport (Bishop) framing along closed trefoil curve for twist-free anisotropy
    float centers[nu + 1u][3];
    float tangents[nu + 1u][3];
    float normals[nu + 1u][3];
    float binorms[nu + 1u][3];

    for (uint32_t i = 0u; i <= nu; ++i) {
        float t = ((float)i / (float)nu) * k_tau;
        knot_centerline(t, centers[i]);
        float pm[3], pp[3];
        knot_centerline(t - 0.002f, pm);
        knot_centerline(t + 0.002f, pp);
        float tx = pp[0] - pm[0], ty = pp[1] - pm[1], tz = pp[2] - pm[2];
        float inv = 1.0f / sqrtf(tx * tx + ty * ty + tz * tz);
        tangents[i][0] = tx * inv;
        tangents[i][1] = ty * inv;
        tangents[i][2] = tz * inv;
    }

    // Initial normal perpendicular to tangent[0]
    {
        float ref[3] = { 0.0f, 0.0f, 1.0f };
        float d = ref[0] * tangents[0][0] + ref[1] * tangents[0][1] + ref[2] * tangents[0][2];
        float nx = ref[0] - d * tangents[0][0];
        float ny = ref[1] - d * tangents[0][1];
        float nz = ref[2] - d * tangents[0][2];
        float inv = 1.0f / sqrtf(nx * nx + ny * ny + nz * nz);
        normals[0][0] = nx * inv; normals[0][1] = ny * inv; normals[0][2] = nz * inv;
        binorms[0][0] = tangents[0][1] * normals[0][2] - tangents[0][2] * normals[0][1];
        binorms[0][1] = tangents[0][2] * normals[0][0] - tangents[0][0] * normals[0][2];
        binorms[0][2] = tangents[0][0] * normals[0][1] - tangents[0][1] * normals[0][0];
    }

    for (uint32_t i = 1u; i <= nu; ++i) {
        float *t0 = tangents[i - 1u];
        float *t1 = tangents[i];
        float bx = t0[1] * t1[2] - t0[2] * t1[1];
        float by = t0[2] * t1[0] - t0[0] * t1[2];
        float bz = t0[0] * t1[1] - t0[1] * t1[0];
        float blen = sqrtf(bx * bx + by * by + bz * bz);
        float nx = normals[i - 1u][0], ny = normals[i - 1u][1], nz = normals[i - 1u][2];
        if (blen > 1.0e-7f) {
            bx /= blen; by /= blen; bz /= blen;
            float dot = clampf(t0[0] * t1[0] + t0[1] * t1[1] + t0[2] * t1[2], -1.0f, 1.0f);
            float ang = acosf(dot);
            float ca = cosf(ang), sa = sinf(ang);
            float bdn = bx * nx + by * ny + bz * nz;
            float cx = by * nz - bz * ny;
            float cy = bz * nx - bx * nz;
            float cz = bx * ny - by * nx;
            nx = nx * ca + cx * sa + bx * bdn * (1.0f - ca);
            ny = ny * ca + cy * sa + by * bdn * (1.0f - ca);
            nz = nz * ca + cz * sa + bz * bdn * (1.0f - ca);
        }
        // Re-orthogonalize against t1
        float d = nx * t1[0] + ny * t1[1] + nz * t1[2];
        nx -= d * t1[0]; ny -= d * t1[1]; nz -= d * t1[2];
        float inv = 1.0f / sqrtf(nx * nx + ny * ny + nz * nz);
        normals[i][0] = nx * inv; normals[i][1] = ny * inv; normals[i][2] = nz * inv;
        binorms[i][0] = t1[1] * normals[i][2] - t1[2] * normals[i][1];
        binorms[i][1] = t1[2] * normals[i][0] - t1[0] * normals[i][2];
        binorms[i][2] = t1[0] * normals[i][1] - t1[1] * normals[i][0];
    }

    // Distribute closure twist smoothly so seam i==0 and i==nu match identically
    float close_c = clampf(normals[nu][0] * normals[0][0] + normals[nu][1] * normals[0][1] +
                           normals[nu][2] * normals[0][2], -1.0f, 1.0f);
    float close_s = normals[nu][0] * binorms[0][0] + normals[nu][1] * binorms[0][1] +
                    normals[nu][2] * binorms[0][2];
    float twist_total = atan2f(close_s, close_c);

    res.local_min[0] = res.local_min[1] = res.local_min[2] =  1.0e30f;
    res.local_max[0] = res.local_max[1] = res.local_max[2] = -1.0e30f;

    for (uint32_t i = 0u; i <= nu; ++i) {
        float u = (float)i / (float)nu;
        float tw_ang = -twist_total * u;
        float ct = cosf(tw_ang), st = sinf(tw_ang);
        float n_adj[3] = {
            normals[i][0] * ct + binorms[i][0] * st,
            normals[i][1] * ct + binorms[i][1] * st,
            normals[i][2] * ct + binorms[i][2] * st,
        };
        float b_adj[3] = {
            -normals[i][0] * st + binorms[i][0] * ct,
            -normals[i][1] * st + binorms[i][1] * ct,
            -normals[i][2] * st + binorms[i][2] * ct,
        };

        for (uint32_t j = 0u; j <= nv; ++j) {
            float v = (float)j / (float)nv;
            float ang = v * k_tau;
            float ca = cosf(ang), sa = sinf(ang);
            float nx = n_adj[0] * ca + b_adj[0] * sa;
            float ny = n_adj[1] * ca + b_adj[1] * sa;
            float nz = n_adj[2] * ca + b_adj[2] * sa;
            float px = centers[i][0] + tube_r * nx;
            float py = centers[i][1] + tube_r * ny;
            float pz = centers[i][2] + tube_r * nz;

            // Tangent runs smoothly along the knot centerline (U direction)
            float tx = tangents[i][0], ty = tangents[i][1], tz = tangents[i][2];
            // Check handedness against dP/dv = (-sin*n + cos*b)
            float dvx = -n_adj[0] * sa + b_adj[0] * ca;
            float dvy = -n_adj[1] * sa + b_adj[1] * ca;
            float dvz = -n_adj[2] * sa + b_adj[2] * ca;
            float cbx = ny * tz - nz * ty;
            float cby = nz * tx - nx * tz;
            float cbz = nx * ty - ny * tx;
            float hand = (cbx * dvx + cby * dvy + cbz * dvz) < 0.0f ? -1.0f : 1.0f;

            ScenePbrCorner *c = &grid[j * stride + i];
            *c = (ScenePbrCorner){
                .x = px, .y = py, .z = pz,
                .nx = nx, .ny = ny, .nz = nz,
                .tx = tx, .ty = ty, .tz = tz, .tw = hand,
                .u = u * 6.0f, .v = v * 2.0f,
                .r = 1.0f, .g = 1.0f, .b = 1.0f, .a = 1.0f,
            };
            if (px < res.local_min[0]) res.local_min[0] = px;
            if (py < res.local_min[1]) res.local_min[1] = py;
            if (pz < res.local_min[2]) res.local_min[2] = pz;
            if (px > res.local_max[0]) res.local_max[0] = px;
            if (py > res.local_max[1]) res.local_max[1] = py;
            if (pz > res.local_max[2]) res.local_max[2] = pz;
        }
    }

    // Ground knot bottom precisely at z = 0
    const float z_shift = -res.local_min[2];
    for (uint32_t k = 0u; k < stride * (nv + 1u); ++k) {
        grid[k].z += z_shift;
    }
    res.local_min[2] = 0.0f;
    res.local_max[2] += z_shift;

    // Emit outward-facing triangles: check (T_u x T_v) . N; here T_u x T_v = -N, so emit (p00, p01, p11) & (p00, p11, p10)
    uint32_t out_n = 0u;
    for (uint32_t j = 0u; j < nv; ++j) {
        for (uint32_t i = 0u; i < nu; ++i) {
            const ScenePbrCorner *p00 = &grid[j * stride + i];
            const ScenePbrCorner *p10 = &grid[j * stride + i + 1u];
            const ScenePbrCorner *p11 = &grid[(j + 1u) * stride + i + 1u];
            const ScenePbrCorner *p01 = &grid[(j + 1u) * stride + i];
            // Verify sign dynamically on first quad: dP/du = +T, dP/dv = -sin*n + cos*b => T x dP/dv = -N
            tris[out_n++] = *p00;
            tris[out_n++] = *p01;
            tris[out_n++] = *p11;
            tris[out_n++] = *p00;
            tris[out_n++] = *p11;
            tris[out_n++] = *p10;
        }
    }

    res.mesh_id    = scene_register_mesh_pbr(tris, out_n, true, true);
    res.vert_count = out_n;
    if (res.mesh_id != K_SCENE_INVALID_MESH) {
        const float half_ext[3] = {
            0.5f * (res.local_max[0] - res.local_min[0]) * 0.85f,
            0.5f * (res.local_max[1] - res.local_min[1]) * 0.85f,
            0.5f * (res.local_max[2] - res.local_min[2]) * 0.85f,
        };
        scene_set_mesh_proxy_shape(res.mesh_id, LIGHTING_PROXY_ELLIPSOID, half_ext);
    }

    free(grid);
    free(tris);
    return res;
}

// 3. Sculpted LookDev Shader Ball (watertight beveled studio orb with recessed flutes & crown)
static void eval_shaderball(float u, float v, float out_p[3], const void *ctx) {
    (void)ctx;
    float phi   = u * k_tau;
    float theta = (v - 0.5f) * k_pi; // [-pi/2, +pi/2]
    float ct    = cosf(theta);
    float st    = sinf(theta);

    // Sculpted base radius with deep equatorial channel, 3 spiral studio ribs & crown bevel
    float r = 68.0f;
    // Flat recessed circular studio foot at bottom
    float foot_t = smoothstepf(-0.92f, -0.72f, st);
    // Deep smooth equatorial groove catching specular double-highlights
    float eq_groove = gaussf(st, 0.0f, 0.13f);
    r -= 11.5f * eq_groove;
    // Secondary upper chamfer ring
    r -= 6.0f * gaussf(st, 0.54f, 0.085f);
    // Raised crown medallion
    r += 4.2f * gaussf(st, 0.84f, 0.095f);
    // Sweeping architectural 3-fold twisted sculptural flutes along the body
    float mid_mask = smoothstepf(-0.62f, -0.25f, st) * (1.0f - smoothstepf(0.32f, 0.65f, st));
    float flutes   = sinf(3.0f * phi + 1.8f * st);
    r += 4.8f * mid_mask * flutes;

    // Chamfered studio collar ring near the bottom
    float collar = gaussf(st, -0.70f, 0.07f);
    r += 5.5f * collar;

    float z = 62.0f + r * st;
    // Flatten the bottom sole cleanly at z = 0
    if (st < -0.78f) {
        float flat = smoothstepf(-0.78f, -0.94f, st);
        z = z * (1.0f - flat) + 0.0f * flat;
    }
    float rad_xy = r * ct * (0.94f + 0.06f * foot_t);
    out_p[0] = rad_xy * cosf(phi);
    out_p[1] = rad_xy * sinf(phi);
    out_p[2] = fmaxf(z, 0.0f);
}

// 4. Classical Double-Walled Museum Amphora / Vase (translucent SSS rim + sculpted belly)
static void eval_vase(float u, float v, float out_p[3], const void *ctx) {
    (void)ctx;
    // Piecewise lathe profile: outer bottom -> foot -> belly -> neck -> rolled lip -> inner throat
    static const float k_prof[][2] = {
        {  0.0f,   0.0f },
        { 31.0f,   0.0f },
        { 36.0f,   4.0f },
        { 34.0f,  12.0f },
        { 26.0f,  22.0f },
        { 46.0f,  48.0f },
        { 60.0f,  76.0f },
        { 58.0f, 102.0f },
        { 42.0f, 124.0f },
        { 25.0f, 142.0f },
        { 24.0f, 158.0f },
        { 33.0f, 170.0f },
        { 37.0f, 175.0f },
        { 34.0f, 178.0f },
        { 28.0f, 175.0f },
        { 20.0f, 162.0f },
        { 18.0f, 136.0f },
        {  0.0f, 126.0f },
    };
    constexpr uint32_t k_pts = (uint32_t)(sizeof(k_prof) / sizeof(k_prof[0]));
    float s = clampf(v, 0.0f, 1.0f) * (float)(k_pts - 1u);
    uint32_t i1 = (uint32_t)floorf(s);
    if (i1 >= k_pts - 1u) i1 = k_pts - 2u;
    float t = s - (float)i1;
    uint32_t i0 = i1 > 0u ? i1 - 1u : 0u;
    uint32_t i2 = i1 + 1u;
    uint32_t i3 = i2 + 1u < k_pts ? i2 + 1u : k_pts - 1u;

    // Catmull-Rom spline interpolation for silky smooth silhouette
    float t2 = t * t, t3 = t2 * t;
    float r = 0.5f * ((2.0f * k_prof[i1][0]) +
                      (-k_prof[i0][0] + k_prof[i2][0]) * t +
                      (2.0f * k_prof[i0][0] - 5.0f * k_prof[i1][0] + 4.0f * k_prof[i2][0] - k_prof[i3][0]) * t2 +
                      (-k_prof[i0][0] + 3.0f * k_prof[i1][0] - 3.0f * k_prof[i2][0] + k_prof[i3][0]) * t3);
    float z = 0.5f * ((2.0f * k_prof[i1][1]) +
                      (-k_prof[i0][1] + k_prof[i2][1]) * t +
                      (2.0f * k_prof[i0][1] - 5.0f * k_prof[i1][1] + 4.0f * k_prof[i2][1] - k_prof[i3][1]) * t2 +
                      (-k_prof[i0][1] + 3.0f * k_prof[i1][1] - 3.0f * k_prof[i2][1] + k_prof[i3][1]) * t3);
    r = fmaxf(r, 0.0f);

    float phi = u * k_tau;
    // Delicate classical vertical gadrooning flutes on the belly only
    float belly = gaussf(z, 80.0f, 26.0f);
    r += 1.4f * belly * cosf(16.0f * phi);

    out_p[0] = r * cosf(phi);
    out_p[1] = r * sinf(phi);
    out_p[2] = fmaxf(z, 0.0f);
}

// 5. Beveled Museum Plinth with exact G1 circular-arc molding fillets & optically flat top
static ShowcaseMeshCache build_beveled_pedestal_mesh(float R, float H, uint32_t rseg, float u_tile) {
    ShowcaseMeshCache res = { .mesh_id = K_SCENE_INVALID_MESH };
    const float prof[][2] = {
        { 0.0f,        0.0f        },
        { R * 1.07f,   0.0f        },
        { R * 1.07f,   H * 0.08f   },
        { R * 0.96f,   H * 0.14f   },
        { R * 0.90f,   H * 0.22f   },
        { R * 0.90f,   H * 0.78f   },
        { R * 0.96f,   H * 0.87f   },
        { R * 1.04f,   H * 0.93f   },
        { R * 1.04f,   H           },
        { 0.0f,        H           },
    };
    const SceneBevelLatheSpec lspec = {
        .bevel_radius    = fminf(4.2f, H * 0.055f),
        .radial_segments = rseg,
        .bevel_segments  = 4u,
        .u_tile          = u_tile,
        .v_tile          = 1.25f,
    };
    SceneGeomMesh gm = {0};
    if (scene_geom_build_bevel_lathe(prof, (uint32_t)(sizeof(prof) / sizeof(prof[0])),
                                     &lspec, &gm) != 0) {
        return res;
    }
    res.mesh_id    = scene_register_mesh_pbr(gm.corners, gm.corner_count, gm.has_uv, gm.has_tangent);
    res.vert_count = gm.corner_count;
    memcpy(res.local_min, gm.local_min, sizeof res.local_min);
    memcpy(res.local_max, gm.local_max, sizeof res.local_max);
    scene_geom_free(&gm);
    if (res.mesh_id != K_SCENE_INVALID_MESH) {
        const float half_ext[3] = {
            fmaxf(0.5f * (res.local_max[0] - res.local_min[0]), 2.0f),
            fmaxf(0.5f * (res.local_max[1] - res.local_min[1]), 2.0f),
            fmaxf(0.5f * (res.local_max[2] - res.local_min[2]), 2.0f),
        };
        scene_set_mesh_proxy_shape(res.mesh_id, LIGHTING_PROXY_OBB, half_ext);
    }
    return res;
}

static ShowcaseMeshCache build_beveled_studio_box_mesh(void) {
    ShowcaseMeshCache res = { .mesh_id = K_SCENE_INVALID_MESH };
    const SceneBevelBoxSpec bspec = {
        .size           = { 124.0f, 124.0f, 124.0f },
        .bevel_radius   = 9.0f,
        .bevel_segments = 4u,
        .uv_world_scale = 1.0f / 124.0f,
    };
    SceneGeomMesh gm = {0};
    if (scene_geom_build_bevel_box(&bspec, &gm) != 0) {
        return res;
    }
    // Rest bottom face flush on z = 0
    for (uint32_t i = 0u; i < gm.corner_count; ++i) {
        gm.corners[i].z += 62.0f;
    }
    gm.local_min[2] += 62.0f;
    gm.local_max[2] += 62.0f;
    res.mesh_id    = scene_register_mesh_pbr(gm.corners, gm.corner_count, gm.has_uv, gm.has_tangent);
    res.vert_count = gm.corner_count;
    memcpy(res.local_min, gm.local_min, sizeof res.local_min);
    memcpy(res.local_max, gm.local_max, sizeof res.local_max);
    scene_geom_free(&gm);
    if (res.mesh_id != K_SCENE_INVALID_MESH) {
        const float half_ext[3] = { 62.0f, 62.0f, 62.0f };
        scene_set_mesh_proxy_shape(res.mesh_id, LIGHTING_PROXY_OBB, half_ext);
    }
    return res;
}

static ShowcaseMeshCache build_beveled_studio_cyl_mesh(void) {
    ShowcaseMeshCache res = { .mesh_id = K_SCENE_INVALID_MESH };
    const SceneBevelCylSpec cspec = {
        .radius          = 56.0f,
        .height          = 136.0f,
        .bevel_radius    = 7.5f,
        .radial_segments = 44u,
        .bevel_segments  = 4u,
        .uv_world_scale  = 1.0f / 136.0f,
        .center_z        = false,
    };
    SceneGeomMesh gm = {0};
    if (scene_geom_build_bevel_cylinder(&cspec, &gm) != 0) {
        return res;
    }
    res.mesh_id    = scene_register_mesh_pbr(gm.corners, gm.corner_count, gm.has_uv, gm.has_tangent);
    res.vert_count = gm.corner_count;
    memcpy(res.local_min, gm.local_min, sizeof res.local_min);
    memcpy(res.local_max, gm.local_max, sizeof res.local_max);
    scene_geom_free(&gm);
    if (res.mesh_id != K_SCENE_INVALID_MESH) {
        const float half_ext[3] = { 56.0f, 56.0f, 68.0f };
        scene_set_mesh_proxy_shape(res.mesh_id, LIGHTING_PROXY_OBB, half_ext);
    }
    return res;
}

// ---------------------------------------------------------------------------
// Sculpted Anatomical Head & Bust Surface Math (Front faces -Y, Z is up)
// ---------------------------------------------------------------------------

static void sculpt_head_surface(float phi, float theta, float scale, float out_p[3]) {
    // Base cranial ellipsoid (slightly narrower side-to-side, deeper front-to-back, taller in Z)
    float ct = cosf(theta);
    float st = sinf(theta);
    float nx = ct * cosf(phi);
    float ny = ct * sinf(phi); // front face is around ny = -1 (phi = -pi/2)
    float nz = st;

    // Azimuth relative to front face (-Y => phi = -pi/2 = 3*pi/2)
    float front_ang = wrap_angle_diff(phi, -0.5f * k_pi);
    float abs_fa    = fabsf(front_ang);
    float front_w   = smoothstepf(1.35f, 0.0f, abs_fa);

    // Base head radii (cranium wider at top, jaw narrower at bottom)
    float jaw_taper = smoothstepf(0.15f, -0.82f, nz);
    float rx = 18.8f * (1.0f - 0.24f * jaw_taper);
    float ry = 22.0f * (1.0f - 0.14f * jaw_taper);
    float rz = 25.2f;

    // Slight occipital fullness at the back of the skull
    float back_w = smoothstepf(1.2f, 2.6f, abs_fa) * gaussf(nz, 0.18f, 0.45f);
    ry += 2.2f * back_w;

    float x = rx * nx;
    float y = ry * ny;
    float z = rz * nz;

    // Anatomical facial features along front hemisphere (facing -Y)
    // 1. Forehead / brow ridge
    float brow = gaussf(nz, 0.20f, 0.11f) * gaussf(abs_fa, 0.0f, 0.56f);
    y -= 2.1f * brow;

    // 2. Recessed orbital eye sockets + fine upper/lower eyelid folds & brow arch
    float eye_socket = gaussf(nz, 0.04f, 0.11f) * gaussf(abs_fa, 0.34f, 0.17f);
    float upper_lid  = gaussf(nz, 0.095f, 0.024f) * gaussf(abs_fa, 0.34f, 0.125f);
    float lower_lid  = gaussf(nz, -0.025f, 0.022f) * gaussf(abs_fa, 0.34f, 0.115f);
    float lid_crease = gaussf(nz, 0.132f, 0.015f) * gaussf(abs_fa, 0.34f, 0.13f);
    y += 3.6f * eye_socket - 0.95f * upper_lid - 0.65f * lower_lid + 0.45f * lid_crease;

    // 3. Sculpted cheekbones (zygomatic arches) + nasolabial plane
    float cheek = gaussf(nz, -0.14f, 0.16f) * gaussf(abs_fa, 0.56f, 0.25f);
    float nasolab = gaussf(nz, -0.32f, 0.12f) * gaussf(abs_fa, 0.27f, 0.05f);
    y -= 1.8f * cheek - 0.42f * nasolab;
    x += (x >= 0.0f ? 1.0f : -1.0f) * 1.4f * cheek;

    // 4. Classical straight nose bridge + nasal tip + alae/nostril flares + philtrum dimple
    float nose_bridge = gaussf(abs_fa, 0.0f, 0.105f) *
                        smoothstepf(0.24f, 0.05f, nz) * smoothstepf(-0.34f, -0.12f, nz);
    float nose_tip    = gaussf(abs_fa, 0.0f, 0.125f) * gaussf(nz, -0.18f, 0.085f);
    float nostrils    = gaussf(abs_fa, 0.14f, 0.065f) * gaussf(nz, -0.225f, 0.052f);
    float nares_in    = gaussf(abs_fa, 0.105f, 0.032f) * gaussf(nz, -0.265f, 0.026f);
    float philtrum    = gaussf(abs_fa, 0.0f, 0.045f) * gaussf(nz, -0.33f, 0.042f);
    y -= 4.2f * nose_bridge + 3.2f * nose_tip + 1.15f * nostrils - 0.95f * nares_in - 0.52f * philtrum;
    z -= 0.8f * nose_tip;

    // 5. Lips with sculpted Cupid's bow, lip crease & mentolabial fold
    float cupid_bow = 1.0f - 0.30f * gaussf(abs_fa, 0.0f, 0.045f) + 0.22f * gaussf(abs_fa, 0.085f, 0.042f);
    float upper_lip = gaussf(abs_fa, 0.0f, 0.22f) * gaussf(nz, -0.40f, 0.044f) * cupid_bow;
    float lip_seam  = gaussf(abs_fa, 0.0f, 0.24f) * gaussf(nz, -0.458f, 0.022f);
    float lower_lip = gaussf(abs_fa, 0.0f, 0.185f) * gaussf(nz, -0.515f, 0.048f);
    float mento_f   = gaussf(abs_fa, 0.0f, 0.20f) * gaussf(nz, -0.605f, 0.038f);
    y -= 2.15f * upper_lip + 1.95f * lower_lip - 1.35f * lip_seam - 0.72f * mento_f;

    // 6. Softly rounded classical chin & natural mandibular jawline
    float chin    = gaussf(abs_fa, 0.0f, 0.36f) * gaussf(nz, -0.72f, 0.16f);
    float jaw_ang = gaussf(abs_fa, 1.02f, 0.24f) * gaussf(nz, -0.44f, 0.15f);
    y -= 1.45f * chin;
    z -= 0.65f * chin;
    x += (x >= 0.0f ? 1.0f : -1.0f) * 1.10f * jaw_ang;

    // 7. Natural tucked human ears (subtle concha bowl, no exaggerated flare)
    float ear       = gaussf(abs_fa, 1.56f, 0.13f) * gaussf(nz, -0.05f, 0.19f);
    float ear_pinna = gaussf(abs_fa, 1.62f, 0.09f) * gaussf(nz, -0.04f, 0.14f);
    float ear_bowl  = gaussf(abs_fa, 1.54f, 0.065f) * gaussf(nz, -0.06f, 0.095f);
    x += (x >= 0.0f ? 1.0f : -1.0f) * (1.45f * ear + 0.65f * ear_pinna - 0.55f * ear_bowl);
    y += 0.55f * ear_pinna;

    // Subtle facial plane flattening near temples
    float temple = gaussf(abs_fa, 0.98f, 0.22f) * gaussf(nz, 0.28f, 0.22f);
    x -= (x >= 0.0f ? 1.0f : -1.0f) * 1.1f * temple;
    (void)front_w;

    out_p[0] = x * scale;
    out_p[1] = y * scale;
    out_p[2] = z * scale;
}

// 6. Classical Museum Bust (sculpted head + graceful neck + draped shoulders + compact socle)
static void eval_bust(float u, float v, float out_p[3], const void *ctx) {
    (void)ctx;
    float phi = u * k_tau;
    float cp  = cosf(phi), sp = sinf(phi);

    if (v < 0.42f) {
        // Pedestal socle + draped classical shoulders + neck rising up to skull base
        float t = v / 0.42f; // [0..1]
        float rx, ry, z, y_off = 0.0f;
        if (t < 0.26f) {
            // Circular beveled socle base
            float s = t / 0.26f;
            float r = (s < 0.12f) ? (44.0f * (s / 0.12f))
                    : (s < 0.35f) ? 44.0f
                    : (s < 0.70f) ? (44.0f - 14.0f * smoothstepf(0.35f, 0.70f, s))
                                  : (30.0f + 16.0f * smoothstepf(0.70f, 1.0f, s));
            rx = r; ry = r;
            z  = 38.0f * s;
        } else if (t < 0.72f) {
            // Sculpted classical chest, clavicles & broad shoulders
            float s = (t - 0.26f) / 0.46f;
            float sh_bell = sinf(s * k_pi);
            rx = 46.0f + 32.0f * powf(sh_bell, 0.75f) * (1.0f - 0.22f * s);
            ry = 34.0f + 10.0f * sh_bell - 16.0f * smoothstepf(0.45f, 1.0f, s);
            // Taper smoothly into neck at top
            float neck_blend = smoothstepf(0.68f, 1.0f, s);
            rx = rx * (1.0f - neck_blend) + 21.0f * neck_blend;
            ry = ry * (1.0f - neck_blend) + 22.0f * neck_blend;
            // Clavicle & pectoral contour on front (-Y)
            float front = fmaxf(-sp, 0.0f);
            ry += 5.0f * front * gaussf(s, 0.40f, 0.22f);
            z = 38.0f + 64.0f * s;
            y_off = 3.0f * smoothstepf(0.5f, 1.0f, s);
        } else {
            // Cylindrical sternocleidomastoid neck rising into jaw/skull base
            float s = (t - 0.72f) / 0.28f;
            float flare = gaussf(s, 0.0f, 0.35f) * 3.5f;
            rx = 20.5f + flare - 1.5f * s;
            ry = 21.5f + flare - 1.0f * s;
            // Subtle neck tendons
            float scm = gaussf(fabsf(wrap_angle_diff(phi, -0.5f * k_pi)), 0.45f, 0.22f);
            ry += 1.4f * scm;
            z  = 102.0f + 24.0f * s;
            y_off = 3.0f * (1.0f - 0.35f * s);
        }
        out_p[0] = rx * cp;
        out_p[1] = ry * sp + y_off;
        out_p[2] = z;
    } else {
        // Sculpted classical head seamlessly blended from neck top (z ~ 126..202)
        float t = (v - 0.42f) / 0.58f; // [0..1]
        float theta = -0.34f * k_pi + t * (0.84f * k_pi); // [-61 deg .. +90 deg]
        float hp[3];
        sculpt_head_surface(phi, theta, 1.52f, hp);
        // Smooth blend at seam t in [0..0.12]
        float seam = smoothstepf(0.0f, 0.14f, t);
        float nx_p = 19.0f * cp;
        float ny_p = 20.5f * sp + 2.0f;
        float nz_p = 126.0f;
        out_p[0] = nx_p * (1.0f - seam) + hp[0] * seam;
        out_p[1] = ny_p * (1.0f - seam) + hp[1] * seam;
        out_p[2] = nz_p * (1.0f - seam) + (hp[2] + 158.0f) * seam;
    }
}

// ---------------------------------------------------------------------------
// Articulated Sculpted Humanoid Figure Body Parts (Scale: ~320 height, Front -Y)
// ---------------------------------------------------------------------------

// A. Continuous Sculpted Torso (Pelvis -> Waist -> Ribcage -> Chest -> Shoulders -> Neck)
// Origin (0,0,0) = Pelvis / Hip center; spans z in [-28, +126]
static void eval_fig_torso(float u, float v, float out_p[3], const void *ctx) {
    (void)ctx;
    float phi = u * k_tau;
    float cp  = cosf(phi), sp = sinf(phi);
    float fa  = wrap_angle_diff(phi, -0.5f * k_pi); // 0 at front (-Y), +-pi at back (+Y)
    float abs_fa = fabsf(fa);
    float front = smoothstepf(1.4f, 0.0f, abs_fa);
    float back  = smoothstepf(1.7f, k_pi, abs_fa);

    // Smooth height profile z in [-28..+126]
    float z;
    float rx, ry, y_shift = 0.0f;
    if (v < 0.08f) {
        // Rounded pelvic bottom cap (smooth hemisphere closing hips cleanly)
        float t = v / 0.08f;
        float ang = (t - 1.0f) * 0.5f * k_pi;
        float cap_r = cosf(ang);
        rx = 26.5f * cap_r;
        ry = 18.5f * cap_r;
        z  = -12.0f + 16.0f * sinf(ang);
    } else if (v < 0.84f) {
        // Pelvis -> Waist -> Latissimus/Ribcage -> Pectorals -> Deltoid Shoulders
        float t = (v - 0.08f) / 0.76f; // 0 = lower pelvis, 1 = shoulder/trapezius base
        z = -12.0f + 114.0f * t;

        // Lateral width rx: hips -> narrow waist -> broad heroic shoulders
        float hip_w   = 29.0f * gaussf(t, 0.08f, 0.20f);
        float waist_c = -9.5f * gaussf(t, 0.36f, 0.16f);
        float chest_w = 19.5f * gaussf(t, 0.80f, 0.24f);
        rx = 25.0f + hip_w * 0.25f + waist_c + chest_w;

        // Anteroposterior depth ry: pelvis -> waist -> deep ribcage
        ry = 17.5f - 3.2f * gaussf(t, 0.36f, 0.16f) + 6.5f * gaussf(t, 0.76f, 0.25f);

        // Anatomical muscle & skeletal micro-reliefs (resolved cleanly at 56x56 LOD2!):
        // 1. Pectoral chest shelves, sternum valley, clavicles & suprasternal notch
        float pec      = gaussf(t, 0.76f, 0.115f) * gaussf(abs_fa, 0.42f, 0.27f);
        float sternum  = gaussf(t, 0.76f, 0.135f) * gaussf(abs_fa, 0.0f, 0.105f);
        float clavicle = gaussf(t, 0.905f - 0.03f * gaussf(abs_fa, 0.0f, 0.35f), 0.026f) *
                         gaussf(abs_fa, 0.46f, 0.30f);
        float s_notch  = gaussf(t, 0.895f, 0.032f) * gaussf(abs_fa, 0.0f, 0.10f);
        // 2. Rectus abdominis (6-pack bands), linea alba, navel dimple & costal rib arch
        float abs_env  = smoothstepf(0.18f, 0.30f, t) * (1.0f - smoothstepf(0.56f, 0.68f, t));
        float abs_col  = gaussf(abs_fa, 0.20f, 0.135f);
        float abs_seg  = 0.55f + 0.45f * cosf((t - 0.28f) * 32.0f);
        float abs_m    = abs_env * abs_col * abs_seg;
        float linea_a  = abs_env * gaussf(abs_fa, 0.0f, 0.055f);
        float navel    = gaussf(t, 0.285f, 0.026f) * gaussf(abs_fa, 0.0f, 0.055f);
        float ribs     = gaussf(abs_fa, 0.88f, 0.26f) * gaussf(t, 0.56f, 0.11f) *
                         (0.5f + 0.5f * sinf(t * 78.0f));
        float iliac    = gaussf(t, 0.17f, 0.048f) * gaussf(abs_fa, 1.05f, 0.28f);
        // 3. Glutes, lumbar dimples, dorsal spinal furrow & scapular blades along back (+Y)
        float back_fa  = fabsf(wrap_angle_diff(phi, 0.5f * k_pi));
        float glute    = gaussf(t, 0.04f, 0.13f) * gaussf(back_fa, 0.48f, 0.34f);
        float spine    = smoothstepf(0.12f, 0.90f, t) * gaussf(back_fa, 0.0f, 0.11f);
        float erector  = smoothstepf(0.18f, 0.78f, t) * gaussf(back_fa, 0.22f, 0.13f);
        float scap     = gaussf(t, 0.78f, 0.135f) * gaussf(back_fa, 0.55f, 0.26f);
        float scap_sp  = gaussf(t, 0.83f, 0.025f) * gaussf(back_fa, 0.58f, 0.22f);

        ry += 4.3f * pec - 1.75f * sternum + 1.35f * clavicle - 1.45f * s_notch +
              1.65f * abs_m - 0.85f * linea_a - 1.60f * navel +
              5.2f * glute + 2.5f * scap + 0.85f * scap_sp + 0.95f * erector - 2.85f * spine;
        rx += 0.75f * ribs + 1.25f * iliac;

        // Natural S-curve spine posture (lumbar lordosis + thoracic curve)
        y_shift = -3.2f * gaussf(t, 0.34f, 0.22f) + 3.8f * gaussf(t, 0.78f, 0.22f);

        // Smooth taper into trapezius/neck at top of torso t > 0.84
        float trap = smoothstepf(0.84f, 1.0f, t);
        rx = rx * (1.0f - trap) + 15.5f * trap;
        ry = ry * (1.0f - trap) + 15.5f * trap;
        (void)front; (void)back;
    } else {
        // Neck column rising smoothly into Head socket (z in [102..126])
        float t = (v - 0.84f) / 0.16f;
        float cap = smoothstepf(0.82f, 1.0f, t);
        float r = (14.2f - 1.2f * t) * (1.0f - 0.72f * cap);
        rx = r;
        ry = r * 1.05f;
        z  = 102.0f + 24.0f * t;
        y_shift = 2.5f * (1.0f - t);
    }

    out_p[0] = rx * cp;
    out_p[1] = ry * sp + y_shift;
    out_p[2] = z;
}

// B. Sculpted Brushed-Titanium Collar / Gorget Accent on the Humanoid Figure
static void eval_fig_collar(float u, float v, float out_p[3], const void *ctx) {
    (void)ctx;
    float phi = u * k_tau;
    float ang = v * k_tau;
    float cp  = cosf(phi), sp = sinf(phi);
    // Elliptical sculpted ring hugging clavicle & trapezius
    float Rx = 23.5f;
    float Ry = 19.5f;
    float tube = 3.8f + 1.4f * smoothstepf(0.0f, 1.0f, fmaxf(-sp, 0.0f)); // slightly bolder front clasp
    float cx = Rx * cp;
    float cy = Ry * sp + 1.8f;
    float cz = 99.0f - 5.5f * fmaxf(-sp, 0.0f) + 2.5f * fmaxf(sp, 0.0f);

    float nx = cp, ny = sp;
    float len = sqrtf(nx * nx + ny * ny);
    nx /= len; ny /= len;

    out_p[0] = cx + tube * cosf(ang) * nx;
    out_p[1] = cy + tube * cosf(ang) * ny;
    out_p[2] = cz + tube * 0.78f * sinf(ang);
}

// C. Sculpted Humanoid Head (pivot at upper neck base, spans z in [-4..+46])
static void eval_fig_head(float u, float v, float out_p[3], const void *ctx) {
    (void)ctx;
    float phi   = u * k_tau;
    float theta = (v - 0.5f) * k_pi;
    float hp[3];
    sculpt_head_surface(phi, theta, 1.02f, hp);
    out_p[0] = hp[0];
    out_p[1] = hp[1];
    out_p[2] = hp[2] + 22.0f;
}

// D. Dual Wet Clearcoat Eyes (2 crisp corneal spheres seated inside Figure_Head orbital sockets)
static ShowcaseMeshCache build_fig_eyes_mesh(void) {
    constexpr uint32_t nu = 20u;
    constexpr uint32_t nv = 12u;
    constexpr float eye_r = 2.55f;
    // Relative to HBONE_HEAD pivot (0, 1, 254) -> world root sockets (+-5.3, -12.6, 282.2)
    const float centers[2][3] = {
        { -5.3f, -13.6f, 28.2f },
        {  5.3f, -13.6f, 28.2f },
    };

    ShowcaseMeshCache res = { .mesh_id = K_SCENE_INVALID_MESH };
    ScenePbrCorner *tris = malloc(2u * (size_t)nu * (size_t)nv * 6u * sizeof(ScenePbrCorner));
    if (tris == nullptr) {
        return res;
    }
    res.local_min[0] = -8.5f; res.local_min[1] = -16.8f; res.local_min[2] = 25.0f;
    res.local_max[0] =  8.5f; res.local_max[1] = -10.5f; res.local_max[2] = 31.5f;

    uint32_t out_n = 0u;
    for (uint32_t e = 0u; e < 2u; ++e) {
        const float *ec = centers[e];
        for (uint32_t j = 0u; j < nv; ++j) {
            float v0 = (float)j / (float)nv;
            float v1 = (float)(j + 1u) / (float)nv;
            float t0 = (v0 - 0.5f) * k_pi;
            float t1 = (v1 - 0.5f) * k_pi;
            for (uint32_t i = 0u; i < nu; ++i) {
                float u0 = (float)i / (float)nu;
                float u1 = (float)(i + 1u) / (float)nu;
                float p0 = u0 * k_tau, p1 = u1 * k_tau;

                ScenePbrCorner q[4];
                const float us[4] = { u0, u1, u1, u0 };
                const float vs[4] = { v0, v0, v1, v1 };
                const float ph[4] = { p0, p1, p1, p0 };
                const float th[4] = { t0, t0, t1, t1 };
                for (int k = 0; k < 4; ++k) {
                    float ct = cosf(th[k]), st = sinf(th[k]);
                    float nx = ct * cosf(ph[k]), ny = ct * sinf(ph[k]), nz = st;
                    q[k] = (ScenePbrCorner){
                        .x = ec[0] + eye_r * nx, .y = ec[1] + eye_r * ny, .z = ec[2] + eye_r * nz,
                        .nx = nx, .ny = ny, .nz = nz,
                        .tx = -sinf(ph[k]), .ty = cosf(ph[k]), .tz = 0.0f, .tw = 1.0f,
                        .u = us[k], .v = vs[k],
                        .r = 1.0f, .g = 1.0f, .b = 1.0f, .a = 1.0f,
                    };
                }
                if (tri_non_degenerate(&q[0], &q[1], &q[2])) {
                    tris[out_n++] = q[0]; tris[out_n++] = q[1]; tris[out_n++] = q[2];
                }
                if (tri_non_degenerate(&q[0], &q[2], &q[3])) {
                    tris[out_n++] = q[0]; tris[out_n++] = q[2]; tris[out_n++] = q[3];
                }
            }
        }
    }
    res.mesh_id    = scene_register_mesh_pbr(tris, out_n, true, true);
    res.vert_count = out_n;
    if (res.mesh_id != K_SCENE_INVALID_MESH) {
        const float half_ext[3] = { 10.5f, 3.5f, 3.5f };
        scene_set_mesh_proxy_shape(res.mesh_id, LIGHTING_PROXY_ELLIPSOID, half_ext);
    }
    free(tris);
    return res;
}

// E. Sculpted Organic Limb Generator (hemispherical joint caps + anatomical muscle bellies)
typedef enum LimbStyle : uint32_t {
    LIMB_UPPER_ARM = 0u,
    LIMB_FOREARM,
    LIMB_THIGH,
    LIMB_SHIN_FOOT,
} LimbStyle;

typedef struct LimbSpec {
    LimbStyle style;
    float     side_sign; // -1 = Left (-X), +1 = Right (+X)
} LimbSpec;

static void eval_fig_limb(float u, float v, float out_p[3], const void *ctx) {
    const LimbSpec *ls = (const LimbSpec *)ctx;
    float phi = u * k_tau;
    float cp  = cosf(phi), sp = sinf(phi);

    // v = 0 -> bottom tip (distal end at -L), v = 1 -> top joint cap (proximal end at +cap)
    float L = 58.0f;
    float r_top = 12.0f, r_bot = 8.0f;
    if (ls->style == LIMB_UPPER_ARM) {
        L = 56.0f; r_top = 14.5f; r_bot = 9.2f;
    } else if (ls->style == LIMB_FOREARM) {
        L = 66.0f; r_top = 9.6f; r_bot = 6.2f;
    } else if (ls->style == LIMB_THIGH) {
        L = 82.0f; r_top = 18.0f; r_bot = 11.4f;
    } else {
        L = 90.0f; r_top = 11.8f; r_bot = 8.0f;
    }

    float rx, ry, z, x_off = 0.0f, y_off = 0.0f;
    if (v > 0.88f) {
        // Smooth proximal hemispherical ball-joint cap (seamless rotation at shoulder/elbow/hip/knee)
        float s = (v - 0.88f) / 0.12f; // [0..1]
        float ang = s * 0.5f * k_pi;
        float r = r_top * cosf(ang);
        rx = r; ry = r;
        z  = r_top * 0.85f * sinf(ang);
    } else if (v < 0.10f) {
        // Distal cap (for shin: sculpted flat-soled foot extending forward along -Y!)
        float s = v / 0.10f; // 0 = very bottom, 1 = ankle/wrist
        float ang = (1.0f - s) * 0.5f * k_pi;
        float cap = cosf(ang);
        if (ls->style == LIMB_SHIN_FOOT) {
            rx = 10.5f * cap;
            ry = 18.5f * cap;
            y_off = -9.5f * (1.0f - 0.35f * s);
            z  = -L + 9.0f * (1.0f - sinf(ang));
        } else if (ls->style == LIMB_FOREARM) {
            // Sculpted tapered palm/hand paddle
            rx = 4.6f * cap;
            ry = 8.8f * cap;
            z  = -L + 7.5f * (1.0f - sinf(ang));
        } else {
            rx = r_bot * cap;
            ry = r_bot * cap;
            z  = -L + r_bot * 0.80f * (1.0f - sinf(ang));
        }
    } else {
        // Main sculpted limb shaft: t = 0 at proximal joint (z=0), t = 1 at distal joint (z=-L+cap)
        float t = (0.88f - v) / 0.78f;
        float base_r = r_top + (r_bot - r_top) * t;
        rx = base_r;
        ry = base_r;
        z  = -t * (L - 8.0f);

        if (ls->style == LIMB_UPPER_ARM) {
            // Deltoid shoulder flare + biceps front bulge + biceps/triceps groove + elbow epicondyles
            float delt   = gaussf(t, 0.12f, 0.16f) * smoothstepf(-0.2f, 0.8f, cp * ls->side_sign);
            float biceps = gaussf(t, 0.50f, 0.21f) * fmaxf(-sp, 0.0f);
            float tricep = gaussf(t, 0.44f, 0.19f) * fmaxf(sp, 0.0f);
            float groove = gaussf(t, 0.48f, 0.22f) * gaussf(fabsf(sp), 0.0f, 0.22f);
            float elbow  = gaussf(t, 0.93f, 0.055f) * fmaxf(sp, 0.0f);
            rx += 3.3f * delt - 0.65f * groove;
            ry += 2.75f * biceps + 2.15f * tricep + 0.85f * elbow;
        } else if (ls->style == LIMB_FOREARM) {
            // Brachioradialis ridge -> slim wrist with styloid bumps -> sculpted hand with finger ripples
            float brach   = gaussf(t, 0.22f, 0.18f);
            float tendon  = gaussf(t, 0.52f, 0.20f) * (0.5f + 0.5f * cosf(4.0f * phi));
            float wrist   = gaussf(t, 0.74f, 0.095f);
            float hand    = smoothstepf(0.76f, 0.96f, t);
            float fingers = smoothstepf(0.84f, 0.98f, t) * (0.4f + 0.6f * fabsf(sp)) *
                            sinf(5.0f * phi);
            rx = rx + 2.4f * brach - 2.2f * wrist - 2.2f * hand + 0.35f * tendon + 0.55f * fingers;
            ry = ry + 1.8f * brach - 1.6f * wrist + 2.4f * hand + 0.35f * fingers;
        } else if (ls->style == LIMB_THIGH) {
            // Quadriceps rectus femoris, vastus medialis teardrop, hamstring & sculpted patella knee
            float quad   = gaussf(t, 0.36f, 0.23f) * fmaxf(-sp, 0.0f);
            float vast_m = gaussf(t, 0.76f, 0.11f) * fmaxf(-cp * ls->side_sign, 0.0f) * fmaxf(-sp, 0.0f);
            float ham    = gaussf(t, 0.42f, 0.24f) * fmaxf(sp, 0.0f);
            float lat    = gaussf(t, 0.28f, 0.22f) * fmaxf(cp * ls->side_sign, 0.0f);
            float knee   = gaussf(t, 0.95f, 0.055f) * powf(fmaxf(-sp, 0.0f), 2.0f);
            rx += 2.85f * lat + 1.15f * vast_m;
            ry += 3.7f * quad + 2.8f * ham + 1.45f * knee;
        } else {
            // Twin-head gastrocnemius calf -> tibial shin crest -> taut Achilles tendon -> ankle malleoli -> instep/toes
            float calf_m = gaussf(t, 0.30f, 0.155f) * gaussf(fabsf(wrap_angle_diff(phi, 0.5f * k_pi)), 0.46f, 0.30f);
            float calf   = gaussf(t, 0.32f, 0.17f);
            float shin_c = smoothstepf(0.12f, 0.75f, t) * powf(fmaxf(-sp, 0.0f), 4.0f);
            float achil  = smoothstepf(0.50f, 0.85f, t) * powf(fmaxf(sp, 0.0f), 3.0f);
            float malleo = gaussf(t, 0.83f, 0.042f) * powf(fabsf(cp), 3.0f);
            float ankle  = gaussf(t, 0.82f, 0.11f);
            float foot   = smoothstepf(0.84f, 1.0f, t);
            rx = rx + 2.6f * calf + 0.95f * calf_m + 1.15f * malleo - 2.6f * ankle + 2.0f * foot;
            ry = ry + 4.4f * calf * (0.4f + 0.6f * fmaxf(sp, 0.0f)) + 1.25f * calf_m +
                 0.95f * shin_c + 1.15f * achil - 2.2f * ankle + 9.5f * foot;
            y_off = 2.0f * calf - 8.5f * foot;
        }
    }

    out_p[0] = rx * cp + x_off;
    out_p[1] = ry * sp + y_off;
    out_p[2] = z;
}

static const ShowcaseMeshCache *ensure_shape_mesh(ShowcaseShapeId id) {
    ensure_assets_ready();
    if (s_meshes[id].mesh_id != K_SCENE_INVALID_MESH) {
        return &s_meshes[id];
    }

    switch (id) {
    case SHS_SPHERE:
        s_meshes[id] = build_parametric_mesh(eval_sphere, nullptr, 40u, 24u, true,
                                             2.0f, 1.0f, LIGHTING_PROXY_ELLIPSOID);
        break;
    case SHS_TORUSKNOT:
        s_meshes[id] = build_torusknot_mesh();
        break;
    case SHS_SHADERBALL:
        s_meshes[id] = build_parametric_mesh(eval_shaderball, nullptr, 52u, 32u, true,
                                             2.0f, 1.0f, LIGHTING_PROXY_ELLIPSOID);
        break;
    case SHS_VASE:
        s_meshes[id] = build_parametric_mesh(eval_vase, nullptr, 44u, 36u, true,
                                             2.0f, 2.0f, LIGHTING_PROXY_ELLIPSOID);
        break;
    case SHS_BUST:
        s_meshes[id] = build_parametric_mesh(eval_bust, nullptr, 52u, 40u, true,
                                             2.0f, 2.0f, LIGHTING_PROXY_ELLIPSOID);
        break;
    case SHS_PEDESTAL:
        s_meshes[id] = build_beveled_pedestal_mesh(84.0f, 96.0f, 44u, 2.0f);
        break;
    case SHS_BOX:
        s_meshes[id] = build_beveled_studio_box_mesh();
        break;
    case SHS_CYLINDER:
        s_meshes[id] = build_beveled_studio_cyl_mesh();
        break;
    case SHS_FIG_PLINTH:
        s_meshes[id] = build_beveled_pedestal_mesh(128.0f, 52.0f, 48u, 3.0f);
        break;
    case SHS_FIG_TORSO:
        s_meshes[id] = build_parametric_mesh(eval_fig_torso, nullptr, 44u, 36u, true,
                                             2.0f, 2.0f, LIGHTING_PROXY_ELLIPSOID);
        break;
    case SHS_FIG_COLLAR:
        s_meshes[id] = build_parametric_mesh(eval_fig_collar, nullptr, 40u, 14u, true,
                                             4.0f, 1.0f, LIGHTING_PROXY_ELLIPSOID);
        break;
    case SHS_FIG_HEAD:
        s_meshes[id] = build_parametric_mesh(eval_fig_head, nullptr, 44u, 34u, true,
                                             2.0f, 2.0f, LIGHTING_PROXY_ELLIPSOID);
        break;
    case SHS_FIG_EYES:
        s_meshes[id] = build_fig_eyes_mesh();
        break;
    case SHS_FIG_UPPER_ARM_L:
    case SHS_FIG_UPPER_ARM_R: {
        const LimbSpec ls = {
            .style = LIMB_UPPER_ARM,
            .side_sign = (id == SHS_FIG_UPPER_ARM_L) ? -1.0f : 1.0f,
        };
        s_meshes[id] = build_parametric_mesh(eval_fig_limb, &ls, 24u, 18u, true,
                                             1.0f, 1.5f, LIGHTING_PROXY_ELLIPSOID);
        break;
    }
    case SHS_FIG_FOREARM_L:
    case SHS_FIG_FOREARM_R: {
        const LimbSpec ls = {
            .style = LIMB_FOREARM,
            .side_sign = (id == SHS_FIG_FOREARM_L) ? -1.0f : 1.0f,
        };
        s_meshes[id] = build_parametric_mesh(eval_fig_limb, &ls, 24u, 20u, true,
                                             1.0f, 1.5f, LIGHTING_PROXY_ELLIPSOID);
        break;
    }
    case SHS_FIG_THIGH_L:
    case SHS_FIG_THIGH_R: {
        const LimbSpec ls = {
            .style = LIMB_THIGH,
            .side_sign = (id == SHS_FIG_THIGH_L) ? -1.0f : 1.0f,
        };
        s_meshes[id] = build_parametric_mesh(eval_fig_limb, &ls, 24u, 20u, true,
                                             1.5f, 2.0f, LIGHTING_PROXY_ELLIPSOID);
        break;
    }
    case SHS_FIG_SHIN_L:
    case SHS_FIG_SHIN_R: {
        const LimbSpec ls = {
            .style = LIMB_SHIN_FOOT,
            .side_sign = (id == SHS_FIG_SHIN_L) ? -1.0f : 1.0f,
        };
        s_meshes[id] = build_parametric_mesh(eval_fig_limb, &ls, 24u, 22u, true,
                                             1.5f, 2.0f, LIGHTING_PROXY_ELLIPSOID);
        break;
    }
    default:
        return nullptr;
    }
    return s_meshes[id].mesh_id != K_SCENE_INVALID_MESH ? &s_meshes[id] : nullptr;
}

// ---------------------------------------------------------------------------
// WorldOps Callbacks (Pick, Render, Smooth Z-Turntable Spin, Remove)
// ---------------------------------------------------------------------------

static bool ray_aabb_hit(const CameraRay *ray, const EcsAabb *box, float *out_t) {
    float tmin = 0.01f;
    float tmax = 1.0e9f;
    const float ro[3] = { ray->ox, ray->oy, ray->oz };
    const float rd[3] = { ray->dx, ray->dy, ray->dz };
    for (int a = 0; a < 3; ++a) {
        if (fabsf(rd[a]) < 1.0e-7f) {
            if (ro[a] < box->min_v[a] || ro[a] > box->max_v[a]) {
                return false;
            }
        } else {
            float inv = 1.0f / rd[a];
            float t0  = (box->min_v[a] - ro[a]) * inv;
            float t1  = (box->max_v[a] - ro[a]) * inv;
            if (t0 > t1) { float tmp = t0; t0 = t1; t1 = tmp; }
            if (t0 > tmin) tmin = t0;
            if (t1 < tmax) tmax = t1;
            if (tmin > tmax) return false;
        }
    }
    if (out_t != nullptr) {
        *out_t = tmin;
    }
    return true;
}

static bool showcase_hit(const WorldObj *o, const CameraRay *ray, float *t, Coord *at) {
    if (o == nullptr || o->data == nullptr || ray == nullptr) {
        return false;
    }
    const ShowcaseNode *n = (const ShowcaseNode *)o->data;
    if (n->prim_count == 0u) {
        return false;
    }
    EcsAabb box = {0};
    if (!ecs_get_world_aabb(world_ecs(), o->entity, &box)) {
        return false;
    }
    float hit_t = 0.0f;
    if (!ray_aabb_hit(ray, &box, &hit_t)) {
        return false;
    }
    if (t != nullptr) *t = hit_t;
    if (at != nullptr) {
        *at = (Coord){
            ray->ox + ray->dx * hit_t,
            ray->oy + ray->dy * hit_t,
            ray->oz + ray->dz * hit_t,
        };
    }
    return true;
}

static bool showcase_on_click(WorldObj *o, Coord hit) {
    if (o == nullptr || o->data == nullptr) {
        return false;
    }
    const ShowcaseNode *n = (const ShowcaseNode *)o->data;
    if (n->soft_part >= 0) {
        return soft_human_poke((uint32_t)n->soft_part, hit);
    }
    return false;
}

static void showcase_prepare_scene(const WorldObj *o, bool live) {
    (void)live;
    if (o == nullptr || o->data == nullptr) {
        return;
    }
    const ShowcaseNode *n = (const ShowcaseNode *)o->data;
    if (n->prim_count == 0u) {
        return;
    }
    float world_m[12];
    if (!ecs_get_world_matrix(world_ecs(), o->entity, world_m)) {
        return;
    }
    uint32_t deform_slot = 0u;
    uint32_t start_prim  = 0u;
    if (n->streamed_human && n->soft_part >= 0 && human_stream_active()) {
        // Unified seamless connected SDF human renders once from the root driver (Figure_Torso)
        // with full 11-bone GPU skinning + root-space GPU AVBD soft body + .hpack streaming.
        if (n->is_soft_driver) {
            const ShowcasePrimSlot *p0 = &s_prims[n->first_prim];
            human_stream_submit_body(p0->pbr_mat_id, o->entity);
        }
        start_prim = 1u;
    } else if (n->soft_part >= 0 && soft_human_active()) {
        deform_slot = soft_human_submit_part_deform((uint32_t)n->soft_part, world_m);
    }
    for (uint32_t i = start_prim; i < n->prim_count; ++i) {
        const ShowcasePrimSlot *ps = &s_prims[n->first_prim + i];
        if (ps->scene_mesh_id != K_SCENE_INVALID_MESH && ps->pbr_mat_id != 0u) {
            if (i == 0u && deform_slot != 0u) {
                scene_submit_instance_pbr_deform(ps->scene_mesh_id, world_m,
                                                 ps->pbr_mat_id, ps->inst_flags,
                                                 o->entity, deform_slot);
            } else {
                scene_submit_instance_pbr(ps->scene_mesh_id, world_m,
                                          ps->pbr_mat_id, ps->inst_flags, o->entity);
            }
        }
    }
}

static bool showcase_advance(WorldObj *o, uint32_t time_ms) {
    if (o == nullptr || o->data == nullptr) {
        return false;
    }
    ShowcaseNode *n = (ShowcaseNode *)o->data;
    bool changed = false;
    if (n->is_soft_driver && human_stream_active()) {
        if (human_stream_advance_skeleton(time_ms)) {
            changed = true;
        }
    }
    if (n->is_soft_driver && (soft_human_awake() || human_stream_busy())) {
        changed = true;
    }
    if (!n->spinning) {
        n->have_time = false;
        return changed;
    }
    if (!n->have_time) {
        n->last_time_ms = time_ms;
        n->have_time    = true;
        return true;
    }
    uint32_t dt_ms = time_ms - n->last_time_ms;
    if (dt_ms == 0u) {
        return changed;
    }
    if (dt_ms > 100u) {
        dt_ms = 100u;
    }
    n->last_time_ms = time_ms;

    EcsWorld *ecs = world_ecs();
    EcsTrs local = {0};
    if (ecs_get_local_trs(ecs, o->entity, &local)) {
        float d_ang = n->spin_speed_rad_s * ((float)dt_ms * 0.001f);
        float q_dz[4], q_next[4];
        ecs_quat_from_axis_angle((const float[3]){ 0.0f, 0.0f, 1.0f }, d_ang, q_dz);
        ecs_quat_mul(q_dz, local.rot, q_next);
        ecs_quat_norm(q_next);
        ecs_set_local_rot(ecs, o->entity, q_next);
    }
    return true;
}

static bool showcase_simulate(WorldObj *o, uint32_t time_ms, uint32_t sim_dt_ms, uint32_t *heat_dt) {
    if (heat_dt != nullptr) {
        *heat_dt = 0u;
    }
    if (o == nullptr || o->data == nullptr) {
        return false;
    }
    const ShowcaseNode *n = (const ShowcaseNode *)o->data;
    if (!n->is_soft_driver) {
        return false;
    }
    return soft_human_step(time_ms, sim_dt_ms);
}

static bool showcase_busy(const WorldObj *o) {
    if (o == nullptr || o->data == nullptr) {
        return false;
    }
    const ShowcaseNode *n = (const ShowcaseNode *)o->data;
    return n->spinning || (n->is_soft_driver && (soft_human_awake() || human_stream_busy()));
}

static bool showcase_toggle_spin(WorldObj *o) {
    if (o == nullptr || o->data == nullptr) {
        return false;
    }
    ShowcaseNode *n = (ShowcaseNode *)o->data;
    if (n->soft_part >= 0 || strcmp(n->name, "Figure_Plinth") == 0) {
        return human_stream_toggle_living_motion();
    }
    n->spinning  = !n->spinning;
    n->have_time = false;
    printf("[Showcase] '%s' turntable spin %s.\n", n->name, n->spinning ? "on" : "off");
    fflush(stdout);
    return true;
}

static bool showcase_toggle_glow(WorldObj *o) {
    (void)o;
    return soft_human_toggle_heatmap();
}

static bool showcase_respin(WorldObj *o) {
    (void)o;
    return soft_human_trigger_jiggle_test();
}

static bool showcase_remove(WorldObj *o) {
    if (o == nullptr || o->data == nullptr) {
        return false;
    }
    ShowcaseNode *n = (ShowcaseNode *)o->data;
    if (n->is_soft_driver) {
        soft_human_reset();
        human_stream_reset();
    }
    o->alive = false;
    printf("[Showcase] Removed '%s'.\n", n->name);
    fflush(stdout);
    return true;
}

static uint32_t showcase_vertices(const WorldObj *o) {
    if (o == nullptr || o->data == nullptr) {
        return 0u;
    }
    const ShowcaseNode *n = (const ShowcaseNode *)o->data;
    if (n->streamed_human && n->soft_part >= 0 && human_stream_active()) {
        uint32_t v = human_stream_part_verts((uint32_t)n->soft_part);
        for (uint32_t i = 1u; i < n->prim_count; ++i) {
            v += s_prims[n->first_prim + i].vert_count;
        }
        return v;
    }
    return n->total_verts;
}

static const char *showcase_name(const WorldObj *o) {
    if (o == nullptr || o->data == nullptr) {
        return "Showcase";
    }
    const ShowcaseNode *n = (const ShowcaseNode *)o->data;
    return n->name[0] != '\0' ? n->name : "Showcase";
}

static const WorldOps s_ops = {
    .hit           = showcase_hit,
    .on_click      = showcase_on_click,
    .prepare_scene = showcase_prepare_scene,
    .advance       = showcase_advance,
    .busy          = showcase_busy,
    .toggle_spin   = showcase_toggle_spin,
    .toggle_glow   = showcase_toggle_glow,
    .respin        = showcase_respin,
    .remove        = showcase_remove,
    .vertices      = showcase_vertices,
    .name          = showcase_name,
    .simulate      = showcase_simulate,
};

const WorldOps *showcase_ops(void) {
    return &s_ops;
}

void showcase_kind_reset(void) {
    soft_human_reset();
    human_stream_reset();
    memset(s_nodes, 0, sizeof s_nodes);
    memset(s_prims, 0, sizeof s_prims);
    for (uint32_t i = 0u; i < SHS_COUNT; ++i) {
        s_meshes[i] = (ShowcaseMeshCache){ .mesh_id = K_SCENE_INVALID_MESH };
    }
    memset(s_mats, 0, sizeof s_mats);
    memset(s_mat_ready, 0, sizeof s_mat_ready);
    s_node_count      = 0u;
    s_prim_count      = 0u;
    s_tex_brushed_nrm = K_TEX_INVALID;
    s_tex_skin_nrm    = K_TEX_INVALID;
    s_tex_marble_base = K_TEX_INVALID;
    s_tex_slate_nrm   = K_TEX_INVALID;
    s_tex_slate_occ   = K_TEX_INVALID;
    s_assets_ready    = false;
}

// ---------------------------------------------------------------------------
// Name Lookups & ECS Spawners
// ---------------------------------------------------------------------------

static bool streq_ci(const char *a, const char *b) {
    if (a == nullptr || b == nullptr) return false;
    while (*a != '\0' && *b != '\0') {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) {
            return false;
        }
        ++a; ++b;
    }
    return *a == '\0' && *b == '\0';
}

static int parse_shape_name(const char *name) {
    if (streq_ci(name, "sphere"))     return (int)SHS_SPHERE;
    if (streq_ci(name, "torusknot"))  return (int)SHS_TORUSKNOT;
    if (streq_ci(name, "shaderball")) return (int)SHS_SHADERBALL;
    if (streq_ci(name, "vase"))       return (int)SHS_VASE;
    if (streq_ci(name, "bust"))       return (int)SHS_BUST;
    if (streq_ci(name, "pedestal"))   return (int)SHS_PEDESTAL;
    if (streq_ci(name, "box"))        return (int)SHS_BOX;
    if (streq_ci(name, "cylinder"))   return (int)SHS_CYLINDER;
    return -1;
}

static int parse_material_name(const char *name) {
    if (streq_ci(name, "skin"))      return (int)SHM_SKIN;
    if (streq_ci(name, "jade"))      return (int)SHM_JADE;
    if (streq_ci(name, "marble"))    return (int)SHM_MARBLE;
    if (streq_ci(name, "carpaint"))  return (int)SHM_CARPAINT;
    if (streq_ci(name, "cobalt"))    return (int)SHM_COBALT;
    if (streq_ci(name, "gold"))      return (int)SHM_GOLD;
    if (streq_ci(name, "titanium"))  return (int)SHM_TITANIUM;
    if (streq_ci(name, "copper"))    return (int)SHM_COPPER;
    if (streq_ci(name, "porcelain")) return (int)SHM_PORCELAIN;
    if (streq_ci(name, "wax"))       return (int)SHM_WAX;
    if (streq_ci(name, "neon"))      return (int)SHM_NEON;
    if (streq_ci(name, "plinth"))    return (int)SHM_PLINTH_DARK;
    if (streq_ci(name, "flagstone")) return (int)SHM_FLAGSTONE;
    if (streq_ci(name, "masonry"))   return (int)SHM_MASONRY;
    return -1;
}

static EcsEntity spawn_showcase_node(const char *label,
                                     ShowcaseShapeId prim0_shape, ShowcaseMatId prim0_mat,
                                     bool has_prim1, ShowcaseShapeId prim1_shape, ShowcaseMatId prim1_mat,
                                     const float local_pos[3], const float local_rot[4],
                                     const float local_scl[3], EcsEntity parent,
                                     bool spinning, float spin_speed_rad_s,
                                     int32_t soft_part, bool is_soft_driver) {
    if (s_node_count >= k_showcase_node_cap) {
        return ECS_NULL_ENTITY;
    }
    const uint32_t needed = has_prim1 ? 2u : 1u;
    if (s_prim_count + needed > k_showcase_prim_cap) {
        return ECS_NULL_ENTITY;
    }

    float hs_min[3] = {0};
    float hs_max[3] = {0};
    const bool use_stream = (soft_part >= 0) &&
                            human_stream_part_bounds((uint32_t)soft_part, hs_min, hs_max);

    const ShowcaseMeshCache *m0 = use_stream ? nullptr : ensure_shape_mesh(prim0_shape);
    if (!use_stream && m0 == nullptr) {
        return ECS_NULL_ENTITY;
    }
    const ShowcaseMeshCache *m1 = has_prim1 ? ensure_shape_mesh(prim1_shape) : nullptr;

    ShowcaseNode *n = &s_nodes[s_node_count++];
    *n = (ShowcaseNode){
        .used             = true,
        .first_prim       = s_prim_count,
        .prim_count       = 0u,
        .spinning         = spinning,
        .spin_speed_rad_s = spin_speed_rad_s,
        .soft_part        = soft_part,
        .is_soft_driver   = is_soft_driver,
        .streamed_human   = use_stream,
    };
    snprintf(n->name, sizeof n->name, "%s", label);

    float bmin[3] = {
        use_stream ? hs_min[0] : m0->local_min[0],
        use_stream ? hs_min[1] : m0->local_min[1],
        use_stream ? hs_min[2] : m0->local_min[2],
    };
    float bmax[3] = {
        use_stream ? hs_max[0] : m0->local_max[0],
        use_stream ? hs_max[1] : m0->local_max[1],
        use_stream ? hs_max[2] : m0->local_max[2],
    };

    s_prims[s_prim_count++] = (ShowcasePrimSlot){
        .scene_mesh_id = use_stream ? K_SCENE_INVALID_MESH : m0->mesh_id,
        .pbr_mat_id    = ensure_showcase_mat(prim0_mat),
        .inst_flags    = SCENE_INST_FLAG_PBR,
        .vert_count    = use_stream ? 0u : m0->vert_count,
    };
    n->prim_count++;
    if (!use_stream) {
        n->total_verts += m0->vert_count;
    }

    if (m1 != nullptr) {
        s_prims[s_prim_count++] = (ShowcasePrimSlot){
            .scene_mesh_id = m1->mesh_id,
            .pbr_mat_id    = ensure_showcase_mat(prim1_mat),
            .inst_flags    = SCENE_INST_FLAG_PBR,
            .vert_count    = m1->vert_count,
        };
        n->prim_count++;
        n->total_verts += m1->vert_count;
        for (int a = 0; a < 3; ++a) {
            if (m1->local_min[a] < bmin[a]) bmin[a] = m1->local_min[a];
            if (m1->local_max[a] > bmax[a]) bmax[a] = m1->local_max[a];
        }
    }

    int tidx = table_add(&s_ops, n, (Coord){ local_pos[0], local_pos[1], local_pos[2] }, nullptr);
    if (tidx < 0) {
        return ECS_NULL_ENTITY;
    }
    WorldObj *wo = table_at(tidx);
    EcsEntity ent = wo != nullptr ? wo->entity : ECS_NULL_ENTITY;
    if (ent == ECS_NULL_ENTITY) {
        return ECS_NULL_ENTITY;
    }

    EcsWorld *ecs = world_ecs();
    uint32_t d = ecs_dense_index(ecs, ent);
    if (d != ECS_INVALID_DENSE) {
        ecs->kind[d] = (uint8_t)ECS_KIND_MESH;
    }
    ecs_set_local_trs(ecs, ent, local_pos, local_rot, local_scl);
    ecs_set_local_bounds_box(ecs, ent, bmin, bmax);
    if (parent != ECS_NULL_ENTITY) {
        (void)ecs_set_parent(ecs, ent, parent, false);
    }
    return ent;
}

bool showcase_kind_spawn_pbr(const char *shape, const char *material, Coord at,
                             float scale, float yaw_deg, bool spinning) {
    int sid = parse_shape_name(shape);
    int mid = parse_material_name(material);
    if (sid < 0 || mid < 0) {
        fprintf(stderr, "[Showcase] Unknown pbr shape '%s' or material '%s'\n",
                shape != nullptr ? shape : "", material != nullptr ? material : "");
        return false;
    }
    if (scale <= 0.0f) {
        scale = 1.0f;
    }
    ensure_assets_ready();

    char label[48];
    snprintf(label, sizeof label, "%s_%s", material, shape);
    float pos[3] = { at.x, at.y, at.z };
    float rot[4];
    ecs_quat_from_axis_angle((const float[3]){ 0.0f, 0.0f, 1.0f }, yaw_deg * k_deg_to_rad, rot);
    float scl[3] = { scale, scale, scale };

    EcsEntity ent = spawn_showcase_node(label, (ShowcaseShapeId)sid, (ShowcaseMatId)mid,
                                        false, SHS_SPHERE, SHM_SKIN,
                                        pos, rot, scl, ECS_NULL_ENTITY,
                                        spinning, 0.42f, -1, false);
    if (ent == ECS_NULL_ENTITY) {
        return false;
    }
    ecs_propagate_transforms(world_ecs());
    table_sync_ecs(true);
    return true;
}

bool showcase_kind_spawn_figure(Coord at, float scale, float yaw_deg) {
    if (scale <= 0.0f) {
        scale = 1.0f;
    }
    ensure_assets_ready();
    const bool streamed = human_stream_prepare();

    const float one[3] = { 1.0f, 1.0f, 1.0f };
    const float root_scl[3] = { scale, scale, scale };
    const float root_pos[3] = { at.x, at.y, at.z };
    float root_rot[4];
    ecs_quat_from_axis_angle((const float[3]){ 0.0f, 0.0f, 1.0f }, yaw_deg * k_deg_to_rad, root_rot);

    // 1. Museum Plinth Root (height = 52; feet stand flat at local z = 52)
    EcsEntity e_plinth = spawn_showcase_node("Figure_Plinth", SHS_FIG_PLINTH, SHM_PLINTH_DARK,
                                             false, SHS_SPHERE, SHM_SKIN,
                                             root_pos, root_rot, root_scl, ECS_NULL_ENTITY,
                                             false, 0.0f, -1, false);
    if (e_plinth == ECS_NULL_ENTITY) {
        return false;
    }

    const HumanBoneBind *bb = human_sdf_bind_bones();
    const float q_id[4] = { 0.0f, 0.0f, 0.0f, 1.0f };

    // 2. Seamless Connected Skeletal Hierarchy aligned 1:1 with canonical SDF bind pose
    //    (Zero disconnected caps; 2-Bone IK keeps all joints strictly connected on gizmo Move!)
    const float p_torso[3] = { 0.0f, 0.0f, 52.0f + bb[HBONE_TORSO].root_pos[2] };
    EcsEntity e_torso = spawn_showcase_node("Figure_Torso", SHS_FIG_TORSO, SHM_SKIN,
                                            false, SHS_FIG_COLLAR, SHM_TITANIUM,
                                            p_torso, q_id, one, e_plinth, false, 0.0f,
                                            (int32_t)SOFT_PART_TORSO, true);

    const float p_head[3] = {
        bb[HBONE_HEAD].root_pos[0] - bb[HBONE_TORSO].root_pos[0],
        bb[HBONE_HEAD].root_pos[1] - bb[HBONE_TORSO].root_pos[1],
        bb[HBONE_HEAD].root_pos[2] - bb[HBONE_TORSO].root_pos[2],
    };
    EcsEntity e_head = spawn_showcase_node("Figure_Head", SHS_FIG_HEAD, SHM_SKIN,
                                           true, SHS_FIG_EYES, SHM_EYE_WET,
                                           p_head, q_id, one, e_torso, false, 0.0f,
                                           (int32_t)SOFT_PART_HEAD, false);

    const float p_sh_l[3] = {
        bb[HBONE_UPPER_ARM_L].root_pos[0] - bb[HBONE_TORSO].root_pos[0],
        bb[HBONE_UPPER_ARM_L].root_pos[1] - bb[HBONE_TORSO].root_pos[1],
        bb[HBONE_UPPER_ARM_L].root_pos[2] - bb[HBONE_TORSO].root_pos[2],
    };
    EcsEntity e_uarm_l = spawn_showcase_node("Figure_UpperArm_L", SHS_FIG_UPPER_ARM_L, SHM_SKIN,
                                             false, SHS_SPHERE, SHM_SKIN,
                                             p_sh_l, q_id, one, e_torso, false, 0.0f,
                                             (int32_t)SOFT_PART_UPPER_ARM_L, false);

    EcsEntity e_farm_l = spawn_showcase_node("Figure_Forearm_L", SHS_FIG_FOREARM_L, SHM_SKIN,
                                             false, SHS_SPHERE, SHM_SKIN,
                                             bb[HBONE_FOREARM_L].local_pos, q_id, one, e_uarm_l, false, 0.0f,
                                             (int32_t)SOFT_PART_FOREARM_L, false);

    const float p_sh_r[3] = {
        bb[HBONE_UPPER_ARM_R].root_pos[0] - bb[HBONE_TORSO].root_pos[0],
        bb[HBONE_UPPER_ARM_R].root_pos[1] - bb[HBONE_TORSO].root_pos[1],
        bb[HBONE_UPPER_ARM_R].root_pos[2] - bb[HBONE_TORSO].root_pos[2],
    };
    EcsEntity e_uarm_r = spawn_showcase_node("Figure_UpperArm_R", SHS_FIG_UPPER_ARM_R, SHM_SKIN,
                                             false, SHS_SPHERE, SHM_SKIN,
                                             p_sh_r, q_id, one, e_torso, false, 0.0f,
                                             (int32_t)SOFT_PART_UPPER_ARM_R, false);

    EcsEntity e_farm_r = spawn_showcase_node("Figure_Forearm_R", SHS_FIG_FOREARM_R, SHM_SKIN,
                                             false, SHS_SPHERE, SHM_SKIN,
                                             bb[HBONE_FOREARM_R].local_pos, q_id, one, e_uarm_r, false, 0.0f,
                                             (int32_t)SOFT_PART_FOREARM_R, false);

    const float p_hip_l[3] = {
        bb[HBONE_THIGH_L].root_pos[0] - bb[HBONE_TORSO].root_pos[0],
        bb[HBONE_THIGH_L].root_pos[1] - bb[HBONE_TORSO].root_pos[1],
        bb[HBONE_THIGH_L].root_pos[2] - bb[HBONE_TORSO].root_pos[2],
    };
    EcsEntity e_thigh_l = spawn_showcase_node("Figure_Thigh_L", SHS_FIG_THIGH_L, SHM_SKIN,
                                              false, SHS_SPHERE, SHM_SKIN,
                                              p_hip_l, q_id, one, e_torso, false, 0.0f,
                                              (int32_t)SOFT_PART_THIGH_L, false);

    EcsEntity e_shin_l = spawn_showcase_node("Figure_Shin_L", SHS_FIG_SHIN_L, SHM_SKIN,
                                             false, SHS_SPHERE, SHM_SKIN,
                                             bb[HBONE_SHIN_L].local_pos, q_id, one, e_thigh_l, false, 0.0f,
                                             (int32_t)SOFT_PART_SHIN_L, false);

    const float p_hip_r[3] = {
        bb[HBONE_THIGH_R].root_pos[0] - bb[HBONE_TORSO].root_pos[0],
        bb[HBONE_THIGH_R].root_pos[1] - bb[HBONE_TORSO].root_pos[1],
        bb[HBONE_THIGH_R].root_pos[2] - bb[HBONE_TORSO].root_pos[2],
    };
    EcsEntity e_thigh_r = spawn_showcase_node("Figure_Thigh_R", SHS_FIG_THIGH_R, SHM_SKIN,
                                              false, SHS_SPHERE, SHM_SKIN,
                                              p_hip_r, q_id, one, e_torso, false, 0.0f,
                                              (int32_t)SOFT_PART_THIGH_R, false);

    EcsEntity e_shin_r = spawn_showcase_node("Figure_Shin_R", SHS_FIG_SHIN_R, SHM_SKIN,
                                             false, SHS_SPHERE, SHM_SKIN,
                                             bb[HBONE_SHIN_R].local_pos, q_id, one, e_thigh_r, false, 0.0f,
                                             (int32_t)SOFT_PART_SHIN_R, false);

    ecs_propagate_transforms(world_ecs());
    table_sync_ecs(true);

    const EcsEntity part_ents[SOFT_PART_COUNT] = {
        [SOFT_PART_TORSO]       = e_torso,
        [SOFT_PART_HEAD]        = e_head,
        [SOFT_PART_UPPER_ARM_L] = e_uarm_l,
        [SOFT_PART_FOREARM_L]   = e_farm_l,
        [SOFT_PART_UPPER_ARM_R] = e_uarm_r,
        [SOFT_PART_FOREARM_R]   = e_farm_r,
        [SOFT_PART_THIGH_L]     = e_thigh_l,
        [SOFT_PART_SHIN_L]      = e_shin_l,
        [SOFT_PART_THIGH_R]     = e_thigh_r,
        [SOFT_PART_SHIN_R]      = e_shin_r,
    };
    soft_human_init(part_ents, at.z + 52.0f * scale);
    if (streamed) {
        human_stream_bind_entities(e_plinth, part_ents);
    }

    printf("[Showcase] Spawned seamless connected humanoid figure (11-bone GPU skinning + 2-Bone IK + living breathing/sway + SSS skin + wet eyes + GPU AVBD soft body%s)\n",
           streamed ? " + Stage 3 virtualized SDF .hpack io_uring streaming" : "");
    fflush(stdout);
    return true;
}
