#include "game.h"
#include "ecs/ecs.h"
#include "scene/geom.h"
#include "texture/relief.h"
#include "texture/texture.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static constexpr float k_pi       = 3.14159265358979323846f;
static constexpr float k_arena_r  = 2050.0f; // 41m x 41m playable sunken temple courtyard
static constexpr float k_step_h   = 38.0f;   // Auto step-up height for stairs
static constexpr float k_gravity  = -1750.0f;

enum : uint32_t {
    k_world_box_cap   = 48u,
    k_brazier_count   = 4u,
    k_max_sparks      = 48u,
    k_dust_mote_count = 28u,
};

typedef struct GameSpark {
    float pos[3];
    float vel[3];
    float life;
    float max_life;
    float size;
    bool  heavy;
} GameSpark;

static const float k_brazier_pos[k_brazier_count][3] = {
    { -310.0f,  310.0f, 145.0f }, // Inner dais NW pedestal top (z = 60 + 85 = 145)
    {  310.0f,  310.0f, 145.0f }, // Inner dais NE pedestal top
    { -360.0f, -640.0f,  85.0f }, // South entrance gate SW pedestal top (z = 85)
    {  360.0f, -640.0f,  85.0f }, // South entrance gate SE pedestal top
};

static uint32_t s_mesh_bar          = K_SCENE_INVALID_MESH;
static uint32_t s_mesh_floor        = K_SCENE_INVALID_MESH;
static uint32_t s_mesh_brazier_bowl = K_SCENE_INVALID_MESH;
static uint32_t s_mesh_brazier_coal = K_SCENE_INVALID_MESH;
static uint32_t s_mesh_medallion    = K_SCENE_INVALID_MESH;
static uint32_t s_mesh_medallion_in = K_SCENE_INVALID_MESH;
static uint32_t s_mesh_slash        = K_SCENE_INVALID_MESH;
static uint32_t s_mesh_vfx_quad     = K_SCENE_INVALID_MESH;

static uint32_t s_mat_floor         = 0u;
static uint32_t s_mat_stone         = 0u;
static uint32_t s_mat_platform      = 0u;
static uint32_t s_mat_wall          = 0u;
static uint32_t s_mat_bronze        = 0u;
static uint32_t s_mat_obsidian      = 0u;
static uint32_t s_mat_coal          = 0u;
static uint32_t s_mat_flame         = 0u;
static uint32_t s_mat_ember         = 0u;
static uint32_t s_mat_dust          = 0u;
static uint32_t s_mat_spark         = 0u;
static uint32_t s_mat_slash         = 0u;
static uint32_t s_mat_hp_bg         = 0u;
static uint32_t s_mat_hp_fill       = 0u;

static GameBox   s_boxes[k_world_box_cap];
static uint32_t  s_box_count = 0u;
static EcsWorld  s_ecs;
static EcsEntity s_coal_ents[k_brazier_count];
static GameSpark s_sparks[k_max_sparks];
static uint32_t  s_spark_rng = 0x5EED1234u;
static float     s_impact_flash_pos[3] = {0};
static float     s_impact_flash_t      = 0.0f;

EcsWorld *game_world_ecs(void) {
    return &s_ecs;
}

static float clamp_f(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static float angle_wrap(float a) {
    while (a >  k_pi) a -= 2.0f * k_pi;
    while (a < -k_pi) a += 2.0f * k_pi;
    return a;
}

static float rand01(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13u;
    x ^= x >> 17u;
    x ^= x << 5u;
    *state = x;
    return (float)(x & 0xFFFFFFu) / 16777216.0f;
}

// ------------------------------------------------------------------ procedural meshes & wet PBR textures

static ScenePbrCorner make_pbr_corner(float x, float y, float z,
                                      float nx, float ny, float nz,
                                      float tx, float ty, float tz, float tw,
                                      float u, float v) {
    return (ScenePbrCorner){
        .x = x, .y = y, .z = z,
        .nx = nx, .ny = ny, .nz = nz,
        .tx = tx, .ty = ty, .tz = tz, .tw = tw,
        .u = u, .v = v,
        .r = 1.0f, .g = 1.0f, .b = 1.0f, .a = 1.0f,
    };
}

static void add_quad_pbr(ScenePbrCorner *dst, uint32_t *n,
                         const float p0[3], const float p1[3],
                         const float p2[3], const float p3[3],
                         const float nrm[3], const float tan4[4],
                         float u0, float v0, float u1, float v1) {
    ScenePbrCorner c[4] = {
        make_pbr_corner(p0[0], p0[1], p0[2], nrm[0], nrm[1], nrm[2], tan4[0], tan4[1], tan4[2], tan4[3], u0, v0),
        make_pbr_corner(p1[0], p1[1], p1[2], nrm[0], nrm[1], nrm[2], tan4[0], tan4[1], tan4[2], tan4[3], u1, v0),
        make_pbr_corner(p2[0], p2[1], p2[2], nrm[0], nrm[1], nrm[2], tan4[0], tan4[1], tan4[2], tan4[3], u1, v1),
        make_pbr_corner(p3[0], p3[1], p3[2], nrm[0], nrm[1], nrm[2], tan4[0], tan4[1], tan4[2], tan4[3], u0, v1),
    };
    dst[(*n)++] = c[0]; dst[(*n)++] = c[1]; dst[(*n)++] = c[2];
    dst[(*n)++] = c[0]; dst[(*n)++] = c[2]; dst[(*n)++] = c[3];
}

static uint32_t build_unit_box_mesh(float uv_scale) {
    ScenePbrCorner corners[36];
    uint32_t n = 0u;
    const float h = 0.5f;
    add_quad_pbr(corners, &n,
                 (float[3]){-h, -h,  h}, (float[3]){ h, -h,  h},
                 (float[3]){ h,  h,  h}, (float[3]){-h,  h,  h},
                 (float[3]){ 0,  0,  1}, (float[4]){ 1,  0,  0,  1}, 0, 0, uv_scale, uv_scale);
    add_quad_pbr(corners, &n,
                 (float[3]){-h,  h, -h}, (float[3]){ h,  h, -h},
                 (float[3]){ h, -h, -h}, (float[3]){-h, -h, -h},
                 (float[3]){ 0,  0, -1}, (float[4]){ 1,  0,  0,  1}, 0, 0, uv_scale, uv_scale);
    add_quad_pbr(corners, &n,
                 (float[3]){ h, -h, -h}, (float[3]){ h,  h, -h},
                 (float[3]){ h,  h,  h}, (float[3]){ h, -h,  h},
                 (float[3]){ 1,  0,  0}, (float[4]){ 0,  1,  0,  1}, 0, 0, uv_scale, uv_scale);
    add_quad_pbr(corners, &n,
                 (float[3]){-h,  h, -h}, (float[3]){-h, -h, -h},
                 (float[3]){-h, -h,  h}, (float[3]){-h,  h,  h},
                 (float[3]){-1,  0,  0}, (float[4]){ 0, -1,  0,  1}, 0, 0, uv_scale, uv_scale);
    add_quad_pbr(corners, &n,
                 (float[3]){ h,  h, -h}, (float[3]){-h,  h, -h},
                 (float[3]){-h,  h,  h}, (float[3]){ h,  h,  h},
                 (float[3]){ 0,  1,  0}, (float[4]){-1,  0,  0,  1}, 0, 0, uv_scale, uv_scale);
    add_quad_pbr(corners, &n,
                 (float[3]){-h, -h, -h}, (float[3]){ h, -h, -h},
                 (float[3]){ h, -h,  h}, (float[3]){-h, -h,  h},
                 (float[3]){ 0, -1,  0}, (float[4]){ 1,  0,  0,  1}, 0, 0, uv_scale, uv_scale);
    uint32_t id = scene_register_mesh_pbr(corners, n, true, true);
    if (id != K_SCENE_INVALID_MESH) {
        const float ext[3] = { 0.5f, 0.5f, 0.5f };
        scene_set_mesh_proxy_shape(id, LIGHTING_PROXY_OBB, ext);
    }
    return id;
}

// Tapered diamond billboard quad in XZ plane (for fire tongues, floating embers, dust motes & sparks)
static uint32_t build_vfx_diamond_mesh(void) {
    ScenePbrCorner corners[12];
    uint32_t n = 0u;
    // Vertical diamond facing -Y/+Y (billboarded around Z)
    add_quad_pbr(corners, &n,
                 (float[3]){  0.0f, 0.0f, -0.5f },
                 (float[3]){  0.42f, 0.0f, -0.05f },
                 (float[3]){  0.0f, 0.0f,  0.65f },
                 (float[3]){ -0.42f, 0.0f, -0.05f },
                 (float[3]){ 0, -1, 0 }, (float[4]){ 1, 0, 0, 1 },
                 0.0f, 0.0f, 1.0f, 1.0f);
    // Crossed perpendicular diamond so flames have full 3D volume from any pitch angle
    add_quad_pbr(corners, &n,
                 (float[3]){ 0.0f,  0.0f, -0.5f },
                 (float[3]){ 0.0f,  0.42f, -0.05f },
                 (float[3]){ 0.0f,  0.0f,  0.65f },
                 (float[3]){ 0.0f, -0.42f, -0.05f },
                 (float[3]){ 1, 0, 0 }, (float[4]){ 0, 1, 0, 1 },
                 0.0f, 0.0f, 1.0f, 1.0f);
    return scene_register_mesh_pbr(corners, n, true, true);
}

static uint32_t build_beveled_column_mesh(float diam, float height) {
    // Sculpted classical temple column: stepped plinth + torus molding + entasis shaft + flared capital
    const float r  = 0.5f * diam;
    const float hz = 0.5f * height;
    const float profile[][2] = {
        { 0.0f,        -hz             },
        { r * 1.18f,   -hz             },
        { r * 1.18f,   -hz + 24.0f     },
        { r * 1.06f,   -hz + 36.0f     },
        { r * 1.12f,   -hz + 46.0f     }, // Classical Attic base torus ring
        { r * 0.96f,   -hz + 58.0f     },
        { r * 0.99f,    0.0f           }, // Subtle classical entasis swell
        { r * 0.89f,    hz - 54.0f     },
        { r * 1.04f,    hz - 38.0f     },
        { r * 1.18f,    hz - 20.0f     },
        { r * 1.18f,    hz             },
        { 0.0f,         hz             },
    };
    const SceneBevelLatheSpec lspec = {
        .bevel_radius    = fminf(4.6f, r * 0.09f),
        .radial_segments = 36u,
        .bevel_segments  = 3u,
        .u_tile          = 3.0f,
        .v_tile          = 4.0f,
    };
    SceneGeomMesh gm = {0};
    if (scene_geom_build_bevel_lathe(profile, (uint32_t)(sizeof(profile) / sizeof(profile[0])),
                                     &lspec, &gm) != 0) {
        return K_SCENE_INVALID_MESH;
    }
    uint32_t id = scene_register_mesh_pbr(gm.corners, gm.corner_count, gm.has_uv, gm.has_tangent);
    scene_geom_free(&gm);
    if (id != K_SCENE_INVALID_MESH) {
        const float ext[3] = { r, r, hz };
        scene_set_mesh_proxy_shape(id, LIGHTING_PROXY_CYLINDER, ext);
    }
    return id;
}

// Sculpted bronze temple brazier bowl seated flush at local z = 0 .. +34 cm (base rests on pedestal!)
static uint32_t build_brazier_bowl_mesh(void) {
    const float profile[][2] = {
        {  0.0f,   0.0f },
        { 22.0f,   0.0f }, // Seated plinth foot (flush on pedestal z=145 / z=85)
        { 22.0f,   5.5f },
        { 13.5f,  10.5f }, // Narrowed sculpted neck
        { 14.5f,  15.5f },
        { 32.0f,  26.0f }, // Wide flared fire-basin
        { 35.5f,  31.5f }, // Ornate rolled bronze rim
        { 31.0f,  34.0f },
        { 25.0f,  23.0f }, // Inner concave dish
        {  0.0f,  20.0f },
    };
    const SceneBevelLatheSpec lspec = {
        .bevel_radius    = 1.8f,
        .radial_segments = 28u,
        .bevel_segments  = 2u,
        .u_tile          = 2.0f,
        .v_tile          = 1.0f,
    };
    SceneGeomMesh gm = {0};
    if (scene_geom_build_bevel_lathe(profile, (uint32_t)(sizeof(profile) / sizeof(profile[0])),
                                     &lspec, &gm) != 0) {
        return K_SCENE_INVALID_MESH;
    }
    uint32_t id = scene_register_mesh_pbr(gm.corners, gm.corner_count, gm.has_uv, gm.has_tangent);
    scene_geom_free(&gm);
    if (id != K_SCENE_INVALID_MESH) {
        const float ext[3] = { 35.0f, 35.0f, 18.0f };
        scene_set_mesh_proxy_shape(id, LIGHTING_PROXY_CYLINDER, ext);
    }
    return id;
}

static uint32_t build_brazier_coal_mesh(void) {
    const SceneBevelCylSpec cspec = {
        .radius          = 22.0f,
        .height          = 11.0f,
        .bevel_radius    = 4.8f,
        .radial_segments = 20u,
        .bevel_segments  = 3u,
        .uv_world_scale  = 0.04f,
        .center_z        = true,
    };
    SceneGeomMesh gm = {0};
    if (scene_geom_build_bevel_cylinder(&cspec, &gm) != 0) {
        return K_SCENE_INVALID_MESH;
    }
    uint32_t id = scene_register_mesh_pbr(gm.corners, gm.corner_count, gm.has_uv, gm.has_tangent);
    scene_geom_free(&gm);
    if (id != K_SCENE_INVALID_MESH) {
        const float ext[3] = { 22.0f, 22.0f, 6.0f };
        scene_set_mesh_proxy_shape(id, LIGHTING_PROXY_ELLIPSOID, ext);
    }
    return id;
}

static uint32_t build_disc_mesh(float radius, float height, float uv_scale) {
    const SceneBevelCylSpec cspec = {
        .radius          = radius,
        .height          = height,
        .bevel_radius    = fminf(height * 0.42f, 2.0f),
        .radial_segments = 48u,
        .bevel_segments  = 2u,
        .uv_world_scale  = uv_scale,
        .center_z        = false,
    };
    SceneGeomMesh gm = {0};
    if (scene_geom_build_bevel_cylinder(&cspec, &gm) != 0) {
        return K_SCENE_INVALID_MESH;
    }
    uint32_t id = scene_register_mesh_pbr(gm.corners, gm.corner_count, gm.has_uv, gm.has_tangent);
    scene_geom_free(&gm);
    return id;
}

static uint32_t get_or_build_box_mesh(float sx, float sy, float sz, bool is_pillar) {
    for (uint32_t i = 0u; i < s_box_count; ++i) {
        float ex = s_boxes[i].max_v[0] - s_boxes[i].min_v[0];
        float ey = s_boxes[i].max_v[1] - s_boxes[i].min_v[1];
        float ez = s_boxes[i].max_v[2] - s_boxes[i].min_v[2];
        if (s_boxes[i].is_pillar == is_pillar &&
            fabsf(ex - sx) < 0.5f && fabsf(ey - sy) < 0.5f && fabsf(ez - sz) < 0.5f &&
            s_boxes[i].mesh_id != K_SCENE_INVALID_MESH) {
            return s_boxes[i].mesh_id;
        }
    }
    if (is_pillar) {
        return build_beveled_column_mesh(fminf(sx, sy), sz);
    }
    const float min_dim = fminf(sx, fminf(sy, sz));
    const float bevel_r = fminf(fmaxf(min_dim * 0.08f, 4.5f), 8.5f);
    const SceneBevelBoxSpec bspec = {
        .size           = { sx, sy, sz },
        .bevel_radius   = bevel_r,
        .bevel_segments = (sx > 1500.0f || sy > 1500.0f) ? 3u : 4u,
        .uv_world_scale = 1.0f / 180.0f,
        .flat_bottom    = true,
    };
    SceneGeomMesh gm = {0};
    if (scene_geom_build_bevel_box(&bspec, &gm) != 0) {
        return K_SCENE_INVALID_MESH;
    }
    uint32_t id = scene_register_mesh_pbr(gm.corners, gm.corner_count, gm.has_uv, gm.has_tangent);
    scene_geom_free(&gm);
    if (id != K_SCENE_INVALID_MESH) {
        const float ext[3] = { 0.5f * sx, 0.5f * sy, 0.5f * sz };
        scene_set_mesh_proxy_shape(id, LIGHTING_PROXY_OBB, ext);
    }
    return id;
}

static uint32_t build_slash_arc_mesh(void) {
    enum : uint32_t { k_seg = 16u };
    ScenePbrCorner corners[k_seg * 6u];
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < k_seg; ++i) {
        float t0 = (float)i / (float)k_seg;
        float t1 = (float)(i + 1u) / (float)k_seg;
        float a0 = (-1.22f + 2.44f * t0);
        float a1 = (-1.22f + 2.44f * t1);
        float w0 = sinf(t0 * k_pi);
        float w1 = sinf(t1 * k_pi);
        float r_out = 1.0f;
        float r_in0 = 1.0f - 0.36f * w0;
        float r_in1 = 1.0f - 0.36f * w1;

        float p0[3] = { sinf(a0) * r_in0, cosf(a0) * r_in0, 0.0f };
        float p1[3] = { sinf(a0) * r_out, cosf(a0) * r_out, 0.0f };
        float p2[3] = { sinf(a1) * r_out, cosf(a1) * r_out, 0.0f };
        float p3[3] = { sinf(a1) * r_in1, cosf(a1) * r_in1, 0.0f };
        add_quad_pbr(corners, &n, p0, p1, p2, p3,
                     (float[3]){ 0, 0, 1 }, (float[4]){ 1, 0, 0, 1 },
                     t0, 0.0f, t1, 1.0f);
    }
    return scene_register_mesh_pbr(corners, n, true, true);
}

// Carves realistic rainwater puddles directly into a periodic flagstone PBR pack
// (mirror-smooth roughness 0.04..0.10, darkened wet stone albedo, flat water normal -> vivid SSR!)
static void apply_rainwater_puddles(TextureReliefPack *pack) {
    if (pack == nullptr || pack->dim == 0u || pack->albedo_rgba == nullptr ||
        pack->mr_rgba == nullptr || pack->nh_rgba == nullptr) {
        return;
    }
    const uint32_t dim = pack->dim;
    for (uint32_t y = 0u; y < dim; ++y) {
        float v = (float)y / (float)dim;
        for (uint32_t x = 0u; x < dim; ++x) {
            float u = (float)x / (float)dim;
            size_t idx = ((size_t)y * dim + x) * 4u;

            // Periodic low-frequency rain puddle basin field (seamless tiling across flagstones)
            float w1 = sinf(u * 2.0f * k_pi + 0.6f) * cosf(v * 2.0f * k_pi - 0.4f);
            float w2 = 0.55f * sinf((u * 2.0f + v * 1.0f) * 2.0f * k_pi + 1.3f);
            float w3 = 0.30f * cosf((u * 1.0f - v * 2.0f) * 2.0f * k_pi - 0.9f);
            float basin = 0.50f + 0.34f * (w1 + w2 + w3);

            // Water pools preferentially inside lower flagstone depressions & mortar crevices
            float h_norm = (float)pack->nh_rgba[idx + 3u] / 255.0f;
            float pool_score = basin + (1.0f - h_norm) * 0.28f;
            float wet = clamp_f((pool_score - 0.62f) / 0.24f, 0.0f, 1.0f);
            float puddle = clamp_f((pool_score - 0.78f) / 0.14f, 0.0f, 1.0f);

            // Wet stone absorbs more light via internal Fresnel trapping (darkens ~0.60x)
            float dark = 1.0f - 0.38f * wet;
            for (int c = 0; c < 3; ++c) {
                float col = (float)pack->albedo_rgba[idx + (size_t)c] * dark;
                pack->albedo_rgba[idx + (size_t)c] = (uint8_t)clamp_f(col, 0.0f, 255.0f);
            }

            // Roughness drops sharply from dry carved stone (~0.62) -> damp (~0.24) -> mirror puddle (0.05)!
            float cur_r = (float)pack->mr_rgba[idx + 1u] / 255.0f;
            float damp_r = cur_r * (1.0f - 0.52f * wet) + 0.14f * wet;
            float final_r = damp_r * (1.0f - puddle) + 0.045f * puddle;
            pack->mr_rgba[idx + 1u] = (uint8_t)(clamp_f(final_r, 0.035f, 1.0f) * 255.0f + 0.5f);

            // Flatten tangent-space normal toward mirror-level (128, 128, 255) inside standing puddles
            if (puddle > 0.01f) {
                float nx = (float)pack->nh_rgba[idx + 0u];
                float ny = (float)pack->nh_rgba[idx + 1u];
                float nz = (float)pack->nh_rgba[idx + 2u];
                pack->nh_rgba[idx + 0u] = (uint8_t)(nx + (128.0f - nx) * puddle * 0.92f);
                pack->nh_rgba[idx + 1u] = (uint8_t)(ny + (128.0f - ny) * puddle * 0.92f);
                pack->nh_rgba[idx + 2u] = (uint8_t)(nz + (255.0f - nz) * puddle * 0.92f);
            }
        }
    }
}

static void upload_relief_pack(TextureReliefPack *pack, TextureReliefMaterial *out) {
    out->tex_base = K_TEX_WHITE_SRGB;
    out->tex_nh   = K_TEX_FLAT_NORMAL;
    out->tex_mr   = K_TEX_WHITE_LINEAR;
    out->tex_occ  = K_TEX_WHITE_LINEAR;
    if (pack == nullptr || pack->dim == 0u) return;
    if (pack->albedo_rgba != nullptr) {
        uint32_t t = texture_create_rgba8(pack->albedo_rgba, pack->dim, pack->dim, true);
        if (t != K_TEX_INVALID) out->tex_base = t;
    }
    if (pack->nh_rgba != nullptr) {
        uint32_t t = texture_create_rgba8(pack->nh_rgba, pack->dim, pack->dim, false);
        if (t != K_TEX_INVALID) out->tex_nh = t;
    }
    if (pack->mr_rgba != nullptr) {
        uint32_t t = texture_create_rgba8(pack->mr_rgba, pack->dim, pack->dim, false);
        if (t != K_TEX_INVALID) out->tex_mr = t;
    }
    if (pack->occ_rgba != nullptr) {
        uint32_t t = texture_create_rgba8(pack->occ_rgba, pack->dim, pack->dim, false);
        if (t != K_TEX_INVALID) out->tex_occ = t;
    }
    texture_relief_free_pack(pack);
}

static void add_box(float cx, float cy, float z_bot, float sx, float sy, float sz,
                    uint32_t mat_id, bool is_pillar, bool collide) {
    uint32_t mid = get_or_build_box_mesh(sx, sy, sz, is_pillar);
    int32_t  tag = -1;
    if (collide && s_box_count < k_world_box_cap) {
        uint32_t idx = s_box_count++;
        s_boxes[idx] = (GameBox){
            .min_v     = { cx - sx * 0.5f, cy - sy * 0.5f, z_bot },
            .max_v     = { cx + sx * 0.5f, cy + sy * 0.5f, z_bot + sz },
            .mat_id    = mat_id,
            .mesh_id   = mid,
            .is_pillar = is_pillar,
        };
        tag = (int32_t)idx;
    }
    if (mid != K_SCENE_INVALID_MESH) {
        EcsEntity e = ecs_spawn(&s_ecs, is_pillar ? "pillar" : "arch", ECS_KIND_PROP,
                                ECS_COMP_TRANSFORM | ECS_COMP_RENDER, tag);
        if (e != ECS_NULL_ENTITY) {
            const float pos[3] = { cx, cy, z_bot + sz * 0.5f };
            const float rot[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
            const float scl[3] = { 1.0f, 1.0f, 1.0f };
            ecs_set_local_trs(&s_ecs, e, pos, rot, scl);
            ecs_set_renderable(&s_ecs, e, mid, mat_id, SCENE_INST_FLAG_PBR);
        }
    }
}

int game_world_init(void) {
    s_box_count = 0u;
    memset(s_sparks, 0, sizeof(s_sparks));
    s_impact_flash_t = 0.0f;
    ecs_world_init(&s_ecs);
    for (uint32_t i = 0u; i < k_brazier_count; ++i) s_coal_ents[i] = ECS_NULL_ENTITY;

    TextureReliefPack     pack       = {0};
    TextureReliefMaterial mat_flag   = {0};
    TextureReliefMaterial mat_mason  = {0};
    TextureReliefMaterial mat_metal  = {0};
    TextureReliefMaterial mat_basalt = {0};

    if (texture_relief_build_flagstone(512u, 101u, &pack) == 0) {
        apply_rainwater_puddles(&pack); // Wet courtyard puddles for vivid Bounded-VNDF SSR!
        upload_relief_pack(&pack, &mat_flag);
    }
    if (texture_relief_build_masonry(512u, 207u, &pack) == 0) {
        upload_relief_pack(&pack, &mat_mason);
    }
    if (texture_relief_build_brushed_metal(256u, 311u, true, &pack) == 0) {
        upload_relief_pack(&pack, &mat_metal);
    }
    if (texture_relief_build_basalt(256u, 419u, true, &pack) == 0) {
        upload_relief_pack(&pack, &mat_basalt);
    }

    const uint32_t k_pom_pbr_flags = PBR_MAT_FLAG_HAS_BASE_TEX | PBR_MAT_FLAG_HAS_MR_TEX |
                                     PBR_MAT_FLAG_HAS_NORMAL | PBR_MAT_FLAG_HAS_OCC |
                                     PBR_MAT_FLAG_HAS_TANGENTS;

    // 1. Rain-Slicked Flagstone Courtyard Floor (POM mortar joints + wet SSR puddle reflections)
    PbrMaterialGpu mf = texture_pbr_material_default();
    mf.tex_base           = mat_flag.tex_base;
    mf.tex_normal         = mat_flag.tex_nh;
    mf.tex_mr             = mat_flag.tex_mr;
    mf.tex_occ            = mat_flag.tex_occ;
    mf.normal_scale       = 1.05f;
    mf.occlusion_strength = 0.88f;
    mf.roughness_factor   = 1.0f;
    mf.metallic_factor    = 1.0f;
    mf.flags              = k_pom_pbr_flags | texture_pbr_pack_pom_flags(0.024f, 0.92f);
    s_mat_floor = texture_register_material(&mf);

    // 2. Warm Sun-Baked Travertine Temple Masonry (dais, steps, columns, architrave lintels)
    PbrMaterialGpu ms = texture_pbr_material_default();
    ms.base_color_factor[0] = 0.84f; ms.base_color_factor[1] = 0.76f; ms.base_color_factor[2] = 0.64f;
    ms.tex_base             = mat_mason.tex_base;
    ms.tex_normal           = mat_mason.tex_nh;
    ms.tex_mr               = mat_mason.tex_mr;
    ms.tex_occ              = mat_mason.tex_occ;
    ms.normal_scale         = 0.95f;
    ms.occlusion_strength   = 0.84f;
    ms.roughness_factor     = 1.0f;
    ms.metallic_factor      = 1.0f;
    ms.flags                = k_pom_pbr_flags | texture_pbr_pack_pom_flags(0.023f, 0.88f);
    s_mat_stone = texture_register_material(&ms);

    // 3. Machined Brushed Slate-Bronze Parkour Monoliths (clearcoat + anisotropy)
    PbrMaterialGpu mp = texture_pbr_material_default();
    mp.base_color_factor[0] = 0.48f; mp.base_color_factor[1] = 0.54f; mp.base_color_factor[2] = 0.62f;
    mp.tex_base             = mat_metal.tex_base;
    mp.tex_normal           = mat_metal.tex_nh;
    mp.tex_mr               = mat_metal.tex_mr;
    mp.tex_occ              = mat_metal.tex_occ;
    mp.normal_scale         = 0.90f;
    mp.occlusion_strength   = 0.84f;
    mp.roughness_factor     = 0.88f;
    mp.metallic_factor      = 0.62f;
    mp.flags                = k_pom_pbr_flags | PBR_MAT_FLAG_HAS_CLEARCOAT | PBR_MAT_FLAG_HAS_ANISOTROPY |
                              texture_pbr_pack_pom_flags(0.018f, 0.85f);
    mp.coat_aniso_packed    = texture_pbr_pack_coat_aniso(0.32f, 0.16f, 0.45f, 0.0f);
    s_mat_platform = texture_register_material(&mp);

    // 4. Carved Dark Volcanic Basalt (perimeter walls, brazier pedestals, outer ruin obelisks)
    PbrMaterialGpu mw = texture_pbr_material_default();
    mw.base_color_factor[0] = 0.28f; mw.base_color_factor[1] = 0.30f; mw.base_color_factor[2] = 0.35f;
    mw.tex_base             = mat_basalt.tex_base;
    mw.tex_normal           = mat_basalt.tex_nh;
    mw.tex_mr               = mat_basalt.tex_mr;
    mw.tex_occ              = mat_basalt.tex_occ;
    mw.normal_scale         = 0.95f;
    mw.occlusion_strength   = 0.86f;
    mw.roughness_factor     = 0.94f;
    mw.metallic_factor      = 1.0f;
    mw.flags                = k_pom_pbr_flags | texture_pbr_pack_pom_flags(0.022f, 0.88f);
    s_mat_wall = texture_register_material(&mw);

    // 5. Antique Burnished Bronze (brazier bowls & central sanctuary medallion ring)
    PbrMaterialGpu mbrz = texture_pbr_material_default();
    mbrz.base_color_factor[0] = 0.78f; mbrz.base_color_factor[1] = 0.56f; mbrz.base_color_factor[2] = 0.26f;
    mbrz.tex_base             = mat_metal.tex_base;
    mbrz.tex_normal           = mat_metal.tex_nh;
    mbrz.tex_mr               = mat_metal.tex_mr;
    mbrz.tex_occ              = mat_metal.tex_occ;
    mbrz.metallic_factor      = 0.94f;
    mbrz.roughness_factor     = 0.42f;
    mbrz.normal_scale         = 0.65f;
    mbrz.flags                = k_pom_pbr_flags | PBR_MAT_FLAG_HAS_ANISOTROPY | PBR_MAT_FLAG_HAS_CLEARCOAT;
    mbrz.coat_aniso_packed    = texture_pbr_pack_coat_aniso(0.35f, 0.14f, 0.62f, 0.0f);
    s_mat_bronze = texture_register_material(&mbrz);

    // 6. Polished Obsidian-Marble Sanctuary Inlay (mirror-like roughness 0.07 -> showcases SSR!)
    PbrMaterialGpu mobs = texture_pbr_material_default();
    mobs.base_color_factor[0] = 0.07f; mobs.base_color_factor[1] = 0.08f; mobs.base_color_factor[2] = 0.10f;
    mobs.tex_base             = mat_basalt.tex_base;
    mobs.tex_normal           = mat_basalt.tex_nh;
    mobs.normal_scale         = 0.18f;
    mobs.metallic_factor      = 0.06f;
    mobs.roughness_factor     = 0.07f;
    mobs.flags                = PBR_MAT_FLAG_HAS_BASE_TEX | PBR_MAT_FLAG_HAS_NORMAL |
                                PBR_MAT_FLAG_HAS_TANGENTS | PBR_MAT_FLAG_HAS_CLEARCOAT;
    mobs.coat_aniso_packed    = texture_pbr_pack_coat_aniso(0.75f, 0.05f, 0.0f, 0.0f);
    s_mat_obsidian = texture_register_material(&mobs);

    // 7. Incandescent Brazier Ember Bed + Translucent VFX Materials
    PbrMaterialGpu mcoal = texture_pbr_material_default();
    mcoal.base_color_factor[0] = 1.0f; mcoal.base_color_factor[1] = 0.62f; mcoal.base_color_factor[2] = 0.20f;
    mcoal.emissive_factor[0]   = 11.0f; mcoal.emissive_factor[1]  = 3.8f;  mcoal.emissive_factor[2]   = 0.75f;
    mcoal.roughness_factor     = 0.35f;
    s_mat_coal = texture_register_material(&mcoal);

    PbrMaterialGpu mflm = texture_pbr_material_default();
    mflm.base_color_factor[0] = 1.0f; mflm.base_color_factor[1] = 0.68f; mflm.base_color_factor[2] = 0.24f;
    mflm.base_color_factor[3] = 0.72f;
    mflm.emissive_factor[0]   = 9.5f; mflm.emissive_factor[1]   = 3.4f;  mflm.emissive_factor[2]   = 0.55f;
    mflm.flags                = PBR_MAT_FLAG_UNLIT | PBR_MAT_FLAG_DOUBLE_SIDED | PBR_MAT_FLAG_ALPHA_BLEND;
    s_mat_flame = texture_register_material(&mflm);

    PbrMaterialGpu memb = texture_pbr_material_default();
    memb.base_color_factor[0] = 1.0f; memb.base_color_factor[1] = 0.76f; memb.base_color_factor[2] = 0.32f;
    memb.base_color_factor[3] = 0.85f;
    memb.emissive_factor[0]   = 14.0f; memb.emissive_factor[1]  = 5.5f;  memb.emissive_factor[2]   = 1.2f;
    memb.flags                = PBR_MAT_FLAG_UNLIT | PBR_MAT_FLAG_DOUBLE_SIDED | PBR_MAT_FLAG_ALPHA_BLEND;
    s_mat_ember = texture_register_material(&memb);

    PbrMaterialGpu mdst = texture_pbr_material_default();
    mdst.base_color_factor[0] = 1.0f; mdst.base_color_factor[1] = 0.86f; mdst.base_color_factor[2] = 0.58f;
    mdst.base_color_factor[3] = 0.38f;
    mdst.emissive_factor[0]   = 2.6f; mdst.emissive_factor[1]   = 1.8f;  mdst.emissive_factor[2]   = 0.85f;
    mdst.flags                = PBR_MAT_FLAG_UNLIT | PBR_MAT_FLAG_DOUBLE_SIDED | PBR_MAT_FLAG_ALPHA_BLEND;
    s_mat_dust = texture_register_material(&mdst);

    PbrMaterialGpu mspk = texture_pbr_material_default();
    mspk.base_color_factor[0] = 1.0f; mspk.base_color_factor[1] = 0.92f; mspk.base_color_factor[2] = 0.68f;
    mspk.base_color_factor[3] = 0.92f;
    mspk.emissive_factor[0]   = 18.0f; mspk.emissive_factor[1]  = 11.0f; mspk.emissive_factor[2]   = 3.2f;
    mspk.flags                = PBR_MAT_FLAG_UNLIT | PBR_MAT_FLAG_DOUBLE_SIDED | PBR_MAT_FLAG_ALPHA_BLEND;
    s_mat_spark = texture_register_material(&mspk);

    // Translucent golden-cyan energy sword ribbon (now properly alpha-blended!)
    PbrMaterialGpu msl = texture_pbr_material_default();
    msl.base_color_factor[0] = 0.62f; msl.base_color_factor[1] = 0.90f; msl.base_color_factor[2] = 1.0f;
    msl.base_color_factor[3] = 0.58f;
    msl.emissive_factor[0]   = 3.4f;  msl.emissive_factor[1]   = 6.4f;  msl.emissive_factor[2]   = 10.5f;
    msl.flags                = PBR_MAT_FLAG_UNLIT | PBR_MAT_FLAG_DOUBLE_SIDED | PBR_MAT_FLAG_ALPHA_BLEND;
    s_mat_slash = texture_register_material(&msl);

    PbrMaterialGpu mhb = texture_pbr_material_default();
    mhb.base_color_factor[0] = 0.04f; mhb.base_color_factor[1] = 0.04f; mhb.base_color_factor[2] = 0.06f;
    mhb.flags                = PBR_MAT_FLAG_UNLIT | PBR_MAT_FLAG_DOUBLE_SIDED;
    s_mat_hp_bg = texture_register_material(&mhb);

    PbrMaterialGpu mhf = texture_pbr_material_default();
    mhf.base_color_factor[0] = 0.96f; mhf.base_color_factor[1] = 0.20f; mhf.base_color_factor[2] = 0.14f;
    mhf.emissive_factor[0]   = 2.8f;  mhf.emissive_factor[1]   = 0.36f; mhf.emissive_factor[2]   = 0.20f;
    mhf.flags                = PBR_MAT_FLAG_UNLIT | PBR_MAT_FLAG_DOUBLE_SIDED;
    s_mat_hp_fill = texture_register_material(&mhf);

    s_mesh_bar          = build_unit_box_mesh(1.0f);
    s_mesh_floor        = build_unit_box_mesh(16.0f);
    s_mesh_brazier_bowl = build_brazier_bowl_mesh();
    s_mesh_brazier_coal = build_brazier_coal_mesh();
    s_mesh_medallion    = build_disc_mesh(220.0f, 3.5f, 1.0f / 140.0f);
    s_mesh_medallion_in = build_disc_mesh(186.0f, 4.2f, 1.0f / 180.0f);
    s_mesh_slash        = build_slash_arc_mesh();
    s_mesh_vfx_quad     = build_vfx_diamond_mesh();
    if (s_mesh_bar == K_SCENE_INVALID_MESH || s_mesh_floor == K_SCENE_INVALID_MESH ||
        s_mesh_brazier_bowl == K_SCENE_INVALID_MESH || s_mesh_brazier_coal == K_SCENE_INVALID_MESH ||
        s_mesh_medallion == K_SCENE_INVALID_MESH || s_mesh_medallion_in == K_SCENE_INVALID_MESH ||
        s_mesh_slash == K_SCENE_INVALID_MESH || s_mesh_vfx_quad == K_SCENE_INVALID_MESH) {
        return -1;
    }

    // ---- Central Stepped Temple Dais (walkable stairs + raised combat sanctuary) ----
    add_box(0.0f,    0.0f,  0.0f, 700.0f, 700.0f,  60.0f, s_mat_stone, false, true);
    add_box(0.0f, -420.0f,  0.0f, 360.0f, 150.0f,  30.0f, s_mat_stone, false, true); // South step
    add_box(0.0f,  420.0f,  0.0f, 360.0f, 150.0f,  30.0f, s_mat_stone, false, true); // North step

    // ---- 6 Classical Temple Columns + Sculpted Stone Architrave Lintels (raking golden-hour shadows!) ----
    add_box(-680.0f, -680.0f, 0.0f, 136.0f, 136.0f, 540.0f, s_mat_stone, true, true);
    add_box( 680.0f, -680.0f, 0.0f, 136.0f, 136.0f, 540.0f, s_mat_stone, true, true);
    add_box(-680.0f,  680.0f, 0.0f, 136.0f, 136.0f, 540.0f, s_mat_stone, true, true);
    add_box( 680.0f,  680.0f, 0.0f, 136.0f, 136.0f, 540.0f, s_mat_stone, true, true);
    // North grand temple portico pair + heavy stone architrave beams spanning the sanctuary
    add_box(-310.0f, 1080.0f, 0.0f, 148.0f, 148.0f, 640.0f, s_mat_stone, true, true);
    add_box( 310.0f, 1080.0f, 0.0f, 148.0f, 148.0f, 640.0f, s_mat_stone, true, true);
    add_box(   0.0f, 1080.0f, 640.0f, 840.0f, 175.0f,  95.0f, s_mat_stone, false, false); // North portico lintel
    add_box(-680.0f,    0.0f, 540.0f, 155.0f, 1540.0f, 76.0f, s_mat_stone, false, false); // West colonnade lintel
    add_box( 680.0f,    0.0f, 540.0f, 155.0f, 1540.0f, 76.0f, s_mat_stone, false, false); // East colonnade lintel

    // ---- Jumpable Parkour Monoliths on East & West Flanks ----
    add_box( 940.0f, -240.0f, 0.0f, 260.0f, 260.0f,  95.0f, s_mat_platform, false, true);
    add_box(1140.0f,   80.0f, 0.0f, 260.0f, 260.0f, 185.0f, s_mat_platform, false, true);
    add_box( 940.0f,  420.0f, 0.0f, 280.0f, 260.0f, 275.0f, s_mat_platform, false, true);

    add_box(-960.0f,  260.0f, 0.0f, 280.0f, 240.0f, 105.0f, s_mat_platform, false, true);
    add_box(-960.0f, -180.0f, 0.0f, 280.0f, 240.0f, 195.0f, s_mat_platform, false, true);

    // ---- 4 Carved Basalt Brazier Pedestals (flush bases for our 4 bronze braziers!) ----
    add_box(-310.0f,  310.0f, 60.0f, 74.0f, 74.0f, 85.0f, s_mat_wall, false, true);
    add_box( 310.0f,  310.0f, 60.0f, 74.0f, 74.0f, 85.0f, s_mat_wall, false, true);
    add_box(-360.0f, -640.0f,  0.0f, 74.0f, 74.0f, 85.0f, s_mat_wall, false, true);
    add_box( 360.0f, -640.0f,  0.0f, 74.0f, 74.0f, 85.0f, s_mat_wall, false, true);

    // ---- Perimeter Courtyard Boundary Walls ----
    const float wlen = k_arena_r * 2.0f + 160.0f;
    add_box(0.0f,  k_arena_r + 60.0f, 0.0f, wlen, 120.0f, 155.0f, s_mat_wall, false, true);
    add_box(0.0f, -k_arena_r - 60.0f, 0.0f, wlen, 120.0f, 155.0f, s_mat_wall, false, true);
    add_box( k_arena_r + 60.0f, 0.0f, 0.0f, 120.0f, wlen, 155.0f, s_mat_wall, false, true);
    add_box(-k_arena_r - 60.0f, 0.0f, 0.0f, 120.0f, wlen, 155.0f, s_mat_wall, false, true);

    // ---- 4 Distant Outer Ruin Obelisks (cinematic skyline silhouettes in the golden mist!) ----
    add_box(-1650.0f,  2350.0f, 0.0f, 210.0f, 210.0f, 1180.0f, s_mat_wall, false, false);
    add_box( 1650.0f,  2350.0f, 0.0f, 210.0f, 210.0f,  960.0f, s_mat_wall, false, false);
    add_box(-2380.0f,  1050.0f, 0.0f, 190.0f, 190.0f,  860.0f, s_mat_wall, false, false);
    add_box( 2380.0f,  1050.0f, 0.0f, 190.0f, 190.0f, 1040.0f, s_mat_wall, false, false);

    // ---- Arena Floor (NO_GI_PROXY keeps CSM & GI tight!), Sanctuary Medallion & 4 Bronze Braziers ----
    {
        const float fdim = (k_arena_r + 120.0f) * 2.0f;
        const float fpos[3] = { 0.0f, 0.0f, -20.0f };
        const float frot[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
        const float fscl[3] = { fdim, fdim, 40.0f };
        EcsEntity fl = ecs_spawn(&s_ecs, "arena_floor", ECS_KIND_PROP,
                                 ECS_COMP_TRANSFORM | ECS_COMP_RENDER, -1);
        if (fl != ECS_NULL_ENTITY) {
            ecs_set_local_trs(&s_ecs, fl, fpos, frot, fscl);
            ecs_set_renderable(&s_ecs, fl, s_mesh_floor, s_mat_floor,
                               SCENE_INST_FLAG_PBR | SCENE_INST_FLAG_NO_GI_PROXY);
        }

        // Central Inlaid Bronze & Polished Obsidian-Marble Sanctuary Medallion on dais (z = 60)
        const float mpos[3] = { 0.0f, 0.0f, 60.0f };
        const float ones[3] = { 1.0f, 1.0f, 1.0f };
        EcsEntity m_ring = ecs_spawn(&s_ecs, "medallion_ring", ECS_KIND_PROP,
                                     ECS_COMP_TRANSFORM | ECS_COMP_RENDER, -1);
        if (m_ring != ECS_NULL_ENTITY) {
            ecs_set_local_trs(&s_ecs, m_ring, mpos, frot, ones);
            ecs_set_renderable(&s_ecs, m_ring, s_mesh_medallion, s_mat_bronze,
                               SCENE_INST_FLAG_PBR | SCENE_INST_FLAG_NO_GI_PROXY);
        }
        EcsEntity m_in = ecs_spawn(&s_ecs, "medallion_inlay", ECS_KIND_PROP,
                                   ECS_COMP_TRANSFORM | ECS_COMP_RENDER, -1);
        if (m_in != ECS_NULL_ENTITY) {
            ecs_set_local_trs(&s_ecs, m_in, mpos, frot, ones);
            ecs_set_renderable(&s_ecs, m_in, s_mesh_medallion_in, s_mat_obsidian,
                               SCENE_INST_FLAG_PBR | SCENE_INST_FLAG_NO_GI_PROXY);
        }

        // 4 Sculpted Bronze Brazier Bowls seated FLUSH on pedestals + glowing coal beds inside!
        for (uint32_t i = 0u; i < k_brazier_count; ++i) {
            EcsEntity bowl = ecs_spawn(&s_ecs, "brazier_bowl", ECS_KIND_PROP,
                                       ECS_COMP_TRANSFORM | ECS_COMP_RENDER, 50 + (int32_t)i);
            if (bowl != ECS_NULL_ENTITY) {
                ecs_set_local_trs(&s_ecs, bowl, k_brazier_pos[i], frot, ones);
                ecs_set_renderable(&s_ecs, bowl, s_mesh_brazier_bowl, s_mat_bronze, SCENE_INST_FLAG_PBR);
            }
            EcsEntity coal = ecs_spawn(&s_ecs, "brazier_coal", ECS_KIND_PROP,
                                       ECS_COMP_TRANSFORM | ECS_COMP_RENDER, 60 + (int32_t)i);
            if (coal != ECS_NULL_ENTITY) {
                const float cpos[3] = { k_brazier_pos[i][0], k_brazier_pos[i][1], k_brazier_pos[i][2] + 24.5f };
                ecs_set_local_trs(&s_ecs, coal, cpos, frot, ones);
                ecs_set_renderable(&s_ecs, coal, s_mesh_brazier_coal, s_mat_coal, SCENE_INST_FLAG_PBR);
                s_coal_ents[i] = coal;
            }
        }
    }

    return 0;
}

void game_world_shutdown(void) {
    ecs_world_reset(&s_ecs);
    for (uint32_t i = 0u; i < k_brazier_count; ++i) s_coal_ents[i] = ECS_NULL_ENTITY;
    s_box_count         = 0u;
    s_mesh_bar          = K_SCENE_INVALID_MESH;
    s_mesh_floor        = K_SCENE_INVALID_MESH;
    s_mesh_brazier_bowl = K_SCENE_INVALID_MESH;
    s_mesh_brazier_coal = K_SCENE_INVALID_MESH;
    s_mesh_medallion    = K_SCENE_INVALID_MESH;
    s_mesh_medallion_in = K_SCENE_INVALID_MESH;
    s_mesh_slash        = K_SCENE_INVALID_MESH;
    s_mesh_vfx_quad     = K_SCENE_INVALID_MESH;
}

void game_world_reset_entities(GamePlayer *player, GameEnemy enemies[GAME_MAX_ENEMIES]) {
    memset(s_sparks, 0, sizeof(s_sparks));
    s_impact_flash_t = 0.0f;

    if (player != nullptr) {
        *player = (GamePlayer){
            .pos         = { 0.0f, -720.0f, 0.0f },
            .vel         = { 0.0f, 0.0f, 0.0f },
            .yaw         = 0.0f,
            .hp          = 100.0f,
            .max_hp      = 100.0f,
            .stamina     = 100.0f,
            .max_stamina = 100.0f,
            .grounded    = true,
        };
        game_rig_inst_init(&player->rig, GAME_CLIP_IDLE, true);
    }

    static const float k_spawns[GAME_MAX_ENEMIES][3] = {
        {    0.0f,  120.0f, 60.0f },
        { -480.0f,  320.0f,  0.0f },
        {  520.0f,  260.0f,  0.0f },
    };
    if (enemies != nullptr) {
        for (uint32_t i = 0u; i < GAME_MAX_ENEMIES; ++i) {
            enemies[i] = (GameEnemy){
                .pos    = { k_spawns[i][0], k_spawns[i][1], k_spawns[i][2] },
                .home   = { k_spawns[i][0], k_spawns[i][1], k_spawns[i][2] },
                .yaw    = k_pi,
                .hp     = 100.0f,
                .max_hp = 100.0f,
                .state  = ENEMY_IDLE,
            };
            game_rig_inst_init(&enemies[i].rig, GAME_CLIP_IDLE, true);
        }
    }
}

// ------------------------------------------------------------------ 3D capsule-vs-box/cylinder physics

void game_world_move_capsule(float pos[3], float vel[3], float radius,
                             float height, float dt_s, bool *out_grounded) {
    pos[0] += vel[0] * dt_s;
    pos[1] += vel[1] * dt_s;

    for (int iter = 0; iter < 2; ++iter) {
        for (uint32_t i = 0u; i < s_box_count; ++i) {
            const GameBox *b = &s_boxes[i];
            if (pos[2] + height <= b->min_v[2] + 2.0f || pos[2] >= b->max_v[2] - 1.0f) {
                continue;
            }

            if (b->is_pillar) {
                // Exact 2D cylinder collision for sculpted classical temple columns!
                float pcx = 0.5f * (b->min_v[0] + b->max_v[0]);
                float pcy = 0.5f * (b->min_v[1] + b->max_v[1]);
                float pr  = 0.5f * fminf(b->max_v[0] - b->min_v[0], b->max_v[1] - b->min_v[1]) * 1.04f;
                float dx  = pos[0] - pcx;
                float dy  = pos[1] - pcy;
                float d2  = dx * dx + dy * dy;
                float min_d = radius + pr;
                if (d2 >= min_d * min_d) continue;
                float d  = sqrtf(fmaxf(d2, 1.0e-5f));
                float nx = (d > 1.0e-3f) ? (dx / d) : 1.0f;
                float ny = (d > 1.0e-3f) ? (dy / d) : 0.0f;
                float pen = min_d - d;
                pos[0] += nx * pen;
                pos[1] += ny * pen;
                float vn = vel[0] * nx + vel[1] * ny;
                if (vn < 0.0f) {
                    vel[0] -= nx * vn;
                    vel[1] -= ny * vn;
                }
                continue;
            }

            float cx = clamp_f(pos[0], b->min_v[0], b->max_v[0]);
            float cy = clamp_f(pos[1], b->min_v[1], b->max_v[1]);
            float dx = pos[0] - cx;
            float dy = pos[1] - cy;
            float d2 = dx * dx + dy * dy;
            if (d2 >= radius * radius) continue;

            if (b->max_v[2] - pos[2] <= k_step_h && vel[2] <= 60.0f) {
                pos[2] = b->max_v[2];
                continue;
            }
            if (d2 > 1.0e-5f) {
                float d   = sqrtf(d2);
                float pen = radius - d;
                float nx  = dx / d;
                float ny  = dy / d;
                pos[0] += nx * pen;
                pos[1] += ny * pen;
                float vn = vel[0] * nx + vel[1] * ny;
                if (vn < 0.0f) {
                    vel[0] -= nx * vn;
                    vel[1] -= ny * vn;
                }
            } else {
                float px0 = pos[0] - b->min_v[0];
                float px1 = b->max_v[0] - pos[0];
                float py0 = pos[1] - b->min_v[1];
                float py1 = b->max_v[1] - pos[1];
                float m = px0; int a = 0;
                if (px1 < m) { m = px1; a = 1; }
                if (py0 < m) { m = py0; a = 2; }
                if (py1 < m) { m = py1; a = 3; }
                if (a == 0)      { pos[0] = b->min_v[0] - radius; if (vel[0] > 0) vel[0] = 0; }
                else if (a == 1) { pos[0] = b->max_v[0] + radius; if (vel[0] < 0) vel[0] = 0; }
                else if (a == 2) { pos[1] = b->min_v[1] - radius; if (vel[1] > 0) vel[1] = 0; }
                else             { pos[1] = b->max_v[1] + radius; if (vel[1] < 0) vel[1] = 0; }
            }
        }
    }

    pos[0] = clamp_f(pos[0], -k_arena_r + radius, k_arena_r - radius);
    pos[1] = clamp_f(pos[1], -k_arena_r + radius, k_arena_r - radius);

    float prev_z = pos[2];
    vel[2] += k_gravity * dt_s;
    pos[2] += vel[2] * dt_s;

    float floor_z = 0.0f;
    for (uint32_t i = 0u; i < s_box_count; ++i) {
        const GameBox *b = &s_boxes[i];
        float cx = clamp_f(pos[0], b->min_v[0], b->max_v[0]);
        float cy = clamp_f(pos[1], b->min_v[1], b->max_v[1]);
        float dx = pos[0] - cx;
        float dy = pos[1] - cy;
        if (dx * dx + dy * dy >= (radius * 0.88f) * (radius * 0.88f)) continue;
        if (prev_z >= b->max_v[2] - 8.0f && b->max_v[2] > floor_z) {
            floor_z = b->max_v[2];
        }
        if (vel[2] > 0.0f && prev_z + height <= b->min_v[2] + 4.0f && pos[2] + height > b->min_v[2]) {
            pos[2] = b->min_v[2] - height;
            vel[2] = 0.0f;
        }
    }

    bool grounded = false;
    if (pos[2] <= floor_z) {
        pos[2] = floor_z;
        if (vel[2] < 0.0f) vel[2] = 0.0f;
        grounded = true;
    }
    if (out_grounded != nullptr) {
        *out_grounded = grounded;
    }
}

void game_world_resolve_player_enemies(GamePlayer *player, GameEnemy enemies[GAME_MAX_ENEMIES]) {
    if (player == nullptr || enemies == nullptr) return;
    const float min_d = 66.0f; // 2 * 33 cm character radii
    for (uint32_t i = 0u; i < GAME_MAX_ENEMIES; ++i) {
        GameEnemy *e = &enemies[i];
        if (e->state == ENEMY_DEAD) continue;
        if (fabsf(player->pos[2] - e->pos[2]) > 155.0f) continue;
        float dx = player->pos[0] - e->pos[0];
        float dy = player->pos[1] - e->pos[1];
        float d2 = dx * dx + dy * dy;
        if (d2 >= min_d * min_d) continue;
        float d  = sqrtf(fmaxf(d2, 1.0e-4f));
        float nx = (d > 1.0e-3f) ? (dx / d) : 1.0f;
        float ny = (d > 1.0e-3f) ? (dy / d) : 0.0f;
        float pen = min_d - d;
        // Split separation 45% player / 55% enemy for responsive melee feel
        player->pos[0] += nx * (pen * 0.45f);
        player->pos[1] += ny * (pen * 0.45f);
        e->pos[0]      -= nx * (pen * 0.55f);
        e->pos[1]      -= ny * (pen * 0.55f);
    }
}

float game_world_camera_clip(const float pivot[3], const float dir_from_pivot[3],
                             float desired_dist) {
    float best = desired_dist;
    if (dir_from_pivot[2] < -1.0e-4f) {
        float t = (24.0f - pivot[2]) / dir_from_pivot[2];
        if (t > 12.0f && t < best) {
            best = t;
        }
    }
    for (uint32_t i = 0u; i < s_box_count; ++i) {
        const GameBox *b = &s_boxes[i];
        float tmin = 0.0f;
        float tmax = best;
        bool  hit  = true;
        for (int a = 0; a < 3; ++a) {
            float mn = b->min_v[a] - 18.0f;
            float mx = b->max_v[a] + 18.0f;
            if (fabsf(dir_from_pivot[a]) < 1.0e-6f) {
                if (pivot[a] < mn || pivot[a] > mx) { hit = false; break; }
            } else {
                float inv = 1.0f / dir_from_pivot[a];
                float t0  = (mn - pivot[a]) * inv;
                float t1  = (mx - pivot[a]) * inv;
                if (t0 > t1) { float tmp = t0; t0 = t1; t1 = tmp; }
                if (t0 > tmin) tmin = t0;
                if (t1 < tmax) tmax = t1;
                if (tmin > tmax) { hit = false; break; }
            }
        }
        // Clip down to 24 cm so standing directly beside a column/wall never clips camera outside!
        if (hit && tmin >= 0.0f && tmin < best) {
            best = fmaxf(tmin, 24.0f);
        }
    }
    return fmaxf(best, 48.0f);
}

// ------------------------------------------------------------------ VFX sparks & combat

void game_world_spawn_sparks(const float pos[3], uint32_t count, bool heavy) {
    if (pos == nullptr) return;
    s_impact_flash_pos[0] = pos[0];
    s_impact_flash_pos[1] = pos[1];
    s_impact_flash_pos[2] = pos[2];
    s_impact_flash_t      = heavy ? 0.16f : 0.10f;

    uint32_t spawned = 0u;
    for (uint32_t i = 0u; i < k_max_sparks && spawned < count; ++i) {
        if (s_sparks[i].life > 0.0f) continue;
        float ang = rand01(&s_spark_rng) * 2.0f * k_pi;
        float spd = (heavy ? 320.0f : 210.0f) * (0.45f + 0.95f * rand01(&s_spark_rng));
        float vz  = (heavy ? 460.0f : 310.0f) * (0.40f + 0.85f * rand01(&s_spark_rng));
        float ml  = (heavy ? 0.58f : 0.40f) * (0.65f + 0.65f * rand01(&s_spark_rng));
        s_sparks[i] = (GameSpark){
            .pos      = { pos[0], pos[1], pos[2] },
            .vel      = { cosf(ang) * spd, sinf(ang) * spd, vz },
            .life     = ml,
            .max_life = ml,
            .size     = (heavy ? 12.5f : 8.5f) * (0.6f + 0.7f * rand01(&s_spark_rng)),
            .heavy    = heavy,
        };
        spawned++;
    }
}

void game_world_step_vfx(float dt_s) {
    if (s_impact_flash_t > 0.0f) {
        s_impact_flash_t = fmaxf(s_impact_flash_t - dt_s, 0.0f);
    }
    for (uint32_t i = 0u; i < k_max_sparks; ++i) {
        GameSpark *sp = &s_sparks[i];
        if (sp->life <= 0.0f) continue;
        sp->life -= dt_s;
        if (sp->life <= 0.0f) { sp->life = 0.0f; continue; }
        sp->vel[2] += -1350.0f * dt_s;
        float drag = expf(-1.8f * dt_s);
        sp->vel[0] *= drag;
        sp->vel[1] *= drag;
        sp->pos[0] += sp->vel[0] * dt_s;
        sp->pos[1] += sp->vel[1] * dt_s;
        sp->pos[2] += sp->vel[2] * dt_s;
        if (sp->pos[2] < 3.0f) {
            sp->pos[2] = 3.0f;
            sp->vel[2] = fabsf(sp->vel[2]) * 0.42f;
            sp->vel[0] *= 0.72f;
            sp->vel[1] *= 0.72f;
        }
    }
}

void game_world_check_player_attack(GamePlayer *player,
                                    GameEnemy enemies[GAME_MAX_ENEMIES],
                                    float *out_hitstop_s, float *out_trauma) {
    if (player == nullptr || enemies == nullptr || player->attack_kind == 0u || player->attack_hit_done) {
        return;
    }
    const float frac = player->attack_t / fmaxf(player->attack_dur, 0.05f);
    if (frac < 0.24f || frac > 0.68f) return;

    const float fwd_x = sinf(player->yaw);
    const float fwd_y = cosf(player->yaw);
    const float range = (player->attack_kind == 3u) ? 245.0f : 195.0f;
    const float cone  = (player->attack_kind == 3u) ? -0.10f : 0.15f;
    const float dmg   = (player->attack_kind == 3u) ? 52.0f
                      : (player->attack_kind == 2u) ? 38.0f : 28.0f;
    const float knock = (player->attack_kind == 3u) ? 520.0f : 340.0f;

    bool hit_any = false;
    for (uint32_t i = 0u; i < GAME_MAX_ENEMIES; ++i) {
        GameEnemy *e = &enemies[i];
        if (e->state == ENEMY_DEAD) continue;
        float dx = e->pos[0] - player->pos[0];
        float dy = e->pos[1] - player->pos[1];
        float dz = fabsf(e->pos[2] - player->pos[2]);
        float dist = sqrtf(dx * dx + dy * dy);
        if (dist > range || dz > 140.0f) continue;

        float nx = dist > 1.0e-3f ? (dx / dist) : fwd_x;
        float ny = dist > 1.0e-3f ? (dy / dist) : fwd_y;
        float alignment = nx * fwd_x + ny * fwd_y;
        if (dist > 75.0f && alignment < cone) continue;

        e->hp -= dmg;
        e->flash_t = 0.18f;
        e->vel[0]  = nx * knock;
        e->vel[1]  = ny * knock;
        e->vel[2]  = (player->attack_kind == 3u) ? 240.0f : 120.0f;
        hit_any = true;
        player->combo_hits++;
        player->combo_decay_t = 3.0f;

        const float hit_pt[3] = {
            0.5f * (player->pos[0] + e->pos[0]),
            0.5f * (player->pos[1] + e->pos[1]),
            e->pos[2] + 115.0f,
        };
        game_world_spawn_sparks(hit_pt, (player->attack_kind == 3u) ? 24u : 14u,
                                player->attack_kind == 3u);

        if (e->hp <= 0.0f) {
            e->hp      = 0.0f;
            e->state   = ENEMY_DEAD;
            e->state_t = 0.0f;
            player->kills++;
            game_rig_inst_play(&e->rig, GAME_CLIP_DEATH, false, 0.08f);
        } else {
            e->state   = ENEMY_STAGGER;
            e->state_t = 0.0f;
            game_rig_inst_play(&e->rig, GAME_CLIP_HIT, false, 0.05f);
        }
    }

    if (hit_any) {
        player->attack_hit_done = true;
        if (out_hitstop_s != nullptr) {
            *out_hitstop_s = (player->attack_kind == 3u) ? 0.055f : 0.032f;
        }
        if (out_trauma != nullptr) {
            float add = (player->attack_kind == 3u) ? 0.65f : 0.32f;
            *out_trauma = fminf(*out_trauma + add, 1.0f);
        }
    }
}

void game_world_step_enemies(GamePlayer *player, GameEnemy enemies[GAME_MAX_ENEMIES],
                             const GameRigAsset *rig_asset, float dt_s,
                             float *out_hitstop_s, float *out_trauma) {
    if (player == nullptr || enemies == nullptr) return;

    for (uint32_t i = 0u; i < GAME_MAX_ENEMIES; ++i) {
        GameEnemy *e = &enemies[i];
        if (e->flash_t > 0.0f)   e->flash_t   = fmaxf(e->flash_t - dt_s, 0.0f);
        if (e->attack_cd > 0.0f) e->attack_cd = fmaxf(e->attack_cd - dt_s, 0.0f);
        e->state_t += dt_s;

        float dx = player->pos[0] - e->pos[0];
        float dy = player->pos[1] - e->pos[1];
        float dist = sqrtf(dx * dx + dy * dy);
        float to_player_yaw = atan2f(dx, dy);

        if (e->state == ENEMY_DEAD) {
            e->vel[0] *= expf(-9.0f * dt_s);
            e->vel[1] *= expf(-9.0f * dt_s);
            if (e->state_t >= 4.5f) {
                memcpy(e->pos, e->home, sizeof(float) * 3u);
                e->vel[0] = e->vel[1] = e->vel[2] = 0.0f;
                e->hp      = e->max_hp;
                e->state   = ENEMY_IDLE;
                e->state_t = 0.0f;
                e->flash_t = 0.0f;
                game_rig_inst_play(&e->rig, GAME_CLIP_IDLE, true, 0.12f);
            }
        } else if (e->state == ENEMY_STAGGER) {
            e->vel[0] *= expf(-7.5f * dt_s);
            e->vel[1] *= expf(-7.5f * dt_s);
            if (e->state_t >= 0.44f) {
                e->state   = ENEMY_CHASE;
                e->state_t = 0.0f;
            }
        } else if (e->state == ENEMY_WINDUP) {
            e->vel[0] *= expf(-10.0f * dt_s);
            e->vel[1] *= expf(-10.0f * dt_s);
            e->yaw = angle_wrap(e->yaw + clamp_f(angle_wrap(to_player_yaw - e->yaw), -8.0f * dt_s, 8.0f * dt_s));
            if (e->state_t >= 0.30f) {
                e->state           = ENEMY_ATTACK;
                e->state_t         = 0.0f;
                e->attack_hit_done = false;
                e->vel[0]          = sinf(e->yaw) * 180.0f;
                e->vel[1]          = cosf(e->yaw) * 180.0f;
                game_rig_inst_play(&e->rig, GAME_CLIP_PUNCH1, false, 0.06f);
            }
        } else if (e->state == ENEMY_ATTACK) {
            e->vel[0] *= expf(-8.0f * dt_s);
            e->vel[1] *= expf(-8.0f * dt_s);
            const float dur = game_rig_clip_duration(rig_asset, GAME_CLIP_PUNCH1);
            if (!e->attack_hit_done && e->state_t >= dur * 0.28f && e->state_t <= dur * 0.65f) {
                if (dist < 155.0f && fabsf(player->pos[2] - e->pos[2]) < 120.0f) {
                    if (player->iframe_t <= 0.0f) {
                        player->hp           = fmaxf(player->hp - 12.0f, 0.0f);
                        player->hurt_flash_t = 0.35f;
                        float nx = dist > 1.0e-3f ? (dx / dist) : sinf(e->yaw);
                        float ny = dist > 1.0e-3f ? (dy / dist) : cosf(e->yaw);
                        player->vel[0] += nx * 240.0f;
                        player->vel[1] += ny * 240.0f;
                        const float hpt[3] = { player->pos[0], player->pos[1], player->pos[2] + 115.0f };
                        game_world_spawn_sparks(hpt, 10u, false);
                        if (out_hitstop_s != nullptr) *out_hitstop_s = 0.025f;
                        if (out_trauma != nullptr)    *out_trauma = fminf(*out_trauma + 0.50f, 1.0f);
                        if (player->hp <= 0.0f) {
                            player->hp = player->max_hp;
                            player->pos[0] = 0.0f;
                            player->pos[1] = -720.0f;
                            player->pos[2] = 0.0f;
                        }
                    }
                    e->attack_hit_done = true;
                }
            }
            if (e->state_t >= dur * 0.92f) {
                e->state     = ENEMY_CHASE;
                e->state_t   = 0.0f;
                e->attack_cd = 1.25f;
            }
        } else {
            if (dist < 950.0f) {
                e->state = ENEMY_CHASE;
            } else if (dist > 1350.0f) {
                e->state = ENEMY_IDLE;
            }

            if (e->state == ENEMY_CHASE) {
                e->yaw = angle_wrap(e->yaw + clamp_f(angle_wrap(to_player_yaw - e->yaw), -7.5f * dt_s, 7.5f * dt_s));
                if (dist < 145.0f && e->attack_cd <= 0.0f && fabsf(player->pos[2] - e->pos[2]) < 110.0f) {
                    e->state   = ENEMY_WINDUP;
                    e->state_t = 0.0f;
                    game_rig_inst_play(&e->rig, GAME_CLIP_IDLE, true, 0.10f);
                } else if (dist > 115.0f) {
                    float spd = 235.0f;
                    float tx  = sinf(e->yaw) * spd;
                    float ty  = cosf(e->yaw) * spd;
                    e->vel[0] += (tx - e->vel[0]) * fminf(dt_s * 8.0f, 1.0f);
                    e->vel[1] += (ty - e->vel[1]) * fminf(dt_s * 8.0f, 1.0f);
                    game_rig_inst_play(&e->rig, GAME_CLIP_JOG, true, 0.14f);
                } else {
                    e->vel[0] *= expf(-10.0f * dt_s);
                    e->vel[1] *= expf(-10.0f * dt_s);
                    game_rig_inst_play(&e->rig, GAME_CLIP_IDLE, true, 0.14f);
                }
            } else {
                e->vel[0] *= expf(-8.0f * dt_s);
                e->vel[1] *= expf(-8.0f * dt_s);
                game_rig_inst_play(&e->rig, GAME_CLIP_IDLE, true, 0.16f);
            }
        }

        for (uint32_t j = 0u; j < GAME_MAX_ENEMIES; ++j) {
            if (i == j || enemies[j].state == ENEMY_DEAD) continue;
            float sx = e->pos[0] - enemies[j].pos[0];
            float sy = e->pos[1] - enemies[j].pos[1];
            float d2 = sx * sx + sy * sy;
            if (d2 > 1.0f && d2 < 90.0f * 90.0f) {
                float d = sqrtf(d2);
                float push = (90.0f - d) * 4.0f * dt_s;
                e->vel[0] += (sx / d) * push * 20.0f;
                e->vel[1] += (sy / d) * push * 20.0f;
            }
        }

        bool e_grounded = false;
        game_world_move_capsule(e->pos, e->vel, 34.0f, 175.0f, dt_s, &e_grounded);
        game_rig_inst_advance(rig_asset, &e->rig, dt_s, 1.0f);
    }
}

// ------------------------------------------------------------------ cinematic rendering submission

void game_world_submit_render(const GamePlayer *player,
                              const GameEnemy enemies[GAME_MAX_ENEMIES],
                              const GameRigAsset *rig_asset,
                              float cam_yaw,
                              float time_s) {
    const uint32_t k_vfx_flags = SCENE_INST_FLAG_PBR | SCENE_INST_FLAG_TWO_SIDED |
                                 SCENE_INST_FLAG_ALPHA_BLEND | SCENE_INST_FLAG_NO_GI_PROXY;
    const float q_bill[4] = { 0.0f, 0.0f, sinf(-cam_yaw * 0.5f), cosf(-cam_yaw * 0.5f) };

    // 1. 4 Sculpted Bronze Braziers: warm flickering firelight (34.0 intensity!) + animated flame tongues + rising embers
    for (uint32_t i = 0u; i < k_brazier_count; ++i) {
        const float phase   = (float)i * 1.93f;
        const float flicker = 0.88f + 0.12f * sinf(time_s * 12.7f + phase) * cosf(time_s * 7.3f - phase);
        const float coal_z  = k_brazier_pos[i][2] + 24.5f;

        if (s_coal_ents[i] != ECS_NULL_ENTITY) {
            float sc = 0.96f + 0.06f * sinf(time_s * 9.5f + phase);
            ecs_set_local_scale(&s_ecs, s_coal_ents[i], sc, sc, sc);
        }

        // Rich physical firelight illuminating temple columns, wet flagstones & character armor
        LightingLightGpu pt = {0};
        const float lp[3] = { k_brazier_pos[i][0], k_brazier_pos[i][1], coal_z + 42.0f };
        const float lc[3] = { 1.0f, 0.46f, 0.14f };
        lighting_light_fill_point(&pt, lp, lc, 34.0f * flicker, 1180.0f, 38.0f, 60u + i);
        lighting_submit_light(&pt);

        // 3 dancing flame tongues per brazier
        for (uint32_t t = 0u; t < 3u; ++t) {
            float ang = (float)t * 2.094f + time_s * (1.8f + 0.4f * (float)t) + phase;
            float r_off = (t == 0u) ? 3.5f : 10.5f;
            float h_scl = (t == 0u ? 56.0f : 38.0f) * (0.86f + 0.24f * sinf(time_s * (11.0f + (float)t * 3.1f) + phase));
            float w_scl = (t == 0u ? 28.0f : 20.0f);
            float fp[3] = {
                k_brazier_pos[i][0] + cosf(ang) * r_off,
                k_brazier_pos[i][1] + sinf(ang) * r_off,
                coal_z + 18.0f + 0.25f * h_scl,
            };
            float fs[3] = { w_scl, w_scl, h_scl };
            float fm[12];
            ecs_mat3x4_from_trs(fp, q_bill, fs, fm);
            scene_submit_instance_pbr(s_mesh_vfx_quad, fm, s_mat_flame, k_vfx_flags, 700u + i * 8u + t);
        }

        // 4 spiraling rising glowing embers per brazier
        for (uint32_t e = 0u; e < 4u; ++e) {
            float cycle = fmodf(time_s * (0.55f + 0.14f * (float)e) + phase + (float)e * 0.27f, 1.0f);
            float spiral = cycle * 7.5f + (float)e * 1.57f + phase;
            float rad = 10.0f + 26.0f * cycle;
            float ep[3] = {
                k_brazier_pos[i][0] + cosf(spiral) * rad,
                k_brazier_pos[i][1] + sinf(spiral) * rad,
                coal_z + 24.0f + cycle * 210.0f,
            };
            float esz = 5.5f * sinf(cycle * k_pi);
            if (esz > 0.5f) {
                float es[3] = { esz, esz, esz * 1.4f };
                float em[12];
                ecs_mat3x4_from_trs(ep, q_bill, es, em);
                scene_submit_instance_pbr(s_mesh_vfx_quad, em, s_mat_ember, k_vfx_flags, 740u + i * 8u + e);
            }
        }
    }

    // Subtle warm sanctuary medallion uplight accentuating the central duel arena
    {
        LightingLightGpu med_l = {0};
        const float mp[3] = { 0.0f, 0.0f, 125.0f };
        const float mc[3] = { 1.0f, 0.76f, 0.42f };
        lighting_light_fill_point(&med_l, mp, mc, 10.5f, 760.0f, 80.0f, 69u);
        lighting_submit_light(&med_l);
    }

    // 2. Drifting Golden Sunbeam Dust Motes floating through the temple air
    for (uint32_t d = 0u; d < k_dust_mote_count; ++d) {
        float fi = (float)d;
        float bx = sinf(fi * 12.9898f) * 920.0f;
        float by = cosf(fi * 78.233f) * 920.0f - 120.0f;
        float bz = 90.0f + fmodf(fi * 37.3f, 340.0f);
        float dp[3] = {
            bx + sinf(time_s * 0.42f + fi * 1.3f) * 45.0f,
            by + cosf(time_s * 0.36f + fi * 0.9f) * 45.0f,
            bz + sinf(time_s * 0.65f + fi * 2.1f) * 28.0f,
        };
        float pulse = 0.55f + 0.45f * sinf(time_s * 1.9f + fi * 1.7f);
        float sz = (2.8f + fmodf(fi * 0.7f, 2.2f)) * pulse;
        float ds[3] = { sz, sz, sz };
        float dm[12];
        ecs_mat3x4_from_trs(dp, q_bill, ds, dm);
        scene_submit_instance_pbr(s_mesh_vfx_quad, dm, s_mat_dust, k_vfx_flags, 800u + d);
    }

    // 3. Ballistic Combat Hit Sparks + brief impact point-light flash
    if (s_impact_flash_t > 0.0f) {
        LightingLightGpu il = {0};
        const float ic[3] = { 1.0f, 0.80f, 0.38f };
        lighting_light_fill_point(&il, s_impact_flash_pos, ic,
                                  48.0f * (s_impact_flash_t / 0.16f), 620.0f, 20.0f, 102u);
        lighting_submit_light(&il);
    }
    for (uint32_t i = 0u; i < k_max_sparks; ++i) {
        const GameSpark *sp = &s_sparks[i];
        if (sp->life <= 0.0f) continue;
        float frac = sp->life / fmaxf(sp->max_life, 0.01f);
        float sz   = sp->size * (0.35f + 0.65f * frac);
        float ss[3] = { sz * 0.55f, sz * 0.55f, sz * 1.9f };
        float sm[12];
        ecs_mat3x4_from_trs(sp->pos, q_bill, ss, sm);
        scene_submit_instance_pbr(s_mesh_vfx_quad, sm, s_mat_spark, k_vfx_flags, 840u + i);
    }

    // 4. Player Rigged Hero (Anisotropic Titanium/Carbon Armor + Held Runic Greatsword) + Translucent Slash Ribbon
    if (player != nullptr && rig_asset != nullptr && rig_asset->loaded) {
        uint32_t pvar = (player->hurt_flash_t > 0.16f) ? 2u : 0u;
        game_rig_submit(rig_asset, &player->rig, player->pos, player->yaw, pvar, 100u, &player->glutes);

        if (player->slash_vis_t > 0.0f) {
            float prog = 1.0f - (player->slash_vis_t / 0.18f);
            float scale_xy = (player->attack_kind == 3u) ? 205.0f : 155.0f;
            float roll_ang = (player->attack_kind == 2u) ? -0.35f : 0.30f;
            float spin_z   = -player->yaw + (player->attack_kind == 2u ? (0.6f - prog * 1.2f) : (-0.6f + prog * 1.2f));
            float qz[4]    = { 0.0f, 0.0f, sinf(spin_z * 0.5f), cosf(spin_z * 0.5f) };
            float qy[4]    = { 0.0f, sinf(roll_ang * 0.5f), 0.0f, cosf(roll_ang * 0.5f) };
            float q[4];
            ecs_quat_mul(qz, qy, q);
            ecs_quat_norm(q);
            float spos[3] = {
                player->pos[0] + sinf(player->yaw) * 42.0f,
                player->pos[1] + cosf(player->yaw) * 42.0f,
                player->pos[2] + 110.0f,
            };
            float sscl[3] = { scale_xy, scale_xy, 1.0f };
            float sm[12];
            ecs_mat3x4_from_trs(spos, q, sscl, sm);
            scene_submit_instance_pbr(s_mesh_slash, sm, s_mat_slash, k_vfx_flags, 101u);

            LightingLightGpu sl = {0};
            const float slc[3] = { 0.45f, 0.85f, 1.0f };
            lighting_light_fill_point(&sl, spos, slc, 22.0f * (1.0f - prog), 620.0f, 25.0f, 101u);
            lighting_submit_light(&sl);
        }
    }

    // 5. Animated Humanoid Enemies + Camera-Billboarded 3D HP Bars!
    if (enemies != nullptr && rig_asset != nullptr && rig_asset->loaded) {
        const float rt_x =  cosf(cam_yaw);
        const float rt_y = -sinf(cam_yaw);
        const float fw_x =  sinf(cam_yaw);
        const float fw_y =  cosf(cam_yaw);

        for (uint32_t i = 0u; i < GAME_MAX_ENEMIES; ++i) {
            const GameEnemy *e = &enemies[i];
            uint32_t evar = (e->flash_t > 0.0f) ? 2u : 1u;
            game_rig_submit(rig_asset, &e->rig, e->pos, e->yaw, evar, 200u + i, nullptr);

            if (e->state != ENEMY_DEAD && e->hp < e->max_hp) {
                float hp_frac = clamp_f(e->hp / e->max_hp, 0.0f, 1.0f);
                float bar_w   = 96.0f;
                float bar_z   = e->pos[2] + 208.0f;

                float bg_pos[3] = { e->pos[0], e->pos[1], bar_z };
                float bg_scl[3] = { bar_w, 4.0f, 10.0f };
                float bgm[12];
                ecs_mat3x4_from_trs(bg_pos, q_bill, bg_scl, bgm);
                scene_submit_instance_pbr(s_mesh_bar, bgm, s_mat_hp_bg,
                                          SCENE_INST_FLAG_PBR | SCENE_INST_FLAG_NO_GI_PROXY,
                                          220u + i * 2u);

                if (hp_frac > 0.01f) {
                    float fill_w = (bar_w - 4.0f) * hp_frac;
                    float shift  = -0.5f * ((bar_w - 4.0f) - fill_w);
                    float f_pos[3] = {
                        e->pos[0] + rt_x * shift - fw_x * 2.5f,
                        e->pos[1] + rt_y * shift - fw_y * 2.5f,
                        bar_z,
                    };
                    float f_scl[3] = { fill_w, 3.0f, 6.5f };
                    float fm2[12];
                    ecs_mat3x4_from_trs(f_pos, q_bill, f_scl, fm2);
                    scene_submit_instance_pbr(s_mesh_bar, fm2, s_mat_hp_fill,
                                              SCENE_INST_FLAG_PBR | SCENE_INST_FLAG_NO_GI_PROXY,
                                              221u + i * 2u);
                }
            }
        }
    }
}
