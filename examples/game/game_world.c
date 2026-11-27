#include "game.h"
#include "ecs/ecs.h"
#include "texture/texture.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static constexpr float k_pi       = 3.14159265358979323846f;
static constexpr float k_arena_r  = 2050.0f; // 41m x 41m playable arena
static constexpr float k_step_h   = 38.0f;   // Auto step-up height for stairs
static constexpr float k_gravity  = -1750.0f;

enum : uint32_t {
    k_world_box_cap = 32u,
};

static uint32_t s_mesh_box     = K_SCENE_INVALID_MESH;
static uint32_t s_mesh_floor   = K_SCENE_INVALID_MESH;
static uint32_t s_mesh_pillar  = K_SCENE_INVALID_MESH;
static uint32_t s_mesh_slash   = K_SCENE_INVALID_MESH;

static uint32_t s_mat_floor    = 0u;
static uint32_t s_mat_stone    = 0u;
static uint32_t s_mat_platform = 0u;
static uint32_t s_mat_wall     = 0u;
static uint32_t s_mat_brazier  = 0u;
static uint32_t s_mat_slash    = 0u;
static uint32_t s_mat_hp_bg    = 0u;
static uint32_t s_mat_hp_fill  = 0u;

static GameBox  s_boxes[k_world_box_cap];
static uint32_t s_box_count = 0u;

// ------------------------------------------------------------------ procedural meshes & textures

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
    // +Z top
    add_quad_pbr(corners, &n,
                 (float[3]){-h, -h,  h}, (float[3]){ h, -h,  h},
                 (float[3]){ h,  h,  h}, (float[3]){-h,  h,  h},
                 (float[3]){ 0,  0,  1}, (float[4]){ 1,  0,  0,  1}, 0, 0, uv_scale, uv_scale);
    // -Z bottom
    add_quad_pbr(corners, &n,
                 (float[3]){-h,  h, -h}, (float[3]){ h,  h, -h},
                 (float[3]){ h, -h, -h}, (float[3]){-h, -h, -h},
                 (float[3]){ 0,  0, -1}, (float[4]){ 1,  0,  0,  1}, 0, 0, uv_scale, uv_scale);
    // +X right
    add_quad_pbr(corners, &n,
                 (float[3]){ h, -h, -h}, (float[3]){ h,  h, -h},
                 (float[3]){ h,  h,  h}, (float[3]){ h, -h,  h},
                 (float[3]){ 1,  0,  0}, (float[4]){ 0,  1,  0,  1}, 0, 0, uv_scale, uv_scale);
    // -X left
    add_quad_pbr(corners, &n,
                 (float[3]){-h,  h, -h}, (float[3]){-h, -h, -h},
                 (float[3]){-h, -h,  h}, (float[3]){-h,  h,  h},
                 (float[3]){-1,  0,  0}, (float[4]){ 0, -1,  0,  1}, 0, 0, uv_scale, uv_scale);
    // +Y front
    add_quad_pbr(corners, &n,
                 (float[3]){ h,  h, -h}, (float[3]){-h,  h, -h},
                 (float[3]){-h,  h,  h}, (float[3]){ h,  h,  h},
                 (float[3]){ 0,  1,  0}, (float[4]){-1,  0,  0,  1}, 0, 0, uv_scale, uv_scale);
    // -Y back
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

static uint32_t build_pillar_mesh(void) {
    enum : uint32_t { k_seg = 16u };
    ScenePbrCorner corners[k_seg * 12u];
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < k_seg; ++i) {
        float a0 = (float)i * (2.0f * k_pi / (float)k_seg);
        float a1 = (float)(i + 1u) * (2.0f * k_pi / (float)k_seg);
        float c0 = cosf(a0), s0 = sinf(a0);
        float c1 = cosf(a1), s1 = sinf(a1);
        float r  = 0.5f;
        float u0 = (float)i / (float)k_seg * 2.0f;
        float u1 = (float)(i + 1u) / (float)k_seg * 2.0f;

        ScenePbrCorner b0 = make_pbr_corner(c0 * r, s0 * r, -0.5f, c0, s0, 0.0f, -s0, c0, 0.0f, 1.0f, u0, 0.0f);
        ScenePbrCorner b1 = make_pbr_corner(c1 * r, s1 * r, -0.5f, c1, s1, 0.0f, -s1, c1, 0.0f, 1.0f, u1, 0.0f);
        ScenePbrCorner t1 = make_pbr_corner(c1 * r, s1 * r,  0.5f, c1, s1, 0.0f, -s1, c1, 0.0f, 1.0f, u1, 3.0f);
        ScenePbrCorner t0 = make_pbr_corner(c0 * r, s0 * r,  0.5f, c0, s0, 0.0f, -s0, c0, 0.0f, 1.0f, u0, 3.0f);
        corners[n++] = b0; corners[n++] = b1; corners[n++] = t1;
        corners[n++] = b0; corners[n++] = t1; corners[n++] = t0;

        // Top cap
        ScenePbrCorner tc = make_pbr_corner(0.0f,   0.0f,   0.5f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.5f, 0.5f);
        ScenePbrCorner ta = make_pbr_corner(c0 * r, s0 * r, 0.5f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.5f + c0 * 0.5f, 0.5f + s0 * 0.5f);
        ScenePbrCorner tb = make_pbr_corner(c1 * r, s1 * r, 0.5f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.5f + c1 * 0.5f, 0.5f + s1 * 0.5f);
        corners[n++] = tc; corners[n++] = ta; corners[n++] = tb;
    }
    return scene_register_mesh_pbr(corners, n, true, true);
}

static uint32_t build_slash_arc_mesh(void) {
    // 140-degree crescent melee energy slash in XY plane (points toward +Y)
    enum : uint32_t { k_seg = 12u };
    ScenePbrCorner corners[k_seg * 6u];
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < k_seg; ++i) {
        float t0 = (float)i / (float)k_seg;
        float t1 = (float)(i + 1u) / (float)k_seg;
        float a0 = (-1.15f + 2.30f * t0);
        float a1 = (-1.15f + 2.30f * t1);
        float w0 = sinf(t0 * k_pi);
        float w1 = sinf(t1 * k_pi);
        float r_out = 1.0f;
        float r_in0 = 1.0f - 0.34f * w0;
        float r_in1 = 1.0f - 0.34f * w1;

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

static uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}

static void create_arena_textures(uint32_t *out_albedo, uint32_t *out_normal) {
    enum : uint32_t { k_dim = 256u };
    uint8_t *alb = malloc((size_t)k_dim * k_dim * 4u);
    uint8_t *nrm = malloc((size_t)k_dim * k_dim * 4u);
    if (alb == nullptr || nrm == nullptr) {
        free(alb);
        free(nrm);
        *out_albedo = K_TEX_WHITE_SRGB;
        *out_normal = K_TEX_FLAT_NORMAL;
        return;
    }

    // Generate crisp 4x4 sandstone-slate arena flagstones with mortar bevels + subtle grain
    for (uint32_t y = 0u; y < k_dim; ++y) {
        for (uint32_t x = 0u; x < k_dim; ++x) {
            uint32_t tx = x / 64u;
            uint32_t ty = y / 64u;
            uint32_t lx = x & 63u;
            uint32_t ly = y & 63u;
            uint32_t tile_h = hash_u32(tx * 37u + ty * 101u + 7u);
            uint32_t px_h   = hash_u32(x * 73856093u ^ y * 19349663u);

            float tile_var = ((float)(tile_h & 255u) / 255.0f - 0.5f) * 0.10f;
            float grain    = ((float)(px_h & 255u) / 255.0f - 0.5f) * 0.045f;
            bool  checker  = ((tx + ty) & 1u) != 0u;

            float base = (checker ? 0.37f : 0.31f) + tile_var + grain;
            float r = base * 1.04f;
            float g = base * 1.01f;
            float b = base * 0.96f;

            // Bevelled mortar groove at tile edges
            int32_t dx_edge = (int32_t)(lx < 32u ? lx : (63u - lx));
            int32_t dy_edge = (int32_t)(ly < 32u ? ly : (63u - ly));
            float nx = 0.0f, ny = 0.0f, nz = 1.0f;
            if (dx_edge < 2 || dy_edge < 2) {
                r *= 0.42f; g *= 0.42f; b *= 0.44f;
            } else if (dx_edge < 5 || dy_edge < 5) {
                r *= 0.85f; g *= 0.85f; b *= 0.86f;
                if (dx_edge < 5) nx = (lx < 32u) ? -0.45f : 0.45f;
                if (dy_edge < 5) ny = (ly < 32u) ? -0.45f : 0.45f;
                nz = sqrtf(fmaxf(1.0f - nx * nx - ny * ny, 0.2f));
            }

            size_t idx = ((size_t)y * k_dim + x) * 4u;
            alb[idx + 0u] = (uint8_t)fminf(fmaxf(r * 255.0f, 0.0f), 255.0f);
            alb[idx + 1u] = (uint8_t)fminf(fmaxf(g * 255.0f, 0.0f), 255.0f);
            alb[idx + 2u] = (uint8_t)fminf(fmaxf(b * 255.0f, 0.0f), 255.0f);
            alb[idx + 3u] = 255u;

            nrm[idx + 0u] = (uint8_t)((nx * 0.5f + 0.5f) * 255.0f);
            nrm[idx + 1u] = (uint8_t)((ny * 0.5f + 0.5f) * 255.0f);
            nrm[idx + 2u] = (uint8_t)((nz * 0.5f + 0.5f) * 255.0f);
            nrm[idx + 3u] = 255u;
        }
    }

    *out_albedo = texture_create_rgba8(alb, k_dim, k_dim, true);
    *out_normal = texture_create_rgba8(nrm, k_dim, k_dim, false);
    free(alb);
    free(nrm);
}

static void add_box(float cx, float cy, float z_bot, float sx, float sy, float sz,
                    uint32_t mat_id, bool is_pillar) {
    if (s_box_count >= k_world_box_cap) return;
    s_boxes[s_box_count++] = (GameBox){
        .min_v     = { cx - sx * 0.5f, cy - sy * 0.5f, z_bot },
        .max_v     = { cx + sx * 0.5f, cy + sy * 0.5f, z_bot + sz },
        .mat_id    = mat_id,
        .is_pillar = is_pillar,
    };
}

int game_world_init(void) {
    s_box_count = 0u;

    uint32_t tex_floor_alb = K_TEX_WHITE_SRGB;
    uint32_t tex_floor_nrm = K_TEX_FLAT_NORMAL;
    create_arena_textures(&tex_floor_alb, &tex_floor_nrm);

    PbrMaterialGpu mf = texture_pbr_material_default();
    mf.tex_base         = tex_floor_alb;
    mf.tex_normal       = tex_floor_nrm;
    mf.normal_scale     = 0.85f;
    mf.roughness_factor = 0.72f;
    mf.metallic_factor  = 0.04f;
    mf.flags            = PBR_MAT_FLAG_HAS_BASE_TEX | PBR_MAT_FLAG_HAS_NORMAL | PBR_MAT_FLAG_HAS_TANGENTS;
    s_mat_floor = texture_register_material(&mf);

    PbrMaterialGpu ms = texture_pbr_material_default();
    ms.base_color_factor[0] = 0.62f; ms.base_color_factor[1] = 0.57f; ms.base_color_factor[2] = 0.50f;
    ms.roughness_factor = 0.64f;
    ms.metallic_factor  = 0.05f;
    s_mat_stone = texture_register_material(&ms);

    PbrMaterialGpu mp = texture_pbr_material_default();
    mp.base_color_factor[0] = 0.44f; mp.base_color_factor[1] = 0.50f; mp.base_color_factor[2] = 0.58f;
    mp.roughness_factor = 0.48f;
    mp.metallic_factor  = 0.18f;
    s_mat_platform = texture_register_material(&mp);

    PbrMaterialGpu mw = texture_pbr_material_default();
    mw.base_color_factor[0] = 0.24f; mw.base_color_factor[1] = 0.26f; mw.base_color_factor[2] = 0.30f;
    mw.roughness_factor = 0.78f;
    mw.metallic_factor  = 0.08f;
    s_mat_wall = texture_register_material(&mw);

    PbrMaterialGpu mb = texture_pbr_material_default();
    mb.base_color_factor[0] = 1.0f; mb.base_color_factor[1] = 0.72f; mb.base_color_factor[2] = 0.34f;
    mb.emissive_factor[0]   = 6.0f; mb.emissive_factor[1]   = 2.6f;  mb.emissive_factor[2]   = 0.65f;
    mb.roughness_factor     = 0.22f;
    s_mat_brazier = texture_register_material(&mb);

    PbrMaterialGpu msl = texture_pbr_material_default();
    msl.base_color_factor[0] = 0.60f; msl.base_color_factor[1] = 0.92f; msl.base_color_factor[2] = 1.0f;
    msl.emissive_factor[0]   = 2.4f;  msl.emissive_factor[1]   = 5.2f;  msl.emissive_factor[2]   = 8.5f;
    msl.flags                = PBR_MAT_FLAG_UNLIT | PBR_MAT_FLAG_DOUBLE_SIDED;
    s_mat_slash = texture_register_material(&msl);

    PbrMaterialGpu mhb = texture_pbr_material_default();
    mhb.base_color_factor[0] = 0.06f; mhb.base_color_factor[1] = 0.06f; mhb.base_color_factor[2] = 0.08f;
    mhb.flags                = PBR_MAT_FLAG_UNLIT | PBR_MAT_FLAG_DOUBLE_SIDED;
    s_mat_hp_bg = texture_register_material(&mhb);

    PbrMaterialGpu mhf = texture_pbr_material_default();
    mhf.base_color_factor[0] = 0.96f; mhf.base_color_factor[1] = 0.18f; mhf.base_color_factor[2] = 0.16f;
    mhf.emissive_factor[0]   = 2.6f;  mhf.emissive_factor[1]   = 0.35f; mhf.emissive_factor[2]   = 0.28f;
    mhf.flags                = PBR_MAT_FLAG_UNLIT | PBR_MAT_FLAG_DOUBLE_SIDED;
    s_mat_hp_fill = texture_register_material(&mhf);

    s_mesh_box    = build_unit_box_mesh(1.0f);
    s_mesh_floor  = build_unit_box_mesh(18.0f);
    s_mesh_pillar = build_pillar_mesh();
    s_mesh_slash  = build_slash_arc_mesh();
    if (s_mesh_box == K_SCENE_INVALID_MESH || s_mesh_floor == K_SCENE_INVALID_MESH ||
        s_mesh_pillar == K_SCENE_INVALID_MESH || s_mesh_slash == K_SCENE_INVALID_MESH) {
        return -1;
    }

    // Central stepped temple dais (walkable stairs + raised combat floor)
    add_box(0.0f,    0.0f,  0.0f, 680.0f, 680.0f,  60.0f, s_mat_stone, false);
    add_box(0.0f, -410.0f,  0.0f, 340.0f, 150.0f,  30.0f, s_mat_stone, false); // South step
    add_box(0.0f,  410.0f,  0.0f, 340.0f, 150.0f,  30.0f, s_mat_stone, false); // North step

    // 4 architectural columns framing the arena (cast crisp shadows & GI bounce)
    add_box(-680.0f, -680.0f, 0.0f, 130.0f, 130.0f, 520.0f, s_mat_stone, true);
    add_box( 680.0f, -680.0f, 0.0f, 130.0f, 130.0f, 520.0f, s_mat_stone, true);
    add_box(-680.0f,  680.0f, 0.0f, 130.0f, 130.0f, 520.0f, s_mat_stone, true);
    add_box( 680.0f,  680.0f, 0.0f, 130.0f, 130.0f, 520.0f, s_mat_stone, true);

    // Jumpable parkour platforms on East & West flanks (test jumping + collision!)
    add_box( 920.0f, -240.0f, 0.0f, 260.0f, 260.0f,  95.0f, s_mat_platform, false);
    add_box(1120.0f,   80.0f, 0.0f, 260.0f, 260.0f, 185.0f, s_mat_platform, false);
    add_box( 920.0f,  420.0f, 0.0f, 280.0f, 260.0f, 275.0f, s_mat_platform, false);

    add_box(-960.0f,  260.0f, 0.0f, 280.0f, 240.0f, 105.0f, s_mat_platform, false);
    add_box(-960.0f, -180.0f, 0.0f, 280.0f, 240.0f, 195.0f, s_mat_platform, false);

    // 2 Brazier pedestals flanking the central dais
    add_box(-310.0f, 310.0f, 60.0f, 70.0f, 70.0f, 85.0f, s_mat_wall, false);
    add_box( 310.0f, 310.0f, 60.0f, 70.0f, 70.0f, 85.0f, s_mat_wall, false);

    // Perimeter boundary low walls
    const float wlen = k_arena_r * 2.0f + 160.0f;
    add_box(0.0f,  k_arena_r + 60.0f, 0.0f, wlen, 120.0f, 150.0f, s_mat_wall, false);
    add_box(0.0f, -k_arena_r - 60.0f, 0.0f, wlen, 120.0f, 150.0f, s_mat_wall, false);
    add_box( k_arena_r + 60.0f, 0.0f, 0.0f, 120.0f, wlen, 150.0f, s_mat_wall, false);
    add_box(-k_arena_r - 60.0f, 0.0f, 0.0f, 120.0f, wlen, 150.0f, s_mat_wall, false);

    return 0;
}

void game_world_shutdown(void) {
    s_box_count   = 0u;
    s_mesh_box    = K_SCENE_INVALID_MESH;
    s_mesh_floor  = K_SCENE_INVALID_MESH;
    s_mesh_pillar = K_SCENE_INVALID_MESH;
    s_mesh_slash  = K_SCENE_INVALID_MESH;
}

void game_world_reset_entities(GamePlayer *player, GameEnemy enemies[GAME_MAX_ENEMIES]) {
    if (player != nullptr) {
        *player = (GamePlayer){
            .pos         = { 0.0f, -720.0f, 0.0f },
            .vel         = { 0.0f, 0.0f, 0.0f },
            .yaw         = 0.0f, // Facing +Y toward the central dais & enemies
            .hp          = 100.0f,
            .max_hp      = 100.0f,
            .stamina     = 100.0f,
            .max_stamina = 100.0f,
            .grounded    = true,
        };
        game_rig_inst_init(&player->rig, GAME_CLIP_IDLE, true);
    }

    static const float k_spawns[GAME_MAX_ENEMIES][3] = {
        {    0.0f,  120.0f, 60.0f }, // Guard on central dais
        { -480.0f,  320.0f,  0.0f }, // West flank patrol
        {  520.0f,  260.0f,  0.0f }, // East flank patrol
    };
    if (enemies != nullptr) {
        for (uint32_t i = 0u; i < GAME_MAX_ENEMIES; ++i) {
            enemies[i] = (GameEnemy){
                .pos    = { k_spawns[i][0], k_spawns[i][1], k_spawns[i][2] },
                .home   = { k_spawns[i][0], k_spawns[i][1], k_spawns[i][2] },
                .yaw    = k_pi, // Facing -Y toward the player spawn
                .hp     = 100.0f,
                .max_hp = 100.0f,
                .state  = ENEMY_IDLE,
            };
            game_rig_inst_init(&enemies[i].rig, GAME_CLIP_IDLE, true);
        }
    }
}

// ------------------------------------------------------------------ 3D capsule-vs-AABB physics

static float clamp_f(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static float angle_wrap(float a) {
    while (a >  k_pi) a -= 2.0f * k_pi;
    while (a < -k_pi) a += 2.0f * k_pi;
    return a;
}

void game_world_move_capsule(float pos[3], float vel[3], float radius,
                             float height, float dt_s, bool *out_grounded) {
    // 1. Horizontal step + smooth circle-vs-AABB pushout (with low-step stair climb!)
    pos[0] += vel[0] * dt_s;
    pos[1] += vel[1] * dt_s;

    for (int iter = 0; iter < 2; ++iter) {
        for (uint32_t i = 0u; i < s_box_count; ++i) {
            const GameBox *b = &s_boxes[i];
            if (pos[2] + height <= b->min_v[2] + 2.0f || pos[2] >= b->max_v[2] - 1.0f) {
                continue;
            }
            float cx = clamp_f(pos[0], b->min_v[0], b->max_v[0]);
            float cy = clamp_f(pos[1], b->min_v[1], b->max_v[1]);
            float dx = pos[0] - cx;
            float dy = pos[1] - cy;
            float d2 = dx * dx + dy * dy;
            if (d2 >= radius * radius) {
                continue;
            }
            // Auto step-up onto low stairs when grounded or moving up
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
                // Inside AABB: push out along shallowest axis
                float px0 = pos[0] - b->min_v[0];
                float px1 = b->max_v[0] - pos[0];
                float py0 = pos[1] - b->min_v[1];
                float py1 = b->max_v[1] - pos[1];
                float m = px0;
                int   a = 0;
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

    // Clamp to playable arena floor
    pos[0] = clamp_f(pos[0], -k_arena_r + radius, k_arena_r - radius);
    pos[1] = clamp_f(pos[1], -k_arena_r + radius, k_arena_r - radius);

    // 2. Vertical step + floor/platform landing & ceiling clamp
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
        if (dx * dx + dy * dy >= (radius * 0.88f) * (radius * 0.88f)) {
            continue;
        }
        // Support floor check (was at or above top face, or within small snap tolerance)
        if (prev_z >= b->max_v[2] - 8.0f && b->max_v[2] > floor_z) {
            floor_z = b->max_v[2];
        }
        // Head bump against underside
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

float game_world_camera_clip(const float pivot[3], const float dir_from_pivot[3],
                             float desired_dist) {
    float best = desired_dist;
    // Ground plane clearance (z >= 28.0)
    if (dir_from_pivot[2] < -1.0e-4f) {
        float t = (28.0f - pivot[2]) / dir_from_pivot[2];
        if (t > 40.0f && t < best) {
            best = t;
        }
    }
    // Slab raycast against solid walls/pillars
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
        if (hit && tmin > 55.0f && tmin < best) {
            best = tmin;
        }
    }
    return fmaxf(best, 85.0f);
}

// ------------------------------------------------------------------ combat & enemy AI

void game_world_check_player_attack(GamePlayer *player,
                                    GameEnemy enemies[GAME_MAX_ENEMIES],
                                    float *out_hitstop_s) {
    if (player == nullptr || enemies == nullptr || player->attack_kind == 0u || player->attack_hit_done) {
        return;
    }
    // Active hit window during the middle of the swing animation
    const float frac = player->attack_t / fmaxf(player->attack_dur, 0.05f);
    if (frac < 0.24f || frac > 0.68f) {
        return;
    }

    const float fwd_x = sinf(player->yaw);
    const float fwd_y = cosf(player->yaw);
    const float range = (player->attack_kind == 3u) ? 235.0f : 185.0f;
    const float cone  = (player->attack_kind == 3u) ? -0.10f : 0.15f; // dot threshold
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
    }
}

void game_world_step_enemies(GamePlayer *player, GameEnemy enemies[GAME_MAX_ENEMIES],
                             const GameRigAsset *rig_asset, float dt_s,
                             float *out_hitstop_s) {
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
                // Respawn cleanly at home post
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
                        if (out_hitstop_s != nullptr) *out_hitstop_s = 0.025f;
                        if (player->hp <= 0.0f) {
                            // Auto-revive full HP in basic sandbox arena so fun never stalls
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
            // IDLE or CHASE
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

        // Soft separation between enemies so they never overlap into one blob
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

// ------------------------------------------------------------------ rendering submission

static void mat_box(const float min_v[3], const float max_v[3], float out_m[12]) {
    float cx = 0.5f * (min_v[0] + max_v[0]);
    float cy = 0.5f * (min_v[1] + max_v[1]);
    float cz = 0.5f * (min_v[2] + max_v[2]);
    float sx = max_v[0] - min_v[0];
    float sy = max_v[1] - min_v[1];
    float sz = max_v[2] - min_v[2];
    memset(out_m, 0, sizeof(float) * 12u);
    out_m[0]  = sx; out_m[3]  = cx;
    out_m[5]  = sy; out_m[7]  = cy;
    out_m[10] = sz; out_m[11] = cz;
}

void game_world_submit_render(const GamePlayer *player,
                              const GameEnemy enemies[GAME_MAX_ENEMIES],
                              const GameRigAsset *rig_asset,
                              float time_s) {
    // 1. Arena stone floor slab (top flush at z = 0)
    float fm[12];
    const float fmin[3] = { -k_arena_r - 120.0f, -k_arena_r - 120.0f, -40.0f };
    const float fmax[3] = {  k_arena_r + 120.0f,  k_arena_r + 120.0f,   0.0f };
    mat_box(fmin, fmax, fm);
    scene_submit_instance_pbr(s_mesh_floor, fm, s_mat_floor, SCENE_INST_FLAG_PBR, 1u);

    // 2. Solid platforms, pillars, pedestals & perimeter walls
    for (uint32_t i = 0u; i < s_box_count; ++i) {
        float bm[12];
        mat_box(s_boxes[i].min_v, s_boxes[i].max_v, bm);
        uint32_t mid = s_boxes[i].is_pillar ? s_mesh_pillar : s_mesh_box;
        scene_submit_instance_pbr(mid, bm, s_boxes[i].mat_id, SCENE_INST_FLAG_PBR, 10u + i);
    }

    // 3. Two warm flickering brazier beacons + real dynamic Point Lights (tiled PBR + Bloom!)
    const float flicker = 0.92f + 0.08f * sinf(time_s * 11.3f) * cosf(time_s * 7.1f);
    const float braziers[2][3] = {
        { -310.0f, 310.0f, 165.0f },
        {  310.0f, 310.0f, 165.0f },
    };
    for (int i = 0; i < 2; ++i) {
        float bm[12] = {0};
        float r = 24.0f * (0.96f + 0.05f * sinf(time_s * 9.0f + (float)i * 2.1f));
        bm[0] = r; bm[3] = braziers[i][0];
        bm[5] = r; bm[7] = braziers[i][1];
        bm[10] = r; bm[11] = braziers[i][2];
        scene_submit_instance_pbr(s_mesh_pillar, bm, s_mat_brazier, SCENE_INST_FLAG_PBR, 60u + (uint32_t)i);

        LightingLightGpu pt = {0};
        const float lp[3] = { braziers[i][0], braziers[i][1], braziers[i][2] + 35.0f };
        const float lc[3] = { 1.0f, 0.56f, 0.22f };
        lighting_light_fill_point(&pt, lp, lc, 3.6f * flicker, 950.0f, 35.0f, 60u + (uint32_t)i);
        lighting_submit_light(&pt);
    }

    // 4. Player rigged human (with live coupled viscoelastic glute dynamics) + glowing melee slash
    if (player != nullptr && rig_asset != nullptr && rig_asset->loaded) {
        uint32_t pvar = (player->hurt_flash_t > 0.16f) ? 2u : 0u;
        game_rig_submit(rig_asset, &player->rig, player->pos, player->yaw, pvar, 100u, &player->glutes);

        if (player->slash_vis_t > 0.0f) {
            float prog = 1.0f - (player->slash_vis_t / 0.18f);
            float scale_xy = (player->attack_kind == 3u) ? 195.0f : 145.0f;
            float roll_ang = (player->attack_kind == 2u) ? -0.35f : 0.30f;
            float spin_z   = -player->yaw + (player->attack_kind == 2u ? (0.6f - prog * 1.2f) : (-0.6f + prog * 1.2f));
            float qz[4]    = { 0.0f, 0.0f, sinf(spin_z * 0.5f), cosf(spin_z * 0.5f) };
            float qy[4]    = { 0.0f, sinf(roll_ang * 0.5f), 0.0f, cosf(roll_ang * 0.5f) };
            float q[4];
            ecs_quat_mul(qz, qy, q);
            ecs_quat_norm(q);
            float spos[3] = {
                player->pos[0] + sinf(player->yaw) * 35.0f,
                player->pos[1] + cosf(player->yaw) * 35.0f,
                player->pos[2] + 108.0f,
            };
            float sscl[3] = { scale_xy, scale_xy, 1.0f };
            float sm[12];
            ecs_mat3x4_from_trs(spos, q, sscl, sm);
            scene_submit_instance_pbr(s_mesh_slash, sm, s_mat_slash,
                                      SCENE_INST_FLAG_PBR | SCENE_INST_FLAG_TWO_SIDED | SCENE_INST_FLAG_NO_GI_PROXY,
                                      101u);

            // Dynamic cyan-gold flash light on swing
            LightingLightGpu sl = {0};
            const float slc[3] = { 0.45f, 0.85f, 1.0f };
            lighting_light_fill_point(&sl, spos, slc, 4.0f * (1.0f - prog), 520.0f, 25.0f, 101u);
            lighting_submit_light(&sl);
        }
    }

    // 5. Animated Humanoid Enemies + floating 3D HP bars above their heads
    if (enemies != nullptr && rig_asset != nullptr && rig_asset->loaded) {
        for (uint32_t i = 0u; i < GAME_MAX_ENEMIES; ++i) {
            const GameEnemy *e = &enemies[i];
            uint32_t evar = (e->flash_t > 0.0f) ? 2u : 1u;
            game_rig_submit(rig_asset, &e->rig, e->pos, e->yaw, evar, 200u + i, nullptr);

            if (e->state != ENEMY_DEAD && e->hp < e->max_hp) {
                float hp_frac = clamp_f(e->hp / e->max_hp, 0.0f, 1.0f);
                float bar_w   = 96.0f;
                float bar_z   = e->pos[2] + 206.0f;
                // Background bar
                float bg_min[3] = { e->pos[0] - bar_w * 0.5f, e->pos[1] - 4.0f, bar_z - 5.0f };
                float bg_max[3] = { e->pos[0] + bar_w * 0.5f, e->pos[1] + 4.0f, bar_z + 5.0f };
                float bgm[12];
                mat_box(bg_min, bg_max, bgm);
                scene_submit_instance_pbr(s_mesh_box, bgm, s_mat_hp_bg,
                                          SCENE_INST_FLAG_PBR | SCENE_INST_FLAG_NO_GI_PROXY,
                                          220u + i * 2u);

                // Foreground crimson fill
                if (hp_frac > 0.01f) {
                    float fill_w = (bar_w - 4.0f) * hp_frac;
                    float f_min[3] = { e->pos[0] - (bar_w - 4.0f) * 0.5f, e->pos[1] - 5.5f, bar_z - 3.5f };
                    float f_max[3] = { f_min[0] + fill_w,                 e->pos[1] + 5.5f, bar_z + 3.5f };
                    float fm2[12];
                    mat_box(f_min, f_max, fm2);
                    scene_submit_instance_pbr(s_mesh_box, fm2, s_mat_hp_fill,
                                              SCENE_INST_FLAG_PBR | SCENE_INST_FLAG_NO_GI_PROXY,
                                              221u + i * 2u);
                }
            }
        }
    }
}
