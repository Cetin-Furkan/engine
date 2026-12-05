#include "game.h"
#include "ecs/ecs.h"
#include "scene/geom.h"
#include "texture/relief.h"
#include "texture/texture.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static constexpr float k_pi = 3.14159265358979323846f;

static bool str_contains_ci(const char *hay, const char *needle) {
    if (hay == nullptr || needle == nullptr || needle[0] == '\0') {
        return false;
    }
    size_t nlen = strlen(needle);
    for (const char *p = hay; *p != '\0'; ++p) {
        size_t i = 0u;
        while (i < nlen && p[i] != '\0' &&
               tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
            ++i;
        }
        if (i == nlen) {
            return true;
        }
    }
    return false;
}

static bool str_eq_ci(const char *a, const char *b) {
    if (a == nullptr || b == nullptr) {
        return false;
    }
    while (*a != '\0' && *b != '\0') {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) {
            return false;
        }
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

static uint32_t find_clip(const GltfAnimation *anims, uint32_t count,
                          const char *const *exact, uint32_t exact_n,
                          const char *const *substr, uint32_t substr_n,
                          uint32_t fallback) {
    for (uint32_t k = 0u; k < exact_n; ++k) {
        for (uint32_t i = 0u; i < count; ++i) {
            if (str_eq_ci(anims[i].name, exact[k])) {
                return i;
            }
        }
    }
    for (uint32_t k = 0u; k < substr_n; ++k) {
        for (uint32_t i = 0u; i < count; ++i) {
            // Skip root-motion (_RM) duplicates unless explicitly requested
            if (str_contains_ci(anims[i].name, "_RM") && !str_contains_ci(substr[k], "_RM")) {
                continue;
            }
            if (str_contains_ci(anims[i].name, substr[k])) {
                return i;
            }
        }
    }
    return fallback < count ? fallback : 0u;
}

static void resolve_clip_map(GameRigAsset *out) {
    if (out->anim_count == 0u) {
        for (uint32_t i = 0u; i < GAME_CLIP_COUNT; ++i) out->clip_map[i] = 0u;
        return;
    }
    static const char *const k_idle_ex[]   = { "Idle_Loop", "Idle", "Standing_Idle" };
    static const char *const k_idle_sub[]  = { "idle" };
    static const char *const k_walk_ex[]   = { "Walk_Loop", "Walk", "Walking" };
    static const char *const k_walk_sub[]  = { "walk" };
    static const char *const k_jog_ex[]    = { "Jog_Fwd_Loop", "Run_Loop", "Run", "Jog" };
    static const char *const k_jog_sub[]   = { "jog", "run", "walk" };
    static const char *const k_spr_ex[]    = { "Sprint_Loop", "Sprint", "Run_Fast", "Run" };
    static const char *const k_spr_sub[]   = { "sprint", "run", "jog" };
    static const char *const k_jstart_ex[] = { "Jump_Start", "Jump" };
    static const char *const k_jstart_sub[]= { "jump_start", "jump" };
    static const char *const k_jloop_ex[]  = { "Jump_Loop", "Jump_Air", "Fall_Loop", "Jump" };
    static const char *const k_jloop_sub[] = { "jump_loop", "fall", "jump" };
    static const char *const k_jland_ex[]  = { "Jump_Land", "Land" };
    static const char *const k_jland_sub[] = { "land", "jump" };
    static const char *const k_p1_ex[]     = { "Punch_Jab", "Punch", "Attack1", "Attack" };
    static const char *const k_p1_sub[]    = { "jab", "punch", "attack", "slash" };
    static const char *const k_p2_ex[]     = { "Punch_Cross", "Sword_Attack", "Attack2", "Punch_Jab" };
    static const char *const k_p2_sub[]    = { "cross", "punch", "slash", "attack" };
    static const char *const k_hvy_ex[]    = { "Sword_Attack", "Punch_Cross", "Heavy_Attack" };
    static const char *const k_hvy_sub[]   = { "sword_attack", "slash", "heavy", "cross", "punch" };
    static const char *const k_roll_ex[]   = { "Roll", "Dodge", "Dodge_Roll" };
    static const char *const k_roll_sub[]  = { "roll", "dodge", "sprint" };
    static const char *const k_hit_ex[]    = { "Hit_Chest", "Hit_Head", "Hit", "Impact" };
    static const char *const k_hit_sub[]   = { "hit", "hurt", "damage" };
    static const char *const k_die_ex[]    = { "Death01", "Death", "Die" };
    static const char *const k_die_sub[]   = { "death", "die" };

    uint32_t idle = find_clip(out->anims, out->anim_count, k_idle_ex, 3u, k_idle_sub, 1u, 0u);
    out->clip_map[GAME_CLIP_IDLE]       = idle;
    out->clip_map[GAME_CLIP_WALK]       = find_clip(out->anims, out->anim_count, k_walk_ex, 3u, k_walk_sub, 1u, idle);
    out->clip_map[GAME_CLIP_JOG]        = find_clip(out->anims, out->anim_count, k_jog_ex, 4u, k_jog_sub, 3u, out->clip_map[GAME_CLIP_WALK]);
    out->clip_map[GAME_CLIP_SPRINT]     = find_clip(out->anims, out->anim_count, k_spr_ex, 4u, k_spr_sub, 3u, out->clip_map[GAME_CLIP_JOG]);
    out->clip_map[GAME_CLIP_JUMP_START] = find_clip(out->anims, out->anim_count, k_jstart_ex, 2u, k_jstart_sub, 2u, idle);
    out->clip_map[GAME_CLIP_JUMP_LOOP]  = find_clip(out->anims, out->anim_count, k_jloop_ex, 4u, k_jloop_sub, 3u, out->clip_map[GAME_CLIP_JUMP_START]);
    out->clip_map[GAME_CLIP_JUMP_LAND]  = find_clip(out->anims, out->anim_count, k_jland_ex, 2u, k_jland_sub, 2u, idle);
    out->clip_map[GAME_CLIP_PUNCH1]     = find_clip(out->anims, out->anim_count, k_p1_ex, 4u, k_p1_sub, 4u, idle);
    out->clip_map[GAME_CLIP_PUNCH2]     = find_clip(out->anims, out->anim_count, k_p2_ex, 4u, k_p2_sub, 4u, out->clip_map[GAME_CLIP_PUNCH1]);
    out->clip_map[GAME_CLIP_HEAVY]      = find_clip(out->anims, out->anim_count, k_hvy_ex, 3u, k_hvy_sub, 5u, out->clip_map[GAME_CLIP_PUNCH2]);
    out->clip_map[GAME_CLIP_ROLL]       = find_clip(out->anims, out->anim_count, k_roll_ex, 3u, k_roll_sub, 3u, out->clip_map[GAME_CLIP_SPRINT]);
    out->clip_map[GAME_CLIP_HIT]        = find_clip(out->anims, out->anim_count, k_hit_ex, 4u, k_hit_sub, 3u, idle);
    out->clip_map[GAME_CLIP_DEATH]      = find_clip(out->anims, out->anim_count, k_die_ex, 3u, k_die_sub, 2u, idle);
}

static void build_topo_order(GameRigAsset *out) {
    bool visited[GAME_MAX_RIG_NODES] = {0};
    out->topo_count = 0u;
    // Iterative parent-before-child sort (handles arbitrary node ordering safely)
    for (uint32_t pass = 0u; pass < out->node_count && out->topo_count < out->node_count; ++pass) {
        bool progressed = false;
        for (uint32_t i = 0u; i < out->node_count; ++i) {
            if (visited[i]) continue;
            int32_t p = out->node_parent[i];
            if (p < 0 || (uint32_t)p >= out->node_count || visited[p]) {
                visited[i] = true;
                out->topo_order[out->topo_count++] = i;
                progressed = true;
            }
        }
        if (!progressed) {
            for (uint32_t i = 0u; i < out->node_count; ++i) {
                if (!visited[i]) {
                    visited[i] = true;
                    out->topo_order[out->topo_count++] = i;
                }
            }
            break;
        }
    }
}

static uint32_t upload_gltf_tex(const GltfAsset *a, const GltfTextureInfo *ti, bool srgb, uint32_t fallback) {
    if (ti == nullptr || ti->image_index < 0 || (uint32_t)ti->image_index >= a->image_count) {
        return fallback;
    }
    const GltfImage *gi = &a->images[ti->image_index];
    if (gi->encoded != nullptr && gi->encoded_len > 0u) {
        uint32_t slot = texture_create_from_memory(gi->encoded, gi->encoded_len, srgb);
        return (slot != K_TEX_INVALID) ? slot : fallback;
    }
    if (gi->uri_path[0] != '\0') {
        uint32_t slot = texture_create_from_file(gi->uri_path, srgb);
        return (slot != K_TEX_INVALID) ? slot : fallback;
    }
    return fallback;
}

// ------------------------------------------------------------------ Procedural Character Armor & Greatsword

static void build_armor_weave_pack(TextureReliefMaterial *out) {
    out->tex_base = K_TEX_WHITE_SRGB;
    out->tex_nh   = K_TEX_FLAT_NORMAL;
    out->tex_mr   = K_TEX_WHITE_LINEAR;
    out->tex_occ  = K_TEX_WHITE_LINEAR;

    const uint32_t dim = 256u;
    const size_t   px  = (size_t)dim * dim;
    float   *hmap = calloc(px, sizeof(float));
    uint8_t *alb  = calloc(px * 4u, 1u);
    uint8_t *mr   = calloc(px * 4u, 1u);
    if (hmap == nullptr || alb == nullptr || mr == nullptr) {
        free(hmap); free(alb); free(mr);
        return;
    }

    for (uint32_t y = 0u; y < dim; ++y) {
        for (uint32_t x = 0u; x < dim; ++x) {
            float u = (float)x / (float)dim;
            float v = (float)y / (float)dim;

            // Fine carbon-kevlar diagonal twill weave + subtle hammered metallic grain + plate seam lines
            float twill_a = sinf((u * 32.0f + v * 32.0f) * 2.0f * k_pi);
            float twill_b = sinf((u * 32.0f - v * 32.0f) * 2.0f * k_pi);
            float weave   = 0.5f + 0.5f * (0.65f * twill_a * twill_b + 0.35f * sinf(u * 64.0f * 2.0f * k_pi));

            // Micro-brushed directional streaks + armor seam grooves every 128 px
            float brush = 0.5f + 0.5f * sinf(v * 96.0f * 2.0f * k_pi + sinf(u * 12.0f * 2.0f * k_pi) * 0.8f);
            float sx = fabsf(fmodf(u * 2.0f + 0.5f, 1.0f) - 0.5f);
            float sy = fabsf(fmodf(v * 2.0f + 0.5f, 1.0f) - 0.5f);
            float seam = (sx < 0.014f || sy < 0.014f) ? 0.0f : 1.0f;

            float h = (0.58f + 0.24f * weave + 0.14f * brush) * (0.35f + 0.65f * seam);
            if (h < 0.0f) h = 0.0f;
            if (h > 1.0f) h = 1.0f;
            hmap[y * dim + x] = h;

            // Subtle tonal variation in albedo (darker inside weave valleys & plate seams)
            float shade = (0.78f + 0.22f * weave) * (0.58f + 0.42f * seam);
            uint8_t av = (uint8_t)(fminf(fmaxf(shade, 0.0f), 1.0f) * 255.0f + 0.5f);
            size_t idx = ((size_t)y * dim + x) * 4u;
            alb[idx + 0u] = av;
            alb[idx + 1u] = av;
            alb[idx + 2u] = av;
            alb[idx + 3u] = 255u;

            // MR: G = roughness (satin 0.24..0.44 on raised weave, rougher 0.70 in seams), B = metallic mask
            float rgh = (seam < 0.5f) ? 0.72f : (0.25f + 0.19f * (1.0f - weave) + 0.06f * brush);
            float met = (seam < 0.5f) ? 0.35f : 0.92f;
            mr[idx + 0u] = 255u;
            mr[idx + 1u] = (uint8_t)(fminf(fmaxf(rgh, 0.04f), 1.0f) * 255.0f + 0.5f);
            mr[idx + 2u] = (uint8_t)(fminf(fmaxf(met, 0.0f),  1.0f) * 255.0f + 0.5f);
            mr[idx + 3u] = 255u;
        }
    }

    uint8_t *nh  = nullptr;
    uint8_t *occ = nullptr;
    (void)texture_relief_bake_nh_from_height(hmap, dim, 2.2f, &nh, &occ);

    uint32_t tb = texture_create_rgba8(alb, dim, dim, true);
    uint32_t tm = texture_create_rgba8(mr,  dim, dim, false);
    if (tb != K_TEX_INVALID) out->tex_base = tb;
    if (tm != K_TEX_INVALID) out->tex_mr   = tm;
    if (nh != nullptr) {
        uint32_t tn = texture_create_rgba8(nh, dim, dim, false);
        if (tn != K_TEX_INVALID) out->tex_nh = tn;
        free(nh);
    }
    if (occ != nullptr) {
        uint32_t to = texture_create_rgba8(occ, dim, dim, false);
        if (to != K_TEX_INVALID) out->tex_occ = to;
        free(occ);
    }

    free(hmap);
    free(alb);
    free(mr);
}

static void add_tri_pbr(ScenePbrCorner *dst, uint32_t *n,
                        const float p0[3], const float p1[3], const float p2[3],
                        float u0, float v0, float u1, float v1, float u2, float v2) {
    float e1[3] = { p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2] };
    float e2[3] = { p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2] };
    float nr[3] = {
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    };
    float nl = sqrtf(nr[0]*nr[0] + nr[1]*nr[1] + nr[2]*nr[2]);
    if (nl > 1.0e-7f) { nr[0] /= nl; nr[1] /= nl; nr[2] /= nl; }
    else              { nr[0] = 0.0f; nr[1] = 0.0f; nr[2] = 1.0f; }

    float tl = sqrtf(e1[0]*e1[0] + e1[1]*e1[1] + e1[2]*e1[2]);
    float tx = (tl > 1.0e-7f) ? (e1[0] / tl) : 1.0f;
    float ty = (tl > 1.0e-7f) ? (e1[1] / tl) : 0.0f;
    float tz = (tl > 1.0e-7f) ? (e1[2] / tl) : 0.0f;

    const float *ps[3] = { p0, p1, p2 };
    const float  us[3] = { u0, u1, u2 };
    const float  vs[3] = { v0, v1, v2 };
    for (int k = 0; k < 3; ++k) {
        dst[(*n)++] = (ScenePbrCorner){
            .x = ps[k][0], .y = ps[k][1], .z = ps[k][2],
            .nx = nr[0], .ny = nr[1], .nz = nr[2],
            .tx = tx, .ty = ty, .tz = tz, .tw = 1.0f,
            .u = us[k], .v = vs[k],
            .r = 1.0f, .g = 1.0f, .b = 1.0f, .a = 1.0f,
        };
    }
}

// Sculpted double-edged fuller-ridged steel greatsword blade along +Z in hand-local meters.
static uint32_t build_sword_blade_mesh(void) {
    // 4 diamond cross-section rings + sharp spearpoint tip (base at z=0.06m -> tip at z=0.98m)
    const float z_rings[4] = { 0.06f, 0.34f, 0.68f, 0.84f };
    const float w_rings[4] = { 0.036f, 0.031f, 0.025f, 0.017f }; // half-width along X
    const float t_rings[4] = { 0.0085f, 0.0072f, 0.0056f, 0.0038f }; // half-thickness along Y
    const float tip[3]     = { 0.0f, 0.0f, 0.98f };

    ScenePbrCorner c[128];
    uint32_t n = 0u;
    for (int r = 0; r < 3; ++r) {
        float a[4][3] = {
            {  w_rings[r],   0.0f,       z_rings[r] },
            {  0.0f,         t_rings[r], z_rings[r] },
            { -w_rings[r],   0.0f,       z_rings[r] },
            {  0.0f,        -t_rings[r], z_rings[r] },
        };
        float b[4][3] = {
            {  w_rings[r+1], 0.0f,         z_rings[r+1] },
            {  0.0f,         t_rings[r+1], z_rings[r+1] },
            { -w_rings[r+1], 0.0f,         z_rings[r+1] },
            {  0.0f,        -t_rings[r+1], z_rings[r+1] },
        };
        for (int s = 0; s < 4; ++s) {
            int sn = (s + 1) & 3;
            float u0 = (float)s * 0.25f, u1 = (float)(s + 1) * 0.25f;
            float v0 = (float)r * 0.33f, v1 = (float)(r + 1) * 0.33f;
            add_tri_pbr(c, &n, a[s], b[s], b[sn], u0, v0, u0, v1, u1, v1);
            add_tri_pbr(c, &n, a[s], b[sn], a[sn], u0, v0, u1, v1, u1, v0);
        }
    }
    // Taper to razor tip
    float top[4][3] = {
        {  w_rings[3], 0.0f,       z_rings[3] },
        {  0.0f,       t_rings[3], z_rings[3] },
        { -w_rings[3], 0.0f,       z_rings[3] },
        {  0.0f,      -t_rings[3], z_rings[3] },
    };
    for (int s = 0; s < 4; ++s) {
        int sn = (s + 1) & 3;
        add_tri_pbr(c, &n, top[s], tip, top[sn], 0.0f, 0.85f, 0.5f, 1.0f, 1.0f, 0.85f);
    }
    uint32_t id = scene_register_mesh_pbr(c, n, true, true);
    if (id != K_SCENE_INVALID_MESH) {
        const float ext[3] = { 0.04f, 0.012f, 0.50f };
        scene_set_mesh_proxy_shape(id, LIGHTING_PROXY_OBB, ext);
    }
    return id;
}

// Sculpted bronze crossguard, leather-wrapped grip & flared pommel along Z [-0.18..+0.07]m
static uint32_t build_sword_hilt_mesh(void) {
    SceneBevelBoxSpec gspec = {
        .size           = { 0.21f, 0.028f, 0.028f },
        .bevel_radius   = 0.006f,
        .bevel_segments = 2u,
        .uv_world_scale = 4.0f,
        .flat_bottom    = false,
    };
    SceneBevelCylSpec hspec = {
        .radius          = 0.017f,
        .height          = 0.22f,
        .bevel_radius    = 0.005f,
        .radial_segments = 14u,
        .bevel_segments  = 2u,
        .uv_world_scale  = 5.0f,
        .center_z        = true,
    };
    SceneGeomMesh guard = {0}, grip = {0};
    if (scene_geom_build_bevel_box(&gspec, &guard) != 0 ||
        scene_geom_build_bevel_cylinder(&hspec, &grip) != 0) {
        scene_geom_free(&guard);
        scene_geom_free(&grip);
        return K_SCENE_INVALID_MESH;
    }
    uint32_t tot = guard.corner_count + grip.corner_count;
    ScenePbrCorner *all = malloc((size_t)tot * sizeof(ScenePbrCorner));
    if (all == nullptr) {
        scene_geom_free(&guard);
        scene_geom_free(&grip);
        return K_SCENE_INVALID_MESH;
    }
    // Position crossguard at z = +0.055m and grip centered at z = -0.065m
    for (uint32_t i = 0u; i < guard.corner_count; ++i) {
        all[i] = guard.corners[i];
        all[i].z += 0.055f;
    }
    for (uint32_t i = 0u; i < grip.corner_count; ++i) {
        ScenePbrCorner v = grip.corners[i];
        v.z -= 0.065f;
        all[guard.corner_count + i] = v;
    }
    uint32_t id = scene_register_mesh_pbr(all, tot, true, true);
    free(all);
    scene_geom_free(&guard);
    scene_geom_free(&grip);
    if (id != K_SCENE_INVALID_MESH) {
        const float ext[3] = { 0.11f, 0.02f, 0.14f };
        scene_set_mesh_proxy_shape(id, LIGHTING_PROXY_OBB, ext);
    }
    return id;
}

int game_rig_load(const char *path, GameRigAsset *out) {
    if (path == nullptr || out == nullptr) {
        return -1;
    }
    *out = (GameRigAsset){
        .hips_joint       = -1,
        .spine_joint      = -1,
        .thigh_l_joint    = -1,
        .thigh_r_joint    = -1,
        .hand_r_node      = -1,
        .sword_blade_mesh = K_SCENE_INVALID_MESH,
        .sword_hilt_mesh  = K_SCENE_INVALID_MESH,
    };

    GltfAsset a = {0};
    if (gltf_load_file(path, &a) != 0) {
        fprintf(stderr, "[GameRig Error] Failed to load character '%s'\n", path);
        return -1;
    }
    if (a.node_count == 0u || a.mesh_count == 0u) {
        fprintf(stderr, "[GameRig Error] Character '%s' has no meshes/nodes\n", path);
        gltf_asset_free(&a);
        return -1;
    }

    uint32_t ncnt = a.node_count < GAME_MAX_RIG_NODES ? a.node_count : GAME_MAX_RIG_NODES;
    out->node_count = ncnt;
    for (uint32_t i = 0u; i < ncnt; ++i) {
        out->node_parent[i] = a.nodes[i].parent_index;
        memcpy(out->bind_t[i], a.nodes[i].translation, sizeof(float) * 3u);
        memcpy(out->bind_r[i], a.nodes[i].rotation,    sizeof(float) * 4u);
        memcpy(out->bind_s[i], a.nodes[i].scale,       sizeof(float) * 3u);
        ecs_quat_norm(out->bind_r[i]);
    }
    build_topo_order(out);

    // Build GPU PBR materials for each glTF material (+ styled Hero / Enemy / HitFlash variants)
    uint32_t *hero_mats  = calloc(a.material_count > 0u ? a.material_count : 1u, sizeof(uint32_t));
    uint32_t *enemy_mats = calloc(a.material_count > 0u ? a.material_count : 1u, sizeof(uint32_t));
    if (hero_mats == nullptr || enemy_mats == nullptr) {
        free(hero_mats);
        free(enemy_mats);
        gltf_asset_free(&a);
        return -1;
    }

    PbrMaterialGpu flash_m = texture_pbr_material_default();
    flash_m.base_color_factor[0] = 1.0f;
    flash_m.base_color_factor[1] = 0.85f;
    flash_m.base_color_factor[2] = 0.72f;
    flash_m.emissive_factor[0]   = 3.4f;
    flash_m.emissive_factor[1]   = 0.92f;
    flash_m.emissive_factor[2]   = 0.35f;
    flash_m.roughness_factor     = 0.22f;
    uint32_t flash_mat_id = texture_register_material(&flash_m);

    // Synthesize procedural micro-weave + brushed titanium PBR armor pack for untextured characters
    TextureReliefMaterial armor_tex = {0};
    build_armor_weave_pack(&armor_tex);
    const uint32_t k_armor_tex_flags = PBR_MAT_FLAG_HAS_BASE_TEX | PBR_MAT_FLAG_HAS_MR_TEX |
                                       PBR_MAT_FLAG_HAS_NORMAL | PBR_MAT_FLAG_HAS_OCC |
                                       PBR_MAT_FLAG_HAS_TANGENTS;

    for (uint32_t m = 0u; m < a.material_count; ++m) {
        const GltfMaterial *gm = &a.materials[m];
        PbrMaterialGpu pm = texture_pbr_material_default();
        memcpy(pm.base_color_factor, gm->base_color, sizeof(float) * 4u);
        memcpy(pm.emissive_factor,   gm->emissive,   sizeof(float) * 3u);
        pm.metallic_factor    = gm->metallic;
        pm.roughness_factor   = gm->roughness;
        pm.normal_scale       = gm->normal_scale;
        pm.occlusion_strength = gm->occlusion_strength;
        pm.alpha_cutoff       = gm->alpha_cutoff;
        pm.ior                = gm->ior;
        pm.flags              = gm->flags;
        if (gm->base_tex.has_transform) {
            pm.uv_offset[0] = gm->base_tex.uv_offset[0];
            pm.uv_offset[1] = gm->base_tex.uv_offset[1];
            pm.uv_scale[0]  = gm->base_tex.uv_scale[0];
            pm.uv_scale[1]  = gm->base_tex.uv_scale[1];
            pm.uv_cos       = cosf(gm->base_tex.uv_rotation);
            pm.uv_sin       = sinf(gm->base_tex.uv_rotation);
        }

        bool has_tex = false;
        if (gm->base_tex.image_index >= 0) {
            pm.tex_base  = upload_gltf_tex(&a, &gm->base_tex, true, K_TEX_WHITE_SRGB);
            pm.samp_base = texture_sampler_index(gm->base_tex.wrap_s, gm->base_tex.wrap_t, gm->base_tex.filter);
            pm.flags    |= PBR_MAT_FLAG_HAS_BASE_TEX;
            has_tex      = true;
        }
        if (gm->mr_tex.image_index >= 0) {
            pm.tex_mr  = upload_gltf_tex(&a, &gm->mr_tex, false, K_TEX_WHITE_LINEAR);
            pm.samp_mr = texture_sampler_index(gm->mr_tex.wrap_s, gm->mr_tex.wrap_t, gm->mr_tex.filter);
            pm.flags  |= PBR_MAT_FLAG_HAS_MR_TEX;
        }
        if (gm->normal_tex.image_index >= 0) {
            pm.tex_normal  = upload_gltf_tex(&a, &gm->normal_tex, false, K_TEX_FLAT_NORMAL);
            pm.samp_normal = texture_sampler_index(gm->normal_tex.wrap_s, gm->normal_tex.wrap_t, gm->normal_tex.filter);
            pm.flags      |= PBR_MAT_FLAG_HAS_NORMAL | PBR_MAT_FLAG_HAS_TANGENTS;
        }
        if (gm->occ_tex.image_index >= 0) {
            pm.tex_occ  = upload_gltf_tex(&a, &gm->occ_tex, false, K_TEX_WHITE_LINEAR);
            pm.samp_occ = texture_sampler_index(gm->occ_tex.wrap_s, gm->occ_tex.wrap_t, gm->occ_tex.filter);
            pm.flags   |= PBR_MAT_FLAG_HAS_OCC;
        }
        if (gm->emissive_tex.image_index >= 0) {
            pm.tex_emissive  = upload_gltf_tex(&a, &gm->emissive_tex, true, K_TEX_WHITE_SRGB);
            pm.samp_emissive = texture_sampler_index(gm->emissive_tex.wrap_s, gm->emissive_tex.wrap_t, gm->emissive_tex.filter);
            pm.flags        |= PBR_MAT_FLAG_HAS_EMI_TEX;
        }

        PbrMaterialGpu hm = pm;
        PbrMaterialGpu em = pm;
        if (!has_tex) {
            // Bind procedural carbon-kevlar + hammered titanium micro-detail maps onto character UVs!
            const bool is_joint = str_contains_ci(gm->name, "joint") || (m & 1u) != 0u;
            hm.tex_base = armor_tex.tex_base; hm.tex_normal = armor_tex.tex_nh;
            hm.tex_mr   = armor_tex.tex_mr;   hm.tex_occ    = armor_tex.tex_occ;
            hm.uv_scale[0] = 6.0f; hm.uv_scale[1] = 6.0f;
            hm.normal_scale = 0.85f; hm.occlusion_strength = 0.78f;

            em.tex_base = armor_tex.tex_base; em.tex_normal = armor_tex.tex_nh;
            em.tex_mr   = armor_tex.tex_mr;   em.tex_occ    = armor_tex.tex_occ;
            em.uv_scale[0] = 6.0f; em.uv_scale[1] = 6.0f;
            em.normal_scale = 0.90f; em.occlusion_strength = 0.82f;

            if (!is_joint) {
                // Hero armor: Satin Anisotropic Ivory-Titanium & Royal Slate Carbon-Weave + clearcoat + warm rim SSS
                hm.base_color_factor[0] = 0.76f;
                hm.base_color_factor[1] = 0.80f;
                hm.base_color_factor[2] = 0.88f;
                hm.metallic_factor      = 0.34f;
                hm.roughness_factor     = 0.95f;
                hm.flags               |= k_armor_tex_flags | PBR_MAT_FLAG_HAS_CLEARCOAT |
                                          PBR_MAT_FLAG_HAS_ANISOTROPY | PBR_MAT_FLAG_HAS_SSS;
                hm.coat_aniso_packed    = texture_pbr_pack_coat_aniso(0.45f, 0.14f, 0.38f, 0.25f);
                hm.sss_packed           = texture_pbr_pack_sss(0.95f, 0.62f, 0.42f, 0.24f);

                // Enemy armor: Forged Obsidian-Gunmetal Damascus Steel with clearcoat sheen
                em.base_color_factor[0] = 0.14f;
                em.base_color_factor[1] = 0.15f;
                em.base_color_factor[2] = 0.19f;
                em.metallic_factor      = 0.72f;
                em.roughness_factor     = 0.92f;
                em.flags               |= k_armor_tex_flags | PBR_MAT_FLAG_HAS_CLEARCOAT |
                                          PBR_MAT_FLAG_HAS_ANISOTROPY;
                em.coat_aniso_packed    = texture_pbr_pack_coat_aniso(0.30f, 0.18f, 0.42f, -0.30f);
            } else {
                // Hero joints: Burnished Antique Bronze-Gold anisotropic metal
                hm.base_color_factor[0] = 0.78f;
                hm.base_color_factor[1] = 0.56f;
                hm.base_color_factor[2] = 0.26f;
                hm.metallic_factor      = 0.92f;
                hm.roughness_factor     = 0.78f;
                hm.flags               |= k_armor_tex_flags | PBR_MAT_FLAG_HAS_ANISOTROPY;
                hm.coat_aniso_packed    = texture_pbr_pack_coat_aniso(0.0f, 0.0f, 0.55f, 0.0f);

                // Enemy joints: Molten Crimson-Ember core
                em.base_color_factor[0] = 0.74f;
                em.base_color_factor[1] = 0.14f;
                em.base_color_factor[2] = 0.10f;
                em.metallic_factor      = 0.76f;
                em.roughness_factor     = 0.72f;
                em.emissive_factor[0]   = 2.8f;
                em.emissive_factor[1]   = 0.30f;
                em.emissive_factor[2]   = 0.08f;
                em.flags               |= k_armor_tex_flags;
            }
        } else {
            em.base_color_factor[0] *= 1.10f;
            em.base_color_factor[1] *= 0.45f;
            em.base_color_factor[2] *= 0.45f;
        }
        hero_mats[m]  = texture_register_material(&hm);
        enemy_mats[m] = texture_register_material(&em);
    }

    // Register sculpted Greatsword materials (anisotropic runic steel + burnished bronze hilt)
    PbrMaterialGpu ms_hero = texture_pbr_material_default();
    ms_hero.base_color_factor[0] = 0.88f; ms_hero.base_color_factor[1] = 0.91f; ms_hero.base_color_factor[2] = 0.96f;
    ms_hero.emissive_factor[0]   = 0.22f; ms_hero.emissive_factor[1]   = 0.48f; ms_hero.emissive_factor[2]   = 0.72f;
    ms_hero.metallic_factor      = 0.96f;
    ms_hero.roughness_factor     = 0.14f;
    ms_hero.flags                = PBR_MAT_FLAG_HAS_ANISOTROPY | PBR_MAT_FLAG_HAS_CLEARCOAT;
    ms_hero.coat_aniso_packed    = texture_pbr_pack_coat_aniso(0.45f, 0.08f, 0.65f, 0.0f);
    out->mat_sword_hero          = texture_register_material(&ms_hero);

    PbrMaterialGpu ms_enemy = ms_hero;
    ms_enemy.base_color_factor[0] = 0.24f; ms_enemy.base_color_factor[1] = 0.22f; ms_enemy.base_color_factor[2] = 0.25f;
    ms_enemy.emissive_factor[0]   = 1.45f; ms_enemy.emissive_factor[1]   = 0.20f; ms_enemy.emissive_factor[2]   = 0.06f;
    ms_enemy.roughness_factor     = 0.22f;
    out->mat_sword_enemy          = texture_register_material(&ms_enemy);

    PbrMaterialGpu ms_hilt = texture_pbr_material_default();
    ms_hilt.base_color_factor[0] = 0.76f; ms_hilt.base_color_factor[1] = 0.54f; ms_hilt.base_color_factor[2] = 0.24f;
    ms_hilt.metallic_factor      = 0.92f;
    ms_hilt.roughness_factor     = 0.24f;
    ms_hilt.flags                = PBR_MAT_FLAG_HAS_ANISOTROPY;
    ms_hilt.coat_aniso_packed    = texture_pbr_pack_coat_aniso(0.0f, 0.0f, 0.50f, 0.0f);
    out->mat_sword_hilt          = texture_register_material(&ms_hilt);

    out->sword_blade_mesh = build_sword_blade_mesh();
    out->sword_hilt_mesh  = build_sword_hilt_mesh();

    PbrMaterialGpu def_m = texture_pbr_material_default();
    uint32_t fallback_mat = texture_register_material(&def_m);

    // Register every mesh primitive in the character's node graph
    float min_y =  1.0e9f;
    float max_y = -1.0e9f;
    float max_diag = 1.0f;
    uint32_t raw_tris = 0u;
    uint32_t smooth_tris = 0u;

    for (uint32_t ni = 0u; ni < ncnt; ++ni) {
        int32_t mi = a.nodes[ni].mesh_index;
        if (mi < 0 || (uint32_t)mi >= a.mesh_count) {
            continue;
        }
        const GltfMesh *mesh = &a.meshes[mi];
        for (uint32_t pi = 0u; pi < mesh->prim_count && out->prim_count < GAME_MAX_RIG_PRIMS; ++pi) {
            const uint32_t p_idx = mesh->first_prim + pi;
            if (p_idx >= a.prim_count) {
                break;
            }
            const GltfPrimitive *gp = &a.prims[p_idx];
            if (gp->corners == nullptr || gp->corner_count == 0u) {
                continue;
            }
            if (gp->local_min[1] < min_y) min_y = gp->local_min[1];
            if (gp->local_max[1] > max_y) max_y = gp->local_max[1];
            float dx = gp->local_max[0] - gp->local_min[0];
            float dy = gp->local_max[1] - gp->local_min[1];
            float dz = gp->local_max[2] - gp->local_min[2];
            float diag = sqrtf(dx * dx + dy * dy + dz * dz);
            if (diag > max_diag) max_diag = diag;
            raw_tris += gp->corner_count / 3u;

            // Level 2+ Curvature-Adaptive Skinned PN-Triangle Refinement:
            // Preserves artist-authored smooth normals via Vlachos quadratic normal interpolation
            // (zero Red-Green seam lines!) while curving silhouettes & viscoelastic glutes smoothly.
            const uint32_t *src_skin = (gp->has_skin && gp->skin_packed != nullptr) ? gp->skin_packed : nullptr;
            const SceneSmoothSpec sspec = {
                .crease_angle_deg   = 52.0f,
                .min_curve_deg      = 8.5f,
                .min_edge_len       = fmaxf(diag * 0.0085f, 0.014f),
                .curvature_strength = 0.85f,
                .iterations         = 1u,
                .max_output_tris    = 30000u,
                .recompute_normals  = false,
                .normal_area_power  = 1.0f,
            };
            SceneGeomMesh refined = {0};
            const bool have_ref = (scene_geom_refine_pn_smooth(gp->corners, src_skin, gp->corner_count,
                                                               &sspec, &refined) == 0 &&
                                   refined.corners != nullptr && refined.corner_count >= 3u);
            const ScenePbrCorner *reg_corners = have_ref ? refined.corners      : gp->corners;
            const uint32_t       *reg_skin    = have_ref ? refined.skin_packed  : src_skin;
            const uint32_t        reg_count   = have_ref ? refined.corner_count : gp->corner_count;
            smooth_tris += reg_count / 3u;

            uint32_t mesh_id = K_SCENE_INVALID_MESH;
            if (gp->has_skin && reg_skin != nullptr) {
                mesh_id = scene_register_mesh_skinned_pbr(reg_corners, reg_skin,
                                                          reg_count, gp->has_uvs, gp->has_tangents || have_ref);
            } else {
                mesh_id = scene_register_mesh_pbr(reg_corners, reg_count,
                                                  gp->has_uvs, gp->has_tangents || have_ref);
            }
            scene_geom_free(&refined);
            if (mesh_id == K_SCENE_INVALID_MESH) {
                continue;
            }

            uint32_t hmat = fallback_mat;
            uint32_t emat = fallback_mat;
            uint32_t iflags = SCENE_INST_FLAG_PBR;
            if (gp->material_index >= 0 && (uint32_t)gp->material_index < a.material_count) {
                hmat = hero_mats[gp->material_index];
                emat = enemy_mats[gp->material_index];
                const GltfMaterial *gm = &a.materials[gp->material_index];
                // Strip TWO_SIDED from closed opaque meshes so Early-Z & meshlet cone-culling stay active!
                if ((gm->flags & PBR_MAT_FLAG_DOUBLE_SIDED) != 0u &&
                    (gm->flags & (PBR_MAT_FLAG_ALPHA_MASK | PBR_MAT_FLAG_ALPHA_BLEND)) != 0u) {
                    iflags |= SCENE_INST_FLAG_TWO_SIDED;
                }
                if ((gm->flags & PBR_MAT_FLAG_ALPHA_MASK)   != 0u) iflags |= SCENE_INST_FLAG_ALPHA_MASK;
                if ((gm->flags & PBR_MAT_FLAG_ALPHA_BLEND)  != 0u) iflags |= SCENE_INST_FLAG_ALPHA_BLEND;
            }
            if (a.nodes[ni].negative_det) {
                iflags |= SCENE_INST_FLAG_FLIP_WINDING;
            }
            out->prims[out->prim_count++] = (GameRigPrim){
                .scene_mesh_id = mesh_id,
                .mat_hero      = hmat,
                .mat_enemy     = emat,
                .mat_flash     = flash_mat_id,
                .inst_flags    = iflags,
                .node_idx      = (int32_t)ni,
                .skin_idx      = a.nodes[ni].skin_index,
                .has_skin      = gp->has_skin && a.nodes[ni].skin_index >= 0,
            };
        }
    }

    free(hero_mats);
    free(enemy_mats);

    if (out->prim_count == 0u) {
        fprintf(stderr, "[GameRig Error] No renderable primitives in '%s'\n", path);
        gltf_asset_free(&a);
        return -1;
    }

    float height_m = (max_y > min_y) ? (max_y - min_y) : 1.8f;
    if (height_m < 0.01f) height_m = 1.8f;
    out->unit_scale = 180.0f / height_m;
    out->foot_z_off = (min_y < 1.0e8f) ? (-min_y * out->unit_scale) : 0.0f;
    out->local_diag = max_diag;

    out->hips_joint    = -1;
    out->spine_joint   = -1;
    out->thigh_l_joint = -1;
    out->thigh_r_joint = -1;
    out->hand_r_node   = -1;
    for (uint32_t ni = 0u; ni < ncnt; ++ni) {
        const char *nm = a.nodes[ni].name;
        if (out->hand_r_node < 0 && str_contains_ci(nm, "hand") &&
            (str_contains_ci(nm, ".r") || str_contains_ci(nm, "right") || str_contains_ci(nm, "_r"))) {
            out->hand_r_node = (int32_t)ni;
        }
    }
    if (a.skin_count > 0u && a.skins != nullptr && a.skins[0].joints != nullptr) {
        const GltfSkin *sk0 = &a.skins[0];
        for (uint32_t j = 0u; j < sk0->joint_count; ++j) {
            uint32_t jn = sk0->joints[j];
            if (jn >= a.node_count) continue;
            const char *nm = a.nodes[jn].name;
            if (out->hips_joint < 0 && (str_contains_ci(nm, "hips") || str_contains_ci(nm, "pelvis"))) {
                out->hips_joint = (int32_t)j;
            } else if (out->spine_joint < 0 && str_contains_ci(nm, "spine")) {
                out->spine_joint = (int32_t)j;
            } else if (out->thigh_l_joint < 0 && str_contains_ci(nm, "thigh") &&
                       (str_contains_ci(nm, ".l") || str_contains_ci(nm, "left") || str_contains_ci(nm, "_l"))) {
                out->thigh_l_joint = (int32_t)j;
            } else if (out->thigh_r_joint < 0 && str_contains_ci(nm, "thigh") &&
                       (str_contains_ci(nm, ".r") || str_contains_ci(nm, "right") || str_contains_ci(nm, "_r"))) {
                out->thigh_r_joint = (int32_t)j;
            }
        }
    }

    // Transfer ownership of skins[] and animations[] directly from GltfAsset
    out->skins      = a.skins;
    out->skin_count = a.skin_count;
    out->anims      = a.animations;
    out->anim_count = a.animation_count;
    a.skins           = nullptr;
    a.skin_count      = 0u;
    a.animations      = nullptr;
    a.animation_count = 0u;
    gltf_asset_free(&a);

    resolve_clip_map(out);
    out->loaded = true;

    printf("[GameRig] Loaded '%s': %u nodes, %u prims, %u->%u PN-smooth tris, %u skins (%u bones), %u anims (scale=%.1f, elastic_joints=%d/%d/%d/%d)\n",
           path, out->node_count, out->prim_count, raw_tris, smooth_tris, out->skin_count,
           (out->skin_count > 0u && out->skins != nullptr) ? out->skins[0].joint_count : 0u,
           out->anim_count, (double)out->unit_scale,
           out->hips_joint, out->spine_joint, out->thigh_l_joint, out->thigh_r_joint);
    fflush(stdout);
    return 0;
}

void game_rig_free(GameRigAsset *asset) {
    if (asset == nullptr) {
        return;
    }
    if (asset->skins != nullptr) {
        for (uint32_t i = 0u; i < asset->skin_count; ++i) {
            gltf_skin_free(&asset->skins[i]);
        }
        free(asset->skins);
    }
    if (asset->anims != nullptr) {
        for (uint32_t i = 0u; i < asset->anim_count; ++i) {
            gltf_animation_free(&asset->anims[i]);
        }
        free(asset->anims);
    }
    *asset = (GameRigAsset){0};
}

void game_rig_inst_init(GameRigInst *inst, uint32_t clip_id, bool loop) {
    if (inst == nullptr) return;
    *inst = (GameRigInst){
        .curr_clip   = clip_id < GAME_CLIP_COUNT ? clip_id : GAME_CLIP_IDLE,
        .prev_clip   = clip_id < GAME_CLIP_COUNT ? clip_id : GAME_CLIP_IDLE,
        .curr_time_s = 0.0f,
        .prev_time_s = 0.0f,
        .blend_t     = 1.0f,
        .blend_dur   = 0.0f,
        .curr_loop   = loop,
        .prev_loop   = loop,
    };
}

void game_rig_inst_play(GameRigInst *inst, uint32_t clip_id, bool loop, float fade_s) {
    if (inst == nullptr || clip_id >= GAME_CLIP_COUNT) return;
    if (inst->curr_clip == clip_id && inst->curr_loop == loop && loop) {
        return;
    }
    inst->prev_clip   = inst->curr_clip;
    inst->prev_time_s = inst->curr_time_s;
    inst->prev_loop   = inst->curr_loop;
    inst->curr_clip   = clip_id;
    inst->curr_time_s = 0.0f;
    inst->curr_loop   = loop;
    inst->blend_dur   = fade_s > 1.0e-4f ? fade_s : 0.0f;
    inst->blend_t     = fade_s > 1.0e-4f ? 0.0f : 1.0f;
}

float game_rig_clip_duration(const GameRigAsset *asset, uint32_t clip_id) {
    if (asset == nullptr || !asset->loaded || asset->anim_count == 0u || clip_id >= GAME_CLIP_COUNT) {
        return 0.5f;
    }
    uint32_t idx = asset->clip_map[clip_id] % asset->anim_count;
    float d = asset->anims[idx].duration_s;
    return d > 0.05f ? d : 0.5f;
}

static float advance_clip_time(const GameRigAsset *asset, uint32_t clip_id,
                               float t, float dt_s, bool loop) {
    float dur = game_rig_clip_duration(asset, clip_id);
    t += dt_s;
    if (loop) {
        if (dur > 1.0e-4f) {
            t = fmodf(t, dur);
            if (t < 0.0f) t += dur;
        }
    } else if (t > dur) {
        t = dur;
    }
    return t;
}

void game_rig_inst_advance(const GameRigAsset *asset, GameRigInst *inst,
                           float dt_s, float speed_scale) {
    if (asset == nullptr || !asset->loaded || inst == nullptr || dt_s <= 0.0f) {
        return;
    }
    inst->curr_time_s = advance_clip_time(asset, inst->curr_clip, inst->curr_time_s,
                                          dt_s * speed_scale, inst->curr_loop);
    if (inst->blend_dur > 0.0f && inst->blend_t < inst->blend_dur) {
        inst->prev_time_s = advance_clip_time(asset, inst->prev_clip, inst->prev_time_s,
                                              dt_s, inst->prev_loop);
        inst->blend_t += dt_s;
        if (inst->blend_t >= inst->blend_dur) {
            inst->blend_t   = 1.0f;
            inst->blend_dur = 0.0f;
        }
    }
}

static void quat_slerp_shortest(const float a[4], const float b[4], float t, float out[4]) {
    float bx = b[0], by = b[1], bz = b[2], bw = b[3];
    float dot = a[0] * bx + a[1] * by + a[2] * bz + a[3] * bw;
    if (dot < 0.0f) {
        dot = -dot;
        bx = -bx; by = -by; bz = -bz; bw = -bw;
    }
    if (dot > 0.9995f) {
        out[0] = a[0] + (bx - a[0]) * t;
        out[1] = a[1] + (by - a[1]) * t;
        out[2] = a[2] + (bz - a[2]) * t;
        out[3] = a[3] + (bw - a[3]) * t;
        ecs_quat_norm(out);
        return;
    }
    float th = acosf(fminf(fmaxf(dot, -1.0f), 1.0f));
    float s  = sinf(th);
    float w0 = sinf((1.0f - t) * th) / s;
    float w1 = sinf(t * th) / s;
    out[0] = a[0] * w0 + bx * w1;
    out[1] = a[1] * w0 + by * w1;
    out[2] = a[2] * w0 + bz * w1;
    out[3] = a[3] * w0 + bw * w1;
    ecs_quat_norm(out);
}

static void m34_unit_cols(const float m[12], float c0[3], float c1[3], float c2[3]) {
    float v[3][3] = {
        { m[0], m[4], m[8]  },
        { m[1], m[5], m[9]  },
        { m[2], m[6], m[10] },
    };
    float *dst[3] = { c0, c1, c2 };
    for (int k = 0; k < 3; ++k) {
        float l = sqrtf(v[k][0] * v[k][0] + v[k][1] * v[k][1] + v[k][2] * v[k][2]);
        float inv = l > 1.0e-6f ? (1.0f / l) : 1.0f;
        dst[k][0] = v[k][0] * inv;
        dst[k][1] = v[k][1] * inv;
        dst[k][2] = v[k][2] * inv;
    }
}

static void eval_node_pose(const GameRigAsset *asset, const GameRigInst *inst,
                           const float pos[3], float facing_yaw,
                           float out_char_world[12],
                           float out_node_m[GAME_MAX_RIG_NODES][12]) {
    const uint32_t ncnt = asset->node_count;
    float cur_t[GAME_MAX_RIG_NODES][3];
    float cur_r[GAME_MAX_RIG_NODES][4];
    float cur_s[GAME_MAX_RIG_NODES][3];
    memcpy(cur_t, asset->bind_t, (size_t)ncnt * sizeof(cur_t[0]));
    memcpy(cur_r, asset->bind_r, (size_t)ncnt * sizeof(cur_r[0]));
    memcpy(cur_s, asset->bind_s, (size_t)ncnt * sizeof(cur_s[0]));

    if (asset->anim_count > 0u) {
        const uint32_t cidx = asset->clip_map[inst->curr_clip % GAME_CLIP_COUNT] % asset->anim_count;
        (void)gltf_sample_animation(&asset->anims[cidx], inst->curr_time_s, inst->curr_loop,
                                    ncnt, cur_t, cur_r, cur_s);

        if (inst->blend_dur > 0.0f && inst->blend_t < inst->blend_dur) {
            float prev_t[GAME_MAX_RIG_NODES][3];
            float prev_r[GAME_MAX_RIG_NODES][4];
            float prev_s[GAME_MAX_RIG_NODES][3];
            memcpy(prev_t, asset->bind_t, (size_t)ncnt * sizeof(prev_t[0]));
            memcpy(prev_r, asset->bind_r, (size_t)ncnt * sizeof(prev_r[0]));
            memcpy(prev_s, asset->bind_s, (size_t)ncnt * sizeof(prev_s[0]));
            const uint32_t pidx = asset->clip_map[inst->prev_clip % GAME_CLIP_COUNT] % asset->anim_count;
            (void)gltf_sample_animation(&asset->anims[pidx], inst->prev_time_s, inst->prev_loop,
                                        ncnt, prev_t, prev_r, prev_s);

            float u = inst->blend_t / inst->blend_dur;
            if (u < 0.0f) u = 0.0f;
            if (u > 1.0f) u = 1.0f;
            float alpha = u * u * (3.0f - 2.0f * u);
            for (uint32_t i = 0u; i < ncnt; ++i) {
                for (int k = 0; k < 3; ++k) {
                    cur_t[i][k] = prev_t[i][k] + (cur_t[i][k] - prev_t[i][k]) * alpha;
                    cur_s[i][k] = prev_s[i][k] + (cur_s[i][k] - prev_s[i][k]) * alpha;
                }
                float qtmp[4];
                quat_slerp_shortest(prev_r[i], cur_r[i], alpha, qtmp);
                memcpy(cur_r[i], qtmp, sizeof(float) * 4u);
            }
        }
    }

    for (uint32_t ti = 0u; ti < asset->topo_count; ++ti) {
        const uint32_t i = asset->topo_order[ti];
        float loc[12];
        ecs_mat3x4_from_trs(cur_t[i], cur_r[i], cur_s[i], loc);
        int32_t p = asset->node_parent[i];
        if (p >= 0 && (uint32_t)p < ncnt) {
            ecs_mat3x4_mul(out_node_m[p], loc, out_node_m[i]);
        } else {
            memcpy(out_node_m[i], loc, sizeof(float) * 12u);
        }
    }

    float q_yup[4] = { 0.70710678f, 0.0f, 0.0f, 0.70710678f };
    float theta    = k_pi - facing_yaw;
    float q_yaw[4] = { 0.0f, 0.0f, sinf(theta * 0.5f), cosf(theta * 0.5f) };
    float q_root[4];
    ecs_quat_mul(q_yaw, q_yup, q_root);
    ecs_quat_norm(q_root);

    float root_pos[3] = { pos[0], pos[1], pos[2] + asset->foot_z_off };
    float root_scl[3] = { asset->unit_scale, asset->unit_scale, asset->unit_scale };
    ecs_mat3x4_from_trs(root_pos, q_root, root_scl, out_char_world);
}

static bool eval_skin_bones_0(const GameRigAsset *asset,
                              const float node_m[GAME_MAX_RIG_NODES][12],
                              uint32_t skin_idx,
                              float out_bone_m[K_SCENE_MAX_SKIN_BONES][12],
                              uint32_t *out_jcnt,
                              int32_t *out_mesh_node) {
    if (skin_idx >= asset->skin_count) return false;
    int32_t mesh_node = -1;
    for (uint32_t pi = 0u; pi < asset->prim_count; ++pi) {
        if (asset->prims[pi].has_skin && asset->prims[pi].skin_idx == (int32_t)skin_idx) {
            mesh_node = asset->prims[pi].node_idx;
            break;
        }
    }
    if (mesh_node < 0 || (uint32_t)mesh_node >= asset->node_count) {
        return false;
    }
    const GltfSkin *sk = &asset->skins[skin_idx];
    float inv_mesh[12];
    if (sk->joint_count == 0u || sk->joints == nullptr || sk->inv_bind_mats == nullptr ||
        !ecs_mat3x4_invert(node_m[mesh_node], inv_mesh)) {
        return false;
    }
    uint32_t jcnt = sk->joint_count > K_SCENE_MAX_SKIN_BONES ? K_SCENE_MAX_SKIN_BONES : sk->joint_count;
    for (uint32_t j = 0u; j < jcnt; ++j) {
        uint32_t jn = sk->joints[j];
        if (jn < asset->node_count) {
            float rel[12];
            ecs_mat3x4_mul(inv_mesh, node_m[jn], rel);
            ecs_mat3x4_mul(rel, &sk->inv_bind_mats[(size_t)j * 12u], out_bone_m[j]);
        } else {
            memset(out_bone_m[j], 0, sizeof out_bone_m[j]);
            out_bone_m[j][0] = 1.0f; out_bone_m[j][5] = 1.0f; out_bone_m[j][10] = 1.0f;
        }
    }
    if (out_jcnt != nullptr) *out_jcnt = jcnt;
    if (out_mesh_node != nullptr) *out_mesh_node = mesh_node;
    return true;
}

static float clamp_glute_f(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// Anatomical glute bind-pose pad centers (glTF Y-up meters: +X left, +Y up, -Z posterior)
static const float k_glute_bind[2][3] = {
    {  0.056f, 0.910f, -0.106f }, // Left cheek peak
    { -0.056f, 0.910f, -0.106f }, // Right cheek peak
};
static const float k_glute_fold_bind[2][3] = {
    {  0.054f, 0.846f, -0.095f }, // Left lower gluteal fold
    { -0.054f, 0.846f, -0.095f }, // Right lower gluteal fold
};

void game_rig_step_glutes(const GameRigAsset *asset, const GameRigInst *inst,
                          const float pos[3], float facing_yaw,
                          float dt_s, bool shake_active,
                          GameGluteSim *sim) {
    if (asset == nullptr || !asset->loaded || inst == nullptr || sim == nullptr ||
        asset->hips_joint < 0 || dt_s <= 1.0e-5f) {
        return;
    }

    float char_world[12];
    float node_m[GAME_MAX_RIG_NODES][12];
    eval_node_pose(asset, inst, pos, facing_yaw, char_world, node_m);

    float    bone_m[K_SCENE_MAX_SKIN_BONES][12];
    uint32_t jcnt = 0u;
    int32_t  mesh_node = -1;
    if (!eval_skin_bones_0(asset, node_m, 0u, bone_m, &jcnt, &mesh_node) ||
        (uint32_t)asset->hips_joint >= jcnt) {
        return;
    }

    float mesh_world[12];
    ecs_mat3x4_mul(char_world, node_m[mesh_node], mesh_world);
    float hips_world[12];
    ecs_mat3x4_mul(mesh_world, bone_m[asset->hips_joint], hips_world);

    float w_c0[3], w_c1[3], w_c2[3];
    m34_unit_cols(hips_world, w_c0, w_c1, w_c2);

    // Live 3D world-space anchor positions for Left & Right cheeks (converted to meters)
    float cur_anchor_w[2][3];
    float cur_thigh_y[2] = { 0.0f, 0.0f };
    for (int side = 0; side < 2; ++side) {
        float p_live[3], p_w[3];
        ecs_mat3x4_transform_point(bone_m[asset->hips_joint], k_glute_bind[side], p_live);
        ecs_mat3x4_transform_point(mesh_world, p_live, p_w);
        cur_anchor_w[side][0] = p_w[0] * 0.01f;
        cur_anchor_w[side][1] = p_w[1] * 0.01f;
        cur_anchor_w[side][2] = p_w[2] * 0.01f;

        int32_t tj = (side == 0) ? asset->thigh_l_joint : asset->thigh_r_joint;
        if (tj >= 0 && (uint32_t)tj < jcnt) {
            float tbind[3] = { (side == 0 ? 0.088f : -0.088f), 0.725f, -0.045f };
            float tlive[3];
            ecs_mat3x4_transform_point(bone_m[tj], tbind, tlive);
            cur_thigh_y[side] = tlive[1] - p_live[1];
        }
    }

    if (!sim->initialized) {
        for (int s = 0; s < 2; ++s) {
            memcpy(sim->prev_anchor_w[s], cur_anchor_w[s], sizeof(float) * 3u);
            sim->prev_vel_w[s][0] = sim->prev_vel_w[s][1] = sim->prev_vel_w[s][2] = 0.0f;
            sim->prev_thigh_y[s]  = cur_thigh_y[s];
            sim->prev_thigh_vy[s] = 0.0f;
            sim->u[s][0] = sim->u[s][1] = sim->u[s][2] = 0.0f;
            sim->v[s][0] = sim->v[s][1] = sim->v[s][2] = 0.0f;
            sim->u_lag[s][0] = sim->u_lag[s][1] = sim->u_lag[s][2] = 0.0f;
        }
        sim->initialized = true;
        return;
    }

    // Compute true world-space inertial acceleration of each cheek bone + alternating thigh recoil
    float a_drive[2][3];
    const float inv_dt = 1.0f / dt_s;
    for (int s = 0; s < 2; ++s) {
        float vw[3] = {
            (cur_anchor_w[s][0] - sim->prev_anchor_w[s][0]) * inv_dt,
            (cur_anchor_w[s][1] - sim->prev_anchor_w[s][1]) * inv_dt,
            (cur_anchor_w[s][2] - sim->prev_anchor_w[s][2]) * inv_dt,
        };
        float aw[3] = {
            clamp_glute_f((vw[0] - sim->prev_vel_w[s][0]) * inv_dt, -46.0f, 46.0f),
            clamp_glute_f((vw[1] - sim->prev_vel_w[s][1]) * inv_dt, -46.0f, 46.0f),
            clamp_glute_f((vw[2] - sim->prev_vel_w[s][2]) * inv_dt, -58.0f, 58.0f),
        };
        memcpy(sim->prev_anchor_w[s], cur_anchor_w[s], sizeof(float) * 3u);
        // Gentle velocity smoothing rejects 1-tick finite-difference noise without dulling landings
        for (int k = 0; k < 3; ++k) {
            sim->prev_vel_w[s][k] += (vw[k] - sim->prev_vel_w[s][k]) * 0.72f;
        }

        // Project inertial reaction (-a_world) into hips-local frame (+X left, +Y up, +Z front/-Z back)
        float ax = -(aw[0] * w_c0[0] + aw[1] * w_c0[1] + aw[2] * w_c0[2]);
        float ay = -(aw[0] * w_c1[0] + aw[1] * w_c1[1] + aw[2] * w_c1[2]);
        float az = -(aw[0] * w_c2[0] + aw[1] * w_c2[1] + aw[2] * w_c2[2]);

        // Asymmetric alternating thigh-stride impulse (every step pumps its own cheek!)
        float tvy = (cur_thigh_y[s] - sim->prev_thigh_y[s]) * inv_dt;
        float tay = clamp_glute_f((tvy - sim->prev_thigh_vy[s]) * inv_dt, -35.0f, 35.0f);
        sim->prev_thigh_y[s]  = cur_thigh_y[s];
        sim->prev_thigh_vy[s] += (tvy - sim->prev_thigh_vy[s]) * 0.70f;

        // Lively comedic-elastic gain so every walk step, sprint, turn & landing bounces unmistakably
        a_drive[s][0] = ax * 3.15f + (s == 0 ? 1.0f : -1.0f) * tay * 0.72f;
        a_drive[s][1] = ay * 3.55f - tay * 2.10f;
        a_drive[s][2] = az * 2.95f - fabsf(tay) * 0.85f;
    }

    // Optional interactive elastic shake-test impulse (hold B!)
    if (shake_active) {
        sim->shake_phase += dt_s * 17.5f; // ~2.78 Hz right at heavy soft-tissue resonance
        float wave_y = sinf(sim->shake_phase);
        float wave_x = cosf(sim->shake_phase * 0.5f);
        // Alternating left/right counter-phase bounce + juicy lateral sway
        a_drive[0][0] +=  wave_x * 32.0f;
        a_drive[1][0] +=  wave_x * 32.0f;
        a_drive[0][1] +=  wave_y * 44.0f;
        a_drive[1][1] += -wave_y * 44.0f;
        a_drive[0][2] += -fabsf(wave_y) * 20.0f;
        a_drive[1][2] += -fabsf(wave_y) * 20.0f;
    }

    // 2x sub-stepped semi-implicit viscoelastic + hyperelastic + unilateral pelvic-bone barrier ODE
    const float sub_dt = dt_s * 0.5f;
    const float k_x    = 245.0f;  // ~2.49 Hz heavy plush lateral sway
    const float k_yz   = 295.0f;  // ~2.73 Hz juicy heavy vertical & posterior bounce
    const float c_x    = 3.4f;    // Low damping zeta ~ 0.108 (5-6 luscious follow-through bounces!)
    const float c_yz   = 3.9f;    // Low damping zeta ~ 0.113
    const float k_cpl  = 34.0f;   // Midline fascia elastic coupling between L & R cheeks
    const float c_cpl  = 1.1f;
    const float r_max  = 0.092f;  // 9.2 cm generous comic elastic deflection

    for (int sub = 0; sub < 2; ++sub) {
        float next_u[2][3];
        float next_v[2][3];
        for (int s = 0; s < 2; ++s) {
            int o = 1 - s;
            float ux = sim->u[s][0], uy = sim->u[s][1], uz = sim->u[s][2];
            float vx = sim->v[s][0], vy = sim->v[s][1], vz = sim->v[s][2];

            // Nonlinear hyperelastic stiffening: super soft & jiggly mid-range, smooth cap near limit
            float r2 = ux * ux + uy * uy + uz * uz;
            float nl = 1.0f + 2.4f * (r2 / (r_max * r_max));

            // Coupled spring + viscoelastic damping + midline fascia shear
            float fx = a_drive[s][0] - k_x  * nl * ux - c_x  * vx
                     + k_cpl * (sim->u[o][0] - ux) + c_cpl * (sim->v[o][0] - vx);
            float fy = a_drive[s][1] - k_yz * nl * uy - c_yz * vy
                     + k_cpl * (sim->u[o][1] - uy) + c_cpl * (sim->v[o][1] - vy);
            float fz = a_drive[s][2] - k_yz * nl * uz - c_yz * vz
                     + k_cpl * (sim->u[o][2] - uz) + c_cpl * (sim->v[o][2] - vz);

            // Unilateral pelvic bone clearance (+Z is forward into pelvis): cannot collapse inside bone;
            // forward compression triggers volume-preserving Poisson bulge outward (+-X) & down (-Y)
            if (uz > 0.015f) {
                float comp = uz - 0.015f;
                fz -= 3200.0f * comp + 20.0f * fmaxf(vz, 0.0f);
                fx += (s == 0 ? 1.0f : -1.0f) * 780.0f * comp;
                fy -= 340.0f * comp;
            }

            vx += fx * sub_dt;
            vy += fy * sub_dt;
            vz += fz * sub_dt;
            ux += vx * sub_dt;
            uy += vy * sub_dt;
            uz += vz * sub_dt;

            // Smooth spherical safety clamp (never stretches unnaturally even on violent impacts)
            float len = sqrtf(ux * ux + uy * uy + uz * uz);
            if (len > r_max) {
                float sc = r_max / len;
                ux *= sc; uy *= sc; uz *= sc;
                vx *= 0.6f; vy *= 0.6f; vz *= 0.6f;
            }
            next_u[s][0] = ux; next_u[s][1] = uy; next_u[s][2] = uz;
            next_v[s][0] = vx; next_v[s][1] = vy; next_v[s][2] = vz;
        }
        for (int s = 0; s < 2; ++s) {
            memcpy(sim->u[s], next_u[s], sizeof(float) * 3u);
            memcpy(sim->v[s], next_v[s], sizeof(float) * 3u);
            // Delayed lower-fold ripple follower (visibly trailing soft-tissue wave!)
            float lag_a = 1.0f - expf(-15.0f * sub_dt);
            for (int k = 0; k < 3; ++k) {
                sim->u_lag[s][k] += (sim->u[s][k] - sim->u_lag[s][k]) * lag_a;
            }
        }
    }
}

static uint32_t submit_glute_deform_field(const GameRigAsset *asset,
                                          const float bone_m[K_SCENE_MAX_SKIN_BONES][12],
                                          uint32_t jcnt,
                                          const GameGluteSim *sim) {
    if (sim == nullptr || !sim->initialized || asset->hips_joint < 0 ||
        (uint32_t)asset->hips_joint >= jcnt) {
        return 0u;
    }

    float m_c0[3], m_c1[3], m_c2[3];
    m34_unit_cols(bone_m[asset->hips_joint], m_c0, m_c1, m_c2);

    SceneDeformNode nodes[16];
    uint32_t n = 0u;

    // 1. Two sculpted plump primary glute nodes (left & right) + two lower-fold wave nodes
    for (int s = 0; s < 2; ++s) {
        const float side_sgn = (s == 0) ? 1.0f : -1.0f;
        float rp[3];
        ecs_mat3x4_transform_point(bone_m[asset->hips_joint], k_glute_bind[s], rp);

        // Generous plump resting sculpt (+7.8 cm posterior, +3.0 cm lateral flare, +1.0 cm round lift)
        // layered with live viscoelastic displacement + volume-preserving Poisson squash-and-flare
        float ux = side_sgn * 0.030f + sim->u[s][0]
                 + side_sgn * fmaxf(-sim->u[s][1], 0.0f) * 0.42f;
        float uy =  0.010f + sim->u[s][1];
        float uz = -0.078f + sim->u[s][2]
                 - fmaxf(-sim->u[s][1], 0.0f) * 0.34f;
        nodes[n++] = (SceneDeformNode){
            .rest_pos   = { rp[0], rp[1], rp[2] },
            .inv_r2     = 72.0f, // sigma = 0.083 m (wide, smooth, round, plump glute swell)
            .disp       = {
                m_c0[0] * ux + m_c1[0] * uy + m_c2[0] * uz,
                m_c0[1] * ux + m_c1[1] * uy + m_c2[1] * uz,
                m_c0[2] * ux + m_c1[2] * uy + m_c2[2] * uz,
            },
            .compliance = 1.0f,
        };

        // Secondary lower-gluteal-fold delayed ripple node (gives heavy under-curve fullness & wave)
        float rpf[3];
        ecs_mat3x4_transform_point(bone_m[asset->hips_joint], k_glute_fold_bind[s], rpf);
        float fx = side_sgn * 0.024f + sim->u_lag[s][0] * 0.92f;
        float fy = -0.014f + sim->u_lag[s][1] * 1.08f;
        float fz = -0.064f + sim->u_lag[s][2] * 0.96f;
        nodes[n++] = (SceneDeformNode){
            .rest_pos   = { rpf[0], rpf[1], rpf[2] },
            .inv_r2     = 105.0f, // sigma = 0.069 m
            .disp       = {
                m_c0[0] * fx + m_c1[0] * fy + m_c2[0] * fz,
                m_c0[1] * fx + m_c1[1] * fy + m_c2[1] * fz,
                m_c0[2] * fx + m_c1[2] * fy + m_c2[2] * fz,
            },
            .compliance = 0.85f,
        };
    }

    // 2. 12 Rigid bone-anchor boundary pins (disp = 0) isolating deformation strictly to the glutes
    const int32_t j_hips   = asset->hips_joint;
    const int32_t j_spine  = (asset->spine_joint >= 0 && (uint32_t)asset->spine_joint < jcnt)
                                 ? asset->spine_joint : j_hips;
    const int32_t j_thighL = (asset->thigh_l_joint >= 0 && (uint32_t)asset->thigh_l_joint < jcnt)
                                 ? asset->thigh_l_joint : j_hips;
    const int32_t j_thighR = (asset->thigh_r_joint >= 0 && (uint32_t)asset->thigh_r_joint < jcnt)
                                 ? asset->thigh_r_joint : j_hips;

    typedef struct PinSpec {
        float   pt[3];
        int32_t joint;
        float   inv_r2;
    } PinSpec;
    const PinSpec pins[12] = {
        { {  0.062f, 0.915f,  0.088f }, j_hips,   76.0f }, // Front pelvis L
        { { -0.062f, 0.915f,  0.088f }, j_hips,   76.0f }, // Front pelvis R
        { {  0.000f, 0.820f,  0.020f }, j_hips,   90.0f }, // Lower groin
        { {  0.148f, 0.930f, -0.010f }, j_hips,   84.0f }, // Outer hip crest L
        { { -0.148f, 0.930f, -0.010f }, j_hips,   84.0f }, // Outer hip crest R
        { {  0.000f, 1.035f, -0.070f }, j_spine,  84.0f }, // Upper sacrum / lower back center
        { {  0.095f, 1.035f, -0.050f }, j_spine,  84.0f }, // Lower back flank L
        { { -0.095f, 1.035f, -0.050f }, j_spine,  84.0f }, // Lower back flank R
        { {  0.086f, 0.720f, -0.045f }, j_thighL, 92.0f }, // Posterior upper thigh L
        { { -0.086f, 0.720f, -0.045f }, j_thighR, 92.0f }, // Posterior upper thigh R
        { {  0.086f, 0.740f,  0.055f }, j_thighL, 84.0f }, // Anterior upper thigh L
        { { -0.086f, 0.740f,  0.055f }, j_thighR, 84.0f }, // Anterior upper thigh R
    };

    for (uint32_t i = 0u; i < 12u; ++i) {
        float rp[3];
        ecs_mat3x4_transform_point(bone_m[pins[i].joint], pins[i].pt, rp);
        nodes[n++] = (SceneDeformNode){
            .rest_pos   = { rp[0], rp[1], rp[2] },
            .inv_r2     = pins[i].inv_r2,
            .disp       = { 0.0f, 0.0f, 0.0f },
            .compliance = 0.0f,
        };
    }

    return scene_submit_deform_field(nodes, n, sim->debug_heat ? 0.85f : 0.0f);
}

void game_rig_submit(const GameRigAsset *asset, const GameRigInst *inst,
                     const float pos[3], float facing_yaw,
                     uint32_t variant, uint32_t entity_id,
                     const GameGluteSim *glutes) {
    if (asset == nullptr || !asset->loaded || inst == nullptr) {
        return;
    }
    const uint32_t ncnt = asset->node_count;
    float char_world[12];
    float node_m[GAME_MAX_RIG_NODES][12];
    eval_node_pose(asset, inst, pos, facing_yaw, char_world, node_m);

    // Cache skin slots per skin_idx so multi-primitive meshes (M_Main + M_Joints) share one GPU palette
    uint32_t skin_slots[8] = {0};
    uint32_t deform_slot   = 0u;
    for (uint32_t s = 0u; s < asset->skin_count && s < 8u; ++s) {
        float    bone_m[K_SCENE_MAX_SKIN_BONES][12];
        uint32_t jcnt = 0u;
        int32_t  mesh_node = -1;
        if (!eval_skin_bones_0(asset, node_m, s, bone_m, &jcnt, &mesh_node)) {
            continue;
        }
        const float jpad = fmaxf(asset->local_diag * 0.65f, 0.5f);
        skin_slots[s] = scene_submit_skin_palette(bone_m, jcnt, jpad);
        if (s == 0u && glutes != nullptr) {
            deform_slot = submit_glute_deform_field(asset, bone_m, jcnt, glutes);
        }
    }

    for (uint32_t pi = 0u; pi < asset->prim_count; ++pi) {
        const GameRigPrim *pr = &asset->prims[pi];
        if (pr->scene_mesh_id == K_SCENE_INVALID_MESH ||
            pr->node_idx < 0 || (uint32_t)pr->node_idx >= ncnt) {
            continue;
        }
        float inst_world[12];
        ecs_mat3x4_mul(char_world, node_m[pr->node_idx], inst_world);
        uint32_t mat_id = (variant == 2u) ? pr->mat_flash
                        : (variant == 1u) ? pr->mat_enemy
                                          : pr->mat_hero;
        if (pr->has_skin && pr->skin_idx >= 0 && pr->skin_idx < 8 && skin_slots[pr->skin_idx] != 0u) {
            scene_submit_instance_pbr_skinned(pr->scene_mesh_id, inst_world, mat_id,
                                              pr->inst_flags | SCENE_INST_FLAG_SKINNED,
                                              entity_id, deform_slot, skin_slots[pr->skin_idx]);
        } else {
            scene_submit_instance_pbr(pr->scene_mesh_id, inst_world, mat_id, pr->inst_flags, entity_id);
        }
    }

    // Submit sculpted PBR Greatsword held directly in DEF-hand.R socket!
    if (asset->hand_r_node >= 0 && (uint32_t)asset->hand_r_node < ncnt &&
        asset->sword_blade_mesh != K_SCENE_INVALID_MESH &&
        asset->sword_hilt_mesh  != K_SCENE_INVALID_MESH) {
        float hand_world[12];
        ecs_mat3x4_mul(char_world, node_m[asset->hand_r_node], hand_world);

        // Grip offset inside right palm (+Y along hand bone -> offset 8 cm into palm, blade extending forward +Z)
        const float grip_pos[3] = { 0.0f, 0.085f, 0.020f };
        const float grip_rot[4] = { 0.08f, 0.0f, 0.0f, 0.9968f };
        const float grip_scl[3] = { 1.0f, 1.0f, 1.0f };
        float grip_m[12], sword_world[12];
        ecs_mat3x4_from_trs(grip_pos, grip_rot, grip_scl, grip_m);
        ecs_mat3x4_mul(hand_world, grip_m, sword_world);

        uint32_t blade_mat = (variant == 1u) ? asset->mat_sword_enemy : asset->mat_sword_hero;
        scene_submit_instance_pbr(asset->sword_blade_mesh, sword_world, blade_mat,
                                  SCENE_INST_FLAG_PBR, entity_id + 500u);
        scene_submit_instance_pbr(asset->sword_hilt_mesh, sword_world, asset->mat_sword_hilt,
                                  SCENE_INST_FLAG_PBR, entity_id + 600u);
    }
}
