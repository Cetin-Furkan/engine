#include "game.h"
#include "ecs/ecs.h"
#include "engine/runtime3d.h"
#include "frame/frame.h"
#include "gltf/gltf.h"
#include "graph/graph.h"
#include "input/pointer.h"
#include "lighting/lighting.h"
#include "post/post.h"
#include "ring/ring.h"
#include "scene/scene.h"
#include "texture/texture.h"
#include "vulkan/bda.h"
#include "vulkan/core.h"
#include "vulkan/pipe.h"
#include <linux/input-event-codes.h>
#include <math.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// Embedded SPIR-V 1.6 shaders scoped to examples/game (build/<mode>/gen_game/)
alignas(uint32_t) static const unsigned char k_sky_vert_spv[] = {
#embed "game_sky.vert.spv"
};
alignas(uint32_t) static const unsigned char k_sky_frag_spv[] = {
#embed "game_sky.frag.spv"
};
alignas(uint32_t) static const unsigned char k_hud_vert_spv[] = {
#embed "game_hud.vert.spv"
};
alignas(uint32_t) static const unsigned char k_hud_frag_spv[] = {
#embed "game_hud.frag.spv"
};

static_assert(sizeof k_sky_vert_spv % 4u == 0u, "game_sky.vert.spv align");
static_assert(sizeof k_sky_frag_spv % 4u == 0u, "game_sky.frag.spv align");
static_assert(sizeof k_hud_vert_spv % 4u == 0u, "game_hud.vert.spv align");
static_assert(sizeof k_hud_frag_spv % 4u == 0u, "game_hud.frag.spv align");

typedef struct GameSkyPush {
    uint32_t width;
    uint32_t height;
    float    zoom;
    float    persp;
    float    qx, qy, qz, qw;
    float    sun_x, sun_y, sun_z, turbidity;
    uint32_t flags;
    float    time_s;
    float    pad1, pad2;
} GameSkyPush;

typedef struct GameHudVert {
    float pos_px[2];
    float uv[2];
    float rgba[4];
} GameHudVert;

typedef struct GameHudPush {
    uint64_t verts_bda;
    uint32_t fb_w;
    uint32_t fb_h;
} GameHudPush;

static_assert(sizeof(GameSkyPush) == 64u, "GameSkyPush must be 64 bytes");
static_assert(sizeof(GameHudVert) == 32u, "GameHudVert must be 32 bytes");
static_assert(sizeof(GameHudPush) == 16u, "GameHudPush must be 16 bytes");

static constexpr float k_pi       = 3.14159265358979323846f;
static constexpr float k_half_pi  = 1.57079632679489661923f;
static constexpr float k_fov_base = 0.5095254494944288f; // tan(27 deg) -> 54 deg cinema vertical FOV

// ------------------------------------------------------------------ state

static VulkanContext   *s_vk             = nullptr;
static Engine3DRuntime  s_rt             = {0};
static VkPipelineLayout s_sky_layout     = VK_NULL_HANDLE;
static VulkanGfxLive    s_sky_pipe       = {0};
static VkPipelineLayout s_hud_layout     = VK_NULL_HANDLE;
static VulkanGfxLive    s_hud_pipe       = {0};

static char             s_char_path[512] = "examples/game/assets/human.glb";
static GameRigAsset     s_rig_asset      = {0};
static GamePlayer       s_player         = {0};
static GameEnemy        s_enemies[GAME_MAX_ENEMIES];

// Cinematic over-the-shoulder third-person camera state
static float            s_cam_yaw        = 0.0f;    // 0 = looking along +Y
static float            s_cam_pitch      = 1.33f;   // Slightly lower heroic horizon angle
static float            s_cam_want_dist  = 405.0f;  // 4.05 m cinematic follow distance
static float            s_cam_cur_dist   = 405.0f;
static float            s_cam_fov_kick   = 0.0f;    // Dynamic sprint/heavy-attack FOV kick
static float            s_cam_trauma     = 0.0f;    // Damped trauma camera shake [0..1]
static float            s_cam_pivot[3]   = { 0.0f, -720.0f, 134.0f };

// Single-source-of-truth per-frame camera snapshot (eliminates sky/scene camera mismatch!)
static float            s_frame_q[4]     = { 0.0f, 0.0f, 0.0f, 1.0f };
static float            s_frame_cam[3]   = { 0.0f, -720.0f, 134.0f };
static float            s_frame_zoom     = 1.0f;
static float            s_frame_persp    = 0.0024f;

static float            s_time_s         = 0.0f;
static float            s_hitstop_s      = 0.0f;
static bool             s_mouse_captured = false;
static bool             s_prev_rmb       = false;
static bool             s_cinema_bars    = false;   // Optional 2.35:1 cinema letterbox (L key)
static uint32_t         s_view_w         = 1280u;
static uint32_t         s_view_h         = 688u;

static EngineBenchAccum s_bench          = {0};

static float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static float wrap_angle(float a) {
    while (a >  k_pi) a -= 2.0f * k_pi;
    while (a < -k_pi) a += 2.0f * k_pi;
    return a;
}

static void sync_golden_atmosphere(void) {
    float elev = 0.27f, azim = 0.62f;
    lighting_get_sun_angles(&elev, &azim);
    // Warm sunlit mist at golden hour, crisper pale-blue aerial haze at high noon
    float warm = clampf(1.0f - (elev - 0.18f) * 1.45f, 0.0f, 1.0f);
    const float fog_rgb[3] = {
        0.52f + 0.56f * warm,
        0.60f + 0.14f * warm,
        0.74f - 0.34f * warm,
    };
    const float density  = 0.00018f + 0.00016f * warm;
    const float scatter  = 0.55f + 0.65f * warm;
    lighting_set_atmosphere_fog(density, 0.0020f, 18.0f, scatter, fog_rgb, 0.64f);
}

static void update_frame_camera(uint32_t width, uint32_t height) {
    // Damped multi-frequency cinema trauma shake
    const float shake = s_cam_trauma * s_cam_trauma;
    const float sh_yaw   = shake * 0.022f * sinf(s_time_s * 47.0f);
    const float sh_pitch = shake * 0.018f * cosf(s_time_s * 59.0f);
    const float sh_z     = shake * 9.5f   * sinf(s_time_s * 73.0f);

    float hp = -(s_cam_pitch + sh_pitch) * 0.5f;
    float hy =  (s_cam_yaw   + sh_yaw)   * 0.5f;
    float qp[4] = { sinf(hp), 0.0f, 0.0f, cosf(hp) };
    float qz[4] = { 0.0f, 0.0f, sinf(hy), cosf(hy) };
    ecs_quat_mul(qp, qz, s_frame_q);
    ecs_quat_norm(s_frame_q);

    // Subtle right-shoulder cinematic framing offset (+26 cm along camera right)
    const float rt_x =  cosf(s_cam_yaw);
    const float rt_y = -sinf(s_cam_yaw);
    float pivot[3] = {
        s_cam_pivot[0] + rt_x * 26.0f,
        s_cam_pivot[1] + rt_y * 26.0f,
        s_cam_pivot[2] + sh_z,
    };

    float q_inv[4];
    ecs_quat_conj(s_frame_q, q_inv);
    float back_axis[3] = { 0.0f, 0.0f, 1.0f };
    float dir_back[3];
    ecs_quat_rotate_vec3(q_inv, back_axis, dir_back);

    float clipped = game_world_camera_clip(pivot, dir_back, s_cam_want_dist);
    if (clipped < s_cam_cur_dist) {
        s_cam_cur_dist = clipped;
    } else {
        s_cam_cur_dist += (clipped - s_cam_cur_dist) * 0.16f;
    }

    float d_cam = fmaxf(s_cam_cur_dist, 48.0f);
    float persp = 1.0f / d_cam;
    float h_f   = (float)(height > 0u ? height : 688u);
    float fov_t = k_fov_base * (1.0f + s_cam_fov_kick);
    float zoom  = (h_f * 0.5f) / (d_cam * fov_t);
    (void)width;

    s_frame_cam[0] = pivot[0];
    s_frame_cam[1] = pivot[1];
    s_frame_cam[2] = pivot[2];
    s_frame_zoom   = zoom;
    s_frame_persp  = persp;
}

// ------------------------------------------------------------------ combat triggers

static void trigger_light_attack(void) {
    if (s_player.roll_t > 0.0f) return;
    if (s_player.attack_kind != 0u) {
        if (s_player.attack_kind == 1u && s_player.attack_t >= s_player.attack_dur * 0.30f) {
            s_player.combo_queued = true;
        }
        return;
    }
    s_player.attack_kind     = 1u;
    s_player.attack_t        = 0.0f;
    s_player.attack_dur      = clampf(game_rig_clip_duration(&s_rig_asset, GAME_CLIP_PUNCH1) * 0.72f, 0.28f, 0.52f);
    s_player.attack_hit_done = false;
    s_player.combo_queued    = false;
    s_player.slash_vis_t     = 0.18f;
    s_player.vel[0] += sinf(s_player.yaw) * 190.0f;
    s_player.vel[1] += cosf(s_player.yaw) * 190.0f;
    game_rig_inst_play(&s_player.rig, GAME_CLIP_PUNCH1, false, 0.06f);
}

static void trigger_heavy_attack(void) {
    if (s_player.roll_t > 0.0f || s_player.attack_kind != 0u) return;
    if (s_player.stamina < 20.0f) return;
    s_player.stamina        -= 20.0f;
    s_player.attack_kind     = 3u;
    s_player.attack_t        = 0.0f;
    s_player.attack_dur      = clampf(game_rig_clip_duration(&s_rig_asset, GAME_CLIP_HEAVY) * 0.78f, 0.44f, 0.72f);
    s_player.attack_hit_done = false;
    s_player.combo_queued    = false;
    s_player.slash_vis_t     = 0.18f;
    s_player.vel[0] += sinf(s_player.yaw) * 260.0f;
    s_player.vel[1] += cosf(s_player.yaw) * 260.0f;
    game_rig_inst_play(&s_player.rig, GAME_CLIP_HEAVY, false, 0.07f);
}

static void trigger_dodge_roll(void) {
    if (s_player.roll_t > 0.0f || !s_player.grounded) return;
    if (s_player.stamina < 24.0f) return;
    s_player.stamina      -= 24.0f;
    s_player.attack_kind   = 0u;
    s_player.combo_queued  = false;
    s_player.roll_dur      = clampf(game_rig_clip_duration(&s_rig_asset, GAME_CLIP_ROLL) * 0.78f, 0.42f, 0.62f);
    s_player.roll_t        = s_player.roll_dur;
    s_player.iframe_t      = 0.38f;

    float in_fwd   = (pointer_key_down(KEY_W) || pointer_key_down(KEY_UP)   ? 1.0f : 0.0f) -
                     (pointer_key_down(KEY_S) || pointer_key_down(KEY_DOWN) ? 1.0f : 0.0f);
    float in_right = (pointer_key_down(KEY_D) || pointer_key_down(KEY_RIGHT) ? 1.0f : 0.0f) -
                     (pointer_key_down(KEY_A) || pointer_key_down(KEY_LEFT)  ? 1.0f : 0.0f);
    float rx = sinf(s_player.yaw);
    float ry = cosf(s_player.yaw);
    if (fabsf(in_fwd) > 0.1f || fabsf(in_right) > 0.1f) {
        float fx = sinf(s_cam_yaw),  fy = cosf(s_cam_yaw);
        float rt = cosf(s_cam_yaw),  ru = -sinf(s_cam_yaw);
        rx = fx * in_fwd + rt * in_right;
        ry = fy * in_fwd + ru * in_right;
        float len = sqrtf(rx * rx + ry * ry);
        if (len > 1.0e-4f) { rx /= len; ry /= len; }
        s_player.yaw = atan2f(rx, ry);
    }
    s_player.roll_dir[0] = rx;
    s_player.roll_dir[1] = ry;
    game_rig_inst_play(&s_player.rig, GAME_CLIP_ROLL, false, 0.06f);
}

// ------------------------------------------------------------------ Render Graph callbacks

typedef struct GamePrepCtx {
    uint32_t width;
    uint32_t height;
} GamePrepCtx;

static GamePrepCtx s_prep_ctx = {0};

static void exec_game_scene_cull(VkCommandBuffer cmd, void *user) {
    const GamePrepCtx *ctx = (const GamePrepCtx *)user;
    if (ctx != nullptr) {
        scene_prepare_draw(cmd, ctx->width, ctx->height);
    }
}

static void exec_game_shadow_map(VkCommandBuffer cmd, void *user) {
    (void)user;
    uint32_t cascades = 0u;
    if (lighting_shadow_begin_atlas(cmd, &cascades)) {
        float light_clip_vp[16];
        for (uint32_t c = 0u; c < cascades; ++c) {
            if (lighting_shadow_bind_cascade(cmd, c, light_clip_vp)) {
                scene_draw_shadow(cmd, light_clip_vp);
            }
        }
        lighting_shadow_end(cmd);
    }
}

// ------------------------------------------------------------------ sky & sleek cinema HUD

static void draw_sky(VkCommandBuffer cmd, uint32_t width, uint32_t height) {
    if (s_vk == nullptr || s_sky_layout == VK_NULL_HANDLE) return;
    if (!vulkan_gfx_bind(s_vk, cmd, &s_sky_pipe)) return;

    vkCmdSetDepthTestEnable(cmd, VK_TRUE);
    vkCmdSetDepthWriteEnable(cmd, VK_FALSE);
    vkCmdSetDepthCompareOp(cmd, VK_COMPARE_OP_EQUAL);

    float elev = 0.27f, azim = 0.62f;
    lighting_get_sun_angles(&elev, &azim);
    float sun[3];
    lighting_sun_dir_from_angles(elev, azim, sun);

    // Sync sky turbidity dynamically with sun elevation (rich golden-hour turbidity at low sun)
    float warm_t = clampf(1.0f - (elev - 0.16f) * 1.35f, 0.0f, 1.0f);
    float turb   = 2.15f + 1.45f * warm_t;

    const bool wide_gamut = lighting_tier_is_wide_gamut() && (lighting_debug_view() == LIGHTING_DEBUG_LIT);
    GameSkyPush push = {
        .width     = width,
        .height    = height,
        .zoom      = s_frame_zoom,
        .persp     = s_frame_persp,
        .qx        = s_frame_q[0], .qy = s_frame_q[1], .qz = s_frame_q[2], .qw = s_frame_q[3],
        .sun_x     = sun[0], .sun_y = sun[1], .sun_z = sun[2],
        .turbidity = turb,
        .flags     = wide_gamut ? 1u : 0u,
        .time_s    = s_time_s,
    };
    vulkan_cmd_push(cmd, s_sky_layout, VK_SHADER_STAGE_FRAGMENT_BIT, sizeof push, &push);
    vkCmdDraw(cmd, 3u, 1u, 0u, 0u);
}

static void hud_push_rect(GameHudVert *verts, uint32_t *n, uint32_t cap,
                          float x, float y, float w, float h,
                          float r, float g, float b, float a, bool glossy) {
    if (*n + 6u > cap || w <= 0.0f || h <= 0.0f) return;
    float u0 = glossy ? 0.0f : -1.0f;
    float u1 = glossy ? 1.0f : -1.0f;
    GameHudVert v0 = { .pos_px = { x,     y     }, .uv = { u0, 0.0f }, .rgba = { r, g, b, a } };
    GameHudVert v1 = { .pos_px = { x + w, y     }, .uv = { u1, 0.0f }, .rgba = { r, g, b, a } };
    GameHudVert v2 = { .pos_px = { x + w, y + h }, .uv = { u1, 1.0f }, .rgba = { r, g, b, a } };
    GameHudVert v3 = { .pos_px = { x,     y + h }, .uv = { u0, 1.0f }, .rgba = { r, g, b, a } };
    verts[(*n)++] = v0; verts[(*n)++] = v1; verts[(*n)++] = v2;
    verts[(*n)++] = v0; verts[(*n)++] = v2; verts[(*n)++] = v3;
}

static void draw_hud(VkCommandBuffer cmd, uint32_t width, uint32_t height) {
    if (s_vk == nullptr || s_hud_layout == VK_NULL_HANDLE || width == 0u || height == 0u) return;
    if (!vulkan_gfx_bind(s_vk, cmd, &s_hud_pipe)) return;

    enum : uint32_t { k_max_hud_verts = 512u };
    GameHudVert verts[k_max_hud_verts];
    uint32_t n = 0u;

    const float wf = (float)width;
    const float hf = (float)height;

    // 1. Optional 2.35:1 Cinema Widescreen Letterbox bars (toggle with L)
    float bar_off_y = 0.0f;
    if (s_cinema_bars) {
        float target_h = wf / 2.35f;
        if (target_h < hf - 12.0f) {
            bar_off_y = (hf - target_h) * 0.5f;
            hud_push_rect(verts, &n, k_max_hud_verts, 0.0f, 0.0f, wf, bar_off_y, 0.01f, 0.01f, 0.015f, 0.96f, false);
            hud_push_rect(verts, &n, k_max_hud_verts, 0.0f, hf - bar_off_y, wf, bar_off_y, 0.01f, 0.01f, 0.015f, 0.96f, false);
        }
    }

    // 2. Crimson hurt border flash when damaged
    if (s_player.hurt_flash_t > 0.0f) {
        float a = clampf(s_player.hurt_flash_t * 0.95f, 0.0f, 0.36f);
        float bw = 16.0f;
        hud_push_rect(verts, &n, k_max_hud_verts, 0.0f, bar_off_y, wf, bw, 0.92f, 0.08f, 0.06f, a, false);
        hud_push_rect(verts, &n, k_max_hud_verts, 0.0f, hf - bar_off_y - bw, wf, bw, 0.92f, 0.08f, 0.06f, a, false);
        hud_push_rect(verts, &n, k_max_hud_verts, 0.0f, bar_off_y + bw, bw, hf - 2.0f * (bar_off_y + bw), 0.92f, 0.08f, 0.06f, a, false);
        hud_push_rect(verts, &n, k_max_hud_verts, wf - bw, bar_off_y + bw, bw, hf - 2.0f * (bar_off_y + bw), 0.92f, 0.08f, 0.06f, a, false);
    }

    // 3. Sleek dark-glass Player HP & Stamina card with burnished gold hairline trim
    const float pad_x  = 28.0f;
    const float base_y = hf - bar_off_y - 68.0f;
    const float bar_w  = 264.0f;

    // Outer glass backdrop + gold top hairline accent
    hud_push_rect(verts, &n, k_max_hud_verts, pad_x - 10.0f, base_y - 12.0f, bar_w + 20.0f, 54.0f,
                  0.025f, 0.028f, 0.036f, 0.72f, true);
    hud_push_rect(verts, &n, k_max_hud_verts, pad_x - 10.0f, base_y - 12.0f, bar_w + 20.0f, 1.5f,
                  0.82f, 0.64f, 0.30f, 0.85f, false);

    // Health bar (emerald-jade -> amber -> crimson with low-HP pulse)
    float hp_f = clampf(s_player.hp / fmaxf(s_player.max_hp, 1.0f), 0.0f, 1.0f);
    hud_push_rect(verts, &n, k_max_hud_verts, pad_x, base_y, bar_w, 14.0f, 0.08f, 0.09f, 0.12f, 0.92f, false);
    float hr = (hp_f > 0.45f) ? 0.16f : 0.94f;
    float hg = (hp_f > 0.45f) ? 0.78f : (hp_f > 0.22f ? 0.56f : 0.15f);
    float hb = (hp_f > 0.45f) ? 0.48f : 0.12f;
    hud_push_rect(verts, &n, k_max_hud_verts, pad_x + 2.0f, base_y + 2.0f, (bar_w - 4.0f) * hp_f, 10.0f,
                  hr, hg, hb, 0.96f, true);

    // Stamina bar (warm antique gold)
    float st_f = clampf(s_player.stamina / fmaxf(s_player.max_stamina, 1.0f), 0.0f, 1.0f);
    hud_push_rect(verts, &n, k_max_hud_verts, pad_x, base_y + 20.0f, bar_w, 9.0f, 0.08f, 0.09f, 0.12f, 0.92f, false);
    hud_push_rect(verts, &n, k_max_hud_verts, pad_x + 2.0f, base_y + 22.0f, (bar_w - 4.0f) * st_f, 5.0f,
                  0.94f, 0.72f, 0.24f, 0.95f, true);

    // 4. Kill counter emblems (top-left burnished amber gems, up to 12)
    uint32_t show_kills = s_player.kills < 12u ? s_player.kills : 12u;
    for (uint32_t k = 0u; k < show_kills; ++k) {
        float kx = pad_x + (float)k * 16.0f;
        hud_push_rect(verts, &n, k_max_hud_verts, kx, bar_off_y + 22.0f, 10.0f, 10.0f,
                      0.96f, 0.66f, 0.20f, 0.94f, true);
    }

    // 5. Active combo streak pips above HP card
    if (s_player.combo_hits > 0u && s_player.combo_decay_t > 0.0f) {
        uint32_t cpips = s_player.combo_hits < 12u ? s_player.combo_hits : 12u;
        for (uint32_t c = 0u; c < cpips; ++c) {
            float cx = pad_x + (float)c * 14.0f;
            hud_push_rect(verts, &n, k_max_hud_verts, cx, base_y - 24.0f, 10.0f, 6.0f,
                          0.34f, 0.88f, 1.0f, 0.94f, true);
        }
    }

    // 6. Refined minimal crosshair dot when captured, or golden capture prompt pill when free
    if (s_mouse_captured) {
        float cx = wf * 0.5f;
        float cy = hf * 0.5f;
        hud_push_rect(verts, &n, k_max_hud_verts, cx - 1.5f, cy - 1.5f, 3.0f, 3.0f, 1.0f, 0.96f, 0.88f, 0.68f, false);
    } else {
        float pw = 160.0f;
        float pulse = 0.48f + 0.30f * sinf(s_time_s * 3.8f);
        hud_push_rect(verts, &n, k_max_hud_verts, wf * 0.5f - pw * 0.5f, hf - bar_off_y - 22.0f, pw, 3.0f,
                      0.88f, 0.68f, 0.32f, pulse, true);
    }

    if (n == 0u) return;

    BdaSlice slice = bda_alloc_transient(s_vk, (VkDeviceSize)n * sizeof(GameHudVert), 16u);
    if (slice.cpu == nullptr || slice.gpu == 0ull) return;
    memcpy(slice.cpu, verts, (size_t)n * sizeof(GameHudVert));

    GameHudPush push = {
        .verts_bda = slice.gpu,
        .fb_w      = width,
        .fb_h      = height,
    };
    vulkan_cmd_push(cmd, s_hud_layout, VK_SHADER_STAGE_VERTEX_BIT, sizeof push, &push);
    vkCmdDraw(cmd, n, 1u, 0u, 0u);
}

// ------------------------------------------------------------------ EngineApp hooks

static int game_configure(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printf("Usage: %s [--character=<path.glb|.gltf|.blend>] [--bench=<frames>]\n"
                   "Controls:\n"
                   "  Click Window   Capture mouse for 360-deg third-person look (Esc releases; 2nd Esc / Q quits)\n"
                   "  W A S D        Move character relative to camera\n"
                   "  Shift          Sprint\n"
                   "  Space          Jump (land on platforms)\n"
                   "  Left Click     2-Hit Sword Combo\n"
                   "  Right Click/E  Heavy Greatsword Cleave\n"
                   "  Ctrl / C       Dodge Roll (with brief invulnerability)\n"
                   "  Mouse Wheel    Zoom third-person camera\n"
                   "  L              Toggle 2.35:1 Cinema Widescreen Letterbox\n"
                   "  R              Reset player & respawn enemies\n"
                   "  1/2/3 / ' / H / Y / F12  Quality Tiers / Sky Presets / GI / VisBuf / GPU Debug Views\n",
                   argv[0]);
            fflush(stdout);
            return 1;
        }
        if (strncmp(argv[i], "--character=", 12) == 0) {
            snprintf(s_char_path, sizeof s_char_path, "%s", argv[i] + 12);
        } else if (strcmp(argv[i], "-c") == 0 && i + 1 < argc) {
            snprintf(s_char_path, sizeof s_char_path, "%s", argv[++i]);
        } else if (strncmp(argv[i], "--bench=", 8) == 0) {
            unsigned long v = strtoul(argv[i] + 8, nullptr, 10);
            if (v >= 10ul && v <= 10000ul) {
                engine_bench_init(&s_bench, (uint32_t)v, 10u);
            }
        }
    }
    return 0;
}

static int game_init(VulkanContext *vk, RingCqeFn forward_cqe, void *forward_user) {
    (void)forward_cqe;
    (void)forward_user;
    if (vk == nullptr || vk->device == VK_NULL_HANDLE) return -1;
    s_vk = vk;

    if (engine_3d_init(&s_rt, vk, ENGINE_3D_STANDARD) != 0) return -1;

    VkPushConstantRange sky_pr = {
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset     = 0u,
        .size       = sizeof(GameSkyPush),
    };
    VkPipelineLayoutCreateInfo sky_lci = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1u,
        .pPushConstantRanges    = &sky_pr,
    };
    if (vkCreatePipelineLayout(vk->device, &sky_lci, nullptr, &s_sky_layout) != VK_SUCCESS) {
        engine_3d_shutdown(&s_rt, vk);
        return -1;
    }
    VulkanGfxPipe sky_p = {
        .vert          = k_sky_vert_spv,
        .vert_bytes    = sizeof k_sky_vert_spv,
        .frag          = k_sky_frag_spv,
        .frag_bytes    = sizeof k_sky_frag_spv,
        .layout        = s_sky_layout,
        .depth_format  = engine_3d_depth_format(&s_rt),
        .samples       = engine_3d_samples(&s_rt),
        .cull          = VK_CULL_MODE_NONE,
        .depth_test    = VK_TRUE,
        .depth_write   = VK_FALSE,
        .depth_compare = VK_COMPARE_OP_EQUAL,
        .blend         = VK_FALSE,
    };
    vulkan_gfx_arm(&s_sky_pipe, &sky_p, engine_3d_hdr_format(&s_rt), nullptr);

    VkPushConstantRange hud_pr = {
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
        .offset     = 0u,
        .size       = sizeof(GameHudPush),
    };
    VkPipelineLayoutCreateInfo hud_lci = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1u,
        .pPushConstantRanges    = &hud_pr,
    };
    if (vkCreatePipelineLayout(vk->device, &hud_lci, nullptr, &s_hud_layout) != VK_SUCCESS) {
        vulkan_gfx_disarm(vk, &s_sky_pipe);
        vkDestroyPipelineLayout(vk->device, s_sky_layout, nullptr);
        s_sky_layout = VK_NULL_HANDLE;
        engine_3d_shutdown(&s_rt, vk);
        return -1;
    }
    VulkanGfxPipe hud_p = {
        .vert          = k_hud_vert_spv,
        .vert_bytes    = sizeof k_hud_vert_spv,
        .frag          = k_hud_frag_spv,
        .frag_bytes    = sizeof k_hud_frag_spv,
        .layout        = s_hud_layout,
        .depth_format  = VK_FORMAT_UNDEFINED,
        .samples       = VK_SAMPLE_COUNT_1_BIT,
        .cull          = VK_CULL_MODE_NONE,
        .depth_test    = VK_FALSE,
        .depth_write   = VK_FALSE,
        .depth_compare = VK_COMPARE_OP_ALWAYS,
        .blend         = VK_TRUE,
    };
    vulkan_gfx_arm(&s_hud_pipe, &hud_p, VK_FORMAT_B8G8R8A8_SRGB, nullptr);

    // Default to Tier 3 CINEMA (Bounded-VNDF SSR + 32b SSILVB/HRC GI + PCSS + AgX Cinema Filmic Grade)
    lighting_set_tier(LIGHTING_TIER_CINEMA);
    // Dramatic raking Golden-Hour sun (~15.5 deg elevation, warm sunlit courtyard rim light!)
    lighting_set_sun_angles(0.27f, 0.62f);
    sync_golden_atmosphere();
    return 0;
}

static int game_load(void) {
    if (game_world_init() != 0) {
        fprintf(stderr, "[Game Error] Arena initialization failed\n");
        return -1;
    }
    if (game_rig_load(s_char_path, &s_rig_asset) != 0) {
        fprintf(stderr, "[Game Error] Character load failed ('%s')\n", s_char_path);
        return -1;
    }
    game_world_reset_entities(&s_player, s_enemies);
    s_cam_yaw       = 0.0f;
    s_cam_pitch     = 1.33f;
    s_cam_want_dist = 405.0f;
    s_cam_cur_dist  = 405.0f;
    s_cam_fov_kick  = 0.0f;
    s_cam_trauma    = 0.0f;
    s_cam_pivot[0]  = s_player.pos[0];
    s_cam_pivot[1]  = s_player.pos[1];
    s_cam_pivot[2]  = s_player.pos[2] + 134.0f;
    return 0;
}

static int game_create_targets(VulkanContext *vk, EngineTargets *targets,
                               uint32_t width, uint32_t height) {
    return engine_3d_create_targets(&s_rt, vk, targets, width, height);
}

static void game_destroy_targets(VulkanContext *vk, EngineTargets *targets) {
    engine_3d_destroy_targets(&s_rt, vk, targets);
}

static void game_shutdown(VulkanContext *vk) {
    VulkanContext *ctx = vk != nullptr ? vk : s_vk;
    s_mouse_captured = false;
    game_rig_free(&s_rig_asset);
    game_world_shutdown();

    vulkan_gfx_disarm(ctx, &s_hud_pipe);
    vulkan_gfx_disarm(ctx, &s_sky_pipe);
    if (ctx != nullptr && ctx->device != VK_NULL_HANDLE) {
        if (s_hud_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(ctx->device, s_hud_layout, nullptr);
        if (s_sky_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(ctx->device, s_sky_layout, nullptr);
    }
    s_hud_layout = VK_NULL_HANDLE;
    s_sky_layout = VK_NULL_HANDLE;

    engine_3d_shutdown(&s_rt, ctx);
    s_vk = nullptr;
}

static void game_claim_frame(VkSemaphore acquire, uint64_t signal_point) {
    engine_3d_claim_frame(&s_rt, acquire, signal_point);
}

static void game_release_frame(uint64_t signal_point) {
    engine_3d_abort_frame(&s_rt, signal_point);
}

static void game_prepare_draw(VkCommandBuffer cmd, VkImage depth_image) {
    uint32_t w = s_view_w;
    uint32_t h = s_view_h;
    (void)engine_3d_find_target_size(&s_rt, depth_image, &w, &h);
    s_view_w = w;
    s_view_h = h;

    RgGraph *rg = engine_3d_begin_graph(&s_rt);

    texture_flush_uploads(cmd);

    // Compute camera ONCE per frame -> sky, shadows, GI, SSR, opaque & translucent match identically!
    update_frame_camera(w, h);
    sync_golden_atmosphere();

    LightingCameraParams lcam = {
        .qx = s_frame_q[0], .qy = s_frame_q[1], .qz = s_frame_q[2], .qw = s_frame_q[3],
        .cam_x = s_frame_cam[0], .cam_y = s_frame_cam[1], .cam_z = s_frame_cam[2],
        .zoom = s_frame_zoom, .persp = s_frame_persp,
    };
    lighting_begin_frame(w, h, &lcam);
    const float g_alb[3] = { 0.30f, 0.28f, 0.25f };
    lighting_set_ground_plane(true, 0.0f, g_alb);

    SceneViewParams sv = {
        .materials_bda = lighting_env_bda(),
        .mat_index     = 0u,
        .persp         = s_frame_persp,
        .qx = s_frame_q[0], .qy = s_frame_q[1], .qz = s_frame_q[2], .qw = s_frame_q[3],
        .cam_x = s_frame_cam[0], .cam_y = s_frame_cam[1], .cam_z = s_frame_cam[2],
        .zoom = s_frame_zoom,
    };
    scene_begin_frame(w, h, &sv);
    game_world_submit_render(&s_player, s_enemies, &s_rig_asset, s_cam_yaw, s_time_s);
    (void)engine_3d_sync_ecs(&s_rt, game_world_ecs(), true);

    s_prep_ctx = (GamePrepCtx){ .width = w, .height = h };
    rg_add_pass(rg, "SceneCull", RG_PASS_COMPUTE, nullptr, 0u, exec_game_scene_cull, &s_prep_ctx);
    rg_add_pass(rg, "ShadowMap", RG_PASS_SHADOW,  nullptr, 0u, exec_game_shadow_map, &s_prep_ctx);
    rg_flush(rg, cmd);

    lighting_prepare(rg, w, h);
    rg_flush(rg, cmd);
}

static void game_draw(VkCommandBuffer cmd, uint32_t width, uint32_t height, bool live) {
    (void)live;
    engine_3d_begin_scene_pass(&s_rt, cmd);
    scene_draw_opaque(cmd, width, height);
    draw_sky(cmd, width, height);
    scene_draw_translucent(cmd, width, height);
    engine_3d_end_scene_pass(&s_rt, cmd);
}

static void game_post_process(VkCommandBuffer cmd, uint32_t slot_index,
                              VkImage hdr_image, VkImageView hdr_view,
                              VkImage swap_image, VkImageView swap_view, VkFormat swap_format,
                              uint32_t width, uint32_t height,
                              bool unified_internal, bool unified_swap) {
    const bool hdr_active = (lighting_debug_view() == LIGHTING_DEBUG_LIT);
    engine_3d_post_process(&s_rt, cmd, slot_index,
                           hdr_image, hdr_view,
                           swap_image, swap_view, swap_format,
                           width, height,
                           unified_internal, unified_swap, hdr_active);
}

static void game_draw_overlay(VkCommandBuffer cmd, uint32_t width, uint32_t height,
                              VkFormat format, VkFormat depth_format,
                              VkSampleCountFlagBits samples, uint32_t frame_ms,
                              bool have_stamp, uint64_t modifier) {
    (void)format; (void)depth_format; (void)samples; (void)frame_ms; (void)have_stamp; (void)modifier;
    draw_hud(cmd, width, height);

    if (s_bench.target_frames > 0u && !s_bench.done) {
        uint64_t comp_ns = 0u, rend_ns = 0u, tot_ns = 0u, seq = 0u;
        frame_gpu_raw_ns(&comp_ns, &rend_ns, &tot_ns, &seq);
        uint64_t now_ns = ring_mono_ns();
        if (engine_bench_tick(&s_bench, now_ns, comp_ns, rend_ns, tot_ns, seq)) {
            EngineBenchSummary bs = {0};
            engine_bench_summary(&s_bench, now_ns, &bs);
            RgProfileSnapshot prof = {0};
            rg_get_profile(&prof);
            LightingBenchStats lstat = {0};
            lighting_get_stats(&lstat);
            printf("[GameBench] res=%ux%u msaa=%ux visbuf=%u tier=%u ssr=%u frames=%u samples=%u "
                   "gpu_ms(avg=%.2f,min=%.2f,max=%.2f) rg_us=%u rss_mib=%.2f\n",
                   width, height, (uint32_t)engine_3d_samples(&s_rt),
                   scene_visbuf_active() ? 1u : 0u,
                   (uint32_t)lstat.active_tier + 1u,
                   lstat.ssr_active ? 1u : 0u,
                   bs.frames, bs.samples,
                   bs.avg_tot_us / 1000.0, bs.min_tot_us / 1000.0, bs.max_tot_us / 1000.0,
                   prof.total_us, (double)bs.rss_kib / 1024.0);
            fflush(stdout);
            (void)kill(getpid(), SIGTERM);
        }
    }
}

// ------------------------------------------------------------------ simulation & controls

static bool game_advance(uint32_t time_ms, const FrameStep *step) {
    (void)time_ms;
    float dt_s = (step != nullptr && step->sim_dt_ms > 0u)
        ? clampf((float)step->sim_dt_ms * 0.001f, 0.001f, 0.050f)
        : 0.008f;
    s_time_s += dt_s;

    if (s_cam_trauma > 0.0f) {
        s_cam_trauma = fmaxf(s_cam_trauma - 2.4f * dt_s, 0.0f);
    }
    game_world_step_vfx(dt_s);

    bool rmb_now = (pointer_buttons() & ENG_BUTTON_RIGHT) != 0u;
    if (s_mouse_captured && rmb_now && !s_prev_rmb) {
        trigger_heavy_attack();
    }
    s_prev_rmb = rmb_now;

    if (s_hitstop_s > 0.0f) {
        s_hitstop_s = fmaxf(s_hitstop_s - dt_s, 0.0f);
        return true;
    }

    if (s_player.iframe_t > 0.0f)     s_player.iframe_t     = fmaxf(s_player.iframe_t - dt_s, 0.0f);
    if (s_player.hurt_flash_t > 0.0f) s_player.hurt_flash_t = fmaxf(s_player.hurt_flash_t - dt_s, 0.0f);
    if (s_player.slash_vis_t > 0.0f)  s_player.slash_vis_t  = fmaxf(s_player.slash_vis_t - dt_s, 0.0f);
    if (s_player.land_t > 0.0f)       s_player.land_t       = fmaxf(s_player.land_t - dt_s, 0.0f);
    if (s_player.jump_buf_t > 0.0f)   s_player.jump_buf_t   = fmaxf(s_player.jump_buf_t - dt_s, 0.0f);
    if (s_player.combo_decay_t > 0.0f) {
        s_player.combo_decay_t -= dt_s;
        if (s_player.combo_decay_t <= 0.0f) {
            s_player.combo_decay_t = 0.0f;
            s_player.combo_hits    = 0u;
        }
    }

    float in_fwd   = (pointer_key_down(KEY_W) || pointer_key_down(KEY_UP)    ? 1.0f : 0.0f) -
                     (pointer_key_down(KEY_S) || pointer_key_down(KEY_DOWN)  ? 1.0f : 0.0f);
    float in_right = (pointer_key_down(KEY_D) || pointer_key_down(KEY_RIGHT) ? 1.0f : 0.0f) -
                     (pointer_key_down(KEY_A) || pointer_key_down(KEY_LEFT)  ? 1.0f : 0.0f);
    bool  want_sprint = pointer_key_down(KEY_LEFTSHIFT) || pointer_key_down(KEY_RIGHTSHIFT);

    if (s_bench.target_frames > 0u) {
        in_fwd      = 1.0f;
        s_cam_yaw   = wrap_angle(s_cam_yaw + 0.55f * dt_s);
        want_sprint = (fmodf(s_time_s, 3.0f) > 1.5f);
    }

    float move_x = 0.0f, move_y = 0.0f;
    float in_mag = sqrtf(in_fwd * in_fwd + in_right * in_right);
    if (in_mag > 1.0e-3f) {
        in_fwd   /= in_mag;
        in_right /= in_mag;
        move_x = sinf(s_cam_yaw) * in_fwd + cosf(s_cam_yaw) * in_right;
        move_y = cosf(s_cam_yaw) * in_fwd - sinf(s_cam_yaw) * in_right;
    }

    bool sprinting = want_sprint && in_mag > 0.1f && s_player.stamina > 2.0f &&
                     s_player.attack_kind == 0u && s_player.roll_t <= 0.0f;
    if (sprinting) {
        s_player.stamina = fmaxf(s_player.stamina - 22.0f * dt_s, 0.0f);
    } else if (s_player.attack_kind == 0u && s_player.roll_t <= 0.0f) {
        s_player.stamina = fminf(s_player.stamina + 30.0f * dt_s, s_player.max_stamina);
    }

    // Smooth dynamic FOV kick on sprint or heavy sword cleave
    float want_fov_kick = sprinting ? 0.11f : ((s_player.attack_kind == 3u) ? 0.07f : 0.0f);
    s_cam_fov_kick += (want_fov_kick - s_cam_fov_kick) * (1.0f - expf(-8.0f * dt_s));

    if (s_player.roll_t > 0.0f) {
        s_player.roll_t -= dt_s;
        float rspd = 560.0f * (0.45f + 0.55f * clampf(s_player.roll_t / fmaxf(s_player.roll_dur, 0.1f), 0.0f, 1.0f));
        s_player.vel[0] = s_player.roll_dir[0] * rspd;
        s_player.vel[1] = s_player.roll_dir[1] * rspd;
        if (s_player.roll_t <= 0.0f) s_player.roll_t = 0.0f;
    } else if (s_player.attack_kind != 0u) {
        s_player.attack_t += dt_s;
        s_player.vel[0] *= expf(-10.0f * dt_s);
        s_player.vel[1] *= expf(-10.0f * dt_s);
        if (in_mag > 0.1f) {
            float target_yaw = atan2f(move_x, move_y);
            s_player.yaw = wrap_angle(s_player.yaw + clampf(wrap_angle(target_yaw - s_player.yaw), -6.0f * dt_s, 6.0f * dt_s));
        }
        game_world_check_player_attack(&s_player, s_enemies, &s_hitstop_s, &s_cam_trauma);
        if (s_player.attack_t >= s_player.attack_dur) {
            if (s_player.combo_queued && s_player.attack_kind == 1u) {
                s_player.attack_kind     = 2u;
                s_player.attack_t        = 0.0f;
                s_player.attack_dur      = clampf(game_rig_clip_duration(&s_rig_asset, GAME_CLIP_PUNCH2) * 0.72f, 0.30f, 0.55f);
                s_player.attack_hit_done = false;
                s_player.combo_queued    = false;
                s_player.slash_vis_t     = 0.18f;
                s_player.vel[0] += sinf(s_player.yaw) * 230.0f;
                s_player.vel[1] += cosf(s_player.yaw) * 230.0f;
                game_rig_inst_play(&s_player.rig, GAME_CLIP_PUNCH2, false, 0.06f);
            } else {
                s_player.attack_kind  = 0u;
                s_player.combo_queued = false;
            }
        }
    } else {
        float max_spd = sprinting ? 640.0f : 380.0f;
        float accel   = s_player.grounded ? 16.0f : 5.5f;
        float tx = move_x * max_spd;
        float ty = move_y * max_spd;
        float blend = fminf(accel * dt_s, 1.0f);
        s_player.vel[0] += (tx - s_player.vel[0]) * blend;
        s_player.vel[1] += (ty - s_player.vel[1]) * blend;

        if (in_mag > 0.1f) {
            float target_yaw = atan2f(move_x, move_y);
            float diff = wrap_angle(target_yaw - s_player.yaw);
            s_player.yaw = wrap_angle(s_player.yaw + clampf(diff, -14.0f * dt_s, 14.0f * dt_s));
        }
    }

    if (s_player.grounded) {
        s_player.coyote_t = 0.12f;
    } else {
        s_player.coyote_t = fmaxf(s_player.coyote_t - dt_s, 0.0f);
    }
    if (s_player.jump_buf_t > 0.0f && s_player.coyote_t > 0.0f && s_player.roll_t <= 0.0f) {
        s_player.vel[2]      = 650.0f;
        s_player.grounded    = false;
        s_player.coyote_t    = 0.0f;
        s_player.jump_buf_t  = 0.0f;
        s_player.attack_kind = 0u;
        game_rig_inst_play(&s_player.rig, GAME_CLIP_JUMP_START, false, 0.06f);
    }

    bool was_grounded = s_player.grounded;
    float pre_vz = s_player.vel[2];
    game_world_move_capsule(s_player.pos, s_player.vel, 34.0f, 178.0f, dt_s, &s_player.grounded);
    if (!was_grounded && s_player.grounded) {
        s_player.land_t = 0.18f;
        // Subtle landing camera impact feel
        if (pre_vz < -420.0f) {
            s_cam_trauma = fminf(s_cam_trauma + 0.18f, 1.0f);
        }
    }

    // Select & advance smooth blended locomotion / airborne animation state (fixes JUMP_LAND freeze!)
    float anim_speed = 1.0f;
    if (s_player.roll_t > 0.0f) {
        anim_speed = 1.28f;
    } else if (s_player.attack_kind != 0u) {
        anim_speed = 1.35f;
    } else if (!s_player.grounded) {
        if (s_player.vel[2] < 160.0f) {
            game_rig_inst_play(&s_player.rig, GAME_CLIP_JUMP_LOOP, true, 0.12f);
        }
    } else {
        float hspd = sqrtf(s_player.vel[0] * s_player.vel[0] + s_player.vel[1] * s_player.vel[1]);
        if (s_player.land_t > 0.0f && hspd < 120.0f) {
            if (s_player.rig.curr_clip != GAME_CLIP_JUMP_LAND) {
                game_rig_inst_play(&s_player.rig, GAME_CLIP_JUMP_LAND, false, 0.06f);
            }
        } else if (hspd > 490.0f) {
            game_rig_inst_play(&s_player.rig, GAME_CLIP_SPRINT, true, 0.14f);
            anim_speed = hspd / 590.0f;
        } else if (hspd > 130.0f) {
            game_rig_inst_play(&s_player.rig, GAME_CLIP_JOG, true, 0.14f);
            anim_speed = clampf(hspd / 350.0f, 0.75f, 1.35f);
        } else if (hspd > 28.0f) {
            game_rig_inst_play(&s_player.rig, GAME_CLIP_WALK, true, 0.14f);
        } else {
            game_rig_inst_play(&s_player.rig, GAME_CLIP_IDLE, true, 0.18f);
        }
    }
    game_rig_inst_advance(&s_rig_asset, &s_player.rig, dt_s, anim_speed);
    game_rig_step_glutes(&s_rig_asset, &s_player.rig, s_player.pos, s_player.yaw,
                         dt_s, pointer_key_down(KEY_B), &s_player.glutes);

    game_world_step_enemies(&s_player, s_enemies, &s_rig_asset, dt_s, &s_hitstop_s, &s_cam_trauma);
    game_world_resolve_player_enemies(&s_player, s_enemies);

    // Smooth camera pivot follow (chest height + subtle velocity look-ahead)
    float tgt[3] = {
        s_player.pos[0] + clampf(s_player.vel[0] * 0.06f, -35.0f, 35.0f),
        s_player.pos[1] + clampf(s_player.vel[1] * 0.06f, -35.0f, 35.0f),
        s_player.pos[2] + 134.0f,
    };
    float cam_a = 1.0f - expf(-16.0f * dt_s);
    s_cam_pivot[0] += (tgt[0] - s_cam_pivot[0]) * cam_a;
    s_cam_pivot[1] += (tgt[1] - s_cam_pivot[1]) * cam_a;
    s_cam_pivot[2] += (tgt[2] - s_cam_pivot[2]) * cam_a;
    return true;
}

static bool game_busy(void) {
    return true;
}

static bool game_click(float origin_x, float origin_y) {
    (void)origin_x;
    (void)origin_y;
    if (!s_mouse_captured) {
        s_mouse_captured = true;
        return true;
    }
    trigger_light_attack();
    return true;
}

static bool game_drag(float dx, float dy, uint32_t buttons) {
    if (!s_mouse_captured && (buttons & ENG_BUTTON_RIGHT) == 0u) return false;
    const float sens = 0.0028f;
    s_cam_yaw   = wrap_angle(s_cam_yaw + dx * sens);
    s_cam_pitch = clampf(s_cam_pitch - dy * sens, 0.36f, k_half_pi + 0.34f);
    return true;
}

static bool game_scroll(float steps) {
    s_cam_want_dist = clampf(s_cam_want_dist - steps * 38.0f, 200.0f, 760.0f);
    return true;
}

static bool game_key(uint32_t key, EngineKeyContext *ctx) {
    if (key == KEY_ESC) {
        if (s_mouse_captured) {
            s_mouse_captured = false;
            return true;
        }
        engine_request_quit(ctx, "quit key");
        return false;
    }
    if (key == KEY_Q) {
        s_mouse_captured = false;
        engine_request_quit(ctx, "quit key");
        return false;
    }
    if (key == KEY_SPACE) { s_player.jump_buf_t = 0.14f; return true; }
    if (key == KEY_C || key == KEY_LEFTCTRL) { trigger_dodge_roll(); return true; }
    if (key == KEY_E) { trigger_heavy_attack(); return true; }
    if (key == KEY_F) { trigger_light_attack(); return true; }
    if (key == KEY_L) {
        s_cinema_bars = !s_cinema_bars;
        printf("[Game] Cinema 2.35:1 Letterbox: %s\n", s_cinema_bars ? "ON" : "OFF");
        fflush(stdout);
        return true;
    }
    if (key == KEY_G) {
        s_player.glutes.debug_heat = !s_player.glutes.debug_heat;
        printf("[Game] Soft-Tissue Compliance Heatmap: %s\n",
               s_player.glutes.debug_heat ? "ON" : "OFF");
        fflush(stdout);
        return true;
    }
    if (key == KEY_R) {
        game_world_reset_entities(&s_player, s_enemies);
        s_cam_yaw    = 0.0f;
        s_cam_pitch  = 1.33f;
        s_cam_trauma = 0.0f;
        return true;
    }
    if (key == KEY_Y) {
        bool vb = scene_toggle_visbuf();
        printf("[Game] Visibility Buffer: %s\n", vb ? "ON (R32_UINT)" : "OFF (Hardware MSAA)");
        fflush(stdout);
        return true;
    }
    if (key == KEY_H) {
        bool gi = lighting_toggle_gi();
        printf("[Game] Hi-Z Real-Geometry GI: %s\n", gi ? "ON" : "OFF");
        fflush(stdout);
        return true;
    }
    if (key == KEY_APOSTROPHE) {
        lighting_cycle_sky_preset();
        sync_golden_atmosphere();
        return true;
    }
    if (key == KEY_1 || key == KEY_2 || key == KEY_3) {
        LightingRenderTier t = (key == KEY_1) ? LIGHTING_TIER_FAST
                             : (key == KEY_2) ? LIGHTING_TIER_REALISTIC
                                              : LIGHTING_TIER_CINEMA;
        lighting_set_tier(t);
        printf("[Game] Render Tier: %s\n", lighting_tier_name(t));
        fflush(stdout);
        return true;
    }
    if (key == KEY_GRAVE) { (void)lighting_cycle_tier(); return true; }
    if (key == KEY_9)     { (void)post_toggle_bloom(); return true; }
    if (key == KEY_F12) {
        bool shift = pointer_key_down(KEY_LEFTSHIFT) || pointer_key_down(KEY_RIGHTSHIFT);
        LightingDebugView v = lighting_cycle_debug_view(shift);
        printf("[Game] Debug View: %s\n", lighting_debug_view_name(v));
        fflush(stdout);
        return true;
    }
    return false;
}

static uint8_t game_route_key(uint32_t evdev_key) {
    switch (evdev_key) {
        case KEY_W: case KEY_A: case KEY_S: case KEY_D:
        case KEY_UP: case KEY_DOWN: case KEY_LEFT: case KEY_RIGHT:
        case KEY_LEFTSHIFT: case KEY_RIGHTSHIFT: case KEY_B:
            return ENGINE_KEY_HOLD;
        case KEY_SPACE: case KEY_C: case KEY_LEFTCTRL:
        case KEY_E: case KEY_F: case KEY_G: case KEY_L: case KEY_R:
        case KEY_ESC: case KEY_Q:
        case KEY_Y: case KEY_H: case KEY_APOSTROPHE: case KEY_9: case KEY_F12:
        case KEY_1: case KEY_2: case KEY_3: case KEY_GRAVE:
            return ENGINE_KEY_TAP;
        default:
            return ENGINE_KEY_IGNORE;
    }
}

static bool game_mouse_capture(void) {
    return s_mouse_captured;
}

static const EngineApp s_game_app = {
    .help            = "Click window to lock mouse (Esc releases, 2nd Esc/Q quits). "
                       "WASD move, Shift sprint, Space jump, LMB 2-hit sword combo, RMB/E heavy cleave, C/Ctrl roll, Wheel zoom, L Cinema Bars, R reset, 1/2/3 Tiers, ' Sky.",
    .configure       = game_configure,
    .init            = game_init,
    .shutdown        = game_shutdown,
    .load            = game_load,
    .create_targets  = game_create_targets,
    .destroy_targets = game_destroy_targets,
    .prepare_draw    = game_prepare_draw,
    .claim_frame     = game_claim_frame,
    .draw            = game_draw,
    .post_process    = game_post_process,
    .draw_overlay    = game_draw_overlay,
    .release_frame   = game_release_frame,
    .advance         = game_advance,
    .busy            = game_busy,
    .click           = game_click,
    .drag            = game_drag,
    .scroll          = game_scroll,
    .key             = game_key,
    .route_key       = game_route_key,
    .mouse_capture   = game_mouse_capture,
};

const EngineApp *engine_app(void) {
    return &s_game_app;
}
