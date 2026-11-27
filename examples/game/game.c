#include "game.h"
#include "chrome/gpu.h"
#include "ecs/ecs.h"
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
} GameSkyPush;

typedef struct GameHudVert {
    float pos_px[2];
    float pad[2];
    float rgba[4];
} GameHudVert;

typedef struct GameHudPush {
    uint64_t verts_bda;
    uint32_t fb_w;
    uint32_t fb_h;
} GameHudPush;

static_assert(sizeof(GameSkyPush) == 48u, "GameSkyPush must be 48 bytes");
static_assert(sizeof(GameHudVert) == 32u, "GameHudVert must be 32 bytes");
static_assert(sizeof(GameHudPush) == 16u, "GameHudPush must be 16 bytes");

static constexpr float k_pi       = 3.14159265358979323846f;
static constexpr float k_half_pi  = 1.57079632679489661923f;
static constexpr float k_fov_tan  = 0.5317094316614788f; // tan(28 deg) -> 56 deg vertical FOV

// ------------------------------------------------------------------ state

static VulkanContext   *s_vk             = nullptr;
static VkPipelineLayout s_sky_layout     = VK_NULL_HANDLE;
static VulkanGfxLive    s_sky_pipe       = {0};
static VkPipelineLayout s_hud_layout     = VK_NULL_HANDLE;
static VulkanGfxLive    s_hud_pipe       = {0};

static RgGraph          s_rg             = {0};
static uint32_t         s_rg_slot        = 0u;
static bool             s_rg_open        = false;
static uint64_t         s_post_last_ns   = 0u;

static char             s_char_path[512] = "examples/game/assets/human.glb";
static GameRigAsset     s_rig_asset      = {0};
static GamePlayer       s_player         = {0};
static GameEnemy        s_enemies[GAME_MAX_ENEMIES];

// Third-person camera state
static float            s_cam_yaw        = 0.0f;    // 0 = looking along +Y
static float            s_cam_pitch      = 1.28f;   // pi/2 = level, <pi/2 = looking down
static float            s_cam_want_dist  = 430.0f;  // 4.3 m behind character
static float            s_cam_cur_dist   = 430.0f;
static float            s_cam_pivot[3]   = { 0.0f, -720.0f, 132.0f };
static float            s_time_s         = 0.0f;
static float            s_hitstop_s      = 0.0f;
static bool             s_mouse_captured = false;
static bool             s_prev_rmb       = false;
static uint32_t         s_view_w         = 1280u;
static uint32_t         s_view_h         = 688u;

// Optional benchmark mode (--bench=<frames>)
static uint32_t         s_bench_target   = 0u;
static uint32_t         s_bench_frames   = 0u;
static uint32_t         s_bench_samples  = 0u;
static uint64_t         s_bench_last_seq = 0u;
static uint64_t         s_bench_sum_ns   = 0u;
static uint64_t         s_bench_min_ns   = UINT64_MAX;
static uint64_t         s_bench_max_ns   = 0u;
static bool             s_bench_done     = false;

static float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static float wrap_angle(float a) {
    while (a >  k_pi) a -= 2.0f * k_pi;
    while (a < -k_pi) a += 2.0f * k_pi;
    return a;
}

static void build_camera_view(uint32_t width, uint32_t height,
                              float out_q[4], float out_cam[3],
                              float *out_zoom, float *out_persp) {
    // q = Rx(-cam_pitch) * Rz(cam_yaw)  (matches shaders/camera.slang Z-up turntable)
    float hp = -s_cam_pitch * 0.5f;
    float hy =  s_cam_yaw   * 0.5f;
    float qp[4] = { sinf(hp), 0.0f, 0.0f, cosf(hp) };
    float qz[4] = { 0.0f, 0.0f, sinf(hy), cosf(hy) };
    ecs_quat_mul(qp, qz, out_q);
    ecs_quat_norm(out_q);

    // Direction from camera pivot backward toward the eye = inv(q) * (0, 0, +1)
    float q_inv[4];
    ecs_quat_conj(out_q, q_inv);
    float back_axis[3] = { 0.0f, 0.0f, 1.0f };
    float dir_back[3];
    ecs_quat_rotate_vec3(q_inv, back_axis, dir_back);

    float clipped = game_world_camera_clip(s_cam_pivot, dir_back, s_cam_want_dist);
    if (clipped < s_cam_cur_dist) {
        s_cam_cur_dist = clipped; // Snap in immediately to avoid clipping
    } else {
        s_cam_cur_dist += (clipped - s_cam_cur_dist) * 0.18f;
    }

    float d_cam = fmaxf(s_cam_cur_dist, 90.0f);
    float persp = 1.0f / d_cam;
    float h_f   = (float)(height > 0u ? height : 688u);
    float zoom  = (h_f * 0.5f) / (d_cam * k_fov_tan);
    (void)width;

    out_cam[0] = s_cam_pivot[0];
    out_cam[1] = s_cam_pivot[1];
    out_cam[2] = s_cam_pivot[2];
    *out_zoom  = zoom;
    *out_persp = persp;
}

// ------------------------------------------------------------------ combat triggers

static void trigger_light_attack(void) {
    if (s_player.roll_t > 0.0f) return;
    if (s_player.attack_kind != 0u) {
        // Queue second combo hit if in latter half of first hit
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
    // Slight forward lunge along facing direction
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
    s_player.stamina    -= 24.0f;
    s_player.attack_kind = 0u;
    s_player.combo_queued = false;
    s_player.roll_dur    = clampf(game_rig_clip_duration(&s_rig_asset, GAME_CLIP_ROLL) * 0.78f, 0.42f, 0.62f);
    s_player.roll_t      = s_player.roll_dur;
    s_player.iframe_t    = 0.38f;

    // Roll in current WASD input direction, or facing direction if idle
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

// ------------------------------------------------------------------ sky & HUD draws

static void draw_sky(VkCommandBuffer cmd, uint32_t width, uint32_t height) {
    if (s_vk == nullptr || s_sky_layout == VK_NULL_HANDLE) return;
    if (!vulkan_gfx_bind(s_vk, cmd, &s_sky_pipe)) return;

    // Reverse-Z EQUAL at z = 0.0: Early-Z skips 100% of pixels covered by opaque 3D geometry!
    vkCmdSetDepthTestEnable(cmd, VK_TRUE);
    vkCmdSetDepthWriteEnable(cmd, VK_FALSE);
    vkCmdSetDepthCompareOp(cmd, VK_COMPARE_OP_EQUAL);

    float q[4], cam[3], zoom = 1.0f, persp = 0.002f;
    build_camera_view(width, height, q, cam, &zoom, &persp);
    float elev = 0.52f, azim = 0.72f;
    lighting_get_sun_angles(&elev, &azim);
    float sun[3];
    lighting_sun_dir_from_angles(elev, azim, sun);

    GameSkyPush push = {
        .width     = width,
        .height    = height,
        .zoom      = zoom,
        .persp     = persp,
        .qx        = q[0], .qy = q[1], .qz = q[2], .qw = q[3],
        .sun_x     = sun[0], .sun_y = sun[1], .sun_z = sun[2],
        .turbidity = 2.4f,
    };
    vulkan_cmd_push(cmd, s_sky_layout, VK_SHADER_STAGE_FRAGMENT_BIT, sizeof push, &push);
    vkCmdDraw(cmd, 3u, 1u, 0u, 0u);
}

static void hud_push_rect(GameHudVert *verts, uint32_t *n, uint32_t cap,
                          float x, float y, float w, float h,
                          float r, float g, float b, float a) {
    if (*n + 6u > cap || w <= 0.0f || h <= 0.0f) return;
    GameHudVert v0 = { .pos_px = { x,     y     }, .rgba = { r, g, b, a } };
    GameHudVert v1 = { .pos_px = { x + w, y     }, .rgba = { r, g, b, a } };
    GameHudVert v2 = { .pos_px = { x + w, y + h }, .rgba = { r, g, b, a } };
    GameHudVert v3 = { .pos_px = { x,     y + h }, .rgba = { r, g, b, a } };
    verts[(*n)++] = v0; verts[(*n)++] = v1; verts[(*n)++] = v2;
    verts[(*n)++] = v0; verts[(*n)++] = v2; verts[(*n)++] = v3;
}

static void draw_hud(VkCommandBuffer cmd, uint32_t width, uint32_t height) {
    if (s_vk == nullptr || s_hud_layout == VK_NULL_HANDLE || width == 0u || height == 0u) return;
    if (!vulkan_gfx_bind(s_vk, cmd, &s_hud_pipe)) return;

    enum : uint32_t { k_max_hud_verts = 384u };
    GameHudVert verts[k_max_hud_verts];
    uint32_t n = 0u;

    const float wf = (float)width;
    const float hf = (float)height;

    // 1. Subtle hurt vignette border flash when damaged
    if (s_player.hurt_flash_t > 0.0f) {
        float a = clampf(s_player.hurt_flash_t * 0.95f, 0.0f, 0.35f);
        float bw = 18.0f;
        hud_push_rect(verts, &n, k_max_hud_verts, 0.0f, 0.0f, wf, bw, 0.92f, 0.08f, 0.08f, a);
        hud_push_rect(verts, &n, k_max_hud_verts, 0.0f, hf - bw, wf, bw, 0.92f, 0.08f, 0.08f, a);
        hud_push_rect(verts, &n, k_max_hud_verts, 0.0f, bw, bw, hf - 2.0f * bw, 0.92f, 0.08f, 0.08f, a);
        hud_push_rect(verts, &n, k_max_hud_verts, wf - bw, bw, bw, hf - 2.0f * bw, 0.92f, 0.08f, 0.08f, a);
    }

    // 2. Bottom-left Player HP & Stamina bars
    const float pad_x = 24.0f;
    const float base_y = hf - 62.0f;
    const float bar_w  = 240.0f;
    // Outer translucent backdrop card
    hud_push_rect(verts, &n, k_max_hud_verts, pad_x - 8.0f, base_y - 10.0f, bar_w + 16.0f, 52.0f,
                  0.03f, 0.04f, 0.06f, 0.65f);

    // Health bar (emerald -> amber -> crimson)
    float hp_f = clampf(s_player.hp / fmaxf(s_player.max_hp, 1.0f), 0.0f, 1.0f);
    hud_push_rect(verts, &n, k_max_hud_verts, pad_x, base_y, bar_w, 14.0f, 0.10f, 0.12f, 0.15f, 0.92f);
    float hr = (hp_f > 0.45f) ? 0.16f : 0.92f;
    float hg = (hp_f > 0.45f) ? 0.80f : (hp_f > 0.22f ? 0.56f : 0.16f);
    float hb = (hp_f > 0.45f) ? 0.44f : 0.14f;
    hud_push_rect(verts, &n, k_max_hud_verts, pad_x + 2.0f, base_y + 2.0f, (bar_w - 4.0f) * hp_f, 10.0f,
                  hr, hg, hb, 0.96f);

    // Stamina bar (warm gold-cyan)
    float st_f = clampf(s_player.stamina / fmaxf(s_player.max_stamina, 1.0f), 0.0f, 1.0f);
    hud_push_rect(verts, &n, k_max_hud_verts, pad_x, base_y + 20.0f, bar_w, 10.0f, 0.10f, 0.12f, 0.15f, 0.92f);
    hud_push_rect(verts, &n, k_max_hud_verts, pad_x + 2.0f, base_y + 22.0f, (bar_w - 4.0f) * st_f, 6.0f,
                  0.94f, 0.72f, 0.18f, 0.95f);

    // 3. Kill counter pips (top-left amber badges, up to 12)
    uint32_t show_kills = s_player.kills < 12u ? s_player.kills : 12u;
    for (uint32_t k = 0u; k < show_kills; ++k) {
        float kx = pad_x + (float)k * 16.0f;
        hud_push_rect(verts, &n, k_max_hud_verts, kx, 20.0f, 10.0f, 10.0f, 0.96f, 0.62f, 0.16f, 0.92f);
    }

    // 4. Active combo streak pips above HP bar
    if (s_player.combo_hits > 0u && s_player.combo_decay_t > 0.0f) {
        uint32_t cpips = s_player.combo_hits < 10u ? s_player.combo_hits : 10u;
        for (uint32_t c = 0u; c < cpips; ++c) {
            float cx = pad_x + (float)c * 14.0f;
            hud_push_rect(verts, &n, k_max_hud_verts, cx, base_y - 22.0f, 10.0f, 6.0f,
                          0.28f, 0.88f, 1.0f, 0.92f);
        }
    }

    // 5. Center reticle dot when captured, or bottom-center capture hint pill when free
    if (s_mouse_captured) {
        float cx = wf * 0.5f;
        float cy = hf * 0.5f;
        hud_push_rect(verts, &n, k_max_hud_verts, cx - 2.0f, cy - 2.0f, 4.0f, 4.0f, 0.96f, 0.98f, 1.0f, 0.65f);
    } else {
        float pw = 160.0f;
        float pulse = 0.55f + 0.30f * sinf(s_time_s * 4.0f);
        hud_push_rect(verts, &n, k_max_hud_verts, wf * 0.5f - pw * 0.5f, hf - 22.0f, pw, 4.0f,
                      0.35f, 0.78f, 1.0f, pulse);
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
                   "  Left Click     2-Hit Melee Combo (Punch Jab -> Cross)\n"
                   "  Right Click/E  Heavy Strike\n"
                   "  Ctrl / C       Dodge Roll (with brief invulnerability)\n"
                   "  Mouse Wheel    Zoom third-person camera\n"
                   "  R              Reset player & respawn enemies\n"
                   "  Y / H / ' / F12  Toggle VisBuf / Hi-Z GI / Sky Presets / GPU Debug Views\n",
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
                s_bench_target = (uint32_t)v;
            }
        }
    }
    return 0;
}

static int game_init(VulkanContext *vk, RingCqeFn forward_cqe, void *forward_user) {
    (void)forward_cqe;
    (void)forward_user;
    if (vk == nullptr || vk->device == VK_NULL_HANDLE) {
        return -1;
    }
    s_vk = vk;

    rg_init(vk);
    if (post_init(vk) != 0 ||
        game_targets_init(vk) != 0 ||
        lighting_init(vk) != 0 ||
        texture_init(vk) != 0 ||
        scene_init(vk, game_targets_hdr_format(), game_targets_depth_format(),
                   game_targets_samples()) != 0 ||
        chrome_gpu_bind_pass(vk, game_targets_depth_format(), game_targets_samples()) != 0) {
        return -1;
    }

    // Create Physical Sky graphics pipeline (HDR pass, Reverse-Z depth test)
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
        return -1;
    }
    VulkanGfxPipe sky_p = {
        .vert          = k_sky_vert_spv,
        .vert_bytes    = sizeof k_sky_vert_spv,
        .frag          = k_sky_frag_spv,
        .frag_bytes    = sizeof k_sky_frag_spv,
        .layout        = s_sky_layout,
        .depth_format  = game_targets_depth_format(),
        .samples       = game_targets_samples(),
        .cull          = VK_CULL_MODE_NONE,
        .depth_test    = VK_TRUE,
        .depth_write   = VK_FALSE,
        .depth_compare = VK_COMPARE_OP_EQUAL,
        .blend         = VK_FALSE,
    };
    vulkan_gfx_arm(&s_sky_pipe, &sky_p, game_targets_hdr_format(), nullptr);

    // Create 2D Overlay HUD graphics pipeline (1x B8G8R8A8_SRGB pass, alpha blended)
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

    // Warm crisp late-afternoon sunlight angle for dramatic 3D shadows & GI
    lighting_set_sun_angles(0.58f, 0.72f);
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
    s_cam_pitch     = 1.28f;
    s_cam_want_dist = 430.0f;
    s_cam_cur_dist  = 430.0f;
    s_cam_pivot[0]  = s_player.pos[0];
    s_cam_pivot[1]  = s_player.pos[1];
    s_cam_pivot[2]  = s_player.pos[2] + 132.0f;
    return 0;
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

    scene_shutdown(ctx);
    texture_shutdown(ctx);
    lighting_shutdown(ctx);
    post_shutdown(ctx);
    rg_shutdown(ctx);
    game_targets_shutdown(ctx);
    s_vk = nullptr;
}

static void game_claim_frame(VkSemaphore acquire, uint64_t signal_point) {
    bda_transient_begin_frame(acquire, signal_point);
    rg_claim_frame(acquire, signal_point);
    lighting_claim_frame(acquire, signal_point);
    texture_claim_frame(acquire, signal_point);
    scene_claim_frame(acquire, signal_point);
    post_claim_frame(acquire, signal_point);
}

static void game_release_frame(uint64_t signal_point) {
    bda_transient_abort_frame(signal_point);
    rg_abort_frame(signal_point);
    s_rg_open = false;
    scene_abort_frame(signal_point);
}

static void game_prepare_draw(VkCommandBuffer cmd, VkImage depth_image) {
    uint32_t w = s_view_w;
    uint32_t h = s_view_h;
    (void)game_targets_find_size(depth_image, &w, &h);
    s_view_w = w;
    s_view_h = h;

    rg_begin_frame(&s_rg, s_rg_slot);
    s_rg_open = true;

    texture_flush_uploads(cmd);

    float q[4], cam[3], zoom = 1.0f, persp = 0.002f;
    build_camera_view(w, h, q, cam, &zoom, &persp);

    LightingCameraParams lcam = {
        .qx = q[0], .qy = q[1], .qz = q[2], .qw = q[3],
        .cam_x = cam[0], .cam_y = cam[1], .cam_z = cam[2],
        .zoom = zoom, .persp = persp,
    };
    lighting_begin_frame(w, h, &lcam);
    const float g_alb[3] = { 0.34f, 0.33f, 0.31f };
    lighting_set_ground_plane(true, 0.0f, g_alb);

    SceneViewParams sv = {
        .materials_bda = lighting_env_bda(),
        .mat_index     = 0u,
        .persp         = persp,
        .qx = q[0], .qy = q[1], .qz = q[2], .qw = q[3],
        .cam_x = cam[0], .cam_y = cam[1], .cam_z = cam[2],
        .zoom = zoom,
    };
    scene_begin_frame(w, h, &sv);
    game_world_submit_render(&s_player, s_enemies, &s_rig_asset, s_time_s);

    s_prep_ctx = (GamePrepCtx){ .width = w, .height = h };
    rg_add_pass(&s_rg, "SceneCull", RG_PASS_COMPUTE, nullptr, 0u, exec_game_scene_cull, &s_prep_ctx);
    rg_add_pass(&s_rg, "ShadowMap", RG_PASS_SHADOW,  nullptr, 0u, exec_game_shadow_map, &s_prep_ctx);
    rg_flush(&s_rg, cmd);

    lighting_prepare(&s_rg, w, h);
    rg_flush(&s_rg, cmd);
}

static void game_draw(VkCommandBuffer cmd, uint32_t width, uint32_t height, bool live) {
    (void)live;
    if (s_rg_open) {
        rg_begin_external_pass(&s_rg, cmd, "SceneHDR", RG_PASS_SCENE);
    }
    scene_draw_opaque(cmd, width, height);
    draw_sky(cmd, width, height);
    scene_draw_translucent(cmd, width, height);
    if (s_rg_open) {
        rg_end_external_pass(&s_rg, cmd);
    }
}

static void game_post_process(VkCommandBuffer cmd, uint32_t slot_index,
                              VkImage hdr_image, VkImageView hdr_view,
                              VkImage swap_image, VkImageView swap_view, VkFormat swap_format,
                              uint32_t width, uint32_t height,
                              bool unified_internal, bool unified_swap) {
    if (!s_rg_open) {
        rg_begin_frame(&s_rg, slot_index);
        s_rg_open = true;
    }
    uint64_t now_ns = ring_mono_ns();
    float dt_s = 1.0f / 60.0f;
    if (s_post_last_ns != 0u && now_ns > s_post_last_ns) {
        double raw = (double)(now_ns - s_post_last_ns) * 1.0e-9;
        dt_s = clampf((float)raw, 0.001f, 0.100f);
    }
    s_post_last_ns = now_ns;

    const VkImageLayout hdr_lay = unified_internal
        ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    RgResHandle hdr_res = rg_import_image(&s_rg, "SceneHDR", hdr_image,
                                          VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                                          hdr_lay, nullptr, unified_internal);
    rg_set_prior_access(&s_rg, hdr_res,
                        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_NONE);
    RgResHandle swap_res = rg_import_image(&s_rg, "Swapchain", swap_image,
                                           VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                                           VK_IMAGE_LAYOUT_UNDEFINED, nullptr, unified_swap);

    const bool hdr_active = (lighting_debug_view() == LIGHTING_DEBUG_LIT);
    post_add_graph_passes(&s_rg, hdr_res, hdr_view, swap_res, swap_view, swap_format,
                          width, height, hdr_active, hdr_active, dt_s);
    rg_flush(&s_rg, cmd);
    rg_end_frame(&s_rg);
    s_rg_open = false;
    s_rg_slot = (s_rg_slot + 1u) & 3u;
}

static void game_draw_overlay(VkCommandBuffer cmd, uint32_t width, uint32_t height,
                              VkFormat format, VkFormat depth_format,
                              VkSampleCountFlagBits samples, uint32_t frame_ms,
                              bool have_stamp, uint64_t modifier) {
    (void)format; (void)depth_format; (void)samples; (void)frame_ms; (void)have_stamp; (void)modifier;
    draw_hud(cmd, width, height);

    if (s_bench_target > 0u && !s_bench_done) {
        s_bench_frames++;
        if (s_bench_frames > 10u) {
            uint64_t comp_ns = 0u, rend_ns = 0u, tot_ns = 0u, seq = 0u;
            frame_gpu_raw_ns(&comp_ns, &rend_ns, &tot_ns, &seq);
            if (seq != s_bench_last_seq && tot_ns > 0u) {
                s_bench_last_seq = seq;
                s_bench_sum_ns += tot_ns;
                if (tot_ns < s_bench_min_ns) s_bench_min_ns = tot_ns;
                if (tot_ns > s_bench_max_ns) s_bench_max_ns = tot_ns;
                s_bench_samples++;
            }
        }
        if (s_bench_frames >= s_bench_target) {
            s_bench_done = true;
            double avg_ms = s_bench_samples > 0u ? ((double)s_bench_sum_ns / (1.0e6 * s_bench_samples)) : 0.0;
            double min_ms = s_bench_min_ns == UINT64_MAX ? 0.0 : ((double)s_bench_min_ns / 1.0e6);
            double max_ms = (double)s_bench_max_ns / 1.0e6;
            uint64_t rss_kib = 0u;
            FILE *fp = fopen("/proc/self/status", "r");
            if (fp != nullptr) {
                char line[256];
                while (fgets(line, sizeof line, fp) != nullptr) {
                    unsigned long long v = 0ull;
                    if (sscanf(line, "VmRSS: %llu kB", &v) == 1) { rss_kib = (uint64_t)v; break; }
                }
                fclose(fp);
            }
            RgProfileSnapshot prof = {0};
            rg_get_profile(&prof);
            printf("[GameBench] res=%ux%u msaa=%ux visbuf=%u frames=%u samples=%u "
                   "gpu_ms(avg=%.2f,min=%.2f,max=%.2f) rg_us=%u rss_mib=%.2f\n",
                   width, height, (uint32_t)game_targets_samples(),
                   scene_visbuf_active() ? 1u : 0u,
                   s_bench_frames, s_bench_samples,
                   avg_ms, min_ms, max_ms, prof.total_us, (double)rss_kib / 1024.0);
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

    // Right-click edge triggers heavy attack while captured
    bool rmb_now = (pointer_buttons() & ENG_BUTTON_RIGHT) != 0u;
    if (s_mouse_captured && rmb_now && !s_prev_rmb) {
        trigger_heavy_attack();
    }
    s_prev_rmb = rmb_now;

    // Micro hit-stop freeze on solid melee impact for punchy game feel
    if (s_hitstop_s > 0.0f) {
        s_hitstop_s = fmaxf(s_hitstop_s - dt_s, 0.0f);
        return true;
    }

    // Timers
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

    // Camera-relative WASD input (or automated figure-8 motion during --bench)
    float in_fwd   = (pointer_key_down(KEY_W) || pointer_key_down(KEY_UP)    ? 1.0f : 0.0f) -
                     (pointer_key_down(KEY_S) || pointer_key_down(KEY_DOWN)  ? 1.0f : 0.0f);
    float in_right = (pointer_key_down(KEY_D) || pointer_key_down(KEY_RIGHT) ? 1.0f : 0.0f) -
                     (pointer_key_down(KEY_A) || pointer_key_down(KEY_LEFT)  ? 1.0f : 0.0f);
    bool  want_sprint = pointer_key_down(KEY_LEFTSHIFT) || pointer_key_down(KEY_RIGHTSHIFT);

    if (s_bench_target > 0u) {
        in_fwd      = 1.0f;
        s_cam_yaw   = wrap_angle(s_cam_yaw + 0.55f * dt_s);
        want_sprint = (fmodf(s_time_s, 3.0f) > 1.5f);
    }

    float move_x = 0.0f, move_y = 0.0f;
    float in_mag = sqrtf(in_fwd * in_fwd + in_right * in_right);
    if (in_mag > 1.0e-3f) {
        in_fwd   /= in_mag;
        in_right /= in_mag;
        // Camera horizontal basis: fwd = (sin yaw, cos yaw), right = (cos yaw, -sin yaw)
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

    // Active Dodge Roll
    if (s_player.roll_t > 0.0f) {
        s_player.roll_t -= dt_s;
        float rspd = 560.0f * (0.45f + 0.55f * clampf(s_player.roll_t / fmaxf(s_player.roll_dur, 0.1f), 0.0f, 1.0f));
        s_player.vel[0] = s_player.roll_dir[0] * rspd;
        s_player.vel[1] = s_player.roll_dir[1] * rspd;
        if (s_player.roll_t <= 0.0f) {
            s_player.roll_t = 0.0f;
        }
    } else if (s_player.attack_kind != 0u) {
        // Active Melee Attack + combo chain
        s_player.attack_t += dt_s;
        s_player.vel[0] *= expf(-10.0f * dt_s);
        s_player.vel[1] *= expf(-10.0f * dt_s);
        if (in_mag > 0.1f) {
            float target_yaw = atan2f(move_x, move_y);
            s_player.yaw = wrap_angle(s_player.yaw + clampf(wrap_angle(target_yaw - s_player.yaw), -6.0f * dt_s, 6.0f * dt_s));
        }
        game_world_check_player_attack(&s_player, s_enemies, &s_hitstop_s);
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
        // Standard third-person locomotion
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

    // Jump execution (coyote time + jump buffer!)
    if (s_player.grounded) {
        s_player.coyote_t = 0.12f;
    } else {
        s_player.coyote_t = fmaxf(s_player.coyote_t - dt_s, 0.0f);
    }
    if (s_player.jump_buf_t > 0.0f && s_player.coyote_t > 0.0f && s_player.roll_t <= 0.0f) {
        s_player.vel[2]      = 650.0f; // Crisp 1.2m jump apex (clears 95-unit platforms easily!)
        s_player.grounded    = false;
        s_player.coyote_t    = 0.0f;
        s_player.jump_buf_t  = 0.0f;
        s_player.attack_kind = 0u;
        game_rig_inst_play(&s_player.rig, GAME_CLIP_JUMP_START, false, 0.06f);
    }

    // Move & collide player capsule against solid arena geometry
    bool was_grounded = s_player.grounded;
    game_world_move_capsule(s_player.pos, s_player.vel, 34.0f, 178.0f, dt_s, &s_player.grounded);
    if (!was_grounded && s_player.grounded) {
        s_player.land_t = 0.14f;
    }

    // Select & advance smooth blended locomotion / airborne animation state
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
            game_rig_inst_play(&s_player.rig, GAME_CLIP_JUMP_LAND, false, 0.06f);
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

    // Step enemy AI + collisions + animations
    game_world_step_enemies(&s_player, s_enemies, &s_rig_asset, dt_s, &s_hitstop_s);

    // Smooth camera pivot follow (chest height + slight look-ahead)
    float tgt[3] = {
        s_player.pos[0],
        s_player.pos[1],
        s_player.pos[2] + 132.0f,
    };
    float cam_a = 1.0f - expf(-18.0f * dt_s);
    s_cam_pivot[0] += (tgt[0] - s_cam_pivot[0]) * cam_a;
    s_cam_pivot[1] += (tgt[1] - s_cam_pivot[1]) * cam_a;
    s_cam_pivot[2] += (tgt[2] - s_cam_pivot[2]) * cam_a;
    return true;
}

static bool game_busy(void) {
    return true; // Real-time action game loop stays smoothly animated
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
    if (!s_mouse_captured && (buttons & ENG_BUTTON_RIGHT) == 0u) {
        return false;
    }
    const float sens = 0.0028f;
    s_cam_yaw   = wrap_angle(s_cam_yaw + dx * sens);
    s_cam_pitch = clampf(s_cam_pitch - dy * sens, 0.36f, k_half_pi + 0.34f);
    return true;
}

static bool game_scroll(float steps) {
    s_cam_want_dist = clampf(s_cam_want_dist - steps * 38.0f, 220.0f, 780.0f);
    return true;
}

static bool game_key(uint32_t key, EngineKeyContext *ctx) {
    if (key == KEY_ESC) {
        if (s_mouse_captured) {
            s_mouse_captured = false;
            return true;
        }
        if (ctx != nullptr) {
            if (ctx->run_rc != nullptr) *ctx->run_rc = 0;
            if (ctx->why != nullptr)    *ctx->why    = "quit key";
            if (ctx->stop != nullptr)   *ctx->stop   = true;
        }
        return false;
    }
    if (key == KEY_Q) {
        s_mouse_captured = false;
        if (ctx != nullptr) {
            if (ctx->run_rc != nullptr) *ctx->run_rc = 0;
            if (ctx->why != nullptr)    *ctx->why    = "quit key";
            if (ctx->stop != nullptr)   *ctx->stop   = true;
        }
        return false;
    }
    if (key == KEY_SPACE) {
        s_player.jump_buf_t = 0.14f;
        return true;
    }
    if (key == KEY_C || key == KEY_LEFTCTRL) {
        trigger_dodge_roll();
        return true;
    }
    if (key == KEY_E) {
        trigger_heavy_attack();
        return true;
    }
    if (key == KEY_F) {
        trigger_light_attack();
        return true;
    }
    if (key == KEY_G) {
        s_player.glutes.debug_heat = !s_player.glutes.debug_heat;
        printf("[Game] Soft-Tissue Compliance Heatmap: %s\n",
               s_player.glutes.debug_heat ? "ON (Blue=Rigid Bone, Red=Elastic Tissue)" : "OFF");
        fflush(stdout);
        return true;
    }
    if (key == KEY_R) {
        game_world_reset_entities(&s_player, s_enemies);
        s_cam_yaw = 0.0f;
        s_cam_pitch = 1.28f;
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
        return true;
    }
    if (key == KEY_9) {
        (void)post_toggle_bloom();
        return true;
    }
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
        case KEY_E: case KEY_F: case KEY_G: case KEY_R:
        case KEY_ESC: case KEY_Q:
        case KEY_Y: case KEY_H: case KEY_APOSTROPHE: case KEY_9: case KEY_F12:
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
                       "WASD move, Shift sprint, Space jump, LMB 2-hit combo, RMB/E heavy attack, C/Ctrl roll, Wheel zoom, R reset, Y VisBuf, H GI, ' Sky.",
    .configure       = game_configure,
    .init            = game_init,
    .shutdown        = game_shutdown,
    .load            = game_load,
    .create_targets  = game_targets_create,
    .destroy_targets = game_targets_destroy,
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
