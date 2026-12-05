#include "gi_studio.h"
#include "engine/app.h"
#include "engine/runtime3d.h"
#include "frame/frame.h"
#include "gold/gold_app_ui.h"
#include "gold/gold_cpu.h"
#include "graph/graph.h"
#include "lighting/lighting.h"
#include "lighting/tier.h"
#include "post/post.h"
#include "ring/ring.h"
#include "scene/scene.h"
#include "texture/texture.h"
#include "vulkan/core.h"
#include <linux/input-event-codes.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static constexpr float k_pi       = 3.14159265358979323846f;
static constexpr float k_fov_tan  = 0.4877325885658614f; // ~52 deg vertical FOV

static VulkanContext   *s_vk            = nullptr;
static Engine3DRuntime  s_rt            = {0};
static StudioScene      s_scene         = {0};
static GoldUiContext    s_ui            = {0};
static EngineBenchAccum s_bench         = {0};

static float            s_cam_yaw       = 0.08f;
static float            s_cam_pitch     = 1.38f;
static float            s_cam_dist      = 565.0f;
static float            s_cam_pivot[3]  = { 0.0f, 75.0f, 148.0f };
static uint32_t         s_view_w        = 1280u;
static uint32_t         s_view_h        = 688u;

static float            s_time_s        = 0.0f;
static float            s_bounce_imp    = 0.0f;
static bool             s_paused        = false;
static bool             s_orbit_lights  = true;
static StudioFogMode    s_fog_mode      = STUDIO_FOG_GOLDEN;
static bool             s_hud_visible   = true;

static float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static void sync_atmosphere(void) {
    if (s_fog_mode == STUDIO_FOG_GOLDEN) {
        const float col[3] = { 0.88f, 0.66f, 0.42f };
        lighting_set_atmosphere_fog(0.00024f, 0.0024f, 0.0f, 0.62f, col, 0.42f);
    } else if (s_fog_mode == STUDIO_FOG_MIST) {
        const float col[3] = { 0.42f, 0.56f, 0.72f };
        lighting_set_atmosphere_fog(0.00048f, 0.0018f, 0.0f, 0.38f, col, 0.56f);
    } else {
        const float col[3] = { 0.0f, 0.0f, 0.0f };
        lighting_set_atmosphere_fog(0.0f, 0.002f, 0.0f, 0.0f, col, 0.0f);
    }
}

static void build_camera_view(uint32_t w, uint32_t h,
                              float out_q[4], float out_cam[3],
                              float *out_zoom, float *out_persp) {
    const float half_y = -0.5f * s_cam_yaw;
    const float half_p = -0.5f * s_cam_pitch;
    const float cy = cosf(half_y), sy = sinf(half_y);
    const float cp = cosf(half_p), sp = sinf(half_p);

    // Quaternion q = q_pitch(X) * q_yaw(Z) matching Engine3DRuntime scene camera convention
    out_q[0] = sp * cy;
    out_q[1] = -sp * sy;
    out_q[2] = cp * sy;
    out_q[3] = cp * cy;

    // View Z axis in world space (points toward camera eye)
    const float qx = out_q[0], qy = out_q[1], qz = out_q[2], qw = out_q[3];
    const float vz_x = 2.0f * (qx * qz - qw * qy);
    const float vz_y = 2.0f * (qy * qz + qw * qx);
    const float vz_z = 1.0f - 2.0f * (qx * qx + qy * qy);

    out_cam[0] = s_cam_pivot[0] + vz_x * 0.0f;
    out_cam[1] = s_cam_pivot[1] + vz_y * 0.0f;
    out_cam[2] = s_cam_pivot[2] + vz_z * 0.0f;
    // Engine3DRuntime perspective convention: cam_pos is the pivot/orbit focus,
    // eye distance = 1 / persp, zoom = (min_dim * 0.5) / (dist * tan(fov/2)).
    const float min_dim = (float)(w < h ? w : h);
    const float dist = fmaxf(s_cam_dist, 120.0f);
    *out_zoom  = (min_dim * 0.5f) / (dist * k_fov_tan);
    *out_persp = 1.0f / dist;
}

static int gi_studio_configure(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
        const char *a = argv[i];
        if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) {
            printf("Engine v0.4.0 — GI Studio (Interactive Cinema GI, SSR & Material Lab)\n"
                   "  --bench[=N]    Run benchmark for N frames and print GPU telemetry\n");
            return 1;
        }
        if (strcmp(a, "--bench") == 0) {
            engine_bench_init(&s_bench, 60u, 8u);
            frame_set_bench_mode(true);
        } else if (strncmp(a, "--bench=", 8) == 0) {
            uint32_t n = (uint32_t)strtoul(a + 8, nullptr, 10);
            if (n < 6u) n = 6u;
            engine_bench_init(&s_bench, n, 4u);
            frame_set_bench_mode(true);
        } else {
            fprintf(stderr, "[GIStudio] Unknown option '%s'\n", a);
            return -1;
        }
    }
    return 0;
}

static int gi_studio_init(VulkanContext *vk, RingCqeFn forward_cqe, void *forward_user) {
    (void)forward_cqe;
    (void)forward_user;
    if (vk == nullptr) {
        return -1;
    }
    if (engine_3d_init(&s_rt, vk, ENGINE_3D_STANDARD) != 0) {
        return -1;
    }
    if (gold_ui_init(vk, &s_ui) != 0) {
        engine_3d_shutdown(&s_rt, vk);
        return -1;
    }
    s_vk = vk;
    lighting_set_tier(LIGHTING_TIER_CINEMA);
    lighting_set_gi_enabled(true);
    lighting_set_sun_angles(0.58f, 0.42f); // Warm sunlit shaft streaming through skylight
    sync_atmosphere();
    return 0;
}

static int gi_studio_load(void) {
    return studio_scene_init(&s_scene);
}

static void gi_studio_shutdown(VulkanContext *vk) {
    VulkanContext *ctx = (vk != nullptr) ? vk : s_vk;
    studio_scene_shutdown(&s_scene);
    gold_ui_shutdown(ctx, &s_ui);
    engine_3d_shutdown(&s_rt, ctx);
    s_vk = nullptr;
}

static int gi_studio_create_targets(VulkanContext *vk, EngineTargets *targets,
                                    uint32_t width, uint32_t height) {
    return engine_3d_create_targets(&s_rt, vk, targets, width, height);
}

static void gi_studio_destroy_targets(VulkanContext *vk, EngineTargets *targets) {
    engine_3d_destroy_targets(&s_rt, vk, targets);
}

static void gi_studio_clear_color(float out_rgba[4]) {
    out_rgba[0] = 0.012f;
    out_rgba[1] = 0.016f;
    out_rgba[2] = 0.024f;
    out_rgba[3] = 1.0f;
}

static void gi_studio_claim_frame(VkSemaphore acquire, uint64_t signal_point) {
    engine_3d_claim_frame(&s_rt, acquire, signal_point);
}

static void gi_studio_release_frame(uint64_t signal_point) {
    engine_3d_abort_frame(&s_rt, signal_point);
}

typedef struct StudioPrepCtx {
    uint32_t width;
    uint32_t height;
} StudioPrepCtx;

static StudioPrepCtx s_prep_ctx = {0};

static void exec_studio_scene_cull(VkCommandBuffer cmd, void *user) {
    const StudioPrepCtx *c = (const StudioPrepCtx *)user;
    scene_prepare_draw(cmd, c->width, c->height);
}

static void exec_studio_shadow_map(VkCommandBuffer cmd, void *user) {
    (void)user;
    uint32_t cascades = 0u;
    if (!lighting_shadow_begin_atlas(cmd, &cascades)) {
        return;
    }
    for (uint32_t i = 0u; i < cascades; ++i) {
        float vp[16];
        if (lighting_shadow_bind_cascade(cmd, i, vp)) {
            scene_draw_shadow(cmd, vp);
        }
    }
    lighting_shadow_end(cmd);
}

static void gi_studio_prepare_draw(VkCommandBuffer cmd, VkImage depth_image) {
    uint32_t w = s_view_w, h = s_view_h;
    (void)engine_3d_find_target_size(&s_rt, depth_image, &w, &h);
    s_view_w = w;
    s_view_h = h;

    RgGraph *rg = engine_3d_begin_graph(&s_rt);
    texture_flush_uploads(cmd);

    float q[4], cam[3], zoom = 1.0f, persp = 0.002f;
    build_camera_view(w, h, q, cam, &zoom, &persp);
    sync_atmosphere();

    LightingCameraParams lcam = {
        .qx = q[0], .qy = q[1], .qz = q[2], .qw = q[3],
        .cam_x = cam[0], .cam_y = cam[1], .cam_z = cam[2],
        .zoom = zoom, .persp = persp,
    };
    lighting_begin_frame(w, h, &lcam);
    const float g_alb[3] = { 0.06f, 0.07f, 0.08f };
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
    studio_scene_submit(&s_scene, s_time_s, s_orbit_lights, s_bounce_imp);

    if (rg != nullptr) {
        s_prep_ctx = (StudioPrepCtx){ .width = w, .height = h };
        rg_add_pass(rg, "SceneCull", RG_PASS_COMPUTE, nullptr, 0u, exec_studio_scene_cull, &s_prep_ctx);
        rg_add_pass(rg, "ShadowMap", RG_PASS_SHADOW,  nullptr, 0u, exec_studio_shadow_map, &s_prep_ctx);
        rg_flush(rg, cmd);

        lighting_prepare(rg, w, h);
        rg_flush(rg, cmd);
    }
}

static void gi_studio_draw(VkCommandBuffer cmd, uint32_t width, uint32_t height, bool live) {
    (void)live;
    engine_3d_begin_scene_pass(&s_rt, cmd);
    scene_draw_opaque(cmd, width, height);
    scene_draw_translucent(cmd, width, height);
    engine_3d_end_scene_pass(&s_rt, cmd);
}

static void gi_studio_post_process(VkCommandBuffer cmd, uint32_t slot_index,
                                   VkImage hdr_image, VkImageView hdr_view,
                                   VkImage swap_image, VkImageView swap_view,
                                   VkFormat swap_format,
                                   uint32_t width, uint32_t height,
                                   bool unified_internal, bool unified_swap) {
    engine_3d_post_process(&s_rt, cmd, slot_index,
                           hdr_image, hdr_view,
                           swap_image, swap_view, swap_format,
                           width, height,
                           unified_internal, unified_swap, true);
}

static void gi_studio_draw_overlay(VkCommandBuffer cmd, uint32_t width, uint32_t height,
                                   VkFormat format, VkFormat depth_format,
                                   VkSampleCountFlagBits samples, uint32_t frame_ms,
                                   bool have_stamp, uint64_t modifier) {
    (void)samples;
    (void)frame_ms;
    (void)have_stamp;
    (void)modifier;
    if (s_vk == nullptr) {
        return;
    }

    LightingBenchStats lst = {0};
    lighting_get_stats(&lst);
    PostBenchStats pst = {0};
    post_get_stats(&pst);

    if (s_hud_visible) {
        gold_ui_begin(&s_ui);
        const float fill[4]   = { 0.04f, 0.05f, 0.08f, 0.80f };
        const float border[4] = { 0.86f, 0.66f, 0.28f, 0.60f };
        const float title[4]  = { 0.98f, 0.90f, 0.72f, 1.00f };
        const float accent[4] = { 0.36f, 0.88f, 0.96f, 1.00f };
        const float muted[4]  = { 0.76f, 0.80f, 0.86f, 0.92f };

        gold_ui_rect(&s_ui, 16.0f, 16.0f, 470.0f, 132.0f, fill, border, 12.0f, 1.5f, 10.0f);
        gold_ui_text(&s_ui, "GI STUDIO — CINEMA GI / SSR / MATERIAL LAB  [v0.4.0]",
                     30.0f, 40.0f, 15.0f, GOLD_ALIGN_LEFT, title);

        char l1[160], l2[160], l3[160];
        snprintf(l1, sizeof l1, "Tier: %s  |  View: %s",
                 lighting_tier_name(lst.active_tier), lighting_debug_view_name(lighting_debug_view()));
        snprintf(l2, sizeof l2, "GI: %s (%u rays, %u proxies)  |  SSR: %s  |  VisBuf: %s",
                 lst.gi_enabled ? "ON" : "OFF", lst.hrc_total_rays, lst.active_proxies,
                 lst.ssr_active ? "ON" : "OFF", scene_visbuf_active() ? "ON" : "OFF");
        snprintf(l3, sizeof l3, "Fog: %s  |  Lights: %u (%s)  |  HW: %s",
                 studio_fog_name(s_fog_mode), lst.active_lights,
                 s_orbit_lights ? "Orbit" : "Static", gold_profile_name());

        gold_ui_text(&s_ui, l1, 30.0f, 66.0f, 13.0f, GOLD_ALIGN_LEFT, accent);
        gold_ui_text(&s_ui, l2, 30.0f, 92.0f, 13.0f, GOLD_ALIGN_LEFT, muted);
        gold_ui_text(&s_ui, l3, 30.0f, 118.0f, 13.0f, GOLD_ALIGN_LEFT, muted);

        gold_ui_rect(&s_ui, 16.0f, (float)height - 44.0f, 756.0f, 30.0f, fill, border, 8.0f, 1.0f, 6.0f);
        gold_ui_text(&s_ui, "[1-3 / `] Tier  |  [F12] Debug Views  |  [H] GI  |  [Y] VisBuf  |  [F] Fog  |  [L] Lights  |  [[ / ]] Sun  |  [Space] Poke/Pause",
                     28.0f, (float)height - 24.0f, 12.0f, GOLD_ALIGN_LEFT, muted);

        gold_ui_flush(s_vk, cmd, &s_ui, format, depth_format, width, height, s_time_s);
    }

    if (s_bench.target_frames > 0u && !s_bench.done) {
        uint64_t comp_ns = 0u, rend_ns = 0u, tot_ns = 0u, seq = 0u;
        frame_gpu_raw_ns(&comp_ns, &rend_ns, &tot_ns, &seq);
        const uint64_t now_ns = ring_mono_ns();
        if (engine_bench_tick(&s_bench, now_ns, comp_ns, rend_ns, tot_ns, seq)) {
            EngineBenchSummary sum = {0};
            engine_bench_summary(&s_bench, now_ns, &sum);
            printf("[BenchGIStudio] res=%ux%u tier=%u gi=%u rays=%u ssr=%u lights=%u bloom=%u "
                   "frames=%u avg_gpu_us=%.1f rss_mib=%.2f hw=%s\n",
                   width, height, (uint32_t)lst.active_tier + 1u,
                   lst.gi_enabled ? 1u : 0u, lst.hrc_total_rays,
                   lst.ssr_active ? 1u : 0u, lst.active_lights,
                   pst.bloom_enabled ? 1u : 0u,
                   sum.frames, sum.avg_tot_us, (double)sum.rss_kib / 1024.0,
                   gold_profile_name());
            fflush(stdout);
            kill(getpid(), SIGTERM);
        }
    }
}

static bool gi_studio_advance(uint32_t time_ms, const FrameStep *step) {
    (void)time_ms;
    float dt = (step != nullptr && step->sim_dt_ms > 0u) ? ((float)step->sim_dt_ms * 0.001f) : 0.008f;
    if (s_bounce_imp > 0.001f) {
        s_bounce_imp *= expf(-3.2f * dt);
    } else {
        s_bounce_imp = 0.0f;
    }
    if (s_paused && s_bench.target_frames == 0u && s_bounce_imp <= 0.001f) {
        return false;
    }
    s_time_s += dt;
    if (s_bench.target_frames > 0u) {
        s_cam_yaw = 0.08f + 0.35f * sinf(s_time_s * 0.8f);
    }
    return true;
}

static bool gi_studio_busy(void) {
    return !s_paused || s_bounce_imp > 0.001f || s_bench.target_frames > 0u;
}

static bool gi_studio_click(float origin_x, float origin_y) {
    (void)origin_x;
    (void)origin_y;
    s_bounce_imp = 1.0f;
    return true;
}

static bool gi_studio_drag(float dx, float dy, uint32_t buttons) {
    if ((buttons & (ENG_BUTTON_LEFT | ENG_BUTTON_RIGHT)) == 0u) {
        return false;
    }
    s_cam_yaw   -= dx * 0.0055f;
    s_cam_pitch  = clampf(s_cam_pitch - dy * 0.0045f, 0.28f, k_pi * 0.49f);
    return true;
}

static bool gi_studio_scroll(float steps) {
    s_cam_dist = clampf(s_cam_dist * powf(0.90f, steps), 220.0f, 1100.0f);
    return true;
}

static bool gi_studio_key(uint32_t key, EngineKeyContext *ctx) {
    if (key == KEY_ESC || key == KEY_Q) {
        engine_request_quit(ctx, "quit key");
        return false;
    }
    if (key == KEY_SPACE) {
        s_paused = !s_paused;
        s_bounce_imp = 1.0f;
        return true;
    }
    if (key == KEY_1) { lighting_set_tier(LIGHTING_TIER_FAST);      return true; }
    if (key == KEY_2) { lighting_set_tier(LIGHTING_TIER_REALISTIC); return true; }
    if (key == KEY_3) { lighting_set_tier(LIGHTING_TIER_CINEMA);    return true; }
    if (key == KEY_GRAVE) { (void)lighting_cycle_tier();              return true; }
    if (key == KEY_F12)   { (void)lighting_cycle_debug_view(false);   return true; }
    if (key == KEY_H)     { return lighting_toggle_gi(); }
    if (key == KEY_Y)     { return scene_toggle_visbuf(); }
    if (key == KEY_9)     { return post_toggle_bloom(); }
    if (key == KEY_L)     { s_orbit_lights = !s_orbit_lights; return true; }
    if (key == KEY_F) {
        s_fog_mode = (StudioFogMode)(((uint32_t)s_fog_mode + 1u) % (uint32_t)STUDIO_FOG_COUNT);
        sync_atmosphere();
        return true;
    }
    if (key == KEY_U) { s_hud_visible = !s_hud_visible; return true; }
    if (key == KEY_LEFTBRACE)  { lighting_adjust_sun_angles(0.0f, -15.0f); return true; }
    if (key == KEY_RIGHTBRACE) { lighting_adjust_sun_angles(0.0f,  15.0f); return true; }
    if (key == KEY_APOSTROPHE) { lighting_cycle_sky_preset(); return true; }
    if (key == KEY_HOME) {
        s_cam_yaw   = 0.08f;
        s_cam_pitch = 1.38f;
        s_cam_dist  = 565.0f;
        return true;
    }
    return false;
}

static uint8_t gi_studio_route_key(uint32_t key) {
    switch (key) {
    case KEY_1: case KEY_2: case KEY_3: case KEY_GRAVE:
    case KEY_F12: case KEY_H: case KEY_Y: case KEY_9:
    case KEY_L: case KEY_F: case KEY_U:
    case KEY_LEFTBRACE: case KEY_RIGHTBRACE: case KEY_APOSTROPHE:
    case KEY_HOME: case KEY_SPACE: case KEY_ESC: case KEY_Q:
        return ENGINE_KEY_TAP;
    default:
        return ENGINE_KEY_IGNORE;
    }
}

static const EngineApp s_gi_studio_app = {
    .help            = "GI Studio — [1-3/`] Tier, [F12] GI/VBAO/SSR Debug Views, [H] GI, [Y] VisBuf, [F] Fog, [L] Lights, [[/]] Sun, Drag/Wheel Orbit.",
    .configure       = gi_studio_configure,
    .init            = gi_studio_init,
    .load            = gi_studio_load,
    .shutdown        = gi_studio_shutdown,
    .create_targets  = gi_studio_create_targets,
    .destroy_targets = gi_studio_destroy_targets,
    .clear_color     = gi_studio_clear_color,
    .claim_frame     = gi_studio_claim_frame,
    .release_frame   = gi_studio_release_frame,
    .prepare_draw    = gi_studio_prepare_draw,
    .draw            = gi_studio_draw,
    .post_process    = gi_studio_post_process,
    .draw_overlay    = gi_studio_draw_overlay,
    .advance         = gi_studio_advance,
    .busy            = gi_studio_busy,
    .click           = gi_studio_click,
    .drag            = gi_studio_drag,
    .scroll          = gi_studio_scroll,
    .key             = gi_studio_key,
    .route_key       = gi_studio_route_key,
};

const EngineApp *engine_app(void) {
    return &s_gi_studio_app;
}
