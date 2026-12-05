#include "cinema_sanctuary.h"
#include "engine/app.h"
#include "frame/frame.h"
#include "gold/gold_cpu.h"
#include "input/pointer.h"
#include "render/cinema_renderer.h"
#include "scene/sanctuary_geo.h"
#include <linux/input-event-codes.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static VulkanContext   *s_vk            = nullptr;
static CinemaRenderer   s_ren           = {0};
static CinemaSettings   s_cfg           = {
    .volumetrics_on = true,
    .dof_on         = true,
    .caustics_on    = true,
    .water_on       = true,
    .motes_on       = true,
    .hiz_cull_on    = true,  // Two-Phase Reverse-Z Hi-Z Occlusion Culling ON by default ([O] toggle)
    .show_hud       = false, // Pure cinematic frame by default; press H or pass --hud to toggle
    .animate        = true,
    .sun_yaw_offset = 0.0f,
    .focus_dist     = 4.8f,
    .exposure       = 1.38f,
    .body_height    = 1.80f, // Real human standing height (changeable 0.30 m .. 2.00 m)
    .eye_height     = 1.66f,
    .height_toast_s = 0.0f,
};

static const float k_body_height_min = 0.30f;
static const float k_body_height_max = 2.00f;
static const float k_height_degrees[7] = {
    0.30f, // [1] Prone / Macro (among flower stems & moss)
    0.55f, // [2] Crawl (mid-flower canopy)
    0.85f, // [3] Kneel (above wildflowers)
    1.15f, // [4] Crouch (handrail height)
    1.45f, // [5] Low Stand (low cinema framing)
    1.80f, // [6] Standing Human (default 1.80 m)
    2.00f, // [7] Tall Vantage (max 2.00 m)
};

static float body_to_eye_height(float body_m) {
    // Real human eye level sits ~92.2% of standing stature (1.80 m -> 1.66 m, 0.30 m -> 0.28 m)
    return fmaxf(0.26f, body_m * 0.922f);
}

static void set_body_height(float body_m, bool show_toast) {
    s_cfg.body_height = fmaxf(k_body_height_min, fminf(k_body_height_max, body_m));
    s_cfg.eye_height  = body_to_eye_height(s_cfg.body_height);
    if (show_toast) {
        s_cfg.height_toast_s = 2.2f;
    }
}

static void step_body_height(int dir) {
    const int n = (int)(sizeof k_height_degrees / sizeof k_height_degrees[0]);
    const float cur = s_cfg.body_height;
    if (dir < 0) {
        for (int i = n - 1; i >= 0; --i) {
            if (k_height_degrees[i] < cur - 0.02f) {
                set_body_height(k_height_degrees[i], true);
                return;
            }
        }
        set_body_height(k_height_degrees[0], true);
    } else if (dir > 0) {
        for (int i = 0; i < n; ++i) {
            if (k_height_degrees[i] > cur + 0.02f) {
                set_body_height(k_height_degrees[i], true);
                return;
            }
        }
        set_body_height(k_height_degrees[n - 1], true);
    }
}

static uint32_t s_fb_w         = 1280u;
static uint32_t s_fb_h         = 688u;
static float    s_time_s       = 2.4f;
static float    s_cam_pos[3]   = { 0.04f, 1.66f, 0.18f };
static float    s_cam_vel[3]   = { 0.0f,  0.0f,  0.0f  };
static float    s_walk_phase   = 0.0f;
static float    s_cam_yaw      = 0.0f;
static float    s_cam_pitch    = 0.045f; // balanced eye-level cathedral stairwell gaze
static float    s_fov_deg      = 54.0f;
static float    s_fps_ema      = 60.0f;
static float    s_gpu_ms_ema   = 16.0f;
static uint32_t s_bench_frames = 0u;
static uint32_t s_bench_done   = 0u;
static double   s_gpu_sum_us   = 0.0;
static uint32_t s_gpu_samples  = 0u;
static uint64_t s_last_ts_seq  = 0u;

static int cinema_configure(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
        const char *a = argv[i];
        if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) {
            printf("Engine v0.4.0 — Cinema Sanctuary (Tier 3 Submerged Tiled Stairwell)\n"
                   "  --hud           Start with telemetry HUD overlay visible (default OFF)\n"
                   "  --height=M      Start at human body height M in [0.30..2.00] m (default 1.80)\n"
                   "  --bench[=N]     Headless-timed benchmark for N frames\n"
                   "Controls: [Arrows] Walk/Strafe (climbs stairs!)  [Shift] Faster  [Drag / Alt+Arrows] Look 360\n"
                   "          [1-7] Body Height Presets (0.30 / 0.55 / 0.85 / 1.15 / 1.45 / 1.80 / 2.00 m)\n"
                   "          [Z/X] or [-/=] Step Height Down/Up  [PgUp/PgDn] Smooth Height (0.30..2.00 m)\n"
                   "          [Wheel] Dolly  [V] VolRays  [B] Bokeh DoF  [C] Caustics  [W] Water\n"
                   "          [M] Motes  [H] HUD  [[/]] Sun  [F/G] Focus  [Space] Pause  [R] Reset\n");
            return 1;
        }
        if (strcmp(a, "--hud") == 0) {
            s_cfg.show_hud = true;
        } else if (strcmp(a, "--no-hiz") == 0) {
            s_cfg.hiz_cull_on = false;
        } else if (strncmp(a, "--height=", 9) == 0) {
            float h = strtof(a + 9, nullptr);
            set_body_height(h, false);
            s_cam_pos[1] = s_cfg.eye_height;
        } else if (strcmp(a, "--bench") == 0) {
            s_bench_frames = 40u;
            frame_set_bench_mode(true);
        } else if (strncmp(a, "--bench=", 8) == 0) {
            s_bench_frames = (uint32_t)strtoul(a + 8, nullptr, 10);
            if (s_bench_frames < 4u) s_bench_frames = 4u;
            frame_set_bench_mode(true);
        } else {
            fprintf(stderr, "[CinemaSanctuary] Unknown option '%s'\n", a);
            return -1;
        }
    }
    return 0;
}

static int cinema_init(VulkanContext *vk, RingCqeFn forward_cqe, void *forward_user) {
    (void)forward_cqe;
    (void)forward_user;
    if (vk == nullptr) {
        return -1;
    }
    SanctuaryGeometry geo = {0};
    if (sanctuary_geo_build(&geo) != 0) {
        return -1;
    }
    int rc = cinema_renderer_init(vk, &s_ren, &geo);
    sanctuary_geo_free(&geo);
    if (rc != 0) {
        return -1;
    }
    s_vk          = vk;
    s_bench_done  = 0u;
    s_gpu_sum_us  = 0.0;
    s_gpu_samples = 0u;
    s_last_ts_seq = 0u;
    return 0;
}

static void cinema_shutdown(VulkanContext *vk) {
    VulkanContext *ctx = (vk != nullptr) ? vk : s_vk;
    cinema_renderer_shutdown(ctx, &s_ren);
    s_vk = nullptr;
}

static float sanctuary_floor_height(float x, float z, float cur_eye_y) {
    // Mid-landing at top of lower flight
    if (z >= 10.21f) {
        return 3.072f;
    }
    // Upper return flight (only snap up if the player already ascended onto the landing!)
    if (x < -0.88f && z >= 5.55f && cur_eye_y > 3.25f) {
        float t = fmaxf(0.0f, fminf(1.0f, (10.21f - z) / (10.21f - 5.55f)));
        return 3.072f + t * 2.25f;
    }
    // Main 16-step ascending concrete staircase (smooth continuous ramp!)
    if (z >= 4.80f && x >= -0.92f && x <= 1.28f) {
        float t = fmaxf(0.0f, fminf(1.0f, (z - 4.80f) / (10.21f - 4.80f)));
        return t * 3.072f;
    }
    // Right mossy concrete curb beside stairs
    if (z >= 4.95f && x > 1.28f) {
        return 0.65f;
    }
    // Ground mossy path & gentle wildflower banks
    return 0.14f * fmaxf(0.0f, fabsf(x) - 0.55f) * fmaxf(0.0f, 1.0f - z / 6.8f);
}

static bool cinema_move_keys_held(void) {
    return pointer_key_down(KEY_UP) || pointer_key_down(KEY_DOWN) ||
           pointer_key_down(KEY_LEFT) || pointer_key_down(KEY_RIGHT) ||
           pointer_key_down(KEY_PAGEUP) || pointer_key_down(KEY_PAGEDOWN) ||
           pointer_key_down(KEY_COMMA) || pointer_key_down(KEY_DOT);
}

static void compute_camera(float eye[3], float target[3]) {
    float spd = sqrtf(s_cam_vel[0] * s_cam_vel[0] + s_cam_vel[2] * s_cam_vel[2]);
    // Scale idle sway & step bob proportionally with posture height (rock-steady at 0.30 m macro!)
    float h_ratio = fmaxf(0.22f, fminf(1.0f, s_cfg.body_height / 1.80f));
    float sway_x = (s_cfg.animate && spd < 0.08f) ? (0.040f * h_ratio * sinf(s_time_s * 0.38f)) : 0.0f;
    float sway_y = (s_cfg.animate && spd < 0.08f)
        ? (0.022f * h_ratio * cosf(s_time_s * 0.52f))
        : (0.028f * h_ratio * sinf(s_walk_phase * 2.0f) * fminf(1.0f, spd * 0.6f));

    eye[0] = fmaxf(-2.14f, fminf(2.14f, s_cam_pos[0] + sway_x));
    eye[1] = fmaxf( 0.24f, fminf(4.68f, s_cam_pos[1] + sway_y));
    eye[2] = fmaxf(-1.35f, fminf(11.88f, s_cam_pos[2]));

    float dist = 8.2f;
    float cp   = cosf(s_cam_pitch);
    float sp   = sinf(s_cam_pitch);
    float sy   = sinf(s_cam_yaw);
    float cy   = cosf(s_cam_yaw);
    target[0]  = eye[0] + sy * cp * dist;
    target[1]  = eye[1] + sp * dist;
    target[2]  = eye[2] + cy * cp * dist;
}

static void cinema_record_compute(VkCommandBuffer cmd, uint32_t heat_dt, bool draw_live) {
    (void)heat_dt;
    if (!draw_live || s_vk == nullptr || !s_ren.ready) {
        return;
    }
    float eye[3], target[3];
    compute_camera(eye, target);
    cinema_renderer_render_hdr(s_vk, cmd, &s_ren, eye, target, s_fov_deg, s_time_s,
                               &s_cfg, s_fb_w, s_fb_h);
}

static void cinema_draw(VkCommandBuffer cmd, uint32_t width, uint32_t height, bool draw_live) {
    if (width > 0u && height > 0u) {
        s_fb_w = width;
        s_fb_h = height;
    }
    if (!draw_live || s_vk == nullptr || !s_ren.ready) {
        return;
    }

    uint64_t comp_ns = 0u, rend_ns = 0u, tot_ns = 0u, seq = 0u;
    frame_gpu_raw_ns(&comp_ns, &rend_ns, &tot_ns, &seq);
    if (seq != s_last_ts_seq && tot_ns > 0ull) {
        s_last_ts_seq = seq;
        float ms = (float)((double)tot_ns * 1.0e-6);
        s_gpu_ms_ema = s_gpu_ms_ema * 0.85f + ms * 0.15f;
        if (s_gpu_ms_ema > 0.1f) {
            s_fps_ema = s_fps_ema * 0.85f + (1000.0f / s_gpu_ms_ema) * 0.15f;
        }
        if (s_bench_frames > 0u && s_bench_done >= 5u) {
            s_gpu_sum_us += (double)tot_ns * 1.0e-3;
            s_gpu_samples++;
        }
    }

    cinema_renderer_composite(s_vk, cmd, &s_ren, VK_FORMAT_B8G8R8A8_SRGB,
                              &s_cfg, width, height, s_time_s, s_fps_ema, s_gpu_ms_ema);

    if (s_bench_frames > 0u) {
        s_bench_done++;
        if (s_bench_done >= s_bench_frames) {
            double avg_ms = (s_gpu_samples > 0u) ? ((s_gpu_sum_us / (double)s_gpu_samples) / 1000.0) : (double)s_gpu_ms_ema;
            GoldGpuDrivenStats gd = {0};
            gold_gpu_driven_read_stats(&s_ren.gpu_driven, &gd);
            uint32_t hiz_tot = gd.arch_hiz_culled;
            printf("[BenchCinemaSanctuary] res=%ux%u frames=%u avg_gpu_ms=%.2f hiz=%u vis=%u/%u(p1=%u,p2=%u,lod0=%u,lod1=%u) cull(frust=%u,hiz=%u,subpx=%u) draws(p1=%u,p2=%u) hw=%s\n",
                   width, height, s_bench_done, avg_ms,
                   s_cfg.hiz_cull_on ? 1u : 0u,
                   gd.p1_visible + gd.p2_visible, gd.total_instances,
                   gd.p1_visible, gd.p2_visible, gd.lod0_visible, gd.lod1_visible,
                   gd.frustum_culled, hiz_tot, gd.subpixel_culled,
                   gd.p1_draw_calls, gd.p2_draw_calls,
                   gold_profile_name());
            fflush(stdout);
            (void)kill(getpid(), SIGTERM);
        }
    }
}

static bool cinema_advance(uint32_t time_ms, const FrameStep *step) {
    (void)time_ms;
    float dt = (step != nullptr && step->sim_dt_ms > 0u)
        ? fminf(0.05f, (float)step->sim_dt_ms * 0.001f)
        : 0.008f;

    bool changed = false;
    if (s_cfg.animate) {
        s_time_s += dt;
        changed = true;
    }

    // Smooth Arrow-Key Exploration (walk forward/back, strafe left/right, climb stairs & landing!)
    // Holding Alt + Arrows (or ,/.) turns camera purely from the keyboard as well.
    const bool alt_look = pointer_key_down(KEY_LEFTALT) || pointer_key_down(KEY_RIGHTALT);
    float raw_up_dn = (pointer_key_down(KEY_UP)    ? 1.0f : 0.0f) - (pointer_key_down(KEY_DOWN) ? 1.0f : 0.0f);
    float raw_rt_lt = (pointer_key_down(KEY_RIGHT) ? 1.0f : 0.0f) - (pointer_key_down(KEY_LEFT) ? 1.0f : 0.0f);
    float kb_turn   = (pointer_key_down(KEY_DOT)   ? 1.0f : 0.0f) - (pointer_key_down(KEY_COMMA) ? 1.0f : 0.0f);

    float in_fwd    = alt_look ? 0.0f : raw_up_dn;
    float in_strafe = alt_look ? 0.0f : raw_rt_lt;
    float in_vert   = (pointer_key_down(KEY_PAGEUP) ? 1.0f : 0.0f) - (pointer_key_down(KEY_PAGEDOWN) ? 1.0f : 0.0f);

    if (alt_look) {
        if (fabsf(raw_rt_lt) > 0.01f) {
            s_cam_yaw += raw_rt_lt * 1.85f * dt;
            changed = true;
        }
        if (fabsf(raw_up_dn) > 0.01f) {
            s_cam_pitch = fmaxf(-1.22f, fminf(1.22f, s_cam_pitch + raw_up_dn * 1.35f * dt));
            changed = true;
        }
    }
    if (fabsf(kb_turn) > 0.01f) {
        s_cam_yaw += kb_turn * 1.85f * dt;
        changed = true;
    }

    float in_len = sqrtf(in_fwd * in_fwd + in_strafe * in_strafe);
    if (in_len > 1.0f) {
        in_fwd    /= in_len;
        in_strafe /= in_len;
    }

    const bool  fast       = pointer_key_down(KEY_LEFTSHIFT) || pointer_key_down(KEY_RIGHTSHIFT);
    // Natural posture-aware speed (smoothly slower when crawling low at 0.30 m among flowers)
    const float h_t        = (s_cfg.body_height - k_body_height_min) / (k_body_height_max - k_body_height_min);
    const float post_scale = 0.55f + 0.45f * h_t;
    const float speed      = (fast ? 3.85f : 1.95f) * post_scale;
    const float sy    = sinf(s_cam_yaw);
    const float cy    = cosf(s_cam_yaw);
    // Horizontal forward = (sin(yaw), cos(yaw)); horizontal right = (cos(yaw), -sin(yaw))
    const float goal_vx = (sy * in_fwd + cy * in_strafe) * speed;
    const float goal_vz = (cy * in_fwd - sy * in_strafe) * speed;

    const float blend = 1.0f - expf(-10.5f * dt);
    s_cam_vel[0] += (goal_vx - s_cam_vel[0]) * blend;
    s_cam_vel[2] += (goal_vz - s_cam_vel[2]) * blend;

    if (fabsf(in_vert) > 0.01f) {
        set_body_height(s_cfg.body_height + in_vert * 1.15f * dt, true);
        changed = true;
    }

    if (s_cfg.height_toast_s > 0.0f) {
        s_cfg.height_toast_s = fmaxf(0.0f, s_cfg.height_toast_s - dt);
        changed = true;
    }

    const float cur_spd = sqrtf(s_cam_vel[0] * s_cam_vel[0] + s_cam_vel[2] * s_cam_vel[2]);
    if (cur_spd > 0.002f) {
        float nx = fmaxf(-2.14f, fminf(2.14f, s_cam_pos[0] + s_cam_vel[0] * dt));
        float nz = fmaxf(-1.35f, fminf(11.88f, s_cam_pos[2] + s_cam_vel[2] * dt));
        // Prevent walking sideways through the left stair balustrade drop-off unless on landing
        if (s_cam_pos[1] < 2.6f && nz > 5.2f && s_cam_pos[0] >= -0.92f && nx < -0.84f) {
            nx = -0.84f;
        }
        s_cam_pos[0] = nx;
        s_cam_pos[2] = nz;
        s_walk_phase += cur_spd * dt * 2.6f;
        changed = true;
    } else {
        s_cam_vel[0] = 0.0f;
        s_cam_vel[2] = 0.0f;
    }

    // Smoothly track floor / concrete stairs / landing height + human body eye height (0.30..2.00 m)
    float floor_y  = sanctuary_floor_height(s_cam_pos[0], s_cam_pos[2], s_cam_pos[1]);
    float target_y = fmaxf(floor_y + 0.26f, fminf(4.68f, floor_y + s_cfg.eye_height));
    if (fabsf(target_y - s_cam_pos[1]) > 0.001f) {
        s_cam_pos[1] += (target_y - s_cam_pos[1]) * (1.0f - expf(-9.5f * dt));
        changed = true;
    }

    return changed || s_bench_frames > 0u;
}

static bool cinema_busy(void) {
    float cur_spd = fabsf(s_cam_vel[0]) + fabsf(s_cam_vel[2]);
    float floor_y = sanctuary_floor_height(s_cam_pos[0], s_cam_pos[2], s_cam_pos[1]);
    float goal_y  = fmaxf(floor_y + 0.26f, fminf(4.68f, floor_y + s_cfg.eye_height));
    return s_cfg.animate || s_bench_frames > 0u || cinema_move_keys_held() ||
           cur_spd > 0.002f || fabsf(goal_y - s_cam_pos[1]) > 0.002f ||
           s_cfg.height_toast_s > 0.0f;
}

static bool cinema_click(float origin_x, float origin_y) {
    (void)origin_x; (void)origin_y;
    return false;
}

static bool cinema_drag(float dx, float dy, uint32_t buttons) {
    if ((buttons & (ENG_BUTTON_LEFT | ENG_BUTTON_RIGHT)) == 0u) {
        return false;
    }
    // Full 360-degree look-around so you can climb the stairs & turn around on the landing!
    s_cam_yaw   += dx * 0.0032f;
    s_cam_pitch  = fmaxf(-1.22f, fminf(1.22f, s_cam_pitch - dy * 0.0030f));
    return true;
}

static bool cinema_scroll(float steps) {
    // Dolly smoothly forward/backward along horizontal facing direction
    const float sy = sinf(s_cam_yaw);
    const float cy = cosf(s_cam_yaw);
    s_cam_pos[0] = fmaxf(-2.14f, fminf(2.14f, s_cam_pos[0] + sy * steps * 0.42f));
    s_cam_pos[2] = fmaxf(-1.35f, fminf(11.88f, s_cam_pos[2] + cy * steps * 0.42f));
    return true;
}

static bool cinema_key(uint32_t code, EngineKeyContext *ctx) {
    switch (code) {
        case KEY_ESC:
        case KEY_Q:
            engine_request_quit(ctx, "quit");
            return false;
        case KEY_V: s_cfg.volumetrics_on = !s_cfg.volumetrics_on; return true;
        case KEY_B: s_cfg.dof_on         = !s_cfg.dof_on;         return true;
        case KEY_C: s_cfg.caustics_on    = !s_cfg.caustics_on;    return true;
        case KEY_W: s_cfg.water_on       = !s_cfg.water_on;       return true;
        case KEY_M: s_cfg.motes_on       = !s_cfg.motes_on;       return true;
        case KEY_O:
            s_cfg.hiz_cull_on = !s_cfg.hiz_cull_on;
            gold_gpu_driven_invalidate_history(&s_ren.gpu_driven);
            return true;
        case KEY_H: s_cfg.show_hud       = !s_cfg.show_hud;       return true;
        case KEY_SPACE: s_cfg.animate    = !s_cfg.animate;        return true;
        case KEY_LEFTBRACE:  s_cfg.sun_yaw_offset -= 0.08f;       return true;
        case KEY_RIGHTBRACE: s_cfg.sun_yaw_offset += 0.08f;       return true;
        case KEY_F: s_cfg.focus_dist = fmaxf(0.45f, s_cfg.focus_dist - 0.35f); return true;
        case KEY_G: s_cfg.focus_dist = fminf(11.0f, s_cfg.focus_dist + 0.35f); return true;
        // Discrete human body-height degrees (0.30 m .. 2.00 m)
        case KEY_1: set_body_height(k_height_degrees[0], true); return true;
        case KEY_2: set_body_height(k_height_degrees[1], true); return true;
        case KEY_3: set_body_height(k_height_degrees[2], true); return true;
        case KEY_4: set_body_height(k_height_degrees[3], true); return true;
        case KEY_5: set_body_height(k_height_degrees[4], true); return true;
        case KEY_6: set_body_height(k_height_degrees[5], true); return true;
        case KEY_7: set_body_height(k_height_degrees[6], true); return true;
        case KEY_Z:
        case KEY_MINUS:
            step_body_height(-1);
            return true;
        case KEY_X:
        case KEY_EQUAL:
            step_body_height(+1);
            return true;
        case KEY_R:
            set_body_height(1.80f, true);
            gold_gpu_driven_invalidate_history(&s_ren.gpu_driven);
            s_cam_pos[0] = 0.04f; s_cam_pos[1] = s_cfg.eye_height; s_cam_pos[2] = 0.18f;
            s_cam_vel[0] = 0.0f;  s_cam_vel[1] = 0.0f;             s_cam_vel[2] = 0.0f;
            s_walk_phase = 0.0f;
            s_cam_yaw    = 0.0f;  s_cam_pitch  = 0.045f;
            s_cfg.sun_yaw_offset = 0.0f; s_cfg.focus_dist = 4.8f;
            return true;
        default:
            return false;
    }
}

static uint8_t cinema_route_key(uint32_t key) {
    switch (key) {
        case KEY_UP: case KEY_DOWN: case KEY_LEFT: case KEY_RIGHT:
        case KEY_LEFTSHIFT: case KEY_RIGHTSHIFT:
        case KEY_LEFTALT: case KEY_RIGHTALT:
        case KEY_COMMA: case KEY_DOT:
        case KEY_PAGEUP: case KEY_PAGEDOWN:
            return ENGINE_KEY_HOLD;
        case KEY_ESC: case KEY_Q: case KEY_V: case KEY_B: case KEY_C:
        case KEY_W: case KEY_M: case KEY_O: case KEY_H: case KEY_SPACE:
        case KEY_LEFTBRACE: case KEY_RIGHTBRACE: case KEY_F: case KEY_G: case KEY_R:
        case KEY_1: case KEY_2: case KEY_3: case KEY_4: case KEY_5: case KEY_6: case KEY_7:
        case KEY_Z: case KEY_X: case KEY_MINUS: case KEY_EQUAL:
            return ENGINE_KEY_TAP;
        default:
            return ENGINE_KEY_IGNORE;
    }
}

static const EngineApp s_cinema_app = {
    .help           = "Cinema Sanctuary (Tier 3 Real-Time) — [Arrows] Walk/Climb Stairs, [1-7/Z/X/-/=/PgUp/PgDn] Body Height (0.3-2.0m), [Drag] Look 360, [H] HUD, [R] Reset.",
    .configure      = cinema_configure,
    .init           = cinema_init,
    .shutdown       = cinema_shutdown,
    .record_compute = cinema_record_compute,
    .draw           = cinema_draw,
    .advance        = cinema_advance,
    .busy           = cinema_busy,
    .click          = cinema_click,
    .drag           = cinema_drag,
    .scroll         = cinema_scroll,
    .key            = cinema_key,
    .camera_active  = cinema_move_keys_held,
    .route_key      = cinema_route_key,
};

const EngineApp *engine_app(void) {
    return &s_cinema_app;
}
