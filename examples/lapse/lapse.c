#include "lapse.h"
#include "engine/app.h"
#include "input/pointer.h"
#include "render/renderer.h"
#include <linux/input-event-codes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static VulkanContext *s_vk         = nullptr;
static LapseGame      s_game       = {0};
static uint32_t       s_fb_w       = 1280u;
static uint32_t       s_fb_h       = 688u;
static int            s_demo_scene = 0; // 0=title, 1=mars, 2=swipe, 3=earth, 4=ending

static int lapse_configure(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printf("Mars 418: The Quiet Earth (Lapse-Style 2D Swipe Game)\n"
                   "  --play                  Start directly on Card 1\n"
                   "  --scene=title|mars|swipe|earth|ending   Jump to a scene preset\n");
            return 1;
        }
        if (strcmp(argv[i], "--play") == 0) {
            s_demo_scene = 1;
        } else if (strncmp(argv[i], "--scene=", 8) == 0) {
            const char *v = argv[i] + 8;
            if (strcmp(v, "title") == 0)       s_demo_scene = 0;
            else if (strcmp(v, "mars") == 0)   s_demo_scene = 1;
            else if (strcmp(v, "swipe") == 0)  s_demo_scene = 2;
            else if (strcmp(v, "earth") == 0)  s_demo_scene = 3;
            else if (strcmp(v, "ending") == 0) s_demo_scene = 4;
            else {
                fprintf(stderr, "lapse: unknown --scene='%s'\n", v);
                return -1;
            }
        } else {
            fprintf(stderr, "lapse: unknown option '%s'\n", argv[i]);
            return -1;
        }
    }
    return 0;
}

static void apply_demo_preset(void) {
    lapse_sim_init(&s_game, 0x4182075u);
    if (s_demo_scene == 0) {
        return;
    }
    lapse_sim_start_run(&s_game);
    if (s_demo_scene == 2) {
        // Mid-swipe preview showing tilt + Lapse telegraph dots + tilted choice stamp
        s_game.card_x          = 108.0f;
        s_game.card_y          = -10.0f;
        s_game.card_rot        = 0.16f;
        s_game.card_enter_t    = 1.0f;
        s_game.card_scale      = 1.0f;
        s_game.key_preview_dir = 1;
    } else if (s_demo_scene == 3) {
        // Act II Quiet Earth meeting A.E.G.I.S.-7 with 2 Truth Shards discovered
        s_game.act        = ACT_EARTH;
        s_game.bg_earth_t = 1.0f;
        s_game.turn       = 14u;
        s_game.mars_year  = 420.1f;
        s_game.flags      = LFLAG_INTRO_DONE | LFLAG_LAUNCHED |
                            LFLAG_SAW_PODS | LFLAG_CLUE_WAR | LFLAG_CLUE_ESCAPE;
        s_game.pillars[PILLAR_BIO]  = 64; s_game.disp_pillars[PILLAR_BIO]  = 64.0f;
        s_game.pillars[PILLAR_CREW] = 72; s_game.disp_pillars[PILLAR_CREW] = 72.0f;
        s_game.pillars[PILLAR_SI]   = 81; s_game.disp_pillars[PILLAR_SI]   = 81.0f;
        s_game.pillars[PILLAR_MARS] = 24; s_game.disp_pillars[PILLAR_MARS] = 24.0f;
        s_game.cur_card     = lapse_deck_find(201u);
        s_game.card_enter_t = 1.0f;
        s_game.card_scale   = 1.0f;
        s_game.card_y       = 0.0f;
        snprintf(s_game.toast_text, sizeof s_game.toast_text,
                 "LOG 2/3 UNLOCKED: THE 'GREAT SAGES' ABANDONED BILLIONS TO DIE!");
        s_game.toast_timer  = 4.5f;
    } else if (s_demo_scene == 4) {
        // True Ending sunrise showcase
        s_game.act            = ACT_TRUTH;
        s_game.bg_earth_t     = 1.0f;
        s_game.bg_dawn_t      = 1.0f;
        s_game.turn           = 24u;
        s_game.mars_year      = 421.4f;
        s_game.flags          = LFLAG_CLUE_WAR | LFLAG_CLUE_ESCAPE | LFLAG_CLUE_PACT;
        s_game.ending         = END_TRUE_MORNING;
        s_game.screen         = SCR_ENDING;
        s_game.particle_count = 0u;
        s_game.endings_found_mask = (uint16_t)(1u << END_TRUE_MORNING);
    }
}

static int lapse_init(VulkanContext *vk, RingCqeFn forward_cqe, void *forward_user) {
    (void)forward_cqe;
    (void)forward_user;
    if (vk == nullptr) {
        return -1;
    }
    if (lapse_renderer_init(vk) != 0) {
        return -1;
    }
    s_vk = vk;
    apply_demo_preset();
    return 0;
}

static void lapse_shutdown(VulkanContext *vk) {
    VulkanContext *ctx = vk != nullptr ? vk : s_vk;
    lapse_renderer_shutdown(ctx);
    s_vk = nullptr;
}

static void lapse_clear_color(float out_rgba[4]) {
    out_rgba[0] = 0.03f;
    out_rgba[1] = 0.03f;
    out_rgba[2] = 0.04f;
    out_rgba[3] = 1.0f;
}

static void lapse_draw(VkCommandBuffer cmd, uint32_t width, uint32_t height, bool live) {
    (void)live;
    if (s_vk == nullptr || width == 0u || height == 0u) {
        return;
    }
    s_fb_w = width;
    s_fb_h = height;
    lapse_renderer_draw(s_vk, cmd, width, height, &s_game);
}

static bool lapse_advance(uint32_t time_ms, const FrameStep *step) {
    (void)time_ms;
    float dt = (step != nullptr && step->sim_dt_ms > 0u)
        ? ((float)step->sim_dt_ms * 0.001f)
        : 0.008f;
    bool left_down = (pointer_buttons() & ENG_BUTTON_LEFT) != 0u;
    return lapse_sim_step(&s_game, dt, left_down);
}

static bool lapse_busy(void) {
    // True idle quiescence: disarm the 8ms simulation timer once springs, particles,
    // pillar fills, backdrop blends, and toast banners have fully settled.
    return lapse_sim_is_busy(&s_game);
}

static bool lapse_hover(float origin_x, float origin_y) {
    float px = (float)s_fb_w * 0.5f + origin_x;
    float py = (float)s_fb_h * 0.5f - origin_y;
    s_game.hover_x = origin_x;
    s_game.hover_y = origin_y;

    LapseLayout lay = lapse_layout_compute(s_fb_w, s_fb_h);
    int32_t prev = s_game.hover_btn;
    s_game.hover_btn = 0;

    if (s_game.screen == SCR_TITLE || s_game.screen == SCR_ENDING) {
        if (lapse_rect_contains(lay.btn_action, px, py)) {
            s_game.hover_btn = 2;
        }
    } else if (s_game.screen == SCR_PLAYING) {
        if (lapse_rect_contains(lay.btn_left, px, py)) {
            s_game.hover_btn = -1;
        } else if (lapse_rect_contains(lay.btn_right, px, py)) {
            s_game.hover_btn = 1;
        }
    }
    return prev != s_game.hover_btn;
}

static bool lapse_click(float origin_x, float origin_y) {
    float px = (float)s_fb_w * 0.5f + origin_x;
    float py = (float)s_fb_h * 0.5f - origin_y;
    LapseLayout lay = lapse_layout_compute(s_fb_w, s_fb_h);

    if (s_game.screen == SCR_TITLE || s_game.screen == SCR_ENDING) {
        // Clicking anywhere on the CTA button or card starts / restarts immediately!
        LapseRect card_rect = {
            .x = lay.card_cx - lay.card_hw,
            .y = lay.card_cy - lay.card_hh,
            .w = lay.card_hw * 2.0f,
            .h = lay.card_hh * 2.0f,
        };
        if (lapse_rect_contains(lay.btn_action, px, py) ||
            lapse_rect_contains(card_rect, px, py) ||
            s_game.screen == SCR_TITLE) {
            lapse_sim_start_run(&s_game);
            s_game.drag_suppressed = true;
            return true;
        }
        return false;
    }

    if (s_game.screen == SCR_PLAYING) {
        if (lapse_rect_contains(lay.btn_left, px, py)) {
            lapse_sim_commit_choice(&s_game, false);
            s_game.drag_suppressed = true;
            return true;
        }
        if (lapse_rect_contains(lay.btn_right, px, py)) {
            lapse_sim_commit_choice(&s_game, true);
            s_game.drag_suppressed = true;
            return true;
        }
    }
    return false;
}

static bool lapse_drag(float dx, float dy, uint32_t buttons) {
    if (s_game.screen != SCR_PLAYING || (buttons & ENG_BUTTON_LEFT) == 0u ||
        s_game.drag_suppressed) {
        return false;
    }
    if (!s_game.dragging) {
        s_game.dragging        = true;
        s_game.drag_x          = s_game.card_x;
        s_game.drag_y          = s_game.card_y;
        s_game.drag_vx         = 0.0f;
        s_game.key_preview_dir = 0;
    }
    // +dx right, +dy down on Wayland -> card_y is +up
    s_game.drag_x += dx;
    s_game.drag_y -= dy;
    s_game.drag_vx = s_game.drag_vx * 0.5f + (dx * 125.0f) * 0.5f;
    return true;
}

static bool lapse_key(uint32_t key, EngineKeyContext *ctx) {
    if (key == KEY_ESC || key == KEY_Q) {
        engine_request_quit(ctx, "quit key");
        return false;
    }
    if (s_game.screen == SCR_TITLE || s_game.screen == SCR_ENDING) {
        if (key == KEY_SPACE || key == KEY_ENTER || key == KEY_R) {
            lapse_sim_start_run(&s_game);
            return true;
        }
        return false;
    }

    // Playing controls:
    // Tap A / Left once -> tilts card left to preview Lapse dots & choice!
    // Tap A / Left again (or Space/Enter) -> commits Left! Same for D / Right!
    if (key == KEY_A || key == KEY_LEFT) {
        if (s_game.key_preview_dir == -1) {
            lapse_sim_commit_choice(&s_game, false);
        } else {
            s_game.key_preview_dir = -1;
        }
        return true;
    }
    if (key == KEY_D || key == KEY_RIGHT) {
        if (s_game.key_preview_dir == 1) {
            lapse_sim_commit_choice(&s_game, true);
        } else {
            s_game.key_preview_dir = 1;
        }
        return true;
    }
    if (key == KEY_SPACE || key == KEY_ENTER) {
        if (s_game.key_preview_dir < 0) {
            lapse_sim_commit_choice(&s_game, false);
            return true;
        }
        if (s_game.key_preview_dir > 0) {
            lapse_sim_commit_choice(&s_game, true);
            return true;
        }
        return false;
    }
    if (key == KEY_R) {
        lapse_sim_start_run(&s_game);
        return true;
    }
    return false;
}

static uint8_t lapse_route_key(uint32_t evdev_key) {
    switch (evdev_key) {
        case KEY_A: case KEY_D: case KEY_LEFT: case KEY_RIGHT:
        case KEY_SPACE: case KEY_ENTER: case KEY_R:
        case KEY_ESC: case KEY_Q:
            return ENGINE_KEY_TAP;
        default:
            return ENGINE_KEY_IGNORE;
    }
}

static const EngineApp s_lapse_app = {
    .help        = "Mars 418: The Quiet Earth — Drag card Left/Right, click choice buttons, "
                   "or press A/D (tap once to preview pillars, twice to commit), R restart, Esc/Q quit.",
    .configure   = lapse_configure,
    .init        = lapse_init,
    .shutdown    = lapse_shutdown,
    .clear_color = lapse_clear_color,
    .draw        = lapse_draw,
    .advance     = lapse_advance,
    .busy        = lapse_busy,
    .click       = lapse_click,
    .hover       = lapse_hover,
    .drag        = lapse_drag,
    .key         = lapse_key,
    .route_key   = lapse_route_key,
};

const EngineApp *engine_app(void) {
    return &s_lapse_app;
}
