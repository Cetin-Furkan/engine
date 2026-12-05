#include "lapse.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static constexpr float k_swipe_commit_px = 115.0f;
static constexpr float k_swipe_max_px    = 260.0f;
static constexpr float k_card_spring_k   = 220.0f;
static constexpr float k_card_spring_c   = 25.0f;

static float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static uint32_t rng_next(uint32_t *state) {
    uint32_t x = *state;
    if (x == 0u) {
        x = 0x9E3779B9u;
    }
    x ^= x << 13u;
    x ^= x >> 17u;
    x ^= x << 5u;
    *state = x;
    return x;
}

static float rng_f01(uint32_t *state) {
    return (float)(rng_next(state) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static void spawn_burst(LapseGame *g, float cx, float cy, uint32_t count,
                        float r, float gc, float b, float speed) {
    for (uint32_t i = 0u; i < count; ++i) {
        if (g->particle_count >= LAPSE_MAX_PARTICLES) {
            break;
        }
        float ang = rng_f01(&g->rng_state) * 6.283185307f;
        float spd = speed * (0.45f + 0.85f * rng_f01(&g->rng_state));
        float ml  = 0.45f + 0.55f * rng_f01(&g->rng_state);
        // Spawn sparks along an outer halo ring so they frame the card without covering the portrait!
        float ring_r = 128.0f + 24.0f * rng_f01(&g->rng_state);
        g->particles[g->particle_count++] = (LapseParticle){
            .x        = cx + cosf(ang) * ring_r,
            .y        = cy + sinf(ang) * (ring_r * 0.85f),
            .vx       = cosf(ang) * spd,
            .vy       = sinf(ang) * spd + 50.0f,
            .life     = ml,
            .max_life = ml,
            .size     = 4.0f + 5.0f * rng_f01(&g->rng_state),
            .r        = r,
            .g        = gc,
            .b        = b,
            .a        = 0.90f,
        };
    }
}

static int32_t deck_index_of(const LapseCard *c) {
    if (c == nullptr) {
        return -1;
    }
    uint32_t total = lapse_deck_count();
    for (uint32_t i = 0u; i < total; ++i) {
        if (lapse_deck_at(i) == c) {
            return (int32_t)i;
        }
    }
    return -1;
}

static bool card_is_seen(const LapseGame *g, uint32_t idx) {
    if (idx >= 64u) {
        return false;
    }
    return (g->seen_cards_mask & (1ull << idx)) != 0ull;
}

static void mark_card_seen(LapseGame *g, const LapseCard *c) {
    int32_t idx = deck_index_of(c);
    if (idx >= 0 && idx < 64 && !c->repeatable) {
        g->seen_cards_mask |= (1ull << (uint32_t)idx);
    }
}

static const LapseCard *pick_next_card(LapseGame *g, uint16_t forced_id) {
    if (forced_id != 0u) {
        const LapseCard *forced = lapse_deck_find(forced_id);
        if (forced != nullptr) {
            return forced;
        }
    }

    const uint32_t total = lapse_deck_count();
    uint32_t best_prio   = 0u;
    uint32_t cand_idx[LAPSE_MAX_CARDS];
    uint32_t cand_count  = 0u;

    // Pass 1: Look for eligible cards in the active act or unlocked higher act
    for (uint32_t i = 0u; i < total; ++i) {
        const LapseCard *c = lapse_deck_at(i);
        if (c == nullptr) {
            continue;
        }
        if (c->id == g->last_card_id) {
            continue;
        }
        if (!c->repeatable && card_is_seen(g, i)) {
            continue;
        }
        if (g->turn < (uint32_t)c->min_turn) {
            continue;
        }
        if ((g->flags & c->req_flags) != c->req_flags) {
            continue;
        }
        if ((g->flags & c->forbid_flags) != 0u) {
            continue;
        }
        // Keep Act I cards strictly before launch, and Act II/III after launch
        if ((g->flags & LFLAG_LAUNCHED) == 0u && c->act != ACT_MARS) {
            continue;
        }
        if ((g->flags & LFLAG_LAUNCHED) != 0u && c->act == ACT_MARS) {
            continue;
        }

        // Story-critical cards (priority >= 65) always outrank ambient filler cards.
        // Ambient cards (priority < 65) share one randomized pool so runs feel fresh!
        uint32_t eff_prio = (c->priority >= 65u) ? (uint32_t)c->priority : 50u;
        if (eff_prio > best_prio) {
            best_prio  = eff_prio;
            cand_count = 0u;
            cand_idx[cand_count++] = i;
        } else if (eff_prio == best_prio && cand_count < LAPSE_MAX_CARDS) {
            cand_idx[cand_count++] = i;
        }
    }

    if (cand_count > 0u) {
        uint32_t pick = rng_next(&g->rng_state) % cand_count;
        return lapse_deck_at(cand_idx[pick]);
    }

    // Fallback: any repeatable card matching the active Act (Mars before launch, Earth/Truth after launch)
    const bool launched = (g->flags & LFLAG_LAUNCHED) != 0u;
    for (uint32_t i = 0u; i < total; ++i) {
        const LapseCard *c = lapse_deck_at(i);
        if (c == nullptr || !c->repeatable || c->id == g->last_card_id) {
            continue;
        }
        if (!launched && c->act != ACT_MARS) {
            continue;
        }
        if (launched && c->act == ACT_MARS) {
            continue;
        }
        if ((g->flags & c->req_flags) != c->req_flags) {
            continue;
        }
        if ((g->flags & c->forbid_flags) != 0u) {
            continue;
        }
        return c;
    }
    return lapse_deck_at(0u);
}

static LapseEndingId check_pillar_collapse(const LapseGame *g) {
    if (g->pillars[PILLAR_BIO]  <= 0)   return END_BIO_LOW;
    if (g->pillars[PILLAR_BIO]  >= 100) return END_BIO_HIGH;
    if (g->pillars[PILLAR_CREW] <= 0)   return END_CREW_LOW;
    if (g->pillars[PILLAR_CREW] >= 100) return END_CREW_HIGH;
    if (g->pillars[PILLAR_SI]   <= 0)   return END_SI_LOW;
    if (g->pillars[PILLAR_SI]   >= 100) return END_SI_HIGH;
    if (g->pillars[PILLAR_MARS] <= 0)   return END_MARS_LOW;
    if (g->pillars[PILLAR_MARS] >= 100) return END_MARS_HIGH;
    return END_NONE;
}

static void trigger_ending(LapseGame *g, LapseEndingId eid) {
    g->ending = eid;
    g->screen = SCR_ENDING;
    if ((uint32_t)eid < 16u) {
        g->endings_found_mask |= (uint16_t)(1u << (uint32_t)eid);
    }
    if (g->turn > g->best_turns) {
        g->best_turns = g->turn;
    }
    const LapseEndingInfo *ei = lapse_ending_info(eid);
    g->shake_t   = ei->is_victory ? 0.22f : 0.45f;
    g->shake_amp = ei->is_victory ? 6.0f  : 14.0f;
    spawn_burst(g, 0.0f, 30.0f, 36u, ei->tint[0], ei->tint[1], ei->tint[2], 290.0f);
}

void lapse_sim_init(LapseGame *g, uint32_t seed) {
    if (g == nullptr) {
        return;
    }
    *g = (LapseGame){
        .screen     = SCR_TITLE,
        .act        = ACT_MARS,
        .mars_year  = 418.0f,
        .card_scale = 1.0f,
        .card_enter_t = 1.0f,
        .rng_state  = seed != 0u ? seed : 0x418E4271u,
    };
    for (uint32_t i = 0u; i < PILLAR_COUNT; ++i) {
        g->pillars[i]      = 50;
        g->disp_pillars[i] = 50.0f;
    }
    g->cur_card = lapse_deck_find(101u);
}

void lapse_sim_start_run(LapseGame *g) {
    if (g == nullptr) {
        return;
    }
    const uint16_t keep_endings = g->endings_found_mask;
    const uint32_t keep_best    = g->best_turns;
    const uint32_t keep_rng     = rng_next(&g->rng_state);
    const float    keep_clock   = g->clock_s;

    *g = (LapseGame){
        .screen             = SCR_PLAYING,
        .act                = ACT_MARS,
        .turn               = 0u,
        .mars_year          = 418.0f,
        .best_turns         = keep_best,
        .endings_found_mask = keep_endings,
        .rng_state          = keep_rng,
        .clock_s            = keep_clock,
        .card_scale         = 0.88f,
        .card_enter_t       = 0.0f,
        .card_y             = -42.0f,
    };
    for (uint32_t i = 0u; i < PILLAR_COUNT; ++i) {
        g->pillars[i]      = 50;
        g->disp_pillars[i] = 50.0f;
    }
    g->cur_card = lapse_deck_find(101u);
    if (g->cur_card == nullptr) {
        g->cur_card = lapse_deck_at(0u);
    }
    snprintf(g->toast_text, sizeof g->toast_text,
             "Drag card left/right or press A / D to decide. Keep all 4 pillars between 1 and 99!");
    g->toast_timer = 5.0f;
    spawn_burst(g, 0.0f, 10.0f, 18u, 0.96f, 0.56f, 0.24f, 170.0f);
}

void lapse_sim_commit_choice(LapseGame *g, bool choose_right) {
    if (g == nullptr || g->screen != SCR_PLAYING || g->cur_card == nullptr) {
        return;
    }
    const LapseCard   *card   = g->cur_card;
    const LapseChoice *choice = choose_right ? &card->right : &card->left;

    // Launch flying-out ghost of the current card for tactile swipe juice
    g->fly_active = true;
    g->fly_char   = card->speaker;
    g->fly_x      = g->card_x;
    g->fly_y      = g->card_y;
    g->fly_vx     = (choose_right ? 1.0f : -1.0f) * 1450.0f;
    g->fly_vy     = 140.0f;
    g->fly_rot    = g->card_rot;
    g->fly_alpha  = 1.0f;
    g->fly_dir    = choose_right ? 1 : -1;

    // Apply pillar deltas & flashes
    bool big_hit = false;
    for (uint32_t i = 0u; i < PILLAR_COUNT; ++i) {
        int32_t d = (int32_t)choice->delta[i];
        int32_t v = g->pillars[i] + d;
        if (v < 0)   v = 0;
        if (v > 100) v = 100;
        g->pillars[i] = v;
        if (d > 0) {
            g->pillar_flash[i] = clampf((float)d / 12.0f, 0.45f, 1.0f);
        } else if (d < 0) {
            g->pillar_flash[i] = -clampf((float)(-d) / 12.0f, 0.45f, 1.0f);
            if (d <= -12) {
                big_hit = true;
            }
        }
    }

    // Emit choice burst particles matching character accent
    const LapseCharInfo *ci = lapse_char_info(card->speaker);
    spawn_burst(g, choose_right ? 140.0f : -140.0f, 10.0f, 16u,
                ci->accent[0], ci->accent[1], ci->accent[2], 220.0f);

    if (big_hit) {
        g->shake_t   = 0.24f;
        g->shake_amp = 8.0f;
    }

    // Update story flags & act progression
    g->flags |= choice->set_flags;
    g->flags &= ~choice->clr_flags;
    if ((g->flags & LFLAG_CLUE_PACT) != 0u || (g->flags & LFLAG_FLEET_ARRIVED) != 0u) {
        g->act = ACT_TRUTH;
    } else if ((g->flags & LFLAG_LAUNCHED) != 0u) {
        g->act = ACT_EARTH;
    } else {
        g->act = ACT_MARS;
    }

    // Toast feedback banner
    if (choice->toast != nullptr && choice->toast[0] != '\0') {
        snprintf(g->toast_text, sizeof g->toast_text, "%s", choice->toast);
        g->toast_timer = 4.6f;
    }

    mark_card_seen(g, card);
    g->last_card_id = card->id;
    g->turn++;
    g->mars_year += 0.14f;
    if (g->turn > g->best_turns) {
        g->best_turns = g->turn;
    }

    // Reset drag/preview & pop next card smoothly from below
    g->dragging        = false;
    g->drag_x          = 0.0f;
    g->drag_y          = 0.0f;
    g->drag_vx         = 0.0f;
    g->key_preview_dir = 0;
    g->card_x          = 0.0f;
    g->card_y          = -44.0f;
    g->card_vx         = 0.0f;
    g->card_vy         = 140.0f;
    g->card_rot        = 0.0f;
    g->card_scale      = 0.86f;
    g->card_enter_t    = 0.0f;

    // 1. Direct narrative climax / secret ending takes priority
    if (choice->trigger_ending != END_NONE) {
        trigger_ending(g, choice->trigger_ending);
        return;
    }

    // 2. Classic Lapse pillar collapse (0% or 100%)
    LapseEndingId collapse = check_pillar_collapse(g);
    if (collapse != END_NONE) {
        trigger_ending(g, collapse);
        return;
    }

    // 3. Schedule next card
    g->cur_card = pick_next_card(g, choice->next_card_id);
}

bool lapse_sim_step(LapseGame *g, float dt_s, bool left_btn_down) {
    if (g == nullptr) {
        return false;
    }
    if (dt_s < 0.0f) dt_s = 0.0f;
    if (dt_s > 0.05f) dt_s = 0.05f;
    g->clock_s += dt_s;

    // Clear click-drag suppression once the mouse button is released
    if (g->drag_suppressed && !left_btn_down) {
        g->drag_suppressed = false;
    }

    // Detect mouse button release after dragging or fast-flicking a card!
    if (g->dragging && !left_btn_down) {
        const float rel_card_x = g->card_x;
        const float rel_drag_x = g->drag_x;
        const float rel_vx     = g->drag_vx;
        g->dragging = false;
        g->drag_vx  = 0.0f;
        const float peak_x = (fabsf(rel_drag_x) > fabsf(rel_card_x)) ? rel_drag_x : rel_card_x;
        const bool  fast_flick = (fabsf(rel_drag_x) >= 60.0f && fabsf(rel_vx) >= 480.0f &&
                                  (rel_drag_x * rel_vx) > 0.0f);
        if (g->screen == SCR_PLAYING && (fabsf(peak_x) >= k_swipe_commit_px || fast_flick)) {
            lapse_sim_commit_choice(g, peak_x > 0.0f);
        }
    }

    // Decay instantaneous drag velocity during holds
    if (g->dragging) {
        g->drag_vx *= clampf(1.0f - dt_s * 14.0f, 0.0f, 1.0f);
    }

    // Card target & spring physics
    if (g->screen == SCR_PLAYING) {
        if (g->dragging) {
            float tx = clampf(g->drag_x, -k_swipe_max_px, k_swipe_max_px);
            float ty = clampf(g->drag_y * 0.25f, -45.0f, 45.0f) - fabsf(tx) * 0.09f;
            float follow = clampf(dt_s * 24.0f, 0.0f, 1.0f);
            g->card_x += (tx - g->card_x) * follow;
            g->card_y += (ty - g->card_y) * follow;
            g->card_vx = 0.0f;
            g->card_vy = 0.0f;
        } else {
            // Keyboard nudge preview or hover button preview tilts card toward that choice!
            float target_x = 0.0f;
            if (g->key_preview_dir != 0) {
                target_x = (float)g->key_preview_dir * 72.0f;
            } else if (g->hover_btn == -1) {
                target_x = -46.0f;
            } else if (g->hover_btn == 1) {
                target_x = 46.0f;
            }
            float target_y = -fabsf(target_x) * 0.06f;
            float ax = (target_x - g->card_x) * k_card_spring_k - g->card_vx * k_card_spring_c;
            float ay = (target_y - g->card_y) * k_card_spring_k - g->card_vy * k_card_spring_c;
            g->card_vx += ax * dt_s;
            g->card_vy += ay * dt_s;
            g->card_x  += g->card_vx * dt_s;
            g->card_y  += g->card_vy * dt_s;
        }
        g->card_rot = clampf(g->card_x * 0.00145f, -0.34f, 0.34f);

        if (g->card_enter_t < 1.0f) {
            g->card_enter_t = clampf(g->card_enter_t + dt_s * 5.2f, 0.0f, 1.0f);
            float ease = 1.0f - powf(1.0f - g->card_enter_t, 3.0f);
            g->card_scale = 0.86f + 0.14f * ease;
        } else {
            g->card_scale = 1.0f;
        }
    }

    // Flying-out committed card ghost
    if (g->fly_active) {
        g->fly_x     += g->fly_vx * dt_s;
        g->fly_y     += g->fly_vy * dt_s;
        g->fly_vy    -= 900.0f * dt_s;
        g->fly_rot   += (float)g->fly_dir * 2.6f * dt_s;
        g->fly_alpha -= dt_s * 3.1f;
        if (g->fly_alpha <= 0.0f) {
            g->fly_active = false;
            g->fly_alpha  = 0.0f;
        }
    }

    // Smooth pillar fill lerp & flash decay
    for (uint32_t i = 0u; i < PILLAR_COUNT; ++i) {
        float target = (float)g->pillars[i];
        g->disp_pillars[i] += (target - g->disp_pillars[i]) * clampf(dt_s * 11.0f, 0.0f, 1.0f);
        if (fabsf(target - g->disp_pillars[i]) < 0.05f) {
            g->disp_pillars[i] = target;
        }
        if (g->pillar_flash[i] > 0.0f) {
            g->pillar_flash[i] = fmaxf(g->pillar_flash[i] - dt_s * 1.9f, 0.0f);
        } else if (g->pillar_flash[i] < 0.0f) {
            g->pillar_flash[i] = fminf(g->pillar_flash[i] + dt_s * 1.9f, 0.0f);
        }
    }

    // Atmospheric palette blend: Mars -> Quiet Earth -> Golden Dawn (True Ending)
    float target_earth = (g->act != ACT_MARS) ? 1.0f : 0.0f;
    float target_dawn  = (g->screen == SCR_ENDING && g->ending == END_TRUE_MORNING) ? 1.0f : 0.0f;
    g->bg_earth_t += (target_earth - g->bg_earth_t) * clampf(dt_s * 1.6f, 0.0f, 1.0f);
    g->bg_dawn_t  += (target_dawn  - g->bg_dawn_t)  * clampf(dt_s * 1.4f, 0.0f, 1.0f);

    if (g->toast_timer > 0.0f) {
        g->toast_timer = fmaxf(g->toast_timer - dt_s, 0.0f);
    }
    if (g->shake_t > 0.0f) {
        g->shake_t = fmaxf(g->shake_t - dt_s, 0.0f);
    }

    // Particle physics
    uint32_t out_n = 0u;
    for (uint32_t i = 0u; i < g->particle_count; ++i) {
        LapseParticle p = g->particles[i];
        p.life -= dt_s;
        if (p.life <= 0.0f) {
            continue;
        }
        p.x  += p.vx * dt_s;
        p.y  += p.vy * dt_s;
        p.vy -= 360.0f * dt_s;
        p.vx *= (1.0f - clampf(dt_s * 1.6f, 0.0f, 0.5f));
        g->particles[out_n++] = p;
    }
    g->particle_count = out_n;

    return true;
}

bool lapse_sim_is_busy(const LapseGame *g) {
    if (g == nullptr) {
        return false;
    }
    if (g->dragging || g->fly_active || g->particle_count > 0u || g->shake_t > 0.0f ||
        g->card_enter_t < 1.0f || g->toast_timer > 0.0f) {
        return true;
    }
    float target_x = 0.0f;
    if (g->key_preview_dir != 0) {
        target_x = (float)g->key_preview_dir * 72.0f;
    } else if (g->hover_btn == -1) {
        target_x = -46.0f;
    } else if (g->hover_btn == 1) {
        target_x = 46.0f;
    }
    float target_y = -fabsf(target_x) * 0.06f;
    if (fabsf(g->card_vx) > 0.5f || fabsf(g->card_vy) > 0.5f ||
        fabsf(g->card_x - target_x) > 0.5f || fabsf(g->card_y - target_y) > 0.5f) {
        return true;
    }
    float target_earth = (g->act != ACT_MARS) ? 1.0f : 0.0f;
    float target_dawn  = (g->screen == SCR_ENDING && g->ending == END_TRUE_MORNING) ? 1.0f : 0.0f;
    if (fabsf(target_earth - g->bg_earth_t) > 0.005f || fabsf(target_dawn - g->bg_dawn_t) > 0.005f) {
        return true;
    }
    for (uint32_t i = 0u; i < PILLAR_COUNT; ++i) {
        if (fabsf(g->pillar_flash[i]) > 0.01f || fabsf((float)g->pillars[i] - g->disp_pillars[i]) > 0.1f) {
            return true;
        }
    }
    return false;
}

uint32_t lapse_sim_truth_count(const LapseGame *g) {
    if (g == nullptr) {
        return 0u;
    }
    uint32_t c = 0u;
    if ((g->flags & LFLAG_CLUE_WAR)    != 0u) c++;
    if ((g->flags & LFLAG_CLUE_ESCAPE) != 0u) c++;
    if ((g->flags & LFLAG_CLUE_PACT)   != 0u) c++;
    return c;
}

uint32_t lapse_sim_endings_found(const LapseGame *g) {
    if (g == nullptr) {
        return 0u;
    }
    uint32_t c = 0u;
    for (uint32_t i = 1u; i < (uint32_t)END_COUNT; ++i) {
        if ((g->endings_found_mask & (1u << i)) != 0u) {
            c++;
        }
    }
    return c;
}

float lapse_sim_swipe_norm(const LapseGame *g) {
    if (g == nullptr || g->screen != SCR_PLAYING) {
        return 0.0f;
    }
    return clampf(g->card_x / k_swipe_commit_px, -1.0f, 1.0f);
}
