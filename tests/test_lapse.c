#include "lapse.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static int s_failures = 0;

#define CHECK(cond)                                                         \
    do {                                                                    \
        if (!(cond)) {                                                      \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            s_failures++;                                                   \
        }                                                                   \
    } while (0)

static void test_catalog_integrity(void) {
    uint32_t total = lapse_deck_count();
    CHECK(total >= 30u && total <= LAPSE_MAX_CARDS);

    for (uint32_t i = 0u; i < CHAR_COUNT; ++i) {
        const LapseCharInfo *ci = lapse_char_info((LapseCharId)i);
        CHECK(ci != nullptr && ci->name != nullptr && ci->name[0] != '\0');
        CHECK(ci->role != nullptr && ci->role[0] != '\0');
    }

    for (uint32_t i = 1u; i < END_COUNT; ++i) {
        const LapseEndingInfo *ei = lapse_ending_info((LapseEndingId)i);
        CHECK(ei != nullptr && ei->id == (LapseEndingId)i);
        CHECK(ei->title != nullptr && ei->title[0] != '\0');
        CHECK(ei->epitaph != nullptr && ei->epitaph[0] != '\0');
    }

    for (uint32_t i = 0u; i < total; ++i) {
        const LapseCard *c = lapse_deck_at(i);
        CHECK(c != nullptr);
        if (c == nullptr) continue;
        CHECK(c->id != 0u);
        CHECK(c->speaker < CHAR_COUNT);
        CHECK(c->act <= ACT_TRUTH);
        CHECK(c->prompt != nullptr && strlen(c->prompt) >= 20u);
        CHECK(c->left.label != nullptr && c->left.label[0] != '\0');
        CHECK(c->right.label != nullptr && c->right.label[0] != '\0');
        CHECK(c->left.trigger_ending < END_COUNT);
        CHECK(c->right.trigger_ending < END_COUNT);

        if (c->left.next_card_id != 0u) {
            CHECK(lapse_deck_find(c->left.next_card_id) != nullptr);
        }
        if (c->right.next_card_id != 0u) {
            CHECK(lapse_deck_find(c->right.next_card_id) != nullptr);
        }
        // Verify unique IDs across entire deck
        for (uint32_t j = i + 1u; j < total; ++j) {
            const LapseCard *other = lapse_deck_at(j);
            CHECK(other != nullptr && other->id != c->id);
        }
    }
}

static void test_swipe_physics_and_run_flow(void) {
    LapseGame g = {0};
    lapse_sim_init(&g, 418u);
    CHECK(g.screen == SCR_TITLE);

    lapse_sim_start_run(&g);
    CHECK(g.screen == SCR_PLAYING);
    CHECK(g.act == ACT_MARS);
    CHECK(g.cur_card != nullptr && g.cur_card->id == 101u);
    for (uint32_t i = 0u; i < PILLAR_COUNT; ++i) {
        CHECK(g.pillars[i] == 50);
    }

    // Drag card past right swipe threshold and release -> commits right choice -> chains to card 102
    g.dragging = true;
    g.drag_x   = 180.0f;
    g.card_x   = 150.0f;
    (void)lapse_sim_step(&g, 0.016f, false); // Release!
    CHECK(g.turn == 1u);
    CHECK(g.fly_active);
    CHECK(g.cur_card != nullptr && g.cur_card->id == 102u);

    // Step springs forward until settled
    for (int k = 0; k < 200; ++k) {
        (void)lapse_sim_step(&g, 0.016f, false);
    }
    CHECK(!g.fly_active);
    CHECK(fabsf(g.card_x) < 1.0f);
    CHECK(g.card_enter_t >= 0.99f);
}

static void test_pillar_collapse_and_story_endings(void) {
    LapseGame g = {0};
    lapse_sim_init(&g, 99u);
    lapse_sim_start_run(&g);

    // Force BIO to 2 and pick a negative-BIO option on card 105 -> triggers END_BIO_LOW
    g.pillars[PILLAR_BIO] = 2;
    g.cur_card = lapse_deck_find(105u);
    CHECK(g.cur_card != nullptr);
    lapse_sim_commit_choice(&g, true); // Right choice: -10 BIO
    CHECK(g.screen == SCR_ENDING);
    CHECK(g.ending == END_BIO_LOW);
    CHECK(lapse_sim_endings_found(&g) == 1u);

    // Restart run -> ending discovery bitmask must persist!
    lapse_sim_start_run(&g);
    CHECK(g.screen == SCR_PLAYING);
    CHECK(lapse_sim_endings_found(&g) == 1u);

    // Trigger True Ending via climax card 304
    g.act   = ACT_TRUTH;
    g.flags = LFLAG_LAUNCHED | LFLAG_CLUE_WAR | LFLAG_CLUE_ESCAPE | LFLAG_CLUE_PACT | LFLAG_FLEET_ARRIVED;
    CHECK(lapse_sim_truth_count(&g) == 3u);
    g.cur_card = lapse_deck_find(304u);
    CHECK(g.cur_card != nullptr);
    lapse_sim_commit_choice(&g, false); // Left choice: OPEN THE PODS!
    CHECK(g.screen == SCR_ENDING);
    CHECK(g.ending == END_TRUE_MORNING);
    CHECK(lapse_sim_endings_found(&g) == 2u);
    CHECK(lapse_ending_info(g.ending)->is_victory);
}

int main(void) {
    test_catalog_integrity();
    test_swipe_physics_and_run_flow();
    test_pillar_collapse_and_story_endings();
    if (s_failures != 0) {
        fprintf(stderr, "test_lapse: %d failure(s)\n", s_failures);
        return 1;
    }
    printf("test_lapse: all checks passed (%u cards, %u endings verified)\n",
           lapse_deck_count(), (uint32_t)(END_COUNT - 1u));
    return 0;
}
