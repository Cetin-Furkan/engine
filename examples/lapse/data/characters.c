#include "data/deck_int.h"

static const LapseCharInfo k_chars[CHAR_COUNT] = {
    [CHAR_DREAMER] = {
        .name    = "YOU (KID OF DOME 4)",
        .role    = "Mars-Born Liberator",
        .accent  = { 0.96f, 0.64f, 0.28f },
        .bg_tint = { 0.28f, 0.14f, 0.11f },
    },
    [CHAR_GRANDPA] = {
        .name    = "GREAT SAGE VANDER",
        .role    = "Your Great-Great-Grandpa (Hologram)",
        .accent  = { 0.98f, 0.80f, 0.30f },
        .bg_tint = { 0.26f, 0.20f, 0.08f },
    },
    [CHAR_TUTOR] = {
        .name    = "TUTOR VEX",
        .role    = "Ministry of Heroic History",
        .accent  = { 0.90f, 0.44f, 0.36f },
        .bg_tint = { 0.24f, 0.12f, 0.14f },
    },
    [CHAR_SENATOR] = {
        .name    = "COUNCILOR VANCE",
        .role    = "Mars High Council Chairman",
        .accent  = { 0.92f, 0.28f, 0.34f },
        .bg_tint = { 0.26f, 0.09f, 0.12f },
    },
    [CHAR_ENGINEER] = {
        .name    = "MIRA",
        .role    = "Chief Mechanic (Zero Sleep)",
        .accent  = { 0.95f, 0.72f, 0.26f },
        .bg_tint = { 0.16f, 0.18f, 0.22f },
    },
    [CHAR_SI_WARDEN] = {
        .name    = "A.E.G.I.S.-7",
        .role    = "Earth Super Intelligence",
        .accent  = { 0.22f, 0.88f, 0.96f },
        .bg_tint = { 0.06f, 0.18f, 0.24f },
    },
    [CHAR_SI_NURSE] = {
        .name    = "L.U.L.L.A.B.Y.-9",
        .role    = "Zero-State Stasis Caretaker",
        .accent  = { 0.36f, 0.94f, 0.76f },
        .bg_tint = { 0.07f, 0.21f, 0.19f },
    },
    [CHAR_POD] = {
        .name    = "POD #4,812,009",
        .role    = "700-Year Zero-State Sleeper",
        .accent  = { 0.56f, 0.86f, 0.98f },
        .bg_tint = { 0.08f, 0.16f, 0.25f },
    },
    [CHAR_BLACKBOX] = {
        .name    = "YEAR-0 BLACK BOX",
        .role    = "Charred Pre-War Flight Recorder",
        .accent  = { 0.98f, 0.54f, 0.18f },
        .bg_tint = { 0.22f, 0.12f, 0.07f },
    },
    [CHAR_DRONE] = {
        .name    = "BEEP-04",
        .role    = "Senior Fallout Sweeper Bot",
        .accent  = { 0.76f, 0.94f, 0.32f },
        .bg_tint = { 0.13f, 0.19f, 0.12f },
    },
};

const LapseCharInfo *lapse_char_info(LapseCharId id) {
    if ((uint32_t)id >= (uint32_t)CHAR_COUNT) {
        return &k_chars[CHAR_DREAMER];
    }
    return &k_chars[id];
}

uint32_t lapse_deck_count(void) {
    return g_lapse_mars_count + g_lapse_earth_count + g_lapse_truth_count;
}

const LapseCard *lapse_deck_at(uint32_t index) {
    if (index < g_lapse_mars_count) {
        return &g_lapse_mars_cards[index];
    }
    index -= g_lapse_mars_count;
    if (index < g_lapse_earth_count) {
        return &g_lapse_earth_cards[index];
    }
    index -= g_lapse_earth_count;
    if (index < g_lapse_truth_count) {
        return &g_lapse_truth_cards[index];
    }
    return nullptr;
}

const LapseCard *lapse_deck_find(uint16_t id) {
    if (id == 0u) {
        return nullptr;
    }
    uint32_t total = lapse_deck_count();
    for (uint32_t i = 0u; i < total; ++i) {
        const LapseCard *c = lapse_deck_at(i);
        if (c != nullptr && c->id == id) {
            return c;
        }
    }
    return nullptr;
}
