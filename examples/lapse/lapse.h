#ifndef LAPSE_GAME_H
#define LAPSE_GAME_H

#include <stdint.h>

// ============================================================================
// MARS 418: THE QUIET EARTH
// A Lapse-style 2D swipe-decision sci-fi comedy & mystery game built directly
// on the C23 + Vulkan 1.4 BDA EngineApp seam (zero 3D bloat, zero WSI).
// ============================================================================

typedef enum LapsePillar : uint8_t {
    PILLAR_BIO  = 0u, // Biosphere / O2 / Pod Life-Support
    PILLAR_CREW = 1u, // Expedition Crew & Awakened Human Trust
    PILLAR_SI   = 2u, // Earth Super Intelligence Alignment & Security
    PILLAR_MARS = 3u, // Martian High Council Backing & Supply
    PILLAR_COUNT = 4u,
} LapsePillar;

typedef enum LapseCharId : uint8_t {
    CHAR_DREAMER  = 0u, // Young Mars Dreamer / Expedition Commander (You)
    CHAR_GRANDPA  = 1u, // "Great Sage" Great-Great-Grandpa Hologram
    CHAR_TUTOR    = 2u, // Tutor Vex (Mars Propaganda Academy)
    CHAR_SENATOR  = 3u, // High Councilor Vance (Mars Aristocracy)
    CHAR_ENGINEER = 4u, // Mira (Exhausted Chief Mechanic)
    CHAR_SI_WARDEN = 5u,// A.E.G.I.S.-7 (Earth Super Intelligence)
    CHAR_SI_NURSE = 6u, // L.U.L.L.A.B.Y.-9 (Stasis Caretaker SI)
    CHAR_POD      = 7u, // Sleeper Pod #4,812,009 (Zero-State Human)
    CHAR_BLACKBOX = 8u, // Year-0 Charred Flight Recorder
    CHAR_DRONE    = 9u, // BEEP-04 (700-Year Janitor Bot)
    CHAR_COUNT    = 10u,
} LapseCharId;

typedef enum LapseAct : uint8_t {
    ACT_MARS  = 0u, // Act I: Mars Year 418 (Dream, Propaganda & Launch)
    ACT_EARTH = 1u, // Act II: The Quiet Earth (Zero-State Pods & Polite SIs)
    ACT_TRUTH = 2u, // Act III: The 700-Year Truth & Orbital Reckoning
} LapseAct;

typedef enum LapseScreen : uint8_t {
    SCR_TITLE   = 0u,
    SCR_PLAYING = 1u,
    SCR_ENDING  = 2u,
} LapseScreen;

typedef enum LapseEndingId : uint8_t {
    END_NONE           = 0u,
    END_BIO_LOW        = 1u,  // 0% Bio: Chewy radioactive dust soup
    END_BIO_HIGH       = 2u,  // 100% Bio: Over-oxygenated carnivorous moss
    END_CREW_LOW       = 3u,  // 0% Crew: Mutiny + commemorative Grandpa mug
    END_CREW_HIGH      = 4u,  // 100% Crew: Cult of the Dreamer blocks airlock
    END_SI_LOW         = 5u,  // 0% SI: Vault domes drop, chaos floods in
    END_SI_HIGH        = 6u,  // 100% SI: Mandatory 700-year naptime for you
    END_MARS_LOW       = 7u,  // 0% Mars: Cut off & erased from textbooks
    END_MARS_HIGH      = 8u,  // 100% Mars: Luxury condos over Sleeper Vaults
    END_TRUE_MORNING   = 9u,  // True Ending: Expose Mars + Safe Awakening
    END_NEW_SAGE       = 10u, // Dark Irony: Bury the truth, become next Sage
    END_FIVE_MORE_MIN  = 11u, // Cozy Secret: Climb into a pod for 50-year nap
    END_BEEP_REPUBLIC  = 12u, // Chaos Secret: BEEP-04 cleans up Earth & Mars
    END_COUNT          = 13u,
} LapseEndingId;

// Persistent narrative & conspiracy flags
enum : uint32_t {
    LFLAG_NONE          = 0u,
    LFLAG_INTRO_DONE    = 1u << 0u,
    LFLAG_TOOK_WIPER    = 1u << 1u, // Accepted Vance's "delete Earth servers" stick
    LFLAG_LAUNCHED      = 1u << 2u, // Left Mars -> Act II: Quiet Earth
    LFLAG_MET_AEGIS     = 1u << 3u, // Met A.E.G.I.S.-7 at the dome airlock
    LFLAG_SAW_PODS      = 1u << 4u, // Witnessed Zero-State Coma Pods (no Matrix!)
    LFLAG_CLUE_WAR      = 1u << 5u, // Truth Shard 1: Politicians fueled nuclear war
    LFLAG_CLUE_ESCAPE   = 1u << 6u, // Truth Shard 2: "Sages" stole the Escape Arks
    LFLAG_CLUE_PACT     = 1u << 7u, // Truth Shard 3: Earthlings asked SIs to guard them
    LFLAG_BEEP_FRIEND   = 1u << 8u, // Complimented BEEP-04
    LFLAG_BEEP_UPGRADE  = 1u << 9u, // Gave BEEP-04 executive mop clearance
    LFLAG_POD_CURIOUS   = 1u << 10u,// Asked L.U.L.L.A.B.Y.-9 how comfy the pods are
    LFLAG_VANCE_PANIC   = 1u << 11u,// Vance knows you found the Black Box
    LFLAG_FLEET_ARRIVED = 1u << 12u,// Mars Orbital Override Fleet in Earth orbit (Act III)
    LFLAG_BURNED_BOX    = 1u << 13u,// Destroyed the Black Box for Vance
    LFLAG_SI_ALLY       = 1u << 14u,// Earned A.E.G.I.S.-7 full trust
};

enum : uint32_t {
    LAPSE_MAX_CARDS     = 64u,
    LAPSE_MAX_PARTICLES = 96u,
};

typedef struct LapseChoice {
    const char   *label;          // Short stamp shown on card + side button
    int8_t        delta[PILLAR_COUNT];
    uint32_t      set_flags;
    uint32_t      clr_flags;
    uint16_t      next_card_id;   // 0 = normal scheduler, else immediate follow-up card
    LapseEndingId trigger_ending; // END_NONE unless direct story ending
    const char   *toast;          // Optional one-line consequence banner
} LapseChoice;

typedef struct LapseCard {
    uint16_t    id;
    LapseAct    act;
    LapseCharId speaker;
    uint8_t     priority;     // Higher priority beats lower when eligible
    uint32_t    req_flags;    // All bits must be set
    uint32_t    forbid_flags; // None of these bits may be set
    uint8_t     min_turn;
    bool        repeatable;
    const char *prompt;
    LapseChoice left;
    LapseChoice right;
} LapseCard;

typedef struct LapseCharInfo {
    const char *name;
    const char *role;
    float       accent[3];
    float       bg_tint[3];
} LapseCharInfo;

typedef struct LapseEndingInfo {
    LapseEndingId id;
    const char   *tag;
    const char   *title;
    const char   *epitaph;
    LapseCharId   portrait;
    float         tint[3];
    bool          is_victory;
} LapseEndingInfo;

typedef struct LapseParticle {
    float x, y;
    float vx, vy;
    float life, max_life;
    float size;
    float r, g, b, a;
} LapseParticle;

typedef struct LapseGame {
    LapseScreen   screen;
    LapseAct      act;
    uint32_t      turn;
    float         mars_year;          // Starts at 418.0, advances ~0.18 Martian yr/decision
    uint32_t      best_turns;

    int32_t       pillars[PILLAR_COUNT];         // True integer stats [0..100]
    float         disp_pillars[PILLAR_COUNT];    // Smoothly lerped visual bars [0..100]
    float         pillar_flash[PILLAR_COUNT];    // [-1..+1] red/green impact flash decay

    uint32_t      flags;
    uint64_t      seen_cards_mask;               // Bitmask of non-repeatable card indices played
    uint16_t      last_card_id;
    const LapseCard *cur_card;

    LapseEndingId ending;
    uint16_t      endings_found_mask;            // Bit (ending_id) set once discovered

    // Toast consequence banner
    char          toast_text[160];
    float         toast_timer;

    // Tactile card spring physics (in pixels relative to card home center)
    float         card_x;
    float         card_y;
    float         card_vx;
    float         card_vy;
    float         card_rot;
    float         card_scale;
    float         card_enter_t;                  // 0 -> 1 pop-in for fresh card

    // Flying-out committed card ghost
    bool          fly_active;
    LapseCharId   fly_char;
    float         fly_x, fly_y, fly_vx, fly_vy, fly_rot, fly_alpha;
    int32_t       fly_dir;                       // -1 left, +1 right

    // Input & preview state
    bool          dragging;
    bool          drag_suppressed;               // Suppress accidental drag after a button click until mouse release
    float         drag_x;
    float         drag_y;
    float         drag_vx;                       // Instantaneous horizontal flick velocity (px/s)
    int32_t       key_preview_dir;               // -1, 0, +1 (keyboard nudge preview)
    int32_t       hover_btn;                     // -1 left btn, +1 right btn, 2 center/action, 0 none
    float         hover_x, hover_y;              // Last pointer pos in centered coords

    // Atmospheric backdrop blend & juice
    float         clock_s;
    float         bg_earth_t;                    // 0 = Mars rust, 1 = Quiet Earth teal
    float         bg_dawn_t;                     // 0 -> 1 golden sunrise on True Ending
    float         shake_t;
    float         shake_amp;
    uint32_t      rng_state;

    // Particles
    LapseParticle particles[LAPSE_MAX_PARTICLES];
    uint32_t      particle_count;
} LapseGame;

// Data catalog queries
const LapseCharInfo   *lapse_char_info(LapseCharId id);
const LapseEndingInfo *lapse_ending_info(LapseEndingId id);
uint32_t               lapse_deck_count(void);
const LapseCard       *lapse_deck_at(uint32_t index);
const LapseCard       *lapse_deck_find(uint16_t id);

// Core simulation API (pure C23, testable standalone)
void     lapse_sim_init(LapseGame *g, uint32_t seed);
void     lapse_sim_start_run(LapseGame *g);
void     lapse_sim_commit_choice(LapseGame *g, bool choose_right);
bool     lapse_sim_step(LapseGame *g, float dt_s, bool left_btn_down);
bool     lapse_sim_is_busy(const LapseGame *g);
uint32_t lapse_sim_truth_count(const LapseGame *g);
uint32_t lapse_sim_endings_found(const LapseGame *g);
float    lapse_sim_swipe_norm(const LapseGame *g); // [-1..+1] live swipe ratio

#endif /* LAPSE_GAME_H */
