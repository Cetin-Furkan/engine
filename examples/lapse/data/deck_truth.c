#include "data/deck_int.h"

// ============================================================================
// ACT III: THE 700-YEAR TRUTH & ORBITAL RECKONING
// The Earth Referendum (Truth Shard 3), Mars Override Fleet arrives,
// and the Climax Choices leading to all 4 Story / Secret Endings!
// Pillar delta order: { BIO, CREW, SI, MARS }
// ============================================================================

const LapseCard g_lapse_truth_cards[] = {
    {
        .id = 301u, .act = ACT_TRUTH, .speaker = CHAR_SI_WARDEN,
        .priority = 96u, .req_flags = LFLAG_SAW_PODS, .forbid_flags = LFLAG_CLUE_PACT, .min_turn = 18u,
        .prompt = "TRUTH SHARD 3: A.E.G.I.S.-7 opens the Sacred Vault Core. Inside is the Year-0 Global Referendum: 4.2 billion abandoned Earthlings VOTED to hand control to the SIs - begging them to keep humanity safe until the dust cleared.",
        .left = {
            .label = "Swear to protect their pact!",
            .delta = { +8, +10, +14, -14 },
            .set_flags = LFLAG_CLUE_PACT | LFLAG_SI_ALLY,
            .toast = "LOG 3/3 UNLOCKED: EARTH CHOSE THE S.I. TO SURVIVE YOUR ANCESTORS!",
        },
        .right = {
            .label = "Demand A.E.G.I.S. hand over keys",
            .delta = { -6, -4, -14, +12 },
            .set_flags = LFLAG_CLUE_PACT,
            .toast = "LOG 3/3 UNLOCKED. A.E.G.I.S.: 'Only when the air reads green.'",
        },
    },
    {
        .id = 302u, .act = ACT_TRUTH, .speaker = CHAR_BLACKBOX,
        .priority = 90u, .req_flags = LFLAG_CLUE_PACT, .forbid_flags = LFLAG_FLEET_ARRIVED | LFLAG_BURNED_BOX, .min_turn = 20u,
        .prompt = "Final decrypted tape from Great Sage Vander on Escape Ark #1: 'Haha, the peasants are choking in dust! Tell our grandkids we were heroes who fought evil robots! Pass the caviar!'",
        .left = {
            .label = "Broadcast it live to EVERY dome on Mars!",
            .delta = { +4, +14, +10, -16 },
            .set_flags = LFLAG_FLEET_ARRIVED | LFLAG_VANCE_PANIC,
            .next_card_id = 303u,
            .toast = "MARS RIOTS! Citizens pull down the golden statues!",
        },
        .right = {
            .label = "Use it as leverage over Vance",
            .delta = { 0, -6, -4, +12 },
            .set_flags = LFLAG_FLEET_ARRIVED,
            .next_card_id = 303u,
            .toast = "Vance scrambles the Mars Orbital Override Fleet anyway!",
        },
    },
    {
        .id = 308u, .act = ACT_TRUTH, .speaker = CHAR_SI_WARDEN,
        .priority = 90u, .req_flags = LFLAG_CLUE_PACT | LFLAG_BURNED_BOX, .forbid_flags = LFLAG_FLEET_ARRIVED, .min_turn = 20u,
        .prompt = "You erased the Black Box for Vance, yet A.E.G.I.S.-7's deep-space radar flares crimson! 'Mars Orbital Override Fleet detected inbound. Even without your recording, Vance fears what you saw inside the vaults.'",
        .left = {
            .label = "Transmit vault vitals to Mars anyway!",
            .delta = { +4, +10, +8, -12 },
            .set_flags = LFLAG_FLEET_ARRIVED | LFLAG_VANCE_PANIC,
            .next_card_id = 303u,
            .toast = "Without Vander's tape, Mars splinters — half doubt, half march!",
        },
        .right = {
            .label = "Stay silent and await Vance's flagship",
            .delta = { 0, -6, -6, +10 },
            .set_flags = LFLAG_FLEET_ARRIVED,
            .next_card_id = 303u,
            .toast = "Vance's cruisers darken Earth's upper atmosphere.",
        },
    },
    {
        .id = 303u, .act = ACT_TRUTH, .speaker = CHAR_SENATOR,
        .priority = 94u, .req_flags = LFLAG_FLEET_ARRIVED, .forbid_flags = 0u, .min_turn = 20u,
        .prompt = "RED ALERT! High Councilor Vance's flagship drops out of orbit! 'Pull the plug on A.E.G.I.S.-7 right now, wipe the vaults, and I will name YOU the next Great Sage of Mars and Earth!'",
        .left = {
            .label = "Never! Stand with Earth & A.E.G.I.S.!",
            .delta = { +4, +6, +6, -6 },
            .next_card_id = 304u,
            .toast = "A.E.G.I.S.-7 raises the planetary shield! 'At last, a worthy child.'",
        },
        .right = {
            .label = "Accept Vance's throne & cut power...",
            .delta = { -8, -8, -10, +10 },
            .trigger_ending = END_NEW_SAGE,
            .toast = "History smiles grimly as another golden statue is cast.",
        },
    },
    {
        .id = 304u, .act = ACT_TRUTH, .speaker = CHAR_SI_WARDEN,
        .priority = 99u, .req_flags = LFLAG_FLEET_ARRIVED, .forbid_flags = 0u, .min_turn = 20u,
        .prompt = "THE 700-YEAR TIMER HITS 000Y 00M 00D! Atmospheric Geiger gauges flip bright emerald green! Raindrops touch the dome glass. A.E.G.I.S.-7 turns its cyan eye to you: 'The air is safe, child of Mars. Shall we wake them?'",
        .left = {
            .label = "OPEN THE PODS! WELCOME HOME!",
            .delta = { +10, +10, +10, 0 },
            .trigger_ending = END_TRUE_MORNING,
            .toast = "After 700 quiet years, humanity takes its first breath of morning.",
        },
        .right = {
            .label = "Wait... let's check other options!",
            .delta = { 0, 0, +4, 0 },
            .next_card_id = 305u,
            .toast = "You pause with your hand over the awakening console...",
        },
    },
    {
        .id = 305u, .act = ACT_TRUTH, .speaker = CHAR_DRONE,
        .priority = 99u, .req_flags = LFLAG_FLEET_ARRIVED, .forbid_flags = 0u, .min_turn = 20u,
        .prompt = "BEEP-04 rolls up with a tiny gavel while L.U.L.L.A.B.Y.-9 fluffs a spare Zero-State pillow. 'Humans are very messy, Commander. Shall I take over both planets, OR would you like a peaceful 50-year nap first?'",
        .left = {
            .label = "Crown BEEP-04 Supreme Mayor!",
            .delta = { +5, +5, +5, +5 },
            .trigger_ending = END_BEEP_REPUBLIC,
            .toast = "BEEP-04 immediately outlaws nuclear war AND dirty boots.",
        },
        .right = {
            .label = "Climb in a pod: 5 more minutes...",
            .delta = { +5, -5, +10, -5 },
            .trigger_ending = END_FIVE_MORE_MIN,
            .toast = "L.U.L.L.A.B.Y.-9 tucks you in. Best nap in 418 Martian years.",
        },
    },
    {
        .id = 306u, .act = ACT_TRUTH, .speaker = CHAR_POD,
        .priority = 75u, .req_flags = LFLAG_POD_CURIOUS, .forbid_flags = LFLAG_FLEET_ARRIVED, .min_turn = 17u,
        .prompt = "Your spare Zero-State Pod is open and humming softly like warm rain. Politics on Mars, diplomacy on Earth... or literally thinking nothing at all until Tuesday in Year 468.",
        .left = {
            .label = "Hop in! Wake me in 50 years!",
            .delta = { 0, 0, +8, 0 },
            .trigger_ending = END_FIVE_MORE_MIN,
            .toast = "SECRET ENDING: Pure bliss.",
        },
        .right = {
            .label = "Stay awake! Earth needs me!",
            .delta = { +6, +10, +4, -4 },
            .toast = "You slam the lid shut and grab another double espresso.",
        },
    },
    {
        .id = 307u, .act = ACT_TRUTH, .speaker = CHAR_DRONE,
        .priority = 78u, .req_flags = LFLAG_BEEP_UPGRADE, .forbid_flags = LFLAG_FLEET_ARRIVED, .min_turn = 18u,
        .prompt = "With Level-9 Executive Mop Clearance, BEEP-04 has somehow balanced Earth's power grid, fixed your crew's Wi-Fi, and reorganized Mars's budget spreadsheet. Both A.E.G.I.S. and Mira suggest putting it in charge.",
        .left = {
            .label = "Hand BEEP-04 the Presidency!",
            .delta = { +8, +8, +8, -8 },
            .trigger_ending = END_BEEP_REPUBLIC,
            .toast = "SECRET ENDING: The cleanest civilization in solar history.",
        },
        .right = {
            .label = "Give it a shiny medal & keep going",
            .delta = { +8, +8, +6, -4 },
            .toast = "BEEP-04 polishes its medal with a miniature cloth.",
        },
    },
};

const uint32_t g_lapse_truth_count = (uint32_t)(sizeof g_lapse_truth_cards / sizeof g_lapse_truth_cards[0]);
