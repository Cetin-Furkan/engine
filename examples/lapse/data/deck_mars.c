#include "data/deck_int.h"

// ============================================================================
// ACT I: MARS YEAR 418 (approx. 786 Earth years after the Great Fallout)
// Childhood dream, pompous Martian "Great Sage" propaganda, and launch prep.
// Pillar delta order: { BIO, CREW, SI, MARS }
// ============================================================================

const LapseCard g_lapse_mars_cards[] = {
    {
        .id = 101u, .act = ACT_MARS, .speaker = CHAR_DREAMER,
        .priority = 100u, .req_flags = 0u, .forbid_flags = LFLAG_INTRO_DONE, .min_turn = 0u,
        .prompt = "Mars Year 418. Last night you dreamed of real rain and blue skies again. 'One day I will go back to Earth and free humanity from the evil Super Intelligences!' you whisper to your cracked helmet.",
        .left = {
            .label = "Tell the whole dome!",
            .delta = { 0, +10, -5, +5 },
            .set_flags = LFLAG_INTRO_DONE,
            .next_card_id = 102u,
            .toast = "Half the kids cheer. The air recycler sighs.",
        },
        .right = {
            .label = "Keep it secret, train hard",
            .delta = { +5, +5, 0, -5 },
            .set_flags = LFLAG_INTRO_DONE,
            .next_card_id = 102u,
            .toast = "You do 40 pushups in 0.38G. Easy.",
        },
    },
    {
        .id = 102u, .act = ACT_MARS, .speaker = CHAR_TUTOR,
        .priority = 95u, .req_flags = LFLAG_INTRO_DONE, .forbid_flags = LFLAG_LAUNCHED, .min_turn = 1u,
        .prompt = "Class! Salute the golden hologram of your Great-Great-Grandpa, 'Great Sage' Vander, who bravely evacuated humanity to Mars during the Mysterious Unrelated Sky Flash! Quiz: why did Earth fall?",
        .left = {
            .label = "Evil SIs stole Earth!",
            .delta = { 0, +5, -8, +10 },
            .next_card_id = 103u,
            .toast = "Gold star! Tutor Vex beams with pride.",
        },
        .right = {
            .label = "Wait... who fired the nukes?",
            .delta = { 0, +8, +5, -12 },
            .next_card_id = 103u,
            .toast = "Detention! 'Nukes' is not on the syllabus.",
        },
    },
    {
        .id = 103u, .act = ACT_MARS, .speaker = CHAR_GRANDPA,
        .priority = 90u, .req_flags = LFLAG_INTRO_DONE, .forbid_flags = LFLAG_LAUNCHED, .min_turn = 2u,
        .prompt = "The museum hologram of Great Sage Vander glitches for half a second. Instead of a sacred scroll, he appears to be holding a champagne flute on a solid-gold rocket yacht labeled 'TAX WRITE-OFF II'.",
        .left = {
            .label = "Report the glitch!",
            .delta = { 0, -5, -5, +10 },
            .toast = "Technicians rush in and apply extra golden glow.",
        },
        .right = {
            .label = "Save a screenshot",
            .delta = { 0, +6, +6, -8 },
            .toast = "Weird... why did a Sage need a hot tub in orbit?",
        },
    },
    {
        .id = 104u, .act = ACT_MARS, .speaker = CHAR_SENATOR,
        .priority = 80u, .req_flags = LFLAG_INTRO_DONE, .forbid_flags = LFLAG_LAUNCHED, .min_turn = 3u,
        .prompt = "Ten years later, you are Commander of the Dawnbreaker! High Councilor Vance hands you a shiny USB stick. 'Routine antivirus, kid. Plug it into Earth's main archives FIRST. Do NOT read them. Haunted SI viruses!'",
        .left = {
            .label = "Take the 'antivirus'",
            .delta = { 0, -4, -10, +14 },
            .set_flags = LFLAG_TOOK_WIPER,
            .toast = "Label on the back says: HISTORY_SHREDDER_V9.",
        },
        .right = {
            .label = "Decline politely",
            .delta = { +4, +8, +6, -12 },
            .toast = "Vance's campaign smile twitches violently.",
        },
    },
    {
        .id = 105u, .act = ACT_MARS, .speaker = CHAR_ENGINEER,
        .priority = 70u, .req_flags = LFLAG_INTRO_DONE, .forbid_flags = LFLAG_LAUNCHED, .min_turn = 3u,
        .prompt = "Chief Mechanic Mira bangs a wrench against the Dawnbreaker hull. 'We have cargo weight for EITHER extra rad-scrubbers OR the 900-kilo brass statue of your Great-Grandpa the Council insisted we plant on Earth.'",
        .left = {
            .label = "Ditch the statue, pack filters",
            .delta = { +14, +8, 0, -12 },
            .toast = "Mira sheds one tear of pure hydraulic joy.",
        },
        .right = {
            .label = "Bring Great-Grandpa's statue",
            .delta = { -10, -4, -4, +14 },
            .toast = "The statue takes up the entire kitchen.",
        },
    },
    {
        .id = 106u, .act = ACT_MARS, .speaker = CHAR_DREAMER,
        .priority = 65u, .req_flags = LFLAG_INTRO_DONE, .forbid_flags = LFLAG_LAUNCHED, .min_turn = 4u,
        .prompt = "Mars Dome 4's oxygen gardens smell like wet socks today. Your crew asks if Earth's air is truly safe after 418 Martian years - that is nearly 786 Earth years since the dust fell.",
        .left = {
            .label = "Promise blue skies soon!",
            .delta = { -4, +12, 0, +4 },
            .toast = "Morale skyrockets. Hopefully the Geiger counters agree.",
        },
        .right = {
            .label = "Tell them to keep helmets sealed",
            .delta = { +10, -4, +4, 0 },
            .toast = "Smart. Glowing lungs are terribly out of fashion.",
        },
    },
    {
        .id = 107u, .act = ACT_MARS, .speaker = CHAR_ENGINEER,
        .priority = 60u, .req_flags = LFLAG_INTRO_DONE, .forbid_flags = LFLAG_LAUNCHED, .min_turn = 5u,
        .prompt = "Wait a second, Commander. I cracked our ship's old booster serial numbers. The original Mars 'Rescue Arks' had 14 VIP lounges, a golf simulator, and zero seats for regular Earth citizens...",
        .left = {
            .label = "Shh! Keep digging quietly",
            .delta = { 0, +8, +8, -8 },
            .toast = "Mira hides the schematics inside the espresso machine.",
        },
        .right = {
            .label = "Maybe Sages needed golf?",
            .delta = { 0, -6, -4, +10 },
            .toast = "Mira stares at you for nine uncomfortable seconds.",
        },
    },
    {
        .id = 108u, .act = ACT_MARS, .speaker = CHAR_SENATOR,
        .priority = 55u, .req_flags = LFLAG_INTRO_DONE, .forbid_flags = LFLAG_LAUNCHED, .min_turn = 5u,
        .prompt = "The Mars Council wants you to arm the Dawnbreaker with heavy EMP warheads to 'liberate' Earth's Super Intelligences the second you enter orbit. No talking, just boom!",
        .left = {
            .label = "Load the EMP warheads",
            .delta = { -6, +4, -14, +12 },
            .toast = "Earth's orbital sensors definitely just noticed that.",
        },
        .right = {
            .label = "Bring scientific scanners instead",
            .delta = { +8, +4, +10, -10 },
            .toast = "Vance mutters something about 'nerds ruining wars.'",
        },
    },
    {
        .id = 109u, .act = ACT_MARS, .speaker = CHAR_TUTOR,
        .priority = 50u, .req_flags = LFLAG_INTRO_DONE, .forbid_flags = LFLAG_LAUNCHED, .min_turn = 6u,
        .prompt = "Before launch, the Academy kids hand you a crayon drawing of you karate-chopping a giant evil robot while your Great-Grandpa plays a harp in the clouds.",
        .left = {
            .label = "Tape it to the cockpit!",
            .delta = { 0, +10, -4, +6 },
            .toast = "Peak tactical navigation decor.",
        },
        .right = {
            .label = "Tell them robots might be weird",
            .delta = { 0, -4, +8, -6 },
            .toast = "One kid draws the robot wearing an apron instead.",
        },
    },
    {
        .id = 110u, .act = ACT_MARS, .speaker = CHAR_ENGINEER,
        .priority = 98u, .req_flags = LFLAG_INTRO_DONE, .forbid_flags = LFLAG_LAUNCHED, .min_turn = 7u,
        .prompt = "Engines hot! Mars red dust is swirling below the pad. Earth is a tiny pale blue marble ahead - quiet for seven centuries. Ready to burn for Home, Commander?",
        .left = {
            .label = "Full burn! For Earth!",
            .delta = { +4, +10, +4, -4 },
            .set_flags = LFLAG_LAUNCHED,
            .next_card_id = 201u,
            .toast = "ACT II: ENTERING EARTH ORBIT (786 EARTH YEARS POST-FALLOUT)",
        },
        .right = {
            .label = "Broadcast a glory speech to Mars!",
            .delta = { -4, +6, -4, +10 },
            .set_flags = LFLAG_LAUNCHED,
            .next_card_id = 201u,
            .toast = "ACT II: ENTERING EARTH ORBIT (Vance's polls go up 4%!)",
        },
    },
};

const uint32_t g_lapse_mars_count = (uint32_t)(sizeof g_lapse_mars_cards / sizeof g_lapse_mars_cards[0]);
