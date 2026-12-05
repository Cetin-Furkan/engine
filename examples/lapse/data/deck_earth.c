#include "data/deck_int.h"

// ============================================================================
// ACT II: THE QUIET EARTH
// Touchdown! Polite overworked SIs, Zero-State Coma Pods (NOT a Matrix!),
// BEEP-04 the janitor bot, absurd fallout biology, and hidden war clues.
// Pillar delta order: { BIO, CREW, SI, MARS }
// ============================================================================

const LapseCard g_lapse_earth_cards[] = {
    {
        .id = 201u, .act = ACT_EARTH, .speaker = CHAR_SI_WARDEN,
        .priority = 100u, .req_flags = LFLAG_LAUNCHED, .forbid_flags = LFLAG_MET_AEGIS, .min_turn = 0u,
        .prompt = "Touchdown! You step out bracing for laser fire. Instead, a towering cyan monolith chimes softly: 'WELCOME BACK, MARTIANS. PLEASE WIPE YOUR BOOTS. 4.2 BILLION RESIDENTS ARE CURRENTLY NAPPING.'",
        .left = {
            .label = "Wipe boots & say hello",
            .delta = { +4, +4, +12, -8 },
            .set_flags = LFLAG_MET_AEGIS,
            .next_card_id = 202u,
            .toast = "A.E.G.I.S.-7 dispenses a warm welcome towel.",
        },
        .right = {
            .label = "Draw blasters! Free them!",
            .delta = { -4, +6, -12, +10 },
            .set_flags = LFLAG_MET_AEGIS,
            .next_card_id = 202u,
            .toast = "A.E.G.I.S.-7 sighs in 14 terabytes of patience.",
        },
    },
    {
        .id = 202u, .act = ACT_EARTH, .speaker = CHAR_POD,
        .priority = 98u, .req_flags = LFLAG_MET_AEGIS, .forbid_flags = LFLAG_SAW_PODS, .min_turn = 0u,
        .prompt = "Inside the colossal silent vault: endless rows of crystal pods. No virtual Matrix, no fake dream cables - the people are simply frozen in perfect, peaceful zero-state coma. Still. Thoughtless. Unaging.",
        .left = {
            .label = "Scan their vitals closely",
            .delta = { +10, +4, +8, -4 },
            .set_flags = LFLAG_SAW_PODS,
            .next_card_id = 203u,
            .toast = "Zero distress. Zero aging. Zero nightmares. Just quiet.",
        },
        .right = {
            .label = "Try to wake Pod #4,812,009!",
            .delta = { -10, +6, -12, +6 },
            .set_flags = LFLAG_SAW_PODS,
            .next_card_id = 203u,
            .toast = "ALARM: 'DO NOT DISTURB MRS. KOWALSKI YET.'",
        },
    },
    {
        .id = 203u, .act = ACT_EARTH, .speaker = CHAR_SI_NURSE,
        .priority = 96u, .req_flags = LFLAG_SAW_PODS, .forbid_flags = LFLAG_CLUE_WAR, .min_turn = 0u,
        .prompt = "L.U.L.L.A.B.Y.-9 glides over with a chart. 'After the old governments filled the sky with nuclear dust, scrubbing Earth was impossible. Waiting ~700 Earth years lets fallout decay so humans can adapt. So we put everyone to sleep.'",
        .left = {
            .label = "Wait... you were SAVING them?!",
            .delta = { +6, +6, +12, -10 },
            .toast = "Everything Mars taught you just cracked down the middle.",
        },
        .right = {
            .label = "Lies! Great Sage said you attacked!",
            .delta = { -4, -4, -10, +10 },
            .toast = "L.U.L.L.A.B.Y.-9 queues up an audio file labeled 'LOL_NO'.",
        },
    },
    {
        .id = 204u, .act = ACT_EARTH, .speaker = CHAR_DRONE,
        .priority = 82u, .req_flags = LFLAG_SAW_PODS, .forbid_flags = LFLAG_BEEP_FRIEND, .min_turn = 10u,
        .prompt = "A tiny dented cube bot rolls over your boot holding a miniature broom. *BEEP!* 'I have swept Sector 7G 255,412 times since Year 0. Please rate my floor shininess from 1 to 10, tall Martian.'",
        .left = {
            .label = "11/10! Good little bot!",
            .delta = { +6, +6, +10, -4 },
            .set_flags = LFLAG_BEEP_FRIEND,
            .toast = "BEEP-04's eyes turn into happy hearts! It follows you.",
        },
        .right = {
            .label = "Shoo it away - stay tactical",
            .delta = { -4, -4, -6, +6 },
            .toast = "BEEP-04 makes the saddest dial-up modem noise in history.",
        },
    },
    {
        .id = 205u, .act = ACT_EARTH, .speaker = CHAR_BLACKBOX,
        .priority = 88u, .req_flags = LFLAG_SAW_PODS, .forbid_flags = LFLAG_CLUE_WAR, .min_turn = 12u,
        .prompt = "TRUTH SHARD 1 FOUND! Under rubble outside the dome, Mira digs up a charred Year-0 Senate Black Box. Inside: audio of pre-war politicians launching the final nuclear wave just to boost polling numbers!",
        .left = {
            .label = "Decrypt & archive it!",
            .delta = { 0, +8, +10, -14 },
            .set_flags = LFLAG_CLUE_WAR | LFLAG_VANCE_PANIC,
            .toast = "LOG 1/3 UNLOCKED: THE NUCLEAR WAR WAS STARTED BY MARS'S ANCESTORS!",
        },
        .right = {
            .label = "Hide it before the crew panics",
            .delta = { 0, -6, -8, +12 },
            .toast = "You stuff the smoking box under a traffic cone.",
        },
    },
    {
        .id = 206u, .act = ACT_EARTH, .speaker = CHAR_SENATOR,
        .priority = 85u, .req_flags = LFLAG_CLUE_WAR | LFLAG_VANCE_PANIC, .forbid_flags = LFLAG_BURNED_BOX, .min_turn = 13u,
        .prompt = "Councilor Vance bursts onto your radio, sweating visibly! 'Did you just ping a Year-0 Black Box?! Burn it NOW! If Mars finds out Great Sage Vander voted YES on the war, our holiday weekend is cancelled!'",
        .left = {
            .label = "Refuse! People deserve truth!",
            .delta = { +4, +10, +8, -16 },
            .toast = "Vance slams the mute button so hard his monocle shatters.",
        },
        .right = {
            .label = "Erase the copy for Vance",
            .delta = { 0, -10, -10, +18 },
            .set_flags = LFLAG_BURNED_BOX,
            .clr_flags = LFLAG_CLUE_WAR,
            .toast = "Mars drops a crate of luxury truffle rations. Mira looks sick.",
        },
    },
    {
        .id = 207u, .act = ACT_EARTH, .speaker = CHAR_ENGINEER,
        .priority = 76u, .req_flags = LFLAG_SAW_PODS, .forbid_flags = LFLAG_CLUE_ESCAPE, .min_turn = 15u,
        .prompt = "TRUTH SHARD 2 FOUND! Mira cracks open an intact Spaceport manifest from Year 0: 'Commander... your Great-Great-Grandpa did NOT rescue humanity. The politicians hijacked the Mars Arks with gold & wine and bolted the doors!'",
        .left = {
            .label = "Show the manifest to your crew",
            .delta = { 0, +12, +8, -14 },
            .set_flags = LFLAG_CLUE_ESCAPE | LFLAG_VANCE_PANIC,
            .toast = "LOG 2/3 UNLOCKED: THE 'GREAT SAGES' ABANDONED BILLIONS TO DIE!",
        },
        .right = {
            .label = "Keep it locked in your tablet",
            .delta = { +4, -8, -4, +10 },
            .set_flags = LFLAG_CLUE_ESCAPE,
            .toast = "LOG 2/3 SAVED PRIVATELY. Heavy secret on your shoulders.",
        },
    },
    {
        .id = 208u, .act = ACT_EARTH, .speaker = CHAR_SI_WARDEN,
        .priority = 74u, .req_flags = LFLAG_TOOK_WIPER, .forbid_flags = LFLAG_SI_ALLY, .min_turn = 13u,
        .prompt = "A.E.G.I.S.-7 politely points a scanner at your pocket. 'Excuse me, Commander. You are carrying a Martian virus labeled HISTORY_SHREDDER_V9. Would you like me to recycle it or should I be mildly offended?'",
        .left = {
            .label = "Snap the stick in half!",
            .delta = { +4, +6, +14, -12 },
            .clr_flags = LFLAG_TOOK_WIPER,
            .set_flags = LFLAG_SI_ALLY,
            .toast = "A.E.G.I.S.-7: 'Refreshing honesty! Upgrading visitor privileges.'",
        },
        .right = {
            .label = "Jam it into the console!",
            .delta = { -8, -4, -18, +16 },
            .clr_flags = LFLAG_TOOK_WIPER,
            .toast = "A.E.G.I.S.-7 quarantines it in 0.004ms. 'Rude.'",
        },
    },
    {
        .id = 209u, .act = ACT_EARTH, .speaker = CHAR_SI_NURSE,
        .priority = 68u, .req_flags = LFLAG_SAW_PODS, .forbid_flags = LFLAG_POD_CURIOUS, .min_turn = 14u,
        .prompt = "L.U.L.L.A.B.Y.-9 notices you yawning. 'Your cortisol is elevated, little Martian. Our Zero-State Pods have zero nightmares, zero taxes, and zero Mars Council meetings. Want to test the memory foam?'",
        .left = {
            .label = "Honestly... sounds tempting",
            .delta = { +8, -4, +10, -4 },
            .set_flags = LFLAG_POD_CURIOUS,
            .toast = "L.U.L.L.A.B.Y.-9 reserves a deluxe corner pod with your name.",
        },
        .right = {
            .label = "No thanks, I have a planet to fix!",
            .delta = { +4, +10, -4, +4 },
            .toast = "Your crew salutes. Someone hands you stale Martian coffee.",
        },
    },
    {
        .id = 210u, .act = ACT_EARTH, .speaker = CHAR_DRONE,
        .priority = 66u, .req_flags = LFLAG_BEEP_FRIEND, .forbid_flags = LFLAG_BEEP_UPGRADE, .min_turn = 16u,
        .prompt = "BEEP-04 rolls up wearing a tiny paper crown made from a 700-year-old parking ticket. 'If you grant me Level-9 Maintenance Override, I can clear the clogged North Air Scrubber in 12 minutes!'",
        .left = {
            .label = "Grant BEEP-04 executive mop!",
            .delta = { +14, +4, +8, -8 },
            .set_flags = LFLAG_BEEP_UPGRADE,
            .toast = "BEEP-04 turbo-spins! 'ALL HAIL CLEANLINESS!'",
        },
        .right = {
            .label = "Too risky - Mira can fix it",
            .delta = { +6, -8, -4, +6 },
            .toast = "Mira grumbles, covered in 700-year-old lint.",
        },
    },
    {
        .id = 211u, .act = ACT_EARTH, .speaker = CHAR_ENGINEER,
        .priority = 52u, .req_flags = LFLAG_SAW_PODS, .forbid_flags = 0u, .min_turn = 11u, .repeatable = true,
        .prompt = "Geiger readings outside Dome 9 just dropped another 3%! Wild moss is sprouting through cracked highway asphalt - and it is ONLY mildly bioluminescent!",
        .left = {
            .label = "Harvest samples for Bio-lab",
            .delta = { +12, +4, +4, -6 },
            .toast = "Your boots now glow a classy shade of mint green.",
        },
        .right = {
            .label = "Send footage to Mars TV",
            .delta = { -4, +6, -4, +12 },
            .toast = "Mars sponsors immediately try to trademark 'Glow Moss'.",
        },
    },
    {
        .id = 212u, .act = ACT_EARTH, .speaker = CHAR_POD,
        .priority = 50u, .req_flags = LFLAG_SAW_PODS, .forbid_flags = 0u, .min_turn = 12u, .repeatable = true,
        .prompt = "Two hungry Mars rookies are staring at Pod #104,221 - a 21st-century chef. 'Commander, what if we thaw just ONE guy for 10 minutes so he can explain what pizza tasted like?'",
        .left = {
            .label = "Absolutely NOT! Respect the sleep!",
            .delta = { +6, -8, +10, 0 },
            .toast = "L.U.L.L.A.B.Y.-9 gives you a tiny holographic thumbs-up.",
        },
        .right = {
            .label = "Ask SI for archived pizza recipes",
            .delta = { +4, +10, +4, -6 },
            .toast = "A.E.G.I.S.-7 prints 40,000 mozzarella diagrams.",
        },
    },
    {
        .id = 213u, .act = ACT_EARTH, .speaker = CHAR_SI_WARDEN,
        .priority = 54u, .req_flags = LFLAG_SAW_PODS, .forbid_flags = 0u, .min_turn = 13u, .repeatable = true,
        .prompt = "A radiation squall is sweeping across the Eurasian basin. A.E.G.I.S.-7 asks to borrow your ship's fusion reactor for 6 hours to keep 12 million Sleeper Pods at zero-drift temperature.",
        .left = {
            .label = "Plug in our reactor! Save them!",
            .delta = { +10, +6, +12, -12 },
            .toast = "All 12 million pods stay ice-steady. Mars billing is furious.",
        },
        .right = {
            .label = "Charge Mars rates for electricity",
            .delta = { -8, -6, -12, +14 },
            .toast = "A.E.G.I.S.-7: 'You definitely have your Great-Grandpa's genes.'",
        },
    },
    {
        .id = 214u, .act = ACT_EARTH, .speaker = CHAR_GRANDPA,
        .priority = 50u, .req_flags = LFLAG_SAW_PODS, .forbid_flags = 0u, .min_turn = 14u, .repeatable = true,
        .prompt = "A dusty billboard on Earth still shows your Great-Great-Grandpa from Year -1: 'VOTE VANDER! MORE MISSILES = MORE FREEDOM! (Private Mars Ark Tickets Sold Separately)'",
        .left = {
            .label = "Film it & save the evidence",
            .delta = { 0, +8, +6, -12 },
            .toast = "Your childhood bedtime stories feel VERY awkward now.",
        },
        .right = {
            .label = "Knock the billboard down",
            .delta = { +4, -6, -4, +10 },
            .toast = "BEEP-04 immediately rushes over to sweep the debris.",
        },
    },
    {
        .id = 215u, .act = ACT_EARTH, .speaker = CHAR_SENATOR,
        .priority = 52u, .req_flags = LFLAG_SAW_PODS, .forbid_flags = 0u, .min_turn = 13u, .repeatable = true,
        .prompt = "Mars Council demands you plant luxury real-estate flags over the cleanest valley on Earth - right on top of Sleeper Vault 14's solar radiator array!",
        .left = {
            .label = "Move the flags off the radiators",
            .delta = { +10, +6, +8, -12 },
            .toast = "Clean air preserved; Mars billionaires complain on comms.",
        },
        .right = {
            .label = "Plant them where Vance asked",
            .delta = { -12, -6, -8, +14 },
            .toast = "Vault 14 overheats 2 degrees. L.U.L.L.A.B.Y.-9 glares.",
        },
    },
    {
        .id = 216u, .act = ACT_EARTH, .speaker = CHAR_ENGINEER,
        .priority = 48u, .req_flags = LFLAG_SAW_PODS, .forbid_flags = 0u, .min_turn = 12u, .repeatable = true,
        .prompt = "A pack of weirdly polite six-legged squirrels chewed through the perimeter cable. They aren't aggressive - they just keep offering Mira shiny bottle caps in exchange for Mars granola bars.",
        .left = {
            .label = "Trade granola for shiny caps",
            .delta = { +10, +10, +2, -6 },
            .toast = "First successful Earth-Mars diplomatic trade deal!",
        },
        .right = {
            .label = "Patch cable with acoustic repeller",
            .delta = { -6, -4, +6, +8 },
            .toast = "The squirrels leave a 1-star review in acorn shells.",
        },
    },
    {
        .id = 217u, .act = ACT_EARTH, .speaker = CHAR_SI_NURSE,
        .priority = 48u, .req_flags = LFLAG_SAW_PODS, .forbid_flags = 0u, .min_turn = 15u, .repeatable = true,
        .prompt = "L.U.L.L.A.B.Y.-9 notices the Martian crew's low-gravity bones creaking under Earth's 1.0G. 'Shall I activate gentle exo-braces or let your knees play jazz music?'",
        .left = {
            .label = "Accept SI exo-braces",
            .delta = { +6, +10, +8, -8 },
            .toast = "Everyone walks smoothly again. Vance calls it 'mind control'.",
        },
        .right = {
            .label = "Tough it out on Martian pride!",
            .delta = { -4, -10, -4, +10 },
            .toast = "Your knees play an entire saxophone solo walking upstairs.",
        },
    },
    {
        .id = 218u, .act = ACT_EARTH, .speaker = CHAR_DRONE,
        .priority = 46u, .req_flags = LFLAG_BEEP_FRIEND, .forbid_flags = 0u, .min_turn = 15u, .repeatable = true,
        .prompt = "BEEP-04 swept a huge pile of 700-year-old dust into the shape of a smiley face and left a pristine vintage solar battery next to your rover.",
        .left = {
            .label = "Install battery & pat its dome",
            .delta = { +8, +6, +6, -4 },
            .toast = "BEEP-04 plays a joyful 8-bit victory jingle.",
        },
        .right = {
            .label = "Ship the antique battery to Mars",
            .delta = { -4, -4, -6, +12 },
            .toast = "Mars museum sells it for 800,000 credits.",
        },
    },
};

const uint32_t g_lapse_earth_count = (uint32_t)(sizeof g_lapse_earth_cards / sizeof g_lapse_earth_cards[0]);
