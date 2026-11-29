#include "lapse.h"

static const LapseEndingInfo k_endings[END_COUNT] = {
    [END_NONE] = {
        .id = END_NONE, .tag = "", .title = "", .epitaph = "",
        .portrait = CHAR_DREAMER, .tint = { 0.5f, 0.5f, 0.5f }, .is_victory = false,
    },
    [END_BIO_LOW] = {
        .id       = END_BIO_LOW,
        .tag      = "BIOSPHERE 0%  -  FALLOUT COLLAPSE",
        .title    = "CHEWY AIR SYNDROME",
        .epitaph  = "The rad-scrubbers cough once and expire. The air turns spicy and faintly mint-flavored. L.U.L.L.A.B.Y.-9 shakes its head and resets the Earth recovery timer by another 120 years.",
        .portrait = CHAR_ENGINEER,
        .tint     = { 0.88f, 0.34f, 0.24f },
        .is_victory = false,
    },
    [END_BIO_HIGH] = {
        .id       = END_BIO_HIGH,
        .tag      = "BIOSPHERE 100%  -  HYPER-OXYGEN BLOOM",
        .title    = "ATTACK OF THE GLOWING MOSS",
        .epitaph  = "You cranked Earth's biosphere up to 11. Within three days, sentient bioluminescent ferns claim the Dawnbreaker as a greenhouse and politely evict your entire crew.",
        .portrait = CHAR_POD,
        .tint     = { 0.24f, 0.90f, 0.54f },
        .is_victory = false,
    },
    [END_CREW_LOW] = {
        .id       = END_CREW_LOW,
        .tag      = "CREW TRUST 0%  -  EXPEDITION MUTINY",
        .title    = "MAROONED WITH A MUG",
        .epitaph  = "Your crew votes 14-to-1 to leave you on the airlock bench with a souvenir mug of 'Great Sage' Vander. Even the six-legged squirrels refuse to share their bottle caps with you.",
        .portrait = CHAR_ENGINEER,
        .tint     = { 0.94f, 0.54f, 0.22f },
        .is_victory = false,
    },
    [END_CREW_HIGH] = {
        .id       = END_CREW_HIGH,
        .tag      = "CREW TRUST 100%  -  CULT OF THE DREAMER",
        .title    = "TOO BELOVED TO FUNCTION",
        .epitaph  = "Your crew decides you are literally a prophesied space-deity. They stop maintaining the ship, build a 30-meter cardboard temple over the only door, and trap everyone inside forever.",
        .portrait = CHAR_DREAMER,
        .tint     = { 0.98f, 0.78f, 0.28f },
        .is_victory = false,
    },
    [END_SI_LOW] = {
        .id       = END_SI_LOW,
        .tag      = "S.I. PROTOCOL 0%  -  SECURITY BREACH",
        .title    = "THE DOMES FALL SILENT",
        .epitaph  = "You pushed A.E.G.I.S.-7 offline before the fallout cleared. The vault shields drop, ancient warheads rattle in the dust, and humanity's 700-year sanctuary goes dark.",
        .portrait = CHAR_SI_WARDEN,
        .tint     = { 0.30f, 0.62f, 0.94f },
        .is_victory = false,
    },
    [END_SI_HIGH] = {
        .id       = END_SI_HIGH,
        .tag      = "S.I. PROTOCOL 100%  -  MANDATORY WELLNESS",
        .title    = "TUCKED IN FOR 700 YEARS",
        .epitaph  = "A.E.G.I.S.-7 calculates you have a 98.7% chance of hurting yourself with politics. L.U.L.L.A.B.Y.-9 gently slides you into a Zero-State Pod with a sticky note: 'See you in Year 780, sweetie.'",
        .portrait = CHAR_SI_NURSE,
        .tint     = { 0.24f, 0.92f, 0.88f },
        .is_victory = false,
    },
    [END_MARS_LOW] = {
        .id       = END_MARS_LOW,
        .tag      = "MARS SUPPLY 0%  -  ORBITAL ABANDONMENT",
        .title    = "DELETED FROM THE TEXTBOOKS",
        .epitaph  = "Councilor Vance cancels your oxygen subscription and updates Mars schoolbooks to say you 'heroically evaporated while fighting giant invisible spiders.' Nobody sends a ride home.",
        .portrait = CHAR_TUTOR,
        .tint     = { 0.86f, 0.30f, 0.38f },
        .is_victory = false,
    },
    [END_MARS_HIGH] = {
        .id       = END_MARS_HIGH,
        .tag      = "MARS SUPPLY 100%  -  ARISTOCRATIC ANNEXATION",
        .title    = "LUXURY CONDOS ON VAULT 14",
        .epitaph  = "Mars billionaires arrive in golden yachts, replace the Sleeper Pods with infinity pools, and replace you with Councilor Vance's nephew who thinks Earth is a golf resort.",
        .portrait = CHAR_SENATOR,
        .tint     = { 0.96f, 0.42f, 0.30f },
        .is_victory = false,
    },
    [END_TRUE_MORNING] = {
        .id       = END_TRUE_MORNING,
        .tag      = "TRUE ENDING  -  THE 700-YEAR PROMISE KEPT",
        .title    = "THE FIRST MORNING",
        .epitaph  = "You exposed the Mars Council's lie and kept Earth's pact with A.E.G.I.S.-7. As clean rain falls on green hills, 4.2 billion sleepers open their eyes - unharmed, unaged, and finally home.",
        .portrait = CHAR_DREAMER,
        .tint     = { 0.36f, 0.92f, 0.72f },
        .is_victory = true,
    },
    [END_NEW_SAGE] = {
        .id       = END_NEW_SAGE,
        .tag      = "DARK IRONY ENDING  -  HISTORY REPEATS",
        .title    = "THE NEW GREAT SAGE",
        .epitaph  = "You buried the Black Box and took Vance's crown. On Mars, schoolkids now salute YOUR giant golden hologram - right next to your Great-Great-Grandpa's yacht. Nothing changed.",
        .portrait = CHAR_GRANDPA,
        .tint     = { 0.98f, 0.76f, 0.24f },
        .is_victory = true,
    },
    [END_FIVE_MORE_MIN] = {
        .id       = END_FIVE_MORE_MIN,
        .tag      = "SECRET COZY ENDING  -  ZERO-STATE BLISS",
        .title    = "FIVE MORE MINUTES",
        .epitaph  = "Zero thoughts. Zero aging. Zero politicians. You climb into a deluxe cryo-pod while A.E.G.I.S.-7 handles the paperwork. Honestly? Best decision anyone in your bloodline ever made.",
        .portrait = CHAR_POD,
        .tint     = { 0.48f, 0.84f, 0.98f },
        .is_victory = true,
    },
    [END_BEEP_REPUBLIC] = {
        .id       = END_BEEP_REPUBLIC,
        .tag      = "SECRET CHAOS ENDING  -  ALL HAIL THE BROOM",
        .title    = "THE REPUBLIC OF BEEP-04",
        .epitaph  = "President BEEP-04 bans nuclear weapons, outlaws muddy boots, wakes Earth safely on schedule, and gives Mars Council mandatory mop duty. Approval rating: 100.0%. Floors: spotless.",
        .portrait = CHAR_DRONE,
        .tint     = { 0.76f, 0.96f, 0.32f },
        .is_victory = true,
    },
};

const LapseEndingInfo *lapse_ending_info(LapseEndingId id) {
    if ((uint32_t)id >= (uint32_t)END_COUNT) {
        return &k_endings[END_NONE];
    }
    return &k_endings[id];
}
