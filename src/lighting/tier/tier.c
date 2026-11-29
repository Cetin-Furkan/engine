#include "lighting/tier.h"
#include <stdio.h>
#include <stdlib.h>
#include <strings.h>

static const LightingTierConfig k_tier_configs[LIGHTING_TIER_COUNT] = {
    [LIGHTING_TIER_FAST] = {
        .tier                = LIGHTING_TIER_FAST,
        .name                = "Level 1: Fast (Low-Power)",
        .short_tag           = "L1-Fast",
        .wide_gamut_rec2020  = false,
        .enable_eon_diffuse  = false,
        .enable_f82_ms_ggx   = false,
        .enable_specular_aa  = false,
        .enable_area_spec    = false,
        .enable_pcss         = false,
        .enable_contact_sh   = false,
        .enable_bent_cone_so = false,
        .enable_ssr          = false,
        .enable_prev_hdr_gi  = false,
        .prefer_scene_hiz    = false,
        .ssr_max_steps       = 0u,
        .ssr_roughness_max   = 0.0f,
        .pcss_sun_angle      = 0.0f,
    },
    [LIGHTING_TIER_REALISTIC] = {
        .tier                = LIGHTING_TIER_REALISTIC,
        .name                = "Level 2: Realistic Live",
        .short_tag           = "L2-Realistic",
        .wide_gamut_rec2020  = true,
        .enable_eon_diffuse  = true,
        .enable_f82_ms_ggx   = true,
        .enable_specular_aa  = true,
        .enable_area_spec    = true,
        .enable_pcss         = true,
        .enable_contact_sh   = true,
        .enable_bent_cone_so = true,
        .enable_ssr          = true,
        .enable_prev_hdr_gi  = true,
        .prefer_scene_hiz    = true,
        .ssr_max_steps       = 24u,
        .ssr_roughness_max   = 0.68f,
        .pcss_sun_angle      = 1.0f,
    },
    [LIGHTING_TIER_CINEMA] = {
        .tier                = LIGHTING_TIER_CINEMA,
        .name                = "Level 3: Cinema Preview",
        .short_tag           = "L3-Cinema",
        .wide_gamut_rec2020  = true,
        .enable_eon_diffuse  = true,
        .enable_f82_ms_ggx   = true,
        .enable_specular_aa  = true,
        .enable_area_spec    = true,
        .enable_pcss         = true,
        .enable_contact_sh   = true,
        .enable_bent_cone_so = true,
        .enable_ssr          = true,
        .enable_prev_hdr_gi  = true,
        .prefer_scene_hiz    = true,
        .ssr_max_steps       = 36u,
        .ssr_roughness_max   = 0.78f,
        .pcss_sun_angle      = 1.15f,
    },
};

static LightingRenderTier s_active_tier = LIGHTING_TIER_REALISTIC;
static bool               s_tier_inited = false;

static LightingRenderTier clamp_tier(LightingRenderTier tier) {
    if ((uint32_t)tier >= (uint32_t)LIGHTING_TIER_COUNT) {
        return LIGHTING_TIER_REALISTIC;
    }
    return tier;
}

void lighting_tier_init_from_env(void) {
    s_active_tier = LIGHTING_TIER_REALISTIC;
    const char *env = getenv("ENGINE_QUALITY");
    if (env != nullptr && env[0] != '\0') {
        if (strcasecmp(env, "1") == 0 || strcasecmp(env, "fast") == 0 ||
            strcasecmp(env, "low") == 0 || strcasecmp(env, "basic") == 0) {
            s_active_tier = LIGHTING_TIER_FAST;
        } else if (strcasecmp(env, "2") == 0 || strcasecmp(env, "realistic") == 0 ||
                   strcasecmp(env, "medium") == 0 || strcasecmp(env, "high") == 0 ||
                   strcasecmp(env, "live") == 0) {
            s_active_tier = LIGHTING_TIER_REALISTIC;
        } else if (strcasecmp(env, "3") == 0 || strcasecmp(env, "cinema") == 0 ||
                   strcasecmp(env, "ultra") == 0 || strcasecmp(env, "extreme") == 0) {
            s_active_tier = LIGHTING_TIER_CINEMA;
        }
    }
    s_tier_inited = true;
}

void lighting_set_tier(LightingRenderTier tier) {
    LightingRenderTier clamped = clamp_tier(tier);
    s_active_tier = clamped;
    s_tier_inited = true;
}

LightingRenderTier lighting_get_tier(void) {
    if (!s_tier_inited) {
        lighting_tier_init_from_env();
    }
    return s_active_tier;
}

LightingRenderTier lighting_cycle_tier(void) {
    LightingRenderTier cur  = lighting_get_tier();
    LightingRenderTier next = (LightingRenderTier)(((uint32_t)cur + 1u) % (uint32_t)LIGHTING_TIER_COUNT);
    lighting_set_tier(next);
    printf("[RenderTier] Switched to %s (WideGamut=%s, EON+F82+PCSS+Contact+SSR=%s)\n",
           lighting_tier_name(next),
           k_tier_configs[next].wide_gamut_rec2020 ? "Rec.2020->AgX" : "Rec.709->AgX",
           k_tier_configs[next].enable_ssr ? "ON" : "OFF");
    fflush(stdout);
    return next;
}

const char *lighting_tier_name(LightingRenderTier tier) {
    return k_tier_configs[clamp_tier(tier)].name;
}

const LightingTierConfig *lighting_tier_config(LightingRenderTier tier) {
    return &k_tier_configs[clamp_tier(tier)];
}

bool lighting_tier_is_wide_gamut(void) {
    return k_tier_configs[lighting_get_tier()].wide_gamut_rec2020;
}
