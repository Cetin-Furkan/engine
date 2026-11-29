#ifndef ENGINE_LIGHTING_TIER_H
#define ENGINE_LIGHTING_TIER_H

#include <stdint.h>

// ============================================================================
// Engine 3-Tier Render Quality Architecture
//   - LIGHTING_TIER_FAST      (Level 1): Ultra-fast, low-power baseline PBR
//   - LIGHTING_TIER_REALISTIC (Level 2): Frontier 2023-2026 live lighting & reflections
//   - LIGHTING_TIER_CINEMA    (Level 3): Maximum fidelity foundation for 4K cinema stage
// ============================================================================

typedef enum LightingRenderTier : uint32_t {
    LIGHTING_TIER_FAST      = 0u,
    LIGHTING_TIER_REALISTIC = 1u,
    LIGHTING_TIER_CINEMA    = 2u,
    LIGHTING_TIER_COUNT     = 3u,
} LightingRenderTier;

typedef struct LightingTierConfig {
    LightingRenderTier tier;
    const char        *name;
    const char        *short_tag;
    bool               wide_gamut_rec2020;  // Rec.2020 linear lighting -> official Rec.2020 AgX Punchy
    bool               enable_eon_diffuse;  // JCGT 2025 Energy-Preserving Oren-Nayar rough diffuse
    bool               enable_f82_ms_ggx;   // OpenPBR F82-Tint Fresnel + exact Multi-Scatter GGX
    bool               enable_specular_aa;  // Kaplanyan-Hill geometric normal-derivative roughness AA
    bool               enable_area_spec;    // Karis Representative-Point Sphere Area-Light specular
    bool               enable_pcss;         // True blocker-depth search PCSS soft penumbra shadows
    bool               enable_contact_sh;   // Adaptive Screen-Space Hi-Z Contact Shadows (Sun + Local)
    bool               enable_bent_cone_so; // Jimenez/Oat analytical Visibility-Cone x Specular-Cone SO
    bool               enable_ssr;          // Bounded-VNDF half-res Hi-Z SSR + Spatial/Temporal Reuse
    bool               enable_prev_hdr_gi;  // True infinite multi-bounce GI + local-light prev_hdr feedback
    bool               prefer_scene_hiz;    // Request Hi-Z depth pyramid even for smaller 3D scenes
    uint32_t           ssr_max_steps;       // Hi-Z hierarchical ray-march step budget
    float              ssr_roughness_max;   // Perceptual roughness fade-out ceiling for SSR
    float              pcss_sun_angle;      // Effective solar angular radius scale for PCSS penumbra
} LightingTierConfig;

void                      lighting_tier_init_from_env(void);
void                      lighting_set_tier(LightingRenderTier tier);
LightingRenderTier        lighting_get_tier(void);
LightingRenderTier        lighting_cycle_tier(void);
const char               *lighting_tier_name(LightingRenderTier tier);
const LightingTierConfig *lighting_tier_config(LightingRenderTier tier);
bool                      lighting_tier_is_wide_gamut(void);

#endif /* ENGINE_LIGHTING_TIER_H */
