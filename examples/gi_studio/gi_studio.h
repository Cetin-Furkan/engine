#ifndef GI_STUDIO_H
#define GI_STUDIO_H

#include "scene/scene.h"
#include <stdint.h>

// ============================================================================
// Engine v0.4.0 Standalone Showcase — Interactive Cinema GI, SSR & Material Lab
// Built strictly on Engine3DRuntime + libengine.a + libgold_app.a (zero demo code).
// ============================================================================

typedef enum StudioFogMode : uint32_t {
    STUDIO_FOG_GOLDEN = 0u,
    STUDIO_FOG_MIST   = 1u,
    STUDIO_FOG_OFF    = 2u,
    STUDIO_FOG_COUNT  = 3u,
} StudioFogMode;

typedef struct StudioScene {
    uint32_t mesh_box;
    uint32_t mesh_sphere;
    uint32_t mesh_torusknot;
    uint32_t mesh_cylinder;
    uint32_t mesh_pedestal;
    uint32_t mesh_vase;

    uint32_t mat_floor_ssr;
    uint32_t mat_wall_red;
    uint32_t mat_wall_teal;
    uint32_t mat_wall_stone;
    uint32_t mat_gold;
    uint32_t mat_titanium;
    uint32_t mat_copper;
    uint32_t mat_carpaint;
    uint32_t mat_jade;
    uint32_t mat_marble;
    uint32_t mat_plinth;
    uint32_t mat_emit_amber;
    uint32_t mat_emit_cyan;

    bool     ready;
} StudioScene;

// Pure CPU parametric mesh builders (also verified by tests/test_gi_studio.c)
[[nodiscard]] uint32_t studio_build_box_corners(ScenePbrCorner *out, uint32_t cap);
[[nodiscard]] uint32_t studio_build_sphere_corners(ScenePbrCorner *out, uint32_t cap,
                                                   uint32_t seg_u, uint32_t seg_v, float radius);
[[nodiscard]] uint32_t studio_build_torusknot_corners(ScenePbrCorner *out, uint32_t cap,
                                                      uint32_t seg_u, uint32_t seg_v,
                                                      float major_r, float minor_r);
[[nodiscard]] uint32_t studio_build_cylinder_corners(ScenePbrCorner *out, uint32_t cap,
                                                     uint32_t seg_u, float radius, float height);
[[nodiscard]] uint32_t studio_build_vase_corners(ScenePbrCorner *out, uint32_t cap,
                                                 uint32_t seg_u, uint32_t seg_v);

[[nodiscard]] int  studio_scene_init(StudioScene *sc);
void               studio_scene_shutdown(StudioScene *sc);
void               studio_scene_submit(const StudioScene *sc, float time_s,
                                       bool orbit_lights, float bounce_impulse);

static inline const char *studio_fog_name(StudioFogMode m) {
    switch (m) {
    case STUDIO_FOG_GOLDEN: return "Golden Sun Shafts";
    case STUDIO_FOG_MIST:   return "Cathedral Mist";
    case STUDIO_FOG_OFF:    return "Clear Air";
    default:                return "Golden Sun Shafts";
    }
}

#endif /* GI_STUDIO_H */
