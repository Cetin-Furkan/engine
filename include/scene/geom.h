#ifndef ENGINE_SCENE_GEOM_H
#define ENGINE_SCENE_GEOM_H

#include "scene/scene.h"
#include <stdint.h>

// ============================================================================
// Level 2+ Procedural Beveling, Face-Weighted Normals & Curvature Refinement
// Pure ISO C23 geometry kernel feeding the ScenePbrCorner / SceneMeshlet slab:
//   - Exact world-dimension-aware multi-segment beveled boxes (zero stretching)
//   - Exact circular-arc beveled cylinders & profiled architectural lathes
//   - Mikkelsen / Insomniac Face-Weighted + Angle-Weighted Normals & Lengyel TBN
//   - General manifold sharp-crease physical chamfer beveling (arbitrary meshes)
//   - Curvature-adaptive Red-Green T-junction-free PN-Triangle + Phong-Normal
//     subdivision with UV-seam crack prevention & 3-bone skin weight merging
// ============================================================================

typedef struct SceneGeomMesh {
    ScenePbrCorner *corners;     // Heap-allocated triangle soup (corner_count % 3 == 0)
    uint32_t       *skin_packed; // Optional heap-allocated 3-bone skin words (nullptr if static)
    uint32_t        corner_count;
    float           local_min[3];
    float           local_max[3];
    bool            has_uv;
    bool            has_tangent;
} SceneGeomMesh;

typedef struct SceneBevelBoxSpec {
    float    size[3];        // Full physical extents (sx, sy, sz), centered at (0,0,0)
    float    bevel_radius;   // Uniform physical bevel radius across all 3 axes (auto-clamped)
    uint32_t bevel_segments; // 1 = crisp 45 deg chamfer w/ FWN, 2..8 = smooth circular-arc fillet
    float    uv_world_scale; // World-units-to-UV multiplier (<= 0 defaults to 1.0f / max_ext)
    bool     flat_bottom;    // true: crisp flush base at -sz/2 (no floating ground-contact undercut)
    float    rgba[4];        // Vertex color/roughness tint (all 0 -> defaults to 1,1,1,1)
} SceneBevelBoxSpec;

typedef struct SceneBevelCylSpec {
    float    radius;          // Outer cylinder radius
    float    height;          // Total height along +Z
    float    bevel_radius;    // Top & bottom cap circular fillet radius
    uint32_t radial_segments; // Around Z (12..128, default 40)
    uint32_t bevel_segments;  // Arc segments per cap fillet (1..8, default 4)
    float    uv_world_scale;  // World-units-to-UV multiplier (<= 0 defaults to 1.0f / height)
    bool     center_z;        // true: z in [-h/2, +h/2]; false: base rests flush at z = 0..h
    float    rgba[4];         // Vertex color/roughness tint (all 0 -> defaults to 1,1,1,1)
} SceneBevelCylSpec;

typedef struct SceneBevelLatheSpec {
    float    bevel_radius;    // Maximum circular fillet radius applied at sharp polyline corners
    uint32_t radial_segments; // Around Z (12..128, default 44)
    uint32_t bevel_segments;  // Arc segments per corner fillet (1..8, default 4)
    float    u_tile;          // Horizontal UV wrap repetitions (<= 0 defaults to 2.0f)
    float    v_tile;          // Vertical UV scale along meridian arc length (<= 0 defaults to 1.0f)
    float    rgba[4];         // Vertex color/roughness tint (all 0 -> defaults to 1,1,1,1)
} SceneBevelLatheSpec;

typedef struct SceneWeightedNormalSpec {
    float crease_angle_deg; // Edges sharper than this stay split (default 55.0 deg)
    float area_power;       // 0 = angle-only, 1 = area*angle, 2 = Face-Weighted Normals (FWN)
    bool  recompute_tangents;
} SceneWeightedNormalSpec;

typedef struct SceneCreaseBevelSpec {
    float    crease_angle_deg;  // Dihedral angle above which edges are beveled (default 48 deg)
    float    bevel_width;       // Physical inset width along each face (<= 0 uses bevel_ratio * diag)
    float    bevel_ratio;       // Relative bevel width vs bbox diag when bevel_width <= 0 (default 0.018)
    uint32_t segments;          // 1 = single 45 deg chamfer w/ FWN, 2 = smooth curved double-ring fillet
    float    normal_area_power; // Face-weighted normal power (default 2.0f -> zero flat-face pillowing)
} SceneCreaseBevelSpec;

typedef struct SceneSmoothSpec {
    float    crease_angle_deg;   // Hard-crease angle preserved unrounded (default 52 deg)
    float    min_curve_deg;      // Curvature threshold to adaptively split an edge (0 = uniform 1->4)
    float    min_edge_len;       // Skip splitting edges already shorter than this length
    float    curvature_strength; // 0 = flat linear midpoint, 0.85..1.0 = exact cubic PN-Triangle curve
    uint32_t iterations;         // Adaptive subdivision passes (1..2, default 1)
    uint32_t max_output_tris;    // Safety cap on output triangles (0 = default 120000)
    bool     recompute_normals;  // Recompute area+angle weighted normals & Lengyel tangents after refinement
    float    normal_area_power;  // Weight exponent for post-refinement normals (default 1.0)
} SceneSmoothSpec;

void scene_geom_free(SceneGeomMesh *mesh);

[[nodiscard]] int scene_geom_build_bevel_box(const SceneBevelBoxSpec *spec, SceneGeomMesh *out);

[[nodiscard]] int scene_geom_build_bevel_cylinder(const SceneBevelCylSpec *spec, SceneGeomMesh *out);

// Builds a watertight surface of revolution around +Z from a 2D (radius, z) profile polyline,
// replacing every sharp interior polyline corner with an exact G1 circular-arc fillet.
[[nodiscard]] int scene_geom_build_bevel_lathe(const float (*profile_rz)[2], uint32_t pt_count,
                                               const SceneBevelLatheSpec *spec, SceneGeomMesh *out);

// Recomputes crease-respecting Face-Weighted + Angle-Weighted vertex normals and continuous
// orthonormal Lengyel tangents in-place on a triangle soup.
[[nodiscard]] int scene_geom_compute_weighted_normals(ScenePbrCorner *corners, uint32_t corner_count,
                                                      const SceneWeightedNormalSpec *spec);

// Physically chamfers/bevels sharp dihedral crease edges on an arbitrary closed triangle mesh
// (preserving smooth regions as single patches and assigning Face-Weighted Normals).
// If no bevelable creases exist, copies the input cleanly into `out` and sets *out_beveled_edges = 0.
[[nodiscard]] int scene_geom_bevel_creases(const ScenePbrCorner *in_corners, uint32_t in_count,
                                           const SceneCreaseBevelSpec *spec,
                                           SceneGeomMesh *out, uint32_t *out_beveled_edges);

// Red-Green T-junction-free curvature-adaptive PN-Triangle + quadratic normal refinement.
// Supports both static (in_skin == nullptr) and 3-bone skinned meshes (in_skin != nullptr).
[[nodiscard]] int scene_geom_refine_pn_smooth(const ScenePbrCorner *in_corners,
                                              const uint32_t *in_skin,
                                              uint32_t in_count,
                                              const SceneSmoothSpec *spec,
                                              SceneGeomMesh *out);

#endif /* ENGINE_SCENE_GEOM_H */
