#ifndef ENGINE_TEXTURE_RELIEF_H
#define ENGINE_TEXTURE_RELIEF_H

#include <stdint.h>

// ============================================================================
// Level 2+ Procedural PBR Relief & NH (Normal + Height) Synthesis Kernel
// Pure ISO C23 CPU material baker (zero Vulkan/OS dependencies):
//   - Packs Scharr-filtered tangent-space normals (RGB) + normalized relief
//     heightfield (A) into single RGBA8 NH maps for zero-extra-slot POM
//   - Synthesizes coupled Albedo (sRGB), Metallic-Roughness (linear G/B),
//     NH Normal+Height (linear RGBA), and Multi-Ring Cavity AO (linear R)
// ============================================================================

typedef struct TextureReliefPack {
    uint32_t dim;
    uint8_t *albedo_rgba; // Optional sRGB base color (dim*dim*4)
    uint8_t *nh_rgba;     // Linear tangent-space normal RGB + normalized height A (dim*dim*4)
    uint8_t *mr_rgba;     // Optional linear metallic-roughness: G = roughness, B = metallic (dim*dim*4)
    uint8_t *occ_rgba;    // Optional linear micro-cavity ambient occlusion in R (dim*dim*4)
} TextureReliefPack;

typedef struct TextureReliefMaterial {
    uint32_t tex_base;
    uint32_t tex_nh;
    uint32_t tex_mr;
    uint32_t tex_occ;
} TextureReliefMaterial;

void texture_relief_free_pack(TextureReliefPack *pack);

// Bakes a rotationally isotropic 3x3 Scharr tangent-space normal + height RGBA8 NH map
// and optional multi-ring micro-cavity AO map directly from a periodic float heightfield [0..1].
[[nodiscard]] int texture_relief_bake_nh_from_height(const float *height, uint32_t dim,
                                                     float normal_strength,
                                                     uint8_t **out_nh_rgba,
                                                     uint8_t **out_occ_rgba);

// 1. Interlocking carved sandstone/slate flagstones with deep chamfered mortar joints,
//    per-slab micro-tilt, chipped edges, granular mortar, and physically coupled roughness/cavity.
[[nodiscard]] int texture_relief_build_flagstone(uint32_t dim, uint32_t seed, TextureReliefPack *out);

// 2. Coursed dressed temple limestone / ashlar masonry with V-groove block seams,
//    fine chisel tooling marks, sedimentary strata, and pitted mineral pores.
[[nodiscard]] int texture_relief_build_masonry(uint32_t dim, uint32_t seed, TextureReliefPack *out);

// 3. Machined brushed slate-metal / studio brushed metal micro-grooves.
//    panel_seams = true adds recessed architectural plate seams & countersunk rivets.
[[nodiscard]] int texture_relief_build_brushed_metal(uint32_t dim, uint32_t seed,
                                                     bool panel_seams, TextureReliefPack *out);

// 4. Honed dark volcanic basalt / mineral micro-grain with subtle carved relief bands
//    and fine micro-fissures (museum pedestals, plinths, and perimeter stone walls).
[[nodiscard]] int texture_relief_build_basalt(uint32_t dim, uint32_t seed,
                                              bool carved_bands, TextureReliefPack *out);

#endif /* ENGINE_TEXTURE_RELIEF_H */
