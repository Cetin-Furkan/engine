#ifndef CINEMA_SANCTUARY_FLORA_H
#define CINEMA_SANCTUARY_FLORA_H

#include "scene/sanctuary_geo.h"

// Builds all 14 dual-LOD (LOD0 ultra-volumetric 3D + LOD1 streamlined volumetric 3D)
// botanical meshes (28 indirect buckets) and populates 102,400 multi-strata GPU-driven
// flora instances + bounding spheres for GoldGpuDriven Hi-Z + vkCmdDrawIndirectCount!
[[nodiscard]] int sanctuary_flora_build_all(SanctuaryGeometry *out, uint64_t *rng);

#endif /* CINEMA_SANCTUARY_FLORA_H */
