#ifndef CONCRETE_MESOSTRUCTURE_H
#define CONCRETE_MESOSTRUCTURE_H

#include "concrete.h"

// ============================================================================
// 3-Phase Heterogeneous 20 cm Concrete Mesostructure Generator
//   1. Angular polyhedral Gravel stones (multi-size, clipped convex facets)
//   2. Surface-area & angularity-varied Sand grains
//   3. Cement paste matrix + automatic Interfacial Transition Zone (ITZ)
//   4. Exact OSB-PD non-local horizon neighbor graph & weighted volume m_i
// ============================================================================

typedef struct ConcreteGravelStone {
    float    center[3];
    float    radius;        // Mean bounding radius [m]
    float    planes[10][4]; // Convex polyhedral half-spaces (nx, ny, nz, d) for angular shape!
    uint32_t plane_count;
    uint32_t grain_id;
} ConcreteGravelStone;

typedef struct ConcreteMesostructure {
    ConcreteParticleGpu *particles;
    ConcreteFieldGpu    *fields;
    ConcreteBondGpu     *bonds;         // [particle_count * CONCRETE_MAX_NEIGHBORS] when quant_bonds == false
    ConcreteBondMlaGpu  *bonds_mla;     // [particle_count * CONCRETE_MLA_NEIGHBORS] when quant_bonds == true
    uint32_t            *gravel_bot_mask; // 1 for mortar points directly beneath gravel bottoms (sensor probe!)
    uint32_t             grid_n;
    uint32_t             particle_count;
    uint32_t             total_bonds;
    uint32_t             top_count;
    uint32_t             bot_count;
    uint32_t             gravel_stone_count;
    float                spacing_m;
    float                horizon_m;
    float                particle_vol;
    float                gravel_frac;
    float                sand_frac;
    float                cement_frac;
    uint32_t             itz_bond_count;
    bool                 quant_bonds;
} ConcreteMesostructure;

void concrete_gravel_generate(uint32_t seed, float domain_size_m,
                              ConcreteGravelStone *out_stones, uint32_t max_stones,
                              uint32_t *out_count);
bool concrete_gravel_contains(const ConcreteGravelStone *stone, const float p[3]);

[[nodiscard]] int concrete_meso_build(uint32_t seed, const ConcreteMatGpu mats[PHASE_COUNT],
                                      ConcreteMesostructure *out);
[[nodiscard]] int concrete_meso_build_ex(uint32_t seed, uint32_t grid_n, bool quant_bonds,
                                         const ConcreteMatGpu mats[PHASE_COUNT],
                                         ConcreteMesostructure *out);
void              concrete_meso_free(ConcreteMesostructure *m);

#endif /* CONCRETE_MESOSTRUCTURE_H */
