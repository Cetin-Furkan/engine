#ifndef RVE_MESO_H
#define RVE_MESO_H

#include "rve_gpu_types.h"

typedef struct RveMesostructure {
    RveGridConfig        cfg;
    uint32_t             box_count;
    uint32_t             nx, ny, nz;
    uint32_t             grid_n;
    uint32_t             gx, gy, gz;
    uint32_t             node_count;
    uint32_t             active_node_count;
    uint32_t             grain_count;
    uint32_t             anchor_count;
    uint32_t             itz_count;
    uint32_t             total_binder_bonds;
    uint32_t             top_count;
    uint32_t             bot_count;
    uint32_t             grid_cx, grid_cy, grid_cz;

    float                box_size_m;
    float                spacing_m;
    float                horizon_m;
    float                particle_vol;
    float                cell_size_m;
    float                m_ref;
    float                dt_s;

    RveNodeGpu          *nodes;
    RveFieldGpu         *fields;
    RveBondGpu          *bonds;         // [node_count * RVE_MAX_BINDER_NBRS]
    RveItzBondGpu       *itz_bonds;     // [itz_count]
    uint32_t            *node_itz_idx;  // [itz_count]
    uint32_t            *grain_itz_idx; // [itz_count]
    uint32_t            *anchor_itz_idx;// [itz_count]
    RveGrainAnchorGpu   *anchors;       // [anchor_count]
    RveGrainGpu         *grains;        // [grain_count]
    RveGranShapeSpecGpu *specs;         // [grain_count]
    RveGranRecipeGpu    *recipes;       // [grain_count]
    RveGranHullGpu      *hulls;         // [grain_count]
    RveBoxMatGpu        *box_mats;      // [box_count]
    RveBoxMetaGpu       *box_meta;      // [box_count]
} RveMesostructure;

// Build Level 0 or Level 1 coupled polyhedral-grain + OSB-PD binder + ITZ mesostructure
[[nodiscard]] int rve_meso_build(const RveGridConfig *cfg, RveMesostructure *out);
void rve_meso_free(RveMesostructure *m);

// CPU polyhedral seed/SDF helpers (exact mirror of rve_common.slang / rve_gen_seed.comp.slang)
void rve_cpu_synth_grain_seed(const RveGranShapeSpecGpu *sp, uint32_t grain_idx,
                              RveGranRecipeGpu *out_rc, RveGranHullGpu *out_hl);
void rve_cpu_eval_sdf_unit(const RveGranShapeSpecGpu *sp, const RveGranRecipeGpu *rc,
                           const float p_unit[3], float *out_sd_unit, float out_n_local[3]);

#endif /* RVE_MESO_H */
