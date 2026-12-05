#ifndef CONCRETE_RVE_H
#define CONCRETE_RVE_H

#include "rve_spec.h"
#include "rve_gpu_types.h"

typedef enum RveVisMode : uint32_t {
    RVE_VIS_REAL_PHASE  = 0u, // Realistic mineral stone/sand + binder matrix + glowing cracks
    RVE_VIS_PRESSURE    = 1u, // Compressive hydrostatic pressure & force chains
    RVE_VIS_DAMAGE      = 2u, // Binder & ITZ cohesive/adhesive debonding damage
    RVE_VIS_VON_MISES   = 3u, // Deviatoric shear stress & Drucker-Prager yield
    RVE_VIS_COUNT       = 4u,
} RveVisMode;

typedef struct RveCamera {
    float yaw;
    float pitch;
    float dist;
    float target[3];
} RveCamera;

typedef struct RveConfig {
    RveLevel         level;
    RveGridConfig    grid;
    RveVisMode       vis_mode;
    uint32_t         substeps_per_frame;
    bool             paused;
    uint32_t         slice_axis; // 0=Z cutaway, 1=X cutaway, 2=Y horizontal, 3=Full 3D
    float            slice_pos;
    bool             show_binder;
    bool             show_grains;
} RveConfig;

#endif /* CONCRETE_RVE_H */
