#ifndef RVE_EXACT_H
#define RVE_EXACT_H

#include "sim/rve_meso.h"

typedef struct RveExactSolver {
    RveMesostructure meso;
    RveSimStateGpu   state;
    uint32_t         step_idx;
    uint32_t         total_steps;
    float            last_net_force[3];
    float            last_net_torque[3];
} RveExactSolver;

[[nodiscard]] int rve_exact_init(const RveGridConfig *cfg, RveExactSolver *out);
void rve_exact_free(RveExactSolver *sim);
void rve_exact_step(RveExactSolver *sim);
void rve_exact_extract_frame(const RveExactSolver *sim, uint32_t box_index, RveGroundTruthFrame *out_frame);
void rve_exact_extract_engram(const RveExactSolver *sim, uint32_t box_index, RveEngramSample *out_engram);
void rve_exact_extract_kinematics(const RveExactSolver *sim, RveGrainKinematics *out_kin);

// Computes internal force & torque balance residual across all binder-binder, ITZ, and DEM interactions
void rve_exact_measure_internal_balance(const RveExactSolver *sim,
                                        float out_net_force[3], float out_net_torque[3]);

#endif /* RVE_EXACT_H */
