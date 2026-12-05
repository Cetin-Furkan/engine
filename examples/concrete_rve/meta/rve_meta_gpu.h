#ifndef RVE_META_GPU_H
#define RVE_META_GPU_H

#include "meta/rve_engram.h"
#include "meta/rve_meta_types.h"
#include "sim/rve_gpu.h"
#include "vulkan/bda.h"
#include "vulkan/core.h"

typedef struct RveMetaHeadlessResult {
    RveHeadlessResult base;
    double            gpu_ns_step;
    double            l2_stress_error;
    double            l2_disp_error;
    double            promoted_frac;
    double            newton3_residual;
} RveMetaHeadlessResult;

[[nodiscard]] int rve_meta_run_headless(VulkanContext *vk,
                                        const RveGridConfig *cfg,
                                        RveLevel level,
                                        RveSolverMode solver,
                                        uint32_t ablation_flags,
                                        const RveEngramBank *engram_opt,
                                        uint32_t steps,
                                        uint32_t export_stride,
                                        bool measure_l2,
                                        RveMetaHeadlessResult *out_res);

void rve_meta_result_free(RveMetaHeadlessResult *res);

#endif /* RVE_META_GPU_H */
