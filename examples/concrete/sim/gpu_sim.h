#ifndef CONCRETE_GPU_SIM_H
#define CONCRETE_GPU_SIM_H

#include "concrete.h"
#include "sim/concrete_engram.h"
#include "vulkan/bda.h"
#include "vulkan/core.h"
#include <stdint.h>

typedef struct ConcreteGpuSim {
    VulkanContext     *vk;
    VkPipelineLayout   layout;
    VkPipelineLayout   ds_layout;
    VkPipeline         pipe_dilatation;
    VkPipeline         pipe_force;
    VkPipeline         pipe_integrate;
    VkPipeline         pipe_mla_dil;
    VkPipeline         pipe_mla_frc;
    VkPipeline         pipe_nsa_cmp;
    VkPipeline         pipe_nsa_dil;
    VkPipeline         pipe_nsa_frc;

    DaBuffer           particles_buf;
    DaBuffer           fields_buf;
    DaBuffer           bonds_buf;
    DaBuffer           mats_buf;
    DaBuffer           sensor_buf;
    DaBuffer           sensor_ring_buf; // 4-slot timeline-guarded zero-stall HUD readback ring
    DaBuffer           hist_buf;
    DaBuffer           gmask_buf;
    DaBuffer           bricks_buf;
    DaBuffer           engram_buf;
    DaBuffer           ds_uniforms_buf;
    DaBuffer           disp_buf;

    uint64_t           ring_points[CONCRETE_SENSOR_RING];
    uint32_t           ring_cursor;
    ConcreteSensorGpu  last_sensor;     // Retired N-3 snapshot for HUD (0 CPU stalls!)

    ConcreteMatGpu     mats[PHASE_COUNT];
    ConcreteEngramBank engram_bank;
    bool               has_custom_engram;
    ConcreteSolverMode solver;
    uint32_t           grid_n;
    uint32_t           brick_nx;
    uint32_t           brick_count;
    uint32_t           ablation_flags;
    uint32_t           particle_count;
    uint32_t           top_count;
    uint32_t           bot_count;
    uint32_t           gravel_stone_count;
    uint32_t           itz_bond_count;
    uint32_t           total_bonds;
    size_t             bond_vram_bytes;
    size_t             total_vram_bytes;
    float              spacing_m;
    float              horizon_m;
    float              particle_vol;
    float              top_weight_sum;
    float              gravel_frac;
    float              sand_frac;
    float              cement_frac;
    uint32_t           seed;
    bool               quiet;
    bool               ready;
} ConcreteGpuSim;

typedef struct ConcreteSimInitCfg {
    ConcretePreset     preset;
    ConcreteLoadMode   load_mode;
    ConcreteVisMode    vis_mode;
    ConcreteSolverMode solver;
    uint32_t           grid_n;
    uint32_t           ablation_flags;
    uint32_t           seed;
    uint32_t           substeps_per_frame;
    const char        *engram_path; // optional ENGR0001 path (nullptr = built-in preset synthesis)
    bool               quiet;
} ConcreteSimInitCfg;

typedef struct ConcreteBenchResult {
    uint32_t grid_n;
    size_t   bond_vram_bytes;
    size_t   total_vram_bytes;
    double   gpu_ms_step;
    double   p_wave_arrival_us;
    double   peak_stress_pa;
    double   crack_frac;
    double   l2_disp_error;
    double   l2_stress_error;
    double   promoted_frac;
    double   newton3_residual;
} ConcreteBenchResult;

[[nodiscard]] int  concrete_gpu_sim_init(VulkanContext *vk, ConcreteGpuSim *sim,
                                         ConcreteConfig *cfg, uint32_t seed);
[[nodiscard]] int  concrete_gpu_sim_init_ex(VulkanContext *vk, ConcreteGpuSim *sim,
                                            const ConcreteSimInitCfg *init_cfg,
                                            ConcreteConfig *cfg);
void               concrete_gpu_sim_shutdown(ConcreteGpuSim *sim);
[[nodiscard]] int  concrete_gpu_sim_reset(ConcreteGpuSim *sim, ConcreteConfig *cfg, uint32_t seed);
void               concrete_gpu_sim_update_materials(ConcreteGpuSim *sim, ConcreteConfig *cfg);

// Zero-CPU-readback autonomous GPU compute recording (runs N explicit microsecond substeps on GPU!)
void               concrete_gpu_sim_record(ConcreteGpuSim *sim, VkCommandBuffer cmd,
                                           const ConcreteConfig *cfg, uint32_t substeps,
                                           VkSemaphore acquire, uint64_t signal_point);

// Headless Vulkan 1.4 benchmark with VkQueryPool timestamps & untimed shadow exact L2 reference
[[nodiscard]] int  concrete_gpu_sim_bench_run(ConcreteGpuSim *sim, const ConcreteConfig *cfg,
                                              uint32_t bench_steps, bool measure_l2,
                                              ConcreteBenchResult *out_res);

#endif /* CONCRETE_GPU_SIM_H */
