#ifndef CONCRETE_GPU_SIM_H
#define CONCRETE_GPU_SIM_H

#include "concrete.h"
#include "vulkan/bda.h"
#include "vulkan/core.h"
#include <stdint.h>

typedef struct ConcreteGpuSim {
    VulkanContext     *vk;
    VkPipelineLayout   layout;
    VkPipeline         pipe_dilatation;
    VkPipeline         pipe_force;
    VkPipeline         pipe_integrate;

    DaBuffer           particles_buf;
    DaBuffer           fields_buf;
    DaBuffer           bonds_buf;
    DaBuffer           mats_buf;
    DaBuffer           sensor_buf;
    DaBuffer           sensor_ring_buf; // 4-slot timeline-guarded zero-stall HUD readback ring
    DaBuffer           hist_buf;
    DaBuffer           gmask_buf;

    uint64_t           ring_points[CONCRETE_SENSOR_RING];
    uint32_t           ring_cursor;
    ConcreteSensorGpu  last_sensor;     // Retired N-3 snapshot for HUD (0 CPU stalls!)

    ConcreteMatGpu     mats[PHASE_COUNT];
    uint32_t           particle_count;
    uint32_t           top_count;
    uint32_t           bot_count;
    uint32_t           gravel_stone_count;
    uint32_t           itz_bond_count;
    uint32_t           total_bonds;
    float              spacing_m;
    float              horizon_m;
    float              particle_vol;
    float              gravel_frac;
    float              sand_frac;
    float              cement_frac;
    uint32_t           seed;
    bool               ready;
} ConcreteGpuSim;

[[nodiscard]] int  concrete_gpu_sim_init(VulkanContext *vk, ConcreteGpuSim *sim,
                                         ConcreteConfig *cfg, uint32_t seed);
void               concrete_gpu_sim_shutdown(ConcreteGpuSim *sim);
[[nodiscard]] int  concrete_gpu_sim_reset(ConcreteGpuSim *sim, ConcreteConfig *cfg, uint32_t seed);
void               concrete_gpu_sim_update_materials(ConcreteGpuSim *sim, ConcreteConfig *cfg);

// Zero-CPU-readback autonomous GPU compute recording (runs N explicit microsecond substeps on GPU!)
void               concrete_gpu_sim_record(ConcreteGpuSim *sim, VkCommandBuffer cmd,
                                           const ConcreteConfig *cfg, uint32_t substeps,
                                           VkSemaphore acquire, uint64_t signal_point);

#endif /* CONCRETE_GPU_SIM_H */
