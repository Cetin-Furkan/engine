#ifndef FLUID_FLIP_PBF_SIM_H
#define FLUID_FLIP_PBF_SIM_H

#include "fluid_flip.h"
#include "gold/gold_app_cam3d.h"
#include "vulkan/bda.h"
#include "vulkan/core.h"

typedef struct PbfSim {
    uint32_t         particle_count;
    uint32_t         grid_dim[3];
    uint32_t         total_cells;
    float            h;
    float            particle_rad;

    FluidPreset      preset;
    bool             paused;
    bool             wave_on;
    bool             obstacle_on;
    float            sim_time_s;
    uint64_t         step_index;

    float            tank_min[3];
    float            tank_max[3];
    float            piston_x;
    float            piston_vx;
    float            obstacle_pos[3];
    float            obstacle_vel[3];
    float            obstacle_rad;

    // GPU BDA allocations
    DaBuffer         params_buf;
    DaBuffer         particles_buf;
    DaBuffer         sorted_buf;
    DaBuffer         cell_counts_buf;
    DaBuffer         cell_offsets_buf;
    DaBuffer         cell_cursors_buf;
    DaBuffer         particle_cells_buf;

    // Compute pipelines & Gold 3-pass hierarchical prefix sum
    VkPipelineLayout comp_layout;
    VkPipeline       pipe_predict;
    VkPipeline       pipe_scatter;
    VkPipeline       pipe_lambda;
    VkPipeline       pipe_delta;
    VkPipeline       pipe_finish;
    GoldPrefixSumGpu prefix_sum;

    // GPU timestamp telemetry
    VkQueryPool      query_pool;
    float            last_gpu_ms;
    bool             query_valid;
    bool             ready;
} PbfSim;

[[nodiscard]] int  pbf_sim_init(VulkanContext *vk, PbfSim *sim,
                                uint32_t particle_count, FluidPreset preset);
void               pbf_sim_shutdown(VulkanContext *vk, PbfSim *sim);
void               pbf_sim_reset(VulkanContext *vk, PbfSim *sim, FluidPreset preset);

// Advance piston/obstacle kinematics on CPU and upload 128B params_buf.
void               pbf_sim_advance_kinematics(PbfSim *sim, float dt_s);

// Record 100% GPU PBF substeps (predict -> Gold prefix sum -> scatter -> 3x lambda/delta -> XSPH/vorticity).
void               pbf_sim_record_compute(VulkanContext *vk, VkCommandBuffer cmd,
                                          PbfSim *sim, uint32_t substeps, float substep_dt);

// Harvest previous frame GPU timestamp duration (non-blocking).
void               pbf_sim_poll_telemetry(VulkanContext *vk, PbfSim *sim);

// Synchronous GPU step helper (used by headless test_fluid_flip).
[[nodiscard]] int  pbf_sim_step_sync(VulkanContext *vk, PbfSim *sim,
                                     uint32_t substeps, float substep_dt);

#endif /* FLUID_FLIP_PBF_SIM_H */
