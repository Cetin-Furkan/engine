#ifndef RVE_GPU_H
#define RVE_GPU_H

#include "concrete_rve.h"
#include "sim/rve_meso.h"
#include "vulkan/bda.h"
#include "vulkan/types.h"

typedef struct RveGpuSim {
    VulkanContext   *vk;
    VkPipelineLayout layout;
    VkPipelineLayout mesh_layout;

    VkPipeline       pipe_gen_seed;
    VkPipeline       pipe_gen_mesh;
    VkPipeline       pipe_grid_clear;
    VkPipeline       pipe_grid_insert;
    VkPipeline       pipe_dilatation;
    VkPipeline       pipe_itz_eval;
    VkPipeline       pipe_binder_force;
    VkPipeline       pipe_grain_step;
    VkPipeline       pipe_integrate;
    VkPipeline       pipe_reduce_boxes;
    VkPipeline       pipe_reduce_global;

    DaBuffer         nodes_buf;
    DaBuffer         fields_buf;
    DaBuffer         bonds_buf;
    DaBuffer         itz_bonds_buf;
    DaBuffer         node_itz_idx_buf;
    DaBuffer         grain_itz_idx_buf;
    DaBuffer         anchor_itz_idx_buf;
    DaBuffer         anchors_buf;
    DaBuffer         grains_buf[2];
    DaBuffer         specs_buf;
    DaBuffer         recipes_buf;
    DaBuffer         hulls_buf;
    DaBuffer         verts_buf;
    DaBuffer         box_mats_buf;
    DaBuffer         box_meta_buf;
    DaBuffer         state_buf;
    DaBuffer         frames_buf;
    DaBuffer         frames_ring_buf;
    DaBuffer         engrams_buf;
    DaBuffer         grid_cnt_buf;
    DaBuffer         grid_ids_buf;
    DaBuffer         uniforms_buf;

    RveMesostructure meso;
    RveUniformsGpu   uniforms_cpu;

    uint32_t         active_grain_buf;
    uint32_t         step_idx;
    uint32_t         total_steps;
    bool             enable_render;
    bool             dirty_meshes;
    bool             ready;

    uint64_t         ring_points[RVE_RING_SLOTS];
    uint32_t         ring_cursor;
    RveGroundTruthFrame last_frame;
    RveSimStateGpu      last_state;
    bool                telem_valid;
    size_t              total_vram_bytes;
} RveGpuSim;

typedef struct RveHeadlessResult {
    uint32_t             box_count;
    uint32_t             grain_count;
    uint32_t             node_count;
    uint32_t             active_node_count;
    uint32_t             binder_bond_count;
    uint32_t             itz_bond_count;
    uint32_t             frame_count;
    size_t               total_vram_bytes;
    double               gpu_total_ms;
    double               gpu_ms_per_step;
    float                peak_axial_stress_pa;
    float                peak_shear_stress_pa;
    RveGroundTruthFrame *frames;      // [frame_count] global frames
    RveGroundTruthFrame *box_frames;  // [box_count] final per-box frames
    RveEngramSample     *engrams;     // [box_count] final per-box engrams
    RveGrainKinematics  *kinematics;  // [grain_count] final grain 6-DOF kinematics
    float              (*frame_quats)[4]; // [frame_count] representative grain quaternion (x,y,z,w)
} RveHeadlessResult;

[[nodiscard]] int rve_gpu_sim_init(VulkanContext *vk, RveGpuSim *sim,
                                   const RveGridConfig *cfg, bool enable_render);
void rve_gpu_sim_shutdown(RveGpuSim *sim);
[[nodiscard]] int rve_gpu_sim_reset(RveGpuSim *sim, const RveGridConfig *cfg);

// Records substeps onto an active graphics/compute command buffer (for interactive viewer)
void rve_gpu_sim_record(RveGpuSim *sim, VkCommandBuffer cmd, uint32_t substeps,
                        VkSemaphore acquire, uint64_t signal_point);

// Standalone headless Vulkan 1.4 execution with VkQueryPool GPU timestamps
[[nodiscard]] int rve_gpu_run_headless(VulkanContext *vk, const RveGridConfig *cfg,
                                       uint32_t steps, uint32_t export_stride,
                                       RveHeadlessResult *out_res);
// Reuse an already-initialized RveGpuSim across multiple test configurations (avoids recreating pipelines)
[[nodiscard]] int rve_gpu_run_headless_reuse(RveGpuSim *sim, const RveGridConfig *cfg,
                                             uint32_t steps, uint32_t export_stride,
                                             RveHeadlessResult *out_res);
void rve_headless_result_free(RveHeadlessResult *res);

#endif /* RVE_GPU_H */
