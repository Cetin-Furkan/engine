#ifndef GRANBOX_GPU_BOX_SIM_H
#define GRANBOX_GPU_BOX_SIM_H

#include "granbox.h"
#include "vulkan/bda.h"
#include "vulkan/types.h"

typedef struct GranSimInitCfg {
    uint32_t       master_seed;
    GranDropMode   drop_mode;
    GranSolverMode solver;
    uint32_t       body_count;
    uint32_t       ablation_flags;
    bool           enable_render;
    bool           render_only;
    bool           quiet;
} GranSimInitCfg;

typedef struct GranBenchResult {
    uint32_t body_count;
    uint32_t coarse_count;
    uint32_t sand_count;
    uint64_t vram_bytes;
    double   ms_per_step;
    double   gpu_ns_step;
    uint64_t contact_count;
    double   energy;
    double   momentum_residual;
    double   l2_error;
    uint64_t pruned_pairs;
    uint64_t total_pairs;
    uint64_t overflow_pairs;
    uint64_t dropped_pairs;
    uint32_t max_pairs_cap;
    float    linear_momentum[3];
    float    angular_momentum[3];
} GranBenchResult;

typedef struct GranGpuSim {
    VulkanContext   *vk;
    VkPipelineLayout gen_layout;
    VkPipelineLayout dem_layout;
    VkPipelineLayout ds_layout;

    VkPipeline       pipe_gen_seed;
    VkPipeline       pipe_gen_mesh;
    VkPipeline       pipe_grid_clear;
    VkPipeline       pipe_dem_step;

    VkPipeline       pipe_ds_grid_clear;
    VkPipeline       pipe_ds_grid_count;
    VkPipeline       pipe_ds_grid_prefix;
    VkPipeline       pipe_ds_grid_scatter;

    VkPipeline       pipe_dsa_index;
    VkPipeline       pipe_dsa_sym_pairs;
    VkPipeline       pipe_dsa_edge_prefix;
    VkPipeline       pipe_dsa_narrowphase;
    VkPipeline       pipe_dsa_integrate;

    VkPipeline       pipe_mla_cull;
    VkPipeline       pipe_mla_step_fast;
    VkPipeline       pipe_mla_overflow;
    VkPipeline       pipe_mla_step;

    VkPipeline       pipe_nsa_compress;
    VkPipeline       pipe_nsa_pairs;
    VkPipeline       pipe_nsa_narrowphase;
    VkPipeline       pipe_nsa_integrate;

    DaBuffer         specs_buf;
    DaBuffer         recipes_buf;
    DaBuffer         hulls_buf;
    DaBuffer         verts_buf;
    DaBuffer         mla_shapes_buf;
    DaBuffer         bodies_buf[2];
    DaBuffer         bodies_mla_buf[2];
    DaBuffer         fine_cnt_buf;
    DaBuffer         fine_off_buf;
    DaBuffer         coarse_cnt_buf;
    DaBuffer         coarse_off_buf;
    DaBuffer         sorted_ids_buf;
    DaBuffer         sorted_packed_buf;
    DaBuffer         topk_ids_buf;
    DaBuffer         topk_cnt_buf;
    DaBuffer         pairs_buf;
    DaBuffer         body_edge_cnt_buf;
    DaBuffer         body_edge_off_buf;
    DaBuffer         body_edge_refs_buf;
    DaBuffer         nsa_cells_buf;
    DaBuffer         counters_buf;
    DaBuffer         uniforms_buf;
    DaBuffer         wg_reduce_buf;
    DaBuffer         telem_buf;
    DaBuffer         telem_ring_buf;

    uint32_t         body_count;
    uint32_t         coarse_count;
    uint32_t         sand_count;
    uint32_t         coarse_subdiv;
    uint32_t         sand_subdiv;
    uint32_t         coarse_mesh_verts;
    uint32_t         sand_mesh_verts;
    GranSolverMode   solver;
    uint32_t         ablation_flags;
    bool             enable_render;

    uint32_t         fine_gx, fine_gy, fine_gz, fine_cells;
    uint32_t         coarse_gx, coarse_gy, coarse_gz, coarse_cells;
    float            fine_cell_m;
    float            coarse_cell_m;
    float            fine_origin_x, fine_origin_z;
    float            coarse_origin_x, coarse_origin_z;
    float            grid_origin_y;
    float            r_max_sand;
    float            r_max_coarse;
    uint32_t         max_pairs;
    uint32_t         wg_reduce_count;

    uint64_t         sim_vram_bytes;
    double           last_gpu_ms_step;

    uint32_t         active_buf;
    uint32_t         ring_slot;
    uint64_t         ring_point[GRAN_TELEM_RING_SLOTS];

    GranShapeSpecGpu specs_cpu[GRAN_SHAPE_COUNT];
    GranTelemGpu     last_telem;
    bool             telem_valid;

    float            vibe_phase;
    float            vibe_y_cur;
    bool             dirty_shapes;
    bool             ready;
} GranGpuSim;

int  gran_gpu_sim_init(VulkanContext *vk, GranGpuSim *sim, uint32_t master_seed, GranDropMode drop_mode);
int  gran_gpu_sim_init_ex(VulkanContext *vk, GranGpuSim *sim, const GranSimInitCfg *cfg);
void gran_gpu_sim_shutdown(GranGpuSim *sim);
void gran_gpu_sim_reset(GranGpuSim *sim, uint32_t master_seed, GranDropMode drop_mode, bool regenerate_shapes);
void gran_gpu_sim_reset_ex(GranGpuSim *sim, uint32_t master_seed, GranDropMode drop_mode,
                           GranSolverMode solver, uint32_t ablation_flags, bool regenerate_shapes);
void gran_gpu_sim_record(GranGpuSim *sim, VkCommandBuffer cmd,
                         const GranConfig *cfg,
                         VkSemaphore acquire, uint64_t signal_point);

int  gran_gpu_sim_bench_run(GranGpuSim *sim, uint32_t steps, uint32_t substeps_per_step,
                            bool vibrate, bool measure_l2_vs_ref, GranBenchResult *out_res);
int  gran_gpu_sim_read_bodies(GranGpuSim *sim, GranBodyGpu *out_bodies);
/* Invariant: in_bodies must place all coarse bodies (is_sand == 0) in [0 .. coarse_count - 1]
 * before all sand bodies (is_sand != 0) in [coarse_count .. body_count - 1]. */
int  gran_gpu_sim_write_bodies(GranGpuSim *sim, const GranBodyGpu *in_bodies);
int  gran_gpu_sim_compute_kinematics_stats(GranGpuSim *sim, const GranBodyGpu *bodies,
                                           double *out_energy, float out_lin_mom[3], float out_ang_mom[3]);

#endif /* GRANBOX_GPU_BOX_SIM_H */
