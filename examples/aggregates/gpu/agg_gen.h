#ifndef AGG_GEN_H
#define AGG_GEN_H

#include "aggregates.h"
#include "vulkan/bda.h"
#include "vulkan/types.h"

// ============================================================================
// Autonomous 100% GPU Coarse Aggregate Mesh Generator (Vulkan 1.4 Compute BDA)
// ============================================================================

typedef struct AggGpuGen {
    VulkanContext   *vk;
    VkPipelineLayout layout;
    VkPipeline       pipe_seed;
    VkPipeline       pipe_mesh;
    VkPipeline       pipe_stats;
    VkPipeline       pipe_finalize;

    DaBuffer         specs_buf;      // 10 x 128B lightweight specs uploaded by CPU
    DaBuffer         recipes_buf;    // 10 x 704B GPU-generated cleavage planes & concave scoops
    DaBuffer         verts_buf;      // 345,600 x 48B GPU-generated 3D rock meshes (16.59 MiB)
    DaBuffer         stats_buf;      // 10 x 128B GPU-computed exact morphometry
    DaBuffer         stats_ring_buf; // 4-slot timeline-retired host readback mirror (zero stalls!)
    DaBuffer         indirect_buf;   // 16B GPU-written VkDrawIndirectCommand!

    VkQueryPool      ts_pool;        // 2-slot GPU timestamp query for exact generation ms
    float            gpu_gen_ms;
    bool             ts_armed;
    uint64_t         ts_point;

    uint64_t         ring_point[AGG_STATS_RING_SLOTS];
    uint32_t         ring_slot;
    uint32_t         generation_id;

    AggregateSpecGpu  specs_cpu[AGG_STONE_COUNT];
    AggregateStatsGpu last_stats[AGG_STONE_COUNT];
    bool              stats_valid;
    bool              dirty;
    bool              ready;
} AggGpuGen;

[[nodiscard]] int agg_gpu_gen_init(VulkanContext *vk, AggGpuGen *gen, uint32_t master_seed);
void              agg_gpu_gen_shutdown(AggGpuGen *gen);
void              agg_gpu_gen_request_seed(AggGpuGen *gen, uint32_t master_seed);

// Runs all 4 GPU compute passes ONLY when dirty (boot or pressing R), and harvests retired
// morphometry + GPU generation timestamp with ZERO CPU stalls!
void              agg_gpu_gen_record(AggGpuGen *gen, VkCommandBuffer cmd,
                                     VkSemaphore acquire, uint64_t signal_point);

#endif /* AGG_GEN_H */
