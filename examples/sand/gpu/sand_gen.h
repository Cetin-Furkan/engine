#ifndef SAND_GEN_H
#define SAND_GEN_H

#include "sand.h"
#include "vulkan/bda.h"
#include "vulkan/types.h"

typedef struct SandGpuGen {
    VulkanContext   *vk;
    VkPipelineLayout layout;
    VkPipeline       pipe_seed;
    VkPipeline       pipe_mesh;
    VkPipeline       pipe_stats;
    VkPipeline       pipe_finalize;

    DaBuffer         specs_buf;      // 10 x 128B lightweight recipes
    DaBuffer         recipes_buf;    // 10 x 544B GPU-generated cleavage planes & scoops
    DaBuffer         verts_buf;      // 153,600 x 32B GPU-generated 3D sand meshes (4.69 MiB)
    DaBuffer         stats_buf;      // 10 x 128B GPU-computed exact micro-morphometry
    DaBuffer         stats_ring_buf; // 4-slot timeline-retired host readback mirror (zero stalls!)
    DaBuffer         indirect_buf;   // 16B GPU-written VkDrawIndirectCommand

    VkQueryPool      ts_pool;
    float            gpu_gen_ms;
    bool             ts_armed;
    uint64_t         ts_point;

    uint64_t         ring_point[SAND_STATS_RING_SLOTS];
    uint32_t         ring_slot;

    SandSpecGpu      specs_cpu[SAND_GRAIN_COUNT];
    SandStatsGpu     last_stats[SAND_GRAIN_COUNT];
    bool             stats_valid;
    bool             dirty;
    bool             ready;
} SandGpuGen;

[[nodiscard]] int sand_gpu_gen_init(VulkanContext *vk, SandGpuGen *gen, uint32_t master_seed);
void              sand_gpu_gen_shutdown(SandGpuGen *gen);
void              sand_gpu_gen_request_seed(SandGpuGen *gen, uint32_t master_seed);
void              sand_gpu_gen_record(SandGpuGen *gen, VkCommandBuffer cmd,
                                      VkSemaphore acquire, uint64_t signal_point);

#endif /* SAND_GEN_H */
