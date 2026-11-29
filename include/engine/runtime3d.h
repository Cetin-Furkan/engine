#ifndef ENGINE_RUNTIME3D_H
#define ENGINE_RUNTIME3D_H

#include "ecs/ecs_gpu.h"
#include "engine/app.h"
#include "graph/graph.h"
#include "vulkan/types.h"
#include <stdint.h>

// ============================================================================
// Engine v0.3.4: Reusable Opt-In 3D Engine Runtime & Render-Target Pool
// - Sits strictly above the platform core (bin/minimal strips 100% of symbols)
// - Unified pooled Reverse-Z Depth + MSAA Coverage + Linear HDR EngineTargets
//   (1 MiB UMA / 16 MiB Discrete pool granularity, lazy attachment memory +
//   memory priority chaining, generation-safe resize/teardown)
// - Ordered subsystem init/shutdown with LIFO rollback, timeline claim/abort
//   fan-out, Render Graph HDR->SSR->Bloom->AgX post chain, ECS->GPU BDA sync,
//   and standardized GPU/RSS benchmark telemetry accumulator
// ============================================================================

enum : uint32_t {
    ENGINE_RT_MAX_SLOTS = 16u,
};

typedef enum Engine3DFlags : uint32_t {
    ENGINE_3D_NONE     = 0u,
    ENGINE_3D_GRAPH    = 1u << 0,
    ENGINE_3D_POST     = 1u << 1,
    ENGINE_3D_LIGHTING = 1u << 2,
    ENGINE_3D_TEXTURE  = 1u << 3,
    ENGINE_3D_SCENE    = 1u << 4,
    ENGINE_3D_PHYSICS  = 1u << 5,
    ENGINE_3D_GIZMO    = 1u << 6,
    ENGINE_3D_CHROME   = 1u << 7,
    ENGINE_3D_ECS_GPU  = 1u << 8,
    ENGINE_3D_GPU_EXEC = 1u << 9,
    ENGINE_3D_STANDARD = ENGINE_3D_GRAPH | ENGINE_3D_POST | ENGINE_3D_LIGHTING |
                         ENGINE_3D_TEXTURE | ENGINE_3D_SCENE | ENGINE_3D_CHROME |
                         ENGINE_3D_ECS_GPU | ENGINE_3D_GPU_EXEC,
    ENGINE_3D_FULL     = ENGINE_3D_STANDARD | ENGINE_3D_PHYSICS | ENGINE_3D_GIZMO,
} Engine3DFlags;

typedef struct EngineRtMemSlot {
    VkDeviceMemory memory;
    VkDeviceSize   capacity;
    uint32_t       type_index;
    bool           live;
} EngineRtMemSlot;

typedef struct EngineRtImage {
    VkImage        image;
    VkDeviceMemory memory;
    VkImageView    view;
} EngineRtImage;

typedef struct EngineRtTargetSlot {
    EngineRtImage depth;
    EngineRtImage coverage;
    EngineRtImage hdr;
    uint32_t      width;
    uint32_t      height;
    uint32_t      generation;
    bool          used;
} EngineRtTargetSlot;

typedef struct Engine3DRuntime {
    uint32_t              requested_flags;
    uint32_t              active_flags;
    VkFormat              depth_format;
    VkFormat              hdr_format;
    VkSampleCountFlagBits samples;

    EngineRtMemSlot       depth_pool[ENGINE_RT_MAX_SLOTS];
    EngineRtMemSlot       cover_pool[ENGINE_RT_MAX_SLOTS];
    EngineRtMemSlot       hdr_pool[ENGINE_RT_MAX_SLOTS];
    EngineRtTargetSlot    targets[ENGINE_RT_MAX_SLOTS];
    uint32_t              target_gen;

    RgGraph               rg;
    uint32_t              rg_slot;
    bool                  rg_open;
    uint64_t              post_last_ns;

    EcsGpuStream          ecs_stream;
    bool                  initialized;
} Engine3DRuntime;

// Standardized steady-state benchmark accumulator shared across hosted apps.
typedef struct EngineBenchAccum {
    uint32_t target_frames;
    uint32_t warmup_frames;
    uint32_t frames;
    uint32_t samples;
    uint64_t last_seq;
    uint64_t sum_tot_ns;
    uint64_t sum_comp_ns;
    uint64_t sum_rend_ns;
    uint64_t min_tot_ns;
    uint64_t max_tot_ns;
    uint64_t t0_ns;
    bool     done;
} EngineBenchAccum;

typedef struct EngineBenchSummary {
    uint32_t frames;
    uint32_t samples;
    double   wall_ms;
    double   avg_tot_us;
    double   min_tot_us;
    double   max_tot_us;
    double   avg_comp_us;
    double   avg_rend_us;
    uint64_t rss_kib;
    uint64_t hwm_kib;
} EngineBenchSummary;

// ----------------------------------------------------------------------------
// Pure CPU Utility & Benchmark Telemetry Helpers (Zero Vulkan Link Dependency)
// ----------------------------------------------------------------------------

[[nodiscard]] VkSampleCountFlagBits engine_3d_resolve_msaa_samples(
    uint32_t recommended, const char *env_val, VkSampleCountFlags supported_mask);
[[nodiscard]] float engine_3d_compute_dt_s(uint64_t *io_last_ns, uint64_t now_ns);
void engine_3d_read_rss_kib(uint64_t *out_rss_kib, uint64_t *out_hwm_kib);

void engine_bench_init(EngineBenchAccum *b, uint32_t target_frames, uint32_t warmup_frames);
// Advances frame/sample accumulation; returns true once on the frame target_frames is reached.
[[nodiscard]] bool engine_bench_tick(EngineBenchAccum *b, uint64_t now_ns,
                                     uint64_t comp_ns, uint64_t rend_ns,
                                     uint64_t tot_ns, uint64_t seq);
void engine_bench_summary(const EngineBenchAccum *b, uint64_t now_ns, EngineBenchSummary *out);

// ----------------------------------------------------------------------------
// Vulkan 1.4 3D Engine Runtime & Pooled Render-Target Services
// ----------------------------------------------------------------------------

[[nodiscard]] int engine_3d_init(Engine3DRuntime *rt, VulkanContext *vk, uint32_t flags);
void engine_3d_shutdown(Engine3DRuntime *rt, VulkanContext *vk);

[[nodiscard]] int engine_3d_create_targets(Engine3DRuntime *rt, VulkanContext *vk,
                                           EngineTargets *targets,
                                           uint32_t width, uint32_t height);
void engine_3d_destroy_targets(Engine3DRuntime *rt, VulkanContext *vk, EngineTargets *targets);
[[nodiscard]] bool engine_3d_find_target_size(const Engine3DRuntime *rt, VkImage depth_image,
                                              uint32_t *out_w, uint32_t *out_h);
void engine_3d_target_pool_stats(const Engine3DRuntime *rt,
                                 uint64_t *out_depth_bytes, uint64_t *out_cover_bytes);

void engine_3d_claim_frame(Engine3DRuntime *rt, VkSemaphore acquire, uint64_t signal_point);
void engine_3d_abort_frame(Engine3DRuntime *rt, uint64_t signal_point);

[[nodiscard]] RgGraph *engine_3d_begin_graph(Engine3DRuntime *rt);
void engine_3d_begin_scene_pass(Engine3DRuntime *rt, VkCommandBuffer cmd);
void engine_3d_end_scene_pass(Engine3DRuntime *rt, VkCommandBuffer cmd);

void engine_3d_post_process(Engine3DRuntime *rt, VkCommandBuffer cmd, uint32_t slot_index,
                            VkImage hdr_image, VkImageView hdr_view,
                            VkImage swap_image, VkImageView swap_view, VkFormat swap_format,
                            uint32_t width, uint32_t height,
                            bool unified_internal, bool unified_swap, bool hdr_active);

// Propagates dirty ECS transforms, syncs dirty-only records to the timeline-guarded
// BDA EcsGpuStream, and optionally submits visible ECS renderables to src/scene/.
uint32_t engine_3d_sync_ecs(Engine3DRuntime *rt, EcsWorld *ecs, bool submit_scene);

static inline VkFormat engine_3d_depth_format(const Engine3DRuntime *rt) {
    return rt != nullptr ? rt->depth_format : VK_FORMAT_UNDEFINED;
}

static inline VkFormat engine_3d_hdr_format(const Engine3DRuntime *rt) {
    return rt != nullptr ? rt->hdr_format : VK_FORMAT_UNDEFINED;
}

static inline VkSampleCountFlagBits engine_3d_samples(const Engine3DRuntime *rt) {
    return rt != nullptr ? rt->samples : VK_SAMPLE_COUNT_1_BIT;
}

#endif /* ENGINE_RUNTIME3D_H */
