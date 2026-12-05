#ifndef ENGINE_GRAPH_H
#define ENGINE_GRAPH_H

#include "vulkan/types.h"
#include <stdint.h>

// ============================================================================
// Engine v0.3.1: Zero-Allocation C23 Per-Pass Render Graph & GPU Pass Profiler
// - Fixed-capacity per-frame DAG (0 heap allocations, < 5 us CPU compile)
// - Automatic minimal Vulkan 1.4 Synchronization2 barrier batching (RAW/WAW/WAR)
// - Zero redundant barriers across consecutive read-only passes (RAR merge)
// - Automatic VK_KHR_unified_image_layouts & skipped-producer UNDEFINED safety
// - Timeline-synchronized quad-buffered hardware VkQueryPool per-pass timestamps + debug labels
// ============================================================================

enum : uint32_t {
    RG_MAX_PASSES       = 32u,
    RG_MAX_RESOURCES    = 48u,
    RG_MAX_PASS_ACCESS  = 12u,
    RG_MAX_BARRIERS     = 24u,
    RG_MAX_MEM_BARRIERS = 4u,
    RG_INVALID_RES      = 0xFFFFFFFFu,
};

typedef uint32_t RgResHandle;

typedef enum : uint32_t {
    RG_RES_IMAGE  = 0u,
    RG_RES_BUFFER = 1u,
} RgResKind;

typedef enum : uint32_t {
    RG_PASS_COMPUTE  = 0u,
    RG_PASS_SHADOW   = 1u,
    RG_PASS_GI       = 2u,
    RG_PASS_SCENE    = 3u,
    RG_PASS_POST     = 4u,
    RG_PASS_OVERLAY  = 5u,
    RG_PASS_TRANSFER = 6u,
} RgPassType;

typedef enum : uint32_t {
    RG_USE_NONE             = 0u,
    RG_USE_COMPUTE_READ     = 1u,  // BDA / SSBO read in compute shader
    RG_USE_COMPUTE_WRITE    = 2u,  // BDA / SSBO / storage image write in compute
    RG_USE_COMPUTE_RW       = 3u,  // BDA / SSBO / storage image read+write in compute
    RG_USE_COMPUTE_SAMPLED  = 4u,  // Sampled image read in compute shader
    RG_USE_INDIRECT_READ    = 5u,  // Draw/dispatch indirect argument buffer read
    RG_USE_COLOR_WRITE      = 6u,  // Color attachment clear+write (discard prior)
    RG_USE_COLOR_RW         = 7u,  // Color attachment load+blend+write
    RG_USE_DEPTH_WRITE      = 8u,  // Depth attachment clear+write (discard prior)
    RG_USE_DEPTH_READ       = 9u,  // Depth attachment read-only test
    RG_USE_FRAG_SAMPLED     = 10u, // Sampled image read in fragment shader
    RG_USE_GRAPHICS_READ    = 11u, // BDA / vertex / fragment buffer read
    RG_USE_PRESENT          = 12u, // Present / foreign queue handoff boundary
    RG_USE_TRANSFER_SRC     = 13u, // Transfer copy/blit source (buffer or image)
    RG_USE_TRANSFER_DST     = 14u, // Transfer copy/blit/fill destination (buffer or image)
    RG_USE_DEPTH_RW         = 15u, // Depth attachment load+test+write (preserve prior)
    RG_USE_LOCAL_READ       = 16u, // Vulkan 1.4 dynamic rendering local read (BY_REGION)
} RgUsage;

typedef struct RgAccess {
    RgResHandle res;
    RgUsage     usage;
} RgAccess;

typedef void (*RgPassFn)(VkCommandBuffer cmd, void *user);

typedef struct RgVisPair {
    VkPipelineStageFlags2 stage;
    VkAccessFlags2        access;
} RgVisPair;

enum : uint32_t {
    RG_MAX_VIS_PAIRS = 8u,
};

typedef struct RgResourceState {
    RgResKind             kind;
    const char           *name;
    VkImage               image;
    VkImageAspectFlags    aspect;
    uint32_t              mip_base;
    uint32_t              mip_count;
    uint32_t              layer_base;
    uint32_t              layer_count;
    VkImageLayout         layout;
    VkImageLayout        *external_layout; // Optional persistent layout synced back after execute
    bool                  unified_general;
    VkPipelineStageFlags2 write_stage;
    VkAccessFlags2        write_access;
    VkPipelineStageFlags2 read_stages;
    VkPipelineStageFlags2 visible_stages;
    VkAccessFlags2        visible_access;
    RgVisPair             vis_pairs[RG_MAX_VIS_PAIRS];
    uint32_t              vis_pair_count;
    bool                  dirty_write;
    bool                  has_readers;
} RgResourceState;

typedef struct RgPassDesc {
    const char *name;
    RgPassType  type;
    RgPassFn    execute;
    void       *user;
    RgAccess    accesses[RG_MAX_PASS_ACCESS];
    uint32_t    access_count;
    bool        enabled;
} RgPassDesc;

typedef struct RgGraph {
    RgResourceState resources[RG_MAX_RESOURCES];
    uint32_t        res_count;
    RgPassDesc      passes[RG_MAX_PASSES];
    uint32_t        pass_count;
    uint32_t        executed_count;
    uint32_t        recorded_ts;
    uint32_t        frame_slot;
    bool            slot_reset_done;
    bool            ts_skip;
    bool            external_ts_open;
} RgGraph;

typedef struct RgBarrierBatch {
    VkImageMemoryBarrier2 image_barriers[RG_MAX_BARRIERS];
    uint32_t              image_count;
    VkMemoryBarrier2      mem_barriers[RG_MAX_MEM_BARRIERS];
    uint32_t              mem_count;
    VkMemoryBarrier2      mem_barrier;      // Union of mem_barriers[0..mem_count-1] for callers/tests
    VkDependencyFlags     dependency_flags; // VK_DEPENDENCY_BY_REGION_BIT for local-read batches
    bool                  has_mem_barrier;
} RgBarrierBatch;

typedef struct RgPassTiming {
    char       name[24];
    RgPassType type;
    uint32_t   gpu_us;
} RgPassTiming;

typedef struct RgProfileSnapshot {
    RgPassTiming passes[RG_MAX_PASSES];
    uint32_t     pass_count;
    uint32_t     total_us;
    uint64_t     samples;
} RgProfileSnapshot;

// Lifecycle for per-pass hardware timestamp profiler & debug labels.
void rg_init(VulkanContext *vk);
void rg_shutdown(VulkanContext *vk);
// Binds the frame's timeline semaphore & signal point so query slots are never
// host-reset or reused until GPU retirement is proven via vkGetSemaphoreCounterValue.
void rg_claim_frame(VkSemaphore acquire, uint64_t signal_point);
void rg_abort_frame(uint64_t signal_point);

// Pure C23 per-frame graph construction (zero heap allocations).
void rg_begin_frame(RgGraph *g, uint32_t frame_slot);

[[nodiscard]] RgResHandle rg_import_image(RgGraph *g,
                                          const char *name,
                                          VkImage image,
                                          VkImageAspectFlags aspect,
                                          uint32_t mip_base,
                                          uint32_t mip_count,
                                          VkImageLayout initial_layout,
                                          VkImageLayout *persistent_layout,
                                          bool unified_general);

// Multi-layer helper for 2D array images (e.g., 4-cascade CSM, cubemaps).
static inline RgResHandle rg_import_image_layers(RgGraph *g,
                                                 const char *name,
                                                 VkImage image,
                                                 VkImageAspectFlags aspect,
                                                 uint32_t mip_base,
                                                 uint32_t mip_count,
                                                 uint32_t layer_base,
                                                 uint32_t layer_count,
                                                 VkImageLayout initial_layout,
                                                 VkImageLayout *persistent_layout,
                                                 bool unified_general) {
    RgResHandle h = rg_import_image(g, name, image, aspect, mip_base, mip_count,
                                    initial_layout, persistent_layout, unified_general);
    if (h != RG_INVALID_RES && g != nullptr && h < g->res_count) {
        g->resources[h].layer_base  = layer_base;
        g->resources[h].layer_count = layer_count != 0u ? layer_count : 1u;
    }
    return h;
}

[[nodiscard]] RgResHandle rg_import_buffer(RgGraph *g,
                                           const char *name,
                                           VkPipelineStageFlags2 initial_write_stage,
                                           VkAccessFlags2 initial_write_access);

// Declares prior external/cross-frame write and/or read stages on an imported resource
// so the graph emits exact Vulkan 1.4 Sync2 RAW/WAW/WAR barriers on first use.
void rg_set_prior_access(RgGraph *g,
                         RgResHandle res,
                         VkPipelineStageFlags2 write_stage,
                         VkAccessFlags2 write_access,
                         VkPipelineStageFlags2 read_stages);

void rg_add_pass(RgGraph *g,
                 const char *name,
                 RgPassType type,
                 const RgAccess *accesses,
                 uint32_t access_count,
                 RgPassFn execute,
                 void *user);

// Deterministic barrier planner for a single pass (also directly unit-tested).
void rg_plan_pass_barriers(RgGraph *g, uint32_t pass_index, RgBarrierBatch *out_batch);

// Plans a maximal hazard-free wave starting at first_pass and coalesces all entry
// barriers into one batch. Returns the number of passes in the wave (>= 1 when valid).
uint32_t rg_plan_wave_barriers(RgGraph *g, uint32_t first_pass, RgBarrierBatch *out_batch);

// Executes any pending passes added since the last flush (batched Sync2 barriers + timestamps).
void rg_flush(RgGraph *g, VkCommandBuffer cmd);

// Brackets an externally recorded dynamic rendering pass (e.g. SceneHDR) in the same GPU profile.
void rg_begin_external_pass(RgGraph *g, VkCommandBuffer cmd, const char *name, RgPassType type);
void rg_end_external_pass(RgGraph *g, VkCommandBuffer cmd);

// Seals timestamp tracking for the frame and syncs persistent external image layouts.
void rg_end_frame(RgGraph *g);

// Latest non-blocking retired per-pass GPU timing snapshot.
void rg_get_profile(RgProfileSnapshot *out);

#endif /* ENGINE_GRAPH_H */
