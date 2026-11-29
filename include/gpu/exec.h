#ifndef ENGINE_GPU_EXEC_H
#define ENGINE_GPU_EXEC_H

#include "vulkan/types.h"
#include <stddef.h>
#include <stdint.h>

// ============================================================================
// Autonomous GPU Instruction & Command Executor (Vulkan 1.4 TrueUMA BDA Ring)
// - CPU enqueues 64-byte GpuExecInst packets fire-and-forget into a 4-slice
//   timeline-guarded BDA ring (0.00 MiB lazy overhead on World 0; stripped
//   from bin/minimal).
// - GPU executes queued opcodes autonomously via 1 compute dispatch and emits
//   VkDispatchIndirectCommand / VkDrawIndirectCommand / BDA deformations
//   directly in device memory with ZERO CPU polling and ZERO GPU->CPU readback.
// ============================================================================

enum : uint32_t {
    K_GPU_EXEC_RING_SLOTS   = 4u,
    K_GPU_EXEC_MAX_INSTS    = 256u,
    K_GPU_EXEC_DEFORM_NODES = 24u,
};

typedef enum GpuExecOpcode : uint32_t {
    GPU_OP_NOP                  = 0u,
    GPU_OP_ZERO_U32_BDA         = 1u, // dst_bda[0..count-1] = 0u
    GPU_OP_BUILD_DISPATCH_1D    = 2u, // cnt = *src_bda -> VkDispatchIndirectCommand at dst_bda
    GPU_OP_BUILD_DRAW_INDIRECT  = 3u, // cnt = *src_bda -> VkDrawIndirectCommand at dst_bda
    GPU_OP_AVBD_TO_SCENE_DEFORM = 4u, // AvbdVertex[src_bda] -> SceneDeformSlot[dst_bda] (0 CPU readback)
    GPU_OP_COPY_STRIDED_BDA     = 5u, // Copy count records of arg0 u32s (src stride arg1 -> dst stride arg2)
    GPU_OP_TERRAIN_FILTER_BATCH = 6u, // cnt = *src_bda -> { cnt ? arg0 : 0, cnt ? arg1 : 0, cnt } at dst_bda
} GpuExecOpcode;

enum : uint32_t {
    GPU_EXEC_FLAG_NONE           = 0u,
    GPU_EXEC_FLAG_NONZERO_ONLY   = 1u << 0, // BUILD_DISPATCH_1D: emit {arg0,arg1,arg2} iff cnt > 0 else {0,0,0}
    GPU_EXEC_FLAG_RESET_SRC      = 1u << 1, // Zero *src_bda after reading count
    GPU_EXEC_FLAG_ZERO_AUX       = 1u << 2, // Zero *aux_bda alongside primary op
    GPU_EXEC_FLAG_SCALE_VERTEX   = 1u << 3, // BUILD_DRAW_INDIRECT: vertexCount = cnt * arg0, instanceCount = (cnt>0)
    GPU_EXEC_FLAG_SET_NODE_COUNT = 1u << 4, // AVBD_TO_SCENE_DEFORM: also write dst->node_count = count
};

// 64-byte (1 cache line) autonomous GPU instruction packet.
typedef struct GpuExecInst {
    alignas(64) uint32_t opcode;
    uint32_t             flags;
    uint32_t             count;
    uint32_t             arg0;
    uint32_t             arg1;
    uint32_t             arg2;
    uint32_t             arg3;
    uint32_t             pad0;
    uint64_t             src_bda;
    uint64_t             dst_bda;
    uint64_t             aux_bda;
    uint64_t             param_bda;
} GpuExecInst;

static_assert(sizeof(GpuExecInst) == 64u, "GpuExecInst must be 64 bytes");
static_assert(offsetof(GpuExecInst, src_bda) == 32u, "GpuExecInst::src_bda offset");
static_assert(offsetof(GpuExecInst, dst_bda) == 40u, "GpuExecInst::dst_bda offset");
static_assert(offsetof(GpuExecInst, aux_bda) == 48u, "GpuExecInst::aux_bda offset");
static_assert(offsetof(GpuExecInst, param_bda) == 56u, "GpuExecInst::param_bda offset");

// Optional 576-byte (64B-aligned) mapping descriptor for GPU_OP_AVBD_TO_SCENE_DEFORM.
// Transforms solved world-space AvbdVertex positions into instance-local SceneDeformSlot
// displacements directly on the GPU on the exact same frame.
typedef struct GpuExecDeformMap {
    alignas(64) float inv_m[9];                     // Row-major 3x3 world -> local rotation/scale inverse
    uint32_t          node_count;                   // 1..K_GPU_EXEC_DEFORM_NODES
    float             debug_heat;                   // Optional heatmap blend written to SceneDeformSlot
    uint32_t          flags;                        // Bit 0: overwrite debug_heat
    uint32_t          pad0[4];
    uint32_t          vert_idx[K_GPU_EXEC_DEFORM_NODES];
    uint32_t          pad1[8];
    float             world_rest[K_GPU_EXEC_DEFORM_NODES][4]; // .xyz = live world rest pos, .w = unused
} GpuExecDeformMap;

static_assert(offsetof(GpuExecDeformMap, vert_idx) == 64u, "GpuExecDeformMap::vert_idx offset");
static_assert(offsetof(GpuExecDeformMap, world_rest) == 192u, "GpuExecDeformMap::world_rest offset");
static_assert(sizeof(GpuExecDeformMap) == 576u, "GpuExecDeformMap must be 576 bytes");

typedef struct GpuExecStats {
    bool     ready;
    uint32_t active_slot;
    uint32_t last_frame_insts;
    uint32_t last_frame_batches;
    uint64_t total_insts;
    uint64_t total_batches;
    uint64_t ring_bytes;
} GpuExecStats;

// ----------------------------------------------------------------------------
// Inline Instruction Constructors (zero overhead, standalone unit-testable)
// ----------------------------------------------------------------------------

static inline GpuExecInst gpu_exec_make_zero_u32(uint64_t dst_bda, uint32_t u32_count) {
    return (GpuExecInst){
        .opcode  = GPU_OP_ZERO_U32_BDA,
        .count   = u32_count,
        .dst_bda = dst_bda,
    };
}

static inline GpuExecInst gpu_exec_make_dispatch_1d(uint64_t src_count_bda,
                                                    uint64_t dst_indirect_bda,
                                                    uint32_t wg_size,
                                                    uint32_t y_dim,
                                                    uint32_t z_dim,
                                                    uint32_t max_count,
                                                    uint32_t flags) {
    return (GpuExecInst){
        .opcode  = GPU_OP_BUILD_DISPATCH_1D,
        .flags   = flags,
        .arg0    = wg_size > 0u ? wg_size : 1u,
        .arg1    = y_dim > 0u ? y_dim : 1u,
        .arg2    = z_dim > 0u ? z_dim : 1u,
        .arg3    = max_count,
        .src_bda = src_count_bda,
        .dst_bda = dst_indirect_bda,
    };
}

static inline GpuExecInst gpu_exec_make_dispatch_cond(uint64_t src_count_bda,
                                                      uint64_t dst_indirect_bda,
                                                      uint32_t gx,
                                                      uint32_t gy,
                                                      uint32_t gz,
                                                      uint32_t extra_flags) {
    return (GpuExecInst){
        .opcode  = GPU_OP_BUILD_DISPATCH_1D,
        .flags   = GPU_EXEC_FLAG_NONZERO_ONLY | extra_flags,
        .arg0    = gx,
        .arg1    = gy > 0u ? gy : 1u,
        .arg2    = gz > 0u ? gz : 1u,
        .src_bda = src_count_bda,
        .dst_bda = dst_indirect_bda,
    };
}

static inline GpuExecInst gpu_exec_make_draw_indirect(uint64_t src_count_bda,
                                                      uint64_t dst_indirect_bda,
                                                      uint32_t vertex_count,
                                                      uint32_t first_vertex,
                                                      uint32_t first_instance,
                                                      uint32_t max_count,
                                                      uint32_t flags) {
    return (GpuExecInst){
        .opcode  = GPU_OP_BUILD_DRAW_INDIRECT,
        .flags   = flags,
        .arg0    = vertex_count,
        .arg1    = first_vertex,
        .arg2    = first_instance,
        .arg3    = max_count,
        .src_bda = src_count_bda,
        .dst_bda = dst_indirect_bda,
    };
}

static inline GpuExecInst gpu_exec_make_avbd_deform(uint64_t avbd_verts_bda,
                                                    uint64_t scene_deform_slot_bda,
                                                    uint64_t opt_map_bda,
                                                    uint32_t node_count,
                                                    uint32_t first_vert_idx,
                                                    uint32_t flags) {
    return (GpuExecInst){
        .opcode  = GPU_OP_AVBD_TO_SCENE_DEFORM,
        .flags   = flags,
        .count   = node_count > K_GPU_EXEC_DEFORM_NODES ? K_GPU_EXEC_DEFORM_NODES : node_count,
        .arg0    = first_vert_idx,
        .src_bda = avbd_verts_bda,
        .dst_bda = scene_deform_slot_bda,
        .aux_bda = opt_map_bda,
    };
}

static inline GpuExecInst gpu_exec_make_copy_strided(uint64_t src_bda,
                                                     uint64_t dst_bda,
                                                     uint32_t record_count,
                                                     uint32_t words_per_record,
                                                     uint32_t src_stride_words,
                                                     uint32_t dst_stride_words) {
    return (GpuExecInst){
        .opcode  = GPU_OP_COPY_STRIDED_BDA,
        .count   = record_count,
        .arg0    = words_per_record,
        .arg1    = src_stride_words,
        .arg2    = dst_stride_words,
        .src_bda = src_bda,
        .dst_bda = dst_bda,
    };
}

static inline GpuExecInst gpu_exec_make_terrain_filter_batch(uint64_t src_dirty_count_bda,
                                                             uint64_t dst_indirect_bda,
                                                             uint32_t immediate_count,
                                                             uint32_t gx,
                                                             uint32_t gy,
                                                             uint32_t max_batches,
                                                             uint32_t flags) {
    return (GpuExecInst){
        .opcode  = GPU_OP_TERRAIN_FILTER_BATCH,
        .flags   = flags,
        .count   = immediate_count,
        .arg0    = gx > 0u ? gx : 16u,
        .arg1    = gy > 0u ? gy : 16u,
        .arg2    = max_batches,
        .src_bda = src_dirty_count_bda,
        .dst_bda = dst_indirect_bda,
    };
}

// ----------------------------------------------------------------------------
// Autonomous GPU Executor Runtime API
// ----------------------------------------------------------------------------

[[nodiscard]] int gpu_exec_init(VulkanContext *vk);
void gpu_exec_shutdown(VulkanContext *vk);
void gpu_exec_claim_frame(VkSemaphore acquire, uint64_t signal_point);
void gpu_exec_abort_frame(uint64_t signal_point);

// Appends one 64B GPU instruction into the active frame's timeline-guarded BDA ring.
// Lazily allocates the 64 KiB BDA ring & compute pipeline on first call (0 MiB on World 0).
[[nodiscard]] bool gpu_exec_enqueue(const GpuExecInst *inst);

// Dispatches all newly enqueued instructions since the previous gpu_exec_record() call
// in a single autonomous vkCmdDispatch + Sync2 barrier (INDIRECT_COMMAND_READ | SHADER_STORAGE_READ).
// Returns the number of instructions recorded (0 when queue is empty).
uint32_t gpu_exec_record(VkCommandBuffer cmd);

void gpu_exec_get_stats(GpuExecStats *out_stats);

#endif /* ENGINE_GPU_EXEC_H */
