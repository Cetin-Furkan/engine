#ifndef ENGINE_ECS_GPU_H
#define ENGINE_ECS_GPU_H

#include "ecs/ecs.h"
#include "vulkan/bda.h"
#include "vulkan/types.h"
#include <stdint.h>

// ============================================================================
// Engine v0.3.4: Direct ECS -> GPU Scene & Persistent Dirty-Only BDA Stream
// - Zero-boilerplate SoA batch submission into src/scene/ (rigid/deform/skin)
// - Lazy 4-slice timeline-guarded GPU BDA transform + bounds + render table
// - Per-slice 1024-bit dirty bitmasks: O(dirty) partial host->LLC/GPU updates
// - Zero VRAM allocated in World 0 / empty scenes; stripped from bin/minimal
// ============================================================================

enum : uint32_t {
    ECS_GPU_SLICES      = 4u,
    ECS_GPU_DIRTY_WORDS = ECS_MAX_ENTITIES / 64u,
};

// 96-byte GPU-resident ECS entity record (16B-aligned for coalesced BDA loads
// in GPU compute, culling, and autonomous gpu_exec instruction kernels).
typedef struct EcsGpuRecord {
    alignas(16) float world_m[12];     // Row-major 3x4 affine local -> world (48 B)
    float             world_sphere[4]; // Bounding sphere (cx, cy, cz, radius) (16 B)
    uint32_t          mesh_id;         // Scene mesh slot or ECS_INVALID_MESH
    uint32_t          pbr_mat_id;      // Bindless PbrMaterialGpu index
    uint32_t          render_flags;    // SCENE_INST_FLAG_*
    uint32_t          entity_id;       // Generational EcsEntity handle
    uint32_t          deform_slot;     // Optional AVBD soft-body slot (0 = rigid)
    uint32_t          skin_slot;       // Optional GPU skin palette slot (0 = none)
    uint32_t          visible;         // 0 = hidden, 1 = visible
    uint32_t          comp_mask;       // EcsCompMask
} EcsGpuRecord;

static_assert(sizeof(EcsGpuRecord) == 96u, "EcsGpuRecord must be 96 bytes");
static_assert(ECS_MAX_ENTITIES % 64u == 0u, "ECS_MAX_ENTITIES must be a multiple of 64");

typedef struct EcsGpuStream {
    VulkanContext *vk;
    DaBuffer       ring_buf;
    uint64_t       slice_point[ECS_GPU_SLICES];
    uint64_t       dirty_bits[ECS_GPU_SLICES][ECS_GPU_DIRTY_WORDS];
    uint32_t       slice_count[ECS_GPU_SLICES];
    uint32_t       active_slot;
    uint64_t       active_signal_point;
    uint32_t       active_count;
    uint64_t       active_bda;
    uint32_t       last_uploads;
    bool           slot_busy;
    bool           allocated;
} EcsGpuStream;

// Lifecycle & timeline-guarded frame claim/abort (lazy: 0 VRAM until first non-empty sync).
void ecs_gpu_stream_init(EcsGpuStream *s, VulkanContext *vk);
void ecs_gpu_stream_shutdown(EcsGpuStream *s);
void ecs_gpu_stream_claim_frame(EcsGpuStream *s, VkSemaphore acquire, uint64_t signal_point);
void ecs_gpu_stream_abort_frame(EcsGpuStream *s, uint64_t signal_point);

// Propagates dirty ECS transforms/renderables into the active timeline-guarded BDA slice
// using per-slice bitmasks (copies only modified entities). Clears w->gpu_dirty[] on sync.
// Returns the number of 96-byte EcsGpuRecord entries written this frame.
uint32_t ecs_gpu_stream_sync(EcsGpuStream *s, EcsWorld *w);

// Submits every visible ECS_COMP_RENDER entity (mesh_id != ECS_INVALID_MESH)
// directly into src/scene/ in a single cache-friendly linear SoA pass.
// Returns the number of instances submitted.
uint32_t ecs_gpu_submit_scene(const EcsWorld *w);

static inline uint64_t ecs_gpu_stream_bda(const EcsGpuStream *s) {
    return (s != nullptr && s->allocated) ? s->active_bda : 0ull;
}

static inline uint32_t ecs_gpu_stream_count(const EcsGpuStream *s) {
    return (s != nullptr && s->allocated) ? s->active_count : 0u;
}

#endif /* ENGINE_ECS_GPU_H */
