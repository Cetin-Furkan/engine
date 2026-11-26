#ifndef ENGINE_SCENE_MESH_STREAM_H
#define ENGINE_SCENE_MESH_STREAM_H

#include "scene/scene.h"
#include <stddef.h>
#include <stdint.h>

// ============================================================================
// Engine v0.3.4: Out-of-Core Virtualized Meshlet Archive (.hpack "HPK1"),
// Screen-Space Visibility/LOD Scorer & Timeline-Guarded Bounded LRU Page Cache
// ============================================================================

enum : uint32_t {
    K_HPACK_MAGIC           = 0x314B5048u, // "HPK1"
    K_HPACK_VERSION         = 1u,
    K_HPACK_MAX_PATCHES     = 64u,
    K_HPACK_MAX_CACHE_SLOTS = 32u,
    K_HPACK_INVALID_PATCH   = 0xFFFFFFFFu,
};

enum : uint32_t {
    HPACK_REGION_HERO_FACE = 1u << 0,
    HPACK_REGION_TORSO     = 1u << 1,
    HPACK_REGION_LIMB      = 1u << 2,
};

typedef struct HpackHeader {
    alignas(64) uint32_t magic;
    uint32_t version;
    uint32_t patch_count;
    uint32_t part_count;
    uint32_t max_lod2_meshlets;
    uint32_t max_lod2_verts;
    uint32_t max_lod2_tris;
    uint32_t max_lod2_payload_bytes;
    uint64_t total_lod0_tris;
    uint64_t total_lod2_tris;
    uint64_t file_bytes;
    uint64_t toc_offset;
    uint64_t content_hash;
    uint64_t pad[7];
} HpackHeader;

static_assert(sizeof(HpackHeader) == 128u, "HpackHeader must be 128 bytes");

typedef struct HpackPatchEntry {
    alignas(64) uint32_t patch_id;
    uint32_t part_id;
    uint32_t region_flags;
    uint32_t pad0;
    float    center[3];        // Local-space bounding sphere center
    float    radius;           // Local-space bounding sphere radius
    float    cone_axis[3];     // Local-space average outward surface normal
    float    cone_cos_cutoff;  // Backface visibility dot cutoff (-sin(half_angle) - eps)
    uint64_t lod0_offset;
    uint32_t lod0_bytes;
    uint32_t lod0_meshlets;
    uint32_t lod0_verts;
    uint32_t lod0_tris;
    uint64_t lod2_offset;
    uint32_t lod2_bytes;
    uint32_t lod2_meshlets;
    uint32_t lod2_verts;
    uint32_t lod2_tris;
    uint32_t lod2_checksum;    // FNV-1a 32-bit integrity checksum over LOD2 binary slice
    uint32_t pad_tail[7];
} HpackPatchEntry;

static_assert(sizeof(HpackPatchEntry) == 128u, "HpackPatchEntry must be 128 bytes");

typedef struct SceneStreamSlot {
    uint32_t mesh_id;
    uint32_t patch_id;        // K_HPACK_INVALID_PATCH when free/detached
    uint64_t last_touch_tick;
    bool     pinned;
} SceneStreamSlot;

typedef struct SceneStreamCache {
    SceneStreamSlot slots[K_HPACK_MAX_CACHE_SLOTS];
    uint32_t        slot_count;
    uint64_t        tick;
    uint64_t        evictions_total;
} SceneStreamCache;

typedef bool (*SceneSlotRetiredFn)(uint32_t mesh_id, void *user);

// ---------------------------------------------------------------------------
// Checksum & Binary Archive Layout Helpers
// ---------------------------------------------------------------------------

[[nodiscard]] uint32_t hpack_fnv1a_32(const void *data, size_t len);
[[nodiscard]] uint64_t hpack_fnv1a_64(const void *data, size_t len);
[[nodiscard]] uint32_t hpack_payload_bytes(uint32_t ml_cnt, uint32_t vx_cnt, uint32_t tr_cnt);
[[nodiscard]] bool     hpack_validate_header(const HpackHeader *hdr,
                                             uint64_t expected_recipe_hash,
                                             uint64_t actual_file_bytes);

void hpack_compute_patch_bounds(const SceneMeshletBuild *build,
                                float out_center[3], float *out_radius,
                                float out_axis[3], float *out_cos_cutoff);

// ---------------------------------------------------------------------------
// Camera-Aware Screen-Space Visibility & Priority Scorer (Matches camera.slang)
// ---------------------------------------------------------------------------

[[nodiscard]] float scene_stream_score_patch(const HpackPatchEntry *patch,
                                             const float world_m[12],
                                             const SceneViewParams *view,
                                             uint32_t viewport_w, uint32_t viewport_h,
                                             float extra_radius_pad,
                                             float min_px_diam,
                                             bool already_resident);

// ---------------------------------------------------------------------------
// Bounded Timeline-Guarded LRU VRAM Page Cache
// ---------------------------------------------------------------------------

void               scene_stream_cache_init(SceneStreamCache *c, uint32_t slot_count,
                                           const uint32_t *slot_mesh_ids);
void               scene_stream_cache_begin_frame(SceneStreamCache *c);
[[nodiscard]] int  scene_stream_cache_find(const SceneStreamCache *c, uint32_t patch_id);
void               scene_stream_cache_pin(SceneStreamCache *c, uint32_t slot_idx);
uint32_t           scene_stream_cache_release_unpinned(SceneStreamCache *c);
[[nodiscard]] int  scene_stream_cache_acquire_retired(SceneStreamCache *c,
                                                      SceneSlotRetiredFn is_retired,
                                                      void *user);
void               scene_stream_cache_bind(SceneStreamCache *c, uint32_t slot_idx,
                                           uint32_t patch_id);
[[nodiscard]] uint32_t scene_stream_cache_resident_count(const SceneStreamCache *c);

#endif /* ENGINE_SCENE_MESH_STREAM_H */
