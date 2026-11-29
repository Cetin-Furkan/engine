#ifndef ENGINE_BACKEND_INTERNAL_H
#define ENGINE_BACKEND_INTERNAL_H

#include "backend/backend.h"
#include "vulkan/bda.h"
#include "vulkan/memory.h"
#include "vulkan/pipe.h"

enum : uint32_t {
    k_backend_cell_ring_cap           = 16u,
    k_backend_indirect_slots          = 4u,
    k_backend_filter_batch_cap        = 64u,
    k_backend_overlay_max_dim         = 2048u,
    k_backend_overlay_live_bytes      = k_backend_overlay_max_dim * k_backend_overlay_max_dim * 4u,
    k_backend_overlay_arena_bytes     = 48u * 1024u * 1024u,
    k_backend_overlay_arena_uma_bytes = 16u * 1024u * 1024u,
    k_backend_overlay_bda_bytes       = k_backend_overlay_live_bytes + k_backend_overlay_arena_bytes,
    k_backend_overlay_bda_uma_bytes   = k_backend_overlay_live_bytes + k_backend_overlay_arena_uma_bytes,
};

// Maximum GPU BDA buffer size (341 x 100 KiB = 33.32 MiB discrete; 96 x 100 KiB = 9.40 MiB UMA):
enum : uint32_t {
    k_backend_bda_bytes = k_gmpack_header_bytes + k_gmpack_gpu_slot_cap * k_epack_tile_bytes,
};

typedef struct TerrainFilterJob {
    uint64_t rel_tile_ptr;
    float    sample_spacing_m;
    uint32_t slot_index;
    uint32_t pad[4];
} TerrainFilterJob;

static_assert(sizeof(TerrainFilterJob) == 32u, "TerrainFilterJob must be 32 bytes");

typedef struct TerrainFilterBatchSlot {
    alignas(64) VkDispatchIndirectCommand dispatch_cmd;
    uint32_t                              pad_hdr[13];
    TerrainFilterJob                      jobs[k_backend_filter_batch_cap];
} TerrainFilterBatchSlot;

static_assert(offsetof(TerrainFilterBatchSlot, jobs) == 64u, "TerrainFilterBatchSlot::jobs offset");

typedef struct BackendState {
    VulkanContext         *vk;
    DaBuffer               bda_buf;
    DaBuffer               indirect_buf;
    DaBuffer               filter_batch_buf;
    DaBuffer               overlay_buf;
    GpuMathArchiveHeader  *gpu_hdr;
    EpackTileBlock        *gpu_tiles;
    GpuMathIndirectBuffer *indirect_hdr;
    uint32_t               indirect_slot;
    uint64_t               indirect_frame_count;
    uint32_t               filter_batch_slot;
    uint32_t              *overlay_gpu_pixels;
    uint32_t              *overlay_cpu_pixels;
    uint32_t               overlay_w;
    uint32_t               overlay_h;
    float                  overlay_center_x;
    float                  overlay_center_y;
    float                  overlay_base_half_x;
    float                  overlay_base_half_y;
    float                  overlay_scale_x;
    float                  overlay_scale_y;
    float                  overlay_opacity;
    uint32_t               overlay_committed_cnt;
    bool                   overlay_active;
    bool                   overlay_preview_hidden;
    bool                   suppress_manifest_reload;
    char                   overlay_image_path[1024];
    VkPipelineLayout       comp_layout;
    VkPipeline             comp_pipe;
    VkPipelineLayout       cull_layout;
    VkPipeline             cull_pipe;
    uint64_t               dirty_slots_mask;
    uint32_t               dirty_slot_count;
    uint8_t                slot_dirty[k_gmpack_gpu_slot_cap];
    uint8_t                slot_inflight[k_gmpack_gpu_slot_cap];
    uint8_t                node_inflight[k_gmpack_node_count];
    uint32_t               slot_to_node[k_gmpack_gpu_slot_cap];
    uint32_t               slot_lru_clock[k_gmpack_gpu_slot_cap];
    uint64_t               slot_gpu_point[k_gmpack_gpu_slot_cap];
    VkSemaphore            acquire_sem;
    uint64_t               cur_gpu_point;
    uint32_t               pending_needed[k_gmpack_gpu_slot_cap];
    uint32_t               pending_needed_count;
    uint32_t               lru_tick;
    float                  last_focus_x;
    float                  last_focus_y;
    float                  last_zoom;
    bool                   initialized;
    bool                   have_focus;
    bool                   pack_fixed_registered;
    int                    pack_fd;
    uint8_t                cell_busy[k_backend_cell_ring_cap];
    uint8_t                cell_uses_fixed_buf[k_backend_cell_ring_cap];
    uint8_t                node_fuse_state[k_gmpack_node_count];
    EpackTileBlock        *fused_cache[k_gmpack_node_count];
    GpuMathTileBlock      *fuse_scratch;
    uint64_t               stream_uring_us_total;
    uint64_t               stream_boot_uring_us;
    uint32_t               stream_uring_turns_total;
    uint32_t               stream_async_cqes;
    uint32_t               stream_fixed_buf_reads;
    uint32_t               slot_cap;
    size_t                 bda_bytes;
    size_t                 overlay_bda_bytes;
    bool                   zero_copy_uma;
    char                   pack_path[1024];
    char                   epack_path[1024];
    char                   survey_manifest_path[1024];
    TerrainSurveyDataset   survey;
    bool                   is_v2;
    uint32_t               v2_node_count;
    uint32_t               v2_max_lod;
    uint32_t               v2_flags;
    uint32_t               v2_leaf_disk_ids[k_epack_v2_cut_cap];
    EpackDiskNode         *v2_nodes;
    uint8_t               *v2_node_inflight;
    uint32_t              *v2_node_to_slot;
    alignas(64) GpuMathStreamCell cells[k_backend_cell_ring_cap];
} BackendState;

extern BackendState g_backend;

static inline uint32_t backend_slot_cap(void) {
    return (g_backend.slot_cap >= 16u && g_backend.slot_cap <= k_gmpack_gpu_slot_cap)
        ? g_backend.slot_cap
        : k_gmpack_gpu_slot_cap;
}

static inline GpuMathIndirectBuffer *backend_indirect_slot_cpu(uint32_t slot) {
    return g_backend.indirect_hdr + (slot % k_backend_indirect_slots);
}

static inline uint64_t backend_indirect_slot_bda(uint32_t slot) {
    return g_backend.indirect_buf.address +
           (uint64_t)(slot % k_backend_indirect_slots) * sizeof(GpuMathIndirectBuffer);
}

static inline VkDeviceSize backend_indirect_slot_offset(uint32_t slot) {
    return g_backend.indirect_buf.offset +
           (VkDeviceSize)(slot % k_backend_indirect_slots) * sizeof(GpuMathIndirectBuffer);
}

// math/gpu/directory.c
int  backend_gpu_directory_init(VulkanContext *vk);
void backend_gpu_directory_shutdown(VulkanContext *vk);
void backend_gpu_directory_sync(void);
void backend_gpu_record_filter(VkCommandBuffer cmd);
void backend_gpu_record_cull(VkCommandBuffer cmd, const TerrainCullParams *cull);

// terrain/storage/pack_io.c
[[nodiscard]] int backend_terrain_read_epack_tile_v2(const char          *epack_path,
                                                     const EpackDiskNode *node,
                                                     EpackTileBlock      *out_tile);

// terrain/stream/lod_select.c & uring_pager.c
void backend_stream_refresh_v2_leaf_bindings(GpuMathArchiveHeader *hdr);
bool backend_stream_pump_pending(void);

// terrain/storage/synth_besparmak.c
float backend_eval_besparmak_elevation_m(double lat, double lon);
int   backend_synth_besparmak_archive(const char *pack_path);

// terrain/survey/gpu_survey.c
int      backend_gpu_survey_init(VulkanContext *vk);
void     backend_gpu_survey_shutdown(VulkanContext *vk);
void     backend_gpu_survey_claim_frame(VkSemaphore acquire, uint64_t signal_point);
void     backend_gpu_survey_clear(void);
void     backend_gpu_survey_rebuild_surfels(void);
void     backend_gpu_survey_queue_mvs_tile(uint32_t slot_index, uint32_t node_index);
void     backend_gpu_survey_record_compute(VkCommandBuffer cmd, const TerrainCullParams *cull);
void     backend_gpu_survey_get_stats(uint64_t *out_bda_bytes,
                                      uint32_t *out_total_surfels,
                                      uint32_t *out_visible_surfels,
                                      uint32_t *out_mvs_dispatches);

#endif /* ENGINE_BACKEND_INTERNAL_H */

