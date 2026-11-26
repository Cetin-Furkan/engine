#ifndef ENGINE_SHOWCASE_HUMAN_STREAM_H
#define ENGINE_SHOWCASE_HUMAN_STREAM_H

#include "ecs/ecs.h"
#include "scene/scene.h"
#include "world/kind/soft_human.h"
#include <linux/io_uring.h>
#include <stdint.h>

typedef struct HumanStreamStats {
    bool     active;
    uint32_t total_patches;
    uint32_t cache_slots;
    uint32_t resident_patches;
    uint32_t inflight_reads;
    uint32_t lod0_tris_total;
    uint32_t resident_lod2_tris;
    uint32_t disk_lod2_tris_total;
    uint32_t active_drawn_verts;
    uint64_t cache_vram_bytes;
    uint64_t lod0_vram_bytes;
    uint64_t archive_file_bytes;
    uint64_t uring_reads_total;
    uint64_t evictions_total;
    uint64_t bytes_streamed_total;
} HumanStreamStats;

void human_stream_reset(void);
bool human_stream_prepare(void);
void human_stream_bind_entities(EcsEntity plinth_ent, const EcsEntity part_ents[SOFT_PART_COUNT]);
bool human_stream_active(void);
bool human_stream_busy(void);
bool human_stream_toggle_living_motion(void);
bool human_stream_advance_skeleton(uint32_t time_ms);
void human_stream_begin_frame(uint32_t width, uint32_t height, const SceneViewParams *view);
void human_stream_submit_body(uint32_t pbr_mat_id, uint32_t root_entity_id);
bool human_stream_part_bounds(uint32_t part_idx, float out_min[3], float out_max[3]);
uint32_t human_stream_part_verts(uint32_t part_idx);
[[nodiscard]] bool human_stream_on_cqe(const struct io_uring_cqe *cqe);
void human_stream_get_stats(HumanStreamStats *out_stats);

#endif /* ENGINE_SHOWCASE_HUMAN_STREAM_H */
