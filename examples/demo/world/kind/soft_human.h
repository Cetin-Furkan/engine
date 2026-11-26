#ifndef ENGINE_SHOWCASE_SOFT_HUMAN_H
#define ENGINE_SHOWCASE_SOFT_HUMAN_H

#include "ecs/ecs.h"
#include "world/coord.h"
#include <stdint.h>

enum : uint32_t {
    SOFT_PART_TORSO       = 0u,
    SOFT_PART_HEAD        = 1u,
    SOFT_PART_UPPER_ARM_L = 2u,
    SOFT_PART_FOREARM_L   = 3u,
    SOFT_PART_UPPER_ARM_R = 4u,
    SOFT_PART_FOREARM_R   = 5u,
    SOFT_PART_THIGH_L     = 6u,
    SOFT_PART_SHIN_L      = 7u,
    SOFT_PART_THIGH_R     = 8u,
    SOFT_PART_SHIN_R      = 9u,
    SOFT_PART_COUNT       = 10u,
};

void     soft_human_reset(void);
void     soft_human_init(const EcsEntity part_ents[SOFT_PART_COUNT], float plinth_top_z);
bool     soft_human_active(void);
bool     soft_human_awake(void);
bool     soft_human_step(uint32_t time_ms, uint32_t sim_dt_ms);
uint32_t soft_human_submit_part_deform(uint32_t part_idx, const float part_world_m[12]);
uint32_t soft_human_submit_root_deform(uint32_t part_idx, const float root_world_m[12]);
bool     soft_human_poke(uint32_t part_idx, Coord hit_world);
bool     soft_human_trigger_jiggle_test(void);
bool     soft_human_toggle_heatmap(void);

#endif /* ENGINE_SHOWCASE_SOFT_HUMAN_H */
