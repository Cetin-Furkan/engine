#ifndef ENGINE_GAME_H
#define ENGINE_GAME_H

#include "engine/app.h"
#include "gltf/gltf.h"
#include "graph/graph.h"
#include "lighting/lighting.h"
#include "scene/scene.h"
#include "vulkan/types.h"
#include <stdint.h>

// ============================================================================
// Engine v2 — Standalone Third-Person Action Game (examples/game/)
// Built strictly on libengine.a + EngineApp (include/engine/app.h).
// Scale convention: 100 world units = 1.0 meter, Z-up (+Z up, z=0 arena floor).
// ============================================================================

enum : uint32_t {
    GAME_CLIP_IDLE       = 0u,
    GAME_CLIP_WALK       = 1u,
    GAME_CLIP_JOG        = 2u,
    GAME_CLIP_SPRINT     = 3u,
    GAME_CLIP_JUMP_START = 4u,
    GAME_CLIP_JUMP_LOOP  = 5u,
    GAME_CLIP_JUMP_LAND  = 6u,
    GAME_CLIP_PUNCH1     = 7u,
    GAME_CLIP_PUNCH2     = 8u,
    GAME_CLIP_HEAVY      = 9u,
    GAME_CLIP_ROLL       = 10u,
    GAME_CLIP_HIT        = 11u,
    GAME_CLIP_DEATH      = 12u,
    GAME_CLIP_COUNT      = 13u,
};

enum : uint32_t {
    GAME_MAX_ENEMIES    = 3u, // Player + 3 enemies = 4 x 53 = 212 <= 256 GPU bone pool
    GAME_MAX_RIG_PRIMS  = 32u,
    GAME_MAX_RIG_NODES  = 128u,
};

typedef struct GameRigPrim {
    uint32_t scene_mesh_id;
    uint32_t mat_hero;
    uint32_t mat_enemy;
    uint32_t mat_flash;
    uint32_t inst_flags;
    int32_t  node_idx;
    int32_t  skin_idx;
    bool     has_skin;
} GameRigPrim;

typedef struct GameRigAsset {
    bool           loaded;
    uint32_t       node_count;
    uint32_t       topo_count;
    uint32_t       topo_order[GAME_MAX_RIG_NODES];
    int32_t        node_parent[GAME_MAX_RIG_NODES];
    float          bind_t[GAME_MAX_RIG_NODES][3];
    float          bind_r[GAME_MAX_RIG_NODES][4];
    float          bind_s[GAME_MAX_RIG_NODES][3];
    GameRigPrim    prims[GAME_MAX_RIG_PRIMS];
    uint32_t       prim_count;
    GltfSkin      *skins;
    uint32_t       skin_count;
    GltfAnimation *anims;
    uint32_t       anim_count;
    uint32_t       clip_map[GAME_CLIP_COUNT];
    int32_t        hips_joint;    // Skin joint index for DEF-hips / pelvis (-1 if absent)
    int32_t        spine_joint;   // Skin joint index for lower spine (-1 if absent)
    int32_t        thigh_l_joint; // Skin joint index for left thigh (-1 if absent)
    int32_t        thigh_r_joint; // Skin joint index for right thigh (-1 if absent)
    float          unit_scale; // Scale so character stands ~180 units (1.80 m)
    float          foot_z_off; // Vertical offset so feet rest cleanly on z=0
    float          local_diag;
} GameRigAsset;

// Coupled 2-lobe viscoelastic glute dynamics (semi-implicit Verlet + hyperelasticity + Poisson bulge).
typedef struct GameGluteSim {
    bool  initialized;
    bool  debug_heat;
    float shake_phase;
    float prev_anchor_w[2][3]; // Previous world-space cheek bone positions (meters)
    float prev_vel_w[2][3];    // Previous world-space cheek bone velocities (m/s)
    float prev_thigh_y[2];     // Previous hip-local thigh vertical lift (meters)
    float prev_thigh_vy[2];    // Previous hip-local thigh vertical velocity (m/s)
    float u[2][3];             // Elastic displacement in hips-local glTF meters (+X left, +Y up, -Z back)
    float v[2][3];             // Elastic velocity in hips-local m/s
    float u_lag[2][3];         // Secondary lower-fold delayed ripple wave (meters)
} GameGluteSim;

typedef struct GameRigInst {
    uint32_t curr_clip;
    uint32_t prev_clip;
    float    curr_time_s;
    float    prev_time_s;
    float    blend_t;
    float    blend_dur;
    bool     curr_loop;
    bool     prev_loop;
} GameRigInst;

typedef enum GameEnemyState : uint8_t {
    ENEMY_IDLE    = 0u,
    ENEMY_CHASE   = 1u,
    ENEMY_WINDUP  = 2u,
    ENEMY_ATTACK  = 3u,
    ENEMY_STAGGER = 4u,
    ENEMY_DEAD    = 5u,
} GameEnemyState;

typedef struct GameEnemy {
    float          pos[3];
    float          vel[3];
    float          home[3];
    float          yaw;
    float          hp;
    float          max_hp;
    float          state_t;
    float          flash_t;
    float          attack_cd;
    bool           attack_hit_done;
    GameEnemyState state;
    GameRigInst    rig;
} GameEnemy;

typedef struct GamePlayer {
    float       pos[3];
    float       vel[3];
    float       yaw;         // Visual facing yaw (0 = +Y, +pi/2 = +X)
    float       hp;
    float       max_hp;
    float       stamina;
    float       max_stamina;
    bool        grounded;
    float       coyote_t;
    float       jump_buf_t;
    float       land_t;
    // Combat & dodge
    uint8_t     attack_kind; // 0=none, 1=punch1, 2=punch2, 3=heavy
    float       attack_t;
    float       attack_dur;
    bool        attack_hit_done;
    bool        combo_queued;
    float       roll_t;
    float       roll_dur;
    float       roll_dir[2];
    float       iframe_t;
    float       hurt_flash_t;
    float       slash_vis_t;
    uint32_t     kills;
    uint32_t     combo_hits;
    float        combo_decay_t;
    GameRigInst  rig;
    GameGluteSim glutes;
} GamePlayer;

typedef struct GameBox {
    float    min_v[3];
    float    max_v[3];
    uint32_t mat_id;
    bool     is_pillar;
} GameBox;

// ---- game_targets.c ----
[[nodiscard]] int  game_targets_init(VulkanContext *vk);
void               game_targets_shutdown(VulkanContext *vk);
[[nodiscard]] int  game_targets_create(VulkanContext *vk, EngineTargets *targets,
                                       uint32_t width, uint32_t height);
void               game_targets_destroy(VulkanContext *vk, EngineTargets *targets);
bool               game_targets_find_size(VkImage depth_image, uint32_t *out_w, uint32_t *out_h);
VkFormat           game_targets_depth_format(void);
VkFormat           game_targets_hdr_format(void);
VkSampleCountFlagBits game_targets_samples(void);

// ---- game_rig.c ----
[[nodiscard]] int  game_rig_load(const char *path, GameRigAsset *out_asset);
void               game_rig_free(GameRigAsset *asset);
void               game_rig_inst_init(GameRigInst *inst, uint32_t clip_id, bool loop);
void               game_rig_inst_play(GameRigInst *inst, uint32_t clip_id, bool loop, float fade_s);
void               game_rig_inst_advance(const GameRigAsset *asset, GameRigInst *inst,
                                         float dt_s, float speed_scale);
float              game_rig_clip_duration(const GameRigAsset *asset, uint32_t clip_id);
void               game_rig_step_glutes(const GameRigAsset *asset, const GameRigInst *inst,
                                        const float pos[3], float facing_yaw,
                                        float dt_s, bool shake_active,
                                        GameGluteSim *sim);
// variant: 0 = hero, 1 = enemy, 2 = white/red hit flash; optional glutes != nullptr layers elastic tissue
void               game_rig_submit(const GameRigAsset *asset, const GameRigInst *inst,
                                   const float pos[3], float facing_yaw,
                                   uint32_t variant, uint32_t entity_id,
                                   const GameGluteSim *glutes);

// ---- game_world.c ----
[[nodiscard]] int  game_world_init(void);
void               game_world_shutdown(void);
void               game_world_reset_entities(GamePlayer *player, GameEnemy enemies[GAME_MAX_ENEMIES]);
void               game_world_move_capsule(float pos[3], float vel[3], float radius,
                                           float height, float dt_s, bool *out_grounded);
float              game_world_camera_clip(const float pivot[3], const float dir_from_pivot[3],
                                          float desired_dist);
void               game_world_step_enemies(GamePlayer *player, GameEnemy enemies[GAME_MAX_ENEMIES],
                                           const GameRigAsset *rig_asset, float dt_s,
                                           float *out_hitstop_s);
void               game_world_check_player_attack(GamePlayer *player,
                                                  GameEnemy enemies[GAME_MAX_ENEMIES],
                                                  float *out_hitstop_s);
void               game_world_submit_render(const GamePlayer *player,
                                            const GameEnemy enemies[GAME_MAX_ENEMIES],
                                            const GameRigAsset *rig_asset,
                                            float time_s);

#endif /* ENGINE_GAME_H */
