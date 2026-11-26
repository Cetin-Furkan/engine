#ifndef ENGINE_SHOWCASE_HUMAN_SDF_H
#define ENGINE_SHOWCASE_HUMAN_SDF_H

#include "scene/scene.h"
#include "world/kind/soft_human.h"
#include <stdint.h>

// Canonical 11-bone connected humanoid skeleton in plinth-top root space
// (z = 0 = soles of feet, z = 302 = crown of head, front = -Y, left = -X, right = +X).
// Bones 0..9 map 1-to-1 to SOFT_PART_TORSO..SOFT_PART_SHIN_R; Bone 10 is UpperChest/Thorax.
enum : uint32_t {
    HBONE_TORSO       = SOFT_PART_TORSO,       // 0: Pelvis / Lower Spine (ECS Figure_Torso)
    HBONE_HEAD        = SOFT_PART_HEAD,        // 1: Neck / Head (ECS Figure_Head)
    HBONE_UPPER_ARM_L = SOFT_PART_UPPER_ARM_L, // 2: Left Shoulder -> Elbow
    HBONE_FOREARM_L   = SOFT_PART_FOREARM_L,   // 3: Left Elbow -> Wrist/Hand
    HBONE_UPPER_ARM_R = SOFT_PART_UPPER_ARM_R, // 4: Right Shoulder -> Elbow
    HBONE_FOREARM_R   = SOFT_PART_FOREARM_R,   // 5: Right Elbow -> Wrist/Hand
    HBONE_THIGH_L     = SOFT_PART_THIGH_L,     // 6: Left Hip -> Knee
    HBONE_SHIN_L      = SOFT_PART_SHIN_L,      // 7: Left Knee -> Ankle/Foot
    HBONE_THIGH_R     = SOFT_PART_THIGH_R,     // 8: Right Hip -> Knee
    HBONE_SHIN_R      = SOFT_PART_SHIN_R,      // 9: Right Knee -> Ankle/Foot
    HBONE_CHEST       = 10u,                   // 10: Upper Thorax / Shoulders (breathing + spine bend)
    HBONE_COUNT       = 11u,
};

typedef struct HumanBoneBind {
    int32_t parent;
    float   root_pos[3];  // Joint pivot in humanoid root space (plinth top = z=0)
    float   local_pos[3]; // Offset from parent pivot in bind pose
    float   seg_end[3];   // Distal capsule endpoint in humanoid root space (for skinning)
    float   length;       // Bone length (for 2-Bone IK constraints)
} HumanBoneBind;

// Returns the canonical bind skeleton table (HBONE_COUNT entries).
const HumanBoneBind *human_sdf_bind_bones(void);

// Evaluates the seamless C2-continuous anatomical human Signed Distance Field
// (< 0 inside body, > 0 outside in air) in humanoid root space.
[[nodiscard]] float human_sdf_eval(float x, float y, float z);

// Computes normalized analytical gradient normal and smooth 3-bone skinning weights.
void     human_sdf_normal(float x, float y, float z, float out_n[3]);
uint32_t human_sdf_pack_skin(float x, float y, float z, uint32_t *out_primary_bone);

// Extracts a watertight Dual Surface Nets chunk mesh (with Newton-Raphson surface projection,
// exact SDF normals, tangents, seamless UVs, and packed 3-bone GPU skinning weights)
// for integer cell block [ix0..ix1) x [iy0..iy1) x [iz0..iz1) on grid origin + step.
// When collar_tuck > 0 (LOD0 only), extends 1 cell across shared faces tucked inward along -N
// to seal LOD0/LOD2 silhouette transitions with zero Z-fighting.
[[nodiscard]] int human_sdf_extract_chunk(const float grid_origin[3], float step,
                                          int32_t ix0, int32_t ix1,
                                          int32_t iy0, int32_t iy1,
                                          int32_t iz0, int32_t iz1,
                                          float collar_tuck,
                                          uint32_t *out_primary_part,
                                          uint32_t *out_region_flags,
                                          SceneMeshletBuild *out_build);

#endif /* ENGINE_SHOWCASE_HUMAN_SDF_H */
