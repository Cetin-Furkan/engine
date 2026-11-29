#include "world/kind/soft_human.h"
#include "world/world_int.h"
#include "frame/camera.h"
#include "gpu/exec.h"
#include "physics/physics.h"
#include "scene/scene.h"
#include "vulkan/bda.h"
#include "vulkan/core.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

// ============================================================================
// Stage 2: Heterogeneous 3D Volumetric Soft-Body Humanoid Physics (GPU AVBD)
// - 90 coupled anatomical control nodes across 10 articulated ECS body parts:
//     * 32 Rigid Bone Anchors (inv_mass=0, compliance=0.00): 0 mm squish
//     * 28 Firm Muscle Nodes  (k=380..540, compliance=0.38..0.48): tight elastic snap
//     * 30 Soft Flesh Nodes   (k=52..78,  compliance=0.88..1.00): deep squish & jiggle
// - Unilateral bone-core barriers (AVBD_CON_CONTACT_PAIR) prevent flesh collapse
// - Neighbor & cross-joint tissue springs propagate waves & Poisson side-bulge
// - Single-owner GPU Fused-SLM AVBD compute (PHYSICS_CHAN_3D_SOFT_BASE) with
//   automatic CPU AVBD fallback + zero-copy GPU BDA RBF vertex/normal deformation
// ============================================================================

enum : uint32_t {
    k_soft_node_cap = 112u,
    k_soft_edge_cap = 220u,
};

typedef struct SoftNode {
    uint32_t    part_idx;
    const char *region;
    float       local_rest[3];
    float       sigma;
    float       mass;               // 0.0f = rigid kinematic bone
    float       anchor_stiff;
    float       compliance;         // [0=bone .. 1=soft flesh]
    uint32_t    bone_anchor_idx;    // Rigid bone node index for clearance barrier
    float       min_bone_clearance; // World-unit clearance ratio * rest distance
    float       world_pos[3];
    float       world_vel[3];
    float       world_rest[3];      // Cached world rest target from live ECS joint matrix
} SoftNode;

typedef struct SoftHumanState {
    bool               active;
    bool               awake;
    bool               heatmap_on;
    bool               last_gpu_owner;
    bool               have_stamp;
    uint32_t           last_stamp_ms;
    uint32_t           deferred_ms;
    uint32_t           epoch;
    uint32_t           settle_frames;
    float              plinth_top_z;
    EcsEntity          part_ents[SOFT_PART_COUNT];
    uint32_t           part_first_node[SOFT_PART_COUNT];
    uint32_t           part_node_count[SOFT_PART_COUNT];
    SoftNode           nodes[k_soft_node_cap];
    uint32_t           node_count;
    AvbdTissueEdgeDesc edges[k_soft_edge_cap];
    uint32_t           edge_count;
} SoftHumanState;

static SoftHumanState s_soft = {0};

static float dist3(const float a[3], const float b[3]) {
    float dx = a[0] - b[0];
    float dy = a[1] - b[1];
    float dz = a[2] - b[2];
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

static uint32_t push_node(uint32_t part_idx, const char *region,
                          float lx, float ly, float lz, float sigma,
                          float mass, float anchor_stiff, float compliance,
                          uint32_t bone_anchor_idx, float clearance_frac) {
    if (s_soft.node_count >= k_soft_node_cap) {
        return UINT32_MAX;
    }
    uint32_t idx = s_soft.node_count++;
    s_soft.nodes[idx] = (SoftNode){
        .part_idx           = part_idx,
        .region             = region,
        .local_rest         = { lx, ly, lz },
        .sigma              = sigma,
        .mass               = mass,
        .anchor_stiff       = anchor_stiff,
        .compliance         = compliance,
        .bone_anchor_idx    = bone_anchor_idx,
        .min_bone_clearance = clearance_frac, // Converted to world units once ECS matrices resolve
    };
    return idx;
}

static void sync_world_rest_targets(bool snap_positions, bool *out_moved) {
    EcsWorld *ecs = world_ecs();
    bool moved = false;
    for (uint32_t p = 0u; p < SOFT_PART_COUNT; ++p) {
        float wm[12];
        if (!ecs_get_world_matrix(ecs, s_soft.part_ents[p], wm)) {
            continue;
        }
        uint32_t beg = s_soft.part_first_node[p];
        uint32_t end = beg + s_soft.part_node_count[p];
        for (uint32_t i = beg; i < end; ++i) {
            SoftNode *n = &s_soft.nodes[i];
            float tgt[3];
            ecs_mat3x4_transform_point(wm, n->local_rest, tgt);
            if (!snap_positions) {
                float d = dist3(tgt, n->world_rest);
                if (d > 0.04f) {
                    moved = true;
                }
            }
            n->world_rest[0] = tgt[0];
            n->world_rest[1] = tgt[1];
            n->world_rest[2] = tgt[2];
            if (snap_positions || !(n->mass > 0.0f)) {
                n->world_pos[0] = tgt[0];
                n->world_pos[1] = tgt[1];
                n->world_pos[2] = tgt[2];
                if (snap_positions) {
                    n->world_vel[0] = 0.0f;
                    n->world_vel[1] = 0.0f;
                    n->world_vel[2] = 0.0f;
                }
            }
        }
    }
    if (out_moved != nullptr) {
        *out_moved = moved;
    }
}

static void build_tissue_springs(void) {
    s_soft.edge_count = 0u;
    // Connect each dynamic tissue node to its nearest neighbors (within same part or adjacent joints)
    // to create smooth wave propagation and lateral Poisson tissue bulge on impact.
    for (uint32_t i = 0u; i < s_soft.node_count && s_soft.edge_count < k_soft_edge_cap; ++i) {
        const SoftNode *ni = &s_soft.nodes[i];
        if (!(ni->mass > 0.0f)) {
            continue;
        }
        uint32_t best_j[4] = { UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX };
        float    best_d[4] = { 1.0e30f, 1.0e30f, 1.0e30f, 1.0e30f };
        for (uint32_t j = i + 1u; j < s_soft.node_count; ++j) {
            const SoftNode *nj = &s_soft.nodes[j];
            if (!(nj->mass > 0.0f)) {
                continue;
            }
            float d = dist3(ni->world_rest, nj->world_rest);
            float max_r = (ni->part_idx == nj->part_idx) ? 48.0f : 34.0f;
            if (d < 3.0f || d > max_r) {
                continue;
            }
            for (int k = 0; k < 4; ++k) {
                if (d < best_d[k]) {
                    for (int m = 3; m > k; --m) {
                        best_d[m] = best_d[m - 1];
                        best_j[m] = best_j[m - 1];
                    }
                    best_d[k] = d;
                    best_j[k] = j;
                    break;
                }
            }
        }
        for (int k = 0; k < 4 && s_soft.edge_count < k_soft_edge_cap; ++k) {
            uint32_t j = best_j[k];
            if (j == UINT32_MAX) {
                continue;
            }
            const SoftNode *nj = &s_soft.nodes[j];
            // Harmonic mean stiffness: soft-to-soft stays squishy, muscle-to-muscle stays crisp
            float ka = ni->anchor_stiff;
            float kb = nj->anchor_stiff;
            float ks = 0.65f * (2.0f * ka * kb) / fmaxf(ka + kb, 1.0f);
            s_soft.edges[s_soft.edge_count++] = (AvbdTissueEdgeDesc){
                .vert_a   = i,
                .vert_b   = j,
                .rest_len = best_d[k],
                .stiff    = ks,
            };
        }
    }
}

static void add_upper_arm_nodes(uint32_t part, float sgn) {
    s_soft.part_first_node[part] = s_soft.node_count;
    uint32_t b_sh = push_node(part, "Rigid Shoulder Joint",  0.0f,        0.0f,   0.0f, 15.0f, 0.0f, 0.0f, 0.0f, UINT32_MAX, 0.0f);
    uint32_t b_hu = push_node(part, "Rigid Humerus Bone",    sgn *  7.7f, 0.8f, -24.5f, 14.0f, 0.0f, 0.0f, 0.0f, UINT32_MAX, 0.0f);
    (void)          push_node(part, "Rigid Elbow Bone",      sgn * 15.5f, 1.5f, -49.0f, 13.0f, 0.0f, 0.0f, 0.0f, UINT32_MAX, 0.0f);
    (void)push_node(part, "Firm Deltoid Muscle",   sgn *  7.5f,  0.0f,  -4.0f, 15.0f, 1.0f, 460.0f, 0.40f, b_sh, 0.72f);
    (void)push_node(part, "Firm Biceps Muscle",    sgn *  8.0f, -7.5f, -24.0f, 15.0f, 1.0f, 410.0f, 0.44f, b_hu, 0.72f);
    (void)push_node(part, "Soft Triceps Tissue",   sgn *  8.0f,  8.5f, -24.0f, 15.0f, 1.0f,  66.0f, 0.91f, b_hu, 0.56f);
    (void)push_node(part, "Soft Underarm Tissue",  sgn *  2.5f,  3.0f, -26.0f, 15.0f, 1.0f,  72.0f, 0.89f, b_hu, 0.58f);
    s_soft.part_node_count[part] = s_soft.node_count - s_soft.part_first_node[part];
}

static void add_forearm_nodes(uint32_t part, float sgn) {
    s_soft.part_first_node[part] = s_soft.node_count;
    uint32_t b_el = push_node(part, "Rigid Elbow Hinge",     0.0f,        0.0f,   0.0f, 13.0f, 0.0f, 0.0f, 0.0f, UINT32_MAX, 0.0f);
    (void)          push_node(part, "Rigid Radius/Wrist",    sgn *  9.5f, -5.5f, -46.0f, 13.0f, 0.0f, 0.0f, 0.0f, UINT32_MAX, 0.0f);
    (void)          push_node(part, "Rigid Hand Bones",      sgn * 11.0f, -7.0f, -61.0f, 14.0f, 0.0f, 0.0f, 0.0f, UINT32_MAX, 0.0f);
    (void)push_node(part, "Firm Brachioradialis",  sgn *  5.5f, -4.5f, -16.0f, 14.0f, 1.0f, 470.0f, 0.38f, b_el, 0.74f);
    (void)push_node(part, "Firm Forearm Flexor",   sgn *  3.5f,  4.5f, -18.0f, 14.0f, 1.0f, 430.0f, 0.42f, b_el, 0.72f);
    (void)push_node(part, "Soft Forearm Belly",    sgn *  1.5f,  3.0f, -24.0f, 14.0f, 1.0f,  88.0f, 0.80f, b_el, 0.60f);
    s_soft.part_node_count[part] = s_soft.node_count - s_soft.part_first_node[part];
}

static void add_thigh_nodes(uint32_t part, float sgn) {
    s_soft.part_first_node[part] = s_soft.node_count;
    uint32_t b_hi = push_node(part, "Rigid Hip Joint",       0.0f,        0.0f,   2.0f, 17.0f, 0.0f, 0.0f, 0.0f, UINT32_MAX, 0.0f);
    uint32_t b_fe = push_node(part, "Rigid Femur Bone",      sgn *  1.5f, -0.5f, -35.0f, 16.0f, 0.0f, 0.0f, 0.0f, UINT32_MAX, 0.0f);
    (void)          push_node(part, "Rigid Knee Patella",    sgn *  3.0f, -1.0f, -70.0f, 15.0f, 0.0f, 0.0f, 0.0f, UINT32_MAX, 0.0f);
    (void)push_node(part, "Firm Upper Quadriceps", sgn *  1.5f, -12.0f, -26.0f, 18.0f, 1.0f, 430.0f, 0.43f, b_fe, 0.74f);
    (void)push_node(part, "Firm Lower Quadriceps", sgn *  2.2f, -10.5f, -50.0f, 17.0f, 1.0f, 470.0f, 0.39f, b_fe, 0.76f);
    (void)push_node(part, "Firm Hamstring Muscle", sgn *  1.5f,  11.5f, -35.0f, 18.0f, 1.0f, 380.0f, 0.48f, b_fe, 0.70f);
    (void)push_node(part, "Soft Outer Thigh Flesh", sgn * 11.5f,  1.0f, -30.0f, 18.0f, 1.0f,  68.0f, 0.92f, b_fe, 0.56f);
    (void)push_node(part, "Soft Inner Thigh Flesh",-sgn *  9.5f,  0.0f, -32.0f, 18.0f, 1.0f,  58.0f, 0.96f, b_fe, 0.54f);
    (void)push_node(part, "Soft Glute-Thigh Fold", sgn *  0.5f,  12.0f, -10.0f, 18.0f, 1.0f,  64.0f, 0.93f, b_hi, 0.56f);
    s_soft.part_node_count[part] = s_soft.node_count - s_soft.part_first_node[part];
}

static void add_shin_nodes(uint32_t part, float sgn) {
    s_soft.part_first_node[part] = s_soft.node_count;
    (void)          push_node(part, "Rigid Knee Condyle",    0.0f,        0.0f,   0.0f, 14.0f, 0.0f, 0.0f, 0.0f, UINT32_MAX, 0.0f);
    uint32_t b_ti = push_node(part, "Rigid Shinbone (Tibia)",sgn *  0.5f, -6.5f, -34.0f, 14.0f, 0.0f, 0.0f, 0.0f, UINT32_MAX, 0.0f);
    (void)          push_node(part, "Rigid Ankle Bone",      sgn *  1.0f,  1.0f, -68.0f, 13.0f, 0.0f, 0.0f, 0.0f, UINT32_MAX, 0.0f);
    (void)          push_node(part, "Rigid Foot Skeleton",   sgn *  1.5f, -14.0f, -74.0f, 15.0f, 0.0f, 0.0f, 0.0f, UINT32_MAX, 0.0f);
    (void)push_node(part, "Firm Lateral Calf",     sgn *  7.5f,  4.5f, -24.0f, 15.0f, 1.0f, 390.0f, 0.46f, b_ti, 0.72f);
    (void)push_node(part, "Firm Medial Calf",     -sgn *  6.5f,  4.5f, -24.0f, 15.0f, 1.0f, 390.0f, 0.46f, b_ti, 0.72f);
    (void)push_node(part, "Soft Gastrocnemius Upper",sgn * 0.5f, 11.5f, -24.0f, 16.0f, 1.0f,  58.0f, 0.95f, b_ti, 0.56f);
    (void)push_node(part, "Soft Gastrocnemius Lower",sgn * 0.5f,  9.5f, -42.0f, 15.0f, 1.0f,  66.0f, 0.92f, b_ti, 0.58f);
    s_soft.part_node_count[part] = s_soft.node_count - s_soft.part_first_node[part];
}

void soft_human_reset(void) {
    uint32_t next_epoch = s_soft.epoch + 1u;
    memset(&s_soft, 0, sizeof s_soft);
    s_soft.epoch = next_epoch;
}

void soft_human_init(const EcsEntity part_ents[SOFT_PART_COUNT], float plinth_top_z) {
    soft_human_reset();
    memcpy(s_soft.part_ents, part_ents, sizeof s_soft.part_ents);
    s_soft.plinth_top_z   = plinth_top_z;
    s_soft.last_gpu_owner = physics_gpu_pose_owner();

    // 0. Torso (20 nodes: 5 Rigid Spine/Pelvis/Ribcage + 8 Firm Muscle + 7 Soft Belly/Waist)
    s_soft.part_first_node[SOFT_PART_TORSO] = s_soft.node_count;
    uint32_t b_pelv  = push_node(SOFT_PART_TORSO, "Rigid Pelvis Bone",       0.0f,   0.5f,   4.0f, 20.0f, 0.0f, 0.0f, 0.0f, UINT32_MAX, 0.0f);
    uint32_t b_lumb  = push_node(SOFT_PART_TORSO, "Rigid Lumbar Spine",      0.0f,   5.0f,  32.0f, 18.0f, 0.0f, 0.0f, 0.0f, UINT32_MAX, 0.0f);
    uint32_t b_thor  = push_node(SOFT_PART_TORSO, "Rigid Thoracic Spine",    0.0f,   7.0f,  68.0f, 20.0f, 0.0f, 0.0f, 0.0f, UINT32_MAX, 0.0f);
    uint32_t b_ster  = push_node(SOFT_PART_TORSO, "Rigid Sternum/Ribcage",   0.0f,  -4.0f,  72.0f, 17.0f, 0.0f, 0.0f, 0.0f, UINT32_MAX, 0.0f);
    (void)             push_node(SOFT_PART_TORSO, "Rigid Cervical Spine",    0.0f,   1.5f,  96.0f, 16.0f, 0.0f, 0.0f, 0.0f, UINT32_MAX, 0.0f);

    (void)push_node(SOFT_PART_TORSO, "Firm Pectoral Left",     -13.0f, -15.0f,  72.0f, 18.0f, 1.0f, 480.0f, 0.40f, b_ster, 0.72f);
    (void)push_node(SOFT_PART_TORSO, "Firm Pectoral Right",     13.0f, -15.0f,  72.0f, 18.0f, 1.0f, 480.0f, 0.40f, b_ster, 0.72f);
    (void)push_node(SOFT_PART_TORSO, "Firm Shoulder Cap Left", -33.0f,   2.0f,  85.0f, 18.0f, 1.0f, 520.0f, 0.36f, b_thor, 0.76f);
    (void)push_node(SOFT_PART_TORSO, "Firm Shoulder Cap Right", 33.0f,   2.0f,  85.0f, 18.0f, 1.0f, 520.0f, 0.36f, b_thor, 0.76f);
    (void)push_node(SOFT_PART_TORSO, "Firm Upper Back Left",   -15.0f,  16.0f,  70.0f, 20.0f, 1.0f, 460.0f, 0.42f, b_thor, 0.74f);
    (void)push_node(SOFT_PART_TORSO, "Firm Upper Back Right",   15.0f,  16.0f,  70.0f, 20.0f, 1.0f, 460.0f, 0.42f, b_thor, 0.74f);
    (void)push_node(SOFT_PART_TORSO, "Firm Glute Left",        -12.0f,  16.0f,   0.0f, 20.0f, 1.0f, 210.0f, 0.62f, b_pelv, 0.64f);
    (void)push_node(SOFT_PART_TORSO, "Firm Glute Right",        12.0f,  16.0f,   0.0f, 20.0f, 1.0f, 210.0f, 0.62f, b_pelv, 0.64f);

    (void)push_node(SOFT_PART_TORSO, "Soft Lower Abdomen",       0.0f, -14.0f,  18.0f, 21.0f, 1.0f,  52.0f, 1.00f, b_lumb, 0.52f);
    (void)push_node(SOFT_PART_TORSO, "Soft Upper Abdomen",       0.0f, -15.0f,  42.0f, 20.0f, 1.0f,  60.0f, 0.96f, b_lumb, 0.54f);
    (void)push_node(SOFT_PART_TORSO, "Soft Belly Flank Left",  -13.0f, -12.0f,  28.0f, 19.0f, 1.0f,  58.0f, 0.95f, b_lumb, 0.54f);
    (void)push_node(SOFT_PART_TORSO, "Soft Belly Flank Right",  13.0f, -12.0f,  28.0f, 19.0f, 1.0f,  58.0f, 0.95f, b_lumb, 0.54f);
    (void)push_node(SOFT_PART_TORSO, "Soft Waist Oblique Left",-18.0f,   0.0f,  32.0f, 18.0f, 1.0f,  64.0f, 0.92f, b_lumb, 0.56f);
    (void)push_node(SOFT_PART_TORSO, "Soft Waist Oblique Right",18.0f,   0.0f,  32.0f, 18.0f, 1.0f,  64.0f, 0.92f, b_lumb, 0.56f);
    (void)push_node(SOFT_PART_TORSO, "Soft Lower Back Flank",    0.0f,  14.0f,  28.0f, 19.0f, 1.0f,  72.0f, 0.88f, b_lumb, 0.58f);
    s_soft.part_node_count[SOFT_PART_TORSO] = s_soft.node_count - s_soft.part_first_node[SOFT_PART_TORSO];

    // 1. Head (10 nodes: 4 Rigid Skull/Cranium/Brow + 6 Soft Cheeks/Ears/Chin)
    s_soft.part_first_node[SOFT_PART_HEAD] = s_soft.node_count;
    (void)           push_node(SOFT_PART_HEAD, "Rigid Cranium Crown",    0.0f,   0.5f, 44.0f, 15.0f, 0.0f, 0.0f, 0.0f, UINT32_MAX, 0.0f);
    (void)           push_node(SOFT_PART_HEAD, "Rigid Occipital Skull",  0.0f,  15.0f, 29.0f, 15.0f, 0.0f, 0.0f, 0.0f, UINT32_MAX, 0.0f);
    uint32_t b_brow = push_node(SOFT_PART_HEAD, "Rigid Forehead/Brow",   0.0f, -14.0f, 31.0f, 12.0f, 0.0f, 0.0f, 0.0f, UINT32_MAX, 0.0f);
    uint32_t b_jaw  = push_node(SOFT_PART_HEAD, "Rigid Skull Base/Jaw",  0.0f,   1.0f, 14.0f, 12.0f, 0.0f, 0.0f, 0.0f, UINT32_MAX, 0.0f);
    (void)push_node(SOFT_PART_HEAD, "Soft Cheek Left",     -9.5f, -11.0f, 23.0f, 11.0f, 1.0f,  62.0f, 0.95f, b_jaw,  0.58f);
    (void)push_node(SOFT_PART_HEAD, "Soft Cheek Right",     9.5f, -11.0f, 23.0f, 11.0f, 1.0f,  62.0f, 0.95f, b_jaw,  0.58f);
    (void)push_node(SOFT_PART_HEAD, "Soft Ear Left",      -13.5f,  -0.2f, 25.0f, 10.0f, 1.0f,  68.0f, 0.92f, b_jaw,  0.60f);
    (void)push_node(SOFT_PART_HEAD, "Soft Ear Right",      13.5f,  -0.2f, 25.0f, 10.0f, 1.0f,  68.0f, 0.92f, b_jaw,  0.60f);
    (void)push_node(SOFT_PART_HEAD, "Soft Lips/Chin",       0.0f, -14.0f, 13.0f, 10.0f, 1.0f,  95.0f, 0.78f, b_jaw,  0.65f);
    (void)push_node(SOFT_PART_HEAD, "Firm Midface/Nose",    0.0f, -17.0f, 22.0f,  9.0f, 1.0f, 290.0f, 0.44f, b_brow, 0.75f);
    s_soft.part_node_count[SOFT_PART_HEAD] = s_soft.node_count - s_soft.part_first_node[SOFT_PART_HEAD];

    // 2..9. Arms & Legs
    add_upper_arm_nodes(SOFT_PART_UPPER_ARM_L, -1.0f);
    add_forearm_nodes(SOFT_PART_FOREARM_L,     -1.0f);
    add_upper_arm_nodes(SOFT_PART_UPPER_ARM_R,  1.0f);
    add_forearm_nodes(SOFT_PART_FOREARM_R,      1.0f);
    add_thigh_nodes(SOFT_PART_THIGH_L,         -1.0f);
    add_shin_nodes(SOFT_PART_SHIN_L,           -1.0f);
    add_thigh_nodes(SOFT_PART_THIGH_R,          1.0f);
    add_shin_nodes(SOFT_PART_SHIN_R,            1.0f);

    // Resolve initial world coordinates from propagated ECS transforms
    sync_world_rest_targets(true, nullptr);

    // Convert normalized bone clearance fractions into exact world-space minimum distances
    for (uint32_t i = 0u; i < s_soft.node_count; ++i) {
        SoftNode *n = &s_soft.nodes[i];
        if (n->mass > 0.0f && n->bone_anchor_idx < s_soft.node_count && n->min_bone_clearance > 0.0f) {
            float rest_d = dist3(n->world_rest, s_soft.nodes[n->bone_anchor_idx].world_rest);
            n->min_bone_clearance = rest_d * n->min_bone_clearance;
        } else {
            n->min_bone_clearance = 0.0f;
        }
    }

    build_tissue_springs();

    // Gentle boot settle velocity so soft flesh visibly breathes/settles into equilibrium via GPU AVBD
    for (uint32_t i = 0u; i < s_soft.node_count; ++i) {
        SoftNode *n = &s_soft.nodes[i];
        if (n->mass > 0.0f) {
            n->world_vel[2] = -(35.0f + 85.0f * n->compliance);
        }
    }

    s_soft.active        = true;
    s_soft.awake         = true;
    s_soft.settle_frames = 0u;

    uint32_t n_bone = 0u, n_muscle = 0u, n_flesh = 0u;
    for (uint32_t i = 0u; i < s_soft.node_count; ++i) {
        if (!(s_soft.nodes[i].mass > 0.0f)) n_bone++;
        else if (s_soft.nodes[i].compliance < 0.70f) n_muscle++;
        else n_flesh++;
    }
    printf("[SoftBody] Armed heterogeneous 3D AVBD humanoid lattice: %u nodes (%u rigid bones, %u firm muscle, %u soft flesh), %u tissue springs | Click body to poke, F5=jiggle test, G=stiffness heatmap\n",
           s_soft.node_count, n_bone, n_muscle, n_flesh, s_soft.edge_count);
    fflush(stdout);
}

bool soft_human_active(void) {
    return s_soft.active;
}

bool soft_human_awake(void) {
    return s_soft.active && (s_soft.awake || physics_channel_busy(PHYSICS_CHAN_3D_SOFT_BASE, s_soft.epoch));
}

static void apply_solved_positions(const AvbdVertex *verts, uint32_t vert_count, float dt_s) {
    const uint32_t cnt = vert_count < s_soft.node_count ? vert_count : s_soft.node_count;
    float max_v2 = 0.0f;
    float max_d2 = 0.0f;

    for (uint32_t i = 0u; i < cnt; ++i) {
        SoftNode *n = &s_soft.nodes[i];
        if (!(n->mass > 0.0f)) {
            n->world_pos[0] = n->world_rest[0];
            n->world_pos[1] = n->world_rest[1];
            n->world_pos[2] = n->world_rest[2];
            n->world_vel[0] = 0.0f;
            n->world_vel[1] = 0.0f;
            n->world_vel[2] = 0.0f;
            continue;
        }
        if (!isfinite(verts[i].pos[0]) || !isfinite(verts[i].pos[1]) || !isfinite(verts[i].pos[2])) {
            continue;
        }
        // Regional biological damping: soft flesh underdamped (lush jiggle), firm muscle crisper
        const float damp_rate = 5.4f - 2.6f * n->compliance; // muscle ~4.3/s, soft belly ~2.8/s
        const float keep      = expf(-damp_rate * dt_s);

        float dx = verts[i].pos[0] - n->world_rest[0];
        float dy = verts[i].pos[1] - n->world_rest[1];
        float dz = verts[i].pos[2] - n->world_rest[2];
        float d2 = dx * dx + dy * dy + dz * dz;
        const float max_lim = 24.0f;
        if (d2 > max_lim * max_lim) {
            float sc = max_lim / sqrtf(d2);
            dx *= sc; dy *= sc; dz *= sc;
            d2 = max_lim * max_lim;
        }

        n->world_pos[0] = n->world_rest[0] + dx;
        n->world_pos[1] = n->world_rest[1] + dy;
        n->world_pos[2] = n->world_rest[2] + dz;
        n->world_vel[0] = verts[i].vel[0] * keep;
        n->world_vel[1] = verts[i].vel[1] * keep;
        n->world_vel[2] = verts[i].vel[2] * keep;

        float v2 = n->world_vel[0] * n->world_vel[0] +
                   n->world_vel[1] * n->world_vel[1] +
                   n->world_vel[2] * n->world_vel[2];
        if (v2 > max_v2) max_v2 = v2;
        if (d2 > max_d2) max_d2 = d2;
    }

    // Sleep cleanly once kinetic energy settles (preserves zero-wakeup Loop idle contract!)
    if (max_v2 < 0.85f && max_d2 < 36.0f) {
        s_soft.settle_frames++;
        if (s_soft.settle_frames >= 24u) {
            s_soft.awake = false;
            for (uint32_t i = 0u; i < s_soft.node_count; ++i) {
                s_soft.nodes[i].world_vel[0] = 0.0f;
                s_soft.nodes[i].world_vel[1] = 0.0f;
                s_soft.nodes[i].world_vel[2] = 0.0f;
            }
        }
    } else {
        s_soft.settle_frames = 0u;
    }
}

bool showcase_apply_gpu_soft_step(const struct PhysicsSolvedStep *step) {
    if (!s_soft.active || step == nullptr || step->epoch != s_soft.epoch ||
        step->verts == nullptr || step->vert_count < s_soft.node_count) {
        return false;
    }
    sync_world_rest_targets(false, nullptr);
    apply_solved_positions(step->verts, step->vert_count, step->dt);
    return true;
}

bool soft_human_step(uint32_t time_ms, uint32_t sim_dt_ms) {
    if (!s_soft.active || s_soft.node_count == 0u) {
        return false;
    }

    // Track live ECS joint moves (3D gizmo rotation/translation wakes soft tissue automatically!)
    bool bones_moved = false;
    sync_world_rest_targets(false, &bones_moved);
    if (bones_moved) {
        s_soft.awake         = true;
        s_soft.settle_frames = 0u;
    }

    if (!s_soft.awake) {
        s_soft.deferred_ms = 0u;
        return false;
    }
    if (sim_dt_ms == 0u || (s_soft.have_stamp && s_soft.last_stamp_ms == time_ms)) {
        return true;
    }
    s_soft.have_stamp    = true;
    s_soft.last_stamp_ms = time_ms;

    bool gpu_owns = physics_gpu_pose_owner();
    if (gpu_owns != s_soft.last_gpu_owner) {
        s_soft.last_gpu_owner = gpu_owns;
        s_soft.epoch++;
    }

    // Subtle tissue gravity sag (soft belly sags slightly more than firm muscle, bone sags 0)
    const float g_tissue[3] = { 0.0f, 0.0f, -95.0f };

    AvbdTissueNodeDesc descs[k_soft_node_cap];
    for (uint32_t i = 0u; i < s_soft.node_count; ++i) {
        const SoftNode *n = &s_soft.nodes[i];
        descs[i] = (AvbdTissueNodeDesc){
            .pos                = { n->world_pos[0], n->world_pos[1], n->world_pos[2] },
            .vel                = { n->world_vel[0], n->world_vel[1], n->world_vel[2] },
            .anchor_target      = { n->world_rest[0], n->world_rest[1], n->world_rest[2] },
            .mass               = n->mass,
            .anchor_stiff       = n->anchor_stiff,
            .compliance         = n->compliance,
            .bone_anchor_idx    = n->bone_anchor_idx,
            .min_bone_clearance = n->min_bone_clearance,
        };
    }

    AvbdVertex     verts[K_AVBD_MAX_VERTS];
    AvbdConstraint cons[K_AVBD_MAX_CONS];
    uint32_t con_n = avbd_build_heterogeneous_soft_3d(
        descs, s_soft.node_count,
        s_soft.edges, s_soft.edge_count,
        true, s_soft.plinth_top_z,
        verts, cons, K_AVBD_MAX_CONS);

    if (gpu_owns) {
        s_soft.deferred_ms += sim_dt_ms;
        if (s_soft.deferred_ms > 32u) {
            s_soft.deferred_ms = 32u;
        }
        if (!physics_channel_busy(PHYSICS_CHAN_3D_SOFT_BASE, s_soft.epoch) && s_soft.deferred_ms > 0u) {
            uint32_t step_ms = s_soft.deferred_ms > 16u ? 16u : s_soft.deferred_ms;
            float    dt_s    = (float)step_ms * 0.001f;
            // Base mild GPU damping (per-region anatomical damping finishes on harvest)
            if (physics_submit_step(PHYSICS_CHAN_3D_SOFT_BASE, s_soft.epoch,
                                    verts, s_soft.node_count, cons, con_n,
                                    dt_s, g_tissue, expf(-0.45f * dt_s))) {
                s_soft.deferred_ms -= step_ms;
            }
        }
    } else {
        float dt_s = (float)(sim_dt_ms > 16u ? 16u : sim_dt_ms) * 0.001f;
        (void)avbd_solve_step(verts, s_soft.node_count, cons, con_n,
                              dt_s, g_tissue, physics_recommended_iterations());
        apply_solved_positions(verts, s_soft.node_count, dt_s);
    }

    return s_soft.awake;
}

static void enqueue_gpu_avbd_deform(uint32_t deform_slot, const float inv_m[12],
                                    const uint32_t *vert_indices, uint32_t node_count) {
    if (deform_slot == 0u || node_count == 0u || node_count > K_GPU_EXEC_DEFORM_NODES ||
        !physics_gpu_pose_owner()) {
        return;
    }
    uint32_t avbd_vc = 0u;
    uint64_t avbd_bda = physics_channel_solved_bda(PHYSICS_CHAN_3D_SOFT_BASE, &avbd_vc);
    if (avbd_bda == 0ull || avbd_vc < s_soft.node_count) {
        return;
    }
    uint64_t dst_slot_bda = scene_deform_slot_bda(deform_slot);
    if (dst_slot_bda == 0ull) {
        return;
    }
    VulkanContext *vk = vulkan_get_context();
    BdaSlice map_sl = bda_alloc_transient(vk, (VkDeviceSize)sizeof(GpuExecDeformMap), 64u);
    if (map_sl.cpu == nullptr || map_sl.gpu == 0ull) {
        return;
    }
    GpuExecDeformMap map = {0};
    map.inv_m[0]   = inv_m[0]; map.inv_m[1] = inv_m[1]; map.inv_m[2] = inv_m[2];
    map.inv_m[3]   = inv_m[4]; map.inv_m[4] = inv_m[5]; map.inv_m[5] = inv_m[6];
    map.inv_m[6]   = inv_m[8]; map.inv_m[7] = inv_m[9]; map.inv_m[8] = inv_m[10];
    map.node_count = node_count;
    map.debug_heat = s_soft.heatmap_on ? 0.78f : 0.0f;
    map.flags      = 1u;
    for (uint32_t k = 0u; k < node_count; ++k) {
        uint32_t idx = vert_indices[k];
        if (idx >= avbd_vc) {
            return;
        }
        map.vert_idx[k]      = idx;
        map.world_rest[k][0] = s_soft.nodes[idx].world_rest[0];
        map.world_rest[k][1] = s_soft.nodes[idx].world_rest[1];
        map.world_rest[k][2] = s_soft.nodes[idx].world_rest[2];
        map.world_rest[k][3] = 0.0f;
    }
    memcpy(map_sl.cpu, &map, sizeof map);
    GpuExecInst inst = gpu_exec_make_avbd_deform(
        avbd_bda, dst_slot_bda, (uint64_t)map_sl.gpu, node_count, 0u, 0u);
    (void)gpu_exec_enqueue(&inst);
}

uint32_t soft_human_submit_part_deform(uint32_t part_idx, const float part_world_m[12]) {
    if (!s_soft.active || part_idx >= SOFT_PART_COUNT || part_world_m == nullptr) {
        return 0u;
    }
    uint32_t beg = s_soft.part_first_node[part_idx];
    uint32_t cnt = s_soft.part_node_count[part_idx];
    if (cnt == 0u) {
        return 0u;
    }
    if (cnt > K_SCENE_DEFORM_MAX_NODES) {
        cnt = K_SCENE_DEFORM_MAX_NODES;
    }

    float inv_m[12];
    if (!ecs_mat3x4_invert(part_world_m, inv_m)) {
        return 0u;
    }

    SceneDeformNode local_nodes[K_SCENE_DEFORM_MAX_NODES];
    uint32_t vert_idx[K_SCENE_DEFORM_MAX_NODES];
    for (uint32_t k = 0u; k < cnt; ++k) {
        vert_idx[k] = beg + k;
        const SoftNode *n = &s_soft.nodes[beg + k];
        float wdx = n->world_pos[0] - n->world_rest[0];
        float wdy = n->world_pos[1] - n->world_rest[1];
        float wdz = n->world_pos[2] - n->world_rest[2];

        // Transform world displacement vector into instance local frame via inv_m 3x3
        float ldx = inv_m[0] * wdx + inv_m[1] * wdy + inv_m[2] * wdz;
        float ldy = inv_m[4] * wdx + inv_m[5] * wdy + inv_m[6] * wdz;
        float ldz = inv_m[8] * wdx + inv_m[9] * wdy + inv_m[10] * wdz;

        local_nodes[k] = (SceneDeformNode){
            .rest_pos   = { n->local_rest[0], n->local_rest[1], n->local_rest[2] },
            .inv_r2     = 1.0f / fmaxf(2.0f * n->sigma * n->sigma, 1.0f),
            .disp       = { ldx, ldy, ldz },
            .compliance = n->compliance,
        };
    }

    uint32_t slot = scene_submit_deform_field(local_nodes, cnt, s_soft.heatmap_on ? 0.78f : 0.0f);
    enqueue_gpu_avbd_deform(slot, inv_m, vert_idx, cnt);
    return slot;
}

uint32_t soft_human_submit_root_deform(uint32_t part_idx, const float root_world_m[12]) {
    if (!s_soft.active || part_idx >= SOFT_PART_COUNT || root_world_m == nullptr) {
        return 0u;
    }
    const uint32_t beg = s_soft.part_first_node[part_idx];
    const uint32_t cnt = s_soft.part_node_count[part_idx];
    if (cnt == 0u || beg + cnt > s_soft.node_count) {
        return 0u;
    }
    float inv_m[12];
    if (!ecs_mat3x4_invert(root_world_m, inv_m)) {
        return 0u;
    }

    // Gather this body part's nodes + nearest neighboring joint nodes (up to 24) in humanoid root space
    // so Shepard-RBF soft-body jiggle flows seamlessly across chunk & joint boundaries.
    uint32_t chosen[K_SCENE_DEFORM_MAX_NODES];
    uint32_t out_n = 0u;
    float part_c[3] = { 0.0f, 0.0f, 0.0f };
    for (uint32_t k = 0u; k < cnt && out_n < K_SCENE_DEFORM_MAX_NODES; ++k) {
        chosen[out_n++] = beg + k;
        part_c[0] += s_soft.nodes[beg + k].world_rest[0];
        part_c[1] += s_soft.nodes[beg + k].world_rest[1];
        part_c[2] += s_soft.nodes[beg + k].world_rest[2];
    }
    part_c[0] /= (float)out_n;
    part_c[1] /= (float)out_n;
    part_c[2] /= (float)out_n;

    while (out_n < K_SCENE_DEFORM_MAX_NODES) {
        uint32_t best_i = UINT32_MAX;
        float    best_d = 68.0f;
        for (uint32_t i = 0u; i < s_soft.node_count; ++i) {
            if (s_soft.nodes[i].part_idx == part_idx) {
                continue;
            }
            bool already = false;
            for (uint32_t c = 0u; c < out_n; ++c) {
                if (chosen[c] == i) {
                    already = true;
                    break;
                }
            }
            if (already) {
                continue;
            }
            const float d = dist3(s_soft.nodes[i].world_rest, part_c);
            if (d < best_d) {
                best_d = d;
                best_i = i;
            }
        }
        if (best_i == UINT32_MAX) {
            break;
        }
        chosen[out_n++] = best_i;
    }

    SceneDeformNode root_nodes[K_SCENE_DEFORM_MAX_NODES];
    for (uint32_t k = 0u; k < out_n; ++k) {
        const SoftNode *n = &s_soft.nodes[chosen[k]];
        float r_rest[3];
        ecs_mat3x4_transform_point(inv_m, n->world_rest, r_rest);
        const float wdx = n->world_pos[0] - n->world_rest[0];
        const float wdy = n->world_pos[1] - n->world_rest[1];
        const float wdz = n->world_pos[2] - n->world_rest[2];
        const float rdx = inv_m[0] * wdx + inv_m[1] * wdy + inv_m[2]  * wdz;
        const float rdy = inv_m[4] * wdx + inv_m[5] * wdy + inv_m[6]  * wdz;
        const float rdz = inv_m[8] * wdx + inv_m[9] * wdy + inv_m[10] * wdz;

        root_nodes[k] = (SceneDeformNode){
            .rest_pos   = { r_rest[0], r_rest[1], r_rest[2] },
            .inv_r2     = 1.0f / fmaxf(2.0f * n->sigma * n->sigma, 1.0f),
            .disp       = { rdx, rdy, rdz },
            .compliance = n->compliance,
        };
    }

    uint32_t slot = scene_submit_deform_field(root_nodes, out_n, s_soft.heatmap_on ? 0.78f : 0.0f);
    enqueue_gpu_avbd_deform(slot, inv_m, chosen, out_n);
    return slot;
}

static void quat_inv_rot(const float q[4], const float v[3], float out[3]) {
    const float qi[4] = { -q[0], -q[1], -q[2], q[3] };
    ecs_quat_rotate_vec3(qi, v, out);
}

bool soft_human_poke(uint32_t part_idx, Coord hit_world) {
    if (!s_soft.active || s_soft.node_count == 0u) {
        return false;
    }
    sync_world_rest_targets(false, nullptr);

    // Compute exact inward poke direction along the active camera view ray through hit_world
    camera_bind(true);
    ViewPush vp = {0};
    view_push_fill(&vp, 0u);
    const float q[4] = { vp.qx, vp.qy, vp.qz, vp.qw };
    float poke_dir[3];
    if (vp.persp > 1.0e-7f) {
        float off[3];
        quat_inv_rot(q, (const float[3]){ 0.0f, 0.0f, 1.0f / vp.persp }, off);
        float eye[3] = { vp.cam_x + off[0], vp.cam_y + off[1], vp.cam_z + off[2] };
        poke_dir[0] = hit_world.x - eye[0];
        poke_dir[1] = hit_world.y - eye[1];
        poke_dir[2] = hit_world.z - eye[2];
    } else {
        quat_inv_rot(q, (const float[3]){ 0.0f, 0.0f, -1.0f }, poke_dir);
    }
    float plen = sqrtf(poke_dir[0] * poke_dir[0] + poke_dir[1] * poke_dir[1] + poke_dir[2] * poke_dir[2]);
    if (plen > 1.0e-5f) {
        poke_dir[0] /= plen; poke_dir[1] /= plen; poke_dir[2] /= plen;
    } else {
        poke_dir[0] = 0.0f; poke_dir[1] = 1.0f; poke_dir[2] = 0.0f;
    }

    const float hit_p[3] = { hit_world.x, hit_world.y, hit_world.z };

    // Identify closest anatomical node on the clicked part (for clear biomechanical readout)
    uint32_t nearest_i = 0u;
    float    nearest_d = 1.0e30f;
    for (uint32_t i = 0u; i < s_soft.node_count; ++i) {
        if (part_idx < SOFT_PART_COUNT && s_soft.nodes[i].part_idx != part_idx) {
            continue;
        }
        float d = dist3(hit_p, s_soft.nodes[i].world_pos);
        if (d < nearest_d) {
            nearest_d = d;
            nearest_i = i;
        }
    }

    // Apply localized 3D poke impulse across nearby dynamic tissue (scaled by regional compliance!)
    const float poke_radius = 48.0f;
    const float inv_2r2     = 1.0f / (2.0f * poke_radius * poke_radius);
    uint32_t affected = 0u;
    for (uint32_t i = 0u; i < s_soft.node_count; ++i) {
        SoftNode *n = &s_soft.nodes[i];
        if (!(n->mass > 0.0f)) {
            continue; // Rigid bones absorb impact with zero displacement
        }
        float d = dist3(hit_p, n->world_pos);
        if (d > poke_radius * 2.4f) {
            continue;
        }
        float w = expf(-d * d * inv_2r2);
        // Stronger tactile response on soft flesh; firm muscles resist with smaller deflection
        float mag = 720.0f * w * (0.45f + 0.75f * n->compliance);
        n->world_vel[0] += poke_dir[0] * mag;
        n->world_vel[1] += poke_dir[1] * mag;
        n->world_vel[2] += poke_dir[2] * mag;
        affected++;
    }

    s_soft.awake         = true;
    s_soft.settle_frames = 0u;

    const SoftNode *hit_n = &s_soft.nodes[nearest_i];
    const char *tier = !(hit_n->mass > 0.0f) ? "RIGID BONE"
                     : (hit_n->compliance < 0.70f ? "FIRM MUSCLE" : "SOFT FLESH");
    printf("[SoftBody] Poked '%s' [%s | compliance=%.2f, k=%.0f] -> %u tissue nodes excited (%s AVBD)\n",
           hit_n->region, tier, (double)hit_n->compliance, (double)hit_n->anchor_stiff,
           affected, physics_gpu_pose_owner() ? "GPU" : "CPU");
    fflush(stdout);
    return true;
}

bool soft_human_trigger_jiggle_test(void) {
    if (!s_soft.active || s_soft.node_count == 0u) {
        return false;
    }
    sync_world_rest_targets(false, nullptr);
    for (uint32_t i = 0u; i < s_soft.node_count; ++i) {
        SoftNode *n = &s_soft.nodes[i];
        if (!(n->mass > 0.0f)) {
            continue;
        }
        // Asymmetric drop-bounce + anterior-posterior & lateral wave impulse so every
        // stiffness tier (rigid bone vs firm muscle vs soft belly/cheeks/calves) pops out!
        float amp = 260.0f + 420.0f * n->compliance;
        float side = (n->local_rest[0] >= 0.0f) ? 1.0f : -1.0f;
        n->world_vel[0] += side * amp * 0.35f;
        n->world_vel[1] += amp * 0.65f;
        n->world_vel[2] -= amp * 0.90f;
    }
    s_soft.awake         = true;
    s_soft.settle_frames = 0u;
    printf("[SoftBody] Full-body heterogeneous jiggle impulse triggered (Rigid Bones=0mm | Firm Muscle=tight | Soft Flesh=deep wave)\n");
    fflush(stdout);
    return true;
}

bool soft_human_toggle_heatmap(void) {
    if (!s_soft.active) {
        return false;
    }
    s_soft.heatmap_on = !s_soft.heatmap_on;
    printf("[SoftBody] Biomechanical Stiffness Heatmap %s (Blue=Rigid Bone, Emerald=Firm Muscle, Red/Amber=Soft Flesh)\n",
           s_soft.heatmap_on ? "ON" : "OFF");
    fflush(stdout);
    return true;
}
