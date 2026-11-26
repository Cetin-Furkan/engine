#include "world/kind/human_stream.h"
#include "world/kind/human_sdf.h"
#include "world/world_int.h"
#include "lighting/lighting.h"
#include "ring/ring.h"
#include "scene/mesh_stream.h"
#include "wayland/wayland.h"
#include <errno.h>
#include <fcntl.h>
#include <malloc.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

// ============================================================================
// Stage 3+ Seamless Connected Humanoid Streaming, GPU Skinning & 2-Bone IK
// - Single watertight C2 anatomical SDF human chunked into spatial Surface Nets
//   blocks (0.000 mm cracks, analytical normals, 3-bone GPU skinning in pad0)
// - Cached out-of-core in $XDG_CACHE_HOME/engine/human_anatomy_v4.hpack
// - Bounded 14-slot timeline-guarded LRU VRAM pool (~2.0 MiB fixed cap)
// - True non-blocking async io_uring IORING_OP_READ on fixed ENG_HSTREAM_FD_SLOT
// - Real-time 11-bone GPU skin palette + Stage 2 GPU AVBD root-space soft body
// - Real-time analytical 2-Bone IK + smooth living breathing/contrapposto sway
// ============================================================================

enum : uint32_t {
    k_human_lru_slots = 14u,
    k_human_io_slots  = 4u,
    k_blk_nx          = 4u,
    k_blk_ny          = 2u,
    k_blk_nz          = 9u,
    k_lod0_cells_x    = 8u,  // 8 * 5.0 = 40.0 u -> [-80, +80] (guaranteed <= 56 non-empty chunks!)
    k_lod0_cells_y    = 7u,  // 7 * 5.0 = 35.0 u -> [-35, +35]
    k_lod0_cells_z    = 7u,  // 7 * 5.0 = 35.0 u -> [-5, +310]
    k_lod2_mult       = 4u,  // 4x finer -> step = 1.25 u (32 x 28 x 28 cells/block)
};

static constexpr float k_grid_origin[3] = { -80.0f, -35.0f, -5.0f };
static constexpr float k_lod0_step      = 5.0f;
static constexpr float k_lod2_step      = 1.25f;
static constexpr float k_plinth_top_z   = 52.0f;
static constexpr float k_deg_rad        = 0.01745329251994329577f;

static constexpr char k_recipe_sig[] = "ENGINE_V2_HPACK_V2_SEAMLESS_SDF_HUMAN_125U_SKIN128_R3";

typedef enum HumanIoState : uint8_t {
    HIO_IDLE     = 0u,
    HIO_INFLIGHT = 1u,
    HIO_READY    = 2u,
} HumanIoState;

typedef struct HumanIoReq {
    uint8_t     *buf;
    HumanIoState state;
    uint32_t     patch_id;
    uint32_t     expected_bytes;
    uint32_t     got_bytes;
} HumanIoReq;

typedef struct HumanStreamState {
    bool             active;
    bool             entities_bound;
    int              fd;
    bool             fd_fixed_registered;
    char             archive_path[512];

    HpackHeader      hdr;
    uint32_t         patch_count;
    HpackPatchEntry  patches[K_HPACK_MAX_PATCHES];
    uint32_t         lod0_mesh_ids[K_HPACK_MAX_PATCHES];

    EcsEntity        plinth_ent;
    EcsEntity        part_ents[SOFT_PART_COUNT];
    float            part_local_min[SOFT_PART_COUNT][3];
    float            part_local_max[SOFT_PART_COUNT][3];

    // Connected skeleton pose + smooth living animation + 2-Bone IK tracking
    bool             living_motion;
    bool             have_anim_time;
    uint32_t         last_time_ms;
    float            anim_phase_s;
    float            user_rot[SOFT_PART_COUNT][4];
    float            last_anim_rot[SOFT_PART_COUNT][4];
    float            last_ecs_rot[SOFT_PART_COUNT][4];
    float            last_ecs_pos[SOFT_PART_COUNT][3];
    float            chest_anim_rot[4];
    float            last_chest_rot[4];
    float            bone_skin_m[HBONE_COUNT][12];
    float            root_world_m[12];
    uint32_t         cur_skin_slot;
    bool             have_root_m;

    SceneStreamCache cache;
    uint32_t         slot_mesh_ids[k_human_lru_slots];
    uint64_t         desired_mask;

    HumanIoReq       io_reqs[k_human_io_slots];
    size_t           io_buf_cap;

    uint64_t         lod0_vram_bytes;
    uint64_t         cache_vram_bytes;
    uint64_t         uring_reads_total;
    uint64_t         bytes_streamed_total;
} HumanStreamState;

static HumanStreamState s_hs = { .fd = -1 };

static uint64_t recipe_hash(void) {
    return hpack_fnv1a_64(k_recipe_sig, sizeof(k_recipe_sig) - 1u);
}

static size_t align_up_64(size_t v) {
    return (v + 63u) & ~(size_t)63u;
}

static float clampf_h(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// ---------------------------------------------------------------------------
// 3x4 Affine Matrix & Quaternion Helpers (Strict ISO C23)
// ---------------------------------------------------------------------------

static void mat3x4_ident(float out[12]) {
    memset(out, 0, 12u * sizeof(float));
    out[0] = 1.0f; out[5] = 1.0f; out[10] = 1.0f;
}

static void mat3x4_mul(const float a[12], const float b[12], float out[12]) {
    float r[12];
    for (int row = 0; row < 3; ++row) {
        const float a0 = a[row * 4 + 0], a1 = a[row * 4 + 1], a2 = a[row * 4 + 2], a3 = a[row * 4 + 3];
        r[row * 4 + 0] = a0 * b[0] + a1 * b[4] + a2 * b[8];
        r[row * 4 + 1] = a0 * b[1] + a1 * b[5] + a2 * b[9];
        r[row * 4 + 2] = a0 * b[2] + a1 * b[6] + a2 * b[10];
        r[row * 4 + 3] = a0 * b[3] + a1 * b[7] + a2 * b[11] + a3;
    }
    memcpy(out, r, sizeof r);
}

static void mat3x4_from_pos_quat(const float pos[3], const float q[4], float out[12]) {
    const float x = q[0], y = q[1], z = q[2], w = q[3];
    const float xx = x * x, yy = y * y, zz = z * z;
    const float xy = x * y, xz = x * z, yz = y * z;
    const float wx = w * x, wy = w * y, wz = w * z;
    out[0]  = 1.0f - 2.0f * (yy + zz);
    out[1]  = 2.0f * (xy - wz);
    out[2]  = 2.0f * (xz + wy);
    out[3]  = pos[0];
    out[4]  = 2.0f * (xy + wz);
    out[5]  = 1.0f - 2.0f * (xx + zz);
    out[6]  = 2.0f * (yz - wx);
    out[7]  = pos[1];
    out[8]  = 2.0f * (xz - wy);
    out[9]  = 2.0f * (yz + wx);
    out[10] = 1.0f - 2.0f * (xx + yy);
    out[11] = pos[2];
}

static void quat_euler_xyz(float rx_deg, float ry_deg, float rz_deg, float out_q[4]) {
    float qx[4], qy[4], qz[4], qxy[4];
    ecs_quat_from_axis_angle((const float[3]){ 1.0f, 0.0f, 0.0f }, rx_deg * k_deg_rad, qx);
    ecs_quat_from_axis_angle((const float[3]){ 0.0f, 1.0f, 0.0f }, ry_deg * k_deg_rad, qy);
    ecs_quat_from_axis_angle((const float[3]){ 0.0f, 0.0f, 1.0f }, rz_deg * k_deg_rad, qz);
    ecs_quat_mul(qy, qx, qxy);
    ecs_quat_mul(qz, qxy, out_q);
    ecs_quat_norm(out_q);
}

static void quat_conj(const float q[4], float out[4]) {
    out[0] = -q[0]; out[1] = -q[1]; out[2] = -q[2]; out[3] = q[3];
}

static void quat_from_two_unit_vecs(const float a[3], const float b[3], float out_q[4]) {
    const float dot = clampf_h(a[0] * b[0] + a[1] * b[1] + a[2] * b[2], -1.0f, 1.0f);
    if (dot > 0.99999f) {
        out_q[0] = 0.0f; out_q[1] = 0.0f; out_q[2] = 0.0f; out_q[3] = 1.0f;
        return;
    }
    if (dot < -0.99999f) {
        float axis[3] = { fabsf(a[0]) < 0.9f ? 1.0f : 0.0f, fabsf(a[0]) < 0.9f ? 0.0f : 1.0f, 0.0f };
        float c[3] = {
            a[1] * axis[2] - a[2] * axis[1],
            a[2] * axis[0] - a[0] * axis[2],
            a[0] * axis[1] - a[1] * axis[0],
        };
        float cl = sqrtf(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
        if (cl > 1.0e-6f) { c[0] /= cl; c[1] /= cl; c[2] /= cl; }
        ecs_quat_from_axis_angle(c, 3.14159265f, out_q);
        return;
    }
    float c[3] = {
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    };
    out_q[0] = c[0]; out_q[1] = c[1]; out_q[2] = c[2];
    out_q[3] = 1.0f + dot;
    ecs_quat_norm(out_q);
}

static void compute_plinth_root_matrix(float out_root_m[12]) {
    float plinth_m[12];
    if (!ecs_get_world_matrix(world_ecs(), s_hs.plinth_ent, plinth_m)) {
        mat3x4_ident(out_root_m);
        return;
    }
    float shift_m[12];
    mat3x4_ident(shift_m);
    shift_m[11] = k_plinth_top_z;
    mat3x4_mul(plinth_m, shift_m, out_root_m);
}

// ---------------------------------------------------------------------------
// Connected Analytical 2-Bone IK + Smooth Living Breathing / Contrapposto Sway
// ---------------------------------------------------------------------------

static bool is_chest_child(uint32_t b) {
    return b == HBONE_HEAD || b == HBONE_UPPER_ARM_L || b == HBONE_UPPER_ARM_R;
}

static void solve_two_bone_limb_ik(uint32_t upper_bone, uint32_t lower_bone,
                                   const float target_in_upper_parent[3],
                                   const float pole_hint[3]) {
    const HumanBoneBind *bb = human_sdf_bind_bones();

    // Upper bone rest vector (elbow - shoulder) & lower bone rest vector (hand - elbow)
    const float u_rest[3] = {
        bb[lower_bone].local_pos[0],
        bb[lower_bone].local_pos[1],
        bb[lower_bone].local_pos[2],
    };
    const float l_rest[3] = {
        bb[lower_bone].seg_end[0] - bb[lower_bone].root_pos[0],
        bb[lower_bone].seg_end[1] - bb[lower_bone].root_pos[1],
        bb[lower_bone].seg_end[2] - bb[lower_bone].root_pos[2],
    };
    const float L1 = sqrtf(u_rest[0]*u_rest[0] + u_rest[1]*u_rest[1] + u_rest[2]*u_rest[2]);
    const float L2 = sqrtf(l_rest[0]*l_rest[0] + l_rest[1]*l_rest[1] + l_rest[2]*l_rest[2]);
    if (L1 < 1.0f || L2 < 1.0f) {
        return;
    }

    const float u_dir[3] = { u_rest[0] / L1, u_rest[1] / L1, u_rest[2] / L1 };
    const float l_dir[3] = { l_rest[0] / L2, l_rest[1] / L2, l_rest[2] / L2 };
    const float dist = sqrtf(target_in_upper_parent[0] * target_in_upper_parent[0] +
                             target_in_upper_parent[1] * target_in_upper_parent[1] +
                             target_in_upper_parent[2] * target_in_upper_parent[2]);
    if (dist < 1.0e-4f) {
        return;
    }
    const float t_dir[3] = {
        target_in_upper_parent[0] / dist,
        target_in_upper_parent[1] / dist,
        target_in_upper_parent[2] / dist,
    };
    const float min_reach = fabsf(L1 - L2) + 8.0f;
    const float max_reach = (L1 + L2) * 0.992f;
    const float d_clamped = clampf_h(dist, min_reach, max_reach);

    // Law of Cosines: exact shoulder/hip elevation alpha in target-pole plane
    const float cos_a = clampf_h((L1*L1 + d_clamped*d_clamped - L2*L2) / (2.0f * L1 * d_clamped), -1.0f, 1.0f);
    const float alpha = acosf(cos_a);

    // Orthonormal bend axis perpendicular to target direction and anatomical pole vector
    float bend_axis[3] = {
        t_dir[1] * pole_hint[2] - t_dir[2] * pole_hint[1],
        t_dir[2] * pole_hint[0] - t_dir[0] * pole_hint[2],
        t_dir[0] * pole_hint[1] - t_dir[1] * pole_hint[0],
    };
    float bl = sqrtf(bend_axis[0]*bend_axis[0] + bend_axis[1]*bend_axis[1] + bend_axis[2]*bend_axis[2]);
    if (bl < 1.0e-4f) {
        bend_axis[0] = 1.0f; bend_axis[1] = 0.0f; bend_axis[2] = 0.0f;
    } else {
        bend_axis[0] /= bl; bend_axis[1] /= bl; bend_axis[2] /= bl;
    }

    // Upper bone aims along t_dir rotated toward pole_hint by +alpha
    float q_aim[4], q_lift[4], q_upper[4];
    quat_from_two_unit_vecs(u_dir, t_dir, q_aim);
    ecs_quat_from_axis_angle(bend_axis, alpha, q_lift);
    ecs_quat_mul(q_lift, q_aim, q_upper);
    ecs_quat_norm(q_upper);

    // Exact posed upper direction -> exact elbow-to-target vector -> exact lower bone rotation!
    float u_posed[3];
    ecs_quat_rotate_vec3(q_upper, u_dir, u_posed);
    float l_des[3] = {
        d_clamped * t_dir[0] - L1 * u_posed[0],
        d_clamped * t_dir[1] - L1 * u_posed[1],
        d_clamped * t_dir[2] - L1 * u_posed[2],
    };
    const float ldl = sqrtf(l_des[0]*l_des[0] + l_des[1]*l_des[1] + l_des[2]*l_des[2]);
    if (ldl > 1.0e-4f) {
        l_des[0] /= ldl; l_des[1] /= ldl; l_des[2] /= ldl;
    }
    float q_u_inv[4], l_des_local[3], q_lower[4];
    quat_conj(q_upper, q_u_inv);
    ecs_quat_rotate_vec3(q_u_inv, l_des, l_des_local);
    quat_from_two_unit_vecs(l_dir, l_des_local, q_lower);

    memcpy(s_hs.user_rot[upper_bone], q_upper, sizeof q_upper);
    memcpy(s_hs.user_rot[lower_bone], q_lower, sizeof q_lower);
}

static void get_ecs_parent_offset(uint32_t b, const float chest_rot[4], float out_pos[3]) {
    const HumanBoneBind *bb = human_sdf_bind_bones();
    if (b == HBONE_TORSO) {
        out_pos[0] = 0.0f;
        out_pos[1] = 0.0f;
        out_pos[2] = k_plinth_top_z + bb[HBONE_TORSO].root_pos[2];
    } else if (is_chest_child(b)) {
        // Head & Shoulders ride seamlessly on top of the breathing upper thorax (HBONE_CHEST)
        float rot_off[3];
        ecs_quat_rotate_vec3(chest_rot, bb[b].local_pos, rot_off);
        out_pos[0] = bb[HBONE_CHEST].local_pos[0] + rot_off[0];
        out_pos[1] = bb[HBONE_CHEST].local_pos[1] + rot_off[1];
        out_pos[2] = bb[HBONE_CHEST].local_pos[2] + rot_off[2];
    } else if (b == HBONE_THIGH_L || b == HBONE_THIGH_R) {
        out_pos[0] = bb[b].root_pos[0] - bb[HBONE_TORSO].root_pos[0];
        out_pos[1] = bb[b].root_pos[1] - bb[HBONE_TORSO].root_pos[1];
        out_pos[2] = bb[b].root_pos[2] - bb[HBONE_TORSO].root_pos[2];
    } else {
        out_pos[0] = bb[b].local_pos[0];
        out_pos[1] = bb[b].local_pos[1];
        out_pos[2] = bb[b].local_pos[2];
    }
}

bool human_stream_advance_skeleton(uint32_t time_ms) {
    if (!s_hs.active || !s_hs.entities_bound) {
        return false;
    }
    EcsWorld *ecs = world_ecs();
    const HumanBoneBind *bb = human_sdf_bind_bones();

    // 1. Advance smooth living breathing & contrapposto sway phase
    bool changed = false;
    if (s_hs.living_motion) {
        if (!s_hs.have_anim_time) {
            s_hs.last_time_ms   = time_ms;
            s_hs.have_anim_time = true;
        } else {
            uint32_t dt_ms = time_ms - s_hs.last_time_ms;
            if (dt_ms > 100u) dt_ms = 100u;
            s_hs.last_time_ms = time_ms;
            s_hs.anim_phase_s += (float)dt_ms * 0.001f;
        }
        changed = true;
    } else {
        s_hs.have_anim_time = false;
    }

    // 2. Detect user gizmo manipulation (Move -> Connected 2-Bone IK / Aim; Rotate -> Pose Lock)
    float inv_prev_chest[4];
    quat_conj(s_hs.last_chest_rot, inv_prev_chest);

    for (uint32_t b = 1u; b < SOFT_PART_COUNT; ++b) {
        EcsTrs trs = {0};
        if (!ecs_get_local_trs(ecs, s_hs.part_ents[b], &trs)) {
            continue;
        }
        const float dx = trs.pos[0] - s_hs.last_ecs_pos[b][0];
        const float dy = trs.pos[1] - s_hs.last_ecs_pos[b][1];
        const float dz = trs.pos[2] - s_hs.last_ecs_pos[b][2];
        const float dp2 = dx * dx + dy * dy + dz * dz;

        if (dp2 > 0.01f) {
            // User dragged a child limb with W (Move)! Never detach the body part:
            // solve exact connected 2-Bone IK (arms/legs) or smooth socket aim-swing!
            const bool is_lower_arm = (b == HBONE_FOREARM_L || b == HBONE_FOREARM_R);
            const bool is_lower_leg = (b == HBONE_SHIN_L    || b == HBONE_SHIN_R);
            if (is_lower_arm || is_lower_leg) {
                const uint32_t upper = (b == HBONE_FOREARM_L) ? HBONE_UPPER_ARM_L
                                     : (b == HBONE_FOREARM_R) ? HBONE_UPPER_ARM_R
                                     : (b == HBONE_SHIN_L)    ? HBONE_THIGH_L
                                                              : HBONE_THIGH_R;
                // Compute exact current hand/foot position + drag delta in upper's parent frame
                const float l_rest[3] = {
                    bb[b].seg_end[0] - bb[b].root_pos[0],
                    bb[b].seg_end[1] - bb[b].root_pos[1],
                    bb[b].seg_end[2] - bb[b].root_pos[2],
                };
                float cur_lower[3];
                ecs_quat_rotate_vec3(s_hs.last_ecs_rot[b], l_rest, cur_lower);
                const float drag_end[3] = {
                    trs.pos[0] + cur_lower[0],
                    trs.pos[1] + cur_lower[1],
                    trs.pos[2] + cur_lower[2],
                };
                float upper_rel[4];
                if (is_chest_child(upper)) {
                    ecs_quat_mul(inv_prev_chest, s_hs.last_ecs_rot[upper], upper_rel);
                } else {
                    memcpy(upper_rel, s_hs.last_ecs_rot[upper], sizeof upper_rel);
                }
                float target_in_parent[3];
                ecs_quat_rotate_vec3(upper_rel, drag_end, target_in_parent);
                // Anatomical pole vectors: elbows bend backward (+Y), knees bend forward (-Y)
                const float pole[3] = {
                    is_lower_arm ? (b == HBONE_FOREARM_L ? -0.25f : 0.25f)
                                 : (b == HBONE_SHIN_L    ? -0.10f : 0.10f),
                    is_lower_arm ?  0.95f : -0.98f,
                    is_lower_arm ? -0.15f :  0.10f,
                };
                solve_two_bone_limb_ik(upper, b, target_in_parent, pole);
            } else {
                // Upper arm / thigh / head dragged: convert translation delta into smooth joint swing
                float rest_dir[3] = {
                    bb[b].seg_end[0] - bb[b].root_pos[0],
                    bb[b].seg_end[1] - bb[b].root_pos[1],
                    bb[b].seg_end[2] - bb[b].root_pos[2],
                };
                float rl = sqrtf(rest_dir[0]*rest_dir[0] + rest_dir[1]*rest_dir[1] + rest_dir[2]*rest_dir[2]);
                if (rl > 1.0f) {
                    float d_parent[3] = { dx, dy, dz };
                    if (is_chest_child(b)) {
                        ecs_quat_rotate_vec3(inv_prev_chest, (const float[3]){ dx, dy, dz }, d_parent);
                    }
                    float cur_end[3];
                    ecs_quat_rotate_vec3(s_hs.user_rot[b], rest_dir, cur_end);
                    float tgt[3] = { cur_end[0] + d_parent[0] * 1.4f,
                                     cur_end[1] + d_parent[1] * 1.4f,
                                     cur_end[2] + d_parent[2] * 1.4f };
                    float tl = sqrtf(tgt[0]*tgt[0] + tgt[1]*tgt[1] + tgt[2]*tgt[2]);
                    if (tl > 1.0f) {
                        const float rd_u[3] = { rest_dir[0] / rl, rest_dir[1] / rl, rest_dir[2] / rl };
                        const float td_u[3] = { tgt[0] / tl, tgt[1] / tl, tgt[2] / tl };
                        quat_from_two_unit_vecs(rd_u, td_u, s_hs.user_rot[b]);
                    }
                }
            }
            changed = true;
        } else {
            // Check if user manually rotated this joint via U (Rotate)
            const float qdot = fabsf(trs.rot[0] * s_hs.last_ecs_rot[b][0] +
                                     trs.rot[1] * s_hs.last_ecs_rot[b][1] +
                                     trs.rot[2] * s_hs.last_ecs_rot[b][2] +
                                     trs.rot[3] * s_hs.last_ecs_rot[b][3]);
            if (qdot < 0.99995f) {
                float base_q[4];
                if (is_chest_child(b)) {
                    ecs_quat_mul(inv_prev_chest, trs.rot, base_q);
                } else {
                    memcpy(base_q, trs.rot, sizeof base_q);
                }
                float inv_anim[4];
                quat_conj(s_hs.last_anim_rot[b], inv_anim);
                ecs_quat_mul(base_q, inv_anim, s_hs.user_rot[b]);
                ecs_quat_norm(s_hs.user_rot[b]);
                changed = true;
            }
        }
    }

    // Also allow Figure_Torso (root) manual rotation to persist cleanly
    {
        EcsTrs trs = {0};
        if (ecs_get_local_trs(ecs, s_hs.part_ents[HBONE_TORSO], &trs)) {
            const float qdot = fabsf(trs.rot[0] * s_hs.last_ecs_rot[HBONE_TORSO][0] +
                                     trs.rot[1] * s_hs.last_ecs_rot[HBONE_TORSO][1] +
                                     trs.rot[2] * s_hs.last_ecs_rot[HBONE_TORSO][2] +
                                     trs.rot[3] * s_hs.last_ecs_rot[HBONE_TORSO][3]);
            if (qdot < 0.99995f) {
                float inv_anim[4];
                quat_conj(s_hs.last_anim_rot[HBONE_TORSO], inv_anim);
                ecs_quat_mul(trs.rot, inv_anim, s_hs.user_rot[HBONE_TORSO]);
                ecs_quat_norm(s_hs.user_rot[HBONE_TORSO]);
                changed = true;
            }
        }
    }

    // 3. Compute graceful organic breathing, contrapposto weight sway, head glance & arm poise
    const float t      = s_hs.anim_phase_s;
    const float breath = s_hs.living_motion ? sinf(t * 1.65f) : 0.0f; // Calm ~16 breaths/min
    const float sway   = s_hs.living_motion ? sinf(t * 1.05f) : 0.0f;
    const float glance = s_hs.living_motion ? sinf(t * 0.72f + 0.6f) : 0.0f;
    const float poise  = s_hs.living_motion ? sinf(t * 1.25f - 0.8f) : 0.0f;

    quat_euler_xyz(breath * 0.9f, sway * 1.6f, sway * 2.2f, s_hs.last_anim_rot[HBONE_TORSO]);
    quat_euler_xyz(breath * 2.6f, -sway * 1.2f, sway * 3.0f, s_hs.chest_anim_rot);
    quat_euler_xyz(-1.5f + breath * 1.4f, glance * 2.8f, glance * 9.5f, s_hs.last_anim_rot[HBONE_HEAD]);
    quat_euler_xyz(-2.0f - breath * 1.6f + poise * 2.5f,  2.2f + breath * 1.8f,  poise * 2.0f, s_hs.last_anim_rot[HBONE_UPPER_ARM_L]);
    quat_euler_xyz(-9.0f + poise * 5.0f, -1.5f, 0.0f, s_hs.last_anim_rot[HBONE_FOREARM_L]);
    quat_euler_xyz(-4.0f - breath * 1.6f - poise * 3.0f, -2.2f - breath * 1.8f, -poise * 2.0f, s_hs.last_anim_rot[HBONE_UPPER_ARM_R]);
    quat_euler_xyz(-14.0f - poise * 6.0f, 2.0f, 0.0f, s_hs.last_anim_rot[HBONE_FOREARM_R]);
    quat_euler_xyz(-1.5f + sway * 1.4f, -sway * 1.4f,  1.2f, s_hs.last_anim_rot[HBONE_THIGH_L]);
    quat_euler_xyz( 2.8f - sway * 2.2f,  0.0f,         0.0f, s_hs.last_anim_rot[HBONE_SHIN_L]);
    quat_euler_xyz( 1.0f - sway * 1.2f, -sway * 1.4f, -1.2f, s_hs.last_anim_rot[HBONE_THIGH_R]);
    quat_euler_xyz(-0.5f + sway * 1.8f,  0.0f,         0.0f, s_hs.last_anim_rot[HBONE_SHIN_R]);

    // 4. Write connected poses back to ECS (child positions strictly locked to anatomical sockets!)
    for (uint32_t b = 0u; b < SOFT_PART_COUNT; ++b) {
        float q_rel[4], final_q[4];
        ecs_quat_mul(s_hs.user_rot[b], s_hs.last_anim_rot[b], q_rel);
        if (is_chest_child(b)) {
            ecs_quat_mul(s_hs.chest_anim_rot, q_rel, final_q);
        } else {
            memcpy(final_q, q_rel, sizeof final_q);
        }
        ecs_quat_norm(final_q);
        ecs_set_local_rot(ecs, s_hs.part_ents[b], final_q);
        memcpy(s_hs.last_ecs_rot[b], final_q, sizeof final_q);

        if (b >= 1u) {
            float sock[3];
            get_ecs_parent_offset(b, s_hs.chest_anim_rot, sock);
            ecs_set_local_pos(ecs, s_hs.part_ents[b], sock[0], sock[1], sock[2]);
            memcpy(s_hs.last_ecs_pos[b], sock, sizeof sock);
        } else {
            EcsTrs trs = {0};
            if (ecs_get_local_trs(ecs, s_hs.part_ents[b], &trs)) {
                memcpy(s_hs.last_ecs_pos[b], trs.pos, sizeof trs.pos);
            }
        }
    }
    memcpy(s_hs.last_chest_rot, s_hs.chest_anim_rot, sizeof s_hs.last_chest_rot);

    ecs_propagate_transforms(ecs);
    return changed;
}

static void update_gpu_skin_palette(void) {
    EcsWorld *ecs = world_ecs();
    const HumanBoneBind *bb = human_sdf_bind_bones();

    compute_plinth_root_matrix(s_hs.root_world_m);
    s_hs.have_root_m = true;

    float inv_root[12];
    if (!ecs_mat3x4_invert(s_hs.root_world_m, inv_root)) {
        for (uint32_t b = 0u; b < HBONE_COUNT; ++b) {
            mat3x4_ident(s_hs.bone_skin_m[b]);
        }
        return;
    }

    // Bones 0..9 directly from live ECS hierarchy; Bone 10 (Chest) = Torso * chest_anim_rot
    float live_in_root[HBONE_COUNT][12];
    for (uint32_t b = 0u; b < SOFT_PART_COUNT; ++b) {
        float wm[12];
        if (ecs_get_world_matrix(ecs, s_hs.part_ents[b], wm)) {
            mat3x4_mul(inv_root, wm, live_in_root[b]);
        } else {
            mat3x4_ident(live_in_root[b]);
            live_in_root[b][3]  = bb[b].root_pos[0];
            live_in_root[b][7]  = bb[b].root_pos[1];
            live_in_root[b][11] = bb[b].root_pos[2];
        }
    }

    // Bone 10 (Upper Chest / Thorax): child of Pelvis/Torso with smooth breathing expansion
    {
        float chest_local[12];
        mat3x4_from_pos_quat(bb[HBONE_CHEST].local_pos, s_hs.chest_anim_rot, chest_local);
        mat3x4_mul(live_in_root[HBONE_TORSO], chest_local, live_in_root[HBONE_CHEST]);
    }

    for (uint32_t b = 0u; b < HBONE_COUNT; ++b) {
        float inv_bind[12];
        mat3x4_ident(inv_bind);
        inv_bind[3]  = -bb[b].root_pos[0];
        inv_bind[7]  = -bb[b].root_pos[1];
        inv_bind[11] = -bb[b].root_pos[2];
        mat3x4_mul(live_in_root[b], inv_bind, s_hs.bone_skin_m[b]);
    }
}

// ---------------------------------------------------------------------------
// Offline .hpack Spatial Surface Nets Archive Synthesis (Cached on SSD)
// ---------------------------------------------------------------------------

static bool write_all_fd(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0u;
    while (done < len) {
        ssize_t n = write(fd, p + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += (size_t)n;
    }
    return true;
}

static bool pread_all_fd(int fd, void *buf, size_t len, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0u;
    while (done < len) {
        ssize_t n = pread(fd, p + done, len - done, (off_t)(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += (size_t)n;
    }
    return true;
}

static void resolve_archive_path(char out_path[512]) {
    const char *xdg = getenv("XDG_CACHE_HOME");
    if (xdg != nullptr && xdg[0] != '\0') {
        char dir[448];
        (void)snprintf(dir, sizeof dir, "%s/engine", xdg);
        (void)mkdir(xdg, 0755);
        (void)mkdir(dir, 0755);
        struct stat st;
        if (stat(dir, &st) == 0 && S_ISDIR(st.st_mode)) {
            (void)snprintf(out_path, 512u, "%s/human_anatomy_v4.hpack", dir);
            return;
        }
    }
    const char *home = getenv("HOME");
    if (home != nullptr && home[0] != '\0') {
        char cdir[400];
        char dir[448];
        (void)snprintf(cdir, sizeof cdir, "%s/.cache", home);
        (void)snprintf(dir, sizeof dir, "%s/engine", cdir);
        (void)mkdir(cdir, 0755);
        (void)mkdir(dir, 0755);
        struct stat st;
        if (stat(dir, &st) == 0 && S_ISDIR(st.st_mode)) {
            (void)snprintf(out_path, 512u, "%s/human_anatomy_v4.hpack", dir);
            return;
        }
    }
    (void)snprintf(out_path, 512u, "/tmp/engine_human_anatomy_v4.hpack");
}

static bool write_padded_payload(int fd, const SceneMeshletBuild *b,
                                 uint64_t *io_cursor, uint32_t *out_bytes,
                                 uint32_t *out_checksum) {
    const uint32_t ml_b = b->meshlet_count  * (uint32_t)sizeof(SceneMeshlet);
    const uint32_t vx_b = b->vertex_count   * (uint32_t)sizeof(ScenePackedVertex);
    const uint32_t tr_b = b->triangle_count * (uint32_t)sizeof(uint32_t);
    const uint32_t raw  = ml_b + vx_b + tr_b;
    const size_t   pad  = align_up_64(raw) - (size_t)raw;

    uint8_t *pack = malloc(raw);
    if (pack == nullptr) {
        return false;
    }
    memcpy(pack, b->meshlets, ml_b);
    memcpy(pack + ml_b, b->vertices, vx_b);
    memcpy(pack + ml_b + vx_b, b->triangles, tr_b);
    const uint32_t csum = hpack_fnv1a_32(pack, raw);

    bool ok = write_all_fd(fd, pack, raw);
    free(pack);
    if (!ok) {
        return false;
    }
    if (pad > 0u) {
        static const uint8_t zeros[64] = {0};
        if (!write_all_fd(fd, zeros, pad)) {
            return false;
        }
    }
    *io_cursor += (uint64_t)raw + (uint64_t)pad;
    if (out_bytes != nullptr) *out_bytes = raw;
    if (out_checksum != nullptr) *out_checksum = csum;
    return true;
}

static bool synthesize_archive_file(const char *path) {
    char tmp_path[560];
    (void)snprintf(tmp_path, sizeof tmp_path, "%s.tmp.%ld", path, (long)getpid());
    int fd = open(tmp_path, O_CREAT | O_TRUNC | O_WRONLY | O_CLOEXEC, 0644);
    if (fd < 0) {
        return false;
    }

    HpackHeader     hdr = {0};
    HpackPatchEntry toc[K_HPACK_MAX_PATCHES];
    memset(toc, 0, sizeof toc);

    // Reserve header + max TOC space up front so payloads write sequentially
    const uint64_t data_start = (uint64_t)sizeof(HpackHeader) +
                                (uint64_t)sizeof(HpackPatchEntry) * K_HPACK_MAX_PATCHES;
    if (!write_all_fd(fd, &hdr, sizeof hdr) || !write_all_fd(fd, toc, sizeof toc)) {
        close(fd);
        (void)unlink(tmp_path);
        return false;
    }

    uint64_t cursor       = data_start;
    uint64_t total_lod0_t = 0ull;
    uint64_t total_lod2_t = 0ull;
    uint32_t max_ml       = 0u;
    uint32_t max_vx       = 0u;
    uint32_t max_tr       = 0u;
    uint32_t max_bytes    = 0u;
    uint32_t p_out        = 0u;

    for (uint32_t bz = 0u; bz < k_blk_nz && p_out < K_HPACK_MAX_PATCHES; ++bz) {
        for (uint32_t by = 0u; by < k_blk_ny && p_out < K_HPACK_MAX_PATCHES; ++by) {
            for (uint32_t bx = 0u; bx < k_blk_nx && p_out < K_HPACK_MAX_PATCHES; ++bx) {
                const int32_t lx0 = (int32_t)(bx * k_lod0_cells_x);
                const int32_t lx1 = lx0 + (int32_t)k_lod0_cells_x;
                const int32_t ly0 = (int32_t)(by * k_lod0_cells_y);
                const int32_t ly1 = ly0 + (int32_t)k_lod0_cells_y;
                const int32_t lz0 = (int32_t)(bz * k_lod0_cells_z);
                const int32_t lz1 = lz0 + (int32_t)k_lod0_cells_z;

                SceneMeshletBuild lod0 = {0};
                uint32_t p0_part = SOFT_PART_TORSO, p0_flags = 0u;
                if (human_sdf_extract_chunk(k_grid_origin, k_lod0_step,
                                            lx0, lx1, ly0, ly1, lz0, lz1,
                                            0.65f, &p0_part, &p0_flags, &lod0) != 0) {
                    scene_meshlet_build_free(&lod0);
                    close(fd);
                    (void)unlink(tmp_path);
                    return false;
                }
                if (lod0.meshlet_count == 0u) {
                    scene_meshlet_build_free(&lod0);
                    continue;
                }

                SceneMeshletBuild lod2 = {0};
                uint32_t p2_part = p0_part, p2_flags = p0_flags;
                if (human_sdf_extract_chunk(k_grid_origin, k_lod2_step,
                                            lx0 * (int32_t)k_lod2_mult, lx1 * (int32_t)k_lod2_mult,
                                            ly0 * (int32_t)k_lod2_mult, ly1 * (int32_t)k_lod2_mult,
                                            lz0 * (int32_t)k_lod2_mult, lz1 * (int32_t)k_lod2_mult,
                                            0.0f, &p2_part, &p2_flags, &lod2) != 0) {
                    scene_meshlet_build_free(&lod0);
                    scene_meshlet_build_free(&lod2);
                    close(fd);
                    (void)unlink(tmp_path);
                    return false;
                }
                if (lod2.meshlet_count == 0u) {
                    scene_meshlet_build_free(&lod0);
                    scene_meshlet_build_free(&lod2);
                    continue;
                }

                HpackPatchEntry *e = &toc[p_out];
                e->patch_id     = p_out;
                e->part_id      = p2_part;
                e->region_flags = p2_flags;
                hpack_compute_patch_bounds(&lod2, e->center, &e->radius, e->cone_axis, &e->cone_cos_cutoff);

                e->lod0_offset   = cursor;
                e->lod0_meshlets = lod0.meshlet_count;
                e->lod0_verts    = lod0.vertex_count;
                e->lod0_tris     = lod0.triangle_count;
                bool ok = write_padded_payload(fd, &lod0, &cursor, &e->lod0_bytes, nullptr);

                e->lod2_offset   = cursor;
                e->lod2_meshlets = lod2.meshlet_count;
                e->lod2_verts    = lod2.vertex_count;
                e->lod2_tris     = lod2.triangle_count;
                if (ok) {
                    ok = write_padded_payload(fd, &lod2, &cursor, &e->lod2_bytes, &e->lod2_checksum);
                }

                total_lod0_t += lod0.triangle_count;
                total_lod2_t += lod2.triangle_count;
                if (lod2.meshlet_count > max_ml)    max_ml    = lod2.meshlet_count;
                if (lod2.vertex_count  > max_vx)    max_vx    = lod2.vertex_count;
                if (lod2.triangle_count > max_tr)   max_tr    = lod2.triangle_count;
                if (e->lod2_bytes      > max_bytes) max_bytes = e->lod2_bytes;

                scene_meshlet_build_free(&lod0);
                scene_meshlet_build_free(&lod2);
                if (!ok) {
                    close(fd);
                    (void)unlink(tmp_path);
                    return false;
                }
                p_out++;
            }
        }
    }

    if (p_out == 0u) {
        close(fd);
        (void)unlink(tmp_path);
        return false;
    }

    hdr = (HpackHeader){
        .magic                  = K_HPACK_MAGIC,
        .version                = K_HPACK_VERSION,
        .patch_count            = p_out,
        .part_count             = SOFT_PART_COUNT,
        .max_lod2_meshlets      = max_ml,
        .max_lod2_verts         = max_vx,
        .max_lod2_tris          = max_tr,
        .max_lod2_payload_bytes = max_bytes,
        .total_lod0_tris        = total_lod0_t,
        .total_lod2_tris        = total_lod2_t,
        .file_bytes             = cursor,
        .toc_offset             = sizeof(HpackHeader),
        .content_hash           = recipe_hash(),
    };

    const size_t toc_bytes = (size_t)p_out * sizeof(HpackPatchEntry);
    bool ok = (pwrite(fd, &hdr, sizeof hdr, 0) == (ssize_t)sizeof hdr) &&
              (pwrite(fd, toc, toc_bytes, (off_t)sizeof hdr) == (ssize_t)toc_bytes);
    if (close(fd) != 0) {
        ok = false;
    }
    if (!ok || rename(tmp_path, path) != 0) {
        (void)unlink(tmp_path);
        return false;
    }
    (void)malloc_trim(0u);
    return true;
}

static int open_verified_archive(const char *path, HpackHeader *out_hdr,
                                 HpackPatchEntry out_toc[K_HPACK_MAX_PATCHES]) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)(sizeof(HpackHeader) + sizeof(HpackPatchEntry))) {
        close(fd);
        return -1;
    }
    if (!pread_all_fd(fd, out_hdr, sizeof(*out_hdr), 0ull) ||
        !hpack_validate_header(out_hdr, recipe_hash(), (uint64_t)st.st_size)) {
        close(fd);
        return -1;
    }
    const size_t toc_bytes = (size_t)out_hdr->patch_count * sizeof(HpackPatchEntry);
    if (!pread_all_fd(fd, out_toc, toc_bytes, out_hdr->toc_offset)) {
        close(fd);
        return -1;
    }
    return fd;
}

// ---------------------------------------------------------------------------
// Timeline-Guarded LRU Upload & Async io_uring Pager
// ---------------------------------------------------------------------------

static bool slot_retired_cb(uint32_t mesh_id, void *user) {
    (void)user;
    return scene_stream_slot_retired(mesh_id);
}

static bool commit_ready_request(uint32_t ridx) {
    HumanIoReq *req = &s_hs.io_reqs[ridx];
    if (req->state != HIO_READY || req->buf == nullptr || req->patch_id >= s_hs.patch_count) {
        return false;
    }
    const uint32_t pid = req->patch_id;
    if (s_hs.desired_mask != 0ull && (s_hs.desired_mask & (1ull << pid)) == 0ull) {
        req->state = HIO_IDLE;
        return false;
    }
    if (scene_stream_cache_find(&s_hs.cache, pid) >= 0) {
        req->state = HIO_IDLE;
        return false;
    }

    int slot = scene_stream_cache_acquire_retired(&s_hs.cache, slot_retired_cb, nullptr);
    if (slot < 0) {
        return false;
    }

    const HpackPatchEntry *e    = &s_hs.patches[pid];
    const uint32_t         ml_b = e->lod2_meshlets * (uint32_t)sizeof(SceneMeshlet);
    const uint32_t         vx_b = e->lod2_verts    * (uint32_t)sizeof(ScenePackedVertex);
    const SceneMeshlet      *ml = (const SceneMeshlet *)req->buf;
    const ScenePackedVertex *vx = (const ScenePackedVertex *)(req->buf + ml_b);
    const uint32_t          *tr = (const uint32_t *)(req->buf + ml_b + vx_b);

    const uint32_t mesh_id = s_hs.slot_mesh_ids[slot];
    const int rc = scene_upload_stream_slot(mesh_id, ml, e->lod2_meshlets,
                                            vx, e->lod2_verts, tr, e->lod2_tris);
    if (rc == -2) {
        return false;
    }
    req->state = HIO_IDLE;
    if (rc != 0) {
        return false;
    }
    scene_stream_cache_bind(&s_hs.cache, (uint32_t)slot, pid);
    return true;
}

static bool patch_is_inflight_or_ready(uint32_t pid) {
    for (uint32_t r = 0u; r < k_human_io_slots; ++r) {
        if (s_hs.io_reqs[r].state != HIO_IDLE && s_hs.io_reqs[r].patch_id == pid) {
            return true;
        }
    }
    return false;
}

static void submit_async_patch_reads(const uint32_t *wanted_ids, uint32_t wanted_cnt) {
    RingContext *ring = ring_get_context();
    if (ring == nullptr || !ring->is_initialized || s_hs.fd < 0) {
        return;
    }
    if (!s_hs.fd_fixed_registered) {
        if (ring_update_file(ring, ENG_HSTREAM_FD_SLOT, s_hs.fd) == 0) {
            s_hs.fd_fixed_registered = true;
        }
    }

    uint32_t queued = 0u;
    for (uint32_t i = 0u; i < wanted_cnt; ++i) {
        const uint32_t pid = wanted_ids[i];
        if (pid >= s_hs.patch_count) {
            continue;
        }
        if (scene_stream_cache_find(&s_hs.cache, pid) >= 0 || patch_is_inflight_or_ready(pid)) {
            continue;
        }
        int free_r = -1;
        for (uint32_t r = 0u; r < k_human_io_slots; ++r) {
            if (s_hs.io_reqs[r].state == HIO_IDLE && s_hs.io_reqs[r].buf != nullptr) {
                free_r = (int)r;
                break;
            }
        }
        if (free_r < 0) {
            break;
        }

        const HpackPatchEntry *e = &s_hs.patches[pid];
        if (e->lod2_bytes == 0u || (size_t)e->lod2_bytes > s_hs.io_buf_cap) {
            continue;
        }
        struct io_uring_sqe *sqe = ring_sqe(ring);
        if (sqe == nullptr) {
            break;
        }

        HumanIoReq *req     = &s_hs.io_reqs[free_r];
        req->state          = HIO_INFLIGHT;
        req->patch_id       = pid;
        req->expected_bytes = e->lod2_bytes;
        req->got_bytes      = 0u;

        sqe->opcode    = IORING_OP_READ;
        sqe->flags     = s_hs.fd_fixed_registered ? IOSQE_FIXED_FILE : 0u;
        sqe->fd        = s_hs.fd_fixed_registered ? (int)ENG_HSTREAM_FD_SLOT : s_hs.fd;
        sqe->addr      = (uint64_t)(uintptr_t)req->buf;
        sqe->len       = e->lod2_bytes;
        sqe->off       = e->lod2_offset;
        sqe->buf_index = 0u;
        sqe->user_data = ENG_UD_HSTREAM_BASE + (uint64_t)free_r;
        queued++;
    }

    if (queued > 0u) {
        unsigned to_submit = ring_submit(ring);
        if (to_submit > 0u) {
            (void)ring_enter(ring, to_submit, 0u, -1);
        }
    }
}

bool human_stream_on_cqe(const struct io_uring_cqe *cqe) {
    if (cqe == nullptr || !ring_ud_is_hstream(cqe->user_data)) {
        return false;
    }
    const uint32_t ridx = (uint32_t)(cqe->user_data - ENG_UD_HSTREAM_BASE);
    if (ridx >= k_human_io_slots) {
        return false;
    }
    HumanIoReq *req = &s_hs.io_reqs[ridx];
    if (req->state != HIO_INFLIGHT) {
        return false;
    }
    if (!s_hs.active || req->patch_id >= s_hs.patch_count || req->buf == nullptr || cqe->res <= 0) {
        req->state = HIO_IDLE;
        return false;
    }

    const HpackPatchEntry *e = &s_hs.patches[req->patch_id];
    uint32_t got = (uint32_t)cqe->res;
    if (got > req->expected_bytes) {
        got = req->expected_bytes;
    }
    if (got < req->expected_bytes && s_hs.fd >= 0) {
        if (!pread_all_fd(s_hs.fd, req->buf + got, req->expected_bytes - got,
                          e->lod2_offset + (uint64_t)got)) {
            req->state = HIO_IDLE;
            return false;
        }
        got = req->expected_bytes;
    }
    if (hpack_fnv1a_32(req->buf, got) != e->lod2_checksum) {
        req->state = HIO_IDLE;
        return false;
    }

    req->got_bytes = got;
    req->state     = HIO_READY;
    s_hs.uring_reads_total++;
    s_hs.bytes_streamed_total += got;
    (void)commit_ready_request(ridx);
    return true;
}

// ---------------------------------------------------------------------------
// Public Lifecycle, Connected Skeleton & Per-Frame Streaming Submission
// ---------------------------------------------------------------------------

static void drain_inflight_on_reset(void) {
    RingContext    *ring = ring_get_context();
    WaylandContext *wl   = wayland_get_context();

    if (wl != nullptr && wl->noted_hstream_mask != 0u) {
        uint8_t mask = wl->noted_hstream_mask;
        wl->noted_hstream_mask = 0u;
        while (mask != 0u) {
            uint32_t bit = (uint32_t)__builtin_ctz((unsigned)mask);
            mask &= (uint8_t)(mask - 1u);
            if (bit < k_human_io_slots && s_hs.io_reqs[bit].state == HIO_INFLIGHT) {
                s_hs.io_reqs[bit].state = HIO_IDLE;
            }
            wl->noted_hstream_res[bit] = 0;
        }
    }

    uint32_t pending = 0u;
    for (uint32_t r = 0u; r < k_human_io_slots; ++r) {
        if (s_hs.io_reqs[r].state == HIO_INFLIGHT) {
            pending++;
            if (ring != nullptr && ring->is_initialized) {
                struct io_uring_sqe *sqe = ring_sqe(ring);
                if (sqe != nullptr) {
                    sqe->opcode    = IORING_OP_ASYNC_CANCEL;
                    sqe->addr      = ENG_UD_HSTREAM_BASE + (uint64_t)r;
                    sqe->user_data = ENG_UD_HSTREAM_CANCEL;
                }
            }
        }
    }

    if (pending > 0u && ring != nullptr && ring->is_initialized) {
        unsigned sub = ring_submit(ring);
        if (sub > 0u) {
            (void)ring_enter(ring, sub, 0u, -1);
        }
        const uint64_t deadline = ring_mono_ns() + 250000000ull;
        while (pending > 0u && ring_mono_ns() < deadline) {
            struct io_uring_cqe cqe;
            bool got_any = false;
            while (ring_peek(ring, &cqe)) {
                got_any = true;
                if (ring_ud_is_hstream(cqe.user_data)) {
                    uint32_t idx = (uint32_t)(cqe.user_data - ENG_UD_HSTREAM_BASE);
                    if (idx < k_human_io_slots && s_hs.io_reqs[idx].state == HIO_INFLIGHT) {
                        s_hs.io_reqs[idx].state = HIO_IDLE;
                        if (pending > 0u) pending--;
                    }
                } else if (cqe.user_data == ENG_UD_HSTREAM_CANCEL) {
                } else if (wl != nullptr) {
                    wayland_on_cqe(wl, &cqe);
                }
            }
            if (pending == 0u) break;
            if (!got_any) {
                unsigned s2 = ring_submit(ring);
                int rc = ring_enter(ring, s2, 1u, 50);
                if (rc < 0 && rc != -ETIME && rc != -EINTR) break;
            }
        }
    }
}

void human_stream_reset(void) {
    if (!s_hs.active && s_hs.fd < 0 && s_hs.io_reqs[0].buf == nullptr) {
        return;
    }
    s_hs.active = false;
    drain_inflight_on_reset();

    RingContext *ring = ring_get_context();
    if (s_hs.fd_fixed_registered && ring != nullptr && ring->is_initialized) {
        (void)ring_update_file(ring, ENG_HSTREAM_FD_SLOT, -1);
    }
    if (s_hs.fd >= 0) {
        close(s_hs.fd);
    }
    for (uint32_t r = 0u; r < k_human_io_slots; ++r) {
        free(s_hs.io_reqs[r].buf);
    }
    memset(&s_hs, 0, sizeof s_hs);
    s_hs.fd = -1;
    (void)malloc_trim(0u);
}

static void init_tight_part_bounds(void) {
    // Tight local anatomical bounding boxes (relative to each ECS joint pivot)
    // for accurate ray picking and tight non-bloated GI ellipsoids!
    const float mins[SOFT_PART_COUNT][3] = {
        [SOFT_PART_TORSO]       = { -24.0f, -15.5f, -12.0f },
        [SOFT_PART_HEAD]        = { -14.5f, -17.5f,  -4.0f },
        [SOFT_PART_UPPER_ARM_L] = { -22.0f, -10.5f, -52.0f },
        [SOFT_PART_FOREARM_L]   = { -15.0f, -11.0f, -66.0f },
        [SOFT_PART_UPPER_ARM_R] = {  -8.0f, -10.5f, -52.0f },
        [SOFT_PART_FOREARM_R]   = {  -8.0f, -11.0f, -66.0f },
        [SOFT_PART_THIGH_L]     = { -13.0f, -13.0f, -74.0f },
        [SOFT_PART_SHIN_L]      = { -10.5f, -24.0f, -78.0f },
        [SOFT_PART_THIGH_R]     = { -13.0f, -13.0f, -74.0f },
        [SOFT_PART_SHIN_R]      = { -10.5f, -24.0f, -78.0f },
    };
    const float maxs[SOFT_PART_COUNT][3] = {
        [SOFT_PART_TORSO]       = {  24.0f,  17.5f,  96.0f },
        [SOFT_PART_HEAD]        = {  14.5f,  17.0f,  49.0f },
        [SOFT_PART_UPPER_ARM_L] = {   8.0f,  11.5f,   8.0f },
        [SOFT_PART_FOREARM_L]   = {   8.0f,  10.0f,   6.0f },
        [SOFT_PART_UPPER_ARM_R] = {  22.0f,  11.5f,   8.0f },
        [SOFT_PART_FOREARM_R]   = {  15.0f,  10.0f,   6.0f },
        [SOFT_PART_THIGH_L]     = {  13.0f,  13.5f,   6.0f },
        [SOFT_PART_SHIN_L]      = {  10.5f,  12.5f,   6.0f },
        [SOFT_PART_THIGH_R]     = {  13.0f,  13.5f,   6.0f },
        [SOFT_PART_SHIN_R]      = {  10.5f,  12.5f,   6.0f },
    };
    memcpy(s_hs.part_local_min, mins, sizeof mins);
    memcpy(s_hs.part_local_max, maxs, sizeof maxs);
}

bool human_stream_prepare(void) {
    human_stream_reset();
    resolve_archive_path(s_hs.archive_path);

    bool rebuilt = false;
    int fd = open_verified_archive(s_hs.archive_path, &s_hs.hdr, s_hs.patches);
    if (fd < 0) {
        if (!synthesize_archive_file(s_hs.archive_path)) {
            fprintf(stderr, "[HumanStream] Failed to synthesize %s\n", s_hs.archive_path);
            return false;
        }
        rebuilt = true;
        fd = open_verified_archive(s_hs.archive_path, &s_hs.hdr, s_hs.patches);
        if (fd < 0) {
            fprintf(stderr, "[HumanStream] Failed to reopen verified %s\n", s_hs.archive_path);
            return false;
        }
    }
    s_hs.fd          = fd;
    s_hs.patch_count = s_hs.hdr.patch_count;
    init_tight_part_bounds();

    uint32_t max_lod0_bytes = 0u;
    for (uint32_t i = 0u; i < s_hs.patch_count; ++i) {
        if (s_hs.patches[i].lod0_bytes > max_lod0_bytes) {
            max_lod0_bytes = s_hs.patches[i].lod0_bytes;
        }
    }
    uint8_t *lod0_tmp = aligned_alloc(64u, align_up_64(max_lod0_bytes));
    if (lod0_tmp == nullptr) {
        human_stream_reset();
        return false;
    }

    uint64_t lod0_bytes_sum = 0ull;
    for (uint32_t i = 0u; i < s_hs.patch_count; ++i) {
        const HpackPatchEntry *e = &s_hs.patches[i];
        if (!pread_all_fd(fd, lod0_tmp, e->lod0_bytes, e->lod0_offset)) {
            free(lod0_tmp);
            human_stream_reset();
            return false;
        }
        const uint32_t ml_b = e->lod0_meshlets * (uint32_t)sizeof(SceneMeshlet);
        const uint32_t vx_b = e->lod0_verts    * (uint32_t)sizeof(ScenePackedVertex);
        const SceneMeshlet      *ml = (const SceneMeshlet *)lod0_tmp;
        const ScenePackedVertex *vx = (const ScenePackedVertex *)(lod0_tmp + ml_b);
        const uint32_t          *tr = (const uint32_t *)(lod0_tmp + ml_b + vx_b);

        s_hs.lod0_mesh_ids[i] = scene_register_mesh_prebaked(
            ml, e->lod0_meshlets, vx, e->lod0_verts, tr, e->lod0_tris);
        if (s_hs.lod0_mesh_ids[i] == K_SCENE_INVALID_MESH) {
            free(lod0_tmp);
            human_stream_reset();
            return false;
        }
        lod0_bytes_sum += e->lod0_bytes;
    }
    free(lod0_tmp);
    s_hs.lod0_vram_bytes = lod0_bytes_sum;

    const uint32_t cap_ml = s_hs.hdr.max_lod2_meshlets;
    const uint32_t cap_vx = s_hs.hdr.max_lod2_verts;
    const uint32_t cap_tr = s_hs.hdr.max_lod2_tris;
    for (uint32_t s = 0u; s < k_human_lru_slots; ++s) {
        s_hs.slot_mesh_ids[s] = scene_alloc_stream_slot(cap_ml, cap_vx, cap_tr);
        if (s_hs.slot_mesh_ids[s] == K_SCENE_INVALID_MESH) {
            human_stream_reset();
            return false;
        }
    }
    scene_stream_cache_init(&s_hs.cache, k_human_lru_slots, s_hs.slot_mesh_ids);
    s_hs.cache_vram_bytes = (uint64_t)k_human_lru_slots *
                            (uint64_t)hpack_payload_bytes(cap_ml, cap_vx, cap_tr);

    s_hs.io_buf_cap = align_up_64(s_hs.hdr.max_lod2_payload_bytes);
    for (uint32_t r = 0u; r < k_human_io_slots; ++r) {
        s_hs.io_reqs[r].buf = aligned_alloc(64u, s_hs.io_buf_cap);
        if (s_hs.io_reqs[r].buf == nullptr) {
            human_stream_reset();
            return false;
        }
    }

    RingContext *ring = ring_get_context();
    if (ring != nullptr && ring->is_initialized &&
        ring_update_file(ring, ENG_HSTREAM_FD_SLOT, s_hs.fd) == 0) {
        s_hs.fd_fixed_registered = true;
    }

    for (uint32_t b = 0u; b < HBONE_COUNT; ++b) {
        mat3x4_ident(s_hs.bone_skin_m[b]);
    }
    s_hs.living_motion = true;
    s_hs.active        = true;

    printf("[HumanStream] %s %s (%u seamless SDF chunks, %llu LOD2 tris on disk, %.2f MiB archive | "
           "bounded %u-slot LRU = %.2f MiB VRAM + %.0f KiB LOD0, 11-bone GPU skinning + 2-Bone IK, io_uring=%s)\n",
           rebuilt ? "Baked" : "Mounted",
           s_hs.archive_path,
           s_hs.patch_count,
           (unsigned long long)s_hs.hdr.total_lod2_tris,
           (double)s_hs.hdr.file_bytes / (1024.0 * 1024.0),
           k_human_lru_slots,
           (double)s_hs.cache_vram_bytes / (1024.0 * 1024.0),
           (double)s_hs.lod0_vram_bytes / 1024.0,
           s_hs.fd_fixed_registered ? "fixed-fd" : "fd");
    fflush(stdout);
    return true;
}

void human_stream_bind_entities(EcsEntity plinth_ent, const EcsEntity part_ents[SOFT_PART_COUNT]) {
    if (!s_hs.active || part_ents == nullptr) {
        return;
    }
    s_hs.plinth_ent = plinth_ent;
    memcpy(s_hs.part_ents, part_ents, sizeof s_hs.part_ents);
    EcsWorld *ecs = world_ecs();
    for (uint32_t b = 0u; b < SOFT_PART_COUNT; ++b) {
        EcsTrs trs = {0};
        if (ecs_get_local_trs(ecs, part_ents[b], &trs)) {
            memcpy(s_hs.user_rot[b], trs.rot, sizeof trs.rot);
            memcpy(s_hs.last_ecs_rot[b], trs.rot, sizeof trs.rot);
            memcpy(s_hs.last_ecs_pos[b], trs.pos, sizeof trs.pos);
        } else {
            s_hs.user_rot[b][3] = s_hs.last_ecs_rot[b][3] = 1.0f;
        }
        s_hs.last_anim_rot[b][0] = s_hs.last_anim_rot[b][1] = s_hs.last_anim_rot[b][2] = 0.0f;
        s_hs.last_anim_rot[b][3] = 1.0f;
    }
    s_hs.chest_anim_rot[0] = s_hs.chest_anim_rot[1] = s_hs.chest_anim_rot[2] = 0.0f;
    s_hs.chest_anim_rot[3] = 1.0f;
    s_hs.last_chest_rot[0] = s_hs.last_chest_rot[1] = s_hs.last_chest_rot[2] = 0.0f;
    s_hs.last_chest_rot[3] = 1.0f;
    s_hs.entities_bound = true;
    update_gpu_skin_palette();
}

bool human_stream_active(void) {
    return s_hs.active && s_hs.entities_bound;
}

bool human_stream_toggle_living_motion(void) {
    if (!s_hs.active) {
        return false;
    }
    s_hs.living_motion  = !s_hs.living_motion;
    s_hs.have_anim_time = false;
    printf("[HumanStream] Connected figure living motion (breathing + sway) %s.\n",
           s_hs.living_motion ? "ON" : "OFF");
    fflush(stdout);
    return true;
}

bool human_stream_busy(void) {
    if (!s_hs.active) {
        return false;
    }
    if (s_hs.living_motion) {
        return true;
    }
    for (uint32_t r = 0u; r < k_human_io_slots; ++r) {
        if (s_hs.io_reqs[r].state == HIO_READY) {
            return true;
        }
    }
    return false;
}

bool human_stream_part_bounds(uint32_t part_idx, float out_min[3], float out_max[3]) {
    if (!s_hs.active || part_idx >= SOFT_PART_COUNT) {
        return false;
    }
    if (out_min != nullptr) memcpy(out_min, s_hs.part_local_min[part_idx], 3u * sizeof(float));
    if (out_max != nullptr) memcpy(out_max, s_hs.part_local_max[part_idx], 3u * sizeof(float));
    return true;
}

uint32_t human_stream_part_verts(uint32_t part_idx) {
    if (!s_hs.active || part_idx >= SOFT_PART_COUNT) {
        return 0u;
    }
    uint32_t verts = 0u;
    for (uint32_t i = 0u; i < s_hs.patch_count; ++i) {
        if (s_hs.patches[i].part_id != part_idx) {
            continue;
        }
        const int slot = scene_stream_cache_find(&s_hs.cache, i);
        verts += (slot >= 0 ? s_hs.patches[i].lod2_tris : s_hs.patches[i].lod0_tris) * 3u;
    }
    return verts;
}

void human_stream_begin_frame(uint32_t width, uint32_t height, const SceneViewParams *view) {
    if (!s_hs.active || !s_hs.entities_bound || view == nullptr || width == 0u || height == 0u) {
        return;
    }
    update_gpu_skin_palette();
    s_hs.cur_skin_slot = scene_submit_skin_palette(s_hs.bone_skin_m, HBONE_COUNT, 14.0f);

    typedef struct RankedPatch {
        uint32_t pid;
        float    score;
    } RankedPatch;
    RankedPatch ranked[K_HPACK_MAX_PATCHES];
    uint32_t    ranked_cnt = 0u;

    for (uint32_t i = 0u; i < s_hs.patch_count; ++i) {
        const HpackPatchEntry *e = &s_hs.patches[i];
        const uint32_t bone_id = (e->part_id < HBONE_COUNT) ? e->part_id : HBONE_TORSO;
        float posed_wm[12];
        mat3x4_mul(s_hs.root_world_m, s_hs.bone_skin_m[bone_id], posed_wm);
        const bool already_res = scene_stream_cache_find(&s_hs.cache, i) >= 0;
        const float sc = scene_stream_score_patch(e, posed_wm, view,
                                                  width, height, 8.0f, 14.0f, already_res);
        if (sc > 0.0f) {
            ranked[ranked_cnt++] = (RankedPatch){ .pid = i, .score = sc };
        }
    }

    for (uint32_t i = 1u; i < ranked_cnt; ++i) {
        const RankedPatch key = ranked[i];
        uint32_t j = i;
        while (j > 0u && ranked[j - 1u].score < key.score) {
            ranked[j] = ranked[j - 1u];
            j--;
        }
        ranked[j] = key;
    }

    const uint32_t top_n = ranked_cnt < k_human_lru_slots ? ranked_cnt : k_human_lru_slots;
    uint32_t wanted_ids[k_human_lru_slots];
    uint64_t desired_mask = 0ull;

    scene_stream_cache_begin_frame(&s_hs.cache);
    for (uint32_t i = 0u; i < top_n; ++i) {
        const uint32_t pid = ranked[i].pid;
        wanted_ids[i] = pid;
        desired_mask |= (1ull << pid);
        const int slot = scene_stream_cache_find(&s_hs.cache, pid);
        if (slot >= 0) {
            scene_stream_cache_pin(&s_hs.cache, (uint32_t)slot);
        }
    }
    s_hs.desired_mask = desired_mask;
    (void)scene_stream_cache_release_unpinned(&s_hs.cache);

    for (uint32_t r = 0u; r < k_human_io_slots; ++r) {
        if (s_hs.io_reqs[r].state == HIO_READY) {
            (void)commit_ready_request(r);
        }
    }
    submit_async_patch_reads(wanted_ids, top_n);
}

void human_stream_submit_body(uint32_t pbr_mat_id, uint32_t root_entity_id) {
    if (!s_hs.active || !s_hs.entities_bound || !s_hs.have_root_m || pbr_mat_id == 0u) {
        return;
    }
    EcsWorld *ecs = world_ecs();

    // 1. Submit per-part root-space GPU AVBD soft-body deformation fields & tight GI proxies
    //    (10 proxies total -> keeps showcase.world at 29 <= 32 on-chip SLM GI fast path!)
    uint32_t part_deform_slots[SOFT_PART_COUNT] = {0};
    for (uint32_t p = 0u; p < SOFT_PART_COUNT; ++p) {
        if (soft_human_active()) {
            part_deform_slots[p] = soft_human_submit_root_deform(p, s_hs.root_world_m);
        }
        float part_wm[12];
        if (ecs_get_world_matrix(ecs, s_hs.part_ents[p], part_wm)) {
            const float c[3] = {
                0.5f * (s_hs.part_local_min[p][0] + s_hs.part_local_max[p][0]),
                0.5f * (s_hs.part_local_min[p][1] + s_hs.part_local_max[p][1]),
                0.5f * (s_hs.part_local_min[p][2] + s_hs.part_local_max[p][2]),
            };
            // Slightly inset ellipsoid semi-axes (0.82x) match the organic SDF shell cleanly
            // without bulging outside narrow waists/necks/ankles in the GI G-buffer!
            const float he[3] = {
                fmaxf(0.41f * (s_hs.part_local_max[p][0] - s_hs.part_local_min[p][0]), 2.5f),
                fmaxf(0.41f * (s_hs.part_local_max[p][1] - s_hs.part_local_min[p][1]), 2.5f),
                fmaxf(0.43f * (s_hs.part_local_max[p][2] - s_hs.part_local_min[p][2]), 2.5f),
            };
            scene_submit_gi_proxy(LIGHTING_PROXY_ELLIPSOID, c, he, part_wm, pbr_mat_id);
        }
    }

    // 2. Submit ALL spatial chunks of the ONE seamless connected human in unified root frame
    const uint32_t flags = SCENE_INST_FLAG_PBR | SCENE_INST_FLAG_NO_GI_PROXY | SCENE_INST_FLAG_SKINNED;
    for (uint32_t i = 0u; i < s_hs.patch_count; ++i) {
        const HpackPatchEntry *e    = &s_hs.patches[i];
        const int              slot = scene_stream_cache_find(&s_hs.cache, i);
        const uint32_t         mid  = (slot >= 0) ? s_hs.slot_mesh_ids[slot] : s_hs.lod0_mesh_ids[i];
        if (mid == K_SCENE_INVALID_MESH) {
            continue;
        }
        const uint32_t p_idx  = e->part_id < SOFT_PART_COUNT ? e->part_id : SOFT_PART_TORSO;
        const uint32_t d_slot = part_deform_slots[p_idx];
        const uint32_t ent_id = (p_idx < SOFT_PART_COUNT && s_hs.part_ents[p_idx] != ECS_NULL_ENTITY)
                                    ? s_hs.part_ents[p_idx]
                                    : root_entity_id;
        scene_submit_instance_pbr_skinned(mid, s_hs.root_world_m, pbr_mat_id, flags,
                                          ent_id, d_slot, s_hs.cur_skin_slot);
    }
}

void human_stream_get_stats(HumanStreamStats *out_stats) {
    if (out_stats == nullptr) {
        return;
    }
    *out_stats = (HumanStreamStats){0};
    if (!s_hs.active) {
        return;
    }
    const uint32_t res_patches = scene_stream_cache_resident_count(&s_hs.cache);
    uint32_t res_lod2_t = 0u;
    uint32_t drawn_tris = 0u;
    for (uint32_t i = 0u; i < s_hs.patch_count; ++i) {
        if (scene_stream_cache_find(&s_hs.cache, i) >= 0) {
            res_lod2_t += s_hs.patches[i].lod2_tris;
            drawn_tris += s_hs.patches[i].lod2_tris;
        } else {
            drawn_tris += s_hs.patches[i].lod0_tris;
        }
    }
    uint32_t inflight = 0u;
    for (uint32_t r = 0u; r < k_human_io_slots; ++r) {
        if (s_hs.io_reqs[r].state == HIO_INFLIGHT) {
            inflight++;
        }
    }
    *out_stats = (HumanStreamStats){
        .active               = s_hs.active && s_hs.entities_bound,
        .total_patches        = s_hs.patch_count,
        .cache_slots          = k_human_lru_slots,
        .resident_patches     = res_patches,
        .inflight_reads       = inflight,
        .lod0_tris_total      = (uint32_t)s_hs.hdr.total_lod0_tris,
        .resident_lod2_tris   = res_lod2_t,
        .disk_lod2_tris_total = (uint32_t)s_hs.hdr.total_lod2_tris,
        .active_drawn_verts   = drawn_tris * 3u,
        .cache_vram_bytes     = s_hs.cache_vram_bytes,
        .lod0_vram_bytes      = s_hs.lod0_vram_bytes,
        .archive_file_bytes   = s_hs.hdr.file_bytes,
        .uring_reads_total    = s_hs.uring_reads_total,
        .evictions_total      = s_hs.cache.evictions_total,
        .bytes_streamed_total = s_hs.bytes_streamed_total,
    };
}
