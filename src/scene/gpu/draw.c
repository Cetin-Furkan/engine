#include "scene_gpu_int.h"
#include "gpu/exec.h"
#include "lighting/lighting.h"
#include "texture/texture.h"
#include <math.h>
#include <string.h>

void scene_begin_frame(uint32_t width, uint32_t height, const SceneViewParams *view) {
    (void)width;
    (void)height;
    g_scene.prepared_this_frame      = false;
    g_scene.shadow_culled_this_frame = false;
    g_scene.shadow_cascade_count     = 0u;
    if (!g_scene.ready || view == nullptr) {
        g_scene.cur_instances      = 0u;
        g_scene.cur_work_items     = 0u;
        g_scene.cur_blend_items    = 0u;
        g_scene.cur_deform_slots   = 0u;
        g_scene.cur_skin_slots     = 0u;
        g_scene.cur_skin_bones     = 0u;
        g_scene.blend_entry_cnt    = 0u;
        g_scene.any_two_sided      = false;
        g_scene.any_real_two_sided = false;
        g_scene.any_alpha_mask     = false;
        g_scene.any_skinned        = false;
        g_scene.any_pom            = false;
        g_scene.any_adv_mat        = false;
        g_scene.any_lit_blend      = false;
        return;
    }
    g_scene.frame_slot         = (uint32_t)(g_scene.frame_counter % K_SCENE_CULL_RING_SLOTS);
    g_scene.cur_instances      = 0u;
    g_scene.cur_work_items     = 0u;
    g_scene.cur_blend_items    = 0u;
    g_scene.cur_deform_slots   = 0u;
    g_scene.cur_skin_slots     = 0u;
    g_scene.cur_skin_bones     = 0u;
    g_scene.blend_entry_cnt    = 0u;
    g_scene.any_two_sided      = false;
    g_scene.any_real_two_sided = false;
    g_scene.any_alpha_mask     = false;
    g_scene.any_skinned        = false;
    g_scene.any_pom            = false;
    g_scene.any_adv_mat        = false;
    g_scene.any_lit_blend      = false;
    g_scene.cur_view           = *view;
    if (g_scene.gpu_ready && g_scene.cull_buf.map != nullptr) {
        SceneCullSlot *cslot = scene_cull_slot_cpu(g_scene.frame_slot);
        cslot->skin_palette.total_bones = 0u;
        cslot->skin_palette.slot_count  = 0u;
    }
}

static float mat3x4_spectral_bound(const float m[12]) {
    const float c0[3] = { m[0], m[4], m[8]  };
    const float c1[3] = { m[1], m[5], m[9]  };
    const float c2[3] = { m[2], m[6], m[10] };
    const float g00 = c0[0]*c0[0] + c0[1]*c0[1] + c0[2]*c0[2];
    const float g11 = c1[0]*c1[0] + c1[1]*c1[1] + c1[2]*c1[2];
    const float g22 = c2[0]*c2[0] + c2[1]*c2[1] + c2[2]*c2[2];
    const float g01 = fabsf(c0[0]*c1[0] + c0[1]*c1[1] + c0[2]*c1[2]);
    const float g02 = fabsf(c0[0]*c2[0] + c0[1]*c2[1] + c0[2]*c2[2]);
    const float g12 = fabsf(c1[0]*c2[0] + c1[1]*c2[1] + c1[2]*c2[2]);
    const float r0  = g00 + g01 + g02;
    const float r1  = g11 + g01 + g12;
    const float r2  = g22 + g02 + g12;
    return sqrtf(fmaxf(fmaxf(r0, fmaxf(r1, r2)), 1.0e-8f));
}

static float mat3x4_det3(const float m[12]) {
    const float c0x = m[5] * m[10] - m[6] * m[9];
    const float c0y = m[6] * m[8]  - m[4] * m[10];
    const float c0z = m[4] * m[9]  - m[5] * m[8];
    return m[0] * c0x + m[1] * c0y + m[2] * c0z;
}

static float point_view_z(const SceneViewParams *v, float wx, float wy, float wz) {
    const float rx = wx - v->cam_x;
    const float ry = wy - v->cam_y;
    const float rz = wz - v->cam_z;
    const float tx = 2.0f * (v->qy * rz - v->qz * ry);
    const float ty = 2.0f * (v->qz * rx - v->qx * rz);
    const float tz = 2.0f * (v->qx * ry - v->qy * rx);
    return rz + v->qw * tz + (v->qx * ty - v->qy * tx);
}

static void mat3_to_quat_unit(const float m[9], float out_q[4]) {
    const float tr = m[0] + m[4] + m[8];
    if (tr > 0.0f) {
        const float s = sqrtf(tr + 1.0f) * 2.0f;
        out_q[3] = 0.25f * s;
        out_q[0] = (m[7] - m[5]) / s;
        out_q[1] = (m[2] - m[6]) / s;
        out_q[2] = (m[3] - m[1]) / s;
    } else if (m[0] > m[4] && m[0] > m[8]) {
        const float s = sqrtf(fmaxf(1.0f + m[0] - m[4] - m[8], 1.0e-12f)) * 2.0f;
        out_q[3] = (m[7] - m[5]) / s;
        out_q[0] = 0.25f * s;
        out_q[1] = (m[1] + m[3]) / s;
        out_q[2] = (m[2] + m[6]) / s;
    } else if (m[4] > m[8]) {
        const float s = sqrtf(fmaxf(1.0f + m[4] - m[0] - m[8], 1.0e-12f)) * 2.0f;
        out_q[3] = (m[2] - m[6]) / s;
        out_q[0] = (m[1] + m[3]) / s;
        out_q[1] = 0.25f * s;
        out_q[2] = (m[5] + m[7]) / s;
    } else {
        const float s = sqrtf(fmaxf(1.0f + m[8] - m[0] - m[4], 1.0e-12f)) * 2.0f;
        out_q[3] = (m[3] - m[1]) / s;
        out_q[0] = (m[2] + m[6]) / s;
        out_q[1] = (m[5] + m[7]) / s;
        out_q[2] = 0.25f * s;
    }
    const float n2 = out_q[0] * out_q[0] + out_q[1] * out_q[1] +
                     out_q[2] * out_q[2] + out_q[3] * out_q[3];
    if (n2 > 1.0e-12f) {
        const float inv = 1.0f / sqrtf(n2);
        out_q[0] *= inv;
        out_q[1] *= inv;
        out_q[2] *= inv;
        out_q[3] *= inv;
    } else {
        out_q[0] = 0.0f;
        out_q[1] = 0.0f;
        out_q[2] = 0.0f;
        out_q[3] = 1.0f;
    }
}

// 6-sweep Cyclic Jacobi eigendecomposition of 3x3 symmetric positive-semidefinite matrix S = B*B^T.
// Recovers exact world-space principal axes (V in SO(3)) and semi-axes (sqrt(lambda)) for any
// rotated, scaled, mirrored, or squash-and-stretch deformed ellipsoid with zero AABB inflation.
static void sym3_jacobi_eigen(float s[3][3], float v[9], float out_eval[3]) {
    v[0] = 1.0f; v[1] = 0.0f; v[2] = 0.0f;
    v[3] = 0.0f; v[4] = 1.0f; v[5] = 0.0f;
    v[6] = 0.0f; v[7] = 0.0f; v[8] = 1.0f;

    static const int k_pairs[3][2] = { { 0, 1 }, { 0, 2 }, { 1, 2 } };
    for (int sweep = 0; sweep < 6; ++sweep) {
        for (int k = 0; k < 3; ++k) {
            const int p = k_pairs[k][0];
            const int q = k_pairs[k][1];
            const float spq = s[p][q];
            const float thresh = 1.0e-7f * (fabsf(s[p][p]) + fabsf(s[q][q]) + 1.0e-7f);
            if (fabsf(spq) <= thresh) {
                continue;
            }
            const float tau = (s[q][q] - s[p][p]) / (2.0f * spq);
            const float t   = (tau >= 0.0f)
                ? (1.0f / (tau + sqrtf(1.0f + tau * tau)))
                : (-1.0f / (-tau + sqrtf(1.0f + tau * tau)));
            const float c = 1.0f / sqrtf(1.0f + t * t);
            const float sn = t * c;

            const float spp = s[p][p];
            const float sqq = s[q][q];
            s[p][p] = spp - t * spq;
            s[q][q] = sqq + t * spq;
            s[p][q] = 0.0f;
            s[q][p] = 0.0f;

            const int r = 3 - p - q;
            const float srp = s[r][p];
            const float srq = s[r][q];
            s[r][p] = s[p][r] = c * srp - sn * srq;
            s[r][q] = s[q][r] = sn * srp + c * srq;

            for (int row = 0; row < 3; ++row) {
                const float vp = v[row * 3 + p];
                const float vq = v[row * 3 + q];
                v[row * 3 + p] = c * vp - sn * vq;
                v[row * 3 + q] = sn * vp + c * vq;
            }
        }
    }
    out_eval[0] = s[0][0];
    out_eval[1] = s[1][1];
    out_eval[2] = s[2][2];
}

// Extracts an exact right-handed orthonormal frame R in SO(3) (preserving local +Y symmetry axis)
// and per-axis column scale norms (s0, s1, s2) from effective 3x3 world linear matrix A.
static void extract_axis_frame_y(const float a[9], float out_q[4], float out_s[3]) {
    const float c0[3] = { a[0], a[3], a[6] };
    const float c1[3] = { a[1], a[4], a[7] };
    const float c2[3] = { a[2], a[5], a[8] };
    const float s0 = sqrtf(c0[0] * c0[0] + c0[1] * c0[1] + c0[2] * c0[2]);
    const float s1 = sqrtf(c1[0] * c1[0] + c1[1] * c1[1] + c1[2] * c1[2]);
    const float s2 = sqrtf(c2[0] * c2[0] + c2[1] * c2[1] + c2[2] * c2[2]);
    out_s[0] = s0;
    out_s[1] = s1;
    out_s[2] = s2;

    float u1[3] = { 0.0f, 1.0f, 0.0f };
    if (s1 > 1.0e-6f) {
        u1[0] = c1[0] / s1;
        u1[1] = c1[1] / s1;
        u1[2] = c1[2] / s1;
    }

    float u0[3];
    if (s0 > 1.0e-6f) {
        const float dot01 = c0[0] * u1[0] + c0[1] * u1[1] + c0[2] * u1[2];
        u0[0] = c0[0] - dot01 * u1[0];
        u0[1] = c0[1] - dot01 * u1[1];
        u0[2] = c0[2] - dot01 * u1[2];
    } else {
        u0[0] = fabsf(u1[0]) < 0.9f ? 1.0f : 0.0f;
        u0[1] = 0.0f;
        u0[2] = fabsf(u1[0]) < 0.9f ? 0.0f : 1.0f;
        const float dot01 = u0[0] * u1[0] + u0[1] * u1[1] + u0[2] * u1[2];
        u0[0] -= dot01 * u1[0];
        u0[1] -= dot01 * u1[1];
        u0[2] -= dot01 * u1[2];
    }
    const float u0l = sqrtf(u0[0] * u0[0] + u0[1] * u0[1] + u0[2] * u0[2]);
    if (u0l > 1.0e-6f) {
        u0[0] /= u0l;
        u0[1] /= u0l;
        u0[2] /= u0l;
    } else {
        u0[0] = 1.0f; u0[1] = 0.0f; u0[2] = 0.0f;
    }

    // u2 = u0 x u1 guarantees det([u0, u1, u2]) == +1 (proper rotation in SO(3))
    const float u2[3] = {
        u0[1] * u1[2] - u0[2] * u1[1],
        u0[2] * u1[0] - u0[0] * u1[2],
        u0[0] * u1[1] - u0[1] * u1[0],
    };
    const float r[9] = {
        u0[0], u1[0], u2[0],
        u0[1], u1[1], u2[1],
        u0[2], u1[2], u2[2],
    };
    mat3_to_quat_unit(r, out_q);
}

static void submit_gi_proxy_impl(uint32_t proxy_kind, const float c_world[3],
                                 const float linear_a[9], const float local_ext[3],
                                 const float base_albedo[3], float roughness,
                                 uint32_t mat_index, uint32_t pbr_mat_id) {
    const float px = local_ext[0];
    const float py = local_ext[1];
    const float pz = local_ext[2];

    float rot_q[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
    float p_ext[3] = { 1.0f, 1.0f, 1.0f };

    if (proxy_kind == LIGHTING_PROXY_ELLIPSOID) {
        // Exact oriented ellipsoid decomposition via SPD covariance S = (A * diag(px,py,pz)) * (...)^T
        const float b[9] = {
            linear_a[0] * px, linear_a[1] * py, linear_a[2] * pz,
            linear_a[3] * px, linear_a[4] * py, linear_a[5] * pz,
            linear_a[6] * px, linear_a[7] * py, linear_a[8] * pz,
        };
        float cov[3][3];
        for (int r = 0; r < 3; ++r) {
            for (int c = r; c < 3; ++c) {
                const float dot = b[r * 3 + 0] * b[c * 3 + 0] +
                                  b[r * 3 + 1] * b[c * 3 + 1] +
                                  b[r * 3 + 2] * b[c * 3 + 2];
                cov[r][c] = dot;
                cov[c][r] = dot;
            }
        }
        float eig_v[9];
        float eval[3];
        sym3_jacobi_eigen(cov, eig_v, eval);
        mat3_to_quat_unit(eig_v, rot_q);
        p_ext[0] = fmaxf(sqrtf(fmaxf(eval[0], 0.0f)), 1.0f);
        p_ext[1] = fmaxf(sqrtf(fmaxf(eval[1], 0.0f)), 1.0f);
        p_ext[2] = fmaxf(sqrtf(fmaxf(eval[2], 0.0f)), 1.0f);
    } else {
        float axis_s[3];
        extract_axis_frame_y(linear_a, rot_q, axis_s);
        if (proxy_kind == LIGHTING_PROXY_TORUS) {
            const float r_plane = 0.5f * (axis_s[0] + axis_s[2]);
            p_ext[0] = fmaxf(px * r_plane, 1.0f);
            p_ext[1] = fmaxf(py * axis_s[1], 0.5f);
            p_ext[2] = 0.0f;
        } else {
            p_ext[0] = fmaxf(px * axis_s[0], 1.0f);
            p_ext[1] = fmaxf(py * axis_s[1], 1.0f);
            p_ext[2] = fmaxf(pz * axis_s[2], 1.0f);
        }
    }

    float alb[3] = { base_albedo[0], base_albedo[1], base_albedo[2] };
    float emi[3] = {0};
    float rgh    = roughness;
    if (pbr_mat_id == 0u) {
        lighting_material_get_emissive(mat_index, emi);
    } else {
        float pbr_alb[3] = { 1.0f, 1.0f, 1.0f };
        float pbr_emi[3] = { 0.0f, 0.0f, 0.0f };
        float pbr_rgh    = rgh;
        if (texture_get_material_proxy_radiance(pbr_mat_id, pbr_alb, pbr_emi, &pbr_rgh)) {
            alb[0] *= pbr_alb[0];
            alb[1] *= pbr_alb[1];
            alb[2] *= pbr_alb[2];
            emi[0]  = pbr_emi[0];
            emi[1]  = pbr_emi[1];
            emi[2]  = pbr_emi[2];
            rgh     = pbr_rgh;
        }
    }
    LightingProxy proxy = {0};
    lighting_proxy_fill_quat(&proxy, proxy_kind, c_world, p_ext, rot_q, rgh, alb, emi);
    proxy.flags |= K_LIGHTING_PROXY_FLAG_SCENE;
    lighting_submit_proxy(&proxy);
}

void scene_submit_gi_proxy(uint32_t proxy_kind, const float local_center[3],
                           const float half_extents[3], const float world_m[12],
                           uint32_t pbr_mat_id) {
    if (!g_scene.ready || local_center == nullptr || half_extents == nullptr || world_m == nullptr) {
        return;
    }
    const float lx = local_center[0];
    const float ly = local_center[1];
    const float lz = local_center[2];
    const float c_world[3] = {
        world_m[0] * lx + world_m[1] * ly + world_m[2]  * lz + world_m[3],
        world_m[4] * lx + world_m[5] * ly + world_m[6]  * lz + world_m[7],
        world_m[8] * lx + world_m[9] * ly + world_m[10] * lz + world_m[11],
    };
    const float linear_a[9] = {
        world_m[0], world_m[1], world_m[2],
        world_m[4], world_m[5], world_m[6],
        world_m[8], world_m[9], world_m[10],
    };
    const float white[3] = { 1.0f, 1.0f, 1.0f };
    submit_gi_proxy_impl(proxy_kind, c_world, linear_a, half_extents, white, 0.40f, 0u, pbr_mat_id);
}

static void submit_instance_impl(uint32_t mesh_id, const float world_m[12],
                                 float squash, float roughness, float depth_bias,
                                 uint32_t mat_index, uint32_t pbr_mat_id,
                                 uint32_t flags, uint32_t entity_id,
                                 uint32_t deform_slot, uint32_t skin_slot) {
    if (!g_scene.ready || world_m == nullptr || mesh_id >= g_scene.mesh_count ||
        !g_scene.meshes[mesh_id].used || g_scene.meshes[mesh_id].meshlet_count == 0u ||
        g_scene.cur_instances >= K_SCENE_MAX_INSTANCES) {
        return;
    }
    if (deform_slot > g_scene.cur_deform_slots || deform_slot > K_SCENE_MAX_DEFORM_SLOTS) {
        deform_slot = 0u;
    }
    if (skin_slot > g_scene.cur_skin_slots || skin_slot > K_SCENE_MAX_SKIN_SLOTS) {
        skin_slot = 0u;
    }
    const uint32_t packed_slots = (deform_slot & 0xFFu) | ((skin_slot & 0xFFu) << 8u);
    SceneMeshRecord *rec = &g_scene.meshes[mesh_id];
    const bool is_blend = (flags & SCENE_INST_FLAG_ALPHA_BLEND) != 0u;
    if (!is_blend && g_scene.cur_work_items + rec->meshlet_count > K_SCENE_MAX_DRAWS) {
        return;
    }
    if (is_blend && g_scene.cur_blend_items + rec->meshlet_count > K_SCENE_MAX_BLEND_DRAWS) {
        return;
    }
    if (g_scene.cur_signal_point != 0u) {
        rec->last_used_point = g_scene.cur_signal_point;
    }

    if (mat3x4_det3(world_m) < 0.0f) {
        flags |= SCENE_INST_FLAG_FLIP_WINDING;
        if (!is_blend) {
            g_scene.any_two_sided = true;
        }
    }
    if (!is_blend && (flags & SCENE_INST_FLAG_TWO_SIDED) != 0u) {
        g_scene.any_two_sided      = true;
        g_scene.any_real_two_sided = true;
    }
    if (!is_blend && (flags & SCENE_INST_FLAG_ALPHA_MASK) != 0u) {
        g_scene.any_alpha_mask = true;
    }
    if (!is_blend && (flags & SCENE_INST_FLAG_SKINNED) != 0u) {
        g_scene.any_skinned = true;
    }
    const uint32_t mfeat = (pbr_mat_id != 0u) ? texture_material_feature_bits(pbr_mat_id) : 0u;
    if (!is_blend) {
        if ((mfeat & 1u) != 0u) g_scene.any_adv_mat = true;
        if ((mfeat & 2u) != 0u) g_scene.any_pom     = true;
    } else if ((mfeat & 4u) == 0u) {
        g_scene.any_lit_blend = true;
    }

    const float bound_scale = mat3x4_spectral_bound(world_m);
    SceneCullSlot *slot = scene_cull_slot_cpu(g_scene.frame_slot);
    const uint32_t inst_idx = g_scene.cur_instances++;
    SceneInstance inst = {
        .squash        = squash,
        .roughness     = roughness,
        .depth_bias    = depth_bias,
        .bound_scale   = bound_scale,
        .mat_index     = mat_index,
        .mesh_id       = mesh_id,
        .first_meshlet = rec->first_meshlet,
        .meshlet_count = rec->meshlet_count,
        .flags         = flags,
        .entity_id     = entity_id,
        .pbr_mat_id    = pbr_mat_id,
        .deform_slot   = packed_slots,
    };
    memcpy(inst.world_m, world_m, sizeof inst.world_m);
    slot->instances[inst_idx] = inst;

    const float sz  = fminf(fmaxf(1.0f + squash, 0.45f), 1.85f);
    const float sxy = 1.0f / sqrtf(sz);
    const float lx  = rec->local_center[0];
    const float ly  = rec->local_center[1];
    const float lz  = rec->local_center[2];

    const float c_world_x = (world_m[0]*lx + world_m[1]*ly + world_m[2]*lz)  * sxy + world_m[3];
    const float c_world_y = (world_m[4]*lx + world_m[5]*ly + world_m[6]*lz)  * sxy + world_m[7];
    const float c_world_z = (world_m[8]*lx + world_m[9]*ly + world_m[10]*lz) * sz  + world_m[11];

    if (is_blend) {
        if (g_scene.blend_entry_cnt < K_SCENE_MAX_INSTANCES) {
            g_scene.blend_entries[g_scene.blend_entry_cnt++] = (SceneBlendEntry){
                .inst_idx = inst_idx,
                .first_ml = rec->first_meshlet,
                .ml_count = rec->meshlet_count,
                .view_z   = point_view_z(&g_scene.cur_view, c_world_x, c_world_y, c_world_z),
            };
            g_scene.cur_blend_items += rec->meshlet_count;
        }
    } else {
        for (uint32_t m = 0u; m < rec->meshlet_count; ++m) {
            slot->work_pairs[g_scene.cur_work_items++] = (inst_idx << 16u) | (rec->first_meshlet + m);
        }
    }

    const float hx = rec->half_extents[0];
    const float hy = rec->half_extents[1];
    const float hz = rec->half_extents[2];
    const float scale_max = fmaxf(sxy, sz) * bound_scale;
    const float deform_pad = deform_slot != 0u ? slot->deform_slots[deform_slot - 1u].max_disp : 0.0f;
    const float bound_r   = (sqrtf(hx * hx + hy * hy + hz * hz) + deform_pad) * scale_max * 1.04f + 0.5f;

    g_scene.inst_bounds[inst_idx][0] = c_world_x;
    g_scene.inst_bounds[inst_idx][1] = c_world_y;
    g_scene.inst_bounds[inst_idx][2] = c_world_z;
    g_scene.inst_bounds[inst_idx][3] = bound_r;

    if (!is_blend && (flags & SCENE_INST_FLAG_NO_GI_PROXY) == 0u) {
        // Effective world-space 3x3 linear map A = diag(sxy, sxy, sz) * world_m_3x3
        const float a[9] = {
            world_m[0] * sxy, world_m[1] * sxy, world_m[2]  * sxy,
            world_m[4] * sxy, world_m[5] * sxy, world_m[6]  * sxy,
            world_m[8] * sz,  world_m[9] * sz,  world_m[10] * sz,
        };
        const uint32_t proxy_kind = rec->has_custom_proxy ? rec->proxy_kind : LIGHTING_PROXY_ELLIPSOID;
        const float local_ext[3] = {
            rec->has_custom_proxy ? rec->proxy_params[0] : hx,
            rec->has_custom_proxy ? rec->proxy_params[1] : hy,
            rec->has_custom_proxy ? rec->proxy_params[2] : hz,
        };
        const float p_center[3] = { c_world_x, c_world_y, c_world_z };
        const float rgh = roughness > 0.0f ? roughness : rec->avg_roughness;
        submit_gi_proxy_impl(proxy_kind, p_center, a, local_ext,
                             rec->avg_albedo, rgh, mat_index, pbr_mat_id);
    }
}

uint32_t scene_submit_deform_field(const SceneDeformNode *nodes,
                                   uint32_t node_count,
                                   float debug_heat) {
    if (!g_scene.ready || !g_scene.gpu_ready || g_scene.cull_buf.map == nullptr ||
        nodes == nullptr || node_count == 0u ||
        g_scene.cur_deform_slots >= K_SCENE_MAX_DEFORM_SLOTS) {
        return 0u;
    }
    const uint32_t cnt = node_count > K_SCENE_DEFORM_MAX_NODES ? K_SCENE_DEFORM_MAX_NODES : node_count;
    const uint32_t idx = g_scene.cur_deform_slots++;
    SceneCullSlot   *cslot = scene_cull_slot_cpu(g_scene.frame_slot);
    SceneDeformSlot *dst   = &cslot->deform_slots[idx];

    float max_d2 = 0.0f;
    for (uint32_t i = 0u; i < cnt; ++i) {
        dst->nodes[i] = nodes[i];
        const float dx = nodes[i].disp[0];
        const float dy = nodes[i].disp[1];
        const float dz = nodes[i].disp[2];
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > max_d2) {
            max_d2 = d2;
        }
    }
    dst->node_count = cnt;
    dst->max_disp   = sqrtf(max_d2);
    dst->debug_heat = fminf(fmaxf(debug_heat, 0.0f), 1.0f);
    dst->pad0       = 0u;
    return idx + 1u;
}

uint64_t scene_deform_slot_bda(uint32_t deform_slot) {
    if (!g_scene.ready || !g_scene.gpu_ready || g_scene.cull_buf.address == 0ull ||
        deform_slot == 0u || deform_slot > g_scene.cur_deform_slots ||
        deform_slot > K_SCENE_MAX_DEFORM_SLOTS) {
        return 0ull;
    }
    return scene_cull_slot_bda(g_scene.frame_slot) +
           offsetof(SceneCullSlot, deform_slots) +
           (uint64_t)(deform_slot - 1u) * sizeof(SceneDeformSlot);
}

uint32_t scene_submit_skin_palette(const float bone_matrices[][12], uint32_t bone_count,
                                   float max_joint_pad) {
    if (!g_scene.ready || !g_scene.gpu_ready || g_scene.cull_buf.map == nullptr ||
        bone_matrices == nullptr || bone_count == 0u ||
        g_scene.cur_skin_slots >= K_SCENE_MAX_SKIN_SLOTS) {
        return 0u;
    }
    uint32_t cnt = bone_count > K_SCENE_MAX_SKIN_BONES ? K_SCENE_MAX_SKIN_BONES : bone_count;
    if (g_scene.cur_skin_bones >= K_SCENE_SKIN_POOL_BONES) {
        return 0u;
    }
    const uint32_t avail = K_SCENE_SKIN_POOL_BONES - g_scene.cur_skin_bones;
    if (cnt > avail) {
        cnt = avail;
    }
    const uint32_t sidx = g_scene.cur_skin_slots++;
    const uint32_t boff = g_scene.cur_skin_bones;
    g_scene.cur_skin_bones += cnt;

    SceneCullSlot    *cslot = scene_cull_slot_cpu(g_scene.frame_slot);
    SceneSkinPalette *pal   = &cslot->skin_palette;
    pal->slots[sidx] = (SceneSkinRange){
        .bone_offset   = boff,
        .bone_count    = cnt,
        .max_joint_pad = fmaxf(max_joint_pad, 0.0f),
        .pad0          = 0u,
    };
    pal->slot_count  = g_scene.cur_skin_slots;
    pal->total_bones = g_scene.cur_skin_bones;
    for (uint32_t b = 0u; b < cnt; ++b) {
        memcpy(pal->bones[boff + b].r0, &bone_matrices[b][0], 4u * sizeof(float));
        memcpy(pal->bones[boff + b].r1, &bone_matrices[b][4], 4u * sizeof(float));
        memcpy(pal->bones[boff + b].r2, &bone_matrices[b][8], 4u * sizeof(float));
    }
    return sidx + 1u;
}

void scene_submit_instance(uint32_t mesh_id, const float world_m[12],
                           float squash, float roughness, float depth_bias,
                           uint32_t mat_index, uint32_t flags, uint32_t entity_id) {
    submit_instance_impl(mesh_id, world_m, squash, roughness, depth_bias,
                         mat_index, 0u, flags, entity_id, 0u, 0u);
}

void scene_submit_instance_pbr(uint32_t mesh_id, const float world_m[12],
                               uint32_t pbr_mat_id, uint32_t flags, uint32_t entity_id) {
    submit_instance_impl(mesh_id, world_m, 0.0f, 0.0f, 0.0f,
                         0u, pbr_mat_id, flags | SCENE_INST_FLAG_PBR, entity_id, 0u, 0u);
}

void scene_submit_instance_pbr_deform(uint32_t mesh_id, const float world_m[12],
                                      uint32_t pbr_mat_id, uint32_t flags,
                                      uint32_t entity_id, uint32_t deform_slot) {
    submit_instance_impl(mesh_id, world_m, 0.0f, 0.0f, 0.0f,
                         0u, pbr_mat_id, flags | SCENE_INST_FLAG_PBR, entity_id, deform_slot, 0u);
}

void scene_submit_instance_pbr_skinned(uint32_t mesh_id, const float world_m[12],
                                       uint32_t pbr_mat_id, uint32_t flags,
                                       uint32_t entity_id, uint32_t deform_slot,
                                       uint32_t skin_slot) {
    submit_instance_impl(mesh_id, world_m, 0.0f, 0.0f, 0.0f,
                         0u, pbr_mat_id, flags | SCENE_INST_FLAG_PBR, entity_id, deform_slot, skin_slot);
}

static void cmd_push_sampled_image(VkCommandBuffer cmd, VkPipelineBindPoint bind_point,
                                   VkPipelineLayout layout, VkImageView view) {
    VkDescriptorImageInfo img_info = {
        .sampler     = VK_NULL_HANDLE,
        .imageView   = view,
        .imageLayout = g_scene.vk->device_info.supports_unified_image_layouts
            ? VK_IMAGE_LAYOUT_GENERAL
            : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    VkWriteDescriptorSet write = {
        .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet          = VK_NULL_HANDLE,
        .dstBinding      = 0u,
        .dstArrayElement = 0u,
        .descriptorCount = 1u,
        .descriptorType  = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        .pImageInfo      = &img_info,
    };
    vulkan_cmd_push_descriptors(g_scene.vk, cmd, bind_point, layout, 0u, 1u, &write);
}

static void cmd_push_resolve_descriptors(VkCommandBuffer cmd, VkPipelineLayout layout, VkImageView vis_view) {
    VkImageView   sh_view    = VK_NULL_HANDLE;
    VkSampler     sh_sampler = VK_NULL_HANDLE;
    VkImageLayout sh_layout  = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    lighting_shadow_get_descriptor(&sh_view, &sh_sampler, &sh_layout);

    VkImageView   env_view    = VK_NULL_HANDLE;
    VkSampler     env_sampler = VK_NULL_HANDLE;
    VkImageLayout env_layout  = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkImageView   lut_view    = VK_NULL_HANDLE;
    VkSampler     lut_sampler = VK_NULL_HANDLE;
    VkImageLayout lut_layout  = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    lighting_get_ibl_descriptors(&env_view, &env_sampler, &env_layout,
                                 &lut_view, &lut_sampler, &lut_layout);

    VkImageView   gi_view    = VK_NULL_HANDLE;
    VkSampler     gi_sampler = VK_NULL_HANDLE;
    VkImageLayout gi_layout  = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    lighting_get_gi_descriptor(&gi_view, &gi_sampler, &gi_layout);

    VkImageView   ssr_view    = VK_NULL_HANDLE;
    VkSampler     ssr_sampler = VK_NULL_HANDLE;
    VkImageLayout ssr_layout  = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    lighting_get_ssr_descriptor(&ssr_view, &ssr_sampler, &ssr_layout);

    VkImageView   raw_sh_view    = VK_NULL_HANDLE;
    VkSampler     raw_sh_sampler = VK_NULL_HANDLE;
    VkImageLayout raw_sh_layout  = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    lighting_shadow_get_raw_descriptor(&raw_sh_view, &raw_sh_sampler, &raw_sh_layout);

    VkDescriptorImageInfo vis_info = {
        .sampler     = VK_NULL_HANDLE,
        .imageView   = vis_view,
        .imageLayout = g_scene.vk->device_info.supports_unified_image_layouts
            ? VK_IMAGE_LAYOUT_GENERAL
            : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    VkDescriptorImageInfo sh_info = {
        .sampler     = sh_sampler,
        .imageView   = sh_view,
        .imageLayout = sh_layout,
    };
    VkDescriptorImageInfo env_info = {
        .sampler     = env_sampler,
        .imageView   = env_view,
        .imageLayout = env_layout,
    };
    VkDescriptorImageInfo lut_info = {
        .sampler     = lut_sampler,
        .imageView   = lut_view,
        .imageLayout = lut_layout,
    };
    VkDescriptorImageInfo gi_info = {
        .sampler     = gi_sampler,
        .imageView   = gi_view,
        .imageLayout = gi_layout,
    };
    VkDescriptorImageInfo ssr_info = {
        .sampler     = ssr_sampler,
        .imageView   = ssr_view,
        .imageLayout = ssr_layout,
    };
    VkDescriptorImageInfo raw_sh_info = {
        .sampler     = raw_sh_sampler,
        .imageView   = raw_sh_view,
        .imageLayout = raw_sh_layout,
    };
    VkWriteDescriptorSet writes[7] = {
        {
            .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet          = VK_NULL_HANDLE,
            .dstBinding      = 0u,
            .dstArrayElement = 0u,
            .descriptorCount = 1u,
            .descriptorType  = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            .pImageInfo      = &vis_info,
        },
        {
            .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet          = VK_NULL_HANDLE,
            .dstBinding      = 1u,
            .dstArrayElement = 0u,
            .descriptorCount = 1u,
            .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo      = &sh_info,
        },
        {
            .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet          = VK_NULL_HANDLE,
            .dstBinding      = 2u,
            .dstArrayElement = 0u,
            .descriptorCount = 1u,
            .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo      = &env_info,
        },
        {
            .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet          = VK_NULL_HANDLE,
            .dstBinding      = 3u,
            .dstArrayElement = 0u,
            .descriptorCount = 1u,
            .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo      = &lut_info,
        },
        {
            .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet          = VK_NULL_HANDLE,
            .dstBinding      = 4u,
            .dstArrayElement = 0u,
            .descriptorCount = 1u,
            .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo      = &gi_info,
        },
        {
            .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet          = VK_NULL_HANDLE,
            .dstBinding      = 5u,
            .dstArrayElement = 0u,
            .descriptorCount = 1u,
            .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo      = &ssr_info,
        },
        {
            .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet          = VK_NULL_HANDLE,
            .dstBinding      = 6u,
            .dstArrayElement = 0u,
            .descriptorCount = 1u,
            .descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo      = &raw_sh_info,
        },
    };
    vulkan_cmd_push_descriptors(g_scene.vk, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0u, 7u, writes);
}

static void bind_bindless_set(VkCommandBuffer cmd, VkPipelineLayout layout) {
    VkDescriptorSet ds = texture_bindless_set();
    if (ds != VK_NULL_HANDLE && layout != VK_NULL_HANDLE) {
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                                1u, 1u, &ds, 0u, nullptr);
    }
}

static void emit_indirect_draws(VkCommandBuffer cmd, VkPipelineLayout layout, uint32_t phase,
                                uint32_t width, uint32_t height, uint32_t draw_flags) {
    const bool full_indirect = g_scene.vk->device_info.supports_draw_indirect_count &&
                               g_scene.vk->device_info.supports_multi_draw_indirect &&
                               g_scene.vk->device_info.supports_draw_indirect_first_instance;

    SceneDrawPush push = {
        .meshlets_bda   = g_scene.geom_slab.address + K_SCENE_SLAB_OFF_MESHLETS,
        .vertices_bda   = g_scene.geom_slab.address + K_SCENE_SLAB_OFF_VERTICES,
        .triangles_bda  = g_scene.geom_slab.address + K_SCENE_SLAB_OFF_TRIANGLES,
        .cull_slot_bda  = scene_cull_slot_bda(g_scene.frame_slot),
        .pbr_mats_bda   = texture_materials_bda(),
        .width          = width,
        .height         = height,
        .phase_cmd_mode = full_indirect ? 0u : (phase == 0u ? 1u : 2u),
        .draw_flags     = draw_flags,
        .view           = g_scene.cur_view,
    };

    vulkan_cmd_push(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                    sizeof push, &push);

    VkDeviceSize base_off = scene_cull_slot_buf_offset(g_scene.frame_slot);
    if (full_indirect) {
        VkDeviceSize cmds_off  = base_off + (phase == 0u ? offsetof(SceneCullSlot, phase1_cmds)
                                                         : offsetof(SceneCullSlot, phase2_cmds));
        VkDeviceSize count_off = base_off + (phase == 0u ? offsetof(SceneCullSlot, phase1_draw_count)
                                                         : offsetof(SceneCullSlot, phase2_draw_count));
        vkCmdDrawIndirectCount(cmd, g_scene.cull_buf.buffer, cmds_off,
                               g_scene.cull_buf.buffer, count_off,
                               g_scene.cur_work_items, sizeof(SceneDrawIndirectCmd));
    } else {
        VkDeviceSize single_off = base_off + (phase == 0u ? offsetof(SceneCullSlot, phase1_single_cmd)
                                                          : offsetof(SceneCullSlot, phase2_single_cmd));
        vkCmdDrawIndirect(cmd, g_scene.cull_buf.buffer, single_off, 1u, sizeof(SceneDrawIndirectCmd));
    }
}

static void record_offscreen_pass(VkCommandBuffer cmd, uint32_t width, uint32_t height,
                                  uint32_t phase, bool clear_attachments) {
    VulkanGfxLive *gfx = g_scene.visbuf_enabled ? &g_scene.visbuf_gfx : &g_scene.depth_only_gfx;
    if (!vulkan_gfx_bind(g_scene.vk, cmd, gfx)) {
        return;
    }
    vkCmdSetCullMode(cmd, g_scene.any_two_sided ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT);
    if (g_scene.visbuf_enabled) {
        bind_bindless_set(cmd, g_scene.draw_layout);
    }

    const bool unified = g_scene.vk->device_info.supports_unified_image_layouts;
    VkRenderingAttachmentInfo color_att = {
        .sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView   = g_scene.vis_color.view,
        .imageLayout = unified ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp      = clear_attachments ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
        .storeOp     = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue  = { .color = { .uint32 = { 0u, 0u, 0u, 0u } } },
    };
    VkRenderingAttachmentInfo depth_att = {
        .sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView   = g_scene.vis_depth.view,
        .imageLayout = unified ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        .loadOp      = clear_attachments ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
        .storeOp     = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue  = { .depthStencil = { .depth = 0.0f, .stencil = 0u } },
    };
    VkRenderingInfo ri = {
        .sType                = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea           = { .offset = { 0, 0 }, .extent = { width, height } },
        .layerCount           = 1u,
        .colorAttachmentCount = g_scene.visbuf_enabled ? 1u : 0u,
        .pColorAttachments    = g_scene.visbuf_enabled ? &color_att : nullptr,
        .pDepthAttachment     = &depth_att,
    };

    vkCmdBeginRendering(cmd, &ri);
    VkViewport vp = {
        .x = 0.0f, .y = 0.0f,
        .width = (float)width, .height = (float)height,
        .minDepth = 0.0f, .maxDepth = 1.0f,
    };
    VkRect2D sc = { .offset = { 0, 0 }, .extent = { width, height } };
    vkCmdSetViewport(cmd, 0u, 1u, &vp);
    vkCmdSetScissor(cmd, 0u, 1u, &sc);
    emit_indirect_draws(cmd, g_scene.draw_layout, phase, width, height,
                        g_scene.any_two_sided ? 1u : 0u);
    vkCmdEndRendering(cmd);
}

static void record_hiz_pyramid(VkCommandBuffer cmd, bool commit_prev) {
    if (!g_scene.can_hiz_push || g_scene.hiz_pipe == VK_NULL_HANDLE || g_scene.hiz_hdr_cpu.mip_count == 0u) {
        return;
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_scene.hiz_pipe);
    cmd_push_sampled_image(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_scene.hiz_layout, g_scene.vis_depth.view);

    SceneHizPush p0 = {
        .hiz_bda       = g_scene.hiz_buf.address,
        .cull_slot_bda = scene_cull_slot_bda(g_scene.frame_slot),
        .qx            = g_scene.cur_view.qx,
        .qy            = g_scene.cur_view.qy,
        .qz            = g_scene.cur_view.qz,
        .qw            = g_scene.cur_view.qw,
        .cam_x         = g_scene.cur_view.cam_x,
        .cam_y         = g_scene.cur_view.cam_y,
        .cam_z         = g_scene.cur_view.cam_z,
        .zoom          = g_scene.cur_view.zoom,
        .mode          = 0u,
        .commit_prev   = commit_prev ? 1u : 0u,
        .persp         = g_scene.cur_view.persp,
    };
    vulkan_cmd_push(cmd, g_scene.hiz_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof p0, &p0);
    if (commit_prev) {
        const VkDeviceSize cmd_off = scene_cull_slot_buf_offset(g_scene.frame_slot) +
                                     offsetof(SceneCullSlot, hiz_rebuild_cmd);
        vkCmdDispatchIndirect(cmd, g_scene.cull_buf.buffer, cmd_off);
    } else {
        uint32_t wg_x = (g_scene.hiz_hdr_cpu.mips[0].width + 15u) / 16u;
        uint32_t wg_y = (g_scene.hiz_hdr_cpu.mips[0].height + 15u) / 16u;
        vkCmdDispatch(cmd, wg_x, wg_y, 1u);
    }

    VkMemoryBarrier2 mid_bar = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    };
    VkDependencyInfo mid_dep = {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1u,
        .pMemoryBarriers    = &mid_bar,
    };
    vkCmdPipelineBarrier2(cmd, &mid_dep);

    if (g_scene.hiz_hdr_cpu.mip_count > 5u || commit_prev) {
        SceneHizPush p1 = p0;
        p1.mode        = 1u;
        p1.commit_prev = commit_prev ? 1u : 0u;
        vulkan_cmd_push(cmd, g_scene.hiz_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof p1, &p1);
        vkCmdDispatch(cmd, 1u, 1u, 1u);
        vkCmdPipelineBarrier2(cmd, &mid_dep);
    }
}

static void prepare_sorted_blend_pairs(void) {
    if (g_scene.blend_entry_cnt == 0u || g_scene.cull_buf.map == nullptr) {
        g_scene.cur_blend_items = 0u;
        return;
    }
    for (uint32_t i = 1u; i < g_scene.blend_entry_cnt; ++i) {
        SceneBlendEntry key = g_scene.blend_entries[i];
        uint32_t j = i;
        while (j > 0u && g_scene.blend_entries[j - 1u].view_z > key.view_z) {
            g_scene.blend_entries[j] = g_scene.blend_entries[j - 1u];
            j--;
        }
        g_scene.blend_entries[j] = key;
    }
    SceneCullSlot *slot = scene_cull_slot_cpu(g_scene.frame_slot);
    uint32_t cursor = 0u;
    for (uint32_t i = 0u; i < g_scene.blend_entry_cnt; ++i) {
        const SceneBlendEntry *e = &g_scene.blend_entries[i];
        for (uint32_t m = 0u; m < e->ml_count && cursor < K_SCENE_MAX_BLEND_DRAWS; ++m) {
            slot->blend_pairs[cursor++] = (e->inst_idx << 16u) | (e->first_ml + m);
        }
    }
    g_scene.cur_blend_items = cursor;
}

void scene_prepare_draw(VkCommandBuffer cmd, uint32_t width, uint32_t height) {
    g_scene.prepared_this_frame = false;
    g_scene.used_hiz_this_frame = false;
    if (!g_scene.ready || !g_scene.gpu_ready || cmd == VK_NULL_HANDLE) {
        return;
    }
    scene_uploads_flush(cmd);
    texture_flush_uploads(cmd);
    prepare_sorted_blend_pairs();
    lighting_set_has_lit_translucent(g_scene.any_lit_blend);

    if (g_scene.cur_instances > 0u && g_scene.geom_slab.address != 0ull) {
        lighting_set_scene_geom(
            g_scene.geom_slab.address + K_SCENE_SLAB_OFF_MESHLETS,
            g_scene.geom_slab.address + K_SCENE_SLAB_OFF_VERTICES,
            g_scene.geom_slab.address + K_SCENE_SLAB_OFF_TRIANGLES,
            scene_cull_slot_bda(g_scene.frame_slot) + offsetof(SceneCullSlot, instances),
            g_scene.cur_instances,
            g_scene.inst_bounds);
    }
    if (width == 0u || height == 0u || (g_scene.cur_work_items == 0u && g_scene.cur_blend_items == 0u)) {
        return;
    }
    if (g_scene.cur_work_items == 0u) {
        g_scene.prepared_this_frame = true;
        g_scene.frame_counter++;
        return;
    }

    const uint32_t hiz_auto_min =
        (g_scene.vk->device_info.execution_profile == VULKAN_PROFILE_UMA_IGPU)
            ? K_SCENE_HIZ_AUTO_UMA_MIN
            : K_SCENE_HIZ_AUTO_DGPU_MIN;
    bool want_hiz = false;
    if (g_scene.can_hiz_push) {
        if (g_scene.hiz_policy == SCENE_HIZ_ON) {
            want_hiz = true;
        } else if (g_scene.hiz_policy == SCENE_HIZ_AUTO) {
            bool tier_hiz = lighting_tier_config(lighting_get_tier())->prefer_scene_hiz;
            want_hiz = (g_scene.cur_work_items >= hiz_auto_min) || g_scene.any_skinned || tier_hiz;
        }
    }

    const bool need_offscreen = g_scene.visbuf_enabled || want_hiz;
    const bool screen_ok      = !need_offscreen ||
                                scene_targets_ensure(width, height, g_scene.visbuf_enabled, want_hiz) == 0;
    const bool use_hiz        = want_hiz && screen_ok;
    const bool use_visbuf     = g_scene.visbuf_enabled && screen_ok;

    if (use_hiz && g_scene.hiz_header_dirty) {
        vkCmdUpdateBuffer(cmd, g_scene.hiz_buf.buffer, g_scene.hiz_buf.offset,
                          sizeof(SceneHizHeader), &g_scene.hiz_hdr_cpu);
        VkMemoryBarrier2 up_bar = {
            .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask  = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        };
        VkDependencyInfo up_dep = {
            .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1u,
            .pMemoryBarriers    = &up_bar,
        };
        vkCmdPipelineBarrier2(cmd, &up_dep);
        g_scene.hiz_header_dirty = false;
    }

    // Flush any GPU-side pre-cull instructions enqueued during submission
    // (e.g., GPU_OP_AVBD_TO_SCENE_DEFORM writing live soft-body displacements into deform_slots[]).
    (void)gpu_exec_record(cmd);

    const uint64_t slot_bda = scene_cull_slot_bda(g_scene.frame_slot);
    const VkDeviceSize slot_off = scene_cull_slot_buf_offset(g_scene.frame_slot);
    SceneCullSlot *cslot_hdr = scene_cull_slot_cpu(g_scene.frame_slot);
    memset(cslot_hdr, 0, offsetof(SceneCullSlot, phase1_cmds));
    cslot_hdr->active_meshlets = g_scene.cur_work_items;

    const uint32_t cull_wgs = (g_scene.cur_work_items + 255u) / 256u;

    SceneCullPush cull_p1 = {
        .meshlets_bda  = g_scene.geom_slab.address + K_SCENE_SLAB_OFF_MESHLETS,
        .cull_slot_bda = slot_bda,
        .hiz_bda       = use_hiz ? g_scene.hiz_buf.address : 0ull,
        .qx            = g_scene.cur_view.qx,
        .qy            = g_scene.cur_view.qy,
        .qz            = g_scene.cur_view.qz,
        .qw            = g_scene.cur_view.qw,
        .cam_x         = g_scene.cur_view.cam_x,
        .cam_y         = g_scene.cur_view.cam_y,
        .cam_z         = g_scene.cur_view.cam_z,
        .zoom          = g_scene.cur_view.zoom,
        .width         = width,
        .height        = height,
        .work_count    = g_scene.cur_work_items,
        .phase         = 0u,
        .enable_hiz    = use_hiz ? 1u : 0u,
        .persp         = g_scene.cur_view.persp,
    };
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_scene.cull_pipe);
    vulkan_cmd_push(cmd, g_scene.cull_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof cull_p1, &cull_p1);
    vkCmdDispatch(cmd, cull_wgs, 1u, 1u);

    // Autonomous GPU 4-Cascade Shadow Meshlet Culling (runs in parallel across cascades,
    // replacing the CPU per-instance frustum loop in scene_draw_shadow with DrawIndirectCount).
    const bool full_indirect = g_scene.vk->device_info.supports_draw_indirect_count &&
                               g_scene.vk->device_info.supports_multi_draw_indirect &&
                               g_scene.vk->device_info.supports_draw_indirect_first_instance;
    float sun_dir[3] = { 0.0f, 0.0f, 1.0f };
    uint32_t csm_cascades = 0u;
    if (full_indirect &&
        lighting_prepare_csm_plan(g_scene.shadow_clip_vps, sun_dir, &csm_cascades) &&
        csm_cascades > 0u && csm_cascades <= K_SCENE_MAX_SHADOW_CASCADES) {
        memcpy(cslot_hdr->shadow_vps, g_scene.shadow_clip_vps, sizeof cslot_hdr->shadow_vps);
        cslot_hdr->shadow_sun_dir[0] = sun_dir[0];
        cslot_hdr->shadow_sun_dir[1] = sun_dir[1];
        cslot_hdr->shadow_sun_dir[2] = sun_dir[2];
        cslot_hdr->shadow_sun_dir[3] = 0.0f;

        SceneCullPush cull_sh = cull_p1;
        cull_sh.phase      = 2u;
        cull_sh.enable_hiz = g_scene.any_real_two_sided ? 0u : 1u;
        vulkan_cmd_push(cmd, g_scene.cull_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof cull_sh, &cull_sh);
        vkCmdDispatch(cmd, cull_wgs, csm_cascades, 1u);

        g_scene.shadow_culled_this_frame = true;
        g_scene.shadow_cascade_count     = csm_cascades;
    }

    VkMemoryBarrier2 cull1_bar = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                         VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                         VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    };
    VkDependencyInfo cull1_dep = {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1u,
        .pMemoryBarriers    = &cull1_bar,
    };
    vkCmdPipelineBarrier2(cmd, &cull1_dep);

    if (!use_hiz && !use_visbuf) {
        g_scene.prepared_this_frame = true;
        g_scene.frame_counter++;
        return;
    }

    const bool unified = g_scene.vk->device_info.supports_unified_image_layouts;
    VkImageMemoryBarrier2 pre_p1_imgs[2] = {0};
    uint32_t n_pre_p1 = 0u;
    pre_p1_imgs[n_pre_p1++] = (VkImageMemoryBarrier2){
        .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask        = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                               VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
        .srcAccessMask       = 0u,
        .dstStageMask        = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                               VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
        .dstAccessMask       = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                               VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
        .oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout           = unified ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image               = g_scene.vis_depth.image,
        .subresourceRange    = { VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u },
    };
    if (use_visbuf) {
        pre_p1_imgs[n_pre_p1++] = (VkImageMemoryBarrier2){
            .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask        = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask       = 0u,
            .dstStageMask        = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstAccessMask       = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout           = unified ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image               = g_scene.vis_color.image,
            .subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u },
        };
    }
    VkDependencyInfo pre_p1_dep = {
        .sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = n_pre_p1,
        .pImageMemoryBarriers    = pre_p1_imgs,
    };
    vkCmdPipelineBarrier2(cmd, &pre_p1_dep);

    record_offscreen_pass(cmd, width, height, 0u, true);

    if (!use_hiz) {
        if (unified) {
            VkMemoryBarrier2 vis_mem = {
                .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                .srcStageMask  = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                .dstStageMask  = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            };
            VkDependencyInfo vis_dep = {
                .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                .memoryBarrierCount = 1u,
                .pMemoryBarriers    = &vis_mem,
            };
            vkCmdPipelineBarrier2(cmd, &vis_dep);
        } else {
            VkImageMemoryBarrier2 vis_to_read = {
                .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask        = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                .srcAccessMask       = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                .dstStageMask        = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                .dstAccessMask       = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                .oldLayout           = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                .newLayout           = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image               = g_scene.vis_color.image,
                .subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u },
            };
            VkDependencyInfo vis_read_dep = {
                .sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                .imageMemoryBarrierCount = 1u,
                .pImageMemoryBarriers    = &vis_to_read,
            };
            vkCmdPipelineBarrier2(cmd, &vis_read_dep);
        }
        g_scene.prepared_this_frame = true;
        g_scene.frame_counter++;
        return;
    }

    VkImageMemoryBarrier2 d_to_read = {
        .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask        = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
        .srcAccessMask       = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        .dstStageMask        = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask       = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
        .oldLayout           = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        .newLayout           = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image               = g_scene.vis_depth.image,
        .subresourceRange    = { VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u },
    };
    if (unified) {
        VkMemoryBarrier2 d_mem = {
            .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask  = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            .srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
        };
        VkDependencyInfo d_dep = {
            .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1u,
            .pMemoryBarriers    = &d_mem,
        };
        vkCmdPipelineBarrier2(cmd, &d_dep);
    } else {
        VkDependencyInfo d_read_dep = {
            .sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1u,
            .pImageMemoryBarriers    = &d_to_read,
        };
        vkCmdPipelineBarrier2(cmd, &d_read_dep);
    }

    record_hiz_pyramid(cmd, false);

    // Autonomous GPU-driven indirect dispatch sizing for Phase 2 Cull (0 WGs if rejected == 0).
    GpuExecInst p2_inst = gpu_exec_make_dispatch_1d(
        slot_bda + offsetof(SceneCullSlot, rejected_count),
        slot_bda + offsetof(SceneCullSlot, phase2_cull_cmd),
        256u, 1u, 1u, g_scene.cur_work_items, GPU_EXEC_FLAG_NONE);
    if (gpu_exec_enqueue(&p2_inst) && gpu_exec_record(cmd) > 0u) {
        SceneCullPush cull_p2 = cull_p1;
        cull_p2.phase = 1u;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_scene.cull_pipe);
        vulkan_cmd_push(cmd, g_scene.cull_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof cull_p2, &cull_p2);
        vkCmdDispatchIndirect(cmd, g_scene.cull_buf.buffer,
                              slot_off + offsetof(SceneCullSlot, phase2_cull_cmd));
    } else {
        SceneCullPush cull_p2 = cull_p1;
        cull_p2.phase = 1u;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_scene.cull_pipe);
        vulkan_cmd_push(cmd, g_scene.cull_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof cull_p2, &cull_p2);
        vkCmdDispatch(cmd, cull_wgs, 1u, 1u);
    }
    vkCmdPipelineBarrier2(cmd, &cull1_dep);

    // Autonomous GPU-driven conditional dispatch sizing for Phase-2 Hi-Z rebuild (0 WGs if phase2_draws == 0).
    const uint32_t hiz_wg_x = (g_scene.hiz_hdr_cpu.mips[0].width + 15u) / 16u;
    const uint32_t hiz_wg_y = (g_scene.hiz_hdr_cpu.mips[0].height + 15u) / 16u;
    GpuExecInst hiz_inst = gpu_exec_make_dispatch_cond(
        slot_bda + offsetof(SceneCullSlot, phase2_draw_count),
        slot_bda + offsetof(SceneCullSlot, hiz_rebuild_cmd),
        hiz_wg_x, hiz_wg_y, 1u, GPU_EXEC_FLAG_NONE);
    if (!gpu_exec_enqueue(&hiz_inst) || gpu_exec_record(cmd) == 0u) {
        cslot_hdr->hiz_rebuild_cmd = (VkDispatchIndirectCommand){ hiz_wg_x, hiz_wg_y, 1u };
    }

    if (unified) {
        VkMemoryBarrier2 att_mem = {
            .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .dstStageMask  = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                             VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            .dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                             VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        };
        VkDependencyInfo att_dep = {
            .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1u,
            .pMemoryBarriers    = &att_mem,
        };
        vkCmdPipelineBarrier2(cmd, &att_dep);
    } else {
        VkImageMemoryBarrier2 d_to_att = {
            .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask        = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask       = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .dstStageMask        = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                   VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            .dstAccessMask       = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                   VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .oldLayout           = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .newLayout           = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image               = g_scene.vis_depth.image,
            .subresourceRange    = { VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u },
        };
        VkDependencyInfo d_att_dep = {
            .sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = 1u,
            .pImageMemoryBarriers    = &d_to_att,
        };
        vkCmdPipelineBarrier2(cmd, &d_att_dep);
    }

    record_offscreen_pass(cmd, width, height, 1u, false);

    if (unified) {
        VkMemoryBarrier2 post_mem = {
            .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask  = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                             (use_visbuf ? VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT : 0ull),
            .srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                             (use_visbuf ? VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT : 0ull),
            .dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                             (use_visbuf ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : 0ull),
            .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
        };
        VkDependencyInfo post_dep = {
            .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1u,
            .pMemoryBarriers    = &post_mem,
        };
        vkCmdPipelineBarrier2(cmd, &post_dep);
    } else {
        VkImageMemoryBarrier2 post_p2_imgs[2] = {0};
        uint32_t n_post_p2 = 0u;
        post_p2_imgs[n_post_p2++] = d_to_read;
        if (use_visbuf) {
            post_p2_imgs[n_post_p2++] = (VkImageMemoryBarrier2){
                .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask        = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                .srcAccessMask       = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                .dstStageMask        = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                .dstAccessMask       = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                .oldLayout           = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                .newLayout           = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image               = g_scene.vis_color.image,
                .subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u },
            };
        }
        VkDependencyInfo post_p2_dep = {
            .sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .imageMemoryBarrierCount = n_post_p2,
            .pImageMemoryBarriers    = post_p2_imgs,
        };
        vkCmdPipelineBarrier2(cmd, &post_p2_dep);
    }

    record_hiz_pyramid(cmd, true);
    lighting_set_scene_hiz(g_scene.hiz_buf.address);
    g_scene.screen_last_pt      = g_scene.cur_signal_point;
    g_scene.used_hiz_this_frame = true;
    g_scene.prepared_this_frame = true;
    g_scene.frame_counter++;
}

void scene_draw_shadow(VkCommandBuffer cmd, const float light_clip_vp[16]) {
    if (!g_scene.ready || !g_scene.gpu_ready || cmd == VK_NULL_HANDLE ||
        light_clip_vp == nullptr || g_scene.cur_work_items == 0u ||
        g_scene.geom_slab.address == 0ull || g_scene.cull_buf.address == 0ull) {
        return;
    }
    if (!vulkan_gfx_bind(g_scene.vk, cmd, &g_scene.shadow_gfx)) {
        return;
    }
    // Backface-cull solid shadow casters (scene_shadow.vert fixes flipped winding automatically).
    vkCmdSetCullMode(cmd, g_scene.any_real_two_sided ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT);

    int matched_cascade = -1;
    if (g_scene.shadow_culled_this_frame) {
        for (uint32_t c = 0u; c < g_scene.shadow_cascade_count; ++c) {
            if (memcmp(g_scene.shadow_clip_vps[c], light_clip_vp, 16u * sizeof(float)) == 0) {
                matched_cascade = (int)c;
                break;
            }
        }
    }

    SceneShadowPush push = {
        .meshlets_bda  = g_scene.geom_slab.address + K_SCENE_SLAB_OFF_MESHLETS,
        .vertices_bda  = g_scene.geom_slab.address + K_SCENE_SLAB_OFF_VERTICES,
        .triangles_bda = g_scene.geom_slab.address + K_SCENE_SLAB_OFF_TRIANGLES,
        .cull_slot_bda = scene_cull_slot_bda(g_scene.frame_slot),
        .indirect_mode = (matched_cascade >= 0) ? 1u : 0u,
    };
    memcpy(push.light_vp, light_clip_vp, sizeof push.light_vp);
    vulkan_cmd_push(cmd, g_scene.shadow_layout, VK_SHADER_STAGE_VERTEX_BIT, sizeof push, &push);

    if (matched_cascade >= 0) {
        const VkDeviceSize base_off  = scene_cull_slot_buf_offset(g_scene.frame_slot);
        const VkDeviceSize cmds_off  = base_off + offsetof(SceneCullSlot, shadow_cmds) +
                                       (VkDeviceSize)(uint32_t)matched_cascade *
                                           K_SCENE_MAX_SHADOW_DRAWS * sizeof(SceneDrawIndirectCmd);
        const VkDeviceSize count_off = base_off + offsetof(SceneCullSlot, shadow_draw_count) +
                                       (VkDeviceSize)(uint32_t)matched_cascade * sizeof(uint32_t);
        vkCmdDrawIndirectCount(cmd, g_scene.cull_buf.buffer, cmds_off,
                               g_scene.cull_buf.buffer, count_off,
                               g_scene.cur_work_items, sizeof(SceneDrawIndirectCmd));
        return;
    }

    // Fallback path for non-CSM external shadow matrices.
    vkCmdDraw(cmd, K_SCENE_MESHLET_MAX_TRIS * 3u, g_scene.cur_work_items, 0u, 0u);
}

static void draw_translucent_pass(VkCommandBuffer cmd, uint32_t width, uint32_t height) {
    if (g_scene.cur_blend_items == 0u) {
        return;
    }
    uint32_t tier = (uint32_t)lighting_get_tier();
    if (tier > 2u) tier = 2u;
    const bool dbg = (lighting_debug_view() != LIGHTING_DEBUG_LIT);
    VulkanGfxLive *blend_pipe = dbg ? &g_scene.meshlet_blend_debug_gfx[tier]
                                    : &g_scene.meshlet_blend_gfx[tier];
    if (!vulkan_gfx_bind(g_scene.vk, cmd, blend_pipe)) {
        return;
    }
    lighting_bind_shadow(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_scene.meshlet_layout);
    bind_bindless_set(cmd, g_scene.meshlet_layout);
    SceneDrawPush push = {
        .meshlets_bda   = g_scene.geom_slab.address + K_SCENE_SLAB_OFF_MESHLETS,
        .vertices_bda   = g_scene.geom_slab.address + K_SCENE_SLAB_OFF_VERTICES,
        .triangles_bda  = g_scene.geom_slab.address + K_SCENE_SLAB_OFF_TRIANGLES,
        .cull_slot_bda  = scene_cull_slot_bda(g_scene.frame_slot),
        .pbr_mats_bda   = texture_materials_bda(),
        .width          = width,
        .height         = height,
        .phase_cmd_mode = 3u,
        .draw_flags     = 1u,
        .view           = g_scene.cur_view,
    };
    vulkan_cmd_push(cmd, g_scene.meshlet_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                    sizeof push, &push);
    vkCmdDraw(cmd, K_SCENE_MESHLET_MAX_TRIS * 3u, g_scene.cur_blend_items, 0u, 0u);
}

void scene_draw_opaque(VkCommandBuffer cmd, uint32_t width, uint32_t height) {
    if (!g_scene.ready || !g_scene.prepared_this_frame || cmd == VK_NULL_HANDLE ||
        width == 0u || height == 0u || g_scene.cur_work_items == 0u) {
        return;
    }

    if (g_scene.visbuf_enabled && g_scene.vis_color.view != VK_NULL_HANDLE) {
        if (vulkan_gfx_bind(g_scene.vk, cmd, &g_scene.resolve_gfx)) {
            SceneDrawPush push = {
                .meshlets_bda   = g_scene.geom_slab.address + K_SCENE_SLAB_OFF_MESHLETS,
                .vertices_bda   = g_scene.geom_slab.address + K_SCENE_SLAB_OFF_VERTICES,
                .triangles_bda  = g_scene.geom_slab.address + K_SCENE_SLAB_OFF_TRIANGLES,
                .cull_slot_bda  = scene_cull_slot_bda(g_scene.frame_slot),
                .pbr_mats_bda   = texture_materials_bda(),
                .width          = width,
                .height         = height,
                .phase_cmd_mode = 0u,
                .draw_flags     = g_scene.any_two_sided ? 1u : 0u,
                .view           = g_scene.cur_view,
            };
            cmd_push_resolve_descriptors(cmd, g_scene.resolve_layout, g_scene.vis_color.view);
            bind_bindless_set(cmd, g_scene.resolve_layout);
            vulkan_cmd_push(cmd, g_scene.resolve_layout,
                            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                            sizeof push, &push);
            vkCmdDraw(cmd, 3u, 1u, 0u, 0u);
            g_scene.screen_last_pt = g_scene.cur_signal_point;
        }
    } else {
        // Always-on MSAA Depth Pre-Pass (0 fragment work): primes exact Reverse-Z depth
        // for 100% of solid opaque single-sided (+ flipped) and two-sided geometry so Intel Xe
        // Hardware Early-Z discards overdraw before the heavy PBR+POM+PCSS+SSR+GI shader runs!
        bool did_zpre = false;
        if (vulkan_gfx_bind(g_scene.vk, cmd, &g_scene.zpre_gfx)) {
            vkCmdSetCullMode(cmd, VK_CULL_MODE_BACK_BIT);
            emit_indirect_draws(cmd, g_scene.draw_layout, 0u, width, height, 2u);
            if (g_scene.used_hiz_this_frame) {
                emit_indirect_draws(cmd, g_scene.draw_layout, 1u, width, height, 2u);
            }
            if (g_scene.any_real_two_sided) {
                vkCmdSetCullMode(cmd, VK_CULL_MODE_NONE);
                emit_indirect_draws(cmd, g_scene.draw_layout, 0u, width, height, 4u);
                if (g_scene.used_hiz_this_frame) {
                    emit_indirect_draws(cmd, g_scene.draw_layout, 1u, width, height, 4u);
                }
            }
            did_zpre = true;
        }

        uint32_t tier = (uint32_t)lighting_get_tier();
        if (tier > 2u) tier = 2u;
        const bool dbg = (lighting_debug_view() != LIGHTING_DEBUG_LIT);
        const uint32_t feat = (lighting_active_light_count() > 0u ? 1u : 0u) |
                              (g_scene.any_adv_mat ? 2u : 0u) |
                              (g_scene.any_pom ? 4u : 0u);

        VulkanGfxLive *solid_pipe = dbg ? &g_scene.meshlet_debug_gfx[tier]
                                        : &g_scene.meshlet_opaque_gfx[tier][feat];
        if (vulkan_gfx_bind(g_scene.vk, cmd, solid_pipe)) {
            lighting_bind_shadow(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_scene.meshlet_layout);
            bind_bindless_set(cmd, g_scene.meshlet_layout);

            // Pass 1: Solid single-sided (+ flipped winding fixed in VS -> hardware BACK cull, 0 discard!)
            vkCmdSetCullMode(cmd, VK_CULL_MODE_BACK_BIT);
            vkCmdSetDepthWriteEnable(cmd, did_zpre ? VK_FALSE : VK_TRUE);
            vkCmdSetDepthCompareOp(cmd, VK_COMPARE_OP_GREATER_OR_EQUAL);
            emit_indirect_draws(cmd, g_scene.meshlet_layout, 0u, width, height, 2u);
            if (g_scene.used_hiz_this_frame) {
                emit_indirect_draws(cmd, g_scene.meshlet_layout, 1u, width, height, 2u);
            }

            // Pass 2: Solid real two-sided (hardware NONE cull, still 0 discard!)
            if (g_scene.any_real_two_sided) {
                vkCmdSetCullMode(cmd, VK_CULL_MODE_NONE);
                emit_indirect_draws(cmd, g_scene.meshlet_layout, 0u, width, height, 4u);
                if (g_scene.used_hiz_this_frame) {
                    emit_indirect_draws(cmd, g_scene.meshlet_layout, 1u, width, height, 4u);
                }
            }
        }

        // Pass 3: Alpha-mask cutouts ONLY when present in the frame (isolated alpha-discard pipeline)
        if (g_scene.any_alpha_mask) {
            VulkanGfxLive *alpha_pipe = dbg ? &g_scene.meshlet_debug_gfx[tier]
                                            : &g_scene.meshlet_alpha_gfx[tier];
            if (vulkan_gfx_bind(g_scene.vk, cmd, alpha_pipe)) {
                vkCmdSetCullMode(cmd, g_scene.any_two_sided ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT);
                vkCmdSetDepthWriteEnable(cmd, VK_TRUE);
                vkCmdSetDepthCompareOp(cmd, VK_COMPARE_OP_GREATER_OR_EQUAL);
                lighting_bind_shadow(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_scene.meshlet_layout);
                bind_bindless_set(cmd, g_scene.meshlet_layout);
                const uint32_t alpha_flags = 8u | (g_scene.any_two_sided ? 1u : 0u);
                emit_indirect_draws(cmd, g_scene.meshlet_layout, 0u, width, height, alpha_flags);
                if (g_scene.used_hiz_this_frame) {
                    emit_indirect_draws(cmd, g_scene.meshlet_layout, 1u, width, height, alpha_flags);
                }
            }
        }
    }
}

void scene_draw_translucent(VkCommandBuffer cmd, uint32_t width, uint32_t height) {
    if (!g_scene.ready || !g_scene.prepared_this_frame || cmd == VK_NULL_HANDLE ||
        width == 0u || height == 0u || g_scene.cur_blend_items == 0u) {
        return;
    }
    draw_translucent_pass(cmd, width, height);
}

void scene_get_stats(SceneBenchStats *out_stats) {
    if (out_stats == nullptr) {
        return;
    }
    *out_stats = (SceneBenchStats){0};
    if (!g_scene.ready) {
        return;
    }

    out_stats->registered_meshes = g_scene.mesh_count;
    out_stats->slab_meshlets     = g_scene.slab_ml_cursor;
    out_stats->slab_bytes        = (uint64_t)g_scene.slab_ml_cursor * sizeof(SceneMeshlet) +
                                   (uint64_t)g_scene.slab_vx_cursor * sizeof(ScenePackedVertex) +
                                   (uint64_t)g_scene.slab_tr_cursor * sizeof(uint32_t);
    out_stats->hiz_bytes         = g_scene.hiz_buf.bytes;
    out_stats->active_instances  = g_scene.cur_instances;
    out_stats->hiz_mips          = g_scene.hiz_hdr_cpu.mip_count;
    out_stats->visbuf_enabled    = g_scene.visbuf_enabled;
    out_stats->hiz_enabled       = g_scene.used_hiz_this_frame;

    if (g_scene.cur_work_items > 0u && g_scene.cull_buf.map != nullptr && g_scene.frame_counter > 0u) {
        uint64_t retired_seq = g_scene.frame_counter >= 3u ? (g_scene.frame_counter - 3u) : 0u;
        const SceneCullSlot *ret = scene_cull_slot_cpu((uint32_t)(retired_seq % K_SCENE_CULL_RING_SLOTS));
        out_stats->active_meshlets  = ret->active_meshlets;
        out_stats->phase1_draws     = ret->phase1_draw_count;
        out_stats->phase2_draws     = ret->phase2_draw_count;
        out_stats->visible_meshlets = ret->phase1_draw_count + ret->phase2_draw_count;
        out_stats->cone_culled      = ret->cone_culled;
        out_stats->frustum_culled   = ret->frustum_culled;
        out_stats->hiz_culled       = ret->hiz_culled;
    }
}
