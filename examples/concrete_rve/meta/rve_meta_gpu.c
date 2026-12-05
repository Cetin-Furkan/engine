#include "meta/rve_meta_gpu.h"
#include "vulkan/pipe.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

alignas(uint32_t) static const unsigned char k_meta_gen_seed_spv[] = {
#embed "rve_gen_seed.comp.spv"
};
alignas(uint32_t) static const unsigned char k_meta_grid_clear_spv[] = {
#embed "rve_meta_grid_clear.comp.spv"
};
alignas(uint32_t) static const unsigned char k_meta_grid_insert_spv[] = {
#embed "rve_meta_grid_insert.comp.spv"
};
alignas(uint32_t) static const unsigned char k_meta_nsa_cmp_spv[] = {
#embed "rve_meta_nsa_cmp_engram.comp.spv"
};
alignas(uint32_t) static const unsigned char k_meta_dil_spv[] = {
#embed "rve_meta_dilatation.comp.spv"
};
alignas(uint32_t) static const unsigned char k_meta_itz_spv[] = {
#embed "rve_meta_itz_eval.comp.spv"
};
alignas(uint32_t) static const unsigned char k_meta_frc_spv[] = {
#embed "rve_meta_force.comp.spv"
};
alignas(uint32_t) static const unsigned char k_meta_grain_spv[] = {
#embed "rve_meta_grain_step.comp.spv"
};
alignas(uint32_t) static const unsigned char k_meta_int_spv[] = {
#embed "rve_meta_integrate.comp.spv"
};
alignas(uint32_t) static const unsigned char k_meta_red_box_spv[] = {
#embed "rve_meta_reduce_boxes.comp.spv"
};
alignas(uint32_t) static const unsigned char k_meta_red_glob_spv[] = {
#embed "rve_meta_reduce_global.comp.spv"
};
alignas(uint32_t) static const unsigned char k_meta_l2_macro_spv[] = {
#embed "rve_meta_l2_macro.comp.spv"
};

static_assert(sizeof k_meta_gen_seed_spv    % 4u == 0u, "spv align");
static_assert(sizeof k_meta_grid_clear_spv  % 4u == 0u, "spv align");
static_assert(sizeof k_meta_grid_insert_spv % 4u == 0u, "spv align");
static_assert(sizeof k_meta_nsa_cmp_spv     % 4u == 0u, "spv align");
static_assert(sizeof k_meta_dil_spv         % 4u == 0u, "spv align");
static_assert(sizeof k_meta_itz_spv         % 4u == 0u, "spv align");
static_assert(sizeof k_meta_frc_spv         % 4u == 0u, "spv align");
static_assert(sizeof k_meta_grain_spv       % 4u == 0u, "spv align");
static_assert(sizeof k_meta_int_spv         % 4u == 0u, "spv align");
static_assert(sizeof k_meta_red_box_spv     % 4u == 0u, "spv align");
static_assert(sizeof k_meta_red_glob_spv    % 4u == 0u, "spv align");
static_assert(sizeof k_meta_l2_macro_spv    % 4u == 0u, "spv align");

typedef struct RveMetaMeshGenPush {
    uint64_t specs_bda;
    uint64_t recipes_bda;
    uint64_t hulls_bda;
    uint64_t verts_bda;
    uint32_t grain_count;
    uint32_t pad0;
} RveMetaMeshGenPush;
static_assert(sizeof(RveMetaMeshGenPush) == 40u, "RveMetaMeshGenPush must be 40B");

static void emit_meta_barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier2 mb = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    };
    VkDependencyInfo dep = {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1u,
        .pMemoryBarriers    = &mb,
    };
    vkCmdPipelineBarrier2(cmd, &dep);
}

static int make_meta_layout(VulkanContext *vk, uint32_t bytes, VkPipelineLayout *out) {
    VkPushConstantRange pr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset     = 0u,
        .size       = bytes,
    };
    VkPipelineLayoutCreateInfo ci = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1u,
        .pPushConstantRanges    = &pr,
    };
    return (vkCreatePipelineLayout(vk->device, &ci, nullptr, out) == VK_SUCCESS) ? 0 : -1;
}

static int alloc_meta_buf(VulkanContext *vk, size_t *total_bytes, VkDeviceSize bytes,
                          bool host, DaBuffer *out) {
    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkDeviceSize sz = (bytes > 0u) ? bytes : 64u;
    if (da_buffer_create(vk, sz, usage, host, out) != 0) {
        return -1;
    }
    *total_bytes += (size_t)sz;
    return 0;
}

static uint32_t pack_rve_mla_bonds(const RveMesostructure *m, RveMlaBondGpu *out_bonds) {
    uint32_t total_packed = 0u;
    for (uint32_t i = 0u; i < m->node_count; ++i) {
        const RveNodeGpu *ni = &m->nodes[i];
        RveMlaBondGpu *dst = &out_bonds[(size_t)i * RVE_MLA_BINDER_NBRS];
        if (ni->node_type != RVE_NODE_BINDER) {
            continue;
        }
        uint32_t ix = i % m->gx;
        uint32_t iz = (i / m->gx) % m->gz;
        uint32_t iy = i / (m->gx * m->gz);

        const RveBondGpu *src = &m->bonds[(size_t)i * RVE_MAX_BINDER_NBRS];
        typedef struct RveCand {
            uint32_t pk_topo;
            uint32_t is_win;
            float    dist;
        } RveCand;
        RveCand cands[RVE_MAX_BINDER_NBRS];
        uint32_t cn = 0u;

        uint32_t cnt = ni->bond_count;
        if (cnt > RVE_MAX_BINDER_NBRS) cnt = RVE_MAX_BINDER_NBRS;
        for (uint32_t k = 0u; k < cnt; ++k) {
            uint32_t j = src[k].nbr_idx;
            if (j >= m->node_count) continue;
            uint32_t jx = j % m->gx;
            uint32_t jz = (j / m->gx) % m->gz;
            uint32_t jy = j / (m->gx * m->gz);
            int32_t  dxi = (int32_t)jx - (int32_t)ix;
            int32_t  dyi = (int32_t)jy - (int32_t)iy;
            int32_t  dzi = (int32_t)jz - (int32_t)iz;
            if (dxi < -2 || dxi > 2 || dyi < -2 || dyi > 2 || dzi < -2 || dzi > 2) {
                continue;
            }
            uint32_t win = ((dxi * dxi + dyi * dyi + dzi * dzi) <= 2) ? 1u : 0u;
            uint32_t dx_u = (uint32_t)(dxi + 2) & 7u;
            uint32_t dy_u = (uint32_t)(dyi + 2) & 7u;
            uint32_t dz_u = (uint32_t)(dzi + 2) & 7u;

            float eff_norm = fminf(fmaxf(src[k].eff_scale * 0.5f, 0.0f), 1.0f);
            uint32_t eff_u16 = (uint32_t)lroundf(eff_norm * 65535.0f) & 0xFFFFu;
            float rest_norm = fminf(fmaxf(src[k].rest_len / fmaxf(m->horizon_m, 1.0e-6f), 0.0f), 1.0f);
            uint32_t rest_q6 = (uint32_t)lroundf(rest_norm * 63.0f) & 0x3Fu;

            uint32_t pk_topo = dx_u | (dy_u << 3u) | (dz_u << 6u) |
                               (win << 9u) | (eff_u16 << 10u) | (rest_q6 << 26u);
            cands[cn++] = (RveCand){
                .pk_topo = pk_topo,
                .is_win  = win,
                .dist    = src[k].rest_len,
            };
        }
        // Sort inner win bonds first, then ascending rest_len
        for (uint32_t a = 1u; a < cn; ++a) {
            RveCand key = cands[a];
            uint32_t b = a;
            while (b > 0u) {
                bool swap = (cands[b - 1u].is_win < key.is_win) ||
                            (cands[b - 1u].is_win == key.is_win && cands[b - 1u].dist > key.dist);
                if (!swap) break;
                cands[b] = cands[b - 1u];
                --b;
            }
            cands[b] = key;
        }
        uint32_t keep = (cn < RVE_MLA_BINDER_NBRS) ? cn : RVE_MLA_BINDER_NBRS;
        for (uint32_t k = 0u; k < keep; ++k) {
            dst[k] = (RveMlaBondGpu){ .pk_topo = cands[k].pk_topo, .pk_state = 0u };
        }
        total_packed += keep;
    }
    return total_packed;
}

static void build_local_grain_lists(const RveMesostructure *m, RveMetaBoxStateGpu *mboxes,
                                    uint32_t *out_ids, uint32_t max_ids, uint32_t *out_total) {
    uint32_t cursor = 0u;
    const float hx = 0.5f * (float)m->nx * m->box_size_m;
    const float hz = 0.5f * (float)m->nz * m->box_size_m;
    const float pad = m->spacing_m * 2.0f;

    for (uint32_t b = 0u; b < m->box_count; ++b) {
        uint32_t bx = b % m->nx;
        uint32_t bz = (b / m->nx) % m->nz;
        uint32_t by = b / (m->nx * m->nz);

        float cx = -hx + ((float)bx + 0.5f) * m->box_size_m;
        float cy = ((float)by + 0.5f) * m->box_size_m;
        float cz = -hz + ((float)bz + 0.5f) * m->box_size_m;
        float half_b = 0.5f * m->box_size_m + pad;

        uint32_t off = cursor;
        uint32_t cnt = 0u;
        for (uint32_t g = 0u; g < m->grain_count; ++g) {
            const RveGrainGpu *gr = &m->grains[g];
            float dx = fabsf(gr->pos[0] - cx);
            float dy = fabsf(gr->pos[1] - cy);
            float dz = fabsf(gr->pos[2] - cz);
            if (dx <= half_b + gr->radius && dy <= half_b + gr->radius && dz <= half_b + gr->radius) {
                if (cursor < max_ids) {
                    out_ids[cursor++] = g;
                    cnt++;
                }
            }
        }
        mboxes[b].local_grain_off = off;
        mboxes[b].local_grain_cnt = cnt;
        mboxes[b].k_eff_scale     = 1.0f;
        mboxes[b].g_eff_scale     = 1.0f;
        mboxes[b].engram_alpha    = 1.0f;
        mboxes[b].flags_meta      = 1u;
    }
    *out_total = cursor;
}

static void fill_norm_quat(const float q_in[4], float q_out[4]) {
    float q0 = q_in[0], q1 = q_in[1], q2 = q_in[2], q3 = q_in[3];
    float len = sqrtf(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
    if (!isfinite(len) || len < 1.0e-8f) {
        q_out[0] = 0.0f; q_out[1] = 0.0f; q_out[2] = 0.0f; q_out[3] = 1.0f;
    } else {
        float inv = 1.0f / len;
        q_out[0] = q0 * inv; q_out[1] = q1 * inv; q_out[2] = q2 * inv; q_out[3] = q3 * inv;
    }
}

static inline uint32_t pool_node_idx(uint32_t tmpl_idx, uint32_t slot, uint32_t gn,
                                     uint32_t gx, uint32_t gz) {
    uint32_t lx  = tmpl_idx % gn;
    uint32_t lz  = (tmpl_idx / gn) % gn;
    uint32_t ly  = tmpl_idx / (gn * gn);
    return (slot * gn + lx) + gx * (lz + gz * ly);
}

static int run_level2_macro(VulkanContext *vk, const RveGridConfig *cfg,
                            const RveEngramBank *engram_opt, uint32_t ablation_flags,
                            uint32_t steps, uint32_t export_stride,
                            RveMetaHeadlessResult *out_res) {
    // Synthesize calibrated 1x1x1 micro-RVE template for macro material & sparse micro-promotion pool
    RveGridConfig tmpl_cfg = *cfg;
    tmpl_cfg.nx = 1u;
    tmpl_cfg.ny = 1u;
    tmpl_cfg.nz = 1u;
    tmpl_cfg.base_spec.total_steps = (steps > 0u) ? steps : 60u;

    RveMesostructure tmpl = {0};
    if (rve_meso_build(&tmpl_cfg, &tmpl) != 0) {
        return -1;
    }

    const uint32_t nx = (cfg->nx >= 1u) ? cfg->nx : 4u;
    const uint32_t ny = (cfg->ny >= 1u) ? cfg->ny : 4u;
    const uint32_t nz = (cfg->nz >= 1u) ? cfg->nz : 4u;
    const uint32_t box_count = nx * ny * nz;
    if (box_count > RVE_L2_MAX_BOXES) {
        rve_meso_free(&tmpl);
        return -1;
    }

    const uint32_t promo_cap = ((ablation_flags & RVE_ABLATION_NO_CRACK_PROMOTE) != 0u || steps == 0u)
                             ? 0u : ((box_count < 8u) ? box_count : 8u);

    const RveBoxMatGpu mat0 = tmpl.box_mats[0];
    const float L_b         = tmpl.box_size_m;
    const float tmpl_dt_s   = tmpl.dt_s;
    const float dt          = (cfg->base_spec.dt_s > 1.0e-10f) ? cfg->base_spec.dt_s : (tmpl.dt_s * 4.0f);
    const uint32_t tmpl_grains  = tmpl.grain_count;
    const uint32_t tmpl_nodes   = tmpl.node_count;
    const uint32_t tmpl_act     = tmpl.active_node_count;
    const uint32_t tmpl_bonds   = tmpl.total_binder_bonds;
    const uint32_t tmpl_itz     = tmpl.itz_count;
    const uint32_t tmpl_anchors = tmpl.anchor_count;
    const uint32_t gn           = tmpl.grid_n;
    const float    spacing_m    = tmpl.spacing_m;
    const float    horizon_m    = tmpl.horizon_m;
    const float    part_vol     = tmpl.particle_vol;
    const float    m_ref        = tmpl.m_ref;

    RveGrainKinematics *tmpl_kins = calloc(tmpl_grains > 0u ? tmpl_grains : 1u, sizeof(RveGrainKinematics));
    if (tmpl_kins == nullptr) {
        rve_meso_free(&tmpl);
        return -1;
    }
    for (uint32_t g = 0u; g < tmpl_grains; ++g) {
        const RveGrainGpu *gr = &tmpl.grains[g];
        tmpl_kins[g] = (RveGrainKinematics){
            .grain_id        = g,
            .arch_id         = gr->arch_id,
            .is_sand         = gr->is_sand,
            .box_index       = 0u,
            .pos             = { gr->pos[0], gr->pos[1], gr->pos[2] },
            .radius          = gr->radius,
            .quat            = { gr->quat[0], gr->quat[1], gr->quat[2], gr->quat[3] },
            .itz_intact_frac = 1.0f,
        };
    }

    RveEngramBank bank = {0};
    if (engram_opt != nullptr) {
        bank = *engram_opt;
    } else {
        rve_engram_init_default(&cfg->base_spec, &bank);
    }

    size_t vram_bytes = 0u;
    DaBuffer mbox_buf = {0}, mats_buf = {0}, engram_buf = {0}, state_buf = {0};
    DaBuffer frames_buf = {0}, uniforms_buf = {0}, promo_slots_buf = {0};
    DaBuffer micro_nodes_buf = {0}, micro_fields_buf = {0}, micro_bonds_buf = {0}, micro_itz_buf = {0};
    DaBuffer micro_n_itz_buf = {0}, micro_g_itz_buf = {0}, micro_a_itz_buf = {0}, micro_anchors_buf = {0};
    DaBuffer micro_grains_buf[2] = {0}, micro_specs_buf = {0}, micro_recipes_buf = {0}, micro_hulls_buf = {0};
    DaBuffer micro_mats_buf = {0}, micro_meta_buf = {0}, micro_mbox_buf = {0}, micro_lg_buf = {0};
    DaBuffer micro_engrams_buf = {0}, micro_state_buf = {0}, micro_uniforms_buf = {0};

    VkPipelineLayout layout = VK_NULL_HANDLE, mesh_layout = VK_NULL_HANDLE;
    VkPipeline pipe_l2 = VK_NULL_HANDLE;
    VkPipeline pipe_seed = VK_NULL_HANDLE, pipe_clear = VK_NULL_HANDLE, pipe_insert = VK_NULL_HANDLE;
    VkPipeline pipe_dil = VK_NULL_HANDLE, pipe_itz = VK_NULL_HANDLE, pipe_frc = VK_NULL_HANDLE;
    VkPipeline pipe_grain = VK_NULL_HANDLE, pipe_int = VK_NULL_HANDLE, pipe_rbox = VK_NULL_HANDLE;

    if (make_meta_layout(vk, sizeof(RveMetaPush), &layout) != 0) {
        free(tmpl_kins);
        rve_meso_free(&tmpl);
        return -1;
    }
    VulkanComputePipeEx c_l2 = {
        .spv = k_meta_l2_macro_spv, .spv_bytes = sizeof k_meta_l2_macro_spv,
        .layout = layout, .require_full_subgroups = false,
    };
    pipe_l2 = vulkan_compute_pipeline_ex(vk, &c_l2);
    if (pipe_l2 == VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(vk->device, layout, nullptr);
        free(tmpl_kins);
        rve_meso_free(&tmpl);
        return -1;
    }

    const uint32_t frame_slots = 1u + RVE_L2_PROMO_SLOTS;
    int rc = 0;
    rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)box_count * sizeof(RveMacroBoxGpu), true, &mbox_buf);
    rc |= alloc_meta_buf(vk, &vram_bytes, sizeof(RveBoxMatGpu),                               true, &mats_buf);
    rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)RVE_ENGRAM_TOTAL * sizeof(RveEngramEntryGpu), true, &engram_buf);
    rc |= alloc_meta_buf(vk, &vram_bytes, sizeof(RveSimStateGpu),                             true, &state_buf);
    rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)frame_slots * sizeof(RveGroundTruthFrame), true, &frames_buf);
    rc |= alloc_meta_buf(vk, &vram_bytes, sizeof(RveMetaUniformsGpu),                         true, &uniforms_buf);
    rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)RVE_L2_PROMO_SLOTS * sizeof(RveL2PromoSlotGpu), true, &promo_slots_buf);
    if (rc != 0) {
        da_buffer_destroy(vk, &mbox_buf); da_buffer_destroy(vk, &mats_buf);
        da_buffer_destroy(vk, &engram_buf); da_buffer_destroy(vk, &state_buf);
        da_buffer_destroy(vk, &frames_buf); da_buffer_destroy(vk, &uniforms_buf);
        da_buffer_destroy(vk, &promo_slots_buf);
        vulkan_pipe_release(vk, pipe_l2);
        vkDestroyPipelineLayout(vk->device, layout, nullptr);
        free(tmpl_kins);
        rve_meso_free(&tmpl);
        return -1;
    }

    RveL2PromoSlotGpu *promo_slots_cpu = (RveL2PromoSlotGpu *)promo_slots_buf.map;
    for (uint32_t s = 0u; s < RVE_L2_PROMO_SLOTS; ++s) {
        promo_slots_cpu[s] = (RveL2PromoSlotGpu){ .macro_box_id = UINT32_MAX, .active = 0u };
    }

    RveMacroBoxGpu *mboxes = (RveMacroBoxGpu *)mbox_buf.map;
    const float hx = 0.5f * (float)nx * L_b;
    const float hz = 0.5f * (float)nz * L_b;
    const float V_b = L_b * L_b * L_b;
    const float K_0 = mat0.bulk_K * (1.0f + 0.35f * mat0.adhesion_stone);
    const float G_0 = mat0.shear_G * (1.0f + 0.35f * mat0.adhesion_sand);
    const float inv_m_b = 1.0f / fmaxf(mat0.density * V_b, 1.0e-8f);

    for (uint32_t by = 0u; by < ny; ++by) {
        for (uint32_t bz = 0u; bz < nz; ++bz) {
            for (uint32_t bx = 0u; bx < nx; ++bx) {
                uint32_t b = bx + nx * (bz + nz * by);
                float cx = -hx + ((float)bx + 0.5f) * L_b;
                float cy = ((float)by + 0.5f) * L_b;
                float cz = -hz + ((float)bz + 0.5f) * L_b;
                uint32_t bmask = 0u;
                if (bx == 0u)      bmask |= RVE_BMASK_X_NEG;
                if (bx + 1u == nx) bmask |= RVE_BMASK_X_POS;
                if (by == 0u)      bmask |= RVE_BMASK_Y_NEG;
                if (by + 1u == ny) bmask |= RVE_BMASK_Y_POS;
                if (bz == 0u)      bmask |= RVE_BMASK_Z_NEG;
                if (bz + 1u == nz) bmask |= RVE_BMASK_Z_POS;
                mboxes[b] = (RveMacroBoxGpu){
                    .pos        = { cx, cy, cz },
                    .inv_mass   = inv_m_b,
                    .rest_pos   = { cx, cy, cz },
                    .box_size_m = L_b,
                    .bmask      = bmask,
                    .k_eff      = K_0,
                    .g_eff      = G_0,
                    .engram_alpha = 1.0f,
                    .promo_slot = UINT32_MAX,
                };
            }
        }
    }
    memcpy(mats_buf.map, &mat0, sizeof(mat0));
    memcpy(engram_buf.map, bank.entries, sizeof(bank.entries));
    RveSimStateGpu init_st = { .platen_y = (float)ny * L_b };
    memcpy(state_buf.map, &init_st, sizeof(init_st));
    memset(frames_buf.map, 0, (size_t)frame_slots * sizeof(RveGroundTruthFrame));

    const float E_mat0_gpa = (9.0f * mat0.bulk_K * mat0.shear_G) /
                             fmaxf(3.0f * mat0.bulk_K + mat0.shear_G, 1.0f) * 1.0e-9f;
    float ref_p = fmaxf(cfg->base_spec.target_axial_stress_pa, fmaxf(cfg->base_spec.confining_pressure_pa, 2.0e7f));
    RveMetaUniformsGpu u = {
        .box_mats_bda        = mats_buf.address,
        .state_bda           = state_buf.address,
        .frames_bda          = frames_buf.address,
        .engram_table_bda    = engram_buf.address,
        .local_grain_ids_bda = promo_slots_buf.address,
        .macro_boxes_bda     = mbox_buf.address,
        .box_count           = box_count,
        .nx                  = nx,
        .ny                  = ny,
        .nz                  = nz,
        .load_mode           = (uint32_t)cfg->base_spec.load_mode,
        .total_steps         = steps,
        .solver_mode         = (uint32_t)RVE_SOLVER_META,
        .ablation_flags      = ablation_flags,
        .dt_s                = dt,
        .spacing_m           = spacing_m,
        .horizon_m           = horizon_m,
        .particle_vol        = part_vol,
        .target_strain       = cfg->base_spec.target_strain,
        .target_axial_pa     = cfg->base_spec.target_axial_stress_pa,
        .confining_pa        = cfg->base_spec.confining_pressure_pa,
        .platen_mu           = cfg->base_spec.platen_friction_mu,
        .box_size_m          = L_b,
        .m_ref               = m_ref,
        .seam_scale          = bank.hdr.default_E_gpa / fmaxf(E_mat0_gpa, 1.0f),
        .ref_pressure_pa     = ref_p,
        .top_count           = promo_cap,
        .bot_count           = (uint32_t)lroundf(fminf(fmaxf(bank.hdr.default_E_gpa, 1.0f), 60.0f)),
        .binder_class        = (uint32_t)cfg->base_spec.box.binder_strength,
        .pad_u0              = (engram_opt != nullptr && engram_opt->from_file) ? 4u : 0u,
        .engram_primes       = { 1021u, 1031u, 1039u, 1049u },
        .engram_offsets      = { 0u, 1021u, 2052u, 3091u },
    };
    memcpy(uniforms_buf.map, &u, sizeof(u));

    if (steps == 0u) {
        out_res->base.box_count        = box_count;
        out_res->base.grain_count      = box_count * tmpl_grains;
        out_res->base.node_count       = 0u;
        out_res->promoted_frac         = 0.0;
        out_res->base.total_vram_bytes = vram_bytes;
        out_res->base.kinematics       = calloc(out_res->base.grain_count > 0u ? out_res->base.grain_count : 1u, sizeof(RveGrainKinematics));
        for (uint32_t b = 0u; b < box_count && out_res->base.kinematics != nullptr; ++b) {
            for (uint32_t g = 0u; g < tmpl_grains; ++g) {
                RveGrainKinematics gk = tmpl_kins[g];
                gk.grain_id = b * tmpl_grains + g;
                gk.box_index = b;
                out_res->base.kinematics[gk.grain_id] = gk;
            }
        }
        da_buffer_destroy(vk, &mbox_buf); da_buffer_destroy(vk, &mats_buf);
        da_buffer_destroy(vk, &engram_buf); da_buffer_destroy(vk, &state_buf);
        da_buffer_destroy(vk, &frames_buf); da_buffer_destroy(vk, &uniforms_buf);
        da_buffer_destroy(vk, &promo_slots_buf);
        vulkan_pipe_release(vk, pipe_l2);
        vkDestroyPipelineLayout(vk->device, layout, nullptr);
        free(tmpl_kins);
        rve_meso_free(&tmpl);
        return 0;
    }

    const uint32_t micro_node_count   = promo_cap * tmpl_nodes;
    const uint32_t micro_grain_count  = promo_cap * tmpl_grains;
    const uint32_t micro_anchor_count = promo_cap * tmpl_anchors;
    const uint32_t micro_itz_count    = promo_cap * tmpl_itz;
    const uint32_t micro_gx           = (promo_cap > 0u) ? (promo_cap * gn) : gn;
    const uint32_t micro_gz           = gn;

    if (promo_cap > 0u) {
        if (make_meta_layout(vk, sizeof(RveMetaMeshGenPush), &mesh_layout) != 0) {
            rc = -1;
        }
        VulkanComputePipeEx c_seed = {
            .spv = k_meta_gen_seed_spv, .spv_bytes = sizeof k_meta_gen_seed_spv,
            .layout = mesh_layout, .require_full_subgroups = false,
        };
        VulkanComputePipeEx c_sim = { .layout = layout, .require_full_subgroups = false };
        if (rc == 0) {
            pipe_seed   = vulkan_compute_pipeline_ex(vk, &c_seed);
            c_sim.spv = k_meta_grid_clear_spv;  c_sim.spv_bytes = sizeof k_meta_grid_clear_spv;  pipe_clear  = vulkan_compute_pipeline_ex(vk, &c_sim);
            c_sim.spv = k_meta_grid_insert_spv; c_sim.spv_bytes = sizeof k_meta_grid_insert_spv; pipe_insert = vulkan_compute_pipeline_ex(vk, &c_sim);
            c_sim.spv = k_meta_dil_spv;         c_sim.spv_bytes = sizeof k_meta_dil_spv;         pipe_dil    = vulkan_compute_pipeline_ex(vk, &c_sim);
            c_sim.spv = k_meta_itz_spv;         c_sim.spv_bytes = sizeof k_meta_itz_spv;         pipe_itz    = vulkan_compute_pipeline_ex(vk, &c_sim);
            c_sim.spv = k_meta_frc_spv;         c_sim.spv_bytes = sizeof k_meta_frc_spv;         pipe_frc    = vulkan_compute_pipeline_ex(vk, &c_sim);
            c_sim.spv = k_meta_grain_spv;       c_sim.spv_bytes = sizeof k_meta_grain_spv;       pipe_grain  = vulkan_compute_pipeline_ex(vk, &c_sim);
            c_sim.spv = k_meta_int_spv;         c_sim.spv_bytes = sizeof k_meta_int_spv;         pipe_int    = vulkan_compute_pipeline_ex(vk, &c_sim);
            c_sim.spv = k_meta_red_box_spv;     c_sim.spv_bytes = sizeof k_meta_red_box_spv;     pipe_rbox   = vulkan_compute_pipeline_ex(vk, &c_sim);
            if (!pipe_seed || !pipe_clear || !pipe_insert || !pipe_dil || !pipe_itz ||
                !pipe_frc || !pipe_grain || !pipe_int || !pipe_rbox) {
                rc = -1;
            }
        }
        const VkDeviceSize m_itz_sz = (VkDeviceSize)(micro_itz_count > 0u ? micro_itz_count : 1u);
        rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)micro_node_count * sizeof(RveNodeGpu), true, &micro_nodes_buf);
        rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)micro_node_count * sizeof(RveFieldGpu), true, &micro_fields_buf);
        rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)micro_node_count * RVE_MLA_BINDER_NBRS * sizeof(RveMlaBondGpu), true, &micro_bonds_buf);
        rc |= alloc_meta_buf(vk, &vram_bytes, m_itz_sz * sizeof(RveItzBondGpu), true, &micro_itz_buf);
        rc |= alloc_meta_buf(vk, &vram_bytes, m_itz_sz * sizeof(uint32_t), true, &micro_n_itz_buf);
        rc |= alloc_meta_buf(vk, &vram_bytes, m_itz_sz * sizeof(uint32_t), true, &micro_g_itz_buf);
        rc |= alloc_meta_buf(vk, &vram_bytes, m_itz_sz * sizeof(uint32_t), true, &micro_a_itz_buf);
        rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)micro_anchor_count * sizeof(RveGrainAnchorGpu), true, &micro_anchors_buf);
        rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)micro_grain_count * sizeof(RveGrainGpu), true, &micro_grains_buf[0]);
        rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)micro_grain_count * sizeof(RveGrainGpu), true, &micro_grains_buf[1]);
        rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)micro_grain_count * sizeof(RveGranShapeSpecGpu), true, &micro_specs_buf);
        rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)micro_grain_count * sizeof(RveGranRecipeGpu), true, &micro_recipes_buf);
        rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)micro_grain_count * sizeof(RveGranHullGpu), true, &micro_hulls_buf);
        rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)promo_cap * sizeof(RveBoxMatGpu), true, &micro_mats_buf);
        rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)promo_cap * sizeof(RveBoxMetaGpu), true, &micro_meta_buf);
        rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)promo_cap * sizeof(RveMetaBoxStateGpu), true, &micro_mbox_buf);
        rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)micro_grain_count * sizeof(uint32_t), true, &micro_lg_buf);
        rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)promo_cap * sizeof(RveEngramSample), true, &micro_engrams_buf);
        rc |= alloc_meta_buf(vk, &vram_bytes, sizeof(RveSimStateGpu), true, &micro_state_buf);
        rc |= alloc_meta_buf(vk, &vram_bytes, sizeof(RveMetaUniformsGpu), true, &micro_uniforms_buf);

        RveMlaBondGpu *tmpl_bonds_mla = calloc((size_t)tmpl_nodes * RVE_MLA_BINDER_NBRS, sizeof(RveMlaBondGpu));
        if (tmpl_bonds_mla == nullptr) rc = -1;
        if (rc == 0) {
            (void)pack_rve_mla_bonds(&tmpl, tmpl_bonds_mla);
            RveNodeGpu          *p_nodes  = (RveNodeGpu          *)micro_nodes_buf.map;
            RveFieldGpu         *p_fields = (RveFieldGpu         *)micro_fields_buf.map;
            RveMlaBondGpu       *p_bonds  = (RveMlaBondGpu       *)micro_bonds_buf.map;
            RveItzBondGpu       *p_itz    = (RveItzBondGpu       *)micro_itz_buf.map;
            uint32_t            *p_nitz   = (uint32_t            *)micro_n_itz_buf.map;
            uint32_t            *p_gitz   = (uint32_t            *)micro_g_itz_buf.map;
            uint32_t            *p_aitz   = (uint32_t            *)micro_a_itz_buf.map;
            RveGrainAnchorGpu   *p_anch   = (RveGrainAnchorGpu   *)micro_anchors_buf.map;
            RveGrainGpu         *p_gr0    = (RveGrainGpu         *)micro_grains_buf[0].map;
            RveGrainGpu         *p_gr1    = (RveGrainGpu         *)micro_grains_buf[1].map;
            RveGranShapeSpecGpu *p_specs  = (RveGranShapeSpecGpu *)micro_specs_buf.map;
            RveGranRecipeGpu    *p_rcp    = (RveGranRecipeGpu    *)micro_recipes_buf.map;
            RveGranHullGpu      *p_hulls  = (RveGranHullGpu      *)micro_hulls_buf.map;
            RveBoxMatGpu        *p_mats   = (RveBoxMatGpu        *)micro_mats_buf.map;
            RveBoxMetaGpu       *p_meta   = (RveBoxMetaGpu       *)micro_meta_buf.map;
            RveMetaBoxStateGpu  *p_mbox   = (RveMetaBoxStateGpu  *)micro_mbox_buf.map;
            uint32_t            *p_lg     = (uint32_t            *)micro_lg_buf.map;

            for (uint32_t s = 0u; s < promo_cap; ++s) {
                const float cx_shift = -0.5f * (float)(promo_cap - 1u) * L_b + (float)s * L_b;
                const uint32_t g_off   = s * tmpl_grains;
                const uint32_t a_off   = s * tmpl_anchors;
                const uint32_t itz_off = s * tmpl_itz;

                for (uint32_t i = 0u; i < tmpl_nodes; ++i) {
                    uint32_t dst_i = pool_node_idx(i, s, gn, micro_gx, micro_gz);
                    RveNodeGpu n = tmpl.nodes[i];
                    n.pos[0]      += cx_shift;
                    n.rest_pos[0] += cx_shift;
                    n.box_id       = s;
                    if (n.itz_cnt > 0u) n.itz_off += itz_off;
                    if (n.owner_grain != UINT32_MAX) n.owner_grain += g_off;
                    p_nodes[dst_i]  = n;
                    p_fields[dst_i] = tmpl.fields[i];
                    memcpy(&p_bonds[(size_t)dst_i * RVE_MLA_BINDER_NBRS],
                           &tmpl_bonds_mla[(size_t)i * RVE_MLA_BINDER_NBRS],
                           RVE_MLA_BINDER_NBRS * sizeof(RveMlaBondGpu));
                }
                for (uint32_t g = 0u; g < tmpl_grains; ++g) {
                    uint32_t g_dst = g_off + g;
                    RveGrainGpu gr = tmpl.grains[g];
                    uint32_t src_sp = gr.shape_id;
                    gr.pos[0]     += cx_shift;
                    gr.shape_id    = g_dst;
                    gr.box_id      = s;
                    gr.anchor_off += a_off;
                    gr.itz_off    += itz_off;
                    p_gr0[g_dst]   = gr;
                    p_gr1[g_dst]   = gr;
                    p_specs[g_dst] = tmpl.specs[src_sp];
                    p_rcp[g_dst]   = tmpl.recipes[src_sp];
                    p_hulls[g_dst] = tmpl.hulls[src_sp];
                    p_lg[g_dst]    = g_dst;
                }
                for (uint32_t a = 0u; a < tmpl_anchors; ++a) {
                    uint32_t a_dst = a_off + a;
                    RveGrainAnchorGpu an = tmpl.anchors[a];
                    an.world_pos[0] += cx_shift;
                    an.grain_id     += g_off;
                    an.itz_off      += itz_off;
                    p_anch[a_dst]    = an;
                }
                for (uint32_t k = 0u; k < tmpl_itz; ++k) {
                    uint32_t k_dst = itz_off + k;
                    RveItzBondGpu ib = tmpl.itz_bonds[k];
                    ib.node_idx    = pool_node_idx(ib.node_idx, s, gn, micro_gx, micro_gz);
                    ib.grain_id   += g_off;
                    ib.anchor_idx += a_off;
                    p_itz[k_dst]   = ib;
                    p_nitz[k_dst]  = tmpl.node_itz_idx[k] + itz_off;
                    p_gitz[k_dst]  = tmpl.grain_itz_idx[k] + itz_off;
                    p_aitz[k_dst]  = tmpl.anchor_itz_idx[k] + itz_off;
                }
                p_mats[s] = tmpl.box_mats[0];
                RveBoxMetaGpu bm = tmpl.box_meta[0];
                bm.center[0] += cx_shift;
                bm.grid_ox    = s * gn;
                bm.grid_oy    = 0u;
                bm.grid_oz    = 0u;
                bm.grid_n     = gn;
                p_meta[s]     = bm;
                p_mbox[s]     = (RveMetaBoxStateGpu){
                    .k_eff_scale     = 1.0f,
                    .g_eff_scale     = 1.0f,
                    .engram_alpha    = 1.0f,
                    .flags_meta      = 1u,
                    .local_grain_off = g_off,
                    .local_grain_cnt = tmpl_grains,
                    .promo_slot      = s,
                };
            }
            RveSimStateGpu mst = { .platen_y = L_b };
            memcpy(micro_state_buf.map, &mst, sizeof(mst));
            memset(micro_engrams_buf.map, 0, (size_t)promo_cap * sizeof(RveEngramSample));

            RveMetaUniformsGpu mu = {
                .nodes_bda          = micro_nodes_buf.address,
                .fields_bda         = micro_fields_buf.address,
                .bonds_bda          = micro_bonds_buf.address,
                .itz_bonds_bda      = micro_itz_buf.address,
                .node_itz_idx_bda   = micro_n_itz_buf.address,
                .grain_itz_idx_bda  = micro_g_itz_buf.address,
                .anchors_bda        = micro_anchors_buf.address,
                .specs_bda          = micro_specs_buf.address,
                .recipes_bda        = micro_recipes_buf.address,
                .hulls_bda          = micro_hulls_buf.address,
                .anchor_itz_idx_bda = micro_a_itz_buf.address,
                .box_mats_bda       = micro_mats_buf.address,
                .box_meta_bda       = micro_meta_buf.address,
                .state_bda          = micro_state_buf.address,
                .frames_bda         = frames_buf.address,
                .engrams_bda        = micro_engrams_buf.address,
                .meta_boxes_bda     = micro_mbox_buf.address,
                .engram_table_bda   = engram_buf.address,
                .local_grain_ids_bda= micro_lg_buf.address,
                .macro_boxes_bda    = promo_slots_buf.address,
                .node_count         = micro_node_count,
                .grain_count        = micro_grain_count,
                .anchor_count       = micro_anchor_count,
                .itz_count          = micro_itz_count,
                .box_count          = promo_cap,
                .nx                 = promo_cap,
                .ny                 = 1u,
                .nz                 = 1u,
                .grid_n             = gn,
                .gx                 = micro_gx,
                .gy                 = gn,
                .gz                 = micro_gz,
                .load_mode          = (uint32_t)cfg->base_spec.load_mode,
                .total_steps        = steps,
                .solver_mode        = (uint32_t)RVE_SOLVER_MLA_QUANT,
                .ablation_flags     = ablation_flags,
                .dt_s               = tmpl_dt_s,
                .spacing_m          = spacing_m,
                .horizon_m          = horizon_m,
                .particle_vol       = part_vol,
                .target_strain      = cfg->base_spec.target_strain,
                .target_axial_pa    = cfg->base_spec.target_axial_stress_pa,
                .confining_pa       = cfg->base_spec.confining_pressure_pa,
                .platen_mu          = cfg->base_spec.platen_friction_mu,
                .box_size_m         = L_b,
                .m_ref              = m_ref,
                .seam_scale         = 1.0f,
                .ref_pressure_pa    = ref_p,
                .top_count          = tmpl.top_count,
                .bot_count          = tmpl.bot_count,
                .binder_class       = (uint32_t)cfg->base_spec.box.binder_strength,
                .pad_u0             = 1u,
                .engram_primes      = { 1021u, 1031u, 1039u, 1049u },
                .engram_offsets     = { 0u, 1021u, 2052u, 3091u },
            };
            memcpy(micro_uniforms_buf.map, &mu, sizeof(mu));
        }
        free(tmpl_bonds_mla);
    }
    rve_meso_free(&tmpl);

    if (export_stride == 0u) export_stride = steps;
    uint32_t max_frames = (steps + export_stride - 1u) / export_stride + 1u;
    RveGroundTruthFrame *frames  = calloc(max_frames, sizeof(RveGroundTruthFrame));
    float (*fquats)[4]           = calloc(max_frames, sizeof(float[4]));
    RveGroundTruthFrame *bframes = calloc(box_count, sizeof(RveGroundTruthFrame));
    RveEngramSample     *engrams = calloc(box_count, sizeof(RveEngramSample));
    uint32_t tot_kins = box_count * tmpl_grains;
    RveGrainKinematics  *kins    = calloc(tot_kins > 0u ? tot_kins : 1u, sizeof(RveGrainKinematics));

    bool use_ts = (vk->device_info.graphics_ts_valid_bits > 0u && vk->device_info.limits.timestampPeriod > 0.0f);
    VkQueryPool qp = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    if (rc == 0 && frames && fquats && bframes && engrams && kins) {
        if (use_ts) {
            VkQueryPoolCreateInfo qci = {
                .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2u,
            };
            if (vkCreateQueryPool(vk->device, &qci, nullptr, &qp) != VK_SUCCESS) {
                qp = VK_NULL_HANDLE;
                use_ts = false;
            }
        }
        VkCommandBufferAllocateInfo cbai = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = vk->cmd_pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1u,
        };
        VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        if (vkAllocateCommandBuffers(vk->device, &cbai, &cmd) != VK_SUCCESS ||
            vkCreateFence(vk->device, &fci, nullptr, &fence) != VK_SUCCESS) {
            rc = -1;
        }
    } else {
        rc = -1;
    }

    if (rc != 0) {
        goto fail_l2;
    }

    double gpu_total_ms = 0.0;
    float  peak_axial   = 0.0f;
    float  peak_shear   = 0.0f;
    uint32_t frame_n    = 0u;
    uint32_t active_g   = 0u;
    const uint32_t wg_b = (box_count + 63u) / 64u;
    const uint32_t wg_m_nodes   = (micro_node_count  + 63u) / 64u;
    const uint32_t wg_m_grain16 = (micro_grain_count + 15u) / 16u;
    const uint32_t wg_m_anch    = (micro_anchor_count + 63u) / 64u;
    const uint32_t wg_m_itz     = (micro_itz_count > 0u) ? ((micro_itz_count + 63u) / 64u) : 1u;
    uint32_t step = 0u;

    while (step < steps) {
        uint32_t rem = steps - step;
        uint32_t to_next = export_stride - (step % export_stride);
        if (to_next > rem) to_next = rem;
        uint32_t chunk = (to_next > 16u) ? 16u : to_next;
        bool window_end = (chunk == to_next);

        if (vkResetFences(vk->device, 1u, &fence) != VK_SUCCESS ||
            vkResetCommandBuffer(cmd, 0u) != VK_SUCCESS) {
            goto fail_l2;
        }
        VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) goto fail_l2;

        if (use_ts) {
            vkCmdResetQueryPool(cmd, qp, 0u, 2u);
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, qp, 0u);
        }

        // Exact template recipes & hulls are uploaded directly for all promoted slots 0..promo_cap-1
        // so polyhedra match tmpl.anchors & tmpl.itz_bonds identically without re-hashing by g_dst!

        for (uint32_t s = 0u; s < chunk; ++s) {
            bool rec = window_end && (s + 1u == chunk);
            RveMetaPush push = {
                .uniforms_bda = uniforms_buf.address,
                .step_idx     = step,
                .total_steps  = steps,
                .record_flag  = rec ? 1u : 0u,
                .pass_param   = 0u,
            };
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_l2);
            vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof push, &push);
            vkCmdDispatch(cmd, wg_b, 1u, 1u);
            emit_meta_barrier(cmd);

            push.pass_param = 4u;
            vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof push, &push);
            vkCmdDispatch(cmd, wg_b, 1u, 1u);
            emit_meta_barrier(cmd);

            push.pass_param = 1u;
            vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof push, &push);
            vkCmdDispatch(cmd, wg_b, 1u, 1u);
            emit_meta_barrier(cmd);

            if (promo_cap > 0u) {
                push.pass_param = 3u;
                vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof push, &push);
                vkCmdDispatch(cmd, 1u, 1u, 1u);
                emit_meta_barrier(cmd);

                uint32_t src_g = active_g;
                uint32_t dst_g = active_g ^ 1u;
                RveMetaPush mpush = {
                    .uniforms_bda   = micro_uniforms_buf.address,
                    .grains_in_bda  = micro_grains_buf[src_g].address,
                    .grains_out_bda = micro_grains_buf[dst_g].address,
                    .step_idx       = step,
                    .total_steps    = steps,
                    .record_flag    = 1u,
                    .pass_param     = 0u,
                };
                vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof mpush, &mpush);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_clear);
                vkCmdDispatch(cmd, promo_cap, 1u, 1u);
                emit_meta_barrier(cmd);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_insert);
                vkCmdDispatch(cmd, wg_m_anch, 1u, 1u);
                emit_meta_barrier(cmd);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_dil);
                vkCmdDispatch(cmd, wg_m_nodes, 1u, 1u);
                emit_meta_barrier(cmd);

                if (micro_itz_count > 0u) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_itz);
                    vkCmdDispatch(cmd, wg_m_itz, 1u, 1u);
                    emit_meta_barrier(cmd);
                }

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_frc);
                vkCmdDispatch(cmd, wg_m_nodes, 1u, 1u);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_grain);
                vkCmdDispatch(cmd, wg_m_grain16, 1u, 1u);
                emit_meta_barrier(cmd);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_int);
                vkCmdDispatch(cmd, wg_m_nodes, 1u, 1u);
                emit_meta_barrier(cmd);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_rbox);
                vkCmdDispatch(cmd, promo_cap, 1u, 1u);
                emit_meta_barrier(cmd);

                active_g = dst_g;
            }

            if (rec) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_l2);
                push.pass_param = 2u;
                vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof push, &push);
                vkCmdDispatch(cmd, 1u, 1u, 1u);
                emit_meta_barrier(cmd);
            }
            step++;
        }

        if (use_ts) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, qp, 1u);
        }

        VkMemoryBarrier2 to_host = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .dstStageMask  = VK_PIPELINE_STAGE_2_HOST_BIT,
            .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
        };
        VkDependencyInfo dep_host = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1u, .pMemoryBarriers = &to_host,
        };
        vkCmdPipelineBarrier2(cmd, &dep_host);
        if (vkEndCommandBuffer(cmd) != VK_SUCCESS) goto fail_l2;

        VkCommandBufferSubmitInfo cbsi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cmd,
        };
        VkSubmitInfo2 si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
            .commandBufferInfoCount = 1u, .pCommandBufferInfos = &cbsi,
        };
        if (vkQueueSubmit2(vk->queues.graphics_queue, 1u, &si, fence) != VK_SUCCESS ||
            vkWaitForFences(vk->device, 1u, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
            goto fail_l2;
        }

        if (use_ts) {
            uint64_t ts[4] = {0};
            if (vkGetQueryPoolResults(vk->device, qp, 0u, 2u, sizeof ts, ts, sizeof(uint64_t) * 2u,
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) == VK_SUCCESS) {
                if (ts[1] != 0u && ts[3] != 0u && ts[2] >= ts[0]) {
                    gpu_total_ms += (double)(ts[2] - ts[0]) * (double)vk->device_info.limits.timestampPeriod * 1.0e-6;
                }
            }
        }

        if (window_end && frame_n < max_frames) {
            const RveGroundTruthFrame *gf = (const RveGroundTruthFrame *)frames_buf.map;
            RveGroundTruthFrame f = gf[0];
            f.sim_time_s = (double)f.step_index * (double)dt;
            float syy = fabsf(f.stress_voigt[1]);
            float sxy = fabsf(f.stress_voigt[3]);
            if (syy > peak_axial) peak_axial = syy;
            if (sxy > peak_shear) peak_shear = sxy;
            frames[frame_n] = f;

            bool got_quat = false;
            if (promo_cap > 0u) {
                const RveGrainGpu *mg = (const RveGrainGpu *)micro_grains_buf[active_g].map;
                for (uint32_t s = 0u; s < promo_cap && !got_quat; ++s) {
                    if (promo_slots_cpu[s].active != 0u) {
                        uint32_t g_pick = s * tmpl_grains;
                        for (uint32_t g = 0u; g < tmpl_grains; ++g) {
                            if (mg[s * tmpl_grains + g].is_sand == 0u) {
                                g_pick = s * tmpl_grains + g;
                                break;
                            }
                        }
                        fill_norm_quat(mg[g_pick].quat, fquats[frame_n]);
                        got_quat = true;
                    }
                }
            }
            if (!got_quat) {
                fquats[frame_n][0] = 0.0f; fquats[frame_n][1] = 0.0f;
                fquats[frame_n][2] = 0.0f; fquats[frame_n][3] = 1.0f;
            }
            frame_n++;
        }
    }

    uint32_t actual_slots = 0u;
    for (uint32_t s = 0u; s < promo_cap; ++s) {
        if (promo_slots_cpu[s].active != 0u) {
            actual_slots++;
        }
    }

    const RveGroundTruthFrame *gpu_frames   = (const RveGroundTruthFrame *)frames_buf.map;
    const RveEngramSample     *m_engrams    = (promo_cap > 0u) ? (const RveEngramSample *)micro_engrams_buf.map : nullptr;
    const RveGrainGpu         *m_grains     = (promo_cap > 0u) ? (const RveGrainGpu *)micro_grains_buf[active_g].map : nullptr;

    double fsum[3] = {0}, fabs_sum = 0.0;
    for (uint32_t b = 0u; b < box_count; ++b) {
        const RveMacroBoxGpu *mb = &mboxes[b];
        fsum[0] += (double)mb->force[0];
        fsum[1] += (double)mb->force[1];
        fsum[2] += (double)mb->force[2];
        fabs_sum += sqrt((double)mb->force[0]*mb->force[0] + (double)mb->force[1]*mb->force[1] + (double)mb->force[2]*mb->force[2]);

        bool is_promo = (mb->promo_slot < promo_cap) &&
                        (promo_slots_cpu[mb->promo_slot].active != 0u) &&
                        (gpu_frames[1u + mb->promo_slot].step_index > 0ull);
        if (is_promo) {
            uint32_t sl = mb->promo_slot;
            bframes[b] = gpu_frames[1u + sl];
            bframes[b].sim_time_s = (double)steps * (double)dt;
            bframes[b].box_index  = b;
            engrams[b] = m_engrams[sl];
            const float cx_slot = -0.5f * (float)(promo_cap - 1u) * L_b + (float)sl * L_b;
            for (uint32_t g = 0u; g < tmpl_grains; ++g) {
                const RveGrainGpu *gr = &m_grains[sl * tmpl_grains + g];
                kins[b * tmpl_grains + g] = (RveGrainKinematics){
                    .grain_id        = b * tmpl_grains + g,
                    .arch_id         = gr->arch_id,
                    .is_sand         = gr->is_sand,
                    .box_index       = b,
                    .pos             = { gr->pos[0] - cx_slot + mb->pos[0],
                                         gr->pos[1] - 0.5f * L_b + mb->pos[1],
                                         gr->pos[2] + mb->pos[2] },
                    .radius          = gr->radius,
                    .quat            = { gr->quat[0], gr->quat[1], gr->quat[2], gr->quat[3] },
                    .vel             = { gr->vel[0], gr->vel[1], gr->vel[2] },
                    .contact_load    = gr->contact_load,
                    .omega           = { gr->omega[0], gr->omega[1], gr->omega[2] },
                    .itz_intact_frac = gr->itz_intact_frac,
                };
            }
        } else {
            bframes[b] = (RveGroundTruthFrame){
                .step_index           = steps,
                .sim_time_s           = (double)steps * (double)dt,
                .box_index            = b,
                .grain_count          = tmpl_grains,
                .stress_voigt         = { mb->stress_voigt[0], mb->stress_voigt[1], mb->stress_voigt[2],
                                          mb->stress_voigt[3], mb->stress_voigt[4], mb->stress_voigt[5] },
                .volumetric_theta     = mb->vol_theta,
                .binder_mean_dmg      = mb->d_binder,
                .binder_crack_frac    = mb->d_binder,
                .itz_sand_crack_frac  = mb->d_itz_sand,
                .itz_stone_crack_frac = mb->d_itz_stone,
                .fabric_anisotropy    = mb->fabric_aniso,
            };
            float c11_b = mb->k_eff + (4.0f / 3.0f) * mb->g_eff;
            float c12_b = mb->k_eff - (2.0f / 3.0f) * mb->g_eff;
            float E_b = (9.0f * mat0.bulk_K * mat0.shear_G) / fmaxf(3.0f * mat0.bulk_K + mat0.shear_G, 1.0f);
            engrams[b] = (RveEngramSample){
                .stone_arch_id      = cfg->base_spec.box.stone_arch_id,
                .dominant_sand_arch = cfg->base_spec.box.sand_arch_base,
                .binder_class       = (uint32_t)cfg->base_spec.box.binder_strength,
                .load_mode          = (uint32_t)cfg->base_spec.load_mode,
                .binder_E_gpa       = E_b * 1.0e-9f,
                .binder_Gf          = mat0.fracture_Gf,
                .adhesion_sand      = mat0.adhesion_sand,
                .adhesion_stone     = mat0.adhesion_stone,
                .confining_p_mpa    = cfg->base_spec.confining_pressure_pa * 1.0e-6f,
                .stress_voigt       = { mb->stress_voigt[0], mb->stress_voigt[1], mb->stress_voigt[2],
                                        mb->stress_voigt[3], mb->stress_voigt[4], mb->stress_voigt[5] },
                .c_eff_diag         = { c11_b, c11_b, c11_b, mb->g_eff, mb->g_eff, mb->g_eff },
                .c_eff_off          = { c12_b, c12_b, c12_b },
                .d_binder           = mb->d_binder,
                .d_itz_sand         = mb->d_itz_sand,
                .d_itz_stone        = mb->d_itz_stone,
                .fabric_anisotropy  = mb->fabric_aniso,
            };
            for (uint32_t g = 0u; g < tmpl_grains; ++g) {
                RveGrainKinematics gk = tmpl_kins[g];
                gk.grain_id  = b * tmpl_grains + g;
                gk.box_index = b;
                gk.pos[0]   += mb->pos[0] - mb->rest_pos[0];
                gk.pos[1]   += mb->pos[1] - mb->rest_pos[1];
                gk.pos[2]   += mb->pos[2] - mb->rest_pos[2];
                gk.itz_intact_frac = 1.0f - fminf(1.0f, fmaxf(mb->d_itz_sand, mb->d_itz_stone));
                kins[gk.grain_id] = gk;
            }
        }
    }

    double fres = sqrt(fsum[0]*fsum[0] + fsum[1]*fsum[1] + fsum[2]*fsum[2]);
    out_res->newton3_residual        = (fabs_sum > 1.0e-6) ? (fres / fabs_sum) : 0.0;
    out_res->promoted_frac           = (double)actual_slots / (double)box_count;
    out_res->base.box_count          = box_count;
    out_res->base.grain_count        = tot_kins;
    out_res->base.node_count         = actual_slots * tmpl_nodes;
    out_res->base.active_node_count  = actual_slots * tmpl_act;
    out_res->base.binder_bond_count  = actual_slots * tmpl_bonds;
    out_res->base.itz_bond_count     = actual_slots * tmpl_itz;
    out_res->base.frame_count        = frame_n;
    out_res->base.total_vram_bytes   = vram_bytes;
    out_res->base.gpu_total_ms       = gpu_total_ms;
    out_res->base.gpu_ms_per_step    = gpu_total_ms / (double)steps;
    out_res->gpu_ns_step             = out_res->base.gpu_ms_per_step * 1.0e6;
    out_res->base.peak_axial_stress_pa = peak_axial;
    out_res->base.peak_shear_stress_pa = peak_shear;
    out_res->base.frames             = frames;
    out_res->base.frame_quats        = fquats;
    out_res->base.box_frames         = bframes;
    out_res->base.engrams            = engrams;
    out_res->base.kinematics         = kins;

    vkDestroyFence(vk->device, fence, nullptr);
    vkFreeCommandBuffers(vk->device, vk->cmd_pool, 1u, &cmd);
    if (qp != VK_NULL_HANDLE) vkDestroyQueryPool(vk->device, qp, nullptr);
    da_buffer_destroy(vk, &mbox_buf); da_buffer_destroy(vk, &mats_buf);
    da_buffer_destroy(vk, &engram_buf); da_buffer_destroy(vk, &state_buf);
    da_buffer_destroy(vk, &frames_buf); da_buffer_destroy(vk, &uniforms_buf);
    da_buffer_destroy(vk, &promo_slots_buf);
    da_buffer_destroy(vk, &micro_nodes_buf); da_buffer_destroy(vk, &micro_fields_buf);
    da_buffer_destroy(vk, &micro_bonds_buf); da_buffer_destroy(vk, &micro_itz_buf);
    da_buffer_destroy(vk, &micro_n_itz_buf); da_buffer_destroy(vk, &micro_g_itz_buf);
    da_buffer_destroy(vk, &micro_a_itz_buf); da_buffer_destroy(vk, &micro_anchors_buf);
    da_buffer_destroy(vk, &micro_grains_buf[0]); da_buffer_destroy(vk, &micro_grains_buf[1]);
    da_buffer_destroy(vk, &micro_specs_buf); da_buffer_destroy(vk, &micro_recipes_buf);
    da_buffer_destroy(vk, &micro_hulls_buf); da_buffer_destroy(vk, &micro_mats_buf);
    da_buffer_destroy(vk, &micro_meta_buf); da_buffer_destroy(vk, &micro_mbox_buf);
    da_buffer_destroy(vk, &micro_lg_buf); da_buffer_destroy(vk, &micro_engrams_buf);
    da_buffer_destroy(vk, &micro_state_buf); da_buffer_destroy(vk, &micro_uniforms_buf);
    {
        VkPipeline mpipes[10] = {
            pipe_l2, pipe_seed, pipe_clear, pipe_insert, pipe_dil,
            pipe_itz, pipe_frc, pipe_grain, pipe_int, pipe_rbox,
        };
        for (int k = 0; k < 10; ++k) {
            if (mpipes[k] != VK_NULL_HANDLE) vulkan_pipe_release(vk, mpipes[k]);
        }
    }
    if (layout      != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, layout, nullptr);
    if (mesh_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, mesh_layout, nullptr);
    free(tmpl_kins);
    return 0;

fail_l2:
    (void)vkDeviceWaitIdle(vk->device);
    if (fence != VK_NULL_HANDLE) vkDestroyFence(vk->device, fence, nullptr);
    if (cmd   != VK_NULL_HANDLE) vkFreeCommandBuffers(vk->device, vk->cmd_pool, 1u, &cmd);
    if (qp    != VK_NULL_HANDLE) vkDestroyQueryPool(vk->device, qp, nullptr);
    free(frames); free(fquats); free(bframes); free(engrams); free(kins);
    da_buffer_destroy(vk, &mbox_buf); da_buffer_destroy(vk, &mats_buf);
    da_buffer_destroy(vk, &engram_buf); da_buffer_destroy(vk, &state_buf);
    da_buffer_destroy(vk, &frames_buf); da_buffer_destroy(vk, &uniforms_buf);
    da_buffer_destroy(vk, &promo_slots_buf);
    da_buffer_destroy(vk, &micro_nodes_buf); da_buffer_destroy(vk, &micro_fields_buf);
    da_buffer_destroy(vk, &micro_bonds_buf); da_buffer_destroy(vk, &micro_itz_buf);
    da_buffer_destroy(vk, &micro_n_itz_buf); da_buffer_destroy(vk, &micro_g_itz_buf);
    da_buffer_destroy(vk, &micro_a_itz_buf); da_buffer_destroy(vk, &micro_anchors_buf);
    da_buffer_destroy(vk, &micro_grains_buf[0]); da_buffer_destroy(vk, &micro_grains_buf[1]);
    da_buffer_destroy(vk, &micro_specs_buf); da_buffer_destroy(vk, &micro_recipes_buf);
    da_buffer_destroy(vk, &micro_hulls_buf); da_buffer_destroy(vk, &micro_mats_buf);
    da_buffer_destroy(vk, &micro_meta_buf); da_buffer_destroy(vk, &micro_mbox_buf);
    da_buffer_destroy(vk, &micro_lg_buf); da_buffer_destroy(vk, &micro_engrams_buf);
    da_buffer_destroy(vk, &micro_state_buf); da_buffer_destroy(vk, &micro_uniforms_buf);
    {
        VkPipeline mpipes[10] = {
            pipe_l2, pipe_seed, pipe_clear, pipe_insert, pipe_dil,
            pipe_itz, pipe_frc, pipe_grain, pipe_int, pipe_rbox,
        };
        for (int k = 0; k < 10; ++k) {
            if (mpipes[k] != VK_NULL_HANDLE) vulkan_pipe_release(vk, mpipes[k]);
        }
    }
    if (layout      != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, layout, nullptr);
    if (mesh_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, mesh_layout, nullptr);
    free(tmpl_kins);
    return -1;
}

int rve_meta_run_headless(VulkanContext *vk,
                          const RveGridConfig *cfg,
                          RveLevel level,
                          RveSolverMode solver,
                          uint32_t ablation_flags,
                          const RveEngramBank *engram_opt,
                          uint32_t steps,
                          uint32_t export_stride,
                          bool measure_l2,
                          RveMetaHeadlessResult *out_res) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE || cfg == nullptr || out_res == nullptr) {
        return -1;
    }
    memset(out_res, 0, sizeof(*out_res));

    RveGridConfig run_cfg = *cfg;
    run_cfg.base_spec.total_steps = (steps > 0u) ? steps : 60u;

    if (level == RVE_LEVEL_2_MACRO) {
        return run_level2_macro(vk, &run_cfg, engram_opt, ablation_flags,
                                steps, export_stride, out_res);
    }

    if (steps == 0u) {
        RveMesostructure meso0 = {0};
        if (rve_meso_build(&run_cfg, &meso0) != 0) return -1;
        out_res->base.box_count         = meso0.box_count;
        out_res->base.grain_count       = meso0.grain_count;
        out_res->base.node_count        = meso0.node_count;
        out_res->base.active_node_count = meso0.active_node_count;
        out_res->base.binder_bond_count = meso0.total_binder_bonds;
        out_res->base.itz_bond_count    = meso0.itz_count;
        out_res->base.kinematics        = calloc(meso0.grain_count > 0u ? meso0.grain_count : 1u, sizeof(RveGrainKinematics));
        for (uint32_t g = 0u; g < meso0.grain_count && out_res->base.kinematics != nullptr; ++g) {
            const RveGrainGpu *gr = &meso0.grains[g];
            out_res->base.kinematics[g] = (RveGrainKinematics){
                .grain_id = g, .arch_id = gr->arch_id, .is_sand = gr->is_sand, .box_index = gr->box_id,
                .pos = { gr->pos[0], gr->pos[1], gr->pos[2] }, .radius = gr->radius,
                .quat = { gr->quat[0], gr->quat[1], gr->quat[2], gr->quat[3] }, .itz_intact_frac = 1.0f,
            };
        }
        rve_meso_free(&meso0);
        return 0;
    }

    RveMesostructure meso = {0};
    if (rve_meso_build(&run_cfg, &meso) != 0) {
        return -1;
    }

    RveEngramBank bank = {0};
    if (engram_opt != nullptr) {
        bank = *engram_opt;
    } else {
        rve_engram_init_default(&run_cfg.base_spec, &bank);
    }

    RveMlaBondGpu *bonds_mla = calloc((size_t)meso.node_count * RVE_MLA_BINDER_NBRS, sizeof(RveMlaBondGpu));
    RveMetaBoxStateGpu *mboxes_cpu = calloc(meso.box_count, sizeof(RveMetaBoxStateGpu));
    uint32_t max_lg = meso.box_count * meso.grain_count;
    if (max_lg < 64u) max_lg = 64u;
    uint32_t *lg_ids_cpu = calloc(max_lg, sizeof(uint32_t));
    if (bonds_mla == nullptr || mboxes_cpu == nullptr || lg_ids_cpu == nullptr) {
        free(bonds_mla); free(mboxes_cpu); free(lg_ids_cpu);
        rve_meso_free(&meso);
        return -1;
    }
    (void)pack_rve_mla_bonds(&meso, bonds_mla);
    uint32_t lg_total = 0u;
    build_local_grain_lists(&meso, mboxes_cpu, lg_ids_cpu, max_lg, &lg_total);

    VkPipelineLayout layout = VK_NULL_HANDLE, mesh_layout = VK_NULL_HANDLE;
    if (make_meta_layout(vk, sizeof(RveMetaPush), &layout) != 0 ||
        make_meta_layout(vk, sizeof(RveMetaMeshGenPush), &mesh_layout) != 0) {
        if (layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, layout, nullptr);
        free(bonds_mla); free(mboxes_cpu); free(lg_ids_cpu);
        rve_meso_free(&meso);
        return -1;
    }

    VulkanComputePipeEx c_seed = { .spv = k_meta_gen_seed_spv, .spv_bytes = sizeof k_meta_gen_seed_spv, .layout = mesh_layout, .require_full_subgroups = false };
    VkPipeline pipe_seed = vulkan_compute_pipeline_ex(vk, &c_seed);
    VulkanComputePipeEx c_sim  = { .layout = layout, .require_full_subgroups = false };
    c_sim.spv = k_meta_grid_clear_spv;  c_sim.spv_bytes = sizeof k_meta_grid_clear_spv;  VkPipeline pipe_clear  = vulkan_compute_pipeline_ex(vk, &c_sim);
    c_sim.spv = k_meta_grid_insert_spv; c_sim.spv_bytes = sizeof k_meta_grid_insert_spv; VkPipeline pipe_insert = vulkan_compute_pipeline_ex(vk, &c_sim);
    c_sim.spv = k_meta_nsa_cmp_spv;     c_sim.spv_bytes = sizeof k_meta_nsa_cmp_spv;     VkPipeline pipe_cmp    = vulkan_compute_pipeline_ex(vk, &c_sim);
    c_sim.spv = k_meta_dil_spv;         c_sim.spv_bytes = sizeof k_meta_dil_spv;         VkPipeline pipe_dil    = vulkan_compute_pipeline_ex(vk, &c_sim);
    c_sim.spv = k_meta_itz_spv;         c_sim.spv_bytes = sizeof k_meta_itz_spv;         VkPipeline pipe_itz    = vulkan_compute_pipeline_ex(vk, &c_sim);
    c_sim.spv = k_meta_frc_spv;         c_sim.spv_bytes = sizeof k_meta_frc_spv;         VkPipeline pipe_frc    = vulkan_compute_pipeline_ex(vk, &c_sim);
    c_sim.spv = k_meta_grain_spv;       c_sim.spv_bytes = sizeof k_meta_grain_spv;       VkPipeline pipe_grain  = vulkan_compute_pipeline_ex(vk, &c_sim);
    c_sim.spv = k_meta_int_spv;         c_sim.spv_bytes = sizeof k_meta_int_spv;         VkPipeline pipe_int    = vulkan_compute_pipeline_ex(vk, &c_sim);
    c_sim.spv = k_meta_red_box_spv;     c_sim.spv_bytes = sizeof k_meta_red_box_spv;     VkPipeline pipe_rbox   = vulkan_compute_pipeline_ex(vk, &c_sim);
    c_sim.spv = k_meta_red_glob_spv;    c_sim.spv_bytes = sizeof k_meta_red_glob_spv;    VkPipeline pipe_rglob  = vulkan_compute_pipeline_ex(vk, &c_sim);

    DaBuffer nodes_buf = {0}, fields_buf = {0}, bonds_buf = {0}, itz_buf = {0};
    DaBuffer n_itz_buf = {0}, g_itz_buf = {0}, a_itz_buf = {0}, anchors_buf = {0};
    DaBuffer grains_buf[2] = {0}, specs_buf = {0}, recipes_buf = {0}, hulls_buf = {0};
    DaBuffer mats_buf = {0}, meta_buf = {0}, state_buf = {0}, frames_buf = {0};
    DaBuffer engrams_buf = {0}, mbox_buf = {0}, engram_tbl_buf = {0}, lg_buf = {0};
    DaBuffer grain_forces_buf = {0}, uniforms_buf = {0};
    size_t vram_bytes = 0u;

    int rc = 0;
    if (!pipe_seed || !pipe_clear || !pipe_insert || !pipe_cmp || !pipe_dil ||
        !pipe_itz  || !pipe_frc   || !pipe_grain  || !pipe_int || !pipe_rbox || !pipe_rglob) {
        rc = -1;
    }
    const VkDeviceSize itz_sz = (VkDeviceSize)(meso.itz_count > 0u ? meso.itz_count : 1u);
    rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)meso.node_count * sizeof(RveNodeGpu),                  true, &nodes_buf);
    rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)meso.node_count * sizeof(RveFieldGpu),                 true, &fields_buf);
    rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)meso.node_count * RVE_MLA_BINDER_NBRS * sizeof(RveMlaBondGpu), true, &bonds_buf);
    rc |= alloc_meta_buf(vk, &vram_bytes, itz_sz * sizeof(RveItzBondGpu),                                     true, &itz_buf);
    rc |= alloc_meta_buf(vk, &vram_bytes, itz_sz * sizeof(uint32_t),                                          true, &n_itz_buf);
    rc |= alloc_meta_buf(vk, &vram_bytes, itz_sz * sizeof(uint32_t),                                          true, &g_itz_buf);
    rc |= alloc_meta_buf(vk, &vram_bytes, itz_sz * sizeof(uint32_t),                                          true, &a_itz_buf);
    rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)meso.anchor_count * sizeof(RveGrainAnchorGpu),        true, &anchors_buf);
    rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)meso.grain_count * sizeof(RveGrainGpu),               true, &grains_buf[0]);
    rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)meso.grain_count * sizeof(RveGrainGpu),               true, &grains_buf[1]);
    rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)meso.grain_count * sizeof(RveGranShapeSpecGpu),       true, &specs_buf);
    rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)meso.grain_count * sizeof(RveGranRecipeGpu),          true, &recipes_buf);
    rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)meso.grain_count * sizeof(RveGranHullGpu),            true, &hulls_buf);
    rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)meso.box_count * sizeof(RveBoxMatGpu),                true, &mats_buf);
    rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)meso.box_count * sizeof(RveBoxMetaGpu),               true, &meta_buf);
    rc |= alloc_meta_buf(vk, &vram_bytes, sizeof(RveSimStateGpu),                                             true, &state_buf);
    rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)(1u + meso.box_count) * sizeof(RveGroundTruthFrame),  true, &frames_buf);
    rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)meso.box_count * sizeof(RveEngramSample),             true, &engrams_buf);
    rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)meso.box_count * sizeof(RveMetaBoxStateGpu),          true, &mbox_buf);
    rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)RVE_ENGRAM_TOTAL * sizeof(RveEngramEntryGpu),         true, &engram_tbl_buf);
    rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)(lg_total > 0u ? lg_total : 1u) * sizeof(uint32_t),   true, &lg_buf);
    rc |= alloc_meta_buf(vk, &vram_bytes, (VkDeviceSize)(meso.grain_count > 0u ? meso.grain_count : 1u) * 4u * sizeof(float), true, &grain_forces_buf);
    rc |= alloc_meta_buf(vk, &vram_bytes, sizeof(RveMetaUniformsGpu),                                         true, &uniforms_buf);

    if (rc == 0) {
        rc |= da_buffer_write(&nodes_buf,      0u, meso.nodes,   (VkDeviceSize)meso.node_count * sizeof(RveNodeGpu));
        rc |= da_buffer_write(&fields_buf,     0u, meso.fields,  (VkDeviceSize)meso.node_count * sizeof(RveFieldGpu));
        rc |= da_buffer_write(&bonds_buf,      0u, bonds_mla,    (VkDeviceSize)meso.node_count * RVE_MLA_BINDER_NBRS * sizeof(RveMlaBondGpu));
        if (meso.itz_count > 0u) {
            rc |= da_buffer_write(&itz_buf,   0u, meso.itz_bonds,      (VkDeviceSize)meso.itz_count * sizeof(RveItzBondGpu));
            rc |= da_buffer_write(&n_itz_buf, 0u, meso.node_itz_idx,   (VkDeviceSize)meso.itz_count * sizeof(uint32_t));
            rc |= da_buffer_write(&g_itz_buf, 0u, meso.grain_itz_idx,  (VkDeviceSize)meso.itz_count * sizeof(uint32_t));
            rc |= da_buffer_write(&a_itz_buf, 0u, meso.anchor_itz_idx, (VkDeviceSize)meso.itz_count * sizeof(uint32_t));
        }
        rc |= da_buffer_write(&anchors_buf,    0u, meso.anchors,  (VkDeviceSize)meso.anchor_count * sizeof(RveGrainAnchorGpu));
        rc |= da_buffer_write(&grains_buf[0],  0u, meso.grains,   (VkDeviceSize)meso.grain_count  * sizeof(RveGrainGpu));
        rc |= da_buffer_write(&grains_buf[1],  0u, meso.grains,   (VkDeviceSize)meso.grain_count  * sizeof(RveGrainGpu));
        rc |= da_buffer_write(&specs_buf,      0u, meso.specs,    (VkDeviceSize)meso.grain_count  * sizeof(RveGranShapeSpecGpu));
        rc |= da_buffer_write(&recipes_buf,    0u, meso.recipes,  (VkDeviceSize)meso.grain_count  * sizeof(RveGranRecipeGpu));
        rc |= da_buffer_write(&hulls_buf,      0u, meso.hulls,    (VkDeviceSize)meso.grain_count  * sizeof(RveGranHullGpu));
        rc |= da_buffer_write(&mats_buf,       0u, meso.box_mats, (VkDeviceSize)meso.box_count    * sizeof(RveBoxMatGpu));
        rc |= da_buffer_write(&meta_buf,       0u, meso.box_meta, (VkDeviceSize)meso.box_count    * sizeof(RveBoxMetaGpu));
        rc |= da_buffer_write(&mbox_buf,       0u, mboxes_cpu,    (VkDeviceSize)meso.box_count    * sizeof(RveMetaBoxStateGpu));
        rc |= da_buffer_write(&engram_tbl_buf, 0u, bank.entries,  sizeof(bank.entries));
        if (lg_total > 0u) {
            rc |= da_buffer_write(&lg_buf,     0u, lg_ids_cpu,    (VkDeviceSize)lg_total * sizeof(uint32_t));
        }
        RveSimStateGpu init_st = { .platen_y = (float)meso.ny * meso.box_size_m };
        rc |= da_buffer_write(&state_buf,      0u, &init_st,      sizeof(init_st));
    }

    float dt = (run_cfg.base_spec.dt_s > 1.0e-10f) ? run_cfg.base_spec.dt_s : meso.dt_s;
    float ref_p = fmaxf(run_cfg.base_spec.target_axial_stress_pa, fmaxf(run_cfg.base_spec.confining_pressure_pa, 2.0e7f));
    RveMetaUniformsGpu u = {
        .nodes_bda          = nodes_buf.address,
        .fields_bda         = fields_buf.address,
        .bonds_bda          = bonds_buf.address,
        .itz_bonds_bda      = itz_buf.address,
        .node_itz_idx_bda   = n_itz_buf.address,
        .grain_itz_idx_bda  = g_itz_buf.address,
        .anchors_bda        = anchors_buf.address,
        .specs_bda          = specs_buf.address,
        .recipes_bda        = recipes_buf.address,
        .hulls_bda          = hulls_buf.address,
        .anchor_itz_idx_bda = a_itz_buf.address,
        .box_mats_bda       = mats_buf.address,
        .box_meta_bda       = meta_buf.address,
        .state_bda          = state_buf.address,
        .frames_bda         = frames_buf.address,
        .engrams_bda        = engrams_buf.address,
        .meta_boxes_bda     = mbox_buf.address,
        .engram_table_bda   = engram_tbl_buf.address,
        .local_grain_ids_bda= lg_buf.address,
        .macro_boxes_bda    = grain_forces_buf.address,
        .node_count         = meso.node_count,
        .grain_count        = meso.grain_count,
        .anchor_count       = meso.anchor_count,
        .itz_count          = meso.itz_count,
        .box_count          = meso.box_count,
        .nx                 = meso.nx,
        .ny                 = meso.ny,
        .nz                 = meso.nz,
        .grid_n             = meso.grid_n,
        .gx                 = meso.gx,
        .gy                 = meso.gy,
        .gz                 = meso.gz,
        .load_mode          = (uint32_t)run_cfg.base_spec.load_mode,
        .total_steps        = run_cfg.base_spec.total_steps,
        .solver_mode        = (uint32_t)solver,
        .ablation_flags     = ablation_flags,
        .dt_s               = dt,
        .spacing_m          = meso.spacing_m,
        .horizon_m          = meso.horizon_m,
        .particle_vol       = meso.particle_vol,
        .target_strain      = run_cfg.base_spec.target_strain,
        .target_axial_pa    = run_cfg.base_spec.target_axial_stress_pa,
        .confining_pa       = run_cfg.base_spec.confining_pressure_pa,
        .platen_mu          = run_cfg.base_spec.platen_friction_mu,
        .box_size_m         = meso.box_size_m,
        .m_ref              = meso.m_ref,
        .seam_scale         = (run_cfg.interface_seam_scale > 0.01f) ? run_cfg.interface_seam_scale : 1.0f,
        .ref_pressure_pa    = ref_p,
        .top_count          = meso.top_count,
        .bot_count          = meso.bot_count,
        .binder_class       = ((uint32_t)run_cfg.base_spec.box.binder_strength & 3u) |
                              ((engram_opt != nullptr && engram_opt->from_file)
                                   ? ((uint32_t)lroundf(fminf(fmaxf(bank.hdr.default_E_gpa, 1.0f), 60.0f)) << 8u)
                                   : 0u),
        .engram_primes      = { 1021u, 1031u, 1039u, 1049u },
        .engram_offsets     = { 0u, 1021u, 2052u, 3091u },
    };
    if (rc == 0) {
        rc |= da_buffer_write(&uniforms_buf, 0u, &u, sizeof(u));
    }

    if (export_stride == 0u) export_stride = steps;
    uint32_t max_frames = (steps + export_stride - 1u) / export_stride + 1u;
    RveGroundTruthFrame *frames  = calloc(max_frames, sizeof(RveGroundTruthFrame));
    float (*fquats)[4]           = calloc(max_frames, sizeof(float[4]));
    RveGroundTruthFrame *bframes = calloc(meso.box_count, sizeof(RveGroundTruthFrame));
    RveEngramSample     *engrams = calloc(meso.box_count, sizeof(RveEngramSample));
    RveGrainKinematics  *kins    = calloc(meso.grain_count, sizeof(RveGrainKinematics));

    bool use_ts = (vk->device_info.graphics_ts_valid_bits > 0u && vk->device_info.limits.timestampPeriod > 0.0f);
    VkQueryPool qp = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    if (rc == 0 && frames && fquats && bframes && engrams && kins) {
        if (use_ts) {
            VkQueryPoolCreateInfo qci = {
                .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2u,
            };
            if (vkCreateQueryPool(vk->device, &qci, nullptr, &qp) != VK_SUCCESS) {
                qp = VK_NULL_HANDLE;
                use_ts = false;
            }
        }
        VkCommandBufferAllocateInfo cbai = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = vk->cmd_pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1u,
        };
        VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        if (vkAllocateCommandBuffers(vk->device, &cbai, &cmd) != VK_SUCCESS ||
            vkCreateFence(vk->device, &fci, nullptr, &fence) != VK_SUCCESS) {
            rc = -1;
        }
    } else {
        rc = -1;
    }

    double gpu_total_ms = 0.0;
    float  peak_axial   = 0.0f;
    float  peak_shear   = 0.0f;
    uint32_t frame_n    = 0u;
    uint32_t active_g   = 0u;

    if (rc == 0) {
        const uint32_t wg_nodes    = (meso.node_count  + 63u) / 64u;
        const uint32_t wg_grains   = (meso.grain_count + 63u) / 64u;
        const uint32_t wg_grain_16 = (meso.grain_count + 15u) / 16u;
        const uint32_t wg_itz      = (meso.itz_count > 0u) ? ((meso.itz_count + 63u) / 64u) : 1u;
        const uint32_t wg_boxes  = (meso.box_count   + 63u) / 64u;
        const bool use_nsa       = (solver == RVE_SOLVER_ENGRAM_NSA || solver == RVE_SOLVER_META);

        bool first_batch = true;
        uint32_t step = 0u;
        struct timespec t0 = {0}, t1 = {0};
        clock_gettime(CLOCK_MONOTONIC, &t0);

        while (step < steps) {
            uint32_t rem = steps - step;
            uint32_t to_next = export_stride - (step % export_stride);
            if (to_next > rem) to_next = rem;
            uint32_t chunk = (to_next > 16u) ? 16u : to_next;
            bool window_end = (chunk == to_next);

            if (vkResetFences(vk->device, 1u, &fence) != VK_SUCCESS ||
                vkResetCommandBuffer(cmd, 0u) != VK_SUCCESS) {
                rc = -1; break;
            }
            VkCommandBufferBeginInfo bi = {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            };
            if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) { rc = -1; break; }

            if (use_ts) {
                vkCmdResetQueryPool(cmd, qp, 0u, 2u);
                vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, qp, 0u);
            }

            if (first_batch) {
                first_batch = false;
                RveMetaMeshGenPush mg = {
                    .specs_bda   = specs_buf.address,
                    .recipes_bda = recipes_buf.address,
                    .hulls_bda   = hulls_buf.address,
                    .verts_bda   = 0ull,
                    .grain_count = meso.grain_count,
                };
                vkCmdPushConstants(cmd, mesh_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof mg, &mg);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_seed);
                vkCmdDispatch(cmd, wg_grains, 1u, 1u);
                emit_meta_barrier(cmd);
            }

            for (uint32_t s = 0u; s < chunk; ++s) {
                bool do_reduce = window_end && (s + 1u == chunk);
                uint32_t src_g = active_g;
                uint32_t dst_g = active_g ^ 1u;
                RveMetaPush push = {
                    .uniforms_bda   = uniforms_buf.address,
                    .grains_in_bda  = grains_buf[src_g].address,
                    .grains_out_bda = grains_buf[dst_g].address,
                    .step_idx       = step,
                    .total_steps    = run_cfg.base_spec.total_steps,
                    .record_flag    = do_reduce ? 1u : 0u,
                    .pass_param     = 0u,
                };
                vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof push, &push);

                if (use_nsa && (step < 4u || (step % 8u) == 0u)) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_cmp);
                    push.pass_param = 0u;
                    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof push, &push);
                    vkCmdDispatch(cmd, meso.box_count, 1u, 1u);
                    emit_meta_barrier(cmd);

                    push.pass_param = 1u;
                    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof push, &push);
                    vkCmdDispatch(cmd, wg_boxes, 1u, 1u);
                }

                // Disjoint writes: pipe_cmp(pass 1)->meta_boxes, pipe_clear->state+box_meta, pipe_insert->anchors
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_clear);
                vkCmdDispatch(cmd, wg_boxes, 1u, 1u);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_insert);
                vkCmdDispatch(cmd, (meso.anchor_count + 63u) / 64u, 1u, 1u);
                emit_meta_barrier(cmd);

                push.pass_param = do_reduce ? 0u : 1u;
                vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof push, &push);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_dil);
                vkCmdDispatch(cmd, wg_nodes, 1u, 1u);
                emit_meta_barrier(cmd);

                if (meso.itz_count > 0u) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_itz);
                    vkCmdDispatch(cmd, wg_itz, 1u, 1u);
                    emit_meta_barrier(cmd);
                }

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_frc);
                vkCmdDispatch(cmd, wg_nodes, 1u, 1u);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_grain);
                vkCmdDispatch(cmd, wg_grain_16, 1u, 1u);
                emit_meta_barrier(cmd);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_int);
                vkCmdDispatch(cmd, wg_nodes, 1u, 1u);
                emit_meta_barrier(cmd);

                if (do_reduce) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_rbox);
                    vkCmdDispatch(cmd, meso.box_count, 1u, 1u);
                    emit_meta_barrier(cmd);

                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_rglob);
                    vkCmdDispatch(cmd, 1u, 1u, 1u);
                    emit_meta_barrier(cmd);
                }
                active_g = dst_g;
                step++;
            }

            if (use_ts) {
                vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, qp, 1u);
            }

            VkMemoryBarrier2 to_host = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                .dstStageMask  = VK_PIPELINE_STAGE_2_HOST_BIT,
                .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
            };
            VkDependencyInfo dep_host = {
                .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                .memoryBarrierCount = 1u, .pMemoryBarriers = &to_host,
            };
            vkCmdPipelineBarrier2(cmd, &dep_host);
            if (vkEndCommandBuffer(cmd) != VK_SUCCESS) { rc = -1; break; }

            VkCommandBufferSubmitInfo cbsi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cmd };
            VkSubmitInfo2 si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 1u, .pCommandBufferInfos = &cbsi };
            if (vkQueueSubmit2(vk->queues.graphics_queue, 1u, &si, fence) != VK_SUCCESS ||
                vkWaitForFences(vk->device, 1u, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
                rc = -1; break;
            }

            if (use_ts) {
                uint64_t ts[4] = {0};
                if (vkGetQueryPoolResults(vk->device, qp, 0u, 2u, sizeof ts, ts, sizeof(uint64_t) * 2u,
                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) == VK_SUCCESS) {
                    if (ts[1] != 0u && ts[3] != 0u && ts[2] >= ts[0]) {
                        gpu_total_ms += (double)(ts[2] - ts[0]) * (double)vk->device_info.limits.timestampPeriod * 1.0e-6;
                    }
                }
            }

            if (window_end && frame_n < max_frames) {
                const RveGroundTruthFrame *gpu_frames = (const RveGroundTruthFrame *)frames_buf.map;
                RveGroundTruthFrame f = gpu_frames[0];
                f.sim_time_s = (double)f.step_index * (double)dt;
                float syy = fabsf(f.stress_voigt[1]);
                float sxy = fabsf(f.stress_voigt[3]);
                if (syy > peak_axial) peak_axial = syy;
                if (sxy > peak_shear) peak_shear = sxy;
                frames[frame_n] = f;
                const RveGrainGpu *grs = (const RveGrainGpu *)grains_buf[active_g].map;
                if (grs != nullptr && meso.grain_count > 0u) {
                    fill_norm_quat(grs[0].quat, fquats[frame_n]);
                } else {
                    fquats[frame_n][0] = 0.0f; fquats[frame_n][1] = 0.0f;
                    fquats[frame_n][2] = 0.0f; fquats[frame_n][3] = 1.0f;
                }
                frame_n++;
            }
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        if (gpu_total_ms <= 0.0) {
            gpu_total_ms = ((double)(t1.tv_sec - t0.tv_sec) * 1.0e3) + ((double)(t1.tv_nsec - t0.tv_nsec) * 1.0e-6);
        }
    }

    if (rc == 0) {
        const RveGroundTruthFrame *gpu_frames = (const RveGroundTruthFrame *)frames_buf.map;
        for (uint32_t b = 0u; b < meso.box_count; ++b) {
            bframes[b] = gpu_frames[1u + b];
            bframes[b].sim_time_s = (double)bframes[b].step_index * (double)dt;
        }
        memcpy(engrams, engrams_buf.map, (size_t)meso.box_count * sizeof(RveEngramSample));
        const RveGrainGpu *gpu_grains = (const RveGrainGpu *)grains_buf[active_g].map;
        for (uint32_t g = 0u; g < meso.grain_count; ++g) {
            const RveGrainGpu *gr = &gpu_grains[g];
            kins[g] = (RveGrainKinematics){
                .grain_id = g, .arch_id = gr->arch_id, .is_sand = gr->is_sand, .box_index = gr->box_id,
                .pos = { gr->pos[0], gr->pos[1], gr->pos[2] }, .radius = gr->radius,
                .quat = { gr->quat[0], gr->quat[1], gr->quat[2], gr->quat[3] },
                .vel = { gr->vel[0], gr->vel[1], gr->vel[2] },
                .contact_load = gr->contact_load,
                .omega = { gr->omega[0], gr->omega[1], gr->omega[2] },
                .itz_intact_frac = gr->itz_intact_frac,
            };
        }

        const RveNodeGpu  *fnodes  = (const RveNodeGpu  *)nodes_buf.map;
        const RveFieldGpu *ffields = (const RveFieldGpu *)fields_buf.map;
        const float       *gforces = (const float       *)grain_forces_buf.map;
        double fx_s = 0.0, fy_s = 0.0, fz_s = 0.0, fabs_s = 0.0;
        for (uint32_t i = 0u; i < meso.node_count; ++i) {
            if (fnodes[i].node_type != RVE_NODE_BINDER) continue;
            double fx = (double)ffields[i].force[0];
            double fy = (double)ffields[i].force[1];
            double fz = (double)ffields[i].force[2];
            fx_s += fx; fy_s += fy; fz_s += fz;
            fabs_s += sqrt(fx*fx + fy*fy + fz*fz);
        }
        if (gforces != nullptr) {
            for (uint32_t g = 0u; g < meso.grain_count; ++g) {
                double fx = (double)gforces[g * 4u + 0u];
                double fy = (double)gforces[g * 4u + 1u];
                double fz = (double)gforces[g * 4u + 2u];
                fx_s += fx; fy_s += fy; fz_s += fz;
                fabs_s += sqrt(fx*fx + fy*fy + fz*fz);
            }
        }
        double fres = sqrt(fx_s*fx_s + fy_s*fy_s + fz_s*fz_s);
        out_res->newton3_residual = (fabs_s > 1.0e-6) ? (fres / fabs_s) : 0.0;

        const RveMetaBoxStateGpu *mb_gpu = (const RveMetaBoxStateGpu *)mbox_buf.map;
        uint32_t p_cnt = 0u;
        for (uint32_t b = 0u; b < meso.box_count; ++b) {
            if ((mb_gpu[b].flags_meta & 1u) != 0u) p_cnt++;
        }
        out_res->promoted_frac = (meso.box_count > 0u) ? ((double)p_cnt / (double)meso.box_count) : 1.0;

        if (measure_l2 && solver != RVE_SOLVER_EXACT && meso.box_count <= 8u) {
            RveHeadlessResult ref_res = {0};
            if (rve_gpu_run_headless(vk, &run_cfg, steps, export_stride, &ref_res) == 0) {
                double s_e2 = 0.0, s_r2 = 0.0, d_e2 = 0.0, d_r2 = 0.0;
                uint32_t nf = (frame_n < ref_res.frame_count) ? frame_n : ref_res.frame_count;
                for (uint32_t f = 0u; f < nf; ++f) {
                    for (uint32_t c = 0u; c < 4u; ++c) {
                        double ds = (double)frames[f].stress_voigt[c] - (double)ref_res.frames[f].stress_voigt[c];
                        double rs = (double)ref_res.frames[f].stress_voigt[c];
                        s_e2 += ds * ds; s_r2 += rs * rs;
                        double de = (double)frames[f].strain_voigt[c] - (double)ref_res.frames[f].strain_voigt[c];
                        double re = (double)ref_res.frames[f].strain_voigt[c];
                        d_e2 += de * de; d_r2 += re * re;
                    }
                }
                uint32_t ng = (meso.grain_count < ref_res.grain_count) ? meso.grain_count : ref_res.grain_count;
                double box_l = (double)meso.box_size_m;
                for (uint32_t g = 0u; g < ng; ++g) {
                    for (uint32_t a = 0u; a < 3u; ++a) {
                        double dp = ((double)kins[g].pos[a] - (double)ref_res.kinematics[g].pos[a]) / fmax(box_l, 1.0e-4);
                        double rp = (double)ref_res.kinematics[g].pos[a] / fmax(box_l, 1.0e-4);
                        d_e2 += dp * dp; d_r2 += rp * rp;
                    }
                }
                out_res->l2_stress_error = sqrt(s_e2 / fmax(s_r2, 1.0e6));
                out_res->l2_disp_error   = sqrt(d_e2 / fmax(d_r2, 1.0e-12));
                rve_headless_result_free(&ref_res);
            }
        }

        out_res->base.box_count            = meso.box_count;
        out_res->base.grain_count          = meso.grain_count;
        out_res->base.node_count           = meso.node_count;
        out_res->base.active_node_count    = meso.active_node_count;
        out_res->base.binder_bond_count    = meso.total_binder_bonds;
        out_res->base.itz_bond_count       = meso.itz_count;
        out_res->base.frame_count          = frame_n;
        out_res->base.total_vram_bytes     = vram_bytes;
        out_res->base.gpu_total_ms         = gpu_total_ms;
        out_res->base.gpu_ms_per_step      = gpu_total_ms / (double)steps;
        out_res->gpu_ns_step               = out_res->base.gpu_ms_per_step * 1.0e6;
        out_res->base.peak_axial_stress_pa = peak_axial;
        out_res->base.peak_shear_stress_pa = peak_shear;
        out_res->base.frames               = frames;
        out_res->base.frame_quats          = fquats;
        out_res->base.box_frames           = bframes;
        out_res->base.engrams              = engrams;
        out_res->base.kinematics           = kins;
    } else {
        free(frames); free(fquats); free(bframes); free(engrams); free(kins);
    }

    if (fence != VK_NULL_HANDLE) vkDestroyFence(vk->device, fence, nullptr);
    if (cmd   != VK_NULL_HANDLE) vkFreeCommandBuffers(vk->device, vk->cmd_pool, 1u, &cmd);
    if (qp    != VK_NULL_HANDLE) vkDestroyQueryPool(vk->device, qp, nullptr);

    da_buffer_destroy(vk, &nodes_buf); da_buffer_destroy(vk, &fields_buf);
    da_buffer_destroy(vk, &bonds_buf); da_buffer_destroy(vk, &itz_buf);
    da_buffer_destroy(vk, &n_itz_buf); da_buffer_destroy(vk, &g_itz_buf);
    da_buffer_destroy(vk, &a_itz_buf); da_buffer_destroy(vk, &anchors_buf);
    da_buffer_destroy(vk, &grains_buf[0]); da_buffer_destroy(vk, &grains_buf[1]);
    da_buffer_destroy(vk, &specs_buf); da_buffer_destroy(vk, &recipes_buf);
    da_buffer_destroy(vk, &hulls_buf); da_buffer_destroy(vk, &mats_buf);
    da_buffer_destroy(vk, &meta_buf); da_buffer_destroy(vk, &state_buf);
    da_buffer_destroy(vk, &frames_buf); da_buffer_destroy(vk, &engrams_buf);
    da_buffer_destroy(vk, &mbox_buf); da_buffer_destroy(vk, &engram_tbl_buf);
    da_buffer_destroy(vk, &lg_buf); da_buffer_destroy(vk, &grain_forces_buf);
    da_buffer_destroy(vk, &uniforms_buf);

    VkPipeline pipes[11] = {
        pipe_seed, pipe_clear, pipe_insert, pipe_cmp, pipe_dil,
        pipe_itz, pipe_frc, pipe_grain, pipe_int, pipe_rbox, pipe_rglob,
    };
    for (int k = 0; k < 11; ++k) {
        if (pipes[k] != VK_NULL_HANDLE) vulkan_pipe_release(vk, pipes[k]);
    }
    if (layout      != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, layout, nullptr);
    if (mesh_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, mesh_layout, nullptr);

    free(bonds_mla); free(mboxes_cpu); free(lg_ids_cpu);
    rve_meso_free(&meso);
    return rc;
}

void rve_meta_result_free(RveMetaHeadlessResult *res) {
    if (res == nullptr) return;
    rve_headless_result_free(&res->base);
    memset(res, 0, sizeof(*res));
}
