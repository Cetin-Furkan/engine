#include "gpu/box_sim.h"
#include "vulkan/pipe.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

alignas(uint32_t) static const unsigned char k_gen_seed_spv[] = {
#embed "gran_gen_seed.comp.spv"
};
alignas(uint32_t) static const unsigned char k_gen_mesh_spv[] = {
#embed "gran_gen_mesh.comp.spv"
};
alignas(uint32_t) static const unsigned char k_grid_clear_spv[] = {
#embed "gran_grid_clear.comp.spv"
};
alignas(uint32_t) static const unsigned char k_dem_step_spv[] = {
#embed "gran_dem_step.comp.spv"
};

alignas(uint32_t) static const unsigned char k_ds_grid_clear_spv[] = {
#embed "gran_ds_grid_clear.comp.spv"
};
alignas(uint32_t) static const unsigned char k_ds_grid_count_spv[] = {
#embed "gran_ds_grid_count.comp.spv"
};
alignas(uint32_t) static const unsigned char k_ds_grid_prefix_spv[] = {
#embed "gran_ds_grid_prefix.comp.spv"
};
alignas(uint32_t) static const unsigned char k_ds_grid_scatter_spv[] = {
#embed "gran_ds_grid_scatter.comp.spv"
};

alignas(uint32_t) static const unsigned char k_dsa_index_spv[] = {
#embed "gran_dsa_index.comp.spv"
};
alignas(uint32_t) static const unsigned char k_dsa_sym_pairs_spv[] = {
#embed "gran_dsa_sym_pairs.comp.spv"
};
alignas(uint32_t) static const unsigned char k_dsa_edge_prefix_spv[] = {
#embed "gran_dsa_edge_prefix.comp.spv"
};
alignas(uint32_t) static const unsigned char k_dsa_narrowphase_spv[] = {
#embed "gran_dsa_narrowphase.comp.spv"
};
alignas(uint32_t) static const unsigned char k_dsa_integrate_spv[] = {
#embed "gran_dsa_integrate.comp.spv"
};

alignas(uint32_t) static const unsigned char k_mla_cull_spv[] = {
#embed "gran_mla_cull.comp.spv"
};
alignas(uint32_t) static const unsigned char k_mla_step_fast_spv[] = {
#embed "gran_mla_step_fast.comp.spv"
};
alignas(uint32_t) static const unsigned char k_mla_overflow_spv[] = {
#embed "gran_mla_overflow.comp.spv"
};
alignas(uint32_t) static const unsigned char k_mla_step_spv[] = {
#embed "gran_mla_step.comp.spv"
};

alignas(uint32_t) static const unsigned char k_nsa_compress_spv[] = {
#embed "gran_nsa_compress.comp.spv"
};
alignas(uint32_t) static const unsigned char k_nsa_pairs_spv[] = {
#embed "gran_nsa_pairs.comp.spv"
};
alignas(uint32_t) static const unsigned char k_nsa_narrowphase_spv[] = {
#embed "gran_nsa_narrowphase.comp.spv"
};
alignas(uint32_t) static const unsigned char k_nsa_integrate_spv[] = {
#embed "gran_nsa_integrate.comp.spv"
};

typedef struct GranGenPush {
    uint64_t specs_bda;
    uint64_t recipes_bda;
    uint64_t hulls_bda;
    uint64_t verts_bda;
    uint64_t mla_shapes_bda;
    uint32_t shape_count;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
} GranGenPush;

typedef struct GranDemPush {
    uint64_t bodies_in_bda;
    uint64_t bodies_out_bda;
    uint64_t specs_bda;
    uint64_t recipes_bda;
    uint64_t hulls_bda;
    uint64_t grid_cnt_bda;
    uint64_t grid_ids_bda;
    uint64_t telem_bda;
    uint32_t body_count;
    float    dt_s;
    float    vibe_amp;
    float    vibe_phase;
    uint32_t final_substep;
    uint32_t pad0;
} GranDemPush;

typedef struct GranDeepSeekPush {
    uint64_t uniforms_bda;
    uint32_t pass_arg0;
    uint32_t pass_arg1;
} GranDeepSeekPush;

static_assert(sizeof(GranGenPush)      == 56u, "GranGenPush must be 56 bytes");
static_assert(sizeof(GranDemPush)      == 88u, "GranDemPush must be 88 bytes");
static_assert(sizeof(GranDeepSeekPush) == 16u, "GranDeepSeekPush must be 16 bytes");

static void emit_compute_barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier2 bar = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    };
    VkDependencyInfo dep = {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1u,
        .pMemoryBarriers    = &bar,
    };
    vkCmdPipelineBarrier2(cmd, &dep);
}

static void emit_compute_indirect_barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier2 bar = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                         VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    };
    VkDependencyInfo dep = {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1u,
        .pMemoryBarriers    = &bar,
    };
    vkCmdPipelineBarrier2(cmd, &dep);
}

static int make_compute_layout(VulkanContext *vk, uint32_t bytes, VkPipelineLayout *out) {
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

static VkPipeline make_pipe(VulkanContext *vk, const void *spv, size_t bytes,
                            VkPipelineLayout layout, uint32_t req_sg, bool full_sg) {
    VulkanComputePipeEx desc = {
        .spv                    = spv,
        .spv_bytes              = bytes,
        .layout                 = layout,
        .required_subgroup_size = req_sg,
        .require_full_subgroups = full_sg,
    };
    return vulkan_compute_pipeline_ex(vk, &desc);
}

static inline uint32_t pack_r20_host(float radius) {
    float rc = fminf(fmaxf(radius, 0.0005f), 15.0f);
    uint32_t rb = 0u;
    memcpy(&rb, &rc, sizeof rb);
    rb += 0x40u;
    int re_i = (int)((rb >> 23u) & 0xFFu) - 115;
    uint32_t rexp = (uint32_t)((re_i < 0) ? 0 : ((re_i > 15) ? 15 : re_i));
    uint32_t rmnt = (rb >> 7u) & 0xFFFFu;
    return rmnt | (rexp << 16u);
}

static inline float unpack_r20_host(uint32_t rad_q) {
    uint32_t rmnt = rad_q & 0xFFFFu;
    uint32_t rexp = ((rad_q >> 16u) & 0xFu) + 115u;
    uint32_t rb   = (rexp << 23u) | (rmnt << 7u);
    float out = 0.0f;
    memcpy(&out, &rb, sizeof out);
    return out;
}

static inline uint32_t pack_i20_host(float a, float inv_scale) {
    double sa = floor((double)a * (double)inv_scale * 524287.0 + 0.5);
    if (sa > 524287.0)  sa = 524287.0;
    if (sa < -524287.0) sa = -524287.0;
    return (uint32_t)(int32_t)sa & 0xFFFFFu;
}

static void pack_mla_body_host(const GranBodyGpu *b, GranBodyMlaGpu *out) {
    float max_v = fmaxf(fmaxf(fabsf(b->vel[0]), fabsf(b->vel[1])), fmaxf(fabsf(b->vel[2]), 1.0e-6f));
    int   ev_i  = (int)ceilf(log2f(max_v)) + 12;
    uint32_t exp_v = (uint32_t)((ev_i < 0) ? 0 : ((ev_i > 15) ? 15 : ev_i));
    float inv_sv = exp2f(12.0f - (float)exp_v);

    float max_w = fmaxf(fmaxf(fabsf(b->omega[0]), fabsf(b->omega[1])), fmaxf(fabsf(b->omega[2]), 1.0e-6f));
    int   ew_i  = (int)ceilf(log2f(max_w)) + 9;
    uint32_t exp_w = (uint32_t)((ew_i < 0) ? 0 : ((ew_i > 15) ? 15 : ew_i));
    float inv_sw = exp2f(9.0f - (float)exp_w);

    uint32_t qvx = pack_i20_host(b->vel[0], inv_sv);
    uint32_t qvy = pack_i20_host(b->vel[1], inv_sv);
    uint32_t qvz = pack_i20_host(b->vel[2], inv_sv);
    uint32_t qwx = pack_i20_host(b->omega[0], inv_sw);
    uint32_t qwy = pack_i20_host(b->omega[1], inv_sw);
    uint32_t qwz = pack_i20_host(b->omega[2], inv_sw);

    uint32_t r20    = pack_r20_host(b->radius);
    float    lqf    = fminf(fmaxf(roundf(sqrtf(fmaxf(b->contact_load, 0.0f)) * 0.5f), 0.0f), 3.0f);
    uint32_t load_q = (uint32_t)lqf & 3u;
    uint32_t cc     = (b->contact_cnt > 7u) ? 7u : b->contact_cnt;

    out->pos[0]  = b->pos[0];
    out->pos[1]  = b->pos[1];
    out->pos[2]  = b->pos[2];
    out->rad_q   = r20 | (exp_v << 20u) | (exp_w << 24u) | (cc << 28u) | ((load_q & 1u) << 31u);
    out->quat[0] = b->quat[0];
    out->quat[1] = b->quat[1];
    out->quat[2] = b->quat[2];
    out->quat[3] = b->quat[3];
    out->vq0     = qvx | ((qvy & 0xFFFu) << 20u);
    out->vq1     = (qvy >> 12u) | (qvz << 8u) | ((qwx & 0xFu) << 28u);
    out->wq0     = (qwx >> 4u) | ((qwy & 0xFFFFu) << 16u);
    out->meta_q  = (qwy >> 16u) | (qwz << 4u) | ((b->shape_id & 0x3Fu) << 24u) |
                   ((b->is_sand & 1u) << 30u) | (((load_q >> 1u) & 1u) << 31u);
}

static void unpack_mla_body_host(const GranBodyMlaGpu *m, const GranMlaShapeGpu *shapes, GranBodyGpu *out) {
    uint32_t exp_v = (m->rad_q >> 20u) & 0xFu;
    uint32_t exp_w = (m->rad_q >> 24u) & 0xFu;
    uint32_t cc    = (m->rad_q >> 28u) & 7u;
    uint32_t ld_q  = (m->rad_q >> 31u) | (((m->meta_q >> 31u) & 1u) << 1u);
    uint32_t sid   = (m->meta_q >> 24u) & 0x3Fu;
    uint32_t snd   = (m->meta_q >> 30u) & 1u;
    if (sid >= GRAN_SHAPE_COUNT) sid = 0u;

    float rad = unpack_r20_host(m->rad_q);
    float sv  = exp2f((float)exp_v - 12.0f) / 524287.0f;
    float sw  = exp2f((float)exp_w - 9.0f)  / 524287.0f;
    uint32_t vy_u = (m->vq0 >> 20u) | ((m->vq1 & 0xFFu) << 12u);
    uint32_t wx_u = (m->vq1 >> 28u) | ((m->wq0 & 0xFFFFu) << 4u);
    uint32_t wy_u = (m->wq0 >> 16u) | ((m->meta_q & 0xFu) << 16u);
    uint32_t wz_u = (m->meta_q >> 4u) & 0xFFFFFu;
    int32_t vx = (int32_t)(m->vq0 << 12u) >> 12;
    int32_t vy = (int32_t)(vy_u   << 12u) >> 12;
    int32_t vz = (int32_t)(m->vq1 << 4u)  >> 12;
    int32_t wx = (int32_t)(wx_u   << 12u) >> 12;
    int32_t wy = (int32_t)(wy_u   << 12u) >> 12;
    int32_t wz = (int32_t)(wz_u   << 12u) >> 12;
    float ld_s = (float)ld_q * 2.0f;

    const GranMlaShapeGpu *sh = &shapes[sid];
    float unit_vol = fmaxf(sh->inv_I_vol[3], 0.06f);
    float dens     = fmaxf(sh->params_q[0], 100.0f);
    float vol      = unit_vol * rad * rad * rad;

    memset(out, 0, sizeof(*out));
    out->pos[0] = m->pos[0];
    out->pos[1] = m->pos[1];
    out->pos[2] = m->pos[2];
    out->radius = rad;
    out->quat[0] = m->quat[0];
    out->quat[1] = m->quat[1];
    out->quat[2] = m->quat[2];
    out->quat[3] = m->quat[3];
    out->vel[0] = (float)vx * sv;
    out->vel[1] = (float)vy * sv;
    out->vel[2] = (float)vz * sv;
    out->inv_mass = 1.0f / fmaxf(dens * vol, 1.0e-8f);
    out->omega[0] = (float)wx * sw;
    out->omega[1] = (float)wy * sw;
    out->omega[2] = (float)wz * sw;
    out->shape_id = sid;
    out->arch_id  = sh->arch_flags & 0xFFu;
    out->is_sand  = snd;
    out->contact_load = ld_s * ld_s;
    out->contact_cnt  = cc;
}

static void configure_grid_dims(GranGpuSim *sim, const GranBodyGpu *bodies) {
    float r_max_c = 0.0f;
    float r_max_s = 0.0f;
    for (uint32_t i = 0u; i < sim->body_count; ++i) {
        if (bodies[i].is_sand == 0u) {
            if (bodies[i].radius > r_max_c) r_max_c = bodies[i].radius;
        } else {
            if (bodies[i].radius > r_max_s) r_max_s = bodies[i].radius;
        }
    }
    if (r_max_c < 0.004f) r_max_c = 0.004f;
    if (r_max_s < 0.002f) r_max_s = 0.002f;
    sim->r_max_coarse = r_max_c;
    sim->r_max_sand   = r_max_s;

    if (sim->body_count <= 1024u) {
        sim->fine_gx = 8u; sim->fine_gy = 20u; sim->fine_gz = 8u;
        sim->fine_cell_m = fmaxf(2.05f * r_max_s, 0.030f);
    } else if (sim->body_count <= 4096u) {
        sim->fine_gx = 12u; sim->fine_gy = 32u; sim->fine_gz = 12u;
        sim->fine_cell_m = fmaxf(2.05f * r_max_s, 0.0175f);
    } else {
        // High-N tight Brick-Z grid (multiples of 4): keeps ~1..4 sand grains per cell even at 65k!
        float f_cell = fmaxf(2.05f * r_max_s, 0.0058f);
        uint32_t fgx = ((uint32_t)ceilf(0.208f / f_cell) + 3u) & ~3u;
        if (fgx < 16u) fgx = 16u;
        if (fgx > 36u) fgx = 36u;
        uint32_t fgy = ((uint32_t)ceilf(0.56f / f_cell) + 3u) & ~3u;
        if (fgy < 40u) fgy = 40u;
        if (fgy > 96u) fgy = 96u;
        sim->fine_cell_m = fmaxf(f_cell, 0.208f / (float)fgx);
        sim->fine_gx = fgx;
        sim->fine_gy = fgy;
        sim->fine_gz = fgx;
    }
    sim->fine_cells    = sim->fine_gx * sim->fine_gy * sim->fine_gz;
    sim->fine_origin_x = -0.5f * (float)sim->fine_gx * sim->fine_cell_m;
    sim->fine_origin_z = -0.5f * (float)sim->fine_gz * sim->fine_cell_m;

    float c_min = (sim->body_count > 4096u) ? 0.0125f : 0.024f;
    sim->coarse_cell_m = fmaxf(2.05f * fmaxf(r_max_c, r_max_s), c_min);
    if (sim->body_count <= 1024u) {
        sim->coarse_gx = 4u; sim->coarse_gy = 12u; sim->coarse_gz = 4u;
    } else {
        sim->coarse_gx = 8u; sim->coarse_gy = 20u; sim->coarse_gz = 8u;
    }
    while ((float)sim->coarse_gx * sim->coarse_cell_m < 0.21f) sim->coarse_gx += 4u;
    while ((float)sim->coarse_gz * sim->coarse_cell_m < 0.21f) sim->coarse_gz += 4u;
    while ((float)sim->coarse_gy * sim->coarse_cell_m < 0.58f) sim->coarse_gy += 4u;

    sim->coarse_cells    = sim->coarse_gx * sim->coarse_gy * sim->coarse_gz;
    sim->coarse_origin_x = -0.5f * (float)sim->coarse_gx * sim->coarse_cell_m;
    sim->coarse_origin_z = -0.5f * (float)sim->coarse_gz * sim->coarse_cell_m;
    sim->grid_origin_y   = -0.02f;
}

static void upload_initial_bodies(GranGpuSim *sim, uint32_t master_seed, GranDropMode drop_mode) {
    GranBodyGpu *init_bodies = calloc(sim->body_count, sizeof(GranBodyGpu));
    if (init_bodies == nullptr) {
        return;
    }
    gran_fill_initial_bodies_n(master_seed, drop_mode, sim->specs_cpu, sim->body_count, init_bodies);
    configure_grid_dims(sim, init_bodies);

    if (sim->bodies_buf[0].buffer != VK_NULL_HANDLE && sim->bodies_buf[1].buffer != VK_NULL_HANDLE) {
        const VkDeviceSize b_bytes = (VkDeviceSize)sim->body_count * sizeof(GranBodyGpu);
        (void)da_buffer_write(&sim->bodies_buf[0], 0u, init_bodies, b_bytes);
        (void)da_buffer_write(&sim->bodies_buf[1], 0u, init_bodies, b_bytes);
    }

    if (sim->bodies_mla_buf[0].buffer != VK_NULL_HANDLE && sim->bodies_mla_buf[1].buffer != VK_NULL_HANDLE) {
        GranBodyMlaGpu *mla_init = calloc(sim->body_count, sizeof(GranBodyMlaGpu));
        if (mla_init != nullptr) {
            for (uint32_t i = 0u; i < sim->body_count; ++i) {
                pack_mla_body_host(&init_bodies[i], &mla_init[i]);
            }
            const VkDeviceSize m_bytes = (VkDeviceSize)sim->body_count * sizeof(GranBodyMlaGpu);
            (void)da_buffer_write(&sim->bodies_mla_buf[0], 0u, mla_init, m_bytes);
            (void)da_buffer_write(&sim->bodies_mla_buf[1], 0u, mla_init, m_bytes);
            free(mla_init);
        }
    }

    free(init_bodies);

    GranTelemGpu zero_tm = {0};
    (void)da_buffer_write(&sim->telem_buf, 0u, &zero_tm, sizeof zero_tm);
    if (sim->counters_buf.map != nullptr) {
        memset(sim->counters_buf.map, 0, 64u);
    }
    sim->active_buf  = 0u;
    sim->vibe_phase  = 0.0f;
    sim->vibe_y_cur  = 0.0f;
    sim->last_telem  = zero_tm;
    sim->telem_valid = false;
    for (uint32_t i = 0u; i < GRAN_TELEM_RING_SLOTS; ++i) {
        sim->ring_point[i] = 0u;
    }
}

static uint64_t sum_sim_vram(const GranGpuSim *sim) {
    const DaBuffer *bufs[] = {
        &sim->specs_buf, &sim->recipes_buf, &sim->hulls_buf, &sim->verts_buf,
        &sim->mla_shapes_buf, &sim->bodies_buf[0], &sim->bodies_buf[1],
        &sim->bodies_mla_buf[0], &sim->bodies_mla_buf[1],
        &sim->fine_cnt_buf, &sim->fine_off_buf, &sim->coarse_cnt_buf, &sim->coarse_off_buf,
        &sim->sorted_ids_buf, &sim->sorted_packed_buf,
        &sim->topk_ids_buf, &sim->topk_cnt_buf,
        &sim->pairs_buf, &sim->body_edge_cnt_buf, &sim->body_edge_off_buf, &sim->body_edge_refs_buf,
        &sim->nsa_cells_buf, &sim->counters_buf, &sim->uniforms_buf, &sim->wg_reduce_buf,
        &sim->telem_buf, &sim->telem_ring_buf,
    };
    uint64_t total = 0u;
    for (size_t i = 0u; i < sizeof(bufs) / sizeof(bufs[0]); ++i) {
        if (bufs[i]->buffer != VK_NULL_HANDLE) {
            total += (uint64_t)bufs[i]->bytes;
        }
    }
    return total;
}

static uint32_t compute_mla_max_pairs(uint32_t body_count) {
    if (body_count <= 8192u) {
        uint32_t p = (body_count * 29u) / 4u;
        return (p > 2048u) ? p : 2048u;
    }
    return body_count * 12u;
}

static float gran_effective_dt_s(const GranGpuSim *sim) {
    if (sim == nullptr || sim->body_count <= GRAN_BODY_COUNT) return 0.00050f;
    float r_ref = 0.0225f;
    float r_cur = (sim->r_max_coarse > 0.001f) ? sim->r_max_coarse : r_ref;
    if (r_cur >= r_ref) return 0.00050f;
    // Exact Rayleigh DEM scaling (dt proportional to physical grain radius) keeps delta/r constant at 65k!
    float dt = 0.00050f * (r_cur / r_ref);
    return (dt < 0.000110f) ? 0.000110f : dt;
}

static void pick_mesh_lod(uint32_t body_count, uint32_t *out_c_sub, uint32_t *out_s_sub) {
    if (body_count > 12000u) {
        *out_c_sub = 2u; // 80 tris / coarse stone (16x faster local draw at 65k bodies!)
        *out_s_sub = 1u; // 20 tris / sand grain
    } else if (body_count > 2000u) {
        *out_c_sub = 4u; // 320 tris / coarse stone (4x faster at 4k..12k!)
        *out_s_sub = 2u; // 80 tris / sand grain
    } else {
        *out_c_sub = GRAN_COARSE_SUBDIV; // 1280 tris / coarse stone
        *out_s_sub = GRAN_SAND_SUBDIV;   // 320 tris / sand grain
    }
}

int gran_gpu_sim_init_ex(VulkanContext *vk, GranGpuSim *sim, const GranSimInitCfg *cfg) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE || sim == nullptr || cfg == nullptr) {
        return -1;
    }
    uint32_t body_count = (cfg->body_count != 0u) ? cfg->body_count : GRAN_BODY_COUNT;
    if (body_count > GRAN_MAX_BODIES || (uint32_t)cfg->solver >= GRAN_SOLVER_COUNT) {
        return -1;
    }

    uint32_t c_sub = GRAN_COARSE_SUBDIV, s_sub = GRAN_SAND_SUBDIV;
    pick_mesh_lod(body_count, &c_sub, &s_sub);

    *sim = (GranGpuSim){
        .vk                = vk,
        .body_count        = body_count,
        .coarse_subdiv     = c_sub,
        .sand_subdiv       = s_sub,
        .coarse_mesh_verts = 20u * c_sub * c_sub * 3u,
        .sand_mesh_verts   = 20u * s_sub * s_sub * 3u,
        .solver            = cfg->solver,
        .ablation_flags    = cfg->ablation_flags,
        .enable_render     = cfg->enable_render,
    };
    gran_split_body_counts(body_count, &sim->coarse_count, &sim->sand_count);
    uint32_t wgr_wg = (!cfg->enable_render && (cfg->solver == GRAN_SOLVER_MLA || cfg->solver == GRAN_SOLVER_NSA)) ? 64u : 16u;
    sim->wg_reduce_count = (body_count + wgr_wg - 1u) / wgr_wg;
    if (sim->wg_reduce_count == 0u) sim->wg_reduce_count = 1u;
    sim->max_pairs = body_count * 16u + 64u;

    if (make_compute_layout(vk, sizeof(GranGenPush),      &sim->gen_layout) != 0 ||
        make_compute_layout(vk, sizeof(GranDemPush),      &sim->dem_layout) != 0 ||
        make_compute_layout(vk, sizeof(GranDeepSeekPush), &sim->ds_layout)  != 0) {
        gran_gpu_sim_shutdown(sim);
        return -1;
    }

    const bool render_only = cfg->render_only;
    const bool all_pipes   = cfg->enable_render && !render_only;
    const bool need_exact  = !render_only && (all_pipes || cfg->solver == GRAN_SOLVER_EXACT);
    const bool need_dsa    = !render_only && (all_pipes || cfg->solver == GRAN_SOLVER_DSA);
    const bool need_mla    = !render_only && (all_pipes || cfg->solver == GRAN_SOLVER_MLA);
    const bool need_nsa    = !render_only && (all_pipes || cfg->solver == GRAN_SOLVER_NSA);
    const bool need_csr    = need_dsa || need_mla || need_nsa;

    sim->pipe_gen_seed = make_pipe(vk, k_gen_seed_spv, sizeof k_gen_seed_spv, sim->gen_layout, 0u, true);
    if (sim->pipe_gen_seed == VK_NULL_HANDLE) {
        gran_gpu_sim_shutdown(sim);
        return -1;
    }
    if (cfg->enable_render) {
        sim->pipe_gen_mesh = make_pipe(vk, k_gen_mesh_spv, sizeof k_gen_mesh_spv, sim->gen_layout, 0u, true);
        if (sim->pipe_gen_mesh == VK_NULL_HANDLE) {
            gran_gpu_sim_shutdown(sim);
            return -1;
        }
    }
    if (need_exact) {
        sim->pipe_grid_clear = make_pipe(vk, k_grid_clear_spv, sizeof k_grid_clear_spv, sim->dem_layout, 0u, true);
        sim->pipe_dem_step   = make_pipe(vk, k_dem_step_spv,   sizeof k_dem_step_spv,   sim->dem_layout, 0u, false);
        if (sim->pipe_grid_clear == VK_NULL_HANDLE || sim->pipe_dem_step == VK_NULL_HANDLE) {
            gran_gpu_sim_shutdown(sim);
            return -1;
        }
    }
    if (need_csr) {
        sim->pipe_ds_grid_clear   = make_pipe(vk, k_ds_grid_clear_spv,   sizeof k_ds_grid_clear_spv,   sim->ds_layout, 0u,  false);
        sim->pipe_ds_grid_count   = make_pipe(vk, k_ds_grid_count_spv,   sizeof k_ds_grid_count_spv,   sim->ds_layout, 0u,  false);
        sim->pipe_ds_grid_prefix  = make_pipe(vk, k_ds_grid_prefix_spv,  sizeof k_ds_grid_prefix_spv,  sim->ds_layout, 16u, true);
        sim->pipe_ds_grid_scatter = make_pipe(vk, k_ds_grid_scatter_spv, sizeof k_ds_grid_scatter_spv, sim->ds_layout, 0u,  false);
        if (sim->pipe_ds_grid_clear   == VK_NULL_HANDLE ||
            sim->pipe_ds_grid_count   == VK_NULL_HANDLE ||
            sim->pipe_ds_grid_prefix  == VK_NULL_HANDLE ||
            sim->pipe_ds_grid_scatter == VK_NULL_HANDLE) {
            gran_gpu_sim_shutdown(sim);
            return -1;
        }
    }
    if (need_dsa || need_nsa) {
        sim->pipe_dsa_edge_prefix = make_pipe(vk, k_dsa_edge_prefix_spv, sizeof k_dsa_edge_prefix_spv, sim->ds_layout, 16u, true);
        if (sim->pipe_dsa_edge_prefix == VK_NULL_HANDLE) {
            gran_gpu_sim_shutdown(sim);
            return -1;
        }
    }
    if (need_dsa) {
        sim->pipe_dsa_index       = make_pipe(vk, k_dsa_index_spv,       sizeof k_dsa_index_spv,       sim->ds_layout, 16u, true);
        sim->pipe_dsa_sym_pairs   = make_pipe(vk, k_dsa_sym_pairs_spv,   sizeof k_dsa_sym_pairs_spv,   sim->ds_layout, 0u,  false);
        sim->pipe_dsa_narrowphase = make_pipe(vk, k_dsa_narrowphase_spv, sizeof k_dsa_narrowphase_spv, sim->ds_layout, 0u,  false);
        sim->pipe_dsa_integrate   = make_pipe(vk, k_dsa_integrate_spv,   sizeof k_dsa_integrate_spv,   sim->ds_layout, 0u,  false);
        if (sim->pipe_dsa_index       == VK_NULL_HANDLE ||
            sim->pipe_dsa_sym_pairs   == VK_NULL_HANDLE ||
            sim->pipe_dsa_narrowphase == VK_NULL_HANDLE ||
            sim->pipe_dsa_integrate   == VK_NULL_HANDLE) {
            gran_gpu_sim_shutdown(sim);
            return -1;
        }
    }
    if (need_mla) {
        sim->pipe_mla_cull      = make_pipe(vk, k_mla_cull_spv,      sizeof k_mla_cull_spv,      sim->ds_layout, 0u, false);
        sim->pipe_mla_step_fast = make_pipe(vk, k_mla_step_fast_spv, sizeof k_mla_step_fast_spv, sim->ds_layout, 0u, false);
        sim->pipe_mla_overflow  = make_pipe(vk, k_mla_overflow_spv,  sizeof k_mla_overflow_spv,  sim->ds_layout, 0u, false);
        sim->pipe_mla_step      = make_pipe(vk, k_mla_step_spv,      sizeof k_mla_step_spv,      sim->ds_layout, 0u, false);
        if (sim->pipe_mla_cull      == VK_NULL_HANDLE ||
            sim->pipe_mla_step_fast == VK_NULL_HANDLE ||
            sim->pipe_mla_overflow  == VK_NULL_HANDLE ||
            sim->pipe_mla_step      == VK_NULL_HANDLE) {
            gran_gpu_sim_shutdown(sim);
            return -1;
        }
    }
    if (need_nsa) {
        sim->pipe_nsa_compress    = make_pipe(vk, k_nsa_compress_spv,    sizeof k_nsa_compress_spv,    sim->ds_layout, 0u, false);
        sim->pipe_nsa_pairs       = make_pipe(vk, k_nsa_pairs_spv,       sizeof k_nsa_pairs_spv,       sim->ds_layout, 0u, false);
        sim->pipe_nsa_narrowphase = make_pipe(vk, k_nsa_narrowphase_spv, sizeof k_nsa_narrowphase_spv, sim->ds_layout, 0u, false);
        sim->pipe_nsa_integrate   = make_pipe(vk, k_nsa_integrate_spv,   sizeof k_nsa_integrate_spv,   sim->ds_layout, 0u, false);
        if (sim->pipe_nsa_compress    == VK_NULL_HANDLE ||
            sim->pipe_nsa_pairs       == VK_NULL_HANDLE ||
            sim->pipe_nsa_narrowphase == VK_NULL_HANDLE ||
            sim->pipe_nsa_integrate   == VK_NULL_HANDLE) {
            gran_gpu_sim_shutdown(sim);
            return -1;
        }
    }

    gran_fill_all_shapes(cfg->master_seed, sim->specs_cpu);

    // Pre-compute initial bodies temporarily to get exact r_max_c/r_max_s for CSR grid sizing
    GranBodyGpu *probe_bodies = calloc(body_count, sizeof(GranBodyGpu));
    if (probe_bodies == nullptr) {
        gran_gpu_sim_shutdown(sim);
        return -1;
    }
    gran_fill_initial_bodies_n(cfg->master_seed, cfg->drop_mode, sim->specs_cpu, body_count, probe_bodies);
    configure_grid_dims(sim, probe_bodies);

    const VkBufferUsageFlags u_bda = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const VkBufferUsageFlags u_ind = u_bda | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;

    const VkDeviceSize sp_bytes  = (VkDeviceSize)GRAN_SHAPE_COUNT * sizeof(GranShapeSpecGpu);
    const VkDeviceSize tm_bytes  = sizeof(GranTelemGpu);
    const VkDeviceSize tr_bytes  = (VkDeviceSize)GRAN_TELEM_RING_SLOTS * tm_bytes;
    const VkDeviceSize wgr_bytes = (VkDeviceSize)sim->wg_reduce_count * sizeof(GranWgReduceGpu);

    if (da_buffer_create(vk, sp_bytes,  u_bda, true, &sim->specs_buf)      != 0 ||
        da_buffer_create(vk, tm_bytes,  u_bda, true, &sim->telem_buf)      != 0 ||
        da_buffer_create(vk, tr_bytes,  u_bda, true, &sim->telem_ring_buf) != 0 ||
        da_buffer_create(vk, wgr_bytes, u_bda, true, &sim->wg_reduce_buf)  != 0) {
        free(probe_bodies);
        gran_gpu_sim_shutdown(sim);
        return -1;
    }

    if (cfg->enable_render) {
        const VkDeviceSize v_bytes = (VkDeviceSize)GRAN_SHAPE_COUNT * GRAN_MAX_VERTS_PER_SHAPE * sizeof(GranMeshVertGpu);
        if (da_buffer_create(vk, v_bytes, u_bda, false, &sim->verts_buf) != 0) {
            free(probe_bodies);
            gran_gpu_sim_shutdown(sim);
            return -1;
        }
    }

    if (need_exact || need_dsa || need_nsa || cfg->enable_render) {
        const VkDeviceSize rc_bytes = (VkDeviceSize)GRAN_SHAPE_COUNT * sizeof(GranRecipeGpu);
        const VkDeviceSize hl_bytes = (VkDeviceSize)GRAN_SHAPE_COUNT * sizeof(GranHullGpu);
        const VkDeviceSize b_bytes  = (VkDeviceSize)body_count * sizeof(GranBodyGpu);
        if (da_buffer_create(vk, rc_bytes, u_bda, true, &sim->recipes_buf)   != 0 ||
            da_buffer_create(vk, hl_bytes, u_bda, true, &sim->hulls_buf)     != 0 ||
            da_buffer_create(vk, b_bytes,  u_bda, true, &sim->bodies_buf[0]) != 0 ||
            da_buffer_create(vk, b_bytes,  u_bda, true, &sim->bodies_buf[1]) != 0) {
            free(probe_bodies);
            gran_gpu_sim_shutdown(sim);
            return -1;
        }
    }

    if (need_mla) {
        const VkDeviceSize ms_bytes = (VkDeviceSize)GRAN_SHAPE_COUNT * sizeof(GranMlaShapeGpu);
        const VkDeviceSize mb_bytes = (VkDeviceSize)body_count * sizeof(GranBodyMlaGpu);
        if (da_buffer_create(vk, ms_bytes, u_bda, true, &sim->mla_shapes_buf)    != 0 ||
            da_buffer_create(vk, mb_bytes, u_bda, true, &sim->bodies_mla_buf[0]) != 0 ||
            da_buffer_create(vk, mb_bytes, u_bda, true, &sim->bodies_mla_buf[1]) != 0) {
            free(probe_bodies);
            gran_gpu_sim_shutdown(sim);
            return -1;
        }
    }

    if (need_csr) {
        const VkDeviceSize fc_bytes  = (VkDeviceSize)sim->fine_cells * sizeof(uint32_t);
        const VkDeviceSize cc_bytes  = (VkDeviceSize)sim->coarse_cells * sizeof(uint32_t);
        const VkDeviceSize si_bytes  = (VkDeviceSize)body_count * sizeof(uint32_t);
        const VkDeviceSize cnt_bytes = (VkDeviceSize)(16u + 512u) * sizeof(uint32_t);
        if (da_buffer_create(vk, fc_bytes,  u_bda, false, &sim->fine_cnt_buf)   != 0 ||
            da_buffer_create(vk, fc_bytes,  u_bda, false, &sim->fine_off_buf)   != 0 ||
            da_buffer_create(vk, cc_bytes,  u_bda, false, &sim->coarse_cnt_buf) != 0 ||
            da_buffer_create(vk, cc_bytes,  u_bda, false, &sim->coarse_off_buf) != 0 ||
            da_buffer_create(vk, si_bytes,  u_bda, false, &sim->sorted_ids_buf) != 0 ||
            da_buffer_create(vk, cnt_bytes, u_ind, true,  &sim->counters_buf)   != 0 ||
            da_buffer_create(vk, sizeof(GranDeepSeekUniformsGpu), u_bda, true, &sim->uniforms_buf) != 0) {
            free(probe_bodies);
            gran_gpu_sim_shutdown(sim);
            return -1;
        }
    }

    if (need_dsa) {
        const VkDeviceSize pk_bytes  = (VkDeviceSize)body_count * sizeof(GranBodyPackedGpu);
        const VkDeviceSize tkc_bytes = (VkDeviceSize)body_count * sizeof(uint32_t);
        if (da_buffer_create(vk, pk_bytes,  u_bda, false, &sim->sorted_packed_buf) != 0 ||
            da_buffer_create(vk, tkc_bytes, u_bda, false, &sim->topk_cnt_buf)      != 0) {
            free(probe_bodies);
            gran_gpu_sim_shutdown(sim);
            return -1;
        }
    }

    if (need_dsa || need_mla) {
        const VkDeviceSize dsa_bytes = need_dsa ? ((VkDeviceSize)body_count * GRAN_DSA_TOPK * sizeof(uint32_t)) : 0u;
        const VkDeviceSize mla_bytes = need_mla ? ((VkDeviceSize)compute_mla_max_pairs(body_count) * sizeof(uint32_t)) : 0u;
        const VkDeviceSize tki_bytes = (dsa_bytes > mla_bytes) ? dsa_bytes : mla_bytes;
        if (da_buffer_create(vk, tki_bytes, u_bda, false, &sim->topk_ids_buf) != 0) {
            free(probe_bodies);
            gran_gpu_sim_shutdown(sim);
            return -1;
        }
    }

    if (need_dsa || need_nsa) {
        const VkDeviceSize tkc_bytes = (VkDeviceSize)body_count * sizeof(uint32_t);
        const VkDeviceSize pr_bytes  = (VkDeviceSize)sim->max_pairs * sizeof(GranPairEdgeGpu);
        const VkDeviceSize ref_bytes = (VkDeviceSize)sim->max_pairs * 2u * sizeof(uint32_t);
        if (da_buffer_create(vk, pr_bytes,  u_bda, false, &sim->pairs_buf)          != 0 ||
            da_buffer_create(vk, tkc_bytes, u_bda, false, &sim->body_edge_cnt_buf)  != 0 ||
            da_buffer_create(vk, tkc_bytes, u_bda, false, &sim->body_edge_off_buf)  != 0 ||
            da_buffer_create(vk, ref_bytes, u_bda, false, &sim->body_edge_refs_buf) != 0) {
            free(probe_bodies);
            gran_gpu_sim_shutdown(sim);
            return -1;
        }
    }

    if (need_nsa) {
        const VkDeviceSize nsa_bytes = (VkDeviceSize)sim->coarse_cells * sizeof(GranNsaCellCmpGpu);
        if (da_buffer_create(vk, nsa_bytes, u_bda, false, &sim->nsa_cells_buf) != 0) {
            free(probe_bodies);
            gran_gpu_sim_shutdown(sim);
            return -1;
        }
    }

    (void)da_buffer_write(&sim->specs_buf, 0u, sim->specs_cpu, sp_bytes);
    if (sim->bodies_buf[0].buffer != VK_NULL_HANDLE) {
        const VkDeviceSize b_bytes = (VkDeviceSize)body_count * sizeof(GranBodyGpu);
        (void)da_buffer_write(&sim->bodies_buf[0], 0u, probe_bodies, b_bytes);
        (void)da_buffer_write(&sim->bodies_buf[1], 0u, probe_bodies, b_bytes);
    }
    if (sim->bodies_mla_buf[0].buffer != VK_NULL_HANDLE) {
        GranBodyMlaGpu *mla_init = calloc(body_count, sizeof(GranBodyMlaGpu));
        if (mla_init != nullptr) {
            for (uint32_t i = 0u; i < body_count; ++i) {
                pack_mla_body_host(&probe_bodies[i], &mla_init[i]);
            }
            const VkDeviceSize m_bytes = (VkDeviceSize)body_count * sizeof(GranBodyMlaGpu);
            (void)da_buffer_write(&sim->bodies_mla_buf[0], 0u, mla_init, m_bytes);
            (void)da_buffer_write(&sim->bodies_mla_buf[1], 0u, mla_init, m_bytes);
            free(mla_init);
        }
    }
    free(probe_bodies);

    GranTelemGpu zero_tm = {0};
    (void)da_buffer_write(&sim->telem_buf, 0u, &zero_tm, sizeof zero_tm);
    if (sim->counters_buf.map != nullptr) {
        memset(sim->counters_buf.map, 0, 64u);
    }

    sim->sim_vram_bytes = sum_sim_vram(sim);
    sim->dirty_shapes   = true;
    sim->ready          = true;

    if (!cfg->quiet) {
        printf("[GPU-GranBox] Armed: solver=%s | %u shapes | %u bodies (%u coarse + %u sand) | VRAM=%.2f MiB\n",
               gran_solver_mode_name(sim->solver), GRAN_SHAPE_COUNT,
               sim->body_count, sim->coarse_count, sim->sand_count,
               (double)sim->sim_vram_bytes / (1024.0 * 1024.0));
        fflush(stdout);
    }
    return 0;
}

int gran_gpu_sim_init(VulkanContext *vk, GranGpuSim *sim, uint32_t master_seed, GranDropMode drop_mode) {
    GranSimInitCfg cfg = {
        .master_seed    = master_seed,
        .drop_mode      = drop_mode,
        .solver         = GRAN_SOLVER_EXACT,
        .body_count     = GRAN_BODY_COUNT,
        .ablation_flags = 0u,
        .enable_render  = true,
        .quiet          = false,
    };
    return gran_gpu_sim_init_ex(vk, sim, &cfg);
}

void gran_gpu_sim_shutdown(GranGpuSim *sim) {
    if (sim == nullptr) {
        return;
    }
    VulkanContext *vk = sim->vk;
    if (vk != nullptr && vk->device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(vk->device);
        da_buffer_destroy(vk, &sim->specs_buf);
        da_buffer_destroy(vk, &sim->recipes_buf);
        da_buffer_destroy(vk, &sim->hulls_buf);
        da_buffer_destroy(vk, &sim->verts_buf);
        da_buffer_destroy(vk, &sim->mla_shapes_buf);
        da_buffer_destroy(vk, &sim->bodies_buf[0]);
        da_buffer_destroy(vk, &sim->bodies_buf[1]);
        da_buffer_destroy(vk, &sim->bodies_mla_buf[0]);
        da_buffer_destroy(vk, &sim->bodies_mla_buf[1]);
        da_buffer_destroy(vk, &sim->fine_cnt_buf);
        da_buffer_destroy(vk, &sim->fine_off_buf);
        da_buffer_destroy(vk, &sim->coarse_cnt_buf);
        da_buffer_destroy(vk, &sim->coarse_off_buf);
        da_buffer_destroy(vk, &sim->sorted_ids_buf);
        da_buffer_destroy(vk, &sim->sorted_packed_buf);
        da_buffer_destroy(vk, &sim->topk_ids_buf);
        da_buffer_destroy(vk, &sim->topk_cnt_buf);
        da_buffer_destroy(vk, &sim->pairs_buf);
        da_buffer_destroy(vk, &sim->body_edge_cnt_buf);
        da_buffer_destroy(vk, &sim->body_edge_off_buf);
        da_buffer_destroy(vk, &sim->body_edge_refs_buf);
        da_buffer_destroy(vk, &sim->nsa_cells_buf);
        da_buffer_destroy(vk, &sim->counters_buf);
        da_buffer_destroy(vk, &sim->uniforms_buf);
        da_buffer_destroy(vk, &sim->wg_reduce_buf);
        da_buffer_destroy(vk, &sim->telem_buf);
        da_buffer_destroy(vk, &sim->telem_ring_buf);

        VkPipeline pipes[] = {
            sim->pipe_gen_seed, sim->pipe_gen_mesh, sim->pipe_grid_clear, sim->pipe_dem_step,
            sim->pipe_ds_grid_clear, sim->pipe_ds_grid_count, sim->pipe_ds_grid_prefix, sim->pipe_ds_grid_scatter,
            sim->pipe_dsa_index, sim->pipe_dsa_sym_pairs, sim->pipe_dsa_edge_prefix,
            sim->pipe_dsa_narrowphase, sim->pipe_dsa_integrate,
            sim->pipe_mla_cull, sim->pipe_mla_step_fast, sim->pipe_mla_overflow, sim->pipe_mla_step,
            sim->pipe_nsa_compress, sim->pipe_nsa_pairs, sim->pipe_nsa_narrowphase, sim->pipe_nsa_integrate,
        };
        for (size_t i = 0u; i < sizeof(pipes) / sizeof(pipes[0]); ++i) {
            if (pipes[i] != VK_NULL_HANDLE) vulkan_pipe_release(vk, pipes[i]);
        }
        if (sim->gen_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, sim->gen_layout, nullptr);
        if (sim->dem_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, sim->dem_layout, nullptr);
        if (sim->ds_layout  != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, sim->ds_layout,  nullptr);
    }
    *sim = (GranGpuSim){0};
}

void gran_gpu_sim_reset_ex(GranGpuSim *sim, uint32_t master_seed, GranDropMode drop_mode,
                           GranSolverMode solver, uint32_t ablation_flags, bool regenerate_shapes) {
    if (sim == nullptr || !sim->ready || sim->vk == nullptr) {
        return;
    }
    vkDeviceWaitIdle(sim->vk->device);
    sim->solver         = solver;
    sim->ablation_flags = ablation_flags;
    if (regenerate_shapes) {
        gran_fill_all_shapes(master_seed, sim->specs_cpu);
        (void)da_buffer_write(&sim->specs_buf, 0u, sim->specs_cpu,
                              (VkDeviceSize)GRAN_SHAPE_COUNT * sizeof(GranShapeSpecGpu));
        sim->dirty_shapes = true;
    }
    upload_initial_bodies(sim, master_seed, drop_mode);
}

void gran_gpu_sim_reset(GranGpuSim *sim, uint32_t master_seed, GranDropMode drop_mode, bool regenerate_shapes) {
    if (sim == nullptr) return;
    gran_gpu_sim_reset_ex(sim, master_seed, drop_mode, sim->solver, sim->ablation_flags, regenerate_shapes);
}

static void record_shape_gen(GranGpuSim *sim, VkCommandBuffer cmd) {
    sim->dirty_shapes = false;
    const GranGenPush gp = {
        .specs_bda      = sim->specs_buf.address,
        .recipes_bda    = sim->recipes_buf.address,
        .hulls_bda      = sim->hulls_buf.address,
        .verts_bda      = sim->verts_buf.address,
        .mla_shapes_bda = sim->mla_shapes_buf.address,
        .shape_count    = GRAN_SHAPE_COUNT,
        .pad0           = sim->coarse_subdiv,
        .pad1           = sim->sand_subdiv,
    };
    vkCmdPushConstants(cmd, sim->gen_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof gp, &gp);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_gen_seed);
    vkCmdDispatch(cmd, 1u, 1u, 1u);
    emit_compute_barrier(cmd);

    if (sim->enable_render && sim->pipe_gen_mesh != VK_NULL_HANDLE && sim->verts_buf.address != 0u) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_gen_mesh);
        const uint32_t mesh_tris = GRAN_SHAPE_COUNT * GRAN_COARSE_TRIS;
        vkCmdDispatch(cmd, (mesh_tris + 63u) / 64u, 1u, 1u);
        emit_compute_barrier(cmd);
    }
}

static void upload_ds_uniforms(GranGpuSim *sim, VkCommandBuffer cmd,
                               float dt_s, float vibe_amp, uint32_t substeps_frame) {
    const uint32_t eff_max_pairs = (sim->solver == GRAN_SOLVER_MLA)
        ? compute_mla_max_pairs(sim->body_count)
        : sim->max_pairs;
    const GranDeepSeekUniformsGpu u = {
        .bodies_in_bda      = sim->bodies_buf[0].address,
        .bodies_out_bda     = sim->bodies_buf[1].address,
        .bodies_mla_in_bda  = sim->bodies_mla_buf[0].address,
        .bodies_mla_out_bda = sim->bodies_mla_buf[1].address,
        .specs_bda          = sim->specs_buf.address,
        .recipes_bda        = sim->recipes_buf.address,
        .hulls_bda          = sim->hulls_buf.address,
        .mla_shapes_bda     = sim->mla_shapes_buf.address,
        .fine_cnt_bda       = sim->fine_cnt_buf.address,
        .fine_off_bda       = sim->fine_off_buf.address,
        .coarse_cnt_bda     = sim->coarse_cnt_buf.address,
        .coarse_off_bda     = sim->coarse_off_buf.address,
        .sorted_ids_bda     = sim->sorted_ids_buf.address,
        .sorted_packed_bda  = (sim->solver == GRAN_SOLVER_DSA) ? sim->sorted_packed_buf.address : 0u,
        .topk_ids_bda       = sim->topk_ids_buf.address,
        .topk_cnt_bda       = sim->topk_cnt_buf.address,
        .pairs_bda          = sim->pairs_buf.address,
        .body_edge_cnt_bda  = sim->body_edge_cnt_buf.address,
        .body_edge_off_bda  = sim->body_edge_off_buf.address,
        .body_edge_refs_bda = sim->body_edge_refs_buf.address,
        .nsa_cells_bda      = sim->nsa_cells_buf.address,
        .telem_bda          = sim->telem_buf.address,
        .counters_bda       = sim->counters_buf.address,
        .wg_reduce_bda      = sim->wg_reduce_buf.address,
        .body_count         = sim->body_count,
        .coarse_count       = sim->coarse_count,
        .fine_gx            = sim->fine_gx,
        .fine_gy            = sim->fine_gy,
        .fine_gz            = sim->fine_gz,
        .fine_cells         = sim->fine_cells,
        .coarse_gx          = sim->coarse_gx,
        .coarse_gy          = sim->coarse_gy,
        .coarse_gz          = sim->coarse_gz,
        .coarse_cells       = sim->coarse_cells,
        .fine_cell_m        = sim->fine_cell_m,
        .coarse_cell_m      = sim->coarse_cell_m,
        .r_max_sand         = sim->r_max_sand,
        .r_max_coarse       = sim->r_max_coarse,
        .dt_s               = dt_s,
        .vibe_amp           = vibe_amp,
        .vibe_phase         = sim->vibe_phase,
        .solver_mode        = (uint32_t)sim->solver,
        .ablation_flags     = sim->ablation_flags,
        .final_substep      = 0u,
        .substeps_frame     = substeps_frame,
        .max_pairs          = eff_max_pairs,
        .fine_origin_x      = sim->fine_origin_x,
        .fine_origin_z      = sim->fine_origin_z,
        .coarse_origin_x    = sim->coarse_origin_x,
        .coarse_origin_z    = sim->coarse_origin_z,
        .grid_origin_y      = sim->grid_origin_y,
    };

    VkMemoryBarrier2 pre_upd = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
    };
    VkDependencyInfo pre_dep = {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1u,
        .pMemoryBarriers    = &pre_upd,
    };
    vkCmdPipelineBarrier2(cmd, &pre_dep);

    vkCmdUpdateBuffer(cmd, sim->uniforms_buf.buffer, sim->uniforms_buf.offset, sizeof u, &u);
    VkMemoryBarrier2 upd_bar = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
    };
    VkDependencyInfo upd_dep = {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1u,
        .pMemoryBarriers    = &upd_bar,
    };
    vkCmdPipelineBarrier2(cmd, &upd_dep);
}

static void record_substep(GranGpuSim *sim, VkCommandBuffer cmd,
                           float dt_s, float vibe_amp, uint32_t substeps_frame, bool is_final) {
    uint32_t src_idx = sim->active_buf;
    uint32_t dst_idx = src_idx ^ 1u;

    if (sim->solver == GRAN_SOLVER_EXACT) {
        const uint32_t body_wgs = (sim->body_count + 15u) / 16u;
        const uint32_t zero_g_flag = ((sim->ablation_flags & GRAN_ABLATION_ZERO_G) != 0u) ? (1u << 16u) : 0u;
        uint32_t rc_bits = 0u, rs_bits = 0u;
        memcpy(&rc_bits, &sim->r_max_coarse, sizeof rc_bits);
        memcpy(&rs_bits, &sim->r_max_sand,   sizeof rs_bits);
        const uint64_t rmax_packed = (uint64_t)rc_bits | ((uint64_t)rs_bits << 32u);
        const GranDemPush dp = {
            .bodies_in_bda  = sim->bodies_buf[src_idx].address,
            .bodies_out_bda = sim->bodies_buf[dst_idx].address,
            .specs_bda      = sim->specs_buf.address,
            .recipes_bda    = sim->recipes_buf.address,
            .hulls_bda      = sim->hulls_buf.address,
            .grid_cnt_bda   = is_final ? sim->wg_reduce_buf.address : 0u,
            .grid_ids_bda   = rmax_packed,
            .telem_bda      = sim->telem_buf.address,
            .body_count     = sim->body_count,
            .dt_s           = dt_s,
            .vibe_amp       = vibe_amp,
            .vibe_phase     = sim->vibe_phase,
            .final_substep  = is_final ? 1u : 0u,
            .pad0           = (substeps_frame & 0xFFFFu) | zero_g_flag,
        };
        vkCmdPushConstants(cmd, sim->dem_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof dp, &dp);
        if (is_final) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_grid_clear);
            vkCmdDispatch(cmd, 1u, 1u, 1u);
            emit_compute_barrier(cmd);
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_dem_step);
        vkCmdDispatch(cmd, body_wgs, 1u, 1u);
        emit_compute_barrier(cmd);
        sim->active_buf = dst_idx;
        return;
    }

    uint32_t vibe_bits = 0u;
    memcpy(&vibe_bits, &sim->vibe_phase, sizeof vibe_bits);
    const GranDeepSeekPush dsp = {
        .uniforms_bda = sim->uniforms_buf.address,
        .pass_arg0    = (src_idx & 1u) | (is_final ? 2u : 0u) | ((substeps_frame & 0xFFFFu) << 16u),
        .pass_arg1    = vibe_bits,
    };
    vkCmdPushConstants(cmd, sim->ds_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof dsp, &dsp);

    // 1. Two-Tier Brick-Z Spatial CSR
    uint32_t clr_n = sim->fine_cells;
    if (sim->coarse_cells > clr_n) clr_n = sim->coarse_cells;
    if (sim->body_count   > clr_n) clr_n = sim->body_count;
    if (clr_n == 0u) clr_n = 1u;
    const uint32_t wg_64 = (sim->body_count + 63u) / 64u;
    const uint32_t wg_16 = (sim->body_count + 15u) / 16u;

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_ds_grid_clear);
    vkCmdDispatch(cmd, (clr_n + 255u) / 256u, 1u, 1u);
    emit_compute_barrier(cmd);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_ds_grid_count);
    vkCmdDispatch(cmd, wg_64, 1u, 1u);
    emit_compute_barrier(cmd);

    // Multi-block Wave16 hierarchical prefix sum for coarse & fine grids
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_ds_grid_prefix);
    for (uint32_t g = 0u; g < 2u; ++g) {
        const uint32_t cells = (g == 0u) ? sim->coarse_cells : sim->fine_cells;
        const uint32_t nblk  = (cells + 255u) / 256u;
        const uint32_t gbit  = (g << 4u);
        if (nblk <= 1u) {
            GranDeepSeekPush pp = dsp;
            pp.pass_arg0 = (dsp.pass_arg0 & ~0x3Cu) | gbit | (1u << 5u);
            vkCmdPushConstants(cmd, sim->ds_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof pp, &pp);
            vkCmdDispatch(cmd, 1u, 1u, 1u);
            emit_compute_barrier(cmd);
        } else {
            GranDeepSeekPush pp = dsp;
            pp.pass_arg0 = (dsp.pass_arg0 & ~0x3Cu) | gbit | (0u << 2u);
            vkCmdPushConstants(cmd, sim->ds_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof pp, &pp);
            vkCmdDispatch(cmd, nblk, 1u, 1u);
            emit_compute_barrier(cmd);

            pp.pass_arg0 = (dsp.pass_arg0 & ~0x3Cu) | gbit | (1u << 2u);
            vkCmdPushConstants(cmd, sim->ds_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof pp, &pp);
            vkCmdDispatch(cmd, 1u, 1u, 1u);
            emit_compute_barrier(cmd);

            pp.pass_arg0 = (dsp.pass_arg0 & ~0x3Cu) | gbit | (2u << 2u);
            vkCmdPushConstants(cmd, sim->ds_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof pp, &pp);
            vkCmdDispatch(cmd, nblk, 1u, 1u);
            emit_compute_barrier(cmd);
        }
    }
    vkCmdPushConstants(cmd, sim->ds_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof dsp, &dsp);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_ds_grid_scatter);
    vkCmdDispatch(cmd, wg_64, 1u, 1u);
    emit_compute_barrier(cmd);

    if (sim->solver == GRAN_SOLVER_DSA) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_dsa_index);
        vkCmdDispatch(cmd, wg_16, 1u, 1u);
        emit_compute_barrier(cmd);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_dsa_sym_pairs);
        vkCmdDispatch(cmd, wg_64, 1u, 1u);
        emit_compute_barrier(cmd);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_dsa_edge_prefix);
        const uint32_t eblk = (sim->body_count + 255u) / 256u;
        if (eblk <= 1u) {
            GranDeepSeekPush pp = dsp;
            pp.pass_arg0 = (dsp.pass_arg0 & ~0x3Cu) | (1u << 5u);
            vkCmdPushConstants(cmd, sim->ds_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof pp, &pp);
            vkCmdDispatch(cmd, 1u, 1u, 1u);
            emit_compute_indirect_barrier(cmd);
        } else {
            GranDeepSeekPush pp = dsp;
            pp.pass_arg0 = (dsp.pass_arg0 & ~0x3Cu) | (0u << 2u);
            vkCmdPushConstants(cmd, sim->ds_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof pp, &pp);
            vkCmdDispatch(cmd, eblk, 1u, 1u);
            emit_compute_barrier(cmd);

            pp.pass_arg0 = (dsp.pass_arg0 & ~0x3Cu) | (1u << 2u);
            vkCmdPushConstants(cmd, sim->ds_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof pp, &pp);
            vkCmdDispatch(cmd, 1u, 1u, 1u);
            emit_compute_barrier(cmd);

            pp.pass_arg0 = (dsp.pass_arg0 & ~0x3Cu) | (2u << 2u);
            vkCmdPushConstants(cmd, sim->ds_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof pp, &pp);
            vkCmdDispatch(cmd, eblk, 1u, 1u);
            emit_compute_indirect_barrier(cmd);
        }
        vkCmdPushConstants(cmd, sim->ds_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof dsp, &dsp);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_dsa_narrowphase);
        vkCmdDispatchIndirect(cmd, sim->counters_buf.buffer, sim->counters_buf.offset + 16u);
        emit_compute_barrier(cmd);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_dsa_integrate);
        vkCmdDispatch(cmd, wg_16, 1u, 1u);
        emit_compute_barrier(cmd);
    } else if (sim->solver == GRAN_SOLVER_MLA) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_mla_cull);
        vkCmdDispatch(cmd, wg_64, 1u, 1u);
        emit_compute_indirect_barrier(cmd);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_mla_step_fast);
        vkCmdDispatchIndirect(cmd, sim->counters_buf.buffer, sim->counters_buf.offset + 16u);
        emit_compute_indirect_barrier(cmd);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_mla_overflow);
        vkCmdDispatchIndirect(cmd, sim->counters_buf.buffer, sim->counters_buf.offset + 32u);
        emit_compute_barrier(cmd);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_mla_step);
        vkCmdDispatch(cmd, wg_64, 1u, 1u);
        emit_compute_barrier(cmd);
    } else {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_nsa_compress);
        vkCmdDispatch(cmd, (sim->coarse_cells + 63u) / 64u, 1u, 1u);
        emit_compute_barrier(cmd);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_nsa_pairs);
        vkCmdDispatch(cmd, wg_64, 1u, 1u);
        emit_compute_barrier(cmd);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_dsa_edge_prefix);
        const uint32_t eblk = (sim->body_count + 255u) / 256u;
        if (eblk <= 1u) {
            GranDeepSeekPush pp = dsp;
            pp.pass_arg0 = (dsp.pass_arg0 & ~0x3Cu) | (1u << 5u);
            vkCmdPushConstants(cmd, sim->ds_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof pp, &pp);
            vkCmdDispatch(cmd, 1u, 1u, 1u);
            emit_compute_indirect_barrier(cmd);
        } else {
            GranDeepSeekPush pp = dsp;
            pp.pass_arg0 = (dsp.pass_arg0 & ~0x3Cu) | (0u << 2u);
            vkCmdPushConstants(cmd, sim->ds_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof pp, &pp);
            vkCmdDispatch(cmd, eblk, 1u, 1u);
            emit_compute_barrier(cmd);

            pp.pass_arg0 = (dsp.pass_arg0 & ~0x3Cu) | (1u << 2u);
            vkCmdPushConstants(cmd, sim->ds_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof pp, &pp);
            vkCmdDispatch(cmd, 1u, 1u, 1u);
            emit_compute_barrier(cmd);

            pp.pass_arg0 = (dsp.pass_arg0 & ~0x3Cu) | (2u << 2u);
            vkCmdPushConstants(cmd, sim->ds_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof pp, &pp);
            vkCmdDispatch(cmd, eblk, 1u, 1u);
            emit_compute_indirect_barrier(cmd);
        }
        vkCmdPushConstants(cmd, sim->ds_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof dsp, &dsp);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_nsa_narrowphase);
        vkCmdDispatchIndirect(cmd, sim->counters_buf.buffer, sim->counters_buf.offset + 16u);
        emit_compute_barrier(cmd);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_nsa_integrate);
        vkCmdDispatch(cmd, wg_64, 1u, 1u);
        emit_compute_barrier(cmd);
    }

    sim->active_buf = dst_idx;
}

void gran_gpu_sim_record(GranGpuSim *sim, VkCommandBuffer cmd,
                         const GranConfig *cfg,
                         VkSemaphore acquire, uint64_t signal_point) {
    if (sim == nullptr || !sim->ready || sim->vk == nullptr || cfg == nullptr) {
        return;
    }

    const VkDeviceSize tm_bytes = sizeof(GranTelemGpu);
    if (acquire != VK_NULL_HANDLE && sim->telem_ring_buf.map != nullptr) {
        uint64_t best_pt   = 0u;
        int      best_slot = -1;
        for (uint32_t i = 0u; i < GRAN_TELEM_RING_SLOTS; ++i) {
            if (sim->ring_point[i] != 0u && sim->ring_point[i] > best_pt &&
                vulkan_timeline_retired(sim->vk, acquire, sim->ring_point[i])) {
                best_pt   = sim->ring_point[i];
                best_slot = (int)i;
            }
        }
        if (best_slot >= 0) {
            const uint8_t *src = (const uint8_t *)sim->telem_ring_buf.map + (size_t)best_slot * (size_t)tm_bytes;
            memcpy(&sim->last_telem, src, (size_t)tm_bytes);
            sim->telem_valid = (sim->last_telem.step_counter > 0u);
        }
    }

    bool did_compute = false;
    if (sim->dirty_shapes) {
        record_shape_gen(sim, cmd);
        did_compute = true;
    }

    if (!cfg->paused && cfg->substeps_per_frame > 0u) {
        const float    dt_s     = gran_effective_dt_s(sim);
        const uint32_t substeps = (cfg->substeps_per_frame > 64u) ? 64u : cfg->substeps_per_frame;
        const float    vibe_amp = cfg->vibrate ? 0.0014f : 0.0f;
        const float    vibe_w   = 2.0f * 3.14159265f * 40.0f;

        if (sim->solver != GRAN_SOLVER_EXACT) {
            upload_ds_uniforms(sim, cmd, dt_s, vibe_amp, substeps);
        }
        for (uint32_t s = 0u; s < substeps; ++s) {
            if (cfg->vibrate) {
                sim->vibe_phase += vibe_w * dt_s;
                if (sim->vibe_phase > 628.31853f) {
                    sim->vibe_phase -= 628.31853f;
                }
            }
            record_substep(sim, cmd, dt_s, vibe_amp, substeps, (s + 1u == substeps));
        }
        sim->vibe_y_cur = vibe_amp * sinf(sim->vibe_phase);
        did_compute = true;
    } else {
        sim->vibe_y_cur = 0.0f;
    }

    if (did_compute) {
        VkMemoryBarrier2 to_draw = {
            .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .dstStageMask  = VK_PIPELINE_STAGE_2_COPY_BIT |
                             VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                             VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT |
                             VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
        };
        VkDependencyInfo dep_draw = {
            .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1u,
            .pMemoryBarriers    = &to_draw,
        };
        vkCmdPipelineBarrier2(cmd, &dep_draw);

        uint32_t slot = sim->ring_slot % GRAN_TELEM_RING_SLOTS;
        VkBufferCopy region = {
            .srcOffset = sim->telem_buf.offset,
            .dstOffset = sim->telem_ring_buf.offset + (VkDeviceSize)slot * tm_bytes,
            .size      = tm_bytes,
        };
        vkCmdCopyBuffer(cmd, sim->telem_buf.buffer, sim->telem_ring_buf.buffer, 1u, &region);
        sim->ring_point[slot] = signal_point;
        sim->ring_slot++;
    }
}

int gran_gpu_sim_read_bodies(GranGpuSim *sim, GranBodyGpu *out_bodies) {
    if (sim == nullptr || !sim->ready || out_bodies == nullptr) {
        return -1;
    }
    if (sim->solver == GRAN_SOLVER_MLA) {
        const GranBodyMlaGpu *mla = (const GranBodyMlaGpu *)sim->bodies_mla_buf[sim->active_buf].map;
        const GranMlaShapeGpu *sh = (const GranMlaShapeGpu *)sim->mla_shapes_buf.map;
        if (mla == nullptr || sh == nullptr) return -1;
        for (uint32_t i = 0u; i < sim->body_count; ++i) {
            unpack_mla_body_host(&mla[i], sh, &out_bodies[i]);
        }
        return 0;
    }
    const GranBodyGpu *b = (const GranBodyGpu *)sim->bodies_buf[sim->active_buf].map;
    if (b == nullptr) return -1;
    memcpy(out_bodies, b, (size_t)sim->body_count * sizeof(GranBodyGpu));
    return 0;
}

int gran_gpu_sim_write_bodies(GranGpuSim *sim, const GranBodyGpu *in_bodies) {
    if (sim == nullptr || !sim->ready || in_bodies == nullptr) {
        return -1;
    }
    /* Caller invariant: all coarse bodies (is_sand == 0) must precede all sand bodies (is_sand != 0)
     * so coarse bodies occupy [0 .. coarse_count - 1]. */
    bool seen_sand = false;
    uint32_t c_cnt = 0u, s_cnt = 0u;
    float r_mc = 0.0f, r_ms = 0.0f, r_ms2 = 0.0f;
    for (uint32_t i = 0u; i < sim->body_count; ++i) {
        if (in_bodies[i].is_sand == 0u) {
            if (seen_sand) {
                return -1;
            }
            c_cnt++;
            if (in_bodies[i].radius > r_mc) r_mc = in_bodies[i].radius;
        } else {
            seen_sand = true;
            s_cnt++;
            if (in_bodies[i].radius >= r_ms) {
                r_ms2 = r_ms;
                r_ms  = in_bodies[i].radius;
            } else if (in_bodies[i].radius > r_ms2) {
                r_ms2 = in_bodies[i].radius;
            }
        }
    }
    if (sim->bodies_buf[0].buffer != VK_NULL_HANDLE) {
        const VkDeviceSize bytes = (VkDeviceSize)sim->body_count * sizeof(GranBodyGpu);
        (void)da_buffer_write(&sim->bodies_buf[0], 0u, in_bodies, bytes);
        (void)da_buffer_write(&sim->bodies_buf[1], 0u, in_bodies, bytes);
    }
    if (sim->bodies_mla_buf[0].buffer != VK_NULL_HANDLE) {
        GranBodyMlaGpu *mla = calloc(sim->body_count, sizeof(GranBodyMlaGpu));
        if (mla == nullptr) return -1;
        for (uint32_t i = 0u; i < sim->body_count; ++i) {
            pack_mla_body_host(&in_bodies[i], &mla[i]);
        }
        const VkDeviceSize m_bytes = (VkDeviceSize)sim->body_count * sizeof(GranBodyMlaGpu);
        (void)da_buffer_write(&sim->bodies_mla_buf[0], 0u, mla, m_bytes);
        (void)da_buffer_write(&sim->bodies_mla_buf[1], 0u, mla, m_bytes);
        free(mla);
    }
    sim->coarse_count = c_cnt;
    sim->sand_count   = s_cnt;
    if (r_mc > sim->r_max_coarse) sim->r_max_coarse = r_mc;
    if (r_ms > sim->r_max_sand)   sim->r_max_sand   = r_ms;
    // Keep 3x3x3 Brick-Z broadphase cell spacing valid if caller wrote larger custom-radius bodies!
    float need_c_cell = 1.05f * (sim->r_max_coarse + fmaxf(sim->r_max_coarse, sim->r_max_sand));
    if (need_c_cell > sim->coarse_cell_m) {
        sim->coarse_cell_m   = need_c_cell;
        sim->coarse_origin_x = -0.5f * (float)sim->coarse_gx * sim->coarse_cell_m;
        sim->coarse_origin_z = -0.5f * (float)sim->coarse_gz * sim->coarse_cell_m;
    }
    // Sand-sand contact distance is at most r_max1 + r_max2 (avoids blowing up cell size for 1 outlier grain)
    float need_f_cell = 1.05f * (r_ms + r_ms2);
    if (need_f_cell > sim->fine_cell_m) {
        sim->fine_cell_m   = need_f_cell;
        sim->fine_origin_x = -0.5f * (float)sim->fine_gx * sim->fine_cell_m;
        sim->fine_origin_z = -0.5f * (float)sim->fine_gz * sim->fine_cell_m;
    }
    sim->active_buf = 0u;
    return 0;
}

static void quat_rotate_host(const float q[4], const float v[3], float out[3]) {
    float tx = 2.0f * (q[1] * v[2] - q[2] * v[1]);
    float ty = 2.0f * (q[2] * v[0] - q[0] * v[2]);
    float tz = 2.0f * (q[0] * v[1] - q[1] * v[0]);
    out[0] = v[0] + q[3] * tx + (q[1] * tz - q[2] * ty);
    out[1] = v[1] + q[3] * ty + (q[2] * tx - q[0] * tz);
    out[2] = v[2] + q[3] * tz + (q[0] * ty - q[1] * tx);
}

static void quat_inv_rotate_host(const float q[4], const float v[3], float out[3]) {
    float qc[4] = { -q[0], -q[1], -q[2], q[3] };
    quat_rotate_host(qc, v, out);
}

int gran_gpu_sim_compute_kinematics_stats(GranGpuSim *sim, const GranBodyGpu *bodies,
                                          double *out_energy, float out_lin_mom[3], float out_ang_mom[3]) {
    if (sim == nullptr || !sim->ready || bodies == nullptr) {
        return -1;
    }
    const GranRecipeGpu   *recipes    = (const GranRecipeGpu   *)sim->recipes_buf.map;
    const GranMlaShapeGpu *mla_shapes = (const GranMlaShapeGpu *)sim->mla_shapes_buf.map;
    if (recipes == nullptr && mla_shapes == nullptr) {
        return -1;
    }
    const bool zero_g = (sim->ablation_flags & GRAN_ABLATION_ZERO_G) != 0u;

    double energy = 0.0;
    double px = 0.0, py = 0.0, pz = 0.0;
    double lx = 0.0, ly = 0.0, lz = 0.0;

    for (uint32_t i = 0u; i < sim->body_count; ++i) {
        const GranBodyGpu *b = &bodies[i];
        uint32_t sid = (b->shape_id < GRAN_SHAPE_COUNT) ? b->shape_id : 0u;
        float unit_vol = 1.0f;
        float inv_Ix = 1.0f, inv_Iy = 1.0f, inv_Iz = 1.0f;
        float dens = sim->specs_cpu[sid].density;

        if (sim->solver == GRAN_SOLVER_MLA && mla_shapes != nullptr) {
            unit_vol = fmaxf(mla_shapes[sid].inv_I_vol[3], 0.06f);
            inv_Ix   = fmaxf(mla_shapes[sid].inv_I_vol[0], 0.05f);
            inv_Iy   = fmaxf(mla_shapes[sid].inv_I_vol[1], 0.05f);
            inv_Iz   = fmaxf(mla_shapes[sid].inv_I_vol[2], 0.05f);
        } else if (recipes != nullptr) {
            unit_vol = fmaxf(recipes[sid].norm_info[1], 0.06f);
            inv_Ix   = fmaxf(recipes[sid].inv_inertia_unit[0], 0.05f);
            inv_Iy   = fmaxf(recipes[sid].inv_inertia_unit[1], 0.05f);
            inv_Iz   = fmaxf(recipes[sid].inv_inertia_unit[2], 0.05f);
        }

        double vol  = (double)unit_vol * (double)b->radius * (double)b->radius * (double)b->radius;
        double mass = fmax((double)dens * vol, 1.0e-8);
        double r2   = fmax((double)b->radius * (double)b->radius, 1.0e-6);
        double Ix   = (mass * r2) / (double)inv_Ix;
        double Iy   = (mass * r2) / (double)inv_Iy;
        double Iz   = (mass * r2) / (double)inv_Iz;

        double vx = b->vel[0], vy = b->vel[1], vz = b->vel[2];
        double ke_lin = 0.5 * mass * (vx * vx + vy * vy + vz * vz);

        float w_loc[3] = {0};
        quat_inv_rotate_host(b->quat, b->omega, w_loc);
        double ke_rot = 0.5 * (Ix * w_loc[0] * w_loc[0] + Iy * w_loc[1] * w_loc[1] + Iz * w_loc[2] * w_loc[2]);
        double pe     = zero_g ? 0.0 : (mass * 9.81 * fmax((double)b->pos[1], 0.0));
        energy += ke_lin + ke_rot + pe;

        px += mass * vx;
        py += mass * vy;
        pz += mass * vz;

        float Iw_loc[3] = {
            (float)(Ix * w_loc[0]),
            (float)(Iy * w_loc[1]),
            (float)(Iz * w_loc[2]),
        };
        float Iw_w[3] = {0};
        quat_rotate_host(b->quat, Iw_loc, Iw_w);

        double rx = b->pos[0], ry = b->pos[1], rz = b->pos[2];
        lx += (ry * (mass * vz) - rz * (mass * vy)) + (double)Iw_w[0];
        ly += (rz * (mass * vx) - rx * (mass * vz)) + (double)Iw_w[1];
        lz += (rx * (mass * vy) - ry * (mass * vx)) + (double)Iw_w[2];
    }

    if (out_energy != nullptr) *out_energy = energy;
    if (out_lin_mom != nullptr) {
        out_lin_mom[0] = (float)px;
        out_lin_mom[1] = (float)py;
        out_lin_mom[2] = (float)pz;
    }
    if (out_ang_mom != nullptr) {
        out_ang_mom[0] = (float)lx;
        out_ang_mom[1] = (float)ly;
        out_ang_mom[2] = (float)lz;
    }
    return 0;
}

static int run_gpu_substeps_only(GranGpuSim *sim, uint32_t steps, uint32_t substeps_per_step,
                                 bool vibrate, double *out_wall_ms, double *out_gpu_ns) {
    VulkanContext *vk = sim->vk;
    bool use_ts = (vk->device_info.graphics_ts_valid_bits > 0u &&
                   vk->device_info.limits.timestampPeriod > 0.0f);
    VkQueryPool qp = VK_NULL_HANDLE;
    if (use_ts) {
        VkQueryPoolCreateInfo qci = {
            .sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType  = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = 2u,
        };
        if (vkCreateQueryPool(vk->device, &qci, nullptr, &qp) != VK_SUCCESS) {
            qp     = VK_NULL_HANDLE;
            use_ts = false;
        }
    }

    VkCommandBufferAllocateInfo cbai = {
        .sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool        = vk->cmd_pool,
        .level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1u,
    };
    VkCommandBuffer cmd   = VK_NULL_HANDLE;
    VkFence         fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkAllocateCommandBuffers(vk->device, &cbai, &cmd) != VK_SUCCESS ||
        vkCreateFence(vk->device, &fci, nullptr, &fence) != VK_SUCCESS) {
        if (fence != VK_NULL_HANDLE) vkDestroyFence(vk->device, fence, nullptr);
        if (cmd   != VK_NULL_HANDLE) vkFreeCommandBuffers(vk->device, vk->cmd_pool, 1u, &cmd);
        if (qp    != VK_NULL_HANDLE) vkDestroyQueryPool(vk->device, qp, nullptr);
        return -1;
    }

    // 1. Run one-time shape seed generation outside the step timing window
    if (sim->dirty_shapes) {
        VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) goto fail;
        record_shape_gen(sim, cmd);
        if (vkEndCommandBuffer(cmd) != VK_SUCCESS) goto fail;

        VkCommandBufferSubmitInfo cbsi = {
            .sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
            .commandBuffer = cmd,
        };
        VkSubmitInfo2 si = {
            .sType                  = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
            .commandBufferInfoCount = 1u,
            .pCommandBufferInfos    = &cbsi,
        };
        if (vkQueueSubmit2(vk->queues.graphics_queue, 1u, &si, fence) != VK_SUCCESS ||
            vkWaitForFences(vk->device, 1u, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
            goto fail;
        }
    }

    if (substeps_per_step == 0u) substeps_per_step = 1u;

#if defined(ENGINE_DEBUG)
    const uint32_t max_substeps_per_submit =
        (sim->body_count > 16384u) ? 2u :
        ((sim->body_count > 4096u || sim->solver == GRAN_SOLVER_EXACT) ? 8u : 16u);
#else
    const uint32_t max_substeps_per_submit =
        (sim->body_count > 4096u || sim->solver == GRAN_SOLVER_EXACT) ? 8u : 16u;
#endif

    // 1b. Non-mutating DVFS-stabilizing GPU warmup (resets active_buf before each substep)
    if (steps > 0u) {
        const uint32_t saved_active = sim->active_buf;
        const float    saved_vibe   = sim->vibe_phase;
#if defined(ENGINE_DEBUG)
        const uint32_t warmup_steps = 1u;
#else
        const uint32_t warmup_steps = (steps >= 4u) ? ((sim->body_count <= 1024u) ? 24u : 8u) : 2u;
#endif
        uint32_t done_w = 0u;
        while (done_w < warmup_steps) {
            uint32_t rem_w   = warmup_steps - done_w;
            uint32_t batch_w = (rem_w > max_substeps_per_submit) ? max_substeps_per_submit : rem_w;

            if (vkResetFences(vk->device, 1u, &fence) != VK_SUCCESS ||
                vkResetCommandBuffer(cmd, 0u) != VK_SUCCESS) {
                goto fail;
            }
            VkCommandBufferBeginInfo wbi = {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            };
            if (vkBeginCommandBuffer(cmd, &wbi) != VK_SUCCESS) goto fail;
            if (sim->solver != GRAN_SOLVER_EXACT) {
                upload_ds_uniforms(sim, cmd, gran_effective_dt_s(sim), vibrate ? 0.0014f : 0.0f, substeps_per_step);
            }
            for (uint32_t w = 0u; w < batch_w; ++w) {
                sim->active_buf = saved_active;
                sim->vibe_phase = saved_vibe;
                record_substep(sim, cmd, gran_effective_dt_s(sim), vibrate ? 0.0014f : 0.0f, substeps_per_step, false);
            }
            if (vkEndCommandBuffer(cmd) != VK_SUCCESS) goto fail;

            VkCommandBufferSubmitInfo wcbsi = {
                .sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
                .commandBuffer = cmd,
            };
            VkSubmitInfo2 wsi = {
                .sType                  = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
                .commandBufferInfoCount = 1u,
                .pCommandBufferInfos    = &wcbsi,
            };
            if (vkQueueSubmit2(vk->queues.graphics_queue, 1u, &wsi, fence) != VK_SUCCESS ||
                vkWaitForFences(vk->device, 1u, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
                goto fail;
            }
            done_w += batch_w;
        }
        sim->active_buf = saved_active;
        sim->vibe_phase = saved_vibe;
    }

    if (sim->wg_reduce_buf.map != nullptr && sim->wg_reduce_count > 0u) {
        memset(sim->wg_reduce_buf.map, 0, (size_t)sim->wg_reduce_count * sizeof(GranWgReduceGpu));
    }
    if (sim->counters_buf.map != nullptr) {
        memset(sim->counters_buf.map, 0, 64u);
    }

    // 2. Timed DEM step loop with substep-aware command buffer chunking (prevents GPU TDR)
    struct timespec ts_start = {0}, ts_end = {0};
    clock_gettime(CLOCK_MONOTONIC, &ts_start);

    double         gpu_total_ns = 0.0;
    const uint64_t total_substeps = (uint64_t)steps * (uint64_t)substeps_per_step;
    uint64_t       done_substeps  = 0u;
    const float    dt_s     = gran_effective_dt_s(sim);
    const float    vibe_amp = vibrate ? 0.0014f : 0.0f;
    const float    vibe_w   = 2.0f * 3.14159265f * 40.0f;

    while (done_substeps < total_substeps) {
        uint64_t rem   = total_substeps - done_substeps;
        uint32_t batch = (rem > (uint64_t)max_substeps_per_submit) ? max_substeps_per_submit : (uint32_t)rem;

        if (vkResetFences(vk->device, 1u, &fence) != VK_SUCCESS ||
            vkResetCommandBuffer(cmd, 0u) != VK_SUCCESS) {
            goto fail;
        }
        VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) goto fail;

        if (use_ts) {
            vkCmdResetQueryPool(cmd, qp, 0u, 2u);
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, qp, 0u);
        }

        if (sim->solver != GRAN_SOLVER_EXACT) {
            upload_ds_uniforms(sim, cmd, dt_s, vibe_amp, substeps_per_step);
        }
        for (uint32_t b = 0u; b < batch; ++b) {
            if (vibrate) {
                sim->vibe_phase += vibe_w * dt_s;
                if (sim->vibe_phase > 628.31853f) sim->vibe_phase -= 628.31853f;
            }
            bool is_final = (done_substeps + (uint64_t)b + 1u == total_substeps);
            record_substep(sim, cmd, dt_s, vibe_amp, substeps_per_step, is_final);
        }
        done_substeps += batch;

        if (use_ts) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, qp, 1u);
        }

        VkMemoryBarrier2 to_host = {
            .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .dstStageMask  = VK_PIPELINE_STAGE_2_HOST_BIT,
            .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
        };
        VkDependencyInfo dep_host = {
            .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1u,
            .pMemoryBarriers    = &to_host,
        };
        vkCmdPipelineBarrier2(cmd, &dep_host);
        if (vkEndCommandBuffer(cmd) != VK_SUCCESS) goto fail;

        VkCommandBufferSubmitInfo cbsi = {
            .sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
            .commandBuffer = cmd,
        };
        VkSubmitInfo2 si = {
            .sType                  = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
            .commandBufferInfoCount = 1u,
            .pCommandBufferInfos    = &cbsi,
        };
        if (vkQueueSubmit2(vk->queues.graphics_queue, 1u, &si, fence) != VK_SUCCESS ||
            vkWaitForFences(vk->device, 1u, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
            goto fail;
        }

        if (use_ts) {
            uint64_t ts[4] = {0};
            if (vkGetQueryPoolResults(vk->device, qp, 0u, 2u, sizeof ts, ts, sizeof(uint64_t) * 2u,
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) == VK_SUCCESS) {
                if (ts[1] != 0u && ts[3] != 0u) {
                    uint64_t mask = (vk->device_info.graphics_ts_valid_bits >= 64u)
                        ? UINT64_MAX
                        : ((1ull << vk->device_info.graphics_ts_valid_bits) - 1ull);
                    uint64_t delta = (ts[2] - ts[0]) & mask;
                    gpu_total_ns += (double)delta * (double)vk->device_info.limits.timestampPeriod;
                }
            }
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &ts_end);
    double wall_ms = ((double)(ts_end.tv_sec - ts_start.tv_sec) * 1.0e3) +
                     ((double)(ts_end.tv_nsec - ts_start.tv_nsec) * 1.0e-6);
    if (wall_ms <= 0.0) wall_ms = 1.0e-6;
    if (gpu_total_ns <= 0.0) gpu_total_ns = wall_ms * 1.0e6;

    *out_wall_ms = wall_ms;
    *out_gpu_ns  = gpu_total_ns;

    vkDestroyFence(vk->device, fence, nullptr);
    vkFreeCommandBuffers(vk->device, vk->cmd_pool, 1u, &cmd);
    if (qp != VK_NULL_HANDLE) vkDestroyQueryPool(vk->device, qp, nullptr);
    return 0;

fail:
    (void)vkDeviceWaitIdle(vk->device);
    if (fence != VK_NULL_HANDLE) vkDestroyFence(vk->device, fence, nullptr);
    if (cmd   != VK_NULL_HANDLE) vkFreeCommandBuffers(vk->device, vk->cmd_pool, 1u, &cmd);
    if (qp    != VK_NULL_HANDLE) vkDestroyQueryPool(vk->device, qp, nullptr);
    return -1;
}

int gran_gpu_sim_bench_run(GranGpuSim *sim, uint32_t steps, uint32_t substeps_per_step,
                            bool vibrate, bool measure_l2_vs_ref, GranBenchResult *out_res) {
    if (sim == nullptr || !sim->ready || out_res == nullptr || steps == 0u) {
        return -1;
    }
    memset(out_res, 0, sizeof(*out_res));
    if (substeps_per_step == 0u) substeps_per_step = 1u;

    // Save initial positions before stepping (for L2 displacement normalization)
    GranBodyGpu *init_bodies = nullptr;
    if (measure_l2_vs_ref && sim->solver != GRAN_SOLVER_EXACT && sim->body_count <= 4096u) {
        init_bodies = calloc(sim->body_count, sizeof(GranBodyGpu));
        if (init_bodies == nullptr || gran_gpu_sim_read_bodies(sim, init_bodies) != 0) {
            free(init_bodies);
            return -1;
        }
    }

    double wall_ms = 0.0, gpu_total_ns = 0.0;
    if (run_gpu_substeps_only(sim, steps, substeps_per_step, vibrate, &wall_ms, &gpu_total_ns) != 0) {
        free(init_bodies);
        return -1;
    }

    const GranTelemGpu *tm = (const GranTelemGpu *)sim->telem_buf.map;
    if (tm != nullptr) {
        sim->last_telem  = *tm;
        sim->telem_valid = true;
    }

    uint64_t contact_cnt = 0u;
    if (tm != nullptr) {
        contact_cnt = (uint64_t)((tm->total_contacts + 1u) / 2u) + (uint64_t)tm->wall_contacts;
    }

    GranBodyGpu *cand_bodies = calloc(sim->body_count, sizeof(GranBodyGpu));
    if (cand_bodies == nullptr || gran_gpu_sim_read_bodies(sim, cand_bodies) != 0) {
        free(init_bodies);
        free(cand_bodies);
        return -1;
    }

    double energy = 0.0;
    float  lin_m[3] = {0}, ang_m[3] = {0};
    (void)gran_gpu_sim_compute_kinematics_stats(sim, cand_bodies, &energy, lin_m, ang_m);

    // Compute exact Newton's 3rd Law internal force residual from GPU wg_reduce_buf
    double f_sum_x = 0.0, f_sum_y = 0.0, f_sum_z = 0.0, f_abs_sum = 0.0;
    const uint32_t wg_sz = (sim->solver == GRAN_SOLVER_MLA || sim->solver == GRAN_SOLVER_NSA) ? 64u : 16u;
    uint32_t wgr_active  = (sim->body_count + wg_sz - 1u) / wg_sz;
    if (wgr_active > sim->wg_reduce_count) wgr_active = sim->wg_reduce_count;
    const GranWgReduceGpu *wgr = (const GranWgReduceGpu *)sim->wg_reduce_buf.map;
    if (wgr != nullptr) {
        for (uint32_t w = 0u; w < wgr_active; ++w) {
            f_sum_x   += (double)wgr[w].f_int[0];
            f_sum_y   += (double)wgr[w].f_int[1];
            f_sum_z   += (double)wgr[w].f_int[2];
            f_abs_sum += (double)wgr[w].f_abs_sum;
        }
    }
    double total_mass = 0.0;
    for (uint32_t i = 0u; i < sim->body_count; ++i) {
        total_mass += 1.0 / fmax((double)cand_bodies[i].inv_mass, 1.0e-5);
    }
    double f_res_mag = sqrt(f_sum_x * f_sum_x + f_sum_y * f_sum_y + f_sum_z * f_sum_z);
    double denom_f   = fmax(f_abs_sum, fmax(total_mass * 9.81, 1.0e-6));
    double mom_res   = f_res_mag / denom_f;

    uint64_t pruned_pairs = 0u, total_pairs = 0u, overflow_pairs = 0u, dropped_pairs = 0u;
    if (sim->counters_buf.map != nullptr) {
        const uint32_t *cnt = (const uint32_t *)sim->counters_buf.map;
        total_pairs    = cnt[0];
        pruned_pairs   = cnt[2];
        overflow_pairs = cnt[11];
        dropped_pairs  = cnt[13];
    }
    const uint32_t eff_max_pairs = (sim->solver == GRAN_SOLVER_MLA)
        ? compute_mla_max_pairs(sim->body_count)
        : ((sim->solver == GRAN_SOLVER_EXACT) ? 0u : sim->max_pairs);

    // Untimed shadow reference pass for L2 trajectory error (does NOT affect gpu_ns_step or ms_per_step!)
    double l2_error = 0.0;
    if (measure_l2_vs_ref && sim->solver != GRAN_SOLVER_EXACT && init_bodies != nullptr) {
        GranSolverMode ref_solver = (sim->body_count <= 1024u) ? GRAN_SOLVER_EXACT : GRAN_SOLVER_DSA;
        if (sim->solver != ref_solver) {
            GranSimInitCfg rcfg = {
                .master_seed    = 1u, // Unused because we overwrite bodies with init_bodies!
                .drop_mode      = GRAN_DROP_MIXED,
                .solver         = ref_solver,
                .body_count     = sim->body_count,
                .ablation_flags = (sim->ablation_flags & GRAN_ABLATION_ZERO_G),
                .enable_render  = false,
                .quiet          = true,
            };
            // Match exact shapes from sim->specs_cpu
            GranGpuSim ref_sim = {0};
            if (gran_gpu_sim_init_ex(sim->vk, &ref_sim, &rcfg) == 0) {
                memcpy(ref_sim.specs_cpu, sim->specs_cpu, sizeof(sim->specs_cpu));
                (void)da_buffer_write(&ref_sim.specs_buf, 0u, ref_sim.specs_cpu,
                                      (VkDeviceSize)GRAN_SHAPE_COUNT * sizeof(GranShapeSpecGpu));
                ref_sim.dirty_shapes = true;
                (void)gran_gpu_sim_write_bodies(&ref_sim, init_bodies);

                double ref_wall = 0.0, ref_gpu = 0.0;
                if (run_gpu_substeps_only(&ref_sim, steps, substeps_per_step, vibrate, &ref_wall, &ref_gpu) == 0) {
                    GranBodyGpu *ref_bodies = calloc(sim->body_count, sizeof(GranBodyGpu));
                    if (ref_bodies != nullptr && gran_gpu_sim_read_bodies(&ref_sim, ref_bodies) == 0) {
                        double diff2 = 0.0, disp2 = 0.0;
                        for (uint32_t i = 0u; i < sim->body_count; ++i) {
                            double dx = (double)cand_bodies[i].pos[0] - (double)ref_bodies[i].pos[0];
                            double dy = (double)cand_bodies[i].pos[1] - (double)ref_bodies[i].pos[1];
                            double dz = (double)cand_bodies[i].pos[2] - (double)ref_bodies[i].pos[2];
                            diff2 += dx * dx + dy * dy + dz * dz;

                            double rx = (double)ref_bodies[i].pos[0] - (double)init_bodies[i].pos[0];
                            double ry = (double)ref_bodies[i].pos[1] - (double)init_bodies[i].pos[1];
                            double rz = (double)ref_bodies[i].pos[2] - (double)init_bodies[i].pos[2];
                            disp2 += rx * rx + ry * ry + rz * rz;
                        }
                        l2_error = sqrt(diff2 / fmax(disp2, 1.0e-12));
                    }
                    free(ref_bodies);
                }
                gran_gpu_sim_shutdown(&ref_sim);
            }
        }
    }

    free(init_bodies);
    free(cand_bodies);

    out_res->body_count        = sim->body_count;
    out_res->coarse_count      = sim->coarse_count;
    out_res->sand_count        = sim->sand_count;
    out_res->vram_bytes        = sim->sim_vram_bytes;
    out_res->ms_per_step       = wall_ms / (double)steps;
    out_res->gpu_ns_step       = gpu_total_ns / (double)steps;
    out_res->contact_count     = contact_cnt;
    out_res->energy            = energy;
    out_res->momentum_residual = mom_res;
    out_res->l2_error          = l2_error;
    out_res->pruned_pairs      = pruned_pairs;
    out_res->total_pairs       = total_pairs;
    out_res->overflow_pairs    = overflow_pairs;
    out_res->dropped_pairs     = dropped_pairs;
    out_res->max_pairs_cap     = eff_max_pairs;
    out_res->linear_momentum[0]  = lin_m[0];
    out_res->linear_momentum[1]  = lin_m[1];
    out_res->linear_momentum[2]  = lin_m[2];
    out_res->angular_momentum[0] = ang_m[0];
    out_res->angular_momentum[1] = ang_m[1];
    out_res->angular_momentum[2] = ang_m[2];
    sim->last_gpu_ms_step = out_res->gpu_ns_step * 1.0e-6;
    return 0;
}
