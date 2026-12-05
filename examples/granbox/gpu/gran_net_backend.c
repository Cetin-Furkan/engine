#include "gpu/gran_net_backend.h"
#include "sim_net/sim_codec.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct GranSrvInst {
    VulkanContext *vk;
    GranGpuSim     sim;
    GranConfig     cfg;
    DaBuffer       readback_buf;
} GranSrvInst;

static void gran_srv_setup_readback(GranSrvInst *g, VulkanContext *vk) {
    sim_server_free_readback(vk, &g->readback_buf);
    if (vk == nullptr || vk->device_info.type != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) return;
    VkDeviceSize sz = (g->sim.solver == GRAN_SOLVER_MLA)
        ? ((VkDeviceSize)g->sim.body_count * sizeof(GranBodyMlaGpu))
        : ((VkDeviceSize)g->sim.body_count * sizeof(GranBodyGpu));
    (void)sim_server_alloc_readback(vk, sz, &g->readback_buf);
}

static void fill_gran_cfg_from_net(const SimNetConfig *nc, GranConfig *out) {
    uint32_t bodies = (nc->count_or_grid >= 1u && nc->count_or_grid <= GRAN_MAX_BODIES)
                    ? nc->count_or_grid : GRAN_BODY_COUNT;
    GranSolverMode sm = (nc->solver < GRAN_SOLVER_COUNT) ? (GranSolverMode)nc->solver : GRAN_SOLVER_EXACT;
    GranDropMode   dm = (nc->material_preset < GRAN_DROP_COUNT) ? (GranDropMode)nc->material_preset : GRAN_DROP_MIXED;
    uint32_t subs = (nc->substeps >= 1u && nc->substeps <= 64u) ? nc->substeps : 12u;
    *out = (GranConfig){
        .seed               = (nc->seed > 0u) ? nc->seed : 1u,
        .vis_mode           = GRAN_VIS_REAL_MIX,
        .drop_mode          = dm,
        .solver             = sm,
        .body_count         = bodies,
        .ablation_flags     = nc->ablation_flags,
        .substeps_per_frame = subs,
        .paused             = (nc->flags & SIM_CFG_FLAG_PAUSED) != 0u,
        .vibrate            = (nc->load_mode != 0u),
        .wall_mode          = 0u,
        .slice_active       = false,
        .slice_z            = 0.0f,
    };
}

static int fill_scene_out(GranSrvInst *g, SimServerSceneOut *out) {
    const uint32_t n = g->sim.body_count;
    const size_t specs_sz  = sizeof(g->sim.specs_cpu);
    const size_t bodies_sz = (size_t)n * sizeof(GranWireStaticBody);
    const size_t st_sz     = specs_sz + bodies_sz;
    if (sim_server_ensure_buf(&out->static_buf, &out->static_cap, st_sz) != 0) return -1;
    memcpy(out->static_buf, g->sim.specs_cpu, specs_sz);

    GranBodyGpu *tmp = calloc(n, sizeof(GranBodyGpu));
    if (tmp == nullptr) return -1;
    if (gran_gpu_sim_read_bodies(&g->sim, tmp) != 0) {
        free(tmp);
        return -1;
    }
    GranWireStaticBody *sb = (GranWireStaticBody *)(out->static_buf + specs_sz);
    for (uint32_t i = 0u; i < n; ++i) {
        float rn = tmp[i].radius / 0.10f;
        if (rn < 0.0f) rn = 0.0f;
        if (rn > 1.0f) rn = 1.0f;
        sb[i] = (GranWireStaticBody){
            .radius_u16  = (uint16_t)lrintf(rn * 65535.0f),
            .static_meta = (uint16_t)((tmp[i].shape_id & 0x3Fu) |
                                      ((tmp[i].arch_id & 0x1Fu) << 6u) |
                                      ((tmp[i].is_sand & 1u) << 11u)),
        };
    }
    free(tmp);

    out->hdr = (SimNetSceneHdr){
        .sim_kind        = SIM_KIND_GRANBOX,
        .item_count      = n,
        .aux_count       = g->sim.coarse_count,
        .grid_nx         = GRAN_SHAPE_COUNT,
        .grid_ny         = g->sim.sand_count,
        .grid_nz         = 1u,
        .solver          = (uint32_t)g->cfg.solver,
        .seed            = g->cfg.seed,
        .material_preset = (uint32_t)g->cfg.drop_mode,
        .load_mode       = g->cfg.vibrate ? 1u : 0u,
        .static_bytes    = (uint32_t)st_sz,
        .box_size_m      = k_gran_box_size_m,
        .spacing_m       = k_gran_cell_size_m,
    };
    return 0;
}

static void *gran_srv_create(SimServerGpuCtx *gpu, const SimNetConfig *cfg, SimServerSceneOut *out_scene) {
    GranSrvInst *g = calloc(1u, sizeof(GranSrvInst));
    if (g == nullptr) return nullptr;
    g->vk = gpu->vk;
    fill_gran_cfg_from_net(cfg, &g->cfg);

    GranSimInitCfg ic = {
        .master_seed    = g->cfg.seed,
        .drop_mode      = g->cfg.drop_mode,
        .solver         = g->cfg.solver,
        .body_count     = g->cfg.body_count,
        .ablation_flags = g->cfg.ablation_flags,
        .enable_render  = false, // Server never wastes VRAM on triangle meshes!
        .quiet          = true,
    };
    if (gran_gpu_sim_init_ex(gpu->vk, &g->sim, &ic) != 0) {
        free(g);
        return nullptr;
    }
    gran_srv_setup_readback(g, gpu->vk);

    // Run initial GPU shape recipe/hull generation once on headless server
    if (sim_server_gpu_begin(gpu) == 0) {
        GranConfig init_step = g->cfg;
        init_step.paused = true;
        init_step.substeps_per_frame = 0u;
        gran_gpu_sim_record(&g->sim, gpu->cmd, &init_step, VK_NULL_HANDLE, 0u);
        (void)sim_server_gpu_submit_wait(gpu, nullptr);
    }

    if (fill_scene_out(g, out_scene) != 0) {
        sim_server_free_readback(gpu->vk, &g->readback_buf);
        gran_gpu_sim_shutdown(&g->sim);
        free(g);
        return nullptr;
    }
    return g;
}

static int gran_srv_apply_config(void *inst, SimServerGpuCtx *gpu, const SimNetConfig *nc,
                                 bool *out_rebuilt, SimServerSceneOut *out_scene) {
    GranSrvInst *g = (GranSrvInst *)inst;
    if (g == nullptr || nc == nullptr || out_rebuilt == nullptr) return -1;
    *out_rebuilt = false;

    GranConfig next = {0};
    fill_gran_cfg_from_net(nc, &next);

    bool need_reinit = (next.body_count != g->cfg.body_count ||
                        next.solver != g->cfg.solver ||
                        next.ablation_flags != g->cfg.ablation_flags);
    bool need_reset  = need_reinit ||
                       ((nc->flags & (SIM_CFG_FLAG_RESET | SIM_CFG_FLAG_REGEN_SHAPES)) != 0u) ||
                       (next.seed != g->cfg.seed) ||
                       (next.drop_mode != g->cfg.drop_mode);
    bool regen_shapes = ((nc->flags & SIM_CFG_FLAG_REGEN_SHAPES) != 0u) ||
                        (next.seed != g->cfg.seed);

    g->cfg = next;
    if (need_reinit) {
        (void)vkDeviceWaitIdle(gpu->vk->device);
        sim_server_free_readback(gpu->vk, &g->readback_buf);
        gran_gpu_sim_shutdown(&g->sim);
        GranSimInitCfg ic = {
            .master_seed    = g->cfg.seed,
            .drop_mode      = g->cfg.drop_mode,
            .solver         = g->cfg.solver,
            .body_count     = g->cfg.body_count,
            .ablation_flags = g->cfg.ablation_flags,
            .enable_render  = false,
            .quiet          = true,
        };
        if (gran_gpu_sim_init_ex(gpu->vk, &g->sim, &ic) != 0) return -1;
        gran_srv_setup_readback(g, gpu->vk);
        *out_rebuilt = true;
    } else if (need_reset) {
        (void)vkDeviceWaitIdle(gpu->vk->device);
        gran_gpu_sim_reset_ex(&g->sim, g->cfg.seed, g->cfg.drop_mode,
                              g->cfg.solver, g->cfg.ablation_flags, regen_shapes);
        *out_rebuilt = true;
    }

    if (*out_rebuilt) {
        if (sim_server_gpu_begin(gpu) == 0) {
            GranConfig init_step = g->cfg;
            init_step.paused = true;
            init_step.substeps_per_frame = 0u;
            gran_gpu_sim_record(&g->sim, gpu->cmd, &init_step, VK_NULL_HANDLE, 0u);
            (void)sim_server_gpu_submit_wait(gpu, nullptr);
        }
        if (fill_scene_out(g, out_scene) != 0) return -1;
    }
    return 0;
}

static int gran_srv_apply_control(void *inst, SimServerGpuCtx *gpu, const SimNetControl *ctrl,
                                  bool *out_rebuilt, SimServerSceneOut *out_scene) {
    GranSrvInst *g = (GranSrvInst *)inst;
    if (g == nullptr || ctrl == nullptr || out_rebuilt == nullptr) return -1;
    *out_rebuilt = false;

    if (ctrl->op == SIM_CTRL_RESET || ctrl->op == SIM_CTRL_NEW_SEED) {
        if (ctrl->op == SIM_CTRL_NEW_SEED) {
            g->cfg.seed = (ctrl->arg0 > 0u) ? ctrl->arg0 : (g->cfg.seed + 1u);
        }
        (void)vkDeviceWaitIdle(gpu->vk->device);
        gran_gpu_sim_reset_ex(&g->sim, g->cfg.seed, g->cfg.drop_mode,
                              g->cfg.solver, g->cfg.ablation_flags,
                              (ctrl->op == SIM_CTRL_NEW_SEED));
        if (sim_server_gpu_begin(gpu) == 0) {
            GranConfig init_step = g->cfg;
            init_step.paused = true;
            init_step.substeps_per_frame = 0u;
            gran_gpu_sim_record(&g->sim, gpu->cmd, &init_step, VK_NULL_HANDLE, 0u);
            (void)sim_server_gpu_submit_wait(gpu, nullptr);
        }
        *out_rebuilt = true;
        return fill_scene_out(g, out_scene);
    }
    return 0;
}

static void gran_srv_apply_slice(void *inst, const SimNetSlice *slice) {
    GranSrvInst *g = (GranSrvInst *)inst;
    if (g == nullptr || slice == nullptr) return;
    g->cfg.slice_active = (slice->slice_active != 0u);
    g->cfg.slice_z      = slice->slice_pos;
}

static int gran_srv_step_and_pack(void *inst, SimServerGpuCtx *gpu, uint32_t substeps,
                                  SimServerFrameOut *out) {
    GranSrvInst *g = (GranSrvInst *)inst;
    if (g == nullptr || gpu == nullptr || out == nullptr) return -1;

    float gpu_ms = 0.0f;
    if (sim_server_gpu_begin(gpu) != 0) return -1;
    GranConfig step_cfg = g->cfg;
    step_cfg.paused             = (substeps == 0u);
    step_cfg.substeps_per_frame = substeps;
    gran_gpu_sim_record(&g->sim, gpu->cmd, &step_cfg, VK_NULL_HANDLE, 0u);

    const uint32_t n      = g->sim.body_count;
    const bool     is_mla = (g->sim.solver == GRAN_SOLVER_MLA);
    const DaBuffer *src_buf = is_mla ? &g->sim.bodies_mla_buf[g->sim.active_buf]
                                     : &g->sim.bodies_buf[g->sim.active_buf];
    const VkDeviceSize src_bytes = is_mla
        ? ((VkDeviceSize)n * sizeof(GranBodyMlaGpu))
        : ((VkDeviceSize)n * sizeof(GranBodyGpu));
    if (g->readback_buf.buffer != VK_NULL_HANDLE && g->readback_buf.bytes >= src_bytes) {
        sim_server_cmd_readback(gpu->cmd, src_buf, &g->readback_buf, src_bytes);
    }
    if (sim_server_gpu_submit_wait(gpu, &gpu_ms) != 0) return -1;

    const void *raw_ptr = (g->readback_buf.map != nullptr && g->readback_buf.bytes >= src_bytes)
                        ? g->readback_buf.map
                        : src_buf->map;
    if (raw_ptr == nullptr) return -1;

    size_t wire_sz  = (size_t)n * sizeof(GranWireDynBody);
    size_t telem_sz = sizeof(GranTelemGpu);
    if (sim_server_ensure_buf(&out->telem_buf, &out->telem_cap, telem_sz) != 0 ||
        sim_server_ensure_buf(&out->wire_buf,  &out->wire_cap,  wire_sz)  != 0) {
        return -1;
    }

    GranTelemGpu telem = {0};
    if (g->sim.telem_buf.map != nullptr) {
        memcpy(&telem, g->sim.telem_buf.map, sizeof(telem));
    }
    memcpy(out->telem_buf, &telem, sizeof(telem));

    // Pack directly into 14B GranWireDynBody (0 intermediate copies, 100% 16-bit planar-delta friendly!)
    GranWireDynBody *wd = (GranWireDynBody *)out->wire_buf;
    if (is_mla) {
        static const uint8_t k_mla_load_u8[4] = { 0u, 20u, 40u, 60u };
        const GranBodyMlaGpu *mla = (const GranBodyMlaGpu *)raw_ptr;
        for (uint32_t i = 0u; i < n; ++i) {
            int16_t  qs3[3] = {0};
            uint32_t drop   = sim_pack_quat_s3(mla[i].quat, qs3);
            uint32_t cc     = (mla[i].rad_q >> 28u) & 7u;
            uint32_t ld_q   = (mla[i].rad_q >> 31u) | (((mla[i].meta_q >> 31u) & 1u) << 1u);
            wd[i] = (GranWireDynBody){
                .pos_q   = { sim_pack_box_xz(mla[i].pos[0]),
                             sim_pack_box_y(mla[i].pos[1]),
                             sim_pack_box_xz(mla[i].pos[2]) },
                .quat_s3 = { qs3[0], qs3[1], qs3[2] },
                .load_u8 = k_mla_load_u8[ld_q & 3u],
                .meta_u8 = (uint8_t)((drop & 3u) | ((cc & 7u) << 2u)),
            };
        }
    } else {
        const GranBodyGpu *bg = (const GranBodyGpu *)raw_ptr;
        for (uint32_t i = 0u; i < n; ++i) {
            int16_t  qs3[3] = {0};
            uint32_t drop   = sim_pack_quat_s3(bg[i].quat, qs3);
            uint32_t cc     = (bg[i].contact_cnt > 7u) ? 7u : bg[i].contact_cnt;
            float    ls     = sqrtf((bg[i].contact_load > 0.0f) ? bg[i].contact_load : 0.0f) * 10.0f;
            if (ls > 255.0f) ls = 255.0f;
            wd[i] = (GranWireDynBody){
                .pos_q   = { sim_pack_box_xz(bg[i].pos[0]),
                             sim_pack_box_y(bg[i].pos[1]),
                             sim_pack_box_xz(bg[i].pos[2]) },
                .quat_s3 = { qs3[0], qs3[1], qs3[2] },
                .load_u8 = (uint8_t)lrintf(ls),
                .meta_u8 = (uint8_t)((drop & 3u) | ((cc & 7u) << 2u)),
            };
        }
    }

    out->hdr = (SimNetFrameHdr){
        .sim_kind       = SIM_KIND_GRANBOX,
        .step_counter   = telem.step_counter,
        .item_count     = n,
        .aux_count      = g->sim.coarse_count,
        .raw_wire_bytes = (uint32_t)wire_sz,
        .wire_flags     = SIM_WIRE_FLAG_PLANAR |
                          SIM_WIRE_FLAG_COMPACT_DYN |
                          ((uint32_t)sizeof(GranWireDynBody) << SIM_WIRE_STRIDE_SHIFT),
        .sim_time_s     = (double)telem.sim_time_s,
        .server_gpu_ms  = gpu_ms,
        .disp_scale     = 1.0f,
        .aux_scalar     = g->sim.vibe_y_cur,
        .telem_bytes    = (uint32_t)telem_sz,
        .server_vram_mb = (uint32_t)((g->sim.sim_vram_bytes + (1024ull * 1024ull - 1ull)) / (1024ull * 1024ull)),
    };
    return 0;
}

static void gran_srv_destroy(void *inst) {
    GranSrvInst *g = (GranSrvInst *)inst;
    if (g == nullptr) return;
    sim_server_free_readback(g->vk, &g->readback_buf);
    gran_gpu_sim_shutdown(&g->sim);
    free(g);
}

static const SimServerBackend s_gran_backend = {
    .kind          = SIM_KIND_GRANBOX,
    .name          = "granbox",
    .create        = gran_srv_create,
    .apply_config  = gran_srv_apply_config,
    .apply_control = gran_srv_apply_control,
    .apply_slice   = gran_srv_apply_slice,
    .step_and_pack = gran_srv_step_and_pack,
    .destroy       = gran_srv_destroy,
};

const SimServerBackend *gran_net_server_backend(void) {
    return &s_gran_backend;
}

void gran_net_pack_config(const GranConfig *cfg, bool reset_req, bool regen_shapes, SimNetConfig *out) {
    if (cfg == nullptr || out == nullptr) return;
    uint32_t flags = 0u;
    if (cfg->paused)  flags |= SIM_CFG_FLAG_PAUSED;
    if (reset_req)    flags |= SIM_CFG_FLAG_RESET;
    if (regen_shapes) flags |= SIM_CFG_FLAG_REGEN_SHAPES;
    *out = (SimNetConfig){
        .sim_kind        = SIM_KIND_GRANBOX,
        .solver          = (uint32_t)cfg->solver,
        .seed            = cfg->seed,
        .substeps        = cfg->substeps_per_frame,
        .count_or_grid   = cfg->body_count,
        .grid_nx         = 1u,
        .grid_ny         = 1u,
        .grid_nz         = 1u,
        .material_preset = (uint32_t)cfg->drop_mode,
        .load_mode       = cfg->vibrate ? 1u : 0u,
        .ablation_flags  = cfg->ablation_flags,
        .flags           = flags,
    };
}

int gran_net_client_upload_frame(GranGpuSim *sim, SimGpuUploadRing *ring,
                                 VkCommandBuffer cmd,
                                 VkSemaphore acquire, uint64_t signal_point,
                                 const SimNetFrameHdr *hdr,
                                 const uint8_t *telem_buf,
                                 const uint8_t *wire_buf,
                                 const GranWireStaticBody *static_bodies,
                                 uint32_t static_body_count) {
    if (sim == nullptr || !sim->ready || ring == nullptr || hdr == nullptr || wire_buf == nullptr) {
        return -1;
    }
    const uint32_t n = (hdr->item_count < sim->body_count) ? hdr->item_count : sim->body_count;
    const bool is_compact = (hdr->wire_flags & SIM_WIRE_FLAG_COMPACT_DYN) != 0u;
    if (is_compact) {
        if (hdr->raw_wire_bytes < (size_t)n * sizeof(GranWireDynBody)) return -1;
    } else {
        if (hdr->raw_wire_bytes < (size_t)n * sizeof(GranWireBody)) return -1;
    }

    VkDeviceSize dst_bytes = (VkDeviceSize)n * sizeof(GranBodyGpu);
    if (dst_bytes > ring->slot_bytes || sim->bodies_buf[sim->active_buf].buffer == VK_NULL_HANDLE) {
        return -1;
    }

    uint32_t slot = 0u;
    GranBodyGpu *dst = (GranBodyGpu *)sim_upload_ring_claim(ring, acquire, signal_point, &slot);
    if (dst == nullptr) return 0; // Busy slot; skip copy safely this frame

    if (is_compact) {
        const GranWireDynBody *wd = (const GranWireDynBody *)wire_buf;
        for (uint32_t i = 0u; i < n; ++i) {
            float q[4] = {0};
            sim_unpack_quat_s3(wd[i].quat_s3, (uint32_t)(wd[i].meta_u8 & 3u), q);
            float    rad      = 0.005f;
            uint32_t shape_id = 0u;
            uint32_t arch_id  = 0u;
            uint32_t is_sand  = (i >= sim->coarse_count) ? 1u : 0u;
            if (static_bodies != nullptr && i < static_body_count) {
                rad      = ((float)static_bodies[i].radius_u16 / 65535.0f) * 0.10f;
                shape_id = (uint32_t)(static_bodies[i].static_meta & 0x3Fu);
                arch_id  = (uint32_t)((static_bodies[i].static_meta >> 6u) & 0x1Fu);
                is_sand  = (uint32_t)((static_bodies[i].static_meta >> 11u) & 1u);
            }
            float ls = (float)wd[i].load_u8 * 0.1f;
            dst[i] = (GranBodyGpu){
                .pos          = { sim_unpack_box_xz(wd[i].pos_q[0]),
                                  sim_unpack_box_y(wd[i].pos_q[1]),
                                  sim_unpack_box_xz(wd[i].pos_q[2]) },
                .radius       = rad,
                .quat         = { q[0], q[1], q[2], q[3] },
                .shape_id     = shape_id,
                .arch_id      = arch_id,
                .is_sand      = is_sand,
                .contact_load = ls * ls,
                .contact_cnt  = (uint32_t)((wd[i].meta_u8 >> 2u) & 7u),
            };
        }
    } else {
        const GranWireBody *wb = (const GranWireBody *)wire_buf;
        for (uint32_t i = 0u; i < n; ++i) {
            float q[4] = {0};
            sim_unpack_quat_s3(wb[i].quat_s3, (uint32_t)((wb[i].meta >> 12u) & 3u), q);
            dst[i] = (GranBodyGpu){
                .pos          = { wb[i].pos[0], wb[i].pos[1], wb[i].pos[2] },
                .radius       = ((float)wb[i].radius_u16 / 65535.0f) * 0.10f,
                .quat         = { q[0], q[1], q[2], q[3] },
                .shape_id     = (uint32_t)(wb[i].meta & 0x3Fu),
                .arch_id      = (uint32_t)((wb[i].meta >> 6u) & 0x1Fu),
                .is_sand      = (uint32_t)((wb[i].meta >> 11u) & 1u),
                .contact_load = sim_f16_to_f32(wb[i].load_f16),
                .contact_cnt  = (uint32_t)((wb[i].meta >> 14u) & 3u),
            };
        }
    }

    sim_upload_ring_copy(ring, slot, cmd, 0u, &sim->bodies_buf[sim->active_buf], 0u, dst_bytes);
    sim_upload_ring_barrier_to_draw(cmd);

    if (telem_buf != nullptr && hdr->telem_bytes >= sizeof(GranTelemGpu)) {
        memcpy(&sim->last_telem, telem_buf, sizeof(GranTelemGpu));
        sim->telem_valid = (sim->last_telem.step_counter > 0u);
    }
    sim->vibe_y_cur = hdr->aux_scalar;
    sim->last_gpu_ms_step = (double)hdr->server_gpu_ms;
    return 0;
}
