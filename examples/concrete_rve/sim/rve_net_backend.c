#include "sim/rve_net_backend.h"
#include "sim_net/sim_codec.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct RveSrvInst {
    VulkanContext *vk;
    RveGpuSim      sim;
    RveGridConfig  grid;
    uint32_t       substeps;
    bool           paused;
    float          hyst_disp_scale;
    uint32_t       hyst_low_frames;
    DaBuffer       rb_grains;
    DaBuffer       rb_nodes;
    DaBuffer       rb_fields;
} RveSrvInst;

static void rve_srv_free_readback(RveSrvInst *r) {
    if (r == nullptr || r->vk == nullptr) return;
    sim_server_free_readback(r->vk, &r->rb_grains);
    sim_server_free_readback(r->vk, &r->rb_nodes);
    sim_server_free_readback(r->vk, &r->rb_fields);
}

static void rve_srv_setup_readback(RveSrvInst *r, VulkanContext *vk) {
    rve_srv_free_readback(r);
    if (vk == nullptr || vk->device_info.type != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) return;
    VkDeviceSize g_sz = (VkDeviceSize)r->sim.meso.grain_count * sizeof(RveGrainGpu);
    VkDeviceSize n_sz = (VkDeviceSize)r->sim.meso.node_count  * sizeof(RveNodeGpu);
    VkDeviceSize f_sz = (VkDeviceSize)r->sim.meso.node_count  * sizeof(RveFieldGpu);
    (void)sim_server_alloc_readback(vk, g_sz, &r->rb_grains);
    (void)sim_server_alloc_readback(vk, n_sz, &r->rb_nodes);
    (void)sim_server_alloc_readback(vk, f_sz, &r->rb_fields);
}

typedef struct RveWireTelem {
    RveGroundTruthFrame frame;
    RveSimStateGpu      state;
} RveWireTelem;

static RveAdhesionPreset adh_preset_from_val(float f) {
    if (f < 0.42f) return RVE_ADHESION_WEAK;
    if (f > 0.78f) return RVE_ADHESION_STRONG;
    return RVE_ADHESION_STANDARD;
}

static void fill_rve_grid_from_net(const SimNetConfig *nc, RveGridConfig *out) {
    uint32_t nx = (nc->grid_nx >= 1u && nc->grid_nx <= 3u) ? nc->grid_nx : 1u;
    uint32_t ny = (nc->grid_ny >= 1u && nc->grid_ny <= 3u) ? nc->grid_ny : 1u;
    uint32_t nz = (nc->grid_nz >= 1u && nc->grid_nz <= 3u) ? nc->grid_nz : 1u;
    if (nc->count_or_grid == 1u && nx == 1u && ny == 1u && nz == 1u) {
        nx = 2u; ny = 2u; nz = 2u;
    }

    RveBinderStrength bstr = (nc->material_preset < 3u) ? (RveBinderStrength)nc->material_preset : RVE_BINDER_STANDARD;
    RveLoadMode lmode = (nc->load_mode < RVE_LOAD_COUNT) ? (RveLoadMode)nc->load_mode : RVE_LOAD_UNIAXIAL_COMP;
    float as = (nc->adhesion_sand  >= 0.05f && nc->adhesion_sand  <= 1.0f) ? nc->adhesion_sand  : 0.60f;
    float at = (nc->adhesion_stone >= 0.05f && nc->adhesion_stone <= 1.0f) ? nc->adhesion_stone : 0.60f;

    RveSpec spec;
    rve_default_spec(bstr, adh_preset_from_val(as), adh_preset_from_val(at), lmode, &spec);
    rve_fill_adhesion_params(as, at, &spec.box.binder, &spec.box.adhesion);
    if (nc->confine_mpa > 0.0f) {
        spec.confining_pressure_pa = nc->confine_mpa * 1.0e6f;
    }
    if (nc->target_kn > 0.0f) {
        spec.target_axial_stress_pa = nc->target_kn * 1.0e6f;
    }
    spec.total_steps = 3000u;

    uint32_t seed = (nc->seed > 0u) ? nc->seed : 1u;
    rve_default_grid(nx, ny, nz, &spec, (nx * ny * nz > 1u) ? 1u : 0u, out);
    out->master_seed = seed;
}

static int fill_rve_scene(const RveSrvInst *r, SimServerSceneOut *out) {
    out->hdr = (SimNetSceneHdr){
        .sim_kind        = SIM_KIND_CONCRETE_RVE,
        .item_count      = r->sim.meso.node_count,
        .aux_count       = r->sim.meso.grain_count,
        .grid_nx         = r->grid.nx,
        .grid_ny         = r->grid.ny,
        .grid_nz         = r->grid.nz,
        .solver          = 0u,
        .seed            = r->grid.master_seed,
        .material_preset = (uint32_t)r->grid.base_spec.box.binder_strength,
        .load_mode       = (uint32_t)r->grid.base_spec.load_mode,
        .static_bytes    = 0u,
        .box_size_m      = r->grid.base_spec.box.box_size_m,
        .spacing_m       = r->sim.meso.spacing_m,
        .adhesion_sand   = r->grid.base_spec.box.adhesion.adhesion_sand,
        .adhesion_stone  = r->grid.base_spec.box.adhesion.adhesion_stone,
    };
    return 0;
}

static void *rve_srv_create(SimServerGpuCtx *gpu, const SimNetConfig *nc,
                            SimServerSceneOut *out_scene) {
    RveSrvInst *r = calloc(1u, sizeof(RveSrvInst));
    if (r == nullptr) return nullptr;
    r->vk = gpu->vk;
    fill_rve_grid_from_net(nc, &r->grid);
    r->substeps = (nc->substeps >= 1u && nc->substeps <= 64u) ? nc->substeps : 12u;
    r->paused   = (nc->flags & SIM_CFG_FLAG_PAUSED) != 0u;

    if (rve_gpu_sim_init(gpu->vk, &r->sim, &r->grid, false) != 0) {
        free(r);
        return nullptr;
    }
    rve_srv_setup_readback(r, gpu->vk);

    // Run initial GPU grain seed/hull build once
    if (sim_server_gpu_begin(gpu) == 0) {
        rve_gpu_sim_record(&r->sim, gpu->cmd, 0u, VK_NULL_HANDLE, 0u);
        (void)sim_server_gpu_submit_wait(gpu, nullptr);
    }

    if (fill_rve_scene(r, out_scene) != 0) {
        rve_srv_free_readback(r);
        rve_gpu_sim_shutdown(&r->sim);
        free(r);
        return nullptr;
    }
    return r;
}

static int rve_srv_apply_config(void *inst, SimServerGpuCtx *gpu, const SimNetConfig *nc,
                                bool *out_rebuilt, SimServerSceneOut *out_scene) {
    RveSrvInst *r = (RveSrvInst *)inst;
    if (r == nullptr || nc == nullptr || out_rebuilt == nullptr) return -1;
    *out_rebuilt = false;

    RveGridConfig next = {0};
    fill_rve_grid_from_net(nc, &next);

    bool grid_changed = (next.nx != r->grid.nx || next.ny != r->grid.ny || next.nz != r->grid.nz);
    bool mat_changed  = (next.base_spec.box.binder_strength != r->grid.base_spec.box.binder_strength ||
                         fabsf(next.base_spec.box.adhesion.adhesion_sand - r->grid.base_spec.box.adhesion.adhesion_sand) > 1.0e-3f ||
                         fabsf(next.base_spec.box.adhesion.adhesion_stone - r->grid.base_spec.box.adhesion.adhesion_stone) > 1.0e-3f ||
                         fabsf(next.base_spec.confining_pressure_pa - r->grid.base_spec.confining_pressure_pa) > 1.0f ||
                         fabsf(next.base_spec.target_axial_stress_pa - r->grid.base_spec.target_axial_stress_pa) > 1.0f ||
                         next.base_spec.load_mode != r->grid.base_spec.load_mode ||
                         next.master_seed != r->grid.master_seed ||
                         (nc->flags & SIM_CFG_FLAG_RESET) != 0u);

    r->substeps = (nc->substeps >= 1u && nc->substeps <= 64u) ? nc->substeps : r->substeps;
    r->paused   = (nc->flags & SIM_CFG_FLAG_PAUSED) != 0u;

    if (grid_changed) {
        (void)vkDeviceWaitIdle(gpu->vk->device);
        rve_srv_free_readback(r);
        rve_gpu_sim_shutdown(&r->sim);
        r->grid = next;
        if (rve_gpu_sim_init(gpu->vk, &r->sim, &r->grid, false) != 0) return -1;
        rve_srv_setup_readback(r, gpu->vk);
        *out_rebuilt = true;
    } else if (mat_changed) {
        (void)vkDeviceWaitIdle(gpu->vk->device);
        r->grid = next;
        if (rve_gpu_sim_reset(&r->sim, &r->grid) != 0) return -1;
        *out_rebuilt = true;
    }

    if (*out_rebuilt) {
        if (sim_server_gpu_begin(gpu) == 0) {
            rve_gpu_sim_record(&r->sim, gpu->cmd, 0u, VK_NULL_HANDLE, 0u);
            (void)sim_server_gpu_submit_wait(gpu, nullptr);
        }
        return fill_rve_scene(r, out_scene);
    }
    return 0;
}

static int rve_srv_apply_control(void *inst, SimServerGpuCtx *gpu, const SimNetControl *ctrl,
                                 bool *out_rebuilt, SimServerSceneOut *out_scene) {
    RveSrvInst *r = (RveSrvInst *)inst;
    if (r == nullptr || ctrl == nullptr || out_rebuilt == nullptr) return -1;
    *out_rebuilt = false;

    if (ctrl->op == SIM_CTRL_RESET || ctrl->op == SIM_CTRL_NEW_SEED) {
        if (ctrl->op == SIM_CTRL_NEW_SEED) {
            r->grid.master_seed = (ctrl->arg0 > 0u) ? ctrl->arg0 : (r->grid.master_seed + 7919u);
        }
        (void)vkDeviceWaitIdle(gpu->vk->device);
        if (rve_gpu_sim_reset(&r->sim, &r->grid) != 0) return -1;
        if (sim_server_gpu_begin(gpu) == 0) {
            rve_gpu_sim_record(&r->sim, gpu->cmd, 0u, VK_NULL_HANDLE, 0u);
            (void)sim_server_gpu_submit_wait(gpu, nullptr);
        }
        *out_rebuilt = true;
        return fill_rve_scene(r, out_scene);
    }
    return 0;
}

static void rve_srv_apply_slice(void *inst, const SimNetSlice *slice) {
    (void)inst;
    (void)slice;
}

static int rve_srv_step_and_pack(void *inst, SimServerGpuCtx *gpu, uint32_t substeps,
                                 SimServerFrameOut *out) {
    RveSrvInst *r = (RveSrvInst *)inst;
    if (r == nullptr || gpu == nullptr || out == nullptr) return -1;

    float gpu_ms = 0.0f;
    if (sim_server_gpu_begin(gpu) != 0) return -1;
    rve_gpu_sim_record(&r->sim, gpu->cmd, substeps, VK_NULL_HANDLE, 0u);

    const uint32_t ng = r->sim.meso.grain_count;
    const uint32_t nn = r->sim.meso.node_count;
    const VkDeviceSize g_sz = (VkDeviceSize)ng * sizeof(RveGrainGpu);
    const VkDeviceSize n_sz = (VkDeviceSize)nn * sizeof(RveNodeGpu);
    const VkDeviceSize f_sz = (VkDeviceSize)nn * sizeof(RveFieldGpu);
    if (r->rb_grains.buffer != VK_NULL_HANDLE && r->rb_grains.bytes >= g_sz) {
        sim_server_cmd_readback(gpu->cmd, &r->sim.grains_buf[r->sim.active_grain_buf], &r->rb_grains, g_sz);
    }
    if (r->rb_nodes.buffer != VK_NULL_HANDLE && r->rb_nodes.bytes >= n_sz) {
        sim_server_cmd_readback(gpu->cmd, &r->sim.nodes_buf, &r->rb_nodes, n_sz);
    }
    if (r->rb_fields.buffer != VK_NULL_HANDLE && r->rb_fields.bytes >= f_sz) {
        sim_server_cmd_readback(gpu->cmd, &r->sim.fields_buf, &r->rb_fields, f_sz);
    }
    if (sim_server_gpu_submit_wait(gpu, &gpu_ms) != 0) return -1;

    const RveGrainGpu *grains = (r->rb_grains.map != nullptr && r->rb_grains.bytes >= g_sz)
                              ? (const RveGrainGpu *)r->rb_grains.map
                              : (const RveGrainGpu *)r->sim.grains_buf[r->sim.active_grain_buf].map;
    const RveNodeGpu  *nodes  = (r->rb_nodes.map  != nullptr && r->rb_nodes.bytes  >= n_sz)
                              ? (const RveNodeGpu  *)r->rb_nodes.map
                              : (const RveNodeGpu  *)r->sim.nodes_buf.map;
    const RveFieldGpu *fields = (r->rb_fields.map != nullptr && r->rb_fields.bytes >= f_sz)
                              ? (const RveFieldGpu *)r->rb_fields.map
                              : (const RveFieldGpu *)r->sim.fields_buf.map;
    const RveGroundTruthFrame *fr = (const RveGroundTruthFrame *)r->sim.frames_buf.map;
    const RveSimStateGpu      *st = (const RveSimStateGpu      *)r->sim.state_buf.map;
    if (grains == nullptr || nodes == nullptr || fields == nullptr || fr == nullptr || st == nullptr) {
        return -1;
    }

    size_t telem_sz = sizeof(RveWireTelem);
    size_t g_bytes  = (size_t)ng * sizeof(RveWireGrain);
    size_t n_bytes  = (size_t)nn * sizeof(RveWireNode);
    size_t wire_sz  = g_bytes + n_bytes;
    if (sim_server_ensure_buf(&out->telem_buf, &out->telem_cap, telem_sz) != 0 ||
        sim_server_ensure_buf(&out->wire_buf,  &out->wire_cap,  wire_sz)  != 0) {
        return -1;
    }

    RveWireTelem *wt = (RveWireTelem *)out->telem_buf;
    wt->frame = fr[0];
    wt->frame.sim_time_s = (double)wt->frame.step_index * (double)r->sim.uniforms_cpu.dt_s;
    wt->state = *st;

    RveWireGrain *wg = (RveWireGrain *)out->wire_buf;
    for (uint32_t i = 0u; i < ng; ++i) {
        int16_t qs3[3] = {0};
        uint32_t drop  = sim_pack_quat_s3(grains[i].quat, qs3);
        float itz = grains[i].itz_intact_frac;
        if (itz < 0.0f) itz = 0.0f; else if (itz > 1.0f) itz = 1.0f;
        wg[i] = (RveWireGrain){
            .pos            = { grains[i].pos[0], grains[i].pos[1], grains[i].pos[2] },
            .quat_s3        = { qs3[0], qs3[1], qs3[2] },
            .contact_f16    = sim_f32_to_f16(grains[i].contact_load),
            .itz_intact_u16 = (uint16_t)lrintf(itz * 65535.0f),
            .flags          = (uint16_t)((drop & 3u) | ((grains[i].is_sand & 1u) << 2u)),
        };
    }

    // Power-of-2 hysteresis displacement scale -> stable quantization grid across frames
    float max_d = 1.0e-5f;
    for (uint32_t i = 0u; i < nn; ++i) {
        if (nodes[i].node_type != RVE_NODE_BINDER) continue;
        float dx = fabsf(nodes[i].pos[0] - nodes[i].rest_pos[0]);
        float dy = fabsf(nodes[i].pos[1] - nodes[i].rest_pos[1]);
        float dz = fabsf(nodes[i].pos[2] - nodes[i].rest_pos[2]);
        if (dx > max_d) max_d = dx;
        if (dy > max_d) max_d = dy;
        if (dz > max_d) max_d = dz;
    }
    float pow2_scale = exp2f(ceilf(log2f(max_d)));
    if (r->hyst_disp_scale <= 0.0f || pow2_scale > r->hyst_disp_scale) {
        r->hyst_disp_scale = pow2_scale;
        r->hyst_low_frames = 0u;
    } else if (max_d < 0.35f * r->hyst_disp_scale) {
        if (++r->hyst_low_frames >= 16u) {
            r->hyst_disp_scale = pow2_scale;
            r->hyst_low_frames = 0u;
        }
    } else {
        r->hyst_low_frames = 0u;
    }
    float disp_scale = r->hyst_disp_scale;
    float inv_ds = 32767.0f / disp_scale;

    RveWireNode *wn = (RveWireNode *)(out->wire_buf + g_bytes);
    for (uint32_t i = 0u; i < nn; ++i) {
        if (nodes[i].node_type != RVE_NODE_BINDER) {
            wn[i] = (RveWireNode){0};
            continue;
        }
        int32_t qx = (int32_t)lrintf((nodes[i].pos[0] - nodes[i].rest_pos[0]) * inv_ds);
        int32_t qy = (int32_t)lrintf((nodes[i].pos[1] - nodes[i].rest_pos[1]) * inv_ds);
        int32_t qz = (int32_t)lrintf((nodes[i].pos[2] - nodes[i].rest_pos[2]) * inv_ds);
        if (qx < -32767) qx = -32767; else if (qx > 32767) qx = 32767;
        if (qy < -32767) qy = -32767; else if (qy > 32767) qy = 32767;
        if (qz < -32767) qz = -32767; else if (qz > 32767) qz = 32767;
        float dmg = fields[i].damage;
        if (dmg < 0.0f) dmg = 0.0f; else if (dmg > 1.0f) dmg = 1.0f;

        wn[i] = (RveWireNode){
            .disp_q       = { (int16_t)qx, (int16_t)qy, (int16_t)qz },
            .pressure_f16 = sim_f32_to_f16(fields[i].pressure_pa * 1.0e-6f),
            .shear_f16    = sim_f32_to_f16(fields[i].shear_pa    * 1.0e-6f),
            .damage_u16   = (uint16_t)lrintf(dmg * 65535.0f),
        };
    }

    // Both sizeof(RveWireGrain)=24 and sizeof(RveWireNode)=12 are multiples of 12B ->
    // 16-bit ZigZag planar delta crushes the 99% binder-node volume!
    out->hdr = (SimNetFrameHdr){
        .sim_kind       = SIM_KIND_CONCRETE_RVE,
        .step_counter   = st->step_counter,
        .item_count     = nn,
        .aux_count      = ng,
        .raw_wire_bytes = (uint32_t)wire_sz,
        .wire_flags     = SIM_WIRE_FLAG_PLANAR |
                          ((uint32_t)sizeof(RveWireNode) << SIM_WIRE_STRIDE_SHIFT),
        .sim_time_s     = wt->frame.sim_time_s,
        .server_gpu_ms  = gpu_ms,
        .disp_scale     = disp_scale,
        .aux_scalar     = st->platen_y,
        .telem_bytes    = (uint32_t)telem_sz,
        .server_vram_mb = (uint32_t)((r->sim.total_vram_bytes + (1024ull * 1024ull - 1ull)) / (1024ull * 1024ull)),
    };
    return 0;
}

static void rve_srv_destroy(void *inst) {
    RveSrvInst *r = (RveSrvInst *)inst;
    if (r == nullptr) return;
    rve_srv_free_readback(r);
    rve_gpu_sim_shutdown(&r->sim);
    free(r);
}

static const SimServerBackend s_rve_backend = {
    .kind          = SIM_KIND_CONCRETE_RVE,
    .name          = "concrete_rve",
    .create        = rve_srv_create,
    .apply_config  = rve_srv_apply_config,
    .apply_control = rve_srv_apply_control,
    .apply_slice   = rve_srv_apply_slice,
    .step_and_pack = rve_srv_step_and_pack,
    .destroy       = rve_srv_destroy,
};

const SimServerBackend *rve_net_server_backend(void) {
    return &s_rve_backend;
}

void rve_net_pack_config(const RveConfig *cfg, bool reset_req, SimNetConfig *out) {
    if (cfg == nullptr || out == nullptr) return;
    uint32_t flags = 0u;
    if (cfg->paused) flags |= SIM_CFG_FLAG_PAUSED;
    if (reset_req)   flags |= SIM_CFG_FLAG_RESET;
    *out = (SimNetConfig){
        .sim_kind        = SIM_KIND_CONCRETE_RVE,
        .solver          = 0u,
        .seed            = cfg->grid.master_seed,
        .substeps        = cfg->substeps_per_frame,
        .count_or_grid   = (uint32_t)cfg->level,
        .grid_nx         = cfg->grid.nx,
        .grid_ny         = cfg->grid.ny,
        .grid_nz         = cfg->grid.nz,
        .material_preset = (uint32_t)cfg->grid.base_spec.box.binder_strength,
        .load_mode       = (uint32_t)cfg->grid.base_spec.load_mode,
        .flags           = flags,
        .target_kn       = cfg->grid.base_spec.target_axial_stress_pa * 1.0e-6f,
        .adhesion_sand   = cfg->grid.base_spec.box.adhesion.adhesion_sand,
        .adhesion_stone  = cfg->grid.base_spec.box.adhesion.adhesion_stone,
        .confine_mpa     = cfg->grid.base_spec.confining_pressure_pa * 1.0e-6f,
    };
}

int rve_net_client_cache_rest(const RveGpuSim *sim, RveClientRestCache *cache) {
    if (sim == nullptr || !sim->ready || cache == nullptr ||
        sim->grains_buf[sim->active_grain_buf].map == nullptr ||
        sim->nodes_buf.map == nullptr || sim->fields_buf.map == nullptr) {
        return -1;
    }
    rve_net_client_free_rest(cache);
    const uint32_t ng = sim->meso.grain_count;
    const uint32_t nn = sim->meso.node_count;
    cache->base_grains = malloc((size_t)ng * sizeof(RveGrainGpu));
    cache->base_nodes  = malloc((size_t)nn * sizeof(RveNodeGpu));
    cache->base_fields = malloc((size_t)nn * sizeof(RveFieldGpu));
    if (cache->base_grains == nullptr || cache->base_nodes == nullptr || cache->base_fields == nullptr) {
        rve_net_client_free_rest(cache);
        return -1;
    }
    memcpy(cache->base_grains, sim->grains_buf[sim->active_grain_buf].map, (size_t)ng * sizeof(RveGrainGpu));
    memcpy(cache->base_nodes,  sim->nodes_buf.map,  (size_t)nn * sizeof(RveNodeGpu));
    memcpy(cache->base_fields, sim->fields_buf.map, (size_t)nn * sizeof(RveFieldGpu));
    cache->grain_count = ng;
    cache->node_count  = nn;
    return 0;
}

void rve_net_client_free_rest(RveClientRestCache *cache) {
    if (cache == nullptr) return;
    free(cache->base_grains);
    free(cache->base_nodes);
    free(cache->base_fields);
    *cache = (RveClientRestCache){0};
}

int rve_net_client_upload_frame(RveGpuSim *sim,
                                const RveClientRestCache *cache,
                                SimGpuUploadRing *ring,
                                VkCommandBuffer cmd,
                                VkSemaphore acquire, uint64_t signal_point,
                                const SimNetFrameHdr *hdr,
                                const uint8_t *telem_buf,
                                const uint8_t *wire_buf) {
    if (sim == nullptr || !sim->ready || cache == nullptr || ring == nullptr ||
        hdr == nullptr || wire_buf == nullptr) {
        return -1;
    }
    const uint32_t ng = (hdr->aux_count  < cache->grain_count) ? hdr->aux_count  : cache->grain_count;
    const uint32_t nn = (hdr->item_count < cache->node_count)  ? hdr->item_count : cache->node_count;
    size_t g_wire_sz  = (size_t)hdr->aux_count * sizeof(RveWireGrain);
    size_t n_wire_sz  = (size_t)hdr->item_count * sizeof(RveWireNode);
    if (hdr->raw_wire_bytes < g_wire_sz + n_wire_sz) return -1;

    VkDeviceSize g_bytes = (VkDeviceSize)ng * sizeof(RveGrainGpu);
    VkDeviceSize n_bytes = (VkDeviceSize)nn * sizeof(RveNodeGpu);
    VkDeviceSize f_bytes = (VkDeviceSize)nn * sizeof(RveFieldGpu);
    if (g_bytes + n_bytes + f_bytes > ring->slot_bytes) return -1;

    uint32_t slot = 0u;
    uint8_t *base = (uint8_t *)sim_upload_ring_claim(ring, acquire, signal_point, &slot);
    if (base == nullptr) return 0;

    RveGrainGpu *dg = (RveGrainGpu *)base;
    RveNodeGpu  *dn = (RveNodeGpu  *)(base + g_bytes);
    RveFieldGpu *df = (RveFieldGpu *)(base + g_bytes + n_bytes);

    memcpy(dg, cache->base_grains, (size_t)g_bytes);
    memcpy(dn, cache->base_nodes,  (size_t)n_bytes);
    memcpy(df, cache->base_fields, (size_t)f_bytes);

    const RveWireGrain *wg = (const RveWireGrain *)wire_buf;
    for (uint32_t i = 0u; i < ng; ++i) {
        float q[4] = {0};
        sim_unpack_quat_s3(wg[i].quat_s3, (uint32_t)(wg[i].flags & 3u), q);
        dg[i].pos[0]          = wg[i].pos[0];
        dg[i].pos[1]          = wg[i].pos[1];
        dg[i].pos[2]          = wg[i].pos[2];
        dg[i].quat[0]         = q[0];
        dg[i].quat[1]         = q[1];
        dg[i].quat[2]         = q[2];
        dg[i].quat[3]         = q[3];
        dg[i].contact_load    = sim_f16_to_f32(wg[i].contact_f16);
        dg[i].itz_intact_frac = (float)wg[i].itz_intact_u16 / 65535.0f;
    }

    const RveWireNode *wn = (const RveWireNode *)(wire_buf + g_wire_sz);
    const float ds_scale = hdr->disp_scale / 32767.0f;
    for (uint32_t i = 0u; i < nn; ++i) {
        if (dn[i].node_type != RVE_NODE_BINDER) continue;
        dn[i].pos[0]      = dn[i].rest_pos[0] + (float)wn[i].disp_q[0] * ds_scale;
        dn[i].pos[1]      = dn[i].rest_pos[1] + (float)wn[i].disp_q[1] * ds_scale;
        dn[i].pos[2]      = dn[i].rest_pos[2] + (float)wn[i].disp_q[2] * ds_scale;
        df[i].pressure_pa = sim_f16_to_f32(wn[i].pressure_f16) * 1.0e6f;
        df[i].shear_pa    = sim_f16_to_f32(wn[i].shear_f16)    * 1.0e6f;
        df[i].damage      = (float)wn[i].damage_u16 / 65535.0f;
    }

    sim_upload_ring_copy(ring, slot, cmd, 0u,                &sim->grains_buf[sim->active_grain_buf], 0u, g_bytes);
    sim_upload_ring_copy(ring, slot, cmd, g_bytes,           &sim->nodes_buf,  0u, n_bytes);
    sim_upload_ring_copy(ring, slot, cmd, g_bytes + n_bytes, &sim->fields_buf, 0u, f_bytes);
    sim_upload_ring_barrier_to_draw(cmd);

    if (telem_buf != nullptr && hdr->telem_bytes >= sizeof(RveWireTelem)) {
        const RveWireTelem *wt = (const RveWireTelem *)telem_buf;
        sim->last_frame  = wt->frame;
        sim->last_state  = wt->state;
        sim->telem_valid = (sim->last_state.step_counter > 0u);
    }
    return 0;
}
