#include "sim/concrete_net_backend.h"
#include "sim_net/sim_codec.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct ConcreteSrvInst {
    VulkanContext *vk;
    ConcreteGpuSim sim;
    ConcreteConfig cfg;
    uint32_t       seed;
    float          hyst_disp_scale;
    uint32_t       hyst_low_frames;
    DaBuffer       rb_parts;
    DaBuffer       rb_fields;
} ConcreteSrvInst;

static void concrete_srv_free_readback(ConcreteSrvInst *c) {
    if (c == nullptr || c->vk == nullptr) return;
    sim_server_free_readback(c->vk, &c->rb_parts);
    sim_server_free_readback(c->vk, &c->rb_fields);
}

static void concrete_srv_setup_readback(ConcreteSrvInst *c, VulkanContext *vk) {
    concrete_srv_free_readback(c);
    if (vk == nullptr || vk->device_info.type != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) return;
    VkDeviceSize p_sz = (VkDeviceSize)c->sim.particle_count * sizeof(ConcreteParticleGpu);
    VkDeviceSize f_sz = (VkDeviceSize)c->sim.particle_count * sizeof(ConcreteFieldGpu);
    (void)sim_server_alloc_readback(vk, p_sz, &c->rb_parts);
    (void)sim_server_alloc_readback(vk, f_sz, &c->rb_fields);
}

typedef struct ConcreteWireTelem {
    ConcreteSensorGpu  sensor;
    ConcreteHistSample hist[CONCRETE_HISTORY_LEN];
} ConcreteWireTelem;

static void fill_concrete_cfg_from_net(const SimNetConfig *nc, ConcreteConfig *out, uint32_t *out_seed) {
    uint32_t gn = nc->count_or_grid;
    if (gn < CONCRETE_MIN_GRID_N || gn > CONCRETE_MAX_GRID_N) gn = CONCRETE_GRID_N;
    ConcretePreset     pr = (nc->material_preset < PRESET_COUNT)       ? (ConcretePreset)nc->material_preset   : PRESET_STANDARD;
    ConcreteLoadMode   lm = (nc->load_mode < LOAD_MODE_COUNT)          ? (ConcreteLoadMode)nc->load_mode       : LOAD_RAMP_10_100KN;
    ConcreteSolverMode sm = (nc->solver < CONCRETE_SOLVER_COUNT)       ? (ConcreteSolverMode)nc->solver        : CONCRETE_SOLVER_MLA_QUANT;
    uint32_t subs = (nc->substeps >= 1u && nc->substeps <= 64u) ? nc->substeps : 16u;
    float tkn = (nc->target_kn > 1.0f) ? nc->target_kn
              : ((lm == LOAD_CRUSH_1200KN) ? 1200.0f : 100.0f);

    *out = (ConcreteConfig){
        .preset             = pr,
        .load_mode          = lm,
        .vis_mode           = VIS_PRESSURE_WAVE,
        .solver             = sm,
        .grid_n             = gn,
        .ablation_flags     = nc->ablation_flags,
        .start_kn           = 10.0f,
        .target_kn          = tkn,
        .substeps_per_frame = subs,
        .paused             = (nc->flags & SIM_CFG_FLAG_PAUSED) != 0u,
        .slice_axis         = 0u,
        .slice_pos          = 0.0f,
    };
    *out_seed = (nc->seed > 0u) ? nc->seed : 1u;
}

static int fill_concrete_scene(const ConcreteSrvInst *c, SimServerSceneOut *out) {
    size_t st_sz = sizeof(c->sim.mats);
    if (sim_server_ensure_buf(&out->static_buf, &out->static_cap, st_sz) != 0) return -1;
    memcpy(out->static_buf, c->sim.mats, st_sz);
    out->hdr = (SimNetSceneHdr){
        .sim_kind        = SIM_KIND_CONCRETE,
        .item_count      = c->sim.particle_count,
        .aux_count       = c->sim.grid_n,
        .grid_nx         = c->sim.grid_n,
        .grid_ny         = c->sim.grid_n,
        .grid_nz         = c->sim.grid_n,
        .solver          = (uint32_t)c->cfg.solver,
        .seed            = c->seed,
        .material_preset = (uint32_t)c->cfg.preset,
        .load_mode       = (uint32_t)c->cfg.load_mode,
        .static_bytes    = (uint32_t)st_sz,
        .box_size_m      = k_concrete_size_m,
        .spacing_m       = c->sim.spacing_m,
    };
    return 0;
}

static void *concrete_srv_create(SimServerGpuCtx *gpu, const SimNetConfig *nc,
                                 SimServerSceneOut *out_scene) {
    ConcreteSrvInst *c = calloc(1u, sizeof(ConcreteSrvInst));
    if (c == nullptr) return nullptr;
    c->vk = gpu->vk;
    fill_concrete_cfg_from_net(nc, &c->cfg, &c->seed);

    ConcreteSimInitCfg ic = {
        .preset             = c->cfg.preset,
        .load_mode          = c->cfg.load_mode,
        .vis_mode           = c->cfg.vis_mode,
        .solver             = c->cfg.solver,
        .grid_n             = c->cfg.grid_n,
        .ablation_flags     = c->cfg.ablation_flags,
        .seed               = c->seed,
        .substeps_per_frame = c->cfg.substeps_per_frame,
        .engram_path        = nullptr,
        .quiet              = true,
    };
    if (concrete_gpu_sim_init_ex(gpu->vk, &c->sim, &ic, &c->cfg) != 0) {
        free(c);
        return nullptr;
    }
    concrete_srv_setup_readback(c, gpu->vk);
    if (fill_concrete_scene(c, out_scene) != 0) {
        concrete_srv_free_readback(c);
        concrete_gpu_sim_shutdown(&c->sim);
        free(c);
        return nullptr;
    }
    return c;
}

static int concrete_srv_apply_config(void *inst, SimServerGpuCtx *gpu, const SimNetConfig *nc,
                                     bool *out_rebuilt, SimServerSceneOut *out_scene) {
    ConcreteSrvInst *c = (ConcreteSrvInst *)inst;
    if (c == nullptr || nc == nullptr || out_rebuilt == nullptr) return -1;
    *out_rebuilt = false;

    ConcreteConfig next = {0};
    uint32_t next_seed = 1u;
    fill_concrete_cfg_from_net(nc, &next, &next_seed);

    bool need_reinit = (next.grid_n != c->cfg.grid_n ||
                        next.solver != c->cfg.solver ||
                        next.ablation_flags != c->cfg.ablation_flags);
    bool preset_changed = (next.preset != c->cfg.preset);
    bool need_reset     = need_reinit ||
                          preset_changed ||
                          (next.load_mode != c->cfg.load_mode) ||
                          (next_seed != c->seed) ||
                          ((nc->flags & SIM_CFG_FLAG_RESET) != 0u);

    c->cfg.target_kn          = next.target_kn;
    c->cfg.substeps_per_frame = next.substeps_per_frame;
    c->cfg.paused             = next.paused;
    c->cfg.load_mode          = next.load_mode;
    c->cfg.preset             = next.preset;
    c->seed                   = next_seed;

    if (need_reinit) {
        (void)vkDeviceWaitIdle(gpu->vk->device);
        concrete_srv_free_readback(c);
        concrete_gpu_sim_shutdown(&c->sim);
        c->cfg = next;
        ConcreteSimInitCfg ic = {
            .preset             = c->cfg.preset,
            .load_mode          = c->cfg.load_mode,
            .vis_mode           = c->cfg.vis_mode,
            .solver             = c->cfg.solver,
            .grid_n             = c->cfg.grid_n,
            .ablation_flags     = c->cfg.ablation_flags,
            .seed               = c->seed,
            .substeps_per_frame = c->cfg.substeps_per_frame,
            .quiet              = true,
        };
        if (concrete_gpu_sim_init_ex(gpu->vk, &c->sim, &ic, &c->cfg) != 0) return -1;
        concrete_srv_setup_readback(c, gpu->vk);
        *out_rebuilt = true;
    } else if (need_reset) {
        (void)vkDeviceWaitIdle(gpu->vk->device);
        if (preset_changed) {
            concrete_gpu_sim_update_materials(&c->sim, &c->cfg);
        }
        if (concrete_gpu_sim_reset(&c->sim, &c->cfg, c->seed) != 0) return -1;
        *out_rebuilt = true;
    }

    if (*out_rebuilt) {
        return fill_concrete_scene(c, out_scene);
    }
    return 0;
}

static int concrete_srv_apply_control(void *inst, SimServerGpuCtx *gpu, const SimNetControl *ctrl,
                                      bool *out_rebuilt, SimServerSceneOut *out_scene) {
    ConcreteSrvInst *c = (ConcreteSrvInst *)inst;
    if (c == nullptr || ctrl == nullptr || out_rebuilt == nullptr) return -1;
    *out_rebuilt = false;

    if (ctrl->op == SIM_CTRL_RESET || ctrl->op == SIM_CTRL_NEW_SEED) {
        if (ctrl->op == SIM_CTRL_NEW_SEED) {
            c->seed = (ctrl->arg0 > 0u) ? ctrl->arg0 : (c->seed + 7919u);
        }
        (void)vkDeviceWaitIdle(gpu->vk->device);
        if (concrete_gpu_sim_reset(&c->sim, &c->cfg, c->seed) != 0) return -1;
        *out_rebuilt = true;
        return fill_concrete_scene(c, out_scene);
    }
    return 0;
}

static void concrete_srv_apply_slice(void *inst, const SimNetSlice *slice) {
    ConcreteSrvInst *c = (ConcreteSrvInst *)inst;
    if (c == nullptr || slice == nullptr) return;
    c->cfg.slice_axis = slice->slice_axis;
    c->cfg.slice_pos  = slice->slice_pos;
}

static int concrete_srv_step_and_pack(void *inst, SimServerGpuCtx *gpu, uint32_t substeps,
                                      SimServerFrameOut *out) {
    ConcreteSrvInst *c = (ConcreteSrvInst *)inst;
    if (c == nullptr || gpu == nullptr || out == nullptr) return -1;

    float gpu_ms = 0.0f;
    if (sim_server_gpu_begin(gpu) != 0) return -1;
    if (substeps > 0u) {
        concrete_gpu_sim_record(&c->sim, gpu->cmd, &c->cfg, substeps, VK_NULL_HANDLE, 0u);
    }
    const uint32_t n = c->sim.particle_count;
    const VkDeviceSize p_sz = (VkDeviceSize)n * sizeof(ConcreteParticleGpu);
    const VkDeviceSize f_sz = (VkDeviceSize)n * sizeof(ConcreteFieldGpu);
    if (c->rb_parts.buffer != VK_NULL_HANDLE && c->rb_parts.bytes >= p_sz) {
        sim_server_cmd_readback(gpu->cmd, &c->sim.particles_buf, &c->rb_parts, p_sz);
    }
    if (c->rb_fields.buffer != VK_NULL_HANDLE && c->rb_fields.bytes >= f_sz) {
        sim_server_cmd_readback(gpu->cmd, &c->sim.fields_buf, &c->rb_fields, f_sz);
    }
    if (sim_server_gpu_submit_wait(gpu, &gpu_ms) != 0) return -1;

    const ConcreteParticleGpu *parts  = (c->rb_parts.map  != nullptr && c->rb_parts.bytes  >= p_sz)
                                      ? (const ConcreteParticleGpu *)c->rb_parts.map
                                      : (const ConcreteParticleGpu *)c->sim.particles_buf.map;
    const ConcreteFieldGpu    *fields = (c->rb_fields.map != nullptr && c->rb_fields.bytes >= f_sz)
                                      ? (const ConcreteFieldGpu    *)c->rb_fields.map
                                      : (const ConcreteFieldGpu    *)c->sim.fields_buf.map;
    const ConcreteSensorGpu   *sen    = (const ConcreteSensorGpu   *)c->sim.sensor_buf.map;
    const ConcreteHistSample  *hist   = (const ConcreteHistSample  *)c->sim.hist_buf.map;
    if (parts == nullptr || fields == nullptr || sen == nullptr) return -1;

    size_t telem_sz = sizeof(ConcreteWireTelem);
    size_t wire_sz  = (size_t)n * sizeof(ConcreteWireParticle);
    if (sim_server_ensure_buf(&out->telem_buf, &out->telem_cap, telem_sz) != 0 ||
        sim_server_ensure_buf(&out->wire_buf,  &out->wire_cap,  wire_sz)  != 0) {
        return -1;
    }

    ConcreteWireTelem *wt = (ConcreteWireTelem *)out->telem_buf;
    wt->sensor = *sen;
    if (hist != nullptr) {
        memcpy(wt->hist, hist, sizeof(wt->hist));
    } else {
        memset(wt->hist, 0, sizeof(wt->hist));
    }

    // Power-of-2 hysteresis displacement scale -> eliminates frame-to-frame scale thrashing
    // so 16-bit ZigZag planar delta compression achieves 2-4x higher compression ratios!
    float max_d = 1.0e-5f;
    for (uint32_t i = 0u; i < n; ++i) {
        float dx = fabsf(parts[i].pos[0] - parts[i].rest_pos[0]);
        float dy = fabsf(parts[i].pos[1] - parts[i].rest_pos[1]);
        float dz = fabsf(parts[i].pos[2] - parts[i].rest_pos[2]);
        if (dx > max_d) max_d = dx;
        if (dy > max_d) max_d = dy;
        if (dz > max_d) max_d = dz;
    }
    float pow2_scale = exp2f(ceilf(log2f(max_d)));
    if (c->hyst_disp_scale <= 0.0f || pow2_scale > c->hyst_disp_scale) {
        c->hyst_disp_scale = pow2_scale;
        c->hyst_low_frames = 0u;
    } else if (max_d < 0.35f * c->hyst_disp_scale) {
        if (++c->hyst_low_frames >= 16u) {
            c->hyst_disp_scale = pow2_scale;
            c->hyst_low_frames = 0u;
        }
    } else {
        c->hyst_low_frames = 0u;
    }
    float disp_scale = c->hyst_disp_scale;
    float inv_ds = 32767.0f / disp_scale;

    ConcreteWireParticle *wp = (ConcreteWireParticle *)out->wire_buf;
    for (uint32_t i = 0u; i < n; ++i) {
        int32_t qx = (int32_t)lrintf((parts[i].pos[0] - parts[i].rest_pos[0]) * inv_ds);
        int32_t qy = (int32_t)lrintf((parts[i].pos[1] - parts[i].rest_pos[1]) * inv_ds);
        int32_t qz = (int32_t)lrintf((parts[i].pos[2] - parts[i].rest_pos[2]) * inv_ds);
        if (qx < -32767) qx = -32767; else if (qx > 32767) qx = 32767;
        if (qy < -32767) qy = -32767; else if (qy > 32767) qy = 32767;
        if (qz < -32767) qz = -32767; else if (qz > 32767) qz = 32767;

        float dmg = fields[i].damage;
        if (dmg < 0.0f) dmg = 0.0f; else if (dmg > 1.0f) dmg = 1.0f;

        wp[i] = (ConcreteWireParticle){
            .disp_q       = { (int16_t)qx, (int16_t)qy, (int16_t)qz },
            .pressure_f16 = sim_f32_to_f16(fields[i].pressure_pa * 1.0e-6f),
            .shear_f16    = sim_f32_to_f16(fields[i].shear_pa    * 1.0e-6f),
            .vel_y_f16    = sim_f32_to_f16(parts[i].vel[1]),
            .plastic_f16  = sim_f32_to_f16(fields[i].plastic_eq),
            .damage_u16   = (uint16_t)lrintf(dmg * 65535.0f),
        };
    }

    out->hdr = (SimNetFrameHdr){
        .sim_kind       = SIM_KIND_CONCRETE,
        .step_counter   = sen->step_counter,
        .item_count     = n,
        .aux_count      = CONCRETE_HISTORY_LEN,
        .raw_wire_bytes = (uint32_t)wire_sz,
        .wire_flags     = SIM_WIRE_FLAG_PLANAR |
                          ((uint32_t)sizeof(ConcreteWireParticle) << SIM_WIRE_STRIDE_SHIFT),
        .sim_time_s     = (double)sen->sim_time_s,
        .server_gpu_ms  = gpu_ms,
        .disp_scale     = disp_scale,
        .aux_scalar     = sen->platen_y,
        .telem_bytes    = (uint32_t)telem_sz,
        .server_vram_mb = (uint32_t)((c->sim.total_vram_bytes + (1024ull * 1024ull - 1ull)) / (1024ull * 1024ull)),
    };
    return 0;
}

static void concrete_srv_destroy(void *inst) {
    ConcreteSrvInst *c = (ConcreteSrvInst *)inst;
    if (c == nullptr) return;
    concrete_srv_free_readback(c);
    concrete_gpu_sim_shutdown(&c->sim);
    free(c);
}

static const SimServerBackend s_concrete_backend = {
    .kind          = SIM_KIND_CONCRETE,
    .name          = "concrete",
    .create        = concrete_srv_create,
    .apply_config  = concrete_srv_apply_config,
    .apply_control = concrete_srv_apply_control,
    .apply_slice   = concrete_srv_apply_slice,
    .step_and_pack = concrete_srv_step_and_pack,
    .destroy       = concrete_srv_destroy,
};

const SimServerBackend *concrete_net_server_backend(void) {
    return &s_concrete_backend;
}

void concrete_net_pack_config(const ConcreteConfig *cfg, uint32_t seed,
                              bool reset_req, SimNetConfig *out) {
    if (cfg == nullptr || out == nullptr) return;
    uint32_t flags = 0u;
    if (cfg->paused) flags |= SIM_CFG_FLAG_PAUSED;
    if (reset_req)   flags |= SIM_CFG_FLAG_RESET;
    *out = (SimNetConfig){
        .sim_kind        = SIM_KIND_CONCRETE,
        .solver          = (uint32_t)cfg->solver,
        .seed            = seed,
        .substeps        = cfg->substeps_per_frame,
        .count_or_grid   = cfg->grid_n,
        .grid_nx         = cfg->grid_n,
        .grid_ny         = cfg->grid_n,
        .grid_nz         = cfg->grid_n,
        .material_preset = (uint32_t)cfg->preset,
        .load_mode       = (uint32_t)cfg->load_mode,
        .ablation_flags  = cfg->ablation_flags,
        .flags           = flags,
        .target_kn       = cfg->target_kn,
    };
}

int concrete_net_client_cache_rest(const ConcreteGpuSim *sim, ConcreteClientRestCache *cache) {
    if (sim == nullptr || !sim->ready || cache == nullptr ||
        sim->particles_buf.map == nullptr || sim->fields_buf.map == nullptr) {
        return -1;
    }
    concrete_net_client_free_rest(cache);
    const uint32_t n = sim->particle_count;
    cache->base_particles = malloc((size_t)n * sizeof(ConcreteParticleGpu));
    cache->base_fields    = malloc((size_t)n * sizeof(ConcreteFieldGpu));
    if (cache->base_particles == nullptr || cache->base_fields == nullptr) {
        concrete_net_client_free_rest(cache);
        return -1;
    }
    memcpy(cache->base_particles, sim->particles_buf.map, (size_t)n * sizeof(ConcreteParticleGpu));
    memcpy(cache->base_fields,    sim->fields_buf.map,    (size_t)n * sizeof(ConcreteFieldGpu));
    cache->particle_count = n;
    return 0;
}

void concrete_net_client_free_rest(ConcreteClientRestCache *cache) {
    if (cache == nullptr) return;
    free(cache->base_particles);
    free(cache->base_fields);
    *cache = (ConcreteClientRestCache){0};
}

int concrete_net_client_upload_frame(ConcreteGpuSim *sim,
                                     const ConcreteClientRestCache *cache,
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
    const uint32_t n = (hdr->item_count < cache->particle_count) ? hdr->item_count : cache->particle_count;
    if (hdr->raw_wire_bytes < (size_t)n * sizeof(ConcreteWireParticle)) return -1;

    VkDeviceSize p_bytes = (VkDeviceSize)n * sizeof(ConcreteParticleGpu);
    VkDeviceSize f_bytes = (VkDeviceSize)n * sizeof(ConcreteFieldGpu);
    VkDeviceSize h_bytes = CONCRETE_HISTORY_LEN * sizeof(ConcreteHistSample);
    VkDeviceSize s_bytes = sizeof(ConcreteSensorGpu);
    if (p_bytes + f_bytes + h_bytes + s_bytes > ring->slot_bytes) return -1;

    uint32_t slot = 0u;
    uint8_t *base = (uint8_t *)sim_upload_ring_claim(ring, acquire, signal_point, &slot);
    if (base == nullptr) return 0;

    ConcreteParticleGpu *dp = (ConcreteParticleGpu *)base;
    ConcreteFieldGpu    *df = (ConcreteFieldGpu    *)(base + p_bytes);
    ConcreteHistSample  *dh = (ConcreteHistSample  *)(base + p_bytes + f_bytes);
    ConcreteSensorGpu   *ds = (ConcreteSensorGpu   *)(base + p_bytes + f_bytes + h_bytes);

    memcpy(dp, cache->base_particles, (size_t)p_bytes);
    memcpy(df, cache->base_fields,    (size_t)f_bytes);

    const ConcreteWireParticle *wp = (const ConcreteWireParticle *)wire_buf;
    const float ds_scale = hdr->disp_scale / 32767.0f;

    for (uint32_t i = 0u; i < n; ++i) {
        dp[i].pos[0]      = dp[i].rest_pos[0] + (float)wp[i].disp_q[0] * ds_scale;
        dp[i].pos[1]      = dp[i].rest_pos[1] + (float)wp[i].disp_q[1] * ds_scale;
        dp[i].pos[2]      = dp[i].rest_pos[2] + (float)wp[i].disp_q[2] * ds_scale;
        dp[i].vel[1]      = sim_f16_to_f32(wp[i].vel_y_f16);

        df[i].pressure_pa = sim_f16_to_f32(wp[i].pressure_f16) * 1.0e6f;
        df[i].shear_pa    = sim_f16_to_f32(wp[i].shear_f16)    * 1.0e6f;
        df[i].plastic_eq  = sim_f16_to_f32(wp[i].plastic_f16);
        df[i].damage      = (float)wp[i].damage_u16 / 65535.0f;
    }

    if (telem_buf != nullptr && hdr->telem_bytes >= sizeof(ConcreteWireTelem)) {
        const ConcreteWireTelem *wt = (const ConcreteWireTelem *)telem_buf;
        sim->last_sensor = wt->sensor;
        *ds = wt->sensor;
        memcpy(dh, wt->hist, (size_t)h_bytes);
    } else {
        *ds = sim->last_sensor;
        memset(dh, 0, (size_t)h_bytes);
    }

    sim_upload_ring_copy(ring, slot, cmd, 0u,                       &sim->particles_buf, 0u, p_bytes);
    sim_upload_ring_copy(ring, slot, cmd, p_bytes,                  &sim->fields_buf,    0u, f_bytes);
    sim_upload_ring_copy(ring, slot, cmd, p_bytes + f_bytes,        &sim->hist_buf,      0u, h_bytes);
    sim_upload_ring_copy(ring, slot, cmd, p_bytes + f_bytes + h_bytes, &sim->sensor_buf, 0u, s_bytes);
    sim_upload_ring_barrier_to_draw(cmd);
    return 0;
}
