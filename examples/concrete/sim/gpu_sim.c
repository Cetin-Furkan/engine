#include "sim/gpu_sim.h"
#include "mesostructure/mesostructure.h"
#include "vulkan/pipe.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

// Embedded SPIR-V 1.6 compute shaders scoped to examples/concrete (build/<mode>/gen_concrete/)
alignas(uint32_t) static const unsigned char k_pd_dil_spv[] = {
#embed "pd_dilatation.comp.spv"
};
alignas(uint32_t) static const unsigned char k_pd_frc_spv[] = {
#embed "pd_force.comp.spv"
};
alignas(uint32_t) static const unsigned char k_pd_int_spv[] = {
#embed "pd_integrate.comp.spv"
};

static_assert(sizeof k_pd_dil_spv % 4u == 0u, "pd_dilatation align");
static_assert(sizeof k_pd_frc_spv % 4u == 0u, "pd_force align");
static_assert(sizeof k_pd_int_spv % 4u == 0u, "pd_integrate align");

typedef struct PdPush {
    uint64_t particles_bda;
    uint64_t fields_bda;
    uint64_t bonds_bda;
    uint64_t mats_bda;
    uint64_t sensor_bda;
    uint64_t hist_bda;
    uint64_t gmask_bda;
    uint32_t particle_count;
    uint32_t top_count;
    uint32_t load_mode;
    float    dt_s;
    float    spacing_m;
    float    horizon_m;
    float    particle_vol;
    float    start_kn;
    float    target_kn;
    float    anvil_stiffness;
    uint32_t record_hist;
} PdPush;

static_assert(sizeof(PdPush) == 104u, "PdPush must be 104 bytes");

static void cmd_compute_barrier(VkCommandBuffer cmd,
                                VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_acc,
                                VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_acc) {
    VkMemoryBarrier2 mb = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = src_stage,
        .srcAccessMask = src_acc,
        .dstStageMask  = dst_stage,
        .dstAccessMask = dst_acc,
    };
    VkDependencyInfo dep = {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1u,
        .pMemoryBarriers    = &mb,
    };
    vkCmdPipelineBarrier2(cmd, &dep);
}

static int upload_mesostructure(ConcreteGpuSim *sim, ConcreteConfig *cfg, uint32_t seed) {
    concrete_fill_preset_materials(cfg->preset, sim->mats);

    ConcreteMesostructure meso = {0};
    if (concrete_meso_build(seed, sim->mats, &meso) != 0) {
        fprintf(stderr, "[Concrete] Failed to build 3-phase mesostructure\n");
        return -1;
    }

    sim->particle_count     = meso.particle_count;
    sim->top_count          = meso.top_count;
    sim->bot_count          = meso.bot_count;
    sim->gravel_stone_count = meso.gravel_stone_count;
    sim->itz_bond_count     = meso.itz_bond_count;
    sim->total_bonds        = meso.total_bonds;
    sim->spacing_m          = meso.spacing_m;
    sim->horizon_m          = meso.horizon_m;
    sim->particle_vol       = meso.particle_vol;
    sim->gravel_frac        = meso.gravel_frac;
    sim->sand_frac          = meso.sand_frac;
    sim->cement_frac        = meso.cement_frac;
    sim->seed               = seed;

    cfg->dt_s               = concrete_cfl_dt(sim->mats, meso.spacing_m);
    cfg->horizon_m          = meso.horizon_m;
    // Ultra-stiff tungsten-carbide bottom anvil contact stiffness (5x gravel stiffness per cell)
    cfg->anvil_stiffness    = (sim->mats[PHASE_GRAVEL].bulk_K * 5.0f) * meso.spacing_m;
    cfg->gravel_vol_frac    = meso.gravel_frac;
    cfg->sand_vol_frac      = meso.sand_frac;
    cfg->cement_vol_frac    = meso.cement_frac;
    cfg->total_bonds        = meso.total_bonds;

    const VkDeviceSize p_bytes = (VkDeviceSize)meso.particle_count * sizeof(ConcreteParticleGpu);
    const VkDeviceSize f_bytes = (VkDeviceSize)meso.particle_count * sizeof(ConcreteFieldGpu);
    const VkDeviceSize b_bytes = (VkDeviceSize)meso.particle_count * CONCRETE_MAX_NEIGHBORS * sizeof(ConcreteBondGpu);
    const VkDeviceSize m_bytes = (VkDeviceSize)PHASE_COUNT * sizeof(ConcreteMatGpu);
    const VkDeviceSize s_bytes = sizeof(ConcreteSensorGpu);
    const VkDeviceSize h_bytes = (VkDeviceSize)CONCRETE_HISTORY_LEN * sizeof(ConcreteHistSample);
    const VkDeviceSize g_bytes = (VkDeviceSize)meso.particle_count * sizeof(uint32_t);

    ConcreteSensorGpu zero_sen = { .platen_y = k_concrete_size_m };
    ConcreteHistSample zero_hist[CONCRETE_HISTORY_LEN] = {0};

    int rc = 0;
    rc |= da_buffer_write(&sim->particles_buf, 0u, meso.particles, p_bytes);
    rc |= da_buffer_write(&sim->fields_buf,    0u, meso.fields,    f_bytes);
    rc |= da_buffer_write(&sim->bonds_buf,     0u, meso.bonds,     b_bytes);
    rc |= da_buffer_write(&sim->mats_buf,      0u, sim->mats,      m_bytes);
    rc |= da_buffer_write(&sim->sensor_buf,    0u, &zero_sen,      s_bytes);
    rc |= da_buffer_write(&sim->hist_buf,      0u, zero_hist,      h_bytes);
    rc |= da_buffer_write(&sim->gmask_buf,     0u, meso.gravel_bot_mask, g_bytes);
    for (uint32_t r = 0u; r < CONCRETE_SENSOR_RING; ++r) {
        rc |= da_buffer_write(&sim->sensor_ring_buf, (VkDeviceSize)r * s_bytes, &zero_sen, s_bytes);
        sim->ring_points[r] = 0ull;
    }
    sim->ring_cursor = 0u;
    sim->last_sensor = zero_sen;

    concrete_meso_free(&meso);
    return rc;
}

int concrete_gpu_sim_init(VulkanContext *vk, ConcreteGpuSim *sim,
                          ConcreteConfig *cfg, uint32_t seed) {
    if (vk == nullptr || sim == nullptr || cfg == nullptr) {
        return -1;
    }
    *sim = (ConcreteGpuSim){ .vk = vk };

    VkPushConstantRange pr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset     = 0u,
        .size       = sizeof(PdPush),
    };
    VkPipelineLayoutCreateInfo lci = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1u,
        .pPushConstantRanges    = &pr,
    };
    if (vkCreatePipelineLayout(vk->device, &lci, nullptr, &sim->layout) != VK_SUCCESS) {
        return -1;
    }

    VulkanComputePipeEx d_dil = {
        .spv = k_pd_dil_spv, .spv_bytes = sizeof k_pd_dil_spv,
        .layout = sim->layout, .require_full_subgroups = true,
    };
    VulkanComputePipeEx d_frc = {
        .spv = k_pd_frc_spv, .spv_bytes = sizeof k_pd_frc_spv,
        .layout = sim->layout, .require_full_subgroups = true,
    };
    VulkanComputePipeEx d_int = {
        .spv = k_pd_int_spv, .spv_bytes = sizeof k_pd_int_spv,
        .layout = sim->layout, .require_full_subgroups = true,
    };
    sim->pipe_dilatation = vulkan_compute_pipeline_ex(vk, &d_dil);
    sim->pipe_force      = vulkan_compute_pipeline_ex(vk, &d_frc);
    sim->pipe_integrate  = vulkan_compute_pipeline_ex(vk, &d_int);
    if (sim->pipe_dilatation == VK_NULL_HANDLE ||
        sim->pipe_force      == VK_NULL_HANDLE ||
        sim->pipe_integrate  == VK_NULL_HANDLE) {
        concrete_gpu_sim_shutdown(sim);
        return -1;
    }

    const VkBufferUsageFlags u_bda = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    const VkDeviceSize p_bytes = (VkDeviceSize)CONCRETE_MAX_PARTICLES * sizeof(ConcreteParticleGpu);
    const VkDeviceSize f_bytes = (VkDeviceSize)CONCRETE_MAX_PARTICLES * sizeof(ConcreteFieldGpu);
    const VkDeviceSize b_bytes = (VkDeviceSize)CONCRETE_MAX_PARTICLES * CONCRETE_MAX_NEIGHBORS * sizeof(ConcreteBondGpu);
    const VkDeviceSize m_bytes = (VkDeviceSize)PHASE_COUNT * sizeof(ConcreteMatGpu);
    const VkDeviceSize s_bytes = sizeof(ConcreteSensorGpu);
    const VkDeviceSize sr_bytes = (VkDeviceSize)CONCRETE_SENSOR_RING * sizeof(ConcreteSensorGpu);
    const VkDeviceSize h_bytes = (VkDeviceSize)CONCRETE_HISTORY_LEN * sizeof(ConcreteHistSample);
    const VkDeviceSize g_bytes = (VkDeviceSize)CONCRETE_MAX_PARTICLES * sizeof(uint32_t);

    if (da_buffer_create(vk, p_bytes,  u_bda, true, &sim->particles_buf)   != 0 ||
        da_buffer_create(vk, f_bytes,  u_bda, true, &sim->fields_buf)      != 0 ||
        da_buffer_create(vk, b_bytes,  u_bda, true, &sim->bonds_buf)       != 0 ||
        da_buffer_create(vk, m_bytes,  u_bda, true, &sim->mats_buf)        != 0 ||
        da_buffer_create(vk, s_bytes,  u_bda, true, &sim->sensor_buf)      != 0 ||
        da_buffer_create(vk, sr_bytes, u_bda, true, &sim->sensor_ring_buf) != 0 ||
        da_buffer_create(vk, h_bytes,  u_bda, true, &sim->hist_buf)        != 0 ||
        da_buffer_create(vk, g_bytes,  u_bda, true, &sim->gmask_buf)       != 0) {
        concrete_gpu_sim_shutdown(sim);
        return -1;
    }

    if (upload_mesostructure(sim, cfg, seed) != 0) {
        concrete_gpu_sim_shutdown(sim);
        return -1;
    }

    sim->ready = true;
    printf("[Concrete/OSB-PD] 20cm 3-Phase Cube armed: %u pts (%u gravel stones=%.1f%%, sand=%.1f%%, cement=%.1f%%), %u bonds (%u ITZ), dt=%.3f us, c_p=[%.0f/%.0f/%.0f m/s]\n",
           sim->particle_count, sim->gravel_stone_count,
           sim->gravel_frac * 100.0f, sim->sand_frac * 100.0f, sim->cement_frac * 100.0f,
           sim->total_bonds, sim->itz_bond_count, cfg->dt_s * 1.0e6f,
           sim->mats[PHASE_CEMENT].c_p, sim->mats[PHASE_SAND].c_p, sim->mats[PHASE_GRAVEL].c_p);
    fflush(stdout);
    return 0;
}

void concrete_gpu_sim_shutdown(ConcreteGpuSim *sim) {
    if (sim == nullptr) {
        return;
    }
    VulkanContext *vk = sim->vk;
    if (vk != nullptr && vk->device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(vk->device);
        da_buffer_destroy(vk, &sim->particles_buf);
        da_buffer_destroy(vk, &sim->fields_buf);
        da_buffer_destroy(vk, &sim->bonds_buf);
        da_buffer_destroy(vk, &sim->mats_buf);
        da_buffer_destroy(vk, &sim->sensor_buf);
        da_buffer_destroy(vk, &sim->sensor_ring_buf);
        da_buffer_destroy(vk, &sim->hist_buf);
        da_buffer_destroy(vk, &sim->gmask_buf);
        if (sim->pipe_dilatation != VK_NULL_HANDLE) vulkan_pipe_release(vk, sim->pipe_dilatation);
        if (sim->pipe_force      != VK_NULL_HANDLE) vulkan_pipe_release(vk, sim->pipe_force);
        if (sim->pipe_integrate  != VK_NULL_HANDLE) vulkan_pipe_release(vk, sim->pipe_integrate);
        if (sim->layout          != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, sim->layout, nullptr);
    }
    *sim = (ConcreteGpuSim){0};
}

int concrete_gpu_sim_reset(ConcreteGpuSim *sim, ConcreteConfig *cfg, uint32_t seed) {
    if (sim == nullptr || !sim->ready || sim->vk == nullptr) {
        return -1;
    }
    // Only synchronize on explicit user reset (never during live stepping!)
    vkDeviceWaitIdle(sim->vk->device);
    return upload_mesostructure(sim, cfg, seed);
}

void concrete_gpu_sim_update_materials(ConcreteGpuSim *sim, ConcreteConfig *cfg) {
    if (sim == nullptr || !sim->ready || cfg == nullptr) {
        return;
    }
    vkDeviceWaitIdle(sim->vk->device);
    concrete_fill_preset_materials(cfg->preset, sim->mats);
    cfg->dt_s            = concrete_cfl_dt(sim->mats, sim->spacing_m);
    cfg->anvil_stiffness = (sim->mats[PHASE_GRAVEL].bulk_K * 5.0f) * sim->spacing_m;
    (void)da_buffer_write(&sim->mats_buf, 0u, sim->mats, (VkDeviceSize)PHASE_COUNT * sizeof(ConcreteMatGpu));
}

void concrete_gpu_sim_record(ConcreteGpuSim *sim, VkCommandBuffer cmd,
                             const ConcreteConfig *cfg, uint32_t substeps,
                             VkSemaphore acquire, uint64_t signal_point) {
    if (sim == nullptr || !sim->ready || cfg == nullptr) {
        return;
    }

    // 1. Harvest latest retired N-3 sensor snapshot with ZERO CPU stalls via monotonic timeline cache!
    if (acquire != VK_NULL_HANDLE && sim->sensor_ring_buf.map != nullptr) {
        const ConcreteSensorGpu *ring = (const ConcreteSensorGpu *)sim->sensor_ring_buf.map;
        uint64_t best_pt = 0ull;
        for (uint32_t r = 0u; r < CONCRETE_SENSOR_RING; ++r) {
            uint64_t pt = sim->ring_points[r];
            if (pt > best_pt && vulkan_timeline_retired(sim->vk, acquire, pt)) {
                best_pt = pt;
                sim->last_sensor = ring[r];
            }
        }
    }

    if (substeps == 0u) {
        return;
    }

    const uint32_t wg_x = (sim->particle_count + 63u) / 64u;
    PdPush push = {
        .particles_bda   = sim->particles_buf.address,
        .fields_bda      = sim->fields_buf.address,
        .bonds_bda       = sim->bonds_buf.address,
        .mats_bda        = sim->mats_buf.address,
        .sensor_bda      = sim->sensor_buf.address,
        .hist_bda        = sim->hist_buf.address,
        .gmask_bda       = sim->gmask_buf.address,
        .particle_count  = sim->particle_count,
        .top_count       = sim->top_count,
        .load_mode       = (uint32_t)cfg->load_mode,
        .dt_s            = cfg->dt_s,
        .spacing_m       = sim->spacing_m,
        .horizon_m       = sim->horizon_m,
        .particle_vol    = sim->particle_vol,
        .start_kn        = cfg->start_kn,
        .target_kn       = cfg->target_kn,
        .anvil_stiffness = cfg->anvil_stiffness,
        .record_hist     = 0u,
    };

    // Execute N explicit microsecond OSB-PD substeps 100% autonomously on the GPU!
    for (uint32_t s = 0u; s < substeps; ++s) {
        // Record oscilloscope trace sample every 2 substeps (~0.5 us resolution -> 128 us visible!)
        push.record_hist = ((s & 1u) == 0u) ? 1u : 0u;

        // Pass 0: Dilatation theta_i & previous-step sensor snapshot
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_dilatation);
        vkCmdPushConstants(cmd, sim->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof push, &push);
        vkCmdDispatch(cmd, wg_x, 1u, 1u);
        cmd_compute_barrier(cmd,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

        // Pass 1: Antisymmetric OSB-PD dual force states + Drucker-Prager plasticity + G_f fracture
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_force);
        vkCmdPushConstants(cmd, sim->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof push, &push);
        vkCmdDispatch(cmd, wg_x, 1u, 1u);
        cmd_compute_barrier(cmd,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

        // Pass 2: Velocity-Verlet + Top Press (10->100 kN) + Immovable Bottom Anvil Reflection
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_integrate);
        vkCmdPushConstants(cmd, sim->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof push, &push);
        vkCmdDispatch(cmd, wg_x, 1u, 1u);
        cmd_compute_barrier(cmd,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
                            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);
    }

    // Async GPU-to-ring copy of sensor snapshot (retired via timeline on frame N+3 -> ZERO CPU stalls!)
    uint32_t slot = sim->ring_cursor % CONCRETE_SENSOR_RING;
    sim->ring_cursor++;
    sim->ring_points[slot] = signal_point;

    VkBufferCopy copy_reg = {
        .srcOffset = sim->sensor_buf.offset,
        .dstOffset = sim->sensor_ring_buf.offset + (VkDeviceSize)slot * sizeof(ConcreteSensorGpu),
        .size      = sizeof(ConcreteSensorGpu),
    };
    vkCmdCopyBuffer(cmd, sim->sensor_buf.buffer, sim->sensor_ring_buf.buffer, 1u, &copy_reg);

    // Final visibility barrier into 3D Particle Vertex/Fragment & GPU-Direct HUD Oscilloscope + Host read!
    cmd_compute_barrier(cmd,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_HOST_READ_BIT);
}
