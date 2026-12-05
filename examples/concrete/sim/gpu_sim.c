#include "sim/gpu_sim.h"
#include "mesostructure/mesostructure.h"
#include "vulkan/pipe.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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
alignas(uint32_t) static const unsigned char k_pd_mla_dil_spv[] = {
#embed "pd_mla_dilatation.comp.spv"
};
alignas(uint32_t) static const unsigned char k_pd_mla_frc_spv[] = {
#embed "pd_mla_force.comp.spv"
};
alignas(uint32_t) static const unsigned char k_pd_nsa_cmp_spv[] = {
#embed "pd_nsa_cmp_engram.comp.spv"
};
alignas(uint32_t) static const unsigned char k_pd_nsa_dil_spv[] = {
#embed "pd_nsa_dilatation.comp.spv"
};
alignas(uint32_t) static const unsigned char k_pd_nsa_frc_spv[] = {
#embed "pd_nsa_force.comp.spv"
};

static_assert(sizeof k_pd_dil_spv     % 4u == 0u, "pd_dilatation align");
static_assert(sizeof k_pd_frc_spv     % 4u == 0u, "pd_force align");
static_assert(sizeof k_pd_int_spv     % 4u == 0u, "pd_integrate align");
static_assert(sizeof k_pd_mla_dil_spv % 4u == 0u, "pd_mla_dilatation align");
static_assert(sizeof k_pd_mla_frc_spv % 4u == 0u, "pd_mla_force align");
static_assert(sizeof k_pd_nsa_cmp_spv % 4u == 0u, "pd_nsa_cmp_engram align");
static_assert(sizeof k_pd_nsa_dil_spv % 4u == 0u, "pd_nsa_dilatation align");
static_assert(sizeof k_pd_nsa_frc_spv % 4u == 0u, "pd_nsa_force align");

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
    uint32_t pad_push0;
    uint64_t disp_bda;
} PdPush;
static_assert(sizeof(PdPush) == 112u, "PdPush must be 112 bytes");

typedef struct ConcreteDsPush {
    uint64_t uniforms_bda;
    uint32_t pass_arg0;
    uint32_t record_hist;
} ConcreteDsPush;
static_assert(sizeof(ConcreteDsPush) == 16u, "ConcreteDsPush must be 16 bytes");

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

static int alloc_buf(ConcreteGpuSim *sim, VkDeviceSize bytes, bool host, DaBuffer *out) {
    const VkBufferUsageFlags u_bda = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkDeviceSize sz = (bytes > 0u) ? bytes : 64u;
    if (da_buffer_create(sim->vk, sz, u_bda, host, out) != 0) {
        return -1;
    }
    sim->total_vram_bytes += (size_t)sz;
    return 0;
}

static void fill_ds_uniforms(const ConcreteGpuSim *sim, const ConcreteConfig *cfg,
                             uint32_t record_hist, ConcreteDeepSeekUniformsGpu *u) {
    memset(u, 0, sizeof(*u));
    u->particles_bda  = sim->particles_buf.address;
    u->fields_bda     = sim->fields_buf.address;
    u->bonds_bda      = sim->bonds_buf.address;
    u->mats_bda       = sim->mats_buf.address;
    u->sensor_bda     = sim->sensor_buf.address;
    u->hist_bda       = sim->hist_buf.address;
    u->gmask_bda      = sim->gmask_buf.address;
    u->bricks_bda     = sim->bricks_buf.address;
    u->engram_bda     = sim->engram_buf.address;
    u->disp_bda       = sim->disp_buf.address;
    u->particle_count = sim->particle_count;
    u->top_count      = sim->top_count;
    u->grid_n         = sim->grid_n;
    u->brick_nx       = sim->brick_nx;
    u->brick_count    = sim->brick_count;
    u->solver_mode    = (uint32_t)sim->solver;
    u->ablation_flags = sim->ablation_flags;
    u->load_mode      = (uint32_t)cfg->load_mode;
    u->dt_s           = cfg->dt_s;
    u->spacing_m      = sim->spacing_m;
    u->horizon_m      = sim->horizon_m;
    u->particle_vol   = sim->particle_vol;
    u->start_kn       = cfg->start_kn;
    u->target_kn      = cfg->target_kn;
    u->anvil_stiffness = cfg->anvil_stiffness;
    u->record_hist    = record_hist;
    u->engram_primes[0]  = 1021u; u->engram_primes[1]  = 1031u;
    u->engram_primes[2]  = 1039u; u->engram_primes[3]  = 1049u;
    u->engram_offsets[0] = 0u;    u->engram_offsets[1] = 1021u;
    u->engram_offsets[2] = 2052u; u->engram_offsets[3] = 3091u;

    // Matrix Absorption: precompute 3x3 phase-pair constants on host once
    for (uint32_t i = 0u; i < PHASE_COUNT; ++i) {
        const ConcreteMatGpu *mi = &sim->mats[i];
        for (uint32_t j = 0u; j < PHASE_COUNT; ++j) {
            const ConcreteMatGpu *mj = &sim->mats[j];
            uint32_t k = i * 3u + j;
            float K_ij  = (2.0f * mi->bulk_K  * mj->bulk_K)  / fmaxf(mi->bulk_K  + mj->bulk_K,  1.0f);
            float G_ij  = (2.0f * mi->shear_G * mj->shear_G) / fmaxf(mi->shear_G + mj->shear_G, 1.0f);
            float Gf_b  = fminf(mi->fracture_Gf, mj->fracture_Gf);
            float sy0_b = fminf(mi->yield_shear, mj->yield_shear);
            u->pair_K[k]        = K_ij;
            u->pair_G[k]        = G_ij;
            u->pair_mu[k]       = 0.5f * (mi->dp_friction + mj->dp_friction);
            u->pair_hard[k]     = 0.5f * (mi->hardening   + mj->hardening);
            u->pair_cp[k]       = 0.5f * (mi->c_p         + mj->c_p);
            u->pair_rho[k]      = 0.5f * (mi->density     + mj->density);
            u->pair_s0_base[k]  = sqrtf(fmaxf((5.0f * Gf_b) / fmaxf(9.0f * K_ij * sim->horizon_m, 1.0f), 1.0e-10f));
            u->pair_sy0_base[k] = sy0_b;
        }
    }
    float h4 = sim->horizon_m * sim->horizon_m * sim->horizon_m * sim->horizon_m;
    u->inv_horizon4_pi = 1.0f / fmaxf(3.14159265f * h4, 1.0e-18f);
    float peak_kn = (cfg->load_mode == LOAD_CRUSH_1200KN) ? fmaxf(cfg->target_kn, 1200.0f) : cfg->target_kn;
    u->ref_pressure_pa = fmaxf((peak_kn * 1000.0f) / k_concrete_area_m2, 1.0e6f);
    u->preset_id       = (uint32_t)cfg->preset;
}

static int upload_mesostructure(ConcreteGpuSim *sim, ConcreteConfig *cfg, uint32_t seed) {
    concrete_fill_preset_materials(cfg->preset, sim->mats);
    const bool quant = (sim->solver != CONCRETE_SOLVER_EXACT);

    ConcreteMesostructure meso = {0};
    if (concrete_meso_build_ex(seed, sim->grid_n, quant, sim->mats, &meso) != 0) {
        fprintf(stderr, "[Concrete] Failed to build 3-phase mesostructure (grid=%u)\n", sim->grid_n);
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
    {
        const float top_y_thresh = 0.20f - meso.spacing_m * 0.95f;
        double w_sum = 0.0;
        for (uint32_t i = 0u; i < meso.particle_count; ++i) {
            if (meso.particles[i].rest_pos[1] >= top_y_thresh) {
                const uint32_t ph = meso.particles[i].phase;
                w_sum += (ph == PHASE_GRAVEL) ? 1.18 : ((ph == PHASE_SAND) ? 1.04 : 0.94);
            }
        }
        sim->top_weight_sum = (w_sum > 1.0) ? (float)w_sum : (float)meso.top_count;
    }
    sim->gravel_frac        = meso.gravel_frac;
    sim->sand_frac          = meso.sand_frac;
    sim->cement_frac        = meso.cement_frac;
    sim->seed               = seed;

    cfg->grid_n             = sim->grid_n;
    cfg->solver             = sim->solver;
    cfg->ablation_flags     = sim->ablation_flags;
    cfg->dt_s               = concrete_cfl_dt(sim->mats, meso.spacing_m);
    cfg->horizon_m          = meso.horizon_m;
    {
        float m_p_cem = sim->mats[PHASE_CEMENT].density * meso.particle_vol;
        float k_cfl   = m_p_cem * (0.08f / fmaxf(cfg->dt_s * cfg->dt_s, 1.0e-18f));
        float k_mat   = sim->mats[PHASE_CEMENT].bulk_K * meso.spacing_m;
        cfg->anvil_stiffness = fminf(k_mat, k_cfl);
    }
    cfg->gravel_vol_frac    = meso.gravel_frac;
    cfg->sand_vol_frac      = meso.sand_frac;
    cfg->cement_vol_frac    = meso.cement_frac;
    cfg->total_bonds        = meso.total_bonds;

    const VkDeviceSize p_bytes = (VkDeviceSize)meso.particle_count * sizeof(ConcreteParticleGpu);
    const VkDeviceSize f_bytes = (VkDeviceSize)meso.particle_count * sizeof(ConcreteFieldGpu);
    const VkDeviceSize b_bytes = quant
        ? ((VkDeviceSize)meso.particle_count * CONCRETE_MLA_NEIGHBORS * sizeof(ConcreteBondMlaGpu))
        : ((VkDeviceSize)meso.particle_count * CONCRETE_MAX_NEIGHBORS * sizeof(ConcreteBondGpu));
    const VkDeviceSize m_bytes = (VkDeviceSize)PHASE_COUNT * sizeof(ConcreteMatGpu);
    const VkDeviceSize s_bytes = sizeof(ConcreteSensorGpu);
    const VkDeviceSize h_bytes = (VkDeviceSize)CONCRETE_HISTORY_LEN * sizeof(ConcreteHistSample);
    const VkDeviceSize g_bytes = (VkDeviceSize)meso.particle_count * sizeof(uint32_t);

    ConcreteSensorGpu zero_sen = { .platen_y = k_concrete_size_m };
    ConcreteHistSample zero_hist[CONCRETE_HISTORY_LEN] = {0};

    int rc = 0;
    rc |= da_buffer_write(&sim->particles_buf, 0u, meso.particles, p_bytes);
    rc |= da_buffer_write(&sim->fields_buf,    0u, meso.fields,    f_bytes);
    rc |= da_buffer_write(&sim->bonds_buf,     0u, quant ? (const void *)meso.bonds_mla : (const void *)meso.bonds, b_bytes);
    rc |= da_buffer_write(&sim->mats_buf,      0u, sim->mats,      m_bytes);
    rc |= da_buffer_write(&sim->sensor_buf,    0u, &zero_sen,      s_bytes);
    rc |= da_buffer_write(&sim->hist_buf,      0u, zero_hist,      h_bytes);
    rc |= da_buffer_write(&sim->gmask_buf,     0u, meso.gravel_bot_mask, g_bytes);
    if (sim->disp_buf.map != nullptr) {
        memset(sim->disp_buf.map, 0, (size_t)meso.particle_count * 4u * sizeof(float));
    }
    for (uint32_t r = 0u; r < CONCRETE_SENSOR_RING; ++r) {
        rc |= da_buffer_write(&sim->sensor_ring_buf, (VkDeviceSize)r * s_bytes, &zero_sen, s_bytes);
        sim->ring_points[r] = 0ull;
    }
    sim->ring_cursor = 0u;
    sim->last_sensor = zero_sen;

    if (quant) {
        if (!sim->has_custom_engram) {
            concrete_engram_init_default(cfg->preset, sim->mats, &sim->engram_bank);
        }
        if (sim->bricks_buf.map != nullptr) {
            memset(sim->bricks_buf.map, 0, (size_t)sim->brick_count * sizeof(ConcreteMlaBrickGpu));
        }
        rc |= da_buffer_write(&sim->engram_buf, 0u, sim->engram_bank.entries, sizeof(sim->engram_bank.entries));
        ConcreteDeepSeekUniformsGpu ds_u = {0};
        fill_ds_uniforms(sim, cfg, 0u, &ds_u);
        rc |= da_buffer_write(&sim->ds_uniforms_buf, 0u, &ds_u, sizeof(ds_u));
    }

    concrete_meso_free(&meso);
    return rc;
}

int concrete_gpu_sim_init_ex(VulkanContext *vk, ConcreteGpuSim *sim,
                             const ConcreteSimInitCfg *init_cfg,
                             ConcreteConfig *cfg) {
    if (vk == nullptr || sim == nullptr || init_cfg == nullptr || cfg == nullptr) {
        return -1;
    }
    if (init_cfg->grid_n < CONCRETE_MIN_GRID_N || init_cfg->grid_n > CONCRETE_MAX_GRID_N) {
        fprintf(stderr, "[Concrete] invalid grid_n=%u (expected %u..%u)\n",
                init_cfg->grid_n, CONCRETE_MIN_GRID_N, CONCRETE_MAX_GRID_N);
        return -1;
    }

    *sim = (ConcreteGpuSim){
        .vk             = vk,
        .solver         = init_cfg->solver,
        .grid_n         = init_cfg->grid_n,
        .brick_nx       = (init_cfg->grid_n + 1u) / 2u,
        .ablation_flags = init_cfg->ablation_flags,
        .quiet          = init_cfg->quiet,
    };
    sim->brick_count = sim->brick_nx * sim->brick_nx * sim->brick_nx;

    if (init_cfg->engram_path != nullptr && init_cfg->engram_path[0] != '\0') {
        if (concrete_engram_load_file(init_cfg->engram_path, &sim->engram_bank) != 0) {
            return -1;
        }
        sim->has_custom_engram = true;
    }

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

    VkPushConstantRange ds_pr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset     = 0u,
        .size       = sizeof(ConcreteDsPush),
    };
    VkPipelineLayoutCreateInfo ds_lci = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1u,
        .pPushConstantRanges    = &ds_pr,
    };
    if (vkCreatePipelineLayout(vk->device, &ds_lci, nullptr, &sim->ds_layout) != VK_SUCCESS) {
        concrete_gpu_sim_shutdown(sim);
        return -1;
    }

    VulkanComputePipeEx d_int = {
        .spv = k_pd_int_spv, .spv_bytes = sizeof k_pd_int_spv,
        .layout = sim->layout, .require_full_subgroups = true,
    };
    sim->pipe_integrate = vulkan_compute_pipeline_ex(vk, &d_int);
    if (sim->pipe_integrate == VK_NULL_HANDLE) {
        concrete_gpu_sim_shutdown(sim);
        return -1;
    }

    if (sim->solver == CONCRETE_SOLVER_EXACT) {
        VulkanComputePipeEx d_dil = {
            .spv = k_pd_dil_spv, .spv_bytes = sizeof k_pd_dil_spv,
            .layout = sim->layout, .require_full_subgroups = true,
        };
        VulkanComputePipeEx d_frc = {
            .spv = k_pd_frc_spv, .spv_bytes = sizeof k_pd_frc_spv,
            .layout = sim->layout, .require_full_subgroups = true,
        };
        sim->pipe_dilatation = vulkan_compute_pipeline_ex(vk, &d_dil);
        sim->pipe_force      = vulkan_compute_pipeline_ex(vk, &d_frc);
        if (sim->pipe_dilatation == VK_NULL_HANDLE || sim->pipe_force == VK_NULL_HANDLE) {
            concrete_gpu_sim_shutdown(sim);
            return -1;
        }
    } else if (sim->solver == CONCRETE_SOLVER_MLA_QUANT) {
        VulkanComputePipeEx d_mdil = {
            .spv = k_pd_mla_dil_spv, .spv_bytes = sizeof k_pd_mla_dil_spv,
            .layout = sim->ds_layout, .require_full_subgroups = true,
        };
        VulkanComputePipeEx d_mfrc = {
            .spv = k_pd_mla_frc_spv, .spv_bytes = sizeof k_pd_mla_frc_spv,
            .layout = sim->ds_layout, .require_full_subgroups = true,
        };
        sim->pipe_mla_dil = vulkan_compute_pipeline_ex(vk, &d_mdil);
        sim->pipe_mla_frc = vulkan_compute_pipeline_ex(vk, &d_mfrc);
        if (sim->pipe_mla_dil == VK_NULL_HANDLE || sim->pipe_mla_frc == VK_NULL_HANDLE) {
            concrete_gpu_sim_shutdown(sim);
            return -1;
        }
    } else {
        VulkanComputePipeEx d_ncmp = {
            .spv = k_pd_nsa_cmp_spv, .spv_bytes = sizeof k_pd_nsa_cmp_spv,
            .layout = sim->ds_layout, .require_full_subgroups = false,
        };
        VulkanComputePipeEx d_ndil = {
            .spv = k_pd_nsa_dil_spv, .spv_bytes = sizeof k_pd_nsa_dil_spv,
            .layout = sim->ds_layout, .require_full_subgroups = true,
        };
        VulkanComputePipeEx d_nfrc = {
            .spv = k_pd_nsa_frc_spv, .spv_bytes = sizeof k_pd_nsa_frc_spv,
            .layout = sim->ds_layout, .require_full_subgroups = true,
        };
        sim->pipe_nsa_cmp = vulkan_compute_pipeline_ex(vk, &d_ncmp);
        sim->pipe_nsa_dil = vulkan_compute_pipeline_ex(vk, &d_ndil);
        sim->pipe_nsa_frc = vulkan_compute_pipeline_ex(vk, &d_nfrc);
        if (sim->pipe_nsa_cmp == VK_NULL_HANDLE ||
            sim->pipe_nsa_dil == VK_NULL_HANDLE ||
            sim->pipe_nsa_frc == VK_NULL_HANDLE) {
            concrete_gpu_sim_shutdown(sim);
            return -1;
        }
    }

    const uint32_t total_pts = sim->grid_n * sim->grid_n * sim->grid_n;
    const bool quant         = (sim->solver != CONCRETE_SOLVER_EXACT);
    const VkDeviceSize p_bytes  = (VkDeviceSize)total_pts * sizeof(ConcreteParticleGpu);
    const VkDeviceSize f_bytes  = (VkDeviceSize)total_pts * sizeof(ConcreteFieldGpu);
    const VkDeviceSize b_bytes  = quant
        ? ((VkDeviceSize)total_pts * CONCRETE_MLA_NEIGHBORS * sizeof(ConcreteBondMlaGpu))
        : ((VkDeviceSize)total_pts * CONCRETE_MAX_NEIGHBORS * sizeof(ConcreteBondGpu));
    const VkDeviceSize m_bytes  = (VkDeviceSize)PHASE_COUNT * sizeof(ConcreteMatGpu);
    const VkDeviceSize s_bytes  = sizeof(ConcreteSensorGpu);
    const VkDeviceSize sr_bytes = (VkDeviceSize)CONCRETE_SENSOR_RING * sizeof(ConcreteSensorGpu);
    const VkDeviceSize h_bytes  = (VkDeviceSize)CONCRETE_HISTORY_LEN * sizeof(ConcreteHistSample);
    const VkDeviceSize g_bytes  = (VkDeviceSize)total_pts * sizeof(uint32_t);

    sim->bond_vram_bytes  = (size_t)b_bytes;
    sim->total_vram_bytes = 0u;

    if (alloc_buf(sim, p_bytes,  true, &sim->particles_buf)   != 0 ||
        alloc_buf(sim, f_bytes,  true, &sim->fields_buf)      != 0 ||
        alloc_buf(sim, b_bytes,  true, &sim->bonds_buf)       != 0 ||
        alloc_buf(sim, m_bytes,  true, &sim->mats_buf)        != 0 ||
        alloc_buf(sim, s_bytes,  true, &sim->sensor_buf)      != 0 ||
        alloc_buf(sim, sr_bytes, true, &sim->sensor_ring_buf) != 0 ||
        alloc_buf(sim, h_bytes,  true, &sim->hist_buf)        != 0 ||
        alloc_buf(sim, g_bytes,  true, &sim->gmask_buf)       != 0 ||
        alloc_buf(sim, (VkDeviceSize)total_pts * 4u * sizeof(float), true, &sim->disp_buf) != 0) {
        concrete_gpu_sim_shutdown(sim);
        return -1;
    }

    if (quant) {
        const VkDeviceSize br_bytes = (VkDeviceSize)sim->brick_count * sizeof(ConcreteMlaBrickGpu);
        const VkDeviceSize en_bytes = (VkDeviceSize)CONCRETE_ENGRAM_TOTAL * sizeof(ConcreteEngramEntryGpu);
        const VkDeviceSize du_bytes = sizeof(ConcreteDeepSeekUniformsGpu);
        if (alloc_buf(sim, br_bytes, true, &sim->bricks_buf)      != 0 ||
            alloc_buf(sim, en_bytes, true, &sim->engram_buf)      != 0 ||
            alloc_buf(sim, du_bytes, true, &sim->ds_uniforms_buf) != 0) {
            concrete_gpu_sim_shutdown(sim);
            return -1;
        }
    }

    if (upload_mesostructure(sim, cfg, init_cfg->seed) != 0) {
        concrete_gpu_sim_shutdown(sim);
        return -1;
    }

    sim->ready = true;
    if (!sim->quiet) {
        printf("[Concrete/%s] 20cm 3-Phase Cube (%u^3=%u pts, %u gravel stones=%.1f%%, sand=%.1f%%, cement=%.1f%%), %u bonds (%u ITZ), bond_vram=%.2f MiB, dt=%.3f us\n",
               concrete_solver_name(sim->solver), sim->grid_n, sim->particle_count,
               sim->gravel_stone_count, sim->gravel_frac * 100.0f,
               sim->sand_frac * 100.0f, sim->cement_frac * 100.0f,
               sim->total_bonds, sim->itz_bond_count,
               (double)sim->bond_vram_bytes / (1024.0 * 1024.0), cfg->dt_s * 1.0e6f);
        fflush(stdout);
    }
    return 0;
}

int concrete_gpu_sim_init(VulkanContext *vk, ConcreteGpuSim *sim,
                          ConcreteConfig *cfg, uint32_t seed) {
    if (cfg == nullptr) return -1;
    ConcreteSimInitCfg ic = {
        .preset             = cfg->preset,
        .load_mode          = cfg->load_mode,
        .vis_mode           = cfg->vis_mode,
        .solver             = cfg->solver,
        .grid_n             = (cfg->grid_n >= CONCRETE_MIN_GRID_N) ? cfg->grid_n : CONCRETE_GRID_N,
        .ablation_flags     = cfg->ablation_flags,
        .seed               = seed,
        .substeps_per_frame = cfg->substeps_per_frame,
        .quiet              = false,
    };
    return concrete_gpu_sim_init_ex(vk, sim, &ic, cfg);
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
        da_buffer_destroy(vk, &sim->bricks_buf);
        da_buffer_destroy(vk, &sim->engram_buf);
        da_buffer_destroy(vk, &sim->ds_uniforms_buf);
        da_buffer_destroy(vk, &sim->disp_buf);
        if (sim->pipe_dilatation != VK_NULL_HANDLE) vulkan_pipe_release(vk, sim->pipe_dilatation);
        if (sim->pipe_force      != VK_NULL_HANDLE) vulkan_pipe_release(vk, sim->pipe_force);
        if (sim->pipe_integrate  != VK_NULL_HANDLE) vulkan_pipe_release(vk, sim->pipe_integrate);
        if (sim->pipe_mla_dil    != VK_NULL_HANDLE) vulkan_pipe_release(vk, sim->pipe_mla_dil);
        if (sim->pipe_mla_frc    != VK_NULL_HANDLE) vulkan_pipe_release(vk, sim->pipe_mla_frc);
        if (sim->pipe_nsa_cmp    != VK_NULL_HANDLE) vulkan_pipe_release(vk, sim->pipe_nsa_cmp);
        if (sim->pipe_nsa_dil    != VK_NULL_HANDLE) vulkan_pipe_release(vk, sim->pipe_nsa_dil);
        if (sim->pipe_nsa_frc    != VK_NULL_HANDLE) vulkan_pipe_release(vk, sim->pipe_nsa_frc);
        if (sim->layout          != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, sim->layout, nullptr);
        if (sim->ds_layout       != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, sim->ds_layout, nullptr);
    }
    *sim = (ConcreteGpuSim){0};
}

int concrete_gpu_sim_reset(ConcreteGpuSim *sim, ConcreteConfig *cfg, uint32_t seed) {
    if (sim == nullptr || !sim->ready || sim->vk == nullptr) {
        return -1;
    }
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
    {
        float m_p_cem = sim->mats[PHASE_CEMENT].density * sim->particle_vol;
        float k_cfl   = m_p_cem * (0.08f / fmaxf(cfg->dt_s * cfg->dt_s, 1.0e-18f));
        float k_mat   = sim->mats[PHASE_CEMENT].bulk_K * sim->spacing_m;
        cfg->anvil_stiffness = fminf(k_mat, k_cfl);
    }
    (void)da_buffer_write(&sim->mats_buf, 0u, sim->mats, (VkDeviceSize)PHASE_COUNT * sizeof(ConcreteMatGpu));
    if (sim->solver != CONCRETE_SOLVER_EXACT) {
        if (!sim->has_custom_engram) {
            concrete_engram_init_default(cfg->preset, sim->mats, &sim->engram_bank);
            (void)da_buffer_write(&sim->engram_buf, 0u, sim->engram_bank.entries, sizeof(sim->engram_bank.entries));
        }
        ConcreteDeepSeekUniformsGpu ds_u = {0};
        fill_ds_uniforms(sim, cfg, 0u, &ds_u);
        (void)da_buffer_write(&sim->ds_uniforms_buf, 0u, &ds_u, sizeof(ds_u));
    }
}

static void record_substep_compute(ConcreteGpuSim *sim, VkCommandBuffer cmd,
                                   const PdPush *push, bool rec_hist, bool run_nsa_cmp) {
    const uint32_t wg_x = (sim->particle_count + 63u) / 64u;
    const uint32_t wg_b = (sim->brick_count    + 63u) / 64u;

    if (sim->solver == CONCRETE_SOLVER_EXACT) {
        PdPush p = *push;
        p.record_hist = rec_hist ? 1u : 0u;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_dilatation);
        vkCmdPushConstants(cmd, sim->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof p, &p);
        vkCmdDispatch(cmd, wg_x, 1u, 1u);
        cmd_compute_barrier(cmd,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_force);
        vkCmdPushConstants(cmd, sim->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof p, &p);
        vkCmdDispatch(cmd, wg_x, 1u, 1u);
        cmd_compute_barrier(cmd,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    } else if (sim->solver == CONCRETE_SOLVER_MLA_QUANT) {
        ConcreteDsPush dp = {
            .uniforms_bda = sim->ds_uniforms_buf.address,
            .pass_arg0    = 0u,
            .record_hist  = rec_hist ? 1u : 0u,
        };
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_mla_dil);
        vkCmdPushConstants(cmd, sim->ds_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof dp, &dp);
        vkCmdDispatch(cmd, wg_x, 1u, 1u);
        cmd_compute_barrier(cmd,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_mla_frc);
        vkCmdPushConstants(cmd, sim->ds_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof dp, &dp);
        vkCmdDispatch(cmd, wg_x, 1u, 1u);
        cmd_compute_barrier(cmd,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    } else {
        ConcreteDsPush dp = {
            .uniforms_bda = sim->ds_uniforms_buf.address,
            .pass_arg0    = 0u,
            .record_hist  = rec_hist ? 1u : 0u,
        };
        // NSA cmp + 4-head Physics Engram + Lightning Indexer pass 0 & 1 (refresh every 4 substeps)
        if (run_nsa_cmp) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_nsa_cmp);
            vkCmdPushConstants(cmd, sim->ds_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof dp, &dp);
            vkCmdDispatch(cmd, wg_b, 1u, 1u);
            cmd_compute_barrier(cmd,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

            // NSA win smoothing + 3x3x3 symmetric halo pass 1
            dp.pass_arg0 = 1u;
            vkCmdPushConstants(cmd, sim->ds_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof dp, &dp);
            vkCmdDispatch(cmd, wg_b, 1u, 1u);
            cmd_compute_barrier(cmd,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        }

        // NSA symmetric win+slc dilatation
        dp.pass_arg0 = 0u;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_nsa_dil);
        vkCmdPushConstants(cmd, sim->ds_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof dp, &dp);
        vkCmdDispatch(cmd, wg_x, 1u, 1u);
        cmd_compute_barrier(cmd,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

        // NSA symmetric win+slc dual force
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_nsa_frc);
        vkCmdPushConstants(cmd, sim->ds_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof dp, &dp);
        vkCmdDispatch(cmd, wg_x, 1u, 1u);
        cmd_compute_barrier(cmd,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    }

    PdPush p_int = *push;
    p_int.record_hist = rec_hist ? 1u : 0u;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_integrate);
    vkCmdPushConstants(cmd, sim->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof p_int, &p_int);
    vkCmdDispatch(cmd, wg_x, 1u, 1u);
    cmd_compute_barrier(cmd,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);
}

static PdPush make_pd_push(const ConcreteGpuSim *sim, const ConcreteConfig *cfg) {
    uint32_t top_w_bits = 0u;
    memcpy(&top_w_bits, &sim->top_weight_sum, sizeof top_w_bits);
    return (PdPush){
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
        .pad_push0       = top_w_bits,
        .disp_bda        = sim->disp_buf.address,
    };
}

static void upload_ds_uniforms_cmd(const ConcreteGpuSim *sim, VkCommandBuffer cmd,
                                   const ConcreteConfig *cfg) {
    if (sim->solver == CONCRETE_SOLVER_EXACT || sim->ds_uniforms_buf.buffer == VK_NULL_HANDLE) {
        return;
    }
    ConcreteDeepSeekUniformsGpu ds_u = {0};
    fill_ds_uniforms(sim, cfg, 0u, &ds_u);
    cmd_compute_barrier(cmd,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                        VK_ACCESS_2_TRANSFER_WRITE_BIT);
    vkCmdUpdateBuffer(cmd, sim->ds_uniforms_buf.buffer, sim->ds_uniforms_buf.offset, sizeof ds_u, &ds_u);
    cmd_compute_barrier(cmd,
                        VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                        VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
}

void concrete_gpu_sim_record(ConcreteGpuSim *sim, VkCommandBuffer cmd,
                             const ConcreteConfig *cfg, uint32_t substeps,
                             VkSemaphore acquire, uint64_t signal_point) {
    if (sim == nullptr || !sim->ready || cfg == nullptr) {
        return;
    }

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

    upload_ds_uniforms_cmd(sim, cmd, cfg);

    PdPush push = make_pd_push(sim, cfg);
    for (uint32_t s = 0u; s < substeps; ++s) {
        record_substep_compute(sim, cmd, &push, ((s & 1u) == 0u), ((s & 7u) == 0u));
    }

    uint32_t slot = sim->ring_cursor % CONCRETE_SENSOR_RING;
    sim->ring_cursor++;
    sim->ring_points[slot] = signal_point;

    VkBufferCopy copy_reg = {
        .srcOffset = sim->sensor_buf.offset,
        .dstOffset = sim->sensor_ring_buf.offset + (VkDeviceSize)slot * sizeof(ConcreteSensorGpu),
        .size      = sizeof(ConcreteSensorGpu),
    };
    vkCmdCopyBuffer(cmd, sim->sensor_buf.buffer, sim->sensor_ring_buf.buffer, 1u, &copy_reg);

    cmd_compute_barrier(cmd,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_HOST_READ_BIT);
}

static int run_concrete_substeps_timed(ConcreteGpuSim *sim, const ConcreteConfig *cfg,
                                       uint64_t total_substeps, double *out_gpu_ms,
                                       double *out_peak_stress_pa) {
    VulkanContext *vk = sim->vk;
    bool use_ts = (vk->device_info.graphics_ts_valid_bits > 0u && vk->device_info.limits.timestampPeriod > 0.0f);
    VkQueryPool qp = VK_NULL_HANDLE;
    if (use_ts) {
        VkQueryPoolCreateInfo qci = {
            .sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType  = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = 2u,
        };
        if (vkCreateQueryPool(vk->device, &qci, nullptr, &qp) != VK_SUCCESS) {
            qp = VK_NULL_HANDLE;
            use_ts = false;
        }
    }

    VkCommandBufferAllocateInfo cbai = {
        .sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool        = vk->cmd_pool,
        .level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1u,
    };
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkAllocateCommandBuffers(vk->device, &cbai, &cmd) != VK_SUCCESS ||
        vkCreateFence(vk->device, &fci, nullptr, &fence) != VK_SUCCESS) {
        if (fence != VK_NULL_HANDLE) vkDestroyFence(vk->device, fence, nullptr);
        if (cmd   != VK_NULL_HANDLE) vkFreeCommandBuffers(vk->device, vk->cmd_pool, 1u, &cmd);
        if (qp    != VK_NULL_HANDLE) vkDestroyQueryPool(vk->device, qp, nullptr);
        return -1;
    }

    const uint32_t max_chunk = (sim->grid_n >= 48u) ? 4u : ((sim->grid_n >= 32u) ? 8u : 16u);
    PdPush push = make_pd_push(sim, cfg);

    if (sim->solver != CONCRETE_SOLVER_EXACT && sim->ds_uniforms_buf.map != nullptr) {
        ConcreteDeepSeekUniformsGpu ds_u = {0};
        fill_ds_uniforms(sim, cfg, 0u, &ds_u);
        memcpy(sim->ds_uniforms_buf.map, &ds_u, sizeof(ds_u));
    }

    struct timespec ts_start = {0}, ts_end = {0};
    clock_gettime(CLOCK_MONOTONIC, &ts_start);

    double   gpu_total_ns = 0.0;
    double   peak_pa      = 0.0;
    uint64_t done         = 0u;

    while (done < total_substeps) {
        uint64_t rem   = total_substeps - done;
        uint32_t batch = (rem > (uint64_t)max_chunk) ? max_chunk : (uint32_t)rem;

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

        for (uint32_t s = 0u; s < batch; ++s) {
            uint64_t idx = done + s;
            record_substep_compute(sim, cmd, &push, ((idx & 1u) == 0u), ((idx & 7u) == 0u));
        }
        done += batch;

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

        const ConcreteSensorGpu *sen = (const ConcreteSensorGpu *)sim->sensor_buf.map;
        if (sen != nullptr) {
            double p_kpa = (double)sen->max_pressure_kpa_u * 1000.0;
            double top_p = fabs((double)sen->top_force_n_i) / (double)k_concrete_area_m2;
            double bot_p = fabs((double)sen->bot_force_n_i) / (double)k_concrete_area_m2;
            if (p_kpa > peak_pa) peak_pa = p_kpa;
            if (top_p > peak_pa) peak_pa = top_p;
            if (bot_p > peak_pa) peak_pa = bot_p;
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &ts_end);
    double wall_ms = ((double)(ts_end.tv_sec - ts_start.tv_sec) * 1.0e3) +
                     ((double)(ts_end.tv_nsec - ts_start.tv_nsec) * 1.0e-6);
    if (gpu_total_ns <= 0.0) gpu_total_ns = fmax(wall_ms, 1.0e-6) * 1.0e6;

    *out_gpu_ms         = gpu_total_ns * 1.0e-6;
    *out_peak_stress_pa = peak_pa;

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

int concrete_gpu_sim_bench_run(ConcreteGpuSim *sim, const ConcreteConfig *cfg,
                               uint32_t bench_steps, bool measure_l2,
                               ConcreteBenchResult *out_res) {
    if (sim == nullptr || !sim->ready || cfg == nullptr || out_res == nullptr) {
        return -1;
    }
    memset(out_res, 0, sizeof(*out_res));
    out_res->grid_n           = sim->grid_n;
    out_res->bond_vram_bytes  = sim->bond_vram_bytes;
    out_res->total_vram_bytes = sim->total_vram_bytes;

    if (bench_steps == 0u) {
        return 0;
    }

    const uint32_t substeps_per_step = (cfg->substeps_per_frame > 0u) ? cfg->substeps_per_frame : 8u;

    // Non-mutating DVFS warmup (8 substeps, then reset clean before timed run)
    if (sim->grid_n <= 32u) {
        double warm_ms = 0.0, warm_pk = 0.0;
        if (run_concrete_substeps_timed(sim, cfg, 8u, &warm_ms, &warm_pk) != 0) {
            return -1;
        }
        ConcreteConfig tmp_cfg = *cfg;
        if (concrete_gpu_sim_reset(sim, &tmp_cfg, sim->seed) != 0) {
            return -1;
        }
    }

    const uint64_t total_substeps = (uint64_t)bench_steps * (uint64_t)substeps_per_step;
    double gpu_total_ms = 0.0, peak_pa = 0.0;
    if (run_concrete_substeps_timed(sim, cfg, total_substeps, &gpu_total_ms, &peak_pa) != 0) {
        return -1;
    }

    const ConcreteSensorGpu   *sen    = (const ConcreteSensorGpu   *)sim->sensor_buf.map;
    const ConcreteParticleGpu *parts  = (const ConcreteParticleGpu *)sim->particles_buf.map;
    const ConcreteFieldGpu    *fields = (const ConcreteFieldGpu    *)sim->fields_buf.map;

    double arrival_us = 0.0;
    double crack_frac = 0.0;
    if (sen != nullptr) {
        if (sen->arrival_step_u > 0u) {
            arrival_us = (double)sen->arrival_step_u * (double)cfg->dt_s * 1.0e6;
        }
        if (sim->total_bonds > 0u) {
            crack_frac = (double)sen->broken_bonds_u / (double)sim->total_bonds;
            if (crack_frac < 0.0) crack_frac = 0.0;
            if (crack_frac > 1.0) crack_frac = 1.0;
        }
    }

    double f_sum_x = 0.0, f_sum_y = 0.0, f_sum_z = 0.0, f_abs_sum = 0.0;
    if (fields != nullptr) {
        for (uint32_t i = 0u; i < sim->particle_count; ++i) {
            double p = (double)fields[i].pressure_pa;
            if (p > peak_pa) peak_pa = p;
            double fx = (double)fields[i].force[0];
            double fy = (double)fields[i].force[1];
            double fz = (double)fields[i].force[2];
            f_sum_x   += fx;
            f_sum_y   += fy;
            f_sum_z   += fz;
            f_abs_sum += sqrt(fx * fx + fy * fy + fz * fz);
        }
    }
    double f_res_mag = sqrt(f_sum_x * f_sum_x + f_sum_y * f_sum_y + f_sum_z * f_sum_z);
    double n3_res    = (f_abs_sum > 1.0e-6) ? (f_res_mag / f_abs_sum) : 0.0;

    double promoted_frac = (sim->solver == CONCRETE_SOLVER_EXACT || sim->solver == CONCRETE_SOLVER_MLA_QUANT) ? 1.0 : 0.0;
    if (sim->solver == CONCRETE_SOLVER_ENGRAM_NSA && sim->bricks_buf.map != nullptr && sim->brick_count > 0u) {
        const ConcreteMlaBrickGpu *bricks = (const ConcreteMlaBrickGpu *)sim->bricks_buf.map;
        uint32_t p_cnt = 0u;
        for (uint32_t b = 0u; b < sim->brick_count; ++b) {
            if ((bricks[b].flags_meta & 1u) != 0u) p_cnt++;
        }
        promoted_frac = (double)p_cnt / (double)sim->brick_count;
    }

    // Untimed shadow exact reference pass for L2 displacement & stress error (grid_n <= 32)
    double l2_disp = 0.0, l2_stress = 0.0;
    if (measure_l2 && sim->solver != CONCRETE_SOLVER_EXACT && sim->grid_n <= 32u &&
        parts != nullptr && fields != nullptr) {
        ConcreteConfig ref_cfg = *cfg;
        ref_cfg.solver         = CONCRETE_SOLVER_EXACT;
        ref_cfg.ablation_flags = 0u;
        ConcreteSimInitCfg ric = {
            .preset             = cfg->preset,
            .load_mode          = cfg->load_mode,
            .vis_mode           = cfg->vis_mode,
            .solver             = CONCRETE_SOLVER_EXACT,
            .grid_n             = sim->grid_n,
            .ablation_flags     = 0u,
            .seed               = sim->seed,
            .substeps_per_frame = substeps_per_step,
            .quiet              = true,
        };
        ConcreteGpuSim ref_sim = {0};
        if (concrete_gpu_sim_init_ex(sim->vk, &ref_sim, &ric, &ref_cfg) == 0) {
            double ref_ms = 0.0, ref_pk = 0.0;
            if (run_concrete_substeps_timed(&ref_sim, &ref_cfg, total_substeps, &ref_ms, &ref_pk) == 0) {
                const ConcreteParticleGpu *rparts  = (const ConcreteParticleGpu *)ref_sim.particles_buf.map;
                const ConcreteFieldGpu    *rfields = (const ConcreteFieldGpu    *)ref_sim.fields_buf.map;
                const float *cdisp = (const float *)sim->disp_buf.map;
                const float *rdisp = (const float *)ref_sim.disp_buf.map;
                if (rparts != nullptr && rfields != nullptr) {
                    double d_err2 = 0.0, d_ref2 = 0.0;
                    double s_err2 = 0.0, s_ref2 = 0.0;
                    for (uint32_t i = 0u; i < sim->particle_count; ++i) {
                        double ucx = cdisp ? (double)cdisp[i * 4u + 0u] : ((double)parts[i].pos[0]  - (double)parts[i].rest_pos[0]);
                        double ucy = cdisp ? (double)cdisp[i * 4u + 1u] : ((double)parts[i].pos[1]  - (double)parts[i].rest_pos[1]);
                        double ucz = cdisp ? (double)cdisp[i * 4u + 2u] : ((double)parts[i].pos[2]  - (double)parts[i].rest_pos[2]);
                        double urx = rdisp ? (double)rdisp[i * 4u + 0u] : ((double)rparts[i].pos[0] - (double)rparts[i].rest_pos[0]);
                        double ury = rdisp ? (double)rdisp[i * 4u + 1u] : ((double)rparts[i].pos[1] - (double)rparts[i].rest_pos[1]);
                        double urz = rdisp ? (double)rdisp[i * 4u + 2u] : ((double)rparts[i].pos[2] - (double)rparts[i].rest_pos[2]);
                        double dx = ucx - urx, dy = ucy - ury, dz = ucz - urz;
                        d_err2 += dx * dx + dy * dy + dz * dz;
                        d_ref2 += urx * urx + ury * ury + urz * urz;

                        double dp = (double)fields[i].pressure_pa - (double)rfields[i].pressure_pa;
                        double rp = (double)rfields[i].pressure_pa;
                        s_err2 += dp * dp;
                        s_ref2 += rp * rp;
                    }
                    l2_disp   = sqrt(d_err2 / fmax(d_ref2, 1.0e-18));
                    l2_stress = sqrt(s_err2 / fmax(s_ref2, 1.0e-6));
                }
            }
            concrete_gpu_sim_shutdown(&ref_sim);
        }
    }

    out_res->gpu_ms_step       = gpu_total_ms / (double)bench_steps;
    out_res->p_wave_arrival_us = arrival_us;
    out_res->peak_stress_pa    = peak_pa;
    out_res->crack_frac        = crack_frac;
    out_res->l2_disp_error     = l2_disp;
    out_res->l2_stress_error   = l2_stress;
    out_res->promoted_frac     = promoted_frac;
    out_res->newton3_residual  = n3_res;
    return 0;
}
