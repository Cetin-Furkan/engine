#include "gpu/pbf_sim.h"
#include "hw_config.h"
#include "vulkan/pipe.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

alignas(uint32_t) static const unsigned char k_predict_spv[] = {
#embed "pbf_predict_hash.comp.spv"
};
alignas(uint32_t) static const unsigned char k_scatter_spv[] = {
#embed "pbf_scatter.comp.spv"
};
alignas(uint32_t) static const unsigned char k_lambda_spv[] = {
#embed "pbf_lambda.comp.spv"
};
alignas(uint32_t) static const unsigned char k_delta_spv[] = {
#embed "pbf_delta.comp.spv"
};
alignas(uint32_t) static const unsigned char k_finish_spv[] = {
#embed "pbf_finish.comp.spv"
};

static_assert(sizeof k_predict_spv % 4u == 0u, "predict spv align");
static_assert(sizeof k_scatter_spv % 4u == 0u, "scatter spv align");
static_assert(sizeof k_lambda_spv  % 4u == 0u, "lambda spv align");
static_assert(sizeof k_delta_spv   % 4u == 0u, "delta spv align");
static_assert(sizeof k_finish_spv  % 4u == 0u, "finish spv align");

static inline uint32_t pcg_u32(uint32_t *state) {
    uint32_t old = *state;
    *state = old * 747796405u + 2891336453u;
    uint32_t word = ((old >> ((old >> 28u) + 4u)) ^ old) * 277803737u;
    return (word >> 22u) ^ word;
}

static inline float pcg_f01(uint32_t *state) {
    return (float)(pcg_u32(state) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static VkPipeline make_pbf_pipe(const VulkanContext *vk, const void *spv,
                                size_t bytes, VkPipelineLayout layout) {
    const VulkanComputePipeEx desc = {
        .spv                    = spv,
        .spv_bytes              = bytes,
        .layout                 = layout,
        .required_subgroup_size = (ENG_HW_PREFERRED_SUBGROUP_SIZE > 0u) ? ENG_HW_PREFERRED_SUBGROUP_SIZE : 0u,
        .require_full_subgroups = (ENG_HW_PREFERRED_SUBGROUP_SIZE > 0u),
    };
    return vulkan_compute_pipeline_ex(vk, &desc);
}

static void write_params(PbfSim *sim, float substep_dt) {
    if (sim->params_buf.map == nullptr) {
        return;
    }
    const float h = sim->h;
    const float pi = 3.14159265358979323846f;
    const float poly6_k = 315.0f / (64.0f * pi * powf(h, 9.0f));
    const float spiky_k = -45.0f / (pi * powf(h, 6.0f));
    // Calibrate rest density from expected 3D particle spacing so pressure starts near neutral
    const float dq      = 0.22f * h;
    const float d_dq    = h * h - dq * dq;
    const float w_dq    = poly6_k * d_dq * d_dq * d_dq;
    const float inv_w_dq = (w_dq > 1.0e-6f) ? (1.0f / w_dq) : 1.0f;

    // Rest density scaled so ~14-18 neighbors within radius h yields rho/rho0 ~ 1.0
    const float rest_dens = 12.0f / (h * h * h);

    PbfParams p = {
        .tank_min_h   = { sim->tank_min[0], sim->tank_min[1], sim->tank_min[2], h },
        .tank_max_dt  = { sim->tank_max[0], sim->tank_max[1], sim->tank_max[2], substep_dt },
        .sph_k        = { poly6_k, spiky_k, rest_dens, 600.0f },
        .scorr_k      = { 0.0012f, inv_w_dq, 0.025f, 0.35f },
        .wave_piston  = { sim->piston_x, sim->piston_vx, sim->sim_time_s, sim->wave_on ? 1.0f : 0.0f },
        .obstacle     = { sim->obstacle_pos[0], sim->obstacle_pos[1], sim->obstacle_pos[2],
                          sim->obstacle_on ? sim->obstacle_rad : 0.0f },
        .obstacle_vel = { sim->obstacle_vel[0], sim->obstacle_vel[1], sim->obstacle_vel[2], -9.81f },
        .grid_dim_n   = { sim->grid_dim[0], sim->grid_dim[1], sim->grid_dim[2], sim->particle_count },
    };
    memcpy(sim->params_buf.map, &p, sizeof p);
}

void pbf_sim_reset(VulkanContext *vk, PbfSim *sim, FluidPreset preset) {
    if (sim == nullptr || !sim->ready || sim->particles_buf.map == nullptr) {
        return;
    }
    if (vk != nullptr && vk->device != VK_NULL_HANDLE) {
        (void)vkDeviceWaitIdle(vk->device);
    }

    sim->preset     = preset;
    sim->sim_time_s = 0.0f;
    sim->step_index = 0u;
    sim->piston_x   = sim->tank_min[0];
    sim->piston_vx  = 0.0f;
    sim->wave_on    = (preset == FLUID_PRESET_WAVE_TANK);
    sim->obstacle_on = (preset == FLUID_PRESET_SPHERE_PLUNGE);
    sim->obstacle_rad = 0.34f;
    sim->obstacle_pos[0] = 0.0f;
    sim->obstacle_pos[1] = (preset == FLUID_PRESET_SPHERE_PLUNGE) ? 1.72f : 0.55f;
    sim->obstacle_pos[2] = 0.0f;
    sim->obstacle_vel[0] = 0.0f;
    sim->obstacle_vel[1] = 0.0f;
    sim->obstacle_vel[2] = 0.0f;

    PbfParticle *pts = (PbfParticle *)sim->particles_buf.map;
    const uint32_t n = sim->particle_count;
    const float spacing = sim->h * 0.54f;
    uint32_t rng = 0x51A7F10Du ^ ((uint32_t)preset * 0x9E3779B9u);

    uint32_t placed = 0u;
    if (preset == FLUID_PRESET_DAM_BREAK) {
        // Classic tall left-side dam-break column
        const float x0 = sim->tank_min[0] + 0.06f;
        const float y0 = sim->tank_min[1] + 0.06f;
        const float z0 = sim->tank_min[2] + 0.06f;
        const uint32_t nx = (uint32_t)fmaxf(1.0f, floorf(1.38f / spacing));
        const uint32_t nz = (uint32_t)fmaxf(1.0f, floorf((sim->tank_max[2] - sim->tank_min[2] - 0.12f) / spacing));
        for (uint32_t iy = 0u; placed < n; ++iy) {
            for (uint32_t iz = 0u; iz < nz && placed < n; ++iz) {
                for (uint32_t ix = 0u; ix < nx && placed < n; ++ix) {
                    float jx = (pcg_f01(&rng) - 0.5f) * spacing * 0.14f;
                    float jy = (pcg_f01(&rng) - 0.5f) * spacing * 0.14f;
                    float jz = (pcg_f01(&rng) - 0.5f) * spacing * 0.14f;
                    float px = fminf(x0 + (float)ix * spacing + jx, sim->tank_max[0] - 0.05f);
                    float py = fminf(y0 + (float)iy * spacing + jy, sim->tank_max[1] - 0.05f);
                    float pz = fminf(z0 + (float)iz * spacing + jz, sim->tank_max[2] - 0.05f);
                    pts[placed] = (PbfParticle){
                        .pos_dens  = { px, py, pz, 1.0f },
                        .pred_lam  = { px, py, pz, 0.0f },
                        .vel_foam  = { 0.0f, 0.0f, 0.0f, 0.0f },
                        .vort_misc = { 0.0f, 0.0f, 0.0f, (float)placed },
                    };
                    placed++;
                }
            }
        }
    } else if (preset == FLUID_PRESET_DOUBLE_SPLASH) {
        // Twin opposing water towers rushing toward the center to form a crown splash
        const float y0 = sim->tank_min[1] + 0.06f;
        const float z0 = sim->tank_min[2] + 0.08f;
        const uint32_t half_n = n / 2u;
        const uint32_t nx = (uint32_t)fmaxf(1.0f, floorf(0.95f / spacing));
        const uint32_t nz = (uint32_t)fmaxf(1.0f, floorf((sim->tank_max[2] - sim->tank_min[2] - 0.16f) / spacing));
        for (uint32_t side = 0u; side < 2u; ++side) {
            const uint32_t target = (side == 0u) ? half_n : n;
            const float x_base = (side == 0u) ? (sim->tank_min[0] + 0.06f) : (sim->tank_max[0] - 1.01f);
            const float vx0    = (side == 0u) ? 1.65f : -1.65f;
            for (uint32_t iy = 0u; placed < target; ++iy) {
                for (uint32_t iz = 0u; iz < nz && placed < target; ++iz) {
                    for (uint32_t ix = 0u; ix < nx && placed < target; ++ix) {
                        float px = fminf(fmaxf(x_base + (float)ix * spacing + (pcg_f01(&rng) - 0.5f) * 0.008f,
                                               sim->tank_min[0] + 0.04f), sim->tank_max[0] - 0.04f);
                        float py = fminf(y0 + (float)iy * spacing + (pcg_f01(&rng) - 0.5f) * 0.008f,
                                         sim->tank_max[1] - 0.04f);
                        float pz = fminf(z0 + (float)iz * spacing + (pcg_f01(&rng) - 0.5f) * 0.008f,
                                         sim->tank_max[2] - 0.04f);
                        pts[placed] = (PbfParticle){
                            .pos_dens  = { px, py, pz, 1.0f },
                            .pred_lam  = { px, py, pz, 0.0f },
                            .vel_foam  = { vx0, 0.0f, 0.0f, 0.0f },
                            .vort_misc = { 0.0f, 0.0f, 0.0f, (float)placed },
                        };
                        placed++;
                    }
                }
            }
        }
    } else {
        // Wide basin pool (Wave Tank or Sphere Plunge)
        const float x0 = sim->tank_min[0] + 0.06f;
        const float y0 = sim->tank_min[1] + 0.06f;
        const float z0 = sim->tank_min[2] + 0.06f;
        const uint32_t nx = (uint32_t)fmaxf(1.0f, floorf((sim->tank_max[0] - sim->tank_min[0] - 0.12f) / spacing));
        const uint32_t nz = (uint32_t)fmaxf(1.0f, floorf((sim->tank_max[2] - sim->tank_min[2] - 0.12f) / spacing));
        for (uint32_t iy = 0u; placed < n; ++iy) {
            for (uint32_t iz = 0u; iz < nz && placed < n; ++iz) {
                for (uint32_t ix = 0u; ix < nx && placed < n; ++ix) {
                    float px = fminf(x0 + (float)ix * spacing + (pcg_f01(&rng) - 0.5f) * spacing * 0.12f,
                                     sim->tank_max[0] - 0.04f);
                    float py = fminf(y0 + (float)iy * spacing + (pcg_f01(&rng) - 0.5f) * spacing * 0.12f,
                                     sim->tank_max[1] - 0.04f);
                    float pz = fminf(z0 + (float)iz * spacing + (pcg_f01(&rng) - 0.5f) * spacing * 0.12f,
                                     sim->tank_max[2] - 0.04f);
                    pts[placed] = (PbfParticle){
                        .pos_dens  = { px, py, pz, 1.0f },
                        .pred_lam  = { px, py, pz, 0.0f },
                        .vel_foam  = { 0.0f, 0.0f, 0.0f, 0.0f },
                        .vort_misc = { 0.0f, 0.0f, 0.0f, (float)placed },
                    };
                    placed++;
                }
            }
        }
    }

    if (sim->cell_counts_buf.map != nullptr) {
        memset(sim->cell_counts_buf.map, 0, (size_t)sim->total_cells * sizeof(uint32_t));
    }
    write_params(sim, 0.008f);
}

int pbf_sim_init(VulkanContext *vk, PbfSim *sim, uint32_t particle_count, FluidPreset preset) {
    if (vk == nullptr || sim == nullptr) {
        return -1;
    }
    *sim = (PbfSim){0};
    if (particle_count < 4096u)  particle_count = 4096u;
    if (particle_count > 65536u) particle_count = 65536u;

    sim->particle_count = particle_count;
    sim->tank_min[0] = -2.20f; sim->tank_max[0] = 2.20f; // 4.4 m long wave flume
    sim->tank_min[1] =  0.00f; sim->tank_max[1] = 2.40f; // 2.4 m tall
    sim->tank_min[2] = -0.90f; sim->tank_max[2] = 0.90f; // 1.8 m deep

    // Scale smoothing radius h smoothly with particle count so fluid volume stays lush
    const float vol_scale = cbrtf(24576.0f / (float)particle_count);
    sim->h            = 0.115f * vol_scale;
    sim->particle_rad = sim->h * 0.44f;

    for (int a = 0; a < 3; ++a) {
        uint32_t d = (uint32_t)ceilf((sim->tank_max[a] - sim->tank_min[a]) / sim->h) + 1u;
        if (d < 4u) d = 4u;
        sim->grid_dim[a] = d;
    }
    sim->total_cells = sim->grid_dim[0] * sim->grid_dim[1] * sim->grid_dim[2];

    const VkBufferUsageFlags ssbo = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    if (da_buffer_create(vk, sizeof(PbfParams), ssbo, true, &sim->params_buf) != 0 ||
        da_buffer_create(vk, (VkDeviceSize)particle_count * sizeof(PbfParticle), ssbo, true, &sim->particles_buf) != 0 ||
        da_buffer_create(vk, (VkDeviceSize)particle_count * sizeof(PbfParticle), ssbo, false, &sim->sorted_buf) != 0 ||
        da_buffer_create(vk, (VkDeviceSize)sim->total_cells * sizeof(uint32_t), ssbo, true, &sim->cell_counts_buf) != 0 ||
        da_buffer_create(vk, (VkDeviceSize)sim->total_cells * sizeof(uint32_t), ssbo, false, &sim->cell_offsets_buf) != 0 ||
        da_buffer_create(vk, (VkDeviceSize)sim->total_cells * sizeof(uint32_t), ssbo, false, &sim->cell_cursors_buf) != 0 ||
        da_buffer_create(vk, (VkDeviceSize)particle_count * sizeof(uint32_t), ssbo, false, &sim->particle_cells_buf) != 0) {
        pbf_sim_shutdown(vk, sim);
        return -1;
    }

    if (gold_prefix_sum_init(vk, &sim->prefix_sum, sim->total_cells) != 0) {
        pbf_sim_shutdown(vk, sim);
        return -1;
    }

    const VkPushConstantRange pr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset     = 0u,
        .size       = sizeof(PbfComputePush),
    };
    const VkPipelineLayoutCreateInfo li = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1u,
        .pPushConstantRanges    = &pr,
    };
    if (vkCreatePipelineLayout(vk->device, &li, nullptr, &sim->comp_layout) != VK_SUCCESS) {
        pbf_sim_shutdown(vk, sim);
        return -1;
    }

    sim->pipe_predict = make_pbf_pipe(vk, k_predict_spv, sizeof k_predict_spv, sim->comp_layout);
    sim->pipe_scatter = make_pbf_pipe(vk, k_scatter_spv, sizeof k_scatter_spv, sim->comp_layout);
    sim->pipe_lambda  = make_pbf_pipe(vk, k_lambda_spv,  sizeof k_lambda_spv,  sim->comp_layout);
    sim->pipe_delta   = make_pbf_pipe(vk, k_delta_spv,   sizeof k_delta_spv,   sim->comp_layout);
    sim->pipe_finish  = make_pbf_pipe(vk, k_finish_spv,  sizeof k_finish_spv,  sim->comp_layout);
    if (sim->pipe_predict == VK_NULL_HANDLE || sim->pipe_scatter == VK_NULL_HANDLE ||
        sim->pipe_lambda  == VK_NULL_HANDLE || sim->pipe_delta   == VK_NULL_HANDLE ||
        sim->pipe_finish  == VK_NULL_HANDLE) {
        pbf_sim_shutdown(vk, sim);
        return -1;
    }

    const VkQueryPoolCreateInfo qpi = {
        .sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType  = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = 2u,
    };
    (void)vkCreateQueryPool(vk->device, &qpi, nullptr, &sim->query_pool);

    sim->ready = true;
    pbf_sim_reset(vk, sim, preset);
    printf("[FluidPBF] GPU 3D Position-Based Fluid armed: %u particles | grid=%ux%ux%u (%u cells) | h=%.3fm | Gold Wave16 PrefixSum\n",
           sim->particle_count, sim->grid_dim[0], sim->grid_dim[1], sim->grid_dim[2],
           sim->total_cells, (double)sim->h);
    fflush(stdout);
    return 0;
}

void pbf_sim_shutdown(VulkanContext *vk, PbfSim *sim) {
    if (sim == nullptr) {
        return;
    }
    if (vk != nullptr && vk->device != VK_NULL_HANDLE) {
        if (sim->query_pool != VK_NULL_HANDLE) {
            vkDestroyQueryPool(vk->device, sim->query_pool, nullptr);
        }
        vulkan_pipe_release(vk, sim->pipe_predict);
        vulkan_pipe_release(vk, sim->pipe_scatter);
        vulkan_pipe_release(vk, sim->pipe_lambda);
        vulkan_pipe_release(vk, sim->pipe_delta);
        vulkan_pipe_release(vk, sim->pipe_finish);
        if (sim->comp_layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(vk->device, sim->comp_layout, nullptr);
        }
        gold_prefix_sum_shutdown(vk, &sim->prefix_sum);
        da_buffer_destroy(vk, &sim->params_buf);
        da_buffer_destroy(vk, &sim->particles_buf);
        da_buffer_destroy(vk, &sim->sorted_buf);
        da_buffer_destroy(vk, &sim->cell_counts_buf);
        da_buffer_destroy(vk, &sim->cell_offsets_buf);
        da_buffer_destroy(vk, &sim->cell_cursors_buf);
        da_buffer_destroy(vk, &sim->particle_cells_buf);
    }
    *sim = (PbfSim){0};
}

void pbf_sim_advance_kinematics(PbfSim *sim, float dt_s) {
    if (sim == nullptr || !sim->ready || sim->paused) {
        return;
    }
    sim->sim_time_s += dt_s;
    const float t = sim->sim_time_s;

    if (sim->wave_on) {
        // Harmonic wave-maker piston oscillating at left tank wall
        const float amp   = 0.42f;
        const float omega = 2.65f;
        sim->piston_x  = sim->tank_min[0] + amp * (0.5f - 0.5f * cosf(t * omega));
        sim->piston_vx = amp * 0.5f * omega * sinf(t * omega);
    } else {
        sim->piston_x  += (sim->tank_min[0] - sim->piston_x) * fminf(dt_s * 6.0f, 1.0f);
        sim->piston_vx  = 0.0f;
    }

    if (sim->obstacle_on) {
        if (sim->preset == FLUID_PRESET_SPHERE_PLUNGE) {
            // Plunge down into pool then gently bob & stir
            const float target_y = (t < 0.85f) ? fmaxf(0.42f, 1.72f - 2.4f * t * t)
                                               : (0.48f + 0.24f * sinf((t - 0.85f) * 2.1f));
            const float target_x = (t < 0.85f) ? 0.0f : (0.85f * sinf((t - 0.85f) * 1.15f));
            sim->obstacle_vel[0] = (target_x - sim->obstacle_pos[0]) / fmaxf(dt_s, 1.0e-4f);
            sim->obstacle_vel[1] = (target_y - sim->obstacle_pos[1]) / fmaxf(dt_s, 1.0e-4f);
            sim->obstacle_vel[2] = 0.0f;
            sim->obstacle_pos[0] = target_x;
            sim->obstacle_pos[1] = target_y;
            sim->obstacle_pos[2] = 0.0f;
        } else {
            const float target_x = 1.05f * sinf(t * 1.35f);
            const float target_y = 0.56f + 0.14f * cosf(t * 2.2f);
            sim->obstacle_vel[0] = (target_x - sim->obstacle_pos[0]) / fmaxf(dt_s, 1.0e-4f);
            sim->obstacle_vel[1] = (target_y - sim->obstacle_pos[1]) / fmaxf(dt_s, 1.0e-4f);
            sim->obstacle_vel[2] = 0.0f;
            sim->obstacle_pos[0] = target_x;
            sim->obstacle_pos[1] = target_y;
            sim->obstacle_pos[2] = 0.0f;
        }
    }
}

void pbf_sim_record_compute(VulkanContext *vk, VkCommandBuffer cmd,
                            PbfSim *sim, uint32_t substeps, float substep_dt) {
    if (vk == nullptr || sim == nullptr || !sim->ready || sim->paused || substeps == 0u) {
        return;
    }
    write_params(sim, substep_dt);

    const uint32_t wg_parts = (sim->particle_count + 255u) / 256u;
    const uint32_t wg_cells = (sim->total_cells + 255u) / 256u;

    if (sim->query_pool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd, sim->query_pool, 0u, 2u);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, sim->query_pool, 0u);
    }

    PbfComputePush pc = {
        .params_bda         = sim->params_buf.address,
        .particles_bda      = sim->particles_buf.address,
        .sorted_bda         = sim->sorted_buf.address,
        .cell_counts_bda    = sim->cell_counts_buf.address,
        .cell_offsets_bda   = sim->cell_offsets_buf.address,
        .cell_cursors_bda   = sim->cell_cursors_buf.address,
        .particle_cells_bda = sim->particle_cells_buf.address,
        .count              = sim->particle_count,
        .total_cells        = sim->total_cells,
    };

    for (uint32_t s = 0u; s < substeps; ++s) {
        // 1. Predict x* + spatial hash cell counts
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_predict);
        pc.particles_bda = sim->particles_buf.address;
        pc.sorted_bda    = sim->sorted_buf.address;
        pc.total_cells   = sim->total_cells;
        vulkan_cmd_push(cmd, sim->comp_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof pc, &pc);
        vkCmdDispatch(cmd, wg_parts, 1u, 1u);
        gold_cmd_compute_barrier(cmd);

        // 2. Gold 3-Pass Wave16 Hierarchical Exclusive Prefix Sum (+ clear cell_counts for next substep!)
        gold_prefix_sum_record(vk, cmd, &sim->prefix_sum,
                               sim->cell_counts_buf.address,
                               sim->cell_offsets_buf.address,
                               sim->total_cells, 0u, true);

        // 3a. Copy cell_offsets -> cell_cursors
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_scatter);
        pc.total_cells = sim->total_cells; // bit31 == 0
        vulkan_cmd_push(cmd, sim->comp_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof pc, &pc);
        vkCmdDispatch(cmd, wg_cells, 1u, 1u);
        gold_cmd_compute_barrier(cmd);

        // 3b. Scatter particles -> sorted_buf (cell_cursors becomes exact cell end!)
        pc.total_cells = sim->total_cells | 0x80000000u; // bit31 == 1
        vulkan_cmd_push(cmd, sim->comp_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof pc, &pc);
        vkCmdDispatch(cmd, wg_parts, 1u, 1u);
        gold_cmd_compute_barrier(cmd);

        // 4. 3 Jacobi PBF Solver Iterations (odd count lands final pred_lam cleanly in particles_buf!)
        static constexpr uint32_t k_pbf_iters = 3u;
        for (uint32_t it = 0u; it < k_pbf_iters; ++it) {
            const uint64_t src_bda = (it & 1u) == 0u ? sim->sorted_buf.address : sim->particles_buf.address;
            const uint64_t dst_bda = (it & 1u) == 0u ? sim->particles_buf.address : sim->sorted_buf.address;
            pc.sorted_bda    = src_bda;
            pc.particles_bda = dst_bda;
            pc.total_cells   = sim->total_cells;

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_lambda);
            vulkan_cmd_push(cmd, sim->comp_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof pc, &pc);
            vkCmdDispatch(cmd, wg_parts, 1u, 1u);
            gold_cmd_compute_barrier(cmd);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_delta);
            vulkan_cmd_push(cmd, sim->comp_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof pc, &pc);
            vkCmdDispatch(cmd, wg_parts, 1u, 1u);
            gold_cmd_compute_barrier(cmd);
        }

        // 5a. Velocity update v = (x* - x)/dt (particles_buf -> sorted_buf)
        pc.particles_bda = sim->particles_buf.address;
        pc.sorted_bda    = sim->sorted_buf.address;
        pc.total_cells   = sim->total_cells; // mode 0
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_finish);
        vulkan_cmd_push(cmd, sim->comp_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof pc, &pc);
        vkCmdDispatch(cmd, wg_parts, 1u, 1u);
        gold_cmd_compute_barrier(cmd);

        // 5b. XSPH viscosity + Vorticity Confinement + Aerated Foam (sorted_buf -> particles_buf)
        pc.total_cells = sim->total_cells | 0x80000000u; // mode 1
        vulkan_cmd_push(cmd, sim->comp_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof pc, &pc);
        vkCmdDispatch(cmd, wg_parts, 1u, 1u);
        gold_cmd_compute_barrier(cmd);

        sim->step_index++;
    }

    if (sim->query_pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, sim->query_pool, 1u);
        sim->query_valid = true;
    }

    // Release final particles_buf writes to vertex shader read & host read
    const VkMemoryBarrier2 mb = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_HOST_READ_BIT,
    };
    const VkDependencyInfo dep = {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1u,
        .pMemoryBarriers    = &mb,
    };
    vkCmdPipelineBarrier2(cmd, &dep);
}

void pbf_sim_poll_telemetry(VulkanContext *vk, PbfSim *sim) {
    if (vk == nullptr || sim == nullptr || !sim->query_valid || sim->query_pool == VK_NULL_HANDLE) {
        return;
    }
    uint64_t ts[2] = { 0u, 0u };
    VkResult res = vkGetQueryPoolResults(vk->device, sim->query_pool, 0u, 2u,
                                         sizeof ts, ts, sizeof(uint64_t),
                                         VK_QUERY_RESULT_64_BIT);
    if (res == VK_SUCCESS && ts[1] >= ts[0]) {
        const double ns = (double)(ts[1] - ts[0]) * (double)vk->device_info.limits.timestampPeriod;
        sim->last_gpu_ms = (float)(ns * 1.0e-6);
    }
}

int pbf_sim_step_sync(VulkanContext *vk, PbfSim *sim, uint32_t substeps, float substep_dt) {
    if (vk == nullptr || sim == nullptr || !sim->ready) {
        return -1;
    }
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    const VkCommandBufferAllocateInfo ai = {
        .sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool        = vk->cmd_pool,
        .level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1u,
    };
    if (vkAllocateCommandBuffers(vk->device, &ai, &cmd) != VK_SUCCESS) {
        return -1;
    }
    const VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) {
        vkFreeCommandBuffers(vk->device, vk->cmd_pool, 1u, &cmd);
        return -1;
    }
    pbf_sim_advance_kinematics(sim, (float)substeps * substep_dt);
    pbf_sim_record_compute(vk, cmd, sim, substeps, substep_dt);
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
        vkFreeCommandBuffers(vk->device, vk->cmd_pool, 1u, &cmd);
        return -1;
    }
    const VkCommandBufferSubmitInfo csi = {
        .sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = cmd,
    };
    const VkSubmitInfo2 si = {
        .sType                  = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .commandBufferInfoCount = 1u,
        .pCommandBufferInfos    = &csi,
    };
    VkResult sr = vkQueueSubmit2(vk->queues.graphics_queue, 1u, &si, VK_NULL_HANDLE);
    if (sr == VK_SUCCESS) {
        sr = vkQueueWaitIdle(vk->queues.graphics_queue);
    }
    vkFreeCommandBuffers(vk->device, vk->cmd_pool, 1u, &cmd);
    if (sr == VK_SUCCESS) {
        pbf_sim_poll_telemetry(vk, sim);
        return 0;
    }
    return -1;
}
