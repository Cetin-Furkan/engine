#include "gpu/agg_gen.h"
#include "vulkan/pipe.h"
#include <stdio.h>
#include <string.h>

alignas(uint32_t) static const unsigned char k_agg_seed_spv[] = {
#embed "agg_seed.comp.spv"
};
alignas(uint32_t) static const unsigned char k_agg_mesh_spv[] = {
#embed "agg_mesh.comp.spv"
};
alignas(uint32_t) static const unsigned char k_agg_stats_spv[] = {
#embed "agg_stats.comp.spv"
};
alignas(uint32_t) static const unsigned char k_agg_finalize_spv[] = {
#embed "agg_finalize.comp.spv"
};

typedef struct AggGenPush {
    uint64_t specs_bda;
    uint64_t recipes_bda;
    uint64_t verts_bda;
    uint64_t stats_bda;
    uint64_t indirect_bda;
    uint32_t stone_count;
    uint32_t pad0;
} AggGenPush;

static_assert(sizeof(AggGenPush) == 48u, "AggGenPush must be 48 bytes");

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

int agg_gpu_gen_init(VulkanContext *vk, AggGpuGen *gen, uint32_t master_seed) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE || gen == nullptr) {
        return -1;
    }
    *gen = (AggGpuGen){ .vk = vk };

    VkPushConstantRange pr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset     = 0u,
        .size       = sizeof(AggGenPush),
    };
    VkPipelineLayoutCreateInfo lci = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1u,
        .pPushConstantRanges    = &pr,
    };
    if (vkCreatePipelineLayout(vk->device, &lci, nullptr, &gen->layout) != VK_SUCCESS) {
        return -1;
    }

    VulkanComputePipeEx c0 = {
        .spv                    = k_agg_seed_spv,
        .spv_bytes              = sizeof k_agg_seed_spv,
        .layout                 = gen->layout,
        .require_full_subgroups = true,
    };
    VulkanComputePipeEx c1 = c0; c1.spv = k_agg_mesh_spv;     c1.spv_bytes = sizeof k_agg_mesh_spv;
    VulkanComputePipeEx c2 = c0; c2.spv = k_agg_stats_spv;    c2.spv_bytes = sizeof k_agg_stats_spv;
    VulkanComputePipeEx c3 = c0; c3.spv = k_agg_finalize_spv; c3.spv_bytes = sizeof k_agg_finalize_spv;

    gen->pipe_seed     = vulkan_compute_pipeline_ex(vk, &c0);
    gen->pipe_mesh     = vulkan_compute_pipeline_ex(vk, &c1);
    gen->pipe_stats    = vulkan_compute_pipeline_ex(vk, &c2);
    gen->pipe_finalize = vulkan_compute_pipeline_ex(vk, &c3);
    if (gen->pipe_seed     == VK_NULL_HANDLE || gen->pipe_mesh     == VK_NULL_HANDLE ||
        gen->pipe_stats    == VK_NULL_HANDLE || gen->pipe_finalize == VK_NULL_HANDLE) {
        agg_gpu_gen_shutdown(gen);
        return -1;
    }

    const VkBufferUsageFlags u_bda = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const VkBufferUsageFlags u_ind = u_bda | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;

    const VkDeviceSize sp_bytes  = (VkDeviceSize)AGG_STONE_COUNT * sizeof(AggregateSpecGpu);
    const VkDeviceSize rc_bytes  = (VkDeviceSize)AGG_STONE_COUNT * sizeof(AggregateRecipeGpu);
    const VkDeviceSize v_bytes   = (VkDeviceSize)AGG_TOTAL_VERTS * sizeof(AggregateVertGpu);
    const VkDeviceSize st_bytes  = (VkDeviceSize)AGG_STONE_COUNT * sizeof(AggregateStatsGpu);
    const VkDeviceSize sr_bytes  = (VkDeviceSize)AGG_STATS_RING_SLOTS * st_bytes;
    const VkDeviceSize ind_bytes = sizeof(AggDrawIndirectGpu);

    // Note: verts_buf is 16.59 MiB -> device-local standalone BDA buffer!
    if (da_buffer_create(vk, sp_bytes,  u_bda, true,  &gen->specs_buf)      != 0 ||
        da_buffer_create(vk, rc_bytes,  u_bda, false, &gen->recipes_buf)    != 0 ||
        da_buffer_create(vk, v_bytes,   u_bda, false, &gen->verts_buf)      != 0 ||
        da_buffer_create(vk, st_bytes,  u_bda, false, &gen->stats_buf)      != 0 ||
        da_buffer_create(vk, sr_bytes,  u_bda, true,  &gen->stats_ring_buf) != 0 ||
        da_buffer_create(vk, ind_bytes, u_ind, false, &gen->indirect_buf)   != 0) {
        agg_gpu_gen_shutdown(gen);
        return -1;
    }

    // Optional GPU hardware timestamp query pool for exact generation time measurement
    VkQueryPoolCreateInfo qci = {
        .sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType  = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = 2u,
    };
    (void)vkCreateQueryPool(vk->device, &qci, nullptr, &gen->ts_pool);

    agg_fill_ten_archetypes(master_seed, gen->specs_cpu);
    (void)da_buffer_write(&gen->specs_buf, 0u, gen->specs_cpu, sp_bytes);
    gen->dirty = true;
    gen->ready = true;

    printf("[GPU-Aggregate] Generator armed: %u distinct real 3D shapes (%u tris/stone = %u total tris, %.2f MiB GPU BDA) — 100%% GPU Compute!\n",
           AGG_STONE_COUNT, AGG_TRIS_PER_STONE, AGG_TOTAL_TRIS,
           (double)v_bytes / (1024.0 * 1024.0));
    fflush(stdout);
    return 0;
}

void agg_gpu_gen_shutdown(AggGpuGen *gen) {
    if (gen == nullptr) {
        return;
    }
    VulkanContext *vk = gen->vk;
    if (vk != nullptr && vk->device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(vk->device);
        if (gen->ts_pool != VK_NULL_HANDLE) {
            vkDestroyQueryPool(vk->device, gen->ts_pool, nullptr);
        }
        da_buffer_destroy(vk, &gen->specs_buf);
        da_buffer_destroy(vk, &gen->recipes_buf);
        da_buffer_destroy(vk, &gen->verts_buf);
        da_buffer_destroy(vk, &gen->stats_buf);
        da_buffer_destroy(vk, &gen->stats_ring_buf);
        da_buffer_destroy(vk, &gen->indirect_buf);
        if (gen->pipe_seed     != VK_NULL_HANDLE) vulkan_pipe_release(vk, gen->pipe_seed);
        if (gen->pipe_mesh     != VK_NULL_HANDLE) vulkan_pipe_release(vk, gen->pipe_mesh);
        if (gen->pipe_stats    != VK_NULL_HANDLE) vulkan_pipe_release(vk, gen->pipe_stats);
        if (gen->pipe_finalize != VK_NULL_HANDLE) vulkan_pipe_release(vk, gen->pipe_finalize);
        if (gen->layout        != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, gen->layout, nullptr);
    }
    *gen = (AggGpuGen){0};
}

void agg_gpu_gen_request_seed(AggGpuGen *gen, uint32_t master_seed) {
    if (gen == nullptr || !gen->ready || gen->vk == nullptr) {
        return;
    }
    // Wait idle only on explicit user regeneration (pressing R) before overwriting specs_buf
    vkDeviceWaitIdle(gen->vk->device);
    agg_fill_ten_archetypes(master_seed, gen->specs_cpu);
    (void)da_buffer_write(&gen->specs_buf, 0u, gen->specs_cpu,
                          (VkDeviceSize)AGG_STONE_COUNT * sizeof(AggregateSpecGpu));
    gen->dirty = true;
}

void agg_gpu_gen_record(AggGpuGen *gen, VkCommandBuffer cmd,
                        VkSemaphore acquire, uint64_t signal_point) {
    if (gen == nullptr || !gen->ready || gen->vk == nullptr) {
        return;
    }

    // 1. Harvest retired GPU-measured morphometry & GPU timestamp with ZERO CPU stalls!
    const VkDeviceSize st_bytes = (VkDeviceSize)AGG_STONE_COUNT * sizeof(AggregateStatsGpu);
    if (acquire != VK_NULL_HANDLE && gen->stats_ring_buf.map != nullptr) {
        uint64_t best_pt = 0u;
        int best_slot = -1;
        for (uint32_t i = 0u; i < AGG_STATS_RING_SLOTS; ++i) {
            if (gen->ring_point[i] != 0u && gen->ring_point[i] > best_pt &&
                vulkan_timeline_retired(gen->vk, acquire, gen->ring_point[i])) {
                best_pt   = gen->ring_point[i];
                best_slot = (int)i;
            }
        }
        if (best_slot >= 0) {
            const uint8_t *src = (const uint8_t *)gen->stats_ring_buf.map + (size_t)best_slot * (size_t)st_bytes;
            memcpy(gen->last_stats, src, (size_t)st_bytes);
            gen->stats_valid = (gen->last_stats[0].ready_flag != 0u);
        }
    }
    if (gen->ts_armed && gen->ts_pool != VK_NULL_HANDLE && acquire != VK_NULL_HANDLE &&
        vulkan_timeline_retired(gen->vk, acquire, gen->ts_point)) {
        uint64_t ts[2] = {0};
        if (vkGetQueryPoolResults(gen->vk->device, gen->ts_pool, 0u, 2u, sizeof ts, ts,
                                  sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            float period_ns = gen->vk->device_info.limits.timestampPeriod;
            if (period_ns <= 0.0f) period_ns = 83.333333f;
            if (ts[1] > ts[0]) {
                gen->gpu_gen_ms = (float)((double)(ts[1] - ts[0]) * (double)period_ns * 1.0e-6);
            }
        }
        gen->ts_armed = false;
    }

    // 2. If dirty (boot or user hit R), dispatch the entire 4-pass GPU Shape Generator!
    if (!gen->dirty) {
        return;
    }
    gen->dirty = false;
    gen->generation_id++;

    const AggGenPush push = {
        .specs_bda    = gen->specs_buf.address,
        .recipes_bda  = gen->recipes_buf.address,
        .verts_bda    = gen->verts_buf.address,
        .stats_bda    = gen->stats_buf.address,
        .indirect_bda = gen->indirect_buf.address,
        .stone_count  = AGG_STONE_COUNT,
        .pad0         = 0u,
    };

    if (gen->ts_pool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd, gen->ts_pool, 0u, 2u);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, gen->ts_pool, 0u);
    }

    vkCmdPushConstants(cmd, gen->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof push, &push);

    // Pass 0: GPU cleavage plane, concave scoop & quarry pose synthesis (1 WG)
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gen->pipe_seed);
    vkCmdDispatch(cmd, 1u, 1u, 1u);
    emit_compute_barrier(cmd);

    // Pass 1: GPU 115,200-triangle watertight crease-preserving rock mesh generation (1800 WGs)
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gen->pipe_mesh);
    vkCmdDispatch(cmd, (AGG_TOTAL_TRIS + 63u) / 64u, 1u, 1u);
    emit_compute_barrier(cmd);

    // Pass 2: GPU workgroup-reduced exact signed volume, surface area, centroid & AABB (1800 WGs)
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gen->pipe_stats);
    vkCmdDispatch(cmd, (AGG_TOTAL_TRIS + 63u) / 64u, 1u, 1u);
    emit_compute_barrier(cmd);

    // Pass 3: GPU grounding to y = 0, stage placement, Wadell Sphericity & VkDrawIndirectCommand fill (5400 WGs)
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gen->pipe_finalize);
    vkCmdDispatch(cmd, (AGG_TOTAL_VERTS + 63u) / 64u, 1u, 1u);

    if (gen->ts_pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, gen->ts_pool, 1u);
        gen->ts_armed = true;
        gen->ts_point = signal_point;
    }

    // Make GPU-generated vertices, stats, and indirect draw command visible to Copy + Indirect + Graphics!
    VkMemoryBarrier2 to_draw = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_COPY_BIT |
                         VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                         VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT |
                         VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                         VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
    };
    VkDependencyInfo dep_draw = {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1u,
        .pMemoryBarriers    = &to_draw,
    };
    vkCmdPipelineBarrier2(cmd, &dep_draw);

    // Async non-stalling copy of GPU-computed morphometry into timeline-retired ring slot
    uint32_t slot = gen->ring_slot % AGG_STATS_RING_SLOTS;
    VkBufferCopy region = {
        .srcOffset = gen->stats_buf.offset,
        .dstOffset = gen->stats_ring_buf.offset + (VkDeviceSize)slot * st_bytes,
        .size      = st_bytes,
    };
    vkCmdCopyBuffer(cmd, gen->stats_buf.buffer, gen->stats_ring_buf.buffer, 1u, &region);
    gen->ring_point[slot] = signal_point;
    gen->ring_slot++;
}
