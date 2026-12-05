#include "backend/internal.h"
#include "gpu/exec.h"
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

// ============================================================================
// 256-Byte PULSE Active GPU Window & Slang 2026 Compute Filter (directory.c)
// - Batched 3D/indirect terrain AO filter (1 vkCmdDispatchIndirect for all dirty slots)
// - 4-slot ring-buffered GPU-only frustum culling (zero CPU per-frame culling race!)
// ============================================================================

alignas(uint32_t) static const unsigned char k_terrain_filter_spv[] = {
#embed "terrain_filter.comp.spv"
};
alignas(uint32_t) static const unsigned char k_terrain_cull_spv[] = {
#embed "terrain_cull.comp.spv"
};

typedef struct FilterPush {
    uint64_t dir_bda;
    uint64_t rel_tile_ptr;
    float    sample_spacing_m;
    uint32_t slot_index;
    uint32_t job_count;
    uint32_t pad1;
} FilterPush;

typedef struct CullPush {
    uint64_t dir_bda;
    uint64_t indirect_bda;
    float    qx;
    float    qy;
    float    qz;
    float    qw;
    float    cam_x;
    float    cam_y;
    float    cam_z;
    float    zoom;
    float    elev_base_m;
    float    vertical_scale;
    uint32_t width;
    uint32_t height;
    uint32_t leaf_count;
    uint32_t tile_verts;
} CullPush;

static_assert(sizeof(FilterPush) == 32u, "FilterPush must be 32 bytes");
static_assert(sizeof(CullPush) == 72u, "CullPush must be 72 bytes");
static_assert(sizeof k_terrain_filter_spv % 4u == 0u, "terrain_filter.comp.spv alignment");
static_assert(sizeof k_terrain_cull_spv % 4u == 0u, "terrain_cull.comp.spv alignment");

int backend_gpu_directory_init(VulkanContext *vk) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE) {
        return -1;
    }
    (void)gpu_exec_init(vk);

    VkPushConstantRange filter_range = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset     = 0u,
        .size       = sizeof(FilterPush),
    };
    VkPipelineLayoutCreateInfo filter_layout_info = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1u,
        .pPushConstantRanges    = &filter_range,
    };
    if (vkCreatePipelineLayout(vk->device, &filter_layout_info, nullptr, &g_backend.comp_layout) != VK_SUCCESS) {
        g_backend.comp_layout = VK_NULL_HANDLE;
        return -1;
    }
    g_backend.comp_pipe = vulkan_compute_pipeline(vk, k_terrain_filter_spv,
                                                  sizeof k_terrain_filter_spv,
                                                  g_backend.comp_layout);
    if (g_backend.comp_pipe == VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(vk->device, g_backend.comp_layout, nullptr);
        g_backend.comp_layout = VK_NULL_HANDLE;
        return -1;
    }

    VkPushConstantRange cull_range = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset     = 0u,
        .size       = sizeof(CullPush),
    };
    VkPipelineLayoutCreateInfo cull_layout_info = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1u,
        .pPushConstantRanges    = &cull_range,
    };
    if (vkCreatePipelineLayout(vk->device, &cull_layout_info, nullptr, &g_backend.cull_layout) != VK_SUCCESS) {
        g_backend.cull_layout = VK_NULL_HANDLE;
        vulkan_pipe_release(vk, g_backend.comp_pipe);
        vkDestroyPipelineLayout(vk->device, g_backend.comp_layout, nullptr);
        g_backend.comp_pipe   = VK_NULL_HANDLE;
        g_backend.comp_layout = VK_NULL_HANDLE;
        return -1;
    }
    const VulkanComputePipeEx cull_pex = {
        .spv                    = k_terrain_cull_spv,
        .spv_bytes              = sizeof k_terrain_cull_spv,
        .layout                 = g_backend.cull_layout,
        .require_full_subgroups = true,
    };
    g_backend.cull_pipe = vulkan_compute_pipeline_ex(vk, &cull_pex);
    if (g_backend.cull_pipe == VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(vk->device, g_backend.cull_layout, nullptr);
        vulkan_pipe_release(vk, g_backend.comp_pipe);
        vkDestroyPipelineLayout(vk->device, g_backend.comp_layout, nullptr);
        g_backend.cull_layout = VK_NULL_HANDLE;
        g_backend.comp_pipe   = VK_NULL_HANDLE;
        g_backend.comp_layout = VK_NULL_HANDLE;
        return -1;
    }

    const VkDeviceSize batch_bytes = (VkDeviceSize)k_backend_indirect_slots * sizeof(TerrainFilterBatchSlot);
    if (da_buffer_create(vk, batch_bytes,
                         VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                         true, &g_backend.filter_batch_buf) == 0 &&
        g_backend.filter_batch_buf.map != nullptr) {
        memset(g_backend.filter_batch_buf.map, 0, (size_t)batch_bytes);
    }
    return 0;
}

void backend_gpu_directory_shutdown(VulkanContext *vk) {
    if (vk != nullptr && vk->device != VK_NULL_HANDLE) {
        if (g_backend.cull_pipe != VK_NULL_HANDLE) {
            vulkan_pipe_release(vk, g_backend.cull_pipe);
        }
        if (g_backend.cull_layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(vk->device, g_backend.cull_layout, nullptr);
        }
        if (g_backend.comp_pipe != VK_NULL_HANDLE) {
            vulkan_pipe_release(vk, g_backend.comp_pipe);
        }
        if (g_backend.comp_layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(vk->device, g_backend.comp_layout, nullptr);
        }
        da_buffer_destroy(vk, &g_backend.filter_batch_buf);
    }
    g_backend.cull_pipe   = VK_NULL_HANDLE;
    g_backend.cull_layout = VK_NULL_HANDLE;
    g_backend.comp_pipe   = VK_NULL_HANDLE;
    g_backend.comp_layout = VK_NULL_HANDLE;
}

void backend_gpu_directory_sync(void) {
    if (g_backend.gpu_hdr == nullptr) {
        return;
    }
    g_backend.gpu_hdr->dir.root_node_rel = relptr2d_pack(0, 0, 0, 0u, 1u);
    g_backend.gpu_hdr->dir.tile_pool_rel = relptr2d_pack((int32_t)k_gmpack_header_blocks, 0, 0, 0u, 1u);
}

static void flush_filter_batch(VkCommandBuffer cmd, uint32_t batch_slot, uint32_t job_count) {
    if (job_count == 0u || g_backend.filter_batch_buf.address == 0ull) {
        return;
    }
    const uint32_t     ring_idx = batch_slot % k_backend_indirect_slots;
    const VkDeviceSize slot_off = g_backend.filter_batch_buf.offset +
                                  (VkDeviceSize)ring_idx * sizeof(TerrainFilterBatchSlot);
    const uint64_t     slot_bda = g_backend.filter_batch_buf.address +
                                  (uint64_t)ring_idx * sizeof(TerrainFilterBatchSlot);
    const uint64_t     jobs_bda = slot_bda + offsetof(TerrainFilterBatchSlot, jobs);

    const uint32_t gx = k_epack_ao_dim / 8u;
    const uint32_t gy = k_epack_ao_dim / 8u;

    GpuExecInst fb_inst = gpu_exec_make_terrain_filter_batch(
        0ull, slot_bda + offsetof(TerrainFilterBatchSlot, dispatch_cmd),
        job_count, gx, gy, k_backend_filter_batch_cap, GPU_EXEC_FLAG_NONE);
    const bool use_indirect = gpu_exec_enqueue(&fb_inst) && gpu_exec_record(cmd) > 0u;

    FilterPush push = {
        .dir_bda          = g_backend.bda_buf.address,
        .rel_tile_ptr     = jobs_bda,
        .sample_spacing_m = 1.0f,
        .slot_index       = 0xFFFFFFFFu,
        .job_count        = job_count,
        .pad1             = 0u,
    };
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_backend.comp_pipe);
    vulkan_cmd_push(cmd, g_backend.comp_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof push, &push);
    if (use_indirect) {
        vkCmdDispatchIndirect(cmd, g_backend.filter_batch_buf.buffer,
                              slot_off + offsetof(TerrainFilterBatchSlot, dispatch_cmd));
    } else {
        vkCmdDispatch(cmd, gx, gy, job_count);
    }
}

void backend_gpu_record_filter(VkCommandBuffer cmd) {
    if (cmd == VK_NULL_HANDLE || g_backend.comp_pipe == VK_NULL_HANDLE ||
        g_backend.gpu_hdr == nullptr || g_backend.bda_buf.address == 0ull ||
        (g_backend.dirty_slot_count == 0u && g_backend.dirty_slots_mask == 0ull)) {
        return;
    }

    uint64_t mask = g_backend.dirty_slots_mask;
    g_backend.dirty_slots_mask = 0ull;
    g_backend.dirty_slot_count = 0u;

    const bool can_batch = (g_backend.filter_batch_buf.map != nullptr &&
                            g_backend.filter_batch_buf.address != 0ull);
    uint32_t batch_slot     = g_backend.filter_batch_slot;
    uint32_t batches_used   = 0u;
    uint32_t job_count      = 0u;
    bool     any_ran        = false;

    if (!can_batch) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_backend.comp_pipe);
    }

    const uint32_t slot_cap = backend_slot_cap();
    for (uint32_t slot = 0u; slot < slot_cap; ++slot) {
        bool is_dirty = (g_backend.slot_dirty[slot] != 0u) ||
                        (slot < 64u && (mask & (1ull << slot)) != 0ull);
        if (!is_dirty) {
            continue;
        }
        // Preserve overflow dirty slots for the next frame instead of wrapping into an in-flight batch slot.
        if (can_batch && batches_used >= k_backend_indirect_slots) {
            g_backend.slot_dirty[slot] = 1u;
            g_backend.dirty_slot_count++;
            if (slot < 64u) {
                g_backend.dirty_slots_mask |= (1ull << slot);
            }
            continue;
        }
        g_backend.slot_dirty[slot] = 0u;
        uint32_t node_idx = g_backend.slot_to_node[slot];
        RelPtr2D rel_tile = k_relptr2d_null;
        uint8_t  lod      = 0u;
        if (g_backend.is_v2) {
            if (g_backend.v2_nodes == nullptr || node_idx >= g_backend.v2_node_count) {
                continue;
            }
            const EpackDiskNode *dn = &g_backend.v2_nodes[node_idx];
            if (dn->has_dem == 0u) {
                continue;
            }
            lod = dn->lod;
            rel_tile = relptr2d_pack(
                (int32_t)(k_gmpack_header_blocks + slot * k_epack_tile_blocks_4k),
                (int16_t)dn->grid_x, (int16_t)dn->grid_y, lod, 1u);
        } else {
            if (node_idx >= k_gmpack_node_count) {
                continue;
            }
            GpuMathQuadNode *node = &g_backend.gpu_hdr->nodes[node_idx];
            lod      = node->lod;
            rel_tile = node->rel_gpu_payload;
        }
        uint32_t grid_n    = 1u << (lod & 15u);
        float    world_w   = 2.0f * fmaxf(g_backend.gpu_hdr->dir.world_half_extent, 1.0f);
        float    spacing_m = world_w / (float)(grid_n * (k_gmpack_tile_dim - 1u));

        if (can_batch) {
            TerrainFilterBatchSlot *bs =
                (TerrainFilterBatchSlot *)g_backend.filter_batch_buf.map +
                (batch_slot % k_backend_indirect_slots);
            bs->jobs[job_count++] = (TerrainFilterJob){
                .rel_tile_ptr     = rel_tile,
                .sample_spacing_m = spacing_m,
                .slot_index       = slot,
            };
            if (job_count >= k_backend_filter_batch_cap) {
                flush_filter_batch(cmd, batch_slot, job_count);
                batch_slot++;
                batches_used++;
                job_count = 0u;
                any_ran   = true;
            }
        } else {
            FilterPush push = {
                .dir_bda          = g_backend.bda_buf.address,
                .rel_tile_ptr     = rel_tile,
                .sample_spacing_m = spacing_m,
                .slot_index       = slot,
                .job_count        = 1u,
                .pad1             = 0u,
            };
            vulkan_cmd_push(cmd, g_backend.comp_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof push, &push);
            vkCmdDispatch(cmd, k_epack_ao_dim / 8u, k_epack_ao_dim / 8u, 1u);
            any_ran = true;
        }
    }

    if (can_batch && job_count > 0u) {
        flush_filter_batch(cmd, batch_slot, job_count);
        batch_slot++;
        any_ran = true;
    }
    g_backend.filter_batch_slot = batch_slot;

    if (!any_ran) {
        return;
    }

    VkMemoryBarrier2 barrier = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
    };
    VkDependencyInfo dep = {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1u,
        .pMemoryBarriers    = &barrier,
    };
    vkCmdPipelineBarrier2(cmd, &dep);
}

void backend_gpu_record_cull(VkCommandBuffer cmd, const TerrainCullParams *cull) {
    if (g_backend.gpu_hdr == nullptr || g_backend.indirect_hdr == nullptr || cull == nullptr) {
        return;
    }
    if (cmd == VK_NULL_HANDLE || g_backend.cull_pipe == VK_NULL_HANDLE ||
        g_backend.bda_buf.address == 0ull || g_backend.indirect_buf.address == 0ull) {
        return;
    }

    // Advance timeline-ringed indirect slot: GPU owns culling 100% autonomously (zero CPU cull race!).
    const uint32_t slot = (uint32_t)(g_backend.indirect_frame_count % k_backend_indirect_slots);
    g_backend.indirect_slot = slot;
    g_backend.indirect_frame_count++;

    CullPush push = {
        .dir_bda        = g_backend.bda_buf.address,
        .indirect_bda   = backend_indirect_slot_bda(slot),
        .qx             = cull->qx,
        .qy             = cull->qy,
        .qz             = cull->qz,
        .qw             = cull->qw,
        .cam_x          = cull->cam_x,
        .cam_y          = cull->cam_y,
        .cam_z          = cull->cam_z,
        .zoom           = cull->zoom,
        .elev_base_m    = cull->elev_base_m,
        .vertical_scale = cull->vertical_scale,
        .width          = cull->width,
        .height         = cull->height,
        .leaf_count     = g_backend.gpu_hdr->dir.active_leaf_count,
        .tile_verts     = cull->verts_per_tile,
    };

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_backend.cull_pipe);
    vulkan_cmd_push(cmd, g_backend.cull_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof push, &push);
    vkCmdDispatch(cmd, 1u, 1u, 1u);

    VkMemoryBarrier2 barrier = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
    };
    VkDependencyInfo dep = {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1u,
        .pMemoryBarriers    = &barrier,
    };
    vkCmdPipelineBarrier2(cmd, &dep);
}
