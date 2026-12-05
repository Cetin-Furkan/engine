#include "gold/gold_gpu_driven.h"
#include "hw_config.h"
#include "vulkan/memory.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

alignas(uint32_t) static const uint8_t k_gold_hiz_spv[] = {
#embed "gold_hiz.comp.spv"
};
alignas(uint32_t) static const uint8_t k_gold_cull_spv[] = {
#embed "gold_cull_compact.comp.spv"
};
alignas(uint32_t) static const uint8_t k_gold_emit_spv[] = {
#embed "gold_emit_indirect.comp.spv"
};

enum : VkDeviceSize {
    k_gd_off_cnt_p1  = 0u,
    k_gd_off_cnt_p2  = 256u,
    k_gd_off_cmds_p1 = 512u,
    k_gd_off_cmds_p2 = 1536u,
    k_gd_off_counts  = 2560u,
    k_gd_off_disp_p2 = 2576u,
    k_gd_work_bytes  = 2592u,
};

typedef struct GoldHizPush {
    uint64_t hiz_bda;
    uint32_t mode;
    uint32_t pad;
} GoldHizPush;

typedef struct GoldCullPush {
    uint64_t ubo_bda;
    uint64_t inst_bda;
    uint64_t bucket_bda;
    uint64_t vis_ids_bda;
    uint64_t disoccl_bda;
    uint64_t work_bda;
    uint64_t hiz_cur_bda;
    uint64_t hiz_prev_bda;
    uint64_t stats_bda;
    uint32_t inst_count;
    uint32_t bucket_count;
    uint32_t phase;
    uint32_t flags;
} GoldCullPush;

typedef struct GoldEmitPush {
    uint64_t bucket_bda;
    uint64_t work_bda;
    uint64_t stats_bda;
    uint32_t bucket_count;
    uint32_t phase;
    uint32_t inst_total;
    uint32_t pad;
} GoldEmitPush;

// ------------------------------------------------------------------ Pure CPU Math Helpers

static void normalize_plane(float p[4]) {
    const float len = sqrtf(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
    if (len > 1.0e-7f) {
        const float inv = 1.0f / len;
        p[0] *= inv; p[1] *= inv; p[2] *= inv; p[3] *= inv;
    }
}

void gold_gd_extract_frustum_planes(const float vp[16], float out_planes[6][4]) {
    if (vp == nullptr || out_planes == nullptr) {
        return;
    }
    const float *r0 = &vp[0];
    const float *r1 = &vp[4];
    const float *r2 = &vp[8];
    const float *r3 = &vp[12];

    for (int i = 0; i < 4; ++i) {
        out_planes[0][i] = r3[i] + r0[i]; // Left:   x >= -w
        out_planes[1][i] = r3[i] - r0[i]; // Right:  x <= +w
        out_planes[2][i] = r3[i] + r1[i]; // Bottom: y >= -w
        out_planes[3][i] = r3[i] - r1[i]; // Top:    y <= +w
        out_planes[4][i] = r3[i] - r2[i]; // Near (Reverse-Z: z <= w)
        out_planes[5][i] = r2[i];         // Far  (Reverse-Z: z >= 0)
    }
    for (int p = 0; p < 6; ++p) {
        normalize_plane(out_planes[p]);
    }
}

uint32_t gold_gd_compute_hiz_layout(uint32_t full_w, uint32_t full_h, GoldHizHeader *out_hdr) {
    if (full_w == 0u || full_h == 0u || out_hdr == nullptr) {
        return 0u;
    }
    *out_hdr = (GoldHizHeader){
        .full_width  = full_w,
        .full_height = full_h,
        .mip_count   = 0u,
        .valid       = 0u,
    };
    uint32_t w   = (full_w + 1u) >> 1u;
    uint32_t h   = (full_h + 1u) >> 1u;
    uint32_t off = 0u;
    uint32_t m   = 0u;
    while (m < GOLD_GD_MAX_HIZ_MIPS) {
        if (w < 1u) w = 1u;
        if (h < 1u) h = 1u;
        out_hdr->mips[m] = (GoldHizMipInfo){
            .width         = w,
            .height        = h,
            .offset_floats = off,
            .pad           = 0u,
        };
        off += w * h;
        m++;
        if (w == 1u && h == 1u) {
            break;
        }
        w = (w + 1u) >> 1u;
        h = (h + 1u) >> 1u;
    }
    out_hdr->mip_count = m;
    return off;
}

// ------------------------------------------------------------------ Internal Sync & Upload Helpers

static void cmd_mem_barrier(VkCommandBuffer cmd,
                            VkPipelineStageFlags2 src_st, VkAccessFlags2 src_ac,
                            VkPipelineStageFlags2 dst_st, VkAccessFlags2 dst_ac) {
    const VkMemoryBarrier2 mb = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = src_st,
        .srcAccessMask = src_ac,
        .dstStageMask  = dst_st,
        .dstAccessMask = dst_ac,
    };
    const VkDependencyInfo dep = {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1u,
        .pMemoryBarriers    = &mb,
    };
    vkCmdPipelineBarrier2(cmd, &dep);
}

static int upload_to_da(const void *src, VkDeviceSize bytes, DaBuffer *dst) {
    if (src == nullptr || bytes == 0u || dst == nullptr || dst->map == nullptr) {
        return -1;
    }
    memcpy(dst->map, src, (size_t)bytes);
    return 0;
}

static VkPipeline make_comp_pipe(VulkanContext *vk, const uint8_t *spv, size_t bytes, VkPipelineLayout layout) {
    const VulkanComputePipeEx pex = {
        .spv                    = spv,
        .spv_bytes              = bytes,
        .layout                 = layout,
        .required_subgroup_size = ENG_HW_PREFERRED_SUBGROUP_SIZE,
        .require_full_subgroups = (ENG_HW_PREFERRED_SUBGROUP_SIZE != 0u),
    };
    return vulkan_compute_pipeline_ex(vk, &pex);
}

// ------------------------------------------------------------------ Lifecycle

int gold_gpu_driven_init(VulkanContext *vk, GoldGpuDriven *gd,
                         uint32_t max_instances, uint32_t bucket_count) {
    if (vk == nullptr || gd == nullptr || max_instances == 0u ||
        bucket_count == 0u || bucket_count > GOLD_GD_MAX_BUCKETS) {
        return -1;
    }
    *gd = (GoldGpuDriven){0};
    gd->max_instances = max_instances;
    gd->bucket_count  = bucket_count;
    // Each instance can land in either LOD0 or LOD1 bucket -> 2x capacity guarantees disjoint slices!
    gd->vis_capacity  = max_instances * 2u;

    // Push-descriptor layout for Hi-Z depth read (binding 0 = SAMPLED_IMAGE Texture2D<float>)
    const VkDescriptorSetLayoutBinding b_hiz = {
        .binding         = 0u,
        .descriptorType  = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        .descriptorCount = 1u,
        .stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT,
    };
    const VkDescriptorSetLayoutCreateInfo dci_hiz = {
        .sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .flags        = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
        .bindingCount = 1u,
        .pBindings    = &b_hiz,
    };
    if (vkCreateDescriptorSetLayout(vk->device, &dci_hiz, nullptr, &gd->dsl_hiz) != VK_SUCCESS) {
        gold_gpu_driven_shutdown(vk, gd);
        return -1;
    }

    const VkPushConstantRange pcr_hiz  = { VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(GoldHizPush)  };
    const VkPushConstantRange pcr_cull = { VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(GoldCullPush) };
    const VkPushConstantRange pcr_emit = { VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(GoldEmitPush) };

    const VkPipelineLayoutCreateInfo lci_hiz = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount         = 1u,
        .pSetLayouts            = &gd->dsl_hiz,
        .pushConstantRangeCount = 1u,
        .pPushConstantRanges    = &pcr_hiz,
    };
    const VkPipelineLayoutCreateInfo lci_cull = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1u,
        .pPushConstantRanges    = &pcr_cull,
    };
    const VkPipelineLayoutCreateInfo lci_emit = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1u,
        .pPushConstantRanges    = &pcr_emit,
    };
    if (vkCreatePipelineLayout(vk->device, &lci_hiz,  nullptr, &gd->pl_hiz)  != VK_SUCCESS ||
        vkCreatePipelineLayout(vk->device, &lci_cull, nullptr, &gd->pl_cull) != VK_SUCCESS ||
        vkCreatePipelineLayout(vk->device, &lci_emit, nullptr, &gd->pl_emit) != VK_SUCCESS) {
        gold_gpu_driven_shutdown(vk, gd);
        return -1;
    }

    gd->pipe_hiz  = make_comp_pipe(vk, k_gold_hiz_spv,  sizeof k_gold_hiz_spv,  gd->pl_hiz);
    gd->pipe_cull = make_comp_pipe(vk, k_gold_cull_spv, sizeof k_gold_cull_spv, gd->pl_cull);
    gd->pipe_emit = make_comp_pipe(vk, k_gold_emit_spv, sizeof k_gold_emit_spv, gd->pl_emit);
    if (gd->pipe_hiz == VK_NULL_HANDLE || gd->pipe_cull == VK_NULL_HANDLE || gd->pipe_emit == VK_NULL_HANDLE) {
        gold_gpu_driven_shutdown(vk, gd);
        return -1;
    }

    const VkBufferUsageFlags dev_use = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                       VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                       VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                       VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    const VkBufferUsageFlags host_use = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                        VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    if (da_buffer_create(vk, (VkDeviceSize)max_instances * sizeof(GoldCullInstance), host_use, true, &gd->cull_inst_buf) != 0 ||
        da_buffer_create(vk, (VkDeviceSize)GOLD_GD_MAX_BUCKETS * sizeof(GoldMeshLodBucket), host_use, true, &gd->bucket_buf) != 0 ||
        da_buffer_create(vk, (VkDeviceSize)gd->vis_capacity * sizeof(uint32_t), dev_use, false, &gd->vis_ids_p1) != 0 ||
        da_buffer_create(vk, (VkDeviceSize)gd->vis_capacity * sizeof(uint32_t), dev_use, false, &gd->vis_ids_p2) != 0 ||
        da_buffer_create(vk, (VkDeviceSize)max_instances * sizeof(uint32_t), dev_use, false, &gd->disoccl_ids) != 0 ||
        da_buffer_create(vk, k_gd_work_bytes, dev_use, false, &gd->work_buf) != 0 ||
        da_buffer_create(vk, (VkDeviceSize)GOLD_GD_RING_SLOTS * sizeof(GoldCullUbo), host_use, true, &gd->ubo_ring) != 0 ||
        da_buffer_create(vk, (VkDeviceSize)GOLD_GD_RING_SLOTS * sizeof(GoldGpuDrivenStats), host_use, true, &gd->stats_ring) != 0 ||
        gd->cull_inst_buf.map == nullptr || gd->bucket_buf.map == nullptr ||
        gd->ubo_ring.map == nullptr || gd->stats_ring.map == nullptr) {
        gold_gpu_driven_shutdown(vk, gd);
        return -1;
    }
    memset(gd->stats_ring.map, 0, (size_t)GOLD_GD_RING_SLOTS * sizeof(GoldGpuDrivenStats));
    gd->ready = true;
    return 0;
}

void gold_gpu_driven_shutdown(VulkanContext *vk, GoldGpuDriven *gd) {
    if (gd == nullptr) {
        return;
    }
    if (vk != nullptr) {
        da_buffer_destroy(vk, &gd->hiz_buf[0]);
        da_buffer_destroy(vk, &gd->hiz_buf[1]);
        da_buffer_destroy(vk, &gd->stats_ring);
        da_buffer_destroy(vk, &gd->ubo_ring);
        da_buffer_destroy(vk, &gd->work_buf);
        da_buffer_destroy(vk, &gd->disoccl_ids);
        da_buffer_destroy(vk, &gd->vis_ids_p2);
        da_buffer_destroy(vk, &gd->vis_ids_p1);
        da_buffer_destroy(vk, &gd->bucket_buf);
        da_buffer_destroy(vk, &gd->cull_inst_buf);

        if (gd->pipe_emit != VK_NULL_HANDLE) vulkan_pipe_release(vk, gd->pipe_emit);
        if (gd->pipe_cull != VK_NULL_HANDLE) vulkan_pipe_release(vk, gd->pipe_cull);
        if (gd->pipe_hiz  != VK_NULL_HANDLE) vulkan_pipe_release(vk, gd->pipe_hiz);
        if (gd->pl_emit   != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, gd->pl_emit, nullptr);
        if (gd->pl_cull   != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, gd->pl_cull, nullptr);
        if (gd->pl_hiz    != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, gd->pl_hiz,  nullptr);
        if (gd->dsl_hiz   != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(vk->device, gd->dsl_hiz, nullptr);
    }
    *gd = (GoldGpuDriven){0};
}

int gold_gpu_driven_upload_scene(VulkanContext *vk, GoldGpuDriven *gd,
                                 const GoldCullInstance *instances, uint32_t inst_count,
                                 const GoldMeshLodBucket *buckets, uint32_t bucket_count) {
    if (vk == nullptr || gd == nullptr || !gd->ready ||
        instances == nullptr || buckets == nullptr ||
        inst_count == 0u || inst_count > gd->max_instances ||
        bucket_count == 0u || bucket_count > gd->bucket_count) {
        return -1;
    }
    if (upload_to_da(instances, (VkDeviceSize)inst_count * sizeof(GoldCullInstance), &gd->cull_inst_buf) != 0) {
        return -1;
    }
    if (upload_to_da(buckets, (VkDeviceSize)bucket_count * sizeof(GoldMeshLodBucket), &gd->bucket_buf) != 0) {
        return -1;
    }
    gd->instance_count = inst_count;
    gd->bucket_count   = bucket_count;
    return 0;
}

int gold_gpu_driven_ensure_hiz(VulkanContext *vk, GoldGpuDriven *gd, uint32_t fb_w, uint32_t fb_h) {
    if (vk == nullptr || gd == nullptr || !gd->ready || fb_w == 0u || fb_h == 0u) {
        return -1;
    }
    if (gd->hiz_w == fb_w && gd->hiz_h == fb_h && gd->hiz_buf[0].buffer != VK_NULL_HANDLE) {
        return 0;
    }
    da_buffer_destroy(vk, &gd->hiz_buf[0]);
    da_buffer_destroy(vk, &gd->hiz_buf[1]);

    const uint32_t total_floats = gold_gd_compute_hiz_layout(fb_w, fb_h, &gd->hiz_hdr);
    const VkDeviceSize bytes    = 256u + (VkDeviceSize)total_floats * sizeof(float);
    const VkBufferUsageFlags use = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                   VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    for (int i = 0; i < 2; ++i) {
        if (da_buffer_create(vk, bytes, use, true, &gd->hiz_buf[i]) != 0 ||
            upload_to_da(&gd->hiz_hdr, sizeof(GoldHizHeader), &gd->hiz_buf[i]) != 0) {
            return -1;
        }
    }
    gd->hiz_w          = fb_w;
    gd->hiz_h          = fb_h;
    gd->hiz_mip_count  = gd->hiz_hdr.mip_count;
    gd->has_prev_frame = false;
    return 0;
}

void gold_gpu_driven_invalidate_history(GoldGpuDriven *gd) {
    if (gd != nullptr) {
        gd->has_prev_frame = false;
    }
}

// ------------------------------------------------------------------ Frame Command Recording

void gold_gpu_driven_build_hiz(VulkanContext *vk, VkCommandBuffer cmd,
                               GoldGpuDriven *gd, VkImageView depth_view) {
    if (vk == nullptr || gd == nullptr || !gd->ready || gd->hiz_buf[gd->hiz_cur_idx].buffer == VK_NULL_HANDLE) {
        return;
    }
    const DaBuffer *cur_hiz = &gd->hiz_buf[gd->hiz_cur_idx];
    const VkDescriptorImageInfo di = {
        .imageView   = depth_view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    const VkWriteDescriptorSet w = {
        .sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstBinding      = 0u,
        .descriptorCount = 1u,
        .descriptorType  = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        .pImageInfo      = &di,
    };
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gd->pipe_hiz);
    vulkan_cmd_push_descriptors(vk, cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gd->pl_hiz, 0u, 1u, &w);

    // Mode 0: 32x32 tile pass reduces Mip 0..4 in ONE dispatch
    const uint32_t m0w = gd->hiz_hdr.mips[0].width;
    const uint32_t m0h = gd->hiz_hdr.mips[0].height;
    GoldHizPush pc = { .hiz_bda = cur_hiz->address, .mode = 0u, .pad = 0u };
    vulkan_cmd_push(cmd, gd->pl_hiz, VK_SHADER_STAGE_COMPUTE_BIT, sizeof pc, &pc);
    vkCmdDispatch(cmd, (m0w + 15u) / 16u, (m0h + 15u) / 16u, 1u);

    cmd_mem_barrier(cmd,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    // Mode 1: Single workgroup finishes Mips 3..N down to 1x1 + sets hdr.valid = 1
    pc.mode = 1u;
    vulkan_cmd_push(cmd, gd->pl_hiz, VK_SHADER_STAGE_COMPUTE_BIT, sizeof pc, &pc);
    vkCmdDispatch(cmd, 1u, 1u, 1u);

    cmd_mem_barrier(cmd,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
}

void gold_gpu_driven_cull_phase1(VulkanContext *vk, VkCommandBuffer cmd,
                                 GoldGpuDriven *gd,
                                 const float view_proj[16],
                                 const float cam_pos[3],
                                 float near_z,
                                 float lod0_dist,
                                 bool enable_hiz) {
    if (vk == nullptr || gd == nullptr || !gd->ready || gd->instance_count == 0u) {
        return;
    }
    const uint32_t slot = gd->frame_idx & (GOLD_GD_RING_SLOTS - 1u);

    // Populate timeline-guarded ring UBO & clear current ring stats slot on GPU
    GoldCullUbo ubo = {0};
    memcpy(ubo.view_proj, view_proj, sizeof ubo.view_proj);
    memcpy(ubo.prev_view_proj, gd->has_prev_frame ? gd->prev_vp : view_proj, sizeof ubo.prev_view_proj);
    gold_gd_extract_frustum_planes(view_proj, ubo.planes);
    ubo.cam_pos_near[0] = cam_pos[0];
    ubo.cam_pos_near[1] = cam_pos[1];
    ubo.cam_pos_near[2] = cam_pos[2];
    ubo.cam_pos_near[3] = near_z;
    ubo.screen_lod[0]   = (float)gd->hiz_w;
    ubo.screen_lod[1]   = (float)gd->hiz_h;
    ubo.screen_lod[2]   = lod0_dist;
    ubo.screen_lod[3]   = 0.00025f;

    uint8_t *ubo_cpu = (uint8_t *)gd->ubo_ring.map + (size_t)slot * sizeof(GoldCullUbo);
    memcpy(ubo_cpu, &ubo, sizeof ubo);

    const VkDeviceAddress ubo_gpu   = gd->ubo_ring.address   + (VkDeviceSize)slot * sizeof(GoldCullUbo);
    const VkDeviceAddress stats_gpu = gd->stats_ring.address + (VkDeviceSize)slot * sizeof(GoldGpuDrivenStats);
    const VkDeviceSize    stats_off = gd->stats_ring.offset  + (VkDeviceSize)slot * sizeof(GoldGpuDrivenStats);

    // Cross-frame barrier: wait for previous frame's indirect draws, vertex reads & fills before clearing work_buf!
    cmd_mem_barrier(cmd,
                    VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_CLEAR_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT);

    // Zero work_buf (bucket counts, indirect cmds, draw counts, dispatch cmd) + current stats slot via DMA
    vkCmdFillBuffer(cmd, gd->work_buf.buffer, gd->work_buf.offset, k_gd_work_bytes, 0u);
    vkCmdFillBuffer(cmd, gd->stats_ring.buffer, stats_off, sizeof(GoldGpuDrivenStats), 0u);
    cmd_mem_barrier(cmd,
                    VK_PIPELINE_STAGE_2_CLEAR_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    const uint32_t prev_idx = gd->hiz_cur_idx ^ 1u;
    const GoldCullPush pc = {
        .ubo_bda      = ubo_gpu,
        .inst_bda     = gd->cull_inst_buf.address,
        .bucket_bda   = gd->bucket_buf.address,
        .vis_ids_bda  = gd->vis_ids_p1.address,
        .disoccl_bda  = gd->disoccl_ids.address,
        .work_bda     = gd->work_buf.address,
        .hiz_cur_bda  = gd->hiz_buf[gd->hiz_cur_idx].address,
        .hiz_prev_bda = gd->has_prev_frame ? gd->hiz_buf[prev_idx].address : 0ull,
        .stats_bda    = stats_gpu,
        .inst_count   = gd->instance_count,
        .bucket_count = gd->bucket_count,
        .phase        = 0u,
        .flags        = (enable_hiz ? 1u : 0u) | (gd->has_prev_frame ? 2u : 0u),
    };
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gd->pipe_cull);
    vulkan_cmd_push(cmd, gd->pl_cull, VK_SHADER_STAGE_COMPUTE_BIT, sizeof pc, &pc);
    vkCmdDispatch(cmd, (gd->instance_count + 63u) / 64u, 1u, 1u);

    cmd_mem_barrier(cmd,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    // Compact non-empty buckets into VkDrawIndirectCommand[] + Phase-2 VkDispatchIndirectCommand
    const GoldEmitPush pe = {
        .bucket_bda   = gd->bucket_buf.address,
        .work_bda     = gd->work_buf.address,
        .stats_bda    = stats_gpu,
        .bucket_count = gd->bucket_count,
        .phase        = 0u,
        .inst_total   = gd->instance_count,
        .pad          = 0u,
    };
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gd->pipe_emit);
    vulkan_cmd_push(cmd, gd->pl_emit, VK_SHADER_STAGE_COMPUTE_BIT, sizeof pe, &pe);
    vkCmdDispatch(cmd, 1u, 1u, 1u);

    // Synchronize indirect commands + compacted visible_ids[] for vertex shader & indirect draw engine!
    cmd_mem_barrier(cmd,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                    VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
}

void gold_gpu_driven_draw_phase1(const VulkanContext *vk, VkCommandBuffer cmd,
                                 const GoldGpuDriven *gd) {
    if (vk == nullptr || gd == nullptr || !gd->ready || gd->instance_count == 0u) {
        return;
    }
    const VkDeviceSize cmds_off = gd->work_buf.offset + k_gd_off_cmds_p1;
    const VkDeviceSize cnt_off  = gd->work_buf.offset + k_gd_off_counts;
    if (vk->device_info.supports_draw_indirect_count &&
        vk->device_info.supports_multi_draw_indirect &&
        vk->device_info.supports_draw_indirect_first_instance) {
        vkCmdDrawIndirectCount(cmd, gd->work_buf.buffer, cmds_off,
                               gd->work_buf.buffer, cnt_off,
                               gd->bucket_count, sizeof(VkDrawIndirectCommand));
    } else {
        vkCmdDrawIndirect(cmd, gd->work_buf.buffer, cmds_off,
                          gd->bucket_count, sizeof(VkDrawIndirectCommand));
    }
}

void gold_gpu_driven_cull_phase2(VulkanContext *vk, VkCommandBuffer cmd,
                                 GoldGpuDriven *gd,
                                 VkImageView depth_view,
                                 bool enable_hiz) {
    if (vk == nullptr || gd == nullptr || !gd->ready || gd->instance_count == 0u) {
        return;
    }
    // 1. Rebuild exact current-frame Hi-Z pyramid from Architecture + Phase-1 Flora depth!
    gold_gpu_driven_build_hiz(vk, cmd, gd, depth_view);

    const uint32_t slot = gd->frame_idx & (GOLD_GD_RING_SLOTS - 1u);
    const VkDeviceAddress ubo_gpu   = gd->ubo_ring.address   + (VkDeviceSize)slot * sizeof(GoldCullUbo);
    const VkDeviceAddress stats_gpu = gd->stats_ring.address + (VkDeviceSize)slot * sizeof(GoldGpuDrivenStats);

    // 2. Indirect-dispatched Phase 2 disocclusion rescue (0 workgroups if disoccl_cnt == 0!)
    cmd_mem_barrier(cmd,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);

    const GoldCullPush pc = {
        .ubo_bda      = ubo_gpu,
        .inst_bda     = gd->cull_inst_buf.address,
        .bucket_bda   = gd->bucket_buf.address,
        .vis_ids_bda  = gd->vis_ids_p2.address,
        .disoccl_bda  = gd->disoccl_ids.address,
        .work_bda     = gd->work_buf.address,
        .hiz_cur_bda  = gd->hiz_buf[gd->hiz_cur_idx].address,
        .hiz_prev_bda = 0ull,
        .stats_bda    = stats_gpu,
        .inst_count   = gd->instance_count,
        .bucket_count = gd->bucket_count,
        .phase        = 1u,
        .flags        = enable_hiz ? 1u : 0u,
    };
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gd->pipe_cull);
    vulkan_cmd_push(cmd, gd->pl_cull, VK_SHADER_STAGE_COMPUTE_BIT, sizeof pc, &pc);
    vkCmdDispatchIndirect(cmd, gd->work_buf.buffer, gd->work_buf.offset + k_gd_off_disp_p2);

    cmd_mem_barrier(cmd,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    // 3. Emit compacted Phase-2 indirect commands
    const GoldEmitPush pe = {
        .bucket_bda   = gd->bucket_buf.address,
        .work_bda     = gd->work_buf.address,
        .stats_bda    = stats_gpu,
        .bucket_count = gd->bucket_count,
        .phase        = 1u,
        .inst_total   = gd->instance_count,
        .pad          = 0u,
    };
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gd->pipe_emit);
    vulkan_cmd_push(cmd, gd->pl_emit, VK_SHADER_STAGE_COMPUTE_BIT, sizeof pe, &pe);
    vkCmdDispatch(cmd, 1u, 1u, 1u);

    cmd_mem_barrier(cmd,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                    VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
}

void gold_gpu_driven_draw_phase2(const VulkanContext *vk, VkCommandBuffer cmd,
                                 const GoldGpuDriven *gd) {
    if (vk == nullptr || gd == nullptr || !gd->ready || gd->instance_count == 0u) {
        return;
    }
    const VkDeviceSize cmds_off = gd->work_buf.offset + k_gd_off_cmds_p2;
    const VkDeviceSize cnt_off  = gd->work_buf.offset + k_gd_off_counts + sizeof(uint32_t);
    if (vk->device_info.supports_draw_indirect_count &&
        vk->device_info.supports_multi_draw_indirect &&
        vk->device_info.supports_draw_indirect_first_instance) {
        vkCmdDrawIndirectCount(cmd, gd->work_buf.buffer, cmds_off,
                               gd->work_buf.buffer, cnt_off,
                               gd->bucket_count, sizeof(VkDrawIndirectCommand));
    } else {
        vkCmdDrawIndirect(cmd, gd->work_buf.buffer, cmds_off,
                          gd->bucket_count, sizeof(VkDrawIndirectCommand));
    }
}

void gold_gpu_driven_end_frame(GoldGpuDriven *gd, const float view_proj[16]) {
    if (gd == nullptr || view_proj == nullptr) {
        return;
    }
    memcpy(gd->prev_vp, view_proj, sizeof gd->prev_vp);
    gd->has_prev_frame = true;
    gd->hiz_cur_idx   ^= 1u;
    gd->frame_idx++;
}

VkDeviceAddress gold_gpu_driven_vis_ids_p1_bda(const GoldGpuDriven *gd) {
    return (gd != nullptr && gd->ready) ? gd->vis_ids_p1.address : 0ull;
}

VkDeviceAddress gold_gpu_driven_vis_ids_p2_bda(const GoldGpuDriven *gd) {
    return (gd != nullptr && gd->ready) ? gd->vis_ids_p2.address : 0ull;
}

void gold_gpu_driven_read_stats(const GoldGpuDriven *gd, GoldGpuDrivenStats *out) {
    if (out == nullptr) {
        return;
    }
    *out = (GoldGpuDrivenStats){0};
    if (gd == nullptr || !gd->ready || gd->stats_ring.map == nullptr || gd->frame_idx < 2u) {
        return;
    }
    // Read frame N-2 (guaranteed retired without GPU stall!)
    const uint32_t read_slot = (gd->frame_idx - 2u) & (GOLD_GD_RING_SLOTS - 1u);
    const GoldGpuDrivenStats *ring = (const GoldGpuDrivenStats *)gd->stats_ring.map;
    *out = ring[read_slot];
}
