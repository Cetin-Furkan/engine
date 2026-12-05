#include "gold/gold_app_cam3d.h"
#include "hw_config.h"
#include "vulkan/memory.h"

#include <math.h>

static const uint8_t k_gold_prefix_sum_spv[] = {
#embed "gold_prefix_sum.comp.spv"
};

typedef struct GoldPrefixSumPush {
    uint64_t counts_bda;
    uint64_t offsets_bda;
    uint64_t block_sums_bda;
    uint32_t count;
    uint32_t init_offset;
    uint32_t pass_id;
    uint32_t clear_counts;
} GoldPrefixSumPush;

void gold_orbit_cam_update(GoldOrbitCam *c) {
    if (c == nullptr) {
        return;
    }
    if (c->pitch < -1.48f) c->pitch = -1.48f;
    if (c->pitch >  1.48f) c->pitch =  1.48f;
    if (c->dist  <  0.02f) c->dist  =  0.02f;
    if (c->fov_deg < 10.0f) c->fov_deg = 45.0f;
    if (c->near_z  <= 0.0f) c->near_z  = 0.005f;

    const float cy = cosf(c->yaw);
    const float sy = sinf(c->yaw);
    const float cp = cosf(c->pitch);
    const float sp = sinf(c->pitch);

    c->eye[0] = c->target[0] + c->dist * cp * sy;
    c->eye[1] = c->target[1] + c->dist * sp;
    c->eye[2] = c->target[2] + c->dist * cp * cy;

    float fx = c->target[0] - c->eye[0];
    float fy = c->target[1] - c->eye[1];
    float fz = c->target[2] - c->eye[2];
    const float fl = sqrtf(fx * fx + fy * fy + fz * fz);
    if (fl > 1.0e-6f) {
        const float inv = 1.0f / fl;
        c->fwd[0] = fx * inv;
        c->fwd[1] = fy * inv;
        c->fwd[2] = fz * inv;
    } else {
        c->fwd[0] = 0.0f;
        c->fwd[1] = 0.0f;
        c->fwd[2] = -1.0f;
    }

    // right = normalize(cross(fwd, world_up(0,1,0)))
    float rx = -c->fwd[2];
    float ry =  0.0f;
    float rz =  c->fwd[0];
    const float rl = sqrtf(rx * rx + rz * rz);
    if (rl > 1.0e-6f) {
        rx /= rl;
        rz /= rl;
    } else {
        rx = 1.0f;
        rz = 0.0f;
    }
    c->right[0] = rx;
    c->right[1] = ry;
    c->right[2] = rz;

    // up = cross(right, fwd)
    c->up[0] = c->right[1] * c->fwd[2] - c->right[2] * c->fwd[1];
    c->up[1] = c->right[2] * c->fwd[0] - c->right[0] * c->fwd[2];
    c->up[2] = c->right[0] * c->fwd[1] - c->right[1] * c->fwd[0];

    const float half_rad = c->fov_deg * (3.14159265358979323846f / 360.0f);
    c->focal_len = 1.0f / tanf(half_rad);
}

void gold_orbit_cam_drag(GoldOrbitCam *c, float dx_px, float dy_px) {
    if (c == nullptr) {
        return;
    }
    c->yaw   -= dx_px * 0.0075f;
    c->pitch += dy_px * 0.0075f;
    gold_orbit_cam_update(c);
}

void gold_orbit_cam_zoom(GoldOrbitCam *c, float wheel_delta, float min_dist, float max_dist) {
    if (c == nullptr) {
        return;
    }
    c->dist *= powf(0.88f, wheel_delta);
    if (c->dist < min_dist) c->dist = min_dist;
    if (c->dist > max_dist) c->dist = max_dist;
    gold_orbit_cam_update(c);
}

static void destroy_depth_slot(VulkanContext *vk, GoldDepthSlot *s) {
    if (s->view != VK_NULL_HANDLE) {
        vkDestroyImageView(vk->device, s->view, nullptr);
    }
    if (s->image != VK_NULL_HANDLE) {
        vkDestroyImage(vk->device, s->image, nullptr);
    }
    if (s->memory != VK_NULL_HANDLE) {
        vkFreeMemory(vk->device, s->memory, nullptr);
    }
    *s = (GoldDepthSlot){0};
}

VkImageView gold_depth_ring_acquire(VulkanContext *vk, GoldDepthRing *ring,
                                    uint32_t slot_idx, uint32_t w, uint32_t h) {
    if (vk == nullptr || ring == nullptr || w == 0u || h == 0u) {
        return VK_NULL_HANDLE;
    }
    GoldDepthSlot *s = &ring->slots[slot_idx & 3u];
    if (s->view != VK_NULL_HANDLE && s->w == w && s->h == h) {
        return s->view;
    }
    destroy_depth_slot(vk, s);

    const VkImageCreateInfo ici = {
        .sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType     = VK_IMAGE_TYPE_2D,
        .format        = VK_FORMAT_D32_SFLOAT,
        .extent        = {w, h, 1u},
        .mipLevels     = 1u,
        .arrayLayers   = 1u,
        .samples       = VK_SAMPLE_COUNT_1_BIT,
        .tiling        = VK_IMAGE_TILING_OPTIMAL,
        .usage         = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
        .sharingMode   = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (vkCreateImage(vk->device, &ici, nullptr, &s->image) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    VkMemoryRequirements req = {0};
    vkGetImageMemoryRequirements(vk->device, s->image, &req);
    uint32_t mem_type = UINT32_MAX;
    if (vulkan_find_memory_type(vk, req.memoryTypeBits,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                &mem_type) != VULKAN_SUCCESS) {
        destroy_depth_slot(vk, s);
        return VK_NULL_HANDLE;
    }
    const VkMemoryAllocateInfo mai = {
        .sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize  = req.size,
        .memoryTypeIndex = mem_type,
    };
    if (vkAllocateMemory(vk->device, &mai, nullptr, &s->memory) != VK_SUCCESS ||
        vkBindImageMemory(vk->device, s->image, s->memory, 0u) != VK_SUCCESS) {
        destroy_depth_slot(vk, s);
        return VK_NULL_HANDLE;
    }
    const VkImageViewCreateInfo vci = {
        .sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image            = s->image,
        .viewType         = VK_IMAGE_VIEW_TYPE_2D,
        .format           = VK_FORMAT_D32_SFLOAT,
        .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u},
    };
    if (vkCreateImageView(vk->device, &vci, nullptr, &s->view) != VK_SUCCESS) {
        destroy_depth_slot(vk, s);
        return VK_NULL_HANDLE;
    }
    s->w = w;
    s->h = h;
    return s->view;
}

void gold_depth_ring_shutdown(VulkanContext *vk, GoldDepthRing *ring) {
    if (vk == nullptr || ring == nullptr) {
        return;
    }
    for (uint32_t i = 0u; i < 4u; ++i) {
        destroy_depth_slot(vk, &ring->slots[i]);
    }
}

void gold_cmd_compute_barrier(VkCommandBuffer cmd) {
    const VkMemoryBarrier2 mb = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    };
    const VkDependencyInfo dep = {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1u,
        .pMemoryBarriers    = &mb,
    };
    vkCmdPipelineBarrier2(cmd, &dep);
}

int gold_prefix_sum_init(VulkanContext *vk, GoldPrefixSumGpu *ps, uint32_t max_elements) {
    if (vk == nullptr || ps == nullptr || max_elements == 0u) {
        return -1;
    }
    *ps = (GoldPrefixSumGpu){0};
    const uint32_t max_blocks = (max_elements + 255u) / 256u;
    ps->max_blocks = max_blocks > 0u ? max_blocks : 1u;

    const VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset     = 0u,
        .size       = sizeof(GoldPrefixSumPush),
    };
    const VkPipelineLayoutCreateInfo lci = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1u,
        .pPushConstantRanges    = &pcr,
    };
    if (vkCreatePipelineLayout(vk->device, &lci, nullptr, &ps->layout) != VK_SUCCESS) {
        return -1;
    }

    const VulkanComputePipeEx pex = {
        .spv                    = k_gold_prefix_sum_spv,
        .spv_bytes              = sizeof(k_gold_prefix_sum_spv),
        .layout                 = ps->layout,
        .required_subgroup_size = ENG_HW_PREFERRED_SUBGROUP_SIZE,
        .require_full_subgroups = (ENG_HW_PREFERRED_SUBGROUP_SIZE != 0u),
    };
    ps->pipe = vulkan_compute_pipeline_ex(vk, &pex);
    if (ps->pipe == VK_NULL_HANDLE) {
        gold_prefix_sum_shutdown(vk, ps);
        return -1;
    }
    if (da_buffer_create(vk, (VkDeviceSize)ps->max_blocks * sizeof(uint32_t),
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, &ps->block_sums) != 0) {
        gold_prefix_sum_shutdown(vk, ps);
        return -1;
    }
    ps->ready = true;
    return 0;
}

void gold_prefix_sum_shutdown(VulkanContext *vk, GoldPrefixSumGpu *ps) {
    if (ps == nullptr) {
        return;
    }
    if (vk != nullptr) {
        if (ps->block_sums.buffer != VK_NULL_HANDLE) {
            da_buffer_destroy(vk, &ps->block_sums);
        }
        if (ps->pipe != VK_NULL_HANDLE) {
            vulkan_pipe_release(vk, ps->pipe);
        }
        if (ps->layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(vk->device, ps->layout, nullptr);
        }
    }
    *ps = (GoldPrefixSumGpu){0};
}

void gold_prefix_sum_record(const VulkanContext *vk, VkCommandBuffer cmd,
                            const GoldPrefixSumGpu *ps,
                            VkDeviceAddress counts_bda,
                            VkDeviceAddress offsets_bda,
                            uint32_t count,
                            uint32_t init_offset,
                            bool clear_counts) {
    if (vk == nullptr || ps == nullptr || !ps->ready || count == 0u) {
        return;
    }
    const uint32_t num_blocks = (count + 255u) / 256u;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ps->pipe);

    // Pass 0: parallel per-block exclusive scan across all Iris Xe EUs
    GoldPrefixSumPush pc = {
        .counts_bda     = counts_bda,
        .offsets_bda    = offsets_bda,
        .block_sums_bda = ps->block_sums.address,
        .count          = count,
        .init_offset    = init_offset,
        .pass_id        = 0u,
        .clear_counts   = clear_counts ? 1u : 0u,
    };
    vulkan_cmd_push(cmd, ps->layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof pc, &pc);
    vkCmdDispatch(cmd, num_blocks, 1u, 1u);

    if (num_blocks == 1u && init_offset == 0u) {
        return;
    }

    // Pass 1: scan block sums (+ inject init_offset cleanly)
    gold_cmd_compute_barrier(cmd);
    pc.count   = num_blocks;
    pc.pass_id = 1u;
    vulkan_cmd_push(cmd, ps->layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof pc, &pc);
    vkCmdDispatch(cmd, 1u, 1u, 1u);

    // Pass 2: add scanned block offsets in parallel
    gold_cmd_compute_barrier(cmd);
    pc.count   = count;
    pc.pass_id = 2u;
    vulkan_cmd_push(cmd, ps->layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof pc, &pc);
    vkCmdDispatch(cmd, num_blocks, 1u, 1u);
}
