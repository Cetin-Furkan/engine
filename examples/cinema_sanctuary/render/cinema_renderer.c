#include "render/cinema_renderer.h"
#include "gold/gold_cpu.h"
#include "hw_config.h"
#include "vulkan/memory.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ------------------------------------------------------------------ #embed SPIR-V 1.6 Shaders

alignas(uint32_t) static const unsigned char k_shadow_vert_spv[] = {
#embed "shadow_depth.vert.spv"
};
alignas(uint32_t) static const unsigned char k_arch_vert_spv[] = {
#embed "arch.vert.spv"
};
alignas(uint32_t) static const unsigned char k_arch_frag_spv[] = {
#embed "arch.frag.spv"
};
alignas(uint32_t) static const unsigned char k_flora_vert_spv[] = {
#embed "flora.vert.spv"
};
alignas(uint32_t) static const unsigned char k_flora_frag_spv[] = {
#embed "flora.frag.spv"
};
alignas(uint32_t) static const unsigned char k_water_vert_spv[] = {
#embed "water.vert.spv"
};
alignas(uint32_t) static const unsigned char k_water_frag_spv[] = {
#embed "water.frag.spv"
};
alignas(uint32_t) static const unsigned char k_motes_vert_spv[] = {
#embed "motes.vert.spv"
};
alignas(uint32_t) static const unsigned char k_motes_frag_spv[] = {
#embed "motes.frag.spv"
};
alignas(uint32_t) static const unsigned char k_vol_rays_spv[] = {
#embed "vol_rays.comp.spv"
};
alignas(uint32_t) static const unsigned char k_vol_blur_spv[] = {
#embed "vol_blur.comp.spv"
};
alignas(uint32_t) static const unsigned char k_dof_coc_spv[] = {
#embed "dof_coc.comp.spv"
};
alignas(uint32_t) static const unsigned char k_dof_bokeh_spv[] = {
#embed "dof_bokeh.comp.spv"
};
alignas(uint32_t) static const unsigned char k_bloom_down_spv[] = {
#embed "bloom_down.comp.spv"
};
alignas(uint32_t) static const unsigned char k_bloom_up_spv[] = {
#embed "bloom_up.comp.spv"
};
alignas(uint32_t) static const unsigned char k_post_vert_spv[] = {
#embed "cinema_post.vert.spv"
};
alignas(uint32_t) static const unsigned char k_post_frag_spv[] = {
#embed "cinema_post.frag.spv"
};

// ------------------------------------------------------------------ Push Constant ABIs

typedef struct PushUboVerts {
    uint64_t ubo_bda;
    uint64_t verts_bda;
} PushUboVerts;

typedef struct PushFlora {
    uint64_t ubo_bda;
    uint64_t verts_bda;
    uint64_t insts_bda;
    uint64_t vis_ids_bda;
} PushFlora;

typedef struct PushVolRays {
    uint64_t ubo_bda;
    uint32_t w;
    uint32_t h;
} PushVolRays;

typedef struct PushVolBlur {
    uint32_t w;
    uint32_t h;
    uint32_t dir_x;
    uint32_t dir_y;
} PushVolBlur;

typedef struct PushBloomDown {
    uint32_t dst_w;
    uint32_t dst_h;
    uint32_t first_mip;
    float    threshold;
} PushBloomDown;

typedef struct PushBloomUp {
    uint32_t dst_w;
    uint32_t dst_h;
    float    radius;
    float    mix_w;
} PushBloomUp;

typedef struct PushPost {
    uint64_t ubo_bda;
} PushPost;

// ------------------------------------------------------------------ Math Helpers (Row-Major matching Slang)

static void vec3_norm(float v[3]) {
    float l = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (l > 1e-7f) {
        float inv = 1.0f / l;
        v[0] *= inv; v[1] *= inv; v[2] *= inv;
    }
}

static void vec3_cross(const float a[3], const float b[3], float out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

static float vec3_dot(const float a[3], const float b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// Row-major Reverse-Z Perspective * LookAt (clip.y = -vy*fl for Vulkan +Y down, clip.z = 1 at near -> 0 at far)
static void build_view_proj_revz(const float eye[3], const float target[3],
                                 float fov_deg, float aspect, float near_z, float far_z,
                                 float out_vp[16], float out_r[3], float out_u[3], float out_f[3]) {
    float f[3] = { target[0] - eye[0], target[1] - eye[1], target[2] - eye[2] };
    vec3_norm(f);
    const float world_up[3] = { 0.0f, 1.0f, 0.0f };
    // Right-handed +Z forward view basis: right = cross(world_up, fwd) so +X is screen right when looking down +Z!
    float r[3];
    vec3_cross(world_up, f, r);
    vec3_norm(r);
    float u[3];
    vec3_cross(f, r, u);
    vec3_norm(u);

    memcpy(out_r, r, sizeof r);
    memcpy(out_u, u, sizeof u);
    memcpy(out_f, f, sizeof f);

    const float rad = fov_deg * 0.5f * 3.14159265358979323846f / 180.0f;
    const float fl  = 1.0f / tanf(rad);
    const float sx  = fl / fmaxf(aspect, 0.1f);
    const float sy  = -fl; // Vulkan NDC +Y down
    const float a   = -near_z / (far_z - near_z);
    const float b   = (near_z * far_z) / (far_z - near_z);

    const float tx = -vec3_dot(r, eye);
    const float ty = -vec3_dot(u, eye);
    const float tz = -vec3_dot(f, eye);

    // Row 0: sx * (dot(r, p) + tx)
    out_vp[0]  = sx * r[0]; out_vp[1]  = sx * r[1]; out_vp[2]  = sx * r[2]; out_vp[3]  = sx * tx;
    // Row 1: sy * (dot(u, p) + ty)
    out_vp[4]  = sy * u[0]; out_vp[5]  = sy * u[1]; out_vp[6]  = sy * u[2]; out_vp[7]  = sy * ty;
    // Row 2: a * (dot(f, p) + tz) + b
    out_vp[8]  = a  * f[0]; out_vp[9]  = a  * f[1]; out_vp[10] = a  * f[2]; out_vp[11] = a  * tz + b;
    // Row 3: dot(f, p) + tz
    out_vp[12] =      f[0]; out_vp[13] =      f[1]; out_vp[14] =      f[2]; out_vp[15] =      tz;
}

// Row-major Orthographic Reverse-Z Shadow VP (1.0 at z_near closest to light -> 0.0 at z_far)
static void build_shadow_ortho_revz(const float sun_dir[3], const float center[3],
                                    float half_w, float half_h, float z_near, float z_far,
                                    float out_vp[16]) {
    float f[3] = { -sun_dir[0], -sun_dir[1], -sun_dir[2] };
    vec3_norm(f);
    const float ref[3] = { 0.0f, 0.0f, 1.0f };
    float r[3];
    vec3_cross(ref, f, r);
    vec3_norm(r);
    float u[3];
    vec3_cross(f, r, u);
    vec3_norm(u);

    float eye[3] = { center[0] + sun_dir[0] * 10.0f,
                     center[1] + sun_dir[1] * 10.0f,
                     center[2] + sun_dir[2] * 10.0f };
    const float tx = -vec3_dot(r, eye);
    const float ty = -vec3_dot(u, eye);
    const float tz = -vec3_dot(f, eye);

    const float sx =  1.0f / half_w;
    const float sy = -1.0f / half_h;
    const float sz = -1.0f / (z_far - z_near);
    const float oz =  z_far / (z_far - z_near); // at lz = z_near -> 1.0; at lz = z_far -> 0.0!

    out_vp[0]  = sx * r[0]; out_vp[1]  = sx * r[1]; out_vp[2]  = sx * r[2]; out_vp[3]  = sx * tx;
    out_vp[4]  = sy * u[0]; out_vp[5]  = sy * u[1]; out_vp[6]  = sy * u[2]; out_vp[7]  = sy * ty;
    out_vp[8]  = sz * f[0]; out_vp[9]  = sz * f[1]; out_vp[10] = sz * f[2]; out_vp[11] = sz * tz + oz;
    out_vp[12] = 0.0f;      out_vp[13] = 0.0f;      out_vp[14] = 0.0f;      out_vp[15] = 1.0f;
}

static void mat4_invert_f64(const float m_in[16], float out[16]) {
    double a[4][8];
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            a[r][c]     = (double)m_in[r * 4 + c];
            a[r][c + 4] = (r == c) ? 1.0 : 0.0;
        }
    }
    for (int i = 0; i < 4; ++i) {
        int piv = i;
        double mx = fabs(a[i][i]);
        for (int r = i + 1; r < 4; ++r) {
            if (fabs(a[r][i]) > mx) {
                mx = fabs(a[r][i]);
                piv = r;
            }
        }
        if (piv != i) {
            for (int c = 0; c < 8; ++c) {
                double tmp = a[i][c];
                a[i][c] = a[piv][c];
                a[piv][c] = tmp;
            }
        }
        double diag = a[i][i];
        if (fabs(diag) < 1e-12) diag = 1e-12;
        double inv_d = 1.0 / diag;
        for (int c = 0; c < 8; ++c) a[i][c] *= inv_d;
        for (int r = 0; r < 4; ++r) {
            if (r == i) continue;
            double f = a[r][i];
            for (int c = 0; c < 8; ++c) a[r][c] -= f * a[i][c];
        }
    }
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            out[r * 4 + c] = (float)a[r][c + 4];
        }
    }
}

// ------------------------------------------------------------------ Image & Barrier Helpers

static int create_img(VulkanContext *vk, uint32_t w, uint32_t h, VkFormat fmt,
                      VkImageUsageFlags usage, VkImageAspectFlags aspect, CinemaImg *out) {
    *out = (CinemaImg){0};
    const VkImageCreateInfo ici = {
        .sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType     = VK_IMAGE_TYPE_2D,
        .format        = fmt,
        .extent        = { w, h, 1u },
        .mipLevels     = 1u,
        .arrayLayers   = 1u,
        .samples       = VK_SAMPLE_COUNT_1_BIT,
        .tiling        = VK_IMAGE_TILING_OPTIMAL,
        .usage         = usage,
        .sharingMode   = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (vkCreateImage(vk->device, &ici, nullptr, &out->image) != VK_SUCCESS) {
        return -1;
    }
    VkMemoryRequirements req = {0};
    vkGetImageMemoryRequirements(vk->device, out->image, &req);
    uint32_t mt = UINT32_MAX;
    if (vulkan_find_memory_type(vk, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &mt) != VULKAN_SUCCESS) {
        vkDestroyImage(vk->device, out->image, nullptr);
        *out = (CinemaImg){0};
        return -1;
    }
    const VkMemoryAllocateInfo mai = {
        .sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize  = req.size,
        .memoryTypeIndex = mt,
    };
    if (vkAllocateMemory(vk->device, &mai, nullptr, &out->memory) != VK_SUCCESS ||
        vkBindImageMemory(vk->device, out->image, out->memory, 0u) != VK_SUCCESS) {
        if (out->memory != VK_NULL_HANDLE) vkFreeMemory(vk->device, out->memory, nullptr);
        vkDestroyImage(vk->device, out->image, nullptr);
        *out = (CinemaImg){0};
        return -1;
    }
    const VkImageViewCreateInfo vci = {
        .sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image            = out->image,
        .viewType         = VK_IMAGE_VIEW_TYPE_2D,
        .format           = fmt,
        .subresourceRange = { aspect, 0u, 1u, 0u, 1u },
    };
    if (vkCreateImageView(vk->device, &vci, nullptr, &out->view) != VK_SUCCESS) {
        vkFreeMemory(vk->device, out->memory, nullptr);
        vkDestroyImage(vk->device, out->image, nullptr);
        *out = (CinemaImg){0};
        return -1;
    }
    out->format = fmt;
    out->width  = w;
    out->height = h;
    out->layout = VK_IMAGE_LAYOUT_UNDEFINED;
    return 0;
}

static void destroy_img(VulkanContext *vk, CinemaImg *img) {
    if (vk == nullptr || img == nullptr) return;
    if (img->view   != VK_NULL_HANDLE) vkDestroyImageView(vk->device, img->view, nullptr);
    if (img->image  != VK_NULL_HANDLE) vkDestroyImage(vk->device, img->image, nullptr);
    if (img->memory != VK_NULL_HANDLE) vkFreeMemory(vk->device, img->memory, nullptr);
    *img = (CinemaImg){0};
}

static void transition_img(VkCommandBuffer cmd, CinemaImg *img, VkImageAspectFlags aspect,
                           VkPipelineStageFlags2 src_st, VkAccessFlags2 src_ac,
                           VkPipelineStageFlags2 dst_st, VkAccessFlags2 dst_ac,
                           VkImageLayout new_layout) {
    const VkImageMemoryBarrier2 bar = {
        .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask        = (img->layout == VK_IMAGE_LAYOUT_UNDEFINED) ? VK_PIPELINE_STAGE_2_NONE : src_st,
        .srcAccessMask       = (img->layout == VK_IMAGE_LAYOUT_UNDEFINED) ? VK_ACCESS_2_NONE : src_ac,
        .dstStageMask        = dst_st,
        .dstAccessMask       = dst_ac,
        .oldLayout           = img->layout,
        .newLayout           = new_layout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image               = img->image,
        .subresourceRange    = { aspect, 0u, 1u, 0u, 1u },
    };
    const VkDependencyInfo dep = {
        .sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = 1u,
        .pImageMemoryBarriers    = &bar,
    };
    vkCmdPipelineBarrier2(cmd, &dep);
    img->layout = new_layout;
}

static VkDescriptorSetLayout make_push_dsl(VulkanContext *vk, const VkDescriptorSetLayoutBinding *b, uint32_t n) {
    const VkDescriptorSetLayoutCreateInfo ci = {
        .sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .flags        = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
        .bindingCount = n,
        .pBindings    = b,
    };
    VkDescriptorSetLayout out = VK_NULL_HANDLE;
    (void)vkCreateDescriptorSetLayout(vk->device, &ci, nullptr, &out);
    return out;
}

static VkPipelineLayout make_pl(VulkanContext *vk, VkDescriptorSetLayout dsl,
                                VkShaderStageFlags stages, uint32_t push_bytes) {
    const VkPushConstantRange pr = {
        .stageFlags = stages,
        .offset     = 0u,
        .size       = push_bytes,
    };
    const VkPipelineLayoutCreateInfo ci = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount         = (dsl != VK_NULL_HANDLE) ? 1u : 0u,
        .pSetLayouts            = (dsl != VK_NULL_HANDLE) ? &dsl : nullptr,
        .pushConstantRangeCount = (push_bytes > 0u) ? 1u : 0u,
        .pPushConstantRanges    = (push_bytes > 0u) ? &pr : nullptr,
    };
    VkPipelineLayout out = VK_NULL_HANDLE;
    (void)vkCreatePipelineLayout(vk->device, &ci, nullptr, &out);
    return out;
}

static VkPipeline make_comp(const VulkanContext *vk, const void *spv, size_t bytes, VkPipelineLayout pl) {
    const VulkanComputePipeEx desc = {
        .spv                    = spv,
        .spv_bytes              = bytes,
        .layout                 = pl,
        .required_subgroup_size = ENG_HW_PREFERRED_SUBGROUP_SIZE,
        .require_full_subgroups = (ENG_HW_PREFERRED_SUBGROUP_SIZE != 0u),
    };
    return vulkan_compute_pipeline_ex(vk, &desc);
}

static int upload_static_buf(VulkanContext *vk, const void *data, VkDeviceSize bytes, DaBuffer *out) {
    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (da_buffer_create(vk, bytes, usage, true, out) != 0 || out->map == nullptr) {
        return -1;
    }
    memcpy(out->map, data, (size_t)bytes);
    return 0;
}

// ------------------------------------------------------------------ Resize Targets

static void destroy_resize_targets(VulkanContext *vk, CinemaRenderer *r) {
    destroy_img(vk, &r->hdr_img);
    destroy_img(vk, &r->depth_img);
    destroy_img(vk, &r->vol_a);
    destroy_img(vk, &r->vol_b);
    destroy_img(vk, &r->dof_coc_img);
    destroy_img(vk, &r->dof_bokeh_img);
    for (uint32_t i = 0u; i < CINEMA_BLOOM_MIPS; ++i) {
        destroy_img(vk, &r->bloom_down[i]);
    }
    for (uint32_t i = 0u; i < CINEMA_BLOOM_MIPS - 1u; ++i) {
        destroy_img(vk, &r->bloom_up[i]);
    }
    r->target_w = 0u;
    r->target_h = 0u;
}

static int ensure_resize_targets(VulkanContext *vk, CinemaRenderer *r, uint32_t w, uint32_t h) {
    if (r->target_w == w && r->target_h == h && r->hdr_img.image != VK_NULL_HANDLE) {
        return 0;
    }
    if (r->hdr_img.image != VK_NULL_HANDLE) {
        (void)vkDeviceWaitIdle(vk->device);
        destroy_resize_targets(vk, r);
    }
    const VkImageUsageFlags hdr_use = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    const VkImageUsageFlags dep_use = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    const VkImageUsageFlags rw_use  = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

    const uint32_t hw = (w + 1u) / 2u;
    const uint32_t hh = (h + 1u) / 2u;

    if (create_img(vk, w,  h,  VK_FORMAT_R16G16B16A16_SFLOAT, hdr_use, VK_IMAGE_ASPECT_COLOR_BIT, &r->hdr_img) != 0 ||
        create_img(vk, w,  h,  VK_FORMAT_D32_SFLOAT,          dep_use, VK_IMAGE_ASPECT_DEPTH_BIT, &r->depth_img) != 0 ||
        create_img(vk, hw, hh, VK_FORMAT_R16G16B16A16_SFLOAT, rw_use,  VK_IMAGE_ASPECT_COLOR_BIT, &r->vol_a) != 0 ||
        create_img(vk, hw, hh, VK_FORMAT_R16G16B16A16_SFLOAT, rw_use,  VK_IMAGE_ASPECT_COLOR_BIT, &r->vol_b) != 0 ||
        create_img(vk, hw, hh, VK_FORMAT_R16G16B16A16_SFLOAT, rw_use,  VK_IMAGE_ASPECT_COLOR_BIT, &r->dof_coc_img) != 0 ||
        create_img(vk, hw, hh, VK_FORMAT_R16G16B16A16_SFLOAT, rw_use,  VK_IMAGE_ASPECT_COLOR_BIT, &r->dof_bokeh_img) != 0) {
        destroy_resize_targets(vk, r);
        return -1;
    }

    uint32_t bw = hw, bh = hh;
    for (uint32_t i = 0u; i < CINEMA_BLOOM_MIPS; ++i) {
        if (create_img(vk, bw, bh, VK_FORMAT_R16G16B16A16_SFLOAT, rw_use, VK_IMAGE_ASPECT_COLOR_BIT, &r->bloom_down[i]) != 0) {
            destroy_resize_targets(vk, r);
            return -1;
        }
        if (i < CINEMA_BLOOM_MIPS - 1u) {
            if (create_img(vk, bw, bh, VK_FORMAT_R16G16B16A16_SFLOAT, rw_use, VK_IMAGE_ASPECT_COLOR_BIT, &r->bloom_up[i]) != 0) {
                destroy_resize_targets(vk, r);
                return -1;
            }
        }
        bw = (bw > 2u) ? (bw / 2u) : 1u;
        bh = (bh > 2u) ? (bh / 2u) : 1u;
    }
    r->target_w = w;
    r->target_h = h;
    return 0;
}

static void arm_scene_pipes(CinemaRenderer *r) {
    const VkFormat hdr_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
    const VkFormat dep_fmt = VK_FORMAT_D32_SFLOAT;

    const VulkanGfxPipe sh_desc = {
        .vert                 = k_shadow_vert_spv,
        .vert_bytes           = sizeof k_shadow_vert_spv,
        .frag                 = nullptr,
        .frag_bytes           = 0u,
        .layout               = r->pl_shadow,
        .color_format         = VK_FORMAT_UNDEFINED,
        .depth_format         = dep_fmt,
        .samples              = VK_SAMPLE_COUNT_1_BIT,
        .cull                 = VK_CULL_MODE_NONE,
        .depth_test           = VK_TRUE,
        .depth_write          = VK_TRUE,
        .depth_compare        = VK_COMPARE_OP_GREATER_OR_EQUAL,
        .custom_depth_compare = true,
        .blend                = VK_FALSE,
    };
    vulkan_gfx_arm(&r->gfx_shadow, &sh_desc, VK_FORMAT_UNDEFINED, nullptr);

    const VulkanGfxPipe arch_desc = {
        .vert                 = k_arch_vert_spv,
        .vert_bytes           = sizeof k_arch_vert_spv,
        .frag                 = k_arch_frag_spv,
        .frag_bytes           = sizeof k_arch_frag_spv,
        .layout               = r->pl_arch,
        .color_format         = hdr_fmt,
        .depth_format         = dep_fmt,
        .samples              = VK_SAMPLE_COUNT_1_BIT,
        .cull                 = VK_CULL_MODE_NONE,
        .depth_test           = VK_TRUE,
        .depth_write          = VK_TRUE,
        .depth_compare        = VK_COMPARE_OP_GREATER_OR_EQUAL,
        .custom_depth_compare = true,
        .blend                = VK_FALSE,
    };
    vulkan_gfx_arm(&r->gfx_arch, &arch_desc, hdr_fmt, nullptr);

    const VulkanGfxPipe flora_desc = {
        .vert                 = k_flora_vert_spv,
        .vert_bytes           = sizeof k_flora_vert_spv,
        .frag                 = k_flora_frag_spv,
        .frag_bytes           = sizeof k_flora_frag_spv,
        .layout               = r->pl_flora,
        .color_format         = hdr_fmt,
        .depth_format         = dep_fmt,
        .samples              = VK_SAMPLE_COUNT_1_BIT,
        .cull                 = VK_CULL_MODE_NONE,
        .depth_test           = VK_TRUE,
        .depth_write          = VK_TRUE,
        .depth_compare        = VK_COMPARE_OP_GREATER_OR_EQUAL,
        .custom_depth_compare = true,
        .blend                = VK_FALSE,
    };
    vulkan_gfx_arm(&r->gfx_flora, &flora_desc, hdr_fmt, nullptr);

    const VulkanGfxPipe water_desc = {
        .vert                 = k_water_vert_spv,
        .vert_bytes           = sizeof k_water_vert_spv,
        .frag                 = k_water_frag_spv,
        .frag_bytes           = sizeof k_water_frag_spv,
        .layout               = r->pl_water,
        .color_format         = hdr_fmt,
        .depth_format         = dep_fmt,
        .samples              = VK_SAMPLE_COUNT_1_BIT,
        .cull                 = VK_CULL_MODE_NONE,
        .depth_test           = VK_TRUE,
        .depth_write          = VK_TRUE,
        .depth_compare        = VK_COMPARE_OP_GREATER_OR_EQUAL,
        .custom_depth_compare = true,
        .blend                = VK_FALSE,
    };
    vulkan_gfx_arm(&r->gfx_water, &water_desc, hdr_fmt, nullptr);

    const VulkanGfxPipe motes_desc = {
        .vert                 = k_motes_vert_spv,
        .vert_bytes           = sizeof k_motes_vert_spv,
        .frag                 = k_motes_frag_spv,
        .frag_bytes           = sizeof k_motes_frag_spv,
        .layout               = r->pl_motes,
        .color_format         = hdr_fmt,
        .depth_format         = dep_fmt,
        .samples              = VK_SAMPLE_COUNT_1_BIT,
        .cull                 = VK_CULL_MODE_NONE,
        .depth_test           = VK_TRUE,
        .depth_write          = VK_FALSE,
        .depth_compare        = VK_COMPARE_OP_GREATER_OR_EQUAL,
        .custom_depth_compare = true,
        .blend                = VK_TRUE,
    };
    vulkan_gfx_arm(&r->gfx_motes, &motes_desc, hdr_fmt, nullptr);
}

static void arm_post_pipe(VulkanContext *vk, CinemaRenderer *r, VkFormat swap_fmt) {
    if (r->armed_swap_fmt == swap_fmt && r->gfx_post.armed) {
        return;
    }
    vulkan_gfx_disarm(vk, &r->gfx_post);
    const VulkanGfxPipe post_desc = {
        .vert         = k_post_vert_spv,
        .vert_bytes   = sizeof k_post_vert_spv,
        .frag         = k_post_frag_spv,
        .frag_bytes   = sizeof k_post_frag_spv,
        .layout       = r->pl_post,
        .color_format = swap_fmt,
        .depth_format = VK_FORMAT_UNDEFINED,
        .samples      = VK_SAMPLE_COUNT_1_BIT,
        .cull         = VK_CULL_MODE_NONE,
        .depth_test   = VK_FALSE,
        .depth_write  = VK_FALSE,
        .blend        = VK_FALSE,
    };
    vulkan_gfx_arm(&r->gfx_post, &post_desc, swap_fmt, nullptr);
    r->armed_swap_fmt = swap_fmt;
}

// ------------------------------------------------------------------ Init / Shutdown

int cinema_renderer_init(VulkanContext *vk, CinemaRenderer *r, const SanctuaryGeometry *geo) {
    if (vk == nullptr || r == nullptr || geo == nullptr) {
        return -1;
    }
    *r = (CinemaRenderer){0};

    // Upload static 3D world & botanical buffers + 4-slot UBO ring into unified BDA pool
    const VkBufferUsageFlags ubo_use = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                       VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (da_buffer_create(vk, 4u * 512u, ubo_use, true, &r->ubo_ring) != 0 || r->ubo_ring.map == nullptr ||
        upload_static_buf(vk, geo->arch_verts,  (VkDeviceSize)geo->arch_vert_count  * sizeof(ArchVertex),    &r->arch_buf)  != 0 ||
        upload_static_buf(vk, geo->flora_verts, (VkDeviceSize)geo->flora_vert_count * sizeof(FloraVertex),   &r->flora_vbuf)!= 0 ||
        upload_static_buf(vk, geo->flora_insts, (VkDeviceSize)geo->flora_inst_count * sizeof(FloraInstance), &r->flora_ibuf)!= 0 ||
        upload_static_buf(vk, geo->water_verts, (VkDeviceSize)geo->water_vert_count * sizeof(WaterVertex),   &r->water_buf) != 0 ||
        upload_static_buf(vk, geo->mote_insts,  (VkDeviceSize)geo->mote_inst_count  * sizeof(MoteInstance),  &r->mote_buf)  != 0) {
        cinema_renderer_shutdown(vk, r);
        return -1;
    }
    r->arch_vert_count  = geo->arch_vert_count;
    r->water_vert_count = geo->water_vert_count;
    r->mote_count       = geo->mote_inst_count;
    r->flora_inst_count = geo->flora_inst_count;
    r->flora_vert_count = geo->flora_vert_count;

    // Initialize reusable Gold 100% GPU-Driven Rendering & Two-Phase Hi-Z Occlusion Culler!
    if (gold_gpu_driven_init(vk, &r->gpu_driven, geo->flora_inst_count, FLORA_BUCKET_COUNT) != 0 ||
        gold_gpu_driven_upload_scene(vk, &r->gpu_driven,
                                     geo->flora_cull, geo->flora_inst_count,
                                     geo->flora_buckets, FLORA_BUCKET_COUNT) != 0) {
        cinema_renderer_shutdown(vk, r);
        return -1;
    }

    // Fixed Shadow Map target (1536x1536 D32_SFLOAT)
    if (create_img(vk, CINEMA_SHADOW_DIM, CINEMA_SHADOW_DIM, VK_FORMAT_D32_SFLOAT,
                   VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                   VK_IMAGE_ASPECT_DEPTH_BIT, &r->shadow_img) != 0) {
        cinema_renderer_shutdown(vk, r);
        return -1;
    }

    // Samplers
    const VkSamplerCreateInfo lin_ci = {
        .sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter    = VK_FILTER_LINEAR,
        .minFilter    = VK_FILTER_LINEAR,
        .mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
    };
    const VkSamplerCreateInfo near_ci = {
        .sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter    = VK_FILTER_NEAREST,
        .minFilter    = VK_FILTER_NEAREST,
        .mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
    };
    if (vkCreateSampler(vk->device, &lin_ci,  nullptr, &r->samp_linear)  != VK_SUCCESS ||
        vkCreateSampler(vk->device, &near_ci, nullptr, &r->samp_nearest) != VK_SUCCESS) {
        cinema_renderer_shutdown(vk, r);
        return -1;
    }

    // Push Descriptor Set Layouts
    const VkDescriptorSetLayoutBinding b_1s[1] = {
        { 0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
    };
    const VkDescriptorSetLayoutBinding b_1to1[2] = {
        { 0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
    };
    const VkDescriptorSetLayoutBinding b_2to1[3] = {
        { 0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 2u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
    };
    const VkDescriptorSetLayoutBinding b_post4[4] = {
        { 0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 3u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
    };
    r->dsl_1samp = make_push_dsl(vk, b_1s,    1u);
    r->dsl_1to1  = make_push_dsl(vk, b_1to1,  2u);
    r->dsl_2to1  = make_push_dsl(vk, b_2to1,  3u);
    r->dsl_post4 = make_push_dsl(vk, b_post4, 4u);

    // Pipeline Layouts
    const VkShaderStageFlags vf = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    r->pl_shadow     = make_pl(vk, VK_NULL_HANDLE, VK_SHADER_STAGE_VERTEX_BIT,  sizeof(PushUboVerts));
    r->pl_arch       = make_pl(vk, r->dsl_1samp,   vf,                          sizeof(PushUboVerts));
    r->pl_flora      = make_pl(vk, r->dsl_1samp,   vf,                          sizeof(PushFlora));
    r->pl_water      = make_pl(vk, VK_NULL_HANDLE, vf,                          sizeof(PushUboVerts));
    r->pl_motes      = make_pl(vk, r->dsl_1samp,   vf,                          sizeof(PushUboVerts));
    r->pl_vol_rays   = make_pl(vk, r->dsl_2to1,    VK_SHADER_STAGE_COMPUTE_BIT, sizeof(PushVolRays));
    r->pl_vol_blur   = make_pl(vk, r->dsl_1to1,    VK_SHADER_STAGE_COMPUTE_BIT, sizeof(PushVolBlur));
    r->pl_dof_coc    = make_pl(vk, r->dsl_2to1,    VK_SHADER_STAGE_COMPUTE_BIT, sizeof(PushVolRays));
    r->pl_dof_bokeh  = make_pl(vk, r->dsl_1to1,    VK_SHADER_STAGE_COMPUTE_BIT, sizeof(PushVolRays));
    r->pl_bloom_down = make_pl(vk, r->dsl_1to1,    VK_SHADER_STAGE_COMPUTE_BIT, sizeof(PushBloomDown));
    r->pl_bloom_up   = make_pl(vk, r->dsl_2to1,    VK_SHADER_STAGE_COMPUTE_BIT, sizeof(PushBloomUp));
    r->pl_post       = make_pl(vk, r->dsl_post4,   VK_SHADER_STAGE_FRAGMENT_BIT, sizeof(PushPost));

    // Compute Pipelines (Wave16 full-subgroups on Iris Xe!)
    r->comp_vol_rays   = make_comp(vk, k_vol_rays_spv,   sizeof k_vol_rays_spv,   r->pl_vol_rays);
    r->comp_vol_blur   = make_comp(vk, k_vol_blur_spv,   sizeof k_vol_blur_spv,   r->pl_vol_blur);
    r->comp_dof_coc    = make_comp(vk, k_dof_coc_spv,    sizeof k_dof_coc_spv,    r->pl_dof_coc);
    r->comp_dof_bokeh  = make_comp(vk, k_dof_bokeh_spv,  sizeof k_dof_bokeh_spv,  r->pl_dof_bokeh);
    r->comp_bloom_down = make_comp(vk, k_bloom_down_spv, sizeof k_bloom_down_spv, r->pl_bloom_down);
    r->comp_bloom_up   = make_comp(vk, k_bloom_up_spv,   sizeof k_bloom_up_spv,   r->pl_bloom_up);

    if (r->comp_vol_rays == VK_NULL_HANDLE || r->comp_vol_blur == VK_NULL_HANDLE ||
        r->comp_dof_coc == VK_NULL_HANDLE || r->comp_dof_bokeh == VK_NULL_HANDLE ||
        r->comp_bloom_down == VK_NULL_HANDLE || r->comp_bloom_up == VK_NULL_HANDLE) {
        cinema_renderer_shutdown(vk, r);
        return -1;
    }

    arm_scene_pipes(r);
    if (gold_ui_init(vk, &r->ui) != 0) {
        cinema_renderer_shutdown(vk, r);
        return -1;
    }

    printf("[CinemaSanctuary] Tier 3 GPU-Driven Cinema Armed: arch=%u verts, flora=%u insts (%u buckets / %u 3D verts, vkCmdDrawIndirectCount + 2-Phase Hi-Z), water=%u verts, motes=%u | Shadow=%ux%u + 48-step VolRays + 28-tap Bokeh DoF + AgX | HW=%s\n",
           r->arch_vert_count, r->flora_inst_count, FLORA_BUCKET_COUNT, r->flora_vert_count,
           r->water_vert_count, r->mote_count,
           CINEMA_SHADOW_DIM, CINEMA_SHADOW_DIM, gold_profile_name());
    fflush(stdout);

    r->ready = true;
    return 0;
}

void cinema_renderer_shutdown(VulkanContext *vk, CinemaRenderer *r) {
    if (r == nullptr) return;
    if (vk != nullptr && vk->device != VK_NULL_HANDLE) {
        (void)vkDeviceWaitIdle(vk->device);
        gold_gpu_driven_shutdown(vk, &r->gpu_driven);
        gold_ui_shutdown(vk, &r->ui);
        destroy_resize_targets(vk, r);
        destroy_img(vk, &r->shadow_img);

        vulkan_gfx_disarm(vk, &r->gfx_shadow);
        vulkan_gfx_disarm(vk, &r->gfx_arch);
        vulkan_gfx_disarm(vk, &r->gfx_flora);
        vulkan_gfx_disarm(vk, &r->gfx_water);
        vulkan_gfx_disarm(vk, &r->gfx_motes);
        vulkan_gfx_disarm(vk, &r->gfx_post);

        vulkan_pipe_release(vk, r->comp_vol_rays);
        vulkan_pipe_release(vk, r->comp_vol_blur);
        vulkan_pipe_release(vk, r->comp_dof_coc);
        vulkan_pipe_release(vk, r->comp_dof_bokeh);
        vulkan_pipe_release(vk, r->comp_bloom_down);
        vulkan_pipe_release(vk, r->comp_bloom_up);

        VkPipelineLayout pls[] = {
            r->pl_shadow, r->pl_arch, r->pl_flora, r->pl_water, r->pl_motes,
            r->pl_vol_rays, r->pl_vol_blur, r->pl_dof_coc, r->pl_dof_bokeh,
            r->pl_bloom_down, r->pl_bloom_up, r->pl_post,
        };
        for (size_t i = 0; i < sizeof pls / sizeof pls[0]; ++i) {
            if (pls[i] != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, pls[i], nullptr);
        }
        VkDescriptorSetLayout dsls[] = { r->dsl_1samp, r->dsl_1to1, r->dsl_2to1, r->dsl_post4 };
        for (size_t i = 0; i < sizeof dsls / sizeof dsls[0]; ++i) {
            if (dsls[i] != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(vk->device, dsls[i], nullptr);
        }
        if (r->samp_linear  != VK_NULL_HANDLE) vkDestroySampler(vk->device, r->samp_linear,  nullptr);
        if (r->samp_nearest != VK_NULL_HANDLE) vkDestroySampler(vk->device, r->samp_nearest, nullptr);

        da_buffer_destroy(vk, &r->ubo_ring);
        da_buffer_destroy(vk, &r->arch_buf);
        da_buffer_destroy(vk, &r->flora_vbuf);
        da_buffer_destroy(vk, &r->flora_ibuf);
        da_buffer_destroy(vk, &r->water_buf);
        da_buffer_destroy(vk, &r->mote_buf);
    }
    *r = (CinemaRenderer){0};
}

// ------------------------------------------------------------------ Push Descriptor Helper

static void push_1samp(const VulkanContext *vk, VkCommandBuffer cmd, VkPipelineLayout pl, VkSampler s, VkImageView v) {
    const VkDescriptorImageInfo di = { .sampler = s, .imageView = v, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    const VkWriteDescriptorSet w   = { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0u, .descriptorCount = 1u,
                                       .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di };
    vulkan_cmd_push_descriptors(vk, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0u, 1u, &w);
}

static void push_1to1(const VulkanContext *vk, VkCommandBuffer cmd, VkPipelineLayout pl, VkSampler s, VkImageView src, VkImageView dst) {
    const VkDescriptorImageInfo di[2] = {
        { .sampler = s, .imageView = src, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        { .imageView = dst, .imageLayout = VK_IMAGE_LAYOUT_GENERAL },
    };
    const VkWriteDescriptorSet w[2] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0u, .descriptorCount = 1u,
          .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di[0] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1u, .descriptorCount = 1u,
          .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di[1] },
    };
    vulkan_cmd_push_descriptors(vk, cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0u, 2u, w);
}

static void push_2to1(const VulkanContext *vk, VkCommandBuffer cmd, VkPipelineLayout pl, VkSampler s0, VkImageView v0,
                      VkSampler s1, VkImageView v1, VkImageView dst) {
    const VkDescriptorImageInfo di[3] = {
        { .sampler = s0, .imageView = v0, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        { .sampler = s1, .imageView = v1, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        { .imageView = dst, .imageLayout = VK_IMAGE_LAYOUT_GENERAL },
    };
    const VkWriteDescriptorSet w[3] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0u, .descriptorCount = 1u,
          .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di[0] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1u, .descriptorCount = 1u,
          .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di[1] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2u, .descriptorCount = 1u,
          .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di[2] },
    };
    vulkan_cmd_push_descriptors(vk, cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0u, 3u, w);
}

// ------------------------------------------------------------------ Offscreen Multi-Pass HDR Pipeline

void cinema_renderer_render_hdr(VulkanContext *vk, VkCommandBuffer cmd,
                                CinemaRenderer *r,
                                const float cam_eye[3], const float cam_target[3],
                                float fov_deg, float time_s,
                                const CinemaSettings *cfg,
                                uint32_t width, uint32_t height) {
    r->frame_ready = false;
    if (vk == nullptr || r == nullptr || !r->ready || cfg == nullptr || width == 0u || height == 0u) {
        return;
    }
    if (ensure_resize_targets(vk, r, width, height) != 0 ||
        gold_gpu_driven_ensure_hiz(vk, &r->gpu_driven, width, height) != 0) {
        return;
    }

    // 1. Write Frame UBO into 4-slot BDA ring (safe before bda_transient_begin_frame!)
    if (r->ubo_ring.map == nullptr || r->ubo_ring.address == 0ull) {
        return;
    }
    const uint32_t slot_off = (r->frame_idx & 3u) * 512u;
    const BdaSlice ubo_sl   = {
        .cpu = (uint8_t *)r->ubo_ring.map + slot_off,
        .gpu = r->ubo_ring.address + slot_off,
    };

    const float aspect = (float)width / (float)height;
    const float near_z = 0.12f;
    const float far_z  = 32.0f;

    CinemaFrameUbo ubo = {0};
    float cam_r[3], cam_u[3], cam_f[3];
    build_view_proj_revz(cam_eye, cam_target, fov_deg, aspect, near_z, far_z,
                         ubo.view_proj, cam_r, cam_u, cam_f);
    mat4_invert_f64(ubo.view_proj, ubo.inv_view_proj);

    // Primary diagonal overhead sunlight shaft (upper-right -> down-left bathing full stair width & meadow!)
    float sun_yaw = cfg->sun_yaw_offset;
    float sx = 0.31f * cosf(sun_yaw) - 0.24f * sinf(sun_yaw);
    float sz = 0.31f * sinf(sun_yaw) + 0.24f * cosf(sun_yaw);
    float sun_dir[3] = { sx, 0.905f, sz };
    vec3_norm(sun_dir);

    const float sh_cen[3] = { -0.15f, 2.20f, 6.20f };
    build_shadow_ortho_revz(sun_dir, sh_cen, 5.4f, 6.2f, 0.5f, 22.0f, ubo.shadow_vp);

    const float tan_half = tanf(fov_deg * 0.5f * 3.14159265358979323846f / 180.0f);
    ubo.cam_pos_time[0]  = cam_eye[0]; ubo.cam_pos_time[1]  = cam_eye[1]; ubo.cam_pos_time[2]  = cam_eye[2]; ubo.cam_pos_time[3]  = time_s;
    ubo.cam_fwd_near[0]  = cam_f[0];   ubo.cam_fwd_near[1]  = cam_f[1];   ubo.cam_fwd_near[2]  = cam_f[2];   ubo.cam_fwd_near[3]  = near_z;
    ubo.cam_right_far[0] = cam_r[0];   ubo.cam_right_far[1] = cam_r[1];   ubo.cam_right_far[2] = cam_r[2];   ubo.cam_right_far[3] = far_z;
    ubo.cam_up_fov[0]    = cam_u[0];   ubo.cam_up_fov[1]    = cam_u[1];   ubo.cam_up_fov[2]    = cam_u[2];   ubo.cam_up_fov[3]    = tan_half;
    ubo.sun_dir_int[0]   = sun_dir[0]; ubo.sun_dir_int[1]   = sun_dir[1]; ubo.sun_dir_int[2]   = sun_dir[2]; ubo.sun_dir_int[3]   = 7.2f;
    ubo.water_params[0]  = 4.92f;      // Overhead water plane Y
    ubo.water_params[1]  = 0.072f;     // Liquid wave amplitude
    ubo.water_params[2]  = 1.35f;      // Caustic filament intensity
    ubo.water_params[3]  = 0.082f;     // Submerged emerald-teal fog density
    ubo.dof_params[0]    = cfg->focus_dist; // Focus plane locked on mid-meadow & stairs (~4.8m)
    ubo.dof_params[1]    = 3.45f;      // Shallow 50mm f/1.4 cinema aperture CoC scale
    ubo.dof_params[2]    = 13.0f;      // Max bokeh radius in half-res px (~26 full-res px!)
    ubo.dof_params[3]    = cfg->dof_on ? 1.0f : 0.0f;
    ubo.post_params[0]   = cfg->exposure;
    ubo.post_params[1]   = 0.30f;      // Optical halation bloom strength
    ubo.post_params[2]   = 1.80f;      // Volumetric god-rays intensity
    ubo.post_params[3]   = 0.34f;      // Optical lens vignette

    uint32_t fmask = 0u;
    if (cfg->volumetrics_on) fmask |= 1u;
    if (cfg->dof_on)         fmask |= 2u;
    if (cfg->caustics_on)    fmask |= 4u;
    if (cfg->water_on)       fmask |= 8u;
    if (cfg->motes_on)       fmask |= 16u;
    ubo.flags[0] = fmask;
    ubo.flags[1] = width;
    ubo.flags[2] = height;
    ubo.flags[3] = r->frame_idx++;

    memcpy(ubo_sl.cpu, &ubo, sizeof ubo);
    r->last_ubo_bda = ubo_sl.gpu;

    // ------------------------------------------------------------------ PASS 1: Shadow Map (1536x1536 Reverse-Z)
    transition_img(cmd, &r->shadow_img, VK_IMAGE_ASPECT_DEPTH_BIT,
                   VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                   VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                   VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                   VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
    {
        const VkRenderingAttachmentInfo datt = {
            .sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView   = r->shadow_img.view,
            .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .loadOp      = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp     = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue  = { .depthStencil = { .depth = 0.0f, .stencil = 0u } },
        };
        const VkRenderingInfo ri = {
            .sType            = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea       = { .extent = { CINEMA_SHADOW_DIM, CINEMA_SHADOW_DIM } },
            .layerCount       = 1u,
            .pDepthAttachment = &datt,
        };
        vkCmdBeginRendering(cmd, &ri);
        const VkViewport vp = { 0.0f, 0.0f, (float)CINEMA_SHADOW_DIM, (float)CINEMA_SHADOW_DIM, 0.0f, 1.0f };
        const VkRect2D   sc = { { 0, 0 }, { CINEMA_SHADOW_DIM, CINEMA_SHADOW_DIM } };
        vkCmdSetViewport(cmd, 0u, 1u, &vp);
        vkCmdSetScissor(cmd, 0u, 1u, &sc);
        if (vulkan_gfx_bind(vk, cmd, &r->gfx_shadow)) {
            const PushUboVerts p = { ubo_sl.gpu, r->arch_buf.address };
            vulkan_cmd_push(cmd, r->pl_shadow, VK_SHADER_STAGE_VERTEX_BIT, sizeof p, &p);
            vkCmdDraw(cmd, r->arch_vert_count, 1u, 0u, 0u);
        }
        vkCmdEndRendering(cmd);
    }

    transition_img(cmd, &r->shadow_img, VK_IMAGE_ASPECT_DEPTH_BIT,
                   VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                   VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    // ------------------------------------------------------------------ PASS 2a: Single-Build Two-Phase GPU-Driven Pass
    // Phase 1 GPU Cull (Frustum + Temporal Full-Scene Hi-Z + SubPx + Dual-LOD) runs BEFORE vkCmdBeginRendering!
    // Then Architecture + Phase-1 Flora (1x vkCmdDrawIndirectCount) draw in ONE unified render pass!
    gold_gpu_driven_cull_phase1(vk, cmd, &r->gpu_driven, ubo.view_proj, cam_eye, near_z, 2.05f, cfg->hiz_cull_on);

    transition_img(cmd, &r->hdr_img, VK_IMAGE_ASPECT_COLOR_BIT,
                   VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                   VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    transition_img(cmd, &r->depth_img, VK_IMAGE_ASPECT_DEPTH_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                   VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                   VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
    const VkViewport vp = { 0.0f, 0.0f, (float)width, (float)height, 0.0f, 1.0f };
    const VkRect2D   sc = { { 0, 0 }, { width, height } };
    {
        const VkRenderingAttachmentInfo catt = {
            .sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView   = r->hdr_img.view,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp      = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp     = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue  = { .color = { .float32 = { 0.005f, 0.018f, 0.020f, 1.0f } } },
        };
        const VkRenderingAttachmentInfo datt = {
            .sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView   = r->depth_img.view,
            .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .loadOp      = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp     = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue  = { .depthStencil = { .depth = 0.0f, .stencil = 0u } },
        };
        const VkRenderingInfo ri = {
            .sType                = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea           = { .extent = { width, height } },
            .layerCount           = 1u,
            .colorAttachmentCount = 1u,
            .pColorAttachments    = &catt,
            .pDepthAttachment     = &datt,
        };
        vkCmdBeginRendering(cmd, &ri);
        vkCmdSetViewport(cmd, 0u, 1u, &vp);
        vkCmdSetScissor(cmd, 0u, 1u, &sc);

        // 2a-1: Corridor tiled walls, 2-flight concrete stairs, stringers, landing, handrail & mossy floor
        if (vulkan_gfx_bind(vk, cmd, &r->gfx_arch)) {
            push_1samp(vk, cmd, r->pl_arch, r->samp_nearest, r->shadow_img.view);
            const PushUboVerts p = { ubo_sl.gpu, r->arch_buf.address };
            vulkan_cmd_push(cmd, r->pl_arch, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, sizeof p, &p);
            vkCmdDraw(cmd, r->arch_vert_count, 1u, 0u, 0u);
        }

        // 2a-2: 100% GPU-Driven Phase-1 Flora Draw — 1x vkCmdDrawIndirectCount across 102,400 instances & 28 buckets!
        if (vulkan_gfx_bind(vk, cmd, &r->gfx_flora)) {
            push_1samp(vk, cmd, r->pl_flora, r->samp_nearest, r->shadow_img.view);
            const PushFlora pf = {
                .ubo_bda     = ubo_sl.gpu,
                .verts_bda   = r->flora_vbuf.address,
                .insts_bda   = r->flora_ibuf.address,
                .vis_ids_bda = gold_gpu_driven_vis_ids_p1_bda(&r->gpu_driven),
            };
            vulkan_cmd_push(cmd, r->pl_flora, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, sizeof pf, &pf);
            gold_gpu_driven_draw_phase1(vk, cmd, &r->gpu_driven);
        }
        vkCmdEndRendering(cmd);
    }

    // ------------------------------------------------------------------ PASS 2b: Single Exact Hi-Z Build + Phase-2 Rescue + Water + Motes
    transition_img(cmd, &r->depth_img, VK_IMAGE_ASPECT_DEPTH_BIT,
                   VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                   VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    gold_gpu_driven_cull_phase2(vk, cmd, &r->gpu_driven, r->depth_img.view, cfg->hiz_cull_on);

    transition_img(cmd, &r->hdr_img, VK_IMAGE_ASPECT_COLOR_BIT,
                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    transition_img(cmd, &r->depth_img, VK_IMAGE_ASPECT_DEPTH_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                   VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                   VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
    {
        const VkRenderingAttachmentInfo catt = {
            .sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView   = r->hdr_img.view,
            .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .loadOp      = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp     = VK_ATTACHMENT_STORE_OP_STORE,
        };
        const VkRenderingAttachmentInfo datt = {
            .sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView   = r->depth_img.view,
            .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .loadOp      = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp     = VK_ATTACHMENT_STORE_OP_STORE,
        };
        const VkRenderingInfo ri = {
            .sType                = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea           = { .extent = { width, height } },
            .layerCount           = 1u,
            .colorAttachmentCount = 1u,
            .pColorAttachments    = &catt,
            .pDepthAttachment     = &datt,
        };
        vkCmdBeginRendering(cmd, &ri);
        vkCmdSetViewport(cmd, 0u, 1u, &vp);
        vkCmdSetScissor(cmd, 0u, 1u, &sc);

        // Phase-2 Disocclusion Rescue (1x vkCmdDrawIndirectCount, 0 draws when camera is steady!)
        if (vulkan_gfx_bind(vk, cmd, &r->gfx_flora)) {
            push_1samp(vk, cmd, r->pl_flora, r->samp_nearest, r->shadow_img.view);
            const PushFlora pf2 = {
                .ubo_bda     = ubo_sl.gpu,
                .verts_bda   = r->flora_vbuf.address,
                .insts_bda   = r->flora_ibuf.address,
                .vis_ids_bda = gold_gpu_driven_vis_ids_p2_bda(&r->gpu_driven),
            };
            vulkan_cmd_push(cmd, r->pl_flora, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, sizeof pf2, &pf2);
            gold_gpu_driven_draw_phase2(vk, cmd, &r->gpu_driven);
        }

        // Overhead Gerstner-Rippled Snell's Window Water Surface
        if (cfg->water_on && vulkan_gfx_bind(vk, cmd, &r->gfx_water)) {
            const PushUboVerts p = { ubo_sl.gpu, r->water_buf.address };
            vulkan_cmd_push(cmd, r->pl_water, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, sizeof p, &p);
            vkCmdDraw(cmd, r->water_vert_count, 1u, 0u, 0u);
        }

        // 900 Illuminated Drifting Underwater Dust / Spore Motes
        if (cfg->motes_on && vulkan_gfx_bind(vk, cmd, &r->gfx_motes)) {
            push_1samp(vk, cmd, r->pl_motes, r->samp_nearest, r->shadow_img.view);
            const PushUboVerts p = { ubo_sl.gpu, r->mote_buf.address };
            vulkan_cmd_push(cmd, r->pl_motes, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, sizeof p, &p);
            vkCmdDraw(cmd, 6u, r->mote_count, 0u, 0u);
        }

        vkCmdEndRendering(cmd);
    }

    gold_gpu_driven_end_frame(&r->gpu_driven, ubo.view_proj);

    transition_img(cmd, &r->hdr_img, VK_IMAGE_ASPECT_COLOR_BIT,
                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                   VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    transition_img(cmd, &r->depth_img, VK_IMAGE_ASPECT_DEPTH_BIT,
                   VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    const uint32_t hw = r->vol_a.width;
    const uint32_t hh = r->vol_a.height;
    const uint32_t gx = (hw + 15u) / 16u;
    const uint32_t gy = (hh + 3u) / 4u;

    // ------------------------------------------------------------------ PASS 3: 48-Step Volumetric God-Rays + Bilateral Blur
    transition_img(cmd, &r->vol_a, VK_IMAGE_ASPECT_COLOR_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                   VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   VK_IMAGE_LAYOUT_GENERAL);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r->comp_vol_rays);
    push_2to1(vk, cmd, r->pl_vol_rays, r->samp_nearest, r->depth_img.view,
              r->samp_nearest, r->shadow_img.view, r->vol_a.view);
    {
        const PushVolRays pv = { ubo_sl.gpu, hw, hh };
        vulkan_cmd_push(cmd, r->pl_vol_rays, VK_SHADER_STAGE_COMPUTE_BIT, sizeof pv, &pv);
        vkCmdDispatch(cmd, gx, gy, 1u);
    }

    // Horizontal bilateral blur vol_a -> vol_b
    transition_img(cmd, &r->vol_a, VK_IMAGE_ASPECT_COLOR_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    transition_img(cmd, &r->vol_b, VK_IMAGE_ASPECT_COLOR_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   VK_IMAGE_LAYOUT_GENERAL);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r->comp_vol_blur);
    push_1to1(vk, cmd, r->pl_vol_blur, r->samp_linear, r->vol_a.view, r->vol_b.view);
    {
        const PushVolBlur pb = { hw, hh, 1u, 0u };
        vulkan_cmd_push(cmd, r->pl_vol_blur, VK_SHADER_STAGE_COMPUTE_BIT, sizeof pb, &pb);
        vkCmdDispatch(cmd, gx, gy, 1u);
    }

    // Vertical bilateral blur vol_b -> vol_a
    transition_img(cmd, &r->vol_b, VK_IMAGE_ASPECT_COLOR_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    transition_img(cmd, &r->vol_a, VK_IMAGE_ASPECT_COLOR_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   VK_IMAGE_LAYOUT_GENERAL);
    push_1to1(vk, cmd, r->pl_vol_blur, r->samp_linear, r->vol_b.view, r->vol_a.view);
    {
        const PushVolBlur pb = { hw, hh, 0u, 1u };
        vulkan_cmd_push(cmd, r->pl_vol_blur, VK_SHADER_STAGE_COMPUTE_BIT, sizeof pb, &pb);
        vkCmdDispatch(cmd, gx, gy, 1u);
    }
    transition_img(cmd, &r->vol_a, VK_IMAGE_ASPECT_COLOR_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    // ------------------------------------------------------------------ PASS 4: Physical Bokeh Depth-of-Field
    transition_img(cmd, &r->dof_coc_img, VK_IMAGE_ASPECT_COLOR_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   VK_IMAGE_LAYOUT_GENERAL);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r->comp_dof_coc);
    push_2to1(vk, cmd, r->pl_dof_coc, r->samp_linear, r->hdr_img.view,
              r->samp_nearest, r->depth_img.view, r->dof_coc_img.view);
    {
        const PushVolRays pc = { ubo_sl.gpu, hw, hh };
        vulkan_cmd_push(cmd, r->pl_dof_coc, VK_SHADER_STAGE_COMPUTE_BIT, sizeof pc, &pc);
        vkCmdDispatch(cmd, gx, gy, 1u);
    }

    transition_img(cmd, &r->dof_coc_img, VK_IMAGE_ASPECT_COLOR_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    transition_img(cmd, &r->dof_bokeh_img, VK_IMAGE_ASPECT_COLOR_BIT,
                   VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   VK_IMAGE_LAYOUT_GENERAL);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r->comp_dof_bokeh);
    push_1to1(vk, cmd, r->pl_dof_bokeh, r->samp_linear, r->dof_coc_img.view, r->dof_bokeh_img.view);
    {
        const PushVolRays pb = { ubo_sl.gpu, hw, hh };
        vulkan_cmd_push(cmd, r->pl_dof_bokeh, VK_SHADER_STAGE_COMPUTE_BIT, sizeof pb, &pb);
        vkCmdDispatch(cmd, gx, gy, 1u);
    }
    transition_img(cmd, &r->dof_bokeh_img, VK_IMAGE_ASPECT_COLOR_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    // ------------------------------------------------------------------ PASS 5: 5-Mip Karis Bloom Pyramid
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r->comp_bloom_down);
    for (uint32_t m = 0u; m < CINEMA_BLOOM_MIPS; ++m) {
        CinemaImg *dst = &r->bloom_down[m];
        VkImageView src_v = (m == 0u) ? r->hdr_img.view : r->bloom_down[m - 1u].view;
        transition_img(cmd, dst, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_IMAGE_LAYOUT_GENERAL);
        push_1to1(vk, cmd, r->pl_bloom_down, r->samp_linear, src_v, dst->view);
        const PushBloomDown pd = { dst->width, dst->height, (m == 0u) ? 1u : 0u, 0.72f };
        vulkan_cmd_push(cmd, r->pl_bloom_down, VK_SHADER_STAGE_COMPUTE_BIT, sizeof pd, &pd);
        vkCmdDispatch(cmd, (dst->width + 15u) / 16u, (dst->height + 3u) / 4u, 1u);
        transition_img(cmd, dst, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r->comp_bloom_up);
    for (int m = (int)CINEMA_BLOOM_MIPS - 2; m >= 0; --m) {
        CinemaImg *dst  = &r->bloom_up[m];
        VkImageView lo_v = (m == (int)CINEMA_BLOOM_MIPS - 2) ? r->bloom_down[m + 1].view : r->bloom_up[m + 1].view;
        VkImageView hi_v = r->bloom_down[m].view;
        transition_img(cmd, dst, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_IMAGE_LAYOUT_GENERAL);
        push_2to1(vk, cmd, r->pl_bloom_up, r->samp_linear, lo_v, r->samp_linear, hi_v, dst->view);
        const PushBloomUp pu = { dst->width, dst->height, 1.35f, 0.72f };
        vulkan_cmd_push(cmd, r->pl_bloom_up, VK_SHADER_STAGE_COMPUTE_BIT, sizeof pu, &pu);
        vkCmdDispatch(cmd, (dst->width + 15u) / 16u, (dst->height + 3u) / 4u, 1u);
        transition_img(cmd, dst, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       (m == 0) ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    r->frame_ready = true;
}

// ------------------------------------------------------------------ Final Composite + Optional HUD

static const char *body_posture_label(float body_m) {
    if (body_m <= 0.42f) return "Prone";
    if (body_m <= 0.70f) return "Crawl";
    if (body_m <= 1.00f) return "Kneel";
    if (body_m <= 1.30f) return "Crouch";
    if (body_m <= 1.62f) return "Low Stand";
    if (body_m <= 1.90f) return "Standing";
    return "Tall";
}

void cinema_renderer_composite(VulkanContext *vk, VkCommandBuffer cmd,
                               CinemaRenderer *r,
                               VkFormat swap_fmt,
                               const CinemaSettings *cfg,
                               uint32_t width, uint32_t height,
                               float time_s, float fps_ema, float gpu_ms) {
    if (vk == nullptr || r == nullptr || !r->ready || !r->frame_ready || cfg == nullptr) {
        return;
    }
    arm_post_pipe(vk, r, swap_fmt);
    if (vulkan_gfx_bind(vk, cmd, &r->gfx_post)) {
        const VkDescriptorImageInfo di[4] = {
            { .sampler = r->samp_linear, .imageView = r->hdr_img.view,       .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
            { .sampler = r->samp_linear, .imageView = r->dof_bokeh_img.view, .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
            { .sampler = r->samp_linear, .imageView = r->vol_a.view,         .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
            { .sampler = r->samp_linear, .imageView = r->bloom_up[0].view,   .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        };
        const VkWriteDescriptorSet w[4] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0u, .descriptorCount = 1u,
              .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di[0] },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1u, .descriptorCount = 1u,
              .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di[1] },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2u, .descriptorCount = 1u,
              .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di[2] },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3u, .descriptorCount = 1u,
              .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di[3] },
        };
        vulkan_cmd_push_descriptors(vk, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r->pl_post, 0u, 4u, w);
        const PushPost pp = { r->last_ubo_bda };
        vulkan_cmd_push(cmd, r->pl_post, VK_SHADER_STAGE_FRAGMENT_BIT, sizeof pp, &pp);
        vkCmdDraw(cmd, 3u, 1u, 0u, 0u);
    }

    const bool draw_toast = (!cfg->show_hud && cfg->height_toast_s > 0.0f);
    if (cfg->show_hud || draw_toast) {
        gold_ui_begin(&r->ui);
        const float fill[4]   = { 0.03f, 0.06f, 0.07f, 0.72f };
        const float border[4] = { 0.28f, 0.72f, 0.68f, 0.48f };
        const float title[4]  = { 0.88f, 0.98f, 0.94f, 1.00f };
        const float accent[4] = { 0.45f, 0.88f, 0.80f, 1.00f };
        const float muted[4]  = { 0.72f, 0.82f, 0.80f, 0.90f };

        if (cfg->show_hud) {
            GoldGpuDrivenStats gd = {0};
            gold_gpu_driven_read_stats(&r->gpu_driven, &gd);
            const uint32_t vis_tot = gd.p1_visible + gd.p2_visible;
            const uint32_t hiz_tot = gd.arch_hiz_culled;

            gold_ui_rect(&r->ui, 16.0f, 16.0f, 548.0f, 174.0f, fill, border, 10.0f, 1.2f, 10.0f);
            gold_ui_text(&r->ui, "CINEMA SANCTUARY  |  100% GPU-DRIVEN TIER 3 [v0.4.0]",
                         28.0f, 38.0f, 14.0f, GOLD_ALIGN_LEFT, title);

            char l1[160], l2[160], l3[160], l4[160], l5[160];
            snprintf(l1, sizeof l1, "VolRays:%s  BokehDoF:%s  HiZ-Cull:%s  SnellWater:%s",
                     cfg->volumetrics_on ? "ON" : "OFF", cfg->dof_on ? "ON" : "OFF",
                     cfg->hiz_cull_on ? "ON" : "OFF", cfg->water_on ? "ON" : "OFF");
            snprintf(l2, sizeof l2, "GPU: %.2f ms  |  FPS: %.0f  |  Focus: %.2fm  |  HW: %s",
                     (double)gpu_ms, (double)fps_ema, (double)cfg->focus_dist, gold_profile_name());
            snprintf(l3, sizeof l3, "Body Height: %.2f m (%s)  |  Eye: %.2f m  [0.30..2.00 m]",
                     (double)cfg->body_height, body_posture_label(cfg->body_height),
                     (double)cfg->eye_height);
            snprintf(l4, sizeof l4, "GPU-Driven: %u / %u vis (LOD0:%u  LOD1:%u)  |  IndirectDraws: P1=%u P2=%u",
                     vis_tot, gd.total_instances ? gd.total_instances : r->flora_inst_count,
                     gd.lod0_visible, gd.lod1_visible, gd.p1_draw_calls, gd.p2_draw_calls);
            snprintf(l5, sizeof l5, "Culled -> Frustum: %u  |  Hi-Z Occl: %u  |  SubPx: %u",
                     gd.frustum_culled, hiz_tot, gd.subpixel_culled);
            gold_ui_text(&r->ui, l1, 28.0f, 64.0f, 12.0f, GOLD_ALIGN_LEFT, accent);
            gold_ui_text(&r->ui, l2, 28.0f, 86.0f, 12.0f, GOLD_ALIGN_LEFT, muted);
            gold_ui_text(&r->ui, l3, 28.0f, 108.0f, 12.0f, GOLD_ALIGN_LEFT, title);
            gold_ui_text(&r->ui, l4, 28.0f, 132.0f, 11.5f, GOLD_ALIGN_LEFT, accent);
            gold_ui_text(&r->ui, l5, 28.0f, 154.0f, 11.5f, GOLD_ALIGN_LEFT, muted);

            gold_ui_rect(&r->ui, 16.0f, (float)height - 40.0f, 996.0f, 28.0f, fill, border, 7.0f, 1.0f, 6.0f);
            gold_ui_text(&r->ui, "[Arrows] Walk/Climb  [1-7/Z/X/PgUp-Dn] Height 0.3-2.0m  [Drag] Look 360  [O] HiZ-Cull  [V] Vol  [B] DoF  [H] HUD  [R] Reset",
                         28.0f, (float)height - 22.0f, 11.5f, GOLD_ALIGN_LEFT, muted);
        } else {
            // Sleek transient posture height pill at bottom-center (fades cleanly to zero)
            const float a     = fminf(1.0f, cfg->height_toast_s / 0.45f);
            const float pw    = 336.0f;
            const float ph    = 44.0f;
            const float px    = ((float)width - pw) * 0.5f;
            const float py    = (float)height - 62.0f;
            const float tfill[4] = { fill[0],   fill[1],   fill[2],   fill[3] * a };
            const float tbdr[4]  = { border[0], border[1], border[2], border[3] * a };
            const float ttxt[4]  = { title[0],  title[1],  title[2],  title[3] * a };
            const float ttrk[4]  = { 0.14f, 0.24f, 0.26f, 0.65f * a };
            const float tbar[4]  = { accent[0], accent[1], accent[2], 0.92f * a };
            const float none[4]  = { 0.0f, 0.0f, 0.0f, 0.0f };

            gold_ui_rect(&r->ui, px, py, pw, ph, tfill, tbdr, 10.0f, 1.0f, 8.0f);
            char msg[128];
            snprintf(msg, sizeof msg, "Body Height: %.2f m (%s)  |  Eye %.2f m",
                     (double)cfg->body_height, body_posture_label(cfg->body_height),
                     (double)cfg->eye_height);
            gold_ui_text(&r->ui, msg, px + pw * 0.5f, py + 20.0f, 12.0f, GOLD_ALIGN_CENTER, ttxt);

            const float frac = fmaxf(0.0f, fminf(1.0f, (cfg->body_height - 0.30f) / (2.00f - 0.30f)));
            const float bw   = pw - 36.0f;
            gold_ui_rect(&r->ui, px + 18.0f, py + 31.0f, bw, 4.0f, ttrk, none, 2.0f, 0.0f, 0.0f);
            gold_ui_rect(&r->ui, px + 18.0f, py + 31.0f, fmaxf(6.0f, bw * frac), 4.0f, tbar, none, 2.0f, 0.0f, 0.0f);
        }

        gold_ui_flush(vk, cmd, &r->ui, swap_fmt, VK_FORMAT_UNDEFINED, width, height, time_s);
    }
}
