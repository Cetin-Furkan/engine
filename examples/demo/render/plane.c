#include "frame/plane.h"
#include "frame/camera.h"
#include "frame/grid_math.h"
#include "frame/pass.h"
#include "frame/policy.h"
#include "lighting/lighting.h"
#include "vulkan/pipe.h"
#include <math.h>
#include <stddef.h>
#include <stdio.h>

alignas(uint32_t) static const unsigned char k_vert_spv[] = {
#embed "plane.vert.spv"
};
alignas(uint32_t) static const unsigned char k_frag_spv[] = {
#embed "plane.frag.spv"
};

static_assert(sizeof k_vert_spv % 4u == 0u, "plane vert spirv");
static_assert(sizeof k_frag_spv % 4u == 0u, "plane frag spirv");

// One fullscreen triangle, no vertex buffer. The fragment shader paints
// the metric in screen space, so the sheet stays behind the scene at any
// zoom and does not stand up when the camera yaws. Decades still come
// from plane_grid_for. span is not sampled.
typedef struct PlanePush {
    uint32_t width;
    uint32_t height;
    float    cell_med;
    float    level_frac;
    float    origin_x;
    float    origin_y;
    float    zoom;
    float    coarse;
    uint32_t is_3d;
    uint32_t pad0;
    ViewPush view;
} PlanePush;

static_assert(offsetof(PlanePush, cell_med) == 8u, "plane cell_med");
static_assert(offsetof(PlanePush, origin_x) == 16u, "plane origin");
static_assert(offsetof(PlanePush, zoom) == 24u, "plane zoom");
static_assert(offsetof(PlanePush, coarse) == 28u, "plane coarse");
static_assert(offsetof(PlanePush, view) == 40u, "plane view");
static_assert(sizeof(PlanePush) == 88u, "plane push");

static VulkanContext   *s_vk = nullptr;
static VkPipelineLayout s_layout = VK_NULL_HANDLE;
static VulkanGfxLive    s_gfx_lit[3][2];  // [tier 0..2][has_lights 0..1]
static VulkanGfxLive    s_gfx_debug[3];   // [tier 0..2]
static bool             s_logged = false;

static void plane_fail(const char *what, VkResult res) {
    fprintf(stderr, "[Plane Error] %s: %s (%d)\n", what, vulkan_vkresult_to_str(res), (int)res);
}

void plane_shutdown(VulkanContext *vk) {
    for (uint32_t t = 0u; t < 3u; ++t) {
        vulkan_gfx_disarm(vk, &s_gfx_lit[t][0]);
        vulkan_gfx_disarm(vk, &s_gfx_lit[t][1]);
        vulkan_gfx_disarm(vk, &s_gfx_debug[t]);
    }
    s_vk = nullptr;
    if (vk == nullptr || vk->device == VK_NULL_HANDLE) {
        s_layout = VK_NULL_HANDLE;
        return;
    }
    if (s_layout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(vk->device, s_layout, nullptr);
        s_layout = VK_NULL_HANDLE;
    }
}

int plane_init(VulkanContext *vk) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE || vk->physical_device == VK_NULL_HANDLE) {
        return -1;
    }
    s_vk = vk;
    return 0;
}

static bool plane_ensure_ready(void) {
    if (s_layout != VK_NULL_HANDLE) {
        return true;
    }
    if (s_vk == nullptr || s_vk->device == VK_NULL_HANDLE || s_vk->physical_device == VK_NULL_HANDLE) {
        return false;
    }
    VkFormat depth_format = pass_depth_format();
    VkSampleCountFlagBits samples = pass_raster_samples();
    if (depth_format == VK_FORMAT_UNDEFINED || samples == 0) {
        fprintf(stderr, "[Plane Error] The render pass has no depth format yet\n");
        return false;
    }
    if (s_vk->device_info.limits.maxPushConstantsSize < sizeof(PlanePush)) {
        fprintf(stderr, "[Plane Error] Push constants are %u bytes, the plane needs %zu\n",
                s_vk->device_info.limits.maxPushConstantsSize, sizeof(PlanePush));
        return false;
    }

    VkPushConstantRange push = {
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset     = 0,
        .size       = sizeof(PlanePush),
    };
    VkDescriptorSetLayout shadow_dsl = lighting_shadow_set_layout();
    VkPipelineLayoutCreateInfo layout_info = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount         = shadow_dsl != VK_NULL_HANDLE ? 1u : 0u,
        .pSetLayouts            = shadow_dsl != VK_NULL_HANDLE ? &shadow_dsl : nullptr,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges    = &push,
    };
    VkResult res = vkCreatePipelineLayout(s_vk->device, &layout_info, nullptr, &s_layout);
    if (res != VK_SUCCESS) {
        s_layout = VK_NULL_HANDLE;
        plane_fail("vkCreatePipelineLayout", res);
        return false;
    }

    // Drawn first, with depth test and depth write off. Later geometry
    // replaces these pixels. The clear depth is left for the meshes.
    // The pipeline is created on the first draw of this format.
    VulkanGfxPipe gfx = {
        .vert          = k_vert_spv,
        .vert_bytes    = sizeof k_vert_spv,
        .frag          = k_frag_spv,
        .frag_bytes    = sizeof k_frag_spv,
        .layout        = s_layout,
        .depth_format  = depth_format,
        .samples       = samples,
        .cull          = VK_CULL_MODE_NONE,
        .depth_test    = VK_FALSE,
        .depth_write   = VK_FALSE,
        .depth_compare = VK_COMPARE_OP_ALWAYS,
        .blend         = VK_FALSE,
    };
    static const VkSpecializationMapEntry k_plane_spec_maps[3] = {
        { .constantID = 0u, .offset = 0u, .size = sizeof(uint32_t) },
        { .constantID = 1u, .offset = 4u, .size = sizeof(uint32_t) },
        { .constantID = 2u, .offset = 8u, .size = sizeof(uint32_t) },
    };
    for (uint32_t t = 0u; t < 3u; ++t) {
        for (uint32_t hl = 0u; hl < 2u; ++hl) {
            const uint32_t vals[3] = { t, 0u, hl };
            const VkSpecializationInfo spec = {
                .mapEntryCount = 3u,
                .pMapEntries   = k_plane_spec_maps,
                .dataSize      = sizeof vals,
                .pData         = vals,
            };
            vulkan_gfx_arm(&s_gfx_lit[t][hl], &gfx, pass_hdr_format(), &spec);
        }
        const uint32_t dvals[3] = { t, 1u, 1u };
        const VkSpecializationInfo dspec = {
            .mapEntryCount = 3u,
            .pMapEntries   = k_plane_spec_maps,
            .dataSize      = sizeof dvals,
            .pData         = dvals,
        };
        vulkan_gfx_arm(&s_gfx_debug[t], &gfx, pass_hdr_format(), &dspec);
    }
    if (!s_logged) {
        printf("[Plane] Screen-space metric grid behind the scene (live 10^k subdivisions).\n");
        fflush(stdout);
        s_logged = true;
    }
    return true;
}

void plane_draw(VkCommandBuffer cmd, uint32_t width, uint32_t height) {
    if (cmd == VK_NULL_HANDLE || width == 0 || height == 0 || !plane_ensure_ready()) {
        return;
    }
    uint32_t tier = (uint32_t)lighting_get_tier();
    if (tier > 2u) tier = 2u;
    const bool     dbg  = (lighting_debug_view() != LIGHTING_DEBUG_LIT);
    const uint32_t hl   = lighting_active_light_count() > 0u ? 1u : 0u;
    VulkanGfxLive *pipe = dbg ? &s_gfx_debug[tier] : &s_gfx_lit[tier][hl];
    if (!vulkan_gfx_bind(s_vk, cmd, pipe)) {
        return;
    }
    // In 3D/Hybrid mode, plane runs AFTER opaque 3D meshes at z=0.0 (Reverse-Z clear value)
    // with depthCompare=EQUAL so hardware Early-Z skips 100% of pixels covered by opaque objects!
    const bool is_3d = (policy_mode() != MODE_2D);
    vkCmdSetDepthTestEnable(cmd, is_3d ? VK_TRUE : VK_FALSE);
    vkCmdSetDepthWriteEnable(cmd, VK_FALSE);
    vkCmdSetDepthCompareOp(cmd, is_3d ? VK_COMPARE_OP_EQUAL : VK_COMPARE_OP_ALWAYS);

    ViewPush view;
    view_push_fill(&view, 0u);
    PlaneGrid grid = plane_grid_for(width, height, view.zoom);

    PlanePush push = {
        .width      = width,
        .height     = height,
        .cell_med   = grid.cell_med,
        .level_frac = grid.level_frac,
        .origin_x   = plane_grid_wrap(view.cam_x, grid.coarse),
        .origin_y   = plane_grid_wrap(view.cam_y, grid.coarse),
        .zoom       = view.zoom,
        .coarse     = grid.coarse,
        .is_3d      = is_3d ? 1u : 0u,
        .pad0       = 0u,
        .view       = view,
    };
    lighting_bind_shadow(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s_layout);
    vulkan_cmd_push(cmd, s_layout, VK_SHADER_STAGE_FRAGMENT_BIT, sizeof push, &push);
    vkCmdDraw(cmd, 3u, 1u, 0u, 0u);
}
