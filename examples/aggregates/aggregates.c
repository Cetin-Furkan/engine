#include "aggregates.h"
#include "engine/app.h"
#include "gpu/agg_gen.h"
#include "render/renderer.h"
#include "vulkan/bda.h"
#include "vulkan/memory.h"
#include <linux/input-event-codes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct DepthSlot {
    VkImage        image;
    VkDeviceMemory memory;
    VkImageView    view;
} DepthSlot;

static VulkanContext *s_vk         = nullptr;
static AggGpuGen      s_gen        = {0};
static AggAppConfig   s_cfg        = {
    .master_seed     = 1u,
    .focused_stone   = -1,
    .vis_mode        = AGG_VIS_PBR_STUDIO,
    .turntable       = false,
    .turntable_angle = 0.0f,
};
static AggCamera s_cam = {
    .yaw         =  0.00f,
    .pitch       =  0.54f,
    .dist        =  1.42f,
    .target      = { 0.0f, 0.055f, 0.01f },
    .goal_yaw    =  0.00f,
    .goal_pitch  =  0.54f,
    .goal_dist   =  1.42f,
    .goal_target = { 0.0f, 0.055f, 0.01f },
};

static DepthSlot   s_depth[4]      = {0};
static VkSemaphore s_cur_acquire   = VK_NULL_HANDLE;
static uint64_t    s_cur_point     = 0u;
static float       s_clock_s       = 0.0f;
static uint32_t    s_settle_frames = 8u;

// CLI overrides
static int32_t    s_cli_focus   = -1;
static AggVisMode s_cli_vis     = AGG_VIS_PBR_STUDIO;
static uint32_t   s_cli_seed    = 1u;
static bool       s_cli_has_yaw = false;
static float      s_cli_yaw     = 0.0f;
static bool       s_cli_has_pit = false;
static float      s_cli_pitch   = 0.54f;
static bool       s_cli_has_dst = false;
static float      s_cli_dist    = 1.42f;

static void set_camera_for_focus(int32_t idx, bool snap) {
    s_cfg.focused_stone = idx;
    if (idx >= 0 && idx < (int32_t)AGG_STONE_COUNT) {
        const float sx = s_gen.ready ? s_gen.specs_cpu[idx].stage_pos[0] : 0.0f;
        const float sz = s_gen.ready ? s_gen.specs_cpu[idx].stage_pos[2] : 0.0f;
        const float sy = (s_gen.ready && s_gen.stats_valid) ? s_gen.last_stats[idx].center_stage[1] : 0.055f;
        s_cam.goal_target[0] = sx;
        s_cam.goal_target[1] = sy;
        s_cam.goal_target[2] = sz;
        s_cam.goal_dist      = 0.34f;
        s_cam.goal_pitch     = 0.36f;
        s_cam.goal_yaw       = 0.42f;
    } else {
        s_cam.goal_target[0] = 0.0f;
        s_cam.goal_target[1] = 0.055f;
        s_cam.goal_target[2] = 0.01f;
        s_cam.goal_dist      = 1.42f;
        s_cam.goal_pitch     = 0.54f;
        s_cam.goal_yaw       = 0.00f;
    }
    if (snap) {
        s_cam.yaw       = s_cam.goal_yaw;
        s_cam.pitch     = s_cam.goal_pitch;
        s_cam.dist      = s_cam.goal_dist;
        s_cam.target[0] = s_cam.goal_target[0];
        s_cam.target[1] = s_cam.goal_target[1];
        s_cam.target[2] = s_cam.goal_target[2];
    }
    s_settle_frames = 8u;
}

static int agg_configure(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
        if (strncmp(argv[i], "--focus=", 8) == 0) {
            int k = atoi(argv[i] + 8);
            if (k >= 1 && k <= (int)AGG_STONE_COUNT) s_cli_focus = k - 1;
            else s_cli_focus = -1;
        } else if (strncmp(argv[i], "--view=", 7) == 0) {
            const char *v = argv[i] + 7;
            if (strcmp(v, "clay") == 0)      s_cli_vis = AGG_VIS_CLAY_PURE;
            else if (strcmp(v, "wire") == 0) s_cli_vis = AGG_VIS_NORM_WIRE;
            else                             s_cli_vis = AGG_VIS_PBR_STUDIO;
        } else if (strncmp(argv[i], "--seed=", 7) == 0) {
            int sd = atoi(argv[i] + 7);
            if (sd > 0) s_cli_seed = (uint32_t)sd;
        } else if (strncmp(argv[i], "--yaw=", 6) == 0) {
            s_cli_has_yaw = true;
            s_cli_yaw     = strtof(argv[i] + 6, nullptr);
        } else if (strncmp(argv[i], "--pitch=", 8) == 0) {
            s_cli_has_pit = true;
            s_cli_pitch   = strtof(argv[i] + 8, nullptr);
        } else if (strncmp(argv[i], "--dist=", 7) == 0) {
            s_cli_has_dst = true;
            s_cli_dist    = strtof(argv[i] + 7, nullptr);
        }
    }
    return 0;
}

static int agg_create_targets(VulkanContext *vk, EngineTargets *targets,
                              uint32_t width, uint32_t height) {
    if (vk == nullptr || targets == nullptr || width == 0u || height == 0u) {
        return -1;
    }
    int free_idx = -1;
    for (int i = 0; i < 4; ++i) {
        if (s_depth[i].image == VK_NULL_HANDLE) {
            free_idx = i;
            break;
        }
    }
    if (free_idx < 0) {
        return -1;
    }

    VkImageCreateInfo ici = {
        .sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType     = VK_IMAGE_TYPE_2D,
        .format        = VK_FORMAT_D32_SFLOAT,
        .extent        = { .width = width, .height = height, .depth = 1u },
        .mipLevels     = 1u,
        .arrayLayers   = 1u,
        .samples       = VK_SAMPLE_COUNT_1_BIT,
        .tiling        = VK_IMAGE_TILING_OPTIMAL,
        .usage         = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
        .sharingMode   = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkImage img = VK_NULL_HANDLE;
    if (vkCreateImage(vk->device, &ici, nullptr, &img) != VK_SUCCESS) {
        return -1;
    }
    VkMemoryRequirements req = {0};
    vkGetImageMemoryRequirements(vk->device, img, &req);
    uint32_t mem_idx = 0u;
    if (vulkan_find_memory_type(vk, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &mem_idx) != VULKAN_SUCCESS) {
        vkDestroyImage(vk->device, img, nullptr);
        return -1;
    }
    VkMemoryAllocateInfo mai = {
        .sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize  = req.size,
        .memoryTypeIndex = mem_idx,
    };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (vkAllocateMemory(vk->device, &mai, nullptr, &mem) != VK_SUCCESS ||
        vkBindImageMemory(vk->device, img, mem, 0u) != VK_SUCCESS) {
        if (mem != VK_NULL_HANDLE) vkFreeMemory(vk->device, mem, nullptr);
        vkDestroyImage(vk->device, img, nullptr);
        return -1;
    }
    VkImageViewCreateInfo vci = {
        .sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image            = img,
        .viewType         = VK_IMAGE_VIEW_TYPE_2D,
        .format           = VK_FORMAT_D32_SFLOAT,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
            .levelCount = 1u,
            .layerCount = 1u,
        },
    };
    VkImageView view = VK_NULL_HANDLE;
    if (vkCreateImageView(vk->device, &vci, nullptr, &view) != VK_SUCCESS) {
        vkFreeMemory(vk->device, mem, nullptr);
        vkDestroyImage(vk->device, img, nullptr);
        return -1;
    }

    s_depth[free_idx] = (DepthSlot){ .image = img, .memory = mem, .view = view };
    targets->depth_image  = img;
    targets->depth_view   = view;
    targets->depth_format = VK_FORMAT_D32_SFLOAT;
    targets->samples      = VK_SAMPLE_COUNT_1_BIT;
    targets->reverse_z    = true;
    return 0;
}

static void agg_destroy_targets(VulkanContext *vk, EngineTargets *targets) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE || targets == nullptr) {
        return;
    }
    for (int i = 0; i < 4; ++i) {
        if (s_depth[i].image == targets->depth_image && targets->depth_image != VK_NULL_HANDLE) {
            if (s_depth[i].view   != VK_NULL_HANDLE) vkDestroyImageView(vk->device, s_depth[i].view,   nullptr);
            if (s_depth[i].image  != VK_NULL_HANDLE) vkDestroyImage(vk->device,     s_depth[i].image,  nullptr);
            if (s_depth[i].memory != VK_NULL_HANDLE) vkFreeMemory(vk->device,       s_depth[i].memory, nullptr);
            s_depth[i] = (DepthSlot){0};
            break;
        }
    }
    targets->depth_image = VK_NULL_HANDLE;
    targets->depth_view  = VK_NULL_HANDLE;
}

static int agg_init(VulkanContext *vk, RingCqeFn forward_cqe, void *forward_user) {
    (void)forward_cqe;
    (void)forward_user;
    s_vk = vk;
    s_cfg.master_seed   = s_cli_seed;
    s_cfg.vis_mode      = s_cli_vis;
    s_cfg.focused_stone = s_cli_focus;
    s_cfg.turntable     = false;

    if (agg_gpu_gen_init(vk, &s_gen, s_cfg.master_seed) != 0) {
        return -1;
    }
    if (agg_renderer_init(vk) != 0) {
        agg_gpu_gen_shutdown(&s_gen);
        return -1;
    }

    set_camera_for_focus(s_cli_focus, true);
    if (s_cli_has_yaw) { s_cam.yaw = s_cam.goal_yaw = s_cli_yaw; }
    if (s_cli_has_pit) { s_cam.pitch = s_cam.goal_pitch = s_cli_pitch; }
    if (s_cli_has_dst) { s_cam.dist = s_cam.goal_dist = s_cli_dist; }
    return 0;
}

static void agg_shutdown(VulkanContext *vk) {
    agg_renderer_shutdown(vk);
    agg_gpu_gen_shutdown(&s_gen);
    if (vk != nullptr && vk->device != VK_NULL_HANDLE) {
        for (int i = 0; i < 4; ++i) {
            if (s_depth[i].view   != VK_NULL_HANDLE) vkDestroyImageView(vk->device, s_depth[i].view,   nullptr);
            if (s_depth[i].image  != VK_NULL_HANDLE) vkDestroyImage(vk->device,     s_depth[i].image,  nullptr);
            if (s_depth[i].memory != VK_NULL_HANDLE) vkFreeMemory(vk->device,       s_depth[i].memory, nullptr);
            s_depth[i] = (DepthSlot){0};
        }
    }
    s_vk = nullptr;
}

static void agg_clear_color(float rgba[4]) {
    rgba[0] = 0.015f;
    rgba[1] = 0.018f;
    rgba[2] = 0.024f;
    rgba[3] = 1.0f;
}

static void agg_claim_frame(VkSemaphore acquire, uint64_t signal_point) {
    s_cur_acquire = acquire;
    s_cur_point   = signal_point;
    bda_transient_begin_frame(acquire, signal_point);
}

static void agg_prepare_draw(VkCommandBuffer cmd, VkImage depth_image) {
    (void)depth_image;
    agg_gpu_gen_record(&s_gen, cmd, s_cur_acquire, s_cur_point);
}

static void agg_draw(VkCommandBuffer cmd, uint32_t width, uint32_t height, bool live) {
    (void)live;
    agg_renderer_draw(s_vk, cmd, width, height, &s_gen, &s_cfg, &s_cam, s_clock_s);
}

static bool camera_is_moving(void) {
    float err = fabsf(s_cam.goal_yaw - s_cam.yaw) +
                fabsf(s_cam.goal_pitch - s_cam.pitch) +
                fabsf(s_cam.goal_dist - s_cam.dist) +
                fabsf(s_cam.goal_target[0] - s_cam.target[0]) +
                fabsf(s_cam.goal_target[1] - s_cam.target[1]) +
                fabsf(s_cam.goal_target[2] - s_cam.target[2]);
    return err > 0.0005f;
}

static bool agg_advance(uint32_t time_ms, const FrameStep *step) {
    (void)time_ms;
    float dt = (step != nullptr && step->sim_dt_ms > 0u) ? ((float)step->sim_dt_ms * 0.001f) : 0.008f;
    s_clock_s += dt;
    bool moved = false;

    if (s_cfg.turntable) {
        s_cfg.turntable_angle += dt * 0.55f;
        moved = true;
    }
    if (camera_is_moving()) {
        float k = 1.0f - expf(-dt * 11.0f);
        s_cam.yaw       += (s_cam.goal_yaw       - s_cam.yaw)       * k;
        s_cam.pitch     += (s_cam.goal_pitch     - s_cam.pitch)     * k;
        s_cam.dist      += (s_cam.goal_dist      - s_cam.dist)      * k;
        s_cam.target[0] += (s_cam.goal_target[0] - s_cam.target[0]) * k;
        s_cam.target[1] += (s_cam.goal_target[1] - s_cam.target[1]) * k;
        s_cam.target[2] += (s_cam.goal_target[2] - s_cam.target[2]) * k;
        moved = true;
    }
    if (s_settle_frames > 0u) {
        s_settle_frames--;
        moved = true;
    }
    return moved || s_gen.dirty || !s_gen.stats_valid;
}

static bool agg_busy(void) {
    return s_cfg.turntable || camera_is_moving() || s_settle_frames > 0u || s_gen.dirty || !s_gen.stats_valid;
}

static bool agg_click(float ox, float oy) {
    (void)ox; (void)oy;
    return false;
}

static bool agg_drag(float dx, float dy, uint32_t buttons) {
    if ((buttons & (ENG_BUTTON_LEFT | ENG_BUTTON_RIGHT)) != 0u) {
        s_cam.goal_yaw   -= dx * 0.0065f;
        s_cam.goal_pitch += dy * 0.0055f;
        if (s_cam.goal_pitch < 0.06f) s_cam.goal_pitch = 0.06f;
        if (s_cam.goal_pitch > 1.48f) s_cam.goal_pitch = 1.48f;
        s_cam.yaw   = s_cam.goal_yaw;
        s_cam.pitch = s_cam.goal_pitch;
        return true;
    }
    return false;
}

static bool agg_scroll(float steps) {
    s_cam.goal_dist *= (steps > 0.0f) ? 0.90f : 1.11f;
    if (s_cam.goal_dist < 0.16f) s_cam.goal_dist = 0.16f;
    if (s_cam.goal_dist > 2.60f) s_cam.goal_dist = 2.60f;
    return true;
}

static bool agg_key(uint32_t key, EngineKeyContext *ctx) {
    if (key == KEY_ESC || key == KEY_Q) {
        if (key == KEY_ESC && s_cfg.focused_stone >= 0) {
            set_camera_for_focus(-1, false);
            return true;
        }
        engine_request_quit(ctx, "quit key");
        return false;
    }
    if (key == KEY_A || key == KEY_TAB) {
        set_camera_for_focus(-1, false);
        return true;
    }
    if (key >= KEY_1 && key <= KEY_9) {
        set_camera_for_focus((int32_t)(key - KEY_1), false);
        return true;
    }
    if (key == KEY_0) {
        set_camera_for_focus(9, false);
        return true;
    }
    if (key == KEY_RIGHT) {
        int32_t nxt = (s_cfg.focused_stone < 0) ? 0 : ((s_cfg.focused_stone + 1) % (int32_t)AGG_STONE_COUNT);
        set_camera_for_focus(nxt, false);
        return true;
    }
    if (key == KEY_LEFT) {
        int32_t prv = (s_cfg.focused_stone < 0) ? ((int32_t)AGG_STONE_COUNT - 1)
                                                : ((s_cfg.focused_stone + (int32_t)AGG_STONE_COUNT - 1) % (int32_t)AGG_STONE_COUNT);
        set_camera_for_focus(prv, false);
        return true;
    }
    if (key == KEY_R) {
        s_cfg.master_seed++;
        agg_gpu_gen_request_seed(&s_gen, s_cfg.master_seed);
        s_settle_frames = 8u;
        return true;
    }
    if (key == KEY_V) {
        s_cfg.vis_mode = (AggVisMode)(((uint32_t)s_cfg.vis_mode + 1u) % AGG_VIS_COUNT);
        return true;
    }
    if (key == KEY_SPACE) {
        s_cfg.turntable = !s_cfg.turntable;
        return true;
    }
    return false;
}

static uint8_t agg_route_key(uint32_t key) {
    switch (key) {
        case KEY_ESC: case KEY_Q: case KEY_A: case KEY_TAB:
        case KEY_1: case KEY_2: case KEY_3: case KEY_4: case KEY_5:
        case KEY_6: case KEY_7: case KEY_8: case KEY_9: case KEY_0:
        case KEY_LEFT: case KEY_RIGHT: case KEY_R: case KEY_V: case KEY_SPACE:
            return ENGINE_KEY_TAP;
        default:
            return ENGINE_KEY_IGNORE;
    }
}

static const EngineApp s_agg_app = {
    .help            = "GPU Coarse Aggregate Generator (10 Real 3D Shapes) — Drag Orbit, Wheel Zoom, 1-9/0 Inspect Stone #1-#10, A/Tab Overview, Left/Right Cycle, R GPU Regenerate, V PBR/Clay/Wire, Space Turntable.",
    .configure       = agg_configure,
    .init            = agg_init,
    .shutdown        = agg_shutdown,
    .create_targets  = agg_create_targets,
    .destroy_targets = agg_destroy_targets,
    .clear_color     = agg_clear_color,
    .claim_frame     = agg_claim_frame,
    .prepare_draw    = agg_prepare_draw,
    .draw            = agg_draw,
    .advance         = agg_advance,
    .busy            = agg_busy,
    .click           = agg_click,
    .drag            = agg_drag,
    .scroll          = agg_scroll,
    .key             = agg_key,
    .route_key       = agg_route_key,
};

const EngineApp *engine_app(void) {
    return &s_agg_app;
}
