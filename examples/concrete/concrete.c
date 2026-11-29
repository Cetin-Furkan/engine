#include "concrete.h"
#include "engine/app.h"
#include "input/pointer.h"
#include "render/renderer.h"
#include "sim/gpu_sim.h"
#include "vulkan/bda.h"
#include "vulkan/core.h"
#include "vulkan/memory.h"
#include <linux/input-event-codes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct DepthSlot {
    VkImage        image;
    VkDeviceMemory mem;
    VkImageView    view;
    uint32_t       w, h;
} DepthSlot;

static VulkanContext  *s_vk          = nullptr;
static ConcreteGpuSim  s_sim         = {0};
static ConcreteConfig  s_cfg         = {0};
static ConcreteCamera  s_cam         = {0};
static DepthSlot       s_depth[4]    = {0};
static VkSemaphore     s_cur_acquire = VK_NULL_HANDLE;
static uint64_t        s_cur_point   = 0ull;
static float           s_clock_s     = 0.0f;
static uint32_t        s_single_step = 0u;
static uint32_t        s_seed        = 0x20C04E71u;
static uint32_t        s_cli_mode    = 0u; // Optional preset CLI for reproducible captures
static uint32_t        s_cli_vis     = 0u;
static uint32_t        s_cli_preset  = 0u;
static uint32_t        s_cli_substeps = 8u;

static int concrete_configure(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printf("3D Mesoscale Concrete Acoustic Stress-Wave Simulator (OSB-PD, 20cm cube)\n"
                   "  --load=ramp|pulse|crush         Loading curve (default: ramp 10->100 kN)\n"
                   "  --vis=wave|phase|shear|dmg|vel  Visualization mode (default: wave)\n"
                   "  --preset=std|contrast|uhpc      Concrete material preset\n"
                   "  --substeps=N                    GPU microsecond substeps per frame (default: 8)\n");
            return 1;
        }
        if (strncmp(argv[i], "--load=", 7) == 0) {
            const char *v = argv[i] + 7;
            if (strcmp(v, "pulse") == 0) s_cli_mode = LOAD_ACOUSTIC_PULSE;
            else if (strcmp(v, "crush") == 0) s_cli_mode = LOAD_CRUSH_1200KN;
            else s_cli_mode = LOAD_RAMP_10_100KN;
        } else if (strncmp(argv[i], "--vis=", 6) == 0) {
            const char *v = argv[i] + 6;
            if (strcmp(v, "phase") == 0) s_cli_vis = VIS_PHASE_WAVE;
            else if (strcmp(v, "shear") == 0) s_cli_vis = VIS_SHEAR_PLASTIC;
            else if (strcmp(v, "dmg") == 0) s_cli_vis = VIS_DAMAGE_CRACKS;
            else if (strcmp(v, "vel") == 0) s_cli_vis = VIS_PARTICLE_VEL;
            else s_cli_vis = VIS_PRESSURE_WAVE;
        } else if (strncmp(argv[i], "--preset=", 9) == 0) {
            const char *v = argv[i] + 9;
            if (strcmp(v, "contrast") == 0) s_cli_preset = PRESET_HIGH_CONTRAST;
            else if (strcmp(v, "uhpc") == 0) s_cli_preset = PRESET_HIGH_STRENGTH;
            else s_cli_preset = PRESET_STANDARD;
        } else if (strncmp(argv[i], "--substeps=", 11) == 0) {
            int n = atoi(argv[i] + 11);
            if (n >= 1 && n <= 64) s_cli_substeps = (uint32_t)n;
        }
    }
    return 0;
}

static int concrete_create_targets(VulkanContext *vk, EngineTargets *targets,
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

    s_depth[free_idx] = (DepthSlot){ .image = img, .mem = mem, .view = view, .w = width, .h = height };
    *targets = (EngineTargets){
        .depth_image  = img,
        .depth_view   = view,
        .depth_format = VK_FORMAT_D32_SFLOAT,
        .samples      = VK_SAMPLE_COUNT_1_BIT,
        .reverse_z    = true,
    };
    return 0;
}

static void concrete_destroy_targets(VulkanContext *vk, EngineTargets *targets) {
    if (targets == nullptr) return;
    if (vk != nullptr && vk->device != VK_NULL_HANDLE && targets->depth_image != VK_NULL_HANDLE) {
        for (int i = 0; i < 4; ++i) {
            if (s_depth[i].image == targets->depth_image) {
                vkDestroyImageView(vk->device, s_depth[i].view, nullptr);
                vkDestroyImage(vk->device, s_depth[i].image, nullptr);
                vkFreeMemory(vk->device, s_depth[i].mem, nullptr);
                s_depth[i] = (DepthSlot){0};
                break;
            }
        }
    }
    *targets = (EngineTargets){0};
}

static int concrete_init(VulkanContext *vk, RingCqeFn forward_cqe, void *forward_user) {
    (void)forward_cqe;
    (void)forward_user;
    if (vk == nullptr) {
        return -1;
    }
    s_vk = vk;

    s_cfg = (ConcreteConfig){
        .preset             = (ConcretePreset)s_cli_preset,
        .load_mode          = (ConcreteLoadMode)s_cli_mode,
        .vis_mode           = (ConcreteVisMode)s_cli_vis,
        .start_kn           = 10.0f,
        .target_kn          = (s_cli_mode == LOAD_CRUSH_1200KN) ? 1200.0f : 100.0f,
        .substeps_per_frame = s_cli_substeps,
        .paused             = false,
        .slice_axis         = 0u,   // Default: diamond-saw Z center cutaway so interior gravel wave is immediately visible!
        .slice_pos          = 0.0f, // Exact middle of the 20 cm concrete block
    };
    s_cam = (ConcreteCamera){
        .yaw    = 0.36f,
        .pitch  = 0.22f,
        .dist   = 0.56f,
        .target = { 0.0f, 0.095f, 0.0f },
    };

    if (concrete_gpu_sim_init(vk, &s_sim, &s_cfg, s_seed) != 0) {
        return -1;
    }
    if (concrete_renderer_init(vk) != 0) {
        concrete_gpu_sim_shutdown(&s_sim);
        return -1;
    }
    return 0;
}

static void concrete_shutdown(VulkanContext *vk) {
    VulkanContext *ctx = vk != nullptr ? vk : s_vk;
    if (ctx != nullptr && ctx->device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(ctx->device);
        for (int i = 0; i < 4; ++i) {
            if (s_depth[i].image != VK_NULL_HANDLE) {
                vkDestroyImageView(ctx->device, s_depth[i].view, nullptr);
                vkDestroyImage(ctx->device, s_depth[i].image, nullptr);
                vkFreeMemory(ctx->device, s_depth[i].mem, nullptr);
                s_depth[i] = (DepthSlot){0};
            }
        }
    }
    concrete_renderer_shutdown(ctx);
    concrete_gpu_sim_shutdown(&s_sim);
    s_vk = nullptr;
}

static void concrete_clear_color(float out_rgba[4]) {
    out_rgba[0] = 0.018f;
    out_rgba[1] = 0.024f;
    out_rgba[2] = 0.036f;
    out_rgba[3] = 1.0f;
}

static void concrete_claim_frame(VkSemaphore acquire, uint64_t signal_point) {
    s_cur_acquire = acquire;
    s_cur_point   = signal_point;
    bda_transient_begin_frame(acquire, signal_point);
}

static void concrete_prepare_draw(VkCommandBuffer cmd, VkImage depth_image) {
    (void)depth_image;
    uint32_t steps = 0u;
    if (!s_cfg.paused) {
        steps = s_cfg.substeps_per_frame;
    } else if (s_single_step > 0u) {
        steps = s_single_step;
        s_single_step = 0u;
    }
    concrete_gpu_sim_record(&s_sim, cmd, &s_cfg, steps, s_cur_acquire, s_cur_point);
}

static void concrete_draw(VkCommandBuffer cmd, uint32_t width, uint32_t height, bool live) {
    (void)live;
    concrete_renderer_draw(s_vk, cmd, width, height, &s_sim, &s_cfg, &s_cam, s_clock_s);
}

static bool concrete_advance(uint32_t time_ms, const FrameStep *step) {
    (void)time_ms;
    float dt = (step != nullptr && step->sim_dt_ms > 0u) ? ((float)step->sim_dt_ms * 0.001f) : 0.008f;
    s_clock_s += dt;
    return true;
}

static bool concrete_busy(void) {
    return !s_cfg.paused || s_single_step > 0u;
}

static bool concrete_click(float ox, float oy) {
    (void)ox; (void)oy;
    return false;
}

static bool concrete_drag(float dx, float dy, uint32_t buttons) {
    if ((buttons & (ENG_BUTTON_RIGHT | ENG_BUTTON_LEFT)) != 0u) {
        s_cam.yaw   -= dx * 0.0065f;
        s_cam.pitch += dy * 0.0055f;
        if (s_cam.pitch < -0.55f) s_cam.pitch = -0.55f;
        if (s_cam.pitch >  1.25f) s_cam.pitch =  1.25f;
        return true;
    }
    if ((buttons & ENG_BUTTON_MIDDLE) != 0u) {
        s_cam.target[1] += dy * 0.0005f;
        if (s_cam.target[1] < 0.0f)  s_cam.target[1] = 0.0f;
        if (s_cam.target[1] > 0.25f) s_cam.target[1] = 0.25f;
        return true;
    }
    return false;
}

static bool concrete_scroll(float steps) {
    s_cam.dist *= (steps > 0.0f) ? 0.92f : 1.08f;
    if (s_cam.dist < 0.22f) s_cam.dist = 0.22f;
    if (s_cam.dist > 1.40f) s_cam.dist = 1.40f;
    return true;
}

static bool concrete_key(uint32_t key, EngineKeyContext *ctx) {
    if (key == KEY_ESC || key == KEY_Q) {
        engine_request_quit(ctx, "quit key");
        return false;
    }
    if (key == KEY_SPACE) {
        s_cfg.paused = !s_cfg.paused;
        return true;
    }
    if (key == KEY_S) {
        s_cfg.paused  = true;
        s_single_step = 4u; // Step +1.0 us cleanly!
        return true;
    }
    if (key == KEY_1) { s_cfg.vis_mode = VIS_PRESSURE_WAVE; return true; }
    if (key == KEY_2) { s_cfg.vis_mode = VIS_PHASE_WAVE;    return true; }
    if (key == KEY_3) { s_cfg.vis_mode = VIS_SHEAR_PLASTIC; return true; }
    if (key == KEY_4) { s_cfg.vis_mode = VIS_DAMAGE_CRACKS; return true; }
    if (key == KEY_5) { s_cfg.vis_mode = VIS_PARTICLE_VEL;  return true; }

    if (key == KEY_C) {
        s_cfg.slice_axis = (s_cfg.slice_axis + 1u) % 4u;
        return true;
    }
    if (key == KEY_LEFTBRACE || key == KEY_Z) {
        s_cfg.slice_pos -= 0.01f;
        if (s_cfg.slice_pos < -0.095f) s_cfg.slice_pos = -0.095f;
        return true;
    }
    if (key == KEY_RIGHTBRACE || key == KEY_X) {
        s_cfg.slice_pos += 0.01f;
        if (s_cfg.slice_pos > 0.105f) s_cfg.slice_pos = 0.105f;
        return true;
    }
    if (key == KEY_P) {
        s_cfg.load_mode = (ConcreteLoadMode)(((uint32_t)s_cfg.load_mode + 1u) % LOAD_MODE_COUNT);
        s_cfg.target_kn = (s_cfg.load_mode == LOAD_CRUSH_1200KN) ? 1200.0f : 100.0f;
        (void)concrete_gpu_sim_reset(&s_sim, &s_cfg, s_seed);
        return true;
    }
    if (key == KEY_M) {
        s_cfg.preset = (ConcretePreset)(((uint32_t)s_cfg.preset + 1u) % PRESET_COUNT);
        concrete_gpu_sim_update_materials(&s_sim, &s_cfg);
        (void)concrete_gpu_sim_reset(&s_sim, &s_cfg, s_seed);
        return true;
    }
    if (key == KEY_T) {
        if (s_cfg.substeps_per_frame < 4u)       s_cfg.substeps_per_frame = 4u;
        else if (s_cfg.substeps_per_frame < 8u)  s_cfg.substeps_per_frame = 8u;
        else if (s_cfg.substeps_per_frame < 16u) s_cfg.substeps_per_frame = 16u;
        else if (s_cfg.substeps_per_frame < 32u) s_cfg.substeps_per_frame = 32u;
        else                                     s_cfg.substeps_per_frame = 2u;
        return true;
    }
    if (key == KEY_UP) {
        s_cfg.target_kn = (s_cfg.target_kn < 100.0f) ? (s_cfg.target_kn + 20.0f)
                        : (s_cfg.target_kn < 1200.0f ? (s_cfg.target_kn + 100.0f) : 1200.0f);
        return true;
    }
    if (key == KEY_DOWN) {
        s_cfg.target_kn = (s_cfg.target_kn > 200.0f) ? (s_cfg.target_kn - 100.0f)
                        : (s_cfg.target_kn > 20.0f ? (s_cfg.target_kn - 20.0f) : 20.0f);
        return true;
    }
    if (key == KEY_R) {
        s_seed += 7919u;
        (void)concrete_gpu_sim_reset(&s_sim, &s_cfg, s_seed);
        s_cfg.paused = false;
        return true;
    }
    return false;
}

static uint8_t concrete_route_key(uint32_t key) {
    switch (key) {
        case KEY_ESC: case KEY_Q: case KEY_SPACE: case KEY_S: case KEY_R:
        case KEY_1: case KEY_2: case KEY_3: case KEY_4: case KEY_5:
        case KEY_C: case KEY_LEFTBRACE: case KEY_RIGHTBRACE: case KEY_Z: case KEY_X:
        case KEY_P: case KEY_M: case KEY_T: case KEY_UP: case KEY_DOWN:
            return ENGINE_KEY_TAP;
        default:
            return ENGINE_KEY_IGNORE;
    }
}

static const EngineApp s_concrete_app = {
    .help            = "3D Sliceable 20cm Concrete Elastodynamics (OSB-PD) — RDrag Orbit, Wheel Zoom, [/] Slide Cut, C Axis, 1-5 View, P Load (10->100 kN / Pulse / Crush), M Material, T Speed, Space Pause, S Step, R Reset.",
    .configure       = concrete_configure,
    .init            = concrete_init,
    .shutdown        = concrete_shutdown,
    .create_targets  = concrete_create_targets,
    .destroy_targets = concrete_destroy_targets,
    .clear_color     = concrete_clear_color,
    .claim_frame     = concrete_claim_frame,
    .prepare_draw    = concrete_prepare_draw,
    .draw            = concrete_draw,
    .advance         = concrete_advance,
    .busy            = concrete_busy,
    .click           = concrete_click,
    .drag            = concrete_drag,
    .scroll          = concrete_scroll,
    .key             = concrete_key,
    .route_key       = concrete_route_key,
};

const EngineApp *engine_app(void) {
    return &s_concrete_app;
}
