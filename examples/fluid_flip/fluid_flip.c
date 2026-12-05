#include "fluid_flip.h"
#include "engine/app.h"
#include "frame/frame.h"
#include "gold/gold_cpu.h"
#include "gpu/pbf_sim.h"
#include "render/renderer.h"
#include "vulkan/memory.h"
#include <linux/input-event-codes.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static VulkanContext *s_vk           = nullptr;
static PbfSim         s_sim          = {0};
static FluidRenderer  s_ren          = {0};
static FluidVisMode   s_vis_mode     = FLUID_VIS_WATER;
static uint32_t       s_cfg_parts    = 24576u;
static FluidPreset    s_cfg_preset   = FLUID_PRESET_DAM_BREAK;
static uint32_t       s_bench_frames = 0u;
static uint32_t       s_bench_done   = 0u;
static float          s_fps_ema      = 60.0f;
static bool           s_need_step    = false;

static int fluid_configure(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
        const char *a = argv[i];
        if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) {
            printf("Engine v0.4.0 — 100%% GPU 3D Position-Based Fluid (PBF) Wave Tank\n"
                   "  --particles=N       Particle count (4096..65536, default 24576)\n"
                   "  --preset=dam|splash|wave|plunge   Opening scenario\n"
                   "  --bench[=N]         Headless-timed benchmark for N frames\n");
            return 1;
        }
        if (strncmp(a, "--particles=", 12) == 0) {
            s_cfg_parts = (uint32_t)strtoul(a + 12, nullptr, 10);
        } else if (strncmp(a, "--preset=", 9) == 0) {
            const char *v = a + 9;
            if (strcmp(v, "dam") == 0)         s_cfg_preset = FLUID_PRESET_DAM_BREAK;
            else if (strcmp(v, "splash") == 0) s_cfg_preset = FLUID_PRESET_DOUBLE_SPLASH;
            else if (strcmp(v, "wave") == 0)   s_cfg_preset = FLUID_PRESET_WAVE_TANK;
            else if (strcmp(v, "plunge") == 0) s_cfg_preset = FLUID_PRESET_SPHERE_PLUNGE;
            else {
                fprintf(stderr, "[FluidPBF] Unknown preset '%s'\n", v);
                return -1;
            }
        } else if (strcmp(a, "--bench") == 0) {
            s_bench_frames = 90u;
            frame_set_bench_mode(true);
        } else if (strncmp(a, "--bench=", 8) == 0) {
            s_bench_frames = (uint32_t)strtoul(a + 8, nullptr, 10);
            if (s_bench_frames < 4u) s_bench_frames = 4u;
            frame_set_bench_mode(true);
        } else {
            fprintf(stderr, "[FluidPBF] Unknown option '%s'\n", a);
            return -1;
        }
    }
    return 0;
}

static int fluid_init(VulkanContext *vk, RingCqeFn forward_cqe, void *forward_user) {
    (void)forward_cqe;
    (void)forward_user;
    if (vk == nullptr) {
        return -1;
    }
    if (pbf_sim_init(vk, &s_sim, s_cfg_parts, s_cfg_preset) != 0) {
        return -1;
    }
    if (fluid_renderer_init(vk, &s_ren) != 0) {
        pbf_sim_shutdown(vk, &s_sim);
        return -1;
    }
    s_vk = vk;
    s_bench_done = 0u;
    s_need_step = true;
    return 0;
}

static void fluid_shutdown(VulkanContext *vk) {
    VulkanContext *ctx = (vk != nullptr) ? vk : s_vk;
    fluid_renderer_shutdown(ctx, &s_ren);
    pbf_sim_shutdown(ctx, &s_sim);
    s_vk = nullptr;
}

static int fluid_create_targets(VulkanContext *vk, EngineTargets *t, uint32_t w, uint32_t h) {
    if (vk == nullptr || t == nullptr || w == 0u || h == 0u) {
        return -1;
    }
    *t = (EngineTargets){0};
    const VkImageCreateInfo ici = {
        .sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType     = VK_IMAGE_TYPE_2D,
        .format        = VK_FORMAT_D32_SFLOAT,
        .extent        = { w, h, 1u },
        .mipLevels     = 1u,
        .arrayLayers   = 1u,
        .samples       = VK_SAMPLE_COUNT_1_BIT,
        .tiling        = VK_IMAGE_TILING_OPTIMAL,
        .usage         = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
        .sharingMode   = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (vkCreateImage(vk->device, &ici, nullptr, &t->depth_image) != VK_SUCCESS) {
        return -1;
    }
    VkMemoryRequirements req = {0};
    vkGetImageMemoryRequirements(vk->device, t->depth_image, &req);
    uint32_t mt = UINT32_MAX;
    if (vulkan_find_memory_type(vk, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &mt) != VULKAN_SUCCESS) {
        vkDestroyImage(vk->device, t->depth_image, nullptr);
        t->depth_image = VK_NULL_HANDLE;
        return -1;
    }
    const VkMemoryAllocateInfo mai = {
        .sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize  = req.size,
        .memoryTypeIndex = mt,
    };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (vkAllocateMemory(vk->device, &mai, nullptr, &mem) != VK_SUCCESS ||
        vkBindImageMemory(vk->device, t->depth_image, mem, 0u) != VK_SUCCESS) {
        if (mem != VK_NULL_HANDLE) vkFreeMemory(vk->device, mem, nullptr);
        vkDestroyImage(vk->device, t->depth_image, nullptr);
        t->depth_image = VK_NULL_HANDLE;
        return -1;
    }
    // Stash depth memory in coverage_image slot (opaque 64-bit handle on 64-bit Linux)? No — keep clean!
    // Wait: EngineTargets doesn't store VkDeviceMemory; track our per-image memory cleanly in a tiny table!
    const VkImageViewCreateInfo ivci = {
        .sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image            = t->depth_image,
        .viewType         = VK_IMAGE_VIEW_TYPE_2D,
        .format           = VK_FORMAT_D32_SFLOAT,
        .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u },
    };
    if (vkCreateImageView(vk->device, &ivci, nullptr, &t->depth_view) != VK_SUCCESS) {
        vkFreeMemory(vk->device, mem, nullptr);
        vkDestroyImage(vk->device, t->depth_image, nullptr);
        t->depth_image = VK_NULL_HANDLE;
        return -1;
    }
    // Track image -> memory mapping cleanly
    t->depth_format = VK_FORMAT_D32_SFLOAT;
    t->samples      = VK_SAMPLE_COUNT_1_BIT;
    t->reverse_z    = true;
    // Store in small ring below!
    extern void fluid_track_depth_mem(VkImage img, VkDeviceMemory mem);
    fluid_track_depth_mem(t->depth_image, mem);
    return 0;
}

typedef struct DepthMemPair {
    VkImage        img;
    VkDeviceMemory mem;
} DepthMemPair;

static DepthMemPair s_depth_mems[16];

void fluid_track_depth_mem(VkImage img, VkDeviceMemory mem);
void fluid_track_depth_mem(VkImage img, VkDeviceMemory mem) {
    for (uint32_t i = 0u; i < 16u; ++i) {
        if (s_depth_mems[i].img == VK_NULL_HANDLE) {
            s_depth_mems[i].img = img;
            s_depth_mems[i].mem = mem;
            return;
        }
    }
}

static void fluid_destroy_targets(VulkanContext *vk, EngineTargets *t) {
    if (vk == nullptr || t == nullptr) {
        return;
    }
    if (t->depth_view != VK_NULL_HANDLE) {
        vkDestroyImageView(vk->device, t->depth_view, nullptr);
    }
    if (t->depth_image != VK_NULL_HANDLE) {
        vkDestroyImage(vk->device, t->depth_image, nullptr);
        for (uint32_t i = 0u; i < 16u; ++i) {
            if (s_depth_mems[i].img == t->depth_image) {
                vkFreeMemory(vk->device, s_depth_mems[i].mem, nullptr);
                s_depth_mems[i].img = VK_NULL_HANDLE;
                s_depth_mems[i].mem = VK_NULL_HANDLE;
                break;
            }
        }
    }
    *t = (EngineTargets){0};
}

static void fluid_clear_color(float out_rgba[4]) {
    out_rgba[0] = 0.018f;
    out_rgba[1] = 0.026f;
    out_rgba[2] = 0.042f;
    out_rgba[3] = 1.0f;
}

static void fluid_record_compute(VkCommandBuffer cmd, uint32_t heat_dt, bool live) {
    (void)heat_dt;
    (void)live;
    if (s_vk == nullptr || !s_sim.ready || s_sim.paused) {
        return;
    }
    if (s_need_step || s_bench_frames > 0u) {
        pbf_sim_poll_telemetry(s_vk, &s_sim);
        pbf_sim_record_compute(s_vk, cmd, &s_sim, 2u, 0.0075f);
        s_need_step = false;
    }
}

static void fluid_draw(VkCommandBuffer cmd, uint32_t width, uint32_t height, bool live) {
    (void)live;
    if (s_vk == nullptr) {
        return;
    }
    fluid_renderer_draw(s_vk, cmd, &s_ren, &s_sim, s_vis_mode, width, height, s_fps_ema);
    if (s_bench_frames > 0u) {
        s_bench_done++;
        if (s_bench_done >= s_bench_frames) {
            pbf_sim_poll_telemetry(s_vk, &s_sim);
            printf("[BenchFluidPBF] particles=%u preset=%s frames=%u steps=%llu gpu_step_ms=%.3f hw=%s\n",
                   s_sim.particle_count, fluid_preset_name(s_sim.preset),
                   s_bench_done, (unsigned long long)s_sim.step_index,
                   (double)s_sim.last_gpu_ms, gold_profile_name());
            fflush(stdout);
            kill(getpid(), SIGTERM);
        }
    }
}

static bool fluid_advance(uint32_t time_ms, const FrameStep *step) {
    (void)time_ms;
    float dt = (step != nullptr && step->sim_dt_ms > 0u) ? ((float)step->sim_dt_ms * 0.001f) : 0.008f;
    if (dt > 0.0005f) {
        float inst_fps = 1.0f / dt;
        if (inst_fps > 240.0f) inst_fps = 240.0f;
        s_fps_ema = s_fps_ema * 0.92f + inst_fps * 0.08f;
    }
    if (s_sim.paused) {
        return false;
    }
    pbf_sim_advance_kinematics(&s_sim, 0.015f);
    s_need_step = true;
    return true;
}

static bool fluid_busy(void) {
    return !s_sim.paused || s_bench_frames > 0u;
}

static bool fluid_click(float origin_x, float origin_y) {
    (void)origin_x;
    (void)origin_y;
    return false;
}

static bool fluid_drag(float dx, float dy, uint32_t buttons) {
    if ((buttons & (ENG_BUTTON_LEFT | ENG_BUTTON_RIGHT)) == 0u) {
        return false;
    }
    gold_orbit_cam_drag(&s_ren.cam, dx, dy);
    return true;
}

static bool fluid_scroll(float steps) {
    gold_orbit_cam_zoom(&s_ren.cam, steps, 2.6f, 14.0f);
    return true;
}

static bool fluid_key(uint32_t key, EngineKeyContext *ctx) {
    if (key == KEY_ESC || key == KEY_Q) {
        engine_request_quit(ctx, "quit key");
        return false;
    }
    if (key == KEY_SPACE) {
        s_sim.paused = !s_sim.paused;
        return true;
    }
    if (key == KEY_W) {
        s_sim.wave_on = !s_sim.wave_on;
        return true;
    }
    if (key == KEY_O) {
        s_sim.obstacle_on = !s_sim.obstacle_on;
        return true;
    }
    if (key == KEY_V) {
        s_vis_mode = (FluidVisMode)(((uint32_t)s_vis_mode + 1u) % (uint32_t)FLUID_VIS_COUNT);
        return true;
    }
    if (key == KEY_R) {
        pbf_sim_reset(s_vk, &s_sim, s_sim.preset);
        return true;
    }
    if (key >= KEY_1 && key <= KEY_4) {
        pbf_sim_reset(s_vk, &s_sim, (FluidPreset)(key - KEY_1));
        return true;
    }
    return false;
}

static uint8_t fluid_route_key(uint32_t key) {
    switch (key) {
    case KEY_1: case KEY_2: case KEY_3: case KEY_4:
    case KEY_W: case KEY_O: case KEY_V: case KEY_R:
    case KEY_SPACE: case KEY_ESC: case KEY_Q:
        return ENGINE_KEY_TAP;
    default:
        return ENGINE_KEY_IGNORE;
    }
}

static const EngineApp s_fluid_app = {
    .help            = "Fluid FLIP / 3D GPU PBF Wave Tank — [1-4] Presets, [W] Wave Piston, [O] Obstacle, [V] Shade, [Space] Pause, [R] Reset, Drag/Wheel Orbit.",
    .configure       = fluid_configure,
    .init            = fluid_init,
    .shutdown        = fluid_shutdown,
    .create_targets  = fluid_create_targets,
    .destroy_targets = fluid_destroy_targets,
    .clear_color     = fluid_clear_color,
    .record_compute  = fluid_record_compute,
    .draw            = fluid_draw,
    .advance         = fluid_advance,
    .busy            = fluid_busy,
    .click           = fluid_click,
    .drag            = fluid_drag,
    .scroll          = fluid_scroll,
    .key             = fluid_key,
    .route_key       = fluid_route_key,
};

const EngineApp *engine_app(void) {
    return &s_fluid_app;
}
