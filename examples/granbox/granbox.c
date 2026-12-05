#include "granbox.h"
#include "engine/app.h"
#include "gpu/box_sim.h"
#include "gpu/gran_net_backend.h"
#include "render/renderer.h"
#include "sim_net/sim_client.h"
#include "sim_net/sim_server.h"
#include "vulkan/bda.h"
#include "vulkan/core.h"
#include "vulkan/memory.h"
#include <errno.h>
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

static VulkanContext *s_vk  = nullptr;
static GranGpuSim     s_sim = {0};

static GranConfig s_cfg = {
    .seed               = 1u,
    .vis_mode           = GRAN_VIS_REAL_MIX,
    .drop_mode          = GRAN_DROP_MIXED,
    .solver             = GRAN_SOLVER_EXACT,
    .body_count         = GRAN_BODY_COUNT,
    .ablation_flags     = GRAN_ABLATION_NONE,
    .substeps_per_frame = 6u,
    .paused             = false,
    .vibrate            = false,
    .wall_mode          = 0u,
    .slice_active       = false,
    .slice_z            = 0.00f,
};

static GranCamera s_cam = {
    .yaw    = 0.56f,
    .pitch  = 0.44f,
    .dist   = 0.62f,
    .target = { -0.025f, 0.092f, 0.0f },
};

static DepthSlot        s_depth[4]      = {0};
static VkSemaphore      s_cur_acquire   = VK_NULL_HANDLE;
static uint64_t         s_cur_point     = 0u;
static float            s_clock_s       = 0.0f;

static bool             s_remote_mode   = false;
static char             s_remote_host[128] = "127.0.0.1";
static uint16_t         s_remote_port   = 7777u;
static SimNetClient     s_client        = {0};
static SimGpuUploadRing s_upload_ring   = {0};
static uint32_t         s_rx_scene_seq  = 0u;
static uint32_t         s_rx_frame_seq  = 0u;
static uint8_t         *s_rx_static_buf = nullptr;
static size_t           s_rx_static_cap = 0u;
static uint32_t         s_rx_static_bodies = 0u;
static uint8_t         *s_rx_telem_buf  = nullptr;
static size_t           s_rx_telem_cap  = 0u;
static uint8_t         *s_rx_wire_buf   = nullptr;
static size_t           s_rx_wire_cap   = 0u;

static int parse_finite_float(const char *s, float *out) {
    if (s == nullptr || *s == '\0') return -1;
    errno = 0;
    char *end = nullptr;
    float v = strtof(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !isfinite(v)) return -1;
    *out = v;
    return 0;
}

static int parse_i64_exact(const char *s, long long *out) {
    if (s == nullptr || *s == '\0') return -1;
    errno = 0;
    char *end = nullptr;
    long long v = strtoll(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return -1;
    *out = v;
    return 0;
}

static void print_help(void) {
    printf("GPU Real-Shape Polyhedral Granular Box (20x20x20 cm, 6-DOF DEM)\n"
           "  --solver=exact|dsa|mla|nsa   Solver algorithm (default: exact)\n"
           "  --bodies=N                   Total bodies 1..65536 (default: 500)\n"
           "  --bench=STEPS                Run headless Vulkan 1.4 compute benchmark and exit\n"
           "  --ablation=none|onesided_topk|coupled_pose|fp16_accum\n"
           "                               Empirical failure-mode ablation hook (default: none)\n"
           "  --drop=mixed|staged          Drop mode (default: mixed)\n"
           "  --vis=mix|clay|contact       Visualization mode (default: mix)\n"
           "  --vibe                       Enable 40 Hz shake-table compaction\n"
           "  --slice=Z_M                  Enable 3D Z cutaway slice [-0.095..0.095]\n"
           "  --substeps=N                 Substeps per frame/step 1..64\n"
           "  --seed=N                     Master PRNG seed (>= 1)\n"
           "  --yaw=RAD --pitch=RAD --dist=M  Initial camera orientation\n"
           "  --serve=PORT                 Run headless Vulkan 1.4 compute server on TCP PORT (raw io_uring)\n"
           "  --connect=HOST:PORT          Connect local Vulkan 1.4 viewer to remote compute server\n"
           "  --help, -h                   Print this help and exit\n");
}

static const char *solver_cli_name(GranSolverMode m) {
    switch (m) {
        case GRAN_SOLVER_DSA: return "dsa";
        case GRAN_SOLVER_MLA: return "mla";
        case GRAN_SOLVER_NSA: return "nsa";
        default:              return "exact";
    }
}

static int granbox_configure(int argc, char **argv) {
    bool      bench_mode       = false;
    bool      serve_mode       = false;
    uint16_t  serve_port       = k_sim_net_default_port;
    long long bench_steps      = 0;
    bool      substeps_set     = false;
    bool      solver_set       = false;

    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            print_help();
            return 1;
        } else if (strncmp(arg, "--solver=", 9) == 0) {
            const char *v = arg + 9;
            if (strcmp(v, "exact") == 0)      s_cfg.solver = GRAN_SOLVER_EXACT;
            else if (strcmp(v, "dsa") == 0)   s_cfg.solver = GRAN_SOLVER_DSA;
            else if (strcmp(v, "mla") == 0)   s_cfg.solver = GRAN_SOLVER_MLA;
            else if (strcmp(v, "nsa") == 0)   s_cfg.solver = GRAN_SOLVER_NSA;
            else {
                fprintf(stderr, "[granbox] invalid --solver='%s' (expected exact|dsa|mla|nsa)\n", v);
                return -1;
            }
            solver_set = true;
        } else if (strncmp(arg, "--bodies=", 9) == 0) {
            long long n = 0;
            if (parse_i64_exact(arg + 9, &n) != 0 || n < 1 || n > (long long)GRAN_MAX_BODIES) {
                fprintf(stderr, "[granbox] invalid --bodies='%s' (expected 1..%u)\n", arg + 9, GRAN_MAX_BODIES);
                return -1;
            }
            s_cfg.body_count = (uint32_t)n;
        } else if (strncmp(arg, "--bench=", 8) == 0) {
            long long st = 0;
            if (parse_i64_exact(arg + 8, &st) != 0 || st < 0 || st > 1000000) {
                fprintf(stderr, "[granbox] invalid --bench='%s' (expected integer >= 0)\n", arg + 8);
                return -1;
            }
            bench_mode  = true;
            bench_steps = st;
        } else if (strncmp(arg, "--ablation=", 11) == 0) {
            const char *v = arg + 11;
            if (strcmp(v, "none") == 0)               s_cfg.ablation_flags = GRAN_ABLATION_NONE;
            else if (strcmp(v, "onesided_topk") == 0) s_cfg.ablation_flags = GRAN_ABLATION_ONESIDED_TOPK;
            else if (strcmp(v, "coupled_pose") == 0)  s_cfg.ablation_flags = GRAN_ABLATION_COUPLED_POSE;
            else if (strcmp(v, "fp16_accum") == 0)    s_cfg.ablation_flags = GRAN_ABLATION_FP16_ACCUM;
            else {
                fprintf(stderr, "[granbox] invalid --ablation='%s'\n", v);
                return -1;
            }
        } else if (strncmp(arg, "--drop=", 7) == 0) {
            const char *v = arg + 7;
            if (strcmp(v, "staged") == 0)     s_cfg.drop_mode = GRAN_DROP_STAGED;
            else if (strcmp(v, "mixed") == 0) s_cfg.drop_mode = GRAN_DROP_MIXED;
            else {
                fprintf(stderr, "[granbox] invalid --drop='%s' (expected mixed|staged)\n", v);
                return -1;
            }
        } else if (strncmp(arg, "--vis=", 6) == 0) {
            const char *v = arg + 6;
            if (strcmp(v, "clay") == 0)         s_cfg.vis_mode = GRAN_VIS_CLAY_PURE;
            else if (strcmp(v, "contact") == 0) s_cfg.vis_mode = GRAN_VIS_CONTACT_LOAD;
            else if (strcmp(v, "mix") == 0)     s_cfg.vis_mode = GRAN_VIS_REAL_MIX;
            else {
                fprintf(stderr, "[granbox] invalid --vis='%s' (expected mix|clay|contact)\n", v);
                return -1;
            }
        } else if (strcmp(arg, "--vibe") == 0) {
            s_cfg.vibrate = true;
        } else if (strncmp(arg, "--slice=", 8) == 0) {
            float sz = 0.0f;
            if (parse_finite_float(arg + 8, &sz) != 0) {
                fprintf(stderr, "[granbox] invalid --slice='%s'\n", arg + 8);
                return -1;
            }
            s_cfg.slice_active = true;
            if (sz < -0.095f) sz = -0.095f;
            if (sz >  0.095f) sz =  0.095f;
            s_cfg.slice_z = sz;
        } else if (strncmp(arg, "--substeps=", 11) == 0) {
            long long n = 0;
            if (parse_i64_exact(arg + 11, &n) != 0 || n < 1 || n > 64) {
                fprintf(stderr, "[granbox] invalid --substeps='%s' (expected 1..64)\n", arg + 11);
                return -1;
            }
            s_cfg.substeps_per_frame = (uint32_t)n;
            substeps_set = true;
        } else if (strncmp(arg, "--seed=", 7) == 0) {
            long long sd = 0;
            if (parse_i64_exact(arg + 7, &sd) != 0 || sd < 1 || sd > 0xFFFFFFFFLL) {
                fprintf(stderr, "[granbox] invalid --seed='%s'\n", arg + 7);
                return -1;
            }
            s_cfg.seed = (uint32_t)sd;
        } else if (strncmp(arg, "--yaw=", 6) == 0) {
            if (parse_finite_float(arg + 6, &s_cam.yaw) != 0) {
                fprintf(stderr, "[granbox] invalid --yaw='%s'\n", arg + 6);
                return -1;
            }
        } else if (strncmp(arg, "--pitch=", 8) == 0) {
            if (parse_finite_float(arg + 8, &s_cam.pitch) != 0) {
                fprintf(stderr, "[granbox] invalid --pitch='%s'\n", arg + 8);
                return -1;
            }
        } else if (strncmp(arg, "--dist=", 7) == 0) {
            if (parse_finite_float(arg + 7, &s_cam.dist) != 0 || s_cam.dist <= 0.0f) {
                fprintf(stderr, "[granbox] invalid --dist='%s'\n", arg + 7);
                return -1;
            }
        } else if (strncmp(arg, "--serve=", 8) == 0) {
            long long p = 0;
            if (parse_i64_exact(arg + 8, &p) != 0 || p < 0 || p > 65535) {
                fprintf(stderr, "[granbox] invalid --serve='%s' (expected port 0..65535)\n", arg + 8);
                return -1;
            }
            serve_mode = true;
            serve_port = (uint16_t)p;
        } else if (strncmp(arg, "--connect=", 10) == 0) {
            if (sim_net_parse_endpoint(arg + 10, s_remote_host, sizeof(s_remote_host), &s_remote_port) != 0) {
                fprintf(stderr, "[granbox] invalid --connect='%s' (expected HOST:PORT)\n", arg + 10);
                return -1;
            }
            s_remote_mode = true;
        } else {
            fprintf(stderr, "[granbox] unknown option '%s' (run --help)\n", arg);
            return -1;
        }
    }

    // Auto-select O(N) MLA-Shape solver when user asks for > 1024 bodies without explicit --solver
    if (!solver_set && s_cfg.body_count > 1024u) {
        s_cfg.solver = GRAN_SOLVER_MLA;
    }
    // Faster default visible simulation progress in remote mode (and scaled substeps for smaller high-N dt)
    if (!substeps_set && !bench_mode) {
        if (s_remote_mode) {
            s_cfg.substeps_per_frame = (s_cfg.body_count > 16384u) ? 24u :
                                       (s_cfg.body_count > 2048u)  ? 16u : 12u;
        } else if (s_cfg.body_count > 4096u) {
            s_cfg.substeps_per_frame = 12u;
        }
    }

    if (serve_mode) {
        SimServerOpts sopts = {
            .bind_ip    = "0.0.0.0",
            .port       = serve_port,
            .target_fps = 60u,
            .quiet      = false,
        };
        const SimServerBackend *be = gran_net_server_backend();
        return (sim_server_run(&sopts, &be, 1u) == 0) ? 1 : -1;
    }

    if (!bench_mode) {
        return 0;
    }

    if (bench_steps == 0) {
        printf("[GranboxBench] solver=%s bodies=%u vram_bytes=0 ms_per_step=0.000000 gpu_ns_step=0.00 contact_count=0 energy=0.000000 momentum_residual=0.00000000 l2_error=0.00000000\n",
               solver_cli_name(s_cfg.solver), s_cfg.body_count);
        fflush(stdout);
        return 1;
    }

    VulkanContext vk = {0};
    if (vulkan_context_init(&vk) != VULKAN_SUCCESS) {
        fprintf(stderr, "[granbox] vulkan_context_init failed\n");
        return -1;
    }
    if (bda_system_init(&vk) != 0) {
        fprintf(stderr, "[granbox] bda_system_init failed\n");
        vulkan_context_shutdown(&vk);
        return -1;
    }

    GranSimInitCfg scfg = {
        .master_seed    = s_cfg.seed,
        .drop_mode      = s_cfg.drop_mode,
        .solver         = s_cfg.solver,
        .body_count     = s_cfg.body_count,
        .ablation_flags = s_cfg.ablation_flags,
        .enable_render  = false,
        .quiet          = true,
    };
    GranGpuSim sim = {0};
    if (gran_gpu_sim_init_ex(&vk, &sim, &scfg) != 0) {
        fprintf(stderr, "[granbox] gran_gpu_sim_init_ex failed\n");
        vulkan_context_shutdown(&vk);
        return -1;
    }

    const uint32_t step_substeps = substeps_set ? s_cfg.substeps_per_frame : 1u;
    GranBenchResult res = {0};
    if (gran_gpu_sim_bench_run(&sim, (uint32_t)bench_steps, step_substeps,
                               s_cfg.vibrate, true, &res) != 0) {
        fprintf(stderr, "[granbox] gran_gpu_sim_bench_run failed\n");
        gran_gpu_sim_shutdown(&sim);
        vulkan_context_shutdown(&vk);
        return -1;
    }

    printf("[GranboxBench] solver=%s bodies=%u vram_bytes=%llu ms_per_step=%.6f gpu_ns_step=%.2f contact_count=%llu energy=%.6f momentum_residual=%.8e l2_error=%.8f pruned_pairs=%llu total_pairs=%llu overflow_pairs=%llu dropped_pairs=%llu max_pairs_cap=%u\n",
           solver_cli_name(s_cfg.solver), res.body_count,
           (unsigned long long)res.vram_bytes, res.ms_per_step, res.gpu_ns_step,
           (unsigned long long)res.contact_count, res.energy,
           res.momentum_residual, res.l2_error,
           (unsigned long long)res.pruned_pairs, (unsigned long long)res.total_pairs,
           (unsigned long long)res.overflow_pairs, (unsigned long long)res.dropped_pairs,
           res.max_pairs_cap);
    printf("{\"solver\":\"%s\",\"bodies\":%u,\"coarse_count\":%u,\"sand_count\":%u,"
           "\"vram_bytes\":%llu,\"ms_per_step\":%.6f,\"gpu_ns_step\":%.2f,"
           "\"contact_count\":%llu,\"energy\":%.6f,\"momentum_residual\":%.8e,\"l2_error\":%.8f,"
           "\"overflow_pairs\":%llu,\"dropped_pairs\":%llu,\"max_pairs_cap\":%u}\n",
           solver_cli_name(s_cfg.solver), res.body_count, res.coarse_count, res.sand_count,
           (unsigned long long)res.vram_bytes, res.ms_per_step, res.gpu_ns_step,
           (unsigned long long)res.contact_count, res.energy,
           res.momentum_residual, res.l2_error,
           (unsigned long long)res.overflow_pairs, (unsigned long long)res.dropped_pairs,
           res.max_pairs_cap);
    fflush(stdout);
    if (res.dropped_pairs > 0u) {
        fprintf(stderr, "[GranboxWarn] solver=%s dropped_pairs=%llu (max_pairs_cap=%u)\n",
                solver_cli_name(s_cfg.solver), (unsigned long long)res.dropped_pairs, res.max_pairs_cap);
    }

    gran_gpu_sim_shutdown(&sim);
    vulkan_context_shutdown(&vk);
    return 1;
}

static int granbox_create_targets(VulkanContext *vk, EngineTargets *targets,
                                  uint32_t width, uint32_t height) {
    if (vk == nullptr || targets == nullptr || width == 0u || height == 0u) return -1;
    int free_idx = -1;
    for (int i = 0; i < 4; ++i) {
        if (s_depth[i].image == VK_NULL_HANDLE) { free_idx = i; break; }
    }
    if (free_idx < 0) return -1;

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
    if (vkCreateImage(vk->device, &ici, nullptr, &img) != VK_SUCCESS) return -1;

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

static void granbox_destroy_targets(VulkanContext *vk, EngineTargets *targets) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE || targets == nullptr) return;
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

static int granbox_init(VulkanContext *vk, RingCqeFn forward_cqe, void *forward_user) {
    (void)forward_cqe;
    (void)forward_user;
    s_vk = vk;

    GranSimInitCfg scfg = {
        .master_seed    = s_cfg.seed,
        .drop_mode      = s_cfg.drop_mode,
        // In remote client mode, allocate only lightweight render SSBOs & mesh-gen pipes (zero solver pipes/grids!)
        .solver         = s_remote_mode ? GRAN_SOLVER_EXACT : s_cfg.solver,
        .body_count     = s_cfg.body_count,
        .ablation_flags = s_cfg.ablation_flags,
        .enable_render  = true,
        .render_only    = s_remote_mode,
        .quiet          = false,
    };
    if (gran_gpu_sim_init_ex(vk, &s_sim, &scfg) != 0) {
        return -1;
    }
    if (gran_renderer_init(vk) != 0) {
        gran_gpu_sim_shutdown(&s_sim);
        return -1;
    }
    if (s_remote_mode) {
        VkDeviceSize slot_sz = (VkDeviceSize)s_sim.body_count * sizeof(GranBodyGpu);
        if (sim_upload_ring_init(vk, &s_upload_ring, slot_sz) != 0) {
            gran_renderer_shutdown(vk);
            gran_gpu_sim_shutdown(&s_sim);
            return -1;
        }
        SimNetConfig nc = {0};
        gran_net_pack_config(&s_cfg, false, false, &nc);
        if (sim_client_start(&s_client, s_remote_host, s_remote_port, &nc) != 0) {
            sim_upload_ring_shutdown(&s_upload_ring);
            gran_renderer_shutdown(vk);
            gran_gpu_sim_shutdown(&s_sim);
            return -1;
        }
        printf("[granbox] Layer-3 local renderer connected to remote compute server %s:%u (raw io_uring)\n",
               s_remote_host, (unsigned)s_remote_port);
        fflush(stdout);
    }
    return 0;
}

static void granbox_shutdown(VulkanContext *vk) {
    if (s_remote_mode) {
        sim_client_stop(&s_client);
        sim_upload_ring_shutdown(&s_upload_ring);
        free(s_rx_static_buf); s_rx_static_buf = nullptr; s_rx_static_cap = 0u; s_rx_static_bodies = 0u;
        free(s_rx_telem_buf);  s_rx_telem_buf  = nullptr; s_rx_telem_cap  = 0u;
        free(s_rx_wire_buf);   s_rx_wire_buf   = nullptr; s_rx_wire_cap   = 0u;
    }
    gran_renderer_shutdown(vk);
    gran_gpu_sim_shutdown(&s_sim);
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

static void granbox_clear_color(float rgba[4]) {
    rgba[0] = 0.014f;
    rgba[1] = 0.017f;
    rgba[2] = 0.023f;
    rgba[3] = 1.0f;
}

static void granbox_claim_frame(VkSemaphore acquire, uint64_t signal_point) {
    s_cur_acquire = acquire;
    s_cur_point   = signal_point;
    bda_transient_begin_frame(acquire, signal_point);
}

static void granbox_prepare_draw(VkCommandBuffer cmd, VkImage depth_image) {
    (void)depth_image;
    if (s_remote_mode) {
        SimNetSceneHdr sh = {0};
        if (sim_client_copy_scene(&s_client, &s_rx_scene_seq, &sh,
                                  &s_rx_static_buf, &s_rx_static_cap)) {
            s_rx_static_bodies = 0u;
            if (sh.static_bytes >= sizeof(s_sim.specs_cpu) && s_rx_static_buf != nullptr) {
                memcpy(s_sim.specs_cpu, s_rx_static_buf, sizeof(s_sim.specs_cpu));
                (void)da_buffer_write(&s_sim.specs_buf, 0u, s_sim.specs_cpu, sizeof(s_sim.specs_cpu));
                s_sim.dirty_shapes = true;
                size_t rem = (size_t)sh.static_bytes - sizeof(s_sim.specs_cpu);
                s_rx_static_bodies = (uint32_t)(rem / sizeof(GranWireStaticBody));
            }
            s_sim.coarse_count = sh.aux_count;
            s_sim.sand_count   = (sh.item_count >= sh.aux_count) ? (sh.item_count - sh.aux_count) : 0u;
        }
        // Generate procedural 3D meshes ONCE locally on laptop GPU (substeps=0 -> zero local physics!)
        if (s_sim.dirty_shapes) {
            GranConfig mesh_only = s_cfg;
            mesh_only.paused             = true;
            mesh_only.substeps_per_frame = 0u;
            gran_gpu_sim_record(&s_sim, cmd, &mesh_only, s_cur_acquire, s_cur_point);
        }
        SimNetFrameHdr fh = {0};
        if (sim_client_copy_frame(&s_client, &s_rx_frame_seq, &fh,
                                  &s_rx_telem_buf, &s_rx_telem_cap,
                                  &s_rx_wire_buf, &s_rx_wire_cap)) {
            const GranWireStaticBody *sb = (s_rx_static_bodies > 0u && s_rx_static_buf != nullptr)
                ? (const GranWireStaticBody *)(s_rx_static_buf + sizeof(s_sim.specs_cpu))
                : nullptr;
            (void)gran_net_client_upload_frame(&s_sim, &s_upload_ring, cmd,
                                               s_cur_acquire, s_cur_point,
                                               &fh, s_rx_telem_buf, s_rx_wire_buf,
                                               sb, s_rx_static_bodies);
        }
        return;
    }
    gran_gpu_sim_record(&s_sim, cmd, &s_cfg, s_cur_acquire, s_cur_point);
}

static void granbox_draw(VkCommandBuffer cmd, uint32_t width, uint32_t height, bool live) {
    (void)live;
    gran_renderer_draw(s_vk, cmd, width, height, &s_sim, &s_cfg, &s_cam, s_clock_s);
}

static bool granbox_advance(uint32_t time_ms, const FrameStep *step) {
    (void)time_ms;
    float dt = (step != nullptr && step->sim_dt_ms > 0u) ? ((float)step->sim_dt_ms * 0.001f) : 0.008f;
    s_clock_s += dt;
    if (s_remote_mode) return true;
    return !s_cfg.paused || s_sim.dirty_shapes || !s_sim.telem_valid;
}

static bool granbox_busy(void) {
    if (s_remote_mode) return true;
    return !s_cfg.paused || s_sim.dirty_shapes || !s_sim.telem_valid;
}

static bool granbox_click(float ox, float oy) {
    (void)ox; (void)oy;
    return false;
}

static bool granbox_drag(float dx, float dy, uint32_t buttons) {
    if ((buttons & (ENG_BUTTON_LEFT | ENG_BUTTON_RIGHT)) != 0u) {
        s_cam.yaw   -= dx * 0.0065f;
        s_cam.pitch += dy * 0.0055f;
        if (s_cam.pitch < 0.06f) s_cam.pitch = 0.06f;
        if (s_cam.pitch > 1.48f) s_cam.pitch = 1.48f;
        return true;
    }
    return false;
}

static bool granbox_scroll(float steps) {
    s_cam.dist *= (steps > 0.0f) ? 0.90f : 1.11f;
    if (s_cam.dist < 0.24f) s_cam.dist = 0.24f;
    if (s_cam.dist > 1.80f) s_cam.dist = 1.80f;
    return true;
}

static void granbox_sync_remote_cfg(bool reset_req, bool regen_shapes) {
    if (!s_remote_mode) return;
    SimNetConfig nc = {0};
    gran_net_pack_config(&s_cfg, reset_req, regen_shapes, &nc);
    (void)sim_client_send_config(&s_client, &nc);
}

static bool granbox_key(uint32_t key, EngineKeyContext *ctx) {
    if (key == KEY_ESC || key == KEY_Q) {
        engine_request_quit(ctx, "quit key");
        return false;
    }
    if (key == KEY_SPACE) {
        s_cfg.paused = !s_cfg.paused;
        if (s_remote_mode) {
            (void)sim_client_send_control(&s_client, s_cfg.paused ? SIM_CTRL_PAUSE : SIM_CTRL_RESUME, 0u);
        }
        return true;
    }
    if (key == KEY_S) {
        s_cfg.solver = (GranSolverMode)(((uint32_t)s_cfg.solver + 1u) % GRAN_SOLVER_COUNT);
        if (s_remote_mode) granbox_sync_remote_cfg(true, false);
        else gran_gpu_sim_reset_ex(&s_sim, s_cfg.seed, s_cfg.drop_mode, s_cfg.solver, s_cfg.ablation_flags, false);
        return true;
    }
    if (key == KEY_1 || key == KEY_2 || key == KEY_3 || key == KEY_4) {
        s_cfg.solver = (GranSolverMode)(key - KEY_1);
        if (s_remote_mode) granbox_sync_remote_cfg(true, false);
        else gran_gpu_sim_reset_ex(&s_sim, s_cfg.seed, s_cfg.drop_mode, s_cfg.solver, s_cfg.ablation_flags, false);
        return true;
    }
    if (key == KEY_V) {
        s_cfg.vis_mode = (GranVisMode)(((uint32_t)s_cfg.vis_mode + 1u) % GRAN_VIS_COUNT);
        return true;
    }
    if (key == KEY_G) {
        s_cfg.vibrate = !s_cfg.vibrate;
        granbox_sync_remote_cfg(false, false);
        return true;
    }
    if (key == KEY_X) {
        s_cfg.slice_active = !s_cfg.slice_active;
        if (s_remote_mode) {
            SimNetSlice sl = { .slice_axis = 0u, .slice_active = s_cfg.slice_active ? 1u : 0u, .slice_pos = s_cfg.slice_z };
            (void)sim_client_send_slice(&s_client, &sl);
        }
        return true;
    }
    if (key == KEY_LEFTBRACE) {
        s_cfg.slice_active = true;
        s_cfg.slice_z -= 0.015f;
        if (s_cfg.slice_z < -0.090f) s_cfg.slice_z = -0.090f;
        if (s_remote_mode) {
            SimNetSlice sl = { .slice_axis = 0u, .slice_active = 1u, .slice_pos = s_cfg.slice_z };
            (void)sim_client_send_slice(&s_client, &sl);
        }
        return true;
    }
    if (key == KEY_RIGHTBRACE) {
        s_cfg.slice_active = true;
        s_cfg.slice_z += 0.015f;
        if (s_cfg.slice_z > 0.090f) s_cfg.slice_z = 0.090f;
        if (s_remote_mode) {
            SimNetSlice sl = { .slice_axis = 0u, .slice_active = 1u, .slice_pos = s_cfg.slice_z };
            (void)sim_client_send_slice(&s_client, &sl);
        }
        return true;
    }
    if (key == KEY_W) {
        s_cfg.wall_mode = (s_cfg.wall_mode + 1u) % 3u;
        return true;
    }
    if (key == KEY_F) {
        s_cfg.drop_mode = (GranDropMode)(((uint32_t)s_cfg.drop_mode + 1u) % GRAN_DROP_COUNT);
        if (s_remote_mode) granbox_sync_remote_cfg(true, false);
        else gran_gpu_sim_reset_ex(&s_sim, s_cfg.seed, s_cfg.drop_mode, s_cfg.solver, s_cfg.ablation_flags, false);
        return true;
    }
    if (key == KEY_R) {
        s_cfg.seed++;
        if (s_remote_mode) granbox_sync_remote_cfg(true, true);
        else gran_gpu_sim_reset_ex(&s_sim, s_cfg.seed, s_cfg.drop_mode, s_cfg.solver, s_cfg.ablation_flags, true);
        return true;
    }
    return false;
}

static uint8_t granbox_route_key(uint32_t key) {
    switch (key) {
        case KEY_ESC: case KEY_Q: case KEY_SPACE: case KEY_V:
        case KEY_S:   case KEY_1: case KEY_2:     case KEY_3: case KEY_4:
        case KEY_G:   case KEY_X: case KEY_LEFTBRACE: case KEY_RIGHTBRACE:
        case KEY_W:   case KEY_F: case KEY_R:
            return ENGINE_KEY_TAP;
        default:
            return ENGINE_KEY_IGNORE;
    }
}

static const EngineApp s_granbox_app = {
    .help            = "GPU Real-Shape Polyhedral Granular Box (20x20x20 cm) — Drag Orbit, Wheel Zoom, Space Pause, S/1-4 Solver, V Mix/Clay/Forces, G 40Hz Shake, X/[ ] 3D Slice, F Mixed/Staged, W Glass Walls, R New GPU Pour.",
    .configure       = granbox_configure,
    .init            = granbox_init,
    .shutdown        = granbox_shutdown,
    .create_targets  = granbox_create_targets,
    .destroy_targets = granbox_destroy_targets,
    .clear_color     = granbox_clear_color,
    .claim_frame     = granbox_claim_frame,
    .prepare_draw    = granbox_prepare_draw,
    .draw            = granbox_draw,
    .advance         = granbox_advance,
    .busy            = granbox_busy,
    .click           = granbox_click,
    .drag            = granbox_drag,
    .scroll          = granbox_scroll,
    .key             = granbox_key,
    .route_key       = granbox_route_key,
};

const EngineApp *engine_app(void) {
    return &s_granbox_app;
}
