#include "concrete.h"
#include "engine/app.h"
#include "input/pointer.h"
#include "render/renderer.h"
#include "sim/concrete_net_backend.h"
#include "sim/gpu_sim.h"
#include "sim_net/sim_client.h"
#include "sim_net/sim_server.h"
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
static uint32_t           s_seed        = 0x20C04E71u;
static uint32_t           s_cli_mode    = 0u; // Optional preset CLI for reproducible captures
static uint32_t           s_cli_vis     = 0u;
static uint32_t           s_cli_preset  = 0u;
static uint32_t           s_cli_substeps = 8u;
static ConcreteSolverMode s_cli_solver  = CONCRETE_SOLVER_EXACT;
static uint32_t           s_cli_grid_n  = CONCRETE_GRID_N;
static uint32_t           s_cli_ablation = CONCRETE_ABLATION_NONE;
static float              s_cli_target_kn = -1.0f;
static const char        *s_cli_engram  = nullptr;

static bool                    s_remote_mode   = false;
static char                    s_remote_host[128] = "127.0.0.1";
static uint16_t                s_remote_port   = 7777u;
static SimNetClient            s_client        = {0};
static SimGpuUploadRing        s_upload_ring   = {0};
static ConcreteClientRestCache s_rest_cache    = {0};
static uint32_t                s_rx_scene_seq  = 0u;
static uint32_t                s_rx_frame_seq  = 0u;
static uint8_t                *s_rx_static_buf = nullptr;
static size_t                  s_rx_static_cap = 0u;
static uint8_t                *s_rx_telem_buf  = nullptr;
static size_t                  s_rx_telem_cap  = 0u;
static uint8_t                *s_rx_wire_buf   = nullptr;
static size_t                  s_rx_wire_cap   = 0u;

static int parse_i64_exact(const char *s, long long *out) {
    if (s == nullptr || *s == '\0') return -1;
    char *end = nullptr;
    long long v = strtoll(s, &end, 10);
    if (end == s || *end != '\0') return -1;
    *out = v;
    return 0;
}

static int parse_pos_f32_exact(const char *s, float max_val, float *out) {
    if (s == nullptr || *s == '\0') return -1;
    char *end = nullptr;
    double v = strtod(s, &end);
    if (end == s || *end != '\0' || !isfinite(v) || v <= 0.0 || v > (double)max_val) return -1;
    *out = (float)v;
    return 0;
}

static int parse_ablation_flag(const char *v, uint32_t *out) {
    if (strcmp(v, "none") == 0) {
        *out = CONCRETE_ABLATION_NONE;
        return 0;
    }
    if (strcmp(v, "fp16_accum") == 0 || strcmp(v, "no_fp32_accum") == 0) {
        *out = CONCRETE_ABLATION_FP16_ACCUM;
        return 0;
    }
    if (strcmp(v, "no_crack_promote") == 0 || strcmp(v, "no_promotion") == 0) {
        *out = CONCRETE_ABLATION_NO_CRACK_PROMOTE;
        return 0;
    }
    if (strcmp(v, "no_engram_gate") == 0 || strcmp(v, "no_context_gate") == 0) {
        *out = CONCRETE_ABLATION_NO_ENGRAM_GATE;
        return 0;
    }
    if (strcmp(v, "coarse_quant") == 0) {
        *out = CONCRETE_ABLATION_COARSE_QUANT;
        return 0;
    }
    if (strcmp(v, "no_matrix_absorb") == 0) {
        *out = CONCRETE_ABLATION_NO_MATRIX_ABSORB;
        return 0;
    }
    return -1;
}

static int concrete_configure(int argc, char **argv) {
    bool      bench_mode   = false;
    bool      serve_mode   = false;
    bool      substeps_set = false;
    uint16_t  serve_port   = k_sim_net_default_port;
    long long bench_steps  = 0;

    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            printf("3D Mesoscale Concrete Acoustic Stress-Wave Simulator (OSB-PD, 20cm cube)\n"
                   "  --solver=exact|mla_quant|engram_nsa\n"
                   "                                  Physics solver (default: exact)\n"
                   "  --grid=N                        3D lattice resolution 8..64 (default: 24)\n"
                   "  --bench=STEPS                   Run headless GPU benchmark and exit\n"
                   "  --load=ramp|pulse|crush         Loading curve (default: ramp 10->100 kN)\n"
                   "  --target-kn=KN                  Target peak load in kN (default: 100, or 1200 for crush)\n"
                   "  --vis=wave|phase|shear|dmg|vel  Visualization mode (default: wave)\n"
                   "  --preset=std|contrast|uhpc      Concrete material preset\n"
                   "  --substeps=N                    GPU microsecond substeps per step (1..64, default: 8)\n"
                   "  --seed=N                        Mesostructure RNG seed (>= 1)\n"
                   "  --engram=PATH                   Load calibrated ENGR0001 binary table\n"
                   "  --ablation=none|fp16_accum|no_fp32_accum|no_crack_promote|no_engram_gate|no_context_gate|coarse_quant|no_matrix_absorb\n"
                   "                                  Empirical failure ablation hook (default: none)\n"
                   "  --serve=PORT                    Run headless Vulkan 1.4 compute server on TCP PORT (raw io_uring)\n"
                   "  --connect=HOST:PORT             Connect local Vulkan 1.4 viewer to remote compute server\n");
            return 1;
        }
        if (strncmp(arg, "--solver=", 9) == 0) {
            const char *v = arg + 9;
            if (strcmp(v, "exact") == 0)           s_cli_solver = CONCRETE_SOLVER_EXACT;
            else if (strcmp(v, "mla_quant") == 0)  s_cli_solver = CONCRETE_SOLVER_MLA_QUANT;
            else if (strcmp(v, "engram_nsa") == 0) s_cli_solver = CONCRETE_SOLVER_ENGRAM_NSA;
            else {
                fprintf(stderr, "[concrete] invalid --solver='%s' (expected exact|mla_quant|engram_nsa)\n", v);
                return -1;
            }
        } else if (strncmp(arg, "--grid=", 7) == 0) {
            long long gn = 0;
            if (parse_i64_exact(arg + 7, &gn) != 0 ||
                gn < (long long)CONCRETE_MIN_GRID_N || gn > (long long)CONCRETE_MAX_GRID_N) {
                fprintf(stderr, "[concrete] invalid --grid='%s' (expected %u..%u)\n",
                        arg + 7, CONCRETE_MIN_GRID_N, CONCRETE_MAX_GRID_N);
                return -1;
            }
            s_cli_grid_n = (uint32_t)gn;
        } else if (strncmp(arg, "--bench=", 8) == 0) {
            long long st = 0;
            if (parse_i64_exact(arg + 8, &st) != 0 || st < 0 || st > 1000000) {
                fprintf(stderr, "[concrete] invalid --bench='%s' (expected integer >= 0)\n", arg + 8);
                return -1;
            }
            bench_mode  = true;
            bench_steps = st;
        } else if (strncmp(arg, "--load=", 7) == 0) {
            const char *v = arg + 7;
            if (strcmp(v, "ramp") == 0)       s_cli_mode = LOAD_RAMP_10_100KN;
            else if (strcmp(v, "pulse") == 0) s_cli_mode = LOAD_ACOUSTIC_PULSE;
            else if (strcmp(v, "crush") == 0) s_cli_mode = LOAD_CRUSH_1200KN;
            else {
                fprintf(stderr, "[concrete] invalid --load='%s' (expected ramp|pulse|crush)\n", v);
                return -1;
            }
        } else if (strncmp(arg, "--target-kn=", 12) == 0) {
            float tk = 0.0f;
            if (parse_pos_f32_exact(arg + 12, 100000.0f, &tk) != 0) {
                fprintf(stderr, "[concrete] invalid --target-kn='%s' (expected finite value in (0, 100000])\n", arg + 12);
                return -1;
            }
            s_cli_target_kn = tk;
        } else if (strncmp(arg, "--vis=", 6) == 0) {
            const char *v = arg + 6;
            if (strcmp(v, "wave") == 0)       s_cli_vis = VIS_PRESSURE_WAVE;
            else if (strcmp(v, "phase") == 0) s_cli_vis = VIS_PHASE_WAVE;
            else if (strcmp(v, "shear") == 0) s_cli_vis = VIS_SHEAR_PLASTIC;
            else if (strcmp(v, "dmg") == 0)   s_cli_vis = VIS_DAMAGE_CRACKS;
            else if (strcmp(v, "vel") == 0)   s_cli_vis = VIS_PARTICLE_VEL;
            else {
                fprintf(stderr, "[concrete] invalid --vis='%s' (expected wave|phase|shear|dmg|vel)\n", v);
                return -1;
            }
        } else if (strncmp(arg, "--preset=", 9) == 0) {
            const char *v = arg + 9;
            if (strcmp(v, "std") == 0 || strcmp(v, "standard") == 0) s_cli_preset = PRESET_STANDARD;
            else if (strcmp(v, "contrast") == 0)                     s_cli_preset = PRESET_HIGH_CONTRAST;
            else if (strcmp(v, "uhpc") == 0)                         s_cli_preset = PRESET_HIGH_STRENGTH;
            else {
                fprintf(stderr, "[concrete] invalid --preset='%s' (expected std|contrast|uhpc)\n", v);
                return -1;
            }
        } else if (strncmp(arg, "--substeps=", 11) == 0) {
            long long n = 0;
            if (parse_i64_exact(arg + 11, &n) != 0 || n < 1 || n > 64) {
                fprintf(stderr, "[concrete] invalid --substeps='%s' (expected 1..64)\n", arg + 11);
                return -1;
            }
            s_cli_substeps = (uint32_t)n;
            substeps_set = true;
        } else if (strncmp(arg, "--seed=", 7) == 0) {
            long long sd = 0;
            if (parse_i64_exact(arg + 7, &sd) != 0 || sd < 1 || sd > 0xFFFFFFFFLL) {
                fprintf(stderr, "[concrete] invalid --seed='%s' (expected >= 1)\n", arg + 7);
                return -1;
            }
            s_seed = (uint32_t)sd;
        } else if (strncmp(arg, "--engram=", 9) == 0) {
            if (arg[9] == '\0') {
                fprintf(stderr, "[concrete] empty --engram path\n");
                return -1;
            }
            s_cli_engram = arg + 9;
        } else if (strncmp(arg, "--ablation=", 11) == 0) {
            if (parse_ablation_flag(arg + 11, &s_cli_ablation) != 0) {
                fprintf(stderr, "[concrete] invalid --ablation='%s'\n", arg + 11);
                return -1;
            }
        } else if (strncmp(arg, "--serve=", 8) == 0) {
            long long p = 0;
            if (parse_i64_exact(arg + 8, &p) != 0 || p < 0 || p > 65535) {
                fprintf(stderr, "[concrete] invalid --serve='%s' (expected port 0..65535)\n", arg + 8);
                return -1;
            }
            serve_mode = true;
            serve_port = (uint16_t)p;
        } else if (strncmp(arg, "--connect=", 10) == 0) {
            if (sim_net_parse_endpoint(arg + 10, s_remote_host, sizeof(s_remote_host), &s_remote_port) != 0) {
                fprintf(stderr, "[concrete] invalid --connect='%s' (expected HOST:PORT)\n", arg + 10);
                return -1;
            }
            s_remote_mode = true;
        } else {
            fprintf(stderr, "[concrete] unknown option '%s' (run --help)\n", arg);
            return -1;
        }
    }

    if (s_remote_mode && !substeps_set) {
        s_cli_substeps = 16u;
    }

    if (serve_mode) {
        SimServerOpts sopts = {
            .bind_ip    = "0.0.0.0",
            .port       = serve_port,
            .target_fps = 60u,
            .quiet      = false,
        };
        const SimServerBackend *be = concrete_net_server_backend();
        return (sim_server_run(&sopts, &be, 1u) == 0) ? 1 : -1;
    }

    if (!bench_mode) {
        return 0;
    }

    if (bench_steps == 0) {
        printf("[ConcreteBench] solver=%s grid_n=%u bond_vram_bytes=0 total_vram_bytes=0 gpu_ms_step=0.000000 p_wave_arrival_us=0.0000 peak_stress_pa=0.00 crack_frac=0.000000 l2_disp_error=0.000000 l2_stress_error=0.000000\n",
               concrete_solver_name(s_cli_solver), s_cli_grid_n);
        fflush(stdout);
        return 1;
    }

    VulkanContext vk = {0};
    if (vulkan_context_init(&vk) != VULKAN_SUCCESS) {
        fprintf(stderr, "[concrete] vulkan_context_init failed\n");
        return -1;
    }
    if (bda_system_init(&vk) != 0) {
        fprintf(stderr, "[concrete] bda_system_init failed\n");
        vulkan_context_shutdown(&vk);
        return -1;
    }

    ConcreteConfig cfg = {
        .preset             = (ConcretePreset)s_cli_preset,
        .load_mode          = (ConcreteLoadMode)s_cli_mode,
        .vis_mode           = (ConcreteVisMode)s_cli_vis,
        .solver             = s_cli_solver,
        .grid_n             = s_cli_grid_n,
        .ablation_flags     = s_cli_ablation,
        .start_kn           = 10.0f,
        .target_kn          = (s_cli_target_kn > 0.0f) ? s_cli_target_kn
                            : ((s_cli_mode == LOAD_CRUSH_1200KN) ? 1200.0f : 100.0f),
        .substeps_per_frame = s_cli_substeps,
    };
    ConcreteSimInitCfg ic = {
        .preset             = cfg.preset,
        .load_mode          = cfg.load_mode,
        .vis_mode           = cfg.vis_mode,
        .solver             = cfg.solver,
        .grid_n             = cfg.grid_n,
        .ablation_flags     = cfg.ablation_flags,
        .seed               = s_seed,
        .substeps_per_frame = cfg.substeps_per_frame,
        .engram_path        = s_cli_engram,
        .quiet              = true,
    };
    ConcreteGpuSim sim = {0};
    if (concrete_gpu_sim_init_ex(&vk, &sim, &ic, &cfg) != 0) {
        fprintf(stderr, "[concrete] concrete_gpu_sim_init_ex failed\n");
        vulkan_context_shutdown(&vk);
        return -1;
    }

    ConcreteBenchResult res = {0};
    if (concrete_gpu_sim_bench_run(&sim, &cfg, (uint32_t)bench_steps, true, &res) != 0) {
        fprintf(stderr, "[concrete] concrete_gpu_sim_bench_run failed\n");
        concrete_gpu_sim_shutdown(&sim);
        vulkan_context_shutdown(&vk);
        return -1;
    }

    printf("[ConcreteBench] solver=%s grid_n=%u bond_vram_bytes=%llu total_vram_bytes=%llu gpu_ms_step=%.6f p_wave_arrival_us=%.4f peak_stress_pa=%.2f crack_frac=%.6f l2_disp_error=%.6f l2_stress_error=%.6f\n",
           concrete_solver_name(s_cli_solver), res.grid_n,
           (unsigned long long)res.bond_vram_bytes,
           (unsigned long long)res.total_vram_bytes,
           res.gpu_ms_step, res.p_wave_arrival_us,
           res.peak_stress_pa, res.crack_frac,
           res.l2_disp_error, res.l2_stress_error);
    fflush(stdout);

    concrete_gpu_sim_shutdown(&sim);
    vulkan_context_shutdown(&vk);
    return 1;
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
        .solver             = s_cli_solver,
        .grid_n             = s_cli_grid_n,
        .ablation_flags     = s_cli_ablation,
        .start_kn           = 10.0f,
        .target_kn          = (s_cli_target_kn > 0.0f) ? s_cli_target_kn
                            : ((s_cli_mode == LOAD_CRUSH_1200KN) ? 1200.0f : 100.0f),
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

    // In remote client mode, initialize with compressed MLA layout locally to keep laptop VRAM tiny
    ConcreteConfig local_cfg = s_cfg;
    if (s_remote_mode) {
        local_cfg.solver = CONCRETE_SOLVER_MLA_QUANT;
    }
    if (concrete_gpu_sim_init(vk, &s_sim, &local_cfg, s_seed) != 0) {
        return -1;
    }
    if (concrete_renderer_init(vk) != 0) {
        concrete_gpu_sim_shutdown(&s_sim);
        return -1;
    }
    if (s_remote_mode) {
        if (concrete_net_client_cache_rest(&s_sim, &s_rest_cache) != 0) {
            concrete_renderer_shutdown(vk);
            concrete_gpu_sim_shutdown(&s_sim);
            return -1;
        }
        VkDeviceSize slot_sz = (VkDeviceSize)s_sim.particle_count *
                               (sizeof(ConcreteParticleGpu) + sizeof(ConcreteFieldGpu)) +
                               CONCRETE_HISTORY_LEN * sizeof(ConcreteHistSample) +
                               sizeof(ConcreteSensorGpu);
        if (sim_upload_ring_init(vk, &s_upload_ring, slot_sz) != 0) {
            concrete_net_client_free_rest(&s_rest_cache);
            concrete_renderer_shutdown(vk);
            concrete_gpu_sim_shutdown(&s_sim);
            return -1;
        }
        SimNetConfig nc = {0};
        concrete_net_pack_config(&s_cfg, s_seed, false, &nc);
        if (sim_client_start(&s_client, s_remote_host, s_remote_port, &nc) != 0) {
            sim_upload_ring_shutdown(&s_upload_ring);
            concrete_net_client_free_rest(&s_rest_cache);
            concrete_renderer_shutdown(vk);
            concrete_gpu_sim_shutdown(&s_sim);
            return -1;
        }
        printf("[concrete] Layer-3 local renderer connected to remote compute server %s:%u (raw io_uring)\n",
               s_remote_host, (unsigned)s_remote_port);
        fflush(stdout);
    }
    return 0;
}

static void concrete_shutdown(VulkanContext *vk) {
    VulkanContext *ctx = vk != nullptr ? vk : s_vk;
    if (s_remote_mode) {
        sim_client_stop(&s_client);
        sim_upload_ring_shutdown(&s_upload_ring);
        concrete_net_client_free_rest(&s_rest_cache);
        free(s_rx_static_buf); s_rx_static_buf = nullptr; s_rx_static_cap = 0u;
        free(s_rx_telem_buf);  s_rx_telem_buf  = nullptr; s_rx_telem_cap  = 0u;
        free(s_rx_wire_buf);   s_rx_wire_buf   = nullptr; s_rx_wire_cap   = 0u;
    }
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
    if (s_remote_mode) {
        SimNetSceneHdr sh = {0};
        if (sim_client_copy_scene(&s_client, &s_rx_scene_seq, &sh,
                                  &s_rx_static_buf, &s_rx_static_cap)) {
            if (sh.seed != s_sim.seed) {
                ConcreteConfig local_cfg = s_cfg;
                local_cfg.solver = CONCRETE_SOLVER_MLA_QUANT;
                (void)vkDeviceWaitIdle(s_vk->device);
                if (concrete_gpu_sim_reset(&s_sim, &local_cfg, sh.seed) == 0) {
                    (void)concrete_net_client_cache_rest(&s_sim, &s_rest_cache);
                }
            }
            if (sh.static_bytes == sizeof(s_sim.mats) && s_rx_static_buf != nullptr) {
                memcpy(s_sim.mats, s_rx_static_buf, sizeof(s_sim.mats));
                (void)da_buffer_write(&s_sim.mats_buf, 0u, s_sim.mats, sizeof(s_sim.mats));
            }
        }
        SimNetFrameHdr fh = {0};
        if (sim_client_copy_frame(&s_client, &s_rx_frame_seq, &fh,
                                  &s_rx_telem_buf, &s_rx_telem_cap,
                                  &s_rx_wire_buf, &s_rx_wire_cap)) {
            (void)concrete_net_client_upload_frame(&s_sim, &s_rest_cache, &s_upload_ring, cmd,
                                                   s_cur_acquire, s_cur_point,
                                                   &fh, s_rx_telem_buf, s_rx_wire_buf);
        }
        return;
    }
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
    if (s_remote_mode) return true;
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

static void concrete_sync_remote_cfg(bool reset_req) {
    if (!s_remote_mode) return;
    SimNetConfig nc = {0};
    concrete_net_pack_config(&s_cfg, s_seed, reset_req, &nc);
    (void)sim_client_send_config(&s_client, &nc);
}

static void concrete_sync_remote_slice(void) {
    if (!s_remote_mode) return;
    SimNetSlice sl = {
        .slice_axis   = s_cfg.slice_axis,
        .slice_active = (s_cfg.slice_axis < 3u) ? 1u : 0u,
        .slice_pos    = s_cfg.slice_pos,
    };
    (void)sim_client_send_slice(&s_client, &sl);
}

static bool concrete_key(uint32_t key, EngineKeyContext *ctx) {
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
        s_cfg.paused  = true;
        s_single_step = 4u; // Step +1.0 us cleanly!
        if (s_remote_mode) {
            (void)sim_client_send_control(&s_client, SIM_CTRL_SINGLE_STEP, 4u);
        }
        return true;
    }
    if (key == KEY_1) { s_cfg.vis_mode = VIS_PRESSURE_WAVE; return true; }
    if (key == KEY_2) { s_cfg.vis_mode = VIS_PHASE_WAVE;    return true; }
    if (key == KEY_3) { s_cfg.vis_mode = VIS_SHEAR_PLASTIC; return true; }
    if (key == KEY_4) { s_cfg.vis_mode = VIS_DAMAGE_CRACKS; return true; }
    if (key == KEY_5) { s_cfg.vis_mode = VIS_PARTICLE_VEL;  return true; }

    if (key == KEY_C) {
        s_cfg.slice_axis = (s_cfg.slice_axis + 1u) % 4u;
        concrete_sync_remote_slice();
        return true;
    }
    if (key == KEY_LEFTBRACE || key == KEY_Z) {
        s_cfg.slice_pos -= 0.01f;
        if (s_cfg.slice_pos < -0.095f) s_cfg.slice_pos = -0.095f;
        concrete_sync_remote_slice();
        return true;
    }
    if (key == KEY_RIGHTBRACE || key == KEY_X) {
        s_cfg.slice_pos += 0.01f;
        if (s_cfg.slice_pos > 0.105f) s_cfg.slice_pos = 0.105f;
        concrete_sync_remote_slice();
        return true;
    }
    if (key == KEY_P) {
        s_cfg.load_mode = (ConcreteLoadMode)(((uint32_t)s_cfg.load_mode + 1u) % LOAD_MODE_COUNT);
        s_cfg.target_kn = (s_cfg.load_mode == LOAD_CRUSH_1200KN) ? 1200.0f : 100.0f;
        if (s_remote_mode) concrete_sync_remote_cfg(true);
        else (void)concrete_gpu_sim_reset(&s_sim, &s_cfg, s_seed);
        return true;
    }
    if (key == KEY_M) {
        s_cfg.preset = (ConcretePreset)(((uint32_t)s_cfg.preset + 1u) % PRESET_COUNT);
        if (s_remote_mode) {
            concrete_sync_remote_cfg(true);
        } else {
            concrete_gpu_sim_update_materials(&s_sim, &s_cfg);
            (void)concrete_gpu_sim_reset(&s_sim, &s_cfg, s_seed);
        }
        return true;
    }
    if (key == KEY_T) {
        if (s_cfg.substeps_per_frame < 4u)       s_cfg.substeps_per_frame = 4u;
        else if (s_cfg.substeps_per_frame < 8u)  s_cfg.substeps_per_frame = 8u;
        else if (s_cfg.substeps_per_frame < 16u) s_cfg.substeps_per_frame = 16u;
        else if (s_cfg.substeps_per_frame < 32u) s_cfg.substeps_per_frame = 32u;
        else                                     s_cfg.substeps_per_frame = 2u;
        concrete_sync_remote_cfg(false);
        return true;
    }
    if (key == KEY_UP) {
        s_cfg.target_kn = (s_cfg.target_kn < 100.0f) ? (s_cfg.target_kn + 20.0f)
                        : (s_cfg.target_kn < 1200.0f ? (s_cfg.target_kn + 100.0f) : 1200.0f);
        concrete_sync_remote_cfg(false);
        return true;
    }
    if (key == KEY_DOWN) {
        s_cfg.target_kn = (s_cfg.target_kn > 200.0f) ? (s_cfg.target_kn - 100.0f)
                        : (s_cfg.target_kn > 20.0f ? (s_cfg.target_kn - 20.0f) : 20.0f);
        concrete_sync_remote_cfg(false);
        return true;
    }
    if (key == KEY_R) {
        s_seed += 7919u;
        s_cfg.paused = false;
        if (s_remote_mode) concrete_sync_remote_cfg(true);
        else (void)concrete_gpu_sim_reset(&s_sim, &s_cfg, s_seed);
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
