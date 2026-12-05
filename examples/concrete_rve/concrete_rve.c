#include "concrete_rve.h"
#include "engine/app.h"
#include "meta/rve_engram.h"
#include "meta/rve_meta_gpu.h"
#include "meta/rve_meta_types.h"
#include "render/renderer.h"
#include "sim/rve_export.h"
#include "sim/rve_gpu.h"
#include "sim/rve_net_backend.h"
#include "sim_net/sim_client.h"
#include "sim_net/sim_server.h"
#include "vulkan/bda.h"
#include "vulkan/core.h"
#include "vulkan/memory.h"
#include <errno.h>
#include <limits.h>
#include <linux/input-event-codes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct DepthSlot {
    VkImage        image;
    VkDeviceMemory mem;
    VkImageView    view;
} DepthSlot;

static VulkanContext *s_vk          = nullptr;
static RveGpuSim      s_sim         = {0};
static RveConfig      s_cfg         = {0};
static RveCamera      s_cam         = {
    .yaw    = 0.56f,
    .pitch  = 0.36f,
    .dist   = 0.14f,
    .target = { 0.0f, 0.018f, 0.0f },
};
static DepthSlot          s_depth[4]      = {0};
static VkSemaphore        s_cur_acquire   = VK_NULL_HANDLE;
static uint64_t           s_cur_point     = 0ull;
static float              s_clock_s       = 0.0f;

static bool               s_remote_mode   = false;
static char               s_remote_host[128] = "127.0.0.1";
static uint16_t           s_remote_port   = 7777u;
static SimNetClient       s_client        = {0};
static SimGpuUploadRing   s_upload_ring   = {0};
static RveClientRestCache s_rest_cache    = {0};
static uint32_t           s_rx_scene_seq  = 0u;
static uint32_t           s_rx_frame_seq  = 0u;
static uint8_t           *s_rx_telem_buf  = nullptr;
static size_t             s_rx_telem_cap  = 0u;
static uint8_t           *s_rx_wire_buf   = nullptr;
static size_t             s_rx_wire_cap   = 0u;

static void init_default_config(void) {
    if (s_cfg.grid.nx != 0u) return;
    RveSpec spec;
    rve_default_spec(RVE_BINDER_STANDARD, RVE_ADHESION_STANDARD, RVE_ADHESION_STANDARD,
                     RVE_LOAD_UNIAXIAL_COMP, &spec);
    rve_default_grid(1u, 1u, 1u, &spec, 1u, &s_cfg.grid);
    s_cfg.level              = RVE_LEVEL_0_MICRO;
    s_cfg.vis_mode           = RVE_VIS_REAL_PHASE;
    s_cfg.substeps_per_frame = 4u;
    s_cfg.paused             = false;
    s_cfg.slice_axis         = 0u;
    s_cfg.slice_pos          = 0.008f;
    s_cfg.show_binder        = true;
    s_cfg.show_grains        = true;
}

static int parse_finite_float(const char *s, float *out) {
    if (s == nullptr || *s == '\0') return -1;
    char *end = nullptr;
    errno = 0;
    float v = strtof(s, &end);
    if (errno == ERANGE || end == s || *end != '\0' || !isfinite(v)) return -1;
    *out = v;
    return 0;
}

static int parse_strict_i32(const char *s, int *out) {
    if (s == nullptr || *s == '\0') return -1;
    char *end = nullptr;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno == ERANGE || end == s || *end != '\0' || v < INT_MIN || v > INT_MAX) return -1;
    *out = (int)v;
    return 0;
}

static int parse_strict_u32(const char *s, uint32_t *out) {
    if (s == nullptr || *s == '\0' || s[0] == '-') return -1;
    char *end = nullptr;
    errno = 0;
    unsigned long v = strtoul(s, &end, 10);
    if (errno == ERANGE || end == s || *end != '\0' || v > UINT32_MAX) return -1;
    *out = (uint32_t)v;
    return 0;
}

static int parse_grid_dims(const char *s, uint32_t max_dim, uint32_t *nx, uint32_t *ny, uint32_t *nz) {
    if (s == nullptr || *s == '\0' || strchr(s, '-') != nullptr) return -1;
    unsigned a = 0u, b = 0u, c = 0u;
    char extra = '\0';
    if (sscanf(s, "%ux%ux%u%c", &a, &b, &c, &extra) == 3 &&
        a >= 1u && a <= max_dim && b >= 1u && b <= max_dim && c >= 1u && c <= max_dim) {
        *nx = a; *ny = b; *nz = c;
        return 0;
    }
    return -1;
}

static int parse_adhesion_arg(const char *v, RveAdhesionPreset *out_preset, float *out_val) {
    if (v == nullptr || *v == '\0') return -1;
    if (strcmp(v, "weak") == 0) {
        *out_preset = RVE_ADHESION_WEAK;
        *out_val    = rve_adhesion_preset_value(RVE_ADHESION_WEAK);
        return 0;
    }
    if (strcmp(v, "std") == 0 || strcmp(v, "standard") == 0) {
        *out_preset = RVE_ADHESION_STANDARD;
        *out_val    = rve_adhesion_preset_value(RVE_ADHESION_STANDARD);
        return 0;
    }
    if (strcmp(v, "strong") == 0) {
        *out_preset = RVE_ADHESION_STRONG;
        *out_val    = rve_adhesion_preset_value(RVE_ADHESION_STRONG);
        return 0;
    }
    float f = 0.0f;
    if (parse_finite_float(v, &f) != 0 || f < 0.05f || f > 1.00f) return -1;
    *out_val = f;
    *out_preset = (f < 0.42f) ? RVE_ADHESION_WEAK
                : ((f > 0.78f) ? RVE_ADHESION_STRONG : RVE_ADHESION_STANDARD);
    return 0;
}

static bool ends_with_csv(const char *s) {
    if (s == nullptr) return false;
    size_t len = strlen(s);
    return len >= 4u && strcmp(s + len - 4u, ".csv") == 0;
}

static int rve_configure(int argc, char **argv) {
    init_default_config();

    bool headless         = false;
    bool serve_mode       = false;
    uint16_t serve_port   = k_sim_net_default_port;
    bool grid_explicit    = false;
    bool level_explicit   = false;
    bool solver_explicit  = false;
    bool confine_explicit = false;
    bool stress_explicit  = false;
    bool stride_explicit  = false;
    bool bench_zero       = false;

    uint32_t steps  = 300u;
    uint32_t stride = 10u;
    const char *export_arg         = nullptr;
    const char *export_engram_path = nullptr;
    const char *engram_in_path     = nullptr;

    RveSolverMode solver         = RVE_SOLVER_EXACT;
    uint32_t      ablation_flags = RVE_ABLATION_NONE;
    uint32_t      sand_cnt       = s_cfg.grid.base_spec.box.sand_count;
    uint32_t      stone_cnt      = s_cfg.grid.base_spec.box.stone_count;

    float adh_sand  = s_cfg.grid.base_spec.box.adhesion.adhesion_sand;
    float adh_stone = s_cfg.grid.base_spec.box.adhesion.adhesion_stone;
    RveAdhesionPreset adh_sand_preset  = s_cfg.grid.base_spec.box.adhesion_sand_preset;
    RveAdhesionPreset adh_stone_preset = s_cfg.grid.base_spec.box.adhesion_stone_preset;
    RveBinderStrength bstr = s_cfg.grid.base_spec.box.binder_strength;
    RveLoadMode lmode = s_cfg.grid.base_spec.load_mode;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printf("Multi-Scale Concrete RVE Protocol Simulator (Level 0 Micro, Level 1 Multi-Box, Level 2 Meta)\n"
                   "  --headless                 Run Vulkan 1.4 compute without Wayland window\n"
                   "  --bench=N                  Run N headless GPU substeps with VkQueryPool timing (0=dry exit)\n"
                   "  --solver=exact|mla_quant|engram_nsa|meta\n"
                   "  --level=0|1|2              0=Micro-RVE (1x1x1), 1=Multi-Box (2x2x2), 2=Macro Meta (4x4x4)\n"
                   "  --grid=NxMxK               Explicit box grid (1x1x1..3x3x3 exact, up to 8x8x8 meta)\n"
                   "  --sand=N                   Sand grains per box [1..8] (default 6)\n"
                   "  --stone=N                  Coarse stones per box [1] (default 1)\n"
                   "  --binder=weak|std|standard|powerful\n"
                   "  --adhesion-sand=weak|std|strong|F   Sand ITZ adhesion [0.05..1.0]\n"
                   "  --adhesion-stone=weak|std|strong|F  Stone ITZ adhesion [0.05..1.0]\n"
                   "  --load=uniaxial|uniaxial_comp|triaxial|shear|direct_shear|hydrostatic\n"
                   "  --confine-mpa=F            Confining/normal pressure [MPa]\n"
                   "  --stress-mpa=F             Target axial/hydrostatic stress [MPa]\n"
                   "  --strain=F                 Target strain (default 0.0045)\n"
                   "  --steps=N                  Total substeps (default 300)\n"
                   "  --stride=N                 Trajectory export stride\n"
                   "  --seed=N                   Master RNG seed\n"
                   "  --export=PATH              Export CSV path (*.csv) or PREFIX.{rvegt,csv,json}\n"
                   "  --export-engram=PATH       Export calibrated ENGR0001 Physics Engram table\n"
                   "  --engram=PATH              Load ENGR0001 Physics Engram table\n"
                   "  --ablation=none|fp16_accum|no_fp32_accum|no_crack_promote|no_engram_gate|coarse_quant|no_matrix_absorb\n"
                   "  --serve=PORT               Run headless Vulkan 1.4 compute server on TCP PORT (raw io_uring)\n"
                   "  --connect=HOST:PORT        Connect local Vulkan 1.4 viewer to remote compute server\n");
            return 1;
        }
        if (strcmp(argv[i], "--headless") == 0) {
            headless = true;
        } else if (strncmp(argv[i], "--bench=", 8) == 0) {
            int n = 0;
            if (parse_strict_i32(argv[i] + 8, &n) != 0 || n < 0) {
                fprintf(stderr, "[concrete_rve] invalid --bench argument: '%s'\n", argv[i] + 8);
                return -1;
            }
            headless = true;
            steps = (uint32_t)n;
            bench_zero = (n == 0);
        } else if (strncmp(argv[i], "--solver=", 9) == 0) {
            const char *v = argv[i] + 9;
            if (strcmp(v, "exact") == 0)           solver = RVE_SOLVER_EXACT;
            else if (strcmp(v, "mla_quant") == 0)  solver = RVE_SOLVER_MLA_QUANT;
            else if (strcmp(v, "engram_nsa") == 0) solver = RVE_SOLVER_ENGRAM_NSA;
            else if (strcmp(v, "meta") == 0)       solver = RVE_SOLVER_META;
            else {
                fprintf(stderr, "[concrete_rve] invalid --solver argument: '%s'\n", v);
                return -1;
            }
            solver_explicit = true;
        } else if (strncmp(argv[i], "--level=", 8) == 0) {
            int lv = 0;
            if (parse_strict_i32(argv[i] + 8, &lv) != 0 || lv < 0 || lv > 2) {
                fprintf(stderr, "[concrete_rve] invalid --level argument: '%s'\n", argv[i] + 8);
                return -1;
            }
            s_cfg.level = (RveLevel)lv;
            level_explicit = true;
            if (!grid_explicit) {
                if (s_cfg.level == RVE_LEVEL_2_MACRO)      { s_cfg.grid.nx = 4u; s_cfg.grid.ny = 4u; s_cfg.grid.nz = 4u; }
                else if (s_cfg.level == RVE_LEVEL_1_MULTI) { s_cfg.grid.nx = 2u; s_cfg.grid.ny = 2u; s_cfg.grid.nz = 2u; }
                else                                       { s_cfg.grid.nx = 1u; s_cfg.grid.ny = 1u; s_cfg.grid.nz = 1u; }
            }
        } else if (strncmp(argv[i], "--grid=", 7) == 0) {
            uint32_t gx = 1u, gy = 1u, gz = 1u;
            if (parse_grid_dims(argv[i] + 7, 8u, &gx, &gy, &gz) != 0) {
                fprintf(stderr, "[concrete_rve] invalid --grid argument: '%s'\n", argv[i] + 7);
                return -1;
            }
            s_cfg.grid.nx = gx; s_cfg.grid.ny = gy; s_cfg.grid.nz = gz;
            if (!level_explicit) {
                uint32_t bc = gx * gy * gz;
                s_cfg.level = (bc > RVE_MAX_BOXES) ? RVE_LEVEL_2_MACRO
                            : ((bc > 1u) ? RVE_LEVEL_1_MULTI : RVE_LEVEL_0_MICRO);
            }
            grid_explicit = true;
        } else if (strncmp(argv[i], "--sand=", 7) == 0) {
            int n = 0;
            if (parse_strict_i32(argv[i] + 7, &n) != 0 || n < 1 || n > (int)RVE_MAX_SAND_PER_BOX) {
                fprintf(stderr, "[concrete_rve] invalid --sand argument: '%s' (must be 1..%u)\n",
                        argv[i] + 7, RVE_MAX_SAND_PER_BOX);
                return -1;
            }
            sand_cnt = (uint32_t)n;
        } else if (strncmp(argv[i], "--stone=", 8) == 0) {
            int n = 0;
            if (parse_strict_i32(argv[i] + 8, &n) != 0 || n != 1) {
                fprintf(stderr, "[concrete_rve] invalid --stone argument: '%s' (must be 1)\n", argv[i] + 8);
                return -1;
            }
            stone_cnt = (uint32_t)n;
        } else if (strncmp(argv[i], "--binder=", 9) == 0) {
            const char *v = argv[i] + 9;
            if (strcmp(v, "weak") == 0)                                     bstr = RVE_BINDER_WEAK;
            else if (strcmp(v, "std") == 0 || strcmp(v, "standard") == 0)   bstr = RVE_BINDER_STANDARD;
            else if (strcmp(v, "powerful") == 0)                            bstr = RVE_BINDER_POWERFUL;
            else {
                fprintf(stderr, "[concrete_rve] invalid --binder argument: '%s'\n", v);
                return -1;
            }
        } else if (strncmp(argv[i], "--adhesion-sand=", 16) == 0) {
            if (parse_adhesion_arg(argv[i] + 16, &adh_sand_preset, &adh_sand) != 0) {
                fprintf(stderr, "[concrete_rve] invalid --adhesion-sand argument: '%s'\n", argv[i] + 16);
                return -1;
            }
        } else if (strncmp(argv[i], "--adhesion-stone=", 17) == 0) {
            if (parse_adhesion_arg(argv[i] + 17, &adh_stone_preset, &adh_stone) != 0) {
                fprintf(stderr, "[concrete_rve] invalid --adhesion-stone argument: '%s'\n", argv[i] + 17);
                return -1;
            }
        } else if (strncmp(argv[i], "--load=", 7) == 0) {
            const char *v = argv[i] + 7;
            if (strcmp(v, "uniaxial") == 0 || strcmp(v, "uniaxial_comp") == 0) lmode = RVE_LOAD_UNIAXIAL_COMP;
            else if (strcmp(v, "triaxial") == 0)                               lmode = RVE_LOAD_TRIAXIAL;
            else if (strcmp(v, "shear") == 0 || strcmp(v, "direct_shear") == 0) lmode = RVE_LOAD_DIRECT_SHEAR;
            else if (strcmp(v, "hydrostatic") == 0)                            lmode = RVE_LOAD_HYDROSTATIC;
            else {
                fprintf(stderr, "[concrete_rve] invalid --load argument: '%s'\n", v);
                return -1;
            }
        } else if (strncmp(argv[i], "--confine-mpa=", 14) == 0) {
            float mpa = 0.0f;
            if (parse_finite_float(argv[i] + 14, &mpa) != 0 || mpa < 0.0f) {
                fprintf(stderr, "[concrete_rve] invalid --confine-mpa argument: '%s'\n", argv[i] + 14);
                return -1;
            }
            s_cfg.grid.base_spec.confining_pressure_pa = mpa * 1.0e6f;
            confine_explicit = true;
        } else if (strncmp(argv[i], "--stress-mpa=", 13) == 0) {
            float mpa = 0.0f;
            if (parse_finite_float(argv[i] + 13, &mpa) != 0) {
                fprintf(stderr, "[concrete_rve] invalid --stress-mpa argument: '%s'\n", argv[i] + 13);
                return -1;
            }
            s_cfg.grid.base_spec.target_axial_stress_pa = mpa * 1.0e6f;
            stress_explicit = true;
        } else if (strncmp(argv[i], "--strain=", 9) == 0) {
            float st = 0.0f;
            if (parse_finite_float(argv[i] + 9, &st) != 0 || st <= 0.0f) {
                fprintf(stderr, "[concrete_rve] invalid --strain argument: '%s'\n", argv[i] + 9);
                return -1;
            }
            s_cfg.grid.base_spec.target_strain = st;
        } else if (strncmp(argv[i], "--steps=", 8) == 0) {
            int n = 0;
            if (parse_strict_i32(argv[i] + 8, &n) != 0 || n <= 0) {
                fprintf(stderr, "[concrete_rve] invalid --steps argument: '%s'\n", argv[i] + 8);
                return -1;
            }
            steps = (uint32_t)n;
        } else if (strncmp(argv[i], "--stride=", 9) == 0) {
            int n = 0;
            if (parse_strict_i32(argv[i] + 9, &n) != 0 || n <= 0) {
                fprintf(stderr, "[concrete_rve] invalid --stride argument: '%s'\n", argv[i] + 9);
                return -1;
            }
            stride = (uint32_t)n;
            stride_explicit = true;
        } else if (strncmp(argv[i], "--seed=", 7) == 0) {
            uint32_t sd = 0u;
            if (parse_strict_u32(argv[i] + 7, &sd) != 0) {
                fprintf(stderr, "[concrete_rve] invalid --seed argument: '%s'\n", argv[i] + 7);
                return -1;
            }
            s_cfg.grid.master_seed = (sd > 0u) ? sd : 1u;
        } else if (strncmp(argv[i], "--export=", 9) == 0) {
            export_arg = argv[i] + 9;
            if (*export_arg == '\0') {
                fprintf(stderr, "[concrete_rve] empty --export path\n");
                return -1;
            }
        } else if (strncmp(argv[i], "--export-engram=", 16) == 0) {
            export_engram_path = argv[i] + 16;
            if (*export_engram_path == '\0') {
                fprintf(stderr, "[concrete_rve] empty --export-engram path\n");
                return -1;
            }
        } else if (strncmp(argv[i], "--engram=", 9) == 0) {
            engram_in_path = argv[i] + 9;
            if (*engram_in_path == '\0') {
                fprintf(stderr, "[concrete_rve] empty --engram path\n");
                return -1;
            }
        } else if (strncmp(argv[i], "--ablation=", 11) == 0) {
            const char *v = argv[i] + 11;
            if (strcmp(v, "none") == 0)                  ablation_flags = RVE_ABLATION_NONE;
            else if (strcmp(v, "fp16_accum") == 0 ||
                     strcmp(v, "no_fp32_accum") == 0)    ablation_flags |= RVE_ABLATION_FP16_ACCUM;
            else if (strcmp(v, "no_crack_promote") == 0) ablation_flags |= RVE_ABLATION_NO_CRACK_PROMOTE;
            else if (strcmp(v, "no_engram_gate") == 0)   ablation_flags |= RVE_ABLATION_NO_ENGRAM_GATE;
            else if (strcmp(v, "coarse_quant") == 0)     ablation_flags |= RVE_ABLATION_COARSE_QUANT;
            else if (strcmp(v, "no_matrix_absorb") == 0) ablation_flags |= RVE_ABLATION_NO_MATRIX_ABSORB;
            else {
                fprintf(stderr, "[concrete_rve] invalid --ablation argument: '%s'\n", v);
                return -1;
            }
        } else if (strncmp(argv[i], "--serve=", 8) == 0) {
            uint32_t p = 0u;
            if (parse_strict_u32(argv[i] + 8, &p) != 0 || p > 65535u) {
                fprintf(stderr, "[concrete_rve] invalid --serve argument: '%s'\n", argv[i] + 8);
                return -1;
            }
            serve_mode = true;
            serve_port = (uint16_t)p;
        } else if (strncmp(argv[i], "--connect=", 10) == 0) {
            if (sim_net_parse_endpoint(argv[i] + 10, s_remote_host, sizeof(s_remote_host), &s_remote_port) != 0) {
                fprintf(stderr, "[concrete_rve] invalid --connect argument: '%s'\n", argv[i] + 10);
                return -1;
            }
            s_remote_mode = true;
        } else {
            fprintf(stderr, "[concrete_rve] unknown argument: '%s'\n", argv[i]);
            return -1;
        }
    }

    if (serve_mode) {
        SimServerOpts sopts = {
            .bind_ip    = "0.0.0.0",
            .port       = serve_port,
            .target_fps = 60u,
            .quiet      = false,
        };
        const SimServerBackend *be = rve_net_server_backend();
        return (sim_server_run(&sopts, &be, 1u) == 0) ? 1 : -1;
    }
    if (s_remote_mode) {
        s_cfg.substeps_per_frame = 12u;
    }

    if (s_cfg.level == RVE_LEVEL_2_MACRO && !solver_explicit) {
        solver = RVE_SOLVER_META;
    }
    if (solver == RVE_SOLVER_EXACT &&
        (s_cfg.level == RVE_LEVEL_2_MACRO ||
         s_cfg.grid.nx > 3u || s_cfg.grid.ny > 3u || s_cfg.grid.nz > 3u)) {
        fprintf(stderr, "[concrete_rve] exact solver supports grids up to 3x3x3; use --solver=meta or --level=2 for %ux%ux%u\n",
                s_cfg.grid.nx, s_cfg.grid.ny, s_cfg.grid.nz);
        return -1;
    }

    s_cfg.grid.base_spec.box.sand_count            = sand_cnt;
    s_cfg.grid.base_spec.box.stone_count           = stone_cnt;
    s_cfg.grid.base_spec.box.binder_strength       = bstr;
    s_cfg.grid.base_spec.box.adhesion_sand_preset  = adh_sand_preset;
    s_cfg.grid.base_spec.box.adhesion_stone_preset = adh_stone_preset;
    rve_fill_binder_params(bstr, &s_cfg.grid.base_spec.box.binder);
    rve_fill_adhesion_params(adh_sand, adh_stone, &s_cfg.grid.base_spec.box.binder,
                             &s_cfg.grid.base_spec.box.adhesion);
    s_cfg.grid.base_spec.load_mode   = lmode;
    if (!confine_explicit) {
        s_cfg.grid.base_spec.confining_pressure_pa = (lmode == RVE_LOAD_TRIAXIAL) ? 10.0e6f
                                                   : ((lmode == RVE_LOAD_DIRECT_SHEAR) ? 8.0e6f : 0.0f);
    }
    if (!stress_explicit) {
        s_cfg.grid.base_spec.target_axial_stress_pa = (lmode == RVE_LOAD_HYDROSTATIC) ? 15.0e6f : 25.0e6f;
    }
    s_cfg.grid.base_spec.total_steps = steps;
    s_cfg.grid.base_spec.dt_s        = rve_cfl_dt(&s_cfg.grid.base_spec.box.binder,
                                                  s_cfg.grid.base_spec.box.box_size_m /
                                                  (float)s_cfg.grid.base_spec.box.grid_n);

    if (!stride_explicit) {
        stride = (steps == 0u) ? 1u : ((steps >= 20u) ? (steps / 12u) : 1u);
        if (stride == 0u) stride = 1u;
    }

    RveEngramBank engram_bank = {0};
    bool has_engram_file = false;
    if (engram_in_path != nullptr) {
        if (rve_engram_load_file(engram_in_path, &engram_bank) != 0) {
            fprintf(stderr, "[concrete_rve] failed loading ENGR0001 file '%s'\n", engram_in_path);
            return -1;
        }
        has_engram_file = true;
    }

    // Adjust interactive camera for Level 0 vs Level 1
    float ly = (float)s_cfg.grid.ny * s_cfg.grid.base_spec.box.box_size_m;
    s_cam.target[1] = ly * 0.5f;
    s_cam.dist      = ly * 3.4f;
    s_cfg.slice_pos = 0.25f * (float)s_cfg.grid.nz * s_cfg.grid.base_spec.box.box_size_m;

    if (!headless) {
        return 0;
    }

    uint32_t box_cnt = s_cfg.grid.nx * s_cfg.grid.ny * s_cfg.grid.nz;
    if (bench_zero) {
        uint32_t stone_tot = box_cnt * s_cfg.grid.base_spec.box.stone_count;
        uint32_t sand_tot  = box_cnt * s_cfg.grid.base_spec.box.sand_count;
        printf("[RVE-GPU] grid=%ux%ux%u (%u boxes) | steps=0 (dry check)\n",
               s_cfg.grid.nx, s_cfg.grid.ny, s_cfg.grid.nz, box_cnt);
        printf("[RveBench] box_count=%u sand_count=%u stone_count=%u vram_bytes=0 "
               "ms_per_step=0.000000 gpu_ns_step=0.00 peak_stress_pa=0.000 "
               "effective_stiffness_pa=%.3f dilatation=0.00000000 shear_stress_pa=0.000 "
               "binder_damage_frac=0.000000 itz_sand_debond_frac=0.000000 "
               "itz_stone_debond_frac=0.000000 force_chain_anisotropy=0.000000 "
               "top_force_n=0.000 bot_force_n=0.000 l2_stress_error=0.000000 "
               "l2_disp_error=0.000000 promoted_frac=0.000000 newton3_residual=0.000000e+00\n",
               box_cnt, sand_tot, stone_tot,
               s_cfg.grid.base_spec.box.binder.bulk_K + (4.0f / 3.0f) * s_cfg.grid.base_spec.box.binder.shear_G);
        fflush(stdout);
        return 1;
    }

    VulkanContext vk = {0};
    if (vulkan_context_init(&vk) != VULKAN_SUCCESS) {
        fprintf(stderr, "[concrete_rve] vulkan_context_init failed\n");
        return -1;
    }
    if (bda_system_init(&vk) != 0) {
        fprintf(stderr, "[concrete_rve] bda_system_init failed\n");
        vulkan_context_shutdown(&vk);
        return -1;
    }

    bool use_meta = (solver != RVE_SOLVER_EXACT) || (s_cfg.level == RVE_LEVEL_2_MACRO);
    RveHeadlessResult     exact_res = {0};
    RveMetaHeadlessResult meta_res  = {0};
    const RveHeadlessResult *res = nullptr;
    double l2_stress_err = 0.0;
    double l2_disp_err   = 0.0;
    double gpu_ns_step   = 0.0;
    double promoted_frac = 0.0;
    double newton3_res   = 0.0;

    if (!use_meta) {
        if (rve_gpu_run_headless(&vk, &s_cfg.grid, steps, stride, &exact_res) != 0 ||
            exact_res.frame_count == 0u || exact_res.frames == nullptr) {
            fprintf(stderr, "[concrete_rve] headless simulation failed\n");
            rve_headless_result_free(&exact_res);
            vulkan_context_shutdown(&vk);
            return -1;
        }
        res         = &exact_res;
        gpu_ns_step = exact_res.gpu_ms_per_step * 1.0e6;
    } else {
        if (rve_meta_run_headless(&vk, &s_cfg.grid, s_cfg.level, solver, ablation_flags,
                                  has_engram_file ? &engram_bank : nullptr,
                                  steps, stride, (box_cnt <= 8u), &meta_res) != 0 ||
            meta_res.base.frame_count == 0u || meta_res.base.frames == nullptr) {
            fprintf(stderr, "[concrete_rve] headless meta simulation failed\n");
            rve_meta_result_free(&meta_res);
            vulkan_context_shutdown(&vk);
            return -1;
        }
        res           = &meta_res.base;
        l2_stress_err = meta_res.l2_stress_error;
        l2_disp_err   = meta_res.l2_disp_error;
        gpu_ns_step   = (meta_res.gpu_ns_step > 0.0) ? meta_res.gpu_ns_step : (meta_res.base.gpu_ms_per_step * 1.0e6);
        promoted_frac = meta_res.promoted_frac;
        newton3_res   = meta_res.newton3_residual;
    }

    const RveGroundTruthFrame *last = &res->frames[res->frame_count - 1u];
    double area_face = (double)(s_cfg.grid.nx * s_cfg.grid.nz) *
                       (double)s_cfg.grid.base_spec.box.box_size_m *
                       (double)s_cfg.grid.base_spec.box.box_size_m;
    double top_force_n = (double)fabsf(last->top_platen_stress_pa) * area_face;
    double bot_force_n = (double)fabsf(last->bot_anvil_stress_pa)  * area_face;
    double peak_stress_pa = (double)((lmode == RVE_LOAD_DIRECT_SHEAR)
                                     ? res->peak_shear_stress_pa
                                     : res->peak_axial_stress_pa);
    double eff_stiff_pa = (isfinite(last->c_eff_voigt21[6]) && last->c_eff_voigt21[6] > 0.0f)
                        ? (double)last->c_eff_voigt21[6]
                        : (double)(s_cfg.grid.base_spec.box.binder.bulk_K +
                                   (4.0f / 3.0f) * s_cfg.grid.base_spec.box.binder.shear_G);
    uint32_t stone_tot = res->box_count * s_cfg.grid.base_spec.box.stone_count;
    uint32_t sand_tot  = (res->grain_count >= stone_tot) ? (res->grain_count - stone_tot) : 0u;

    printf("[RVE-GPU] grid=%ux%ux%u (%u boxes) | nodes=%u (active=%u) | grains=%u | bonds=%u (itz=%u)\n",
           s_cfg.grid.nx, s_cfg.grid.ny, s_cfg.grid.nz, res->box_count,
           res->node_count, res->active_node_count, res->grain_count,
           res->binder_bond_count, res->itz_bond_count);
    printf("[RVE-GPU] load=%s | binder=%s | adh_sand=%.2f | adh_stone=%.2f | steps=%u\n",
           rve_load_mode_name(s_cfg.grid.base_spec.load_mode),
           rve_binder_strength_name(s_cfg.grid.base_spec.box.binder_strength),
           s_cfg.grid.base_spec.box.adhesion.adhesion_sand,
           s_cfg.grid.base_spec.box.adhesion.adhesion_stone, steps);
    printf("[RVE-GPU] VRAM=%.2f MiB | gpu_total=%.3f ms | gpu_ms_per_step=%.5f ms\n",
           (double)res->total_vram_bytes / (1024.0 * 1024.0), res->gpu_total_ms, res->gpu_ms_per_step);
    printf("[RVE-GPU] peak_|syy|=%.3f MPa | peak_|sxy|=%.3f MPa | final_p=%.3f MPa | dmg(b/sa/st)=%.3f/%.3f/%.3f\n",
           res->peak_axial_stress_pa * 1e-6f, res->peak_shear_stress_pa * 1e-6f,
           last->hydrostatic_p_pa * 1e-6f,
           last->binder_mean_dmg, last->itz_sand_crack_frac, last->itz_stone_crack_frac);
    printf("[RveBench] box_count=%u sand_count=%u stone_count=%u vram_bytes=%zu "
           "ms_per_step=%.6f gpu_ns_step=%.2f peak_stress_pa=%.3f "
           "effective_stiffness_pa=%.3f dilatation=%.8f shear_stress_pa=%.3f "
           "binder_damage_frac=%.6f itz_sand_debond_frac=%.6f "
           "itz_stone_debond_frac=%.6f force_chain_anisotropy=%.6f "
           "top_force_n=%.3f bot_force_n=%.3f l2_stress_error=%.6f "
           "l2_disp_error=%.6f promoted_frac=%.6f newton3_residual=%.6e\n",
           res->box_count, sand_tot, stone_tot, res->total_vram_bytes,
           res->gpu_ms_per_step, gpu_ns_step, peak_stress_pa,
           eff_stiff_pa, last->volumetric_theta, last->stress_voigt[3],
           last->binder_mean_dmg, last->itz_sand_crack_frac,
           last->itz_stone_crack_frac, last->fabric_anisotropy,
           top_force_n, bot_force_n, l2_stress_err,
           l2_disp_err, promoted_frac, newton3_res);
    fflush(stdout);

    int rc_out = 1;
    if (export_arg != nullptr) {
        if (ends_with_csv(export_arg)) {
            if (rve_export_write_csv(export_arg, &s_cfg.grid, res->frames,
                                     res->frame_quats, res->frame_count) != 0) {
                fprintf(stderr, "[concrete_rve] failed writing CSV '%s'\n", export_arg);
                rc_out = -1;
            } else {
                printf("[RVE-GPU] Exported CSV %s (%u frames)\n", export_arg, res->frame_count);
            }
        } else {
            if (rve_export_write_all(export_arg, &s_cfg.grid, res->box_count, res->grain_count,
                                     res->frames, res->frame_count, res->kinematics,
                                     res->engrams, res->box_count, res->gpu_ms_per_step) != 0) {
                fprintf(stderr, "[concrete_rve] failed writing export prefix '%s'\n", export_arg);
                rc_out = -1;
            } else {
                printf("[RVE-GPU] Exported %s.{rvegt,csv,json} (%u frames, %u engrams)\n",
                       export_arg, res->frame_count, res->box_count);
            }
        }
    }

    if (rc_out > 0 && export_engram_path != nullptr) {
        if (rve_engram_export_file(export_engram_path, &s_cfg.grid.base_spec,
                                   res->engrams, res->box_count) != 0) {
            fprintf(stderr, "[concrete_rve] failed exporting ENGR0001 '%s'\n", export_engram_path);
            rc_out = -1;
        } else {
            printf("[RVE-GPU] Exported ENGR0001 %s (%u samples)\n", export_engram_path, res->box_count);
        }
    }

    if (!use_meta) rve_headless_result_free(&exact_res);
    else           rve_meta_result_free(&meta_res);
    vulkan_context_shutdown(&vk);
    return rc_out;
}

static int rve_create_targets(VulkanContext *vk, EngineTargets *targets, uint32_t width, uint32_t height) {
    if (vk == nullptr || targets == nullptr || width == 0u || height == 0u) return -1;
    int free_idx = -1;
    for (int i = 0; i < 4; ++i) {
        if (s_depth[i].image == VK_NULL_HANDLE) { free_idx = i; break; }
    }
    if (free_idx < 0) return -1;

    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_D32_SFLOAT, .extent = { width, height, 1u },
        .mipLevels = 1u, .arrayLayers = 1u, .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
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
    VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = mem_idx };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (vkAllocateMemory(vk->device, &mai, nullptr, &mem) != VK_SUCCESS ||
        vkBindImageMemory(vk->device, img, mem, 0u) != VK_SUCCESS) {
        if (mem != VK_NULL_HANDLE) vkFreeMemory(vk->device, mem, nullptr);
        vkDestroyImage(vk->device, img, nullptr);
        return -1;
    }
    VkImageViewCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = img, .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_D32_SFLOAT, .subresourceRange = { .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT, .levelCount = 1u, .layerCount = 1u },
    };
    VkImageView view = VK_NULL_HANDLE;
    if (vkCreateImageView(vk->device, &vci, nullptr, &view) != VK_SUCCESS) {
        vkFreeMemory(vk->device, mem, nullptr);
        vkDestroyImage(vk->device, img, nullptr);
        return -1;
    }

    s_depth[free_idx] = (DepthSlot){ .image = img, .mem = mem, .view = view };
    *targets = (EngineTargets){
        .depth_image = img, .depth_view = view, .depth_format = VK_FORMAT_D32_SFLOAT,
        .samples = VK_SAMPLE_COUNT_1_BIT, .reverse_z = true,
    };
    return 0;
}

static void rve_destroy_targets(VulkanContext *vk, EngineTargets *targets) {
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

static int rve_init(VulkanContext *vk, RingCqeFn forward_cqe, void *forward_user) {
    (void)forward_cqe; (void)forward_user;
    if (vk == nullptr) return -1;
    s_vk = vk;
    init_default_config();
    if (rve_gpu_sim_init(vk, &s_sim, &s_cfg.grid, true) != 0) return -1;
    if (rve_renderer_init(vk) != 0) {
        rve_gpu_sim_shutdown(&s_sim);
        return -1;
    }
    if (s_remote_mode) {
        if (rve_net_client_cache_rest(&s_sim, &s_rest_cache) != 0) {
            rve_renderer_shutdown(vk);
            rve_gpu_sim_shutdown(&s_sim);
            return -1;
        }
        VkDeviceSize slot_sz = (VkDeviceSize)s_sim.meso.grain_count * sizeof(RveGrainGpu) +
                               (VkDeviceSize)s_sim.meso.node_count  * (sizeof(RveNodeGpu) + sizeof(RveFieldGpu));
        if (sim_upload_ring_init(vk, &s_upload_ring, slot_sz) != 0) {
            rve_net_client_free_rest(&s_rest_cache);
            rve_renderer_shutdown(vk);
            rve_gpu_sim_shutdown(&s_sim);
            return -1;
        }
        SimNetConfig nc = {0};
        rve_net_pack_config(&s_cfg, false, &nc);
        if (sim_client_start(&s_client, s_remote_host, s_remote_port, &nc) != 0) {
            sim_upload_ring_shutdown(&s_upload_ring);
            rve_net_client_free_rest(&s_rest_cache);
            rve_renderer_shutdown(vk);
            rve_gpu_sim_shutdown(&s_sim);
            return -1;
        }
        printf("[concrete_rve] Layer-3 local renderer connected to remote compute server %s:%u (raw io_uring)\n",
               s_remote_host, (unsigned)s_remote_port);
        fflush(stdout);
    }
    return 0;
}

static void rve_shutdown(VulkanContext *vk) {
    VulkanContext *ctx = (vk != nullptr) ? vk : s_vk;
    if (s_remote_mode) {
        sim_client_stop(&s_client);
        sim_upload_ring_shutdown(&s_upload_ring);
        rve_net_client_free_rest(&s_rest_cache);
        free(s_rx_telem_buf); s_rx_telem_buf = nullptr; s_rx_telem_cap = 0u;
        free(s_rx_wire_buf);  s_rx_wire_buf  = nullptr; s_rx_wire_cap  = 0u;
    }
    rve_renderer_shutdown(ctx);
    rve_gpu_sim_shutdown(&s_sim);
    if (ctx != nullptr && ctx->device != VK_NULL_HANDLE) {
        for (int i = 0; i < 4; ++i) {
            if (s_depth[i].view  != VK_NULL_HANDLE) vkDestroyImageView(ctx->device, s_depth[i].view, nullptr);
            if (s_depth[i].image != VK_NULL_HANDLE) vkDestroyImage(ctx->device, s_depth[i].image, nullptr);
            if (s_depth[i].mem   != VK_NULL_HANDLE) vkFreeMemory(ctx->device, s_depth[i].mem, nullptr);
            s_depth[i] = (DepthSlot){0};
        }
    }
    s_vk = nullptr;
}

static void rve_clear_color(float rgba[4]) {
    rgba[0] = 0.016f; rgba[1] = 0.020f; rgba[2] = 0.028f; rgba[3] = 1.0f;
}

static void rve_claim_frame(VkSemaphore acquire, uint64_t signal_point) {
    s_cur_acquire = acquire;
    s_cur_point   = signal_point;
    bda_transient_begin_frame(acquire, signal_point);
}

static void rve_prepare_draw(VkCommandBuffer cmd, VkImage depth_image) {
    (void)depth_image;
    if (s_remote_mode) {
        SimNetSceneHdr sh = {0};
        if (sim_client_copy_scene(&s_client, &s_rx_scene_seq, &sh, nullptr, nullptr)) {
            if (sh.seed != s_cfg.grid.master_seed) {
                s_cfg.grid.master_seed = sh.seed;
                (void)vkDeviceWaitIdle(s_vk->device);
                if (rve_gpu_sim_reset(&s_sim, &s_cfg.grid) == 0) {
                    (void)rve_net_client_cache_rest(&s_sim, &s_rest_cache);
                }
            }
        }
        // Build procedural stone/sand meshes ONCE locally on laptop GPU (0 local physics substeps!)
        if (s_sim.dirty_meshes) {
            rve_gpu_sim_record(&s_sim, cmd, 0u, s_cur_acquire, s_cur_point);
        }
        SimNetFrameHdr fh = {0};
        if (sim_client_copy_frame(&s_client, &s_rx_frame_seq, &fh,
                                  &s_rx_telem_buf, &s_rx_telem_cap,
                                  &s_rx_wire_buf, &s_rx_wire_cap)) {
            (void)rve_net_client_upload_frame(&s_sim, &s_rest_cache, &s_upload_ring, cmd,
                                              s_cur_acquire, s_cur_point,
                                              &fh, s_rx_telem_buf, s_rx_wire_buf);
        }
        return;
    }
    uint32_t steps = (!s_cfg.paused) ? s_cfg.substeps_per_frame : 0u;
    rve_gpu_sim_record(&s_sim, cmd, steps, s_cur_acquire, s_cur_point);
}

static void rve_draw(VkCommandBuffer cmd, uint32_t width, uint32_t height, bool live) {
    (void)live;
    rve_renderer_draw(s_vk, cmd, width, height, &s_sim, &s_cfg, &s_cam, s_clock_s);
}

static bool rve_advance(uint32_t time_ms, const FrameStep *step) {
    (void)time_ms;
    float dt = (step != nullptr && step->sim_dt_ms > 0u) ? ((float)step->sim_dt_ms * 0.001f) : 0.008f;
    s_clock_s += dt;
    if (s_remote_mode) return true;
    return !s_cfg.paused || s_sim.dirty_meshes || !s_sim.telem_valid;
}

static bool rve_busy(void) {
    if (s_remote_mode) return true;
    return !s_cfg.paused || s_sim.dirty_meshes || !s_sim.telem_valid;
}

static bool rve_click(float ox, float oy) {
    (void)ox; (void)oy;
    return false;
}

static bool rve_drag(float dx, float dy, uint32_t buttons) {
    if ((buttons & (ENG_BUTTON_LEFT | ENG_BUTTON_RIGHT)) != 0u) {
        s_cam.yaw   -= dx * 0.0065f;
        s_cam.pitch += dy * 0.0055f;
        if (s_cam.pitch < -0.55f) s_cam.pitch = -0.55f;
        if (s_cam.pitch >  1.45f) s_cam.pitch =  1.45f;
        return true;
    }
    return false;
}

static bool rve_scroll(float steps) {
    s_cam.dist *= (steps > 0.0f) ? 0.90f : 1.11f;
    if (s_cam.dist < 0.04f) s_cam.dist = 0.04f;
    if (s_cam.dist > 1.20f) s_cam.dist = 1.20f;
    return true;
}

static void rve_sync_remote_cfg(bool reset_req) {
    if (!s_remote_mode) return;
    SimNetConfig nc = {0};
    rve_net_pack_config(&s_cfg, reset_req, &nc);
    (void)sim_client_send_config(&s_client, &nc);
}

static bool rve_key(uint32_t key, EngineKeyContext *ctx) {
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
    if (key == KEY_1) { s_cfg.vis_mode = RVE_VIS_REAL_PHASE; return true; }
    if (key == KEY_2) { s_cfg.vis_mode = RVE_VIS_PRESSURE;   return true; }
    if (key == KEY_3) { s_cfg.vis_mode = RVE_VIS_DAMAGE;     return true; }
    if (key == KEY_4) { s_cfg.vis_mode = RVE_VIS_VON_MISES;  return true; }
    if (key == KEY_B) { s_cfg.show_binder = !s_cfg.show_binder; return true; }
    if (key == KEY_C) { s_cfg.slice_axis = (s_cfg.slice_axis + 1u) % 4u; return true; }
    if (key == KEY_LEFTBRACE)  { s_cfg.slice_pos -= 0.004f; return true; }
    if (key == KEY_RIGHTBRACE) { s_cfg.slice_pos += 0.004f; return true; }
    if (key == KEY_L) {
        RveLoadMode lm = (RveLoadMode)(((uint32_t)s_cfg.grid.base_spec.load_mode + 1u) % RVE_LOAD_COUNT);
        s_cfg.grid.base_spec.load_mode              = lm;
        s_cfg.grid.base_spec.confining_pressure_pa  = (lm == RVE_LOAD_TRIAXIAL) ? 10.0e6f
                                                    : ((lm == RVE_LOAD_DIRECT_SHEAR) ? 8.0e6f : 0.0f);
        s_cfg.grid.base_spec.target_axial_stress_pa = (lm == RVE_LOAD_HYDROSTATIC) ? 15.0e6f : 25.0e6f;
        if (s_remote_mode) rve_sync_remote_cfg(true);
        else (void)rve_gpu_sim_reset(&s_sim, &s_cfg.grid);
        return true;
    }
    if (key == KEY_M) {
        uint32_t nxt = ((uint32_t)s_cfg.grid.base_spec.box.binder_strength + 1u) % 3u;
        s_cfg.grid.base_spec.box.binder_strength = (RveBinderStrength)nxt;
        rve_fill_binder_params((RveBinderStrength)nxt, &s_cfg.grid.base_spec.box.binder);
        rve_fill_adhesion_params(s_cfg.grid.base_spec.box.adhesion.adhesion_sand,
                                 s_cfg.grid.base_spec.box.adhesion.adhesion_stone,
                                 &s_cfg.grid.base_spec.box.binder,
                                 &s_cfg.grid.base_spec.box.adhesion);
        s_cfg.grid.base_spec.dt_s = rve_cfl_dt(&s_cfg.grid.base_spec.box.binder,
            s_cfg.grid.base_spec.box.box_size_m / (float)s_cfg.grid.base_spec.box.grid_n);
        if (s_remote_mode) rve_sync_remote_cfg(true);
        else (void)rve_gpu_sim_reset(&s_sim, &s_cfg.grid);
        return true;
    }
    if (key == KEY_A) {
        // Live cycle stone ITZ adhesion (weak -> standard -> strong)
        uint32_t nxt = ((uint32_t)s_cfg.grid.base_spec.box.adhesion_stone_preset + 1u) % 3u;
        s_cfg.grid.base_spec.box.adhesion_stone_preset = (RveAdhesionPreset)nxt;
        float v = rve_adhesion_preset_value((RveAdhesionPreset)nxt);
        rve_fill_adhesion_params(s_cfg.grid.base_spec.box.adhesion.adhesion_sand, v,
                                 &s_cfg.grid.base_spec.box.binder,
                                 &s_cfg.grid.base_spec.box.adhesion);
        if (s_remote_mode) rve_sync_remote_cfg(true);
        else (void)rve_gpu_sim_reset(&s_sim, &s_cfg.grid);
        return true;
    }
    if (key == KEY_Z) {
        // Live cycle sand ITZ adhesion (weak -> standard -> strong)
        uint32_t nxt = ((uint32_t)s_cfg.grid.base_spec.box.adhesion_sand_preset + 1u) % 3u;
        s_cfg.grid.base_spec.box.adhesion_sand_preset = (RveAdhesionPreset)nxt;
        float v = rve_adhesion_preset_value((RveAdhesionPreset)nxt);
        rve_fill_adhesion_params(v, s_cfg.grid.base_spec.box.adhesion.adhesion_stone,
                                 &s_cfg.grid.base_spec.box.binder,
                                 &s_cfg.grid.base_spec.box.adhesion);
        if (s_remote_mode) rve_sync_remote_cfg(true);
        else (void)rve_gpu_sim_reset(&s_sim, &s_cfg.grid);
        return true;
    }
    if (key == KEY_R) {
        s_cfg.grid.master_seed += 7919u;
        if (s_remote_mode) rve_sync_remote_cfg(true);
        else (void)rve_gpu_sim_reset(&s_sim, &s_cfg.grid);
        return true;
    }
    return false;
}

static uint8_t rve_route_key(uint32_t key) {
    switch (key) {
        case KEY_ESC: case KEY_Q: case KEY_SPACE:
        case KEY_1: case KEY_2: case KEY_3: case KEY_4:
        case KEY_B: case KEY_C: case KEY_LEFTBRACE: case KEY_RIGHTBRACE:
        case KEY_L: case KEY_M: case KEY_A: case KEY_Z: case KEY_R:
            return ENGINE_KEY_TAP;
        default:
            return ENGINE_KEY_IGNORE;
    }
}

static const EngineApp s_concrete_rve_app = {
    .help            = "Multi-Scale Concrete RVE Protocol Simulator (Level 0 Micro-RVE & Level 1 Multi-Box).",
    .configure       = rve_configure,
    .init            = rve_init,
    .shutdown        = rve_shutdown,
    .create_targets  = rve_create_targets,
    .destroy_targets = rve_destroy_targets,
    .clear_color     = rve_clear_color,
    .claim_frame     = rve_claim_frame,
    .prepare_draw    = rve_prepare_draw,
    .draw            = rve_draw,
    .advance         = rve_advance,
    .busy            = rve_busy,
    .click           = rve_click,
    .drag            = rve_drag,
    .scroll          = rve_scroll,
    .key             = rve_key,
    .route_key       = rve_route_key,
};

const EngineApp *engine_app(void) {
    return &s_concrete_rve_app;
}
