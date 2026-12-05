#include "chrome/gpu.h"
#include "backend/backend.h"
#include "engine/app.h"
#include "engine/runtime3d.h"
#include "gpu/exec.h"
#include "vulkan/bda.h"
#include "frame/camera.h"
#include "frame/cube.h"
#include "frame/gimbal.h"
#include "frame/grid.h"
#include "frame/hud.h"
#include "frame/material.h"
#include "frame/mesh.h"
#include "frame/pass.h"
#include "frame/plane.h"
#include "frame/policy.h"
#include "frame/plot.h"
#include "frame/shape.h"
#include "frame/sheet.h"
#include "frame/solid.h"
#include "frame/terrain.h"
#include "frame/text.h"
#include "frame/world.h"
#include "frame/frame.h"
#include "ecs/ecs.h"
#include "gizmo/gizmo.h"
#include "gltf/gltf.h"
#include "graph/graph.h"
#include "lighting/lighting.h"
#include "physics/physics.h"
#include "post/post.h"
#include "scene/scene.h"
#include "texture/texture.h"
#include "ring/ring.h"
#include "vulkan/core.h"
#include "wayland/wayland.h"
#include "input/pointer.h"
#include "world/world_int.h"
#include "world/kind/human_stream.h"
#include <errno.h>
#include <linux/input-event-codes.h>
#include <malloc.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// The hosted program. Boot draws the metric grid and no objects.
// opening.world places each cube line on z = 0. Clicks build faces.
// Keys 1-6 raise solids. M cycles the math plot. L reloads the CSV
// chart and the OBJ, and in 2D or Hybrid the sheet document too.
// Tab cycles 3D, 2D, and Hybrid. The engine knows none of these names;
// it only calls the EngineApp hooks below on its io_uring thread.

// ---------------------------------------------------------------- runtime & targets

static Engine3DRuntime s_rt             = {0};
static bool            s_prepare_live   = true;
static RingCqeFn       s_forward_cqe    = nullptr;
static void           *s_forward_user   = nullptr;

static bool demo_pidfd_should_abort(void *user) {
    (void)user;
    WaylandContext *wl = wayland_get_context();
    if (wl != nullptr && !wl->failed && !wl->recv_armed) {
        (void)wayland_ensure_recv(wl);
    }
    return wl != nullptr && (wl->noted_signal || wl->toplevel_closed || wl->failed);
}

static void demo_pidfd_side_cqe(const struct io_uring_cqe *cqe, void *user) {
    (void)user;
    RingContext *r = ring_get_context();
    RingCqeFn cb      = (r != nullptr && r->default_cqe_fn != nullptr) ? r->default_cqe_fn : s_forward_cqe;
    void     *cb_user = (r != nullptr && r->default_cqe_fn != nullptr) ? r->default_cqe_user : s_forward_user;
    if (cb != nullptr) {
        cb(cqe, cb_user);
    } else {
        WaylandContext *wl = wayland_get_context();
        if (wl != nullptr) {
            wayland_on_cqe(wl, cqe);
        }
    }
}

static int demo_wait_pidfd(int pidfd, uint32_t timeout_ms, void *user) {
    (void)user;
    return ring_wait_pidfd(ring_get_context(), pidfd, timeout_ms,
                           demo_pidfd_side_cqe, nullptr,
                           demo_pidfd_should_abort, nullptr);
}

static int demo_create_targets(VulkanContext *vk, EngineTargets *targets,
                               uint32_t width, uint32_t height) {
    return engine_3d_create_targets(&s_rt, vk, targets, width, height);
}

static void demo_destroy_targets(VulkanContext *vk, EngineTargets *targets) {
    engine_3d_destroy_targets(&s_rt, vk, targets);
}

// ------------------------------------------------------------------- bench

static EngineBenchAccum s_bench           = {0};
static bool             s_bench_live_draw = false;

static void emit_bench_summary(uint32_t width, uint32_t height, uint64_t modifier) {
    EngineBenchSummary bsum = {0};
    engine_bench_summary(&s_bench, ring_mono_ns(), &bsum);

    BdaStats bda = {0};
    bda_get_stats(&bda);
    uint64_t depth_pool_bytes = 0u;
    uint64_t cover_pool_bytes = 0u;
    engine_3d_target_pool_stats(&s_rt, &depth_pool_bytes, &cover_pool_bytes);
    BackendBenchStats bstat = {0};
    backend_get_bench_stats(&bstat);
    SceneBenchStats sstat = {0};
    scene_get_stats(&sstat);
    LightingBenchStats lstat = {0};
    lighting_get_stats(&lstat);
    PhysicsBenchStats pstat = {0};
    physics_get_stats(&pstat);
    PostBenchStats post_st = {0};
    post_get_stats(&post_st);
    TextureBenchStats tstat = {0};
    texture_get_stats(&tstat);
    GpuExecStats gxst = {0};
    gpu_exec_get_stats(&gxst);
    RgProfileSnapshot rg_prof = {0};
    rg_get_profile(&rg_prof);
    char rg_buf[512];
    size_t rg_pos = 0u;
    rg_buf[0] = '\0';
    for (uint32_t p = 0u; p < rg_prof.pass_count && rg_pos + 32u < sizeof rg_buf; ++p) {
        int n = snprintf(rg_buf + rg_pos, sizeof rg_buf - rg_pos, "%s%s:%u",
                         p == 0u ? "" : ",", rg_prof.passes[p].name, rg_prof.passes[p].gpu_us);
        if (n > 0) {
            rg_pos += (size_t)n;
        }
    }
    const char *hdr_fmt_str = (post_st.hdr_format == VK_FORMAT_B10G11R11_UFLOAT_PACK32)
        ? "B10G11R11_UFLOAT" : "R16G16B16A16_SFLOAT";
    bool visbuf_on = scene_visbuf_active();
    bool phys_on   = physics_gpu_active();
    bool gs_on     = backend_2dgs_active();
    uint32_t objects = 0u;
    uint32_t verts = 0u;
    world_stats(&objects, &verts);
    uint32_t ecs_ents = 0u;
    uint32_t ecs_hier = 0u;
    world_ecs_stats(&ecs_ents, &ecs_hier);
    const char *dbg_name = lighting_debug_view_name(lighting_debug_view());
    VulkanContext *vk = vulkan_get_context();

    printf("[Bench] world=%u res=%ux%u msaa=%ux frames=%u samples=%u wall_ms=%.2f "
           "gpu_total_us(avg=%.2f,min=%.2f,max=%.2f) gpu_compute_us=%.2f gpu_render_us=%.2f "
           "pass_pool_mib=%.2f(depth=%.2f,cover=%.2f) "
           "bda_dev_mib=%.2f/%.2f bda_stg_mib=%.2f/%.2f "
           "terrain_arena_mib=%.2f overlay_arena_mib=%.2f fused_cache_mib=%.2f "
           "tiles_res=%u/%u stream_loads=%u uring_us=%llu uring_boot_us=%llu async_cqes=%u fixed_buf_reads=%u zero_copy_uma=%u "
           "2dgs=%u surfels=%u/%u surfel_kib=%.1f mvs_gpu=%u "
           "scene_slab_kib=%.1f meshlets=%u/%u(p1=%u,p2=%u,cone=%u,frust=%u,hiz=%u) visbuf=%u hiz_pass=%u "
           "gi=%u gi_oracle=%u gi_res=%ux%u gi_rays=%u gi_proxies=%u gi_mib=%.2f ibl=%u csm=%u lights=%u tier=%u ssr=%u ssr_mib=%.2f "
           "phys_gpu=%u phys_iters=%u phys_verts=%u phys_cons=%u phys_colors=%u phys_disp=%u phys_kib=%.1f "
           "gpu_exec=%u/%u hdr=%s bloom=%u auto_exp=%u exp_scale=%.2f post_mib=%.2f rg_us=%u rg_passes=\"%s\" "
           "ecs_ents=%u ecs_hier=%u dbg_view=\"%s\" tex_cnt=%u pbr_mats=%u tex_mib=%.2f "
           "rss_mib=%.2f hwm_mib=%.2f objs=%u verts=%u mod=0x%llx gpu=\"%s\" profile=\"%s\"\n",
           world_selected_id(),
           width, height,
           (uint32_t)engine_3d_samples(&s_rt),
           bsum.frames, bsum.samples, bsum.wall_ms,
           bsum.avg_tot_us, bsum.min_tot_us, bsum.max_tot_us, bsum.avg_comp_us, bsum.avg_rend_us,
           (double)(depth_pool_bytes + cover_pool_bytes) / (1024.0 * 1024.0),
           (double)depth_pool_bytes / (1024.0 * 1024.0),
           (double)cover_pool_bytes / (1024.0 * 1024.0),
           (double)bda.device_allocated / (1024.0 * 1024.0),
           (double)bda.device_capacity / (1024.0 * 1024.0),
           (double)bda.staging_allocated / (1024.0 * 1024.0),
           (double)bda.staging_capacity / (1024.0 * 1024.0),
           (double)bstat.bda_arena_bytes / (1024.0 * 1024.0),
           (double)bstat.overlay_arena_bytes / (1024.0 * 1024.0),
           (double)bstat.fused_cache_bytes / (1024.0 * 1024.0),
           bstat.resident_tiles, bstat.slot_capacity,
           bstat.stream_loads_total,
           (unsigned long long)bstat.stream_uring_us_total,
           (unsigned long long)bstat.stream_boot_uring_us,
           bstat.stream_async_cqes,
           bstat.stream_fixed_buf_reads,
           bstat.zero_copy_uma ? 1u : 0u,
           gs_on ? 1u : 0u,
           bstat.visible_surfels, bstat.surfel_count,
           (double)bstat.surfel_bda_bytes / 1024.0,
           bstat.mvs_gpu_dispatches,
           (double)sstat.slab_bytes / 1024.0,
           sstat.visible_meshlets, sstat.active_meshlets,
           sstat.phase1_draws, sstat.phase2_draws,
           sstat.cone_culled, sstat.frustum_culled, sstat.hiz_culled,
           visbuf_on ? 1u : 0u,
           sstat.hiz_enabled ? 1u : 0u,
           lstat.gi_enabled ? 1u : 0u,
           lstat.oracle_mode,
           lstat.gi_width, lstat.gi_height,
           lstat.hrc_total_rays,
           lstat.active_proxies,
           (double)lstat.bda_bytes / (1024.0 * 1024.0),
           lstat.ibl_ready ? 1u : 0u,
           lstat.csm_cascades,
           lstat.active_lights,
           (uint32_t)lstat.active_tier + 1u,
           lstat.ssr_active ? 1u : 0u,
           (double)lstat.ssr_vram_bytes / (1024.0 * 1024.0),
           (phys_on && pstat.gpu_enabled) ? 1u : 0u,
           pstat.iterations,
           pstat.active_verts,
           pstat.active_constraints,
           pstat.num_colors,
           pstat.dispatches_frame,
           (double)pstat.bda_bytes / 1024.0,
           gxst.last_frame_insts, gxst.last_frame_batches,
           hdr_fmt_str,
           post_st.bloom_enabled ? 1u : 0u,
           post_st.auto_exposure_enabled ? 1u : 0u,
           (double)post_st.last_exposure_scale,
           (double)post_st.vram_bytes / (1024.0 * 1024.0),
           rg_prof.total_us,
           rg_buf,
           ecs_ents, ecs_hier, dbg_name,
           tstat.texture_count, tstat.material_count,
           (double)tstat.vram_bytes / (1024.0 * 1024.0),
           (double)bsum.rss_kib / 1024.0,
           (double)bsum.hwm_kib / 1024.0,
           objects, verts,
           (unsigned long long)modifier,
           vk != nullptr ? vk->device_info.name : "unknown",
           vk != nullptr ? vulkan_profile_to_str(vk->device_info.execution_profile) : "unknown");
    HumanStreamStats hs = {0};
    human_stream_get_stats(&hs);
    if (hs.active) {
        printf("[BenchHumanStream] res=%u/%u(cap=%u) inflight=%u lod2_tris=%u/%u lod0_tris=%u "
               "cache_vram_kib=%.1f lod0_vram_kib=%.1f archive_mib=%.2f "
               "uring_reads=%llu evictions=%llu streamed_kib=%.1f\n",
               hs.resident_patches, hs.total_patches, hs.cache_slots,
               hs.inflight_reads,
               hs.resident_lod2_tris, hs.disk_lod2_tris_total, hs.lod0_tris_total,
               (double)hs.cache_vram_bytes / 1024.0,
               (double)hs.lod0_vram_bytes / 1024.0,
               (double)hs.archive_file_bytes / (1024.0 * 1024.0),
               (unsigned long long)hs.uring_reads_total,
               (unsigned long long)hs.evictions_total,
               (double)hs.bytes_streamed_total / 1024.0);
    }
    fflush(stdout);
}

// ------------------------------------------------------------------- hooks

static void print_worlds_usage(const char *prog) {
    printf("Usage: %s [--world=<0..9|name|file.world> | -w <0..9|name|file.world>] [--model=<file.blend|.glb|.gltf> | -m <file>] [--image=<path.png|jpg>] [--bench[=<frames>]] [--list-worlds] [--help]\n\n"
           "Pure Engine Default & Built-On-Top Worlds:\n"
           "  --world=0  [Pure    | Empty Canvas  | Sealed    ] Pure Empty Engine (Default: 0 objects, 0 grid, 0 HUD)\n"
           "  --world=1  [3D-Only | PERM_DRAW=on  | Tab=locked] Click-to-Draw Studio (Points -> Lines -> Faces)\n"
           "  --world=2  [3D-Only | Gravity+Bounce| Tab=locked] Non-Cube Solids Squash-and-Stretch Drop\n"
           "  --world=3  [2D-Only | Gravity+Soft  | Tab=locked] Deformable Soft Patches & Elastic Polygons\n"
           "  --world=4  [2D-Only | PERM_DRAW=on  | Tab=locked] 2D Click-to-Draw Polygon Workshop & Sheet\n"
           "  --world=5  [Hybrid  | 3D+2D+Draw    | Tab=open  ] Combined 3D+2D Gravity, Soft Bodies & Draw\n"
           "  --world=6  [3D+2D   | Multi-Bounce  | Tab=open  ] Restitution Staircase (0.08..0.94) & Bumper Lab\n"
           "  --world=7  [Hybrid  | C23 Builder   | Tab=open  ] Procedural Kinetic Cathedral & Polyring Cascade\n"
           "  --world=8  [3D/Map  | RelPtr2D+SSD  | Tab=locked] Baklan & Beşparmak Dağı Real DEM + Satellite Map\n"
           "  --world=9  [Sandbox | Full 3D/2D/Hyb| Tab=open  ] Interactive Full Sandbox (opening.world + sheet + Plots)\n"
           "  --world=showcase | furnace | lights | kinetic | sanctuary   Curated v0.4.0 PBR/GI/Physics showcase worlds\n"
           "  --world=<path.world>                              Load a custom .world DSL scene file on top of the engine\n"
           "  --model=<path.blend|.glb|.gltf>                   Load a Blender .blend or glTF 2.0 PBR model with full ECS hierarchy\n"
           "  --image=<path.png|jpg>                            Load a custom bird's-eye image overlay into World 8 (50%% transparent)\n",
           prog != nullptr ? prog : "engine");
    fflush(stdout);
}

static bool has_world_suffix_or_sep(const char *arg) {
    if (arg == nullptr || arg[0] == '\0') {
        return false;
    }
    if (strchr(arg, '/') != nullptr) {
        return true;
    }
    size_t len = strlen(arg);
    return len > 6u && strcmp(arg + len - 6u, ".world") == 0;
}

static bool parse_world_arg(const char *arg, uint32_t *out_id) {
    if (arg == nullptr || arg[0] == '\0' || out_id == nullptr) {
        return false;
    }
    if (strcmp(arg, "pure") == 0 || strcmp(arg, "empty") == 0 || strcmp(arg, "none") == 0) {
        *out_id = 0u;
        return true;
    }
    if (strcmp(arg, "draw3d") == 0) {
        *out_id = 1u;
        return true;
    }
    if (strcmp(arg, "gravity3d") == 0 || strcmp(arg, "solids") == 0) {
        *out_id = 2u;
        return true;
    }
    if (strcmp(arg, "soft2d") == 0 || strcmp(arg, "2d") == 0) {
        *out_id = 3u;
        return true;
    }
    if (strcmp(arg, "draw2d") == 0) {
        *out_id = 4u;
        return true;
    }
    if (strcmp(arg, "hybrid") == 0) {
        *out_id = 5u;
        return true;
    }
    if (strcmp(arg, "bounce") == 0 || strcmp(arg, "elastic") == 0) {
        *out_id = 6u;
        return true;
    }
    if (strcmp(arg, "procedural") == 0 || strcmp(arg, "cathedral") == 0 || strcmp(arg, "builder") == 0) {
        *out_id = 7u;
        return true;
    }
    if (strcmp(arg, "map") == 0 || strcmp(arg, "besparmak") == 0 ||
        strcmp(arg, "baklan") == 0 || strcmp(arg, "terrain") == 0) {
        *out_id = 8u;
        return true;
    }
    if (strcmp(arg, "sandbox") == 0 || strcmp(arg, "default") == 0 || strcmp(arg, "all") == 0) {
        *out_id = 9u;
        return true;
    }
    char *end = nullptr;
    unsigned long v = strtoul(arg, &end, 10);
    if (end == arg || *end != '\0' || v > (unsigned long)k_world_preset_max) {
        return false;
    }
    *out_id = (uint32_t)v;
    return true;
}

static int demo_configure(int argc, char **argv) {
    uint32_t    chosen         = 0u;
    bool        explicit_world = false;
    const char *custom_path    = nullptr;
    const char *model_path     = nullptr;
    for (int i = 1; i < argc; ++i) {
        const char *a = argv[i];
        if (a == nullptr) {
            continue;
        }
        if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0 || strcmp(a, "--list-worlds") == 0) {
            print_worlds_usage(argv[0]);
            return 1;
        }
        if (strcmp(a, "--bench") == 0) {
            engine_bench_init(&s_bench, 90u, 10u);
            frame_set_bench_mode(true);
            continue;
        }
        if (strncmp(a, "--bench=", 8) == 0) {
            char *end = nullptr;
            unsigned long n = strtoul(a + 8, &end, 10);
            if (end == a + 8 || *end != '\0' || n < 10ul || n > 100000ul) {
                fprintf(stderr, "[Engine] Invalid --bench frame count '%s' (expected 10..100000)\n", a + 8);
                return -1;
            }
            engine_bench_init(&s_bench, (uint32_t)n, 10u);
            frame_set_bench_mode(true);
            continue;
        }
        if (strncmp(a, "--model=", 8) == 0) {
            model_path = a + 8;
            continue;
        }
        if (strncmp(a, "-m=", 3) == 0) {
            model_path = a + 3;
            continue;
        }
        if (strcmp(a, "--model") == 0 || strcmp(a, "-m") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[Engine] Missing model path after '%s'\n", a);
                return -1;
            }
            model_path = argv[++i];
            continue;
        }
        if (strncmp(a, "--image=", 8) == 0) {
            backend_overlay_set_custom_path(a + 8);
            continue;
        }
        if (strncmp(a, "--overlay=", 10) == 0) {
            backend_overlay_set_custom_path(a + 10);
            continue;
        }
        if (strcmp(a, "--image") == 0 || strcmp(a, "--overlay") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[Engine] Missing file path after '%s'\n", a);
                return -1;
            }
            backend_overlay_set_custom_path(argv[++i]);
            continue;
        }
        const char *val = nullptr;
        if (strncmp(a, "--world=", 8) == 0) {
            val = a + 8;
        } else if (strncmp(a, "-w=", 3) == 0) {
            val = a + 3;
        } else if (strcmp(a, "--world") == 0 || strcmp(a, "-w") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "[Engine] Missing world number after '%s' (expected 0..%u or .world path)\n",
                        a, k_world_preset_max);
                print_worlds_usage(argv[0]);
                return -1;
            }
            val = argv[++i];
        } else if (strncmp(a, "-w", 2) == 0 && a[2] != '\0') {
            val = a + 2;
        } else {
            fprintf(stderr, "[Engine] Unknown option '%s'\n", a);
            print_worlds_usage(argv[0]);
            return -1;
        }
        if (parse_world_arg(val, &chosen)) {
            custom_path    = nullptr;
            explicit_world = true;
        } else if (strcmp(val, "alptal") == 0) {
            custom_path    = "examples/demo/world/alptal.world";
            explicit_world = true;
        } else if (strcmp(val, "luquillo") == 0) {
            custom_path    = "examples/demo/world/luquillo.world";
            explicit_world = true;
        } else if (strcmp(val, "hj_andrews") == 0) {
            custom_path    = "examples/demo/world/hj_andrews.world";
            explicit_world = true;
        } else if (strcmp(val, "wuestebach") == 0) {
            custom_path    = "examples/demo/world/wuestebach.world";
            explicit_world = true;
        } else if (strcmp(val, "showcase") == 0) {
            custom_path    = "examples/demo/world/showcase.world";
            explicit_world = true;
        } else if (strcmp(val, "furnace") == 0 || strcmp(val, "ssr") == 0) {
            custom_path    = "examples/demo/world/pbr_furnace_ssr.world";
            explicit_world = true;
        } else if (strcmp(val, "lights") == 0 || strcmp(val, "tiled_cathedral") == 0) {
            custom_path    = "examples/demo/world/tiled_lights_cathedral.world";
            explicit_world = true;
        } else if (strcmp(val, "kinetic") == 0 || strcmp(val, "avbd_lab") == 0) {
            custom_path    = "examples/demo/world/avbd_kinetic_lab.world";
            explicit_world = true;
        } else if (strcmp(val, "sanctuary") == 0) {
            custom_path    = "examples/demo/world/cinematic_sanctuary.world";
            explicit_world = true;
        } else if (has_world_suffix_or_sep(val)) {
            custom_path    = val;
            explicit_world = true;
        } else {
            fprintf(stderr, "[Engine] Invalid world '%s' (expected 0..%u, preset name, or .world path)\n",
                    val, k_world_preset_max);
            print_worlds_usage(argv[0]);
            return -1;
        }
    }
    if (custom_path != nullptr) {
        if (!world_select_file(custom_path)) {
            fprintf(stderr, "[Engine] Invalid world file path '%s'\n", custom_path);
            return -1;
        }
        if (model_path != nullptr && !world_select_model(model_path, false)) {
            fprintf(stderr, "[Engine] Invalid model path '%s'\n", model_path);
            return -1;
        }
    } else if (model_path != nullptr && !explicit_world) {
        if (!world_select_model(model_path, true)) {
            fprintf(stderr, "[Engine] Invalid model path '%s'\n", model_path);
            return -1;
        }
    } else {
        world_select(chosen);
        if (model_path != nullptr && !world_select_model(model_path, false)) {
            fprintf(stderr, "[Engine] Invalid model path '%s'\n", model_path);
            return -1;
        }
    }
    return 0;
}

static int demo_init(VulkanContext *vk, RingCqeFn forward_cqe, void *forward_user) {
    s_forward_cqe  = forward_cqe;
    s_forward_user = forward_user;
    gltf_blend_set_wait_hook(demo_wait_pidfd, nullptr);
    world_apply_policy();
    if (engine_3d_init(&s_rt, vk, ENGINE_3D_FULL) != 0) {
        return -1;
    }
    pass_bind_runtime(&s_rt);
    if (cube_init(vk) != 0 || solid_init(vk) != 0 || shape_init(vk) != 0 ||
        plane_init(vk) != 0 || material_init(vk) != 0 ||
        plot_init(vk, forward_cqe, forward_user) != 0 ||
        mesh_init(vk, forward_cqe, forward_user) != 0 ||
        terrain_init(vk) != 0 ||
        gimbal_init(vk) != 0 || hud_init(vk) != 0 || text_init(vk) != 0 || grid_init(vk) != 0) {
        return -1;
    }
    (void)malloc_trim(0u);
    return 0;
}

static void demo_shutdown(VulkanContext *vk) {
    gltf_blend_set_wait_hook(nullptr, nullptr);
    s_forward_cqe  = nullptr;
    s_forward_user = nullptr;
    human_stream_reset();
    if (s_bench.target_frames == 0u) {
        (void)world_save();
        (void)sheet_save();
    }
    grid_shutdown(vk);
    text_shutdown(vk);
    hud_shutdown(vk);
    gimbal_shutdown(vk);
    terrain_shutdown(vk);
    mesh_shutdown(vk);
    plot_shutdown(vk);
    material_shutdown(vk);
    plane_shutdown(vk);
    shape_shutdown(vk);
    solid_shutdown(vk);
    cube_shutdown(vk);
    pass_bind_runtime(nullptr);
    engine_3d_shutdown(&s_rt, vk);
}

static void demo_record_compute(VkCommandBuffer cmd, uint32_t heat_dt, bool live) {
    s_prepare_live = live;
    world_record(cmd, heat_dt, live);
}

static void demo_prepare_draw(VkCommandBuffer cmd, VkImage depth_image) {
    RgGraph *rg = engine_3d_begin_graph(&s_rt);
    plot_prepare(cmd);
    uint32_t w = 0u, h = 0u;
    if (engine_3d_find_target_size(&s_rt, depth_image, &w, &h)) {
        world_prepare_draw(&s_rt, rg, cmd, w, h, s_prepare_live);
    }
}

static void demo_claim_frame(VkSemaphore acquire, uint64_t signal_point) {
    engine_3d_claim_frame(&s_rt, acquire, signal_point);
    backend_claim_frame(acquire, signal_point);
    cube_bind_acquire(acquire);
    shape_begin(acquire, signal_point);
    text_begin(acquire, signal_point);
    plot_begin(acquire, signal_point);
}

static void demo_release_frame(uint64_t signal_point) {
    engine_3d_abort_frame(&s_rt, signal_point);
    shape_release(signal_point);
    text_release(signal_point);
    plot_release(signal_point);
}

static void demo_draw(VkCommandBuffer cmd, uint32_t width, uint32_t height, bool live) {
    s_bench_live_draw = live;
    engine_3d_begin_scene_pass(&s_rt, cmd);
    world_draw(cmd, width, height, live);
    engine_3d_end_scene_pass(&s_rt, cmd);
}

static void demo_post_process(VkCommandBuffer cmd, uint32_t slot_index,
                              VkImage hdr_image, VkImageView hdr_view,
                              VkImage swap_image, VkImageView swap_view, VkFormat swap_format,
                              uint32_t width, uint32_t height,
                              bool unified_internal, bool unified_swap) {
    const bool hdr_active = (world_selected_id() != 0u) && (policy_mode() != MODE_2D) &&
                            (lighting_debug_view() == LIGHTING_DEBUG_LIT);
    engine_3d_post_process(&s_rt, cmd, slot_index,
                           hdr_image, hdr_view,
                           swap_image, swap_view, swap_format,
                           width, height,
                           unified_internal, unified_swap, hdr_active);
}

static void demo_draw_overlay(VkCommandBuffer cmd, uint32_t width, uint32_t height,
                              VkFormat format, VkFormat depth_format,
                              VkSampleCountFlagBits samples, uint32_t frame_ms,
                              bool have_stamp, uint64_t modifier) {
    if (world_selected_id() != 0u && policy_mode() != MODE_2D) {
        const GizmoState *gz  = world_gizmo();
        EcsEntity         sel = world_selected_entity();
        if (gz != nullptr && (gz->debug_draw || (sel != ECS_NULL_ENTITY && gz->mode != GIZMO_MODE_NONE))) {
            camera_bind(s_bench_live_draw);
            ViewPush vp = {0};
            view_push_fill(&vp, 0u);
            GizmoCamera gcam = {0};
            const float q[4]   = { vp.qx, vp.qy, vp.qz, vp.qw };
            const float cam[3] = { vp.cam_x, vp.cam_y, vp.cam_z };
            gizmo_camera_fill(&gcam, q, cam, vp.zoom, vp.persp);
            gizmo_gpu_draw(cmd, width, height, format, &vp, sizeof vp,
                           gz, world_ecs(), sel, &gcam);
        }
    }
    hud_prepare(frame_ms, have_stamp, modifier);
    hud_draw(cmd, width, height, format, depth_format, samples);
    text_draw(cmd, width, height, format, depth_format, samples);

    bool is_live_scene = s_bench_live_draw;
    s_bench_live_draw = false;
    if (s_bench.target_frames > 0u && !s_bench.done && is_live_scene) {
        uint64_t comp_ns = 0u, rend_ns = 0u, tot_ns = 0u, seq = 0u;
        frame_gpu_raw_ns(&comp_ns, &rend_ns, &tot_ns, &seq);
        if (engine_bench_tick(&s_bench, ring_mono_ns(), comp_ns, rend_ns, tot_ns, seq)) {
            emit_bench_summary(width, height, modifier);
            (void)kill(getpid(), SIGTERM);
        }
    }
}

static bool demo_simulation(uint32_t time_ms, const FrameStep *step, uint32_t *heat_dt) {
    uint32_t sim_dt = step != nullptr ? step->sim_dt_ms : 0u;
    return world_simulation(time_ms, sim_dt, heat_dt);
}

static bool demo_advance(uint32_t time_ms, const FrameStep *step) {
    (void)step;  // time_ms is the sim cursor issued with step->sim_dt_ms.
    int32_t px = 0;
    int32_t py = 0;
    bool have = pointer_client_xy(&px, &py);
    text_arm_tick(text_is_visible() && pointer_key_down(KEY_T), have, px, py);
    bool moved = world_pointer_drag_poll();
    if (world_advance(time_ms)) {
        moved = true;
    }
    if (s_bench.target_frames > 0u && !s_bench.done) {
        uint32_t wid = world_selected_id();
        if (wid == 8u) {
            // Deterministic LOD 0 -> LOD 4 zoom + pan sweep to exercise io_uring SSD tile streaming
            (void)camera_zoom_steps(0.18f);
            (void)camera_pointer_drag(4.0f, 2.0f, ENG_BUTTON_MIDDLE);
        } else if (wid != 0u) {
            if (policy_mode() == MODE_2D) {
                (void)camera_pointer_drag(2.0f, 1.0f, ENG_BUTTON_MIDDLE);
            } else {
                (void)camera_pointer_drag(2.2f, 0.4f, ENG_BUTTON_RIGHT);
            }
        } else {
            // Static Pure Engine canvas: report only bounded HUD region dirty
            // so cross-GPU PRIME DMA copy and Wayland damage_buffer transfer <2% of pixels.
            frame_note_damage_rect(0, 0, 320u, 64u);
        }
        return true;
    }
    return moved;
}

static bool demo_click(float origin_x, float origin_y) {
    if (text_is_visible() && text_click(origin_x, origin_y, pointer_key_down(KEY_T))) {
        return true;
    }
    return world_click(origin_x, origin_y);
}

static bool demo_hover(float origin_x, float origin_y) {
    return world_hover(origin_x, origin_y);
}

static bool demo_text(const char *utf8, uint32_t bytes) {
    if (!text_is_visible()) {
        return false;
    }
    return text_insert(utf8, bytes);
}

static bool demo_scroll(float steps) {
    return camera_zoom_steps(steps);
}

static bool demo_shift_down(void) {
    return pointer_key_down(KEY_LEFTSHIFT) || pointer_key_down(KEY_RIGHTSHIFT);
}

static uint8_t demo_route_key(uint32_t key) {
    if (text_editing()) {
        if (key == KEY_LEFTSHIFT || key == KEY_RIGHTSHIFT) {
            return ENGINE_KEY_HOLD;
        }
        return ENGINE_KEY_TAP;
    }
    if (key == KEY_T && text_is_visible()) {
        return ENGINE_KEY_HOLD;
    }
    if (key == KEY_LEFTCTRL || key == KEY_RIGHTCTRL) {
        return ENGINE_KEY_HOLD;
    }
    if ((key >= KEY_F1 && key <= KEY_F12) || key == KEY_0 || key == KEY_SPACE ||
        key == KEY_K || key == KEY_KP0 || key == KEY_Y || key == KEY_H ||
        key == KEY_7 || key == KEY_8 || key == KEY_9 || key == KEY_GRAVE) {
        return ENGINE_KEY_TAP;
    }
    if (terrain_is_active()) {
        if (key == KEY_O || key == KEY_P ||
            key == KEY_W || key == KEY_A || key == KEY_S || key == KEY_D ||
            key == KEY_I || key == KEY_U || key == KEY_J || key == KEY_N ||
            key == KEY_LEFTBRACE || key == KEY_RIGHTBRACE ||
            key == KEY_B || key == KEY_ENTER || key == KEY_KPENTER) {
            return ENGINE_KEY_TAP;
        }
    } else if (!policy_active()->sealed &&
               (key == KEY_W || key == KEY_U || key == KEY_I ||
                key == KEY_O || key == KEY_P || key == KEY_N || key == KEY_B ||
                key == KEY_LEFTBRACE || key == KEY_RIGHTBRACE ||
                key == KEY_SEMICOLON || key == KEY_APOSTROPHE)) {
        return ENGINE_KEY_TAP;
    }
    KeyRoute route = policy_route(policy_active(), (uint16_t)key, demo_shift_down());
    if (route == KEY_ROUTE_HOLD) {
        return ENGINE_KEY_HOLD;
    }
    if (route == KEY_ROUTE_TAP) {
        return ENGINE_KEY_TAP;
    }
    return ENGINE_KEY_IGNORE;
}

static bool demo_key(uint32_t key, EngineKeyContext *ctx) {
    if (text_is_visible() && text_on_key(key)) {
        return true;
    }
    if (key == KEY_F10 || key == KEY_0) {
        return world_switch_to(0u);
    }
    if (key >= KEY_F1 && key <= KEY_F9) {
        if (key == KEY_F5 && !demo_shift_down() &&
            policy_can(policy_active(), ACT_RESPIN) &&
            table_selected() != nullptr) {
            return world_respin_selected();
        }
        return world_switch_to((uint32_t)(key - KEY_F1 + 1u));
    }
    if (key == KEY_K || key == KEY_KP0) {
        return terrain_toggle_contours();
    }
    if (key == KEY_Y) {
        return scene_toggle_visbuf();
    }
    if (key == KEY_H) {
        return lighting_toggle_gi();
    }
    if (key == KEY_7) {
        return backend_toggle_2dgs();
    }
    if (key == KEY_8) {
        return physics_toggle_gpu();
    }
    if (key == KEY_9) {
        return demo_shift_down() ? post_toggle_auto_exposure() : post_toggle_bloom();
    }
    if (key == KEY_GRAVE) {
        (void)lighting_cycle_tier();
        return true;
    }
    if (key == KEY_F11) {
        return demo_shift_down() ? world_gizmo_toggle_debug_draw() : hud_toggle_profiler();
    }
    if (key == KEY_F12) {
        (void)lighting_cycle_debug_view(demo_shift_down());
        return true;
    }
    if (key == KEY_SPACE) {
        return demo_shift_down() ? world_gizmo_toggle_space() : world_gizmo_cycle_mode();
    }
    if (!terrain_is_active() && !policy_active()->sealed) {
        if (key == KEY_W) {
            return world_gizmo_set_mode(GIZMO_MODE_TRANSLATE);
        }
        if (key == KEY_U) {
            return world_gizmo_set_mode(GIZMO_MODE_ROTATE);
        }
        if (key == KEY_I) {
            return world_gizmo_set_mode(GIZMO_MODE_SCALE);
        }
        if (key == KEY_O) {
            return world_gizmo_toggle_space();
        }
        if (key == KEY_B) {
            return world_gizmo_toggle_debug_draw();
        }
        if (key == KEY_P) {
            return demo_shift_down() ? world_unparent_selected() : world_parent_selected();
        }
        if (key == KEY_N) {
            return world_select_cycle(demo_shift_down() ? -1 : 1);
        }
        if (key == KEY_LEFTBRACE) {
            if (demo_shift_down()) {
                lighting_adjust_sun_angles(-8.0f, 0.0f);
            } else {
                lighting_adjust_sun_angles(0.0f, -15.0f);
            }
            return true;
        }
        if (key == KEY_RIGHTBRACE) {
            if (demo_shift_down()) {
                lighting_adjust_sun_angles(8.0f, 0.0f);
            } else {
                lighting_adjust_sun_angles(0.0f, 15.0f);
            }
            return true;
        }
        if (key == KEY_APOSTROPHE) {
            lighting_cycle_sky_preset();
            return true;
        }
        if (key == KEY_SEMICOLON) {
            return light_kind_spawn_interactive(demo_shift_down());
        }
    }
    if (terrain_is_active()) {
        bool shift = demo_shift_down();
        if (key == KEY_O) {
            // 'o' key -> more transparent (+5% transparency)
            return backend_overlay_adjust_transparency(0.05f);
        }
        if (key == KEY_P) {
            // 'p' key -> less transparent (-5% transparency)
            return backend_overlay_adjust_transparency(-0.05f);
        }
        if (key == KEY_W || key == KEY_A || key == KEY_S || key == KEY_D) {
            int ix = (key == KEY_D ? 1 : 0) - (key == KEY_A ? 1 : 0);
            int iy = (key == KEY_W ? 1 : 0) - (key == KEY_S ? 1 : 0);
            if (shift) {
                // Shift + WASD stretches the bird's-eye image by 0.5% in X or Y
                return backend_overlay_stretch_2d(ix, iy);
            }
            float rx = 1.0f;
            float ry = 0.0f;
            float fx = 0.0f;
            float fy = 1.0f;
            float zoom = 0.25f;
            camera_map_basis(&rx, &ry, &fx, &fy, &zoom);
            float step = 8.0f / fmaxf(zoom, 0.02f);
            float dx = ((float)ix * rx + (float)iy * fx) * step;
            float dy = ((float)ix * ry + (float)iy * fy) * step;
            if (backend_overlay_move(dx, dy, true)) {
                return true;
            }
            return false;
        }
        if (key == KEY_I) {
            return backend_overlay_stretch_2d(1, 0);
        }
        if (key == KEY_U) {
            return backend_overlay_stretch_2d(-1, 0);
        }
        if (key == KEY_J) {
            return backend_overlay_stretch_2d(0, 1);
        }
        if (key == KEY_N) {
            return backend_overlay_stretch_2d(0, -1);
        }
        if (key == KEY_RIGHTBRACE) {
            return backend_overlay_stretch_2d(1, 1);
        }
        if (key == KEY_LEFTBRACE) {
            return backend_overlay_stretch_2d(-1, -1);
        }
        if (key == KEY_B) {
            float cx = 1595.0f;
            float cy = -650.0f;
            (void)backend_overlay_get_center(&cx, &cy);
            return camera_snap_birdseye(cx, cy);
        }
        if (key == KEY_ENTER || key == KEY_KPENTER) {
            return backend_overlay_commit_upload();
        }
    }
    EngineAction act = policy_lookup(policy_active(), (uint16_t)key, demo_shift_down());
    if (!policy_can(policy_active(), act)) {
        return false;
    }
    switch (act) {
    case ACT_CANCEL:
        return world_cancel();
    case ACT_DELETE:
        return world_delete();
    case ACT_RESTORE:
        return world_restore();
    case ACT_CLOSE_FACE:
        return world_close_face();
    case ACT_RESPIN:
        return world_respin_selected();
    case ACT_TOGGLE_SPIN:
        return world_toggle_spin();
    case ACT_TOGGLE_SMOOTH:
        return world_toggle_smooth();
    case ACT_TOGGLE_GLOW:
        return world_toggle_glow();
    case ACT_PLOT_CYCLE:
        return plot_cycle();
    case ACT_DATA_RELOAD: {
        EngineRelay relay;
        engine_relay_begin(&relay, ctx->signal_armed, ctx->got_signal,
                           ctx->signo, ctx->inotify_armed);
        bool changed = world_reload();
        if (plot_reload(ctx->reload_cqe, nullptr)) {
            changed = true;
        }
        if (policy_mode() != MODE_2D) {
            bool mesh_has = false;
            bool mesh_bytes = mesh_reload(ctx->reload_cqe, nullptr, &mesh_has);
            if (world_apply_mesh(mesh_has, mesh_bytes)) {
                changed = true;
            }
            if (terrain_reload()) {
                changed = true;
            }
        }
        if (policy_mode() != MODE_3D && sheet_reload()) {
            changed = true;
        }
        if (engine_relay_end(&relay, ctx->wl, ctx->vk, ctx->pending_serial,
                             ctx->send_in_flight, ctx->resend_wire,
                             ctx->run_rc, ctx->why)) {
            *ctx->stop = true;
        }
        return changed;
    }
    case ACT_SNAP_FRONT:
        return camera_snap_front();
    case ACT_HOME:
        return camera_home();
    case ACT_VIEW_TOP:
        return camera_view_top();
    case ACT_VIEW_BOTTOM:
        return camera_view_bottom();
    case ACT_VIEW_LEFT:
        return camera_view_left();
    case ACT_VIEW_RIGHT:
        return camera_view_right();
    case ACT_VIEW_FRONT:
        return camera_view_front();
    case ACT_TOGGLE_DRAW: {
        WorkspacePolicy *live = policy_active();
        if (policy_allows(PERM_DRAW)) {
            if (!policy_revoke(live, PERM_DRAW)) {
                return false;
            }
            (void)face_cancel_chain();
            printf("[Draw] Points are off.\n");
            fflush(stdout);
            return true;
        }
        if (!policy_grant(live, PERM_DRAW)) {
            return false;
        }
        printf("[Draw] Points are on.\n");
        fflush(stdout);
        return true;
    }
    case ACT_TOGGLE_GIMBAL:
        return gimbal_toggle();
    case ACT_SPAWN_SOLID_1:
    case ACT_SPAWN_SOLID_2:
    case ACT_SPAWN_SOLID_3:
    case ACT_SPAWN_SOLID_4:
    case ACT_SPAWN_SOLID_5:
    case ACT_SPAWN_SOLID_6:
        return world_raise_solid((uint32_t)(act - ACT_SPAWN_SOLID_1));
    case ACT_SWITCH_MODE:
        if (!policy_switch()) {
            return false;
        }
        if (policy_active()->lock_2d_quat) {
            camera_set_scene_3d(false, false, false);
            (void)camera_snap_front();
        } else if (!terrain_is_active()) {
            camera_set_scene_3d(true, true, false);
            (void)camera_home();
        }
        return true;
    default:
        return false;
    }
}

static bool demo_camera_active(void) {
    if (s_bench.target_frames > 0u && !s_bench.done) {
        return true;
    }
    if (terrain_is_active() && !demo_shift_down()) {
        if (pointer_key_down(KEY_W) || pointer_key_down(KEY_A) ||
            pointer_key_down(KEY_S) || pointer_key_down(KEY_D)) {
            return true;
        }
    }
    return camera_motion_down() || camera_busy();
}

static bool demo_drag(float dx, float dy, uint32_t buttons) {
    return world_pointer_drag(dx, dy, buttons);
}

static bool demo_on_cqe(const struct io_uring_cqe *cqe) {
    if (cqe != nullptr && ring_ud_is_hstream(cqe->user_data)) {
        return human_stream_on_cqe(cqe);
    }
    return backend_on_cqe(cqe);
}

static const EngineApp s_app = {
    .help = "One turn, then io_uring idle. Points stay off until numpad 9. "
            "Empty clicks then place points, and F closes them into a face that stays. "
            "R spins until R again. F5 turns the selection again. F1-F9 switch worlds 1-9, "
            "F10 or 0 switches to Pure Engine (World 0). K or numpad 0 toggles topographic "
            "elevation contours in World 8. Y toggles R32_UINT Visibility Buffer deferred shading. "
            "H toggles 2026 SSILVB + Split Radiance Cascade Global Illumination. "
            "7 toggles Oriented 2D Gaussian Splatting (2DGS) geodetic surfels in World 8. "
            "8 toggles GPU Augmented Vertex Block Descent (AVBD) physics compute. "
            "9 toggles Physically-Based Bloom (Shift+9 toggles 256-Bin Histogram Auto-Exposure). "
            "` (grave/tilde) cycles Render Quality Tiers (Level 1 Fast / Level 2 Realistic Live / Level 3 Cinema). "
            "F11 toggles the Render Graph per-pass GPU microsecond profiler overlay (Shift+F11 or B toggles 3D AABB/Hierarchy/Triad overlays). "
            "F12 cycles GPU Debug Views (Albedo/Normals/Roughness/Depth/GI/AO/Shadow/Meshlets/CSM Cascades; Shift+F12 resets to Lit). "
            "[ / ] rotate the Physical Sky Sun azimuth (Shift+[ / ] adjust elevation), ' cycles Sky/IBL presets, ; spawns a gizmo-movable Point Light (Shift+; spawns a Spot Light). "
            "Space/W/U/I switch 3D Transform Gizmos (Move/Rotate/Scale), O or Shift+Space toggles World/Local, Ctrl snaps while dragging. "
            "N/Shift+N cycle ECS entities, P parents selected entity preserving world pose, Shift+P detaches to root. "
            "A click on a mesh "
            "selects it. A cube click shoves the cube. "
            "It stops on the ground and against other cubes, and that place is saved. "
            "It can be selected while other meshes are up. Its colors sweep on that clock, then hold. "
            "Keys 1-6 raise a tetrahedron, octahedron, icosahedron, cylinder, cone, and torus. "
            "S smooths edges. G opens or closes glow. Esc clears. Backspace, Delete, or X removes. "
            "Z puts the last removed cube, solid, or mesh back. "
            "M cycles the math plot. L reloads the active .world scene, CSV chart, and OBJ mesh. "
            "In 2D and Hybrid, L also reads sheet.world again. "
            "Numpad 8, 2, 4, 6, and 5 set top, bottom, left, right, and front. "
            "Numpad 5 again sets the back. Home or numpad 1 restores the opening camera, "
            "including zoom and position. Numpad 7 shows or hides the view ball. "
            "The wheel and the touchpad zoom. Right-drag orbits. Middle-drag pans. "
            "Arrows move on the screen axes. Q and E "
            "yaw, C and V pitch. Minus zooms out. Plus is numpad plus, shift+4, or equals. "
            "Tab cycles 3D, 2D, and Hybrid. 2D is a flat sheet of rigid boxes, "
            "a soft patch, and shapes from sheet.world. It does not step the fillets "
            "or the lattice. Hybrid draws the 3D scene and that sheet. "
            "Hold T and click twice to place a text box, then type. Escape leaves it. "
            "Edits are written to examples/demo/world/live.world. Faces and heat stay unsaved.",
    .configure         = demo_configure,
    .init              = demo_init,
    .shutdown          = demo_shutdown,
    .load              = world_load,
    .reset             = world_reset,
    .create_targets    = demo_create_targets,
    .destroy_targets   = demo_destroy_targets,
    .clear_color       = world_clear_color,
    .record_compute    = demo_record_compute,
    .prepare_draw      = demo_prepare_draw,
    .claim_frame       = demo_claim_frame,
    .draw              = demo_draw,
    .post_process      = demo_post_process,
    .draw_overlay      = demo_draw_overlay,
    .record_abort      = world_record_abort,
    .record_ok         = world_record_ok,
    .record_published  = world_record_published,
    .record_step_open  = world_record_step_open,
    .record_poke_pending = world_record_poke_pending,
    .release_frame     = demo_release_frame,
    .simulation        = demo_simulation,
    .simulation_hold   = world_simulation_hold,
    .simulation_commit = world_simulation_commit,
    .advance           = demo_advance,
    .busy              = world_busy,
    .consume_spin      = world_consume_spin,
    .commit            = world_commit,
    .note_cqe          = hud_note_cqe,
    .on_cqe            = demo_on_cqe,
    .turn_report       = hud_turn_report,
    .click             = demo_click,
    .hover             = demo_hover,
    .drag              = demo_drag,
    .scroll            = demo_scroll,
    .text              = demo_text,
    .key               = demo_key,
    .camera_active     = demo_camera_active,
    .route_key         = demo_route_key,
    .watched_path      = world_source_path,
    .reload_watched    = world_reload,
};

const EngineApp *engine_app(void) {
    return &s_app;
}
