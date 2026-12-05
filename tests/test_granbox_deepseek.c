#include "granbox.h"
#include "gpu/box_sim.h"
#include "vulkan/bda.h"
#include "vulkan/core.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int s_fails = 0;

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
        s_fails++; \
    } \
} while (0)

static VulkanContext s_vk = {0};

static void test_deepseek_abi_and_alignment(void) {
    // Baseline structs preserved identically for tests/test_granbox.c
    CHECK(sizeof(GranShapeSpecGpu) == 112u);
    CHECK(sizeof(GranRecipeGpu)    == 544u);
    CHECK(sizeof(GranHullGpu)      == 416u);
    CHECK(sizeof(GranMeshVertGpu)  == 32u);
    CHECK(sizeof(GranBodyGpu)      == 80u);
    CHECK(sizeof(GranTelemGpu)     == 128u);

    // New DeepSeek M2 GPU BDA structs strictly 16-byte aligned
    CHECK(sizeof(GranMlaShapeGpu)         == 288u && (sizeof(GranMlaShapeGpu) % 16u)         == 0u);
    CHECK(sizeof(GranBodyMlaGpu)          == 48u  && (sizeof(GranBodyMlaGpu) % 16u)          == 0u);
    CHECK(sizeof(GranPairEdgeGpu)         == 64u  && (sizeof(GranPairEdgeGpu) % 16u)         == 0u);
    CHECK(sizeof(GranNsaCellCmpGpu)       == 48u  && (sizeof(GranNsaCellCmpGpu) % 16u)       == 0u);
    CHECK(sizeof(GranBodyPackedGpu)       == 64u  && (sizeof(GranBodyPackedGpu) % 16u)       == 0u);
    CHECK(sizeof(GranWgReduceGpu)         == 32u  && (sizeof(GranWgReduceGpu) % 16u)         == 0u);
    CHECK(sizeof(GranDeepSeekUniformsGpu) == 304u && (sizeof(GranDeepSeekUniformsGpu) % 16u) == 0u);
}

static void test_scaled_init_and_spatial_hash(void) {
    GranShapeSpecGpu specs[GRAN_SHAPE_COUNT];
    gran_fill_all_shapes(1u, specs);

    static const uint32_t k_counts[] = { 1u, 2u, 17u, 500u, 503u, 4096u, 16384u };
    for (size_t c = 0u; c < sizeof(k_counts) / sizeof(k_counts[0]); ++c) {
        uint32_t n = k_counts[c];
        GranBodyGpu *bodies = calloc(n, sizeof(GranBodyGpu));
        CHECK(bodies != nullptr);
        if (bodies == nullptr) continue;

        gran_fill_initial_bodies_n(7u, GRAN_DROP_MIXED, specs, n, bodies);
        uint32_t coarse_n = 0u, sand_n = 0u;
        gran_split_body_counts(n, &coarse_n, &sand_n);

        uint32_t obs_c = 0u, obs_s = 0u;
        for (uint32_t i = 0u; i < n; ++i) {
            CHECK(isfinite(bodies[i].pos[0]) && isfinite(bodies[i].pos[1]) && isfinite(bodies[i].pos[2]));
            CHECK(isfinite(bodies[i].vel[0]) && isfinite(bodies[i].vel[1]) && isfinite(bodies[i].vel[2]));
            CHECK(bodies[i].inv_mass > 0.0f);
            CHECK(bodies[i].radius > 0.0005f);
            CHECK(fabsf(bodies[i].pos[0]) <= k_gran_box_half_m);
            CHECK(fabsf(bodies[i].pos[2]) <= k_gran_box_half_m);
            float q2 = bodies[i].quat[0]*bodies[i].quat[0] + bodies[i].quat[1]*bodies[i].quat[1] +
                       bodies[i].quat[2]*bodies[i].quat[2] + bodies[i].quat[3]*bodies[i].quat[3];
            CHECK(fabsf(q2 - 1.0f) < 1.0e-4f);
            if (bodies[i].is_sand == 0u) obs_c++; else obs_s++;
        }
        CHECK(obs_c == coarse_n);
        CHECK(obs_s == sand_n);
        free(bodies);
    }

    // Verify GPU CSR spatial hash at N=4096 (non-zero body count, valid run)
    GranSimInitCfg cfg = {
        .master_seed = 1u, .drop_mode = GRAN_DROP_MIXED, .solver = GRAN_SOLVER_DSA,
        .body_count = 4096u, .enable_render = false, .quiet = true,
    };
    GranGpuSim sim = {0};
    CHECK(gran_gpu_sim_init_ex(&s_vk, &sim, &cfg) == 0);
    GranBenchResult res = {0};
    CHECK(gran_gpu_sim_bench_run(&sim, 5u, 1u, false, false, &res) == 0);
    CHECK(res.body_count == 4096u);
    CHECK(isfinite(res.gpu_ns_step) && res.gpu_ns_step > 0.0);
    gran_gpu_sim_shutdown(&sim);
}

static void check_bodies_valid(GranGpuSim *sim) {
    GranBodyGpu *b = calloc(sim->body_count, sizeof(GranBodyGpu));
    CHECK(b != nullptr);
    if (b == nullptr) return;
    CHECK(gran_gpu_sim_read_bodies(sim, b) == 0);
    for (uint32_t i = 0u; i < sim->body_count; ++i) {
        CHECK(isfinite(b[i].pos[0]) && isfinite(b[i].pos[1]) && isfinite(b[i].pos[2]));
        float q2 = b[i].quat[0]*b[i].quat[0] + b[i].quat[1]*b[i].quat[1] +
                   b[i].quat[2]*b[i].quat[2] + b[i].quat[3]*b[i].quat[3];
        CHECK(fabsf(q2 - 1.0f) < 1.0e-3f);
    }
    free(b);
}

static void test_dsa_dem_fidelity_and_recall(void) {
    GranSimInitCfg cfg = {
        .master_seed = 1u, .drop_mode = GRAN_DROP_MIXED, .solver = GRAN_SOLVER_DSA,
        .body_count = 500u, .enable_render = false, .quiet = true,
    };
    GranGpuSim sim = {0};
    CHECK(gran_gpu_sim_init_ex(&s_vk, &sim, &cfg) == 0);
    GranBenchResult res = {0};
    CHECK(gran_gpu_sim_bench_run(&sim, 120u, 1u, false, true, &res) == 0);
    printf("[Test-DSA] N=500 steps=120 l2_error=%.6f mom_res=%.3e contacts=%llu pruned=%llu gpu_ns=%.1f\n",
           res.l2_error, res.momentum_residual,
           (unsigned long long)res.contact_count, (unsigned long long)res.pruned_pairs, res.gpu_ns_step);
    CHECK(isfinite(res.l2_error) && res.l2_error <= 0.05);
    CHECK(fabs(res.momentum_residual) <= 1.0e-2);
    CHECK(res.contact_count > 0u);
    CHECK(isfinite(res.energy) && res.energy >= 0.0);
    check_bodies_valid(&sim);
    gran_gpu_sim_shutdown(&sim);
}

static void test_mla_shape_decoupled_se3_and_vram(void) {
    GranSimInitCfg c_ex = {
        .master_seed = 1u, .drop_mode = GRAN_DROP_MIXED, .solver = GRAN_SOLVER_EXACT,
        .body_count = 500u, .enable_render = false, .quiet = true,
    };
    GranGpuSim sim_ex = {0};
    CHECK(gran_gpu_sim_init_ex(&s_vk, &sim_ex, &c_ex) == 0);
    uint64_t vram_exact = sim_ex.sim_vram_bytes;
    gran_gpu_sim_shutdown(&sim_ex);

    GranSimInitCfg c_mla = {
        .master_seed = 1u, .drop_mode = GRAN_DROP_MIXED, .solver = GRAN_SOLVER_MLA,
        .body_count = 500u, .enable_render = false, .quiet = true,
    };
    GranGpuSim sim_mla = {0};
    CHECK(gran_gpu_sim_init_ex(&s_vk, &sim_mla, &c_mla) == 0);
    GranBenchResult res = {0};
    CHECK(gran_gpu_sim_bench_run(&sim_mla, 120u, 1u, false, true, &res) == 0);

    double vram_ratio = (double)res.vram_bytes / (double)vram_exact;
    printf("[Test-MLA] N=500 vram=%llu/%llu (%.3fx) l2_error=%.6f mom_res=%.3e contacts=%llu gpu_ns=%.1f\n",
           (unsigned long long)res.vram_bytes, (unsigned long long)vram_exact, vram_ratio,
           res.l2_error, res.momentum_residual, (unsigned long long)res.contact_count, res.gpu_ns_step);

    CHECK(vram_ratio <= 0.80);
    CHECK(isfinite(res.l2_error) && res.l2_error <= 0.05);
    CHECK(fabs(res.momentum_residual) <= 1.0e-2);
    check_bodies_valid(&sim_mla);
    gran_gpu_sim_shutdown(&sim_mla);
}

static void test_nsa_dem_3branch_fidelity(void) {
    GranSimInitCfg cfg = {
        .master_seed = 1u, .drop_mode = GRAN_DROP_MIXED, .solver = GRAN_SOLVER_NSA,
        .body_count = 500u, .enable_render = false, .quiet = true,
    };
    GranGpuSim sim = {0};
    CHECK(gran_gpu_sim_init_ex(&s_vk, &sim, &cfg) == 0);
    GranBenchResult res = {0};
    CHECK(gran_gpu_sim_bench_run(&sim, 120u, 1u, false, true, &res) == 0);
    printf("[Test-NSA] N=500 steps=120 l2_error=%.6f mom_res=%.3e contacts=%llu gpu_ns=%.1f\n",
           res.l2_error, res.momentum_residual,
           (unsigned long long)res.contact_count, res.gpu_ns_step);
    CHECK(isfinite(res.l2_error) && res.l2_error <= 0.05);
    CHECK(fabs(res.momentum_residual) <= 1.0e-2);
    CHECK(res.contact_count > 0u);
    CHECK(isfinite(res.energy) && res.energy >= 0.0);
    check_bodies_valid(&sim);
    gran_gpu_sim_shutdown(&sim);
}

static void setup_zero_g_cluster(uint32_t n, const GranShapeSpecGpu specs[GRAN_SHAPE_COUNT], GranBodyGpu *out) {
    memset(out, 0, (size_t)n * sizeof(GranBodyGpu));
    for (uint32_t i = 0u; i < n; ++i) {
        uint32_t sid = (i < 4u) ? (i * 2u) : (20u + (i % 20u));
        float r = (i < 4u) ? 0.022f : 0.0075f;
        uint32_t side = (i & 1u);
        float sign = (side == 0u) ? -1.0f : 1.0f;
        float row  = (float)(i >> 1u) * 0.006f;

        out[i].pos[0]   = sign * (0.018f + 0.004f * (float)(i >> 2u));
        out[i].pos[1]   = 0.20f + (((i & 2u) != 0u) ? 0.018f : -0.018f) + row * 0.25f;
        out[i].pos[2]   = (((i & 4u) != 0u) ? 0.016f : -0.016f);
        out[i].radius   = r;
        out[i].quat[0]  = 0.0f; out[i].quat[1] = 0.0f; out[i].quat[2] = 0.0f; out[i].quat[3] = 1.0f;
        out[i].vel[0]   = -sign * 0.45f;
        out[i].vel[1]   = (i & 2u) ? -0.08f : 0.08f;
        out[i].vel[2]   = (i & 4u) ? -0.05f : 0.05f;
        out[i].inv_mass = 1.0f / fmaxf(specs[sid].density * 2.0f * r * r * r, 1.0e-5f);
        out[i].omega[0] = 0.5f * sign;
        out[i].omega[1] = -0.3f;
        out[i].omega[2] = 0.2f;
        out[i].shape_id = sid;
        out[i].arch_id  = specs[sid].arch_id;
        out[i].is_sand  = specs[sid].is_sand;
    }
}

static void test_newton_third_law_zero_g_conservation(void) {
    const uint32_t N = 16u;
    GranShapeSpecGpu specs[GRAN_SHAPE_COUNT];
    gran_fill_all_shapes(1u, specs);
    GranBodyGpu init_cluster[16];
    setup_zero_g_cluster(N, specs, init_cluster);

    const GranSolverMode solvers[4] = {
        GRAN_SOLVER_EXACT, GRAN_SOLVER_DSA, GRAN_SOLVER_MLA, GRAN_SOLVER_NSA
    };
    for (int s = 0; s < 4; ++s) {
        GranSimInitCfg cfg = {
            .master_seed = 1u, .drop_mode = GRAN_DROP_MIXED, .solver = solvers[s],
            .body_count = N, .ablation_flags = GRAN_ABLATION_ZERO_G,
            .enable_render = false, .quiet = true,
        };
        GranGpuSim sim = {0};
        CHECK(gran_gpu_sim_init_ex(&s_vk, &sim, &cfg) == 0);
        // Trigger shape generation first, then overwrite with zero-g cluster
        GranBenchResult warmup = {0};
        CHECK(gran_gpu_sim_write_bodies(&sim, init_cluster) == 0);

        // Run 1 step to ensure shapes are generated, then write clean initial cluster
        GranBodyGpu *after = calloc(N, sizeof(GranBodyGpu));
        CHECK(after != nullptr);

        double e0 = 0.0;
        float p0[3] = {0}, l0[3] = {0};
        sim.dirty_shapes = true;
        // Generate shapes before computing exact p0/l0 (needs recipes_buf/mla_shapes_buf)
        CHECK(gran_gpu_sim_bench_run(&sim, 1u, 1u, false, false, &warmup) == 0);
        CHECK(gran_gpu_sim_write_bodies(&sim, init_cluster) == 0);
        CHECK(gran_gpu_sim_compute_kinematics_stats(&sim, init_cluster, &e0, p0, l0) == 0);

        GranBenchResult res = {0};
        CHECK(gran_gpu_sim_bench_run(&sim, 100u, 1u, false, false, &res) == 0);
        CHECK(gran_gpu_sim_read_bodies(&sim, after) == 0);

        double e1 = 0.0;
        float p1[3] = {0}, l1[3] = {0};
        CHECK(gran_gpu_sim_compute_kinematics_stats(&sim, after, &e1, p1, l1) == 0);

        double dp = sqrt((p1[0]-p0[0])*(p1[0]-p0[0]) + (p1[1]-p0[1])*(p1[1]-p0[1]) + (p1[2]-p0[2])*(p1[2]-p0[2]));
        double p0m = fmax(sqrt(p0[0]*p0[0] + p0[1]*p0[1] + p0[2]*p0[2]), 1.0e-5);
        double dl = sqrt((l1[0]-l0[0])*(l1[0]-l0[0]) + (l1[1]-l0[1])*(l1[1]-l0[1]) + (l1[2]-l0[2])*(l1[2]-l0[2]));
        double l0m = fmax(sqrt(l0[0]*l0[0] + l0[1]*l0[1] + l0[2]*l0[2]), 1.0e-5);

        double rel_dp = dp / p0m;
        double rel_dl = dl / l0m;
        printf("[ZeroG-%s] rel_dP=%.3e rel_dL=%.3e mom_res=%.3e\n",
               gran_solver_mode_name(solvers[s]), rel_dp, rel_dl, res.momentum_residual);

        double tol_p = (solvers[s] == GRAN_SOLVER_MLA) ? 2.5e-3 : 1.0e-4;
        CHECK(rel_dp < tol_p);
        CHECK(rel_dl < 1.0e-2);
        free(after);
        gran_gpu_sim_shutdown(&sim);
    }
}

static void test_zero_g_dense_cluster_over16_neighbors(void) {
    // 1 coarse stone at center surrounded by 24 radially converging sand grains (25 bodies > 16 cap)
    const uint32_t N = 25u;
    GranShapeSpecGpu specs[GRAN_SHAPE_COUNT];
    gran_fill_all_shapes(1u, specs);
    GranBodyGpu cluster[25];
    memset(cluster, 0, sizeof(cluster));

    cluster[0].pos[0]   = 0.0f;
    cluster[0].pos[1]   = 0.20f;
    cluster[0].pos[2]   = 0.0f;
    cluster[0].radius   = 0.025f;
    cluster[0].quat[3]  = 1.0f;
    cluster[0].inv_mass = 1.0f / fmaxf(specs[0].density * 2.0f * 0.025f * 0.025f * 0.025f, 1.0e-5f);
    cluster[0].shape_id = 0u;
    cluster[0].arch_id  = specs[0].arch_id;
    cluster[0].is_sand  = 0u;

    const float ga = 2.39996323f;
    for (uint32_t k = 1u; k < N; ++k) {
        float y = 1.0f - (2.0f * ((float)(k - 1u) + 0.5f)) / 24.0f;
        float rad = sqrtf(fmaxf(1.0f - y * y, 0.0f));
        float th = ga * (float)(k - 1u);
        float dx = cosf(th) * rad;
        float dy = y;
        float dz = sinf(th) * rad;
        float dist = 0.0315f;
        uint32_t sid = 20u + (k % 20u);
        float r_s = 0.0070f;

        cluster[k].pos[0]   = dx * dist;
        cluster[k].pos[1]   = 0.20f + dy * dist;
        cluster[k].pos[2]   = dz * dist;
        cluster[k].radius   = r_s;
        cluster[k].quat[3]  = 1.0f;
        cluster[k].vel[0]   = -dx * 0.40f;
        cluster[k].vel[1]   = -dy * 0.40f;
        cluster[k].vel[2]   = -dz * 0.40f;
        cluster[k].inv_mass = 1.0f / fmaxf(specs[sid].density * 2.0f * r_s * r_s * r_s, 1.0e-5f);
        cluster[k].shape_id = sid;
        cluster[k].arch_id  = specs[sid].arch_id;
        cluster[k].is_sand  = 1u;
    }

    const GranSolverMode solvers[4] = {
        GRAN_SOLVER_EXACT, GRAN_SOLVER_DSA, GRAN_SOLVER_MLA, GRAN_SOLVER_NSA
    };
    for (int s = 0; s < 4; ++s) {
        GranSimInitCfg cfg = {
            .master_seed = 1u, .drop_mode = GRAN_DROP_MIXED, .solver = solvers[s],
            .body_count = N, .ablation_flags = GRAN_ABLATION_ZERO_G,
            .enable_render = false, .quiet = true,
        };
        GranGpuSim sim = {0};
        CHECK(gran_gpu_sim_init_ex(&s_vk, &sim, &cfg) == 0);
        GranBenchResult warmup = {0};
        CHECK(gran_gpu_sim_write_bodies(&sim, cluster) == 0);
        sim.dirty_shapes = true;
        CHECK(gran_gpu_sim_bench_run(&sim, 1u, 1u, false, false, &warmup) == 0);
        CHECK(gran_gpu_sim_write_bodies(&sim, cluster) == 0);

        double e0 = 0.0;
        float p0[3] = {0}, l0[3] = {0};
        CHECK(gran_gpu_sim_compute_kinematics_stats(&sim, cluster, &e0, p0, l0) == 0);

        GranBenchResult res = {0};
        CHECK(gran_gpu_sim_bench_run(&sim, 60u, 1u, false, false, &res) == 0);
        GranBodyGpu after[25];
        CHECK(gran_gpu_sim_read_bodies(&sim, after) == 0);

        double e1 = 0.0;
        float p1[3] = {0}, l1[3] = {0};
        CHECK(gran_gpu_sim_compute_kinematics_stats(&sim, after, &e1, p1, l1) == 0);

        double dp = sqrt((p1[0]-p0[0])*(p1[0]-p0[0]) + (p1[1]-p0[1])*(p1[1]-p0[1]) + (p1[2]-p0[2])*(p1[2]-p0[2]));
        printf("[ZeroG-Dense25-%s] |dP|=%.3e mom_res=%.3e contacts=%llu\n",
               gran_solver_mode_name(solvers[s]), dp, res.momentum_residual,
               (unsigned long long)res.contact_count);
        CHECK(res.momentum_residual < 1.0e-4);
        CHECK(dp < 5.0e-5);
        gran_gpu_sim_shutdown(&sim);
    }
}

static void test_max_bodies_65536_collision(void) {
    // Verify body index 65535 (0xFFFFu) collides symmetrically with body 0 (no sentinel drop!)
    const uint32_t N = GRAN_MAX_BODIES;
    GranShapeSpecGpu specs[GRAN_SHAPE_COUNT];
    gran_fill_all_shapes(1u, specs);

    GranBodyGpu *bodies = calloc(N, sizeof(GranBodyGpu));
    CHECK(bodies != nullptr);
    if (bodies == nullptr) return;

    // Place 0 (coarse) and 65535 (sand) colliding head-on near (0, 0.20, 0); park 1..65534 far away
    for (uint32_t i = 0u; i < N; ++i) {
        uint32_t is_sand = (i == 0u) ? 0u : 1u;
        uint32_t sid     = (is_sand == 0u) ? 0u : 20u;
        float    r       = 0.020f;
        bodies[i].radius   = r;
        bodies[i].quat[3]  = 1.0f;
        bodies[i].inv_mass = 1.0f / fmaxf(specs[sid].density * 2.0f * r * r * r, 1.0e-5f);
        bodies[i].shape_id = sid;
        bodies[i].arch_id  = specs[sid].arch_id;
        bodies[i].is_sand  = is_sand;
        if (i == 0u) {
            bodies[i].pos[0] = -0.014f; bodies[i].pos[1] = 0.20f; bodies[i].pos[2] = 0.0f;
            bodies[i].vel[0] =  0.60f;
        } else if (i == N - 1u) {
            bodies[i].pos[0] =  0.014f; bodies[i].pos[1] = 0.20f; bodies[i].pos[2] = 0.0f;
            bodies[i].vel[0] = -0.60f;
        } else {
            // Spread parked bodies across upper grid [y in 0.30..0.55] with r=0.0005 so zero overlaps occur
            bodies[i].radius   = 0.0005f;
            bodies[i].inv_mass = 1.0f / fmaxf(specs[sid].density * 2.0f * 0.0005f * 0.0005f * 0.0005f, 1.0e-5f);
            uint32_t gx = (i - 1u) & 31u;
            uint32_t gz = ((i - 1u) >> 5u) & 31u;
            uint32_t gy = (i - 1u) >> 10u;
            bodies[i].pos[0] = -0.10f + ((float)gx + 0.5f) * (0.20f / 32.0f);
            bodies[i].pos[1] =  0.30f + ((float)gy + 0.5f) * (0.25f / 64.0f);
            bodies[i].pos[2] = -0.10f + ((float)gz + 0.5f) * (0.20f / 32.0f);
        }
    }

    const GranSolverMode solvers[2] = { GRAN_SOLVER_MLA, GRAN_SOLVER_DSA };
    for (int s = 0; s < 2; ++s) {
        GranSimInitCfg cfg = {
            .master_seed = 1u, .drop_mode = GRAN_DROP_MIXED, .solver = solvers[s],
            .body_count = N, .ablation_flags = GRAN_ABLATION_ZERO_G,
            .enable_render = false, .quiet = true,
        };
        GranGpuSim sim = {0};
        CHECK(gran_gpu_sim_init_ex(&s_vk, &sim, &cfg) == 0);
        GranBenchResult res = {0};
        sim.dirty_shapes = true;
        CHECK(gran_gpu_sim_bench_run(&sim, 1u, 1u, false, false, &res) == 0);
        CHECK(gran_gpu_sim_write_bodies(&sim, bodies) == 0);
        CHECK(gran_gpu_sim_bench_run(&sim, 20u, 1u, false, false, &res) == 0);

        GranBodyGpu *after = calloc(N, sizeof(GranBodyGpu));
        CHECK(after != nullptr);
        if (after != nullptr) {
            CHECK(gran_gpu_sim_read_bodies(&sim, after) == 0);
            printf("[N=65536-%s] b0.vx=%.4f b65535.vx=%.4f mom_res=%.3e\n",
                   gran_solver_mode_name(solvers[s]),
                   after[0].vel[0], after[N - 1u].vel[0], res.momentum_residual);
            CHECK(after[0].vel[0] < 0.45f);
            CHECK(after[N - 1u].vel[0] > -0.45f);
            CHECK(res.momentum_residual < 1.0e-3);
            free(after);
        }
        gran_gpu_sim_shutdown(&sim);
    }
    free(bodies);
}

static void test_gpu_querypool_speedup_and_scaling(void) {
    static const uint32_t k_ns[]    = { 500u, 1000u, 4096u };
    static const uint32_t k_steps[] = { 8u,   8u,    8u    };
    double   ns_exact[3]      = {0};
    double   ns_cand[3][3]    = {0};
    uint64_t vram_cand[3][3]  = {0};
    uint64_t vram_exact_4k = 0u, vram_mla_4k = 0u;

    for (int ni = 0; ni < 3; ++ni) {
        uint32_t n = k_ns[ni];
        uint32_t st = k_steps[ni];
        for (int s = 0; s < 4; ++s) {
            GranSimInitCfg cfg = {
                .master_seed = 1u, .drop_mode = GRAN_DROP_MIXED, .solver = (GranSolverMode)s,
                .body_count = n, .enable_render = false, .quiet = true,
            };
            GranGpuSim sim = {0};
            CHECK(gran_gpu_sim_init_ex(&s_vk, &sim, &cfg) == 0);
            GranBenchResult res = {0};
            CHECK(gran_gpu_sim_bench_run(&sim, st, 1u, false, false, &res) == 0);
            CHECK(res.gpu_ns_step > 0.0);
            if (n == 4096u) {
                CHECK(res.vram_bytes <= 268435456ull);
            }
            if (s == 0) {
                ns_exact[ni] = res.gpu_ns_step;
                if (n == 4096u) vram_exact_4k = res.vram_bytes;
            } else {
                ns_cand[s - 1][ni]   = res.gpu_ns_step;
                vram_cand[s - 1][ni] = res.vram_bytes;
                if (n == 4096u && s == GRAN_SOLVER_MLA) vram_mla_4k = res.vram_bytes;
            }
            gran_gpu_sim_shutdown(&sim);
        }
    }

    printf("[Scale-4096] exact=%.1f us/step | dsa=%.1f us (%.2fx) | mla=%.1f us (%.2fx) | nsa=%.1f us (%.2fx) | vram(mla/exact)=%.3f\n",
           ns_exact[2] * 1e-3,
           ns_cand[0][2] * 1e-3, ns_exact[2] / ns_cand[0][2],
           ns_cand[1][2] * 1e-3, ns_exact[2] / ns_cand[1][2],
           ns_cand[2][2] * 1e-3, ns_exact[2] / ns_cand[2][2],
           (double)vram_mla_4k / (double)vram_exact_4k);

    for (int s = 0; s < 3; ++s) {
        CHECK(vram_cand[s][2] > vram_cand[s][0]); // Deterministic VRAM scaling 4096 > 500
#if !defined(ENGINE_DEBUG)
        /* GPU-AV instrumentation in ENGINE_DEBUG=1 adds fixed per-dispatch overhead that dominates N=500..4096 compute scaling; assert raw GPU-ns monotonicity in Release. */
        CHECK(ns_cand[s][2] > ns_cand[s][0]); // Monotonic scaling 4096 > 500
#endif
        CHECK(ns_exact[2] > ns_cand[s][2]);   // All DeepSeek solvers beat exact at 4096
    }
    CHECK((double)vram_mla_4k <= 0.85 * (double)vram_exact_4k);
}

static void test_boundary_and_invalid_inputs(void) {
    CHECK(gran_gpu_sim_init_ex(nullptr, nullptr, nullptr) == -1);

    GranSimInitCfg bad_solver = {
        .master_seed = 1u, .solver = (GranSolverMode)99u, .body_count = 500u,
    };
    GranGpuSim dummy = {0};
    CHECK(gran_gpu_sim_init_ex(&s_vk, &dummy, &bad_solver) == -1);

    GranSimInitCfg bad_bodies = {
        .master_seed = 1u, .solver = GRAN_SOLVER_DSA, .body_count = GRAN_MAX_BODIES + 1u,
    };
    CHECK(gran_gpu_sim_init_ex(&s_vk, &dummy, &bad_bodies) == -1);

    static const uint32_t k_edge[] = { 1u, 2u, 17u, 503u };
    for (size_t i = 0u; i < 4u; ++i) {
        GranSimInitCfg cfg = {
            .master_seed = 3u, .solver = GRAN_SOLVER_DSA, .body_count = k_edge[i],
            .enable_render = false, .quiet = true,
        };
        GranGpuSim sim = {0};
        CHECK(gran_gpu_sim_init_ex(&s_vk, &sim, &cfg) == 0);
        GranBenchResult res = {0};
        CHECK(gran_gpu_sim_bench_run(&sim, 0u, 1u, false, false, &res) == -1);
        CHECK(gran_gpu_sim_bench_run(&sim, 10u, 1u, false, false, &res) == 0);
        CHECK(res.body_count == k_edge[i]);
        gran_gpu_sim_shutdown(&sim);
    }
}

static void test_ablation_failure_hooks(void) {
    // Hook A: One-sided asymmetric top-k pruning (k=1) breaks Newton's 3rd Law
    {
        GranSimInitCfg c_sym = {
            .master_seed = 1u, .drop_mode = GRAN_DROP_MIXED, .solver = GRAN_SOLVER_DSA, .body_count = 500u,
            .ablation_flags = GRAN_ABLATION_NONE, .enable_render = false, .quiet = true,
        };
        GranSimInitCfg c_asym = c_sym;
        c_asym.ablation_flags = GRAN_ABLATION_ONESIDED_TOPK;

        GranGpuSim s_sym = {0}, s_asym = {0};
        GranBenchResult r_sym = {0}, r_asym = {0};
        CHECK(gran_gpu_sim_init_ex(&s_vk, &s_sym,  &c_sym)  == 0);
        CHECK(gran_gpu_sim_init_ex(&s_vk, &s_asym, &c_asym) == 0);
        CHECK(gran_gpu_sim_bench_run(&s_sym,  320u, 1u, false, false, &r_sym)  == 0);
        CHECK(gran_gpu_sim_bench_run(&s_asym, 320u, 1u, false, false, &r_asym) == 0);
        printf("[Ablation] onesided_topk: momentum_res_sym=%.3e vs momentum_res_asym=%.3e (REJECTED)\n",
               r_sym.momentum_residual, r_asym.momentum_residual);
        CHECK(r_sym.momentum_residual < 1.0e-3);
        CHECK(r_asym.momentum_residual > 1.0e-2);
        gran_gpu_sim_shutdown(&s_sym);
        gran_gpu_sim_shutdown(&s_asym);
    }

    // Hook B: Coupled FP16 pose compression distorts SE(3) rotation & inflates error
    {
        GranSimInitCfg c_dec = {
            .master_seed = 1u, .solver = GRAN_SOLVER_MLA, .body_count = 500u,
            .ablation_flags = GRAN_ABLATION_NONE, .enable_render = false, .quiet = true,
        };
        GranSimInitCfg c_cpl = c_dec;
        c_cpl.ablation_flags = GRAN_ABLATION_COUPLED_POSE;

        GranGpuSim s_dec = {0}, s_cpl = {0};
        GranBenchResult r_dec = {0}, r_cpl = {0};
        CHECK(gran_gpu_sim_init_ex(&s_vk, &s_dec, &c_dec) == 0);
        CHECK(gran_gpu_sim_init_ex(&s_vk, &s_cpl, &c_cpl) == 0);
        CHECK(gran_gpu_sim_bench_run(&s_dec, 120u, 1u, false, true, &r_dec) == 0);
        CHECK(gran_gpu_sim_bench_run(&s_cpl, 120u, 1u, false, true, &r_cpl) == 0);

        GranBodyGpu *b_dec = calloc(500u, sizeof(GranBodyGpu));
        GranBodyGpu *b_cpl = calloc(500u, sizeof(GranBodyGpu));
        CHECK(gran_gpu_sim_read_bodies(&s_dec, b_dec) == 0);
        CHECK(gran_gpu_sim_read_bodies(&s_cpl, b_cpl) == 0);
        double max_q_dec = 0.0, max_q_cpl = 0.0;
        for (uint32_t i = 0u; i < 500u; ++i) {
            double qd = fabs(sqrt(b_dec[i].quat[0]*b_dec[i].quat[0] + b_dec[i].quat[1]*b_dec[i].quat[1] +
                                  b_dec[i].quat[2]*b_dec[i].quat[2] + b_dec[i].quat[3]*b_dec[i].quat[3]) - 1.0);
            double qc = fabs(sqrt(b_cpl[i].quat[0]*b_cpl[i].quat[0] + b_cpl[i].quat[1]*b_cpl[i].quat[1] +
                                  b_cpl[i].quat[2]*b_cpl[i].quat[2] + b_cpl[i].quat[3]*b_cpl[i].quat[3]) - 1.0);
            if (qd > max_q_dec) max_q_dec = qd;
            if (qc > max_q_cpl) max_q_cpl = qc;
        }
        printf("[Ablation] coupled_pose: l2_decoupled=%.6f (q_err=%.2e) vs l2_coupled=%.6f (q_err=%.2e) (REJECTED)\n",
               r_dec.l2_error, max_q_dec, r_cpl.l2_error, max_q_cpl);
        CHECK(r_cpl.l2_error > r_dec.l2_error);
        CHECK(max_q_cpl > max_q_dec * 5.0);
        free(b_dec);
        free(b_cpl);
        gran_gpu_sim_shutdown(&s_dec);
        gran_gpu_sim_shutdown(&s_cpl);
    }

    // Hook C: Pure FP16 force/torque accumulation under stiff Hertz-Mindlin contact drifts
    {
        GranSimInitCfg c_fp32 = {
            .master_seed = 1u, .solver = GRAN_SOLVER_MLA, .body_count = 500u,
            .ablation_flags = GRAN_ABLATION_NONE, .enable_render = false, .quiet = true,
        };
        GranSimInitCfg c_fp16 = c_fp32;
        c_fp16.ablation_flags = GRAN_ABLATION_FP16_ACCUM;

        GranGpuSim s_32 = {0}, s_16 = {0};
        GranBenchResult r_32 = {0}, r_16 = {0};
        CHECK(gran_gpu_sim_init_ex(&s_vk, &s_32, &c_fp32) == 0);
        CHECK(gran_gpu_sim_init_ex(&s_vk, &s_16, &c_fp16) == 0);
        CHECK(gran_gpu_sim_bench_run(&s_32, 300u, 1u, false, true, &r_32) == 0);
        CHECK(gran_gpu_sim_bench_run(&s_16, 300u, 1u, false, true, &r_16) == 0);
        printf("[Ablation] fp16_accum: l2_fp32=%.6f mom_fp32=%.3e vs l2_fp16=%.6f mom_fp16=%.3e (REJECTED)\n",
               r_32.l2_error, r_32.momentum_residual, r_16.l2_error, r_16.momentum_residual);
        CHECK(r_16.l2_error > r_32.l2_error * 1.15 || r_16.momentum_residual > r_32.momentum_residual * 100.0);
        gran_gpu_sim_shutdown(&s_32);
        gran_gpu_sim_shutdown(&s_16);
    }
}

static float f16_to_f32_test(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16u;
    uint32_t e = (h >> 10u) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t bits = 0u;
    if (e == 0u) {
        if (m == 0u) {
            bits = s;
        } else {
            e = 113u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                e--;
            }
            m &= 0x03FFu;
            bits = s | (e << 23u) | (m << 13u);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13u);
    } else {
        bits = s | ((e + 112u) << 23u) | (m << 13u);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof out);
    return out;
}

static void test_mla_bounding_ellipsoid_and_sid33_collision(void) {
    // Part A: All 40 shapes (seeds 1 and 42) must satisfy pe2 <= 1.0 + 1e-3 for both exact GranHullGpu and SNORM16 MLA hull
    GranHullGpu hull0 = {0};
    GranHullGpu hull33 = {0};
    bool have_hulls = false;

    static const uint32_t k_seeds[2] = { 1u, 42u };
    for (int si = 0; si < 2; ++si) {
        uint32_t sd = k_seeds[si];
        GranSimInitCfg c_ex = {
            .master_seed = sd, .drop_mode = GRAN_DROP_MIXED, .solver = GRAN_SOLVER_EXACT,
            .body_count = GRAN_SHAPE_COUNT, .enable_render = false, .quiet = true,
        };
        GranSimInitCfg c_mla = {
            .master_seed = sd, .drop_mode = GRAN_DROP_MIXED, .solver = GRAN_SOLVER_MLA,
            .body_count = GRAN_SHAPE_COUNT, .enable_render = false, .quiet = true,
        };
        GranGpuSim sim_ex = {0}, sim_mla = {0};
        CHECK(gran_gpu_sim_init_ex(&s_vk, &sim_ex, &c_ex) == 0);
        CHECK(gran_gpu_sim_init_ex(&s_vk, &sim_mla, &c_mla) == 0);
        GranBenchResult res = {0};
        CHECK(gran_gpu_sim_bench_run(&sim_ex,  1u, 1u, false, false, &res) == 0);
        CHECK(gran_gpu_sim_bench_run(&sim_mla, 1u, 1u, false, false, &res) == 0);

        const GranHullGpu     *hulls = (const GranHullGpu     *)sim_ex.hulls_buf.map;
        const GranMlaShapeGpu *msh   = (const GranMlaShapeGpu *)sim_mla.mla_shapes_buf.map;
        CHECK(hulls != nullptr && msh != nullptr);
        if (hulls != nullptr && msh != nullptr) {
            float max_pe2 = 0.0f;
            for (uint32_t s = 0u; s < GRAN_SHAPE_COUNT; ++s) {
                float ex = f16_to_f32_test((uint16_t)(msh[s].pad0 & 0xFFFFu));
                float ey = f16_to_f32_test((uint16_t)(msh[s].pad0 >> 16u));
                float ez = f16_to_f32_test(msh[s].c_sh[27]);
                CHECK(ex >= 0.05f && ey >= 0.05f && ez >= 0.05f);
                for (uint32_t k = 0u; k < GRAN_HULL_PTS; ++k) {
                    float px = hulls[s].pts[k][0];
                    float py = hulls[s].pts[k][1];
                    float pz = hulls[s].pts[k][2];
                    float pe2 = (px / ex) * (px / ex) + (py / ey) * (py / ey) + (pz / ez) * (pz / ez);
                    if (pe2 > max_pe2) max_pe2 = pe2;
                    CHECK(pe2 <= 1.0f + 1.0e-3f);

                    uint32_t b0 = 3u * k;
                    uint32_t w0 = msh[s].hull_i16_pk[b0 >> 1u];
                    uint32_t w1 = msh[s].hull_i16_pk[(b0 >> 1u) + 1u];
                    int16_t ix = 0, iy = 0, iz = 0;
                    if ((b0 & 1u) == 0u) {
                        ix = (int16_t)(w0 & 0xFFFFu);
                        iy = (int16_t)(w0 >> 16u);
                        iz = (int16_t)(w1 & 0xFFFFu);
                    } else {
                        ix = (int16_t)(w0 >> 16u);
                        iy = (int16_t)(w1 & 0xFFFFu);
                        iz = (int16_t)(w1 >> 16u);
                    }
                    float hx = (float)ix * (1.0f / 32767.0f);
                    float hy = (float)iy * (1.0f / 32767.0f);
                    float hz = (float)iz * (1.0f / 32767.0f);
                    float pe2_i16 = (hx / ex) * (hx / ex) + (hy / ey) * (hy / ey) + (hz / ez) * (hz / ez);
                    if (pe2_i16 > max_pe2) max_pe2 = pe2_i16;
                    CHECK(pe2_i16 <= 1.0f + 1.0e-3f);
                }
            }
            if (sd == 42u) {
                hull0  = hulls[0];
                hull33 = hulls[33];
                have_hulls = true;
                printf("[Test-Ellipsoid] seed=42 max_hull_pe2=%.5f (limit 1.001)\n", max_pe2);
            }
        }
        gran_gpu_sim_shutdown(&sim_ex);
        gran_gpu_sim_shutdown(&sim_mla);
    }

    // Part B: sid=33 worst protruding hull corner Zero-G collision (no ghost penetration in MLA)
    CHECK(have_hulls);
    if (!have_hulls) return;

    uint32_t worst_k = 0u;
    float    max_len = 0.0f;
    for (uint32_t k = 0u; k < GRAN_HULL_PTS; ++k) {
        float lx = hull33.pts[k][0], ly = hull33.pts[k][1], lz = hull33.pts[k][2];
        float l  = sqrtf(lx * lx + ly * ly + lz * lz);
        if (l > max_len) {
            max_len = l;
            worst_k = k;
        }
    }
    float ux = hull33.pts[worst_k][0] / fmaxf(max_len, 1.0e-5f);
    float uy = hull33.pts[worst_k][1] / fmaxf(max_len, 1.0e-5f);
    float uz = hull33.pts[worst_k][2] / fmaxf(max_len, 1.0e-5f);

    // Quaternion rotating u_dir -> (-1, 0, 0): cross(u, (-1,0,0)) = (0, -uz, uy), dot = -ux
    float qx = 0.0f, qy = -uz, qz = uy, qw = 1.0f - ux;
    if (qw < 1.0e-6f) {
        qx = 0.0f; qy = 1.0f; qz = 0.0f; qw = 0.0f;
    } else {
        float qn = sqrtf(qx * qx + qy * qy + qz * qz + qw * qw);
        qx /= qn; qy /= qn; qz /= qn; qw /= qn;
    }

    GranShapeSpecGpu specs[GRAN_SHAPE_COUNT];
    gran_fill_all_shapes(42u, specs);

    GranBodyGpu pair[2] = {0};
    pair[0].pos[0] = -0.020f; pair[0].pos[1] = 0.20f; pair[0].pos[2] = 0.0f;
    pair[0].radius = 0.020f;
    pair[0].quat[3] = 1.0f;
    pair[0].inv_mass = 1.0f / fmaxf(specs[0].density * 2.0f * 0.020f * 0.020f * 0.020f, 1.0e-5f);
    pair[0].shape_id = 0u;
    pair[0].arch_id  = specs[0].arch_id;
    pair[0].is_sand  = 0u;

    float x_surf0 = -0.020f + 0.020f * hull0.pts[0][0];
    pair[1].pos[0] = x_surf0 + 0.012f * max_len - 0.0002f;
    pair[1].pos[1] = 0.20f;
    pair[1].pos[2] = 0.0f;
    pair[1].radius = 0.012f;
    pair[1].quat[0] = qx; pair[1].quat[1] = qy; pair[1].quat[2] = qz; pair[1].quat[3] = qw;
    pair[1].vel[0] = -0.15f;
    pair[1].inv_mass = 1.0f / fmaxf(specs[33].density * 2.0f * 0.012f * 0.012f * 0.012f, 1.0e-5f);
    pair[1].shape_id = 33u;
    pair[1].arch_id  = specs[33].arch_id;
    pair[1].is_sand  = 1u;

    float vx_ex = -0.15f, vx_mla = -0.15f;
    const GranSolverMode s2[2] = { GRAN_SOLVER_EXACT, GRAN_SOLVER_MLA };
    for (int s = 0; s < 2; ++s) {
        GranSimInitCfg cfg = {
            .master_seed = 42u, .drop_mode = GRAN_DROP_MIXED, .solver = s2[s],
            .body_count = 2u, .ablation_flags = GRAN_ABLATION_ZERO_G,
            .enable_render = false, .quiet = true,
        };
        GranGpuSim sim = {0};
        CHECK(gran_gpu_sim_init_ex(&s_vk, &sim, &cfg) == 0);
        GranBenchResult tmp = {0};
        sim.dirty_shapes = true;
        CHECK(gran_gpu_sim_bench_run(&sim, 1u, 1u, false, false, &tmp) == 0);
        CHECK(gran_gpu_sim_write_bodies(&sim, pair) == 0);

        GranBenchResult res = {0};
        CHECK(gran_gpu_sim_bench_run(&sim, 5u, 1u, false, false, &res) == 0);
        GranBodyGpu after[2] = {0};
        CHECK(gran_gpu_sim_read_bodies(&sim, after) == 0);
        CHECK(res.contact_count > 0u);
        if (s == 0) vx_ex  = after[1].vel[0];
        else        vx_mla = after[1].vel[0];
        CHECK(after[1].vel[0] > -0.145f);
        gran_gpu_sim_shutdown(&sim);
    }
    printf("[Test-sid33] exact_vx=%.4f mla_vx=%.4f (init -0.1500, no ghost penetration)\n", vx_ex, vx_mla);
}

static void test_mla_settled_max_pairs_zero_truncation(void) {
    // Part A: Monotonic max_pairs across 1024 -> 1025
    uint32_t mp_1024 = 0u, mp_1025 = 0u;
    for (int i = 0; i < 2; ++i) {
        uint32_t n = (i == 0) ? 1024u : 1025u;
        GranSimInitCfg cfg = {
            .master_seed = 42u, .drop_mode = GRAN_DROP_STAGED, .solver = GRAN_SOLVER_MLA,
            .body_count = n, .enable_render = false, .quiet = true,
        };
        GranGpuSim sim = {0};
        CHECK(gran_gpu_sim_init_ex(&s_vk, &sim, &cfg) == 0);
        GranBenchResult res = {0};
        CHECK(gran_gpu_sim_bench_run(&sim, 1u, 1u, false, false, &res) == 0);
        const GranDeepSeekUniformsGpu *u = (const GranDeepSeekUniformsGpu *)sim.uniforms_buf.map;
        CHECK(u != nullptr);
        if (u != nullptr) {
            if (i == 0) mp_1024 = u->max_pairs;
            else        mp_1025 = u->max_pairs;
        }
        gran_gpu_sim_shutdown(&sim);
    }
    printf("[Test-MaxPairs] N=1024 cap=%u -> N=1025 cap=%u\n", mp_1024, mp_1025);
    CHECK(mp_1025 >= mp_1024 && mp_1024 > 0u);

    // Part B: 40-substep dense lattice beds at N=1025 and N=4096 with vibrate=true -> 0 dropped pairs
    GranShapeSpecGpu specs[GRAN_SHAPE_COUNT];
    gran_fill_all_shapes(42u, specs);

    static const uint32_t k_dense_n[2] = { 1025u, 4096u };
    for (int ni = 0; ni < 2; ++ni) {
        uint32_t n = k_dense_n[ni];
        uint32_t coarse_n = 0u, sand_n = 0u;
        gran_split_body_counts(n, &coarse_n, &sand_n);

        GranBodyGpu *bed = calloc(n, sizeof(GranBodyGpu));
        CHECK(bed != nullptr);
        if (bed == nullptr) continue;

        float r_scale = cbrtf((float)GRAN_BODY_COUNT / (float)n);
        float r_c = 0.019f * r_scale;
        float r_s = 0.0072f * r_scale;
        float sp_c = 1.55f * r_c;
        float sp_s = 1.55f * r_s;
        uint32_t nx_c = (uint32_t)floorf(0.184f / sp_c);
        if (nx_c < 2u) nx_c = 2u;
        uint32_t nx_s = (uint32_t)floorf(0.184f / sp_s);
        if (nx_s < 4u) nx_s = 4u;

        float max_cy = r_c * 0.75f;
        for (uint32_t i = 0u; i < coarse_n; ++i) {
            uint32_t ix = i % nx_c;
            uint32_t iz = (i / nx_c) % nx_c;
            uint32_t iy = i / (nx_c * nx_c);
            float ox = -0.5f * (float)(nx_c - 1u) * sp_c;
            float oz = -0.5f * (float)(nx_c - 1u) * sp_c;
            float py = (r_c * 0.75f) + (float)iy * sp_c;
            if (py > max_cy) max_cy = py;
            uint32_t sid = i % (GRAN_ARCH_COARSE_COUNT * GRAN_VARIANTS_PER_ARCH);

            bed[i].pos[0]   = ox + (float)ix * sp_c;
            bed[i].pos[1]   = py;
            bed[i].pos[2]   = oz + (float)iz * sp_c;
            bed[i].radius   = r_c;
            bed[i].quat[3]  = 1.0f;
            bed[i].vel[1]   = -0.10f;
            bed[i].inv_mass = 1.0f / fmaxf(specs[sid].density * 2.0f * r_c * r_c * r_c, 1.0e-5f);
            bed[i].shape_id = sid;
            bed[i].arch_id  = specs[sid].arch_id;
            bed[i].is_sand  = 0u;
        }
        float y_s0 = max_cy + (r_c + r_s) * 0.75f;
        for (uint32_t k = 0u; k < sand_n; ++k) {
            uint32_t i  = coarse_n + k;
            uint32_t ix = k % nx_s;
            uint32_t iz = (k / nx_s) % nx_s;
            uint32_t iy = k / (nx_s * nx_s);
            float ox = -0.5f * (float)(nx_s - 1u) * sp_s;
            float oz = -0.5f * (float)(nx_s - 1u) * sp_s;
            uint32_t sid = (GRAN_ARCH_COARSE_COUNT * GRAN_VARIANTS_PER_ARCH) +
                           (k % (GRAN_ARCH_SAND_COUNT * GRAN_VARIANTS_PER_ARCH));

            bed[i].pos[0]   = ox + (float)ix * sp_s;
            bed[i].pos[1]   = y_s0 + (float)iy * sp_s;
            bed[i].pos[2]   = oz + (float)iz * sp_s;
            bed[i].radius   = r_s;
            bed[i].quat[3]  = 1.0f;
            bed[i].vel[1]   = -0.10f;
            bed[i].inv_mass = 1.0f / fmaxf(specs[sid].density * 2.0f * r_s * r_s * r_s, 1.0e-5f);
            bed[i].shape_id = sid;
            bed[i].arch_id  = specs[sid].arch_id;
            bed[i].is_sand  = 1u;
        }

        GranSimInitCfg cfg = {
            .master_seed = 42u, .drop_mode = GRAN_DROP_STAGED, .solver = GRAN_SOLVER_MLA,
            .body_count = n, .enable_render = false, .quiet = true,
        };
        GranGpuSim sim = {0};
        CHECK(gran_gpu_sim_init_ex(&s_vk, &sim, &cfg) == 0);
        GranBenchResult tmp = {0};
        sim.dirty_shapes = true;
        CHECK(gran_gpu_sim_bench_run(&sim, 1u, 1u, false, false, &tmp) == 0);
        CHECK(gran_gpu_sim_write_bodies(&sim, bed) == 0);

        GranBenchResult res = {0};
        CHECK(gran_gpu_sim_bench_run(&sim, 40u, 1u, true, false, &res) == 0);

        printf("[Test-DenseBed] N=%u total_pairs=%llu max_pairs_cap=%u overflow=%llu dropped=%llu contacts=%llu mom_res=%.3e vram=%llu\n",
               n, (unsigned long long)res.total_pairs, res.max_pairs_cap,
               (unsigned long long)res.overflow_pairs, (unsigned long long)res.dropped_pairs,
               (unsigned long long)res.contact_count, res.momentum_residual,
               (unsigned long long)res.vram_bytes);

        CHECK(res.dropped_pairs == 0u);
        CHECK(res.contact_count > 0u);
        CHECK(res.momentum_residual < 1.0e-3);
        CHECK(res.vram_bytes <= 268435456ull);

        free(bed);
        gran_gpu_sim_shutdown(&sim);
    }
}

int main(void) {
    if (vulkan_context_init(&s_vk) != VULKAN_SUCCESS || bda_system_init(&s_vk) != 0) {
        fprintf(stderr, "test_granbox_deepseek: Vulkan init failed\n");
        return 1;
    }

    test_deepseek_abi_and_alignment();
    test_scaled_init_and_spatial_hash();
    test_dsa_dem_fidelity_and_recall();
    test_mla_shape_decoupled_se3_and_vram();
    test_nsa_dem_3branch_fidelity();
    test_newton_third_law_zero_g_conservation();
    test_zero_g_dense_cluster_over16_neighbors();
    test_max_bodies_65536_collision();
    test_gpu_querypool_speedup_and_scaling();
    test_boundary_and_invalid_inputs();
    test_ablation_failure_hooks();
    test_mla_bounding_ellipsoid_and_sid33_collision();
    test_mla_settled_max_pairs_zero_truncation();

    vulkan_context_shutdown(&s_vk);

    if (s_fails == 0) {
        printf("test_granbox_deepseek: ALL 13 DeepSeek DEM test groups passed!\n");
        return 0;
    }
    fprintf(stderr, "test_granbox_deepseek: %d check(s) failed\n", s_fails);
    return 1;
}
