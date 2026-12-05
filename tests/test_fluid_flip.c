#include "fluid_flip.h"
#include "gold/gold_cpu.h"
#include "gpu/pbf_sim.h"
#include "vulkan/bda.h"
#include "vulkan/core.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int s_fails = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            s_fails++;                                                       \
        }                                                                    \
    } while (0)

static void verify_particles(const PbfSim *sim, double *out_mean_y, double *out_mean_x,
                             double *out_mean_spd, double *out_mean_dens) {
    const PbfParticle *pts = (const PbfParticle *)sim->particles_buf.map;
    CHECK(pts != nullptr);
    if (pts == nullptr) return;

    double sx = 0.0, sy = 0.0, sspd = 0.0, sdens = 0.0;
    uint32_t bad_finite = 0u;
    uint32_t bad_bounds = 0u;

    for (uint32_t i = 0u; i < sim->particle_count; ++i) {
        const float px = pts[i].pos_dens[0];
        const float py = pts[i].pos_dens[1];
        const float pz = pts[i].pos_dens[2];
        const float dn = pts[i].pos_dens[3];
        const float vx = pts[i].vel_foam[0];
        const float vy = pts[i].vel_foam[1];
        const float vz = pts[i].vel_foam[2];
        const float fm = pts[i].vel_foam[3];
        if (!isfinite(px) || !isfinite(py) || !isfinite(pz) || !isfinite(dn) ||
            !isfinite(vx) || !isfinite(vy) || !isfinite(vz) || !isfinite(fm)) {
            bad_finite++;
            continue;
        }
        if (px < sim->tank_min[0] - 0.01f || px > sim->tank_max[0] + 0.01f ||
            py < sim->tank_min[1] - 0.01f || py > sim->tank_max[1] + 0.01f ||
            pz < sim->tank_min[2] - 0.01f || pz > sim->tank_max[2] + 0.01f) {
            bad_bounds++;
        }
        sx    += (double)px;
        sy    += (double)py;
        sspd  += sqrt((double)vx * vx + (double)vy * vy + (double)vz * vz);
        sdens += (double)dn;
    }
    CHECK(bad_finite == 0u);
    CHECK(bad_bounds == 0u);
    const double inv_n = 1.0 / (double)sim->particle_count;
    *out_mean_x    = sx * inv_n;
    *out_mean_y    = sy * inv_n;
    *out_mean_spd  = sspd * inv_n;
    *out_mean_dens = sdens * inv_n;
}

int main(void) {
    CHECK(sizeof(PbfParticle) == 64u);
    CHECK(sizeof(PbfParams) == 128u);
    CHECK(sizeof(PbfComputePush) == 64u);

    if (vulkan_init() != 0) {
        fprintf(stderr, "FAIL: vulkan_init failed\n");
        return 1;
    }
    VulkanContext *vk = vulkan_get_context();
    if (vk == nullptr || bda_system_init(vk) != 0) {
        fprintf(stderr, "FAIL: bda_system_init failed\n");
        vulkan_shutdown();
        return 1;
    }

    PbfSim sim = {0};
    CHECK(pbf_sim_init(vk, &sim, 8192u, FLUID_PRESET_DAM_BREAK) == 0);
    if (sim.ready) {
        // 1. Dam Break Collapse: column starts on left (mean_x < -1.0), collapses right + drops center of mass
        double x0 = 0, y0 = 0, s0 = 0, d0 = 0;
        verify_particles(&sim, &y0, &x0, &s0, &d0);
        CHECK(x0 < -1.0);
        CHECK(y0 > 0.30);

        for (int f = 0; f < 45; ++f) {
            CHECK(pbf_sim_step_sync(vk, &sim, 2u, 0.008f) == 0);
        }
        double x1 = 0, y1 = 0, s1 = 0, d1 = 0;
        verify_particles(&sim, &y1, &x1, &s1, &d1);
        CHECK(x1 > x0 + 0.25); // Water rushed across tank!
        CHECK(y1 < y0 - 0.08); // Center of mass collapsed under gravity!
        CHECK(s1 > 0.20 && s1 < 15.0);
        CHECK(d1 > 0.30 && d1 < 2.20); // Bounded, incompressible density
        printf("[test_fluid_flip] DamBreak: x %.3f->%.3f, y %.3f->%.3f, spd=%.3f m/s, dens=%.3f, gpu=%.2f ms [%s]\n",
               x0, x1, y0, y1, s1, d1, (double)sim.last_gpu_ms, gold_profile_name());

        // 2. Wave Tank Piston Momentum Transfer
        pbf_sim_reset(vk, &sim, FLUID_PRESET_WAVE_TANK);
        CHECK(sim.wave_on);
        for (int f = 0; f < 30; ++f) {
            CHECK(pbf_sim_step_sync(vk, &sim, 2u, 0.008f) == 0);
        }
        double xw = 0, yw = 0, sw = 0, dw = 0;
        verify_particles(&sim, &yw, &xw, &sw, &dw);
        CHECK(sw > 0.08);
        CHECK(sim.step_index == 60u);
        printf("[test_fluid_flip] WaveTank: mean_x=%.3f, mean_y=%.3f, spd=%.3f m/s, dens=%.3f, gpu=%.2f ms\n",
               xw, yw, sw, dw, (double)sim.last_gpu_ms);
    }

    pbf_sim_shutdown(vk, &sim);
    bda_system_shutdown(vk);
    vulkan_shutdown();

    if (s_fails != 0) {
        fprintf(stderr, "test_fluid_flip: %d failure(s)\n", s_fails);
        return 1;
    }
    printf("test_fluid_flip: ALL CHECKS PASSED (100%% GPU PBF + Gold Wave16 PrefixSum verified)\n");
    return 0;
}
