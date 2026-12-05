#include "concrete_rve.h"
#include "sim/rve_exact.h"
#include "sim/rve_export.h"
#include "sim/rve_gpu.h"
#include "sim/rve_meso.h"
#include "vulkan/bda.h"
#include "vulkan/core.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void test_abi_and_alignment(void) {
    assert(sizeof(RveBinderParams)     == 32u);
    assert(sizeof(RveAdhesionParams)   == 32u);
    assert(sizeof(RveBoxConfig)        == 112u);
    assert(sizeof(RveSpec)             == 192u);
    assert(sizeof(RveGrainKinematics)  == 80u);
    assert(sizeof(RveGroundTruthFrame) == 256u);
    assert(sizeof(RveEngramSample)     == 192u);
    assert(sizeof(RveExportHeader)     == 64u);

    assert(sizeof(RveGranShapeSpecGpu) % 16u == 0u);
    assert(sizeof(RveGranRecipeGpu)    % 16u == 0u);
    assert(sizeof(RveGranHullGpu)      % 16u == 0u);
    assert(sizeof(RveGranMeshVertGpu)  % 16u == 0u);
    assert(sizeof(RveBoxMatGpu)        % 16u == 0u);
    assert(sizeof(RveNodeGpu)          % 16u == 0u);
    assert(sizeof(RveFieldGpu)         % 16u == 0u);
    assert(sizeof(RveGrainAnchorGpu)   % 16u == 0u);
    assert(sizeof(RveItzBondGpu)       % 16u == 0u);
    assert(sizeof(RveGrainGpu)         % 16u == 0u);
    assert(sizeof(RveSimStateGpu)      % 16u == 0u);
    assert(sizeof(RveBoxMetaGpu)       % 16u == 0u);
    assert(sizeof(RveUniformsGpu)      % 16u == 0u);
    printf("  [PASS] ABI struct sizes & 16-byte alignment verified\n");
}

static void test_mesostructure_invariants(uint32_t nx, uint32_t ny, uint32_t nz, const char *label) {
    RveSpec spec;
    rve_default_spec(RVE_BINDER_STANDARD, RVE_ADHESION_STANDARD, RVE_ADHESION_STANDARD,
                     RVE_LOAD_UNIAXIAL_COMP, &spec);
    RveGridConfig gcfg;
    rve_default_grid(nx, ny, nz, &spec, 1u, &gcfg);

    RveMesostructure meso = {0};
    assert(rve_meso_build(&gcfg, &meso) == 0);
    assert(meso.box_count == nx * ny * nz);
    assert(meso.grain_count == meso.box_count * (1u + spec.box.sand_count));
    assert(meso.active_node_count > 0u);
    assert(meso.itz_count > 0u);
    assert(meso.cell_size_m <= 2.0f * meso.spacing_m + 1.0e-6f);

    // Verify zero spatial grid cell overflow at rest
    uint32_t tot_cells = meso.grid_cx * meso.grid_cy * meso.grid_cz;
    uint32_t *cell_cnt = calloc(tot_cells, sizeof(uint32_t));
    assert(cell_cnt != nullptr);
    float hx = 0.5f * (float)meso.nx * meso.box_size_m;
    float hz = 0.5f * (float)meso.nz * meso.box_size_m;
    float inv_c = 1.0f / meso.cell_size_m;
    for (uint32_t i = 0u; i < meso.node_count; ++i) {
        if (meso.nodes[i].node_type != RVE_NODE_BINDER) continue;
        int cx = (int)floorf((meso.nodes[i].pos[0] + hx) * inv_c) + 1;
        int cy = (int)floorf(meso.nodes[i].pos[1] * inv_c) + 1;
        int cz = (int)floorf((meso.nodes[i].pos[2] + hz) * inv_c) + 1;
        if (cx < 0) { cx = 0; } else if (cx >= (int)meso.grid_cx) { cx = (int)meso.grid_cx - 1; }
        if (cy < 0) { cy = 0; } else if (cy >= (int)meso.grid_cy) { cy = (int)meso.grid_cy - 1; }
        if (cz < 0) { cz = 0; } else if (cz >= (int)meso.grid_cz) { cz = (int)meso.grid_cz - 1; }
        uint32_t cidx = (uint32_t)cx + meso.grid_cx * ((uint32_t)cz + meso.grid_cz * (uint32_t)cy);
        cell_cnt[cidx]++;
    }
    uint32_t max_occ = 0u, overflow_cells = 0u;
    for (uint32_t c = 0u; c < tot_cells; ++c) {
        if (cell_cnt[c] > max_occ) max_occ = cell_cnt[c];
        if (cell_cnt[c] > RVE_CELL_CAP) overflow_cells++;
    }
    free(cell_cnt);
    assert(overflow_cells == 0u && max_occ <= RVE_CELL_CAP);

    for (uint32_t g = 0u; g < meso.grain_count; ++g) {
        assert(meso.recipes[g].norm_info[2] > 0.60f && meso.recipes[g].norm_info[2] < 14.0f);
        assert(meso.recipes[g].norm_info[3] > 0.25f && meso.recipes[g].norm_info[3] <= 1.0f);
        assert(meso.grains[g].itz_cnt > 0u);
    }

    for (uint32_t i = 0u; i < meso.node_count; ++i) {
        if (meso.nodes[i].node_type != RVE_NODE_BINDER) continue;
        for (uint32_t g = 0u; g < meso.grain_count; ++g) {
            const RveGrainGpu *gr = &meso.grains[g];
            float dx = meso.nodes[i].rest_pos[0] - gr->pos[0];
            float dy = meso.nodes[i].rest_pos[1] - gr->pos[1];
            float dz = meso.nodes[i].rest_pos[2] - gr->pos[2];
            if (dx*dx + dy*dy + dz*dz > gr->radius * gr->radius * 1.04f) continue;

            const float *q = gr->quat;
            float qc[4] = { -q[0], -q[1], -q[2], q[3] };
            float rel[3] = { dx, dy, dz };
            float t[3] = {
                2.0f*(qc[1]*rel[2] - qc[2]*rel[1]),
                2.0f*(qc[2]*rel[0] - qc[0]*rel[2]),
                2.0f*(qc[0]*rel[1] - qc[1]*rel[0]),
            };
            float loc[3] = {
                rel[0] + qc[3]*t[0] + (qc[1]*t[2] - qc[2]*t[1]),
                rel[1] + qc[3]*t[1] + (qc[2]*t[0] - qc[0]*t[2]),
                rel[2] + qc[3]*t[2] + (qc[0]*t[1] - qc[1]*t[0]),
            };
            float pu[3] = { loc[0]/gr->radius, loc[1]/gr->radius, loc[2]/gr->radius };
            float sd = 1.0f, nl[3];
            rve_cpu_eval_sdf_unit(&meso.specs[gr->shape_id], &meso.recipes[gr->shape_id], pu, &sd, nl);
            assert(sd >= 0.0f);
        }
    }

    uint32_t asym = 0u;
    for (uint32_t i = 0u; i < meso.node_count; ++i) {
        for (uint32_t k = 0u; k < meso.nodes[i].bond_count; ++k) {
            uint32_t j = meso.bonds[(size_t)i * RVE_MAX_BINDER_NBRS + k].nbr_idx;
            bool found = false;
            for (uint32_t m = 0u; m < meso.nodes[j].bond_count; ++m) {
                if (meso.bonds[(size_t)j * RVE_MAX_BINDER_NBRS + m].nbr_idx == i) {
                    found = true;
                    break;
                }
            }
            if (!found) asym++;
        }
    }
    assert(asym == 0u);

    rve_meso_free(&meso);
    printf("  [PASS] %s mesostructure: max_cell=%u/%u (0 overflow), 0 nodes inside grains, 0 asymmetric bonds\n",
           label, max_occ, RVE_CELL_CAP);
}

static void test_grain_volume_and_sphericity(void) {
    uint32_t rng = 0xCAFEBABEu;
    RveSpec sp;
    rve_default_spec(RVE_BINDER_STANDARD, RVE_ADHESION_STANDARD, RVE_ADHESION_STANDARD, RVE_LOAD_UNIAXIAL_COMP, &sp);
    RveGridConfig gc;
    rve_default_grid(1u, 1u, 1u, &sp, 0u, &gc);

    float min_ratio = 10.0f, max_ratio = 0.0f;
    float sph_mica = 1.0f, sph_shell = 1.0f;
    for (uint32_t a = 0u; a < 20u; ++a) {
        if (a < 10u) {
            gc.base_spec.box.stone_arch_id  = a;
            gc.base_spec.box.sand_arch_base = 0u;
        } else {
            gc.base_spec.box.stone_arch_id  = 0u;
            gc.base_spec.box.sand_arch_base = a - 10u;
        }
        RveMesostructure m = {0};
        assert(rve_meso_build(&gc, &m) == 0);
        uint32_t gi = (a < 10u) ? 0u : 1u;
        const RveGranShapeSpecGpu *spec = &m.specs[gi];
        const RveGranRecipeGpu    *rc   = &m.recipes[gi];

        uint32_t hits = 0u;
        const uint32_t N = 200000u;
        for (uint32_t i = 0u; i < N; ++i) {
            float p[3];
            for (int c = 0; c < 3; ++c) {
                rng = rng * 747796405u + 2891336453u;
                uint32_t w = ((rng >> ((rng >> 28u) + 4u)) ^ rng) * 277803737u;
                p[c] = 2.0f * ((float)(((w >> 22u) ^ w) & 0x00FFFFFFu) / 16777216.0f) - 1.0f;
            }
            float sd = 1.0f, nl[3];
            rve_cpu_eval_sdf_unit(spec, rc, p, &sd, nl);
            if (sd < 0.0f) hits++;
        }
        float mc_vol = 8.0f * ((float)hits / (float)N);
        float ratio  = rc->norm_info[1] / fmaxf(mc_vol, 1.0e-4f);
        if (ratio < min_ratio) min_ratio = ratio;
        if (ratio > max_ratio) max_ratio = ratio;
        assert(ratio > 0.90f && ratio < 1.10f);
        if (a == 15u) { sph_mica  = rc->norm_info[3]; assert(sph_mica  < 0.75f && rc->norm_info[1] < 0.70f); }
        if (a == 17u) { sph_shell = rc->norm_info[3]; assert(sph_shell < 0.75f && rc->norm_info[1] < 0.70f); }
        rve_meso_free(&m);
    }
    printf("  [PASS] Polyhedral divergence volume (arch 0..19 MC ratio [%.3f..%.3f]) & platy sphericity (Mica=%.3f, Shell=%.3f < 0.75)\n",
           min_ratio, max_ratio, sph_mica, sph_shell);
}

static void verify_gpu_n3l_and_grid_ov(VulkanContext *vk, RveGpuSim *sim, bool check_n3l,
                                       uint32_t *out_max_occ, double *out_gpu_df) {
    RveGrainGpu *g_before = malloc(sim->meso.grain_count * sizeof(RveGrainGpu));
    assert(g_before != nullptr);
    memcpy(g_before, sim->grains_buf[sim->active_grain_buf].map, sim->meso.grain_count * sizeof(RveGrainGpu));

    uint32_t tot_cells = sim->meso.grid_cx * sim->meso.grid_cy * sim->meso.grid_cz;
    DaBuffer grid_cnt_host = {0};
    assert(da_buffer_create(vk, tot_cells * sizeof(uint32_t), VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &grid_cnt_host) == 0);

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = vk->cmd_pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1u,
    };
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    assert(vkAllocateCommandBuffers(vk->device, &cbai, &cmd) == VK_SUCCESS);
    assert(vkCreateFence(vk->device, &fci, nullptr, &fence) == VK_SUCCESS);
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkBeginCommandBuffer(cmd, &bi);
    rve_gpu_sim_record(sim, cmd, 1u, VK_NULL_HANDLE, 0u);
    VkBufferCopy cp = { .srcOffset = sim->grid_cnt_buf.offset, .dstOffset = grid_cnt_host.offset, .size = tot_cells * sizeof(uint32_t) };
    vkCmdCopyBuffer(cmd, sim->grid_cnt_buf.buffer, grid_cnt_host.buffer, 1u, &cp);
    VkMemoryBarrier2 to_host = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
        .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
    };
    VkDependencyInfo dep = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1u, .pMemoryBarriers = &to_host };
    vkCmdPipelineBarrier2(cmd, &dep);
    vkEndCommandBuffer(cmd);
    VkCommandBufferSubmitInfo cbsi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cmd };
    VkSubmitInfo2 si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 1u, .pCommandBufferInfos = &cbsi };
    assert(vkQueueSubmit2(vk->queues.graphics_queue, 1u, &si, fence) == VK_SUCCESS);
    assert(vkWaitForFences(vk->device, 1u, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS);

    const uint32_t *gcnt = (const uint32_t *)grid_cnt_host.map;
    uint32_t gpu_ov = 0u, gpu_max_occ = 0u;
    for (uint32_t c = 0u; c < tot_cells; ++c) {
        if (gcnt[c] > gpu_max_occ) gpu_max_occ = gcnt[c];
        if (gcnt[c] > RVE_CELL_CAP) gpu_ov++;
    }
    assert(gpu_ov == 0u && gpu_max_occ <= RVE_CELL_CAP);

    const RveNodeGpu *nodes = (const RveNodeGpu *)sim->nodes_buf.map;
    const RveFieldGpu *fields = (const RveFieldGpu *)sim->fields_buf.map;
    const RveGrainGpu *g_after = (const RveGrainGpu *)sim->grains_buf[sim->active_grain_buf].map;
    double sum_f[3] = {0}, sum_gf[3] = {0};
    for (uint32_t i = 0u; i < sim->meso.node_count; ++i) {
        if (nodes[i].node_type != RVE_NODE_BINDER) continue;
        sum_f[0] += fields[i].force[0]; sum_f[1] += fields[i].force[1]; sum_f[2] += fields[i].force[2];
    }
    float dt_deb = sim->uniforms_cpu.dt_s;
    for (uint32_t g = 0u; g < sim->meso.grain_count; ++g) {
        float mg = 1.0f / g_before[g].inv_mass;
        sum_gf[0] += mg * (g_after[g].vel[0] - g_before[g].vel[0]) / dt_deb;
        sum_gf[1] += mg * (g_after[g].vel[1] - g_before[g].vel[1]) / dt_deb;
        sum_gf[2] += mg * (g_after[g].vel[2] - g_before[g].vel[2]) / dt_deb;
    }
    double gpu_df = sqrt((sum_f[0]+sum_gf[0])*(sum_f[0]+sum_gf[0]) +
                         (sum_f[1]+sum_gf[1])*(sum_f[1]+sum_gf[1]) +
                         (sum_f[2]+sum_gf[2])*(sum_f[2]+sum_gf[2]));
    if (check_n3l) {
        assert(gpu_df < 1.0);
    }
    if (out_max_occ) *out_max_occ = gpu_max_occ;
    if (out_gpu_df)  *out_gpu_df  = gpu_df;
    da_buffer_destroy(vk, &grid_cnt_host);
    vkDestroyFence(vk->device, fence, nullptr);
    vkFreeCommandBuffers(vk->device, vk->cmd_pool, 1u, &cmd);
    free(g_before);
}

static void assert_scalar_parity(float cpu_v, float gpu_v, float floor_v) {
    float rel = fabsf(cpu_v - gpu_v) / fmaxf(fabsf(cpu_v), floor_v);
    assert(rel < 0.01f);
}

static void test_newton_third_law_and_cpu_gpu_parity(VulkanContext *vk, RveGpuSim *sim) {
    // A. Internal Newton's 3rd Law balance check on CPU reference solver (elastic regime)
    RveSpec spec_el;
    rve_default_spec(RVE_BINDER_STANDARD, RVE_ADHESION_STANDARD, RVE_ADHESION_STANDARD,
                     RVE_LOAD_UNIAXIAL_COMP, &spec_el);
    spec_el.target_strain = 0.0004f;
    spec_el.total_steps = 40u;
    RveGridConfig gcfg_el;
    rve_default_grid(1u, 1u, 1u, &spec_el, 0u, &gcfg_el);

    RveExactSolver cpu = {0};
    assert(rve_exact_init(&gcfg_el, &cpu) == 0);
    for (uint32_t s = 0u; s < 10u; ++s) rve_exact_step(&cpu);
    float nf[3], nt[3];
    rve_exact_measure_internal_balance(&cpu, nf, nt);
    float f_err = sqrtf(nf[0]*nf[0] + nf[1]*nf[1] + nf[2]*nf[2]);
    float t_err = sqrtf(nt[0]*nt[0] + nt[1]*nt[1] + nt[2]*nt[2]);
    assert(f_err < 1.0e-3f);
    assert(t_err < 1.0e-4f);
    rve_exact_free(&cpu);

    // B. GPU Spatial Grid Zero-Overflow & GPU Newton's 3rd Law under Heavy Debonded Compression
    RveSpec sp_deb;
    rve_default_spec(RVE_BINDER_WEAK, RVE_ADHESION_WEAK, RVE_ADHESION_WEAK, RVE_LOAD_UNIAXIAL_COMP, &sp_deb);
    rve_fill_adhesion_params(0.05f, 0.05f, &sp_deb.box.binder, &sp_deb.box.adhesion);
    sp_deb.target_strain = 0.012f;
    sp_deb.total_steps = 120u;
    RveGridConfig gc_deb;
    rve_default_grid(1u, 1u, 1u, &sp_deb, 0u, &gc_deb);

    RveHeadlessResult r_deb = {0};
    assert(rve_gpu_run_headless_reuse(sim, &gc_deb, 119u, 119u, &r_deb) == 0);
    uint32_t gpu_max_occ = 0u;
    double gpu_df = 0.0;
    verify_gpu_n3l_and_grid_ov(vk, sim, true, &gpu_max_occ, &gpu_df);
    rve_headless_result_free(&r_deb);

    // C. GPU vs CPU Parity across ALL 4 load modes (stress, strain, c_eff_voigt21, platen stress, fabric, 6-DOF omega, Engram)
    const RveLoadMode modes[4] = {
        RVE_LOAD_UNIAXIAL_COMP, RVE_LOAD_TRIAXIAL, RVE_LOAD_DIRECT_SHEAR, RVE_LOAD_HYDROSTATIC
    };
    float uni_syy_cpu = 0.0f, uni_syy_gpu = 0.0f, uni_rel = 0.0f;
    for (int m = 0; m < 4; ++m) {
        RveSpec spec;
        rve_default_spec(RVE_BINDER_STANDARD, RVE_ADHESION_STANDARD, RVE_ADHESION_STANDARD, modes[m], &spec);
        spec.target_strain = 0.006f;
        spec.total_steps = 80u;
        RveGridConfig gcfg;
        rve_default_grid(1u, 1u, 1u, &spec, 0u, &gcfg);

        assert(rve_exact_init(&gcfg, &cpu) == 0);
        for (uint32_t s = 0u; s < 80u; ++s) rve_exact_step(&cpu);
        RveGroundTruthFrame f_cpu; rve_exact_extract_frame(&cpu, UINT32_MAX, &f_cpu);
        RveEngramSample e_cpu; rve_exact_extract_engram(&cpu, 0u, &e_cpu);
        RveGrainKinematics k_cpu[16]; rve_exact_extract_kinematics(&cpu, k_cpu);

        RveHeadlessResult gpu_res = {0};
        assert(rve_gpu_run_headless_reuse(sim, &gcfg, 80u, 16u, &gpu_res) == 0);
        RveGroundTruthFrame f_gpu = gpu_res.frames[gpu_res.frame_count - 1u];
        RveEngramSample e_gpu = gpu_res.engrams[0];

        float s_cpu = (modes[m] == RVE_LOAD_DIRECT_SHEAR) ? f_cpu.stress_voigt[3] : f_cpu.stress_voigt[1];
        float s_gpu = (modes[m] == RVE_LOAD_DIRECT_SHEAR) ? f_gpu.stress_voigt[3] : f_gpu.stress_voigt[1];
        float rel_s = fabsf(s_cpu - s_gpu) / fmaxf(fabsf(s_cpu), 1.0e4f);
        assert(isfinite(s_gpu) && rel_s < 0.01f);
        for (int k = 0; k < 6; ++k) {
            assert(fabsf(f_cpu.strain_voigt[k] - f_gpu.strain_voigt[k]) < 1.0e-5f);
            float fa_rel = fabsf(f_cpu.fabric_voigt[k] - f_gpu.fabric_voigt[k]) / fmaxf(fabsf(f_cpu.fabric_voigt[k]), 0.05f);
            assert(fa_rel < 0.02f);
        }
        assert(fabsf(f_cpu.volumetric_theta - f_gpu.volumetric_theta) < 1.0e-4f);

        assert(f_cpu.c_eff_voigt21[0] > 1.0e9f);
        for (int k = 0; k < 21; ++k) {
            float rel_c = fabsf(f_cpu.c_eff_voigt21[k] - f_gpu.c_eff_voigt21[k]) / fmaxf(fabsf(f_gpu.c_eff_voigt21[k]), 1.0f);
            assert(rel_c < 0.01f);
        }

        // Strict top_platen_stress_pa parity & positive compressive reaction (> 5 MPa in uniaxial/triaxial)
        if (modes[m] == RVE_LOAD_UNIAXIAL_COMP || modes[m] == RVE_LOAD_TRIAXIAL) {
            assert(f_cpu.top_platen_stress_pa > 5.0e6f && f_gpu.top_platen_stress_pa > 5.0e6f);
        } else {
            assert(f_cpu.top_platen_stress_pa > 1.0e5f && f_gpu.top_platen_stress_pa > 1.0e5f);
        }
        float rel_pt = fabsf(f_cpu.top_platen_stress_pa - f_gpu.top_platen_stress_pa) / f_cpu.top_platen_stress_pa;
        assert(rel_pt < 0.01f);

        if (f_cpu.bot_anvil_stress_pa > 1.0e5f) {
            float rel_bot = fabsf(f_cpu.bot_anvil_stress_pa - f_gpu.bot_anvil_stress_pa) / f_cpu.bot_anvil_stress_pa;
            assert(rel_bot < 0.01f);
        }

        for (uint32_t g = 0u; g < gpu_res.grain_count; ++g) {
            float dw = 0.0f, wg = 0.0f;
            for (int c = 0; c < 3; ++c) {
                float d = k_cpu[g].omega[c] - gpu_res.kinematics[g].omega[c];
                dw += d * d;
                wg += gpu_res.kinematics[g].omega[c] * gpu_res.kinematics[g].omega[c];
            }
            assert(sqrtf(dw) < 5.0f && sqrtf(wg) < 599.0f);
        }

        assert(e_cpu.c_eff_diag[0] > 1.0e9f && fabsf(e_cpu.c_eff_diag[0] - e_gpu.c_eff_diag[0]) / e_gpu.c_eff_diag[0] < 0.01f);
        assert(fabsf(e_cpu.c_eff_off[0] - e_gpu.c_eff_off[0]) / fmaxf(fabsf(e_gpu.c_eff_off[0]), 1.0f) < 0.01f);
        assert(fabsf(e_cpu.strain_rate_norm - e_gpu.strain_rate_norm) / fmaxf(e_gpu.strain_rate_norm, 1.0f) < 0.01f);
        assert(fabsf(e_cpu.debond_onset_strain - e_gpu.debond_onset_strain) < 1.0e-5f);

        if (m == 0) { uni_syy_cpu = s_cpu; uni_syy_gpu = s_gpu; uni_rel = rel_s; }
        rve_headless_result_free(&gpu_res);
        rve_exact_free(&cpu);
    }

    // D. export_stride = 15 debond_onset_strain parity + severe debonding bstr=1 (0.045/600 & 0.070/800, sand=8) unclamped omega + N3L + grid_ov
    {
        RveSpec sp_on;
        rve_default_spec(RVE_BINDER_WEAK, RVE_ADHESION_WEAK, RVE_ADHESION_WEAK, RVE_LOAD_UNIAXIAL_COMP, &sp_on);
        rve_fill_adhesion_params(0.15f, 0.15f, &sp_on.box.binder, &sp_on.box.adhesion);
        sp_on.target_strain = 0.0080f;
        sp_on.total_steps = 120u;
        RveGridConfig gc_on;
        rve_default_grid(1u, 1u, 1u, &sp_on, 0u, &gc_on);

        assert(rve_exact_init(&gc_on, &cpu) == 0);
        for (uint32_t s = 0u; s < 120u; ++s) rve_exact_step(&cpu);
        RveEngramSample e_cpu; rve_exact_extract_engram(&cpu, 0u, &e_cpu);
        RveHeadlessResult gr_on = {0};
        assert(rve_gpu_run_headless_reuse(sim, &gc_on, 120u, 15u, &gr_on) == 0);
        assert(gr_on.frame_count == 8u);
        RveEngramSample e_gpu = gr_on.engrams[0];
        assert(e_cpu.debond_onset_strain > 5.0e-4f);
        float rel_on = fabsf(e_cpu.debond_onset_strain - e_gpu.debond_onset_strain) / e_cpu.debond_onset_strain;
        assert(rel_on < 0.01f);
        rve_headless_result_free(&gr_on);
        rve_exact_free(&cpu);

        const float    sev_strains[2] = { 0.045f, 0.070f };
        const uint32_t sev_steps[2]   = { 600u, 800u };
        const uint32_t sev_frames[2]  = { 6u, 8u };
        for (int cs = 0; cs < 2; ++cs) {
            RveSpec sp_sev;
            rve_default_spec(RVE_BINDER_STANDARD, RVE_ADHESION_WEAK, RVE_ADHESION_WEAK, RVE_LOAD_UNIAXIAL_COMP, &sp_sev);
            sp_sev.box.sand_count = 8u;
            rve_fill_adhesion_params(0.05f, 0.05f, &sp_sev.box.binder, &sp_sev.box.adhesion);
            sp_sev.target_strain = sev_strains[cs];
            sp_sev.total_steps   = sev_steps[cs];
            RveGridConfig gc_sev;
            rve_default_grid(1u, 1u, 1u, &sp_sev, 0u, &gc_sev);
            RveHeadlessResult gr_sev = {0};
            assert(rve_gpu_run_headless_reuse(sim, &gc_sev, sev_steps[cs], 100u, &gr_sev) == 0);
            assert(gr_sev.frame_count == sev_frames[cs]);
            assert(gr_sev.grain_count == 9u);
            for (uint32_t g = 0u; g < gr_sev.grain_count; ++g) {
                const float *w = gr_sev.kinematics[g].omega;
                assert(sqrtf(w[0]*w[0] + w[1]*w[1] + w[2]*w[2]) < 599.0f);
            }
            verify_gpu_n3l_and_grid_ov(vk, sim, true, nullptr, nullptr);
            rve_headless_result_free(&gr_sev);
        }
    }

    printf("  [PASS] Newton 3rd Law (CPU |dF|=%.2e N, GPU debond |dF|=%.4f N, max_occ=%u/%u) & 4-mode CPU/GPU parity (syy=%.3f vs %.3f MPa, rel=%.3f%%)\n",
           f_err, gpu_df, gpu_max_occ, RVE_CELL_CAP, uni_syy_cpu * 1e-6f, uni_syy_gpu * 1e-6f, uni_rel * 100.0f);
}

static void test_binder_strength_ordering_gpu(RveGpuSim *sim) {
    float peaks[3] = {0};
    const RveBinderStrength strs[3] = { RVE_BINDER_WEAK, RVE_BINDER_STANDARD, RVE_BINDER_POWERFUL };
    for (int k = 0; k < 3; ++k) {
        RveSpec spec;
        rve_default_spec(strs[k], RVE_ADHESION_STANDARD, RVE_ADHESION_STANDARD, RVE_LOAD_UNIAXIAL_COMP, &spec);
        spec.target_strain = 0.0040f;
        RveGridConfig gcfg;
        rve_default_grid(1u, 1u, 1u, &spec, 0u, &gcfg);

        RveHeadlessResult res = {0};
        assert(rve_gpu_run_headless_reuse(sim, &gcfg, 80u, 20u, &res) == 0);
        peaks[k] = res.peak_axial_stress_pa * 1.0e-6f;
        rve_headless_result_free(&res);
    }
    assert(peaks[2] > peaks[1] && peaks[1] > peaks[0]);
    printf("  [PASS] Binder strength ordering (GPU): Weak=%.2f < Std=%.2f < Powerful=%.2f MPa\n",
           peaks[0], peaks[1], peaks[2]);
}

static void test_adhesion_sand_vs_stone_gpu(RveGpuSim *sim) {
    RveSpec spec_a;
    rve_default_spec(RVE_BINDER_STANDARD, RVE_ADHESION_WEAK, RVE_ADHESION_STRONG, RVE_LOAD_UNIAXIAL_COMP, &spec_a);
    rve_fill_adhesion_params(0.15f, 0.98f, &spec_a.box.binder, &spec_a.box.adhesion);
    spec_a.target_strain = 0.0065f;
    RveGridConfig gcfg_a;
    rve_default_grid(1u, 1u, 1u, &spec_a, 0u, &gcfg_a);

    RveHeadlessResult res_a = {0};
    assert(rve_gpu_run_headless_reuse(sim, &gcfg_a, 90u, 90u, &res_a) == 0);
    float d_sa_a = res_a.frames[res_a.frame_count - 1u].itz_sand_crack_frac;
    float d_st_a = res_a.frames[res_a.frame_count - 1u].itz_stone_crack_frac;
    rve_headless_result_free(&res_a);

    RveSpec spec_b = spec_a;
    spec_b.box.adhesion_sand_preset  = RVE_ADHESION_STRONG;
    spec_b.box.adhesion_stone_preset = RVE_ADHESION_WEAK;
    rve_fill_adhesion_params(0.98f, 0.15f, &spec_b.box.binder, &spec_b.box.adhesion);
    RveGridConfig gcfg_b;
    rve_default_grid(1u, 1u, 1u, &spec_b, 0u, &gcfg_b);

    RveHeadlessResult res_b = {0};
    assert(rve_gpu_run_headless_reuse(sim, &gcfg_b, 90u, 90u, &res_b) == 0);
    float d_sa_b = res_b.frames[res_b.frame_count - 1u].itz_sand_crack_frac;
    float d_st_b = res_b.frames[res_b.frame_count - 1u].itz_stone_crack_frac;
    rve_headless_result_free(&res_b);

    assert(d_sa_a > d_st_a);
    assert(d_st_b > d_sa_b);
    printf("  [PASS] Independent Sand vs Stone adhesion: LowSand=(%.4f > %.4f) | LowStone=(%.4f > %.4f)\n",
           d_sa_a, d_st_a, d_st_b, d_sa_b);
}

static void test_triaxial_confinement_gpu(RveGpuSim *sim) {
    RveSpec sp0, sp15;
    rve_default_spec(RVE_BINDER_WEAK, RVE_ADHESION_STANDARD, RVE_ADHESION_STANDARD, RVE_LOAD_UNIAXIAL_COMP, &sp0);
    sp0.target_strain = 0.0055f;
    rve_default_spec(RVE_BINDER_WEAK, RVE_ADHESION_STANDARD, RVE_ADHESION_STANDARD, RVE_LOAD_TRIAXIAL, &sp15);
    sp15.confining_pressure_pa = 15.0e6f;
    sp15.target_strain = 0.0055f;

    RveGridConfig g0, g15;
    rve_default_grid(1u, 1u, 1u, &sp0, 0u, &g0);
    rve_default_grid(1u, 1u, 1u, &sp15, 0u, &g15);

    RveHeadlessResult r0 = {0}, r15 = {0};
    assert(rve_gpu_run_headless_reuse(sim, &g0,  90u, 30u, &r0)  == 0);
    assert(rve_gpu_run_headless_reuse(sim, &g15, 90u, 30u, &r15) == 0);

    float p0_mpa  = r0.peak_axial_stress_pa  * 1.0e-6f;
    float p15_mpa = r15.peak_axial_stress_pa * 1.0e-6f;
    assert(p15_mpa > p0_mpa);
    printf("  [PASS] Triaxial strengthening (GPU): Uniaxial=%.2f MPa < Confined(15 MPa)=%.2f MPa\n",
           p0_mpa, p15_mpa);
    rve_headless_result_free(&r0);
    rve_headless_result_free(&r15);
}

static void test_direct_shear_and_6dof_rotation_gpu(RveGpuSim *sim) {
    // Full {1, 5, 10, 20, 25} MPa Direct Shear Coulomb sweep on BOTH Weak (360 steps) and Standard (240 steps)
    const float sweep_p[5] = { 1.0e6f, 5.0e6f, 10.0e6f, 20.0e6f, 25.0e6f };
    float weak_tau[5] = {0}, std_tau[5] = {0};

    RveSpec sp_ref;
    rve_default_spec(RVE_BINDER_WEAK, RVE_ADHESION_STANDARD, RVE_ADHESION_STANDARD, RVE_LOAD_DIRECT_SHEAR, &sp_ref);
    sp_ref.target_strain = 0.0060f;
    RveGridConfig g_ref;
    rve_default_grid(1u, 1u, 1u, &sp_ref, 0u, &g_ref);
    RveMesostructure meso0 = {0};
    assert(rve_meso_build(&g_ref, &meso0) == 0);

    float max_omega = 0.0f, max_dq = 0.0f;
    for (int k = 0; k < 5; ++k) {
        RveSpec sp_w = sp_ref;
        sp_w.confining_pressure_pa = sweep_p[k];
        RveGridConfig g_w;
        rve_default_grid(1u, 1u, 1u, &sp_w, 0u, &g_w);
        RveHeadlessResult rw = {0};
        assert(rve_gpu_run_headless_reuse(sim, &g_w, 360u, 36u, &rw) == 0);
        weak_tau[k] = rw.peak_shear_stress_pa * 1.0e-6f;
        for (uint32_t g = 0u; g < rw.grain_count; ++g) {
            const RveGrainKinematics *gk = &rw.kinematics[g];
            float w = sqrtf(gk->omega[0]*gk->omega[0] + gk->omega[1]*gk->omega[1] + gk->omega[2]*gk->omega[2]);
            assert(w < 599.0f);
            if (k == 3) {
                if (w > max_omega) max_omega = w;
                float dq = 0.0f;
                for (int c = 0; c < 4; ++c) { float d = gk->quat[c] - meso0.grains[g].quat[c]; dq += d * d; }
                dq = sqrtf(dq);
                if (dq > max_dq) max_dq = dq;
            }
        }
        if (k == 3) assert(rw.frames[rw.frame_count - 1u].bot_anvil_stress_pa > 0.5e6f);
        rve_headless_result_free(&rw);
    }
    for (int k = 0; k < 4; ++k) assert(weak_tau[k] < weak_tau[k + 1]);
    assert(weak_tau[4] - weak_tau[0] > 1.5f);
    assert(max_omega > 1.0e-3f && max_omega < 599.0f && max_dq > 1.0e-5f);

    for (int k = 0; k < 5; ++k) {
        RveSpec sp_s;
        rve_default_spec(RVE_BINDER_STANDARD, RVE_ADHESION_STANDARD, RVE_ADHESION_STANDARD, RVE_LOAD_DIRECT_SHEAR, &sp_s);
        sp_s.confining_pressure_pa = sweep_p[k];
        sp_s.target_strain = 0.0060f;
        RveGridConfig g_s;
        rve_default_grid(1u, 1u, 1u, &sp_s, 0u, &g_s);
        RveHeadlessResult rs = {0};
        assert(rve_gpu_run_headless_reuse(sim, &g_s, 240u, 24u, &rs) == 0);
        std_tau[k] = rs.peak_shear_stress_pa * 1.0e-6f;
        for (uint32_t g = 0u; g < rs.grain_count; ++g) {
            float w = sqrtf(rs.kinematics[g].omega[0]*rs.kinematics[g].omega[0] +
                            rs.kinematics[g].omega[1]*rs.kinematics[g].omega[1] +
                            rs.kinematics[g].omega[2]*rs.kinematics[g].omega[2]);
            assert(w < 599.0f);
        }
        rve_headless_result_free(&rs);
    }
    for (int k = 0; k < 4; ++k) assert(std_tau[k] < std_tau[k + 1]);

    printf("  [PASS] Direct Shear Coulomb {1,5,10,20,25 MPa} (Weak: %.2f<%.2f<%.2f<%.2f<%.2f; Std: %.2f<%.2f<%.2f<%.2f<%.2f MPa) & 6-DOF (max|w|=%.2f rad/s, |dq|=%.2e)\n",
           weak_tau[0], weak_tau[1], weak_tau[2], weak_tau[3], weak_tau[4],
           std_tau[0], std_tau[1], std_tau[2], std_tau[3], std_tau[4], max_omega, max_dq);

    rve_meso_free(&meso0);
}

static void test_hydrostatic_bulk_bounds_gpu(RveGpuSim *sim) {
    RveSpec sp;
    rve_default_spec(RVE_BINDER_STANDARD, RVE_ADHESION_STRONG, RVE_ADHESION_STRONG, RVE_LOAD_HYDROSTATIC, &sp);
    sp.target_axial_stress_pa = 12.0e6f;
    RveGridConfig gcfg;
    rve_default_grid(1u, 1u, 1u, &sp, 0u, &gcfg);

    RveHeadlessResult res = {0};
    assert(rve_gpu_run_headless_reuse(sim, &gcfg, 90u, 90u, &res) == 0);
    const RveGroundTruthFrame *f = &res.frames[res.frame_count - 1u];

    assert(f->volumetric_theta < -1.0e-5f);
    float K_eff_gpa = (f->hydrostatic_p_pa / (-f->volumetric_theta)) * 1.0e-9f;
    assert(K_eff_gpa > 8.0f && K_eff_gpa < 40.0f);
    printf("  [PASS] Hydrostatic compression: p=%.2f MPa, theta=%.5f, K_eff=%.2f GPa (in Voigt-Reuss bounds)\n",
           f->hydrostatic_p_pa * 1e-6f, f->volumetric_theta, K_eff_gpa);
    rve_headless_result_free(&res);
}

static void verify_2x2x2_cpu_gpu_parity(RveGpuSim *sim, const RveGridConfig *gc,
                                       uint32_t steps, uint32_t stride,
                                       bool check_debond, RveHeadlessResult *out_res) {
    RveExactSolver cpu = {0};
    assert(rve_exact_init(gc, &cpu) == 0);
    for (uint32_t s = 0u; s < steps; ++s) rve_exact_step(&cpu);
    RveGroundTruthFrame fc = {0};
    rve_exact_extract_frame(&cpu, UINT32_MAX, &fc);
    RveGrainKinematics k_cpu[64] = {0};
    assert(cpu.meso.grain_count <= 64u);
    rve_exact_extract_kinematics(&cpu, k_cpu);

    RveHeadlessResult gr = {0};
    assert(rve_gpu_run_headless_reuse(sim, gc, steps, stride, &gr) == 0);
    assert(gr.box_count == 8u);
    assert(gr.grain_count == 56u);
    assert(gr.frame_count == steps / stride);
    const RveGroundTruthFrame fg = gr.frames[gr.frame_count - 1u];

    if (gc->base_spec.load_mode == RVE_LOAD_DIRECT_SHEAR) {
        assert_scalar_parity(fc.stress_voigt[3], fg.stress_voigt[3], 1.0e4f);
        assert(fc.top_platen_stress_pa > 1.0e5f && fg.top_platen_stress_pa > 1.0e5f);
    } else {
        assert_scalar_parity(fc.stress_voigt[1], fg.stress_voigt[1], 1.0e4f);
        assert(fc.top_platen_stress_pa > 5.0e6f && fg.top_platen_stress_pa > 5.0e6f);
    }
    assert_scalar_parity(fc.top_platen_stress_pa, fg.top_platen_stress_pa, 1.0e4f);

    float rel_anis = fabsf(fc.fabric_anisotropy - fg.fabric_anisotropy) / fmaxf(fc.fabric_anisotropy, 1.0e-4f);
    assert(rel_anis < 0.01f);
    for (int k = 0; k < 6; ++k) {
        float rel_fab = fabsf(fc.fabric_voigt[k] - fg.fabric_voigt[k]) / fmaxf(fabsf(fc.fabric_voigt[k]), 0.05f);
        assert(rel_fab < 0.01f);
    }

    assert(fabsf(fc.volumetric_theta - fg.volumetric_theta) < 1.0e-4f);
    assert_scalar_parity(fc.volumetric_theta,     fg.volumetric_theta,     1.0e-3f);
    assert_scalar_parity(fc.binder_crack_frac,    fg.binder_crack_frac,    1.0e-2f);
    assert_scalar_parity(fc.binder_mean_dmg,      fg.binder_mean_dmg,      1.0e-2f);
    assert_scalar_parity(fc.itz_sand_crack_frac,  fg.itz_sand_crack_frac,  1.0e-2f);
    assert_scalar_parity(fc.itz_stone_crack_frac, fg.itz_stone_crack_frac, 1.0e-2f);

    for (uint32_t g = 0u; g < gr.grain_count; ++g) {
        float dw = 0.0f, wg = 0.0f;
        for (int c = 0; c < 3; ++c) {
            float d = k_cpu[g].omega[c] - gr.kinematics[g].omega[c];
            dw += d * d;
            wg += gr.kinematics[g].omega[c] * gr.kinematics[g].omega[c];
        }
        assert(sqrtf(dw) < 5.0f && sqrtf(wg) < 599.0f);
    }

    if (check_debond) {
        uint32_t debonded_boxes = 0u;
        for (uint32_t b = 0u; b < 8u; ++b) {
            RveEngramSample e_cpu = {0};
            rve_exact_extract_engram(&cpu, b, &e_cpu);
            const RveEngramSample e_gpu = gr.engrams[b];
            if (e_cpu.debond_onset_strain > 1.0e-5f) {
                float rel_on = fabsf(e_cpu.debond_onset_strain - e_gpu.debond_onset_strain) / e_cpu.debond_onset_strain;
                assert(rel_on < 0.01f);
                debonded_boxes++;
            } else {
                assert(e_gpu.debond_onset_strain <= 1.0e-5f);
            }
        }
        assert(debonded_boxes >= 4u);
    }

    rve_exact_free(&cpu);
    if (out_res != nullptr) {
        *out_res = gr;
    } else {
        rve_headless_result_free(&gr);
    }
}

static void test_level1_multibox_and_export_roundtrip(RveGpuSim *sim) {
    // 1. 2x2x2 heterogeneous Uniaxial (80 steps, stride 40 -> 2 frames): CPU/GPU parity + .rvegt round-trip
    RveSpec sp_uni;
    rve_default_spec(RVE_BINDER_STANDARD, RVE_ADHESION_STANDARD, RVE_ADHESION_STANDARD, RVE_LOAD_UNIAXIAL_COMP, &sp_uni);
    sp_uni.target_strain = 0.0055f;
    sp_uni.total_steps = 80u;
    RveGridConfig gc_uni;
    rve_default_grid(2u, 2u, 2u, &sp_uni, 1u, &gc_uni);

    RveHeadlessResult res = {0};
    verify_2x2x2_cpu_gpu_parity(sim, &gc_uni, 80u, 40u, false, &res);

    for (uint32_t b = 0u; b < res.box_count; ++b) {
        assert(isfinite(res.box_frames[b].stress_voigt[1]));
        assert(fabsf(res.box_frames[b].stress_voigt[1]) > 1.0e4f);
        assert(res.engrams[b].binder_E_gpa > 5.0f);
    }

    const char *prefix = "/tmp/test_m1_rve_roundtrip";
    assert(rve_export_write_all(prefix, &gc_uni, res.box_count, res.grain_count,
                                res.frames, res.frame_count, res.kinematics,
                                res.engrams, res.box_count, res.gpu_ms_per_step) == 0);

    RveExportHeader hdr = {0};
    RveGroundTruthFrame *r_frames = nullptr;
    RveGrainKinematics  *r_kin    = nullptr;
    RveEngramSample     *r_eng    = nullptr;
    assert(rve_export_read_rvegt("/tmp/test_m1_rve_roundtrip.rvegt", &hdr, &r_frames, &r_kin, &r_eng) == 0);
    assert(hdr.box_count == 8u && hdr.grain_count == 56u && hdr.frame_count == 2u);
    assert(memcmp(r_frames, res.frames, res.frame_count * sizeof(RveGroundTruthFrame)) == 0);
    assert(memcmp(r_kin, res.kinematics, res.grain_count * sizeof(RveGrainKinematics)) == 0);
    assert(memcmp(r_eng, res.engrams, res.box_count * sizeof(RveEngramSample)) == 0);

    remove("/tmp/test_m1_rve_roundtrip.rvegt");
    remove("/tmp/test_m1_rve_roundtrip.csv");
    remove("/tmp/test_m1_rve_roundtrip.json");
    free(r_frames); free(r_kin); free(r_eng);

    printf("  [PASS] Level-1 2x2x2 seamless multi-box (13,824 nodes, 56 grains, %.2f MiB VRAM, %.3f ms/step) & .rvegt round-trip\n",
           (double)res.total_vram_bytes / (1024.0 * 1024.0), res.gpu_ms_per_step);
    rve_headless_result_free(&res);

    // 2. 2x2x2 heterogeneous Direct Shear (100 steps, stride 20 -> 5 frames): full CPU/GPU parity + 56-grain omega
    RveSpec sp_shr;
    rve_default_spec(RVE_BINDER_STANDARD, RVE_ADHESION_STANDARD, RVE_ADHESION_STANDARD, RVE_LOAD_DIRECT_SHEAR, &sp_shr);
    sp_shr.target_strain = 0.0060f;
    sp_shr.total_steps = 100u;
    RveGridConfig gc_shr;
    rve_default_grid(2u, 2u, 2u, &sp_shr, 1u, &gc_shr);
    verify_2x2x2_cpu_gpu_parity(sim, &gc_shr, 100u, 20u, false, nullptr);

    // 3. 2x2x2 heterogeneous Weak debonding (adh=0.15/0.15, strain=0.0080, 120 steps, stride=15 -> 8 frames)
    RveSpec sp_deb;
    rve_default_spec(RVE_BINDER_WEAK, RVE_ADHESION_WEAK, RVE_ADHESION_WEAK, RVE_LOAD_UNIAXIAL_COMP, &sp_deb);
    rve_fill_adhesion_params(0.15f, 0.15f, &sp_deb.box.binder, &sp_deb.box.adhesion);
    sp_deb.target_strain = 0.0080f;
    sp_deb.total_steps = 120u;
    RveGridConfig gc_deb;
    rve_default_grid(2u, 2u, 2u, &sp_deb, 1u, &gc_deb);
    verify_2x2x2_cpu_gpu_parity(sim, &gc_deb, 120u, 15u, true, nullptr);

    printf("  [PASS] Level-1 2x2x2 heterogeneous CPU/GPU parity (< 1%% stress/platen/fabric/count-weighted scalars, domega < 5, 8-box debond)\n");
}

static void test_rvegt_malformed_rejection(void) {
    const char *path = "/tmp/test_m1_malformed.rvegt";
    RveExportHeader hdr = {0};
    RveGroundTruthFrame *fr = nullptr;
    RveGrainKinematics  *kn = nullptr;
    RveEngramSample     *en = nullptr;

    assert(rve_export_read_rvegt("/tmp/nonexistent_rvegt_file_xyz.rvegt", &hdr, &fr, &kn, &en) == -1);

    // 0-byte file
    FILE *f = fopen(path, "wb"); assert(f != nullptr); fclose(f);
    assert(rve_export_read_rvegt(path, &hdr, &fr, &kn, &en) == -1);

    // 4-byte truncated magic
    f = fopen(path, "wb"); assert(f != nullptr);
    fwrite("RVEG", 1u, 4u, f); fclose(f);
    assert(rve_export_read_rvegt(path, &hdr, &fr, &kn, &en) == -1);

    // Bad magic with valid version
    RveExportHeader bad = {
        .magic = { 'B','A','D','M','A','G','I','C' }, .version = 1u,
        .box_count = 1u, .grain_count = 0u, .frame_count = 1u, .engram_count = 0u,
        .load_mode = RVE_LOAD_UNIAXIAL_COMP, .binder_class = RVE_BINDER_STANDARD,
        .box_size_m = 0.036f, .dt_s = 1.0e-7f, .nx = 1u, .ny = 1u, .nz = 1u,
    };
    f = fopen(path, "wb"); assert(f != nullptr);
    fwrite(&bad, sizeof(bad), 1u, f); fclose(f);
    assert(rve_export_read_rvegt(path, &hdr, &fr, &kn, &en) == -1);

    // version = 999 and version = 0
    const uint32_t bad_vers[2] = { 999u, 0u };
    RveGroundTruthFrame dummy_fr = {0};
    for (int v = 0; v < 2; ++v) {
        RveExportHeader h = bad;
        memcpy(h.magic, "RVEGT001", 8u);
        h.version = bad_vers[v];
        f = fopen(path, "wb"); assert(f != nullptr);
        fwrite(&h, sizeof(h), 1u, f);
        fwrite(&dummy_fr, sizeof(dummy_fr), 1u, f);
        fclose(f);
        assert(rve_export_read_rvegt(path, &hdr, &fr, &kn, &en) == -1);
    }

    // Truncated payload (header claims frame_count = 2, only 10 bytes follow)
    RveExportHeader h_trunc = bad;
    memcpy(h_trunc.magic, "RVEGT001", 8u);
    h_trunc.frame_count = 2u;
    f = fopen(path, "wb"); assert(f != nullptr);
    fwrite(&h_trunc, sizeof(h_trunc), 1u, f);
    fwrite(&dummy_fr, 10u, 1u, f);
    fclose(f);
    assert(rve_export_read_rvegt(path, &hdr, &fr, &kn, &en) == -1);

    remove(path);
    printf("  [PASS] .rvegt malformed header/version/truncation rejection verified\n");
}

static void test_noncubic_and_custom_binder_parity(VulkanContext *vk, RveGpuSim *sim) {
    RveSpec sp;
    rve_default_spec(RVE_BINDER_CUSTOM, RVE_ADHESION_STANDARD, RVE_ADHESION_STANDARD, RVE_LOAD_UNIAXIAL_COMP, &sp);
    const float E = 25.0e9f, nu = 0.22f;
    sp.box.binder.bulk_K       = E / (3.0f * (1.0f - 2.0f * nu));
    sp.box.binder.shear_G      = E / (2.0f * (1.0f + nu));
    sp.box.binder.density      = 2100.0f;
    sp.box.binder.yield_shear  = 0.00045f;
    sp.box.binder.dp_friction  = 0.26f;
    sp.box.binder.hardening    = 0.20f;
    sp.box.binder.fracture_Gf  = 40.0f;
    sp.box.binder.damping_beta = 0.025f;
    rve_fill_adhesion_params(0.60f, 0.60f, &sp.box.binder, &sp.box.adhesion);
    sp.dt_s = rve_cfl_dt(&sp.box.binder, sp.box.box_size_m / (float)sp.box.grid_n);
    sp.target_strain = 0.0060f;
    sp.total_steps   = 40u;

    RveGridConfig gc;
    rve_default_grid(2u, 1u, 2u, &sp, 1u, &gc);

    RveExactSolver cpu = {0};
    assert(rve_exact_init(&gc, &cpu) == 0);
    for (uint32_t s = 0u; s < 40u; ++s) rve_exact_step(&cpu);
    RveGroundTruthFrame fc = {0};
    rve_exact_extract_frame(&cpu, UINT32_MAX, &fc);

    RveHeadlessResult gr = {0};
    assert(rve_gpu_run_headless_reuse(sim, &gc, 40u, 20u, &gr) == 0);
    assert(gr.box_count == 4u && gr.grain_count == 28u && gr.frame_count == 2u);
    assert(gr.engrams[0].binder_E_gpa > 24.0f && gr.engrams[0].binder_E_gpa < 26.0f);

    const RveGroundTruthFrame fg = gr.frames[gr.frame_count - 1u];
    assert_scalar_parity(fc.stress_voigt[1], fg.stress_voigt[1], 1.0e4f);
    assert_scalar_parity(fc.top_platen_stress_pa, fg.top_platen_stress_pa, 1.0e4f);
    assert_scalar_parity(fc.fabric_anisotropy, fg.fabric_anisotropy, 1.0e-4f);
    for (uint32_t g = 0u; g < gr.grain_count; ++g) {
        const float *w = gr.kinematics[g].omega;
        assert(sqrtf(w[0]*w[0] + w[1]*w[1] + w[2]*w[2]) < 599.0f);
    }

    // Verify export_stride = 0 (steps = 40 -> frame_count == 1u matching final frame)
    RveHeadlessResult gr0 = {0};
    assert(rve_gpu_run_headless_reuse(sim, &gc, 40u, 0u, &gr0) == 0);
    assert(gr0.frame_count == 1u);
    assert_scalar_parity(fg.stress_voigt[1], gr0.frames[0].stress_voigt[1], 1.0e4f);
    verify_gpu_n3l_and_grid_ov(vk, sim, false, nullptr, nullptr);

    rve_headless_result_free(&gr0);
    rve_headless_result_free(&gr);
    rve_exact_free(&cpu);
    printf("  [PASS] Non-cubic 2x1x2 + RVE_BINDER_CUSTOM (E=%.2f GPa) + export_stride=0 parity verified\n",
           25.0);
}

int main(void) {
    printf("=== test_concrete_rve (M1 rve_protocol — Level 0 & Level 1 Exact Physics + Vulkan 1.4) ===\n");
    test_abi_and_alignment();
    test_mesostructure_invariants(1u, 1u, 1u, "Level-0 (1x1x1)");
    test_mesostructure_invariants(2u, 2u, 2u, "Level-1 (2x2x2)");
    test_mesostructure_invariants(3u, 3u, 3u, "Level-1 (3x3x3)");
    test_grain_volume_and_sphericity();

    VulkanContext vk = {0};
    assert(vulkan_context_init(&vk) == VULKAN_SUCCESS);
    assert(bda_system_init(&vk) == 0);

    RveSpec init_spec;
    rve_default_spec(RVE_BINDER_STANDARD, RVE_ADHESION_STANDARD, RVE_ADHESION_STANDARD, RVE_LOAD_UNIAXIAL_COMP, &init_spec);
    RveGridConfig init_gcfg;
    rve_default_grid(1u, 1u, 1u, &init_spec, 0u, &init_gcfg);
    RveGpuSim sim = {0};
    assert(rve_gpu_sim_init(&vk, &sim, &init_gcfg, false) == 0);

    test_newton_third_law_and_cpu_gpu_parity(&vk, &sim);
    test_binder_strength_ordering_gpu(&sim);
    test_adhesion_sand_vs_stone_gpu(&sim);
    test_triaxial_confinement_gpu(&sim);
    test_direct_shear_and_6dof_rotation_gpu(&sim);
    test_hydrostatic_bulk_bounds_gpu(&sim);
    test_level1_multibox_and_export_roundtrip(&sim);
    test_rvegt_malformed_rejection();
    test_noncubic_and_custom_binder_parity(&vk, &sim);

    rve_gpu_sim_shutdown(&sim);
    vulkan_context_shutdown(&vk);
    printf("ALL test_concrete_rve CHECKS PASSED!\n");
    return 0;
}
