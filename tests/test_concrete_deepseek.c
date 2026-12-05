#include "concrete.h"
#include "concrete_rve.h"
#include "mesostructure/mesostructure.h"
#include "meta/rve_engram.h"
#include "meta/rve_meta_gpu.h"
#include "meta/rve_meta_types.h"
#include "rve_gpu_types.h"
#include "rve_spec.h"
#include "sim/concrete_engram.h"
#include "sim/gpu_sim.h"
#include "sim/rve_gpu.h"
#include "sim/rve_meso.h"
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

#ifdef ENGINE_DEBUG
static constexpr bool k_ds_debug_mode = true;
#else
static constexpr bool k_ds_debug_mode = false;
#endif

static uint32_t ds_steps(uint32_t rel_steps, uint32_t dbg_steps) {
    return k_ds_debug_mode ? dbg_steps : rel_steps;
}

static VulkanContext s_vk = {0};

static void fill_concrete_cfg(ConcretePreset preset, ConcreteLoadMode load,
                              ConcreteSolverMode solver, uint32_t grid_n,
                              uint32_t ablation, uint32_t substeps,
                              ConcreteConfig *out_cfg) {
    ConcreteMatGpu mats[PHASE_COUNT];
    concrete_fill_preset_materials(preset, mats);
    float h = k_concrete_size_m / (float)grid_n;
    *out_cfg = (ConcreteConfig){
        .preset             = preset,
        .load_mode          = load,
        .vis_mode           = VIS_PRESSURE_WAVE,
        .solver             = solver,
        .grid_n             = grid_n,
        .ablation_flags     = ablation,
        .start_kn           = 10.0f,
        .target_kn          = (load == LOAD_CRUSH_1200KN) ? 1200.0f : 100.0f,
        .dt_s               = concrete_cfl_dt(mats, h),
        .substeps_per_frame = substeps,
        .paused             = false,
        .slice_axis         = 3u,
        .slice_pos          = 0.0f,
        .horizon_m          = ((solver == CONCRETE_SOLVER_EXACT) ? 2.15f : 2.02f) * h,
        .anvil_stiffness    = 1.0e8f,
    };
}

static int run_concrete_bench(ConcretePreset preset, ConcreteLoadMode load,
                              ConcreteSolverMode solver, uint32_t grid_n,
                              uint32_t ablation, uint32_t substeps, uint32_t seed,
                              uint32_t bench_steps, bool measure_l2,
                              const char *engram_path, ConcreteBenchResult *out_res) {
    ConcreteConfig cfg = {0};
    fill_concrete_cfg(preset, load, solver, grid_n, ablation, substeps, &cfg);
    ConcreteSimInitCfg icfg = {
        .preset             = preset,
        .load_mode          = load,
        .vis_mode           = VIS_PRESSURE_WAVE,
        .solver             = solver,
        .grid_n             = grid_n,
        .ablation_flags     = ablation,
        .seed               = seed,
        .substeps_per_frame = substeps,
        .engram_path        = engram_path,
        .quiet              = true,
    };
    ConcreteGpuSim sim = {0};
    if (concrete_gpu_sim_init_ex(&s_vk, &sim, &icfg, &cfg) != 0) {
        return -1;
    }
    int rc = concrete_gpu_sim_bench_run(&sim, &cfg, bench_steps, measure_l2, out_res);
    concrete_gpu_sim_shutdown(&sim);
    return rc;
}

// Group 1: ABI sizes & 16-byte alignment for both concrete and concrete_rve/meta
static void test_g01_abi_and_alignment(void) {
    CHECK(sizeof(ConcreteParticleGpu) == 64u && (sizeof(ConcreteParticleGpu) % 16u) == 0u);
    CHECK(sizeof(ConcreteFieldGpu)    == 48u && (sizeof(ConcreteFieldGpu)    % 16u) == 0u);
    CHECK(sizeof(ConcreteBondGpu)     == 24u);
    CHECK(sizeof(ConcreteBondMlaGpu)  == 8u);
    CHECK(sizeof(ConcreteMlaBrickGpu) == 64u && (sizeof(ConcreteMlaBrickGpu) % 16u) == 0u);
    CHECK(sizeof(ConcreteEngramHeader)   == 64u && (sizeof(ConcreteEngramHeader)   % 16u) == 0u);
    CHECK(sizeof(ConcreteEngramEntryGpu) == 32u && (sizeof(ConcreteEngramEntryGpu) % 16u) == 0u);
    CHECK((sizeof(ConcreteDeepSeekUniformsGpu) % 16u) == 0u);
    CHECK(sizeof(ConcreteSensorGpu)  == 64u && (sizeof(ConcreteSensorGpu) % 16u) == 0u);
    CHECK(sizeof(ConcreteHistSample) == 16u);

    CHECK(sizeof(RveEngramFileHeader) == 64u  && (sizeof(RveEngramFileHeader) % 16u) == 0u);
    CHECK(sizeof(RveEngramEntryGpu)   == 32u  && (sizeof(RveEngramEntryGpu)   % 16u) == 0u);
    CHECK(sizeof(RveMlaBondGpu)       == 8u);
    CHECK(sizeof(RveMetaBoxStateGpu)  == 96u  && (sizeof(RveMetaBoxStateGpu)  % 16u) == 0u);
    CHECK(sizeof(RveMacroBoxGpu)      == 128u && (sizeof(RveMacroBoxGpu)      % 16u) == 0u);
    CHECK(sizeof(RveMetaUniformsGpu)  == 320u && (sizeof(RveMetaUniformsGpu)  % 16u) == 0u);
    CHECK(sizeof(RveMetaPush)         == 40u);

    // Cross-binary ABI parity for ENGR0001
    CHECK(sizeof(ConcreteEngramHeader)   == sizeof(RveEngramFileHeader));
    CHECK(sizeof(ConcreteEngramEntryGpu) == sizeof(RveEngramEntryGpu));
    printf("  [PASS] G01 ABI & 16-byte alignment verified\n");
}

// Group 2: Shared Binary .engram (ENGR0001) roundtrip & corrupt rejection
static void test_g02_engram_roundtrip_and_corruption(void) {
    ConcreteMatGpu mats[PHASE_COUNT];
    concrete_fill_preset_materials(PRESET_STANDARD, mats);
    ConcreteEngramBank c_def = {0};
    concrete_engram_init_default(PRESET_STANDARD, mats, &c_def);
    CHECK(memcmp(c_def.hdr.magic, "ENGR0001", 8u) == 0);
    CHECK(c_def.hdr.total_entries == CONCRETE_ENGRAM_TOTAL);

    RveSpec spec;
    rve_default_spec(RVE_BINDER_STANDARD, RVE_ADHESION_STANDARD, RVE_ADHESION_STANDARD,
                     RVE_LOAD_UNIAXIAL_COMP, &spec);
    RveEngramBank r_def = {0};
    rve_engram_init_default(&spec, &r_def);
    CHECK(memcmp(r_def.hdr.magic, "ENGR0001", 8u) == 0);
    CHECK(r_def.hdr.total_entries == RVE_ENGRAM_TOTAL);

    RveEngramSample sample = {
        .stone_arch_id      = 0u,
        .dominant_sand_arch = 10u,
        .binder_class       = RVE_BINDER_STANDARD,
        .load_mode          = RVE_LOAD_UNIAXIAL_COMP,
        .binder_E_gpa       = 18.0f,
        .binder_Gf          = 32.0f,
        .adhesion_sand      = 0.60f,
        .adhesion_stone     = 0.60f,
        .c_eff_diag         = { 2.5e10f, 2.5e10f, 2.5e10f, 8.0e9f, 8.0e9f, 8.0e9f },
        .c_eff_off          = { 1.0e10f, 1.0e10f, 1.0e10f },
        .d_binder           = 0.14f,
        .d_itz_sand         = 0.13f,
        .d_itz_stone        = 0.11f,
        .fabric_anisotropy  = 0.33f,
    };

    const char *path = "/tmp/test_ds_roundtrip.engram";
    CHECK(rve_engram_export_file(path, &spec, &sample, 1u) == 0);

    RveEngramBank r_loaded = {0};
    CHECK(rve_engram_load_file(path, &r_loaded) == 0);
    CHECK(r_loaded.from_file);
    CHECK(memcmp(r_loaded.hdr.magic, "ENGR0001", 8u) == 0);
    CHECK(r_loaded.hdr.version == 1u && r_loaded.hdr.total_entries == RVE_ENGRAM_TOTAL);

    ConcreteEngramBank c_loaded = {0};
    CHECK(concrete_engram_load_file(path, &c_loaded) == 0);
    CHECK(c_loaded.from_file);
    CHECK(c_loaded.hdr.checksum_fnv1a == r_loaded.hdr.checksum_fnv1a);

    // Corrupt rejection tests
    RveEngramBank bad_r = {0};
    ConcreteEngramBank bad_c = {0};
    CHECK(rve_engram_load_file("/tmp/nonexistent_engram_xyz.engram", &bad_r) != 0);
    CHECK(concrete_engram_load_file("/tmp/nonexistent_engram_xyz.engram", &bad_c) != 0);

    FILE *f = fopen(path, "r+b");
    CHECK(f != nullptr);
    if (f != nullptr) {
        // Flip magic byte -> reject
        uint8_t z = 'X';
        fwrite(&z, 1u, 1u, f);
        fclose(f);
        CHECK(rve_engram_load_file(path, &bad_r) != 0);
        CHECK(concrete_engram_load_file(path, &bad_c) != 0);
    }

    // Re-export valid, then corrupt checksum
    CHECK(rve_engram_export_file(path, &spec, &sample, 1u) == 0);
    f = fopen(path, "r+b");
    CHECK(f != nullptr);
    if (f != nullptr) {
        fseek(f, 60L, SEEK_SET);
        uint32_t bad_sum = 0xDEADBEEFu;
        fwrite(&bad_sum, sizeof(bad_sum), 1u, f);
        fclose(f);
        CHECK(rve_engram_load_file(path, &bad_r) != 0);
        CHECK(concrete_engram_load_file(path, &bad_c) != 0);
    }

    // Truncated file -> reject
    CHECK(rve_engram_export_file(path, &spec, &sample, 1u) == 0);
    const char *trunc_path = "/tmp/test_ds_trunc.engram";
    FILE *ft = fopen(trunc_path, "wb");
    if (ft != nullptr) {
        fwrite(&r_loaded.hdr, sizeof(r_loaded.hdr), 1u, ft);
        fclose(ft);
        CHECK(rve_engram_load_file(trunc_path, &bad_r) != 0);
        CHECK(concrete_engram_load_file(trunc_path, &bad_c) != 0);
        remove(trunc_path);
    }
    remove(path);
    printf("  [PASS] G02 Shared ENGR0001 roundtrip & corruption rejection verified\n");
}

// Group 3: concrete 24^3 mla_quant & engram_nsa VRAM & fidelity (pulse + crush)
static void test_g03_concrete_24_fidelity_and_vram(void) {
    const uint32_t n_pulse = ds_steps(120u, 45u);
    const uint32_t n_crush = ds_steps(120u, 80u);
    ConcreteBenchResult ex = {0}, mla = {0}, nsa = {0};
    CHECK(run_concrete_bench(PRESET_STANDARD, LOAD_ACOUSTIC_PULSE, CONCRETE_SOLVER_EXACT,
                             24u, CONCRETE_ABLATION_NONE, 8u, 1u, n_pulse, false, nullptr, &ex) == 0);
    CHECK(run_concrete_bench(PRESET_STANDARD, LOAD_ACOUSTIC_PULSE, CONCRETE_SOLVER_MLA_QUANT,
                             24u, CONCRETE_ABLATION_NONE, 8u, 1u, n_pulse, true, nullptr, &mla) == 0);
    CHECK(run_concrete_bench(PRESET_STANDARD, LOAD_ACOUSTIC_PULSE, CONCRETE_SOLVER_ENGRAM_NSA,
                             24u, CONCRETE_ABLATION_NONE, 8u, 1u, n_pulse, true, nullptr, &nsa) == 0);

    CHECK(ex.bond_vram_bytes > 0u && ex.p_wave_arrival_us > 0.0 && ex.peak_stress_pa > 0.0);
    CHECK(mla.bond_vram_bytes <= (size_t)((double)ex.bond_vram_bytes * 0.35));
    CHECK(mla.l2_disp_error < 0.01 && mla.l2_stress_error < 0.01);
    CHECK(fabs(mla.p_wave_arrival_us - ex.p_wave_arrival_us) / ex.p_wave_arrival_us <= 0.10);

    CHECK(nsa.bond_vram_bytes <= (size_t)((double)ex.bond_vram_bytes * 0.40));
    CHECK(nsa.l2_disp_error < 0.05 && nsa.l2_stress_error <= 0.12);
    CHECK(fabs(nsa.p_wave_arrival_us - ex.p_wave_arrival_us) / ex.p_wave_arrival_us <= 0.10);

    ConcreteBenchResult cr_mla = {0}, cr_nsa = {0};
    CHECK(run_concrete_bench(PRESET_HIGH_CONTRAST, LOAD_CRUSH_1200KN, CONCRETE_SOLVER_MLA_QUANT,
                             24u, CONCRETE_ABLATION_NONE, 8u, 1u, n_crush, true, nullptr, &cr_mla) == 0);
    CHECK(run_concrete_bench(PRESET_HIGH_CONTRAST, LOAD_CRUSH_1200KN, CONCRETE_SOLVER_ENGRAM_NSA,
                             24u, CONCRETE_ABLATION_NONE, 8u, 1u, n_crush, true, nullptr, &cr_nsa) == 0);
    CHECK(cr_mla.crack_frac > 0.01 && cr_mla.crack_frac <= 1.0 && cr_mla.peak_stress_pa > 0.0);
    CHECK(cr_mla.l2_disp_error <= 0.05 && cr_mla.l2_stress_error <= 0.08);
    CHECK(cr_nsa.crack_frac > 0.01 && cr_nsa.crack_frac <= 1.0 && cr_nsa.peak_stress_pa > 0.0);
    CHECK(cr_nsa.l2_disp_error <= 0.06 && isfinite(cr_nsa.l2_stress_error));

    printf("  [PASS] G03 concrete 24^3 MLA(disp=%.5f,stress=%.5f) NSA(disp=%.5f,stress=%.5f) CRUSH(mla=%.4f/%.4f,nsa=%.4f/%.4f)\n",
           mla.l2_disp_error, mla.l2_stress_error, nsa.l2_disp_error, nsa.l2_stress_error,
           cr_mla.l2_disp_error, cr_mla.l2_stress_error, cr_nsa.l2_disp_error, cr_nsa.l2_stress_error);
}

// Group 4: concrete crack-tip promotion & Newton's 3rd law symmetry
static void test_g04_concrete_promotion_and_n3l(void) {
    const uint32_t n_st = ds_steps(100u, 35u);
    ConcreteBenchResult nsa_ramp = {0}, nsa_pulse = {0}, nsa_crush = {0};
    CHECK(run_concrete_bench(PRESET_STANDARD, LOAD_RAMP_10_100KN, CONCRETE_SOLVER_ENGRAM_NSA,
                             24u, CONCRETE_ABLATION_NONE, 8u, 1u, n_st, false, nullptr, &nsa_ramp) == 0);
    CHECK(run_concrete_bench(PRESET_STANDARD, LOAD_ACOUSTIC_PULSE, CONCRETE_SOLVER_ENGRAM_NSA,
                             24u, CONCRETE_ABLATION_NONE, 8u, 1u, n_st, false, nullptr, &nsa_pulse) == 0);
    CHECK(run_concrete_bench(PRESET_HIGH_CONTRAST, LOAD_CRUSH_1200KN, CONCRETE_SOLVER_ENGRAM_NSA,
                             24u, CONCRETE_ABLATION_NONE, 8u, 1u, n_st, false, nullptr, &nsa_crush) == 0);
    CHECK(nsa_ramp.promoted_frac <= 0.45);
    CHECK(nsa_pulse.promoted_frac > 0.0 && nsa_pulse.promoted_frac <= 1.0);
    CHECK(nsa_crush.promoted_frac > 0.0 && nsa_crush.promoted_frac <= 1.0);
    CHECK(isfinite(nsa_ramp.newton3_residual)  && nsa_ramp.newton3_residual < 1.0e-4);
    CHECK(isfinite(nsa_pulse.newton3_residual) && nsa_pulse.newton3_residual < 1.0e-4);
    CHECK(isfinite(nsa_crush.newton3_residual) && nsa_crush.newton3_residual < 1.0e-4);
    printf("  [PASS] G04 concrete promotion(ramp=%.3f,pulse=%.3f,crush=%.3f) N3L=%.2e\n",
           nsa_ramp.promoted_frac, nsa_pulse.promoted_frac, nsa_crush.promoted_frac, nsa_crush.newton3_residual);
}

// Group 5: concrete grid scaling (8, 25, 48, 64)
static void test_g05_concrete_grid_scaling(void) {
    ConcreteBenchResult r8 = {0}, r25 = {0}, r48_m = {0}, r48_n = {0}, r64 = {0};
    CHECK(run_concrete_bench(PRESET_STANDARD, LOAD_ACOUSTIC_PULSE, CONCRETE_SOLVER_ENGRAM_NSA,
                             8u, CONCRETE_ABLATION_NONE, 8u, 1u, ds_steps(20u, 8u), false, nullptr, &r8) == 0);
    CHECK(r8.grid_n == 8u && isfinite(r8.peak_stress_pa) && r8.peak_stress_pa > 0.0 && r8.gpu_ms_step > 0.0);

    CHECK(run_concrete_bench(PRESET_STANDARD, LOAD_ACOUSTIC_PULSE, CONCRETE_SOLVER_MLA_QUANT,
                             25u, CONCRETE_ABLATION_NONE, 8u, 1u, ds_steps(20u, 8u), false, nullptr, &r25) == 0);
    CHECK(r25.grid_n == 25u && isfinite(r25.peak_stress_pa) && r25.peak_stress_pa > 0.0);

    CHECK(run_concrete_bench(PRESET_STANDARD, LOAD_ACOUSTIC_PULSE, CONCRETE_SOLVER_MLA_QUANT,
                             48u, CONCRETE_ABLATION_NONE, 8u, 1u, ds_steps(15u, 3u), false, nullptr, &r48_m) == 0);
    CHECK(run_concrete_bench(PRESET_STANDARD, LOAD_ACOUSTIC_PULSE, CONCRETE_SOLVER_ENGRAM_NSA,
                             48u, CONCRETE_ABLATION_NONE, 8u, 1u, ds_steps(15u, 3u), false, nullptr, &r48_n) == 0);
    CHECK(r48_m.total_vram_bytes <= 536870912u && r48_n.total_vram_bytes <= 536870912u);

    CHECK(run_concrete_bench(PRESET_STANDARD, LOAD_ACOUSTIC_PULSE, CONCRETE_SOLVER_ENGRAM_NSA,
                             64u, CONCRETE_ABLATION_NONE, 8u, 1u, ds_steps(10u, 2u), false, nullptr, &r64) == 0);
    CHECK(r64.grid_n == 64u && r64.total_vram_bytes <= 1610612736u && isfinite(r64.peak_stress_pa) && r64.peak_stress_pa > 0.0);

    printf("  [PASS] G05 concrete scaling 8..64 (48=%.1f MiB, 64=%.1f MiB)\n",
           (double)r48_n.total_vram_bytes / (1024.0 * 1024.0),
           (double)r64.total_vram_bytes   / (1024.0 * 1024.0));
}

// Group 6: concrete_rve Level-1 (2x2x2) mla_quant/engram_nsa/meta parity & VRAM
static void test_g06_rve_l1_meta_parity_and_vram(void) {
    const uint32_t n_rve = ds_steps(120u, 80u);
    RveSpec spec;
    rve_default_spec(RVE_BINDER_STANDARD, RVE_ADHESION_STANDARD, RVE_ADHESION_STANDARD,
                     RVE_LOAD_UNIAXIAL_COMP, &spec);
    RveGridConfig gcfg;
    rve_default_grid(2u, 2u, 2u, &spec, 1u, &gcfg);

    RveHeadlessResult ex = {0};
    CHECK(rve_gpu_run_headless(&s_vk, &gcfg, n_rve, 20u, &ex) == 0);
    CHECK(ex.box_count == 8u && ex.total_vram_bytes > 0u && ex.peak_axial_stress_pa > 0.0f);

    const RveSolverMode modes[3] = { RVE_SOLVER_MLA_QUANT, RVE_SOLVER_ENGRAM_NSA, RVE_SOLVER_META };
    for (int m = 0; m < 3; ++m) {
        RveMetaHeadlessResult mr = {0};
        CHECK(rve_meta_run_headless(&s_vk, &gcfg, RVE_LEVEL_1_MULTI, modes[m],
                                    RVE_ABLATION_NONE, nullptr, n_rve, 20u, true, &mr) == 0);
        CHECK(mr.base.box_count == 8u);
        CHECK(mr.base.total_vram_bytes <= (size_t)((double)ex.total_vram_bytes * 0.80));
        CHECK(mr.l2_stress_error <= 0.08 && mr.l2_disp_error <= 0.08);
        double rel_pk = fabs((double)mr.base.peak_axial_stress_pa - (double)ex.peak_axial_stress_pa) /
                        fmax((double)ex.peak_axial_stress_pa, 1.0);
        CHECK(rel_pk <= 0.10);
        CHECK(isfinite(mr.newton3_residual) && mr.newton3_residual < 0.05);
        rve_meta_result_free(&mr);
    }
    rve_headless_result_free(&ex);

    // Short-horizon L1 parity (steps=8 default sand=6, and steps=20 sand=1)
    const RveSolverMode short_modes[2] = { RVE_SOLVER_ENGRAM_NSA, RVE_SOLVER_META };
    for (int m = 0; m < 2; ++m) {
        RveMetaHeadlessResult mr8 = {0};
        CHECK(rve_meta_run_headless(&s_vk, &gcfg, RVE_LEVEL_1_MULTI, short_modes[m],
                                    RVE_ABLATION_NONE, nullptr, 8u, 4u, true, &mr8) == 0);
        CHECK(mr8.l2_stress_error <= 0.12 && mr8.l2_disp_error <= 0.08);
        rve_meta_result_free(&mr8);
    }
    RveSpec spec_s1 = spec;
    spec_s1.box.sand_count = 1u;
    RveGridConfig gcfg_s1 = {0};
    rve_default_grid(2u, 2u, 2u, &spec_s1, 1u, &gcfg_s1);
    for (int m = 0; m < 2; ++m) {
        RveMetaHeadlessResult mr20 = {0};
        CHECK(rve_meta_run_headless(&s_vk, &gcfg_s1, RVE_LEVEL_1_MULTI, short_modes[m],
                                    RVE_ABLATION_NONE, nullptr, 20u, 5u, true, &mr20) == 0);
        CHECK(mr20.l2_stress_error <= 0.12 && mr20.l2_disp_error <= 0.08);
        rve_meta_result_free(&mr20);
    }
    printf("  [PASS] G06 concrete_rve L1 2x2x2 mla_quant/engram_nsa/meta parity & VRAM verified\n");
}

// Group 7: concrete_rve Level-2 (4x4x4 & 6x6x6) macro continuum + ENGR0001 calibration
static void test_g07_rve_l2_macro_and_engram(void) {
    RveSpec spec;
    rve_default_spec(RVE_BINDER_STANDARD, RVE_ADHESION_STANDARD, RVE_ADHESION_STANDARD,
                     RVE_LOAD_UNIAXIAL_COMP, &spec);
    RveGridConfig l0 = {0};
    rve_default_grid(1u, 1u, 1u, &spec, 1u, &l0);
    RveHeadlessResult r0 = {0};
    CHECK(rve_gpu_run_headless(&s_vk, &l0, ds_steps(100u, 25u), 20u, &r0) == 0);

    const char *epath = "/tmp/test_ds_l0_to_l2.engram";
    CHECK(rve_engram_export_file(epath, &spec, r0.engrams, r0.box_count) == 0);
    RveEngramBank bank = {0};
    CHECK(rve_engram_load_file(epath, &bank) == 0);
    rve_headless_result_free(&r0);

    RveGridConfig l2_4 = {0}, l2_6 = {0};
    rve_default_grid(1u, 1u, 1u, &spec, 1u, &l2_4);
    l2_4.nx = 4u; l2_4.ny = 4u; l2_4.nz = 4u;
    l2_6 = l2_4;
    l2_6.nx = 6u; l2_6.ny = 6u; l2_6.nz = 6u;

    const uint32_t l2_st = ds_steps(60u, 15u);
    RveMetaHeadlessResult m4 = {0}, m6 = {0};
    CHECK(rve_meta_run_headless(&s_vk, &l2_4, RVE_LEVEL_2_MACRO, RVE_SOLVER_META,
                                RVE_ABLATION_NONE, &bank, l2_st, 10u, false, &m4) == 0);
    CHECK(m4.base.box_count == 64u && m4.base.frame_count >= 1u);
    CHECK(m4.base.total_vram_bytes < 268435456u);
    CHECK(isfinite(m4.base.peak_axial_stress_pa) && m4.base.peak_axial_stress_pa > 0.0f);
    CHECK(m4.base.frames[m4.base.frame_count - 1u].c_eff_voigt21[6] > 0.0f);
    CHECK(m4.promoted_frac > 0.0 && m4.promoted_frac <= 0.25);
    CHECK(m4.base.node_count > 0u && m4.base.binder_bond_count > 0u);

    RveMetaHeadlessResult m4_np = {0};
    CHECK(rve_meta_run_headless(&s_vk, &l2_4, RVE_LEVEL_2_MACRO, RVE_SOLVER_META,
                                RVE_ABLATION_NO_CRACK_PROMOTE, &bank, l2_st, 10u, false, &m4_np) == 0);
    CHECK(m4_np.promoted_frac == 0.0 && m4_np.base.node_count == 0u && m4_np.base.binder_bond_count == 0u);
    rve_meta_result_free(&m4_np);

    RveSpec spec_wk = {0}, spec_pw = {0};
    rve_default_spec(RVE_BINDER_WEAK, RVE_ADHESION_STANDARD, RVE_ADHESION_STANDARD,
                     RVE_LOAD_UNIAXIAL_COMP, &spec_wk);
    rve_default_spec(RVE_BINDER_POWERFUL, RVE_ADHESION_STANDARD, RVE_ADHESION_STANDARD,
                     RVE_LOAD_UNIAXIAL_COMP, &spec_pw);
    RveGridConfig l2_wk = {0}, l2_pw = {0};
    rve_default_grid(1u, 1u, 1u, &spec_wk, 1u, &l2_wk);
    rve_default_grid(1u, 1u, 1u, &spec_pw, 1u, &l2_pw);
    l2_wk.nx = 4u; l2_wk.ny = 4u; l2_wk.nz = 4u;
    l2_pw.nx = 4u; l2_pw.ny = 4u; l2_pw.nz = 4u;
    RveMetaHeadlessResult m_wk = {0}, m_pw = {0};
    CHECK(rve_meta_run_headless(&s_vk, &l2_wk, RVE_LEVEL_2_MACRO, RVE_SOLVER_META,
                                RVE_ABLATION_NONE, nullptr, l2_st, 10u, false, &m_wk) == 0);
    CHECK(rve_meta_run_headless(&s_vk, &l2_pw, RVE_LEVEL_2_MACRO, RVE_SOLVER_META,
                                RVE_ABLATION_NONE, nullptr, l2_st, 10u, false, &m_pw) == 0);
    float dmg_wk = m_wk.base.frames[m_wk.base.frame_count - 1u].binder_mean_dmg;
    float dmg_pw = m_pw.base.frames[m_pw.base.frame_count - 1u].binder_mean_dmg;
    CHECK(dmg_wk > dmg_pw);
    CHECK(fabsf(dmg_wk - 0.5f) > 1.0e-3f || fabsf(dmg_pw - 0.5f) > 1.0e-3f);
    rve_meta_result_free(&m_wk);
    rve_meta_result_free(&m_pw);

    CHECK(rve_meta_run_headless(&s_vk, &l2_6, RVE_LEVEL_2_MACRO, RVE_SOLVER_META,
                                RVE_ABLATION_NONE, &bank, l2_st, 10u, false, &m6) == 0);
    CHECK(m6.base.box_count == 216u && m6.base.total_vram_bytes < 268435456u);
    CHECK(isfinite(m6.base.peak_axial_stress_pa) && m6.base.peak_axial_stress_pa > 0.0f);

    rve_meta_result_free(&m4);
    rve_meta_result_free(&m6);
    remove(epath);
    printf("  [PASS] G07 concrete_rve Level-2 4x4x4 & 6x6x6 macro + ENGR0001 verified\n");
}

// Group 8: VkQueryPool GPU timing & scaling verification
static void test_g08_vk_query_pool_timing(void) {
    ConcreteBenchResult c24 = {0}, c48 = {0};
    CHECK(run_concrete_bench(PRESET_STANDARD, LOAD_ACOUSTIC_PULSE, CONCRETE_SOLVER_MLA_QUANT,
                             24u, CONCRETE_ABLATION_NONE, 8u, 1u, ds_steps(30u, 8u), false, nullptr, &c24) == 0);
    CHECK(run_concrete_bench(PRESET_STANDARD, LOAD_ACOUSTIC_PULSE, CONCRETE_SOLVER_MLA_QUANT,
                             48u, CONCRETE_ABLATION_NONE, 8u, 1u, ds_steps(30u, 4u), false, nullptr, &c48) == 0);
    CHECK(isfinite(c24.gpu_ms_step) && c24.gpu_ms_step > 0.0);
    CHECK(isfinite(c48.gpu_ms_step) && c48.gpu_ms_step > c24.gpu_ms_step);
    printf("  [PASS] G08 VkQueryPool scaling verified (24^3=%.3f ms/step, 48^3=%.3f ms/step)\n",
           c24.gpu_ms_step, c48.gpu_ms_step);
}

// Group 9: Failure ablations across concrete & concrete_rve
static void test_g09_failure_ablations(void) {
    const uint32_t c_st = ds_steps(60u, 25u);
    const uint32_t r_st = ds_steps(40u, 15u);
    ConcreteBenchResult base = {0}, ab_fp16 = {0}, ab_noprom = {0}, ab_nogate = {0}, ab_coarse = {0}, ab_noabs = {0};
    CHECK(run_concrete_bench(PRESET_STANDARD, LOAD_ACOUSTIC_PULSE, CONCRETE_SOLVER_ENGRAM_NSA,
                             24u, CONCRETE_ABLATION_NONE, 8u, 1u, c_st, true, nullptr, &base) == 0);
    CHECK(run_concrete_bench(PRESET_STANDARD, LOAD_ACOUSTIC_PULSE, CONCRETE_SOLVER_ENGRAM_NSA,
                             24u, CONCRETE_ABLATION_FP16_ACCUM, 8u, 1u, c_st, true, nullptr, &ab_fp16) == 0);
    CHECK(run_concrete_bench(PRESET_STANDARD, LOAD_ACOUSTIC_PULSE, CONCRETE_SOLVER_ENGRAM_NSA,
                             24u, CONCRETE_ABLATION_NO_CRACK_PROMOTE, 8u, 1u, c_st, true, nullptr, &ab_noprom) == 0);
    CHECK(run_concrete_bench(PRESET_STANDARD, LOAD_ACOUSTIC_PULSE, CONCRETE_SOLVER_ENGRAM_NSA,
                             24u, CONCRETE_ABLATION_NO_ENGRAM_GATE, 8u, 1u, c_st, true, nullptr, &ab_nogate) == 0);
    CHECK(run_concrete_bench(PRESET_STANDARD, LOAD_ACOUSTIC_PULSE, CONCRETE_SOLVER_ENGRAM_NSA,
                             24u, CONCRETE_ABLATION_COARSE_QUANT, 8u, 1u, c_st, true, nullptr, &ab_coarse) == 0);
    CHECK(run_concrete_bench(PRESET_STANDARD, LOAD_ACOUSTIC_PULSE, CONCRETE_SOLVER_ENGRAM_NSA,
                             24u, CONCRETE_ABLATION_NO_MATRIX_ABSORB, 8u, 1u, c_st, true, nullptr, &ab_noabs) == 0);

    CHECK(ab_noprom.l2_stress_error > base.l2_stress_error);
    CHECK(ab_nogate.l2_stress_error > base.l2_stress_error);
    CHECK(isfinite(ab_fp16.l2_stress_error) && isfinite(ab_fp16.l2_disp_error));
    CHECK(ab_fp16.l2_stress_error > base.l2_stress_error + 0.10);
    CHECK(ab_coarse.l2_stress_error > base.l2_stress_error && isfinite(ab_coarse.l2_stress_error));
    CHECK(ab_noabs.l2_stress_error > base.l2_stress_error && isfinite(ab_noabs.l2_stress_error));

    ConcreteBenchResult mla_base = {0}, mla_fp16 = {0};
    CHECK(run_concrete_bench(PRESET_STANDARD, LOAD_ACOUSTIC_PULSE, CONCRETE_SOLVER_MLA_QUANT,
                             24u, CONCRETE_ABLATION_NONE, 8u, 1u, c_st, true, nullptr, &mla_base) == 0);
    CHECK(run_concrete_bench(PRESET_STANDARD, LOAD_ACOUSTIC_PULSE, CONCRETE_SOLVER_MLA_QUANT,
                             24u, CONCRETE_ABLATION_FP16_ACCUM, 8u, 1u, c_st, true, nullptr, &mla_fp16) == 0);
    CHECK(isfinite(mla_fp16.l2_stress_error) && mla_fp16.l2_stress_error > mla_base.l2_stress_error + 0.10);

    RveSpec spec;
    rve_default_spec(RVE_BINDER_STANDARD, RVE_ADHESION_STANDARD, RVE_ADHESION_STANDARD,
                     RVE_LOAD_UNIAXIAL_COMP, &spec);
    RveGridConfig gcfg;
    rve_default_grid(2u, 2u, 2u, &spec, 1u, &gcfg);

    RveMetaHeadlessResult mr_base = {0};
    CHECK(rve_meta_run_headless(&s_vk, &gcfg, RVE_LEVEL_1_MULTI, RVE_SOLVER_META,
                                RVE_ABLATION_NONE, nullptr, r_st, 10u, true, &mr_base) == 0);
    CHECK(isfinite(mr_base.l2_stress_error) && isfinite(mr_base.l2_disp_error));

    static const uint32_t k_rve_ablations[5] = {
        RVE_ABLATION_FP16_ACCUM, RVE_ABLATION_NO_CRACK_PROMOTE,
        RVE_ABLATION_NO_ENGRAM_GATE, RVE_ABLATION_COARSE_QUANT, RVE_ABLATION_NO_MATRIX_ABSORB,
    };
    RveMetaHeadlessResult mr_ab[5] = {0};
    for (int a = 0; a < 5; ++a) {
        CHECK(rve_meta_run_headless(&s_vk, &gcfg, RVE_LEVEL_1_MULTI, RVE_SOLVER_META,
                                    k_rve_ablations[a], nullptr, r_st, 10u, true, &mr_ab[a]) == 0);
        CHECK(isfinite(mr_ab[a].l2_stress_error) && isfinite(mr_ab[a].l2_disp_error));
    }
    CHECK(mr_ab[0].l2_stress_error > mr_base.l2_stress_error);
    CHECK(fabs((double)mr_ab[0].base.peak_axial_stress_pa - (double)mr_base.base.peak_axial_stress_pa) > 1.0e5);
    CHECK(mr_ab[1].l2_stress_error > mr_base.l2_stress_error);
    CHECK(fabs(mr_ab[2].l2_stress_error - mr_base.l2_stress_error) > 1.0e-4);
    CHECK(mr_ab[3].l2_stress_error > mr_base.l2_stress_error);
    CHECK(mr_ab[4].l2_stress_error > mr_base.l2_stress_error);

    rve_meta_result_free(&mr_base);
    for (int a = 0; a < 5; ++a) {
        rve_meta_result_free(&mr_ab[a]);
    }
    printf("  [PASS] G09 Failure ablations verified (base=%.4f, fp16=%.4f, no_promote=%.4f, no_gate=%.4f)\n",
           base.l2_stress_error, ab_fp16.l2_stress_error, ab_noprom.l2_stress_error, ab_nogate.l2_stress_error);
}

// Group 10: Mesostructure stream-pack, sand=1, and zero-step boundaries
static void test_g10_boundaries_and_meso(void) {
    ConcreteMatGpu mats[PHASE_COUNT];
    concrete_fill_preset_materials(PRESET_STANDARD, mats);
    static const uint32_t k_grids[3] = { 8u, 24u, 25u };
    for (int i = 0; i < 3; ++i) {
        ConcreteMesostructure m = {0};
        CHECK(concrete_meso_build_ex(1u, k_grids[i], true, mats, &m) == 0);
        CHECK(m.particle_count == k_grids[i] * k_grids[i] * k_grids[i]);
        CHECK(m.bonds_mla != nullptr && m.bonds == nullptr && m.total_bonds > 0u);
        concrete_meso_free(&m);
    }

    // bench=0 dry exit on concrete and RVE meta
    ConcreteBenchResult c0 = {0};
    CHECK(run_concrete_bench(PRESET_STANDARD, LOAD_ACOUSTIC_PULSE, CONCRETE_SOLVER_MLA_QUANT,
                             24u, CONCRETE_ABLATION_NONE, 8u, 1u, 0u, false, nullptr, &c0) == 0);
    CHECK(c0.grid_n == 24u && c0.peak_stress_pa == 0.0 && c0.gpu_ms_step == 0.0);

    RveSpec spec;
    rve_default_spec(RVE_BINDER_STANDARD, RVE_ADHESION_STANDARD, RVE_ADHESION_STANDARD,
                     RVE_LOAD_UNIAXIAL_COMP, &spec);
    spec.box.sand_count = 1u;
    RveGridConfig gcfg;
    rve_default_grid(1u, 1u, 1u, &spec, 1u, &gcfg);
    RveMesostructure rm = {0};
    CHECK(rve_meso_build(&gcfg, &rm) == 0);
    CHECK(rm.grain_count == 2u); // 1 stone + 1 sand
    rve_meso_free(&rm);

    RveMetaHeadlessResult mr0 = {0};
    CHECK(rve_meta_run_headless(&s_vk, &gcfg, RVE_LEVEL_0_MICRO, RVE_SOLVER_META,
                                RVE_ABLATION_NONE, nullptr, 0u, 1u, false, &mr0) == 0);
    CHECK(mr0.base.box_count == 1u);
    rve_meta_result_free(&mr0);
    printf("  [PASS] G10 Boundaries, stream-pack & sand=1 verified\n");
}

// Group 11: Quaternion unit-norm, damage bounds & seed determinism
static void test_g11_quats_bounds_and_determinism(void) {
    ConcreteBenchResult a1 = {0}, a2 = {0};
    CHECK(run_concrete_bench(PRESET_STANDARD, LOAD_ACOUSTIC_PULSE, CONCRETE_SOLVER_ENGRAM_NSA,
                             24u, CONCRETE_ABLATION_NONE, 8u, 42u, 40u, false, nullptr, &a1) == 0);
    CHECK(run_concrete_bench(PRESET_STANDARD, LOAD_ACOUSTIC_PULSE, CONCRETE_SOLVER_ENGRAM_NSA,
                             24u, CONCRETE_ABLATION_NONE, 8u, 42u, 40u, false, nullptr, &a2) == 0);
    CHECK(fabs(a1.peak_stress_pa - a2.peak_stress_pa) <= 1.0e-4 * fmax(a1.peak_stress_pa, 1.0));
    CHECK(a1.crack_frac >= 0.0 && a1.crack_frac <= 1.0);

    RveSpec spec;
    rve_default_spec(RVE_BINDER_STANDARD, RVE_ADHESION_STANDARD, RVE_ADHESION_STANDARD,
                     RVE_LOAD_UNIAXIAL_COMP, &spec);
    RveGridConfig gcfg;
    rve_default_grid(2u, 2u, 2u, &spec, 1u, &gcfg);
    RveMetaHeadlessResult r1 = {0}, r2 = {0};
    CHECK(rve_meta_run_headless(&s_vk, &gcfg, RVE_LEVEL_1_MULTI, RVE_SOLVER_META,
                                RVE_ABLATION_NONE, nullptr, 40u, 4u, false, &r1) == 0);
    CHECK(rve_meta_run_headless(&s_vk, &gcfg, RVE_LEVEL_1_MULTI, RVE_SOLVER_META,
                                RVE_ABLATION_NONE, nullptr, 40u, 4u, false, &r2) == 0);
    CHECK(fabs((double)r1.base.peak_axial_stress_pa - (double)r2.base.peak_axial_stress_pa) <=
          1.0e-5 * fmax((double)r1.base.peak_axial_stress_pa, 1.0));
    CHECK(r1.base.frame_quats != nullptr && r1.base.frame_count >= 1u);
    for (uint32_t i = 0u; i < r1.base.frame_count; ++i) {
        const float *q = r1.base.frame_quats[i];
        float qn = sqrtf(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
        CHECK(fabsf(qn - 1.0f) < 1.0e-3f);
    }
    const RveGroundTruthFrame *lf = &r1.base.frames[r1.base.frame_count - 1u];
    CHECK(lf->binder_mean_dmg >= 0.0f && lf->binder_mean_dmg <= 1.0f);
    CHECK(lf->itz_sand_crack_frac >= 0.0f && lf->itz_sand_crack_frac <= 1.0f);
    CHECK(lf->itz_stone_crack_frac >= 0.0f && lf->itz_stone_crack_frac <= 1.0f);
    rve_meta_result_free(&r1);
    rve_meta_result_free(&r2);
    printf("  [PASS] G11 Quaternion unit-norm, damage bounds & seed determinism verified\n");
}

int main(void) {
    printf("=== test_concrete_deepseek (M3 concrete_deepseek — F1/F6/F8 Suite) ===\n");
    test_g01_abi_and_alignment();

    if (vulkan_context_init(&s_vk) != VULKAN_SUCCESS || bda_system_init(&s_vk) != 0) {
        fprintf(stderr, "FAIL: Vulkan 1.4 / BDA initialization failed\n");
        return 1;
    }

    test_g02_engram_roundtrip_and_corruption();
    test_g03_concrete_24_fidelity_and_vram();
    test_g04_concrete_promotion_and_n3l();
    test_g05_concrete_grid_scaling();
    test_g06_rve_l1_meta_parity_and_vram();
    test_g07_rve_l2_macro_and_engram();
    test_g08_vk_query_pool_timing();
    test_g09_failure_ablations();
    test_g10_boundaries_and_meso();
    test_g11_quats_bounds_and_determinism();

    vulkan_context_shutdown(&s_vk);
    if (s_fails != 0) {
        fprintf(stderr, "FAILED %d check(s) in test_concrete_deepseek\n", s_fails);
        return 1;
    }
    printf("=== ALL 11 GROUPS PASSED (test_concrete_deepseek) ===\n");
    return 0;
}
