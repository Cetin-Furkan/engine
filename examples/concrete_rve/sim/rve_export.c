#include "sim/rve_export.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int rve_export_write_csv(const char *csv_path,
                         const RveGridConfig *cfg,
                         const RveGroundTruthFrame *global_frames,
                         const float (*frame_quats)[4],
                         uint32_t frame_count) {
    if (csv_path == nullptr || cfg == nullptr || global_frames == nullptr || frame_count == 0u) {
        return -1;
    }
    FILE *fc = fopen(csv_path, "w");
    if (fc == nullptr) {
        fprintf(stderr, "[concrete_rve] failed opening CSV '%s' for write\n", csv_path);
        return -1;
    }
    fprintf(fc,
            "step,sim_time_us,sxx_mpa,syy_mpa,szz_mpa,sxy_mpa,exx,eyy,ezz,gxy,"
            "theta,dilatation,p_mpa,vm_mpa,peak_stress_pa,effective_stiffness_pa,"
            "binder_damage_frac,d_binder,d_itz_sand,d_itz_stone,"
            "fabric_anisotropy,force_chain_anisotropy,qx,qy,qz,qw,ke_j,ee_j\n");
    float running_peak_pa = 0.0f;
    for (uint32_t i = 0u; i < frame_count; ++i) {
        const RveGroundTruthFrame *f = &global_frames[i];
        float s_track = (cfg->base_spec.load_mode == RVE_LOAD_DIRECT_SHEAR)
                      ? fabsf(f->stress_voigt[3])
                      : fabsf(f->stress_voigt[1]);
        if (s_track > running_peak_pa) running_peak_pa = s_track;
        float c_eff = (isfinite(f->c_eff_voigt21[6]) && f->c_eff_voigt21[6] > 0.0f)
                    ? f->c_eff_voigt21[6]
                    : (9.0f * cfg->base_spec.box.binder.bulk_K * cfg->base_spec.box.binder.shear_G) /
                      fmaxf(3.0f * cfg->base_spec.box.binder.bulk_K + cfg->base_spec.box.binder.shear_G, 1.0f);
        float qx = 0.0f, qy = 0.0f, qz = 0.0f, qw = 1.0f;
        if (frame_quats != nullptr) {
            float tx = frame_quats[i][0], ty = frame_quats[i][1];
            float tz = frame_quats[i][2], tw = frame_quats[i][3];
            float qn = sqrtf(tx * tx + ty * ty + tz * tz + tw * tw);
            if (qn > 1e-12f && isfinite(qn)) {
                qx = tx / qn; qy = ty / qn; qz = tz / qn; qw = tw / qn;
            }
        }
        fprintf(fc,
                "%llu,%.4f,%.6f,%.6f,%.6f,%.6f,%.7f,%.7f,%.7f,%.7f,"
                "%.7f,%.7f,%.6f,%.6f,%.3f,%.3f,"
                "%.5f,%.5f,%.5f,%.5f,"
                "%.5f,%.5f,%.6f,%.6f,%.6f,%.6f,%.6e,%.6e\n",
                (unsigned long long)f->step_index, f->sim_time_s * 1.0e6,
                f->stress_voigt[0] * 1.0e-6f, f->stress_voigt[1] * 1.0e-6f,
                f->stress_voigt[2] * 1.0e-6f, f->stress_voigt[3] * 1.0e-6f,
                f->strain_voigt[0], f->strain_voigt[1], f->strain_voigt[2], f->strain_voigt[3],
                f->volumetric_theta, f->volumetric_theta,
                f->hydrostatic_p_pa * 1.0e-6f, f->von_mises_pa * 1.0e-6f,
                running_peak_pa, c_eff,
                f->binder_mean_dmg, f->binder_mean_dmg,
                f->itz_sand_crack_frac, f->itz_stone_crack_frac,
                f->fabric_anisotropy, f->fabric_anisotropy,
                qx, qy, qz, qw, f->kinetic_energy_j, f->elastic_energy_j);
    }
    if (fclose(fc) != 0) {
        fprintf(stderr, "[concrete_rve] failed closing CSV '%s'\n", csv_path);
        return -1;
    }
    return 0;
}

int rve_export_write_all(const char *prefix,
                         const RveGridConfig *cfg,
                         uint32_t box_count,
                         uint32_t grain_count,
                         const RveGroundTruthFrame *global_frames,
                         uint32_t frame_count,
                         const RveGrainKinematics *final_kinematics,
                         const RveEngramSample *engrams,
                         uint32_t engram_count,
                         double gpu_ms_per_step) {
    if (prefix == nullptr || cfg == nullptr || global_frames == nullptr || frame_count == 0u) {
        return -1;
    }

    char path[512];

    // 1. Binary .rvegt
    snprintf(path, sizeof path, "%s.rvegt", prefix);
    FILE *fb = fopen(path, "wb");
    if (fb == nullptr) return -1;
    RveExportHeader hdr = {
        .magic        = { 'R','V','E','G','T','0','0','1' },
        .version      = 1u,
        .box_count    = box_count,
        .grain_count  = grain_count,
        .frame_count  = frame_count,
        .engram_count = engram_count,
        .load_mode    = (uint32_t)cfg->base_spec.load_mode,
        .binder_class = (uint32_t)cfg->base_spec.box.binder_strength,
        .box_size_m   = cfg->base_spec.box.box_size_m,
        .dt_s         = cfg->base_spec.dt_s,
        .nx           = cfg->nx,
        .ny           = cfg->ny,
        .nz           = cfg->nz,
    };
    fwrite(&hdr, sizeof(hdr), 1u, fb);
    fwrite(global_frames, sizeof(RveGroundTruthFrame), frame_count, fb);
    if (grain_count > 0u && final_kinematics != nullptr) {
        fwrite(final_kinematics, sizeof(RveGrainKinematics), grain_count, fb);
    }
    if (engram_count > 0u && engrams != nullptr) {
        fwrite(engrams, sizeof(RveEngramSample), engram_count, fb);
    }
    fclose(fb);

    // 2. CSV trajectory
    snprintf(path, sizeof path, "%s.csv", prefix);
    if (rve_export_write_csv(path, cfg, global_frames, nullptr, frame_count) != 0) {
        return -1;
    }

    // 3. JSON summary
    snprintf(path, sizeof path, "%s.json", prefix);
    FILE *fj = fopen(path, "w");
    if (fj == nullptr) return -1;
    const RveGroundTruthFrame *last = &global_frames[frame_count - 1u];
    float peak_syy_mpa = 0.0f;
    for (uint32_t i = 0u; i < frame_count; ++i) {
        float syy = fabsf(global_frames[i].stress_voigt[1]) * 1.0e-6f;
        if (syy > peak_syy_mpa) peak_syy_mpa = syy;
    }
    fprintf(fj,
            "{\n"
            "  \"magic\": \"RVEGT001\",\n"
            "  \"grid\": [%u, %u, %u],\n"
            "  \"box_count\": %u,\n"
            "  \"grain_count\": %u,\n"
            "  \"load_mode\": \"%s\",\n"
            "  \"binder\": \"%s\",\n"
            "  \"adhesion_sand\": %.3f,\n"
            "  \"adhesion_stone\": %.3f,\n"
            "  \"steps\": %llu,\n"
            "  \"sim_time_us\": %.4f,\n"
            "  \"gpu_ms_per_step\": %.5f,\n"
            "  \"peak_axial_stress_mpa\": %.4f,\n"
            "  \"final_stress_mpa\": [%.4f, %.4f, %.4f, %.4f, %.4f, %.4f],\n"
            "  \"final_strain\": [%.6f, %.6f, %.6f, %.6f, %.6f, %.6f],\n"
            "  \"binder_mean_dmg\": %.5f,\n"
            "  \"itz_sand_crack_frac\": %.5f,\n"
            "  \"itz_stone_crack_frac\": %.5f,\n"
            "  \"fabric_anisotropy\": %.5f\n"
            "}\n",
            cfg->nx, cfg->ny, cfg->nz, box_count, grain_count,
            rve_load_mode_name(cfg->base_spec.load_mode),
            rve_binder_strength_name(cfg->base_spec.box.binder_strength),
            cfg->base_spec.box.adhesion.adhesion_sand,
            cfg->base_spec.box.adhesion.adhesion_stone,
            (unsigned long long)last->step_index, last->sim_time_s * 1.0e6, gpu_ms_per_step,
            peak_syy_mpa,
            last->stress_voigt[0]*1e-6f, last->stress_voigt[1]*1e-6f, last->stress_voigt[2]*1e-6f,
            last->stress_voigt[3]*1e-6f, last->stress_voigt[4]*1e-6f, last->stress_voigt[5]*1e-6f,
            last->strain_voigt[0], last->strain_voigt[1], last->strain_voigt[2],
            last->strain_voigt[3], last->strain_voigt[4], last->strain_voigt[5],
            last->binder_mean_dmg, last->itz_sand_crack_frac, last->itz_stone_crack_frac,
            last->fabric_anisotropy);
    fclose(fj);
    return 0;
}

int rve_export_read_rvegt(const char *path,
                          RveExportHeader *out_hdr,
                          RveGroundTruthFrame **out_frames,
                          RveGrainKinematics **out_kin,
                          RveEngramSample **out_engrams) {
    if (path == nullptr || out_hdr == nullptr) return -1;
    *out_hdr = (RveExportHeader){0};
    FILE *f = fopen(path, "rb");
    if (f == nullptr) return -1;

    RveExportHeader hdr = {0};
    if (fread(&hdr, sizeof(hdr), 1u, f) != 1u ||
        memcmp(hdr.magic, "RVEGT001", 8) != 0 ||
        hdr.version != 1u ||
        hdr.frame_count == 0u || hdr.frame_count > 10000000u ||
        hdr.box_count == 0u || hdr.box_count > 4096u ||
        hdr.nx == 0u || hdr.ny == 0u || hdr.nz == 0u ||
        (uint64_t)hdr.nx * (uint64_t)hdr.ny * (uint64_t)hdr.nz != (uint64_t)hdr.box_count ||
        hdr.grain_count > 65536u || hdr.engram_count > 10000000u ||
        hdr.load_mode >= RVE_LOAD_COUNT || hdr.binder_class > RVE_BINDER_CUSTOM ||
        !isfinite(hdr.box_size_m) || hdr.box_size_m <= 0.0f ||
        !isfinite(hdr.dt_s) || hdr.dt_s <= 0.0f) {
        fclose(f);
        return -1;
    }

    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return -1;
    }
    long file_len = ftell(f);
    if (file_len < 0 || fseek(f, (long)sizeof(hdr), SEEK_SET) != 0) {
        fclose(f);
        return -1;
    }
    uint64_t payload_bytes =
        (uint64_t)hdr.frame_count  * (uint64_t)sizeof(RveGroundTruthFrame) +
        (uint64_t)hdr.grain_count  * (uint64_t)sizeof(RveGrainKinematics) +
        (uint64_t)hdr.engram_count * (uint64_t)sizeof(RveEngramSample);
    if ((uint64_t)sizeof(hdr) + payload_bytes > (uint64_t)file_len) {
        fclose(f);
        return -1;
    }

    RveGroundTruthFrame *fr = calloc(hdr.frame_count, sizeof(RveGroundTruthFrame));
    RveGrainKinematics  *kn = calloc(hdr.grain_count > 0u ? hdr.grain_count : 1u, sizeof(RveGrainKinematics));
    RveEngramSample     *en = calloc(hdr.engram_count > 0u ? hdr.engram_count : 1u, sizeof(RveEngramSample));
    if (!fr || !kn || !en) {
        free(fr); free(kn); free(en); fclose(f); return -1;
    }
    if (fread(fr, sizeof(RveGroundTruthFrame), hdr.frame_count, f) != hdr.frame_count) {
        free(fr); free(kn); free(en); fclose(f); return -1;
    }
    if (hdr.grain_count > 0u && fread(kn, sizeof(RveGrainKinematics), hdr.grain_count, f) != hdr.grain_count) {
        free(fr); free(kn); free(en); fclose(f); return -1;
    }
    if (hdr.engram_count > 0u && fread(en, sizeof(RveEngramSample), hdr.engram_count, f) != hdr.engram_count) {
        free(fr); free(kn); free(en); fclose(f); return -1;
    }
    fclose(f);
    *out_hdr = hdr;
    if (out_frames)  *out_frames  = fr; else free(fr);
    if (out_kin)     *out_kin     = kn; else free(kn);
    if (out_engrams) *out_engrams = en; else free(en);
    return 0;
}
