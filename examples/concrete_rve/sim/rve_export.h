#ifndef RVE_EXPORT_H
#define RVE_EXPORT_H

#include "rve_spec.h"

typedef struct RveExportHeader {
    char     magic[8];        // "RVEGT001"
    uint32_t version;         // 1u
    uint32_t box_count;       // nx * ny * nz
    uint32_t grain_count;     // total grains
    uint32_t frame_count;     // number of recorded global frames
    uint32_t engram_count;    // number of recorded engram samples
    uint32_t load_mode;
    uint32_t binder_class;
    float    box_size_m;
    float    dt_s;
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t pad[2];
} RveExportHeader;
static_assert(sizeof(RveExportHeader) == 64u, "RveExportHeader must be 64B");

[[nodiscard]] int rve_export_write_all(const char *prefix,
                                       const RveGridConfig *cfg,
                                       uint32_t box_count,
                                       uint32_t grain_count,
                                       const RveGroundTruthFrame *global_frames,
                                       uint32_t frame_count,
                                       const RveGrainKinematics *final_kinematics,
                                       const RveEngramSample *engrams,
                                       uint32_t engram_count,
                                       double gpu_ms_per_step);

[[nodiscard]] int rve_export_write_csv(const char *csv_path,
                                       const RveGridConfig *cfg,
                                       const RveGroundTruthFrame *global_frames,
                                       const float (*frame_quats)[4],
                                       uint32_t frame_count);

[[nodiscard]] int rve_export_read_rvegt(const char *path,
                                      RveExportHeader *out_hdr,
                                      RveGroundTruthFrame **out_frames,
                                      RveGrainKinematics **out_kin,
                                      RveEngramSample **out_engrams);

#endif /* RVE_EXPORT_H */
