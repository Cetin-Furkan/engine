#ifndef RVE_ENGRAM_H
#define RVE_ENGRAM_H

#include "meta/rve_meta_types.h"

typedef struct RveEngramBank {
    RveEngramFileHeader hdr;
    RveEngramEntryGpu   entries[RVE_ENGRAM_TOTAL];
    bool                from_file;
} RveEngramBank;

// Synthesize calibrated 4,140-entry ENGR0001 table analytically from RveSpec
void rve_engram_init_default(const RveSpec *spec, RveEngramBank *out);

// Populate and write ENGR0001 binary file from Level-0/1 simulation samples
[[nodiscard]] int rve_engram_export_file(const char *path, const RveSpec *spec,
                                         const RveEngramSample *samples, uint32_t sample_count);

// Load and strictly validate ENGR0001 binary file (rejects missing/corrupt with rc = -1)
[[nodiscard]] int rve_engram_load_file(const char *path, RveEngramBank *out);

uint32_t rve_engram_fnv1a(const void *data, size_t bytes);
uint16_t rve_f32_to_f16(float x);
uint32_t rve_pack_f16x2(float a, float b);

#endif /* RVE_ENGRAM_H */
