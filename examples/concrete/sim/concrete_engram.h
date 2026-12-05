#ifndef CONCRETE_ENGRAM_H
#define CONCRETE_ENGRAM_H

#include "concrete.h"
#include <stddef.h>

typedef struct ConcreteEngramBank {
    ConcreteEngramHeader   hdr;
    ConcreteEngramEntryGpu entries[CONCRETE_ENGRAM_TOTAL];
    bool                   from_file;
} ConcreteEngramBank;

// Synthesize calibrated 4,140-entry ENGR0001 Physics Engram table from preset materials
void concrete_engram_init_default(ConcretePreset preset, const ConcreteMatGpu mats[PHASE_COUNT],
                                  ConcreteEngramBank *out);

// Load and strictly validate ENGR0001 binary file (magic, version, primes, size, FNV-1a checksum)
[[nodiscard]] int concrete_engram_load_file(const char *path, ConcreteEngramBank *out);

// Shared FNV-1a checksum & 4-head prime hash lookup helpers
uint32_t concrete_engram_fnv1a(const void *data, size_t bytes);
uint16_t concrete_f32_to_f16(float x);
float    concrete_f16_to_f32(uint16_t h);
uint32_t concrete_pack_f16x2(float a, float b);

#endif /* CONCRETE_ENGRAM_H */
