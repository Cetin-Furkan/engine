#ifndef ENGINE_GOLD_APP_ENGRAM_H
#define ENGINE_GOLD_APP_ENGRAM_H

#include <stddef.h>
#include <stdint.h>

// ============================================================================
// Unified ENGR0001 Physics Engram Hash/Packing Core (Gold App Library)
// Consolidates duplicated ENGR0001 hashing, FP16 packing, and open-addressing
// collision resolution shared between examples/concrete and examples/concrete_rve.
// ============================================================================

enum : uint32_t {
    GOLD_ENGRAM_HEADS    = 4u,
    GOLD_ENGRAM_P0       = 1021u,
    GOLD_ENGRAM_P1       = 1031u,
    GOLD_ENGRAM_P2       = 1039u,
    GOLD_ENGRAM_P3       = 1049u,
    GOLD_ENGRAM_TOTAL    = GOLD_ENGRAM_P0 + GOLD_ENGRAM_P1 + GOLD_ENGRAM_P2 + GOLD_ENGRAM_P3, // 4140
    GOLD_ENGRAM_PROBE_MAX = 8u,
};

typedef struct GoldEngramEntry {
    uint32_t tag_sig;
    uint32_t count_w;
    uint32_t pk_kg;     // f16x2 (k_eff_ratio, g_eff_ratio)
    uint32_t pk_sd;     // f16x2 (sy0_ratio, damage_rate)
    uint32_t pk_cr;     // f16x2 (crack_onset, itz_debond_ratio)
    uint32_t pk_aniso;  // f16x2 (aniso_xy, aniso_zy)
    float    c_eff_pa;
    uint32_t pad;
} GoldEngramEntry;

static_assert(sizeof(GoldEngramEntry) == 32u, "GoldEngramEntry must be 32 bytes");

[[nodiscard]] uint32_t gold_engram_pack_f16x2(float a, float b);
[[nodiscard]] uint32_t gold_engram_tag_sig(uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3);
[[nodiscard]] uint32_t gold_engram_head_slot(uint32_t head, uint32_t q0, uint32_t q1,
                                             uint32_t q2, uint32_t q3);
[[nodiscard]] uint32_t gold_engram_head_base(uint32_t head);
[[nodiscard]] uint32_t gold_engram_head_prime(uint32_t head);

// Open-addressing insert with linear probing (fixes >50% analytical key drops
// when 2048 keys are inserted into 1021..1049 prime tables!).
void gold_engram_insert_probed(GoldEngramEntry *entries,
                               uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3,
                               const GoldEngramEntry *val);

#endif /* ENGINE_GOLD_APP_ENGRAM_H */
