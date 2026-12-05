#include "gold/gold_app_engram.h"
#include "gold/gold_cpu.h"

static const uint32_t k_engram_primes[GOLD_ENGRAM_HEADS] = {
    GOLD_ENGRAM_P0, GOLD_ENGRAM_P1, GOLD_ENGRAM_P2, GOLD_ENGRAM_P3
};

static const uint32_t k_engram_bases[GOLD_ENGRAM_HEADS] = {
    0u,
    GOLD_ENGRAM_P0,
    GOLD_ENGRAM_P0 + GOLD_ENGRAM_P1,
    GOLD_ENGRAM_P0 + GOLD_ENGRAM_P1 + GOLD_ENGRAM_P2
};

static const uint32_t k_head_mul[GOLD_ENGRAM_HEADS][4] = {
    { 73856093u, 19349663u, 83492791u, 2971215073u },
    { 2654435761u, 2246822519u, 3266489917u, 668265263u },
    { 374761393u, 1597334677u, 3812015801u, 2860486313u },
    { 1103515245u, 1013904223u, 1664525u, 279470273u }
};

uint32_t gold_engram_pack_f16x2(float a, float b) {
    return (uint32_t)gold_f32_to_f16_rtne(a) | ((uint32_t)gold_f32_to_f16_rtne(b) << 16u);
}

uint32_t gold_engram_tag_sig(uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
    uint32_t h = (q0 * 2654435761u) ^ (q1 * 2246822519u) ^
                 (q2 * 3266489917u) ^ (q3 * 668265263u);
    h ^= h >> 16u;
    h *= 0x7FEB352Du;
    h ^= h >> 15u;
    h *= 0x846CA68Bu;
    h ^= h >> 16u;
    return h | 1u;
}

uint32_t gold_engram_head_base(uint32_t head) {
    return k_engram_bases[head & 3u];
}

uint32_t gold_engram_head_prime(uint32_t head) {
    return k_engram_primes[head & 3u];
}

uint32_t gold_engram_head_slot(uint32_t head, uint32_t q0, uint32_t q1,
                               uint32_t q2, uint32_t q3) {
    const uint32_t h = head & 3u;
    const uint32_t mix = (q0 * k_head_mul[h][0]) ^ (q1 * k_head_mul[h][1]) ^
                         (q2 * k_head_mul[h][2]) ^ (q3 * k_head_mul[h][3]);
    return k_engram_bases[h] + (mix % k_engram_primes[h]);
}

void gold_engram_insert_probed(GoldEngramEntry *entries,
                               uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3,
                               const GoldEngramEntry *val) {
    if (entries == nullptr || val == nullptr) {
        return;
    }
    const uint32_t sig = gold_engram_tag_sig(q0, q1, q2, q3);
    GoldEngramEntry e = *val;
    e.tag_sig = sig;

    for (uint32_t head = 0u; head < GOLD_ENGRAM_HEADS; ++head) {
        const uint32_t base  = k_engram_bases[head];
        const uint32_t prime = k_engram_primes[head];
        const uint32_t start = gold_engram_head_slot(head, q0, q1, q2, q3) - base;
        bool placed = false;
        for (uint32_t probe = 0u; probe < GOLD_ENGRAM_PROBE_MAX; ++probe) {
            const uint32_t idx = base + ((start + probe) % prime);
            if (entries[idx].count_w == 0u || entries[idx].tag_sig == sig) {
                entries[idx] = e;
                placed = true;
                break;
            }
        }
        if (!placed) {
            // Preserve priority of higher-count (empirical calibrated) entries over analytical defaults
            const uint32_t idx = base + start;
            if (e.count_w >= entries[idx].count_w) {
                entries[idx] = e;
            }
        }
    }
}
