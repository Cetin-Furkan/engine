#include "sim/concrete_engram.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static const uint32_t k_primes[4]  = { 1021u, 1031u, 1039u, 1049u };
static const uint32_t k_offsets[4] = { 0u, 1021u, 2052u, 3091u };
static const uint32_t k_head_mul[4][4] = {
    { 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du, 0x27D4EB2Fu },
    { 0x165667B1u, 0xD3A2646Cu, 0xFD7046C5u, 0xB55A4F09u },
    { 0x517CC1B7u, 0x27220A95u, 0x94D049BBu, 0xBF58476Du },
    { 0x369DEA0Fu, 0x8F14293Du, 0x6C8E9CF5u, 0xE121E235u },
};

uint32_t concrete_engram_fnv1a(const void *data, size_t bytes) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t h = 2166136261u;
    for (size_t i = 0u; i < bytes; ++i) {
        h ^= (uint32_t)p[i];
        h *= 16777619u;
    }
    return h;
}

uint16_t concrete_f32_to_f16(float x) {
    if (!isfinite(x)) return 0u;
    uint32_t bits = 0u;
    memcpy(&bits, &x, sizeof(bits));
    uint32_t sign = (bits >> 16u) & 0x8000u;
    int32_t  exp  = (int32_t)((bits >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_m = mant >> shift;
        uint32_t rem    = mant & ((1u << shift) - 1u);
        uint32_t half_b = 1u << (shift - 1u);
        if (rem > half_b || (rem == half_b && (half_m & 1u) != 0u)) {
            half_m += 1u;
        }
        return (uint16_t)(sign | half_m);
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7BFFu); // Clamp to max finite f16
    }
    uint32_t lsb   = (mant >> 13u) & 1u;
    uint32_t round = mant + 0x00000FFFu + lsb;
    if ((round & 0x00800000u) != 0u) {
        round = 0u;
        exp += 1;
        if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10u) | (round >> 13u));
}

float concrete_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16u;
    uint32_t exp  = (uint32_t)((h >> 10u) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t out  = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            exp = 127u - 15u + 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1u;
                exp--;
            }
            mant &= 0x03FFu;
            out = sign | (exp << 23u) | (mant << 13u);
        }
    } else if (exp == 31u) {
        out = sign | (0xFFu << 23u) | (mant << 13u);
    } else {
        out = sign | ((exp - 15u + 127u) << 23u) | (mant << 13u);
    }
    float f = 0.0f;
    memcpy(&f, &out, sizeof(f));
    return f;
}

uint32_t concrete_pack_f16x2(float a, float b) {
    return (uint32_t)concrete_f32_to_f16(a) | ((uint32_t)concrete_f32_to_f16(b) << 16u);
}

static uint32_t engram_tag_sig(uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
    uint32_t h = q0 * 0x9E3779B1u ^ q1 * 0x85EBCA77u ^ q2 * 0xC2B2AE3Du ^ q3 * 0x27D4EB2Fu;
    h ^= h >> 16u;
    h *= 0x7FEB352Du;
    h ^= h >> 15u;
    return h | 1u;
}

static uint32_t engram_head_slot(uint32_t head, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
    uint32_t h = (q0 * k_head_mul[head][0]) ^
                 (q1 * k_head_mul[head][1]) ^
                 (q2 * k_head_mul[head][2]) ^
                 (q3 * k_head_mul[head][3]);
    h ^= h >> 15u;
    return k_offsets[head] + (h % k_primes[head]);
}

void concrete_engram_init_default(ConcretePreset preset, const ConcreteMatGpu mats[PHASE_COUNT],
                                  ConcreteEngramBank *out) {
    if (out == nullptr || mats == nullptr) return;
    memset(out, 0, sizeof(*out));

    const float E_gpa = mats[PHASE_CEMENT].young_E * 1.0e-9f;
    const float Gf    = mats[PHASE_CEMENT].fracture_Gf;
    const float sy0   = mats[PHASE_CEMENT].yield_shear;

    out->hdr = (ConcreteEngramHeader){
        .magic             = { 'E','N','G','R','0','0','0','1' },
        .version           = 1u,
        .num_heads         = CONCRETE_ENGRAM_HEADS,
        .table_primes      = { k_primes[0], k_primes[1], k_primes[2], k_primes[3] },
        .total_entries     = CONCRETE_ENGRAM_TOTAL,
        .sample_count      = 0u,
        .flags             = 0u,
        .default_E_gpa     = E_gpa,
        .default_Gf        = Gf,
        .default_adh_sand  = 0.72f,
        .default_adh_stone = 0.42f,
    };

    // Populate 4-head prime-hashed constitutive manifold across (phase_motif, load_mode, theta_bin, dmg_bin)
    // Key encoding matches pd_nsa_cmp_engram.comp.slang!
    uint32_t p_class = (uint32_t)preset;
    for (uint32_t lmode = 0u; lmode < 4u; ++lmode) {
        for (uint32_t th_bin = 0u; th_bin < 16u; ++th_bin) {
            float theta_mag = (float)th_bin * 0.0005f;
            for (uint32_t d_bin = 0u; d_bin < 8u; ++d_bin) {
                float d_approx = (float)d_bin * 0.12f;
                float k_ratio  = 1.0f - 0.18f * d_approx;
                float g_ratio  = 1.0f - 0.22f * d_approx;
                if (k_ratio < 0.25f) k_ratio = 0.25f;
                if (g_ratio < 0.20f) g_ratio = 0.20f;
                float pl_eq = (theta_mag > sy0) ? ((theta_mag - sy0) * 0.45f) : 0.0f;

                uint32_t q0 = (p_class & 3u) | ((lmode & 3u) << 4u);
                uint32_t q1 = th_bin;
                uint32_t q2 = d_bin;
                uint32_t q3 = (uint32_t)lroundf(fminf(fmaxf(E_gpa, 1.0f), 60.0f));
                uint32_t sig = engram_tag_sig(q0, q1, q2, q3);

                ConcreteEngramEntryGpu entry = {
                    .tag_sig   = sig,
                    .count_w   = 1u,
                    .stiff_pk  = concrete_pack_f16x2(k_ratio, g_ratio),
                    .dmg_pk    = concrete_pack_f16x2(d_approx * 0.85f, d_approx),
                    .plast_pk  = concrete_pack_f16x2(pl_eq, -0.15f * d_approx),
                    .thresh_pk = concrete_pack_f16x2(sy0 * 1.4f, 0.25f + 0.35f * d_approx),
                    .stress_pk = {
                        concrete_pack_f16x2(1.0f, 1.0f),
                        concrete_pack_f16x2(0.42f, 0.92f),
                    },
                };
                for (uint32_t h = 0u; h < 4u; ++h) {
                    uint32_t base = engram_head_slot(h, q0, q1, q2, q3) - k_offsets[h];
                    for (uint32_t probe = 0u; probe < 4u; ++probe) {
                        uint32_t slot = k_offsets[h] + ((base + probe) % k_primes[h]);
                        if (out->entries[slot].count_w == 0u || out->entries[slot].tag_sig == sig) {
                            out->entries[slot] = entry;
                            break;
                        }
                    }
                }
            }
        }
    }

    out->hdr.checksum_fnv1a = concrete_engram_fnv1a(out->entries, sizeof(out->entries));
    out->from_file = false;
}

int concrete_engram_load_file(const char *path, ConcreteEngramBank *out) {
    if (path == nullptr || *path == '\0' || out == nullptr) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    FILE *f = fopen(path, "rb");
    if (f == nullptr) {
        fprintf(stderr, "[concrete_engram] cannot open engram file '%s'\n", path);
        return -1;
    }

    ConcreteEngramHeader hdr = {0};
    if (fread(&hdr, sizeof(hdr), 1u, f) != 1u) {
        fprintf(stderr, "[concrete_engram] truncated header in '%s'\n", path);
        fclose(f);
        return -1;
    }
    if (memcmp(hdr.magic, "ENGR0001", 8u) != 0 ||
        hdr.version != 1u ||
        hdr.num_heads != CONCRETE_ENGRAM_HEADS ||
        hdr.total_entries != CONCRETE_ENGRAM_TOTAL ||
        hdr.table_primes[0] != k_primes[0] ||
        hdr.table_primes[1] != k_primes[1] ||
        hdr.table_primes[2] != k_primes[2] ||
        hdr.table_primes[3] != k_primes[3] ||
        !isfinite(hdr.default_E_gpa) || hdr.default_E_gpa <= 0.0f) {
        fprintf(stderr, "[concrete_engram] invalid ENGR0001 header in '%s'\n", path);
        fclose(f);
        return -1;
    }

    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return -1;
    }
    long fsz = ftell(f);
    const long expected = (long)(sizeof(ConcreteEngramHeader) + sizeof(out->entries));
    if (fsz != expected || fseek(f, (long)sizeof(ConcreteEngramHeader), SEEK_SET) != 0) {
        fprintf(stderr, "[concrete_engram] invalid file size in '%s' (got %ld, expected %ld)\n",
                path, fsz, expected);
        fclose(f);
        return -1;
    }

    if (fread(out->entries, sizeof(out->entries), 1u, f) != 1u) {
        fprintf(stderr, "[concrete_engram] failed reading entries in '%s'\n", path);
        fclose(f);
        return -1;
    }
    fclose(f);

    uint32_t csum = concrete_engram_fnv1a(out->entries, sizeof(out->entries));
    if (csum != hdr.checksum_fnv1a) {
        fprintf(stderr, "[concrete_engram] checksum mismatch in '%s' (got 0x%08x, expected 0x%08x)\n",
                path, csum, hdr.checksum_fnv1a);
        memset(out, 0, sizeof(*out));
        return -1;
    }

    out->hdr = hdr;
    out->from_file = true;
    return 0;
}
