#include "meta/rve_engram.h"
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

uint32_t rve_engram_fnv1a(const void *data, size_t bytes) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t h = 2166136261u;
    for (size_t i = 0u; i < bytes; ++i) {
        h ^= (uint32_t)p[i];
        h *= 16777619u;
    }
    return h;
}

uint16_t rve_f32_to_f16(float x) {
    if (!isfinite(x)) return 0u;
    uint32_t bits = 0u;
    memcpy(&bits, &x, sizeof(bits));
    uint32_t sign = (bits >> 16u) & 0x8000u;
    int32_t  exp  = (int32_t)((bits >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift  = (uint32_t)(14 - exp);
        uint32_t half_m = mant >> shift;
        uint32_t rem    = mant & ((1u << shift) - 1u);
        uint32_t half_b = 1u << (shift - 1u);
        if (rem > half_b || (rem == half_b && (half_m & 1u) != 0u)) {
            half_m += 1u;
        }
        return (uint16_t)(sign | half_m);
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7BFFu);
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

uint32_t rve_pack_f16x2(float a, float b) {
    return (uint32_t)rve_f32_to_f16(a) | ((uint32_t)rve_f32_to_f16(b) << 16u);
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

void rve_engram_init_default(const RveSpec *spec, RveEngramBank *out) {
    if (spec == nullptr || out == nullptr) return;
    memset(out, 0, sizeof(*out));

    float E_pa = (9.0f * spec->box.binder.bulk_K * spec->box.binder.shear_G) /
                 fmaxf(3.0f * spec->box.binder.bulk_K + spec->box.binder.shear_G, 1.0f);
    float E_gpa = E_pa * 1.0e-9f;
    float Gf    = spec->box.binder.fracture_Gf;
    float sy0   = spec->box.binder.yield_shear;
    float adh_sa = spec->box.adhesion.adhesion_sand;
    float adh_st = spec->box.adhesion.adhesion_stone;
    float adh_min = fminf(adh_sa, adh_st);

    out->hdr = (RveEngramFileHeader){
        .magic             = { 'E','N','G','R','0','0','0','1' },
        .version           = 1u,
        .num_heads         = RVE_ENGRAM_HEADS,
        .table_primes      = { k_primes[0], k_primes[1], k_primes[2], k_primes[3] },
        .total_entries     = RVE_ENGRAM_TOTAL,
        .sample_count      = 0u,
        .flags             = 0u,
        .default_E_gpa     = E_gpa,
        .default_Gf        = Gf,
        .default_adh_sand  = adh_sa,
        .default_adh_stone = adh_st,
    };

    // Insert active binder_strength class FIRST (512 keys -> 50% load, >99.6% hit rate via 4-probe open addressing),
    // then backfill secondary binder classes into remaining open slots up to ~82% load without evicting active keys.
    const uint32_t active_cls = (uint32_t)spec->box.binder_strength & 3u;
    uint32_t head_used[4] = { 0u, 0u, 0u, 0u };
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        for (uint32_t p_cls = 0u; p_cls < 4u; ++p_cls) {
            if ((pass == 0u) != (p_cls == active_cls)) {
                continue;
            }
            for (uint32_t lmode = 0u; lmode < 4u; ++lmode) {
                for (uint32_t th_bin = 0u; th_bin < 16u; ++th_bin) {
                    float theta_mag = (float)th_bin * 0.0005f;
                    for (uint32_t d_bin = 0u; d_bin < 8u; ++d_bin) {
                        float d_approx = (float)d_bin * 0.12f;
                        float k_ratio  = fmaxf(1.0f - 0.18f * d_approx, 0.25f);
                        float g_ratio  = fmaxf(1.0f - 0.22f * d_approx, 0.20f);
                        float pl_eq    = (theta_mag > sy0) ? ((theta_mag - sy0) * 0.45f) : 0.0f;
                        float onset    = sy0 * (0.90f + 1.10f * adh_min);

                        uint32_t q0 = (p_cls & 3u) | ((lmode & 3u) << 4u);
                        uint32_t q1 = th_bin;
                        uint32_t q2 = d_bin;
                        uint32_t q3 = (uint32_t)lroundf(fminf(fmaxf(E_gpa, 1.0f), 60.0f));
                        uint32_t sig = engram_tag_sig(q0, q1, q2, q3);

                        RveEngramEntryGpu entry = {
                            .tag_sig   = sig,
                            .count_w   = 1u,
                            .stiff_pk  = rve_pack_f16x2(k_ratio, g_ratio),
                            .dmg_pk    = rve_pack_f16x2(d_approx * 0.85f, d_approx),
                            .plast_pk  = rve_pack_f16x2(pl_eq, -0.15f * d_approx),
                            .thresh_pk = rve_pack_f16x2(onset, 0.25f + 0.35f * d_approx),
                            .stress_pk = {
                                rve_pack_f16x2(1.0f, 1.0f),
                                rve_pack_f16x2(adh_min, 0.92f),
                            },
                        };
                        for (uint32_t h = 0u; h < 4u; ++h) {
                            if (pass == 1u && head_used[h] * 100u >= k_primes[h] * 82u) {
                                continue;
                            }
                            uint32_t base = engram_head_slot(h, q0, q1, q2, q3) - k_offsets[h];
                            for (uint32_t probe = 0u; probe < 4u; ++probe) {
                                uint32_t slot = k_offsets[h] + ((base + probe) % k_primes[h]);
                                if (out->entries[slot].count_w == 0u) {
                                    out->entries[slot] = entry;
                                    head_used[h]++;
                                    break;
                                }
                                if (out->entries[slot].tag_sig == sig) {
                                    out->entries[slot] = entry;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    out->hdr.checksum_fnv1a = rve_engram_fnv1a(out->entries, sizeof(out->entries));
    out->from_file = false;
}

int rve_engram_export_file(const char *path, const RveSpec *spec,
                           const RveEngramSample *samples, uint32_t sample_count) {
    if (path == nullptr || *path == '\0' || spec == nullptr) {
        return -1;
    }

    RveEngramBank bank;
    rve_engram_init_default(spec, &bank);
    bank.hdr.sample_count = sample_count;
    bank.hdr.flags        = (sample_count > 0u) ? 1u : 0u;

    // Overlay calibrated Level-0 RveEngramSample trajectories with +-2 strain bin Gaussian smoothing
    for (uint32_t s = 0u; s < sample_count && samples != nullptr; ++s) {
        const RveEngramSample *em = &samples[s];
        float th = fabsf(em->strain_voigt[0] + em->strain_voigt[1] + em->strain_voigt[2]);
        float dmg = fmaxf(em->d_binder, fmaxf(em->d_itz_sand, em->d_itz_stone));
        uint32_t th_c = (uint32_t)fminf(fmaxf(floorf(th / 0.0005f), 0.0f), 15.0f);
        uint32_t dm_c = (uint32_t)fminf(fmaxf(floorf(dmg / 0.12f), 0.0f), 7.0f);

        float E_pa = (9.0f * spec->box.binder.bulk_K * spec->box.binder.shear_G) /
                     fmaxf(3.0f * spec->box.binder.bulk_K + spec->box.binder.shear_G, 1.0f);
        float c11_0 = spec->box.binder.bulk_K + (4.0f / 3.0f) * spec->box.binder.shear_G;
        float k_rat = fminf(fmaxf(em->c_eff_diag[0] / fmaxf(c11_0, 1.0f), 0.35f), 1.65f);
        float g_rat = fminf(fmaxf(em->c_eff_diag[3] / fmaxf(spec->box.binder.shear_G, 1.0f), 0.30f), 1.65f);
        float onset = (em->debond_onset_strain > 1.0e-5f) ? em->debond_onset_strain : (spec->box.binder.yield_shear * 1.4f);
        uint32_t q3 = (uint32_t)lroundf(fminf(fmaxf(E_pa * 1.0e-9f, 1.0f), 60.0f));

        for (int dt = -2; dt <= 2; ++dt) {
            int tb = (int)th_c + dt;
            if (tb < 0 || tb > 15) continue;
            uint32_t q0 = (em->binder_class & 3u) | ((em->load_mode & 3u) << 4u);
            uint32_t q1 = (uint32_t)tb;
            uint32_t q2 = dm_c;
            uint32_t sig = engram_tag_sig(q0, q1, q2, q3);
            RveEngramEntryGpu entry = {
                .tag_sig   = sig,
                .count_w   = (dt == 0) ? 4u : 2u,
                .stiff_pk  = rve_pack_f16x2(k_rat, g_rat),
                .dmg_pk    = rve_pack_f16x2(em->d_binder, fmaxf(em->d_itz_sand, em->d_itz_stone)),
                .plast_pk  = rve_pack_f16x2(em->plastic_eq, em->softening_slope * 1.0e-9f),
                .thresh_pk = rve_pack_f16x2(onset, em->fabric_anisotropy),
                .stress_pk = {
                    rve_pack_f16x2(1.0f, 1.0f),
                    rve_pack_f16x2(fminf(em->adhesion_sand, em->adhesion_stone), 0.96f),
                },
            };
            for (uint32_t h = 0u; h < 4u; ++h) {
                uint32_t base = engram_head_slot(h, q0, q1, q2, q3) - k_offsets[h];
                bool placed = false;
                for (uint32_t probe = 0u; probe < 4u; ++probe) {
                    uint32_t slot = k_offsets[h] + ((base + probe) % k_primes[h]);
                    if (bank.entries[slot].count_w == 0u || bank.entries[slot].tag_sig == sig) {
                        bank.entries[slot] = entry;
                        placed = true;
                        break;
                    }
                }
                if (!placed) {
                    bank.entries[k_offsets[h] + base] = entry;
                }
            }
        }
    }

    bank.hdr.checksum_fnv1a = rve_engram_fnv1a(bank.entries, sizeof(bank.entries));

    FILE *f = fopen(path, "wb");
    if (f == nullptr) {
        fprintf(stderr, "[rve_engram] cannot write '%s'\n", path);
        return -1;
    }
    size_t w1 = fwrite(&bank.hdr, sizeof(bank.hdr), 1u, f);
    size_t w2 = fwrite(bank.entries, sizeof(bank.entries), 1u, f);
    int c_rc  = fclose(f);
    if (w1 != 1u || w2 != 1u || c_rc != 0) {
        fprintf(stderr, "[rve_engram] write failure on '%s'\n", path);
        return -1;
    }
    return 0;
}

int rve_engram_load_file(const char *path, RveEngramBank *out) {
    if (path == nullptr || *path == '\0' || out == nullptr) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    FILE *f = fopen(path, "rb");
    if (f == nullptr) {
        fprintf(stderr, "[rve_engram] cannot open '%s'\n", path);
        return -1;
    }
    RveEngramFileHeader hdr = {0};
    if (fread(&hdr, sizeof(hdr), 1u, f) != 1u ||
        memcmp(hdr.magic, "ENGR0001", 8u) != 0 ||
        hdr.version != 1u ||
        hdr.num_heads != RVE_ENGRAM_HEADS ||
        hdr.total_entries != RVE_ENGRAM_TOTAL ||
        hdr.table_primes[0] != k_primes[0] ||
        hdr.table_primes[1] != k_primes[1] ||
        hdr.table_primes[2] != k_primes[2] ||
        hdr.table_primes[3] != k_primes[3] ||
        !isfinite(hdr.default_E_gpa) || hdr.default_E_gpa <= 0.0f) {
        fprintf(stderr, "[rve_engram] invalid ENGR0001 header in '%s'\n", path);
        fclose(f);
        return -1;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return -1;
    }
    long fsz = ftell(f);
    const long expected = (long)(sizeof(RveEngramFileHeader) + sizeof(out->entries));
    if (fsz != expected || fseek(f, (long)sizeof(RveEngramFileHeader), SEEK_SET) != 0) {
        fprintf(stderr, "[rve_engram] invalid ENGR0001 file size in '%s'\n", path);
        fclose(f);
        return -1;
    }
    if (fread(out->entries, sizeof(out->entries), 1u, f) != 1u) {
        fprintf(stderr, "[rve_engram] failed reading entries in '%s'\n", path);
        fclose(f);
        return -1;
    }
    fclose(f);

    uint32_t csum = rve_engram_fnv1a(out->entries, sizeof(out->entries));
    if (csum != hdr.checksum_fnv1a) {
        fprintf(stderr, "[rve_engram] checksum mismatch in '%s'\n", path);
        memset(out, 0, sizeof(*out));
        return -1;
    }
    out->hdr = hdr;
    out->from_file = true;
    return 0;
}
