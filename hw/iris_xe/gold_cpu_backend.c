#include "gold/gold_cpu.h"

#include <immintrin.h>
#include <math.h>
#include <string.h>

// ============================================================================
// Intel Core i7-1165G7 (Tiger Lake) + Intel Iris Xe (TGL GT2) Hardware-Aware
// Gold CPU Backend.
//
// Exploits:
//   - MOVDIR64B     : Single-instruction 64-byte atomic write (no RFO fetch)
//   - AVX-512F/BW/VL: 16-wide u32 & 8-wide u64 search masks, 64B ASCII scan,
//                     non-temporal 64B streaming zeroing, 4-wide FMA mat3x4
//   - BMI1 / BMI2   : Single-cycle TZCNT, PDEP / PEXT Morton Z-order codecs
//   - F16C          : Hardware VCVTPS2PH (RTNE) / VCVTPH2PS binary16 codecs
//   - SSE4.2 CRC32C : ~20+ GB/s hardware Castagnoli CRC32C
// ============================================================================

const char *gold_profile_name(void) {
    return ENG_HW_TARGET_NAME;
}

const char *gold_profile_desc(void) {
    return ENG_HW_TARGET_DESC;
}

void gold_store64_atomic(void *dst_aligned64, const void *src_aligned64) {
#if defined(__MOVDIR64B__)
    // Single-instruction 64-byte direct write-combining atomic store.
    _movdir64b(dst_aligned64, src_aligned64);
    _mm_sfence();
#elif defined(__AVX512F__)
    const __m512i v = _mm512_loadu_si512(src_aligned64);
    _mm512_store_si512(dst_aligned64, v);
    __atomic_thread_fence(__ATOMIC_RELEASE);
#else
    memcpy(dst_aligned64, src_aligned64, 64u);
    __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
}

void gold_zero64(void *dst) {
#if defined(__AVX512F__)
    _mm512_storeu_si512(dst, _mm512_setzero_si512());
#elif defined(__AVX2__)
    const __m256i z = _mm256_setzero_si256();
    _mm256_storeu_si256((__m256i *)dst, z);
    _mm256_storeu_si256((__m256i *)((uint8_t *)dst + 32u), z);
#else
    memset(dst, 0, 64u);
#endif
}

void gold_zero_nt(void *dst, size_t bytes) {
    if (dst == nullptr || bytes == 0u) {
        return;
    }
#if defined(__AVX512F__)
    uint8_t *p = (uint8_t *)dst;
    const uintptr_t addr = (uintptr_t)p;
    const size_t head = (64u - (addr & 63u)) & 63u;
    if (bytes < 4096u || head >= bytes) {
        memset(dst, 0, bytes);
        return;
    }
    if (head > 0u) {
        memset(p, 0, head);
        p += head;
        bytes -= head;
    }
    const __m512i zero = _mm512_setzero_si512();
    while (bytes >= 256u) {
        _mm512_stream_si512((__m512i *)(p +   0u), zero);
        _mm512_stream_si512((__m512i *)(p +  64u), zero);
        _mm512_stream_si512((__m512i *)(p + 128u), zero);
        _mm512_stream_si512((__m512i *)(p + 192u), zero);
        p += 256u;
        bytes -= 256u;
    }
    while (bytes >= 64u) {
        _mm512_stream_si512((__m512i *)p, zero);
        p += 64u;
        bytes -= 64u;
    }
    _mm_sfence();
    if (bytes > 0u) {
        memset(p, 0, bytes);
    }
#else
    memset(dst, 0, bytes);
#endif
}

uint32_t gold_find_u32(const uint32_t *arr, uint32_t count, uint32_t needle) {
    uint32_t i = 0u;
#if defined(__AVX512F__)
    const __m512i vneedle = _mm512_set1_epi32((int)needle);
    for (; i + 16u <= count; i += 16u) {
        const __m512i v = _mm512_loadu_si512((const void *)(arr + i));
        const __mmask16 m = _mm512_cmpeq_epi32_mask(v, vneedle);
        if (m != 0u) {
            return i + (uint32_t)_tzcnt_u32((uint32_t)m);
        }
    }
#endif
    for (; i < count; ++i) {
        if (arr[i] == needle) {
            return i;
        }
    }
    return UINT32_MAX;
}

uint32_t gold_find_u64(const uint64_t *arr, uint32_t count, uint64_t needle) {
    uint32_t i = 0u;
#if defined(__AVX512F__)
    const __m512i vneedle = _mm512_set1_epi64((long long)needle);
    for (; i + 8u <= count; i += 8u) {
        const __m512i v = _mm512_loadu_si512((const void *)(arr + i));
        const __mmask8 m = _mm512_cmpeq_epi64_mask(v, vneedle);
        if (m != 0u) {
            return i + (uint32_t)_tzcnt_u32((uint32_t)m);
        }
    }
#endif
    for (; i < count; ++i) {
        if (arr[i] == needle) {
            return i;
        }
    }
    return UINT32_MAX;
}

uint32_t gold_crc32c(uint32_t init, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
#if defined(__SSE4_2__)
    uint64_t crc = (uint64_t)init;
    size_t i = 0u;
    for (; i + 8u <= len; i += 8u) {
        uint64_t w = 0u;
        memcpy(&w, p + i, 8u);
        crc = _mm_crc32_u64(crc, w);
    }
    uint32_t crc32 = (uint32_t)crc;
    if (i + 4u <= len) {
        uint32_t w = 0u;
        memcpy(&w, p + i, 4u);
        crc32 = _mm_crc32_u32(crc32, w);
        i += 4u;
    }
    for (; i < len; ++i) {
        crc32 = _mm_crc32_u8(crc32, p[i]);
    }
    return crc32;
#else
    uint32_t crc = init;
    for (size_t i = 0u; i < len; ++i) {
        crc ^= (uint32_t)p[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1u) ^ (0x82F63B78u & mask);
        }
    }
    return crc;
#endif
}

uint64_t gold_fnv1a64(uint64_t basis, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = basis;
    for (size_t i = 0u; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ull;
    }
    return h;
}

uint32_t gold_morton2d_encode32(uint16_t x, uint16_t y) {
#if defined(__BMI2__)
    return _pdep_u32((uint32_t)x, 0x55555555u) | _pdep_u32((uint32_t)y, 0xAAAAAAAAu);
#else
    uint32_t ux = x, uy = y;
    ux = (ux | (ux << 8u)) & 0x00FF00FFu;
    ux = (ux | (ux << 4u)) & 0x0F0F0F0Fu;
    ux = (ux | (ux << 2u)) & 0x33333333u;
    ux = (ux | (ux << 1u)) & 0x55555555u;
    uy = (uy | (uy << 8u)) & 0x00FF00FFu;
    uy = (uy | (uy << 4u)) & 0x0F0F0F0Fu;
    uy = (uy | (uy << 2u)) & 0x33333333u;
    uy = (uy | (uy << 1u)) & 0x55555555u;
    return ux | (uy << 1u);
#endif
}

void gold_morton2d_decode32(uint32_t code, uint16_t *out_x, uint16_t *out_y) {
#if defined(__BMI2__)
    if (out_x != nullptr) {
        *out_x = (uint16_t)_pext_u32(code, 0x55555555u);
    }
    if (out_y != nullptr) {
        *out_y = (uint16_t)_pext_u32(code, 0xAAAAAAAAu);
    }
#else
    uint32_t x = code & 0x55555555u;
    x = (x ^ (x >> 1u)) & 0x33333333u;
    x = (x ^ (x >> 2u)) & 0x0F0F0F0Fu;
    x = (x ^ (x >> 4u)) & 0x00FF00FFu;
    x = (x ^ (x >> 8u)) & 0x0000FFFFu;
    uint32_t y = (code >> 1u) & 0x55555555u;
    y = (y ^ (y >> 1u)) & 0x33333333u;
    y = (y ^ (y >> 2u)) & 0x0F0F0F0Fu;
    y = (y ^ (y >> 4u)) & 0x00FF00FFu;
    y = (y ^ (y >> 8u)) & 0x0000FFFFu;
    if (out_x != nullptr) *out_x = (uint16_t)x;
    if (out_y != nullptr) *out_y = (uint16_t)y;
#endif
}

uint32_t gold_morton3d_encode30(uint32_t x, uint32_t y, uint32_t z) {
#if defined(__BMI2__)
    return _pdep_u32(x & 0x3FFu, 0x09249249u) |
           _pdep_u32(y & 0x3FFu, 0x12492492u) |
           _pdep_u32(z & 0x3FFu, 0x24924924u);
#else
    x &= 0x3FFu; y &= 0x3FFu; z &= 0x3FFu;
    x = (x | (x << 16u)) & 0x030000FFu;
    x = (x | (x << 8u))  & 0x0300F00Fu;
    x = (x | (x << 4u))  & 0x030C30C3u;
    x = (x | (x << 2u))  & 0x09249249u;
    y = (y | (y << 16u)) & 0x030000FFu;
    y = (y | (y << 8u))  & 0x0300F00Fu;
    y = (y | (y << 4u))  & 0x030C30C3u;
    y = (y | (y << 2u))  & 0x09249249u;
    z = (z | (z << 16u)) & 0x030000FFu;
    z = (z | (z << 8u))  & 0x0300F00Fu;
    z = (z | (z << 4u))  & 0x030C30C3u;
    z = (z | (z << 2u))  & 0x09249249u;
    return x | (y << 1u) | (z << 2u);
#endif
}

uint16_t gold_f32_to_f16_rtne(float x) {
#if defined(__F16C__)
    const __m128 v  = _mm_set_ss(x);
    const __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
    return (uint16_t)_mm_extract_epi16(h, 0);
#else
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof u);
    const uint32_t sign = (u >> 16u) & 0x8000u;
    const uint32_t exp  = (u >> 23u) & 0xFFu;
    const uint32_t frac = u & 0x7FFFFFu;
    if (exp == 0xFFu) {
        return (frac == 0u) ? (uint16_t)(sign | 0x7C00u)
                            : (uint16_t)(sign | 0x7E00u | (frac >> 13u));
    }
    const int32_t e = (int32_t)exp - 112;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        const uint32_t mant = frac | 0x800000u;
        const uint32_t shift = (uint32_t)(14 - e);
        const uint32_t half = 1u << (shift - 1u);
        const uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t res = mant >> shift;
        if (rem > half || (rem == half && (res & 1u) != 0u)) res += 1u;
        return (uint16_t)(sign | res);
    }
    const uint32_t rem = frac & 0x1FFFu;
    uint32_t res = ((uint32_t)e << 10u) | (frac >> 13u);
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u) != 0u)) res += 1u;
    return (uint16_t)(sign | res);
#endif
}

float gold_f16_to_f32(uint16_t h) {
#if defined(__F16C__)
    const __m128i v = _mm_cvtsi32_si128((int)(uint32_t)h);
    return _mm_cvtss_f32(_mm_cvtph_ps(v));
#else
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16u;
    const uint32_t exp  = ((uint32_t)h >> 10u) & 0x1Fu;
    const uint32_t frac = (uint32_t)h & 0x03FFu;
    uint32_t u = 0u;
    if (exp == 0u) {
        if (frac == 0u) {
            u = sign;
        } else {
            uint32_t m = frac, e = 113u;
            while ((m & 0x0400u) == 0u) { m <<= 1u; e -= 1u; }
            u = sign | (e << 23u) | ((m & 0x03FFu) << 13u);
        }
    } else if (exp == 31u) {
        u = (frac == 0u) ? (sign | 0x7F800000u) : (sign | 0x7FC00000u | (frac << 13u));
    } else {
        u = sign | ((exp + 112u) << 23u) | (frac << 13u);
    }
    float f = 0.0f;
    memcpy(&f, &u, sizeof f);
    return f;
#endif
}

uint32_t gold_pack_rgb9e5(float r, float g, float b) {
    constexpr float k_max = 65408.0f;
    r = (r > 0.0f) ? (r < k_max ? r : k_max) : 0.0f;
    g = (g > 0.0f) ? (g < k_max ? g : k_max) : 0.0f;
    b = (b > 0.0f) ? (b < k_max ? b : k_max) : 0.0f;
    const float cmax = fmaxf(r, fmaxf(g, b));
    if (!(cmax > 0.0f)) {
        return 0u;
    }
    // Extract binary32 exponent directly (avoids libm log2f)
    uint32_t cmax_u = 0u;
    memcpy(&cmax_u, &cmax, sizeof cmax_u);
    int32_t exp_shared = ((int32_t)((cmax_u >> 23u) & 0xFFu) - 127) + 16;
    if (exp_shared < 0) exp_shared = 0;
    else if (exp_shared > 31) exp_shared = 31;

    uint32_t denom_u = (uint32_t)(exp_shared + 103) << 23u; // 2^(exp_shared - 24)
    float denom = 0.0f;
    memcpy(&denom, &denom_u, sizeof denom);
    if ((int32_t)floorf(cmax / denom + 0.5f) == 512 && exp_shared < 31) {
        exp_shared += 1;
        denom *= 2.0f;
    }
    const float inv_d = 1.0f / denom;
    uint32_t rm = (uint32_t)floorf(r * inv_d + 0.5f);
    uint32_t gm = (uint32_t)floorf(g * inv_d + 0.5f);
    uint32_t bm = (uint32_t)floorf(b * inv_d + 0.5f);
    if (rm > 511u) rm = 511u;
    if (gm > 511u) gm = 511u;
    if (bm > 511u) bm = 511u;
    return rm | (gm << 9u) | (bm << 18u) | ((uint32_t)exp_shared << 27u);
}

void gold_unpack_rgb9e5(uint32_t packed, float out[3]) {
    const uint32_t exp5 = (packed >> 27u) & 31u;
    const uint32_t scale_u = (exp5 + 103u) << 23u;
    float scale = 0.0f;
    memcpy(&scale, &scale_u, sizeof scale);
    out[0] = (float)(packed & 511u) * scale;
    out[1] = (float)((packed >> 9u) & 511u) * scale;
    out[2] = (float)((packed >> 18u) & 511u) * scale;
}

static inline void oct_project_hw(float x, float y, float z, float *ox, float *oy) {
    const float l1 = fabsf(x) + fabsf(y) + fabsf(z);
    if (!(l1 > 1.0e-12f)) {
        *ox = 0.0f;
        *oy = 0.0f;
        return;
    }
    const float inv = 1.0f / l1;
    float px = x * inv;
    float py = y * inv;
    if (z < 0.0f) {
        const float tx = (1.0f - fabsf(py)) * (px >= 0.0f ? 1.0f : -1.0f);
        const float ty = (1.0f - fabsf(px)) * (py >= 0.0f ? 1.0f : -1.0f);
        px = tx;
        py = ty;
    }
    *ox = fmaxf(-1.0f, fminf(1.0f, px));
    *oy = fmaxf(-1.0f, fminf(1.0f, py));
}

void gold_oct_encode_snorm16(float x, float y, float z, int16_t out[2]) {
    float ox = 0.0f, oy = 0.0f;
    oct_project_hw(x, y, z, &ox, &oy);
    const int32_t rx = _mm_cvtss_si32(_mm_set_ss(ox * 32767.0f));
    const int32_t ry = _mm_cvtss_si32(_mm_set_ss(oy * 32767.0f));
    out[0] = (int16_t)(rx < -32767 ? -32767 : (rx > 32767 ? 32767 : rx));
    out[1] = (int16_t)(ry < -32767 ? -32767 : (ry > 32767 ? 32767 : ry));
}

void gold_oct_decode_snorm16(int16_t ox_i, int16_t oy_i, float out[3]) {
    float x = fmaxf(-1.0f, fminf(1.0f, (float)ox_i * (1.0f / 32767.0f)));
    float y = fmaxf(-1.0f, fminf(1.0f, (float)oy_i * (1.0f / 32767.0f)));
    float z = 1.0f - fabsf(x) - fabsf(y);
    if (z < 0.0f) {
        const float tx = (1.0f - fabsf(y)) * (x >= 0.0f ? 1.0f : -1.0f);
        const float ty = (1.0f - fabsf(x)) * (y >= 0.0f ? 1.0f : -1.0f);
        x = tx;
        y = ty;
    }
    const float inv = 1.0f / sqrtf(fmaxf(x * x + y * y + z * z, 1.0e-18f));
    out[0] = x * inv;
    out[1] = y * inv;
    out[2] = z * inv;
}

void gold_oct_encode_snorm8(float x, float y, float z, int8_t out[2]) {
    float ox = 0.0f, oy = 0.0f;
    oct_project_hw(x, y, z, &ox, &oy);
    const int32_t rx = _mm_cvtss_si32(_mm_set_ss(ox * 127.0f));
    const int32_t ry = _mm_cvtss_si32(_mm_set_ss(oy * 127.0f));
    out[0] = (int8_t)(rx < -127 ? -127 : (rx > 127 ? 127 : rx));
    out[1] = (int8_t)(ry < -127 ? -127 : (ry > 127 ? 127 : ry));
}

void gold_oct_decode_snorm8(int8_t ox_i, int8_t oy_i, float out[3]) {
    float x = fmaxf(-1.0f, fminf(1.0f, (float)ox_i * (1.0f / 127.0f)));
    float y = fmaxf(-1.0f, fminf(1.0f, (float)oy_i * (1.0f / 127.0f)));
    float z = 1.0f - fabsf(x) - fabsf(y);
    if (z < 0.0f) {
        const float tx = (1.0f - fabsf(y)) * (x >= 0.0f ? 1.0f : -1.0f);
        const float ty = (1.0f - fabsf(x)) * (y >= 0.0f ? 1.0f : -1.0f);
        x = tx;
        y = ty;
    }
    const float inv = 1.0f / sqrtf(fmaxf(x * x + y * y + z * z, 1.0e-18f));
    out[0] = x * inv;
    out[1] = y * inv;
    out[2] = z * inv;
}

size_t gold_ascii_scan_clean(const uint8_t *src, size_t len) {
    size_t i = 0u;
#if defined(__AVX512BW__)
    const __m512i vlo = _mm512_set1_epi8(0x20);
    const __m512i vhi = _mm512_set1_epi8(0x7E);
    for (; i + 64u <= len; i += 64u) {
        const __m512i v = _mm512_loadu_si512((const void *)(src + i));
        const __mmask64 bad = _mm512_cmplt_epu8_mask(v, vlo) |
                              _mm512_cmpgt_epu8_mask(v, vhi);
        if (bad != 0ull) {
            return i + (size_t)_tzcnt_u64((uint64_t)bad);
        }
    }
#endif
    for (; i < len; ++i) {
        if (src[i] < 0x20u || src[i] > 0x7Eu) {
            return i;
        }
    }
    return len;
}

void gold_mat3x4_mul_batch(float (*out)[12],
                           const float (*parents)[12],
                           const float (*locals)[12],
                           const uint32_t *parent_idx,
                           const uint32_t *dst_idx,
                           uint32_t count) {
#if defined(__FMA__) && defined(__SSE2__)
    const __m128 mask_t = _mm_set_ps(1.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t k = 0u; k < count; ++k) {
        const float *a = parents[parent_idx[k]];
        const float *b = locals[dst_idx[k]];
        float *o = out[dst_idx[k]];

        const __m128 b0 = _mm_loadu_ps(b + 0);
        const __m128 b1 = _mm_loadu_ps(b + 4);
        const __m128 b2 = _mm_loadu_ps(b + 8);

        for (int r = 0; r < 3; ++r) {
            const float *ar = a + r * 4;
            __m128 acc = _mm_mul_ps(_mm_broadcast_ss(ar + 0), b0);
            acc = _mm_fmadd_ps(_mm_broadcast_ss(ar + 1), b1, acc);
            acc = _mm_fmadd_ps(_mm_broadcast_ss(ar + 2), b2, acc);
            acc = _mm_fmadd_ps(_mm_broadcast_ss(ar + 3), mask_t, acc);
            _mm_storeu_ps(o + r * 4, acc);
        }
    }
#else
    for (uint32_t k = 0u; k < count; ++k) {
        const float *a = parents[parent_idx[k]];
        const float *b = locals[dst_idx[k]];
        float *o = out[dst_idx[k]];
        for (int r = 0; r < 3; ++r) {
            const float a0 = a[r * 4 + 0];
            const float a1 = a[r * 4 + 1];
            const float a2 = a[r * 4 + 2];
            const float a3 = a[r * 4 + 3];
            o[r * 4 + 0] = a0 * b[0] + a1 * b[4] + a2 * b[8];
            o[r * 4 + 1] = a0 * b[1] + a1 * b[5] + a2 * b[9];
            o[r * 4 + 2] = a0 * b[2] + a1 * b[6] + a2 * b[10];
            o[r * 4 + 3] = a0 * b[3] + a1 * b[7] + a2 * b[11] + a3;
        }
    }
#endif
}
