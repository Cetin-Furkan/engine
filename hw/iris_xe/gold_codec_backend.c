#include "gold/gold_codec.h"

#include <immintrin.h>
#include <string.h>

static inline uint16_t zigzag16_enc_u(int16_t d) {
    const uint16_t u = (uint16_t)d;
    return (uint16_t)((u << 1u) ^ (uint16_t)(-(uint16_t)(u >> 15u)));
}

static inline int16_t zigzag16_dec_u(uint16_t z) {
    return (int16_t)((z >> 1u) ^ (uint16_t)(-(z & 1u)));
}

void gold_planar_delta_encode_u16(uint8_t *dst,
                                  const uint8_t *cur,
                                  const uint8_t *prev,
                                  uint32_t item_count,
                                  uint32_t item_bytes) {
    if (item_count == 0u || item_bytes < 2u || (item_bytes & 1u) != 0u) {
        return;
    }
    const uint32_t planes = item_bytes >> 1u;
#if defined(__AVX512BW__) && defined(__AVX512VL__)
    // Fast tiled 32-item AVX-512BW ZigZag + lo/hi byte split per plane.
    uint32_t i = 0u;
    const __m512i vmask_lo = _mm512_set1_epi16(0x00FF);
    for (; i + 32u <= item_count; i += 32u) {
        for (uint32_t p = 0u; p < planes; ++p) {
            alignas(64) uint16_t tmp_c[32];
            alignas(64) uint16_t tmp_p[32];
            const size_t p_off = (size_t)p * 2u;
            for (uint32_t k = 0u; k < 32u; ++k) {
                memcpy(&tmp_c[k], cur + (size_t)(i + k) * item_bytes + p_off, 2u);
            }
            __m512i vc = _mm512_load_si512((const void *)tmp_c);
            __m512i vd = vc;
            if (prev != nullptr) {
                for (uint32_t k = 0u; k < 32u; ++k) {
                    memcpy(&tmp_p[k], prev + (size_t)(i + k) * item_bytes + p_off, 2u);
                }
                const __m512i vp = _mm512_load_si512((const void *)tmp_p);
                vd = _mm512_sub_epi16(vc, vp);
            }
            // Vectorized ZigZag: (d << 1) ^ (d >> 15 arithmetic)
            const __m512i vz = _mm512_xor_si512(_mm512_slli_epi16(vd, 1),
                                                _mm512_srai_epi16(vd, 15));
            const __m512i vlo16 = _mm512_and_si512(vz, vmask_lo);
            const __m512i vhi16 = _mm512_srli_epi16(vz, 8);
            const __m256i vlo8  = _mm512_cvtepi16_epi8(vlo16);
            const __m256i vhi8  = _mm512_cvtepi16_epi8(vhi16);
            const size_t plane_base = (size_t)p * 2u * item_count;
            _mm256_storeu_si256((__m256i *)(dst + plane_base + i), vlo8);
            _mm256_storeu_si256((__m256i *)(dst + plane_base + item_count + i), vhi8);
        }
    }
    for (; i < item_count; ++i) {
        const uint8_t *ci = cur + (size_t)i * item_bytes;
        const uint8_t *pi = (prev != nullptr) ? (prev + (size_t)i * item_bytes) : nullptr;
        for (uint32_t p = 0u; p < planes; ++p) {
            uint16_t vc = 0u, vp = 0u;
            memcpy(&vc, ci + (size_t)p * 2u, 2u);
            if (pi != nullptr) memcpy(&vp, pi + (size_t)p * 2u, 2u);
            const uint16_t z = zigzag16_enc_u((int16_t)(vc - vp));
            const size_t plane_base = (size_t)p * 2u * item_count;
            dst[plane_base + i]              = (uint8_t)(z & 0xFFu);
            dst[plane_base + item_count + i] = (uint8_t)(z >> 8u);
        }
    }
#else
    for (uint32_t i = 0u; i < item_count; ++i) {
        const uint8_t *ci = cur + (size_t)i * item_bytes;
        const uint8_t *pi = (prev != nullptr) ? (prev + (size_t)i * item_bytes) : nullptr;
        for (uint32_t p = 0u; p < planes; ++p) {
            uint16_t vc = 0u, vp = 0u;
            memcpy(&vc, ci + (size_t)p * 2u, 2u);
            if (pi != nullptr) memcpy(&vp, pi + (size_t)p * 2u, 2u);
            const uint16_t z = zigzag16_enc_u((int16_t)(vc - vp));
            const size_t plane_base = (size_t)p * 2u * item_count;
            dst[plane_base + i]              = (uint8_t)(z & 0xFFu);
            dst[plane_base + item_count + i] = (uint8_t)(z >> 8u);
        }
    }
#endif
}

void gold_planar_delta_decode_u16(uint8_t *dst,
                                  const uint8_t *planar,
                                  const uint8_t *prev,
                                  uint32_t item_count,
                                  uint32_t item_bytes) {
    if (item_count == 0u || item_bytes < 2u || (item_bytes & 1u) != 0u) {
        return;
    }
    const uint32_t planes = item_bytes >> 1u;
#if defined(__AVX512BW__) && defined(__AVX512VL__)
    uint32_t i = 0u;
    const __m512i v1 = _mm512_set1_epi16(1);
    const __m512i v0 = _mm512_setzero_si512();
    for (; i + 32u <= item_count; i += 32u) {
        for (uint32_t p = 0u; p < planes; ++p) {
            const size_t plane_base = (size_t)p * 2u * item_count;
            const __m256i vlo8 = _mm256_loadu_si256((const __m256i *)(planar + plane_base + i));
            const __m256i vhi8 = _mm256_loadu_si256((const __m256i *)(planar + plane_base + item_count + i));
            const __m512i vz = _mm512_or_si512(_mm512_cvtepu8_epi16(vlo8),
                                               _mm512_slli_epi16(_mm512_cvtepu8_epi16(vhi8), 8));
            // Vectorized inverse ZigZag: (z >> 1) ^ -(z & 1)
            const __m512i vd = _mm512_xor_si512(_mm512_srli_epi16(vz, 1),
                                                _mm512_sub_epi16(v0, _mm512_and_si512(vz, v1)));
            __m512i vc = vd;
            const size_t p_off = (size_t)p * 2u;
            if (prev != nullptr) {
                alignas(64) uint16_t tmp_p[32];
                for (uint32_t k = 0u; k < 32u; ++k) {
                    memcpy(&tmp_p[k], prev + (size_t)(i + k) * item_bytes + p_off, 2u);
                }
                vc = _mm512_add_epi16(_mm512_load_si512((const void *)tmp_p), vd);
            }
            alignas(64) uint16_t tmp_out[32];
            _mm512_store_si512((void *)tmp_out, vc);
            for (uint32_t k = 0u; k < 32u; ++k) {
                memcpy(dst + (size_t)(i + k) * item_bytes + p_off, &tmp_out[k], 2u);
            }
        }
    }
    for (; i < item_count; ++i) {
        uint8_t *di = dst + (size_t)i * item_bytes;
        const uint8_t *pi = (prev != nullptr) ? (prev + (size_t)i * item_bytes) : nullptr;
        for (uint32_t p = 0u; p < planes; ++p) {
            const size_t plane_base = (size_t)p * 2u * item_count;
            const uint16_t z = (uint16_t)planar[plane_base + i] |
                               ((uint16_t)planar[plane_base + item_count + i] << 8u);
            uint16_t vp = 0u;
            if (pi != nullptr) memcpy(&vp, pi + (size_t)p * 2u, 2u);
            const uint16_t vc = (uint16_t)(vp + (uint16_t)zigzag16_dec_u(z));
            memcpy(di + (size_t)p * 2u, &vc, 2u);
        }
    }
#else
    for (uint32_t i = 0u; i < item_count; ++i) {
        uint8_t *di = dst + (size_t)i * item_bytes;
        const uint8_t *pi = (prev != nullptr) ? (prev + (size_t)i * item_bytes) : nullptr;
        for (uint32_t p = 0u; p < planes; ++p) {
            const size_t plane_base = (size_t)p * 2u * item_count;
            const uint16_t z = (uint16_t)planar[plane_base + i] |
                               ((uint16_t)planar[plane_base + item_count + i] << 8u);
            uint16_t vp = 0u;
            if (pi != nullptr) memcpy(&vp, pi + (size_t)p * 2u, 2u);
            const uint16_t vc = (uint16_t)(vp + (uint16_t)zigzag16_dec_u(z));
            memcpy(di + (size_t)p * 2u, &vc, 2u);
        }
    }
#endif
}

void gold_xor_delta_u8(uint8_t *dst, const uint8_t *a, const uint8_t *b, size_t len) {
    size_t i = 0u;
#if defined(__AVX512F__)
    for (; i + 64u <= len; i += 64u) {
        const __m512i va = _mm512_loadu_si512((const void *)(a + i));
        const __m512i vb = _mm512_loadu_si512((const void *)(b + i));
        _mm512_storeu_si512((void *)(dst + i), _mm512_xor_si512(va, vb));
    }
#endif
    for (; i + 8u <= len; i += 8u) {
        uint64_t va = 0u, vb = 0u;
        memcpy(&va, a + i, 8u);
        memcpy(&vb, b + i, 8u);
        const uint64_t r = va ^ vb;
        memcpy(dst + i, &r, 8u);
    }
    for (; i < len; ++i) {
        dst[i] = (uint8_t)(a[i] ^ b[i]);
    }
}
