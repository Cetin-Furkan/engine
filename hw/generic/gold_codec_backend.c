#include "gold/gold_codec.h"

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
    for (uint32_t i = 0u; i < item_count; ++i) {
        const uint8_t *ci = cur + (size_t)i * item_bytes;
        const uint8_t *pi = (prev != nullptr) ? (prev + (size_t)i * item_bytes) : nullptr;
        for (uint32_t p = 0u; p < planes; ++p) {
            uint16_t vc = 0u;
            uint16_t vp = 0u;
            memcpy(&vc, ci + (size_t)p * 2u, 2u);
            if (pi != nullptr) {
                memcpy(&vp, pi + (size_t)p * 2u, 2u);
            }
            const int16_t d  = (int16_t)(vc - vp);
            const uint16_t z = zigzag16_enc_u(d);
            const size_t plane_base = (size_t)p * 2u * item_count;
            dst[plane_base + i]              = (uint8_t)(z & 0xFFu);
            dst[plane_base + item_count + i] = (uint8_t)(z >> 8u);
        }
    }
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
    for (uint32_t i = 0u; i < item_count; ++i) {
        uint8_t *di = dst + (size_t)i * item_bytes;
        const uint8_t *pi = (prev != nullptr) ? (prev + (size_t)i * item_bytes) : nullptr;
        for (uint32_t p = 0u; p < planes; ++p) {
            const size_t plane_base = (size_t)p * 2u * item_count;
            const uint16_t z = (uint16_t)planar[plane_base + i] |
                               ((uint16_t)planar[plane_base + item_count + i] << 8u);
            uint16_t vp = 0u;
            if (pi != nullptr) {
                memcpy(&vp, pi + (size_t)p * 2u, 2u);
            }
            const uint16_t vc = (uint16_t)(vp + (uint16_t)zigzag16_dec_u(z));
            memcpy(di + (size_t)p * 2u, &vc, 2u);
        }
    }
}

void gold_xor_delta_u8(uint8_t *dst, const uint8_t *a, const uint8_t *b, size_t len) {
    size_t i = 0u;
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
