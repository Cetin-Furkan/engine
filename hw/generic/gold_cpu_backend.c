#include "gold/gold_cpu.h"

#include <math.h>
#include <string.h>

const char *gold_profile_name(void) {
    return ENG_HW_TARGET_NAME;
}

const char *gold_profile_desc(void) {
    return ENG_HW_TARGET_DESC;
}

void gold_store64_atomic(void *dst_aligned64, const void *src_aligned64) {
    uint64_t *d = (uint64_t *)dst_aligned64;
    const uint64_t *s = (const uint64_t *)src_aligned64;
    // Publish bytes 8..63 first, then release-store word 0 (sequence header).
    for (uint32_t i = 1u; i < 8u; ++i) {
        d[i] = s[i];
    }
    __atomic_store_n(&d[0], s[0], __ATOMIC_RELEASE);
}

void gold_zero64(void *dst) {
    memset(dst, 0, 64u);
}

void gold_zero_nt(void *dst, size_t bytes) {
    if (dst != nullptr && bytes > 0u) {
        memset(dst, 0, bytes);
    }
}

uint32_t gold_find_u32(const uint32_t *arr, uint32_t count, uint32_t needle) {
    for (uint32_t i = 0u; i < count; ++i) {
        if (arr[i] == needle) {
            return i;
        }
    }
    return UINT32_MAX;
}

uint32_t gold_find_u64(const uint64_t *arr, uint32_t count, uint64_t needle) {
    for (uint32_t i = 0u; i < count; ++i) {
        if (arr[i] == needle) {
            return i;
        }
    }
    return UINT32_MAX;
}

// Bit-exact Castagnoli CRC32C polynomial 0x82F63B78 matching x86 SSE4.2 CRC32C.
uint32_t gold_crc32c(uint32_t init, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = init;
    for (size_t i = 0u; i < len; ++i) {
        crc ^= (uint32_t)p[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1u) ^ (0x82F63B78u & mask);
        }
    }
    return crc;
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

static inline uint32_t part1by1_u16(uint32_t x) {
    x &= 0x0000FFFFu;
    x = (x | (x << 8u)) & 0x00FF00FFu;
    x = (x | (x << 4u)) & 0x0F0F0F0Fu;
    x = (x | (x << 2u)) & 0x33333333u;
    x = (x | (x << 1u)) & 0x55555555u;
    return x;
}

static inline uint16_t compact1by1_u32(uint32_t x) {
    x &= 0x55555555u;
    x = (x ^ (x >> 1u)) & 0x33333333u;
    x = (x ^ (x >> 2u)) & 0x0F0F0F0Fu;
    x = (x ^ (x >> 4u)) & 0x00FF00FFu;
    x = (x ^ (x >> 8u)) & 0x0000FFFFu;
    return (uint16_t)x;
}

static inline uint32_t part1by2_u10(uint32_t x) {
    x &= 0x000003FFu;
    x = (x | (x << 16u)) & 0x030000FFu;
    x = (x | (x << 8u))  & 0x0300F00Fu;
    x = (x | (x << 4u))  & 0x030C30C3u;
    x = (x | (x << 2u))  & 0x09249249u;
    return x;
}

uint32_t gold_morton2d_encode32(uint16_t x, uint16_t y) {
    return part1by1_u16((uint32_t)x) | (part1by1_u16((uint32_t)y) << 1u);
}

void gold_morton2d_decode32(uint32_t code, uint16_t *out_x, uint16_t *out_y) {
    if (out_x != nullptr) {
        *out_x = compact1by1_u32(code);
    }
    if (out_y != nullptr) {
        *out_y = compact1by1_u32(code >> 1u);
    }
}

uint32_t gold_morton3d_encode30(uint32_t x, uint32_t y, uint32_t z) {
    return part1by2_u10(x) | (part1by2_u10(y) << 1u) | (part1by2_u10(z) << 2u);
}

// Bit-exact IEEE-754 binary32 -> binary16 Round-To-Nearest-Even (matches x86 F16C VCVTPS2PH).
uint16_t gold_f32_to_f16_rtne(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof u);
    const uint32_t sign = (u >> 16u) & 0x8000u;
    const uint32_t exp  = (u >> 23u) & 0xFFu;
    const uint32_t frac = u & 0x7FFFFFu;

    if (exp == 0xFFu) {
        if (frac == 0u) {
            return (uint16_t)(sign | 0x7C00u); // +-Inf
        }
        // Quiet NaN preserving payload bits like VCVTPS2PH
        return (uint16_t)(sign | 0x7E00u | (frac >> 13u));
    }

    const int32_t e = (int32_t)exp - 112; // 127 - 15
    if (e >= 31) {
        return (uint16_t)(sign | 0x7C00u); // Overflow -> +-Inf (exact IEEE-754 RTNE)
    }

    if (e <= 0) {
        if (e < -10) {
            return (uint16_t)sign; // Underflow -> +-0
        }
        const uint32_t mant  = frac | 0x800000u;
        const uint32_t shift = (uint32_t)(14 - e); // 14..24
        const uint32_t half  = 1u << (shift - 1u);
        const uint32_t rem   = mant & ((1u << shift) - 1u);
        uint32_t res         = mant >> shift;
        if (rem > half || (rem == half && (res & 1u) != 0u)) {
            res += 1u;
        }
        return (uint16_t)(sign | res);
    }

    // Normal binary16 with exact round-to-nearest-even
    const uint32_t rem = frac & 0x1FFFu;
    uint32_t res = ((uint32_t)e << 10u) | (frac >> 13u);
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u) != 0u)) {
        res += 1u;
    }
    return (uint16_t)(sign | res);
}

float gold_f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16u;
    const uint32_t exp  = ((uint32_t)h >> 10u) & 0x1Fu;
    const uint32_t frac = (uint32_t)h & 0x03FFu;
    uint32_t u = 0u;
    if (exp == 0u) {
        if (frac == 0u) {
            u = sign;
        } else {
            uint32_t m = frac;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                e -= 1u;
            }
            u = sign | (e << 23u) | ((m & 0x03FFu) << 13u);
        }
    } else if (exp == 31u) {
        if (frac == 0u) {
            u = sign | 0x7F800000u;
        } else {
            u = sign | 0x7FC00000u | (frac << 13u);
        }
    } else {
        u = sign | ((exp + (127u - 15u)) << 23u) | (frac << 13u);
    }
    float f = 0.0f;
    memcpy(&f, &u, sizeof f);
    return f;
}

uint32_t gold_pack_rgb9e5(float r, float g, float b) {
    // Clamp NaN/negative to 0 and cap at max representable 65408.0 (511 * 2^(31-15-9))
    constexpr float k_max = 65408.0f;
    r = (r > 0.0f) ? (r < k_max ? r : k_max) : 0.0f;
    g = (g > 0.0f) ? (g < k_max ? g : k_max) : 0.0f;
    b = (b > 0.0f) ? (b < k_max ? b : k_max) : 0.0f;

    const float cmax = fmaxf(r, fmaxf(g, b));
    if (!(cmax > 0.0f)) {
        return 0u;
    }

    int32_t exp_shared = (int32_t)floorf(log2f(cmax)) + 16;
    if (exp_shared < 0) {
        exp_shared = 0;
    } else if (exp_shared > 31) {
        exp_shared = 31;
    }

    // Denom = 2^(exp_shared - 15 - 9) = 2^(exp_shared - 24)
    float denom = ldexpf(1.0f, exp_shared - 24);
    if ((int32_t)floorf(cmax / denom + 0.5f) == 512) {
        if (exp_shared < 31) {
            exp_shared += 1;
            denom *= 2.0f;
        }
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
    // Scale = 2^(exp5 - 24): IEEE-754 exponent = (exp5 - 24) + 127 = exp5 + 103
    const uint32_t scale_u = (exp5 + 103u) << 23u;
    float scale = 0.0f;
    memcpy(&scale, &scale_u, sizeof scale);
    out[0] = (float)(packed & 511u) * scale;
    out[1] = (float)((packed >> 9u) & 511u) * scale;
    out[2] = (float)((packed >> 18u) & 511u) * scale;
}

static inline void oct_project(float x, float y, float z, float *ox, float *oy) {
    const float l1 = fabsf(x) + fabsf(y) + fabsf(z);
    if (!(l1 > 1.0e-12f)) {
        *ox = 0.0f;
        *oy = 0.0f;
        return;
    }
    float px = x / l1;
    float py = y / l1;
    if (z < 0.0f) {
        const float tx = (1.0f - fabsf(py)) * (px >= 0.0f ? 1.0f : -1.0f);
        const float ty = (1.0f - fabsf(px)) * (py >= 0.0f ? 1.0f : -1.0f);
        px = tx;
        py = ty;
    }
    *ox = (px < -1.0f) ? -1.0f : (px > 1.0f ? 1.0f : px);
    *oy = (py < -1.0f) ? -1.0f : (py > 1.0f ? 1.0f : py);
}

void gold_oct_encode_snorm16(float x, float y, float z, int16_t out[2]) {
    float ox = 0.0f, oy = 0.0f;
    oct_project(x, y, z, &ox, &oy);
    long rx = lrintf(ox * 32767.0f);
    long ry = lrintf(oy * 32767.0f);
    if (rx < -32767L) rx = -32767L;
    if (rx >  32767L) rx =  32767L;
    if (ry < -32767L) ry = -32767L;
    if (ry >  32767L) ry =  32767L;
    out[0] = (int16_t)rx;
    out[1] = (int16_t)ry;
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
    oct_project(x, y, z, &ox, &oy);
    long rx = lrintf(ox * 127.0f);
    long ry = lrintf(oy * 127.0f);
    if (rx < -127L) rx = -127L;
    if (rx >  127L) rx =  127L;
    if (ry < -127L) ry = -127L;
    if (ry >  127L) ry =  127L;
    out[0] = (int8_t)rx;
    out[1] = (int8_t)ry;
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
    for (size_t i = 0u; i < len; ++i) {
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
}
