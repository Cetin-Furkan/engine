#include "sim_net/sim_codec.h"
#include "gold/gold_codec.h"
#include "gold/gold_cpu.h"
#include <math.h>
#include <string.h>

static constexpr float k_quat_inv_sqrt2 = 0.7071067811865475244f;

uint16_t sim_f32_to_f16(float x) {
    // Preserve finite-max clamping (65504.0) so overflow never injects Inf into remote physics wire!
    if (!isfinite(x)) {
        if (x != x) return 0x7E00u; // qNaN
        return signbit(x) ? 0xFBFFu : 0x7BFFu;
    }
    if (x >  65504.0f) x =  65504.0f;
    if (x < -65504.0f) x = -65504.0f;
    return gold_f32_to_f16_rtne(x);
}

float sim_f16_to_f32(uint16_t h) {
    return gold_f16_to_f32(h);
}

uint32_t sim_pack_quat_s3(const float q[4], int16_t out_s3[3]) {
    float q0 = isfinite(q[0]) ? q[0] : 0.0f;
    float q1 = isfinite(q[1]) ? q[1] : 0.0f;
    float q2 = isfinite(q[2]) ? q[2] : 0.0f;
    float q3 = isfinite(q[3]) ? q[3] : 0.0f;
    float n2 = q0*q0 + q1*q1 + q2*q2 + q3*q3;
    float qn[4];
    if (n2 <= 1.0e-12f || !isfinite(n2)) {
        qn[0] = 0.0f; qn[1] = 0.0f; qn[2] = 0.0f; qn[3] = 1.0f;
    } else {
        float inv_n = 1.0f / sqrtf(n2);
        qn[0] = q0 * inv_n; qn[1] = q1 * inv_n; qn[2] = q2 * inv_n; qn[3] = q3 * inv_n;
    }

    uint32_t drop = 0u;
    float best = fabsf(qn[0]);
    for (uint32_t i = 1u; i < 4u; ++i) {
        float a = fabsf(qn[i]);
        if (a > best) { best = a; drop = i; }
    }
    float sign = (qn[drop] < 0.0f) ? -1.0f : 1.0f;
    uint32_t k = 0u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (i == drop) continue;
        float v = (qn[i] * sign) / k_quat_inv_sqrt2;
        if (!isfinite(v)) v = 0.0f;
        if (v < -1.0f) v = -1.0f;
        if (v >  1.0f) v =  1.0f;
        int32_t qi = (int32_t)lrintf(v * 32767.0f);
        if (qi < -32767) qi = -32767;
        if (qi >  32767) qi =  32767;
        out_s3[k++] = (int16_t)qi;
    }
    return drop;
}

void sim_unpack_quat_s3(const int16_t s3[3], uint32_t drop_idx, float out_q[4]) {
    uint32_t drop = drop_idx & 3u;
    float sum_sq = 0.0f;
    uint32_t k = 0u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (i == drop) continue;
        float v = ((float)s3[k++] / 32767.0f) * k_quat_inv_sqrt2;
        out_q[i] = v;
        sum_sq += v * v;
    }
    float rem = 1.0f - sum_sq;
    out_q[drop] = (rem > 0.0f) ? sqrtf(rem) : 0.0f;
}

uint64_t sim_fnv1a64(const void *data, size_t len) {
    return gold_fnv1a64(14695981039346656037ull, data, len);
}

void sim_xor_delta(uint8_t *dst, const uint8_t *a, const uint8_t *b, size_t len) {
    gold_xor_delta_u8(dst, a, b, len);
}

void sim_planar_encode(uint8_t *dst, const uint8_t *cur, const uint8_t *prev,
                       size_t len, uint32_t stride) {
    if (dst == nullptr || cur == nullptr || len == 0u) return;
    if (stride < 2u || (stride & 1u) != 0u || (len % stride) != 0u) {
        if (prev != nullptr) gold_xor_delta_u8(dst, cur, prev, len);
        else memcpy(dst, cur, len);
        return;
    }
    const uint32_t count = (uint32_t)(len / stride);
    gold_planar_delta_encode_u16(dst, cur, prev, count, stride);
}

void sim_planar_decode(uint8_t *dst, const uint8_t *src, const uint8_t *prev,
                       size_t len, uint32_t stride) {
    if (dst == nullptr || src == nullptr || len == 0u) return;
    if (stride < 2u || (stride & 1u) != 0u || (len % stride) != 0u) {
        if (prev != nullptr) gold_xor_delta_u8(dst, src, prev, len);
        else memcpy(dst, src, len);
        return;
    }
    const uint32_t count = (uint32_t)(len / stride);
    gold_planar_delta_decode_u16(dst, src, prev, count, stride);
}

uint16_t sim_pack_box_xz(float v) {
    if (!isfinite(v)) v = 0.0f;
    float t = (v + 0.12f) * (65535.0f / 0.24f);
    if (t < 0.0f)     t = 0.0f;
    if (t > 65535.0f) t = 65535.0f;
    return (uint16_t)lrintf(t);
}

float sim_unpack_box_xz(uint16_t q) {
    return ((float)q * (0.24f / 65535.0f)) - 0.12f;
}

uint16_t sim_pack_box_y(float v) {
    if (!isfinite(v)) v = 0.0f;
    float t = (v + 0.02f) * (65535.0f / 0.64f);
    if (t < 0.0f)     t = 0.0f;
    if (t > 65535.0f) t = 65535.0f;
    return (uint16_t)lrintf(t);
}

float sim_unpack_box_y(uint16_t q) {
    return ((float)q * (0.64f / 65535.0f)) - 0.02f;
}

size_t sim_lz_compress_bound(size_t raw_len) {
    return raw_len + (raw_len / 128u) + 32u;
}

static inline uint32_t read_u32_le(const uint8_t *p) {
    uint32_t v = 0u;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint32_t hash4(uint32_t v) {
    return (v * 2654435761u) >> (32u - 12u); // 4096-entry table
}

static size_t flush_literals(const uint8_t *src, size_t lit_start, size_t lit_end,
                             uint8_t *dst, size_t dst_pos, size_t dst_cap) {
    while (lit_start < lit_end) {
        size_t chunk = lit_end - lit_start;
        if (chunk > 128u) chunk = 128u;
        if (dst_pos + 1u + chunk > dst_cap) return 0u;
        dst[dst_pos++] = (uint8_t)(chunk - 1u); // high bit 0 -> literal run
        memcpy(dst + dst_pos, src + lit_start, chunk);
        dst_pos   += chunk;
        lit_start += chunk;
    }
    return dst_pos;
}

size_t sim_lz_compress(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap) {
    if (src_len == 0u) return 0u;
    if (src == nullptr || dst == nullptr || dst_cap < 2u) return 0u;

    uint32_t htab[4096];
    memset(htab, 0xFF, sizeof(htab));

    size_t ip        = 0u;
    size_t lit_start = 0u;
    size_t op        = 0u;

    while (ip < src_len) {
        // 1. Fast Zero-RLE for planar/XOR-delta quiet/settled particle regions (>= 4 zero bytes)
        if (src[ip] == 0u && ip + 4u <= src_len && read_u32_le(src + ip) == 0u) {
            size_t z = 4u;
            size_t zmax = src_len - ip;
            if (zmax > 65535u) zmax = 65535u;
            while (z + 8u <= zmax) {
                uint64_t w = 0u;
                memcpy(&w, src + ip + z, 8u);
                if (w != 0u) break;
                z += 8u;
            }
            while (z < zmax && src[ip + z] == 0u) z++;

            if (lit_start < ip) {
                op = flush_literals(src, lit_start, ip, dst, op, dst_cap);
                if (op == 0u) return 0u;
            }
            if (op + 3u > dst_cap) return 0u;
            dst[op++] = 0xFFu; // Zero-RLE token
            dst[op++] = (uint8_t)(z & 0xFFu);
            dst[op++] = (uint8_t)((z >> 8u) & 0xFFu);
            ip += z;
            lit_start = ip;
            continue;
        }

        // 2. 4-byte hash LZ77 match search (window up to 65535 bytes)
        if (ip + 4u <= src_len) {
            uint32_t v   = read_u32_le(src + ip);
            uint32_t h   = hash4(v);
            uint32_t ref = htab[h];
            htab[h] = (uint32_t)ip;

            if (ref != 0xFFFFFFFFu && ref < ip && (ip - ref) <= 65535u &&
                read_u32_le(src + ref) == v) {
                size_t mlen = 4u;
                size_t mmax = src_len - ip;
                if (mmax > 130u) mmax = 130u; // token (0..126) + 4 = 4..130
                while (mlen < mmax && src[ref + mlen] == src[ip + mlen]) {
                    mlen++;
                }

                if (lit_start < ip) {
                    op = flush_literals(src, lit_start, ip, dst, op, dst_cap);
                    if (op == 0u) return 0u;
                }
                if (op + 3u > dst_cap) return 0u;
                uint16_t dist = (uint16_t)(ip - ref);
                dst[op++] = (uint8_t)(0x80u | (uint8_t)(mlen - 4u));
                dst[op++] = (uint8_t)(dist & 0xFFu);
                dst[op++] = (uint8_t)((dist >> 8u) & 0xFFu);
                ip += mlen;
                lit_start = ip;
                continue;
            }
        }
        ip++;
    }

    if (lit_start < src_len) {
        op = flush_literals(src, lit_start, src_len, dst, op, dst_cap);
        if (op == 0u) return 0u;
    }
    return op;
}

int sim_lz_decompress(const uint8_t *src, size_t src_len,
                      uint8_t *dst, size_t dst_cap, size_t *out_len) {
    if (out_len != nullptr) *out_len = 0u;
    if (src_len == 0u) return 0;
    if (src == nullptr || dst == nullptr) return -1;

    size_t ip = 0u;
    size_t op = 0u;

    while (ip < src_len) {
        uint8_t tok = src[ip++];
        if ((tok & 0x80u) == 0u) {
            size_t lrun = (size_t)(tok & 0x7Fu) + 1u;
            if (ip + lrun > src_len || op + lrun > dst_cap) return -1;
            memcpy(dst + op, src + ip, lrun);
            ip += lrun;
            op += lrun;
        } else if (tok == 0xFFu) {
            if (ip + 2u > src_len) return -1;
            size_t zrun = (size_t)src[ip] | ((size_t)src[ip + 1u] << 8u);
            ip += 2u;
            if (zrun == 0u || op + zrun > dst_cap) return -1;
            memset(dst + op, 0, zrun);
            op += zrun;
        } else {
            if (ip + 2u > src_len) return -1;
            size_t mlen = (size_t)(tok & 0x7Fu) + 4u;
            size_t dist = (size_t)src[ip] | ((size_t)src[ip + 1u] << 8u);
            ip += 2u;
            if (dist == 0u || dist > op || op + mlen > dst_cap) return -1;
            size_t ref = op - dist;
            if (dist >= mlen) {
                memcpy(dst + op, dst + ref, mlen);
                op += mlen;
            } else {
                for (size_t k = 0u; k < mlen; ++k) {
                    dst[op + k] = dst[ref + k];
                }
                op += mlen;
            }
        }
    }

    if (out_len != nullptr) *out_len = op;
    return 0;
}
