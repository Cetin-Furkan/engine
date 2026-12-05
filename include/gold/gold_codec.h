#ifndef ENGINE_GOLD_CODEC_H
#define ENGINE_GOLD_CODEC_H

#include <stddef.h>
#include <stdint.h>

// ============================================================================
// Engine v0.4.0 App/Network "Gold Codec" — SIMD Planar Delta & XOR Kernels
// Compiled per HW_TARGET (hw/generic vs hw/iris_xe AVX-512/AVX2).
// ============================================================================

// Planar 16-bit ZigZag delta encoder/decoder (dst must not alias cur/prev/planar).
// item_bytes must be an even positive integer.
void gold_planar_delta_encode_u16(uint8_t *dst,
                                  const uint8_t *cur,
                                  const uint8_t *prev,
                                  uint32_t item_count,
                                  uint32_t item_bytes);

void gold_planar_delta_decode_u16(uint8_t *dst,
                                  const uint8_t *planar,
                                  const uint8_t *prev,
                                  uint32_t item_count,
                                  uint32_t item_bytes);

// Byte-wise XOR delta (supports in-place dst == a or dst == b).
void gold_xor_delta_u8(uint8_t *dst, const uint8_t *a, const uint8_t *b, size_t len);

#endif /* ENGINE_GOLD_CODEC_H */
