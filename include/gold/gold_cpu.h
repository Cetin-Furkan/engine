#ifndef ENGINE_GOLD_CPU_H
#define ENGINE_GOLD_CPU_H

#include "hw_config.h"
#include <stddef.h>
#include <stdint.h>

// ============================================================================
// Engine v0.4.0 Core "Gold Functions" — Hardware-Aware C23 Primitives
//
// Implementations live in hw/<HW_TARGET>/gold_cpu_backend.c:
//   - HW_TARGET=generic : Strict portable ISO C23 (runs on every x86-64 device)
//   - HW_TARGET=iris_xe : Intel Tiger Lake AVX-512/BMI2/F16C/MOVDIR64B/CRC32C
//                         + Intel Iris Xe TGL GT2 tuned paths
//
// All deterministic math/hash/encoding routines guarantee bit-exact parity
// between generic and hardware-aware builds.
// ============================================================================

[[nodiscard]] const char *gold_profile_name(void);
[[nodiscard]] const char *gold_profile_desc(void);

// Atomic 64-byte aligned cache-line store (MOVDIR64B on Tiger Lake).
void gold_store64_atomic(void *dst_aligned64, const void *src_aligned64);

// Fast 64-byte zeroing (single ZMM store on Tiger Lake; SQE hot-path).
void gold_zero64(void *dst);

// Non-temporal zeroing for large VMA arenas without polluting L1/L2/L3 caches.
void gold_zero_nt(void *dst, size_t bytes);

// Linear membership search returning first matching index or UINT32_MAX.
// AVX-512 16-wide u32 / 8-wide u64 comparison masks on Tiger Lake.
[[nodiscard]] uint32_t gold_find_u32(const uint32_t *arr, uint32_t count, uint32_t needle);
[[nodiscard]] uint32_t gold_find_u64(const uint64_t *arr, uint32_t count, uint64_t needle);

// Hardware-accelerated Castagnoli CRC32C (bit-identical across generic & iris_xe).
[[nodiscard]] uint32_t gold_crc32c(uint32_t init, const void *data, size_t len);

// Canonical FNV-1a 64-bit hash (consolidating pipe.c, blend.c, scene, etc.).
[[nodiscard]] uint64_t gold_fnv1a64(uint64_t basis, const void *data, size_t len);

// Full 16-bit/axis 2D Morton Z-order codec (BMI2 PDEP/PEXT on Tiger Lake).
[[nodiscard]] uint32_t gold_morton2d_encode32(uint16_t x, uint16_t y);
void                   gold_morton2d_decode32(uint32_t code, uint16_t *out_x, uint16_t *out_y);

// 10-bit/axis 3D Morton Z-order encoder (BMI2 PDEP on Tiger Lake).
[[nodiscard]] uint32_t gold_morton3d_encode30(uint32_t x, uint32_t y, uint32_t z);

// Bit-exact IEEE-754 binary16 round-to-nearest-even codec (F16C on Tiger Lake).
[[nodiscard]] uint16_t gold_f32_to_f16_rtne(float x);
[[nodiscard]] float    gold_f16_to_f32(uint16_t h);

// Full-range OpenGL/Vulkan RGB9E5 shared-exponent HDR packing ([2^-24, 65408]).
[[nodiscard]] uint32_t gold_pack_rgb9e5(float r, float g, float b);
void                   gold_unpack_rgb9e5(uint32_t packed, float out[3]);

// Branchless octahedral unit-normal codecs (snorm16 & snorm8).
void gold_oct_encode_snorm16(float x, float y, float z, int16_t out[2]);
void gold_oct_decode_snorm16(int16_t ox, int16_t oy, float out[3]);
void gold_oct_encode_snorm8(float x, float y, float z, int8_t out[2]);
void gold_oct_decode_snorm8(int8_t ox, int8_t oy, float out[3]);

// Fast scan returning the index of the first byte outside printable ASCII [0x20, 0x7E].
// Returns len if the entire buffer is clean printable ASCII (AVX-512BW 64B/step).
[[nodiscard]] size_t gold_ascii_scan_clean(const uint8_t *src, size_t len);

// Batch 3x4 row-major affine matrix multiply:
//   for k in [0..count): out[dst_idx[k]] = parents[parent_idx[k]] * locals[dst_idx[k]]
void gold_mat3x4_mul_batch(float (*out)[12],
                           const float (*parents)[12],
                           const float (*locals)[12],
                           const uint32_t *parent_idx,
                           const uint32_t *dst_idx,
                           uint32_t count);

#endif /* ENGINE_GOLD_CPU_H */
