#ifndef SIM_NET_CODEC_H
#define SIM_NET_CODEC_H

// ============================================================================
// Pure ISO C23 Zero-Library Last-Layer Physics Wire Codec
//   - Bit-exact IEEE-754 binary16 (f32 <-> f16) without external libs
//   - Smallest-3 int16 unit-quaternion packing (< 4e-5 rad error)
//   - FNV-1a 64-bit integrity checksum
//   - Hybrid Zero-RLE + 4-byte-hash LZ77 + XOR-Delta lossless codec
//   - Compact last-layer wire structs for granbox (24B), concrete (16B),
//     and concrete_rve (24B/grain + 12B/binder-node)
// ============================================================================

#include <stddef.h>
#include <stdint.h>

// 24-byte compressed last-layer rigid body for granbox (3.33x smaller than 80B GranBodyGpu)
typedef struct GranWireBody {
    float    pos[3];      // 12B: Decoupled exact FP32 world center of mass [m]
    int16_t  quat_s3[3];  //  6B: Smallest-3 unit quaternion components
    uint16_t radius_u16;  //  2B: radius / 0.10m -> [0..65535] (1.5 um step)
    uint16_t load_f16;    //  2B: IEEE-754 f16 smoothed contact_load [N]
    uint16_t meta;        //  2B: [0..5]=shape_id, [6..10]=arch_id, [11]=is_sand, [12..13]=q_drop, [14..15]=cnt_bkt
} GranWireBody;
static_assert(sizeof(GranWireBody) == 24u, "GranWireBody must be 24 bytes");

// 4-byte per-body static metadata sent ONCE in INIT_SCENE for granbox
typedef struct GranWireStaticBody {
    uint16_t radius_u16;  // radius / 0.10m -> [0..65535] (1.5 um step)
    uint16_t static_meta; // [0..5]=shape_id, [6..10]=arch_id, [11]=is_sand
} GranWireStaticBody;
static_assert(sizeof(GranWireStaticBody) == 4u, "GranWireStaticBody must be 4 bytes");

// 14-byte ultra-compact dynamic per-frame body for granbox (5.71x smaller than 80B GranBodyGpu;
// 100% 16-bit integer lanes so 16-bit ZigZag planar delta crushes high bytes to ~98% zeros!)
typedef struct GranWireDynBody {
    uint16_t pos_q[3];    // 6B: x,z in [-0.12,+0.12]m (3.66 um), y in [-0.02,+0.62]m (9.77 um)
    int16_t  quat_s3[3];  // 6B: Smallest-3 unit quaternion components (< 3e-5 rad)
    uint8_t  load_u8;     // 1B: clamp(sqrt(load) * 10.0, 0..255)
    uint8_t  meta_u8;     // 1B: [0..1]=q_drop, [2..4]=cnt_bkt (0..7)
} GranWireDynBody;
static_assert(sizeof(GranWireDynBody) == 14u, "GranWireDynBody must be 14 bytes");

// 16-byte compressed last-layer concrete particle (7.0x smaller than 112B Particle+Field)
typedef struct ConcreteWireParticle {
    int16_t  disp_q[3];    // 6B: (pos - rest_pos) / disp_scale * 32767
    uint16_t pressure_f16; // 2B: pressure_pa * 1e-6 [MPa] in IEEE f16
    uint16_t shear_f16;    // 2B: shear_pa * 1e-6 [MPa] in IEEE f16
    uint16_t vel_y_f16;    // 2B: vel.y [m/s] in IEEE f16
    uint16_t plastic_f16;  // 2B: plastic_eq in IEEE f16
    uint16_t damage_u16;   // 2B: damage in [0..1] -> [0..65535]
} ConcreteWireParticle;
static_assert(sizeof(ConcreteWireParticle) == 16u, "ConcreteWireParticle must be 16 bytes");

// 24-byte compressed last-layer concrete_rve grain (6.67x smaller than 160B RveGrainGpu)
typedef struct RveWireGrain {
    float    pos[3];        // 12B: Decoupled exact FP32 center of mass [m]
    int16_t  quat_s3[3];    //  6B: Smallest-3 unit quaternion
    uint16_t contact_f16;   //  2B: contact_load [N] in IEEE f16
    uint16_t itz_intact_u16;//  2B: itz_intact_frac [0..1] -> [0..65535]
    uint16_t flags;         //  2B: [0..1]=q_drop, [2]=is_sand, [3..15]=reserved
} RveWireGrain;
static_assert(sizeof(RveWireGrain) == 24u, "RveWireGrain must be 24 bytes");

// 12-byte compressed last-layer concrete_rve binder node (14.67x smaller than 176B Node+Field)
typedef struct RveWireNode {
    int16_t  disp_q[3];    // 6B: (pos - rest_pos) / disp_scale * 32767
    uint16_t pressure_f16; // 2B: pressure_pa * 1e-6 [MPa] in IEEE f16
    uint16_t shear_f16;    // 2B: shear_pa * 1e-6 [MPa] in IEEE f16
    uint16_t damage_u16;   // 2B: damage [0..1] -> [0..65535]
} RveWireNode;
static_assert(sizeof(RveWireNode) == 12u, "RveWireNode must be 12 bytes");

// Bit-exact IEEE-754 binary16 helpers
[[nodiscard]] uint16_t sim_f32_to_f16(float x);
[[nodiscard]] float    sim_f16_to_f32(uint16_t h);

// Smallest-3 unit quaternion packing (returns dropped component index 0..3)
[[nodiscard]] uint32_t sim_pack_quat_s3(const float q[4], int16_t out_s3[3]);
void                   sim_unpack_quat_s3(const int16_t s3[3], uint32_t drop_idx, float out_q[4]);

// FNV-1a 64-bit checksum
[[nodiscard]] uint64_t sim_fnv1a64(const void *data, size_t len);

// Byte-wise XOR delta helper (dst[i] = a[i] ^ b[i]; safe when dst == a)
void                   sim_xor_delta(uint8_t *dst, const uint8_t *a, const uint8_t *b, size_t len);

// 16-bit ZigZag subtractive delta + byte-plane SoA transpose (stride must be even, 2..64).
// If prev == nullptr (keyframe), transposes cur directly into stride contiguous byte planes.
// If prev != nullptr (delta), computes ZigZag(u16(cur) - u16(prev)) per 16-bit lane, then transposes.
void                   sim_planar_encode(uint8_t *dst, const uint8_t *cur, const uint8_t *prev,
                                         size_t len, uint32_t stride);
void                   sim_planar_decode(uint8_t *dst, const uint8_t *src, const uint8_t *prev,
                                         size_t len, uint32_t stride);

// Quantized box-space helpers for GranWireDynBody
[[nodiscard]] uint16_t sim_pack_box_xz(float v);
[[nodiscard]] float    sim_unpack_box_xz(uint16_t q);
[[nodiscard]] uint16_t sim_pack_box_y(float v);
[[nodiscard]] float    sim_unpack_box_y(uint16_t q);

// Hybrid Zero-RLE + 4-byte-hash LZ77 lossless compressor/decompressor
[[nodiscard]] size_t   sim_lz_compress_bound(size_t raw_len);
[[nodiscard]] size_t   sim_lz_compress(const uint8_t *src, size_t src_len,
                                       uint8_t *dst, size_t dst_cap);
// Returns 0 on exact success (*out_len == expected_len), -1 on corrupt/truncated input
[[nodiscard]] int      sim_lz_decompress(const uint8_t *src, size_t src_len,
                                         uint8_t *dst, size_t dst_cap, size_t *out_len);

#endif /* SIM_NET_CODEC_H */
