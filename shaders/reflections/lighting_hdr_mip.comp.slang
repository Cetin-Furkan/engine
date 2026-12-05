// Slang 2026 Single-Pass Fused SPD Karis-Weighted 5-Mip Linear HDR Radiance Pyramid
// Captures the previous frame's linear SceneHDR (prior to AgX tone mapping) into a 5-mip
// firefly-suppressed radiance pyramid used by:
//   1. Bounded-VNDF Cone-Traced Hi-Z Glossy SSR (mip 0..4 selected by reflection cone width)
//   2. Infinite Multi-Bounce GI + Dynamic Local-Light Radiance Feedback in GI-GBuf (mip 1)
//
// Iris Xe optimized:
//   - Padded 8B-aligned half4 SLM tiles ([16][17] / [8][9]) eliminate unaligned 6B half3
//     scatter transactions and 16-way Gen12 SLM bank conflicts.
//   - Single hoisted luma coefficient vector eliminates 14 per-thread wide_gamut branches.

#include "brdf/color_space.slang"

[[vk::binding(0, 0)]] Sampler2D           g_hdr_src;
[[vk::binding(1, 0)]] RWTexture2D<float4> g_mip0;
[[vk::binding(2, 0)]] RWTexture2D<float4> g_mip1;
[[vk::binding(3, 0)]] RWTexture2D<float4> g_mip2;
[[vk::binding(4, 0)]] RWTexture2D<float4> g_mip3;
[[vk::binding(5, 0)]] RWTexture2D<float4> g_mip4;

struct HdrMipPush {
    uint src_w;
    uint src_h;
    uint m0_w;
    uint m0_h;
    uint m1_w;
    uint m1_h;
    uint m2_w;
    uint m2_h;
    uint m3_w;
    uint m3_h;
    uint m4_w;
    uint m4_h;
    uint wide_gamut;
    uint pad0;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]] HdrMipPush pc;

// 8-byte aligned + odd-stride padded SLM tiles (0 unaligned half3 scatter, 0 bank conflicts!)
groupshared half4 s_tile_a[16][17];
groupshared half4 s_tile_b[8][9];

float hdr_karis_w_fast(float3 c, float3 luma_w) {
    return rcp(1.0 + max(dot(c, luma_w), 0.0));
}

float3 hdr_soft_firefly_clamp_fast(float3 c, float3 luma_w) {
    float3 x = max(c, float3(0.0));
    float  l = dot(x, luma_w);
    if (l > 16.0) {
        float l_c = 16.0 + (l - 16.0) * rcp(1.0 + (l - 16.0) * 0.25);
        x *= (l_c * rcp(max(l, 1.0e-5)));
    }
    return min(x, float3(48.0));
}

float3 karis_avg_4_fast(float3 a, float3 b, float3 c, float3 d, float3 luma_w) {
    float wa = hdr_karis_w_fast(a, luma_w);
    float wb = hdr_karis_w_fast(b, luma_w);
    float wc = hdr_karis_w_fast(c, luma_w);
    float wd = hdr_karis_w_fast(d, luma_w);
    return (a * wa + b * wb + c * wc + d * wd) * rcp(max(wa + wb + wc + wd, 1.0e-5));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 wg : SV_GroupID) {
    uint   tid    = gtid.x;
    uint   lx     = tid & 15u;
    uint   ly     = tid >> 4u;
    float3 luma_w = (pc.wide_gamut != 0u)
                  ? float3(0.2627, 0.6780, 0.0593)
                  : float3(0.2126, 0.7152, 0.0722);

    uint   gx0 = wg.x * 16u + lx;
    uint   gy0 = wg.y * 16u + ly;
    float3 m0  = float3(0.0);

    if (gx0 < pc.m0_w && gy0 < pc.m0_h) {
        float2 uv  = (float2(float(gx0), float(gy0)) + float2(0.5)) *
                     float2(rcp(float(pc.m0_w)), rcp(float(pc.m0_h)));
        float2 tex = float2(rcp(max(float(pc.src_w), 1.0)), rcp(max(float(pc.src_h), 1.0)));

        float3 c  = hdr_soft_firefly_clamp_fast(g_hdr_src.SampleLevel(uv, 0.0).rgb, luma_w);
        float3 s0 = hdr_soft_firefly_clamp_fast(g_hdr_src.SampleLevel(uv + float2(-tex.x, -tex.y), 0.0).rgb, luma_w);
        float3 s1 = hdr_soft_firefly_clamp_fast(g_hdr_src.SampleLevel(uv + float2( tex.x, -tex.y), 0.0).rgb, luma_w);
        float3 s2 = hdr_soft_firefly_clamp_fast(g_hdr_src.SampleLevel(uv + float2(-tex.x,  tex.y), 0.0).rgb, luma_w);
        float3 s3 = hdr_soft_firefly_clamp_fast(g_hdr_src.SampleLevel(uv + float2( tex.x,  tex.y), 0.0).rgb, luma_w);

        float wc = hdr_karis_w_fast(c,  luma_w) * 0.50;
        float w0 = hdr_karis_w_fast(s0, luma_w) * 0.125;
        float w1 = hdr_karis_w_fast(s1, luma_w) * 0.125;
        float w2 = hdr_karis_w_fast(s2, luma_w) * 0.125;
        float w3 = hdr_karis_w_fast(s3, luma_w) * 0.125;
        m0 = (c * wc + s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3) * rcp(max(wc + w0 + w1 + w2 + w3, 1.0e-5));
        g_mip0[uint2(gx0, gy0)] = float4(m0, 1.0);
    }

    s_tile_a[ly][lx] = half4(half3(m0), 0.0h);
    GroupMemoryBarrierWithGroupSync();

    // Mip 1 (8x8 per workgroup)
    if (lx < 8u && ly < 8u) {
        uint gx1 = wg.x * 8u + lx;
        uint gy1 = wg.y * 8u + ly;
        float3 c1 = float3(0.0);
        if (gx1 < pc.m1_w && gy1 < pc.m1_h) {
            uint sx0 = lx * 2u;
            uint sx1 = (gx1 * 2u + 1u < pc.m0_w) ? (sx0 + 1u) : sx0;
            uint sy0 = ly * 2u;
            uint sy1 = (gy1 * 2u + 1u < pc.m0_h) ? (sy0 + 1u) : sy0;
            c1 = karis_avg_4_fast(float3(s_tile_a[sy0][sx0].xyz), float3(s_tile_a[sy0][sx1].xyz),
                                  float3(s_tile_a[sy1][sx0].xyz), float3(s_tile_a[sy1][sx1].xyz), luma_w);
            g_mip1[uint2(gx1, gy1)] = float4(c1, 1.0);
        }
        s_tile_b[ly][lx] = half4(half3(c1), 0.0h);
    }
    GroupMemoryBarrierWithGroupSync();

    // Mip 2 (4x4 per workgroup)
    if (lx < 4u && ly < 4u) {
        uint gx2 = wg.x * 4u + lx;
        uint gy2 = wg.y * 4u + ly;
        float3 c2 = float3(0.0);
        if (gx2 < pc.m2_w && gy2 < pc.m2_h) {
            uint sx0 = lx * 2u;
            uint sx1 = (gx2 * 2u + 1u < pc.m1_w) ? (sx0 + 1u) : sx0;
            uint sy0 = ly * 2u;
            uint sy1 = (gy2 * 2u + 1u < pc.m1_h) ? (sy0 + 1u) : sy0;
            c2 = 0.25 * (float3(s_tile_b[sy0][sx0].xyz) + float3(s_tile_b[sy0][sx1].xyz) +
                         float3(s_tile_b[sy1][sx0].xyz) + float3(s_tile_b[sy1][sx1].xyz));
            g_mip2[uint2(gx2, gy2)] = float4(c2, 1.0);
        }
        s_tile_a[ly][lx] = half4(half3(c2), 0.0h);
    }
    GroupMemoryBarrierWithGroupSync();

    // Mip 3 (2x2 per workgroup)
    if (lx < 2u && ly < 2u) {
        uint gx3 = wg.x * 2u + lx;
        uint gy3 = wg.y * 2u + ly;
        float3 c3 = float3(0.0);
        if (gx3 < pc.m3_w && gy3 < pc.m3_h) {
            uint sx0 = lx * 2u;
            uint sx1 = (gx3 * 2u + 1u < pc.m2_w) ? (sx0 + 1u) : sx0;
            uint sy0 = ly * 2u;
            uint sy1 = (gy3 * 2u + 1u < pc.m2_h) ? (sy0 + 1u) : sy0;
            c3 = 0.25 * (float3(s_tile_a[sy0][sx0].xyz) + float3(s_tile_a[sy0][sx1].xyz) +
                         float3(s_tile_a[sy1][sx0].xyz) + float3(s_tile_a[sy1][sx1].xyz));
            g_mip3[uint2(gx3, gy3)] = float4(c3, 1.0);
        }
        s_tile_b[ly][lx] = half4(half3(c3), 0.0h);
    }
    GroupMemoryBarrierWithGroupSync();

    // Mip 4 (1x1 per workgroup)
    if (lx == 0u && ly == 0u) {
        uint gx4 = wg.x;
        uint gy4 = wg.y;
        if (gx4 < pc.m4_w && gy4 < pc.m4_h) {
            uint sx1 = (gx4 * 2u + 1u < pc.m3_w) ? 1u : 0u;
            uint sy1 = (gy4 * 2u + 1u < pc.m3_h) ? 1u : 0u;
            float3 c4 = 0.25 * (float3(s_tile_b[0][0].xyz) + float3(s_tile_b[0][sx1].xyz) +
                                float3(s_tile_b[sy1][0].xyz) + float3(s_tile_b[sy1][sx1].xyz));
            g_mip4[uint2(gx4, gy4)] = float4(c4, 1.0);
        }
    }
}
