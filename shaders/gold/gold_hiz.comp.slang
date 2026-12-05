// Engine v0.4.0+ Gold Subgroup-Accelerated 2-Pass Flat-BDA Reverse-Z Hi-Z Builder
// Mode 0: 32x32 tile pass reduces full-res D32_SFLOAT depth across Mip 0..4 in ONE dispatch
//         using WaveReadLaneAt horizontal lane shuffles + 64 KiB SLM.
// Mode 1: Single workgroup reduces coarse Mip 4 -> Mip 5..(mip_count-1) down to 1x1 and marks valid=1.

#include "hw_shader_tune.slang"
#include "gold_gpu_driven_abi.slang"

[[vk::binding(0, 0)]] Texture2D<float> g_depth_tex;

struct GoldHizPush {
    uint64_t hiz_bda;
    uint     mode; // 0 = Mip 0..4 tile pass, 1 = Mip 5..N coarse tail pass
    uint     pad;
};
[[vk::push_constant]] GoldHizPush pc;

groupshared float s_tile[16][17];
groupshared float s_tile_b[8][9];

float load_full_depth_conservative(uint gx0, uint gy0, uint fw, uint fh, uint m0w, uint m0h) {
    uint x0 = min(gx0 * 2u,      fw - 1u);
    uint x1 = min(gx0 * 2u + 1u, fw - 1u);
    uint y0 = min(gy0 * 2u,      fh - 1u);
    uint y1 = min(gy0 * 2u + 1u, fh - 1u);

    float d = min(min(g_depth_tex.Load(int3(int(x0), int(y0), 0)),
                      g_depth_tex.Load(int3(int(x1), int(y0), 0))),
                  min(g_depth_tex.Load(int3(int(x0), int(y1), 0)),
                      g_depth_tex.Load(int3(int(x1), int(y1), 0))));

    // Odd full-resolution conservative border handling
    bool extra_x = ((fw & 1u) != 0u) && (gx0 + 1u == m0w) && (x1 + 1u < fw);
    bool extra_y = ((fh & 1u) != 0u) && (gy0 + 1u == m0h) && (y1 + 1u < fh);
    if (extra_x) {
        uint x2 = x1 + 1u;
        d = min(d, min(g_depth_tex.Load(int3(int(x2), int(y0), 0)),
                       g_depth_tex.Load(int3(int(x2), int(y1), 0))));
    }
    if (extra_y) {
        uint y2 = y1 + 1u;
        d = min(d, min(g_depth_tex.Load(int3(int(x0), int(y2), 0)),
                       g_depth_tex.Load(int3(int(x1), int(y2), 0))));
        if (extra_x) {
            d = min(d, g_depth_tex.Load(int3(int(x1 + 1u), int(y2), 0)));
        }
    }
    return d;
}

float reduce_2x2_mip(float *hiz, GoldHizMipInfo src, uint gx, uint gy, uint dst_w, uint dst_h) {
    uint sx0 = min(gx * 2u,      src.width  - 1u);
    uint sx1 = min(gx * 2u + 1u, src.width  - 1u);
    uint sy0 = min(gy * 2u,      src.height - 1u);
    uint sy1 = min(gy * 2u + 1u, src.height - 1u);

    float d = min(min(hiz[src.offset_floats + sy0 * src.width + sx0],
                      hiz[src.offset_floats + sy0 * src.width + sx1]),
                  min(hiz[src.offset_floats + sy1 * src.width + sx0],
                      hiz[src.offset_floats + sy1 * src.width + sx1]));

    bool extra_x = ((src.width  & 1u) != 0u) && (gx + 1u == dst_w) && (sx1 + 1u < src.width);
    bool extra_y = ((src.height & 1u) != 0u) && (gy + 1u == dst_h) && (sy1 + 1u < src.height);
    if (extra_x) {
        uint sx2 = sx1 + 1u;
        d = min(d, min(hiz[src.offset_floats + sy0 * src.width + sx2],
                       hiz[src.offset_floats + sy1 * src.width + sx2]));
    }
    if (extra_y) {
        uint sy2 = sy1 + 1u;
        d = min(d, min(hiz[src.offset_floats + sy2 * src.width + sx0],
                       hiz[src.offset_floats + sy2 * src.width + sx1]));
        if (extra_x) {
            d = min(d, hiz[src.offset_floats + sy2 * src.width + sx1 + 1u]);
        }
    }
    return d;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 wg : SV_GroupID) {
    if (pc.hiz_bda == 0ull) {
        return;
    }
    GoldHizHeader *hdr = (GoldHizHeader *)pc.hiz_bda;
    float         *hiz = (float *)(pc.hiz_bda + 256ull);
    uint           mc  = hdr->mip_count;
    if (mc == 0u) {
        return;
    }

    uint tid = gtid.x;
    uint lx  = tid & 15u;
    uint ly  = tid >> 4u;

    if (pc.mode == 0u) {
        // --- Mip 0 (16x16 per workgroup) ---
        GoldHizMipInfo m0 = hdr->mips[0];
        uint gx0 = wg.x * 16u + lx;
        uint gy0 = wg.y * 16u + ly;
        float d0 = 1.0;
        if (gx0 < m0.width && gy0 < m0.height) {
            d0 = load_full_depth_conservative(gx0, gy0, hdr->full_width, hdr->full_height, m0.width, m0.height);
            hiz[m0.offset_floats + gy0 * m0.width + gx0] = d0;
        }
        uint lane = WaveGetLaneIndex();
        float d0_px = d0;
        if (WaveGetLaneCount() >= 8u) {
            float partner = WaveReadLaneAt(d0, lane ^ 1u);
            if ((lx & 1u) == 0u) {
                d0_px = (gx0 + 1u < m0.width) ? min(d0, partner) : d0;
            }
        }
        s_tile[ly][lx] = (WaveGetLaneCount() >= 8u) ? d0_px : d0;
        GroupMemoryBarrierWithGroupSync();

        // --- Mip 1 (8x8 per workgroup) ---
        if (mc > 1u && lx < 8u && ly < 8u) {
            GoldHizMipInfo m1 = hdr->mips[1];
            uint gx1 = wg.x * 8u + lx;
            uint gy1 = wg.y * 8u + ly;
            float d1 = 1.0;
            if (gx1 < m1.width && gy1 < m1.height) {
                uint sx0 = lx * 2u;
                uint sx1 = (gx1 * 2u + 1u < m0.width)  ? (sx0 + 1u) : sx0;
                uint sy0 = ly * 2u;
                uint sy1 = (gy1 * 2u + 1u < m0.height) ? (sy0 + 1u) : sy0;
                if (WaveGetLaneCount() >= 8u) {
                    d1 = min(s_tile[sy0][sx0], s_tile[sy1][sx0]);
                } else {
                    d1 = min(min(s_tile[sy0][sx0], s_tile[sy0][sx1]),
                             min(s_tile[sy1][sx0], s_tile[sy1][sx1]));
                }
                hiz[m1.offset_floats + gy1 * m1.width + gx1] = d1;
            }
            s_tile_b[ly][lx] = d1;
        }
        GroupMemoryBarrierWithGroupSync();

        // --- Mip 2 (4x4 per workgroup) ---
        if (mc > 2u && lx < 4u && ly < 4u) {
            GoldHizMipInfo m1 = hdr->mips[1];
            GoldHizMipInfo m2 = hdr->mips[2];
            uint gx2 = wg.x * 4u + lx;
            uint gy2 = wg.y * 4u + ly;
            float d2 = 1.0;
            if (gx2 < m2.width && gy2 < m2.height) {
                uint sx0 = lx * 2u;
                uint sx1 = (gx2 * 2u + 1u < m1.width)  ? (sx0 + 1u) : sx0;
                uint sy0 = ly * 2u;
                uint sy1 = (gy2 * 2u + 1u < m1.height) ? (sy0 + 1u) : sy0;
                d2 = min(min(s_tile_b[sy0][sx0], s_tile_b[sy0][sx1]),
                         min(s_tile_b[sy1][sx0], s_tile_b[sy1][sx1]));
                hiz[m2.offset_floats + gy2 * m2.width + gx2] = d2;
            }
            s_tile[ly][lx] = d2;
        }
        GroupMemoryBarrierWithGroupSync();

        // --- Mip 3 (2x2 per workgroup) ---
        if (mc > 3u && lx < 2u && ly < 2u) {
            GoldHizMipInfo m2 = hdr->mips[2];
            GoldHizMipInfo m3 = hdr->mips[3];
            uint gx3 = wg.x * 2u + lx;
            uint gy3 = wg.y * 2u + ly;
            float d3 = 1.0;
            if (gx3 < m3.width && gy3 < m3.height) {
                uint sx0 = lx * 2u;
                uint sx1 = (gx3 * 2u + 1u < m2.width)  ? (sx0 + 1u) : sx0;
                uint sy0 = ly * 2u;
                uint sy1 = (gy3 * 2u + 1u < m2.height) ? (sy0 + 1u) : sy0;
                d3 = min(min(s_tile[sy0][sx0], s_tile[sy0][sx1]),
                         min(s_tile[sy1][sx0], s_tile[sy1][sx1]));
                hiz[m3.offset_floats + gy3 * m3.width + gx3] = d3;
            }
            s_tile_b[ly][lx] = d3;
        }
        GroupMemoryBarrierWithGroupSync();

        // --- Mip 4 (1x1 per workgroup) ---
        if (mc > 4u && tid == 0u) {
            GoldHizMipInfo m3 = hdr->mips[3];
            GoldHizMipInfo m4 = hdr->mips[4];
            if (wg.x < m4.width && wg.y < m4.height) {
                uint sx1 = (wg.x * 2u + 1u < m3.width)  ? 1u : 0u;
                uint sy1 = (wg.y * 2u + 1u < m3.height) ? 1u : 0u;
                float d4 = min(min(s_tile_b[0][0], s_tile_b[0][sx1]),
                               min(s_tile_b[sy1][0], s_tile_b[sy1][sx1]));
                hiz[m4.offset_floats + wg.y * m4.width + wg.x] = d4;
            }
        }
        return;
    }

    // Mode 1: Single workgroup handles odd-border refinement on Mips 1..4 if needed and reduces Mip 4 -> Mip 5..N!
    // Re-reduce Mip 4 conservatively from Mip 3 (catches any odd dimension tile borders cleanly!), then 5..N.
    [loop]
    for (uint m = 3u; m < mc; ++m) {
        GoldHizMipInfo src = hdr->mips[m - 1u];
        GoldHizMipInfo dst = hdr->mips[m];
        uint total = dst.width * dst.height;
        [loop]
        for (uint idx = tid; idx < total; idx += 256u) {
            uint gx = idx % dst.width;
            uint gy = idx / dst.width;
            hiz[dst.offset_floats + idx] = reduce_2x2_mip(hiz, src, gx, gy, dst.width, dst.height);
        }
        AllMemoryBarrierWithGroupSync();
    }
    if (tid == 0u) {
        hdr->valid = 1u;
    }
}
