#pragma once
// Shared scalar ABI between C23 (include/gold/gold_gpu_driven.h) and Slang 2026 GPU shaders.
// Matrices are stored as explicit float4[4] rows to stay 100% row-major identical to C23!

struct GoldCullInstance {
    float4 center_half_y; // xyz = world AABB center, w = vertical half-height
    uint   mesh_id;       // mesh/species index -> buckets [2*mesh_id, 2*mesh_id+1]
    float  half_xz;       // tight horizontal half-extent (incl. sway)
    float  lod_bias;
    uint   flags;         // bits 0..7 = min_px*4, bit 8 = hero, bit 9 = micro-turf density fade
};

struct GoldMeshLodBucket {
    uint first_vertex;
    uint vertex_count;
    uint first_instance;
    uint capacity;
};

struct GoldHizMipInfo {
    uint width;
    uint height;
    uint offset_floats;
    uint pad;
};

struct GoldHizHeader {
    uint           full_width;
    uint           full_height;
    uint           mip_count;
    uint           valid;
    GoldHizMipInfo mips[12];
    uint           pad[12];
};

struct GoldCullUbo {
    float4 vp[4];
    float4 prev_vp[4];
    float4 planes[6];
    float4 cam_pos_near;
    float4 screen_lod;
};

struct GoldDrawIndirectCmd {
    uint vertexCount;
    uint instanceCount;
    uint firstVertex;
    uint firstInstance;
};

struct GoldDispatchIndirectCmd {
    uint x;
    uint y;
    uint z;
    uint pad;
};

struct GoldGpuDrivenStats {
    uint total_instances;
    uint p1_visible;
    uint p2_visible;
    uint frustum_culled;
    uint arch_hiz_culled;
    uint prev_hiz_culled;
    uint subpixel_culled;
    uint lod0_visible;
    uint lod1_visible;
    uint p1_draw_calls;
    uint p2_draw_calls;
    uint disoccl_candidates;
    uint pad[4];
};

// Layout byte offsets inside GoldGpuDriven::work_buf (64 buckets max):
//   [0    .. 255]  uint32_t bucket_cnt_p1[64]
//   [256  .. 511]  uint32_t bucket_cnt_p2[64]
//   [512  .. 1535] GoldDrawIndirectCmd cmds_p1[64]   (64 * 16 = 1024 B)
//   [1536 .. 2559] GoldDrawIndirectCmd cmds_p2[64]   (64 * 16 = 1024 B)
//   [2560 .. 2575] uint32_t draw_counts[4]           ([0]=p1_draws, [1]=p2_draws, [2]=disoccl_cnt, [3]=pad)
//   [2576 .. 2591] GoldDispatchIndirectCmd disp_p2   ({(disoccl+63)/64, 1, 1, 0})
static const uint64_t k_gd_off_cnt_p1    = 0ull;
static const uint64_t k_gd_off_cnt_p2    = 256ull;
static const uint64_t k_gd_off_cmds_p1   = 512ull;
static const uint64_t k_gd_off_cmds_p2   = 1536ull;
static const uint64_t k_gd_off_counts    = 2560ull;
static const uint64_t k_gd_off_disp_p2   = 2576ull;

static inline float4 gd_mul_rm(float4 m[4], float4 v) {
    return float4(dot(m[0], v), dot(m[1], v), dot(m[2], v), dot(m[3], v));
}

static inline float4 gd_mul_rm_ptr(float4 *m, float4 v) {
    return float4(dot(m[0], v), dot(m[1], v), dot(m[2], v), dot(m[3], v));
}

// Conservative Reverse-Z Hi-Z visibility test against flat BDA pyramid using tight vertical AABB.
// Uses pointer BDA reads (zero 256B GoldHizHeader VGPR copy!) and incremental affine AABB corner
// projection (1 mat4*vec4 + 8 vector adds instead of 8 mat4*vec4!).
static inline bool gd_hiz_is_occluded_ptr(uint64_t hiz_bda, float4 *vp,
                                          float3 center, float half_xz, float half_y,
                                          float near_z, float hiz_eps,
                                          out float out_px_size, out bool out_near_bypass) {
    out_px_size     = 1000.0;
    out_near_bypass = false;

    float4 r0 = vp[0];
    float4 r1 = vp[1];
    float4 r2 = vp[2];
    float4 r3 = vp[3];

    float4 c4     = float4(center, 1.0);
    float4 clip_c = float4(dot(r0, c4), dot(r1, c4), dot(r2, c4), dot(r3, c4));
    float4 dx     = float4(r0.x, r1.x, r2.x, r3.x) * half_xz;
    float4 dy     = float4(r0.y, r1.y, r2.y, r3.y) * half_y;
    float4 dz     = float4(r0.z, r1.z, r2.z, r3.z) * half_xz;

    // Conservative near-plane check across all 8 corners in 3 scalar adds!
    float min_w = clip_c.w - abs(dx.w) - abs(dy.w) - abs(dz.w);
    if (min_w <= near_z * 1.15) {
        out_near_bypass = true;
        return false;
    }

    float2 uv_min    = float2( 1e9,  1e9);
    float2 uv_max    = float2(-1e9, -1e9);
    float  z_closest = 0.0; // Reverse-Z: 1.0 = near, 0.0 = far

    [loop]
    for (int ci = 0; ci < 8; ++ci) {
        float4 clip = clip_c
            + (((ci & 1) != 0) ? dx : -dx)
            + (((ci & 2) != 0) ? dy : -dy)
            + (((ci & 4) != 0) ? dz : -dz);
        float  inv_w = rcp(clip.w);
        float3 ndc   = clip.xyz * inv_w;
        float2 uv    = ndc.xy * 0.5 + 0.5;
        uv_min       = min(uv_min, uv);
        uv_max       = max(uv_max, uv);
        z_closest    = max(z_closest, ndc.z);
    }

    // Clamp projected rect to screen [0..1]
    float2 cmin = saturate(uv_min);
    float2 cmax = saturate(uv_max);
    if (cmax.x <= cmin.x || cmax.y <= cmin.y) {
        out_px_size = 0.0;
        return true; // completely outside screen viewport
    }

    GoldHizHeader *hdr = (GoldHizHeader *)hiz_bda;
    float px_w  = (uv_max.x - uv_min.x) * float(hdr->full_width);
    float px_h  = (uv_max.y - uv_min.y) * float(hdr->full_height);
    out_px_size = sqrt(max(px_w * px_h, 0.0)); // true projected area diameter in pixels!

    uint mc = hdr->mip_count;
    if (hdr->valid == 0u || mc == 0u) {
        return false;
    }

    // Choose mip level where footprint spans <= 2x2 texels
    float2 span_m0  = (cmax - cmin) * float2(float(hdr->mips[0].width), float(hdr->mips[0].height));
    float  max_span = max(span_m0.x, span_m0.y);
    uint   mip      = (max_span <= 1.0) ? 0u : min(mc - 1u, uint(ceil(log2(max_span))));

    GoldHizMipInfo *mi = &hdr->mips[mip];
    uint mw   = mi->width;
    uint mh   = mi->height;
    uint moff = mi->offset_floats;
    uint tx0  = min(uint(cmin.x * float(mw)), mw - 1u);
    uint tx1  = min(uint(cmax.x * float(mw)), mw - 1u);
    uint ty0  = min(uint(cmin.y * float(mh)), mh - 1u);
    uint ty1  = min(uint(cmax.y * float(mh)), mh - 1u);

    float *hiz = (float *)(hiz_bda + 256ull);
    uint row0 = moff + ty0 * mw;
    uint row1 = moff + ty1 * mw;
    float d00 = hiz[row0 + tx0];
    float d10 = hiz[row0 + tx1];
    float d01 = hiz[row1 + tx0];
    float d11 = hiz[row1 + tx1];
    float hiz_min = min(min(d00, d10), min(d01, d11));

    // Reverse-Z: strictly smaller z_closest than conservative min occluder depth => 100% occluded!
    return (z_closest < hiz_min - hiz_eps);
}

static inline bool gd_hiz_is_occluded(uint64_t hiz_bda, float4 vp[4],
                                      float3 center, float half_xz, float half_y,
                                      float near_z, float hiz_eps,
                                      out float out_px_size, out bool out_near_bypass) {
    float4 local_vp[4] = vp;
    return gd_hiz_is_occluded_ptr(hiz_bda, &local_vp[0], center, half_xz, half_y,
                                  near_z, hiz_eps, out_px_size, out_near_bypass);
}
