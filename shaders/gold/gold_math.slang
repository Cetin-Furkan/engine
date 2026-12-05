#pragma once
#include "hw_shader_tune.slang"

// ============================================================================
// Engine v0.4.0 Shared Slang 2026 "Gold Math" Module
// Single source of truth for bit-exact packing, octahedral normals, quaternions,
// Vulkan screen-Y-down cotangent TBN, Mara-McGuire perspective sphere AABBs,
// PCG/IGN/Hammersley QMC, and sRGB EOTF/OETF.
// ============================================================================

static inline float2 gold_sign_not_zero(float2 v) {
    return float2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
}

static inline float2 gold_oct_encode(float3 n) {
    float l1 = abs(n.x) + abs(n.y) + abs(n.z);
    if (!(l1 > 1.0e-12)) return float2(0.0, 0.0);
    float2 p = n.xy * (1.0 / l1);
    if (n.z < 0.0) {
        p = (1.0 - abs(p.yx)) * gold_sign_not_zero(p);
    }
    return clamp(p, -1.0, 1.0);
}

static inline float3 gold_oct_decode(float2 e) {
    float3 v = float3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        v.xy = (1.0 - abs(v.yx)) * gold_sign_not_zero(v.xy);
    }
    return normalize(v);
}

static inline uint gold_oct_pack_snorm16(float3 n) {
    float2 e = gold_oct_encode(n);
    int2 q = int2(round(clamp(e, -1.0, 1.0) * 32767.0));
    return (uint(q.x) & 0xFFFFu) | ((uint(q.y) & 0xFFFFu) << 16u);
}

static inline float3 gold_oct_unpack_snorm16(uint pk) {
    int qx = int(pk << 16u) >> 16;
    int qy = int(pk) >> 16;
    float2 e = clamp(float2(float(qx), float(qy)) * (1.0 / 32767.0), -1.0, 1.0);
    return gold_oct_decode(e);
}

// Full-range RGB9E5 packing ([2^-24, 65408.0], no 8-bit dark cutoff!)
static inline uint gold_pack_rgb9e5(float3 rgb) {
    float3 c = clamp(rgb, 0.0, 65408.0);
    float cmax = max(c.r, max(c.g, c.b));
    if (!(cmax > 0.0)) return 0u;
    int exp_s = clamp(int(floor(log2(cmax))) + 16, 0, 31);
    float denom = asfloat(uint(exp_s + 103) << 23u); // 2^(exp_s - 24)
    if (int(floor(cmax / denom + 0.5)) == 512 && exp_s < 31) {
        exp_s += 1;
        denom *= 2.0;
    }
    float inv_d = 1.0 / denom;
    uint3 m = min(uint3(floor(c * inv_d + 0.5)), uint3(511u));
    return m.r | (m.g << 9u) | (m.b << 18u) | (uint(exp_s) << 27u);
}

// Zero-SFU IEEE-754 bit-shift RGB9E5 unpack
static inline float3 gold_unpack_rgb9e5(uint pk) {
    uint exp5 = (pk >> 27u) & 31u;
    float scale = asfloat((exp5 + 103u) << 23u);
    return float3(float(pk & 511u), float((pk >> 9u) & 511u), float((pk >> 18u) & 511u)) * scale;
}

// Duff et al. (JCGT 2017) branchless orthonormal basis
static inline void gold_duff_onb(float3 n, out float3 b1, out float3 b2) {
    float s = (n.z >= 0.0) ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float b = n.x * n.y * a;
    b1 = float3(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
    b2 = float3(b, s + n.y * n.y * a, -n.y);
}

// Vulkan screen-Y-down safe cotangent-frame TBN (fixes 180-deg inverted T/B bug!)
static inline void gold_cotangent_frame_vulkan(float3 N, float3 view_pos, float2 uv,
                                               out float3 out_T, out float3 out_B) {
    float3 dp_dx = ddx(view_pos);
    float3 dp_dy = ddy(view_pos);
    float2 duv_dx = ddx(uv);
    float2 duv_dy = ddy(uv);

    float3 dp2perp = cross(dp_dy, N);
    float3 dp1perp = cross(N, dp_dx);
    float3 T = dp2perp * duv_dx.x + dp1perp * duv_dy.x;
    float3 B = dp2perp * duv_dx.y + dp1perp * duv_dy.y;

    // Account for Vulkan flipped-Y screen derivatives: dot(dp_dx, dp2perp) = det(dp_dx, dp_dy, N).
    float hand = (dot(dp_dx, dp2perp) < 0.0) ? -1.0 : 1.0;
    float invmax = rsqrt(max(max(dot(T, T), dot(B, B)), 1.0e-12));
    out_T = T * (invmax * hand);
    out_B = B * (invmax * hand);
}

// Mara & McGuire (JCGT 2013) exact conservative perspective projected sphere AABB
// Uses homogeneous dimensionless coordinates (X = vc.x * persp, R = r * persp, W = 1 - vc.z * persp)
// so off-center radial parallax is bounded tightly and reduces cleanly to orthographic as persp -> 0.
static inline void gold_sphere_persp_ndc_bounds(float3 vc, float r, float zoom, float persp,
                                                float aspect_inv_w, float aspect_inv_h,
                                                out float2 out_min_ndc, out float2 out_max_ndc) {
    float w_c = max(1.0 - vc.z * persp, 1.0e-4);
    float rw  = r * persp;
    float rw2 = rw * rw;
    float w2  = w_c * w_c;

    float min_x, max_x, min_y, max_y;
    float xw = vc.x * persp;
    float d2x = xw * xw + w2;
    if (d2x <= rw2 + 1.0e-6 || w_c <= rw + 1.0e-4) {
        min_x = -1.0;
        max_x =  1.0;
    } else {
        float t = sqrt(max(d2x - rw2, 0.0));
        float denom = max(w2 - rw2, 1.0e-6);
        float c_x = (vc.x * w_c) / denom;
        float e_x = (r * t) / denom;
        min_x = (c_x - e_x) * zoom * aspect_inv_w;
        max_x = (c_x + e_x) * zoom * aspect_inv_w;
    }

    float yw = vc.y * persp;
    float d2y = yw * yw + w2;
    if (d2y <= rw2 + 1.0e-6 || w_c <= rw + 1.0e-4) {
        min_y = -1.0;
        max_y =  1.0;
    } else {
        float t = sqrt(max(d2y - rw2, 0.0));
        float denom = max(w2 - rw2, 1.0e-6);
        float c_y = (vc.y * w_c) / denom;
        float e_y = (r * t) / denom;
        min_y = (c_y - e_y) * zoom * aspect_inv_h;
        max_y = (c_y + e_y) * zoom * aspect_inv_h;
    }
    out_min_ndc = float2(min_x, min_y);
    out_max_ndc = float2(max_x, max_y);
}

// Quaternion primitives (xyzw layout)
static inline float4 gold_quat_mul(float4 a, float4 b) {
    return float4(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    );
}

static inline float3 gold_quat_rot(float4 q, float3 v) {
    float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

static inline float3 gold_quat_inv_rot(float4 q, float3 v) {
    float3 t = 2.0 * cross(-q.xyz, v);
    return v + q.w * t + cross(-q.xyz, t);
}

// PCG32 hash, Interleaved Gradient Noise, 1-cycle reversebits Hammersley
static inline uint gold_pcg_hash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

static inline float gold_ign(float2 px) {
    return frac(52.9829189 * frac(dot(px, float2(0.06711056, 0.00583715))));
}

static inline float2 gold_hammersley(uint i, uint n) {
    return float2(float(i) / float(max(n, 1u)), float(reversebits(i)) * 2.3283064365386963e-10);
}

static inline float gold_srgb_to_lin_1(float c) {
    float x = max(c, 0.0);
    return (x <= 0.04045) ? (x * (1.0 / 12.92)) : pow((x + 0.055) * (1.0 / 1.055), 2.4);
}

static inline float3 gold_srgb_to_lin(float3 c) {
    return float3(gold_srgb_to_lin_1(c.r), gold_srgb_to_lin_1(c.g), gold_srgb_to_lin_1(c.b));
}

static inline float gold_lin_to_srgb_1(float c) {
    float x = max(c, 0.0);
    return (x <= 0.0031308) ? (x * 12.92) : (1.055 * pow(x, 1.0 / 2.4) - 0.055);
}

static inline float3 gold_lin_to_srgb(float3 c) {
    return float3(gold_lin_to_srgb_1(c.r), gold_lin_to_srgb_1(c.g), gold_lin_to_srgb_1(c.b));
}
