// Slang 2026 Compute Physical Atmospheric Sky + Octahedral GGX Pre-Filtered Specular IBL
// mip_idx == 0: renders physical Rayleigh+Mie sky into 256x256 octahedral mip 0
// mip_idx >= 1: importance-samples GGX roughness lobe from mip 0 into mip 1..5

#include "lighting_sky.slang"

[[vk::binding(0, 0)]]
RWTexture2D<float4> g_out_mip;

[[vk::binding(1, 0)]]
Sampler2D g_src_env;

struct IblEnvPush {
    float3 sun_dir;
    float  turbidity;
    uint   dst_dim;
    uint   mip_idx;
    uint   mip_count;
    float  roughness;
};
[[vk::push_constant]] IblEnvPush pc;

float radical_inverse_env(uint bits) {
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return float(bits) * 2.3283064365386963e-10;
}

float3 importance_sample_ggx_world(float2 xi, float3 N, float roughness) {
    float a     = roughness * roughness;
    float phi   = 2.0 * k_sky_pi * xi.x;
    float cos_t = sqrt(max((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y), 0.0));
    float sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
    float3 H_tan = float3(cos(phi) * sin_t, sin(phi) * sin_t, cos_t);

    float3 up = abs(N.z) < 0.999 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    float3 tx = normalize(cross(up, N));
    float3 ty = cross(N, tx);
    return normalize(tx * H_tan.x + ty * H_tan.y + N * H_tan.z);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint dim = max(pc.dst_dim, 1u);
    if (tid.x >= dim || tid.y >= dim) {
        return;
    }

    float2 uv = (float2(tid.xy) + float2(0.5)) / float2(float(dim));
    float  p_len = 1.0;
    float3 N = lighting_oct_env_decode(uv, p_len);

    // Mip 0: Physical Rayleigh + Mie Atmospheric Sky (with soft Mie halo, no single-texel disc spike)
    if (pc.mip_idx == 0u) {
        float3 rad = lighting_eval_physical_sky(N, pc.sun_dir, pc.turbidity, false);
        // Add subtle soft studio sun highlight into mip 0 for crisp mirror reflections without aliasing
        float  sdot = max(dot(N, normalize(pc.sun_dir)), 0.0);
        float  day  = smoothstep(-0.04, 0.12, normalize(pc.sun_dir).z);
        rad += float3(4.5, 4.0, 3.2) * (pow(sdot, 96.0) * day);
        g_out_mip[tid.xy] = float4(min(rad, float3(64.0)), 1.0);
        return;
    }

    // Mips 1..5: GGX Importance-Sampled Pre-Filtered Specular Environment
    float  rgh      = clamp(pc.roughness, 0.04, 1.0);
    float3 R        = N;
    float3 V        = R;
    uint   samples  = (pc.mip_idx <= 2u) ? 40u : 64u;
    float3 prefilt  = float3(0.0);
    float  w_sum    = 0.0;

    for (uint i = 0u; i < samples; ++i) {
        float2 xi  = float2(float(i) / float(samples), radical_inverse_env(i));
        float3 H   = importance_sample_ggx_world(xi, N, rgh);
        float3 L   = normalize(2.0 * dot(V, H) * H - V);
        float  ndl = dot(N, L);
        if (ndl > 0.0) {
            float2 luv = lighting_oct_env_encode(L);
            float3 col = g_src_env.SampleLevel(luv, 0.0).rgb;
            prefilt += min(col, float3(64.0)) * ndl;
            w_sum   += ndl;
        }
    }

    float3 out_rgb = (w_sum > 1.0e-5) ? (prefilt / w_sum) : g_src_env.SampleLevel(uv, 0.0).rgb;
    g_out_mip[tid.xy] = float4(max(out_rgb, float3(0.0)), 1.0);
}
