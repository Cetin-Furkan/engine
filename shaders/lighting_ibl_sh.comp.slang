// Slang 2026 Single-Workgroup Subgroup-Accelerated L2 Spherical Harmonics (SH9) Projection
// Integrates 32x32 octahedral environment texels with exact octahedral solid-angle Jacobian
// dOmega = 4 * du * dv / |p|^3 and outputs cosine-lobe normalized (E(n) / pi) SH9 to BDA.

#include "lighting_sky.slang"

[[vk::binding(0, 0)]]
Sampler2D g_env_tex;

struct IblShPush {
    uint64_t sh_bda;
    uint     src_mip;
    uint     pad0;
};
[[vk::push_constant]] IblShPush pc;

// Up to 32 subgroups per 256-thread workgroup (covers Intel Iris Xe SIMD8, Wave16, Wave32, and Wave64!)
groupshared float3 s_sh[32][9];
groupshared uint   s_sg_count;

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 gtid : SV_GroupThreadID) {
    if (pc.sh_bda == 0ull) {
        return;
    }

    uint lidx = gtid.y * 16u + gtid.x;
    if (lidx == 0u) {
        s_sg_count = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    // Each thread integrates a 2x2 block of a 32x32 octahedral grid (1024 solid-angle samples)
    float3 acc[9];
    [unroll]
    for (uint b = 0u; b < 9u; ++b) {
        acc[b] = float3(0.0);
    }

    const float du = 1.0 / 32.0;
    const float mip_f = float(pc.src_mip);

    [unroll]
    for (uint sy = 0u; sy < 2u; ++sy) {
        [unroll]
        for (uint sx = 0u; sx < 2u; ++sx) {
            uint gx = gtid.x * 2u + sx;
            uint gy = gtid.y * 2u + sy;
            float2 uv = (float2(float(gx), float(gy)) + float2(0.5)) * du;
            float  p_len = 1.0;
            float3 n = lighting_oct_env_decode(uv, p_len);
            float  d_omega = (4.0 * du * du) / (p_len * p_len * p_len);
            float3 rad = g_env_tex.SampleLevel(uv, mip_f).rgb * d_omega;

            acc[0] += rad * 0.282094792;
            acc[1] += rad * (0.488602512 * n.y);
            acc[2] += rad * (0.488602512 * n.z);
            acc[3] += rad * (0.488602512 * n.x);
            acc[4] += rad * (1.092548431 * n.x * n.y);
            acc[5] += rad * (1.092548431 * n.y * n.z);
            acc[6] += rad * (0.315391565 * (3.0 * n.z * n.z - 1.0));
            acc[7] += rad * (1.092548431 * n.x * n.z);
            acc[8] += rad * (0.546274215 * (n.x * n.x - n.y * n.y));
        }
    }

    // Intra-subgroup reduction via Vulkan 1.4 WaveActiveSum (zero bank conflicts)
    float3 sg_sum[9];
    [unroll]
    for (uint b = 0u; b < 9u; ++b) {
        sg_sum[b] = WaveActiveSum(acc[b]);
    }

    if (WaveIsFirstLane()) {
        uint slot = 0u;
        InterlockedAdd(s_sg_count, 1u, slot);
        if (slot < 32u) {
            [unroll]
            for (uint b = 0u; b < 9u; ++b) {
                s_sh[slot][b] = sg_sum[b];
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Thread 0 completes the <= 32-subgroup reduction & applies Ramamoorthi-Hanrahan A_l / pi factors
    if (lidx == 0u) {
        uint sg_n = min(s_sg_count, 32u);
        // Normalized cosine-lobe irradiance weights (A_0/pi = 1.0, A_1/pi = 2/3, A_2/pi = 1/4)
        static const float k_cos_w[9] = {
            1.0,
            0.666666667, 0.666666667, 0.666666667,
            0.25, 0.25, 0.25, 0.25, 0.25
        };
        float4 *dst = (float4 *)pc.sh_bda;
        [unroll]
        for (uint b = 0u; b < 9u; ++b) {
            float3 total = float3(0.0);
            for (uint s = 0u; s < sg_n; ++s) {
                total += s_sh[s][b];
            }
            dst[b] = float4(total * k_cos_w[b], 0.0);
        }
    }
}
