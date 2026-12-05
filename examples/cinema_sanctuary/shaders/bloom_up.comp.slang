#include "cinema_common.slang"

[[vk::binding(0, 0)]] Sampler2D           g_lo;
[[vk::binding(1, 0)]] Sampler2D           g_hi;
[[vk::binding(2, 0)]] RWTexture2D<float4> g_dst;

struct BloomUpPush {
    uint  dst_w;
    uint  dst_h;
    float radius;
    float mix_w;
};
[[vk::push_constant]] BloomUpPush pc;

[shader("compute")]
[numthreads(16, 4, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.dst_w || tid.y >= pc.dst_h) {
        return;
    }
    float2 inv = 1.0 / float2(float(pc.dst_w), float(pc.dst_h));
    float2 uv  = (float2(tid.xy) + 0.5) * inv;
    float2 r   = inv * pc.radius;

    // 3x3 Tent filter
    float3 s = float3(0.0, 0.0, 0.0);
    s += g_lo.SampleLevel(uv + float2(-r.x,  r.y), 0.0).rgb * 1.0;
    s += g_lo.SampleLevel(uv + float2( 0.0,  r.y), 0.0).rgb * 2.0;
    s += g_lo.SampleLevel(uv + float2( r.x,  r.y), 0.0).rgb * 1.0;
    s += g_lo.SampleLevel(uv + float2(-r.x,  0.0), 0.0).rgb * 2.0;
    s += g_lo.SampleLevel(uv,                      0.0).rgb * 4.0;
    s += g_lo.SampleLevel(uv + float2( r.x,  0.0), 0.0).rgb * 2.0;
    s += g_lo.SampleLevel(uv + float2(-r.x, -r.y), 0.0).rgb * 1.0;
    s += g_lo.SampleLevel(uv + float2( 0.0, -r.y), 0.0).rgb * 2.0;
    s += g_lo.SampleLevel(uv + float2( r.x, -r.y), 0.0).rgb * 1.0;
    s *= (1.0 / 16.0);

    float3 hi = g_hi.SampleLevel(uv, 0.0).rgb;
    g_dst[tid.xy] = float4(hi + s * pc.mix_w, 1.0);
}
