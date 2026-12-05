#include "cinema_common.slang"

[[vk::binding(0, 0)]] Sampler2D           g_vol_in;
[[vk::binding(1, 0)]] RWTexture2D<float4> g_vol_out;

struct BlurPush {
    uint w;
    uint h;
    uint dir_x;
    uint dir_y;
};
[[vk::push_constant]] BlurPush pc;

[shader("compute")]
[numthreads(16, 4, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.w || tid.y >= pc.h) {
        return;
    }
    float2 inv_sz = 1.0 / float2(float(pc.w), float(pc.h));
    float2 uv0    = (float2(tid.xy) + 0.5) * inv_sz;
    float4 c0     = g_vol_in.SampleLevel(uv0, 0.0);
    float  d0     = c0.a;

    static const float k_w[5] = { 0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216 };
    float2 step_uv = float2(float(pc.dir_x), float(pc.dir_y)) * inv_sz * 1.5;

    float3 sum  = c0.rgb * k_w[0];
    float  wsum = k_w[0];
    [unroll]
    for (int i = 1; i <= 4; ++i) {
        float2 off = step_uv * float(i);
        float4 sp  = g_vol_in.SampleLevel(uv0 + off, 0.0);
        float4 sm  = g_vol_in.SampleLevel(uv0 - off, 0.0);
        float  wp  = k_w[i] * exp(-abs(sp.a - d0) * 1.35);
        float  wm  = k_w[i] * exp(-abs(sm.a - d0) * 1.35);
        sum  += sp.rgb * wp + sm.rgb * wm;
        wsum += wp + wm;
    }
    g_vol_out[tid.xy] = float4(sum / max(wsum, 1.0e-5), d0);
}
