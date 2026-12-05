#include "cinema_common.slang"

[[vk::binding(0, 0)]] Sampler2D           g_src;
[[vk::binding(1, 0)]] RWTexture2D<float4> g_dst;

struct BloomDownPush {
    uint  dst_w;
    uint  dst_h;
    uint  first_mip;
    float threshold;
};
[[vk::push_constant]] BloomDownPush pc;

static inline float karis_w(float3 c) {
    float l = dot(c, float3(0.2126, 0.7152, 0.0722));
    return 1.0 / (1.0 + l);
}

static inline float3 soft_thresh(float3 c, float th) {
    float br = max(c.r, max(c.g, c.b));
    float knee = th * 0.6 + 1.0e-4;
    float soft = clamp(br - th + knee, 0.0, 2.0 * knee);
    soft = (soft * soft) / (4.0 * knee + 1.0e-4);
    float contrib = max(soft, br - th) / max(br, 1.0e-4);
    return c * max(contrib, 0.0);
}

[shader("compute")]
[numthreads(16, 4, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.dst_w || tid.y >= pc.dst_h) {
        return;
    }
    float2 inv = 1.0 / float2(float(pc.dst_w), float(pc.dst_h));
    float2 uv  = (float2(tid.xy) + 0.5) * inv;
    float2 t   = inv * 0.5;

    // 13-tap Jimenez downsample with Karis weighting on Mip 0
    float3 a = g_src.SampleLevel(uv + float2(-2.0 * t.x,  2.0 * t.y), 0.0).rgb;
    float3 b = g_src.SampleLevel(uv + float2( 0.0,        2.0 * t.y), 0.0).rgb;
    float3 c = g_src.SampleLevel(uv + float2( 2.0 * t.x,  2.0 * t.y), 0.0).rgb;
    float3 d = g_src.SampleLevel(uv + float2(-2.0 * t.x,  0.0      ), 0.0).rgb;
    float3 e = g_src.SampleLevel(uv,                                   0.0).rgb;
    float3 f = g_src.SampleLevel(uv + float2( 2.0 * t.x,  0.0      ), 0.0).rgb;
    float3 g = g_src.SampleLevel(uv + float2(-2.0 * t.x, -2.0 * t.y), 0.0).rgb;
    float3 h = g_src.SampleLevel(uv + float2( 0.0,       -2.0 * t.y), 0.0).rgb;
    float3 i = g_src.SampleLevel(uv + float2( 2.0 * t.x, -2.0 * t.y), 0.0).rgb;
    float3 j = g_src.SampleLevel(uv + float2(-t.x,        t.y      ), 0.0).rgb;
    float3 k = g_src.SampleLevel(uv + float2( t.x,        t.y      ), 0.0).rgb;
    float3 l = g_src.SampleLevel(uv + float2(-t.x,       -t.y      ), 0.0).rgb;
    float3 m = g_src.SampleLevel(uv + float2( t.x,       -t.y      ), 0.0).rgb;

    float3 out_c;
    if (pc.first_mip != 0u) {
        float3 g0 = soft_thresh((j + k + l + m) * 0.25, pc.threshold);
        float3 g1 = soft_thresh((a + b + d + e) * 0.25, pc.threshold);
        float3 g2 = soft_thresh((b + c + e + f) * 0.25, pc.threshold);
        float3 g3 = soft_thresh((d + e + g + h) * 0.25, pc.threshold);
        float3 g4 = soft_thresh((e + f + h + i) * 0.25, pc.threshold);
        float w0 = karis_w(g0) * 0.5;
        float w1 = karis_w(g1) * 0.125;
        float w2 = karis_w(g2) * 0.125;
        float w3 = karis_w(g3) * 0.125;
        float w4 = karis_w(g4) * 0.125;
        out_c = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / max(w0 + w1 + w2 + w3 + w4, 1.0e-5);
    } else {
        out_c = e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
    }
    g_dst[tid.xy] = float4(max(out_c, float3(0.0, 0.0, 0.0)), 1.0);
}
