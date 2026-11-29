#include "pd_common.slang"

struct UiPush {
    uint64_t insts_bda;
    uint64_t hist_bda;
    uint64_t sensor_bda;
    uint     fb_w;
    uint     fb_h;
    float    pad0;
    float    pad1;
};
[[vk::push_constant]] UiPush pc;

float srgb_to_lin(float c) {
    c = saturate(c);
    return (c <= 0.04045) ? (c / 12.92) : pow((c + 0.055) / 1.055, 2.4);
}
float3 srgb3(float3 c) {
    return float3(srgb_to_lin(c.r), srgb_to_lin(c.g), srgb_to_lin(c.b));
}

float sd_round_box(float2 p, float2 b, float r) {
    float2 q = abs(p) - b + float2(r, r);
    return length(max(q, float2(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

float3 heatmap_pressure(float t) {
    t = saturate(t);
    float3 c0 = float3(0.06, 0.11, 0.22);
    float3 c1 = float3(0.06, 0.44, 0.68);
    float3 c2 = float3(0.14, 0.80, 0.56);
    float3 c3 = float3(0.98, 0.78, 0.18);
    float3 c4 = float3(1.00, 0.28, 0.14);
    float3 c5 = float3(1.00, 0.96, 0.86);
    if (t < 0.22) return lerp(c0, c1, t / 0.22);
    if (t < 0.48) return lerp(c1, c2, (t - 0.22) / 0.26);
    if (t < 0.72) return lerp(c2, c3, (t - 0.48) / 0.24);
    if (t < 0.90) return lerp(c3, c4, (t - 0.72) / 0.18);
    return lerp(c4, c5, (t - 0.90) / 0.10);
}

[shader("fragment")]
float4 main(
    [[vk::location(0)]] float2 local_px    : TEXCOORD0,
    [[vk::location(1)]] float2 half_px     : TEXCOORD1,
    [[vk::location(2)]] float2 uv01        : TEXCOORD2,
    [[vk::location(3)]] float4 fill_rgba   : TEXCOORD3,
    [[vk::location(4)]] float4 border_rgba : TEXCOORD4,
    [[vk::location(5)]] float4 params      : TEXCOORD5) : SV_Target0
{
    float r  = min(params.x, min(half_px.x, half_px.y));
    float d  = sd_round_box(local_px, half_px, r);
    float aa = max(fwidth(d), 0.75);
    float m  = smoothstep(aa, -aa, d);
    if (m <= 0.002) {
        discard;
    }

    int kind = int(round(params.z));
    float3 col = fill_rgba.rgb;
    float  alp = fill_rgba.a;

    if (kind == 1) {
        // Scientific pressure colorbar gradient
        col = heatmap_pressure(uv01.x);
        alp = 0.96;
    } else if (kind == 2 && pc.hist_bda != 0ull && pc.sensor_bda != 0ull) {
        // Live GPU-Direct Acoustic Oscilloscope (reads GPU BDA history with ZERO CPU copy!)
        col = float3(0.045, 0.060, 0.082);
        alp = 0.92;
        // Subtle 4x8 oscilloscope grid lines
        float gx = abs(frac(uv01.x * 8.0) - 0.5);
        float gy = abs(frac(uv01.y * 4.0) - 0.5);
        float gl = smoothstep(0.47, 0.498, max(gx, gy));
        col += float3(0.08, 0.13, 0.18) * gl;

        ConcreteSensorGpu  *sen  = (ConcreteSensorGpu  *)pc.sensor_bda;
        ConcreteHistSample *hist = (ConcreteHistSample *)pc.hist_bda;
        uint head = sen->hist_head;
        uint cnt  = min(head, k_history_len);
        float max_kn = max(params.w, 120.0);

        if (cnt >= 2u) {
            // Map uv01.x [0..1] across full oscilloscope window [0..k_history_len-1]
            float fx   = uv01.x * float(k_history_len - 1u);
            uint  idx0 = uint(floor(fx));
            uint  idx1 = min(idx0 + 1u, k_history_len - 1u);
            float frac_x = fx - float(idx0);

            if (idx1 < cnt) {
                uint base = (head > k_history_len) ? (head - k_history_len) : 0u;
                ConcreteHistSample s0 = hist[(base + idx0) % k_history_len];
                ConcreteHistSample s1 = hist[(base + idx1) % k_history_len];

                float top_v = lerp(s0.top_kn, s1.top_kn, frac_x) / max_kn;
                float bot_v = lerp(s0.bot_kn, s1.bot_kn, frac_x) / max_kn;

                // uv01.y = 0 at top, 1 at bottom -> y_up = 1 - uv01.y
                float y_up = 1.0 - uv01.y;
                float py_top = saturate(0.08 + top_v * 0.84);
                float py_bot = saturate(0.08 + bot_v * 0.84);

                float d_top = abs(y_up - py_top);
                float d_bot = abs(y_up - py_bot);

                // Soft under-curve glow + crisp anti-aliased trace line!
                float top_line = smoothstep(0.024, 0.008, d_top);
                float bot_line = smoothstep(0.026, 0.009, d_bot);
                float top_fill = step(y_up, py_top) * 0.10;
                float bot_fill = step(y_up, py_bot) * 0.14;

                col = lerp(col, float3(0.16, 0.86, 0.98), saturate(top_fill + top_line * 0.95));
                col = lerp(col, float3(1.00, 0.62, 0.16), saturate(bot_fill + bot_line * 0.98));
            }
        }
    }

    if (params.y > 0.1 && border_rgba.a > 0.001) {
        float inner = smoothstep(aa, -aa, d + params.y);
        float bm    = saturate(m - inner);
        col = lerp(col, border_rgba.rgb, bm * border_rgba.a);
        alp = max(alp, bm * border_rgba.a);
    }

    return float4(srgb3(col), m * alp);
}
