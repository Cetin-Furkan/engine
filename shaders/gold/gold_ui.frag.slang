#include "gold_math.slang"

struct VsOut {
    float4 pos    : SV_Position;
    float2 local  : TEXCOORD0;
    float2 half_s : TEXCOORD1;
    float4 fill   : TEXCOORD2;
    float4 border : TEXCOORD3;
    float4 params : TEXCOORD4;
};

static inline float sd_round_box(float2 p, float2 b, float r) {
    float rr = min(r, min(b.x, b.y));
    float2 q = abs(p) - b + float2(rr, rr);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - rr;
}

[shader("fragment")]
float4 main(VsOut inp) : SV_Target0 {
    float radius    = inp.params.x;
    float border_px = inp.params.y;
    float shadow_px = inp.params.z;

    float d = sd_round_box(inp.local, inp.half_s, radius);
    float aa = 0.75;

    float fill_cov = 1.0 - smoothstep(-aa, aa, d);
    float3 fill_lin = gold_srgb_to_lin(inp.fill.rgb);
    float  fill_a   = inp.fill.a * fill_cov;

    // Subtle top-edge highlight bevel when shadow_px >= 0
    float top_hi = smoothstep(inp.half_s.y, -inp.half_s.y, inp.local.y);
    fill_lin *= (0.94 + 0.08 * top_hi);

    // Optional soft drop shadow
    float sh_a = 0.0;
    if (shadow_px > 0.5) {
        float ds = sd_round_box(inp.local - float2(0.0, shadow_px * 0.35), inp.half_s, radius);
        sh_a = (1.0 - smoothstep(-2.0, shadow_px, ds)) * 0.36 * inp.fill.a;
    }

    // Porter-Duff over: shadow -> fill -> border
    float3 col = float3(0.0, 0.0, 0.0);
    float  a   = sh_a;

    col = fill_lin * fill_a + col * (1.0 - fill_a);
    a   = fill_a + a * (1.0 - fill_a);

    if (border_px > 0.05 && inp.border.a > 0.001) {
        float inner = sd_round_box(inp.local, max(inp.half_s - float2(border_px, border_px), float2(0.0, 0.0)),
                                   max(radius - border_px, 0.0));
        float ring_cov = clamp(fill_cov - (1.0 - smoothstep(-aa, aa, inner)), 0.0, 1.0);
        float ba = inp.border.a * ring_cov;
        float3 b_lin = gold_srgb_to_lin(inp.border.rgb);
        col = b_lin * ba + col * (1.0 - ba);
        a   = ba + a * (1.0 - ba);
    }

    if (a <= 0.001) discard;
    return float4(col / max(a, 1.0e-5), a);
}
