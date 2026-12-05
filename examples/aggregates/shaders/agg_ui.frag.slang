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

[shader("fragment")]
float4 main(
    [[vk::location(0)]] float2 local_px    : TEXCOORD0,
    [[vk::location(1)]] float2 half_px     : TEXCOORD1,
    [[vk::location(2)]] float4 fill_rgba   : TEXCOORD2,
    [[vk::location(3)]] float4 border_rgba : TEXCOORD3,
    [[vk::location(4)]] float4 params      : TEXCOORD4) : SV_Target0
{
    float d     = sd_round_box(local_px, half_px, params.x);
    float aa    = max(fwidth(d), 0.75);
    float outer = 1.0 - smoothstep(-aa * 0.5, aa * 0.5, d);
    if (outer <= 0.001) {
        discard;
    }
    float bw    = max(params.y, 0.0);
    float inner = 1.0 - smoothstep(-aa * 0.5, aa * 0.5, d + bw);
    float b_m   = saturate(outer - inner);

    float3 rgb  = lerp(fill_rgba.rgb, border_rgba.rgb, b_m * border_rgba.a);
    float  a    = max(fill_rgba.a * inner, border_rgba.a * b_m) * outer;
    return float4(srgb3(rgb), a);
}
