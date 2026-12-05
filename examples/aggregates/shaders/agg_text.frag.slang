struct TextPush {
    uint64_t glyphs_bda;
    uint64_t atlas_bda;
    uint     fb_w;
    uint     fb_h;
    uint     atlas_dim;
    float    pad0;
};
[[vk::push_constant]] TextPush pc;

float srgb_to_lin(float c) {
    c = saturate(c);
    return (c <= 0.04045) ? (c / 12.92) : pow((c + 0.055) / 1.055, 2.4);
}
float3 srgb3(float3 c) {
    return float3(srgb_to_lin(c.r), srgb_to_lin(c.g), srgb_to_lin(c.b));
}

float atlas_sample(float2 p) {
    int dim = int(pc.atlas_dim);
    float2 f = p - 0.5;
    int2 i0 = clamp(int2(floor(f)), int2(0), int2(dim - 1));
    int2 i1 = min(i0 + int2(1), int2(dim - 1));
    float2 t = frac(f);

    uint8_t *a = (uint8_t *)pc.atlas_bda;
    float v00 = float(a[i0.y * dim + i0.x]) * (1.0 / 255.0);
    float v10 = float(a[i0.y * dim + i1.x]) * (1.0 / 255.0);
    float v01 = float(a[i1.y * dim + i0.x]) * (1.0 / 255.0);
    float v11 = float(a[i1.y * dim + i1.x]) * (1.0 / 255.0);
    return lerp(lerp(v00, v10, t.x), lerp(v01, v11, t.x), t.y);
}

[shader("fragment")]
float4 main(
    [[vk::location(0)]] float2 uv   : TEXCOORD0,
    [[vk::location(1)]] float4 rgba : TEXCOORD1) : SV_Target0
{
    float2 dx = ddx(uv) * 0.25;
    float2 dy = ddy(uv) * 0.25;
    float cov = 0.25 * (atlas_sample(uv - dx - dy) + atlas_sample(uv + dx - dy) +
                        atlas_sample(uv - dx + dy) + atlas_sample(uv + dx + dy));
    float a = saturate(cov) * rgba.a;
    if (a <= 0.002) {
        discard;
    }
    return float4(srgb3(rgba.rgb), a);
}
