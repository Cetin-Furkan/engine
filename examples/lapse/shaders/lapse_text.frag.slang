struct TextPush {
    uint64_t glyphs_bda;
    uint64_t atlas_bda;
    uint     fb_w;
    uint     fb_h;
    uint     atlas_dim;
    float    spread_px;
};
[[vk::push_constant]] TextPush pc;

float srgb_to_lin(float c) {
    c = saturate(c);
    return (c <= 0.04045) ? (c / 12.92) : pow((c + 0.055) / 1.055, 2.4);
}

float atlas_at(int x, int y) {
    if (x < 0 || y < 0) return 0.0;
    uint ux = uint(x);
    uint uy = uint(y);
    if (ux >= pc.atlas_dim || uy >= pc.atlas_dim) return 0.0;
    uint linear = uy * pc.atlas_dim + ux;
    uint *atlas = (uint *)pc.atlas_bda;
    uint word   = atlas[linear >> 2u];
    uint shift  = (linear & 3u) * 8u;
    return float((word >> shift) & 255u);
}

float sample_cov(float2 uv) {
    float2 p = uv - 0.5;
    int2   i = int2(floor(p));
    float2 f = frac(p);
    float  a = atlas_at(i.x,     i.y);
    float  b = atlas_at(i.x + 1, i.y);
    float  c = atlas_at(i.x,     i.y + 1);
    float  d = atlas_at(i.x + 1, i.y + 1);
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y) * (1.0 / 255.0);
}

[shader("fragment")]
float4 main(
    [[vk::location(0)]] float2 uv   : TEXCOORD0,
    [[vk::location(1)]] float4 rgba : TEXCOORD1) : SV_Target0
{
    // 4-tap supersampled box filter over 64px FreeType atlas for razor-crisp small & rotated text!
    float2 dx = ddx(uv) * 0.25;
    float2 dy = ddy(uv) * 0.25;
    float  cov = 0.25 * (sample_cov(uv - dx - dy) + sample_cov(uv + dx - dy) +
                         sample_cov(uv - dx + dy) + sample_cov(uv + dx + dy));
    // Guard pow(0, y) UB on zero-coverage pixels before optical contrast lift.
    if (cov <= 0.001) {
        discard;
    }
    float  alpha = saturate(pow(cov, 0.86)) * rgba.a;
    if (alpha <= 0.004) {
        discard;
    }
    float3 rgb = float3(srgb_to_lin(rgba.r), srgb_to_lin(rgba.g), srgb_to_lin(rgba.b));
    return float4(rgb, alpha);
}
