#include "gold_math.slang"

struct GoldTextPush {
    uint64_t glyphs_bda;
    uint64_t atlas_bda;
    float    fb_w;
    float    fb_h;
    uint     atlas_dim;
    uint     glyph_count;
};

[[vk::push_constant]] GoldTextPush pc;

struct VsOut {
    float4 pos  : SV_Position;
    float2 uv   : TEXCOORD0;
    float4 rgba : TEXCOORD1;
};

static inline float sample_atlas_bilinear(uint8_t *atlas, uint dim, float2 uv) {
    float2 p = clamp(uv - 0.5, float2(0.0, 0.0), float2(float(dim - 1u), float(dim - 1u)));
    uint2 i0 = uint2(p);
    uint2 i1 = min(i0 + uint2(1u, 1u), uint2(dim - 1u, dim - 1u));
    float2 f = frac(p);
    float c00 = float(atlas[i0.y * dim + i0.x]) * (1.0 / 255.0);
    float c10 = float(atlas[i0.y * dim + i1.x]) * (1.0 / 255.0);
    float c01 = float(atlas[i1.y * dim + i0.x]) * (1.0 / 255.0);
    float c11 = float(atlas[i1.y * dim + i1.x]) * (1.0 / 255.0);
    return lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.y);
}

[shader("fragment")]
float4 main(VsOut inp) : SV_Target0 {
    uint8_t *atlas = (uint8_t *)pc.atlas_bda;
    float2 du = ddx(inp.uv) * 0.25;
    float2 dv = ddy(inp.uv) * 0.25;
    float cov = 0.25 * (
        sample_atlas_bilinear(atlas, pc.atlas_dim, inp.uv - du - dv) +
        sample_atlas_bilinear(atlas, pc.atlas_dim, inp.uv + du - dv) +
        sample_atlas_bilinear(atlas, pc.atlas_dim, inp.uv - du + dv) +
        sample_atlas_bilinear(atlas, pc.atlas_dim, inp.uv + du + dv)
    );
    // Guard BEFORE pow() to prevent SPIR-V Pow(0, y) UB!
    if (cov <= 0.002) discard;
    cov = pow(cov, 0.88);
    float3 lin = gold_srgb_to_lin(inp.rgba.rgb);
    return float4(lin, inp.rgba.a * cov);
}
