struct GlyphInst {
    float4 rect_px;
    float4 uv_px;
    float4 rgba;
    float4 xform;
};

struct TextPush {
    uint64_t glyphs_bda;
    uint64_t atlas_bda;
    uint     fb_w;
    uint     fb_h;
    uint     atlas_dim;
    float    spread_px;
};
[[vk::push_constant]] TextPush pc;

struct VsOut {
    float4 pos : SV_Position;
    [[vk::location(0)]] float2 uv   : TEXCOORD0;
    [[vk::location(1)]] float4 rgba : TEXCOORD1;
};

[shader("vertex")]
VsOut main(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    GlyphInst g = ((GlyphInst *)pc.glyphs_bda)[iid];
    static const float2 k_c[6] = {
        float2(0.0, 0.0), float2(1.0, 0.0), float2(1.0, 1.0),
        float2(0.0, 0.0), float2(1.0, 1.0), float2(0.0, 1.0),
    };
    float2 c  = k_c[vid % 6u];
    float2 px = g.rect_px.xy + c * g.rect_px.zw;
    float2 ndc = float2((px.x / float(pc.fb_w)) * 2.0 - 1.0,
                        (px.y / float(pc.fb_h)) * 2.0 - 1.0);
    VsOut o;
    o.pos  = float4(ndc, 0.0, 1.0);
    o.uv   = lerp(g.uv_px.xy, g.uv_px.zw, c);
    o.rgba = g.rgba;
    return o;
}
