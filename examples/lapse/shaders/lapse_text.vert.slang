struct GlyphInst {
    float4 rect_px;   // x0, y0, width, height (in local space before optional rotation)
    float4 uv_px;     // atlas u0, v0, u1, v1 (in atlas texels)
    float4 rgba;      // sRGB color + alpha
    float4 xform;     // x=pivot_x, y=pivot_y, z=rot_rad, w=reserved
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
    static const float2 k_corners[6] = {
        float2(0.0, 0.0), float2(1.0, 0.0), float2(1.0, 1.0),
        float2(0.0, 0.0), float2(1.0, 1.0), float2(0.0, 1.0),
    };
    float2 c  = k_corners[vid % 6u];
    float2 px = g.rect_px.xy + c * g.rect_px.zw;

    // Optional rotation around pivot (locks swipe choice text onto tilted card!)
    if (abs(g.xform.z) > 1.0e-5) {
        float2 rel = px - g.xform.xy;
        float  cs  = cos(g.xform.z);
        float  sn  = sin(g.xform.z);
        px = g.xform.xy + float2(rel.x * cs - rel.y * sn,
                                 rel.x * sn + rel.y * cs);
    }

    float2 ndc = float2((px.x / float(pc.fb_w)) * 2.0 - 1.0,
                        (px.y / float(pc.fb_h)) * 2.0 - 1.0);
    VsOut o;
    o.pos  = float4(ndc, 0.0, 1.0);
    o.uv   = lerp(g.uv_px.xy, g.uv_px.zw, c);
    o.rgba = g.rgba;
    return o;
}
