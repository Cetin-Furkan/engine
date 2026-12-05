struct GoldGlyphInst {
    float4 rect_px; // x0, y0, w, h
    float4 uv_px;   // u0, v0, u1, v1 (atlas texels)
    float4 rgba;    // sRGB rgba
    float4 xform;   // pivot_x, pivot_y, rot_rad, pad
};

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

[shader("vertex")]
VsOut main(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    VsOut o;
    GoldGlyphInst *glyphs = (GoldGlyphInst *)pc.glyphs_bda;
    GoldGlyphInst g = glyphs[iid];

    static const float2 k_tri[6] = {
        float2(0.0, 0.0), float2(1.0, 0.0), float2(1.0, 1.0),
        float2(0.0, 0.0), float2(1.0, 1.0), float2(0.0, 1.0)
    };
    float2 t = k_tri[vid];
    float2 px = g.rect_px.xy + g.rect_px.zw * t;

    if (abs(g.xform.z) > 1.0e-5) {
        float s, c;
        sincos(g.xform.z, s, c);
        float2 d = px - g.xform.xy;
        px = g.xform.xy + float2(c * d.x - s * d.y, s * d.x + c * d.y);
    }

    float2 ndc = float2((px.x / max(pc.fb_w, 1.0)) * 2.0 - 1.0,
                        (px.y / max(pc.fb_h, 1.0)) * 2.0 - 1.0);
    o.pos  = float4(ndc, 0.0, 1.0);
    o.uv   = lerp(g.uv_px.xy, g.uv_px.zw, t);
    o.rgba = g.rgba;
    return o;
}
