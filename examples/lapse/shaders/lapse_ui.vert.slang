struct UiInst {
    float4 rect_px;     // x0, y0, width, height (top-left pixel coords)
    float4 fill_rgba;   // sRGB fill color + alpha
    float4 border_rgba; // sRGB border/secondary color + alpha
    float4 params;      // x=radius_px, y=border_px, z=kind, w=fill_t or extra
};

struct UiPush {
    uint64_t insts_bda;
    uint     fb_w;
    uint     fb_h;
    float    time_s;
    float    pad;
};
[[vk::push_constant]] UiPush pc;

struct VsOut {
    float4 pos : SV_Position;
    [[vk::location(0)]] float2 local_px    : TEXCOORD0;
    [[vk::location(1)]] float2 half_px     : TEXCOORD1;
    [[vk::location(2)]] float4 fill_rgba   : TEXCOORD2;
    [[vk::location(3)]] float4 border_rgba : TEXCOORD3;
    [[vk::location(4)]] float4 params      : TEXCOORD4;
};

[shader("vertex")]
VsOut main(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    UiInst ins = ((UiInst *)pc.insts_bda)[iid];
    static const float2 k_corners[6] = {
        float2(0.0, 0.0), float2(1.0, 0.0), float2(1.0, 1.0),
        float2(0.0, 0.0), float2(1.0, 1.0), float2(0.0, 1.0),
    };
    float2 c   = k_corners[vid % 6u];
    // Expand quad by 16px on panels so the +4px/+10px soft drop shadow is never clipped
    float  pad = (ins.params.z < 0.5) ? 16.0 : 2.0;
    float2 p0  = ins.rect_px.xy - float2(pad, pad);
    float2 sz  = ins.rect_px.zw + float2(pad * 2.0, pad * 2.0);
    float2 px  = p0 + c * sz;

    float2 ndc = float2((px.x / float(pc.fb_w)) * 2.0 - 1.0,
                        (px.y / float(pc.fb_h)) * 2.0 - 1.0);
    float2 cen = ins.rect_px.xy + ins.rect_px.zw * 0.5;

    VsOut o;
    o.pos         = float4(ndc, 0.0, 1.0);
    o.local_px    = px - cen;
    o.half_px     = ins.rect_px.zw * 0.5;
    o.fill_rgba   = ins.fill_rgba;
    o.border_rgba = ins.border_rgba;
    o.params      = ins.params;
    return o;
}
