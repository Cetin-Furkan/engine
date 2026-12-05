struct UiInst {
    float4 rect_px;
    float4 fill_rgba;
    float4 border_rgba;
    float4 params; // x = radius_px, y = border_px
};

struct UiPush {
    uint64_t insts_bda;
    uint     fb_w;
    uint     fb_h;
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
    static const float2 k_c[6] = {
        float2(0.0, 0.0), float2(1.0, 0.0), float2(1.0, 1.0),
        float2(0.0, 0.0), float2(1.0, 1.0), float2(0.0, 1.0),
    };
    float2 c   = k_c[vid % 6u];
    float2 px  = ins.rect_px.xy + c * ins.rect_px.zw;
    float2 ndc = float2((px.x / float(pc.fb_w)) * 2.0 - 1.0,
                        (px.y / float(pc.fb_h)) * 2.0 - 1.0);
    VsOut o;
    o.pos         = float4(ndc, 0.0, 1.0);
    o.local_px    = (c - 0.5) * ins.rect_px.zw;
    o.half_px     = ins.rect_px.zw * 0.5;
    o.fill_rgba   = ins.fill_rgba;
    o.border_rgba = ins.border_rgba;
    o.params      = ins.params;
    return o;
}
