#include "gold_math.slang"

struct GoldUiRect {
    float4 rect_px;  // x0, y0, w, h
    float4 fill;     // sRGB rgba
    float4 border;   // sRGB rgba
    float4 params;   // radius_px, border_px, shadow_px, flags
};

struct GoldUiPush {
    uint64_t rects_bda;
    float    fb_w;
    float    fb_h;
    uint     rect_count;
    float    time_s;
};

[[vk::push_constant]] GoldUiPush pc;

struct VsOut {
    float4 pos    : SV_Position;
    float2 local  : TEXCOORD0;
    float2 half_s : TEXCOORD1;
    float4 fill   : TEXCOORD2;
    float4 border : TEXCOORD3;
    float4 params : TEXCOORD4;
};

[shader("vertex")]
VsOut main(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    VsOut o;
    GoldUiRect *rects = (GoldUiRect *)pc.rects_bda;
    GoldUiRect r = rects[iid];

    static const float2 k_tri[6] = {
        float2(0.0, 0.0), float2(1.0, 0.0), float2(1.0, 1.0),
        float2(0.0, 0.0), float2(1.0, 1.0), float2(0.0, 1.0)
    };
    float2 uv = k_tri[vid];
    float pad = max(r.params.z + 4.0, 4.0);
    float2 sz = r.rect_px.zw;
    float2 p0 = r.rect_px.xy - float2(pad, pad);
    float2 p1 = r.rect_px.xy + sz + float2(pad, pad);
    float2 px = lerp(p0, p1, uv);

    float2 ndc = float2((px.x / max(pc.fb_w, 1.0)) * 2.0 - 1.0,
                        (px.y / max(pc.fb_h, 1.0)) * 2.0 - 1.0);
    o.pos    = float4(ndc, 0.0, 1.0);
    o.local  = px - (r.rect_px.xy + sz * 0.5);
    o.half_s = sz * 0.5;
    o.fill   = r.fill;
    o.border = r.border;
    o.params = r.params;
    return o;
}
