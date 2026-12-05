struct CardPush {
    float2 center_px; // Card center in screen pixels (+Y down)
    float2 half_px;   // Card half-width, half-height in pixels
    float  rot_rad;   // Clockwise rotation in radians
    float  swipe_t;   // [-1..+1] live swipe ratio
    float  time_s;
    float  alpha;
    uint   char_id;   // 0..9 portrait ID, 99 = deck back
    uint   fb_w;
    uint   fb_h;
    uint   flags;     // bit0 = draw swipe stamp banner, bit1 = ending frame
    float4 accent;    // Character accent sRGB + unused
    float4 bg_tint;   // Character portrait background tint sRGB + unused
};
[[vk::push_constant]] CardPush pc;

struct VsOut {
    float4 pos : SV_Position;
    [[vk::location(0)]] float2 local_px : TEXCOORD0;
};

[shader("vertex")]
VsOut main(uint vid : SV_VertexID) {
    static const float2 k_corners[6] = {
        float2(-1.0, -1.0), float2( 1.0, -1.0), float2( 1.0,  1.0),
        float2(-1.0, -1.0), float2( 1.0,  1.0), float2(-1.0,  1.0),
    };
    float2 c = k_corners[vid % 6u];
    // Expand quad generously (30px horizontal, 40px vertical) so the +12px/+24px soft drop shadow is never clipped
    float2 local = c * (pc.half_px + float2(30.0, 40.0));
    float  cs = cos(pc.rot_rad);
    float  sn = sin(pc.rot_rad);
    float2 rot_p = float2(local.x * cs - local.y * sn,
                          local.x * sn + local.y * cs);
    float2 px = pc.center_px + rot_p;

    float2 ndc = float2((px.x / float(pc.fb_w)) * 2.0 - 1.0,
                        (px.y / float(pc.fb_h)) * 2.0 - 1.0);
    VsOut o;
    o.pos      = float4(ndc, 0.0, 1.0);
    o.local_px = local;
    return o;
}
