// Transient BDA 2D HUD overlay vertex shader (1x B8G8R8A8_SRGB pass after AgX).

struct GameHudVert {
    float2 pos_px;
    float2 pad;
    float4 rgba;
};

struct GameHudPush {
    uint64_t verts_bda;
    uint     fb_w;
    uint     fb_h;
};

[[vk::push_constant]]
ConstantBuffer<GameHudPush> pc;

struct HudVSOut {
    float4 pos  : SV_Position;
    float4 rgba : COLOR0;
};

[shader("vertex")]
HudVSOut main(uint vid : SV_VertexID) {
    GameHudVert *verts = (GameHudVert *)pc.verts_bda;
    GameHudVert v = verts[vid];

    float inv_w = 2.0 / max(float(pc.fb_w), 1.0);
    float inv_h = 2.0 / max(float(pc.fb_h), 1.0);

    HudVSOut o;
    // Top-left pixel origin -> Vulkan NDC (-1,-1 top-left to +1,+1 bottom-right)
    o.pos  = float4(v.pos_px.x * inv_w - 1.0, v.pos_px.y * inv_h - 1.0, 0.0, 1.0);
    o.rgba = v.rgba;
    return o;
}
