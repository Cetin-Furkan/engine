// Fullscreen sky triangle at Reverse-Z infinity (z = 0.0).
// Drawn AFTER opaque scene geometry with depthCompare=EQUAL so hardware Early-Z
// skips 100% of pixels covered by characters, platforms, and arena floor.

struct SkyVSOut {
    float4 pos : SV_Position;
};

[shader("vertex")]
SkyVSOut main(uint vid : SV_VertexID) {
    float2 uv = float2((vid << 1) & 2, vid & 2);
    SkyVSOut o;
    o.pos = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    return o;
}
