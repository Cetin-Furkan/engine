struct VsOut {
    float4 pos : SV_Position;
    [[vk::location(0)]] float2 uv : TEXCOORD0;
};

[shader("vertex")]
VsOut main(uint vid : SV_VertexID) {
    float2 pos = float2(vid == 1u ? 3.0 : -1.0, vid == 2u ? 3.0 : -1.0);
    VsOut o;
    o.pos = float4(pos, 0.0, 1.0);
    o.uv  = pos * 0.5 + 0.5;
    return o;
}
