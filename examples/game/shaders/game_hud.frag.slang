// Crisp alpha-blended 2D HUD overlay fragment shader.

struct HudFSIn {
    float4 rgba : COLOR0;
};

[shader("fragment")]
float4 main(HudFSIn i) : SV_Target0 {
    return i.rgba;
}
