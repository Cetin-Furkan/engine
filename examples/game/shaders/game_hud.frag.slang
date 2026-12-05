// Sleek Cinema 2D HUD fragment shader (subtle top-sheen bevel gradient on bars/cards).

struct HudFSIn {
    float2 uv   : TEXCOORD0;
    float4 rgba : COLOR0;
};

[shader("fragment")]
float4 main(HudFSIn i) : SV_Target0 {
    float4 col = i.rgba;
    if (i.uv.x >= 0.0) {
        // Vertical glossy bevel sheen: subtle bright top lip + grounded lower shade
        float top_sheen = smoothstep(0.45, 0.0, i.uv.y) * 0.16;
        float bot_shade = smoothstep(0.55, 1.0, i.uv.y) * 0.14;
        col.rgb = saturate(col.rgb * (1.0 - bot_shade) + top_sheen * col.rgb + top_sheen * 0.06);
    }
    return col;
}
