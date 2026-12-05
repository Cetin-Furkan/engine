#include "sand_common.slang"

struct FloorPush {
    uint64_t stats_bda;
    int      focused_grain;
    uint     grain_count;
    float4   cam_right;
    float4   cam_up;
    float4   cam_fwd;
    float4   cam_pos;
};
[[vk::push_constant]] FloorPush pc;

[shader("fragment")]
float4 main([[vk::location(0)]] float3 world_p : TEXCOORD0) : SV_Target0 {
    float r_cam = length(world_p.xz);
    float fade  = exp(-r_cam * r_cam * 0.22);

    float3 base_c = lerp(float3(0.015, 0.018, 0.024), float3(0.042, 0.048, 0.058), fade);

    float2 g_fine  = abs(frac(world_p.xz * 20.0 + 0.5) - 0.5) / max(fwidth(world_p.xz * 20.0), float2(1.0e-4));
    float  l_fine  = 1.0 - saturate(min(g_fine.x, g_fine.y));
    float2 g_major = abs(frac(world_p.xz * 4.0 + 0.5) - 0.5)  / max(fwidth(world_p.xz * 4.0),  float2(1.0e-4));
    float  l_major = 1.0 - saturate(min(g_major.x, g_major.y));

    float3 col = base_c + float3(0.014, 0.020, 0.028) * l_fine * fade
                        + float3(0.026, 0.038, 0.052) * l_major * fade;

    SandStatsGpu *stats = (SandStatsGpu *)pc.stats_bda;
    float shadow    = 1.0;
    float ring_glow = 0.0;
    uint  gc        = min(pc.grain_count, SAND_GRAIN_COUNT);

    [loop]
    for (uint s = 0u; s < gc; ++s) {
        float4 c   = stats[s].center_stage;
        float  rad = max(c.w, 0.05);
        float2 dc  = world_p.xz - c.xz;
        float2 dk  = world_p.xz - (c.xz - float2(0.022, 0.018) * (c.y / 0.06));
        shadow *= lerp(0.32, 1.0, smoothstep(rad * 0.22, rad * 1.12, length(dc)))
                * lerp(0.64, 1.0, smoothstep(rad * 0.35, rad * 1.40, length(dk)));

        float rr     = length(dc);
        float ring_r = rad * 1.24;
        float ring_w = (int(s) == pc.focused_grain) ? 0.0045 : 0.0020;
        float ring_a = smoothstep(ring_w, 0.0, abs(rr - ring_r));
        ring_glow    = max(ring_glow, ring_a * ((int(s) == pc.focused_grain) ? 0.95 : 0.16));
    }

    col *= shadow;
    col += float3(0.95, 0.72, 0.30) * ring_glow * fade;

    float edge_alpha = smoothstep(4.4, 1.6, r_cam);
    col = lerp(float3(0.015, 0.018, 0.024), col, edge_alpha);
    return float4(col, 1.0);
}
