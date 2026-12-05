#include "agg_common.slang"

struct FloorPush {
    uint64_t specs_bda;
    uint64_t stats_bda;
    int      focused_stone;
    uint     stone_count;
    float    pad0;
    float    pad1;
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

    // Subtle matte dark-slate laboratory specimen table with crisp metric calibration ticks
    float3 base_c = lerp(float3(0.015, 0.018, 0.024), float3(0.044, 0.050, 0.060), fade);

    // Fine 2 cm + 10 cm calibration grid lines (anti-aliased via fwidth!)
    float2 g_fine  = abs(frac(world_p.xz * 20.0 + 0.5) - 0.5) / max(fwidth(world_p.xz * 20.0), float2(1.0e-4));
    float  l_fine  = 1.0 - saturate(min(g_fine.x, g_fine.y));
    float2 g_major = abs(frac(world_p.xz * 4.0 + 0.5) - 0.5)  / max(fwidth(world_p.xz * 4.0),  float2(1.0e-4));
    float  l_major = 1.0 - saturate(min(g_major.x, g_major.y));

    float3 col = base_c + float3(0.016, 0.022, 0.030) * l_fine * fade
                        + float3(0.030, 0.042, 0.058) * l_major * fade;

    // Grounded soft contact shadows + subtle specimen pedestal rings from GPU-computed stats!
    AggregateStatsGpu *stats = (AggregateStatsGpu *)pc.stats_bda;
    float shadow = 1.0;
    float ring_glow = 0.0;
    float3 ring_col = float3(0.18, 0.72, 0.96);

    uint sc = min(pc.stone_count, AGG_STONE_COUNT);
    for (uint s = 0u; s < sc; ++s) {
        float4 c = stats[s].center_stage; // xz = stage pos, y = mid height, w = radius
        float rad = max(c.w, 0.05);
        // Key light casts soft offset shadow slightly toward (-0.62, -0.52)
        float2 d_core = world_p.xz - c.xz;
        float2 d_cast = world_p.xz - (c.xz - float2(0.024, 0.020) * (c.y / 0.06));

        float ao_core = smoothstep(rad * 0.22, rad * 1.15, length(d_core));
        float ao_cast = smoothstep(rad * 0.35, rad * 1.45, length(d_cast));
        shadow *= lerp(0.28, 1.0, ao_core) * lerp(0.60, 1.0, ao_cast);

        // Clean specimen station calibration circle under every stone (brighter cyan if focused!)
        float rr = length(d_core);
        float ring_r = rad * 1.24;
        float ring_w = (int(s) == pc.focused_stone) ? 0.0045 : 0.0022;
        float ring_a = smoothstep(ring_w, 0.0, abs(rr - ring_r));
        float mult   = (int(s) == pc.focused_stone) ? 0.95 : 0.16;
        ring_glow    = max(ring_glow, ring_a * mult);
    }

    col *= shadow;
    col += ring_col * ring_glow * fade;

    // Blend cleanly into the exact clear color at the horizon edge
    float edge_alpha = smoothstep(4.4, 1.6, r_cam);
    col = lerp(float3(0.015, 0.018, 0.024), col, edge_alpha);
    return float4(col, 1.0);
}
