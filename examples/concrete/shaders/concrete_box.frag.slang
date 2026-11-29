struct BoxPush {
    uint64_t verts_bda;
    uint64_t pad0;
    float4   cam_right;
    float4   cam_up;
    float4   cam_fwd;
    float4   cam_pos; // w = anvil_glow [0..1]
};
[[vk::push_constant]] BoxPush pc;

float srgb_to_lin(float c) {
    c = saturate(c);
    return (c <= 0.04045) ? (c / 12.92) : pow((c + 0.055) / 1.055, 2.4);
}
float3 srgb3(float3 c) {
    return float3(srgb_to_lin(c.r), srgb_to_lin(c.g), srgb_to_lin(c.b));
}

[shader("fragment")]
float4 main(
    [[vk::location(0)]] float3 world_p : TEXCOORD0,
    [[vk::location(1)]] float3 nrm     : TEXCOORD1,
    [[vk::location(2)]] float4 rgba    : TEXCOORD2) : SV_Target0
{
    float3 n = normalize(nrm);
    float3 sun_d = normalize(float3(0.55, 0.80, 0.40));
    float3 v_d   = normalize(pc.cam_pos.xyz - world_p);
    float3 h_v   = normalize(sun_d + v_d);

    float ndl  = max(dot(n, sun_d), 0.0);
    float hemi = 0.5 + 0.5 * n.y;
    float spec = pow(max(dot(n, h_v), 0.0), 48.0) * 0.35;

    // Subtle machined steel grid on immovable bottom anvil (y <= 0.002)
    float3 alb = rgba.rgb;
    float3 emi = float3(0.0);
    if (world_p.y <= 0.004 && abs(n.y) > 0.7) {
        float2 g = abs(frac((world_p.xz + 0.10) * 50.0) - 0.5); // 2cm machined scale ticks
        float gl = smoothstep(0.46, 0.495, max(g.x, g.y));
        alb = lerp(alb, alb * 1.35 + float3(0.05), gl * 0.45);
        // Live glowing acoustic reflection pulse right under the 20cm footprint on the bottom anvil!
        float edge_d  = max(abs(world_p.x), abs(world_p.z));
        float in_foot = step(edge_d, 0.104);
        float rim     = smoothstep(0.097, 0.102, edge_d) * in_foot;
        emi = float3(1.0, 0.52, 0.14) * pc.cam_pos.w * (in_foot * 0.22 + rim * 0.48);
    }

    float3 lit = alb * (0.24 + 0.28 * hemi + 0.68 * ndl) + float3(spec) + emi;
    return float4(srgb3(lit), rgba.a);
}
