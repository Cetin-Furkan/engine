struct GranBoxPush {
    uint64_t insts_bda;
    uint     pad0;
    uint     pad1;
    float4   cam_right;
    float4   cam_up;
    float4   cam_fwd;
    float4   cam_pos;
};
[[vk::push_constant]] GranBoxPush pc;

[shader("fragment")]
float4 main(
    [[vk::location(0)]] float3 world_p : TEXCOORD0,
    [[vk::location(1)]] float3 world_n : TEXCOORD1,
    [[vk::location(2)]] float3 local_u : TEXCOORD2,
    [[vk::location(3)]] nointerpolation float4 rgba  : TEXCOORD3,
    [[vk::location(4)]] nointerpolation float  kind  : TEXCOORD4,
    [[vk::location(5)]] nointerpolation float  rough : TEXCOORD5) : SV_Target0
{
    float3 n = normalize(world_n);
    float3 v = normalize(pc.cam_pos.xyz - world_p);
    if (dot(n, v) < 0.0) n = -n;

    float3 l_key  = normalize(float3( 0.58,  0.78,  0.46));
    float3 l_fill = normalize(float3(-0.72,  0.44,  0.30));

    // Kind 3 = Crystal-Clear Tempered Glass Box Wall (crisp reflections + 5 cm height graduation!)
    if (kind > 2.5 && kind < 3.5) {
        float ndv   = max(dot(n, v), 0.0);
        float fres  = pow(1.0 - ndv, 3.6);
        // Subtle 5 cm horizontal graduation lines etched onto the glass wall
        float cm5   = abs(frac(world_p.y * 20.0 + 0.5) - 0.5);
        float etch  = (1.0 - smoothstep(0.0, 0.018, cm5)) * step(0.015, world_p.y) * step(world_p.y, 0.195);
        float edge_u = max(abs(local_u.x), max(abs(local_u.y), abs(local_u.z)));
        float rim    = smoothstep(0.97, 1.0, edge_u);
        float3 h_k   = normalize(l_key + v);
        float  spec  = pow(max(dot(n, h_k), 0.0), 120.0) * 0.35;
        float3 gcol  = rgba.rgb + float3(0.55, 0.72, 0.88) * (fres * 0.25 + rim * 0.18 + etch * 0.28) + float3(spec);
        float  alpha = saturate(rgba.a + fres * 0.08 + rim * 0.08 + etch * 0.12 + spec * 0.20);
        return float4(gcol, alpha);
    }

    // Kind 4 = Translucent Amber 3D Slice Indicator Frame
    if (kind > 3.5) {
        float edge_u = max(abs(local_u.x), abs(local_u.y));
        float border = smoothstep(0.955, 0.995, edge_u);
        float alpha  = rgba.a + border * 0.45;
        return float4(rgba.rgb * (0.7 + 0.6 * border), saturate(alpha));
    }

    // Kind 0 = Laboratory Workbench Floor with clean radial vignette & subtle 5cm reference grid
    float3 base_c = rgba.rgb;
    if (kind < 0.5) {
        float  r   = length(world_p.xz);
        float2 gx  = abs(frac(world_p.xz * 20.0 + 0.5) - 0.5);
        float  ln  = 1.0 - smoothstep(0.0, 0.032, min(gx.x, gx.y));
        float  vig = smoothstep(1.35, 0.16, r);
        float  sh  = smoothstep(0.09, 0.24, max(abs(world_p.x), abs(world_p.z)));
        base_c = lerp(base_c, base_c + float3(0.022, 0.028, 0.036), ln * vig * 0.65);
        base_c *= (0.45 + 0.55 * sh) * (0.35 + 0.65 * vig);
    } else if (kind < 1.5) {
        // Kind 1 = Machined Steel Vibrator Baseplate (subtle brushed steel + 2cm measurement grid)
        float2 gx = abs(frac(world_p.xz * 50.0 + 0.5) - 0.5);
        float  ln = 1.0 - smoothstep(0.0, 0.045, min(gx.x, gx.y));
        base_c = lerp(base_c, base_c * 1.35 + float3(0.02), ln * 0.35);
    }

    float  ndl_k = max(dot(n, l_key),  0.0);
    float  ndl_f = max(dot(n, l_fill), 0.0);
    float3 h_k   = normalize(l_key + v);
    float  shin  = lerp(96.0, 16.0, rough);
    float  spec  = pow(max(dot(n, h_k), 0.0), shin) * lerp(0.35, 0.05, rough);
    float  hemi  = 0.5 + 0.5 * n.y;

    float3 col = base_c * (float3(0.95, 0.92, 0.88) * ndl_k * 0.90 +
                           float3(0.34, 0.40, 0.48) * ndl_f * 0.48 +
                           lerp(float3(0.12, 0.13, 0.16), float3(0.22, 0.25, 0.30), hemi))
               + float3(spec);
    col = col / (col + float3(0.72));
    return float4(saturate(col * 1.15), 1.0);
}
