struct TankPush {
    uint64_t verts_bda;
    float4   eye_fl;
    float4   right_asp;
    float4   up_near;
    float4   fwd_time;
};
[[vk::push_constant]] TankPush pc;

static inline float caustic_pattern(float2 p, float t) {
    float2 q = p * 3.8;
    float v = sin(q.x + t * 1.9 + sin(q.y * 1.3 - t * 1.4)) +
              cos(q.y * 1.4 - t * 1.6 + cos(q.x * 1.1 + t * 1.2));
    float c = abs(v) * 0.5;
    return pow(saturate(1.0 - c), 4.0);
}

[shader("fragment")]
float4 main(
    [[vk::location(0)]] float3 world_pos : TEXCOORD0,
    [[vk::location(1)]] float3 world_nrm : TEXCOORD1,
    [[vk::location(2)]] float4 color     : TEXCOORD2,
    [[vk::location(3)]] float2 kind_a    : TEXCOORD3) : SV_Target0
{
    float3 n = normalize(world_nrm);
    float3 v = normalize(pc.eye_fl.xyz - world_pos);
    if (dot(n, v) < 0.0) {
        n = -n;
    }
    float3 sun_dir = normalize(float3(0.58, 0.72, 0.38));
    float  ndotl   = max(dot(n, sun_dir), 0.0);
    float  ndotv   = max(dot(n, v), 0.0);
    float3 hvec    = normalize(sun_dir + v);
    float  ndoth   = max(dot(n, hvec), 0.0);

    int kind = int(round(kind_a.x));
    float alpha = kind_a.y;
    float3 col  = color.rgb;

    if (kind == 0) {
        // Laboratory stone-tile tank floor with live animated water caustics
        float2 tile = abs(frac(world_pos.xz * 2.0) - 0.5);
        float  grout = smoothstep(0.46, 0.495, max(tile.x, tile.y));
        col = lerp(col, col * 0.48, grout);
        float caust = caustic_pattern(world_pos.xz, pc.fwd_time.w);
        col = col * (0.28 + 0.72 * ndotl) + float3(0.14, 0.58, 0.68) * caust * 0.55;
    } else if (kind == 1) {
        // Translucent tempered glass tank walls with crisp Fresnel rim
        float fres = 0.08 + 0.92 * pow(1.0 - ndotv, 4.0);
        float spec = pow(ndoth, 110.0) * 1.4;
        col = float3(0.42, 0.74, 0.92) * fres + float3(1.0, 0.95, 0.86) * spec;
        alpha = saturate(alpha + fres * 0.34);
    } else if (kind == 2) {
        // Brushed steel wave-maker piston paddle
        float brush = 0.92 + 0.08 * sin(world_pos.y * 80.0);
        float spec  = pow(ndoth, 42.0) * 0.75;
        col = col * brush * (0.26 + 0.74 * ndotl) + float3(0.95, 0.78, 0.48) * spec;
    } else if (kind == 3) {
        // Polished copper/titanium plunging obstacle sphere
        float fres = pow(1.0 - ndotv, 4.0);
        float spec = pow(ndoth, 64.0) * 1.35;
        col = col * (0.24 + 0.76 * ndotl) + float3(0.98, 0.84, 0.66) * (spec + fres * 0.35);
    } else {
        // Tank corner metallic frame struts
        col = col * (0.30 + 0.70 * ndotl) + float3(0.55) * pow(ndoth, 32.0);
    }

    col = col / (col + float3(0.75, 0.75, 0.75)) * 1.48;
    return float4(saturate(col), alpha);
}
