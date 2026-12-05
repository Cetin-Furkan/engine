struct RveBoxPush {
    uint64_t insts_bda;
    uint     pad0;
    uint     pad1;
    float4   cam_right;
    float4   cam_up;
    float4   cam_fwd;
    float4   cam_pos;
};
[[vk::push_constant]] RveBoxPush pc;

[shader("fragment")]
float4 main(
    [[vk::location(0)]] float3 world_p : TEXCOORD0,
    [[vk::location(1)]] float3 world_n : TEXCOORD1,
    [[vk::location(2)]] float3 local_u : TEXCOORD2,
    [[vk::location(3)]] nointerpolation float4 rgba : TEXCOORD3,
    [[vk::location(4)]] nointerpolation float  kind : TEXCOORD4) : SV_Target0
{
    float3 n = normalize(world_n);
    float3 v = normalize(pc.cam_pos.xyz - world_p);
    if (dot(n, v) < 0.0) n = -n;

    if (kind > 2.5) {
        float3 au     = abs(local_u);
        float  edge_u = max(min(au.x, au.y), max(min(au.y, au.z), min(au.z, au.x)));
        float  rim    = smoothstep(0.94, 0.995, edge_u);
        return float4(rgba.rgb + float3(0.35, 0.55, 0.78) * rim, saturate(rgba.a + rim * 0.25));
    }
    float ndl = max(dot(n, normalize(float3(0.58, 0.78, 0.46))), 0.0);
    return float4(rgba.rgb * (0.35 + 0.65 * ndl), rgba.a);
}
