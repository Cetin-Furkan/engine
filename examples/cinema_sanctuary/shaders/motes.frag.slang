#include "cinema_common.slang"

[[vk::binding(0, 0)]] Sampler2D g_shadow_tex;

struct MotePush {
    uint64_t ubo_bda;
    uint64_t motes_bda;
};
[[vk::push_constant]] MotePush pc;

[shader("fragment")]
float4 main(
    [[vk::location(0)]] float2 quad_uv   : TEXCOORD0,
    [[vk::location(1)]] float3 world_pos : TEXCOORD1,
    [[vk::location(2)]] float  twinkle   : TEXCOORD2) : SV_Target0
{
    float r2 = dot(quad_uv, quad_uv);
    if (r2 > 1.0) {
        discard;
    }
    CinemaFrameUbo ubo = *((CinemaFrameUbo *)pc.ubo_bda);
    float3 sun_dir = normalize(ubo.sun_dir_int.xyz);
    float  time_s  = ubo.cam_pos_time.w;
    float  water_y = ubo.water_params.x;

    float sh   = sample_shadow_fast(g_shadow_tex, ubo.shadow_vp, world_pos);
    float beam = evaluate_sunbeam_caustic(world_pos, sun_dir, water_y, time_s, 0.85);
    float lit  = sh * (0.08 + 1.85 * beam);

    // Soft glowing bokeh spore disc
    float soft = pow(saturate(1.0 - r2), 2.4);
    float3 col = float3(0.80, 0.98, 0.90) * (lit * soft * twinkle * 2.4);
    return float4(col, soft * saturate(lit));
}
