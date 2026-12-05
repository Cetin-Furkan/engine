#include "cinema_common.slang"

[[vk::binding(0, 0)]] Sampler2D g_hdr_tex;
[[vk::binding(1, 0)]] Sampler2D g_bokeh_tex;
[[vk::binding(2, 0)]] Sampler2D g_vol_tex;
[[vk::binding(3, 0)]] Sampler2D g_bloom_tex;

struct PostPush {
    uint64_t ubo_bda;
};
[[vk::push_constant]] PostPush pc;

[shader("fragment")]
float4 main(
    float4 frag_pos : SV_Position,
    [[vk::location(0)]] float2 uv : TEXCOORD0) : SV_Target0
{
    CinemaFrameUbo *ubo = (CinemaFrameUbo *)pc.ubo_bda;
    float4 pp    = ubo->post_params;
    uint   f_idx = ubo->flags.w;

    // Subtle vintage cinema lens lateral chromatic aberration toward extreme corners
    float2 centered = uv * 2.0 - 1.0;
    float  r2       = dot(centered, centered);
    float2 ca_off   = centered * (0.0014 * r2);

    float3 sharp;
    sharp.r = g_hdr_tex.SampleLevel(uv + ca_off, 0.0).r;
    sharp.g = g_hdr_tex.SampleLevel(uv,          0.0).g;
    sharp.b = g_hdr_tex.SampleLevel(uv - ca_off, 0.0).b;

    // 1. Optical Bokeh Depth-of-Field composite (smooth near-foreground bleed + subtle far blur)
    float4 bokeh = g_bokeh_tex.SampleLevel(uv, 0.0);
    float3 hdr   = lerp(sharp, bokeh.rgb, saturate(bokeh.a));

    // 2. Silky raymarched volumetric god-rays (added in linear HDR before tone mapping!)
    float3 vol   = max(g_vol_tex.SampleLevel(uv, 0.0).rgb, float3(0.0, 0.0, 0.0));
    hdr += vol;

    // 3. Energy-conserving optical bloom & halation (around blazing Snell water breaks & rim edges)
    float3 bloom = max(g_bloom_tex.SampleLevel(uv, 0.0).rgb, float3(0.0, 0.0, 0.0));
    hdr += bloom * pp.y;

    // 4. Exposure + Cinematic Optical Lens Vignette
    hdr *= pp.x;
    float vig = 1.0 - r2 * pp.w;
    hdr *= clamp(vig * vig, 0.16, 1.0);

    // 5. Troy Sobotka AgX "Punchy" Filmic Tone Mapping
    float3 col = cinema_agx_punchy(hdr);

    // 6. Submerged Cinema Split-Tone Color Grade:
    //    Deep velvety teal-emerald shadows, crisp botanical midtones, warm champagne highlights!
    float luma = dot(col, float3(0.2126, 0.7152, 0.0722));
    float sh_w = pow(saturate(1.0 - luma * 1.45), 1.6);
    float hi_w = smoothstep(0.45, 0.95, luma);
    col = lerp(col, col * float3(0.76, 1.04, 1.02) + float3(0.002, 0.011, 0.012), sh_w * 0.55);
    col = lerp(col, col * float3(1.06, 1.02, 0.92), hi_w * 0.35);

    // Gentle S-curve contrast polish keeping rich velvety blacks without crushing flower colors
    col = saturate(col);
    col = lerp(col, col * col * (3.0 - 2.0 * col), 0.18);

    // 7. Organic 35mm film grain + triangular IGN 8-bit anti-banding dither (for B8G8R8A8_SRGB output)
    float n1   = ign_noise(frag_pos.xy, f_idx);
    float n2   = ign_noise(frag_pos.xy + float2(19.0, 31.0), f_idx + 17u);
    float grain = (n1 - n2) * (0.014 * (0.4 + 0.6 * (1.0 - luma)));
    col = saturate(col + float3(grain, grain, grain));

    return float4(col, 1.0);
}
