#include "cinema_common.slang"

struct WaterPush {
    uint64_t ubo_bda;
    uint64_t verts_bda;
};
[[vk::push_constant]] WaterPush pc;

[shader("fragment")]
float4 main(
    [[vk::location(0)]] float3 world_pos : TEXCOORD0,
    [[vk::location(1)]] float2 uv        : TEXCOORD1) : SV_Target0
{
    CinemaFrameUbo *ubo = (CinemaFrameUbo *)pc.ubo_bda;
    float4 cpt      = ubo->cam_pos_time;
    float3 cam_pos  = cpt.xyz;
    float  t        = cpt.w;
    float3 sun_dir  = normalize(ubo->sun_dir_int.xyz);
    float4 wp_prm   = ubo->water_params;
    float  wa       = wp_prm.y;
    float  fog_dens = wp_prm.w;

    // Anisotropic liquid ripples stretched gently across corridor X (like real enclosed water ripples!)
    float2 p_aniso = float2(world_pos.x * 1.15, world_pos.z * 0.72);
    float3 hg1 = water_wave_height_grad(p_aniso, t, wa);
    float3 hg2 = water_wave_height_grad(p_aniso * 2.35 + float2(4.1, -2.7), t * 1.32, wa * 0.34);

    // Subtle organic FBM capillary micro-ripple normal perturbation (ZERO periodic polka dots!)
    float2 eps = float2(0.06, 0.0);
    float  f0  = fbm2d(p_aniso * 2.2 + float2(0.0, t * 0.25));
    float  fx  = fbm2d((p_aniso + eps.xy) * 2.2 + float2(0.0, t * 0.25));
    float  fz  = fbm2d((p_aniso + eps.yx) * 2.2 + float2(0.0, t * 0.25));
    float2 g_fbm = float2(fx - f0, fz - f0) * 1.85;

    float2 grad = hg1.yz + hg2.yz + g_fbm;

    // Downward-facing normal into the submerged stairwell
    float3 N = normalize(float3(grad.x, -1.0, grad.y));
    float3 V = normalize(cam_pos - world_pos);
    float  dist = length(cam_pos - world_pos);

    float cos_i = saturate(dot(V, N));

    // ---- Physical Underwater Snell's Window Optics (n_water = 1.333 -> n_air = 1.0) ----
    float eta     = 1.3333;
    float sin2_i  = max(1.0 - cos_i * cos_i, 0.0);
    float sin2_t  = eta * eta * sin2_i;

    float fresnel = 1.0;
    float3 refr_dir = float3(0.0, 1.0, 0.0);
    if (sin2_t < 0.999) {
        float cos_t = sqrt(max(1.0 - sin2_t, 0.0));
        float rs = (eta * cos_i - cos_t) / max(eta * cos_i + cos_t, 1.0e-4);
        float rp = (cos_i - eta * cos_t) / max(cos_i + eta * cos_t, 1.0e-4);
        fresnel  = saturate(0.5 * (rs * rs + rp * rp));
        refr_dir = normalize(-V * eta + N * (eta * cos_i - cos_t));
    }

    // ---- Dark Liquid Mirror Total-Internal-Reflection (reflecting submerged corridor!) ----
    float3 refl_d   = reflect(-V, N);
    float  side_k   = smoothstep(0.18, 0.88, abs(refl_d.x));
    // Smooth wavy reflections of illuminated mist & corridor walls (no polka dots!)
    float  wave_str = fbm2d(float2(world_pos.x * 1.4 + grad.x * 2.4, world_pos.z * 0.55 + grad.y * 1.8));
    float  mist_ref = smoothstep(0.35, 0.82, wave_str) * (1.0 - side_k * 0.65);
    float3 tir_col  = lerp(float3(0.006, 0.020, 0.022), float3(0.028, 0.088, 0.088), mist_ref);
    // Soft wavy bright reflection along the edge of the dark left ceiling overhang (iconic mercury ripple!)
    float  overhang_ripple = exp(-pow((world_pos.x + 0.68 + grad.x * 0.42) * 3.8, 2.0)) * smoothstep(1.2, 5.2, world_pos.z);
    tir_col += float3(0.055, 0.135, 0.130) * overhang_ripple * (0.4 + 0.6 * smoothstep(0.3, 0.8, wave_str));
    // Deep shadow on the far left overhang
    tir_col *= lerp(0.28, 1.0, smoothstep(-2.4, -0.3, world_pos.x));

    // ---- Organic Blazing Refracted Sunlight Breaks in Overhead Water Surface ----
    float  ap        = water_sun_aperture(world_pos.xz, t);
    float  slope_mag = length(grad);
    float  liq_mask  = fbm2d(world_pos.xz * 2.4 + grad * 2.1 + float2(t * 0.18, -t * 0.14));
    float  crisp_web = smoothstep(0.32, 0.68, liq_mask);

    // 3 iconic sunlit breaks staggered along the upper-right water ceiling (matching reference!)
    float2 q1 = (world_pos.xz + grad * 0.55 - float2(0.88, 7.75)) / float2(1.05, 1.45);
    float2 q2 = (world_pos.xz + grad * 0.48 - float2(0.86, 4.95)) / float2(0.74, 0.86);
    float2 q3 = (world_pos.xz + grad * 0.40 - float2(0.62, 2.85)) / float2(0.46, 0.42);

    float  p1 = exp(-dot(q1, q1) * 1.95) * (0.35 + 1.45 * crisp_web);
    float  p2 = exp(-dot(q2, q2) * 2.55) * (0.28 + 1.55 * crisp_web);
    float  p3 = exp(-dot(q3, q3) * 3.80) * (0.20 + 1.35 * crisp_web);

    // Dark liquid wave tendrils slicing organically across the blazing golden-white pools
    float  tendril = smoothstep(0.18, 0.52, abs(hg1.x / max(wa, 0.01) + (liq_mask - 0.5) * 1.2));
    float  pools   = (p1 * 1.35 + p2 * 1.20 + p3 * 1.15) * (0.35 + 0.65 * tendril);

    float  sun_al  = pow(saturate(dot(refr_dir, sun_dir)), 22.0);
    float  sparkle = pow(saturate(crisp_web * 1.15 - 0.15), 3.5) * (0.45 + 2.4 * slope_mag);

    // Emerald-teal outer water halo -> champagne-gold & incandescent white core!
    float3 halo_col = lerp(float3(0.025, 0.115, 0.120), float3(0.28, 0.62, 0.58), ap);
    float3 core_col = lerp(float3(0.60, 0.92, 0.80), float3(1.25, 1.12, 0.78), saturate(pools * 0.55))
                    * (pools * (4.2 + 5.5 * sparkle) + sun_al * ap * 10.0);

    float3 refr_col = halo_col + core_col;
    float  trans    = (1.0 - fresnel * 0.82) * smoothstep(0.0, 0.35, 1.0 - sin2_t * 0.78);
    float3 col      = lerp(tir_col, refr_col, saturate(trans + saturate(pools * 0.68)));

    // Crisp silver-emerald liquid wave highlights catching indirect glare across the dark water
    float  near_gl = exp(-length(world_pos.xz - float2(0.55, 6.2)) * 0.22);
    float  crest   = pow(saturate(dot(normalize(float3(grad.x, 0.38, grad.y)), normalize(float3(0.25, 0.55, 0.80)))), 8.0);
    col += float3(0.24, 0.54, 0.52) * (crest * near_gl * 0.90);

    col = apply_underwater_fog(col, dist * 0.52, world_pos.y, fog_dens * 0.50);
    return float4(max(col, float3(0.0, 0.0, 0.0)), 1.0);
}
