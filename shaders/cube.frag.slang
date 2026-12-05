// Specialized Bevel Cube Fragment Shader (constant_id 0..2: tier, debug, has_lights)
#include "lighting.slang"

[[vk::constant_id(0)]] const uint k_cube_spec_tier       = 1u;
[[vk::constant_id(1)]] const uint k_cube_spec_debug      = 0u;
[[vk::constant_id(2)]] const uint k_cube_spec_has_lights = 1u;

[[vk::binding(1, 0)]]
Sampler2DShadow g_shadow_map;

[[vk::binding(2, 0)]]
Sampler2D g_ibl_env;

[[vk::binding(3, 0)]]
Sampler2D g_ibl_brdf_lut;

[[vk::binding(4, 0)]]
Sampler2D g_gi_tex;

[[vk::binding(5, 0)]]
Sampler2D g_ssr_tex;

[[vk::binding(6, 0)]]
Sampler2D g_shadow_depth;

struct PSInput {
    float4 sv_pos : SV_Position;
    [[vk::location(0)]] float3 v_nrm : TEXCOORD0;
    [[vk::location(1)]] float3 v_albedo : TEXCOORD1;
    [[vk::location(2)]] float3 v_emit : TEXCOORD2;
    [[vk::location(3)]] float  v_view_z : TEXCOORD3;
    [[vk::location(4)]] nointerpolation uint64_t v_env_bda    : TEXCOORD4;
    [[vk::location(5)]] nointerpolation uint     v_cluster_id : TEXCOORD5;
};

[shader("fragment")]
float4 main(PSInput pin) : SV_Target0 {
    PbrSurfaceFragment p;
    p.nrm          = pin.v_nrm;
    p.view_tan     = float3(1.0, 0.0, 0.0);
    p.bitan_sign   = 1.0;
    p.has_tan      = false;
    p.alb_lin      = lighting_srgb_to_linear(pin.v_albedo);
    p.emi_lin      = pin.v_emit;
    p.rgh          = 0.32;
    p.metallic     = 0.0;
    p.occlusion    = 1.0;
    p.micro_shadow = 1.0;
    p.ior          = 1.5;
    p.clearcoat    = 0.0;
    p.coat_rgh     = 0.06;
    p.anisotropy   = 0.0;
    p.aniso_rot    = 0.0;
    p.sss_color    = float3(0.0);
    p.sss_strength = 0.0;
    p.unlit        = false;
    float3 col = shade_pbr_fused_ibl_spec(
        p, false, pin.sv_pos.xy, pin.v_view_z, pin.v_env_bda,
        g_shadow_map, g_ibl_env, g_ibl_brdf_lut, g_gi_tex, g_ssr_tex, g_shadow_depth, pin.v_cluster_id,
        k_cube_spec_tier >= 1u, k_cube_spec_tier >= 2u, k_cube_spec_debug != 0u,
        k_cube_spec_has_lights != 0u, false);
    return float4(col, 1.0);
}
