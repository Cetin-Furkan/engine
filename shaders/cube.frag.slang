#include "lighting.slang"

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
    SurfaceFragment surf = { pin.v_nrm, pin.v_albedo, pin.v_emit, 0.32 };
    return float4(shade_surface_gi_shadow_ibl(
        surf, pin.sv_pos.xy, pin.v_view_z, pin.v_env_bda,
        g_shadow_map, g_ibl_env, g_ibl_brdf_lut, g_gi_tex, g_ssr_tex, g_shadow_depth, pin.v_cluster_id), 1.0);
}
