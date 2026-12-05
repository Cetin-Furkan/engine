#include "cinema_common.slang"

struct WaterPush {
    uint64_t ubo_bda;
    uint64_t verts_bda;
};
[[vk::push_constant]] WaterPush pc;

struct VsOut {
    float4 pos       : SV_Position;
    [[vk::location(0)]] float3 world_pos : TEXCOORD0;
    [[vk::location(1)]] float2 uv        : TEXCOORD1;
};

[shader("vertex")]
VsOut main(uint vid : SV_VertexID) {
    CinemaFrameUbo *ubo = (CinemaFrameUbo *)pc.ubo_bda;
    float4         puv  = ((WaterVertex *)pc.verts_bda)[vid].pos_uv;
    float2 xz = puv.xy;
    float  t  = ubo->cam_pos_time.w;
    float4 wp_prm = ubo->water_params;
    float  wy = wp_prm.x;
    float  wa = wp_prm.y;

    float3 hg = water_wave_height_grad(xz, t, wa);
    float3 wp = float3(xz.x, wy + hg.x, xz.y);

    VsOut o;
    o.pos       = mul_rm_ptr(&ubo->view_proj[0], float4(wp, 1.0));
    o.world_pos = wp;
    o.uv        = puv.zw;
    return o;
}
