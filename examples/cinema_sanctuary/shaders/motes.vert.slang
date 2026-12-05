#include "cinema_common.slang"

struct MotePush {
    uint64_t ubo_bda;
    uint64_t motes_bda;
};
[[vk::push_constant]] MotePush pc;

struct VsOut {
    float4 pos       : SV_Position;
    [[vk::location(0)]] float2 quad_uv   : TEXCOORD0;
    [[vk::location(1)]] float3 world_pos : TEXCOORD1;
    [[vk::location(2)]] float  twinkle   : TEXCOORD2;
};

[shader("vertex")]
VsOut main(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    static const float2 k_quad[6] = {
        float2(-1.0, -1.0), float2( 1.0, -1.0), float2( 1.0,  1.0),
        float2(-1.0, -1.0), float2( 1.0,  1.0), float2(-1.0,  1.0),
    };
    CinemaFrameUbo *ubo = (CinemaFrameUbo *)pc.ubo_bda;
    MoteInstance   *m   = &((MoteInstance *)pc.motes_bda)[iid];
    float4 br = m->base_rad;
    float4 dp = m->drift_ph;

    float t  = ubo->cam_pos_time.w;
    float ph = dp.w;
    float3 wp = br.xyz + float3(
        sin(t * 0.42 + ph) * dp.x,
        cos(t * 0.31 + ph * 1.37) * dp.y,
        sin(t * 0.36 - ph * 0.83) * dp.z
    );

    float2 q = k_quad[vid % 6u];
    float  r = br.w;
    float3 right = ubo->cam_right_far.xyz;
    float3 up    = ubo->cam_up_fov.xyz;
    float3 bill  = wp + (right * q.x + up * q.y) * r;

    VsOut o;
    o.pos       = mul_rm_ptr(&ubo->view_proj[0], float4(bill, 1.0));
    o.quad_uv   = q;
    o.world_pos = wp;
    o.twinkle   = 0.55 + 0.45 * sin(t * 2.1 + ph * 5.7);
    return o;
}
