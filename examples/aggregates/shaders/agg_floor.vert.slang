#include "agg_common.slang"

struct FloorPush {
    uint64_t specs_bda;
    uint64_t stats_bda;
    int      focused_stone;
    uint     stone_count;
    float    pad0;
    float    pad1;
    float4   cam_right;
    float4   cam_up;
    float4   cam_fwd;
    float4   cam_pos;
};
[[vk::push_constant]] FloorPush pc;

struct VsOut {
    float4 pos : SV_Position;
    [[vk::location(0)]] float3 world_p : TEXCOORD0;
};

[shader("vertex")]
VsOut main(uint vid : SV_VertexID) {
    // Large architectural studio floor quad at y = 0.0
    static const float2 k_q[6] = {
        float2(-4.5, -4.5), float2( 4.5, -4.5), float2( 4.5,  4.5),
        float2(-4.5, -4.5), float2( 4.5,  4.5), float2(-4.5,  4.5),
    };
    float2 q  = k_q[vid % 6u];
    float3 wp = float3(q.x, 0.0, q.y);

    float3 rel = wp - pc.cam_pos.xyz;
    float  vz  = dot(rel, pc.cam_fwd.xyz);
    float  vx  = dot(rel, pc.cam_right.xyz);
    float  vy  = dot(rel, pc.cam_up.xyz);

    VsOut o;
    // True Vulkan Reverse-Z clip-space (hardware clips floor cleanly at near plane!)
    o.pos     = float4(vx / (pc.cam_right.w * pc.cam_up.w),
                       -vy / pc.cam_right.w,
                       pc.cam_fwd.w, vz);
    o.world_p = wp;
    return o;
}
