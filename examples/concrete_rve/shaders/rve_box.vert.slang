struct RveBoxInst {
    float4 center_kind;
    float4 half_ext;
    float4 rgba;
    float4 params;
};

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

struct VsOut {
    float4 pos : SV_Position;
    [[vk::location(0)]] float3 world_p : TEXCOORD0;
    [[vk::location(1)]] float3 world_n : TEXCOORD1;
    [[vk::location(2)]] float3 local_u : TEXCOORD2;
    [[vk::location(3)]] nointerpolation float4 rgba  : TEXCOORD3;
    [[vk::location(4)]] nointerpolation float  kind  : TEXCOORD4;
};

[shader("vertex")]
VsOut main(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    RveBoxInst ins = ((RveBoxInst *)pc.insts_bda)[iid];
    static const float3 k_pos[36] = {
        float3(-1, 1,-1), float3( 1, 1,-1), float3( 1, 1, 1), float3(-1, 1,-1), float3( 1, 1, 1), float3(-1, 1, 1),
        float3(-1,-1, 1), float3( 1,-1, 1), float3( 1,-1,-1), float3(-1,-1, 1), float3( 1,-1,-1), float3(-1,-1,-1),
        float3( 1,-1,-1), float3( 1, 1,-1), float3( 1, 1, 1), float3( 1,-1,-1), float3( 1, 1, 1), float3( 1,-1, 1),
        float3(-1,-1, 1), float3(-1, 1, 1), float3(-1, 1,-1), float3(-1,-1, 1), float3(-1, 1,-1), float3(-1,-1,-1),
        float3(-1,-1, 1), float3( 1,-1, 1), float3( 1, 1, 1), float3(-1,-1, 1), float3( 1, 1, 1), float3(-1, 1, 1),
        float3( 1,-1,-1), float3(-1,-1,-1), float3(-1, 1,-1), float3( 1,-1,-1), float3(-1, 1,-1), float3( 1, 1,-1),
    };
    static const float3 k_nrm[6] = {
        float3( 0, 1, 0), float3( 0,-1, 0), float3( 1, 0, 0), float3(-1, 0, 0), float3( 0, 0, 1), float3( 0, 0,-1),
    };

    uint   vi  = vid % 36u;
    float3 lu  = k_pos[vi];
    float3 wn  = k_nrm[vi / 6u];
    float3 wp  = ins.center_kind.xyz + lu * ins.half_ext.xyz;
    float3 rel = wp - pc.cam_pos.xyz;

    VsOut o;
    o.pos     = float4(dot(rel, pc.cam_right.xyz) / (pc.cam_right.w * pc.cam_up.w),
                       -dot(rel, pc.cam_up.xyz) / pc.cam_right.w,
                       pc.cam_fwd.w, dot(rel, pc.cam_fwd.xyz));
    o.world_p = wp;
    o.world_n = wn;
    o.local_u = lu;
    o.rgba    = ins.rgba;
    o.kind    = ins.center_kind.w;
    return o;
}
