struct GranBoxInst {
    float4 center_kind; // xyz = center [m], w = kind (0=floor, 1=steel plate, 2=steel frame, 3=glass wall, 4=slice plane)
    float4 half_ext;    // xyz = half-extents [m], w = alpha/roughness
    float4 rgba;        // linear RGB + alpha
    float4 params;      // x = grid_scale, y = vibe_y, z = unused, w = unused
};

struct GranBoxPush {
    uint64_t insts_bda; // 0
    uint     pad0;      // 8
    uint     pad1;      // 12
    float4   cam_right; // 16 (16B aligned!)
    float4   cam_up;    // 32
    float4   cam_fwd;   // 48
    float4   cam_pos;   // 64
};
[[vk::push_constant]] GranBoxPush pc;

struct VsOut {
    float4 pos : SV_Position;
    [[vk::location(0)]] float3 world_p : TEXCOORD0;
    [[vk::location(1)]] float3 world_n : TEXCOORD1;
    [[vk::location(2)]] float3 local_u : TEXCOORD2;
    [[vk::location(3)]] nointerpolation float4 rgba   : TEXCOORD3;
    [[vk::location(4)]] nointerpolation float  kind   : TEXCOORD4;
    [[vk::location(5)]] nointerpolation float  rough  : TEXCOORD5;
};

[shader("vertex")]
VsOut main(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    GranBoxInst ins = ((GranBoxInst *)pc.insts_bda)[iid];

    static const float3 k_pos[36] = {
        // +Y top
        float3(-1, 1,-1), float3( 1, 1,-1), float3( 1, 1, 1),
        float3(-1, 1,-1), float3( 1, 1, 1), float3(-1, 1, 1),
        // -Y bottom
        float3(-1,-1, 1), float3( 1,-1, 1), float3( 1,-1,-1),
        float3(-1,-1, 1), float3( 1,-1,-1), float3(-1,-1,-1),
        // +X right
        float3( 1,-1,-1), float3( 1, 1,-1), float3( 1, 1, 1),
        float3( 1,-1,-1), float3( 1, 1, 1), float3( 1,-1, 1),
        // -X left
        float3(-1,-1, 1), float3(-1, 1, 1), float3(-1, 1,-1),
        float3(-1,-1, 1), float3(-1, 1,-1), float3(-1,-1,-1),
        // +Z front
        float3(-1,-1, 1), float3( 1,-1, 1), float3( 1, 1, 1),
        float3(-1,-1, 1), float3( 1, 1, 1), float3(-1, 1, 1),
        // -Z back
        float3( 1,-1,-1), float3(-1,-1,-1), float3(-1, 1,-1),
        float3( 1,-1,-1), float3(-1, 1,-1), float3( 1, 1,-1),
    };
    static const float3 k_nrm[6] = {
        float3( 0, 1, 0), float3( 0,-1, 0),
        float3( 1, 0, 0), float3(-1, 0, 0),
        float3( 0, 0, 1), float3( 0, 0,-1),
    };

    uint   vi = vid % 36u;
    float3 lu = k_pos[vi];
    float3 wn = k_nrm[vi / 6u];
    float3 wp = ins.center_kind.xyz + lu * ins.half_ext.xyz;

    float3 rel = wp - pc.cam_pos.xyz;
    float  vz  = dot(rel, pc.cam_fwd.xyz);
    float  vx  = dot(rel, pc.cam_right.xyz);
    float  vy  = dot(rel, pc.cam_up.xyz);

    VsOut o;
    o.pos     = float4(vx / (pc.cam_right.w * pc.cam_up.w),
                       -vy / pc.cam_right.w,
                       pc.cam_fwd.w, vz);
    o.world_p = wp;
    o.world_n = wn;
    o.local_u = lu;
    o.rgba    = ins.rgba;
    o.kind    = ins.center_kind.w;
    o.rough   = ins.half_ext.w;
    return o;
}
