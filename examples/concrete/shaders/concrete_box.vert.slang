struct BoxVert {
    float3 pos;
    float  pad0;
    float3 nrm;
    float  pad1;
    float4 rgba;
};

struct BoxPush {
    uint64_t verts_bda;
    uint64_t pad0;      // Align float4 cam_right to 16-byte offset (16)
    float4   cam_right; // xyz, w = tan_half_fov
    float4   cam_up;    // xyz, w = aspect
    float4   cam_fwd;   // xyz, w = near_z
    float4   cam_pos;   // xyz, w = anvil_glow
};
[[vk::push_constant]] BoxPush pc;

struct VsOut {
    float4 pos   : SV_Position;
    [[vk::location(0)]] float3 world_p : TEXCOORD0;
    [[vk::location(1)]] float3 nrm     : TEXCOORD1;
    [[vk::location(2)]] float4 rgba    : TEXCOORD2;
};

[shader("vertex")]
VsOut main(uint vid : SV_VertexID) {
    BoxVert v = ((BoxVert *)pc.verts_bda)[vid];
    float3 rel = v.pos - pc.cam_pos.xyz;
    float  vz  = max(dot(rel, pc.cam_fwd.xyz), pc.cam_fwd.w * 0.5);
    float  vx  = dot(rel, pc.cam_right.xyz);
    float  vy  = dot(rel, pc.cam_up.xyz);
    float  tan_h = pc.cam_right.w;
    float  asp   = pc.cam_up.w;

    VsOut o;
    o.pos     = float4(vx / (vz * tan_h * asp), -vy / (vz * tan_h), pc.cam_fwd.w / vz, 1.0);
    o.world_p = v.pos;
    o.nrm     = v.nrm;
    o.rgba    = v.rgba;
    return o;
}
