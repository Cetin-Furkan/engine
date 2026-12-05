struct TankVert {
    float4 pos_kind;  // xyz = world pos, w = kind (0=floor, 1=glass, 2=piston, 3=obstacle, 4=frame)
    float4 nrm_alpha; // xyz = world normal, w = alpha
    float4 color;     // linear base RGB + rough
};

struct TankPush {
    uint64_t verts_bda;
    float4   eye_fl;
    float4   right_asp;
    float4   up_near;
    float4   fwd_time; // xyz = cam fwd, w = time_s
};
[[vk::push_constant]] TankPush pc;

struct VsOut {
    float4 pos       : SV_Position;
    [[vk::location(0)]] float3 world_pos : TEXCOORD0;
    [[vk::location(1)]] float3 world_nrm : TEXCOORD1;
    [[vk::location(2)]] float4 color     : TEXCOORD2;
    [[vk::location(3)]] float2 kind_a    : TEXCOORD3;
};

[shader("vertex")]
VsOut main(uint vid : SV_VertexID) {
    TankVert v = ((TankVert *)pc.verts_bda)[vid];
    float3 d = v.pos_kind.xyz - pc.eye_fl.xyz;
    float vx = dot(d, pc.right_asp.xyz);
    float vy = dot(d, pc.up_near.xyz);
    float vz = dot(d, pc.fwd_time.xyz);

    float fl  = pc.eye_fl.w;
    float asp = pc.right_asp.w;
    float cx  = (vx * fl) / asp;
    float cy  = -(vy * fl);
    float cz  = pc.up_near.w;

    VsOut o;
    o.pos       = float4(cx, cy, cz, vz);
    o.world_pos = v.pos_kind.xyz;
    o.world_nrm = v.nrm_alpha.xyz;
    o.color     = v.color;
    o.kind_a    = float2(v.pos_kind.w, v.nrm_alpha.w);
    return o;
}
