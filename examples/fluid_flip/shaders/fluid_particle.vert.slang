#include "pbf_common.slang"

struct FluidDrawPush {
    uint64_t particles_bda;
    float4   eye_fl;     // xyz = eye, w = focal_len
    float4   right_asp;  // xyz = cam right, w = aspect
    float4   up_near;    // xyz = cam up, w = near_z
    float4   fwd_rad;    // xyz = cam fwd, w = sphere render radius [m]
    uint     vis_mode;   // 0=Physical Water, 1=Velocity, 2=Density, 3=Foam/Vorticity
    float    time_s;
    float    pad0;
    float    pad1;
};
[[vk::push_constant]] FluidDrawPush pc;

struct VsOut {
    float4 pos       : SV_Position;
    [[vk::location(0)]] float2 quad_uv   : TEXCOORD0; // [-1..+1] billboard coords
    [[vk::location(1)]] float3 view_pos  : TEXCOORD1; // particle center in camera view space (+Z forward)
    [[vk::location(2)]] float4 metrics   : TEXCOORD2; // x=speed, y=dens_ratio, z=foam, w=world_y
};

[shader("vertex")]
VsOut main(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    static const float2 k_quad[6] = {
        float2(-1.0, -1.0), float2( 1.0, -1.0), float2( 1.0,  1.0),
        float2(-1.0, -1.0), float2( 1.0,  1.0), float2(-1.0,  1.0),
    };
    PbfParticle pt = ((PbfParticle *)pc.particles_bda)[iid];
    float3 wp = pt.pos_dens.xyz;
    float3 d  = wp - pc.eye_fl.xyz;

    float vx = dot(d, pc.right_asp.xyz);
    float vy = dot(d, pc.up_near.xyz);
    float vz = dot(d, pc.fwd_rad.xyz);

    VsOut o;
    float2 q = k_quad[vid % 6u];
    float  r = pc.fwd_rad.w * (1.0 + 0.16 * pt.vel_foam.w);

    if (vz <= pc.up_near.w + r) {
        o.pos = float4(2.0, 2.0, 0.0, 1.0);
        o.quad_uv = float2(0.0, 0.0);
        o.view_pos = float3(0.0, 0.0, 1.0);
        o.metrics = float4(0.0, 1.0, 0.0, 0.0);
        return o;
    }

    // Billboard vertex in view space -> true projective clip space (w = vz)
    float3 vpos = float3(vx + q.x * r, vy + q.y * r, vz);
    float  fl   = pc.eye_fl.w;
    float  asp  = pc.right_asp.w;
    float  cx   = (vpos.x * fl) / asp;
    float  cy   = -(vpos.y * fl); // Vulkan NDC +Y down
    float  cz   = pc.up_near.w;   // Reverse-Z: ndc_z = near_z / vz

    o.pos      = float4(cx, cy, cz, vpos.z);
    o.quad_uv  = q;
    o.view_pos = float3(vx, vy, vz);
    o.metrics  = float4(length(pt.vel_foam.xyz), pt.pos_dens.w, pt.vel_foam.w, wp.y);
    return o;
}
