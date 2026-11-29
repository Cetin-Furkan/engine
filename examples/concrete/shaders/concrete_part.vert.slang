#include "pd_common.slang"

struct PartDrawPush {
    uint64_t particles_bda;
    uint64_t fields_bda;
    uint64_t mats_bda;
    uint     particle_count;
    uint     vis_mode;
    uint     slice_axis;
    float    slice_pos;
    float    vis_scale_pa; // Auto-scaled peak pressure [Pa] for crisp contrast across 10kN..1200kN!
    uint     pad0;         // Align float4 cam_right to 16-byte offset (48)
    float4   cam_right;    // xyz = right, w = tan_half_fov
    float4   cam_up;       // xyz = up,    w = aspect
    float4   cam_fwd;      // xyz = fwd,   w = near_z
    float4   cam_pos;      // xyz = eye,   w = time_s
};
[[vk::push_constant]] PartDrawPush pc;

struct VsOut {
    float4 pos       : SV_Position;
    [[vk::location(0)]] float2 local_uv   : TEXCOORD0; // [-1..+1] billboard quad
    [[vk::location(1)]] float3 world_ctr  : TEXCOORD1;
    [[vk::location(2)]] float  radius     : TEXCOORD2;
    [[vk::location(3)]] nointerpolation uint  phase       : TEXCOORD3;
    [[vk::location(4)]] nointerpolation float pressure_pa : TEXCOORD4;
    [[vk::location(5)]] nointerpolation float shear_pa    : TEXCOORD5;
    [[vk::location(6)]] nointerpolation float plastic_eq  : TEXCOORD6;
    [[vk::location(7)]] nointerpolation float damage      : TEXCOORD7;
    [[vk::location(8)]] nointerpolation float vel_y       : TEXCOORD8;
    [[vk::location(9)]] nointerpolation float contrast    : TEXCOORD9;
    [[vk::location(10)]] nointerpolation float is_cut     : TEXCOORD10;
};

[shader("vertex")]
VsOut main(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    VsOut o = (VsOut)0;
    if (iid >= pc.particle_count) {
        o.pos = float4(2.0, 2.0, 0.0, 1.0);
        return o;
    }

    ConcreteParticleGpu p = ((ConcreteParticleGpu *)pc.particles_bda)[iid];
    ConcreteFieldGpu    f = ((ConcreteFieldGpu    *)pc.fields_bda)[iid];

    // Real-time 3D cross-section slicer culling!
    // slice_axis: 0=Z cutaway (keep z <= slice_pos), 1=X cutaway, 2=Y cutaway, 3=Full 3D
    float is_cut = 0.0;
    if (pc.slice_axis < 3u) {
        float coord = (pc.slice_axis == 0u) ? p.pos.z
                    : (pc.slice_axis == 1u) ? p.pos.x
                                            : (p.pos.y - 0.10);
        if (coord > pc.slice_pos + p.radius * 0.25) {
            // Degenerate triangle outside clip space -> zero fragment cost!
            o.pos = float4(2.0, 2.0, 0.0, 1.0);
            return o;
        }
        if (coord > pc.slice_pos - p.radius * 1.15) {
            is_cut = 1.0;
        }
    }

    static const float2 k_q[6] = {
        float2(-1.0, -1.0), float2( 1.0, -1.0), float2( 1.0,  1.0),
        float2(-1.0, -1.0), float2( 1.0,  1.0), float2(-1.0,  1.0),
    };
    float2 q = k_q[vid % 6u];

    // Slightly expand billboard to avoid perspective silhouette clipping on ray-cast sphere
    float r_pad = p.radius * 1.18;
    float3 world_p = p.pos + pc.cam_right.xyz * (q.x * r_pad) + pc.cam_up.xyz * (q.y * r_pad);

    float3 rel = world_p - pc.cam_pos.xyz;
    float  vz  = dot(rel, pc.cam_fwd.xyz);
    if (vz <= pc.cam_fwd.w) {
        o.pos = float4(2.0, 2.0, 0.0, 1.0);
        return o;
    }
    float vx = dot(rel, pc.cam_right.xyz);
    float vy = dot(rel, pc.cam_up.xyz);
    float tan_h = pc.cam_right.w;
    float asp   = pc.cam_up.w;

    float ndc_x =  vx / (vz * tan_h * asp);
    float ndc_y = -vy / (vz * tan_h); // Vulkan NDC +Y down
    // Reverse-Z infinite far plane: z_ndc = near / vz
    float ndc_z = pc.cam_fwd.w / vz;

    o.pos         = float4(ndc_x, ndc_y, ndc_z, 1.0);
    o.local_uv    = q * 1.18;
    o.world_ctr   = p.pos;
    o.radius      = p.radius;
    o.phase       = p.phase;
    o.pressure_pa = f.pressure_pa;
    o.shear_pa    = f.shear_pa;
    o.plastic_eq  = f.plastic_eq;
    o.damage      = f.damage;
    o.vel_y       = p.vel.y;
    o.contrast    = f.grav_contrast;
    o.is_cut      = is_cut;
    return o;
}
