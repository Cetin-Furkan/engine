// Physical Atmospheric Sky backdrop (Rayleigh + Mie + Ozone) matched to IblBake + Wide-Gamut Rec.2020 support.
#include "camera.slang"
#include "lighting_sky.slang"
#include "brdf/color_space.slang"

struct GameSkyPush {
    uint  width;
    uint  height;
    float zoom;
    float persp;
    float qx, qy, qz, qw;
    float sun_x, sun_y, sun_z, turbidity;
    uint  flags; // bit 0 = Rec.2020 wide-gamut working space active
    uint  pad0, pad1, pad2;
};

[[vk::push_constant]]
ConstantBuffer<GameSkyPush> pc;

[shader("fragment")]
float4 main(float4 frag_pos : SV_Position) : SV_Target0 {
    float2 half_res = float2(max(float(pc.width), 1.0), max(float(pc.height), 1.0)) * 0.5;
    float  sx = (frag_pos.x - half_res.x) / max(pc.zoom, 1.0e-5);
    float  sy = (half_res.y - frag_pos.y) / max(pc.zoom, 1.0e-5);
    float  d_cam = 1.0 / max(pc.persp, 1.0e-5);

    // Ray direction in view space: eye at (0, 0, +d_cam) looking through (sx, sy, 0)
    float3 rd_view = normalize(float3(sx, sy, -d_cam));
    // Inverse view rotation (conjugate quaternion) maps view -> world (Z-up)
    float4 q_inv   = float4(-pc.qx, -pc.qy, -pc.qz, pc.qw);
    float3 rd_w    = normalize(view_rotate(q_inv, rd_view));

    float3 sun = float3(pc.sun_x, pc.sun_y, pc.sun_z);
    float3 sky = lighting_eval_physical_sky(rd_w, sun, pc.turbidity, true);
    sky        = brdf_to_working_space(sky, (pc.flags & 1u) != 0u);
    return float4(sky, 1.0);
}
