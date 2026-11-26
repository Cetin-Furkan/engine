// Slang 2026 16x16 Screen-Tile 128-Bit Bitmask Compute Light Culler
// Cooperatively caches up to 128 analytic Point/Spot/Directional lights in on-chip SLM,
// tests exact perspective & orthographic tile frustum planes, and writes uint4 bitmasks via BDA.

#include "camera.slang"
#include "lighting_types.slang"

struct LightCullPush {
    uint64_t env_bda;
    uint     pad0;
    uint     pad1;
};
[[vk::push_constant]] LightCullPush pc;

groupshared LightingFrameHeader s_hdr;
groupshared LightingShadowBlock s_sb;
groupshared LightingExtBlock    s_ext;
groupshared LightingLightGpu    s_lights[128];

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID) {
    if (pc.env_bda == 0ull) {
        return;
    }

    uint lidx = gtid.y * 8u + gtid.x;
    if (lidx == 0u) {
        s_hdr = ((LightingFrameHeader *)(pc.env_bda + k_lighting_header_offset))[0];
        s_sb  = ((LightingShadowBlock *)(pc.env_bda + k_lighting_shadow_offset))[0];
        s_ext = ((LightingExtBlock    *)(pc.env_bda + k_lighting_ext_offset))[0];
    }
    GroupMemoryBarrierWithGroupSync();

    LightingFrameHeader hdr = s_hdr;
    LightingShadowBlock sb  = s_sb;
    LightingExtBlock    ext = s_ext;
    if (hdr.magic != k_lighting_magic || ext.ext_magic != k_lighting_ext_magic ||
        ext.tile_mask_bda == 0ull || ext.tile_count_x == 0u || ext.tile_count_y == 0u) {
        return;
    }

    uint l_cnt = (ext.lights_bda != 0ull) ? min(ext.light_count, 128u) : 0u;
    if (l_cnt > 0u) {
        LightingLightGpu *g_lights = (LightingLightGpu *)ext.lights_bda;
        for (uint i = lidx; i < l_cnt; i += 64u) {
            s_lights[i] = g_lights[i];
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid.x >= ext.tile_count_x || tid.y >= ext.tile_count_y) {
        return;
    }

    // Tile pixel bounds [px0, px1] x [py0, py1] -> view-plane coordinates at z = 0
    float full_w = max(float(hdr.full_width),  1.0);
    float full_h = max(float(hdr.full_height), 1.0);
    float zoom   = max(hdr.zoom, 1.0e-5);
    float px0    = float(tid.x * 16u);
    float px1    = min(px0 + 16.0, full_w);
    float py0    = float(tid.y * 16u);
    float py1    = min(py0 + 16.0, full_h);

    float vx_min = (px0 - full_w * 0.5) / zoom;
    float vx_max = (px1 - full_w * 0.5) / zoom;
    // Screen +Y is downward -> py1 gives vy_min, py0 gives vy_max
    float vy_min = (full_h * 0.5 - py1) / zoom;
    float vy_max = (full_h * 0.5 - py0) / zoom;

    float4 q   = float4(hdr.qx, hdr.qy, hdr.qz, hdr.qw);
    float3 cam = float3(hdr.cam_x, hdr.cam_y, hdr.cam_z);
    bool   is_persp = (sb.persp > 1.0e-7);
    float  d_cam    = is_persp ? (1.0 / sb.persp) : 0.0;

    // Inward-pointing unit frustum normals for perspective tile through eye (0, 0, d_cam)
    float3 n_left   = normalize(float3( d_cam, 0.0,  vx_min));
    float3 n_right  = normalize(float3(-d_cam, 0.0, -vx_max));
    float3 n_bottom = normalize(float3(0.0,  d_cam,  vy_min));
    float3 n_top    = normalize(float3(0.0, -d_cam, -vy_max));

    uint4 mask = uint4(0u, 0u, 0u, 0u);

    for (uint i = 0u; i < l_cnt; ++i) {
        LightingLightGpu l = s_lights[i];
        if ((l.flags & 1u) == 0u) {
            continue;
        }
        bool visible = true;
        if (l.kind != k_lighting_light_directional) {
            float3 lv = view_of(l.pos, q, cam);
            float  r  = max(l.range, 1.0);
            if (is_persp) {
                // Relative to camera eye at (0, 0, d_cam); visible points have rel.z < 0
                float3 rel = lv - float3(0.0, 0.0, d_cam);
                if (rel.z - r > 0.0) {
                    visible = false;
                } else if (dot(rel, n_left) < -r || dot(rel, n_right) < -r ||
                           dot(rel, n_bottom) < -r || dot(rel, n_top) < -r) {
                    visible = false;
                }
            } else {
                if (lv.x + r < vx_min || lv.x - r > vx_max ||
                    lv.y + r < vy_min || lv.y - r > vy_max) {
                    visible = false;
                }
            }
        }
        if (visible) {
            uint word = i >> 5u;
            uint bit  = 1u << (i & 31u);
            if (word == 0u)      mask.x |= bit;
            else if (word == 1u) mask.y |= bit;
            else if (word == 2u) mask.z |= bit;
            else                 mask.w |= bit;
        }
    }

    ((uint4 *)ext.tile_mask_bda)[tid.y * ext.tile_count_x + tid.x] = mask;
}
