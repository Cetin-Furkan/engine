// Multi-Workgroup Subgroup-Compacted Oriented 2DGS Surfel Culling Compute Shader (Vulkan 1.4)
// Evaluates 32-byte TerrainSurfel2DGS records via 64-bit Vulkan 1.4 BDA across all EUs:
//   - Frustum + Elevation AABB + Screen-Space Pixel Footprint Band-Pass Culling
//   - Normal-Cone Back-Face / Extreme Grazing Culling
//   - WavePrefixCountBits + Wave-0 WavePrefixSum + 1 Global Atomic per Workgroup
//   - Updates VkDrawIndirectCommand (vertexCount = 6, instanceCount = visible_count)

#include "camera.slang"

struct SurfelCullPush {
    uint64_t surfels_bda;
    uint64_t indirect_bda;
    float    qx, qy, qz, qw;
    float    cam_x, cam_y, cam_z;
    float    zoom;
    float    elev_base_m;
    float    vertical_scale;
    uint     width;
    uint     height;
    uint     surfel_count;
    uint     flags;
};

[[vk::push_constant]] SurfelCullPush pc;

struct TerrainSurfel2DGSGpu {
    float center_x;
    float center_y;
    float elev_m;
    uint  nrm_tan_packed;
    uint  scale_uv_f16;
    uint  rgba_opa_packed;
    uint  flags_node_id;
    uint  reserved_pad;
};

groupshared uint s_wave_counts[32];
groupshared uint s_wave_offsets[32];
groupshared uint s_wg_base;

float3 unpack_surfel_oct_snorm8(uint packed16) {
    int    qx = (int(packed16 << 24u)) >> 24;
    int    qy = (int((packed16 >> 8u) << 24u)) >> 24;
    float2 e  = clamp(float2(float(qx), float(qy)) * (1.0 / 127.0), float2(-1.0), float2(1.0));
    float3 v  = float3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        float2 s = float2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
        v.xy = (float2(1.0) - abs(v.yx)) * s;
    }
    return normalize(v);
}

bool surfel_visible(TerrainSurfel2DGSGpu s) {
    uint opa_u8 = (s.rgba_opa_packed >> 24u) & 0xFFu;
    if (opa_u8 == 0u) {
        return false;
    }

    float su    = max(f16tof32(s.scale_uv_f16 & 0xFFFFu), 0.05);
    float sv    = max(f16tof32((s.scale_uv_f16 >> 16u) & 0xFFFFu), 0.05);
    float max_r = 2.75 * max(su, sv);

    float px_radius = max_r * pc.zoom;
    uint  s_flags   = (s.flags_node_id >> 16u) & 0xFFFFu;
    float min_px    = (s_flags & 0xEu) != 0u ? 0.65 : 1.15;
    if (px_radius < min_px || px_radius > 1600.0) {
        return false;
    }

    float4 q   = float4(pc.qx, pc.qy, pc.qz, pc.qw);
    float3 cam = float3(pc.cam_x, pc.cam_y, pc.cam_z);

    float3 world_nrm = unpack_surfel_oct_snorm8(s.nrm_tan_packed & 0xFFFFu);
    float3 view_nrm  = view_rotate(q, world_nrm);
    if (view_nrm.z < 0.05) {
        return false;
    }

    float  wz   = (s.elev_m - pc.elev_base_m) * pc.vertical_scale;
    float3 vpos = view_of(float3(s.center_x, s.center_y, wz), q, cam);
    float4 ndc  = view_ndc(vpos, pc.zoom, pc.width, pc.height, 0.0);
    float  ndc_z = 0.5 + (vpos.z + 0.45) / 65536.0;

    float rx_ndc = (max_r * pc.zoom) / max(float(pc.width) * 0.5, 1.0);
    float ry_ndc = (max_r * pc.zoom) / max(float(pc.height) * 0.5, 1.0);
    if (ndc.x + rx_ndc < -1.04 || ndc.x - rx_ndc > 1.04 ||
        ndc.y + ry_ndc < -1.04 || ndc.y - ry_ndc > 1.04 ||
        ndc_z < 0.0005 || ndc_z > 0.9995) {
        return false;
    }
    return true;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 wg : SV_GroupID) {
    uint tid = gtid.x;
    if (pc.indirect_bda == 0ull || pc.surfels_bda == 0ull ||
        pc.surfel_count == 0u || (pc.flags & 1u) == 0u) {
        return;
    }

    uint *ind_words = (uint *)pc.indirect_bda;
    TerrainSurfel2DGSGpu *surfels = (TerrainSurfel2DGSGpu *)pc.surfels_bda;

    uint idx = wg.x * 256u + tid;
    bool vis = (idx < pc.surfel_count) ? surfel_visible(surfels[idx]) : false;

    uint wave_size = max(WaveGetLaneCount(), 8u);
    uint wave_id   = tid / wave_size;
    uint num_waves = (256u + wave_size - 1u) / wave_size;

    uint lane_off = WavePrefixCountBits(vis);
    uint wave_cnt = WaveActiveCountBits(vis);
    if (WaveIsFirstLane()) {
        s_wave_counts[wave_id] = wave_cnt;
    }
    if (tid == 0u) {
        s_wg_base = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    if (wave_id == 0u) {
        uint carry = 0u;
        for (uint off = 0u; off < num_waves; off += wave_size) {
            uint w = off + tid;
            uint v = (w < num_waves) ? s_wave_counts[w] : 0u;
            uint p = WavePrefixSum(v);
            if (w < num_waves) {
                s_wave_offsets[w] = carry + p;
            }
            carry += WaveActiveSum(v);
        }
        if (tid == 0u && carry > 0u) {
            InterlockedAdd(ind_words[0u], carry, s_wg_base);
            InterlockedAdd(ind_words[5u], carry);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (vis) {
        uint dst_slot = s_wg_base + s_wave_offsets[wave_id] + lane_off;
        if (dst_slot < pc.surfel_count) {
            ind_words[16u + dst_slot] = idx;
        }
    }
}
