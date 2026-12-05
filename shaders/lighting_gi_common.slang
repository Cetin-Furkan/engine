// Shared Slang 2026 Compute Helpers for SSILVB + Split Radiance Cascades (HRC)
// Matches include/lighting/lighting.h byte-for-byte.

#include "camera.slang"
import terrain_math;
#include "lighting.slang"

static const uint  k_proxy_obb       = k_lighting_proxy_obb;
static const uint  k_proxy_ellipsoid = k_lighting_proxy_ellipsoid;
static const float k_gi_pi           = 3.14159265359;
static const float k_gi_half_pi      = 1.57079632679;
static const float k_gi_ray_near     = 65536.0;

struct LightingGbufTexelGpu {
    float view_z;
    uint  oct_nrm_s16;
    uint  direct_rgb9e5;
    uint  alb_flags;
};

struct LightingHrcRayGpu {
    uint  rad_rgb9e5;
    float beta;
};

struct LightingComputePush {
    uint64_t env_bda;
    uint     cascade_idx;
    uint     flags;
};

struct LightingHizMipInfo {
    uint offset_floats;
    uint width;
    uint height;
    uint pad;
};

struct LightingHizHeader {
    uint   full_width;
    uint   full_height;
    uint   mip_count;
    uint   valid;
    float  prev_qx, prev_qy, prev_qz, prev_qw;
    float  prev_cam_x, prev_cam_y, prev_cam_z, prev_zoom;
    uint   pad0, pad1, pad2, pad3;
    LightingHizMipInfo mips[12];
};

uint proxy_flags(LightingProxyGpu p) {
    return (p.alb_b_flags >> 16u) & 0xFFFFu;
}

float lighting_hiz_depth_to_view_z(float d_ndc, float persp) {
    if (persp > 1.0e-7) {
        float w_clip = k_persp_w_near / max(d_ndc, 1.0e-6);
        return (1.0 - w_clip) / persp;
    }
    return (d_ndc - 0.5) * 8192.0;
}

bool lighting_view_to_curr_uv_z_fast(
    float3 vp, float persp, float zoom, float2 half_wh, float2 inv_wh,
    out float2 out_uv, out float out_z_ndc)
{
    if (persp > 1.0e-7) {
        float w_clip = 1.0 - vp.z * persp;
        if (w_clip <= k_persp_w_near) {
            out_uv    = float2(-1.0);
            out_z_ndc = 0.0;
            return false;
        }
        float inv_w = rcp(w_clip);
        out_z_ndc   = k_persp_w_near * inv_w;
        float s     = zoom * inv_w;
        float px    = half_wh.x + vp.x * s;
        float py    = half_wh.y - vp.y * s;
        out_uv      = float2(px, py) * inv_wh;
    } else {
        out_z_ndc = 0.5 + vp.z * (1.0 / 8192.0);
        float px  = half_wh.x + vp.x * zoom;
        float py  = half_wh.y - vp.y * zoom;
        out_uv    = float2(px, py) * inv_wh;
    }
    return all(out_uv >= float2(0.0)) && all(out_uv <= float2(1.0));
}

bool lighting_world_to_curr_uv_z(LightingFrameHeader hdr, float persp, float3 world_pos,
                                 out float2 out_uv, out float out_vz, out float out_z_ndc) {
    float4 q   = float4(hdr.qx, hdr.qy, hdr.qz, hdr.qw);
    float3 cam = float3(hdr.cam_x, hdr.cam_y, hdr.cam_z);
    float3 vp  = view_of(world_pos, q, cam);
    out_vz = vp.z;
    float z = max(hdr.zoom, 1.0e-5);
    if (persp > 1.0e-7) {
        float w_clip = 1.0 - vp.z * persp;
        if (w_clip <= k_persp_w_near) {
            out_uv    = float2(-1.0);
            out_z_ndc = 0.0;
            return false;
        }
        out_z_ndc = k_persp_w_near / w_clip;
        float px  = float(hdr.full_width)  * 0.5 + (vp.x / w_clip) * z;
        float py  = float(hdr.full_height) * 0.5 - (vp.y / w_clip) * z;
        out_uv    = float2(px / max(float(hdr.full_width), 1.0), py / max(float(hdr.full_height), 1.0));
    } else {
        out_z_ndc = 0.5 + vp.z / 8192.0;
        float px  = float(hdr.full_width)  * 0.5 + vp.x * z;
        float py  = float(hdr.full_height) * 0.5 - vp.y * z;
        out_uv    = float2(px / max(float(hdr.full_width), 1.0), py / max(float(hdr.full_height), 1.0));
    }
    return all(out_uv >= float2(0.0)) && all(out_uv <= float2(1.0));
}

float3 proxy_albedo(LightingProxyGpu p) {
    return lighting_proxy_albedo(p);
}

float3 proxy_emissive(LightingProxyGpu p) {
    return lighting_proxy_emissive(p);
}

float proxy_bound_radius(LightingProxyGpu p) {
    return lighting_proxy_bound_radius(p);
}

uint lighting_pack_rgb9e5_gpu(float3 rgb) {
    float3 c = clamp(rgb, float3(0.0), float3(65408.0));
    float max_c = max(c.r, max(c.g, c.b));
    if (max_c < 1.52587890625e-5) {
        return 0u;
    }
    int exp_unbiased = int(floor(log2(max_c))) + 1;
    int exp_shared   = clamp(exp_unbiased + 15, 0, 31);
    float denom      = exp2(float(exp_shared - 15 - 9));
    uint max_m       = uint(floor(max_c / denom + 0.5));
    if (max_m >= 512u && exp_shared < 31) {
        exp_shared += 1;
        denom *= 2.0;
    }
    uint rm = uint(clamp(floor(c.r / denom + 0.5), 0.0, 511.0));
    uint gm = uint(clamp(floor(c.g / denom + 0.5), 0.0, 511.0));
    uint bm = uint(clamp(floor(c.b / denom + 0.5), 0.0, 511.0));
    return rm | (gm << 9u) | (bm << 18u) | (uint(exp_shared) << 27u);
}

uint lighting_pack_rgba8_gpu(float3 rgb, uint flags8) {
    uint r = uint(clamp(floor(rgb.r * 255.0 + 0.5), 0.0, 255.0));
    uint g = uint(clamp(floor(rgb.g * 255.0 + 0.5), 0.0, 255.0));
    uint b = uint(clamp(floor(rgb.b * 255.0 + 0.5), 0.0, 255.0));
    return r | (g << 8u) | (b << 16u) | ((flags8 & 0xFFu) << 24u);
}

float2 lighting_oct_encode_unit(float3 n) {
    float len = length(n);
    if (len < 1.0e-8) {
        return float2(0.0);
    }
    n /= len;
    float inv_l1 = 1.0 / (abs(n.x) + abs(n.y) + abs(n.z));
    float2 e = n.xy * inv_l1;
    if (n.z < 0.0) {
        float2 s = float2(e.x >= 0.0 ? 1.0 : -1.0, e.y >= 0.0 ? 1.0 : -1.0);
        e = (float2(1.0) - abs(e.yx)) * s;
    }
    return clamp(e, float2(-1.0), float2(1.0));
}

uint lighting_pack_oct_snorm16_gpu(float3 n) {
    float2 e = lighting_oct_encode_unit(n);
    int qx = int(round(e.x * 32767.0));
    int qy = int(round(e.y * 32767.0));
    return (uint(qx) & 0xFFFFu) | ((uint(qy) & 0xFFFFu) << 16u);
}

float3 lighting_unpack_oct_snorm16_gpu(uint packed) {
    int qx = (int(packed << 16u)) >> 16;
    int qy = int(packed) >> 16;
    float2 e = clamp(float2(float(qx), float(qy)) * (1.0 / 32767.0), float2(-1.0), float2(1.0));
    float3 v = float3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        float2 s = float2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
        v.xy = (float2(1.0) - abs(v.yx)) * s;
    }
    return normalize(v);
}

uint lighting_pack_oct_snorm8_gpu(float3 n) {
    float2 e = lighting_oct_encode_unit(n);
    int qx = int(round(e.x * 127.0));
    int qy = int(round(e.y * 127.0));
    return (uint(qx) & 0xFFu) | ((uint(qy) & 0xFFu) << 8u);
}

float3 lighting_inv_view_rotate(float4 q, float3 v) {
    return view_rotate(float4(-q.xyz, q.w), v);
}

float2 lighting_pixel_to_view_xy(LightingFrameHeader hdr, float2 full_px) {
    float z = max(hdr.zoom, 1.0e-5);
    return float2(
        (full_px.x - float(hdr.full_width) * 0.5) / z,
        (float(hdr.full_height) * 0.5 - full_px.y) / z
    );
}

float3 lighting_pixel_to_view_pos(LightingFrameHeader hdr, float persp, float2 full_px, float view_z) {
    float2 vxy    = lighting_pixel_to_view_xy(hdr, full_px);
    float  w_clip = (persp > 1.0e-7) ? max(1.0 - view_z * persp, 1.0e-4) : 1.0;
    return float3(vxy.x * w_clip, vxy.y * w_clip, view_z);
}

float3 lighting_view_to_world(LightingFrameHeader hdr, float3 vpos) {
    float4 q = float4(hdr.qx, hdr.qy, hdr.qz, hdr.qw);
    float3 c = float3(hdr.cam_x, hdr.cam_y, hdr.cam_z);
    return c + lighting_inv_view_rotate(q, vpos);
}

// Builds exact world-space camera ray for full-res pixel coordinate (perspective or orthographic)
void lighting_primary_ray(
    LightingFrameHeader hdr,
    float               persp,
    float2              full_px,
    out float3          out_ro,
    out float3          out_rd,
    out float           out_max_t)
{
    float4 q   = float4(hdr.qx, hdr.qy, hdr.qz, hdr.qw);
    float3 cam = float3(hdr.cam_x, hdr.cam_y, hdr.cam_z);
    float2 vxy = lighting_pixel_to_view_xy(hdr, full_px);

    if (persp > 1.0e-7) {
        float  d_cam = 1.0 / persp;
        float3 rd_v  = normalize(float3(vxy.x * persp, vxy.y * persp, -1.0));
        out_ro       = cam + lighting_inv_view_rotate(q, float3(0.0, 0.0, d_cam));
        out_rd       = normalize(lighting_inv_view_rotate(q, rd_v));
        out_max_t    = d_cam * 24.0;
    } else {
        out_ro       = cam + lighting_inv_view_rotate(q, float3(vxy.x, vxy.y, k_gi_ray_near));
        out_rd       = normalize(lighting_inv_view_rotate(q, float3(0.0, 0.0, -1.0)));
        out_max_t    = k_gi_ray_near + 32768.0;
    }
}

float2 lighting_world_to_prev_gi_uv_ptr(LightingFrameHeader *hdr, float prev_persp, float3 world_pos, out float out_prev_vz) {
    float4 pq   = float4(hdr->prev_qx, hdr->prev_qy, hdr->prev_qz, hdr->prev_qw);
    float3 pc   = float3(hdr->prev_cam_x, hdr->prev_cam_y, hdr->prev_cam_z);
    float3 pv   = view_of(world_pos, pq, pc);
    out_prev_vz = pv.z;
    if (prev_persp > 1.0e-7 && (1.0 - pv.z * prev_persp) <= 0.05) {
        return float2(-1.0, -1.0);
    }
    float pz    = max(hdr->prev_zoom, 1.0e-5);
    float inv_w = (prev_persp > 1.0e-7) ? rcp(max(1.0 - pv.z * prev_persp, 0.05)) : 1.0;
    float s     = pz * inv_w;
    float fw    = max(float(hdr->full_width),  1.0);
    float fh    = max(float(hdr->full_height), 1.0);
    float px    = fw * 0.5 + pv.x * s;
    float py    = fh * 0.5 - pv.y * s;
    return float2(px * rcp(fw), py * rcp(fh));
}

float2 lighting_pixel_to_view_xy_ptr(LightingFrameHeader *hdr, float2 full_px) {
    float inv_z = rcp(max(hdr->zoom, 1.0e-5));
    return float2(
        (full_px.x - float(hdr->full_width)  * 0.5) * inv_z,
        (float(hdr->full_height) * 0.5 - full_px.y) * inv_z
    );
}

float3 lighting_pixel_to_view_pos_ptr(LightingFrameHeader *hdr, float persp, float2 full_px, float view_z) {
    float2 vxy    = lighting_pixel_to_view_xy_ptr(hdr, full_px);
    float  w_clip = (persp > 1.0e-7) ? max(1.0 - view_z * persp, 1.0e-4) : 1.0;
    return float3(vxy.x * w_clip, vxy.y * w_clip, view_z);
}

float3 lighting_view_to_world_ptr(LightingFrameHeader *hdr, float3 vpos) {
    float4 q = float4(hdr->qx, hdr->qy, hdr->qz, hdr->qw);
    float3 c = float3(hdr->cam_x, hdr->cam_y, hdr->cam_z);
    return c + lighting_inv_view_rotate(q, vpos);
}

void lighting_primary_ray_ptr(
    LightingFrameHeader *hdr,
    float                persp,
    float2               full_px,
    out float3           out_ro,
    out float3           out_rd,
    out float            out_max_t)
{
    float4 q   = float4(hdr->qx, hdr->qy, hdr->qz, hdr->qw);
    float3 cam = float3(hdr->cam_x, hdr->cam_y, hdr->cam_z);
    float2 vxy = lighting_pixel_to_view_xy_ptr(hdr, full_px);

    if (persp > 1.0e-7) {
        float  d_cam = rcp(persp);
        float3 rd_v  = normalize(float3(vxy.x * persp, vxy.y * persp, -1.0));
        out_ro       = cam + lighting_inv_view_rotate(q, float3(0.0, 0.0, d_cam));
        out_rd       = normalize(lighting_inv_view_rotate(q, rd_v));
        out_max_t    = d_cam * 24.0;
    } else {
        out_ro       = cam + lighting_inv_view_rotate(q, float3(vxy.x, vxy.y, k_gi_ray_near));
        out_rd       = normalize(lighting_inv_view_rotate(q, float3(0.0, 0.0, -1.0)));
        out_max_t    = k_gi_ray_near + 32768.0;
    }
}

float2 lighting_world_to_prev_gi_uv(LightingFrameHeader hdr, float prev_persp, float3 world_pos, out float out_prev_vz) {
    float4 pq   = float4(hdr.prev_qx, hdr.prev_qy, hdr.prev_qz, hdr.prev_qw);
    float3 pc   = float3(hdr.prev_cam_x, hdr.prev_cam_y, hdr.prev_cam_z);
    float3 pv   = view_of(world_pos, pq, pc);
    out_prev_vz = pv.z;
    if (prev_persp > 1.0e-7 && (1.0 - pv.z * prev_persp) <= 0.05) {
        return float2(-1.0, -1.0);
    }
    float pz    = max(hdr.prev_zoom, 1.0e-5);
    float pw    = (prev_persp > 1.0e-7) ? max(1.0 - pv.z * prev_persp, 0.05) : 1.0;
    float px    = float(hdr.full_width)  * 0.5 + (pv.x / pw) * pz;
    float py    = float(hdr.full_height) * 0.5 - (pv.y / pw) * pz;
    return float2(px / max(float(hdr.full_width), 1.0), py / max(float(hdr.full_height), 1.0));
}

bool lighting_ray_proxy_gpu(
    float3           ro,
    float3           rd,
    float            t_min,
    float            t_max,
    LightingProxyGpu proxy,
    out float        out_t,
    out float3       out_world_nrm)
{
    return lighting_ray_proxy(ro, rd, t_min, t_max, proxy, out_t, out_world_nrm);
}

// Ultra-fast 1-tap scalar DEM height query for ray-interval bracketing
// - Reads ONLY the 3 needed fields via GpuMathQuadNodeGpu* (zero 64B struct copy per march step!)
// - Pure register select for quadtree level base (zero static array indexing!)
// - Hoists tile_load_height_m() OUTSIDE both v2/v1 and LOD fallback (1 decoder instead of 6!)
bool lighting_sample_terrain_height_fast(
    uint64_t  terrain_dir_bda,
    float     elev_base_m,
    float     vertical_scale,
    float2    world_xy,
    int       max_lod,
    out float out_world_z)
{
    out_world_z = 0.0;
    if (terrain_dir_bda == 0ull) {
        return false;
    }

    uint64_t hit_bda = 0ull;
    float2   hit_uv  = float2(0.0);
    GpuMathQuadNodeGpu *nodes = (GpuMathQuadNodeGpu *)(terrain_dir_bda + uint64_t(k_dir_bytes));

    if (dir_is_v2(terrain_dir_bda)) {
        float half_ext = dir_world_half_extent(terrain_dir_bda);
        if (abs(world_xy.x) > half_ext || abs(world_xy.y) > half_ext) {
            return false;
        }
        uint64_t root_rel = nodes[0u].rel_ssd_payload;
        if (root_rel == 0ull) {
            return false;
        }
        hit_bda = relptr2d_resolve_gpu(terrain_dir_bda, root_rel);
        float dem_span = 0.0;
        hit_uv = relptr2d_uv_and_span(terrain_dir_bda, root_rel, world_xy, dem_span);
    } else {
        if (abs(world_xy.x) > 12000.0 || abs(world_xy.y) > 12000.0) {
            return false;
        }

        float u_map    = clamp((world_xy.x + 12000.0) * (1.0 / 24000.0), 0.0, 0.999999);
        float v_map    = clamp((world_xy.y + 12000.0) * (1.0 / 24000.0), 0.0, 0.999999);
        float fy_north = 1.0 - v_map;

        int start_lod = clamp(max_lod, 0, 4);
        for (int lod = start_lod; lod >= 0; --lod) {
            uint side     = 1u << uint(lod);
            uint lvl_base = (lod == 4) ? 85u : (lod == 3) ? 21u : (lod == 2) ? 5u : (lod == 1) ? 1u : 0u;
            uint gx       = min(uint(u_map * float(side)), side - 1u);
            uint gy       = min(uint(fy_north * float(side)), side - 1u);
            GpuMathQuadNodeGpu *np = &nodes[lvl_base + gy * side + gx];
            uint resident = (np->packed_ids2 >> 8u) & 0xFFu;
            if (resident != 0u) {
                uint64_t rel_gpu = np->rel_gpu_payload;
                if (rel_gpu != 0ull) {
                    hit_bda = relptr2d_resolve_gpu(terrain_dir_bda, rel_gpu);
                    float min_x  = np->world_min_x;
                    float min_y  = np->world_min_y;
                    float span_x = max(np->world_max_x - min_x, 1.0);
                    float span_y = max(np->world_max_y - min_y, 1.0);
                    hit_uv = saturate(float2((world_xy.x - min_x) * rcp(span_x),
                                             (world_xy.y - min_y) * rcp(span_y)));
                    break;
                }
            }
        }
    }

    if (hit_bda == 0ull) {
        return false;
    }
    uint  sx = min(uint(hit_uv.x * 255.0 + 0.5), 255u);
    uint  sy = min(uint(hit_uv.y * 255.0 + 0.5), 255u);
    float elev_m = tile_load_height_m(hit_bda, sx, sy);
    out_world_z  = (elev_m - elev_base_m) * vertical_scale;
    return true;
}

// Full .epack quadtree DEM normal + BC1 satellite albedo lookup (called ONCE on final hit)
// Hoists bilinear height+grad and BC1 imagery decoders OUTSIDE both v2/v1 and LOD loops (6x smaller ISA!)
bool lighting_sample_terrain_dem(
    LightingFrameHeader hdr,
    float2              world_xy,
    int                 max_lod,
    out float           out_world_z,
    out float3          out_world_nrm,
    out float3          out_albedo)
{
    out_world_z   = 0.0;
    out_world_nrm = float3(0.0, 0.0, 1.0);
    out_albedo    = float3(0.35, 0.38, 0.30);

    if (hdr.terrain_dir_bda == 0ull) {
        return false;
    }

    uint64_t dem_bda = 0ull;
    uint64_t rgb_bda = 0ull;
    float2   dem_uv  = float2(0.0);
    float2   rgb_uv  = float2(0.0);
    float    span_x  = 1.0;
    float    span_y  = 1.0;

    if (dir_is_v2(hdr.terrain_dir_bda)) {
        float half_ext = dir_world_half_extent(hdr.terrain_dir_bda);
        if (abs(world_xy.x) > half_ext || abs(world_xy.y) > half_ext) {
            return false;
        }
        GpuMathQuadNodeGpu chosen = load_quad_node(hdr.terrain_dir_bda, 0u);
        if (max_lod > 0) {
            uint leaf_cnt = min(((uint *)hdr.terrain_dir_bda)[20u], k_epack_v2_cut_cap);
            for (uint li = 0u; li < leaf_cnt; ++li) {
                uint nidx = load_active_leaf_index(hdr.terrain_dir_bda, li);
                GpuMathQuadNodeGpu cand = load_quad_node(hdr.terrain_dir_bda, nidx);
                if (world_xy.x >= cand.world_min_x && world_xy.x <= cand.world_max_x &&
                    world_xy.y >= cand.world_min_y && world_xy.y <= cand.world_max_y) {
                    chosen = cand;
                    break;
                }
            }
        }
        uint64_t dem_rel = chosen.rel_ssd_payload;
        uint64_t rgb_rel = chosen.rel_gpu_payload;
        if (dem_rel == 0ull || rgb_rel == 0ull) {
            GpuMathQuadNodeGpu root = load_quad_node(hdr.terrain_dir_bda, 0u);
            if (dem_rel == 0ull) dem_rel = root.rel_ssd_payload;
            if (rgb_rel == 0ull) rgb_rel = root.rel_gpu_payload;
        }
        if (dem_rel == 0ull || rgb_rel == 0ull) {
            return false;
        }
        dem_bda = relptr2d_resolve_gpu(hdr.terrain_dir_bda, dem_rel);
        rgb_bda = relptr2d_resolve_gpu(hdr.terrain_dir_bda, rgb_rel);
        float dem_span = 1.0, rgb_span = 1.0;
        dem_uv  = relptr2d_uv_and_span(hdr.terrain_dir_bda, dem_rel, world_xy, dem_span);
        rgb_uv  = relptr2d_uv_and_span(hdr.terrain_dir_bda, rgb_rel, world_xy, rgb_span);
        span_x  = dem_span;
        span_y  = dem_span;
    } else {
        if (abs(world_xy.x) > 12000.0 || abs(world_xy.y) > 12000.0) {
            return false;
        }

        float u_map    = clamp((world_xy.x + 12000.0) * (1.0 / 24000.0), 0.0, 0.999999);
        float v_map    = clamp((world_xy.y + 12000.0) * (1.0 / 24000.0), 0.0, 0.999999);
        float fy_north = 1.0 - v_map;

        GpuMathQuadNodeGpu *nodes = (GpuMathQuadNodeGpu *)(hdr.terrain_dir_bda + uint64_t(k_dir_bytes));
        int start_lod = clamp(max_lod, 0, 4);
        for (int lod = start_lod; lod >= 0; --lod) {
            uint side     = 1u << uint(lod);
            uint lvl_base = (lod == 4) ? 85u : (lod == 3) ? 21u : (lod == 2) ? 5u : (lod == 1) ? 1u : 0u;
            uint gx       = min(uint(u_map * float(side)), side - 1u);
            uint gy       = min(uint(fy_north * float(side)), side - 1u);
            GpuMathQuadNodeGpu *np = &nodes[lvl_base + gy * side + gx];
            uint resident = (np->packed_ids2 >> 8u) & 0xFFu;
            if (resident != 0u) {
                uint64_t rel_gpu = np->rel_gpu_payload;
                if (rel_gpu != 0ull) {
                    uint64_t tile_bda = relptr2d_resolve_gpu(hdr.terrain_dir_bda, rel_gpu);
                    float min_x = np->world_min_x;
                    float min_y = np->world_min_y;
                    span_x = max(np->world_max_x - min_x, 1.0);
                    span_y = max(np->world_max_y - min_y, 1.0);
                    float2 uv = saturate(float2((world_xy.x - min_x) * rcp(span_x),
                                                (world_xy.y - min_y) * rcp(span_y)));
                    dem_bda = tile_bda;
                    rgb_bda = tile_bda;
                    dem_uv  = uv;
                    rgb_uv  = uv;
                    break;
                }
            }
        }
    }

    if (dem_bda == 0ull || rgb_bda == 0ull) {
        return false;
    }

    float2 dh_duv = float2(0.0);
    float  elev_m = tile_sample_bilinear_height_grad_m(dem_bda, dem_uv, dh_duv);
    float4 img    = tile_sample_bilinear_imagery(rgb_bda, rgb_uv);
    float  dzdx   = (dh_duv.x / span_x) * hdr.vertical_scale;
    float  dzdy   = (dh_duv.y / span_y) * hdr.vertical_scale;
    out_world_z   = (elev_m - hdr.elev_base_m) * hdr.vertical_scale;
    out_world_nrm = normalize(float3(-dzdx, -dzdy, 1.0));
    out_albedo    = srgb_to_linear(img.rgb);
    return true;
}

// Pointer-based direct + multi-bounce outgoing radiance (zero 768B struct copies!)
float3 lighting_eval_direct_radiance_ptr(
    LightingFrameHeader *hdr,
    LightingShadowBlock *sb,
    float3               world_pos,
    float3               world_nrm,
    float3               albedo_in,
    float3               emissive,
    float                sun_vis,
    bool                 is_terrain)
{
    float3 alb_lin = is_terrain ? albedo_in : lighting_srgb_to_linear(albedo_in);
    float3 direct_lit = float3(0.0);
    if (is_terrain) {
        float3 sun_dir   = lighting_terrain_sun_dir();
        float3 fill_dir  = lighting_terrain_fill_dir();
        float  ndl       = max(dot(world_nrm, sun_dir), 0.0);
        float  fill      = max(dot(world_nrm, fill_dir), 0.0);
        float3 sun_light = float3(1.06, 0.99, 0.92) * (0.68 * ndl);
        float3 sky_fill  = float3(0.42, 0.48, 0.56) * (0.36 + 0.20 * world_nrm.z + 0.14 * fill);
        direct_lit = alb_lin * (sun_light + sky_fill);
    } else {
        float  ndl     = max(dot(world_nrm, sb->sun_dir), 0.0);
        float  ndfill  = max(dot(world_nrm, lighting_world_fill_dir()), 0.0) * 0.25;
        float  hemi    = clamp(world_nrm.z * 0.5 + 0.5, 0.0, 1.0);
        float3 sky_amb = lerp(sb->sky_ground, sb->sky_top, hemi) * 0.55;
        direct_lit = alb_lin * (sky_amb + sb->sun_color * (ndl * sun_vis * k_lighting_inv_pi) +
                                float3(0.30, 0.44, 0.68) * (ndfill * k_lighting_inv_pi));
    }

    if (hdr->history_valid != 0u && hdr->gi_prev_bda != 0ull) {
        float  prev_vz = 0.0;
        float  prev_p  = sb->prev_persp;
        float2 puv     = lighting_world_to_prev_gi_uv_ptr(hdr, prev_p, world_pos, prev_vz);
        if (all(puv >= float2(0.0)) && all(puv <= float2(1.0))) {
            uint gi_w = hdr->gi_width;
            uint gi_h = hdr->gi_height;
            uint px   = min(uint(puv.x * float(gi_w)), gi_w - 1u);
            uint py   = min(uint(puv.y * float(gi_h)), gi_h - 1u);
            LightingGiTexel prev_tex = ((LightingGiTexel *)hdr->gi_prev_bda)[py * gi_w + px];
            float prev_wc   = (prev_p > 1.0e-7) ? max(1.0 - prev_vz * prev_p, 0.08) : 1.0;
            float inv_ppx_w = max(hdr->prev_zoom, 1.0e-4) * rcp(prev_wc);
            if (prev_tex.view_z > -1.0e19 && abs(prev_tex.view_z - prev_vz) * inv_ppx_w < 14.0) {
                float3 prev_irr = lighting_unpack_rgb9e5_gpu(prev_tex.irr_rgb9e5);
                direct_lit += min(alb_lin, float3(0.85)) * min(prev_irr, float3(4.0)) * 0.38;
            }
        }
    }

    return direct_lit + emissive * 3.40;
}

// Fast direct + multi-bounce outgoing radiance for G-buffer / HRC (zero software shadow ray loops!)
float3 lighting_eval_direct_radiance_fast(
    LightingFrameHeader hdr,
    LightingShadowBlock sb,
    float3              world_pos,
    float3              world_nrm,
    float3              albedo_in,
    float3              emissive,
    float               sun_vis,
    bool                is_terrain)
{
    float3 alb_lin = is_terrain ? albedo_in : lighting_srgb_to_linear(albedo_in);
    float3 direct_lit = float3(0.0);
    if (is_terrain) {
        float3 sun_dir   = lighting_terrain_sun_dir();
        float3 fill_dir  = lighting_terrain_fill_dir();
        float  ndl       = max(dot(world_nrm, sun_dir), 0.0);
        float  fill      = max(dot(world_nrm, fill_dir), 0.0);
        float3 sun_light = float3(1.06, 0.99, 0.92) * (0.68 * ndl);
        float3 sky_fill  = float3(0.42, 0.48, 0.56) * (0.36 + 0.20 * world_nrm.z + 0.14 * fill);
        direct_lit = alb_lin * (sun_light + sky_fill);
    } else {
        float  ndl     = max(dot(world_nrm, sb.sun_dir), 0.0);
        float  ndfill  = max(dot(world_nrm, lighting_world_fill_dir()), 0.0) * 0.25;
        float  hemi    = clamp(world_nrm.z * 0.5 + 0.5, 0.0, 1.0);
        float3 sky_amb = lerp(sb.sky_ground, sb.sky_top, hemi) * 0.55;
        direct_lit = alb_lin * (sky_amb + sb.sun_color * (ndl * sun_vis * k_lighting_inv_pi) +
                                float3(0.30, 0.44, 0.68) * (ndfill * k_lighting_inv_pi));
    }

    // Multi-bounce feedback from previous frame's diffuse GI irradiance
    if (hdr.history_valid != 0u && hdr.gi_prev_bda != 0ull) {
        float  prev_vz = 0.0;
        float2 puv     = lighting_world_to_prev_gi_uv(hdr, sb.prev_persp, world_pos, prev_vz);
        if (all(puv >= float2(0.0)) && all(puv <= float2(1.0))) {
            uint px = min(uint(puv.x * float(hdr.gi_width)),  hdr.gi_width  - 1u);
            uint py = min(uint(puv.y * float(hdr.gi_height)), hdr.gi_height - 1u);
            LightingGiTexel prev_tex = ((LightingGiTexel *)hdr.gi_prev_bda)[py * hdr.gi_width + px];
            float prev_wc   = (sb.prev_persp > 1.0e-7) ? max(1.0 - prev_vz * sb.prev_persp, 0.08) : 1.0;
            float inv_ppx_w = max(hdr.prev_zoom, 1.0e-4) / prev_wc;
            if (prev_tex.view_z > -1.0e19 && abs(prev_tex.view_z - prev_vz) * inv_ppx_w < 14.0) {
                float3 prev_irr = lighting_unpack_rgb9e5_gpu(prev_tex.irr_rgb9e5);
                direct_lit += min(alb_lin, float3(0.85)) * min(prev_irr, float3(4.0)) * 0.38;
            }
        }
    }

    return direct_lit + emissive * 3.40;
}

float3 lighting_eval_sky_env(LightingFrameHeader hdr, float3 world_dir) {
    return lighting_eval_sky_env_hdr(hdr, world_dir);
}
