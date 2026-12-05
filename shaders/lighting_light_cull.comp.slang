// Slang 2026 Single-Subgroup Zero-SLM Zero-Barrier 2.5D Depth-Bounded 16x16 Screen-Tile Light Culler
// 1 SIMD16 subgroup (16 threads) per 16x16 screen tile:
//   - ZERO groupshared SLM, ZERO GroupMemoryBarrierWithGroupSync(), ZERO SLM atomics -> maximum EU occupancy!
//   - 16 lanes cooperatively reduce all 64 (8x8) half-res GI-GBuf depth texels via WaveActiveMin/Max/BitOr
//   - 16 lanes cooperatively test tight spotlight bounding spheres + 4 frustum planes + 2.5D depth bounds.

#include "camera.slang"
#include "lighting_types.slang"

struct LightCullPush {
    uint64_t env_bda;
    uint     flags; // bit 0 = has_gbuf_depth, bit 1 = has_lit_translucent
    uint     pad1;
};
[[vk::push_constant]] LightCullPush pc;

[shader("compute")]
[numthreads(16, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    if (pc.env_bda == 0ull) {
        return;
    }

    LightingFrameHeader *hdr = (LightingFrameHeader *)(pc.env_bda + k_lighting_header_offset);
    LightingShadowBlock *sb  = (LightingShadowBlock *)(pc.env_bda + k_lighting_shadow_offset);
    LightingExtBlock    *ext = (LightingExtBlock    *)(pc.env_bda + k_lighting_ext_offset);

    uint t_cx = ext->tile_count_x;
    uint t_cy = ext->tile_count_y;
    uint64_t tile_mask_bda = ext->tile_mask_bda;
    if (hdr->magic != k_lighting_magic || ext->ext_magic != k_lighting_ext_magic ||
        tile_mask_bda == 0ull || t_cx == 0u || t_cy == 0u) {
        return;
    }

    uint2 tile = gid.xy;
    if (tile.x >= t_cx || tile.y >= t_cy) {
        return;
    }

    uint lane = gtid.x;
    uint64_t lights_bda = ext->lights_bda;
    uint l_cnt = (lights_bda != 0ull) ? min(ext->light_count, 128u) : 0u;
    if (l_cnt == 0u) {
        if (lane == 0u) {
            ((uint4 *)tile_mask_bda)[tile.y * t_cx + tile.x] = uint4(0u, 0u, 0u, 0u);
        }
        return;
    }

    uint fw   = max(hdr->full_width,  1u);
    uint fh   = max(hdr->full_height, 1u);
    uint gi_w = hdr->gi_width;
    uint gi_h = hdr->gi_height;
    uint64_t gbuf_bda = hdr->gbuf_bda;
    bool use_gbuf      = ((pc.flags & 1u) != 0u) && hdr->gi_enabled != 0u && gbuf_bda != 0ull && gi_w > 0u && gi_h > 0u;
    bool has_lit_blend = ((pc.flags & 2u) != 0u);

    float tile_vz_min  = -1.0e20;
    float tile_vz_max  =  1.0e20;
    bool tile_has_surf = false;
    bool tile_has_sky  = !use_gbuf;

    if (use_gbuf) {
        uint gx0 = (tile.x * 16u * gi_w) / fw;
        uint gy0 = (tile.y * 16u * gi_h) / fh;
        uint gx1 = min(((tile.x * 16u + 16u) * gi_w + fw - 1u) / fw, gi_w);
        uint gy1 = min(((tile.y * 16u + 16u) * gi_h + fh - 1u) / fh, gi_h);
        uint gw  = max(gx1 - gx0, 1u);
        uint gh  = max(gy1 - gy0, 1u);

        float *gbuf_f = (float *)gbuf_bda;
        float t_zmin  =  1.0e20;
        float t_zmax  = -1.0e20;
        uint  t_flags = 0u;

        // 16 lanes cover 8x2 rows per iteration -> 4 coalesced loads per lane for standard 8x8 half-res tile!
        uint lx = lane & 7u;
        uint ly = lane >> 3u;
        for (uint dy = ly; dy < gh; dy += 2u) {
            uint gy  = min(gy0 + dy, gi_h - 1u);
            uint row = gy * gi_w;
            for (uint dx = lx; dx < gw; dx += 8u) {
                uint  gx = min(gx0 + dx, gi_w - 1u);
                float vz = gbuf_f[(row + gx) * 4u];
                if (vz > -1.0e19) {
                    t_zmin   = min(t_zmin, vz);
                    t_zmax   = max(t_zmax, vz);
                    t_flags |= 1u;
                } else {
                    t_flags |= 2u;
                }
            }
        }

        uint  w_flags = WaveActiveBitOr(t_flags);
        tile_has_surf = (w_flags & 1u) != 0u;
        tile_has_sky  = (w_flags & 2u) != 0u;
        if (!tile_has_surf && !has_lit_blend) {
            if (lane == 0u) {
                ((uint4 *)tile_mask_bda)[tile.y * t_cx + tile.x] = uint4(0u, 0u, 0u, 0u);
            }
            return;
        }
        if (tile_has_surf) {
            tile_vz_min = WaveActiveMin(t_zmin);
            tile_vz_max = WaveActiveMax(t_zmax);
        }
    }

    float full_w   = float(fw);
    float full_h   = float(fh);
    float zoom     = max(hdr->zoom, 1.0e-5);
    float persp    = sb->persp;
    bool  is_persp = (persp > 1.0e-7);
    float d_cam    = is_persp ? rcp(persp) : 0.0;

    float inv_z    = rcp(zoom);
    float w_far    = is_persp ? max(1.0 - tile_vz_min * persp, 0.08) : 1.0;
    float z_pad    = max((w_far * inv_z) * 18.0, 28.0);
    bool  do_far_z  = tile_has_surf && (!has_lit_blend || !tile_has_sky);
    bool  do_near_z = tile_has_surf && !has_lit_blend;

    float px0    = float(tile.x * 16u);
    float px1    = min(px0 + 16.0, full_w);
    float py0    = float(tile.y * 16u);
    float py1    = min(py0 + 16.0, full_h);

    float vx_min = (px0 - full_w * 0.5) * inv_z;
    float vx_max = (px1 - full_w * 0.5) * inv_z;
    float vy_min = (full_h * 0.5 - py1) * inv_z;
    float vy_max = (full_h * 0.5 - py0) * inv_z;

    float4 q   = float4(hdr->qx, hdr->qy, hdr->qz, hdr->qw);
    float3 cam = float3(hdr->cam_x, hdr->cam_y, hdr->cam_z);

    float3 n_left   = normalize(float3( d_cam, 0.0,  vx_min));
    float3 n_right  = normalize(float3(-d_cam, 0.0, -vx_max));
    float3 n_bottom = normalize(float3(0.0,  d_cam,  vy_min));
    float3 n_top    = normalize(float3(0.0, -d_cam, -vy_max));

    LightingLightGpu *g_lights = (LightingLightGpu *)lights_bda;
    uint4 my_mask = uint4(0u, 0u, 0u, 0u);

    for (uint i = lane; i < l_cnt; i += 16u) {
        LightingLightGpu *lp = &g_lights[i];
        uint lflags = lp->flags;
        if ((lflags & 1u) == 0u) {
            continue;
        }
        bool visible = true;
        uint lkind   = lp->kind;
        if (lkind != k_lighting_light_directional) {
            float3 c_w = lp->pos;
            float  r   = max(lp->range, 1.0);

            if (lkind == k_lighting_light_spot) {
                float ocos = lp->outer_cos;
                if (ocos > 0.0) {
                    float3 ld = ((lflags & 4u) != 0u) ? lp->dir : normalize(lp->dir);
                    float  co = clamp(ocos, 0.0, 0.9999);
                    if (co > 0.70710678) {
                        float bs_r = r * rcp(2.0 * co);
                        c_w = c_w + ld * bs_r;
                        r   = bs_r;
                    } else {
                        float so = sqrt(max(1.0 - co * co, 0.0));
                        c_w = c_w + ld * (r * co);
                        r   = r * so;
                    }
                }
            }

            float3 lv = view_of(c_w, q, cam);

            if (do_far_z && (lv.z + r < tile_vz_min - z_pad)) {
                visible = false;
            } else if (do_near_z && (lv.z - r > tile_vz_max + z_pad)) {
                visible = false;
            } else if (is_persp) {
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
            if (word == 0u)      my_mask.x |= bit;
            else if (word == 1u) my_mask.y |= bit;
            else if (word == 2u) my_mask.z |= bit;
            else                 my_mask.w |= bit;
        }
    }

    uint m0 = WaveActiveBitOr(my_mask.x);
    uint m1 = (l_cnt > 32u) ? WaveActiveBitOr(my_mask.y) : 0u;
    uint m2 = (l_cnt > 64u) ? WaveActiveBitOr(my_mask.z) : 0u;
    uint m3 = (l_cnt > 96u) ? WaveActiveBitOr(my_mask.w) : 0u;

    if (lane == 0u) {
        ((uint4 *)tile_mask_bda)[tile.y * t_cx + tile.x] = uint4(m0, m1, m2, m3);
    }
}
