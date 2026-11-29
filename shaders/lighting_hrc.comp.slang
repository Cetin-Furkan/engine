// Slang 2026 Split / Holographic Radiance Cascades (HRC) Compute Pass
// Constant space-angle hierarchy c in {3, 2, 1, 0} with Lambert equal-area S^2
// binary KD subdivision + cooperative SLM analytical proxy cache & scalar DEM oracle.

#include "lighting_gi_common.slang"

[[vk::push_constant]] LightingComputePush pc;

groupshared LightingFrameHeader s_hdr;
groupshared LightingShadowBlock s_sb;
groupshared LightingProxyGpu    s_proxies[32];

float3 hrc_world_ray_dir_jit(uint c, uint m, uint2 probe, uint frame_idx, bool ground_probe) {
    uint q   = (m >> c) & 3u;
    uint sub = m & ((1u << c) - 1u);

    uint phi_bins = 4u;
    uint z_bins   = 1u;
    uint phi_idx  = q;
    uint z_idx    = 0u;

    [unroll]
    for (uint lv = 1u; lv <= 3u; ++lv) {
        if (lv <= c) {
            uint bit = (sub >> (c - lv)) & 1u;
            if (lv == 2u) {
                z_idx   = (z_idx << 1u) | bit;
                z_bins <<= 1u;
            } else {
                phi_idx   = (phi_idx << 1u) | bit;
                phi_bins <<= 1u;
            }
        }
    }

    uint  bayer4 = ((probe.x & 1u) | ((probe.y & 1u) << 1u));
    uint  perm   = (bayer4 ^ (bayer4 >> 1u)) + ((probe.y & 1u) != 0u ? 1u : 0u);
    float jit_p  = frac(0.25 * (float(perm & 3u) + 0.5) + float(frame_idx & 15u) * 0.6180339887);
    float jit_z  = frac(0.50 * float((probe.x + probe.y) & 1u) + float(frame_idx & 15u) * 0.3819660113);

    float u_phi = (float(phi_idx) + 0.15 + 0.70 * jit_p) / float(phi_bins);
    float u_z   = (float(z_idx)   + 0.25 + 0.50 * jit_z) / float(z_bins);

    float phi  = u_phi * (2.0 * k_gi_pi);
    float z    = ground_probe ? lerp(0.06, 0.54, u_z) : lerp(-0.38, 0.92, u_z);
    float r_xy = sqrt(max(1.0 - z * z, 0.0));
    return float3(r_xy * cos(phi), r_xy * sin(phi), z);
}

void hrc_interval_bounds(LightingFrameHeader hdr, uint c, out float t_start, out float t_end) {
    float px_w = 1.0 / max(hdr.zoom, 1.0e-4);
    if (c == 0u) {
        t_start = 12.0 * px_w;
        t_end   = 58.0 * px_w;
    } else if (c == 1u) {
        t_start = 58.0  * px_w;
        t_end   = 220.0 * px_w;
    } else if (c == 2u) {
        t_start = 220.0 * px_w;
        t_end   = 760.0 * px_w;
    } else {
        t_start = 760.0  * px_w;
        t_end   = 2400.0 * px_w;
    }
}

LightingHrcRayGpu sample_parent_cascade_bilinear(
    LightingHrcRayGpu *hrc_buf,
    uint               parent_offset,
    uint               pw,
    uint               ph,
    uint               pm_cnt,
    float2             uv,
    uint               child_m)
{
    float2 tc   = clamp(uv, float2(0.0), float2(1.0)) * float2(float(pw), float(ph)) - float2(0.5);
    int2   base = int2(floor(tc));
    float2 f    = tc - float2(base);
    int2   maxc = int2(int(pw) - 1, int(ph) - 1);

    float3 rad_sum  = float3(0.0);
    float  beta_sum = 0.0;

    [unroll]
    for (int dy = 0; dy <= 1; ++dy) {
        [unroll]
        for (int dx = 0; dx <= 1; ++dx) {
            int2  p   = clamp(base + int2(dx, dy), int2(0), maxc);
            float w   = (dx == 0 ? (1.0 - f.x) : f.x) * (dy == 0 ? (1.0 - f.y) : f.y);
            uint  idx = parent_offset + (uint(p.y) * pw + uint(p.x)) * pm_cnt + child_m;
            LightingHrcRayGpu r = hrc_buf[idx];
            rad_sum  += lighting_unpack_rgb9e5_gpu(r.rad_rgb9e5) * w;
            beta_sum += r.beta * w;
        }
    }

    LightingHrcRayGpu res;
    res.rad_rgb9e5 = lighting_pack_rgb9e5_gpu(rad_sum);
    res.beta       = beta_sum;
    return res;
}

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
    }
    GroupMemoryBarrierWithGroupSync();

    LightingFrameHeader hdr = s_hdr;
    LightingShadowBlock sb  = s_sb;
    uint c = pc.cascade_idx;
    if (hdr.magic != k_lighting_magic || hdr.hrc_bda == 0ull || hdr.gbuf_bda == 0ull || c >= 4u) {
        return;
    }

    uint p_cnt = (hdr.proxies_bda != 0ull) ? min(hdr.proxy_count, 128u) : 0u;
    if (p_cnt > 0u && p_cnt <= 32u && lidx < p_cnt) {
        s_proxies[lidx] = ((LightingProxyGpu *)hdr.proxies_bda)[lidx];
    }
    GroupMemoryBarrierWithGroupSync();

    uint cw    = max(hdr.hrc_w0 >> c, 1u);
    uint ch    = max(hdr.hrc_h0 >> c, 1u);
    uint m_cnt = 4u << c;

    uint probe_x = tid.x / m_cnt;
    uint dir_m   = tid.x - probe_x * m_cnt;
    uint probe_y = tid.y;
    if (probe_x >= cw || probe_y >= ch) {
        return;
    }

    float2 uv = (float2(float(probe_x), float(probe_y)) + float2(0.5)) / float2(float(cw), float(ch));
    uint   gx = min(uint(uv.x * float(hdr.gi_width)),  hdr.gi_width  - 1u);
    uint   gy = min(uint(uv.y * float(hdr.gi_height)), hdr.gi_height - 1u);

    LightingGbufTexelGpu *gbuf = (LightingGbufTexelGpu *)hdr.gbuf_bda;
    LightingGbufTexelGpu anchor = gbuf[gy * hdr.gi_width + gx];

    if (anchor.view_z <= -1.0e19) {
        static const int2 k_cardinal[4] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1) };
        [unroll]
        for (int k = 0; k < 4; ++k) {
            if (anchor.view_z <= -1.0e19) {
                int nx = clamp(int(gx) + k_cardinal[k].x, 0, int(hdr.gi_width)  - 1);
                int ny = clamp(int(gy) + k_cardinal[k].y, 0, int(hdr.gi_height) - 1);
                LightingGbufTexelGpu cand = gbuf[uint(ny) * hdr.gi_width + uint(nx)];
                if (cand.view_z > -1.0e19) {
                    anchor = cand;
                    gx     = uint(nx);
                    gy     = uint(ny);
                }
            }
        }
    }

    LightingHrcRayGpu *hrc_buf = (LightingHrcRayGpu *)hdr.hrc_bda;
    uint out_idx = hdr.hrc_offset_rays[c] + (probe_y * cw + probe_x) * m_cnt + dir_m;

    if (anchor.view_z <= -1.0e19) {
        LightingHrcRayGpu empty_ray;
        empty_ray.rad_rgb9e5 = 0u;
        empty_ray.beta       = 1.0;
        hrc_buf[out_idx]     = empty_ray;
        return;
    }

    float2 anchor_uv = (float2(float(gx), float(gy)) + float2(0.5)) / float2(float(hdr.gi_width), float(hdr.gi_height));
    float2 full_px   = anchor_uv * float2(float(hdr.full_width), float(hdr.full_height));
    float3 view_pos  = lighting_pixel_to_view_pos(hdr, sb.persp, full_px, anchor.view_z);

    float4 q         = float4(hdr.qx, hdr.qy, hdr.qz, hdr.qw);
    float3 view_nrm  = lighting_unpack_oct_snorm16_gpu(anchor.oct_nrm_s16);
    float3 world_nrm = normalize(lighting_inv_view_rotate(q, view_nrm));
    float  px_w      = 1.0 / max(hdr.zoom, 1.0e-4);
    float3 world_pos = lighting_view_to_world(hdr, view_pos) + world_nrm * (1.5 * px_w);

    bool   ground_probe = (hdr.has_ground != 0u && hdr.terrain_dir_bda == 0ull &&
                           ((anchor.alb_flags >> 24u) & 0x3u) == 3u && world_nrm.z > 0.5);
    float3 rd      = hrc_world_ray_dir_jit(c, dir_m, uint2(probe_x, probe_y), hdr.frame_index, ground_probe);
    float  t_start = 0.0;
    float  t_end   = 0.0;
    hrc_interval_bounds(hdr, c, t_start, t_end);

    bool   hit_interval = false;
    bool   hit_terrain  = false;
    float  best_t       = t_end;
    float3 best_wnrm    = float3(0.0, 0.0, 1.0);
    float3 best_alb     = float3(0.0);
    float3 best_emi     = float3(0.0);

    // 1. Evaluate 3D Analytical Proxy Volumes from on-chip SLM (cubes + solids + meshes, zero triangle loops!)
    // Reject backface / inside-out hits (dot(wn, rd) > -0.02) from overlapping body-part proxies.
    if (p_cnt > 0u && p_cnt <= 32u) {
        for (uint i = 0u; i < p_cnt; ++i) {
            LightingProxyGpu pr = s_proxies[i];
            float  th = 0.0;
            float3 wn = float3(0.0);
            if (lighting_ray_proxy_gpu(world_pos, rd, t_start, best_t, pr, th, wn) &&
                dot(wn, rd) < -0.02) {
                best_t       = th;
                best_wnrm    = wn;
                best_alb     = proxy_albedo(pr);
                best_emi     = proxy_emissive(pr);
                hit_terrain  = false;
                hit_interval = true;
            }
        }
    } else if (p_cnt > 32u) {
        LightingProxyGpu *proxies = (LightingProxyGpu *)hdr.proxies_bda;
        for (uint i = 0u; i < p_cnt; ++i) {
            LightingProxyGpu pr = proxies[i];
            float  th = 0.0;
            float3 wn = float3(0.0);
            if (lighting_ray_proxy_gpu(world_pos, rd, t_start, best_t, pr, th, wn) &&
                dot(wn, rd) < -0.02) {
                best_t       = th;
                best_wnrm    = wn;
                best_alb     = proxy_albedo(pr);
                best_emi     = proxy_emissive(pr);
                hit_terrain  = false;
                hit_interval = true;
            }
        }
    }

    // 2. Evaluate SSD-streamed Terrain DEM Heightfield over [t_start, best_t]
    float terrain_max_z = dir_world_max_z(hdr.terrain_dir_bda, hdr.elev_base_m, hdr.vertical_scale);
    if (hdr.terrain_dir_bda != 0ull && !(rd.z >= 0.0 && (world_pos.z + rd.z * t_start) > terrain_max_z)) {
        uint  sub_steps = hdr.oracle_mode != 0u ? 4u : 2u;
        int   dem_lod   = max(3 - int(c), 0);
        float dt        = (best_t - t_start) / float(sub_steps);
        for (uint s = 1u; s <= sub_steps; ++s) {
            float  tc = t_start + dt * float(s);
            float3 wp = world_pos + rd * tc;
            if (wp.z > terrain_max_z && rd.z >= 0.0) {
                break;
            }
            float dz = 0.0;
            if (lighting_sample_terrain_height_fast(
                    hdr.terrain_dir_bda, hdr.elev_base_m, hdr.vertical_scale, wp.xy, dem_lod, dz) &&
                wp.z <= dz) {
                float  dz_hit = 0.0;
                float3 dn_hit = float3(0.0, 0.0, 1.0);
                float3 da_hit = float3(0.35, 0.38, 0.30);
                if (lighting_sample_terrain_dem(hdr, wp.xy, dem_lod, dz_hit, dn_hit, da_hit)) {
                    best_t       = tc;
                    best_wnrm    = dn_hit;
                    best_alb     = da_hit;
                    best_emi     = float3(0.0);
                    hit_terrain  = true;
                    hit_interval = true;
                }
                break;
            }
        }
    }

    // 3. Evaluate Ground Plane z = hdr.ground_z over [t_start, best_t]
    if (hdr.has_ground != 0u && rd.z < -1.0e-4) {
        float tg = (hdr.ground_z - world_pos.z) / rd.z;
        if (tg >= t_start && tg <= best_t) {
            best_t       = tg;
            best_wnrm    = float3(0.0, 0.0, 1.0);
            best_alb     = float3(hdr.ground_r, hdr.ground_g, hdr.ground_b);
            best_emi     = float3(0.0);
            hit_terrain  = false;
            hit_interval = true;
        }
    }

    float3 near_rad  = float3(0.0);
    float  near_beta = 1.0;

    // 4. Screen-Space Hi-Z Depth+Radiance Ray March on Cascades 0..1:
    //    Catches arbitrary imported glTF/Blender meshes, skinned rigs, and deformed soft bodies
    //    even beyond the 32-proxy SLM ceiling!
    bool hit_ss_hiz = false;
    if (c <= 1u && hdr.scene_hiz_bda != 0ull && hdr.terrain_dir_bda == 0ull) {
        LightingHizHeader *hh = (LightingHizHeader *)hdr.scene_hiz_bda;
        uint mcnt = hh->mip_count;
        if (mcnt > 0u) {
            uint mip_i = min(1u, mcnt - 1u);
            LightingHizMipInfo hm = hh->mips[mip_i];
            if (hm.width > 0u && hm.height > 0u) {
                float *hiz_f = (float *)(hdr.scene_hiz_bda + 256ull);
                float  dt_ss = (best_t - t_start) * 0.25;
                float  ray_thk = max(hdr.thickness_world * (c == 0u ? 1.6 : 2.8), dt_ss * 1.15);
                [unroll]
                for (uint s = 1u; s <= 4u; ++s) {
                    float  tc = t_start + dt_ss * (float(s) - 0.35);
                    float3 wp = world_pos + rd * tc;
                    float2 ruv;
                    float  vz_ray, z_ray;
                    if (!lighting_world_to_curr_uv_z(hdr, sb.persp, wp, ruv, vz_ray, z_ray)) {
                        break;
                    }
                    uint hx = min(uint(ruv.x * float(hm.width)),  hm.width  - 1u);
                    uint hy = min(uint(ruv.y * float(hm.height)), hm.height - 1u);
                    float d_hiz = hiz_f[hm.offset_floats + hy * hm.width + hx];
                    if (d_hiz > 1.0e-6 && z_ray <= d_hiz) {
                        float vz_hiz = lighting_hiz_depth_to_view_z(d_hiz, sb.persp);
                        float behind = vz_hiz - vz_ray;
                        if (behind >= 0.0 && behind <= ray_thk) {
                            uint gx_h = min(uint(ruv.x * float(hdr.gi_width)),  hdr.gi_width  - 1u);
                            uint gy_h = min(uint(ruv.y * float(hdr.gi_height)), hdr.gi_height - 1u);
                            LightingGbufTexelGpu htex = gbuf[gy_h * hdr.gi_width + gx_h];
                            if (htex.view_z > -1.0e19) {
                                float3 hvn = lighting_unpack_oct_snorm16_gpu(htex.oct_nrm_s16);
                                float3 hwn = normalize(lighting_inv_view_rotate(q, hvn));
                                if (dot(hwn, rd) < 0.25) {
                                    near_rad   = lighting_unpack_rgb9e5_gpu(htex.direct_rgb9e5);
                                    near_beta  = 0.0;
                                    hit_ss_hiz = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (!hit_ss_hiz && hit_interval) {
        float3 hit_wp = world_pos + rd * best_t;
        if (dot(best_wnrm, rd) > 0.0 && !hit_terrain) {
            best_wnrm = -best_wnrm;
        }
        near_rad  = lighting_eval_direct_radiance_fast(
            hdr, sb, hit_wp, best_wnrm, best_alb, best_emi, 1.0, hit_terrain);
        near_beta = 0.0;
    }

    // Exact Split / Holographic Radiance Cascade coarse-to-fine interval merge.
    // Propagates pure real surface bounce + emissive radiance (direct sky IBL is evaluated
    // via GPU-baked L2 SH9 in surface shaders, avoiding mismatched sky add/subtract flicker).
    float3 merged_rad  = near_rad;
    float  merged_beta = near_beta;

    if (c < 3u && near_beta > 0.0) {
        uint pw     = max(hdr.hrc_w0 >> (c + 1u), 1u);
        uint ph     = max(hdr.hrc_h0 >> (c + 1u), 1u);
        uint pm_cnt = 4u << (c + 1u);
        uint poff   = hdr.hrc_offset_rays[c + 1u];

        LightingHrcRayGpu r0 = sample_parent_cascade_bilinear(hrc_buf, poff, pw, ph, pm_cnt, uv, dir_m * 2u);
        LightingHrcRayGpu r1 = sample_parent_cascade_bilinear(hrc_buf, poff, pw, ph, pm_cnt, uv, dir_m * 2u + 1u);
        float3 far_avg = 0.5 * (lighting_unpack_rgb9e5_gpu(r0.rad_rgb9e5) +
                                lighting_unpack_rgb9e5_gpu(r1.rad_rgb9e5));
        merged_rad  = near_rad + near_beta * far_avg;
        merged_beta = near_beta * 0.5 * (r0.beta + r1.beta);
    }

    LightingHrcRayGpu out_ray;
    out_ray.rad_rgb9e5 = lighting_pack_rgb9e5_gpu(merged_rad);
    out_ray.beta       = merged_beta;
    hrc_buf[out_idx]   = out_ray;
}
