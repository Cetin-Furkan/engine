// Slang 2026 Split / Holographic Radiance Cascades (HRC) Compute Pass
// Specialized via constant_id(0) k_spec_has_terrain:
//   0 = Studio/Scene (1-barrier SLM s_hdr/s_sb/s_proxies + view-space Hi-Z raymarch, ZERO DEM dead code!)
//   1 = Terrain (1-barrier SLM s_hdr/s_sb/s_proxies + DEM heightfield, ZERO Hi-Z dead code!)

#include "lighting_gi_common.slang"

[[vk::constant_id(0)]] const uint k_spec_has_terrain = 0u;
[[vk::constant_id(1)]] const uint k_spec_has_proxies = 1u;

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

    float u_phi = (float(phi_idx) + 0.15 + 0.70 * jit_p) * rcp(float(phi_bins));
    float u_z   = (float(z_idx)   + 0.25 + 0.50 * jit_z) * rcp(float(z_bins));

    float phi  = u_phi * (2.0 * k_gi_pi);
    float z    = ground_probe ? lerp(0.06, 0.54, u_z) : lerp(-0.38, 0.92, u_z);
    float r_xy = sqrt(max(1.0 - z * z, 0.0));
    float sp, cp;
    sincos(phi, sp, cp);
    return float3(r_xy * cp, r_xy * sp, z);
}

void hrc_interval_bounds_fast(float px_w, uint c, out float t_start, out float t_end) {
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

void sample_parent_cascade_bilinear_raw(
    LightingHrcRayGpu *hrc_buf,
    uint               parent_offset,
    uint               pw,
    uint               ph,
    uint               pm_cnt,
    float2             uv,
    uint               child_m,
    out float3         out_rad,
    out float          out_beta)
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

    out_rad  = rad_sum;
    out_beta = beta_sum;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID) {
    if (pc.env_bda == 0ull) {
        return;
    }

    // Load s_hdr, s_sb, AND s_proxies behind a SINGLE workgroup barrier!
    uint lidx = gtid.y * 8u + gtid.x;
    LightingFrameHeader *hdr_p = (LightingFrameHeader *)(pc.env_bda + k_lighting_header_offset);
    if (lidx == 0u) {
        s_hdr = hdr_p[0];
        s_sb  = ((LightingShadowBlock *)(pc.env_bda + k_lighting_shadow_offset))[0];
    }
    if (k_spec_has_proxies != 0u && lidx < 32u) {
        uint64_t pbda = hdr_p->proxies_bda;
        uint     pcnt = hdr_p->proxy_count;
        if (hdr_p->magic == k_lighting_magic && pbda != 0ull && pcnt <= 32u && lidx < pcnt) {
            s_proxies[lidx] = ((LightingProxyGpu *)pbda)[lidx];
        }
    }
    GroupMemoryBarrierWithGroupSync();

    LightingFrameHeader hdr = s_hdr;
    LightingShadowBlock sb  = s_sb;
    uint c = pc.cascade_idx;
    if (hdr.magic != k_lighting_magic || hdr.hrc_bda == 0ull || hdr.gbuf_bda == 0ull || c >= 4u) {
        return;
    }

    uint p_cnt  = (hdr.proxies_bda != 0ull) ? min(hdr.proxy_count, 128u) : 0u;
    uint hrc_w0 = hdr.hrc_w0;
    uint hrc_h0 = hdr.hrc_h0;
    uint cw     = max(hrc_w0 >> c, 1u);
    uint ch     = max(hrc_h0 >> c, 1u);
    uint m_cnt  = 4u << c;

    uint probe_x = tid.x / m_cnt;
    uint dir_m   = tid.x - probe_x * m_cnt;
    uint probe_y = tid.y;
    if (probe_x >= cw || probe_y >= ch) {
        return;
    }

    uint   gi_w = hdr.gi_width;
    uint   gi_h = hdr.gi_height;
    float2 uv   = (float2(float(probe_x), float(probe_y)) + float2(0.5)) / float2(float(cw), float(ch));
    uint   gx   = min(uint(uv.x * float(gi_w)), gi_w - 1u);
    uint   gy   = min(uint(uv.y * float(gi_h)), gi_h - 1u);

    LightingGbufTexelGpu *gbuf  = (LightingGbufTexelGpu *)hdr.gbuf_bda;
    LightingGbufTexelGpu anchor = gbuf[gy * gi_w + gx];

    if (anchor.view_z <= -1.0e19) {
        static const int2 k_cardinal[4] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1) };
        [unroll]
        for (int k = 0; k < 4; ++k) {
            if (anchor.view_z <= -1.0e19) {
                int nx = clamp(int(gx) + k_cardinal[k].x, 0, int(gi_w) - 1);
                int ny = clamp(int(gy) + k_cardinal[k].y, 0, int(gi_h) - 1);
                LightingGbufTexelGpu cand = gbuf[uint(ny) * gi_w + uint(nx)];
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

    float  persp     = sb.persp;
    float  zoom      = max(hdr.zoom, 1.0e-5);
    float  full_w    = max(float(hdr.full_width),  1.0);
    float  full_h    = max(float(hdr.full_height), 1.0);
    float2 anchor_uv = (float2(float(gx), float(gy)) + float2(0.5)) / float2(float(gi_w), float(gi_h));
    float2 full_px   = anchor_uv * float2(full_w, full_h);
    float3 view_pos  = lighting_pixel_to_view_pos(hdr, persp, full_px, anchor.view_z);

    float4 q         = float4(hdr.qx, hdr.qy, hdr.qz, hdr.qw);
    float3 cam       = float3(hdr.cam_x, hdr.cam_y, hdr.cam_z);
    float3 view_nrm  = lighting_unpack_oct_snorm16_gpu(anchor.oct_nrm_s16);
    float3 world_nrm = normalize(lighting_inv_view_rotate(q, view_nrm));
    float  px_w      = rcp(zoom);
    float3 world_pos = cam + lighting_inv_view_rotate(q, view_pos) + world_nrm * (1.5 * px_w);

    bool   ground_probe = (k_spec_has_terrain == 0u && hdr.has_ground != 0u &&
                           ((anchor.alb_flags >> 24u) & 0x3u) == 3u && world_nrm.z > 0.5);
    float3 rd      = hrc_world_ray_dir_jit(c, dir_m, uint2(probe_x, probe_y), hdr.frame_index, ground_probe);
    float  t_start = 0.0;
    float  t_end   = 0.0;
    hrc_interval_bounds_fast(px_w, c, t_start, t_end);

    bool   hit_interval = false;
    bool   hit_terrain  = false;
    float  best_t       = t_end;
    float3 best_wnrm    = float3(0.0, 0.0, 1.0);
    float3 best_alb     = float3(0.0);
    float3 best_emi     = float3(0.0);

    // 1. Separate pure-SLM vs global proxy loops (dead-stripped completely when k_spec_has_proxies == 0u!)
    if (k_spec_has_proxies != 0u && p_cnt > 0u) {
    if (p_cnt <= 32u) {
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
    } else if (p_cnt > 0u) {
        LightingProxyGpu *proxies_g = (LightingProxyGpu *)hdr.proxies_bda;
        for (uint i = 0u; i < p_cnt; ++i) {
            LightingProxyGpu pr = proxies_g[i];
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
    }

    // 2. SSD-streamed Terrain DEM Heightfield (ONLY compiled when k_spec_has_terrain != 0u!)
    if (k_spec_has_terrain != 0u && hdr.terrain_dir_bda != 0ull) {
        uint64_t t_bda         = hdr.terrain_dir_bda;
        float    e_base        = hdr.elev_base_m;
        float    v_scl         = hdr.vertical_scale;
        float    terrain_max_z = dir_world_max_z(t_bda, e_base, v_scl);
        if (!(rd.z >= 0.0 && (world_pos.z + rd.z * t_start) > terrain_max_z)) {
            uint  sub_steps = hdr.oracle_mode != 0u ? 4u : 2u;
            int   dem_lod   = max(3 - int(c), 0);
            float dt        = (best_t - t_start) * rcp(float(sub_steps));
            [loop]
            for (uint s = 1u; s <= sub_steps; ++s) {
                float  tc = t_start + dt * float(s);
                float3 wp = world_pos + rd * tc;
                if (wp.z > terrain_max_z && rd.z >= 0.0) {
                    break;
                }
                float dz = 0.0;
                if (lighting_sample_terrain_height_fast(t_bda, e_base, v_scl, wp.xy, dem_lod, dz) &&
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
    }

    // 3. Evaluate Ground Plane z = hdr.ground_z over [t_start, best_t]
    if (hdr.has_ground != 0u && rd.z < -1.0e-4) {
        float tg = (hdr.ground_z - world_pos.z) * rcp(rd.z);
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

    // 4. View-space Screen-Space Hi-Z Depth+Radiance Ray March on Cascades 0..1 (0 inner-loop quat rotates!)
    bool hit_ss_hiz = false;
    if (k_spec_has_terrain == 0u && c <= 1u && hdr.scene_hiz_bda != 0ull) {
        LightingHizHeader *hh = (LightingHizHeader *)hdr.scene_hiz_bda;
        uint mcnt = hh->mip_count;
        if (mcnt > 0u) {
            uint mip_i = min(1u, mcnt - 1u);
            LightingHizMipInfo hm = hh->mips[mip_i];
            if (hm.width > 0u && hm.height > 0u) {
                float *hiz_f   = (float *)(hdr.scene_hiz_bda + 256ull);
                float  dt_ss   = (best_t - t_start) * 0.25;
                float  ray_thk = max(hdr.thickness_world * (c == 0u ? 1.6 : 2.8), dt_ss * 1.15);
                float3 org_v   = view_pos + view_nrm * (1.5 * px_w);
                float3 rd_v    = view_rotate(q, rd);
                float2 half_wh = float2(full_w * 0.5, full_h * 0.5);
                float2 inv_wh  = float2(rcp(full_w), rcp(full_h));
                for (uint s = 1u; s <= 4u; ++s) {
                    float  tc = t_start + dt_ss * (float(s) - 0.35);
                    float3 vp = org_v + rd_v * tc;
                    float2 ruv;
                    float  z_ray;
                    if (!lighting_view_to_curr_uv_z_fast(vp, persp, zoom, half_wh, inv_wh, ruv, z_ray)) {
                        break;
                    }
                    uint  hx    = min(uint(ruv.x * float(hm.width)),  hm.width  - 1u);
                    uint  hy    = min(uint(ruv.y * float(hm.height)), hm.height - 1u);
                    float d_hiz = hiz_f[hm.offset_floats + hy * hm.width + hx];
                    if (d_hiz > 1.0e-6 && z_ray <= d_hiz) {
                        float vz_hiz = lighting_hiz_depth_to_view_z(d_hiz, persp);
                        float behind = vz_hiz - vp.z;
                        if (behind >= 0.0 && behind <= ray_thk) {
                            uint gx_h = min(uint(ruv.x * float(gi_w)), gi_w - 1u);
                            uint gy_h = min(uint(ruv.y * float(gi_h)), gi_h - 1u);
                            LightingGbufTexelGpu htex = gbuf[gy_h * gi_w + gx_h];
                            if (htex.view_z > -1.0e19) {
                                float3 hvn = lighting_unpack_oct_snorm16_gpu(htex.oct_nrm_s16);
                                if (dot(hvn, rd_v) < 0.25) {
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

    // Exact Split / Holographic Radiance Cascade coarse-to-fine interval merge (zero redundant pack->unpack!)
    float3 merged_rad  = near_rad;
    float  merged_beta = near_beta;

    if (c < 3u && near_beta > 0.0) {
        uint pw     = max(hrc_w0 >> (c + 1u), 1u);
        uint ph     = max(hrc_h0 >> (c + 1u), 1u);
        uint pm_cnt = 4u << (c + 1u);
        uint poff   = hdr.hrc_offset_rays[c + 1u];

        float3 r0_rad, r1_rad;
        float  r0_beta, r1_beta;
        sample_parent_cascade_bilinear_raw(hrc_buf, poff, pw, ph, pm_cnt, uv, dir_m * 2u,      r0_rad, r0_beta);
        sample_parent_cascade_bilinear_raw(hrc_buf, poff, pw, ph, pm_cnt, uv, dir_m * 2u + 1u, r1_rad, r1_beta);
        merged_rad  = near_rad + near_beta * (0.5 * (r0_rad + r1_rad));
        merged_beta = near_beta * (0.5 * (r0_beta + r1_beta));
    }

    LightingHrcRayGpu out_ray;
    out_ray.rad_rgb9e5 = lighting_pack_rgb9e5_gpu(merged_rad);
    out_ray.beta       = merged_beta;
    hrc_buf[out_idx]   = out_ray;
}
