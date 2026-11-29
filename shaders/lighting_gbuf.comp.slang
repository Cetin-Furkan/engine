// Slang 2026 GI Primary Surface & Direct-Radiance G-Buffer Compute Pass
// Uses 8x8 tile-frustum SLM analytical proxy culling + 1-tap hardware shadow map
// + perspective/orthographic primary rays + 1-tap scalar DEM heightfield solver.

#include "lighting_gi_common.slang"

[[vk::binding(1, 0)]]
Sampler2DShadow g_shadow_map;

[[vk::binding(5, 0)]]
Sampler2D g_prev_hdr;

[[vk::push_constant]] LightingComputePush pc;

groupshared LightingFrameHeader s_hdr;
groupshared LightingShadowBlock s_sb;
groupshared LightingHizMipInfo  s_hiz_m0;
groupshared uint                s_has_hiz;
groupshared float               s_hiz_d[100];
groupshared uint                s_tile_proxy_cnt;
groupshared LightingProxyGpu    s_tile_proxies[32];

float3 gbuf_hiz_view_pos(LightingFrameHeader hdr, float persp, int2 gxy, float d_ndc) {
    float2 uv  = (float2(gxy) + float2(0.5)) / float2(float(hdr.gi_width), float(hdr.gi_height));
    float2 fpx = uv * float2(float(hdr.full_width), float(hdr.full_height));
    return lighting_pixel_to_view_pos(hdr, persp, fpx, lighting_hiz_depth_to_view_z(d_ndc, persp));
}

bool ray_terrain_slab(uint64_t terrain_dir_bda,
                      float    elev_base_m,
                      float    vertical_scale,
                      float3   ro,
                      float3   rd,
                      float    max_t,
                      out float out_t0,
                      out float out_t1) {
    float  half_ext = dir_world_half_extent(terrain_dir_bda);
    float2 elev_rng = dir_elev_range_m(terrain_dir_bda);
    float  zmin     = (elev_rng.x - elev_base_m - 64.0) * vertical_scale;
    float  zmax     = (elev_rng.y - elev_base_m + 64.0) * vertical_scale;
    if (!dir_is_v2(terrain_dir_bda)) {
        zmin = min(zmin, -140.0);
        zmax = max(zmax, 1400.0);
    }
    const float3 bmin = float3(-half_ext, -half_ext, zmin);
    const float3 bmax = float3( half_ext,  half_ext, zmax);
    float t0 = 0.01;
    float t1 = max_t;

    [unroll]
    for (int a = 0; a < 3; ++a) {
        if (abs(rd[a]) < 1.0e-7) {
            if (ro[a] < bmin[a] || ro[a] > bmax[a]) {
                out_t0 = 0.0;
                out_t1 = 0.0;
                return false;
            }
        } else {
            float inv_d = 1.0 / rd[a];
            float s0    = (bmin[a] - ro[a]) * inv_d;
            float s1    = (bmax[a] - ro[a]) * inv_d;
            if (s0 > s1) {
                float tmp = s0; s0 = s1; s1 = tmp;
            }
            t0 = max(t0, s0);
            t1 = min(t1, s1);
            if (t0 > t1) {
                out_t0 = 0.0;
                out_t1 = 0.0;
                return false;
            }
        }
    }
    out_t0 = t0;
    out_t1 = t1;
    return true;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    if (pc.env_bda == 0ull) {
        return;
    }

    uint lidx = gtid.y * 8u + gtid.x;
    if (lidx == 0u) {
        s_hdr            = ((LightingFrameHeader *)(pc.env_bda + k_lighting_header_offset))[0];
        s_sb             = ((LightingShadowBlock *)(pc.env_bda + k_lighting_shadow_offset))[0];
        s_tile_proxy_cnt = 0u;
        s_has_hiz        = 0u;
        if (s_hdr.scene_hiz_bda != 0ull && s_hdr.terrain_dir_bda == 0ull) {
            LightingHizHeader *hh = (LightingHizHeader *)s_hdr.scene_hiz_bda;
            if (hh->mip_count > 0u) {
                LightingHizMipInfo m0 = hh->mips[0];
                if (m0.width > 0u && m0.height > 0u) {
                    s_hiz_m0  = m0;
                    s_has_hiz = 1u;
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    LightingFrameHeader hdr = s_hdr;
    LightingShadowBlock sb  = s_sb;
    if (hdr.magic != k_lighting_magic || hdr.gbuf_bda == 0ull ||
        hdr.gi_width == 0u || hdr.gi_height == 0u) {
        return;
    }

    // Cooperatively load 10x10 padded Hi-Z Mip 0 tile into SLM (real triangle depth for all meshes/rigs/soft bodies)
    if (s_has_hiz != 0u) {
        float *hiz_floats = (float *)(hdr.scene_hiz_bda + 256ull);
        LightingHizMipInfo m0 = s_hiz_m0;
        int2 tile_org = int2(gid.xy * 8u) - int2(1, 1);
        int2 gi_max   = int2(int(hdr.gi_width) - 1, int(hdr.gi_height) - 1);
        bool same_res = (m0.width == hdr.gi_width && m0.height == hdr.gi_height);
        for (uint slot = lidx; slot < 100u; slot += 64u) {
            int hy = int(slot / 10u);
            int hx = int(slot - uint(hy) * 10u);
            int2 gc = clamp(tile_org + int2(hx, hy), int2(0), gi_max);
            uint mx = same_res ? uint(gc.x) : min(uint((float(gc.x) + 0.5) * float(m0.width)  / float(hdr.gi_width)),  m0.width  - 1u);
            uint my = same_res ? uint(gc.y) : min(uint((float(gc.y) + 0.5) * float(m0.height) / float(hdr.gi_height)), m0.height - 1u);
            s_hiz_d[slot] = hiz_floats[m0.offset_floats + my * m0.width + mx];
        }
    }

    float4 q     = float4(hdr.qx, hdr.qy, hdr.qz, hdr.qw);
    float3 cam   = float3(hdr.cam_x, hdr.cam_y, hdr.cam_z);
    uint   p_cnt = (hdr.proxies_bda != 0ull) ? min(hdr.proxy_count, 128u) : 0u;

    // Cooperative 8x8 tile-frustum sphere culling into zero-latency on-chip SLM
    if (p_cnt > 0u) {
        float2 scale_px = float2(float(hdr.full_width), float(hdr.full_height)) /
                          float2(float(hdr.gi_width),   float(hdr.gi_height));
        float2 fpx0 = float2(gid.xy * 8u) * scale_px;
        float2 fpx1 = float2(min(gid.xy * 8u + uint2(8u, 8u), uint2(hdr.gi_width, hdr.gi_height))) * scale_px;
        float2 va   = lighting_pixel_to_view_xy(hdr, fpx0);
        float2 vb   = lighting_pixel_to_view_xy(hdr, fpx1);
        float2 vmin = min(va, vb);
        float2 vmax = max(va, vb);

        LightingProxyGpu *proxies = (LightingProxyGpu *)hdr.proxies_bda;
        for (uint base = 0u; base < p_cnt; base += 64u) {
            uint i = base + lidx;
            bool in_tile = false;
            if (i < p_cnt) {
                LightingProxyGpu pr = proxies[i];
                float  r  = proxy_bound_radius(pr);
                float3 vc = view_of(pr.center, q, cam);
                if (sb.persp > 1.0e-7) {
                    float w_far  = 1.0 - (vc.z - r) * sb.persp;
                    float w_near = 1.0 - (vc.z + r) * sb.persp;
                    if (w_far > 0.01) {
                        if (w_near <= 0.08) {
                            in_tile = true;
                        } else {
                            float  w_c     = max(1.0 - vc.z * sb.persp, 0.08);
                            float2 pc_proj = vc.xy / w_c;
                            float2 r_proj  = (float2(r) + abs(pc_proj) * (r * sb.persp)) / w_near;
                            in_tile = (pc_proj.x + r_proj.x >= vmin.x && pc_proj.x - r_proj.x <= vmax.x &&
                                       pc_proj.y + r_proj.y >= vmin.y && pc_proj.y - r_proj.y <= vmax.y);
                        }
                    }
                } else {
                    in_tile = (vc.x + r >= vmin.x && vc.x - r <= vmax.x &&
                               vc.y + r >= vmin.y && vc.y - r <= vmax.y);
                }
                if (in_tile) {
                    uint slot;
                    InterlockedAdd(s_tile_proxy_cnt, 1u, slot);
                    if (slot < 32u) {
                        s_tile_proxies[slot] = pr;
                    }
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid.x >= hdr.gi_width || tid.y >= hdr.gi_height) {
        return;
    }

    bool   hit_any = false;
    float2 uv      = (float2(tid.xy) + float2(0.5)) / float2(float(hdr.gi_width), float(hdr.gi_height));
    float2 full_px = uv * float2(float(hdr.full_width), float(hdr.full_height));

    float3 ro, rd;
    float  best_t;
    lighting_primary_ray(hdr, sb.persp, full_px, ro, rd, best_t);

    bool   hit_hiz         = false;
    bool   best_is_terrain = false;
    float3 best_wnrm       = float3(0.0, 0.0, 1.0);
    float3 best_alb        = float3(0.0);
    float3 best_emi        = float3(0.0);
    float  best_rgh        = 0.24;
    uint   best_flags      = 0u;
    float  hiz_t           = best_t;
    float  px_w_hiz        = 1.0 / max(hdr.zoom, 1.0e-4);

    // 0. True Real-Geometry Screen-Space Hi-Z Depth + Edge-Preserving Normal Reconstruction:
    //    Populates exact triangles for ALL scene meshes, rigged skeletons, deformed soft bodies,
    //    and 100+ object imported glTF/Blender scenes with ZERO 32-proxy limit!
    if (s_has_hiz != 0u) {
        uint cx = gtid.x + 1u;
        uint cy = gtid.y + 1u;
        float d_c = s_hiz_d[cy * 10u + cx];
        if (d_c > 1.0e-6) {
            float3 p_c = gbuf_hiz_view_pos(hdr, sb.persp, int2(tid.xy), d_c);
            float  d_l = s_hiz_d[cy * 10u + (cx - 1u)];
            float  d_r = s_hiz_d[cy * 10u + (cx + 1u)];
            float  d_u = s_hiz_d[(cy - 1u) * 10u + cx];
            float  d_d = s_hiz_d[(cy + 1u) * 10u + cx];

            float  w_c    = (sb.persp > 1.0e-7) ? max(1.0 - p_c.z * sb.persp, 0.08) : 1.0;
            float  step_w = (float(hdr.full_width) / max(float(hdr.gi_width), 1.0)) * w_c / max(hdr.zoom, 1.0e-4);
            px_w_hiz      = step_w * 0.5;
            float  edge_z = step_w * 3.0;

            float3 dpdx = float3(step_w, 0.0, 0.0);
            bool   ok_l = (d_l > 1.0e-6);
            bool   ok_r = (d_r > 1.0e-6);
            if (ok_l && ok_r) {
                float3 p_l = gbuf_hiz_view_pos(hdr, sb.persp, int2(tid.xy) + int2(-1, 0), d_l);
                float3 p_r = gbuf_hiz_view_pos(hdr, sb.persp, int2(tid.xy) + int2( 1, 0), d_r);
                float3 dl  = p_c - p_l;
                float3 dr  = p_r - p_c;
                if (abs(dl.z) < edge_z && abs(dr.z) < edge_z) {
                    dpdx = 0.5 * (p_r - p_l);
                } else {
                    dpdx = (abs(dr.z) < abs(dl.z)) ? dr : dl;
                }
            } else if (ok_r) {
                dpdx = gbuf_hiz_view_pos(hdr, sb.persp, int2(tid.xy) + int2(1, 0), d_r) - p_c;
            } else if (ok_l) {
                dpdx = p_c - gbuf_hiz_view_pos(hdr, sb.persp, int2(tid.xy) + int2(-1, 0), d_l);
            }

            // Screen +Y is downward while view +Y is upward: P_u (y-1) - P_c points +Y in view space
            float3 dpdy = float3(0.0, step_w, 0.0);
            bool   ok_u = (d_u > 1.0e-6);
            bool   ok_d = (d_d > 1.0e-6);
            if (ok_u && ok_d) {
                float3 p_u = gbuf_hiz_view_pos(hdr, sb.persp, int2(tid.xy) + int2(0, -1), d_u);
                float3 p_d = gbuf_hiz_view_pos(hdr, sb.persp, int2(tid.xy) + int2(0,  1), d_d);
                float3 du  = p_u - p_c;
                float3 dd  = p_c - p_d;
                if (abs(du.z) < edge_z && abs(dd.z) < edge_z) {
                    dpdy = 0.5 * (p_u - p_d);
                } else {
                    dpdy = (abs(du.z) < abs(dd.z)) ? du : dd;
                }
            } else if (ok_u) {
                dpdy = gbuf_hiz_view_pos(hdr, sb.persp, int2(tid.xy) + int2(0, -1), d_u) - p_c;
            } else if (ok_d) {
                dpdy = p_c - gbuf_hiz_view_pos(hdr, sb.persp, int2(tid.xy) + int2(0, 1), d_d);
            }

            float3 vn = cross(dpdx, dpdy);
            float  nl = dot(vn, vn);
            float3 to_eye = (sb.persp > 1.0e-7)
                          ? normalize(float3(0.0, 0.0, 1.0 / sb.persp) - p_c)
                          : float3(0.0, 0.0, 1.0);
            vn = (nl > 1.0e-10) ? (vn * rsqrt(nl)) : to_eye;
            if (dot(vn, to_eye) < 0.0) {
                vn = -vn;
            }

            float3 wp_hiz = lighting_view_to_world(hdr, p_c);
            float  th     = dot(wp_hiz - ro, rd);
            if (th > 0.05 && th < best_t) {
                best_t     = th;
                hiz_t      = th;
                best_wnrm  = normalize(lighting_inv_view_rotate(q, vn));
                best_alb   = float3(0.46, 0.46, 0.46);
                best_emi   = float3(0.0);
                best_flags = 1u;
                hit_any    = true;
                hit_hiz    = true;
            }
        }
    }

    // 1. Evaluate tile-culled SLM analytical proxies:
    //    - When Hi-Z is active: SCENE proxies supply exact albedo/emissive for matching Hi-Z hits
    //      (zero coarse-proxy silhouette bulges on floor/sky!), while non-SCENE proxies (cube.c)
    //      compete normally in depth.
    //    - When Hi-Z is inactive: all proxies provide analytical primary depth & normals.
    uint  tile_cnt         = s_tile_proxy_cnt;
    float best_mat_dt      = max(px_w_hiz * 60.0, 75.0);
    float proxy_search_max = hit_hiz ? (hiz_t + best_mat_dt) : best_t;
    if (tile_cnt > 0u && tile_cnt <= 32u) {
        for (uint i = 0u; i < tile_cnt; ++i) {
            LightingProxyGpu pr = s_tile_proxies[i];
            bool is_scene_pr = (s_has_hiz != 0u) && ((proxy_flags(pr) & k_lighting_proxy_flag_scene) != 0u);
            if (is_scene_pr && !hit_hiz) {
                continue;
            }
            float  t_hit = 0.0;
            float3 wnrm  = float3(0.0);
            float  t_lim = is_scene_pr ? proxy_search_max : best_t;
            if (lighting_ray_proxy_gpu(ro, rd, 0.05, t_lim, pr, t_hit, wnrm)) {
                if (is_scene_pr) {
                    float dt = abs(t_hit - hiz_t);
                    if (dt < best_mat_dt) {
                        best_mat_dt = dt;
                        best_alb    = proxy_albedo(pr);
                        best_emi    = proxy_emissive(pr);
                        best_rgh    = clamp(pr.roughness, 0.05, 0.98);
                    }
                } else {
                    best_t          = t_hit;
                    best_wnrm       = wnrm;
                    best_alb        = proxy_albedo(pr);
                    best_emi        = proxy_emissive(pr);
                    best_rgh        = clamp(pr.roughness, 0.05, 0.98);
                    best_is_terrain = false;
                    best_flags      = 1u;
                    hit_any         = true;
                    hit_hiz         = false;
                }
            }
        }
    } else if (tile_cnt > 32u) {
        LightingProxyGpu *proxies = (LightingProxyGpu *)hdr.proxies_bda;
        for (uint i = 0u; i < p_cnt; ++i) {
            LightingProxyGpu pr = proxies[i];
            bool is_scene_pr = (s_has_hiz != 0u) && ((proxy_flags(pr) & k_lighting_proxy_flag_scene) != 0u);
            if (is_scene_pr && !hit_hiz) {
                continue;
            }
            float  t_hit = 0.0;
            float3 wnrm  = float3(0.0);
            float  t_lim = is_scene_pr ? proxy_search_max : best_t;
            if (lighting_ray_proxy_gpu(ro, rd, 0.05, t_lim, pr, t_hit, wnrm)) {
                if (is_scene_pr) {
                    float dt = abs(t_hit - hiz_t);
                    if (dt < best_mat_dt) {
                        best_mat_dt = dt;
                        best_alb    = proxy_albedo(pr);
                        best_emi    = proxy_emissive(pr);
                        best_rgh    = clamp(pr.roughness, 0.05, 0.98);
                    }
                } else {
                    best_t          = t_hit;
                    best_wnrm       = wnrm;
                    best_alb        = proxy_albedo(pr);
                    best_emi        = proxy_emissive(pr);
                    best_rgh        = clamp(pr.roughness, 0.05, 0.98);
                    best_is_terrain = false;
                    best_flags      = 1u;
                    hit_any         = true;
                    hit_hiz         = false;
                }
            }
        }
    }

    // 2. SSD-streamed .epack DEM heightfield (1-tap scalar search + secant-refined bisection + 1 full hit decode)
    if (hdr.terrain_dir_bda != 0ull) {
        float t0 = 0.0, t1 = 0.0;
        if (ray_terrain_slab(hdr.terrain_dir_bda, hdr.elev_base_m, hdr.vertical_scale,
                             ro, rd, best_t, t0, t1)) {
            uint  steps     = hdr.oracle_mode != 0u ? 20u : 14u;
            float dt        = (t1 - t0) / float(steps);
            float t_prev    = t0;
            float h_prev    = 0.0;
            bool  have_prev = false;
            bool  bracketed = false;
            float t_hi      = t1;
            float h_hi      = 0.0;

            for (uint s = 0u; s <= steps; ++s) {
                float  tc = t0 + dt * float(s);
                float3 wp = ro + rd * tc;
                float  dz = 0.0;
                if (lighting_sample_terrain_height_fast(
                        hdr.terrain_dir_bda, hdr.elev_base_m, hdr.vertical_scale, wp.xy, 3, dz)) {
                    float diff = wp.z - dz;
                    if (diff <= 0.0) {
                        t_hi      = tc;
                        h_hi      = diff;
                        bracketed = true;
                        break;
                    }
                    t_prev    = tc;
                    h_prev    = diff;
                    have_prev = true;
                }
            }

            if (bracketed) {
                float ta = have_prev ? t_prev : t0;
                float tb = t_hi;
                float ha = have_prev ? h_prev : 0.0;
                float hb = h_hi;
                if (have_prev) {
                    [unroll]
                    for (int r = 0; r < 4; ++r) {
                        float  tm = 0.5 * (ta + tb);
                        float3 wp = ro + rd * tm;
                        float  dz = 0.0;
                        if (lighting_sample_terrain_height_fast(
                                hdr.terrain_dir_bda, hdr.elev_base_m, hdr.vertical_scale, wp.xy, 4, dz)) {
                            float dm = wp.z - dz;
                            if (dm <= 0.0) {
                                tb = tm;
                                hb = dm;
                            } else {
                                ta = tm;
                                ha = dm;
                            }
                        } else {
                            ta = tm;
                        }
                    }
                }
                float  frac_t  = (ha > 0.0 && hb < 0.0) ? clamp(ha / max(ha - hb, 1.0e-4), 0.0, 1.0) : 0.5;
                float  t_final = lerp(ta, tb, frac_t);
                float3 wp_hit  = ro + rd * t_final;
                float  dz_hit  = 0.0;
                float3 dn_hit  = float3(0.0, 0.0, 1.0);
                float3 da_hit  = float3(0.35, 0.38, 0.30);
                if (t_final < best_t &&
                    lighting_sample_terrain_dem(hdr, wp_hit.xy, 4, dz_hit, dn_hit, da_hit)) {
                    best_t          = t_final;
                    best_wnrm       = dn_hit;
                    best_alb        = da_hit;
                    best_emi        = float3(0.0);
                    best_is_terrain = true;
                    best_flags      = 2u;
                    hit_any         = true;
                }
            }
        }
    }

    // 3. True 3D World-Space Ground Plane z = hdr.ground_z
    if (hdr.has_ground != 0u && rd.z < -0.004) {
        float tg = (hdr.ground_z - ro.z) / rd.z;
        if (tg > 0.05 && tg < best_t - 0.05) {
            float3 gwp = ro + rd * tg;
            float  gd  = length(gwp.xy - cam.xy);
            if (gd < 8500.0) {
                best_t          = tg;
                best_wnrm       = float3(0.0, 0.0, 1.0);
                    best_alb        = float3(hdr.ground_r, hdr.ground_g, hdr.ground_b);
                    best_emi        = float3(0.0);
                    best_rgh        = 0.42;
                    best_is_terrain = false;
                    best_flags      = 3u;
                    hit_any         = true;
            }
        }
    }

    LightingGbufTexelGpu out_tex;
    if (hit_any) {
        float3 world_pos = ro + rd * best_t;
        float3 vpos      = view_of(world_pos, q, cam);
        float3 view_nrm  = normalize(view_rotate(q, best_wnrm));
        float  sun_vis   = best_is_terrain
                         ? 1.0
                         : lighting_sample_shadow_1tap_bda(pc.env_bda, g_shadow_map, world_pos, best_wnrm);
        float3 rad       = lighting_eval_direct_radiance_fast(
            hdr, sb, world_pos, best_wnrm, best_alb, best_emi, sun_vis, best_is_terrain);

        // Tier 2/3 Infinite Multi-Bounce GI + Dynamic Local-Light Radiance Feedback via prev_hdr!
        // Reprojects world_pos into previous frame's Karis-filtered HDR mip 1 so dynamic point/spot lights,
        // glowing combat effects, and 2nd/3rd/4th sun bounces automatically inject into SSILVB + HRC GI!
        if (!best_is_terrain && (hdr.scene_flags & k_lighting_flag_has_prev_hdr) != 0u) {
            float  prev_vz = 0.0;
            float2 puv     = lighting_world_to_prev_gi_uv(hdr, sb.prev_persp, world_pos, prev_vz);
            if (all(puv >= float2(0.01)) && all(puv <= float2(0.99))) {
                bool depth_ok = true;
                if (hdr.history_valid != 0u && hdr.gi_prev_bda != 0ull) {
                    uint px = min(uint(puv.x * float(hdr.gi_width)),  hdr.gi_width  - 1u);
                    uint py = min(uint(puv.y * float(hdr.gi_height)), hdr.gi_height - 1u);
                    LightingGiTexel ptex = ((LightingGiTexel *)hdr.gi_prev_bda)[py * hdr.gi_width + px];
                    float prev_wc   = (sb.prev_persp > 1.0e-7) ? max(1.0 - prev_vz * sb.prev_persp, 0.08) : 1.0;
                    float inv_ppx_w = max(hdr.prev_zoom, 1.0e-4) / prev_wc;
                    depth_ok = (ptex.view_z > -1.0e19 && abs(ptex.view_z - prev_vz) * inv_ppx_w < 16.0);
                }
                if (depth_ok) {
                    float3 prev_rad = max(g_prev_hdr.SampleLevel(puv, 1.0).rgb, float3(0.0));
                    if ((hdr.scene_flags & k_lighting_flag_wide_gamut) != 0u) {
                        prev_rad = brdf_rec2020_to_rec709(prev_rad);
                    }
                    // Strictly contractive, albedo-modulated excess feedback:
                    // injects dynamic local lights & 2nd/3rd/inf bounces without double-counting
                    // direct Sun light or ever diverging (loop gain strictly < 0.75)!
                    float3 extra_rad = max(prev_rad - rad, float3(0.0));
                    float3 bounce_in = min(extra_rad, float3(4.5)) * (best_alb * 0.42);
                    rad += bounce_in;
                }
            }
        }

        uint rgh6         = clamp(uint(round(clamp(best_rgh, 0.04, 0.99) * 63.0)), 1u, 63u);
        uint packed_flags = (best_flags & 0x3u) | (rgh6 << 2u);

        out_tex.view_z        = vpos.z;
        out_tex.oct_nrm_s16   = lighting_pack_oct_snorm16_gpu(view_nrm);
        out_tex.direct_rgb9e5 = lighting_pack_rgb9e5_gpu(rad);
        out_tex.alb_flags     = lighting_pack_rgba8_gpu(best_alb, packed_flags);
    } else {
        out_tex.view_z        = -1.0e20;
        out_tex.oct_nrm_s16   = 0u;
        out_tex.direct_rgb9e5 = 0u;
        out_tex.alb_flags     = 0u;
    }

    ((LightingGbufTexelGpu *)hdr.gbuf_bda)[tid.y * hdr.gi_width + tid.x] = out_tex;
}
