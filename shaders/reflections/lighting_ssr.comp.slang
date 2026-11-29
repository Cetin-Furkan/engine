// Slang 2026 Half-Res Bounded-VNDF Hi-Z Screen-Space Glossy Reflections (SSR)
// + 4-Neighbor BRDF/Bilateral Spatial Reuse + Variance-Clamped Temporal Stabilization.
//
// Pass 0 (pc.pass_mode == 0u):
//   - Reads half-res primary geometry & normals from hdr.gbuf_bda (0 extra G-buffer pass!)
//   - Samples Eto & Tokuyoshi (2024) Bounded Spherical-Cap GGX VNDF reflection rays
//   - Marches hierarchically against hdr.scene_hiz_bda (all real meshes/rigs/soft bodies)
//     fused with hdr.gbuf_bda (studio floor & analytical cubes) + 3-step binary refinement
//   - Samples the 5-mip Karis-weighted prev_hdr pyramid at cone-width-selected mip LOD
//
// Pass 1 (pc.pass_mode == 1u):
//   - Cooperatively loads 10x10 padded SLM halo of raw SSR hits + depth + normals
//   - Performs depth/normal-guided 4-neighbor spatial reuse + 3x3 variance-clamped temporal blend
//   - Outputs crisp RGBA16F (rgb = reflected linear radiance, a = hit confidence) -> binding 5!

#include "lighting_gi_common.slang"
#include "reflections/bounded_vndf.slang"

[[vk::binding(0, 0)]] Sampler2D           g_prev_hdr;
[[vk::binding(1, 0)]] Sampler2D           g_ssr_prev;
[[vk::binding(2, 0)]] Sampler2D           g_ssr_raw_in;
[[vk::binding(3, 0)]] RWTexture2D<float4> g_ssr_out;

struct SsrComputePush {
    uint64_t env_bda;
    uint     pass_mode;     // 0 = Bounded-VNDF Hi-Z trace, 1 = Spatial reuse + temporal stabilize
    uint     max_steps;
    uint     history_valid;
    float    roughness_max;
};

[[vk::push_constant]] SsrComputePush pc;

groupshared LightingFrameHeader s_hdr;
groupshared LightingShadowBlock s_sb;
groupshared LightingHizMipInfo  s_hiz_m0;
groupshared LightingHizMipInfo  s_hiz_m1;
groupshared uint                s_has_hiz;
groupshared uint                s_has_hiz_m1;

// 10x10 padded FP16 SLM halo for Pass 1 spatial reuse & 3x3 temporal variance box (halves SLM!)
groupshared float  s_halo_vz[100];
groupshared half3  s_halo_nrm[100];
groupshared half4  s_halo_ssr[100];

float ssr_ign(float2 p) {
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}

float3 ssr_noise3(uint2 px, uint frame_idx) {
    float  f = float(frame_idx & 63u);
    float2 q = float2(px) + float2(f * 5.588238, f * 3.141592);
    return float3(
        ssr_ign(q),
        ssr_ign(q + float2(19.0, 31.0)),
        ssr_ign(q + float2(47.0, 13.0)));
}

float ssr_unpack_gbuf_roughness(uint alb_flags) {
    uint flag2 = (alb_flags >> 24u) & 0x3u;
    uint r6    = (alb_flags >> 26u) & 0x3Fu;
    if (r6 != 0u) {
        return clamp(float(r6) * (1.0 / 63.0), 0.04, 0.99);
    }
    return (flag2 == 3u) ? 0.44 : 0.24;
}

// Queries closest scene surface view_z at screen UV from BOTH Hi-Z real meshes AND G-buffer (floor/cubes).
float ssr_sample_scene_vz(
    LightingFrameHeader hdr,
    float               persp,
    float2              uv,
    bool                coarse_mip,
    out bool            out_valid)
{
    float best_vz = -1.0e20;
    out_valid     = false;

    if (s_has_hiz != 0u) {
        LightingHizMipInfo mi = (coarse_mip && s_has_hiz_m1 != 0u) ? s_hiz_m1 : s_hiz_m0;
        uint hx = min(uint(uv.x * float(mi.width)),  mi.width  - 1u);
        uint hy = min(uint(uv.y * float(mi.height)), mi.height - 1u);
        float *hiz_f = (float *)(hdr.scene_hiz_bda + 256ull);
        float hd = hiz_f[mi.offset_floats + hy * mi.width + hx];
        if (hd > 1.0e-6) {
            best_vz   = lighting_hiz_depth_to_view_z(hd, persp);
            out_valid = true;
        }
    }

    if (!coarse_mip && hdr.gbuf_bda != 0ull) {
        uint gx = min(uint(uv.x * float(hdr.gi_width)),  hdr.gi_width  - 1u);
        uint gy = min(uint(uv.y * float(hdr.gi_height)), hdr.gi_height - 1u);
        float gvz = ((LightingGbufTexelGpu *)hdr.gbuf_bda)[gy * hdr.gi_width + gx].view_z;
        if (gvz > -1.0e19 && gvz > best_vz) {
            best_vz   = gvz;
            out_valid = true;
        }
    }
    return best_vz;
}

void run_ssr_trace_pass(LightingFrameHeader hdr, LightingShadowBlock sb, uint3 tid) {
    if (tid.x >= hdr.gi_width || tid.y >= hdr.gi_height) {
        return;
    }

    LightingGbufTexelGpu *gbuf = (LightingGbufTexelGpu *)hdr.gbuf_bda;
    LightingGbufTexelGpu  ctex = gbuf[tid.y * hdr.gi_width + tid.x];
    if (ctex.view_z <= -1.0e19) {
        g_ssr_out[tid.xy] = float4(0.0);
        return;
    }

    float surf_rgh = ssr_unpack_gbuf_roughness(ctex.alb_flags);
    float rgh_max  = max(pc.roughness_max, 0.25);
    if (surf_rgh > rgh_max + 0.08) {
        g_ssr_out[tid.xy] = float4(0.0);
        return;
    }

    float2 uv_c      = (float2(tid.xy) + float2(0.5)) / float2(float(hdr.gi_width), float(hdr.gi_height));
    float2 full_px   = uv_c * float2(float(hdr.full_width), float(hdr.full_height));
    float3 center_vp = lighting_pixel_to_view_pos(hdr, sb.persp, full_px, ctex.view_z);
    float3 center_vn = lighting_unpack_oct_snorm16_gpu(ctex.oct_nrm_s16);

    float4 q         = float4(hdr.qx, hdr.qy, hdr.qz, hdr.qw);
    float3 center_wp = lighting_view_to_world(hdr, center_vp);
    float3 center_wn = normalize(lighting_inv_view_rotate(q, center_vn));

    float3 eye_w = (sb.persp > 1.0e-7)
        ? (float3(hdr.cam_x, hdr.cam_y, hdr.cam_z) + lighting_inv_view_rotate(q, float3(0.0, 0.0, 1.0 / sb.persp)))
        : (center_wp + lighting_inv_view_rotate(q, float3(0.0, 0.0, 1000.0)));
    float3 V_w = normalize(eye_w - center_wp);

    // Bounded Spherical-Cap GGX VNDF reflection direction (zero below-horizon wasted rays!)
    float3 noise   = ssr_noise3(tid.xy, hdr.frame_index);
    float  r_trace = clamp(surf_rgh * 0.52, 0.04, 0.30);
    float3 R_w;
    float  ray_pdf = 1.0;
    refl_sample_bounded_vndf(center_wn, V_w, r_trace, noise.xy, R_w, ray_pdf);

    // Camera-facing ray attenuation (rays pointing straight back behind the camera cannot intersect visible surfaces)
    float cam_back_fade = smoothstep(-0.78, -0.18, dot(R_w, -V_w));
    if (cam_back_fade <= 1.0e-3) {
        g_ssr_out[tid.xy] = float4(0.0);
        return;
    }

    float  w_c        = (sb.persp > 1.0e-7) ? max(1.0 - center_vp.z * sb.persp, 0.08) : 1.0;
    float  px_world   = w_c / max(hdr.zoom, 1.0e-4);
    float  start_bias = max(px_world * 3.0, 2.5);
    float  max_ray_w  = clamp(px_world * 540.0, 320.0, 3200.0);
    float  base_thk   = max(px_world * 18.0, 24.0);
    float  eps_z      = max(px_world * 1.4, 1.4);

    float3 ray_org = center_wp + center_wn * max(px_world * 2.2, 1.8);
    uint   steps   = clamp(pc.max_steps, 12u, 40u);
    float  inv_st  = 1.0 / float(steps);

    bool   hit        = false;
    float  t_prev     = start_bias;
    float  t_hit      = 0.0;
    float2 hit_uv     = float2(0.0);
    float3 hit_wpos   = float3(0.0);
    float  hit_thk_f  = 1.0;

    for (uint s = 0u; s < steps; ++s) {
        float  u0  = (float(s) + 0.15 + 0.85 * noise.z) * inv_st;
        // Blend linear + quadratic stepping so contact reflections stay tight while reaching far walls/pillars!
        float  u_d = lerp(u0, u0 * u0, 0.62);
        float  t_c = lerp(start_bias, max_ray_w, u_d);
        float3 wp  = ray_org + R_w * t_c;

        float2 suv;
        float  rvz, rz_ndc;
        if (!lighting_world_to_curr_uv_z(hdr, sb.persp, wp, suv, rvz, rz_ndc)) {
            break;
        }

        // Coarse Hi-Z mip 1 skip when far out in the march & far from any occluder
        bool valid_s = false;
        float surf_vz = ssr_sample_scene_vz(hdr, sb.persp, suv, false, valid_s);
        if (valid_s) {
            float dz  = surf_vz - rvz;
            float thk = base_thk * (1.0 + u_d * 2.4);
            if (dz > eps_z && dz < thk) {
                // 3-iteration binary refinement between [t_prev, t_c] for crisp contact edges!
                hit_uv   = suv;
                float ta = t_prev;
                float tb = t_c;
                [unroll]
                for (int r = 0; r < 3; ++r) {
                    float  tm  = 0.5 * (ta + tb);
                    float3 wm  = ray_org + R_w * tm;
                    float2 muv;
                    float  mvz, mz_ndc;
                    if (lighting_world_to_curr_uv_z(hdr, sb.persp, wm, muv, mvz, mz_ndc)) {
                        bool mv_ok = false;
                        float svz_m = ssr_sample_scene_vz(hdr, sb.persp, muv, false, mv_ok);
                        if (mv_ok && (svz_m - mvz) > eps_z && (svz_m - mvz) < thk * 1.15) {
                            tb     = tm;
                            hit_uv = muv;
                        } else {
                            ta = tm;
                        }
                    } else {
                        ta = tm;
                    }
                }
                t_hit     = tb;
                hit_wpos  = ray_org + R_w * t_hit;
                hit_thk_f = 1.0 - smoothstep(thk * 0.55, thk, dz);
                hit       = true;
                break;
            }
        }
        t_prev = t_c;
    }

    if (!hit) {
        g_ssr_out[tid.xy] = float4(0.0);
        return;
    }

    // Validate hit surface normal so reflection rays never hit back-faces of thin meshes or coplanar self-pedestals
    uint   hgx    = min(uint(hit_uv.x * float(hdr.gi_width)),  hdr.gi_width  - 1u);
    uint   hgy    = min(uint(hit_uv.y * float(hdr.gi_height)), hdr.gi_height - 1u);
    LightingGbufTexelGpu htex = gbuf[hgy * hdr.gi_width + hgx];
    if (htex.view_z > -1.0e19) {
        float3 hit_vn = lighting_unpack_oct_snorm16_gpu(htex.oct_nrm_s16);
        float3 hit_wn = normalize(lighting_inv_view_rotate(q, hit_vn));
        if (dot(R_w, hit_wn) > 0.35) {
            g_ssr_out[tid.xy] = float4(0.0);
            return;
        }
    }

    // Reproject hit point into previous frame's Karis-filtered HDR radiance pyramid!
    float  prev_vz = 0.0;
    float2 puv     = lighting_world_to_prev_gi_uv(hdr, sb.prev_persp, hit_wpos, prev_vz);
    if (any(puv < float2(0.0)) || any(puv > float2(1.0))) {
        g_ssr_out[tid.xy] = float4(0.0);
        return;
    }

    // Reject rays hitting the exact same surface coplanarly right at origin
    float dist_fade = smoothstep(start_bias * 0.9, start_bias * 2.5, t_hit);
    float edge_d    = min(min(puv.x, 1.0 - puv.x), min(puv.y, 1.0 - puv.y));
    float edge_fade = smoothstep(0.0, 0.08, edge_d);
    float ray_fade  = 1.0 - smoothstep(max_ray_w * 0.70, max_ray_w, t_hit);

    // Cone-traced mip LOD selection from travel distance * surface roughness (smooth, firefly-free!)
    float hit_wc  = (sb.prev_persp > 1.0e-7) ? max(1.0 - prev_vz * sb.prev_persp, 0.08) : 1.0;
    float cone_px = (t_hit * surf_rgh * 0.42) * (max(hdr.prev_zoom, 1.0e-4) / hit_wc);
    float mip_lod = clamp(log2(max(cone_px * 0.50, 1.0)), 0.0, 4.0);

    float3 hit_rad = max(g_prev_hdr.SampleLevel(puv, mip_lod).rgb, float3(0.0));
    // Soft highlight rolloff prevents tiny HDR spikes / debug icons from blowing out glossy surfaces
    float  h_lum   = max(hit_rad.r, max(hit_rad.g, hit_rad.b));
    if (h_lum > 4.5) {
        float lc = 4.5 + (h_lum - 4.5) / (1.0 + (h_lum - 4.5) * 0.55);
        hit_rad *= (lc / max(h_lum, 1.0e-5));
    }
    float  conf    = clamp(cam_back_fade * dist_fade * edge_fade * ray_fade * hit_thk_f, 0.0, 1.0);
    g_ssr_out[tid.xy] = float4(hit_rad, conf);
}

void run_ssr_reuse_temporal_pass(LightingFrameHeader hdr, LightingShadowBlock sb, uint3 tid, uint3 gtid, uint3 gid) {
    uint lidx = gtid.y * 8u + gtid.x;
    LightingGbufTexelGpu *gbuf = (LightingGbufTexelGpu *)hdr.gbuf_bda;

    int2 tile_org = int2(gid.xy * 8u) - int2(1, 1);
    int2 max_c    = int2(int(hdr.gi_width) - 1, int(hdr.gi_height) - 1);
    float2 inv_gi = float2(1.0 / max(float(hdr.gi_width), 1.0), 1.0 / max(float(hdr.gi_height), 1.0));

    // Cooperatively load 10x10 padded halo into on-chip FP16 SLM (skips matte/sky raw samples!)
    float rgh_limit = max(pc.roughness_max, 0.25) + 0.08;
    for (uint slot = lidx; slot < 100u; slot += 64u) {
        int hy = int(slot / 10u);
        int hx = int(slot - uint(hy) * 10u);
        int2 sc = clamp(tile_org + int2(hx, hy), int2(0), max_c);
        LightingGbufTexelGpu g = gbuf[uint(sc.y) * hdr.gi_width + uint(sc.x)];
        s_halo_vz[slot] = g.view_z;
        if (g.view_z > -1.0e19) {
            s_halo_nrm[slot] = half3(lighting_unpack_oct_snorm16_gpu(g.oct_nrm_s16));
            if (ssr_unpack_gbuf_roughness(g.alb_flags) <= rgh_limit) {
                float2 suv       = (float2(sc) + float2(0.5)) * inv_gi;
                float4 raw_s     = g_ssr_raw_in.SampleLevel(suv, 0.0);
                s_halo_ssr[slot] = half4(half3(min(raw_s.rgb, float3(65000.0))), half(saturate(raw_s.a)));
            } else {
                s_halo_ssr[slot] = half4(0.0h);
            }
        } else {
            s_halo_nrm[slot] = half3(0.0h, 0.0h, 1.0h);
            s_halo_ssr[slot] = half4(0.0h);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid.x >= hdr.gi_width || tid.y >= hdr.gi_height) {
        return;
    }

    uint  cslot = (gtid.y + 1u) * 10u + (gtid.x + 1u);
    float cvz   = s_halo_vz[cslot];
    if (cvz <= -1.0e19) {
        g_ssr_out[tid.xy] = float4(0.0);
        return;
    }
    LightingGbufTexelGpu cg = gbuf[tid.y * hdr.gi_width + tid.x];
    if (ssr_unpack_gbuf_roughness(cg.alb_flags) > rgh_limit) {
        g_ssr_out[tid.xy] = float4(0.0);
        return;
    }

    float3 cnrm      = float3(s_halo_nrm[cslot]);
    float4 c_ssr     = float4(s_halo_ssr[cslot]);
    float  c_wc      = (sb.persp > 1.0e-7) ? max(1.0 - cvz * sb.persp, 0.08) : 1.0;
    float  px_world  = c_wc / max(hdr.zoom, 1.0e-4);
    float  inv_sig_z = 1.0 / max(px_world * 12.0, 8.0);

    // 4-neighbor BRDF/bilateral spatial reuse + hit-weighted 3x3 moments (zero dark fringe from miss pixels!)
    float  c_hit_w  = c_ssr.a;
    float3 rad_sum  = c_ssr.rgb * (1.25 * c_hit_w);
    float  rad_w    = 1.25 * c_hit_w;
    float  conf_sum = c_ssr.a * 1.25;
    float  conf_w   = 1.25;

    float3 m1 = c_ssr.rgb * c_hit_w;
    float3 m2 = (c_ssr.rgb * c_ssr.rgb) * c_hit_w;
    float  mc = c_hit_w;

    static const int2 k_n8[8] = {
        int2(-1,  0), int2( 1,  0), int2( 0, -1), int2( 0,  1),
        int2(-1, -1), int2( 1, -1), int2(-1,  1), int2( 1,  1),
    };
    [unroll]
    for (int i = 0; i < 8; ++i) {
        uint   ns  = uint(int(gtid.y) + 1 + k_n8[i].y) * 10u + uint(int(gtid.x) + 1 + k_n8[i].x);
        float  nvz = s_halo_vz[ns];
        if (nvz <= -1.0e19) {
            continue;
        }
        float  dz  = abs(nvz - cvz) * inv_sig_z;
        float  wz  = rcp(1.0 + dz * dz * 0.85);
        float  nd  = saturate(dot(float3(s_halo_nrm[ns]), cnrm));
        float  wn  = nd * nd * nd * nd;
        float  bw  = wz * wn * (i < 4 ? 0.85 : 0.45);
        if (bw <= 1.0e-4) {
            continue;
        }

        float4 ns_val = float4(s_halo_ssr[ns]);
        if (i < 4) {
            float rw  = bw * ns_val.a;
            rad_sum  += ns_val.rgb * rw;
            rad_w    += rw;
            conf_sum += ns_val.a * bw;
            conf_w   += bw;
        }
        float hw = ns_val.a;
        m1 += ns_val.rgb * hw;
        m2 += (ns_val.rgb * ns_val.rgb) * hw;
        mc += hw;
    }

    float3 cur_rgb  = (rad_w > 1.0e-4) ? max(rad_sum / rad_w, float3(0.0)) : float3(0.0);
    float  cur_conf = clamp(conf_sum / max(conf_w, 1.0e-4), 0.0, 1.0);

    // Camera-reprojected variance-clamped temporal stabilization
    if (pc.history_valid != 0u) {
        float2 uv_c  = (float2(tid.xy) + float2(0.5)) * inv_gi;
        float2 fpx   = uv_c * float2(float(hdr.full_width), float(hdr.full_height));
        float3 cvp   = lighting_pixel_to_view_pos(hdr, sb.persp, fpx, cvz);
        float3 cwp   = lighting_view_to_world(hdr, cvp);
        float  pvz   = 0.0;
        float2 puv   = lighting_world_to_prev_gi_uv(hdr, sb.prev_persp, cwp, pvz);

        if (all(puv >= float2(0.0)) && all(puv <= float2(1.0))) {
            float4 hist = g_ssr_prev.SampleLevel(puv, 0.0);
            if (mc > 0.05) {
                float3 mean   = m1 / mc;
                float3 var    = max(m2 / mc - mean * mean, float3(0.0));
                float3 sig    = sqrt(var);
                float3 box_lo = max(mean - sig * 1.45, float3(0.0));
                float3 box_hi = mean + sig * 1.45 + float3(0.04);
                float3 clamped_rgb = clamp(hist.rgb, box_lo, box_hi);
                cur_rgb = lerp(clamped_rgb, cur_rgb, 0.18);
            }
            float clamped_conf = clamp(hist.a, max(cur_conf - 0.30, 0.0), min(cur_conf + 0.30, 1.0));
            cur_conf = lerp(clamped_conf, cur_conf, 0.18);
        }
    }

    g_ssr_out[tid.xy] = float4(max(cur_rgb, float3(0.0)), clamp(cur_conf, 0.0, 1.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    if (pc.env_bda == 0ull) {
        return;
    }
    uint lidx = gtid.y * 8u + gtid.x;
    if (lidx == 0u) {
        s_hdr        = ((LightingFrameHeader *)(pc.env_bda + k_lighting_header_offset))[0];
        s_sb         = ((LightingShadowBlock *)(pc.env_bda + k_lighting_shadow_offset))[0];
        s_has_hiz    = 0u;
        s_has_hiz_m1 = 0u;
        if (s_hdr.scene_hiz_bda != 0ull && s_hdr.terrain_dir_bda == 0ull) {
            LightingHizHeader *hh = (LightingHizHeader *)s_hdr.scene_hiz_bda;
            if (hh->mip_count > 0u) {
                LightingHizMipInfo m0 = hh->mips[0];
                if (m0.width > 0u && m0.height > 0u) {
                    s_hiz_m0  = m0;
                    s_has_hiz = 1u;
                }
                if (hh->mip_count > 1u) {
                    LightingHizMipInfo m1 = hh->mips[1];
                    if (m1.width > 0u && m1.height > 0u) {
                        s_hiz_m1     = m1;
                        s_has_hiz_m1 = 1u;
                    }
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    LightingFrameHeader hdr = s_hdr;
    LightingShadowBlock sb  = s_sb;
    if (hdr.magic != k_lighting_magic || hdr.gbuf_bda == 0ull ||
        hdr.gi_width == 0u || hdr.gi_height == 0u || hdr.terrain_dir_bda != 0ull) {
        return;
    }

    if (pc.pass_mode == 0u) {
        run_ssr_trace_pass(hdr, sb, tid);
    } else {
        run_ssr_reuse_temporal_pass(hdr, sb, tid, gtid, gid);
    }
}
