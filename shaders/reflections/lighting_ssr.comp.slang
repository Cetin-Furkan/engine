// Slang 2026 Half-Res Bounded-VNDF Hi-Z Screen-Space Glossy Reflections (SSR)
// + 4-Neighbor BRDF/Bilateral Spatial Reuse + Variance-Clamped Temporal Stabilization.
// Specialized via constant_id(0) k_spec_pass:
//   0 = Trace (View-space raymarch -> zero inner-loop quat rotates, single-load fused gbuf depth, 0 halo SLM!)
//   1 = Reuse+Temporal (Aligned FP16 SLM halo, zero Pass 0 raymarch code -> SIMD16!)

#include "lighting_gi_common.slang"
#include "reflections/bounded_vndf.slang"

[[vk::constant_id(0)]] const uint k_spec_pass = 0u;

[[vk::binding(0, 0)]] Sampler2D           g_prev_hdr;
[[vk::binding(1, 0)]] Sampler2D           g_ssr_prev;
[[vk::binding(2, 0)]] Sampler2D           g_ssr_raw_in;
[[vk::binding(3, 0)]] RWTexture2D<float4> g_ssr_out;

struct SsrComputePush {
    uint64_t env_bda;
    uint     pass_mode;
    uint     max_steps;
    uint     history_valid;
    float    roughness_max;
};

[[vk::push_constant]] SsrComputePush pc;

// Pass 0 tiny Hi-Z metadata (only 40 bytes!)
groupshared LightingHizMipInfo s_hiz_m0;
groupshared LightingHizMipInfo s_hiz_m1;
groupshared uint               s_has_hiz;
groupshared uint               s_has_hiz_m1;
groupshared uint               s_hiz_same_res;

// Pass 1 aligned FP16 SLM halo (dead-code-eliminated in Pass 0 -> 0 bytes halo SLM in Trace!)
groupshared float s_halo_vz[100];
groupshared half4 s_halo_nrm_ok[100]; // xyz = view_nrm, w = 1.0 if glossy else 0.0
groupshared half4 s_halo_ssr[100];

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

// Queries closest scene surface view_z at screen UV.
// Fast path: when Hi-Z Mip 0 matches gi_width x gi_height, gbuf.view_z ALREADY fuses Hi-Z + analytical
// floor/cubes -> 1 single 4-byte scalar load and ZERO depth-to-view_z division!
float ssr_sample_scene_vz(
    uint64_t gbuf_bda,
    uint64_t hiz_bda,
    uint     gi_w,
    uint     gi_h,
    float    persp,
    float2   uv,
    bool     coarse_mip,
    out bool out_valid)
{
    if (coarse_mip) {
        out_valid = false;
        if (s_has_hiz_m1 != 0u) {
            LightingHizMipInfo mi = s_hiz_m1;
            uint hx = min(uint(uv.x * float(mi.width)),  mi.width  - 1u);
            uint hy = min(uint(uv.y * float(mi.height)), mi.height - 1u);
            float *hiz_f = (float *)(hiz_bda + 256ull);
            float hd = hiz_f[mi.offset_floats + hy * mi.width + hx];
            if (hd > 1.0e-6) {
                out_valid = true;
                return lighting_hiz_depth_to_view_z(hd, persp);
            }
        }
        return -1.0e20;
    }

    // Fine step fast path: gbuf_bda already fuses Hi-Z m0 + floor + cubes!
    uint  gx  = min(uint(uv.x * float(gi_w)), gi_w - 1u);
    uint  gy  = min(uint(uv.y * float(gi_h)), gi_h - 1u);
    float gvz = ((float *)gbuf_bda)[(gy * gi_w + gx) * 4u];
    float best_vz = -1.0e20;
    out_valid     = false;
    if (gvz > -1.0e19) {
        best_vz   = gvz;
        out_valid = true;
    }

    // Only read separate Hi-Z m0 if its resolution differs from gi_w x gi_h
    if (s_has_hiz != 0u && s_hiz_same_res == 0u) {
        LightingHizMipInfo mi = s_hiz_m0;
        uint hx = min(uint(uv.x * float(mi.width)),  mi.width  - 1u);
        uint hy = min(uint(uv.y * float(mi.height)), mi.height - 1u);
        float *hiz_f = (float *)(hiz_bda + 256ull);
        float hd = hiz_f[mi.offset_floats + hy * mi.width + hx];
        if (hd > 1.0e-6) {
            float hvz = lighting_hiz_depth_to_view_z(hd, persp);
            if (!out_valid || hvz > best_vz) {
                best_vz   = hvz;
                out_valid = true;
            }
        }
    }
    return best_vz;
}

void run_ssr_trace_pass(LightingFrameHeader *hdr, LightingShadowBlock *sb, uint3 tid) {
    uint gi_w = hdr->gi_width;
    uint gi_h = hdr->gi_height;
    if (tid.x >= gi_w || tid.y >= gi_h) {
        return;
    }

    uint64_t gbuf_bda = hdr->gbuf_bda;
    LightingGbufTexelGpu *gbuf = (LightingGbufTexelGpu *)gbuf_bda;
    LightingGbufTexelGpu  ctex = gbuf[tid.y * gi_w + tid.x];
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

    float  persp     = sb->persp;
    float  zoom      = max(hdr->zoom, 1.0e-5);
    float  full_w    = max(float(hdr->full_width),  1.0);
    float  full_h    = max(float(hdr->full_height), 1.0);
    float2 half_wh   = float2(full_w * 0.5, full_h * 0.5);
    float2 inv_wh    = float2(rcp(full_w), rcp(full_h));

    float2 uv_c      = (float2(tid.xy) + float2(0.5)) / float2(float(gi_w), float(gi_h));
    float2 full_px   = uv_c * float2(full_w, full_h);
    float3 center_vp = lighting_pixel_to_view_pos_ptr(hdr, persp, full_px, ctex.view_z);
    float3 center_vn = lighting_unpack_oct_snorm16_gpu(ctex.oct_nrm_s16);

    // Sample Bounded-VNDF directly in view space (eliminates ALL world<->view quaternion rotations during raymarch!)
    float3 V_v = (persp > 1.0e-7)
        ? normalize(float3(0.0, 0.0, rcp(persp)) - center_vp)
        : float3(0.0, 0.0, 1.0);

    float3 noise   = ssr_noise3(tid.xy, hdr->frame_index);
    float  r_trace = clamp(surf_rgh * 0.52, 0.04, 0.30);
    float3 R_v;
    float  ray_pdf = 1.0;
    refl_sample_bounded_vndf(center_vn, V_v, r_trace, noise.xy, R_v, ray_pdf);

    // Camera-facing ray attenuation (rays pointing straight back behind the camera cannot intersect visible surfaces)
    float cam_back_fade = smoothstep(-0.78, -0.18, dot(R_v, -V_v));
    if (cam_back_fade <= 1.0e-3) {
        g_ssr_out[tid.xy] = float4(0.0);
        return;
    }

    float  w_c        = (persp > 1.0e-7) ? max(1.0 - center_vp.z * persp, 0.08) : 1.0;
    float  px_world   = w_c * rcp(zoom);
    float  start_bias = max(px_world * 3.0, 1.0e-3);
    float  max_ray_w  = max(px_world * 540.0, 1.0);
    float  base_thk   = max(px_world * 18.0, 1.0e-2);
    float  eps_z      = max(px_world * 1.4, 5.0e-4);

    // Pure view-space ray origin & direction: 0 quaternion rotations inside the 39-step march!
    float3   ray_org_v = center_vp + center_vn * max(px_world * 2.2, 8.0e-4);
    uint64_t hiz_bda   = hdr->scene_hiz_bda;
    uint     steps     = clamp(pc.max_steps, 12u, 40u);
    float    inv_st    = rcp(float(steps));

    bool   hit        = false;
    float  t_prev     = start_bias;
    float  t_hit      = 0.0;
    float2 hit_uv     = float2(0.0);
    float  hit_thk_f  = 1.0;

    for (uint s = 0u; s < steps; ++s) {
        float  u0  = (float(s) + 0.15 + 0.85 * noise.z) * inv_st;
        float  u_d = lerp(u0, u0 * u0, 0.62);
        float  t_c = lerp(start_bias, max_ray_w, u_d);
        float3 vp  = ray_org_v + R_v * t_c;

        float2 suv;
        float  rz_ndc;
        if (!lighting_view_to_curr_uv_z_fast(vp, persp, zoom, half_wh, inv_wh, suv, rz_ndc)) {
            break;
        }
        float rvz = vp.z;

        // Coarse Hi-Z mip 1 pre-skip on distant steps
        bool  valid_s = false;
        float surf_vz = -1.0e20;
        if (s >= 6u && s_has_hiz_m1 != 0u) {
            bool  c_ok = false;
            float c_vz = ssr_sample_scene_vz(gbuf_bda, hiz_bda, gi_w, gi_h, persp, suv, true, c_ok);
            if (!c_ok || (c_vz - rvz) > eps_z * 0.5) {
                surf_vz = ssr_sample_scene_vz(gbuf_bda, hiz_bda, gi_w, gi_h, persp, suv, false, valid_s);
            }
        } else {
            surf_vz = ssr_sample_scene_vz(gbuf_bda, hiz_bda, gi_w, gi_h, persp, suv, false, valid_s);
        }

        if (valid_s) {
            float dz  = surf_vz - rvz;
            float thk = base_thk * (1.0 + u_d * 2.4);
            if (dz > eps_z && dz < thk) {
                // 3-iteration binary refinement in view space ([loop] -> compact, SIMD16!)
                hit_uv   = suv;
                float ta = t_prev;
                float tb = t_c;
                [loop]
                for (int r = 0; r < 3; ++r) {
                    float  tm = 0.5 * (ta + tb);
                    float3 vm = ray_org_v + R_v * tm;
                    float2 muv;
                    float  mz_ndc;
                    if (lighting_view_to_curr_uv_z_fast(vm, persp, zoom, half_wh, inv_wh, muv, mz_ndc)) {
                        bool  mv_ok = false;
                        float svz_m = ssr_sample_scene_vz(gbuf_bda, hiz_bda, gi_w, gi_h, persp, muv, false, mv_ok);
                        float mdz   = svz_m - vm.z;
                        if (mv_ok && mdz > eps_z && mdz < thk * 1.15) {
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

    // Validate hit surface normal directly in view space (0 quaternion rotates!)
    uint   hgx    = min(uint(hit_uv.x * float(gi_w)), gi_w - 1u);
    uint   hgy    = min(uint(hit_uv.y * float(gi_h)), gi_h - 1u);
    LightingGbufTexelGpu htex = gbuf[hgy * gi_w + hgx];
    if (htex.view_z > -1.0e19) {
        float3 hit_vn = lighting_unpack_oct_snorm16_gpu(htex.oct_nrm_s16);
        if (dot(R_v, hit_vn) > 0.35) {
            g_ssr_out[tid.xy] = float4(0.0);
            return;
        }
    }

    // Reproject hit point into previous frame's Karis-filtered HDR radiance pyramid!
    float3 hit_wpos   = lighting_view_to_world_ptr(hdr, ray_org_v + R_v * t_hit);
    float  prev_vz    = 0.0;
    float  prev_persp = sb->prev_persp;
    float2 puv        = lighting_world_to_prev_gi_uv_ptr(hdr, prev_persp, hit_wpos, prev_vz);
    if (any(puv < float2(0.0)) || any(puv > float2(1.0))) {
        g_ssr_out[tid.xy] = float4(0.0);
        return;
    }

    float dist_fade = smoothstep(start_bias * 0.9, start_bias * 2.5, t_hit);
    float edge_d    = min(min(puv.x, 1.0 - puv.x), min(puv.y, 1.0 - puv.y));
    float edge_fade = smoothstep(0.0, 0.08, edge_d);
    float ray_fade  = 1.0 - smoothstep(max_ray_w * 0.70, max_ray_w, t_hit);

    float hit_wc  = (prev_persp > 1.0e-7) ? max(1.0 - prev_vz * prev_persp, 0.08) : 1.0;
    float cone_px = (t_hit * surf_rgh * 0.42) * (max(hdr->prev_zoom, 1.0e-4) * rcp(hit_wc));
    float mip_lod = clamp(log2(max(cone_px * 0.50, 1.0)), 0.0, 4.0);

    float3 hit_rad = max(g_prev_hdr.SampleLevel(puv, mip_lod).rgb, float3(0.0));
    float  h_lum   = max(hit_rad.r, max(hit_rad.g, hit_rad.b));
    if (h_lum > 4.5) {
        float lc = 4.5 + (h_lum - 4.5) * rcp(1.0 + (h_lum - 4.5) * 0.55);
        hit_rad *= (lc * rcp(max(h_lum, 1.0e-5)));
    }
    float conf = clamp(cam_back_fade * dist_fade * edge_fade * ray_fade * hit_thk_f, 0.0, 1.0);
    g_ssr_out[tid.xy] = float4(hit_rad, conf);
}

void run_ssr_reuse_temporal_pass(LightingFrameHeader *hdr, LightingShadowBlock *sb, uint3 tid, uint3 gtid, uint3 gid) {
    uint gi_w = hdr->gi_width;
    uint gi_h = hdr->gi_height;
    uint lidx = gtid.y * 8u + gtid.x;
    LightingGbufTexelGpu *gbuf = (LightingGbufTexelGpu *)hdr->gbuf_bda;

    int2   tile_org  = int2(gid.xy * 8u) - int2(1, 1);
    int2   max_c     = int2(int(gi_w) - 1, int(gi_h) - 1);
    float2 inv_gi    = float2(rcp(float(gi_w)), rcp(float(gi_h)));
    float  rgh_limit = max(pc.roughness_max, 0.25) + 0.08;

    // Cooperatively load 10x10 padded halo into aligned FP16 SLM (skips matte/sky raw samples!)
    for (uint slot = lidx; slot < 100u; slot += 64u) {
        int hy = int(slot / 10u);
        int hx = int(slot - uint(hy) * 10u);
        int2 sc = clamp(tile_org + int2(hx, hy), int2(0), max_c);
        LightingGbufTexelGpu g = gbuf[uint(sc.y) * gi_w + uint(sc.x)];
        s_halo_vz[slot] = g.view_z;
        if (g.view_z > -1.0e19) {
            float3 nrm    = lighting_unpack_oct_snorm16_gpu(g.oct_nrm_s16);
            bool   glossy = (ssr_unpack_gbuf_roughness(g.alb_flags) <= rgh_limit);
            s_halo_nrm_ok[slot] = half4(half3(nrm), glossy ? 1.0h : 0.0h);
            if (glossy) {
                float2 suv       = (float2(sc) + float2(0.5)) * inv_gi;
                float4 raw_s     = g_ssr_raw_in.SampleLevel(suv, 0.0);
                s_halo_ssr[slot] = half4(half3(min(raw_s.rgb, float3(65000.0))), half(saturate(raw_s.a)));
            } else {
                s_halo_ssr[slot] = half4(0.0h);
            }
        } else {
            s_halo_nrm_ok[slot] = half4(0.0h, 0.0h, 1.0h, 0.0h);
            s_halo_ssr[slot]    = half4(0.0h);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid.x >= gi_w || tid.y >= gi_h) {
        return;
    }

    uint   cslot  = (gtid.y + 1u) * 10u + (gtid.x + 1u);
    float  cvz    = s_halo_vz[cslot];
    float4 cnrm_w = float4(s_halo_nrm_ok[cslot]);
    if (cvz <= -1.0e19 || cnrm_w.w < 0.5) {
        g_ssr_out[tid.xy] = float4(0.0);
        return;
    }

    float3 cnrm      = cnrm_w.xyz;
    float4 c_ssr     = float4(s_halo_ssr[cslot]);
    float  persp     = sb->persp;
    float  c_wc      = (persp > 1.0e-7) ? max(1.0 - cvz * persp, 0.08) : 1.0;
    float  px_world  = c_wc * rcp(max(hdr->zoom, 1.0e-4));
    float  inv_sig_z = rcp(max(px_world * 12.0, 1.0e-2));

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
    [loop]
    for (int i = 0; i < 8; ++i) {
        uint   ns  = uint(int(gtid.y) + 1 + k_n8[i].y) * 10u + uint(int(gtid.x) + 1 + k_n8[i].x);
        float  nvz = s_halo_vz[ns];
        if (nvz <= -1.0e19) {
            continue;
        }
        float  dz  = abs(nvz - cvz) * inv_sig_z;
        float  wz  = rcp(1.0 + dz * dz * 0.85);
        float  nd  = saturate(dot(float3(s_halo_nrm_ok[ns].xyz), cnrm));
        float  nd2 = nd * nd;
        float  bw  = wz * (nd2 * nd2) * (i < 4 ? 0.85 : 0.45);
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

    float3 cur_rgb  = (rad_w > 1.0e-4) ? max(rad_sum * rcp(rad_w), float3(0.0)) : float3(0.0);
    float  cur_conf = clamp(conf_sum * rcp(max(conf_w, 1.0e-4)), 0.0, 1.0);

    // Camera-reprojected variance-clamped temporal stabilization
    if (pc.history_valid != 0u) {
        float2 uv_c  = (float2(tid.xy) + float2(0.5)) * inv_gi;
        float2 fpx   = uv_c * float2(float(hdr->full_width), float(hdr->full_height));
        float3 cvp   = lighting_pixel_to_view_pos_ptr(hdr, persp, fpx, cvz);
        float3 cwp   = lighting_view_to_world_ptr(hdr, cvp);
        float  pvz   = 0.0;
        float2 puv   = lighting_world_to_prev_gi_uv_ptr(hdr, sb->prev_persp, cwp, pvz);

        if (all(puv >= float2(0.0)) && all(puv <= float2(1.0))) {
            float4 hist = g_ssr_prev.SampleLevel(puv, 0.0);
            if (mc > 0.05) {
                float  inv_mc = rcp(mc);
                float3 mean   = m1 * inv_mc;
                float3 var    = max(m2 * inv_mc - mean * mean, float3(0.0));
                float3 sig    = sqrt(var);
                float3 box_lo = max(mean - sig * 1.45, float3(0.0));
                float3 box_hi = mean + sig * 1.45 + float3(0.04);
                float3 clamped_rgb = clamp(hist.rgb, box_lo, box_hi);
                cur_rgb  = lerp(clamped_rgb, cur_rgb, 0.18);
                float clamped_conf = clamp(hist.a, max(cur_conf - 0.30, 0.0), min(cur_conf + 0.30, 1.0));
                cur_conf = lerp(clamped_conf, cur_conf, 0.18);
            } else {
                cur_rgb  = hist.rgb;
                cur_conf = hist.a * 0.45;
            }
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
    LightingFrameHeader *hdr = (LightingFrameHeader *)(pc.env_bda + k_lighting_header_offset);
    LightingShadowBlock *sb  = (LightingShadowBlock *)(pc.env_bda + k_lighting_shadow_offset);
    if (hdr->magic != k_lighting_magic || hdr->gbuf_bda == 0ull ||
        hdr->gi_width == 0u || hdr->gi_height == 0u || hdr->terrain_dir_bda != 0ull) {
        return;
    }

    if (k_spec_pass == 0u) {
        uint lidx = gtid.y * 8u + gtid.x;
        if (lidx == 0u) {
            s_has_hiz      = 0u;
            s_has_hiz_m1   = 0u;
            s_hiz_same_res = 0u;
            uint64_t hbda  = hdr->scene_hiz_bda;
            if (hbda != 0ull) {
                LightingHizHeader *hh = (LightingHizHeader *)hbda;
                uint mcnt = hh->mip_count;
                if (mcnt > 0u) {
                    LightingHizMipInfo m0 = hh->mips[0];
                    if (m0.width > 0u && m0.height > 0u) {
                        s_hiz_m0       = m0;
                        s_has_hiz      = 1u;
                        s_hiz_same_res = (m0.width == hdr->gi_width && m0.height == hdr->gi_height) ? 1u : 0u;
                    }
                    if (mcnt > 1u) {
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
        run_ssr_trace_pass(hdr, sb, tid);
    } else {
        run_ssr_reuse_temporal_pass(hdr, sb, tid, gtid, gid);
    }
}
