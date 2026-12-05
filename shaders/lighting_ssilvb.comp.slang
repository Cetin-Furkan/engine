// Slang 2026 SSILVB (32-Bit Visibility Bitmask) + HRC C0 Fusion + Temporal + Seamless 12x12 Halo Denoise
// Specialized via constant_id(0) k_spec_pass:
//   0 = Trace (SSILVB + exact 90-deg quadrature HRC C0 + temporal EMA -> gi_curr_bda, 0 bytes SLM!)
//   1 = Denoise (Seamless 12x12 aligned-FP16 SLM cross-bilateral filter: gi_curr_bda -> gbuf_bda + g_gi_out)

#include "lighting_gi_common.slang"

[[vk::constant_id(0)]] const uint k_spec_pass = 0u;

[[vk::binding(0, 0)]]
RWTexture2D<float4> g_gi_out;

[[vk::push_constant]] LightingComputePush pc;

// Pass 1 only (dead-code-eliminated in Pass 0 -> 0 SLM, max EU occupancy!)
// Aligned FP16 half4 tiles eliminate unaligned 6B half3 scatter & shrink SLM from 6.3 KiB -> 4.0 KiB!
groupshared float s_halo_vz[144];
groupshared half4 s_halo_nrm_ao[144]; // xyz = view_nrm, w = ao
groupshared half4 s_halo_bent[144];   // xyz = bent_nrm
groupshared half4 s_halo_irr[144];    // xyz = indirect_irr

float fast_atan2_gpu(float y, float x) {
    float ax = abs(x);
    float ay = abs(y);
    float mx = max(ax, ay);
    if (mx < 1.0e-8) {
        return 0.0;
    }
    float u  = min(ax, ay) * rcp(mx);
    float u2 = u * u;
    float r  = ((-0.0464964749 * u2 + 0.15931422) * u2 - 0.327622764) * (u2 * u) + u;
    if (ay > ax) {
        r = k_gi_half_pi - r;
    }
    if (x < 0.0) {
        r = k_gi_pi - r;
    }
    return y < 0.0 ? -r : r;
}

uint ssilvb_sector_mask_gpu(float a_min, float a_max, float bit_jit) {
    float a0 = clamp(a_min, 0.0, 1.0);
    float a1 = clamp(a_max, 0.0, 1.0);
    if (a1 - a0 <= 1.0e-4) {
        return 0u;
    }
    uint b0 = min(uint(floor(a0 * 32.0 + bit_jit)), 32u);
    uint b1 = min(uint(floor(a1 * 32.0 + bit_jit)), 32u);
    if (b0 >= 32u || b1 <= b0) {
        return 0u;
    }
    uint cnt = b1 - b0;
    if (cnt >= 32u) {
        return 0xFFFFFFFFu;
    }
    return ((1u << cnt) - 1u) << b0;
}

float ssilvb_ign(float2 p) {
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}

float3 ssilvb_noise(uint2 px, uint frame_idx) {
    float  f  = float(frame_idx & 63u);
    float2 q  = float2(px) + float2(f * 5.588238, f * 3.141592);
    float  n1 = ssilvb_ign(q);
    float  n2 = ssilvb_ign(q + float2(17.0, 29.0));
    float  n3 = ssilvb_ign(q + float2(43.0, 11.0));
    return float3(n1, n2, n3);
}

// Exact 90-degree quadrature HRC C0 probe fusion:
// Eliminates 15 of 20 cos/sin/sqrt SFU stalls bit-exactly via (c,s), (-s,c), (-c,-s), (s,-c)!
float3 sample_hrc_c0_irradiance(
    LightingFrameHeader *hdr,
    float2               uv,
    float3               world_nrm,
    float                near_ao,
    bool                 ground_probe)
{
    uint64_t hrc_bda = hdr->hrc_bda;
    uint     cw      = hdr->hrc_w0;
    uint     ch      = hdr->hrc_h0;
    if (hrc_bda == 0ull || cw == 0u || ch == 0u) {
        return float3(0.0);
    }

    LightingHrcRayGpu *hrc_buf = (LightingHrcRayGpu *)hrc_bda;
    float2 tc     = clamp(uv, float2(0.0), float2(1.0)) * float2(float(cw), float(ch)) - float2(0.5);
    int2   center = int2(round(tc));
    float2 df     = tc - float2(center);
    int2   maxc   = int2(int(cw) - 1, int(ch) - 1);
    uint   f15    = hdr->frame_index & 15u;
    float  fp_off = float(f15) * 0.6180339887;
    float  fz_off = float(f15) * 0.3819660113;
    uint   c0_off = hdr->hrc_offset_rays[0];

    float3 irr_accum = float3(0.0);
    float  w_accum   = 0.0;

    static const int2 k_hrc5[5] = {
        int2( 0,  0),
        int2(-1,  0),
        int2( 1,  0),
        int2( 0, -1),
        int2( 0,  1),
    };
    [loop]
    for (int tap = 0; tap < 5; ++tap) {
        int2  d_off = k_hrc5[tap];
        float wx    = max(1.0 - abs(float(d_off.x) - df.x) * 0.65, 0.08);
        float wy    = max(1.0 - abs(float(d_off.y) - df.y) * 0.65, 0.08);
        int2  p     = clamp(center + d_off, int2(0), maxc);
        float wb    = wx * wy * (tap == 0 ? 1.35 : 0.85);
        uint  pbase = c0_off + (uint(p.y) * cw + uint(p.x)) * 4u;

        // Compute base angle phi0 & polar height z ONCE per probe (4 rays share exact 90-deg offsets!)
        uint  px_u   = uint(p.x);
        uint  py_u   = uint(p.y);
        uint  bayer4 = (px_u & 1u) | ((py_u & 1u) << 1u);
        uint  perm   = (bayer4 ^ (bayer4 >> 1u)) + (py_u & 1u);
        float jit_p  = frac(0.25 * (float(perm & 3u) + 0.5) + fp_off);
        float jit_z  = frac(0.50 * float((px_u + py_u) & 1u) + fz_off);
        float phi0   = (0.15 + 0.70 * jit_p) * k_gi_half_pi;
        float u_z    = 0.25 + 0.50 * jit_z;
        float z      = ground_probe ? lerp(0.06, 0.54, u_z) : lerp(-0.38, 0.92, u_z);
        float r_xy   = sqrt(max(1.0 - z * z, 0.0));
        float s0, c0;
        sincos(phi0, s0, c0);

        float dx  = world_nrm.x * r_xy;
        float dy  = world_nrm.y * r_xy;
        float dz  = world_nrm.z * z;
        float d_a = dx * c0 + dy * s0;
        float d_b = -dx * s0 + dy * c0;

        [loop]
        for (uint m = 0u; m < 4u; ++m) {
            float dm    = (m == 0u) ? (dz + d_a)
                        : ((m == 1u) ? (dz + d_b)
                        : ((m == 2u) ? (dz - d_a) : (dz - d_b)));
            float cos_w = clamp(dm * 0.75 + 0.35, 0.0, 1.0);
            if (cos_w <= 1.0e-4) {
                continue;
            }
            LightingHrcRayGpu r = hrc_buf[pbase + m];
            float3 bounce_rad   = lighting_unpack_rgb9e5_gpu(r.rad_rgb9e5);
            float  lum          = dot(bounce_rad, float3(0.2126, 0.7152, 0.0722));
            if (lum > 3.0) {
                bounce_rad *= (3.0 + (lum - 3.0) * rcp(1.0 + (lum - 3.0) * 0.5)) * rcp(lum);
            }
            float w_total = wb * cos_w;
            irr_accum += bounce_rad * w_total;
            w_accum   += w_total;
        }
    }

    float3 hrc_irr = w_accum > 1.0e-4 ? (irr_accum * rcp(w_accum)) : float3(0.0);
    return hrc_irr * lerp(0.68, 1.0, near_ao);
}

void run_seamless_denoise_pass(LightingFrameHeader *hdr, float persp, uint3 tid, uint3 gtid, uint3 gid) {
    uint gi_w = hdr->gi_width;
    uint gi_h = hdr->gi_height;
    uint lidx = gtid.y * 8u + gtid.x;
    LightingGiTexel *src_grid = (LightingGiTexel *)hdr->gi_curr_bda;
    LightingGiTexel *dst_grid = (LightingGiTexel *)hdr->gbuf_bda;

    int2 tile_origin = int2(gid.xy * 8u) - int2(2, 2);
    int2 max_coord   = int2(int(gi_w) - 1, int(gi_h) - 1);

    // Cooperatively load 12x12 padded halo (144 texels across 64 threads -> at most 3 loads/thread)
    for (uint slot = lidx; slot < 144u; slot += 64u) {
        int hy = int(slot / 12u);
        int hx = int(slot - uint(hy) * 12u);
        int2 sc = clamp(tile_origin + int2(hx, hy), int2(0), max_coord);
        LightingGiTexel tex = src_grid[uint(sc.y) * gi_w + uint(sc.x)];
        s_halo_vz[slot] = tex.view_z;
        if (tex.view_z > -1.0e19) {
            float3 nrm  = lighting_unpack_oct_snorm8_gpu(tex.packed_nrm_bent & 0xFFFFu);
            float3 bent = lighting_unpack_oct_snorm8_gpu((tex.packed_nrm_bent >> 16u) & 0xFFFFu);
            float3 irr  = min(lighting_unpack_rgb9e5_gpu(tex.irr_rgb9e5), float3(65000.0));
            float  ao   = float(tex.ao_conf_u16 & 0xFFFFu) * (1.0 / 65535.0);
            s_halo_nrm_ao[slot] = half4(half3(nrm), half(ao));
            s_halo_bent[slot]   = half4(half3(bent), 0.0h);
            s_halo_irr[slot]    = half4(half3(irr),  0.0h);
        } else {
            s_halo_nrm_ao[slot] = half4(0.0h, 0.0h, 1.0h, 1.0h);
            s_halo_bent[slot]   = half4(0.0h, 0.0h, 1.0h, 0.0h);
            s_halo_irr[slot]    = half4(0.0h);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid.x >= gi_w || tid.y >= gi_h) {
        return;
    }

    uint  sflags       = hdr->scene_flags;
    bool  need_bda_dst = (hdr->terrain_dir_bda != 0ull) ||
                         ((sflags & k_lighting_flag_has_gi_tex) == 0u) ||
                         ((sflags & k_lighting_flag_filt_in_gbuf) != 0u);
    float ao_str       = hdr->ao_strength;
    float gi_int       = hdr->gi_intensity;
    uint  out_linear   = tid.y * gi_w + tid.x;
    uint  cslot        = (gtid.y + 2u) * 12u + (gtid.x + 2u);
    float center_vz    = s_halo_vz[cslot];
    if (center_vz <= -1.0e19) {
        if (need_bda_dst) {
            LightingGiTexel sky_out;
            sky_out.view_z          = -1.0e20;
            sky_out.packed_nrm_bent = 0u;
            sky_out.irr_rgb9e5      = 0u;
            sky_out.ao_conf_u16     = 65535u;
            dst_grid[out_linear]    = sky_out;
        }

        // 1-texel silhouette halo dilation into hardware-tiled RGBA16F GI texture so
        // bilinear fetches on object silhouettes never bleed black sky radiance!
        float3 d_irr = float3(0.0);
        float  d_ao  = 0.0;
        float  d_cnt = 0.0;
        static const int2 k_d4[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
        [unroll]
        for (int k = 0; k < 4; ++k) {
            uint ns = uint(int(gtid.y) + 2 + k_d4[k].y) * 12u + uint(int(gtid.x) + 2 + k_d4[k].x);
            if (s_halo_vz[ns] > -1.0e19) {
                d_irr += float3(s_halo_irr[ns].xyz);
                d_ao  += float(s_halo_nrm_ao[ns].w);
                d_cnt += 1.0;
            }
        }
        if (d_cnt > 0.0) {
            float inv_c  = rcp(d_cnt);
            float ao_dil = clamp(lerp(1.0, d_ao * inv_c, ao_str), 0.0, 1.0);
            g_gi_out[tid.xy] = float4((d_irr * inv_c) * gi_int, ao_dil);
        } else {
            g_gi_out[tid.xy] = float4(0.0, 0.0, 0.0, 1.0);
        }
        return;
    }

    float4 cnrm_ao    = float4(s_halo_nrm_ao[cslot]);
    float3 center_nrm = cnrm_ao.xyz;
    float  center_wc  = (persp > 1.0e-7) ? max(1.0 - center_vz * persp, 0.08) : 1.0;
    float  px_world   = center_wc * rcp(max(hdr->zoom, 1.0e-4));
    float  inv_sig_z  = rcp(max(px_world * 15.0, 10.0));
    float  sw_sum     = 1.0;
    float  ao_filt    = cnrm_ao.w;
    float3 irr_filt   = float3(s_halo_irr[cslot].xyz);
    float3 bent_filt  = float3(s_halo_bent[cslot].xyz);

    // 13-tap 5x5 diamond cross-bilateral kernel (same 5x5 radius, compact [loop] -> SIMD16!)
    static const int2  k_d12[12] = {
        int2(-1,  0), int2( 1,  0), int2( 0, -1), int2( 0,  1),
        int2(-1, -1), int2( 1, -1), int2(-1,  1), int2( 1,  1),
        int2(-2,  0), int2( 2,  0), int2( 0, -2), int2( 0,  2),
    };
    static const float k_w12[12] = {
        0.72, 0.72, 0.72, 0.72,
        0.52, 0.52, 0.52, 0.52,
        0.32, 0.32, 0.32, 0.32,
    };

    [loop]
    for (int tap = 0; tap < 12; ++tap) {
        int2  off   = k_d12[tap];
        uint  nslot = uint(int(gtid.y) + 2 + off.y) * 12u + uint(int(gtid.x) + 2 + off.x);
        float nvz   = s_halo_vz[nslot];
        if (nvz <= -1.0e19) {
            continue;
        }
        float4 nn_ao = float4(s_halo_nrm_ao[nslot]);
        float  dz_s  = abs(nvz - center_vz) * inv_sig_z;
        float  wz    = rcp(1.0 + dz_s * dz_s * 0.65);
        float  nd    = saturate(dot(nn_ao.xyz, center_nrm));
        float  wn    = nd * nd * nd;
        float  w     = k_w12[tap] * wz * wn;

        sw_sum    += w;
        ao_filt   += nn_ao.w * w;
        irr_filt  += float3(s_halo_irr[nslot].xyz)  * w;
        bent_filt += float3(s_halo_bent[nslot].xyz) * w;
    }

    float inv_sw = rcp(sw_sum);
    ao_filt      = clamp(ao_filt * inv_sw, 0.0, 1.0);
    irr_filt     = max(irr_filt * inv_sw, float3(0.0));
    float3 bent_out = (dot(bent_filt, bent_filt) > 1.0e-6) ? normalize(bent_filt) : center_nrm;

    if (need_bda_dst) {
        uint nrm_u16  = lighting_pack_oct_snorm8_gpu(center_nrm);
        uint bent_u16 = lighting_pack_oct_snorm8_gpu(bent_out);
        uint ao_u16   = uint(clamp(round(ao_filt * 65535.0), 0.0, 65535.0));
        LightingGiTexel out_gi;
        out_gi.view_z          = center_vz;
        out_gi.packed_nrm_bent = nrm_u16 | (bent_u16 << 16u);
        out_gi.irr_rgb9e5      = lighting_pack_rgb9e5_gpu(irr_filt);
        out_gi.ao_conf_u16     = ao_u16 | (65535u << 16u);
        dst_grid[out_linear]   = out_gi;
    }

    // Hardware-tiled RGBA16F GI output texture (pre-scaled for 1-tap bilinear fetch in SceneHDR!)
    float ao_final = clamp(lerp(1.0, ao_filt, ao_str), 0.0, 1.0);
    g_gi_out[tid.xy] = float4(irr_filt * gi_int, ao_final);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    if (pc.env_bda == 0ull) {
        return;
    }

    LightingFrameHeader *hdr = (LightingFrameHeader *)(pc.env_bda + k_lighting_header_offset);
    LightingShadowBlock *sb  = (LightingShadowBlock *)(pc.env_bda + k_lighting_shadow_offset);
    uint gi_w = hdr->gi_width;
    uint gi_h = hdr->gi_height;
    if (hdr->magic != k_lighting_magic || hdr->gbuf_bda == 0ull || hdr->gi_curr_bda == 0ull ||
        gi_w == 0u || gi_h == 0u) {
        return;
    }

    float persp = sb->persp;
    if (k_spec_pass == 1u) {
        run_seamless_denoise_pass(hdr, persp, tid, gtid, gid);
        return;
    }

    if (tid.x >= gi_w || tid.y >= gi_h) {
        return;
    }

    LightingGbufTexelGpu *gbuf = (LightingGbufTexelGpu *)hdr->gbuf_bda;
    uint out_linear = tid.y * gi_w + tid.x;
    LightingGbufTexelGpu ctex = gbuf[out_linear];
    float center_vz = ctex.view_z;

    if (center_vz <= -1.0e19) {
        LightingGiTexel sky_out;
        sky_out.view_z          = -1.0e20;
        sky_out.packed_nrm_bent = 0u;
        sky_out.irr_rgb9e5      = 0u;
        sky_out.ao_conf_u16     = 65535u;
        ((LightingGiTexel *)hdr->gi_curr_bda)[out_linear] = sky_out;
        return;
    }

    float  full_w      = max(float(hdr->full_width),  1.0);
    float  full_h      = max(float(hdr->full_height), 1.0);
    float  inv_gi_w    = rcp(float(gi_w));
    float  inv_gi_h    = rcp(float(gi_h));
    float  zoom        = max(hdr->zoom, 1.0e-5);
    float  inv_zoom    = rcp(zoom);
    float2 inv_gi_wh   = float2(full_w * inv_gi_w, full_h * inv_gi_h);
    float2 nb_scale    = float2( inv_gi_wh.x * inv_zoom, -inv_gi_wh.y * inv_zoom);
    float2 nb_bias     = float2((0.5 * inv_gi_wh.x - full_w * 0.5) * inv_zoom,
                                (full_h * 0.5 - 0.5 * inv_gi_wh.y) * inv_zoom);

    float  center_wc   = (persp > 1.0e-7) ? max(1.0 - center_vz * persp, 1.0e-4) : 1.0;
    float3 center_vpos = float3((float2(tid.xy) * nb_scale + nb_bias) * center_wc, center_vz);
    float3 center_vnrm = lighting_unpack_oct_snorm16_gpu(ctex.oct_nrm_s16);
    bool   is_gnd_flag = (((ctex.alb_flags >> 24u) & 0x3u) == 3u);

    uint   num_slices  = clamp(hdr->ssilvb_slices, 1u, 8u);
    uint   num_steps   = clamp(hdr->ssilvb_steps,  2u, 16u);
    float  inv_steps   = rcp(float(num_steps));
    float  inv_slices  = k_gi_pi * rcp(float(num_slices));
    float3 jitter      = ssilvb_noise(tid.xy, hdr->frame_index);

    float  gi_scale      = float(gi_w) * rcp(full_w);
    float  max_r_tex     = max(hdr->ssilvb_radius_px * gi_scale, 4.0);
    float  max_r_w       = (hdr->ssilvb_radius_px * inv_zoom) * max(center_wc, 0.08);
    float  max_r_w2_lim  = max_r_w * max_r_w * 2.25;
    float  inv_falloff_r = rcp(max_r_w * 1.35);
    float  thick_w       = max(hdr->thickness_world, 1.0e-3);
    float3 view_v        = (persp > 1.0e-7)
        ? normalize(float3(0.0, 0.0, rcp(persp)) - center_vpos)
        : float3(0.0, 0.0, 1.0);

    float  vis_accum  = 0.0;
    float  vis_weight = 0.0;
    float3 bent_accum = float3(0.0);
    float3 ind_accum  = float3(0.0);

    for (uint s = 0u; s < num_slices; ++s) {
        float  phi = (float(s) + jitter.x) * inv_slices;
        float  ssin, scos;
        sincos(phi, ssin, scos);
        float2 s_step_dir = float2(scos, -ssin);
        float3 slice_v    = float3(scos, ssin, 0.0);

        float3 side_raw = cross(view_v, slice_v);
        float  side_l2  = dot(side_raw, side_raw);
        if (side_l2 < 1.0e-6) {
            continue;
        }
        float3 side_n   = side_raw * rsqrt(side_l2);
        float3 proj_n   = center_vnrm - side_n * dot(center_vnrm, side_n);
        float  proj_l2  = dot(proj_n, proj_n);
        if (proj_l2 < 1.0e-8) {
            continue;
        }
        float  inv_plen = rsqrt(proj_l2);
        float  proj_len = proj_l2 * inv_plen;
        float3 n_dir    = proj_n * inv_plen;
        float3 t_nrm    = cross(side_n, n_dir);

        uint vis_mask = 0u;

        [loop]
        for (int side = -1; side <= 1; side += 2) {
            float2 step_vec = s_step_dir * float(side);
            for (uint st = 1u; st <= num_steps; ++st) {
                float u_step  = (float(st) - 1.0 + jitter.y) * inv_steps;
                float r_tex   = lerp(1.15, max_r_tex, u_step * sqrt(max(u_step, 1.0e-4)));
                int2  s_coord = int2(round(float2(tid.xy) + step_vec * r_tex));
                if (s_coord.x < 0 || s_coord.y < 0 ||
                    s_coord.x >= int(gi_w) || s_coord.y >= int(gi_h)) {
                    break;
                }

                LightingGbufTexelGpu nb = gbuf[uint(s_coord.y) * gi_w + uint(s_coord.x)];
                if (nb.view_z <= -1.0e19) {
                    continue;
                }

                float  nb_wc   = (persp > 1.0e-7) ? max(1.0 - nb.view_z * persp, 1.0e-4) : 1.0;
                float2 nb_vxy  = float2(s_coord) * nb_scale + nb_bias;
                float3 nb_vpos = float3(nb_vxy * nb_wc, nb.view_z);
                float3 delta   = nb_vpos - center_vpos;

                float dist2 = dot(delta, delta);
                if (dist2 < 1.0e-6 || dist2 > max_r_w2_lim) {
                    continue;
                }

                float inv_dist = rsqrt(dist2);
                float dist     = dist2 * inv_dist;
                // Reject coplanar & convex self-occlusion below the surface tangent plane
                if (dot(delta, center_vnrm) <= dist * 0.045) {
                    continue;
                }

                float fn = dot(delta, n_dir);
                if (fn <= 1.0e-5) {
                    continue;
                }

                float  falloff    = saturate(1.0 - dist * inv_falloff_r);
                float  eff_thk    = thick_w * lerp(0.55, 1.45, u_step);
                float3 delta_back = delta - view_v * eff_thk;
                float  ft         = dot(delta, t_nrm);
                float  bn         = dot(delta_back, n_dir);
                float  bt         = dot(delta_back, t_nrm);

                float ang_f = fast_atan2_gpu(ft, fn);
                float ang_b = (bn > 1.0e-5) ? fast_atan2_gpu(bt, bn)
                                            : ((ft >= 0.0) ? k_gi_half_pi : -k_gi_half_pi);
                float a_min = (min(ang_f, ang_b) + k_gi_half_pi) * (1.0 / k_gi_pi);
                float a_max = (max(ang_f, ang_b) + k_gi_half_pi) * (1.0 / k_gi_pi);
                a_max = lerp(a_min, a_max, smoothstep(0.0, 0.25, falloff));

                uint hit_bits       = ssilvb_sector_mask_gpu(a_min, a_max, jitter.z);
                uint newly_occluded = hit_bits & ~vis_mask;
                if (newly_occluded != 0u) {
                    float  sec_w    = float(countbits(newly_occluded)) * (1.0 / 32.0);
                    float3 dir_in   = delta * inv_dist;
                    float3 nb_vnrm  = lighting_unpack_oct_snorm16_gpu(nb.oct_nrm_s16);
                    float3 nb_rad   = lighting_unpack_rgb9e5_gpu(nb.direct_rgb9e5);
                    float  recv_cos = saturate(dot(center_vnrm, dir_in) * 0.85 + 0.15);
                    float  emit_cos = saturate(dot(nb_vnrm, -dir_in) * 0.80 + 0.20);

                    ind_accum += nb_rad * (sec_w * recv_cos * emit_cos * falloff * proj_len);
                    vis_mask  |= hit_bits;
                }
            }
        }

        // 4-band cosine-weighted hemisphere visibility integral over 32 angular sectors
        float occ_cos = float(countbits(vis_mask & 0xF000000Fu)) * 0.00951506
                      + float(countbits(vis_mask & 0x0F0000F0u)) * 0.02709658
                      + float(countbits(vis_mask & 0x00F00F00u)) * 0.04055250
                      + float(countbits(vis_mask & 0x000FF000u)) * 0.04783543;
        float sl_vis   = saturate(1.0 - occ_cos);
        uint  unocc_lo = 16u - countbits(vis_mask & 0x0000FFFFu);
        uint  unocc_hi = 16u - countbits((vis_mask >> 16u) & 0x0000FFFFu);
        float tilt     = (float(unocc_hi) - float(unocc_lo)) * (1.0 / 16.0);

        vis_accum  += sl_vis * proj_len;
        vis_weight += proj_len;
        bent_accum += normalize(center_vnrm + t_nrm * (tilt * 0.72)) * proj_len;
    }

    float  inv_w        = (vis_weight > 1.0e-4) ? rcp(vis_weight) : rcp(float(num_slices));
    float  ao_cur       = (vis_weight > 1.0e-4) ? clamp(vis_accum * inv_w, 0.0, 1.0) : 1.0;
    float3 bent_cur     = dot(bent_accum, bent_accum) > 1.0e-5 ? normalize(bent_accum) : center_vnrm;
    float4 q            = float4(hdr->qx, hdr->qy, hdr->qz, hdr->qw);
    float3 center_wnrm  = normalize(lighting_inv_view_rotate(q, center_vnrm));
    float2 center_uv    = (float2(tid.xy) + float2(0.5)) * float2(inv_gi_w, inv_gi_h);
    bool   ground_probe = (hdr->has_ground != 0u && hdr->terrain_dir_bda == 0ull &&
                           is_gnd_flag && center_wnrm.z > 0.5);
    float3 local_bounce = ind_accum * inv_w * 1.65;
    float3 far_hrc_irr  = sample_hrc_c0_irradiance(hdr, center_uv, center_wnrm, ao_cur, ground_probe);
    float3 irr_cur      = max(local_bounce + far_hrc_irr, float3(0.0));

    // Camera-motion temporal reprojection & confidence-weighted accumulation
    float conf = 1.0 / 16.0;
    if (hdr->history_valid != 0u && hdr->gi_prev_bda != 0ull) {
        float3 center_wpos = float3(hdr->cam_x, hdr->cam_y, hdr->cam_z) + lighting_inv_view_rotate(q, center_vpos);
        float  prev_vz     = 0.0;
        float  prev_persp = sb->prev_persp;
        float2 puv        = lighting_world_to_prev_gi_uv_ptr(hdr, prev_persp, center_wpos, prev_vz);
        if (all(puv >= float2(0.0)) && all(puv <= float2(1.0))) {
            LightingGiTexel *prev_grid = (LightingGiTexel *)hdr->gi_prev_bda;
            float2 ptc   = puv * float2(float(gi_w), float(gi_h)) - float2(0.5);
            int2   pbase = int2(floor(ptc));
            float2 pf    = ptc - float2(pbase);
            int2   pmax  = int2(int(gi_w) - 1, int(gi_h) - 1);

            float4 pq        = float4(hdr->prev_qx, hdr->prev_qy, hdr->prev_qz, hdr->prev_qw);
            float3 exp_pnrm  = normalize(view_rotate(pq, center_wnrm));
            float  prev_wc   = (prev_persp > 1.0e-7) ? max(1.0 - prev_vz * prev_persp, 0.08) : 1.0;
            float  inv_ppx_w = max(hdr->prev_zoom, 1.0e-4) * rcp(prev_wc);
            float  pw_sum    = 0.0;
            float  p_ao      = 0.0;
            float3 p_bent    = float3(0.0);
            float3 p_irr     = float3(0.0);
            float  p_conf    = 0.0;

            [loop]
            for (int dy = 0; dy <= 1; ++dy) {
                [loop]
                for (int dx = 0; dx <= 1; ++dx) {
                    int2 pp = clamp(pbase + int2(dx, dy), int2(0), pmax);
                    LightingGiTexel pt = prev_grid[uint(pp.y) * gi_w + uint(pp.x)];
                    if (pt.view_z <= -1.0e19) {
                        continue;
                    }
                    float3 ptnrm = lighting_unpack_oct_snorm8_gpu(pt.packed_nrm_bent & 0xFFFFu);
                    float  dz_ok = abs(pt.view_z - prev_vz) * inv_ppx_w;
                    float  nd_ok = dot(ptnrm, exp_pnrm);
                    if (dz_ok > 14.0 || nd_ok < 0.78) {
                        continue;
                    }
                    float wb = (dx == 0 ? (1.0 - pf.x) : pf.x) * (dy == 0 ? (1.0 - pf.y) : pf.y);
                    float w  = max(wb, 0.01) * rcp(1.0 + dz_ok * 0.16) * (nd_ok * nd_ok);
                    pw_sum  += w;
                    p_ao    += (float(pt.ao_conf_u16 & 0xFFFFu) * (1.0 / 65535.0)) * w;
                    p_bent  += lighting_unpack_oct_snorm8_gpu((pt.packed_nrm_bent >> 16u) & 0xFFFFu) * w;
                    p_irr   += lighting_unpack_rgb9e5_gpu(pt.irr_rgb9e5) * w;
                    p_conf  += (float((pt.ao_conf_u16 >> 16u) & 0xFFFFu) * (1.0 / 65535.0)) * w;
                }
            }

            if (pw_sum > 1.0e-4) {
                float  inv_pw   = rcp(pw_sum);
                float  hist_ao  = p_ao   * inv_pw;
                float3 pb_avg   = p_bent * inv_pw;
                float3 hist_bv  = center_vnrm;
                if (dot(pb_avg, pb_avg) > 1.0e-6) {
                    float3 hist_bn = normalize(lighting_inv_view_rotate(pq, pb_avg));
                    hist_bv        = normalize(view_rotate(q, hist_bn));
                }
                float3 hist_ir  = p_irr  * inv_pw;
                float  hist_cf  = p_conf * inv_pw;

                conf            = min(hist_cf + (1.0 / 16.0), 1.0);
                float alpha_ao  = lerp(0.30, 0.10, conf);
                float alpha_irr = lerp(0.26, 0.09, conf);

                if (conf > 0.35) {
                    float3 firefly_cap = max(hist_ir * 3.5 + float3(0.45), float3(1.25));
                    irr_cur = min(irr_cur, firefly_cap);
                }

                ao_cur         = lerp(hist_ao, ao_cur, alpha_ao);
                float3 b_blend = lerp(hist_bv, bent_cur, alpha_ao);
                bent_cur       = dot(b_blend, b_blend) > 1.0e-6 ? normalize(b_blend) : center_vnrm;
                irr_cur        = lerp(hist_ir, irr_cur, alpha_irr);
            }
        }
    }

    uint nrm_u16  = lighting_pack_oct_snorm8_gpu(center_vnrm);
    uint bent_u16 = lighting_pack_oct_snorm8_gpu(bent_cur);
    uint ao_u16   = uint(clamp(round(ao_cur * 65535.0), 0.0, 65535.0));
    uint conf_u16 = uint(clamp(round(conf   * 65535.0), 0.0, 65535.0));

    LightingGiTexel out_gi;
    out_gi.view_z          = center_vz;
    out_gi.packed_nrm_bent = nrm_u16 | (bent_u16 << 16u);
    out_gi.irr_rgb9e5      = lighting_pack_rgb9e5_gpu(irr_cur);
    out_gi.ao_conf_u16     = ao_u16 | (conf_u16 << 16u);
    ((LightingGiTexel *)hdr->gi_curr_bda)[out_linear] = out_gi;
}
