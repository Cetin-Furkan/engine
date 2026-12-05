// Joint 2x2 Bilateral SSILVB + Split HRC GI Upsampler, Hardware-Tiled 1-Tap GI Sampler & Hardware PCF Shadows.

// Ultra-fast 1-tap hardware-tiled bilinear RGBA16F GI + VBAO lookup (replaces 4 BDA gathers + 8 oct decodes!)
bool lighting_sample_gi_tex(
    uint64_t   env_bda,
    Sampler2D  gi_tex,
    float2     sv_pos_xy,
    out float  out_ao,
    out float3 out_indirect_rgb)
{
    out_ao           = 1.0;
    out_indirect_rgb = float3(0.0);
    if (env_bda == 0ull) {
        return false;
    }
    LightingFrameHeader *hdr = (LightingFrameHeader *)(env_bda + k_lighting_header_offset);
    if (hdr->magic != k_lighting_magic || hdr->gi_enabled == 0u ||
        (hdr->scene_flags & k_lighting_flag_has_gi_tex) == 0u) {
        return false;
    }
    float2 inv_wh = float2(1.0 / max(float(hdr->full_width),  1.0),
                           1.0 / max(float(hdr->full_height), 1.0));
    float2 uv = clamp(sv_pos_xy * inv_wh, float2(0.0), float2(1.0));
    float4 s  = gi_tex.SampleLevel(uv, 0.0);
    out_indirect_rgb = max(s.rgb, float3(0.0));
    out_ao           = saturate(s.a);
    return true;
}

// Fast 2x2 bilinear BDA GI + AO fetch without bent-normal unpacking (for continuous heightfields/terrain).
bool lighting_sample_gi_fast(
    uint64_t   env_bda,
    float2     sv_pos_xy,
    out float  out_ao,
    out float3 out_indirect_rgb)
{
    out_ao           = 1.0;
    out_indirect_rgb = float3(0.0);
    if (env_bda == 0ull) {
        return false;
    }
    LightingFrameHeader *hdr = (LightingFrameHeader *)(env_bda + k_lighting_header_offset);
    if (hdr->magic != k_lighting_magic || hdr->gi_enabled == 0u) {
        return false;
    }
    uint64_t gi_bda = ((hdr->scene_flags & k_lighting_flag_filt_in_gbuf) != 0u)
                    ? hdr->gbuf_bda
                    : hdr->gi_curr_bda;
    uint gi_w = hdr->gi_width;
    uint gi_h = hdr->gi_height;
    if (gi_bda == 0ull || gi_w == 0u || gi_h == 0u) {
        return false;
    }
    float2 inv_wh = float2(1.0 / max(float(hdr->full_width), 1.0),
                           1.0 / max(float(hdr->full_height), 1.0));
    float2 tc   = clamp(sv_pos_xy * inv_wh, float2(0.0), float2(1.0)) * float2(float(gi_w), float(gi_h)) - float2(0.5);
    int2   base = int2(floor(tc));
    float2 f    = tc - float2(base);
    int2   max_c = int2(int(gi_w) - 1, int(gi_h) - 1);
    LightingGiTexel *grid = (LightingGiTexel *)gi_bda;

    float  w_sum   = 0.0;
    float  ao_sum  = 0.0;
    float3 irr_sum = float3(0.0);

    [unroll]
    for (int dy = 0; dy <= 1; ++dy) {
        [unroll]
        for (int dx = 0; dx <= 1; ++dx) {
            int2 p = clamp(base + int2(dx, dy), int2(0), max_c);
            LightingGiTexel tex = grid[uint(p.y) * gi_w + uint(p.x)];
            if (tex.view_z <= -1.0e19) {
                continue;
            }
            float w = (dx == 0 ? (1.0 - f.x) : f.x) * (dy == 0 ? (1.0 - f.y) : f.y);
            w = max(w, 0.01);
            w_sum   += w;
            ao_sum  += (float(tex.ao_conf_u16 & 0xFFFFu) * (1.0 / 65535.0)) * w;
            irr_sum += lighting_unpack_rgb9e5_gpu(tex.irr_rgb9e5) * w;
        }
    }
    if (w_sum <= 1.0e-5) {
        return false;
    }
    float inv_w      = 1.0 / w_sum;
    out_ao           = clamp(lerp(1.0, ao_sum * inv_w, hdr->ao_strength), 0.0, 1.0);
    out_indirect_rgb = max(irr_sum * inv_w * hdr->gi_intensity, float3(0.0));
    return true;
}

bool lighting_sample_gi(
    uint64_t   env_bda,
    float2     sv_pos_xy,
    float      view_z,
    float3     view_nrm,
    out float  out_ao,
    out float3 out_bent_nrm,
    out float3 out_indirect_rgb)
{
    out_ao           = 1.0;
    out_bent_nrm     = view_nrm;
    out_indirect_rgb = float3(0.0);

    if (env_bda == 0ull) {
        return false;
    }
    LightingFrameHeader *hdr = (LightingFrameHeader *)(env_bda + k_lighting_header_offset);
    if (hdr->magic != k_lighting_magic || hdr->gi_enabled == 0u) {
        return false;
    }
    uint64_t gi_bda = ((hdr->scene_flags & k_lighting_flag_filt_in_gbuf) != 0u)
                    ? hdr->gbuf_bda
                    : hdr->gi_curr_bda;
    uint gi_w = hdr->gi_width;
    uint gi_h = hdr->gi_height;
    if (gi_bda == 0ull || gi_w == 0u || gi_h == 0u) {
        return false;
    }

    LightingShadowBlock *sb = (LightingShadowBlock *)(env_bda + k_lighting_shadow_offset);
    float full_w      = max(float(hdr->full_width),  1.0);
    float full_h      = max(float(hdr->full_height), 1.0);
    float zoom        = hdr->zoom;
    float persp       = sb->persp;
    float ao_strength = hdr->ao_strength;
    float gi_intens   = hdr->gi_intensity;

    float2 uv   = sv_pos_xy / float2(full_w, full_h);
    float2 tc   = clamp(uv, float2(0.0), float2(1.0)) * float2(float(gi_w), float(gi_h)) - float2(0.5);
    int2   base = int2(floor(tc));
    float2 f    = tc - float2(base);

    int2 max_c = int2(int(gi_w) - 1, int(gi_h) - 1);
    LightingGiTexel *grid = (LightingGiTexel *)gi_bda;

    // Perspective-aware world-space depth tolerance + smooth Cauchy/cubic-normal gating:
    // preserves full GI continuity on beveled cube corners & curved rims while rejecting
    // mismatched foreground proxy texels over background floors or hollow cavities.
    float  w_clip      = (persp > 1.0e-7) ? max(1.0 - view_z * persp, 0.08) : 1.0;
    float  px_world    = w_clip / max(zoom, 1.0e-4);
    float  inv_sigma_z = 1.0 / max(px_world * 16.0, 10.0);
    float  w_sum       = 0.0;
    float  best_match  = 0.0;
    float  ao_sum      = 0.0;
    float3 bent_sum    = float3(0.0);
    float3 irr_sum     = float3(0.0);

    // Relaxed fallback accumulator prevents pitch-black bilateral dropouts on concave
    // sculpted geometry (necks, shoulders, vase throats) that sits away from coarse proxies.
    float  fb_w_sum    = 0.0;
    float  fb_ao_sum   = 0.0;
    float3 fb_bent_sum = float3(0.0);
    float3 fb_irr_sum  = float3(0.0);

    [unroll]
    for (int dy = 0; dy <= 1; ++dy) {
        [unroll]
        for (int dx = 0; dx <= 1; ++dx) {
            int2 p = clamp(base + int2(dx, dy), int2(0), max_c);
            LightingGiTexel tex = grid[uint(p.y) * gi_w + uint(p.x)];
            if (tex.view_z <= -1.0e19) {
                continue;
            }
            float  wb    = (dx == 0 ? (1.0 - f.x) : f.x) * (dy == 0 ? (1.0 - f.y) : f.y);
            float3 tnrm  = lighting_unpack_oct_snorm8_gpu(tex.packed_nrm_bent & 0xFFFFu);
            float3 tbent = lighting_unpack_oct_snorm8_gpu((tex.packed_nrm_bent >> 16u) & 0xFFFFu);
            float3 tirr  = lighting_unpack_rgb9e5_gpu(tex.irr_rgb9e5);
            float  tao   = float(tex.ao_conf_u16 & 0xFFFFu) * (1.0 / 65535.0);

            float dz = abs(tex.view_z - view_z) * inv_sigma_z;
            float wz = rcp(1.0 + dz * dz * 0.65);
            float nd = saturate(dot(tnrm, view_nrm));
            float wn = nd * nd * nd;

            // Gentle fallback weight (smooth depth rolloff, wraps across curved normals)
            float fbw = max(wb, 0.05) * rcp(1.0 + dz * 0.14) * (0.22 + 0.78 * nd);
            fb_w_sum    += fbw;
            fb_ao_sum   += tao * fbw;
            fb_bent_sum += tbent * fbw;
            fb_irr_sum  += tirr * fbw;

            float match_w = wz * wn;
            best_match    = max(best_match, match_w);
            if (match_w <= 1.0e-4) {
                continue;
            }

            float w  = max(wb, 0.02) * match_w;
            w_sum    += w;
            ao_sum   += tao * w;
            bent_sum += tbent * w;
            irr_sum  += tirr * w;
        }
    }

    if (fb_w_sum <= 1.0e-5) {
        return false;
    }

    float  inv_fb   = 1.0 / fb_w_sum;
    float  ao_fb    = clamp(lerp(1.0, lerp(0.85, fb_ao_sum * inv_fb, 0.65), ao_strength), 0.0, 1.0);
    float3 irr_fb   = (fb_irr_sum * inv_fb) * gi_intens;
    float3 b_fb_raw = fb_bent_sum * inv_fb;
    float3 bent_fb  = dot(b_fb_raw, b_fb_raw) > 1.0e-6 ? normalize(lerp(view_nrm, normalize(b_fb_raw), 0.45)) : view_nrm;

    if (w_sum > 1.0e-5 && best_match > 0.015) {
        float  conf      = smoothstep(0.015, 0.14, best_match);
        float  inv_w     = 1.0 / w_sum;
        float  ao_est    = clamp(lerp(1.0, ao_sum * inv_w, ao_strength), 0.0, 1.0);
        float3 b_dir     = bent_sum * inv_w;
        float3 bent_est  = dot(b_dir, b_dir) > 1.0e-6 ? normalize(b_dir) : view_nrm;
        float3 irr_est   = (irr_sum * inv_w) * gi_intens;

        out_ao           = lerp(ao_fb, ao_est, conf);
        float3 b_mix     = lerp(bent_fb, bent_est, conf);
        out_bent_nrm     = dot(b_mix, b_mix) > 1.0e-6 ? normalize(b_mix) : view_nrm;
        out_indirect_rgb = lerp(irr_fb, irr_est, conf);
        return true;
    }

    out_ao           = ao_fb;
    out_bent_nrm     = bent_fb;
    out_indirect_rgb = irr_fb;
    return true;
}

// Fast 1-tap hardware PCF lookup for GI compute pass via BDA pointers (zero 512B struct copy)
float lighting_sample_shadow_1tap_bda(
    uint64_t        env_bda,
    Sampler2DShadow shadow_map,
    float3          world_pos,
    float3          world_nrm)
{
    if (env_bda == 0ull) {
        return 1.0;
    }
    LightingShadowBlock *sb = (LightingShadowBlock *)(env_bda + k_lighting_shadow_offset);
    if (sb->shadow_enabled == 0u) {
        return 1.0;
    }
    float ndl = dot(world_nrm, sb->sun_dir);
    if (ndl <= 0.002) {
        return 0.0;
    }
    LightingExtBlock *ext = (LightingExtBlock *)(env_bda + k_lighting_ext_offset);
    if (ext->ext_magic == k_lighting_ext_magic && ext->csm_count > 0u) {
        uint cnt = min(ext->csm_count, 4u);
        for (uint c = 0u; c < cnt; ++c) {
            float  b      = ext->csm_bias[c];
            float3 biased = world_pos + world_nrm * (b * (1.45 - 0.75 * ndl));
            float4 wp     = float4(biased, 1.0);
            uint   r0     = c * 4u;
            float3 suv    = float3(
                dot(ext->csm_vp[r0 + 0u], wp),
                dot(ext->csm_vp[r0 + 1u], wp),
                dot(ext->csm_vp[r0 + 2u], wp));
            float4 uvb = ext->csm_uv_bounds[c];
            if (suv.x > uvb.x && suv.x < uvb.z && suv.y > uvb.y && suv.y < uvb.w &&
                suv.z > 0.0001 && suv.z < 0.9999) {
                return shadow_map.SampleCmpLevelZero(suv.xy, suv.z);
            }
        }
        return 1.0;
    }
    float3 biased = world_pos + world_nrm * (sb->normal_bias * (1.25 - 0.55 * ndl));
    float4 wp     = float4(biased, 1.0);
    float3 suv    = float3(dot(sb->light_vp0, wp), dot(sb->light_vp1, wp), dot(sb->light_vp2, wp));
    if (suv.x <= 0.002 || suv.x >= 0.998 || suv.y <= 0.002 || suv.y >= 0.998 ||
        suv.z <= 0.0001 || suv.z >= 0.9999) {
        return 1.0;
    }
    return shadow_map.SampleCmpLevelZero(suv.xy, suv.z);
}

// Precomputed 5-tap (UMA / far cascade) and 9-tap (Discrete hero cascade) unit Vogel disks
// rotated per-pixel via a single sincos(phi0) -> zero loop trig!
static const float2 k_vogel5[5] = {
    float2( 0.31622777,  0.00000000),
    float2(-0.40406716,  0.37001614),
    float2( 0.06143716, -0.70444322),
    float2( 0.56655537,  0.61588156),
    float2(-0.92973026, -0.18766643),
};

static const float2 k_vogel9[9] = {
    float2( 0.23570226,  0.00000000),
    float2(-0.30117393,  0.27579332),
    float2( 0.04579248, -0.52506008),
    float2( 0.42228456,  0.45905051),
    float2(-0.69297885, -0.13987807),
    float2( 0.59472692, -0.49103067),
    float2(-0.14505337,  0.82406694),
    float2(-0.55675769, -0.71091288),
    float2( 0.96091938,  0.14515810),
};

float lighting_sample_pcf5_quad(
    Sampler2DShadow shadow_map,
    float3          suv,
    float4          uv_bounds,
    float           filter_r,
    float           phi0)
{
    float s, c;
    sincos(phi0, s, c);
    float2 rx = float2(c, -s) * filter_r;
    float2 ry = float2(s,  c) * filter_r;
    float vis = 0.0;
    [loop]
    for (int i = 0; i < 5; ++i) {
        float2 p   = k_vogel5[i];
        float2 off = float2(dot(rx, p), dot(ry, p));
        float2 tc  = clamp(suv.xy + off, uv_bounds.xy, uv_bounds.zw);
        vis += shadow_map.SampleCmpLevelZero(tc, suv.z);
    }
    return vis * 0.2;
}

// 9-tap IGN-rotated Vogel-disk Hardware PCF over a single clamped atlas quadrant
float lighting_sample_pcf_quad(
    Sampler2DShadow shadow_map,
    float3          suv,
    float4          uv_bounds,
    float           filter_r,
    float           phi0)
{
    float s, c;
    sincos(phi0, s, c);
    float2 rx = float2(c, -s) * filter_r;
    float2 ry = float2(s,  c) * filter_r;
    float vis = 0.0;
    [loop]
    for (int i = 0; i < 9; ++i) {
        float2 p   = k_vogel9[i];
        float2 off = float2(dot(rx, p), dot(ry, p));
        float2 tc  = clamp(suv.xy + off, uv_bounds.xy, uv_bounds.zw);
        vis += shadow_map.SampleCmpLevelZero(tc, suv.z);
    }
    return vis * (1.0 / 9.0);
}

// 4-Cascade Stabilized Shadow Atlas sampler via BDA pointers (zero 512B register spill!)
float lighting_sample_shadow_csm_bda(
    uint64_t        env_bda,
    Sampler2DShadow shadow_map,
    float3          world_pos,
    float3          world_nrm,
    float2          sv_pos_xy,
    out uint        out_cascade_idx)
{
    out_cascade_idx = 0u;
    if (env_bda == 0ull) {
        return 1.0;
    }
    LightingShadowBlock *sb = (LightingShadowBlock *)(env_bda + k_lighting_shadow_offset);
    if (sb->shadow_enabled == 0u) {
        return 1.0;
    }
    float ndl = dot(world_nrm, sb->sun_dir);
    if (ndl <= 0.001) {
        return 0.0;
    }

    float ign      = frac(52.9829189 * frac(dot(sv_pos_xy, float2(0.06711056, 0.00583715))));
    float phi0     = ign * 6.28318530718;
    float filter_r = sb->inv_shadow_res * 2.20;

    LightingExtBlock *ext = (LightingExtBlock *)(env_bda + k_lighting_ext_offset);
    if (ext->ext_magic == k_lighting_ext_magic && ext->csm_count > 0u) {
        uint   cnt    = min(ext->csm_count, 4u);
        uint   c_sel  = cnt;
        float3 suv    = float3(0.0);
        float4 uvb    = float4(0.0);
        float  edge_d = 0.0;
        for (uint c = 0u; c < cnt; ++c) {
            float  b      = ext->csm_bias[c];
            float3 biased = world_pos + world_nrm * (b * (1.55 - 0.85 * ndl));
            float4 wp     = float4(biased, 1.0);
            uint   r0     = c * 4u;
            float3 s_try  = float3(
                dot(ext->csm_vp[r0 + 0u], wp),
                dot(ext->csm_vp[r0 + 1u], wp),
                dot(ext->csm_vp[r0 + 2u], wp));
            float4 b_try  = ext->csm_uv_bounds[c];
            float  e_try  = min(min(s_try.x - b_try.x, b_try.z - s_try.x),
                                min(s_try.y - b_try.y, b_try.w - s_try.y));
            if (e_try > 0.0 && s_try.z > 0.0001 && s_try.z < 0.9999) {
                c_sel  = c;
                suv    = s_try;
                uvb    = b_try;
                edge_d = e_try;
                break;
            }
        }
        if (c_sel >= cnt) {
            out_cascade_idx = cnt - 1u;
            return 1.0;
        }
        out_cascade_idx = c_sel;
        float inv_sr     = sb->inv_shadow_res;
        bool  use_hi_pcf = (c_sel == 0u && inv_sr < 0.0004);
        float vis0 = use_hi_pcf
            ? lighting_sample_pcf_quad(shadow_map, suv, uvb, filter_r, phi0)
            : lighting_sample_pcf5_quad(shadow_map, suv, uvb, filter_r, phi0);
        float q_span     = max(uvb.z - uvb.x, 0.01);
        float blend_band = q_span * clamp(ext->csm_blend_frac, 0.04, 0.25);

        if (edge_d < blend_band) {
            if (c_sel + 1u < cnt) {
                uint   c1      = c_sel + 1u;
                float  b1      = ext->csm_bias[c1];
                float3 biased1 = world_pos + world_nrm * (b1 * (1.55 - 0.85 * ndl));
                float4 wp1     = float4(biased1, 1.0);
                uint   r1      = c1 * 4u;
                float3 suv1    = float3(
                    dot(ext->csm_vp[r1 + 0u], wp1),
                    dot(ext->csm_vp[r1 + 1u], wp1),
                    dot(ext->csm_vp[r1 + 2u], wp1));
                float4 uvb1    = ext->csm_uv_bounds[c1];
                if (suv1.x > uvb1.x && suv1.x < uvb1.z && suv1.y > uvb1.y && suv1.y < uvb1.w &&
                    suv1.z > 0.0001 && suv1.z < 0.9999) {
                    float vis1 = lighting_sample_pcf5_quad(shadow_map, suv1, uvb1, filter_r, phi0);
                    float t_bl = smoothstep(0.0, blend_band, edge_d);
                    return lerp(vis1, vis0, t_bl);
                }
            } else {
                float border_fade = smoothstep(0.0, blend_band, edge_d);
                return lerp(1.0, vis0, border_fade);
            }
        }
        return vis0;
    }

    // Legacy single-map fallback
    float3 biased = world_pos + world_nrm * (sb->normal_bias * (1.30 - 0.60 * ndl));
    float4 wp     = float4(biased, 1.0);
    float3 suv    = float3(dot(sb->light_vp0, wp), dot(sb->light_vp1, wp), dot(sb->light_vp2, wp));
    float  edge_d = min(min(suv.x, 1.0 - suv.x), min(suv.y, 1.0 - suv.y));
    if (edge_d <= 0.0 || suv.z <= 0.0001 || suv.z >= 0.9999) {
        return 1.0;
    }
    float vis = lighting_sample_pcf_quad(shadow_map, suv, float4(0.0, 0.0, 1.0, 1.0), filter_r, phi0);
    float border_fade = smoothstep(0.0, 0.04, edge_d);
    return lerp(1.0, vis, border_fade);
}

// Level 2/3 True Blocker-Search PCSS over the 4-Cascade 2x2 Stabilized CSM Atlas:
// Uses zero-VRAM raw depth alias `shadow_depth` (binding 6) for IGN Vogel blocker search
// (with instant return 1.0 early-out on sunlit pixels!) and variable-penumbra hardware PCF!
float lighting_sample_shadow_csm_pcss_bda(
    uint64_t        env_bda,
    Sampler2DShadow shadow_map,
    Sampler2D       shadow_depth,
    float3          world_pos,
    float3          world_nrm,
    float2          sv_pos_xy,
    float           sun_scale,
    bool            is_cinema,
    out uint        out_cascade_idx)
{
    out_cascade_idx = 0u;
    if (env_bda == 0ull) {
        return 1.0;
    }
    LightingShadowBlock *sb = (LightingShadowBlock *)(env_bda + k_lighting_shadow_offset);
    if (sb->shadow_enabled == 0u) {
        return 1.0;
    }
    float ndl = dot(world_nrm, sb->sun_dir);
    if (ndl <= 0.001) {
        return 0.0;
    }

    float ign    = frac(52.9829189 * frac(dot(sv_pos_xy, float2(0.06711056, 0.00583715))));
    float phi0   = ign * 6.28318530718;
    float inv_sr = sb->inv_shadow_res;

    LightingExtBlock *ext = (LightingExtBlock *)(env_bda + k_lighting_ext_offset);
    if (ext->ext_magic == k_lighting_ext_magic && ext->csm_count > 0u) {
        uint   cnt    = min(ext->csm_count, 4u);
        uint   c_sel  = cnt;
        float3 suv    = float3(0.0);
        float4 uvb    = float4(0.0);
        float  edge_d = 0.0;
        for (uint c = 0u; c < cnt; ++c) {
            float  b      = ext->csm_bias[c];
            float3 biased = world_pos + world_nrm * (b * (1.55 - 0.85 * ndl));
            float4 wp     = float4(biased, 1.0);
            uint   r0     = c * 4u;
            float3 s_try  = float3(
                dot(ext->csm_vp[r0 + 0u], wp),
                dot(ext->csm_vp[r0 + 1u], wp),
                dot(ext->csm_vp[r0 + 2u], wp));
            float4 b_try  = ext->csm_uv_bounds[c];
            float  e_try  = min(min(s_try.x - b_try.x, b_try.z - s_try.x),
                                min(s_try.y - b_try.y, b_try.w - s_try.y));
            if (e_try > 0.0 && s_try.z > 0.0001 && s_try.z < 0.9999) {
                c_sel  = c;
                suv    = s_try;
                uvb    = b_try;
                edge_d = e_try;
                break;
            }
        }
        if (c_sel >= cnt) {
            out_cascade_idx = cnt - 1u;
            return 1.0;
        }
        out_cascade_idx = c_sel;

        float q_span = max(uvb.z - uvb.x, 0.01);
        float vis0;
        if (c_sel <= 1u) {
            uint   r0   = c_sel * 4u;
            float3 row0 = ext->csm_vp[r0 + 0u].xyz;
            float3 row1 = ext->csm_vp[r0 + 1u].xyz;
            float3 row2 = ext->csm_vp[r0 + 2u].xyz;
            float  nr0  = dot(world_nrm, row0) * rcp(max(dot(row0, row0), 1.0e-12));
            float  nr1  = dot(world_nrm, row1) * rcp(max(dot(row1, row1), 1.0e-12));
            float  nr2  = dot(world_nrm, row2) * rcp(max(dot(row2, row2), 1.0e-12));
            float  min_d = 0.22 * rsqrt(max(dot(row2, row2), 1.0e-12));
            float  den   = (nr2 < 0.0) ? min(nr2, -min_d) : max(nr2, min_d);
            float  inv_d = -rcp(den);
            float2 dz_duv = float2(nr0 * inv_d, nr1 * inv_d);
            vis0 = shadows_eval_pcss_quad(
                shadow_map, shadow_depth, suv, uvb, dz_duv, inv_sr, phi0, sun_scale, c_sel == 0u, is_cinema);
        } else {
            vis0 = lighting_sample_pcf5_quad(shadow_map, suv, uvb, inv_sr * 2.20, phi0);
        }

        float blend_band = q_span * clamp(ext->csm_blend_frac, 0.04, 0.25);
        if (edge_d < blend_band) {
            if (c_sel + 1u < cnt) {
                uint   c1      = c_sel + 1u;
                float  b1      = ext->csm_bias[c1];
                float3 biased1 = world_pos + world_nrm * (b1 * (1.55 - 0.85 * ndl));
                float4 wp1     = float4(biased1, 1.0);
                uint   r1      = c1 * 4u;
                float3 suv1    = float3(
                    dot(ext->csm_vp[r1 + 0u], wp1),
                    dot(ext->csm_vp[r1 + 1u], wp1),
                    dot(ext->csm_vp[r1 + 2u], wp1));
                float4 uvb1    = ext->csm_uv_bounds[c1];
                if (suv1.x > uvb1.x && suv1.x < uvb1.z && suv1.y > uvb1.y && suv1.y < uvb1.w &&
                    suv1.z > 0.0001 && suv1.z < 0.9999) {
                    float vis1 = lighting_sample_pcf5_quad(shadow_map, suv1, uvb1, inv_sr * 2.20, phi0);
                    float t_bl = smoothstep(0.0, blend_band, edge_d);
                    return lerp(vis1, vis0, t_bl);
                }
            } else {
                float border_fade = smoothstep(0.0, blend_band, edge_d);
                return lerp(1.0, vis0, border_fade);
            }
        }
        return vis0;
    }

    // Compact 1-tap legacy non-CSM fallback (CSM is always active in Tier 2/3)
    float3 biased_s = world_pos + world_nrm * (sb->normal_bias * (1.30 - 0.60 * ndl));
    float4 wp_s     = float4(biased_s, 1.0);
    float3 suv_s    = float3(dot(sb->light_vp0, wp_s), dot(sb->light_vp1, wp_s), dot(sb->light_vp2, wp_s));
    float  edge_s   = min(min(suv_s.x, 1.0 - suv_s.x), min(suv_s.y, 1.0 - suv_s.y));
    if (edge_s <= 0.0 || suv_s.z <= 0.0001 || suv_s.z >= 0.9999) {
        return 1.0;
    }
    float vis_s = shadow_map.SampleCmpLevelZero(suv_s.xy, suv_s.z);
    return lerp(1.0, vis_s, smoothstep(0.0, 0.04, edge_s));
}

// Reconstruct world position and evaluate hardware 4-cascade CSM visibility in one shared helper
void lighting_eval_world_shadow(
    float3          view_nrm,
    float2          sv_pos_xy,
    float           view_z,
    uint64_t        env_bda,
    Sampler2DShadow shadow_map,
    out float3      out_wpos,
    out bool        out_have_wp,
    out float       out_sun_vis,
    out uint        out_cascade_idx)
{
    out_wpos        = float3(0.0);
    out_have_wp     = false;
    out_sun_vis     = 1.0;
    out_cascade_idx = 0u;
    if (env_bda == 0ull) {
        return;
    }
    LightingFrameHeader *hdr = (LightingFrameHeader *)(env_bda + k_lighting_header_offset);
    if (hdr->magic != k_lighting_magic) {
        return;
    }
    LightingShadowBlock *sb = (LightingShadowBlock *)(env_bda + k_lighting_shadow_offset);
    out_wpos    = lighting_sv_to_world_persp_ptr(hdr, sb->persp, sv_pos_xy, view_z);
    out_have_wp = true;
    if (sb->shadow_enabled != 0u) {
        float4 q      = float4(hdr->qx, hdr->qy, hdr->qz, hdr->qw);
        float3 eval_n = normalize(lighting_q_inv_rotate(q, view_nrm));
        out_sun_vis   = lighting_sample_shadow_csm_bda(env_bda, shadow_map, out_wpos, eval_n, sv_pos_xy, out_cascade_idx);
    }
}
