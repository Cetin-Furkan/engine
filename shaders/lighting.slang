// Shared Slang 2026 Physically-Based Direct + 4-Cascade CSM + Compute IBL + Tiled Multi-Light + GI Module.
// Composed from:
//   - lighting_types.slang     : Constants, BDA structs, interfaces, packing & camera transforms
//   - lighting_sky.slang       : Physical Rayleigh+Mie sky, octahedral env codec, L2 SH9 & Fdez-Aguera IBL
//   - lighting_proxy.slang     : Analytical OBB/Ellipsoid ray proxies & studio sky dome
//   - lighting_gi_shadow.slang : Joint bilateral SSILVB/HRC GI upsampler & 4-Cascade CSM Vogel PCF
//   - lighting.slang (here)    : Cook-Torrance Metallic-Roughness BRDF, Tiled 128b Multi-Light & Debug Views

#include "lighting_types.slang"
#include "lighting_sky.slang"
#include "lighting_proxy.slang"
#include "lighting_gi_shadow.slang"

// Cook-Torrance GGX Normal Distribution Function
float lighting_d_ggx(float ndh, float a2) {
    float d = (ndh * ndh) * (a2 - 1.0) + 1.0;
    return a2 / max(k_lighting_pi * d * d, 1.0e-5);
}

// Heitz Height-Correlated Smith GGX Visibility Function
float lighting_v_smith_ggx_correlated(float ndv, float ndl, float a2) {
    float gv = ndl * sqrt(ndv * ndv * (1.0 - a2) + a2);
    float gl = ndv * sqrt(ndl * ndl * (1.0 - a2) + a2);
    return 0.5 / max(gv + gl, 1.0e-5);
}

// Burley / Heitz Anisotropic GGX Normal Distribution Function (exact isotropic limit at == ab)
float lighting_d_ggx_aniso(float ndh, float tdh, float bdh, float at, float ab) {
    float  a2 = at * ab;
    float3 v  = float3(ab * tdh, at * bdh, a2 * ndh);
    float  v2 = dot(v, v);
    float  w2 = a2 / max(v2, 1.0e-7);
    return a2 * w2 * w2 * k_lighting_inv_pi;
}

// Heitz Height-Correlated Anisotropic Smith GGX Visibility Function
float lighting_v_smith_ggx_aniso(float ndv, float ndl, float tdv, float bdv,
                                 float tdl, float bdl, float at, float ab) {
    float lv = ndl * length(float3(at * tdv, ab * bdv, ndv));
    float ll = ndv * length(float3(at * tdl, ab * bdl, ndl));
    return 0.5 / max(lv + ll, 1.0e-5);
}

// Orthonormal world tangent frame (T, B) rotated by aniso_rot in the surface tangent plane
void lighting_build_aniso_frame(float3 N, float3 T_in, float bitan_sign, bool has_tan,
                                float aniso_rot, out float3 out_T, out float3 out_B) {
    float3 T0;
    if (has_tan && dot(T_in, T_in) > 1.0e-6) {
        float3 proj = T_in - N * dot(N, T_in);
        float  l2   = dot(proj, proj);
        T0 = l2 > 1.0e-6 ? (proj * rsqrt(l2)) : normalize(cross(abs(N.z) < 0.99 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0), N));
    } else {
        float3 up = abs(N.z) < 0.99 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
        T0 = normalize(cross(up, N));
    }
    float3 B0 = normalize(cross(N, T0)) * (bitan_sign < 0.0 ? -1.0 : 1.0);
    if (abs(aniso_rot) > 1.0e-4) {
        float ca = cos(aniso_rot);
        float sa = sin(aniso_rot);
        out_T = normalize(T0 * ca + B0 * sa);
        out_B = normalize(-T0 * sa + B0 * ca);
    } else {
        out_T = T0;
        out_B = B0;
    }
}

// Pre-Integrated Wrap + Chromatic Terminator + Backlit Subsurface Transmittance (Skin / Jade / Marble / Wax)
float3 lighting_eval_sss_lobe(float3 N, float3 V, float3 L, float raw_ndl, float ndl,
                              float3 diff_alb, float3 sss_color, float sss_str,
                              float3 light_col, float vis_fwd, float vis_back) {
    if (sss_str <= 1.0e-4) {
        return float3(0.0);
    }
    float  wrap     = 0.55 * sss_str;
    float  wrap_ndl = saturate((raw_ndl + wrap) / ((1.0 + wrap) * (1.0 + wrap)));
    float  sss_wrap = max(wrap_ndl - ndl, 0.0);
    float  term_bl  = pow(saturate(1.0 - abs(raw_ndl - 0.04) * 1.15), 2.0) * 0.42;
    float3 back_h   = normalize(L + N * 0.42);
    float  back_t   = pow(saturate(dot(V, -back_h)), 2.8) * (0.45 + 0.55 * saturate(-raw_ndl * 0.5 + 0.5));
    float  energy   = (sss_wrap * 1.35 + term_bl) * vis_fwd + back_t * (0.95 * vis_back);
    return diff_alb * sss_color * light_col * (k_lighting_inv_pi * sss_str * energy);
}

float3 lighting_fresnel_schlick(float cos_theta, float3 f0) {
    float t  = 1.0 - clamp(cos_theta, 0.0, 1.0);
    float t2 = t * t;
    return f0 + (float3(1.0) - f0) * (t2 * t2 * t);
}

// Hash-based vivid diagnostic palette for meshlet / entity cluster visualization (returns linear RGB)
float3 lighting_debug_cluster_color(uint id) {
    uint h = id * 0x9E3779B1u;
    h ^= h >> 16u;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13u;
    float hue   = float(h & 0xFFFFu) * (1.0 / 65536.0);
    float sat   = 0.62 + 0.28 * float((h >> 16u) & 0xFFu) * (1.0 / 255.0);
    float val   = 0.68 + 0.26 * float((h >> 24u) & 0xFFu) * (1.0 / 255.0);
    float3 k    = abs(frac(float3(hue) + float3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0);
    float3 srgb = val * lerp(float3(1.0), clamp(k - 1.0, float3(0.0), float3(1.0)), sat);
    return lighting_srgb_to_linear(srgb);
}

// Smooth perceptual ramp for roughness [0 = mirror teal, 0.5 = amber, 1.0 = matte magenta-white]
float3 lighting_debug_roughness_ramp(float r) {
    float  t    = clamp(r, 0.0, 1.0);
    float3 c0   = float3(0.06, 0.72, 0.92);
    float3 c1   = float3(0.95, 0.74, 0.18);
    float3 c2   = float3(0.86, 0.22, 0.42);
    float3 srgb = (t < 0.5) ? lerp(c0, c1, t * 2.0) : lerp(c1, c2, (t - 0.5) * 2.0);
    return lighting_srgb_to_linear(srgb);
}

// View-space depth diagnostic ramp (works seamlessly for both reverse-Z perspective & ortho)
float3 lighting_debug_depth_ramp(float view_z, float persp, float zoom) {
    float  dist   = (persp > 1.0e-7) ? max((1.0 / persp) - view_z, 0.0)
                                     : max(900.0 / max(zoom, 0.05) - view_z, 0.0);
    float  scale  = (persp > 1.0e-7) ? (1.0 / max(persp, 1.0e-5)) : (1200.0 / max(zoom, 0.05));
    float  d      = 1.0 / (1.0 + dist / max(scale * 0.65, 1.0));
    float3 far_c  = float3(0.05, 0.08, 0.24);
    float3 mid_c  = float3(0.10, 0.68, 0.74);
    float3 near_c = float3(0.98, 0.92, 0.58);
    float3 srgb   = (d < 0.5) ? lerp(far_c, mid_c, d * 2.0) : lerp(mid_c, near_c, (d - 0.5) * 2.0);
    return lighting_srgb_to_linear(srgb);
}

float3 lighting_debug_cascade_color(uint cascade_idx, float sun_vis) {
    float3 tint = (cascade_idx == 0u) ? float3(0.14, 0.88, 0.36)
                : (cascade_idx == 1u) ? float3(0.95, 0.78, 0.16)
                : (cascade_idx == 2u) ? float3(0.16, 0.72, 0.96)
                                      : float3(0.88, 0.24, 0.76);
    return lighting_srgb_to_linear(tint * (0.32 + 0.68 * clamp(sun_vis, 0.0, 1.0)));
}

// Evaluates one analytic Point / Spot / Directional light using Cook-Torrance GGX BRDF
// (with optional Anisotropic GGX, Clearcoat top-lobe, and Subsurface Scattering),
// Lagarde/Frostbite smooth distance windowing, and sphere-area specular roughness softening.
float3 lighting_eval_analytic_light_ext(
    LightingLightGpu l,
    float3           world_pos,
    float3           N,
    float3           T,
    float3           B,
    float3           V,
    float            ndv,
    float3           diff_alb,
    float3           f0,
    float            rgh,
    float            spec_occ,
    float            clearcoat,
    float            coat_rgh,
    float            aniso,
    float3           sss_color,
    float            sss_str)
{
    if ((l.flags & 1u) == 0u) {
        return float3(0.0);
    }

    float3 L;
    float  atten = 1.0;
    float  dist  = 1.0;

    if (l.kind == k_lighting_light_directional) {
        L = normalize(-l.dir);
    } else {
        float3 to_l = l.pos - world_pos;
        float  d2   = dot(to_l, to_l);
        if (d2 < 1.0e-5) {
            return float3(0.0);
        }
        dist = sqrt(d2);
        if (dist >= l.range) {
            return float3(0.0);
        }
        L = to_l / dist;

        // Smooth Frostbite/Lagarde inverse-square distance window (zero cutoff pop at range)
        float inv_r   = 1.0 / max(l.range, 1.0);
        float d_norm  = dist * inv_r;
        float d2_n    = d_norm * d_norm;
        float win     = saturate(1.0 - d2_n * d2_n);
        // Scale world-unit pixel/meter distance (100 units ~= 1m studio scale)
        float d_m     = dist * 0.01;
        atten         = (win * win) / (d_m * d_m + 0.25);

        if (l.kind == k_lighting_light_spot) {
            float cos_ang = dot(-L, normalize(l.dir));
            float spot_f  = smoothstep(l.outer_cos, max(l.inner_cos, l.outer_cos + 1.0e-4), cos_ang);
            atten *= spot_f;
            if (atten <= 1.0e-5) {
                return float3(0.0);
            }
        }
    }

    float raw_ndl = dot(N, L);
    float ndl     = max(raw_ndl, 0.0);
    float3 sss_term = lighting_eval_sss_lobe(
        N, V, L, raw_ndl, ndl, diff_alb, sss_color, sss_str, l.color * atten, 1.0, 1.0);

    if (ndl <= 1.0e-4) {
        return sss_term;
    }

    float3 H   = normalize(L + V);
    float  ndh = max(dot(N, H), 0.0);
    float  vdh = max(dot(V, H), 0.0);

    // Representative sphere-area specular broadening for physical emitter radius
    float alpha_base = rgh * rgh;
    float alpha_eff  = alpha_base;
    float spec_norm  = 1.0;
    if (l.kind != k_lighting_light_directional && l.radius > 0.01) {
        float a_prime = clamp(alpha_base + l.radius / max(2.0 * dist, 1.0), 0.002, 1.0);
        float ratio   = alpha_base / a_prime;
        spec_norm     = ratio * ratio;
        alpha_eff     = a_prime;
    }

    float D, Vis;
    if (abs(aniso) > 0.01) {
        float at = max(alpha_eff * (1.0 + aniso), 0.004);
        float ab = max(alpha_eff * (1.0 - aniso), 0.004);
        D   = lighting_d_ggx_aniso(ndh, dot(T, H), dot(B, H), at, ab);
        Vis = lighting_v_smith_ggx_aniso(ndv, ndl, dot(T, V), dot(B, V), dot(T, L), dot(B, L), at, ab);
    } else {
        float a2 = max(alpha_eff * alpha_eff, 0.0012);
        D   = lighting_d_ggx(ndh, a2);
        Vis = lighting_v_smith_ggx_correlated(ndv, ndl, a2);
    }
    float3 F    = lighting_fresnel_schlick(vdh, f0);
    float3 kD   = (float3(1.0) - F) * k_lighting_inv_pi;

    float3 rad  = l.color * (atten * ndl);
    float3 diff = diff_alb * kD * rad;
    float3 spec = ((l.flags & 2u) != 0u) ? (rad * (D * Vis * F * spec_norm * spec_occ)) : float3(0.0);

    float3 base_lobe = diff + spec + sss_term;
    if (clearcoat > 1.0e-3 && (l.flags & 2u) != 0u) {
        float ca_b  = max(coat_rgh * coat_rgh, 0.003);
        float ca2   = max(ca_b * ca_b, 0.0004);
        float Dc    = lighting_d_ggx(ndh, ca2);
        float Vc    = lighting_v_smith_ggx_correlated(ndv, ndl, ca2);
        float Fc    = lighting_fresnel_schlick(vdh, float3(0.04)).r * clearcoat;
        return base_lobe * (1.0 - Fc) + rad * (Dc * Vc * Fc * spec_occ);
    }
    return base_lobe;
}

// 16x16 Screen-Tile 128-Bit Bitmask Multi-Light PBR Evaluator via BDA pointer (zero 512B spill)
float3 lighting_eval_tiled_lights_ext(
    uint64_t env_bda,
    float2   sv_pos_xy,
    float3   world_pos,
    float3   N,
    float3   T,
    float3   B,
    float3   V,
    float    ndv,
    float3   diff_alb,
    float3   f0,
    float    rgh,
    float    spec_occ,
    float    clearcoat,
    float    coat_rgh,
    float    aniso,
    float3   sss_color,
    float    sss_str)
{
    if (env_bda == 0ull) {
        return float3(0.0);
    }
    LightingExtBlock *ext = (LightingExtBlock *)(env_bda + k_lighting_ext_offset);
    if (ext->ext_magic != k_lighting_ext_magic || ext->light_count == 0u || ext->lights_bda == 0ull) {
        return float3(0.0);
    }

    LightingLightGpu *lights = (LightingLightGpu *)ext->lights_bda;
    uint l_cnt = min(ext->light_count, 128u);
    float3 accum = float3(0.0);

    uint  tile_active = ext->tile_cull_active;
    uint64_t tm_bda   = ext->tile_mask_bda;
    uint  t_cx        = ext->tile_count_x;
    uint  t_cy        = ext->tile_count_y;
    uint4 mask        = uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
    if (tile_active != 0u && tm_bda != 0ull && t_cx > 0u && t_cy > 0u) {
        uint tx = min(uint(max(sv_pos_xy.x, 0.0)) >> 4u, t_cx - 1u);
        uint ty = min(uint(max(sv_pos_xy.y, 0.0)) >> 4u, t_cy - 1u);
        mask = ((uint4 *)tm_bda)[ty * t_cx + tx];
    }

    // Single non-unrolled loop over active 32-light words prevents 5x BRDF code bloat & GRF spills!
    uint word_cnt = (l_cnt + 31u) >> 5u;
    for (uint w = 0u; w < word_cnt; ++w) {
        uint bits = (w == 0u) ? mask.x : ((w == 1u) ? mask.y : ((w == 2u) ? mask.z : mask.w));
        uint base = w << 5u;
        uint rem  = min(l_cnt - base, 32u);
        if (rem < 32u) {
            bits &= ((1u << rem) - 1u);
        }
        while (bits != 0u) {
            uint bit = firstbitlow(bits);
            bits &= bits - 1u;
            accum += lighting_eval_analytic_light_ext(
                lights[base + bit], world_pos, N, T, B, V, ndv, diff_alb, f0, rgh, spec_occ,
                clearcoat, coat_rgh, aniso, sss_color, sss_str);
        }
    }
    return accum;
}

float3 lighting_eval_tiled_lights(
    uint64_t env_bda,
    float2   sv_pos_xy,
    float3   world_pos,
    float3   N,
    float3   V,
    float    ndv,
    float3   diff_alb,
    float3   f0,
    float    rgh,
    float    spec_occ)
{
    return lighting_eval_tiled_lights_ext(
        env_bda, sv_pos_xy, world_pos, N, float3(1.0, 0.0, 0.0), float3(0.0, 1.0, 0.0),
        V, ndv, diff_alb, f0, rgh, spec_occ, 0.0, 0.06, 0.0, float3(0.0), 0.0);
}

// Core Physically-Based Metallic-Roughness + Clearcoat + Anisotropy + SSS + Compute IBL + Tiled Lights
float3 shade_surface_pbr_core(
    float3   n_in,
    float3   view_tan_in,
    float    bitan_sign_in,
    bool     has_tan_in,
    float3   alb_lin_in,
    float3   emit_lin_in,
    float    rgh_in,
    float    metallic_in,
    float    mat_occ_in,
    float    ior_in,
    float    clearcoat_in,
    float    coat_rgh_in,
    float    aniso_in,
    float    aniso_rot_in,
    float3   sss_color_in,
    float    sss_str_in,
    bool     unlit,
    bool     is_pbr,
    bool     use_gi,
    bool     use_shadow,
    float    sun_vis_in,
    uint     cascade_idx,
    float2   sv_pos_xy,
    float    view_z,
    uint64_t env_bda,
    float3   world_pos_override,
    bool     have_world_pos,
    uint     cluster_id,
    bool     have_ibl_spec,
    float3   ibl_spec_in,
    float3   ibl_coat_in)
{
    float3 n         = normalize(n_in);
    float  rgh       = clamp(rgh_in, 0.045, 0.99);
    float  metallic  = clamp(metallic_in, 0.0, 1.0);
    float  mat_occ   = clamp(mat_occ_in, 0.0, 1.0);
    float  clearcoat = clamp(clearcoat_in, 0.0, 1.0);
    float  coat_rgh  = clamp(coat_rgh_in, 0.03, 0.95);
    float  aniso     = clamp(aniso_in, -0.95, 0.95);
    float  sss_str   = clamp(sss_str_in, 0.0, 1.0) * (1.0 - metallic);
    float3 sss_color = clamp(sss_color_in, float3(0.0), float3(1.0));
    float3 alb_lin   = max(alb_lin_in, float3(0.0));
    float3 emit_lin  = max(emit_lin_in, float3(0.0));

    LightingFrameHeader *hdr = (LightingFrameHeader *)(env_bda + k_lighting_header_offset);
    LightingShadowBlock *sb  = (LightingShadowBlock *)(env_bda + k_lighting_shadow_offset);
    LightingExtBlock    *ext = (LightingExtBlock    *)(env_bda + k_lighting_ext_offset);
    bool has_hdr = (env_bda != 0ull) && (hdr->magic == k_lighting_magic);
    bool has_ext = has_hdr && (ext->ext_magic == k_lighting_ext_magic);

    uint debug_view = has_hdr ? ((hdr->scene_flags >> k_lighting_debug_shift) & 0xFu) : 0u;

    float  ao          = 1.0;
    float3 bent_n      = n;
    float3 indirect_gi = float3(0.0);
    bool   have_gi     = false;
    if (use_gi && has_hdr && hdr->gi_enabled != 0u) {
        have_gi = lighting_sample_gi(env_bda, sv_pos_xy, view_z, n, ao, bent_n, indirect_gi);
    }
    float total_ao = ao * mat_occ;

    float3 sun_dir     = lighting_world_sun_dir();
    float3 fill_dir    = lighting_world_fill_dir();
    float3 sun_col     = float3(2.95, 2.72, 2.38);
    float3 fill_col    = float3(0.42, 0.58, 0.88);
    float3 sky_top     = float3(0.34, 0.52, 0.84);
    float3 sky_horizon = float3(0.62, 0.70, 0.80);
    float3 sky_ground  = float3(0.16, 0.19, 0.25);

    float3 eval_n    = n;
    float3 eval_bent = bent_n;
    float3 eval_tan  = view_tan_in;
    float3 view_dir  = float3(0.0, 0.0, 1.0);
    float3 wpos      = float3(0.0);
    float  sun_vis   = use_shadow ? sun_vis_in : 1.0;
    float  persp_v   = 0.0;
    float  zoom_v    = 1.0;
    bool   is_terr   = false;

    if (has_hdr) {
        float4 q  = float4(hdr->qx, hdr->qy, hdr->qz, hdr->qw);
        persp_v   = sb->persp;
        zoom_v    = hdr->zoom;
        is_terr   = (hdr->terrain_dir_bda != 0ull);
        eval_n    = normalize(lighting_q_inv_rotate(q, n));
        eval_bent = normalize(lighting_q_inv_rotate(q, bent_n));
        if (has_tan_in) {
            eval_tan = lighting_q_inv_rotate(q, view_tan_in);
        }

        wpos = have_world_pos
            ? world_pos_override
            : lighting_sv_to_world_persp_ptr(hdr, persp_v, sv_pos_xy, view_z);

        if (persp_v > 1.0e-7) {
            float3 eye_w = float3(hdr->cam_x, hdr->cam_y, hdr->cam_z)
                         + lighting_q_inv_rotate(q, float3(0.0, 0.0, 1.0 / persp_v));
            view_dir = normalize(eye_w - wpos);
        } else {
            view_dir = normalize(lighting_q_inv_rotate(q, float3(0.0, 0.0, 1.0)));
        }

        if (is_terr) {
            sun_dir  = lighting_terrain_sun_dir();
            fill_dir = lighting_terrain_fill_dir();
        } else {
            sun_dir     = sb->sun_dir;
            sun_col     = sb->sun_color;
            sky_top     = sb->sky_top;
            sky_horizon = sb->sky_horizon;
            sky_ground  = sb->sky_ground;
        }
    }

    if (debug_view != k_lighting_debug_lit) {
        if (debug_view == k_lighting_debug_albedo)    return alb_lin;
        if (debug_view == k_lighting_debug_normals)   return lighting_srgb_to_linear(eval_n * 0.5 + 0.5);
        if (debug_view == k_lighting_debug_roughness) return lighting_debug_roughness_ramp(rgh);
        if (debug_view == k_lighting_debug_depth)     return lighting_debug_depth_ramp(view_z, persp_v, zoom_v);
        if (debug_view == k_lighting_debug_gi) {
            float3 gi_vis = indirect_gi / (float3(1.0) + indirect_gi);
            return clamp(gi_vis, float3(0.0), float3(1.0));
        }
        if (debug_view == k_lighting_debug_ao)        return lighting_srgb_to_linear(float3(total_ao));
        if (debug_view == k_lighting_debug_shadow)    return lighting_srgb_to_linear(float3(sun_vis));
        if (debug_view == k_lighting_debug_meshlets) {
            float shade = 0.55 + 0.45 * max(dot(eval_n, sun_dir), 0.0);
            return lighting_debug_cluster_color(cluster_id != 0u ? cluster_id : 1u) * shade;
        }
        if (debug_view == k_lighting_debug_cascades)  return lighting_debug_cascade_color(cascade_idx, sun_vis);
    }

    if (unlit) {
        return max(alb_lin + emit_lin, float3(0.0));
    }

    float3 eval_T = float3(1.0, 0.0, 0.0);
    float3 eval_B = float3(0.0, 1.0, 0.0);
    if (abs(aniso) > 0.01) {
        lighting_build_aniso_frame(eval_n, eval_tan, bitan_sign_in, has_tan_in, aniso_rot_in, eval_T, eval_B);
    }

    float3 half_v  = normalize(sun_dir + view_dir);
    float  raw_ndl = dot(eval_n, sun_dir);
    float  ndl     = max(raw_ndl, 0.0);
    float  ndfill  = max(dot(eval_n, fill_dir), 0.0);
    float  ndv     = max(dot(eval_n, view_dir), 1.0e-3);
    float  ndh     = max(dot(eval_n, half_v),   0.0);
    float  vdh     = max(dot(view_dir, half_v), 0.0);

    // Chan (2018) physically-based micro-shadowing visibility multiplier [0..1] from VBAO, gated by 4-Cascade CSM.
    // Always multiplies ndl so grazing light smoothly approaches 0 at the terminator with zero discontinuity.
    float micro_vis = have_gi ? clamp(ndl + 2.0 * total_ao * total_ao - 1.0, 0.0, 1.0) : 1.0;
    float sun_term  = ndl * lerp(1.0, micro_vis, 0.50) * sun_vis;

    // Cook-Torrance Metallic-Roughness microfacet BRDF with KHR_materials_ior & optional Anisotropy
    float  ior_c    = clamp(ior_in, 1.0, 4.0);
    float  ior_r    = (ior_c - 1.0) / (ior_c + 1.0);
    float  f0_d     = ior_r * ior_r;
    float3 f0       = lerp(float3(f0_d), alb_lin, metallic);
    float3 diff_alb = alb_lin * (1.0 - metallic);

    float alpha = rgh * rgh;
    float D, V;
    if (abs(aniso) > 0.01) {
        float at = max(alpha * (1.0 + aniso), 0.004);
        float ab = max(alpha * (1.0 - aniso), 0.004);
        D = lighting_d_ggx_aniso(ndh, dot(eval_T, half_v), dot(eval_B, half_v), at, ab);
        V = lighting_v_smith_ggx_aniso(
            ndv, max(ndl, 1.0e-3), dot(eval_T, view_dir), dot(eval_B, view_dir),
            dot(eval_T, sun_dir), dot(eval_B, sun_dir), at, ab);
    } else {
        float a2 = max(alpha * alpha, 0.0012);
        D = lighting_d_ggx(ndh, a2);
        V = lighting_v_smith_ggx_correlated(ndv, max(ndl, 1.0e-3), a2);
    }
    float3 F_sun = lighting_fresnel_schlick(vdh, f0);
    float3 kD    = (float3(1.0) - F_sun) * k_lighting_inv_pi;

    // Lagarde / de Rousiers physically-based specular occlusion from VBAO + baked AO
    float spec_occ = (have_gi || mat_occ < 0.999)
        ? clamp(pow(ndv + total_ao, exp2(-16.0 * rgh - 1.0)) - 1.0 + total_ao, 0.0, 1.0)
        : 1.0;

    float3 direct_diff = diff_alb * kD * (sun_col * sun_term + fill_col * (ndfill * 0.24 * lerp(0.40, 1.0, total_ao)));
    float3 direct_spec = sun_col * (D * V * F_sun * sun_term * spec_occ);
    float3 direct_sss  = lighting_eval_sss_lobe(
        eval_n, view_dir, sun_dir, raw_ndl, ndl, diff_alb, sss_color, sss_str,
        sun_col, lerp(0.32, 1.0, sun_vis), 0.85);

    float3 direct_total = direct_diff + direct_spec + direct_sss;
    if (clearcoat > 1.0e-3) {
        float ca_b  = max(coat_rgh * coat_rgh, 0.003);
        float ca2   = max(ca_b * ca_b, 0.0004);
        float Dc    = lighting_d_ggx(ndh, ca2);
        float Vc    = lighting_v_smith_ggx_correlated(ndv, max(ndl, 1.0e-3), ca2);
        float Fc    = lighting_fresnel_schlick(vdh, float3(0.04)).r * clearcoat;
        direct_total = direct_total * (1.0 - Fc) + sun_col * (Dc * Vc * Fc * sun_term * spec_occ);
    }

    // Tiled 128-bit Multi-Light PBR (Point / Spot / Directional lights from ECS & Blender KHR_lights_punctual)
    float3 multi_light = (has_hdr && has_ext && ext->light_count > 0u)
        ? lighting_eval_tiled_lights_ext(
            env_bda, sv_pos_xy, wpos, eval_n, eval_T, eval_B, view_dir, ndv, diff_alb, f0, rgh, spec_occ,
            clearcoat, coat_rgh, aniso, sss_color, sss_str)
        : float3(0.0);

    // Diffuse IBL: GPU-projected L2 SH9 irradiance when ready (or studio dome fallback), modulated by multi-bounce AO
    float3 ao_mb = (have_gi || mat_occ < 0.999) ? lighting_gtao_multibounce_gpu(total_ao, alb_lin) : float3(1.0);
    float3 sky_diff_irr;
    float3 sky_back_irr = float3(0.0);
    if (has_ext && ext->ibl_ready != 0u && ext->ibl_sh_bda != 0ull && !is_terr) {
        sky_diff_irr = lighting_eval_sh9(ext->ibl_sh_bda, eval_bent) * ext->ibl_intensity;
        if (sss_str > 1.0e-3) {
            sky_back_irr = lighting_eval_sh9(ext->ibl_sh_bda, -eval_bent) * ext->ibl_intensity;
        }
    } else {
        sky_diff_irr = lighting_eval_sky_studio(eval_bent, sun_dir, sky_top, sky_horizon, sky_ground, 0.92) * 0.62;
        if (sss_str > 1.0e-3) {
            sky_back_irr = lighting_eval_sky_studio(-eval_bent, sun_dir, sky_top, sky_horizon, sky_ground, 0.92) * 0.62;
        }
    }
    float3 F_ibl_d  = f0 + (max(float3(1.0 - rgh), f0) - f0) * pow(1.0 - ndv, 5.0);
    float3 ibl_diff = diff_alb * (float3(1.0) - F_ibl_d) * sky_diff_irr * ao_mb
                    + diff_alb * sss_color * sky_back_irr * (0.24 * sss_str * lerp(0.55, 1.0, total_ao));

    // Specular IBL: Fdez-Aguera energy-conserving multi-scattering over octahedral mip chain (or studio dome fallback)
    float3 ibl_spec;
    float3 ibl_coat = float3(0.0);
    if (have_ibl_spec) {
        ibl_spec = ibl_spec_in * spec_occ;
        ibl_coat = ibl_coat_in * (clearcoat * spec_occ);
    } else {
        float3 refl_w   = reflect(-view_dir, eval_n);
        float3 env_spec = lighting_eval_sky_studio(refl_w, sun_dir, sky_top, sky_horizon, sky_ground, rgh);
        ibl_spec        = env_spec * F_ibl_d * (spec_occ * lerp(0.78, 1.18, metallic));
        if (clearcoat > 1.0e-3) {
            float3 env_coat = lighting_eval_sky_studio(refl_w, sun_dir, sky_top, sky_horizon, sky_ground, coat_rgh);
            float  fc_d     = (0.04 + 0.96 * pow(1.0 - ndv, 5.0)) * clearcoat;
            ibl_coat        = env_coat * (fc_d * spec_occ);
        }
    }

    float3 ibl_total = ibl_diff + ibl_spec;
    if (clearcoat > 1.0e-3) {
        float f_coat_ibl = (0.04 + 0.96 * pow(1.0 - ndv, 5.0)) * clearcoat;
        ibl_total = ibl_total * (1.0 - f_coat_ibl) + ibl_coat;
    }

    // Multi-bounce SSILVB + Split HRC indirect diffuse radiance
    float3 gi_diff = diff_alb * indirect_gi * (k_lighting_inv_pi * 2.10);

    // HDR emissive radiance (exact physical emissive for glTF/Blender; Fresnel lift for legacy glow)
    float3 emit_term = is_pbr ? emit_lin : (emit_lin * (2.40 + 0.85 * pow(1.0 - ndv, 3.0)));

    float3 hdr_col = direct_total + multi_light + ibl_total + gi_diff + emit_term;
    return max(hdr_col, float3(0.0));
}

// Evaluates pre-filtered octahedral specular IBL (with anisotropic reflection bending & optional clearcoat lobe)
// using already-computed world normal, tangent basis, view vector, f0, and ndv (zero duplicate transforms!).
bool lighting_eval_ibl_spec_precomputed(
    LightingExtBlock *ext,
    bool              has_ext,
    bool              is_terr,
    float3            eval_n,
    float3            eval_T,
    float3            eval_B,
    float3            V,
    float             ndv,
    float             rgh,
    float3            f0,
    float             clearcoat,
    float             coat_rgh,
    float             aniso,
    Sampler2D         ibl_env,
    Sampler2D         brdf_lut,
    out float3        out_spec,
    out float3        out_coat)
{
    out_spec = float3(0.0);
    out_coat = float3(0.0);
    if (!has_ext || is_terr || ext->ibl_ready == 0u || ext->ibl_mip_count == 0u) {
        return false;
    }
    float3 refl_n = eval_n;
    if (abs(aniso) > 0.01) {
        float3 aniso_dir = aniso >= 0.0 ? eval_B : eval_T;
        float3 aniso_tan = cross(aniso_dir, V);
        float  at2       = dot(aniso_tan, aniso_tan);
        if (at2 > 1.0e-6) {
            float3 aniso_nrm = normalize(cross(aniso_tan * rsqrt(at2), aniso_dir));
            float  bend_f    = abs(aniso) * clamp(5.0 * rgh, 0.0, 1.0) * 0.65;
            refl_n           = normalize(lerp(eval_n, aniso_nrm, bend_f));
        }
    }
    float3 refl_w = reflect(-V, refl_n);
    out_spec      = lighting_eval_ibl_specular(
        ibl_env, brdf_lut, refl_w, ndv, rgh, f0, ext->ibl_mip_count, 1.0, ext->ibl_intensity);
    if (clearcoat > 1.0e-3) {
        float3 coat_rw = reflect(-V, eval_n);
        out_coat       = lighting_eval_ibl_specular(
            ibl_env, brdf_lut, coat_rw, ndv, coat_rgh, float3(0.04), ext->ibl_mip_count, 1.0, ext->ibl_intensity);
    }
    return true;
}

float3 shade_surface_core<S : IShadedSurface>(
    S        surf,
    bool     use_gi,
    bool     use_shadow,
    float    sun_vis_in,
    uint     cascade_idx,
    float2   sv_pos_xy,
    float    view_z,
    uint64_t env_bda,
    float3   world_pos_override,
    bool     have_world_pos,
    uint     cluster_id,
    bool     have_ibl_spec,
    float3   ibl_spec_in)
{
    return shade_surface_pbr_core(
        surf.normal, float3(1.0, 0.0, 0.0), 1.0, false,
        lighting_srgb_to_linear(surf.albedo),
        surf.emissive,
        clamp(surf.roughness, 0.08, 0.98),
        0.0, 1.0, 1.5, 0.0, 0.06, 0.0, 0.0, float3(0.0), 0.0, false, false,
        use_gi, use_shadow, sun_vis_in, cascade_idx,
        sv_pos_xy, view_z, env_bda,
        world_pos_override, have_world_pos, cluster_id,
        have_ibl_spec, ibl_spec_in, float3(0.0));
}

// Single-pass fused PBR + Shadow + Compute IBL + Hardware-Tiled GI shader (zero redundant BDA/quat/basis recomputation!)
float3 shade_pbr_fused_ibl(
    PbrSurfaceFragment surf,
    bool               is_pbr,
    float2             sv_pos_xy,
    float              view_z,
    uint64_t           env_bda,
    Sampler2DShadow    shadow_map,
    Sampler2D          ibl_env,
    Sampler2D          brdf_lut,
    Sampler2D          gi_tex,
    uint               cluster_id)
{
    float3 n         = normalize(surf.nrm);
    float  rgh       = clamp(surf.rgh, 0.045, 0.99);
    float  metallic  = clamp(surf.metallic, 0.0, 1.0);
    float  mat_occ   = clamp(surf.occlusion, 0.0, 1.0);
    float  clearcoat = clamp(surf.clearcoat, 0.0, 1.0);
    float  coat_rgh  = clamp(surf.coat_rgh, 0.03, 0.95);
    float  aniso     = clamp(surf.anisotropy, -0.95, 0.95);
    float  sss_str   = clamp(surf.sss_strength, 0.0, 1.0) * (1.0 - metallic);
    float3 sss_color = clamp(surf.sss_color, float3(0.0), float3(1.0));
    float3 alb_lin   = max(surf.alb_lin, float3(0.0));
    float3 emit_lin  = max(surf.emi_lin, float3(0.0));

    LightingFrameHeader *hdr = (LightingFrameHeader *)(env_bda + k_lighting_header_offset);
    LightingShadowBlock *sb  = (LightingShadowBlock *)(env_bda + k_lighting_shadow_offset);
    LightingExtBlock    *ext = (LightingExtBlock    *)(env_bda + k_lighting_ext_offset);
    bool has_hdr = (env_bda != 0ull) && (hdr->magic == k_lighting_magic);
    bool has_ext = has_hdr && (ext->ext_magic == k_lighting_ext_magic);

    uint debug_view = has_hdr ? ((hdr->scene_flags >> k_lighting_debug_shift) & 0xFu) : 0u;

    // Fast path for non-GI/non-shadow debug views (skip shadow PCF & GI gathers completely!)
    if (debug_view == k_lighting_debug_albedo)    return alb_lin;
    if (debug_view == k_lighting_debug_roughness) return lighting_debug_roughness_ramp(rgh);

    float3 sun_dir     = lighting_world_sun_dir();
    float3 fill_dir    = lighting_world_fill_dir();
    float3 sun_col     = float3(2.95, 2.72, 2.38);
    float3 fill_col    = float3(0.42, 0.58, 0.88);
    float3 sky_top     = float3(0.34, 0.52, 0.84);
    float3 sky_horizon = float3(0.62, 0.70, 0.80);
    float3 sky_ground  = float3(0.16, 0.19, 0.25);

    float3 eval_n    = n;
    float3 eval_tan  = surf.view_tan;
    float3 view_dir  = float3(0.0, 0.0, 1.0);
    float3 wpos      = float3(0.0);
    float  persp_v   = 0.0;
    float  zoom_v    = 1.0;
    bool   is_terr   = false;
    float4 q         = float4(0.0, 0.0, 0.0, 1.0);

    if (has_hdr) {
        q         = float4(hdr->qx, hdr->qy, hdr->qz, hdr->qw);
        persp_v   = sb->persp;
        zoom_v    = hdr->zoom;
        is_terr   = (hdr->terrain_dir_bda != 0ull);
        eval_n    = normalize(lighting_q_inv_rotate(q, n));
        if (surf.has_tan) {
            eval_tan = lighting_q_inv_rotate(q, surf.view_tan);
        }
        wpos = lighting_sv_to_world_persp_ptr(hdr, persp_v, sv_pos_xy, view_z);
        if (persp_v > 1.0e-7) {
            float3 eye_w = float3(hdr->cam_x, hdr->cam_y, hdr->cam_z)
                         + lighting_q_inv_rotate(q, float3(0.0, 0.0, 1.0 / persp_v));
            view_dir = normalize(eye_w - wpos);
        } else {
            view_dir = normalize(lighting_q_inv_rotate(q, float3(0.0, 0.0, 1.0)));
        }
        if (is_terr) {
            sun_dir  = lighting_terrain_sun_dir();
            fill_dir = lighting_terrain_fill_dir();
        } else {
            sun_dir     = sb->sun_dir;
            sun_col     = sb->sun_color;
            sky_top     = sb->sky_top;
            sky_horizon = sb->sky_horizon;
            sky_ground  = sb->sky_ground;
        }
    }

    if (debug_view == k_lighting_debug_normals)  return lighting_srgb_to_linear(eval_n * 0.5 + 0.5);
    if (debug_view == k_lighting_debug_depth)    return lighting_debug_depth_ramp(view_z, persp_v, zoom_v);
    if (debug_view == k_lighting_debug_meshlets) {
        float shade = 0.55 + 0.45 * max(dot(eval_n, sun_dir), 0.0);
        return lighting_debug_cluster_color(cluster_id != 0u ? cluster_id : 1u) * shade;
    }

    float  ao          = 1.0;
    float3 indirect_gi = float3(0.0);
    bool   have_gi     = false;
    if (has_hdr && hdr->gi_enabled != 0u &&
        (debug_view == k_lighting_debug_lit || debug_view == k_lighting_debug_gi || debug_view == k_lighting_debug_ao)) {
        have_gi = lighting_sample_gi_tex(env_bda, gi_tex, sv_pos_xy, ao, indirect_gi);
    }
    float total_ao = ao * mat_occ;

    if (debug_view == k_lighting_debug_gi) {
        float3 gi_vis = indirect_gi / (float3(1.0) + indirect_gi);
        return clamp(gi_vis, float3(0.0), float3(1.0));
    }
    if (debug_view == k_lighting_debug_ao) {
        return lighting_srgb_to_linear(float3(total_ao));
    }

    uint  cascade_idx = 0u;
    float sun_vis     = 1.0;
    if (has_hdr && sb->shadow_enabled != 0u) {
        sun_vis = lighting_sample_shadow_csm_bda(env_bda, shadow_map, wpos, eval_n, sv_pos_xy, cascade_idx);
    }
    if (debug_view == k_lighting_debug_shadow)   return lighting_srgb_to_linear(float3(sun_vis));
    if (debug_view == k_lighting_debug_cascades) return lighting_debug_cascade_color(cascade_idx, sun_vis);

    if (surf.unlit) {
        return max(alb_lin + emit_lin, float3(0.0));
    }

    float3 eval_bent = eval_n;
    float3 eval_T    = float3(1.0, 0.0, 0.0);
    float3 eval_B    = float3(0.0, 1.0, 0.0);
    if (abs(aniso) > 0.01) {
        lighting_build_aniso_frame(eval_n, eval_tan, surf.bitan_sign, surf.has_tan, surf.aniso_rot, eval_T, eval_B);
    }

    float3 half_v  = normalize(sun_dir + view_dir);
    float  raw_ndl = dot(eval_n, sun_dir);
    float  ndl     = max(raw_ndl, 0.0);
    float  ndfill  = max(dot(eval_n, fill_dir), 0.0);
    float  ndv     = max(dot(eval_n, view_dir), 1.0e-3);
    float  ndh     = max(dot(eval_n, half_v),   0.0);
    float  vdh     = max(dot(view_dir, half_v), 0.0);

    float micro_vis = have_gi ? clamp(ndl + 2.0 * total_ao * total_ao - 1.0, 0.0, 1.0) : 1.0;
    float sun_term  = ndl * lerp(1.0, micro_vis, 0.50) * sun_vis;

    float  ior_c    = clamp(surf.ior, 1.0, 4.0);
    float  ior_r    = (ior_c - 1.0) / (ior_c + 1.0);
    float3 f0       = lerp(float3(ior_r * ior_r), alb_lin, metallic);
    float3 diff_alb = alb_lin * (1.0 - metallic);

    float alpha = rgh * rgh;
    float D, V;
    if (abs(aniso) > 0.01) {
        float at = max(alpha * (1.0 + aniso), 0.004);
        float ab = max(alpha * (1.0 - aniso), 0.004);
        D = lighting_d_ggx_aniso(ndh, dot(eval_T, half_v), dot(eval_B, half_v), at, ab);
        V = lighting_v_smith_ggx_aniso(
            ndv, max(ndl, 1.0e-3), dot(eval_T, view_dir), dot(eval_B, view_dir),
            dot(eval_T, sun_dir), dot(eval_B, sun_dir), at, ab);
    } else {
        float a2 = max(alpha * alpha, 0.0012);
        D = lighting_d_ggx(ndh, a2);
        V = lighting_v_smith_ggx_correlated(ndv, max(ndl, 1.0e-3), a2);
    }
    float3 F_sun = lighting_fresnel_schlick(vdh, f0);
    float3 kD    = (float3(1.0) - F_sun) * k_lighting_inv_pi;

    float spec_occ = (have_gi || mat_occ < 0.999)
        ? clamp(pow(ndv + total_ao, exp2(-16.0 * rgh - 1.0)) - 1.0 + total_ao, 0.0, 1.0)
        : 1.0;

    float3 direct_diff = diff_alb * kD * (sun_col * sun_term + fill_col * (ndfill * 0.24 * lerp(0.40, 1.0, total_ao)));
    float3 direct_spec = sun_col * (D * V * F_sun * sun_term * spec_occ);
    float3 direct_sss  = lighting_eval_sss_lobe(
        eval_n, view_dir, sun_dir, raw_ndl, ndl, diff_alb, sss_color, sss_str,
        sun_col, lerp(0.32, 1.0, sun_vis), 0.85);

    float3 direct_total = direct_diff + direct_spec + direct_sss;
    if (clearcoat > 1.0e-3) {
        float ca_b  = max(coat_rgh * coat_rgh, 0.003);
        float ca2   = max(ca_b * ca_b, 0.0004);
        float Dc    = lighting_d_ggx(ndh, ca2);
        float Vc    = lighting_v_smith_ggx_correlated(ndv, max(ndl, 1.0e-3), ca2);
        float Fc    = lighting_fresnel_schlick(vdh, float3(0.04)).r * clearcoat;
        direct_total = direct_total * (1.0 - Fc) + sun_col * (Dc * Vc * Fc * sun_term * spec_occ);
    }

    float3 multi_light = (has_hdr && has_ext && ext->light_count > 0u)
        ? lighting_eval_tiled_lights_ext(
            env_bda, sv_pos_xy, wpos, eval_n, eval_T, eval_B, view_dir, ndv, diff_alb, f0, rgh, spec_occ,
            clearcoat, coat_rgh, aniso, sss_color, sss_str)
        : float3(0.0);

    float3 ao_mb = (have_gi || mat_occ < 0.999) ? lighting_gtao_multibounce_gpu(total_ao, alb_lin) : float3(1.0);
    float3 sky_diff_irr;
    float3 sky_back_irr = float3(0.0);
    if (has_ext && ext->ibl_ready != 0u && ext->ibl_sh_bda != 0ull && !is_terr) {
        sky_diff_irr = lighting_eval_sh9(ext->ibl_sh_bda, eval_bent) * ext->ibl_intensity;
        if (sss_str > 1.0e-3) {
            sky_back_irr = lighting_eval_sh9(ext->ibl_sh_bda, -eval_bent) * ext->ibl_intensity;
        }
    } else {
        sky_diff_irr = lighting_eval_sky_studio(eval_bent, sun_dir, sky_top, sky_horizon, sky_ground, 0.92) * 0.62;
        if (sss_str > 1.0e-3) {
            sky_back_irr = lighting_eval_sky_studio(-eval_bent, sun_dir, sky_top, sky_horizon, sky_ground, 0.92) * 0.62;
        }
    }
    float  om_ndv   = 1.0 - ndv;
    float  om2      = om_ndv * om_ndv;
    float  om5      = om2 * om2 * om_ndv;
    float3 F_ibl_d  = f0 + (max(float3(1.0 - rgh), f0) - f0) * om5;
    float3 ibl_diff = diff_alb * (float3(1.0) - F_ibl_d) * sky_diff_irr * ao_mb
                    + diff_alb * sss_color * sky_back_irr * (0.24 * sss_str * lerp(0.55, 1.0, total_ao));

    float3 ibl_spec_raw, ibl_coat_raw;
    bool   have_ibl_spec = lighting_eval_ibl_spec_precomputed(
        ext, has_ext, is_terr, eval_n, eval_T, eval_B, view_dir, ndv, rgh, f0,
        clearcoat, coat_rgh, aniso, ibl_env, brdf_lut, ibl_spec_raw, ibl_coat_raw);

    float3 ibl_spec;
    float3 ibl_coat = float3(0.0);
    if (have_ibl_spec) {
        ibl_spec = ibl_spec_raw * spec_occ;
        ibl_coat = ibl_coat_raw * (clearcoat * spec_occ);
    } else {
        float3 refl_w   = reflect(-view_dir, eval_n);
        float3 env_spec = lighting_eval_sky_studio(refl_w, sun_dir, sky_top, sky_horizon, sky_ground, rgh);
        ibl_spec        = env_spec * F_ibl_d * (spec_occ * lerp(0.78, 1.18, metallic));
        if (clearcoat > 1.0e-3) {
            float3 env_coat = lighting_eval_sky_studio(refl_w, sun_dir, sky_top, sky_horizon, sky_ground, coat_rgh);
            float  fc_d     = (0.04 + 0.96 * om5) * clearcoat;
            ibl_coat        = env_coat * (fc_d * spec_occ);
        }
    }

    float3 ibl_total = ibl_diff + ibl_spec;
    if (clearcoat > 1.0e-3) {
        float f_coat_ibl = (0.04 + 0.96 * om5) * clearcoat;
        ibl_total = ibl_total * (1.0 - f_coat_ibl) + ibl_coat;
    }

    float3 gi_diff   = diff_alb * indirect_gi * (k_lighting_inv_pi * 2.10);
    float3 emit_term = is_pbr ? emit_lin : (emit_lin * (2.40 + 0.85 * (om2 * om_ndv)));
    return max(direct_total + multi_light + ibl_total + gi_diff + emit_term, float3(0.0));
}

float3 shade_pbr_gi_shadow_ibl(
    PbrSurfaceFragment surf,
    float2             sv_pos_xy,
    float              view_z,
    uint64_t           env_bda,
    Sampler2DShadow    shadow_map,
    Sampler2D          ibl_env,
    Sampler2D          brdf_lut,
    Sampler2D          gi_tex,
    uint               cluster_id)
{
    return shade_pbr_fused_ibl(surf, true, sv_pos_xy, view_z, env_bda, shadow_map, ibl_env, brdf_lut, gi_tex, cluster_id);
}

float3 shade_surface_gi_shadow_ibl<S : IShadedSurface>(
    S               surf,
    float2          sv_pos_xy,
    float           view_z,
    uint64_t        env_bda,
    Sampler2DShadow shadow_map,
    Sampler2D       ibl_env,
    Sampler2D       brdf_lut,
    Sampler2D       gi_tex,
    uint            cluster_id)
{
    PbrSurfaceFragment p;
    p.nrm          = surf.normal;
    p.view_tan     = float3(1.0, 0.0, 0.0);
    p.bitan_sign   = 1.0;
    p.has_tan      = false;
    p.alb_lin      = lighting_srgb_to_linear(surf.albedo);
    p.emi_lin      = surf.emissive;
    p.rgh          = clamp(surf.roughness, 0.08, 0.98);
    p.metallic     = 0.0;
    p.occlusion    = 1.0;
    p.ior          = 1.5;
    p.clearcoat    = 0.0;
    p.coat_rgh     = 0.06;
    p.anisotropy   = 0.0;
    p.aniso_rot    = 0.0;
    p.sss_color    = float3(0.0);
    p.sss_strength = 0.0;
    p.unlit        = false;
    return shade_pbr_fused_ibl(p, false, sv_pos_xy, view_z, env_bda, shadow_map, ibl_env, brdf_lut, gi_tex, cluster_id);
}

float3 shade_surface_gi<S : IShadedSurface>(
    S        surf,
    float2   sv_pos_xy,
    float    view_z,
    uint64_t env_bda)
{
    return shade_surface_core(surf, true, false, 1.0, 0u, sv_pos_xy, view_z, env_bda, float3(0.0), false, 0u, false, float3(0.0));
}

float3 shade_surface<S : IShadedSurface>(S surf) {
    return shade_surface_core(surf, false, false, 1.0, 0u, float2(0.0), 0.0, 0ull, float3(0.0), false, 0u, false, float3(0.0));
}
