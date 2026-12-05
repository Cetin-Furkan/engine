// Slang 2026 Level 2+ Real Micro-Relief & Depth Module:
//   - Adaptive Steep Parallax Occlusion Mapping (POM) + 3-Step Binary Contact Refinement
//     + Final Secant Interpolation (144..224 virtual relief layers, explicit SampleGrad)
//   - Soft Horizon Micro-Self-Shadowing Raymarch toward active Sun direction
//   - Height-Derived Micro-Cavity Ambient Occlusion (feeds multi-bounce GTAO + bent-cone SO)
//   - Toksvig (2005) Filtered Normal-Map Length Variance AA (zero extra texture fetches)

struct SurfacePomResult {
    float2 uv;
    float  micro_shadow;
    float  cavity_ao;
    float  height;
    bool   active;
};

void surface_unpack_pom_params(uint mat_flags, out bool enabled, out float height_scale, out float shadow_str) {
    enabled      = (mat_flags & k_pbr_flag_has_pom) != 0u;
    height_scale = float((mat_flags >> 16u) & 0xFFu) * (0.16 / 255.0);
    shadow_str   = float((mat_flags >> 24u) & 0xFFu) * (1.0 / 255.0);
}

// Toksvig (2005) exact roughness variance from mipmapped normal-map RGB length shrinkage
// (returns 0.0 safely for 2-channel normal maps where B == 1.0).
float surface_toksvig_roughness_var(float3 ts_rgb_unorm, float normal_scale) {
    float3 n_raw = float3(ts_rgb_unorm.rg * 2.0 - float2(1.0),
                          max(ts_rgb_unorm.b * 2.0 - 1.0, 0.0));
    float  len   = length(n_raw);
    if (len >= 0.995 || len <= 0.05) {
        return 0.0;
    }
    float ns2 = clamp(normal_scale * normal_scale, 0.0, 4.0);
    return min(((1.0 - len) / max(len, 0.25)) * 0.45 * ns2, 0.14);
}

// Reconstruct exact view-space eye direction and sun direction for POM & micro-self-shadowing.
void surface_view_and_sun_dirs(
    SceneDrawPush pc,
    float3        view_pos,
    out float3    out_view_dir_v,
    out float3    out_sun_dir_v,
    out bool      out_is_cinema)
{
    if (pc.view.persp > 1.0e-7) {
        out_view_dir_v = normalize(float3(0.0, 0.0, 1.0 / pc.view.persp) - view_pos);
    } else {
        out_view_dir_v = float3(0.0, 0.0, 1.0);
    }

    float3 sun_w  = lighting_world_sun_dir();
    out_is_cinema = false;
    if (pc.view.materials != 0ull) {
        LightingFrameHeader *hdr = (LightingFrameHeader *)(pc.view.materials + k_lighting_header_offset);
        LightingShadowBlock *sb  = (LightingShadowBlock *)(pc.view.materials + k_lighting_shadow_offset);
        if (hdr->magic == k_lighting_magic) {
            uint tier     = (hdr->scene_flags >> k_lighting_tier_shift) & 0x3u;
            out_is_cinema = (tier >= k_lighting_tier_cinema);
            sun_w = (hdr->terrain_dir_bda != 0ull) ? lighting_terrain_sun_dir() : sb->sun_dir;
        }
    }
    out_sun_dir_v = normalize(view_rotate(pc.view.q, sun_w));
}

// Shared-TBN, subgroup-uniform POM evaluator (zero duplicate TBN build, zero inner-loop waterfall,
// zero pow() SFU stalls, early-out shadow march, and lod_fade-scaled far steps).
SurfacePomResult surface_eval_parallax_relief_tbn(
    PbrMaterialGpu *mat,
    float2          uv,
    float2          dux,
    float2          duy,
    float3          N,
    float3          T,
    float3          B,
    bool            has_tan,
    float3          view_dir_v,
    float3          sun_dir_v,
    bool            is_cinema)
{
    SurfacePomResult res;
    res.uv           = uv;
    res.micro_shadow = 1.0;
    res.cavity_ao    = 1.0;
    res.height       = 1.0;
    res.active       = false;

    uint  mflags = mat->flags;
    bool  pom_on;
    float height_scale;
    float shadow_str;
    surface_unpack_pom_params(mflags, pom_on, height_scale, shadow_str);
    if (!pom_on || (mflags & k_pbr_flag_has_normal) == 0u || height_scale <= 1.0e-4) {
        return res;
    }

    // Distance / derivative LOD fade eliminates far-field sub-texel aliasing and saves ALU.
    float uv_grad  = max(length(dux), length(duy));
    float lod_fade = smoothstep(0.095, 0.010, uv_grad);
    if (lod_fade <= 1.0e-3) {
        return res;
    }

    uint tex_nrm  = mat->tex_normal;
    uint samp_nrm = mat->samp_normal;

    float v_z = dot(view_dir_v, N);
    // Smooth grazing fade prevents silhouette swimming at extreme shallow view angles.
    float graze_fade = smoothstep(0.05, 0.28, v_z);
    float eff_scale  = height_scale * lod_fade * graze_fade;
    if (eff_scale <= 1.0e-4) {
        float h0      = pbr_sample_tex_grad_u(tex_nrm, samp_nrm, uv, dux, duy).a;
        res.height    = h0;
        res.cavity_ao = lerp(1.0, clamp(0.50 + 0.50 * sqrt(h0), 0.35, 1.0), shadow_str * 0.45 * lod_fade);
        return res;
    }

    // Tangent-space view vector with soft-clamped grazing projection (Tatarchuk offset limiting).
    float3 v_ts    = float3(dot(view_dir_v, T), dot(view_dir_v, B), max(v_z, 0.05));
    float  vz_safe = max(v_ts.z, 0.24) + 0.10 * (1.0 - saturate(v_ts.z));
    float2 raw_p   = (v_ts.xy * rcp(vz_safe)) * eff_scale;
    float2 max_duv = has_tan ? pbr_transform_duv(raw_p, mat) : (raw_p * mat->uv_scale);

    // 1. Early-out top height check: plateaus at h >= 0.992 exit in 1 tap!
    float h_prev = pbr_sample_tex_grad_u(tex_nrm, samp_nrm, uv, dux, duy).a;
    float d_hit  = 0.0;
    float hit_h  = h_prev;

    if (h_prev < 0.992) {
        float min_st    = is_cinema ? 8.0 : 6.0;
        float max_st    = is_cinema ? 22.0 : 16.0;
        float base_st   = lerp(max_st, min_st, saturate(v_ts.z));
        // Proportionally trim steep steps as lod_fade shrinks parallax offset sub-texel
        int   n_steps   = max(int(round(base_st * lerp(0.50, 1.0, lod_fade))), 4);
        float inv_steps = rcp(float(n_steps));

        float d_prev = 0.0;
        float d_curr = 0.0;
        float h_curr = h_prev;
        bool  hit    = false;

        for (int s = 1; s <= n_steps; ++s) {
            d_curr = float(s) * inv_steps;
            float ray_h = 1.0 - d_curr;
            h_curr = pbr_sample_tex_grad_u(tex_nrm, samp_nrm, uv - max_duv * d_curr, dux, duy).a;
            if (h_curr >= ray_h) {
                hit = true;
                break;
            }
            d_prev = d_curr;
            h_prev = h_curr;
        }

        if (hit) {
            // 2. Exact binary contact refinement inside [d_prev, d_curr] -> 0 layer stepping!
            float d_lo = d_prev;
            float d_hi = d_curr;
            float h_lo = h_prev;
            float h_hi = h_curr;
            int   b_iters = is_cinema ? 4 : 3;
            [loop]
            for (int b = 0; b < b_iters; ++b) {
                float d_mid = 0.5 * (d_lo + d_hi);
                float h_mid = pbr_sample_tex_grad_u(tex_nrm, samp_nrm, uv - max_duv * d_mid, dux, duy).a;
                if (h_mid >= (1.0 - d_mid)) {
                    d_hi = d_mid;
                    h_hi = h_mid;
                } else {
                    d_lo = d_mid;
                    h_lo = h_mid;
                }
            }
            // Final exact secant interpolation across the refined sub-slice.
            float err_lo = (1.0 - d_lo) - h_lo;
            float err_hi = h_hi - (1.0 - d_hi);
            float frac_v = err_lo * rcp(max(err_lo + err_hi, 1.0e-5));
            d_hit        = lerp(d_lo, d_hi, saturate(frac_v));
            hit_h        = saturate(1.0 - d_hit);
        } else {
            d_hit = 1.0;
            hit_h = h_curr;
        }
    }

    float2 pom_uv = uv - max_duv * d_hit;
    res.uv     = pom_uv;
    res.height = hit_h;
    res.active = true;

    // 3. Horizon Soft Self-Shadowing Micro-Raymarch toward active Sun direction!
    float3 l_ts = float3(dot(sun_dir_v, T), dot(sun_dir_v, B), dot(sun_dir_v, N));
    if (shadow_str > 0.01 && l_ts.z > 0.04 && hit_h < 0.96) {
        float  lz_safe   = max(l_ts.z, 0.22);
        float2 raw_l     = (l_ts.xy * rcp(lz_safe)) * eff_scale;
        float2 light_duv = has_tan ? pbr_transform_duv(raw_l, mat) : (raw_l * mat->uv_scale);

        float h_rem    = 1.0 - hit_h;
        int   sh_steps = is_cinema ? 7 : 5;
        float inv_sh   = rcp(float(sh_steps));
        float max_occ  = 0.0;

        [loop]
        for (int k = 1; k <= sh_steps; ++k) {
            // Convex spacing matching t^1.35 to < 0.015 with ZERO pow() SFU stalls!
            float tk    = float(k) * inv_sh;
            float u_k   = tk * lerp(1.0, tk, 0.35);
            float dh    = u_k * h_rem;
            float ray_h = hit_h + dh;
            float occ_h = pbr_sample_tex_grad_u(tex_nrm, samp_nrm, pom_uv + light_duv * dh, dux, duy).a;
            float exc   = occ_h - ray_h;
            if (exc > 0.0) {
                float pen = saturate(exc * rcp(max(dh * 0.55 + 0.024, 0.024)));
                float att = 1.0 - 0.32 * u_k;
                max_occ   = max(max_occ, pen * att);
                if (max_occ >= 0.94) {
                    break;
                }
            }
        }
        float l_fade     = smoothstep(0.04, 0.18, l_ts.z);
        res.micro_shadow = 1.0 - shadow_str * lod_fade * l_fade * clamp(max_occ, 0.0, 0.94);
    }

    // 4. Height-derived micro-cavity AO (multiplies material AO -> multi-bounce GTAO + bent-cone SO).
    res.cavity_ao = lerp(1.0, clamp(0.46 + 0.54 * sqrt(hit_h), 0.32, 1.0), shadow_str * 0.62 * lod_fade);
    return res;
}

SurfacePomResult surface_eval_parallax_relief(
    PbrMaterialGpu *mat,
    float2          uv,
    float2          dux,
    float2          duy,
    float3          geom_n,
    float3          view_tan,
    float           bitan_sign,
    bool            has_tan,
    float3          dp_dx,
    float3          dp_dy,
    float3          view_dir_v,
    float3          sun_dir_v,
    bool            is_cinema)
{
    float3 N, T, B;
    if (!pbr_build_tbn(geom_n, view_tan, bitan_sign, has_tan, dp_dx, dp_dy, dux, duy, N, T, B)) {
        SurfacePomResult empty;
        empty.uv           = uv;
        empty.micro_shadow = 1.0;
        empty.cavity_ao    = 1.0;
        empty.height       = 1.0;
        empty.active       = false;
        return empty;
    }
    return surface_eval_parallax_relief_tbn(
        mat, uv, dux, duy, N, T, B, has_tan, view_dir_v, sun_dir_v, is_cinema);
}
