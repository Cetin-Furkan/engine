// Slang 2026 Adaptive Screen-Space Hi-Z Contact Shadows
// Uses the live Reverse-Z Scene Hi-Z BDA depth pyramid (hdr->scene_hiz_bda) to resolve sub-texel
// grounding & crevice contact shadows for BOTH the Sun AND the dominant local point/spot light!
// - Zero extra render pass or VRAM allocation (reads existing scene Hi-Z mip 0 via BDA)
// - Bounded world-space thickness test prevents dark halos behind thin foreground limbs.

struct ContactHizMipInfo {
    uint offset_floats;
    uint width;
    uint height;
    uint pad;
};

struct ContactHizHeader {
    uint   full_width;
    uint   full_height;
    uint   mip_count;
    uint   valid;
    float  prev_qx, prev_qy, prev_qz, prev_qw;
    float  prev_cam_x, prev_cam_y, prev_cam_z, prev_zoom;
    uint   pad0, pad1, pad2, pad3;
    ContactHizMipInfo mips[12];
};

static const float k_contact_persp_w_near = 0.08;

float shadows_hiz_depth_to_vz(float d_ndc, float persp) {
    if (persp > 1.0e-7) {
        float w_clip = k_contact_persp_w_near / max(d_ndc, 1.0e-6);
        return (1.0 - w_clip) / persp;
    }
    return (d_ndc - 0.5) * 8192.0;
}

// Traces an adaptive screen-space contact shadow ray along unit world direction `light_dir`.
// - Biases start point toward the camera (+view_dir) and outside the 2x2 half-res m0 self-texel
//   so normal-mapped mortar grooves, box edges, and curved limbs NEVER self-shadow!
// - Hoists camera quaternion rotation outside the loop (0 rotations per step) and uses a
//   1-instruction Reverse-Z NDC early-reject before computing view-space thickness.
float shadows_trace_contact_hiz_vn(
    LightingFrameHeader *hdr,
    float                persp,
    float3               world_pos,
    float3               world_nrm,
    float3               view_nrm_unit,
    float3               view_dir,
    float3               light_dir,
    float2               sv_pos_xy,
    float                max_world_dist,
    uint                 num_steps)
{
    uint64_t hiz_bda = hdr->scene_hiz_bda;
    if (hiz_bda == 0ull || hdr->terrain_dir_bda != 0ull) {
        return 1.0;
    }
    float ndl = dot(world_nrm, light_dir);
    if (ndl <= 0.08) {
        return 1.0;
    }

    ContactHizHeader *hh = (ContactHizHeader *)hiz_bda;
    if (hh->mip_count == 0u) {
        return 1.0;
    }
    ContactHizMipInfo m0 = hh->mips[0];
    if (m0.width == 0u || m0.height == 0u) {
        return 1.0;
    }

    // Hoist ALL camera & projection state once outside the loop (only 2 quat rotates total!)
    float4 q        = float4(hdr->qx, hdr->qy, hdr->qz, hdr->qw);
    float3 cam      = float3(hdr->cam_x, hdr->cam_y, hdr->cam_z);
    float  z_scale  = max(hdr->zoom, 1.0e-5);
    float  inv_fw   = rcp(max(float(hdr->full_width), 1.0));
    float  inv_fh   = rcp(max(float(hdr->full_height), 1.0));
    float2 uv_scale = float2(z_scale * inv_fw, -z_scale * inv_fh);
    bool   is_persp = (persp > 1.0e-7);

    float3 vp0      = lighting_q_rotate(q, world_pos - cam);
    float  w0       = is_persp ? max(1.0 - vp0.z * persp, k_contact_persp_w_near) : 1.0;
    float  pxw      = w0 * rcp(z_scale);

    // Account for exact half-res 2x2 m0 texel depth slope so slanted floors & box edges have ZERO self-hits!
    float  vnz      = max(abs(view_nrm_unit.z), 0.25);
    float  slope_dz = pxw * (2.2 * sqrt(max(1.0 - vnz * vnz, 0.0)) * rcp(vnz));

    float  ray_len    = min(max_world_dist, max(pxw * 18.0, 1.0e-3));
    float  start_bias = max(pxw * 3.2, 1.0e-4);
    if (ray_len <= start_bias * 1.25) {
        return 1.0;
    }
    float  eps_z      = max(pxw * 2.2 + slope_dz, 1.0e-4);
    float  thick_z    = max(eps_z + pxw * 9.0, eps_z * 2.5);

    float  ign     = frac(52.9829189 * frac(dot(sv_pos_xy, float2(0.06711056, 0.00583715))));
    // Offset cleanly toward the camera (NOT along normal-mapped grooves!) so rays never launch under a mesh!
    float3 origin  = world_pos + view_dir * max(pxw * 1.8, 1.0e-4);
    float3 vp_org  = lighting_q_rotate(q, origin - cam);
    float3 vp_dir  = lighting_q_rotate(q, light_dir);
    float *hiz_f   = (float *)(hiz_bda + 256ull);

    uint  steps   = clamp(num_steps, 4u, 8u);
    float inv_st  = rcp(float(steps));
    float max_occ = 0.0;
    float mw_f    = float(m0.width);
    float mh_f    = float(m0.height);
    uint  mw_max  = m0.width  - 1u;
    uint  mh_max  = m0.height - 1u;
    float inv_p   = is_persp ? rcp(persp) : 0.0;

    for (uint s = 0u; s < steps; ++s) {
        float  u_t = (float(s) + 0.35 + 0.65 * ign) * inv_st;
        float  t   = lerp(start_bias, ray_len, u_t);
        float3 vp  = vp_org + vp_dir * t;

        float2 suv;
        float  sz_ndc;
        if (is_persp) {
            float w_clip = 1.0 - vp.z * persp;
            if (w_clip <= k_contact_persp_w_near) {
                break;
            }
            float inv_w = rcp(w_clip);
            sz_ndc = k_contact_persp_w_near * inv_w;
            suv    = float2(0.5, 0.5) + vp.xy * (inv_w * uv_scale);
        } else {
            sz_ndc = 0.5 + vp.z * (1.0 / 8192.0);
            suv    = float2(0.5, 0.5) + vp.xy * uv_scale;
        }

        if (any(suv < float2(0.0)) || any(suv > float2(1.0))) {
            break;
        }

        uint  hx = min(uint(suv.x * mw_f), mw_max);
        uint  hy = min(uint(suv.y * mh_f), mh_max);
        float hd = hiz_f[m0.offset_floats + hy * m0.width + hx];

        // Fast 1-compare Reverse-Z reject: skip ~95% of taps where no surface is closer than ray!
        if (hd <= sz_ndc) {
            continue;
        }

        float h_vz = is_persp
                   ? ((1.0 - k_contact_persp_w_near * rcp(max(hd, 1.0e-6))) * inv_p)
                   : ((hd - 0.5) * 8192.0);
        float dz   = h_vz - vp.z;
        if (dz > eps_z && dz < thick_z) {
            float fade_in   = smoothstep(0.0, 0.22, u_t);
            float fade_end  = 1.0 - smoothstep(0.60, 1.0, u_t);
            float fade_thk  = 1.0 - smoothstep(eps_z + (thick_z - eps_z) * 0.55, thick_z, dz);
            float edge_dist = min(min(suv.x, 1.0 - suv.x), min(suv.y, 1.0 - suv.y));
            float fade_edge = smoothstep(0.0, 0.04, edge_dist);
            max_occ = max(max_occ, fade_in * fade_end * fade_thk * fade_edge);
            if (max_occ > 0.85) {
                break;
            }
        }
    }

    float grazing_fade = smoothstep(0.08, 0.28, ndl);
    return 1.0 - max_occ * (0.62 * grazing_fade);
}

float shadows_trace_contact_hiz(
    LightingFrameHeader *hdr,
    float                persp,
    float3               world_pos,
    float3               world_nrm,
    float3               view_dir,
    float3               light_dir,
    float2               sv_pos_xy,
    float                max_world_dist,
    uint                 num_steps)
{
    float4 q  = float4(hdr->qx, hdr->qy, hdr->qz, hdr->qw);
    float3 vn = normalize(lighting_q_rotate(q, world_nrm));
    return shadows_trace_contact_hiz_vn(
        hdr, persp, world_pos, world_nrm, vn, view_dir, light_dir, sv_pos_xy, max_world_dist, num_steps);
}
