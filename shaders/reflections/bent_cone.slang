// Slang 2026 Analytical Bent-Cone Specular Occlusion
// References:
//   - Oat & Sander (I3D 2007) / Jimenez et al. (SIGGRAPH 2016 Practical Realtime Strategies for Accurate Indirect Occlusion)
// Computes the exact spherical-cap intersection between the SSILVB unoccluded visibility cone
// (centered on the bent normal with aperture derived from VBAO) and the GGX specular reflection lobe
// cone (centered on R = reflect(-V, N) with aperture derived from roughness).
// Eliminates bright sky reflection leaks inside corners & crevices while preserving vivid reflections
// along unoccluded grazing paths!

static const float k_bc_pi = 3.14159265359;

// Exact Oat & Sander (I3D 2007) / Jimenez (SIGGRAPH 2016) spherical-cap overlap fraction:
// returns Area(Cap(r1) ∩ Cap(r2)) / Area(Cap(r1)) using direct cosine/sine identities.
float refl_cap_overlap_frac(float c1, float s1, float c2, float s2, float cd) {
    // Disjoint cones: d >= r1 + r2  <=>  cos(d) <= c1*c2 - s1*s2
    if (cd <= c1 * c2 - s1 * s2) {
        return 0.0;
    }
    float one_m_c1 = max(1.0 - c1, 1.0e-5);
    // Nested cones: d <= |r1 - r2|  <=>  cos(d) >= c1*c2 + s1*s2
    if (cd >= c1 * c2 + s1 * s2) {
        return (c1 >= c2) ? 1.0 : saturate((1.0 - c2) / one_m_c1);
    }
    // Partial overlap: Sector1 + Sector2 - 2*Triangle = 2*pi - 2*C - 2*c1*A - 2*c2*B
    float sd    = sqrt(max(1.0 - cd * cd, 1.0e-8));
    float cos_a = clamp((c2 - c1 * cd) / (s1 * sd), -1.0, 1.0);
    float cos_b = clamp((c1 - c2 * cd) / (s2 * sd), -1.0, 1.0);
    float cos_g = clamp((cd - c1 * c2) / (s1 * s2), -1.0, 1.0);

    float area = 2.0 * k_bc_pi
               - 2.0 * acos(cos_g)
               - 2.0 * c1 * acos(cos_a)
               - 2.0 * c2 * acos(cos_b);
    return clamp(area / (2.0 * k_bc_pi * one_m_c1), 0.0, 1.0);
}

// Hemisphere-normalized analytical Bent-Cone Specular Occlusion in [0..1]:
// Divides by the open-hemisphere overlap (vis = 1) so spec_occ converges C1-smoothly to 1.000
// as ao -> 1.0 across all roughnesses and grazing angles (zero contour rings on flat floors!).
float refl_bent_cone_specular_occlusion(
    float3 refl_world,
    float3 bent_world,
    float  ao,
    float  roughness)
{
    float vis = clamp(ao, 0.0, 1.0);
    if (vis >= 0.999) {
        return 1.0;
    }
    if (vis <= 0.002) {
        return 0.0;
    }

    float c2 = clamp(1.0 - vis, 0.0, 1.0);
    float s2 = sqrt(max(1.0 - c2 * c2, 1.0e-8));

    float theta_r = clamp(0.08 + roughness * roughness * 1.18, 0.08, 1.45);
    float s1, c1;
    sincos(theta_r, s1, c1);
    s1 = max(s1, 1.0e-4);

    float cd       = clamp(dot(normalize(refl_world), normalize(bent_world)), -1.0, 1.0);
    float occ_vis  = refl_cap_overlap_frac(c1, s1, c2, s2, cd);
    float occ_hemi = refl_cap_overlap_frac(c1, s1, 0.0, 1.0, max(cd, 0.0));
    return clamp(occ_vis / max(occ_hemi, 0.15), 0.0, 1.0);
}

// Smooth 2x2 bilinear normal-gated bent-normal fetch from SSILVB gi_curr_bda (view space -> world space).
// Eliminates half-res blocky stair-stepping while guarding against silhouette bleed!
float3 refl_sample_bent_normal_world(
    LightingFrameHeader *hdr,
    float4               cam_q,
    float2               sv_pos_xy,
    float3               eval_n_world)
{
    uint64_t gi_bda = hdr->gi_curr_bda;
    uint     gi_w   = hdr->gi_width;
    uint     gi_h   = hdr->gi_height;
    if (gi_bda == 0ull || gi_w == 0u || gi_h == 0u) {
        return eval_n_world;
    }
    float2 uv   = clamp(sv_pos_xy / float2(max(float(hdr->full_width), 1.0),
                                           max(float(hdr->full_height), 1.0)),
                        float2(0.0), float2(1.0));
    float2 tc   = uv * float2(float(gi_w), float(gi_h)) - float2(0.5);
    int2   base = int2(floor(tc));
    float2 f    = tc - float2(base);
    int2   maxc = int2(int(gi_w) - 1, int(gi_h) - 1);

    LightingGiTexel *grid = (LightingGiTexel *)gi_bda;
    float3 b_acc = float3(0.0);
    float  w_acc = 0.0;

    [unroll]
    for (int dy = 0; dy <= 1; ++dy) {
        [unroll]
        for (int dx = 0; dx <= 1; ++dx) {
            int2 p = clamp(base + int2(dx, dy), int2(0), maxc);
            LightingGiTexel tex = grid[uint(p.y) * gi_w + uint(p.x)];
            if (tex.view_z <= -1.0e19) {
                continue;
            }
            float3 tn_v  = lighting_unpack_oct_snorm8_gpu(tex.packed_nrm_bent & 0xFFFFu);
            float3 tn_w  = lighting_q_inv_rotate(cam_q, tn_v);
            float  nd_ok = dot(tn_w, eval_n_world);
            if (nd_ok < 0.45) {
                continue;
            }
            float3 bn_v = lighting_unpack_oct_snorm8_gpu((tex.packed_nrm_bent >> 16u) & 0xFFFFu);
            float  wb   = (dx == 0 ? (1.0 - f.x) : f.x) * (dy == 0 ? (1.0 - f.y) : f.y);
            float  w    = max(wb, 0.01) * (nd_ok * nd_ok);
            b_acc += bn_v * w;
            w_acc += w;
        }
    }
    if (w_acc <= 1.0e-4) {
        return eval_n_world;
    }
    float3 bn_world = normalize(lighting_q_inv_rotate(cam_q, b_acc));
    if (dot(bn_world, eval_n_world) < 0.30) {
        return eval_n_world;
    }
    return bn_world;
}
