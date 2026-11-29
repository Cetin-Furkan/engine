// Slang 2026 Level 2+ Analytic Curvature Specular AA & VisBuf Sub-Pixel Micro-Bevel
// - Kaplanyan-Hill (2016) principal-curvature-aware specular roughness filtering eliminates
//   aliasing & sparkle along narrow beveled architectural edges and curved silhouettes.
// - Visibility-Buffer same-instance depth-continuous crease micro-bevel softens residual
//   sub-pixel hard 90-degree edges on un-beveled imported meshes without cross-object bleed.

float surface_curvature_specular_aa(float perceptual_rgh, float3 dn_dx, float3 dn_dy, float max_var) {
    float r   = clamp(perceptual_rgh, 0.03, 0.99);
    float gxx = dot(dn_dx, dn_dx);
    float gyy = dot(dn_dy, dn_dy);
    float gxy = dot(dn_dx, dn_dy);
    float tr  = gxx + gyy;
    float disc = sqrt(max((gxx - gyy) * (gxx - gyy) + 4.0 * gxy * gxy, 0.0));
    float lmax = 0.5 * (tr + disc);
    // Combined isotropic + principal-axis curvature variance suppresses oblique bevel shimmer.
    float var = min(0.35 * tr + 0.15 * lmax, max_var);
    float a2  = clamp(r * r + var, 0.0012, 0.9801);
    return sqrt(a2);
}

#ifdef SCENE_VISBUF_MICRO_BEVEL
float3 surface_visbuf_micro_bevel_normal(
    Texture2D<uint> g_vis_tex,
    int2            pix,
    uint            vis_id,
    uint            inst_id,
    SceneInstance  *inst_ptr,
    SceneDrawPush   pc,
    float           vz,
    float3          geom_n,
    out float       out_edge_var)
{
    out_edge_var = 0.0;
    if ((inst_ptr->flags & (k_scene_flag_skinned | k_scene_flag_two_sided)) != 0u) {
        return geom_n;
    }

    int2 max_px = int2(int(pc.width) - 1, int(pc.height) - 1);
    static const int2 k_offs[4] = {
        int2( 1,  0),
        int2(-1,  0),
        int2( 0,  1),
        int2( 0, -1),
    };

    float3 acc_n = float3(0.0);
    float  acc_w = 0.0;
    float  z_tol = 0.012 * abs(vz) + 2.5;

    [loop]
    for (int i = 0; i < 4; ++i) {
        int2 npix = clamp(pix + k_offs[i], int2(0, 0), max_px);
        uint nvis = g_vis_tex.Load(int3(npix, 0));
        if (nvis == vis_id) {
            continue;
        }
        uint n_inst, n_ml_id, n_prim;
        if (!scene_visbuf_unpack_id(nvis, n_inst, n_ml_id, n_prim) || n_inst != inst_id) {
            continue;
        }

        SceneInstance inst = inst_ptr[0];
        SceneMeshlet nml = ((SceneMeshlet *)pc.meshlets_bda)[n_ml_id];
        uint ntri = ((uint *)pc.triangles_bda)[nml.tri_offset + n_prim];
        uint j0 =  ntri         & 0xFFu;
        uint j1 = (ntri >>  8u) & 0xFFu;
        uint j2 = (ntri >> 16u) & 0xFFu;

        ScenePackedVertex *vbase = (ScenePackedVertex *)pc.vertices_bda;
        ScenePackedVertex q0 = vbase[nml.vert_offset + j0];

        // Fast 1-vertex pre-reject skips flat quad diagonals & smooth curved bevels immediately!
        float3 wn0 = scene_transform_normal_squash(scene_oct_decode(q0.oct_nx, q0.oct_ny), inst);
        float3 vn0 = normalize(view_rotate(pc.view.q, wn0));
        float  nd0 = dot(geom_n, vn0);
        if (nd0 >= 0.78 || nd0 <= -0.20) {
            continue;
        }

        ScenePackedVertex q1 = vbase[nml.vert_offset + j1];
        ScenePackedVertex q2 = vbase[nml.vert_offset + j2];

        float3 ln = scene_oct_decode(q0.oct_nx, q0.oct_ny)
                  + scene_oct_decode(q1.oct_nx, q1.oct_ny)
                  + scene_oct_decode(q2.oct_nx, q2.oct_ny);
        float  ln2 = dot(ln, ln);
        if (ln2 <= 1.0e-8) {
            continue;
        }
        float3 wn = scene_transform_normal_squash(ln * rsqrt(ln2), inst);
        float3 vn = normalize(view_rotate(pc.view.q, wn));
        float  nd = dot(geom_n, vn);
        // Trigger strictly on genuine hard creases (~44..98 deg); skip smooth curved fillets!
        if (nd >= 0.72 || nd <= -0.15) {
            continue;
        }

        // Strict 3D depth continuity check prevents self-occlusion normal bleed on concave silhouettes.
        float3 wp0 = scene_transform_point_squash(scene_dequantize_pos(q0, nml), inst);
        float3 wp1 = scene_transform_point_squash(scene_dequantize_pos(q1, nml), inst);
        float3 wp2 = scene_transform_point_squash(scene_dequantize_pos(q2, nml), inst);
        float3 vp0 = view_of(wp0, pc.view.q, pc.view.cam);
        float3 vp1 = view_of(wp1, pc.view.q, pc.view.cam);
        float3 vp2 = view_of(wp2, pc.view.q, pc.view.cam);
        float4 nc0 = view_ndc_persp(vp0, pc.view.zoom, pc.view.persp, pc.width, pc.height, inst.depth_bias);
        float4 nc1 = view_ndc_persp(vp1, pc.view.zoom, pc.view.persp, pc.width, pc.height, inst.depth_bias);
        float4 nc2 = view_ndc_persp(vp2, pc.view.zoom, pc.view.persp, pc.width, pc.height, inst.depth_bias);

        SceneBaryResult nb = scene_eval_barycentrics(
            nc0, nc1, nc2, float2(npix) + float2(0.5), float2(float(pc.width), float(pc.height)));
        if (!nb.valid) {
            continue;
        }
        float nvz = vp0.z * nb.lambda.x + vp1.z * nb.lambda.y + vp2.z * nb.lambda.z;
        if (abs(nvz - vz) > z_tol) {
            continue;
        }

        float w = smoothstep(0.72, 0.25, nd);
        acc_n += vn * w;
        acc_w += w;
    }

    if (acc_w > 1.0e-4) {
        float3 avg_nbr = normalize(acc_n / acc_w);
        float3 blended = normalize(geom_n + avg_nbr * 0.40);
        out_edge_var   = 0.045 * clamp(acc_w, 0.0, 1.0);
        return blended;
    }
    return geom_n;
}
#endif
