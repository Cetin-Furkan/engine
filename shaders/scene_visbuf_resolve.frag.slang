// Slang 2026 Visibility Buffer Deferred Shading & Analytical Barycentric Resolve
// Shades each visible pixel exactly once (0% 2x2 quad helper-lane waste),
// reconstructs 32B quantized BDA meshlet vertices, evaluates analytical screen-space
// barycentrics + analytical dUV/dx, dUV/dy for anisotropic SampleGrad bindless PBR,
// Kaplanyan/Toksvig geometric specular AA, hardware shadows, and writes SV_Depth.

#include "scene_common.slang"
#include "lighting.slang"
#include "pbr_bindless.slang"
#define SCENE_VISBUF_MICRO_BEVEL 1
#include "surface/curvature_bevel.slang"
#include "surface/parallax_relief.slang"

[[vk::binding(0, 0)]]
Texture2D<uint> g_vis_tex;

[[vk::binding(1, 0)]]
Sampler2DShadow g_shadow_map;

[[vk::binding(2, 0)]]
Sampler2D g_ibl_env;

[[vk::binding(3, 0)]]
Sampler2D g_ibl_brdf_lut;

[[vk::binding(4, 0)]]
Sampler2D g_gi_tex;

[[vk::binding(5, 0)]]
Sampler2D g_ssr_tex;

[[vk::binding(6, 0)]]
Sampler2D g_shadow_depth;

[[vk::push_constant]] SceneDrawPush pc;

struct ResolvePSOut {
    float4 color : SV_Target0;
    float  depth : SV_Depth;
};

[shader("fragment")]
ResolvePSOut main(float4 sv_pos : SV_Position) {
    int2 pix = int2(sv_pos.xy);
    uint vis_id = g_vis_tex.Load(int3(pix, 0));

    uint inst_id, meshlet_id, prim_id;
    if (!scene_visbuf_unpack_id(vis_id, inst_id, meshlet_id, prim_id)) {
        discard;
    }

    SceneMeshlet   ml       = ((SceneMeshlet *)pc.meshlets_bda)[meshlet_id];
    SceneInstance *inst_ptr = &((SceneInstance *)(pc.cull_slot_bda + k_slot_off_instances))[inst_id];
    uint packed_tri         = ((uint *)pc.triangles_bda)[ml.tri_offset + prim_id];

    uint i0 =  packed_tri         & 0xFFu;
    uint i1 = (packed_tri >>  8u) & 0xFFu;
    uint i2 = (packed_tri >> 16u) & 0xFFu;

    ScenePackedVertex *vbase = (ScenePackedVertex *)pc.vertices_bda;
    ScenePackedVertex pv0 = vbase[ml.vert_offset + i0];
    ScenePackedVertex pv1 = vbase[ml.vert_offset + i1];
    ScenePackedVertex pv2 = vbase[ml.vert_offset + i2];

    SceneInstance inst_val = inst_ptr[0];
    uint inst_flags  = inst_val.flags;
    uint pbr_mat_id  = inst_val.pbr_mat_id;
    SceneVertXform x0 = scene_transform_vertex_pbr(pv0, ml, inst_val, pc.cull_slot_bda, pc.view, pc.width, pc.height);
    SceneVertXform x1 = scene_transform_vertex_pbr(pv1, ml, inst_val, pc.cull_slot_bda, pc.view, pc.width, pc.height);
    SceneVertXform x2 = scene_transform_vertex_pbr(pv2, ml, inst_val, pc.cull_slot_bda, pc.view, pc.width, pc.height);

    SceneBaryResult bary = scene_eval_barycentrics(
        x0.clip, x1.clip, x2.clip, sv_pos.xy, float2(float(pc.width), float(pc.height)));
    if (!bary.valid) {
        discard;
    }

    bool eff_front = bary.front_face;
    if ((inst_flags & k_scene_flag_flip_winding) != 0u) {
        eff_front = !eff_front;
    }

    // Interpolate all vertex attributes IMMEDIATELY so x0, x1, x2 (72 GRFs) and bary die
    // BEFORE surface_visbuf_micro_bevel_normal and PBR/POM/lighting!
    float3 w   = bary.lambda;
    float3 nrm = x0.view_nrm * w.x + x1.view_nrm * w.y + x2.view_nrm * w.z;
    if (!eff_front) {
        nrm = -nrm;
    }
    float4 rgba = x0.rgba * w.x + x1.rgba * w.y + x2.rgba * w.z;
    float  vz   = x0.view_pos.z * w.x + x1.view_pos.z * w.y + x2.view_pos.z * w.z;

    float3 dn_dx = x0.view_nrm * bary.dlambda_dx.x + x1.view_nrm * bary.dlambda_dx.y + x2.view_nrm * bary.dlambda_dx.z;
    float3 dn_dy = x0.view_nrm * bary.dlambda_dy.x + x1.view_nrm * bary.dlambda_dy.y + x2.view_nrm * bary.dlambda_dy.z;

    bool   is_pbr    = (pbr_mat_id != 0u && pc.pbr_mats_bda != 0ull);
    float3 leg_emi   = float3(0.0);
    float  leg_rgh   = 0.35;
    float2 raw_uv    = float2(0.0);
    float2 raw_dux   = float2(0.0);
    float2 raw_duy   = float2(0.0);
    float3 vpos      = float3(0.0);
    float3 dp_dx     = float3(0.0);
    float3 dp_dy     = float3(0.0);
    float3 vtan      = float3(1.0, 0.0, 0.0);
    bool   has_tan   = false;
    float  tsign     = 1.0;

    if (!is_pbr) {
        leg_emi = x0.emit * w.x + x1.emit * w.y + x2.emit * w.z;
        leg_rgh = x0.roughness * w.x + x1.roughness * w.y + x2.roughness * w.z;
    } else {
        raw_uv  = x0.uv * w.x + x1.uv * w.y + x2.uv * w.z;
        raw_dux = x0.uv * bary.dlambda_dx.x + x1.uv * bary.dlambda_dx.y + x2.uv * bary.dlambda_dx.z;
        raw_duy = x0.uv * bary.dlambda_dy.x + x1.uv * bary.dlambda_dy.y + x2.uv * bary.dlambda_dy.z;
        vpos    = x0.view_pos * w.x + x1.view_pos * w.y + x2.view_pos * w.z;
        dp_dx   = x0.view_pos * bary.dlambda_dx.x + x1.view_pos * bary.dlambda_dx.y + x2.view_pos * bary.dlambda_dx.z;
        dp_dy   = x0.view_pos * bary.dlambda_dy.x + x1.view_pos * bary.dlambda_dy.y + x2.view_pos * bary.dlambda_dy.z;
        vtan    = x0.view_tan * w.x + x1.view_tan * w.y + x2.view_tan * w.z;
        has_tan = x0.has_tan && x1.has_tan && x2.has_tan;
        tsign   = eff_front ? x0.bitan_sign : -x0.bitan_sign;
    }
    float  z_ndc      = clamp(bary.z_ndc, 0.0, 1.0);
    bool   tier2_plus = lighting_env_is_tier2_plus(pc.view.materials);

    float3 geom_n   = normalize(nrm);
    float  edge_var = 0.0;
    if (tier2_plus) {
        geom_n = surface_visbuf_micro_bevel_normal(
            g_vis_tex, pix, vis_id, inst_id, inst_ptr, pc, vz, geom_n, edge_var);
    }

    uint cluster_id = (inst_id << 11u) ^ (meshlet_id + 1u);
    ResolvePSOut out;
    out.depth = z_ndc;

    PbrSurfaceFragment surf;
    if (!is_pbr) {
        float  aa_rgh = tier2_plus
                            ? surface_curvature_specular_aa(sqrt(clamp(leg_rgh * leg_rgh + edge_var, 0.0064, 0.9604)),
                                                            dn_dx, dn_dy, 0.16)
                            : leg_rgh;
        surf.nrm          = geom_n;
        surf.view_tan     = float3(1.0, 0.0, 0.0);
        surf.bitan_sign   = 1.0;
        surf.has_tan      = false;
        surf.alb_lin      = lighting_srgb_to_linear(rgba.rgb);
        surf.emi_lin      = leg_emi;
        surf.rgh          = clamp(aa_rgh, 0.08, 0.98);
        surf.metallic     = 0.0;
        surf.occlusion    = 1.0;
        surf.micro_shadow = 1.0;
        surf.ior          = 1.5;
        surf.clearcoat    = 0.0;
        surf.coat_rgh     = 0.06;
        surf.anisotropy   = 0.0;
        surf.aniso_rot    = 0.0;
        surf.sss_color    = float3(0.0);
        surf.sss_strength = 0.0;
        surf.unlit        = false;
    } else {
        // Full Bindless PBR with Analytical UV Gradients (SampleGrad — zero quad helper-lane waste!)
        PbrMaterialGpu *mat = &((PbrMaterialGpu *)pc.pbr_mats_bda)[pbr_mat_id];
        uint   mflags  = mat->flags;
        float2 uv      = pbr_transform_uv(raw_uv, mat);
        float2 dux     = pbr_transform_duv(raw_dux, mat);
        float2 duy     = pbr_transform_duv(raw_duy, mat);

        // Tier 2/3 Real Micro-Relief: Adaptive Steep POM + Binary Contact Refinement + Soft Sun Self-Shadowing!
        float micro_shadow = 1.0;
        float cavity_ao    = 1.0;
        if (tier2_plus && (mflags & k_pbr_flag_has_pom) != 0u) {
            float3 view_dir_v, sun_dir_v;
            bool   is_cinema;
            surface_view_and_sun_dirs(pc, vpos, view_dir_v, sun_dir_v, is_cinema);
            SurfacePomResult pom = surface_eval_parallax_relief(
                mat, uv, dux, duy, geom_n, vtan, tsign, has_tan,
                dp_dx, dp_dy, view_dir_v, sun_dir_v, is_cinema);
            uv           = pom.uv;
            micro_shadow = pom.micro_shadow;
            cavity_ao    = pom.cavity_ao;
        }

        float4 base_col = mat->base_color_factor * rgba;
        if ((mflags & k_pbr_flag_has_base_tex) != 0u) {
            base_col *= pbr_sample_tex_grad(mat->tex_base, mat->samp_base, uv, dux, duy);
        }

        float metallic  = mat->metallic_factor;
        float roughness = mat->roughness_factor;
        if ((mflags & k_pbr_flag_has_mr_tex) != 0u) {
            float4 mr = pbr_sample_tex_grad(mat->tex_mr, mat->samp_mr, uv, dux, duy);
            roughness *= mr.g;
            metallic  *= mr.b;
        }

        float occlusion = cavity_ao;
        if ((mflags & k_pbr_flag_has_occ) != 0u) {
            float occ_s = pbr_sample_tex_grad(mat->tex_occ, mat->samp_occ, uv, dux, duy).r;
            occlusion  *= lerp(1.0, occ_s, clamp(mat->occlusion_strength, 0.0, 1.0));
        }

        float3 emissive = mat->emissive_factor;
        if ((mflags & k_pbr_flag_has_emi_tex) != 0u) {
            emissive *= pbr_sample_tex_grad(mat->tex_emissive, mat->samp_emissive, uv, dux, duy).rgb;
        }

        float3 shaded_nrm = geom_n;
        float  toksvig_v  = 0.0;
        if ((mflags & k_pbr_flag_has_normal) != 0u) {
            float3 ts_rgb = pbr_sample_tex_grad(mat->tex_normal, mat->samp_normal, uv, dux, duy).rgb;
            float  nscale = mat->normal_scale;
            if (tier2_plus) {
                toksvig_v = surface_toksvig_roughness_var(ts_rgb, nscale);
            }
            shaded_nrm = pbr_perturb_normal(
                shaded_nrm, vtan, tsign, has_tan, ts_rgb.rg, nscale,
                dp_dx, dp_dy, dux, duy);
        }

        float  clearcoat, coat_rgh, aniso, aniso_rot;
        float3 sss_col;
        float  sss_str;
        pbr_unpack_coat_aniso(mat->coat_aniso_packed, clearcoat, coat_rgh, aniso, aniso_rot);
        pbr_unpack_sss(mat->sss_packed, sss_col, sss_str);

        float rgh_bevel = sqrt(clamp(roughness * roughness + edge_var + toksvig_v, 0.0012, 0.9801));
        surf.nrm          = shaded_nrm;
        surf.view_tan     = vtan;
        surf.bitan_sign   = tsign;
        surf.has_tan      = has_tan;
        surf.alb_lin      = base_col.rgb;
        surf.emi_lin      = emissive;
        surf.rgh          = tier2_plus ? surface_curvature_specular_aa(rgh_bevel, dn_dx, dn_dy, 0.16) : roughness;
        surf.metallic     = metallic;
        surf.occlusion    = occlusion;
        surf.micro_shadow = micro_shadow;
        surf.ior          = mat->ior;
        surf.clearcoat    = clearcoat;
        surf.coat_rgh     = tier2_plus ? surface_curvature_specular_aa(coat_rgh, dn_dx, dn_dy, 0.10) : coat_rgh;
        surf.anisotropy   = aniso;
        surf.aniso_rot    = aniso_rot;
        surf.sss_color    = sss_col;
        surf.sss_strength = sss_str;
        surf.unlit        = (mflags & k_pbr_flag_unlit) != 0u;
    }

    // Single unified 3-Tier PBR+IBL+CSM/PCSS+Contact+SSR+GI call site
    out.color = float4(shade_pbr_fused_ibl(
        surf, is_pbr, sv_pos.xy, vz, pc.view.materials,
        g_shadow_map, g_ibl_env, g_ibl_brdf_lut, g_gi_tex, g_ssr_tex, g_shadow_depth, cluster_id), 1.0);
    return out;
}
