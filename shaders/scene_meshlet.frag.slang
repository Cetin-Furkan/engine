// Slang 2026 Indirect Hardware MSAA & Translucent Meshlet Fragment Shader
// Supports both legacy vertex-color solids and full Vulkan 1.4 Bindless glTF 2.0 PBR.

#include "scene_common.slang"
#include "lighting.slang"
#include "pbr_bindless.slang"
#include "surface/curvature_bevel.slang"
#include "surface/parallax_relief.slang"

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

struct MeshletPSIn {
    float4 sv_pos : SV_Position;
    [[vk::location(0)]] float3 v_nrm       : TEXCOORD0;
    [[vk::location(1)]] float4 v_tan       : TEXCOORD1;
    [[vk::location(2)]] float2 v_uv        : TEXCOORD2;
    [[vk::location(3)]] float4 v_rgba      : TEXCOORD3;
    [[vk::location(4)]] float3 v_emit      : TEXCOORD4;
    [[vk::location(5)]] float3 v_view_pos  : TEXCOORD5;
    [[vk::location(6)]] float  v_roughness : TEXCOORD6;
    [[vk::location(7)]] nointerpolation uint v_pbr_mat_id : TEXCOORD7;
    [[vk::location(8)]] nointerpolation uint v_inst_flags : TEXCOORD8;
    [[vk::location(9)]] nointerpolation uint v_cluster_id : TEXCOORD9;
};

[shader("fragment")]
float4 main(MeshletPSIn pin, bool is_front : SV_IsFrontFace) : SV_Target0 {
    bool eff_front = is_front;
    if ((pin.v_inst_flags & k_scene_flag_flip_winding) != 0u) {
        eff_front = !eff_front;
    }
    bool two_sided = (pin.v_inst_flags & k_scene_flag_two_sided) != 0u;
    if ((pc.draw_flags & 1u) != 0u && !two_sided && !eff_front) {
        discard;
    }

    float3 view_nrm = pin.v_nrm;
    if (!eff_front) {
        view_nrm = -view_nrm;
    }

    PbrSurfaceFragment surf;
    bool  is_pbr     = (pin.v_pbr_mat_id != 0u && pc.pbr_mats_bda != 0ull);
    bool  tier2_plus = lighting_env_is_tier2_plus(pc.view.materials);
    float out_a      = 1.0;
    float toksvig_v  = 0.0;

    if (!is_pbr) {
        surf.nrm          = view_nrm;
        surf.view_tan     = float3(1.0, 0.0, 0.0);
        surf.bitan_sign   = 1.0;
        surf.has_tan      = false;
        surf.alb_lin      = lighting_srgb_to_linear(pin.v_rgba.rgb);
        surf.emi_lin      = pin.v_emit;
        surf.rgh          = clamp(pin.v_roughness, 0.08, 0.98);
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
        PbrMaterialGpu *mat = &((PbrMaterialGpu *)pc.pbr_mats_bda)[pin.v_pbr_mat_id];
        uint   mflags = mat->flags;
        float2 uv     = pbr_transform_uv(pin.v_uv, mat);
        // Precompute screen-space gradients OUTSIDE dynamic POM loop for exact SampleGrad mip selection.
        float2 dux   = ddx(uv);
        float2 duy   = ddy(uv);
        float3 dp_dx = ddx(pin.v_view_pos);
        float3 dp_dy = ddy(pin.v_view_pos);

        float3 geom_n  = normalize(view_nrm);
        bool   has_tan = abs(pin.v_tan.w) > 0.5;
        float  tsign   = pin.v_tan.w >= 0.0 ? 1.0 : -1.0;
        if (!eff_front) {
            tsign = -tsign;
        }

        // Tier 2/3 Real Micro-Relief: Adaptive Steep POM + Binary Contact Refinement + Soft Sun Self-Shadowing!
        float micro_shadow = 1.0;
        float cavity_ao    = 1.0;
        if (tier2_plus && (mflags & k_pbr_flag_has_pom) != 0u) {
            float3 view_dir_v, sun_dir_v;
            bool   is_cinema;
            surface_view_and_sun_dirs(pc, pin.v_view_pos, view_dir_v, sun_dir_v, is_cinema);
            SurfacePomResult pom = surface_eval_parallax_relief(
                mat, uv, dux, duy, geom_n, pin.v_tan.xyz, tsign, has_tan,
                dp_dx, dp_dy, view_dir_v, sun_dir_v, is_cinema);
            uv           = pom.uv;
            micro_shadow = pom.micro_shadow;
            cavity_ao    = pom.cavity_ao;
        }

        float4 base_col = mat->base_color_factor * pin.v_rgba;
        if ((mflags & k_pbr_flag_has_base_tex) != 0u) {
            base_col *= pbr_sample_tex_grad(mat->tex_base, mat->samp_base, uv, dux, duy);
        }

        if ((mflags & k_pbr_flag_alpha_mask) != 0u && base_col.a < mat->alpha_cutoff) {
            discard;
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
        if ((mflags & k_pbr_flag_has_normal) != 0u) {
            float3 ts_rgb = pbr_sample_tex_grad(mat->tex_normal, mat->samp_normal, uv, dux, duy).rgb;
            float  nscale = mat->normal_scale;
            if (tier2_plus) {
                toksvig_v = surface_toksvig_roughness_var(ts_rgb, nscale);
            }
            shaded_nrm = pbr_perturb_normal(
                shaded_nrm, pin.v_tan.xyz, tsign, has_tan, ts_rgb.rg, nscale,
                dp_dx, dp_dy, dux, duy);
        }

        float  clearcoat, coat_rgh, aniso, aniso_rot;
        float3 sss_col;
        float  sss_str;
        pbr_unpack_coat_aniso(mat->coat_aniso_packed, clearcoat, coat_rgh, aniso, aniso_rot);
        pbr_unpack_sss(mat->sss_packed, sss_col, sss_str);

        surf.nrm          = shaded_nrm;
        surf.view_tan     = pin.v_tan.xyz;
        surf.bitan_sign   = tsign;
        surf.has_tan      = has_tan;
        surf.alb_lin      = base_col.rgb;
        surf.emi_lin      = emissive;
        surf.rgh          = sqrt(clamp(roughness * roughness + toksvig_v, 0.0012, 0.9801));
        surf.metallic     = metallic;
        surf.occlusion    = occlusion;
        surf.micro_shadow = micro_shadow;
        surf.ior          = mat->ior;
        surf.clearcoat    = clearcoat;
        surf.coat_rgh     = coat_rgh;
        surf.anisotropy   = aniso;
        surf.aniso_rot    = aniso_rot;
        surf.sss_color    = sss_col;
        surf.sss_strength = sss_str;
        surf.unlit        = (mflags & k_pbr_flag_unlit) != 0u;
        out_a             = ((mflags & k_pbr_flag_alpha_blend) != 0u) ? clamp(base_col.a, 0.0, 1.0) : 1.0;
    }

    // Tier 2/3 Kaplanyan-Hill Principal-Curvature Specular AA (silky bevel & silhouette highlights)
    float3 dndx_n = ddx(surf.nrm);
    float3 dndy_n = ddy(surf.nrm);
    if (tier2_plus) {
        surf.rgh      = surface_curvature_specular_aa(surf.rgh, dndx_n, dndy_n, 0.16);
        surf.coat_rgh = surface_curvature_specular_aa(surf.coat_rgh, dndx_n, dndy_n, 0.10);
    }

    // Single unified 3-Tier PBR+IBL+CSM/PCSS+Contact+SSR+GI call site
    float3 col = shade_pbr_fused_ibl(
        surf, is_pbr, pin.sv_pos.xy, pin.v_view_pos.z, pc.view.materials,
        g_shadow_map, g_ibl_env, g_ibl_brdf_lut, g_gi_tex, g_ssr_tex, g_shadow_depth, pin.v_cluster_id);
    return float4(col, out_a);
}
