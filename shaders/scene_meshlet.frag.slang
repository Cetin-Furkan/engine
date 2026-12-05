// Slang 2026 Indirect Hardware MSAA & Translucent Meshlet Fragment Shader
// Supports both legacy vertex-color solids and full Vulkan 1.4 Bindless glTF 2.0 PBR.
// Optimized for Intel Iris Xe / Vulkan 1.4:
//   - SPIR-V specialization constants dead-code-eliminate unused tiers, debug views,
//     discard/demote, multi-light loops, clearcoat/aniso/SSS, and POM.
//   - Single subgroup-uniform WaveReadLaneFirst(pbr_mat_id) dispatch eliminates 12
//     nested NonUniformResourceIndex waterfall loops, shares one TBN across POM & normal map,
//     and keeps only minimal texture-derived scalars live across the loop (zero 27-float live range!).

#define PBR_BINDLESS_SUBGROUP_UNIFORM 1

#include "scene_common.slang"
#include "lighting.slang"
#include "pbr_bindless.slang"
#include "surface/curvature_bevel.slang"
#include "surface/parallax_relief.slang"

[[vk::constant_id(0)]] const uint k_spec_tier          = 1u; // 0=Fast, 1=Realistic, 2=Cinema
[[vk::constant_id(1)]] const uint k_spec_debug         = 0u; // 0=Lit PBR, 1=Debug Views
[[vk::constant_id(2)]] const uint k_spec_alpha_discard = 1u; // 0=Solid opaque (0 discard), 1=AlphaMask/SoftCull
[[vk::constant_id(3)]] const uint k_spec_feat          = 7u; // bit0=lights, bit1=adv_mat(coat/aniso/sss), bit2=pom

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
    const bool c_tier2_plus  = (k_spec_tier >= 1u);
    const bool c_is_cinema   = (k_spec_tier >= 2u);
    const bool c_allow_debug = (k_spec_debug != 0u);
    const bool c_alpha_disc  = (k_spec_alpha_discard != 0u);
    const bool c_has_lights  = ((k_spec_feat & 1u) != 0u);
    const bool c_has_adv_mat = ((k_spec_feat & 2u) != 0u);
    const bool c_has_pom     = ((k_spec_feat & 4u) != 0u);

    // Precompute screen-space quad derivatives UNIFORMLY before ANY branch or WaveReadLaneFirst loop!
    float2 duv_raw_dx = ddx(pin.v_uv);
    float2 duv_raw_dy = ddy(pin.v_uv);
    float3 dp_dx      = ddx(pin.v_view_pos);
    float3 dp_dy      = ddy(pin.v_view_pos);

    bool eff_front = true;
    if ((pc.draw_flags & 2u) == 0u) {
        eff_front = is_front;
        if ((pin.v_inst_flags & k_scene_flag_flip_winding) != 0u) {
            eff_front = !eff_front;
        }
        if (c_alpha_disc && (pc.draw_flags & 1u) != 0u) {
            bool two_sided = (pin.v_inst_flags & k_scene_flag_two_sided) != 0u;
            if (!two_sided && !eff_front) {
                discard;
            }
        }
    }

    float3 view_nrm = eff_front ? pin.v_nrm : (-pin.v_nrm);
    bool   is_pbr   = (pin.v_pbr_mat_id != 0u && pc.pbr_mats_bda != 0ull);
    bool   has_tan  = is_pbr && (abs(pin.v_tan.w) > 0.5);
    float  tsign    = (pin.v_tan.w >= 0.0 ? 1.0 : -1.0) * (eff_front ? 1.0 : -1.0);

    // Minimal texture-derived state crossing the uniform material loop (13 floats instead of 27!)
    float3 out_nrm    = view_nrm;
    float3 out_alb    = float3(0.0);
    float3 out_emi    = float3(0.0);
    float  out_rgh    = 0.5;
    float  out_met    = 0.0;
    float  out_occ    = 1.0;
    float  out_msh    = 1.0;
    float  out_a      = 1.0;
    bool   alpha_kill = false;

    if (!is_pbr) {
        out_alb = lighting_srgb_to_linear(pin.v_rgba.rgb);
        out_emi = pin.v_emit;
        out_rgh = clamp(pin.v_roughness, 0.08, 0.98);
    } else {
        float3 geom_n = normalize(view_nrm);
        uint   mat_id = pin.v_pbr_mat_id;
        for (;;) {
            uint u_mat = WaveReadLaneFirst(mat_id);
            if (mat_id == u_mat) {
                PbrMaterialGpu *mat = &((PbrMaterialGpu *)pc.pbr_mats_bda)[u_mat];
                uint   mflags = mat->flags;
                float2 uv     = pbr_transform_uv(pin.v_uv, mat);
                float2 dux    = pbr_transform_duv(duv_raw_dx, mat);
                float2 duy    = pbr_transform_duv(duv_raw_dy, mat);

                bool   need_pom = c_has_pom && c_tier2_plus && ((mflags & k_pbr_flag_has_pom) != 0u);
                bool   need_nrm = (mflags & k_pbr_flag_has_normal) != 0u;
                float3 tbn_N = geom_n;
                float3 tbn_T = float3(1.0, 0.0, 0.0);
                float3 tbn_B = float3(0.0, 1.0, 0.0);
                bool   tbn_ok = false;
                if (need_pom || need_nrm) {
                    tbn_ok = pbr_build_tbn(
                        geom_n, pin.v_tan.xyz, tsign, has_tan, dp_dx, dp_dy, dux, duy, tbn_N, tbn_T, tbn_B);
                }

                float micro_shadow = 1.0;
                float cavity_ao    = 1.0;
                if (need_pom && tbn_ok) {
                    float3 view_dir_v, sun_dir_v;
                    bool   unused_cinema;
                    surface_view_and_sun_dirs(pc, pin.v_view_pos, view_dir_v, sun_dir_v, unused_cinema);
                    SurfacePomResult pom = surface_eval_parallax_relief_tbn(
                        mat, uv, dux, duy, tbn_N, tbn_T, tbn_B, has_tan,
                        view_dir_v, sun_dir_v, c_is_cinema);
                    uv           = pom.uv;
                    micro_shadow = pom.micro_shadow;
                    cavity_ao    = pom.cavity_ao;
                }

                float4 base_col = mat->base_color_factor * pin.v_rgba;
                if ((mflags & k_pbr_flag_has_base_tex) != 0u) {
                    base_col *= pbr_sample_tex_grad_u(mat->tex_base, mat->samp_base, uv, dux, duy);
                }

                if (c_alpha_disc && (mflags & k_pbr_flag_alpha_mask) != 0u && base_col.a < mat->alpha_cutoff) {
                    alpha_kill = true;
                }

                float  metallic   = mat->metallic_factor;
                float  roughness  = mat->roughness_factor;
                float  occlusion  = cavity_ao;
                float3 emissive   = mat->emissive_factor;
                float3 shaded_nrm = geom_n;
                float  toksvig_v  = 0.0;

                if (!alpha_kill) {
                    if ((mflags & k_pbr_flag_has_mr_tex) != 0u) {
                        float4 mr = pbr_sample_tex_grad_u(mat->tex_mr, mat->samp_mr, uv, dux, duy);
                        roughness *= mr.g;
                        metallic  *= mr.b;
                    }
                    if ((mflags & k_pbr_flag_has_occ) != 0u) {
                        float occ_s = pbr_sample_tex_grad_u(mat->tex_occ, mat->samp_occ, uv, dux, duy).r;
                        occlusion  *= lerp(1.0, occ_s, saturate(mat->occlusion_strength));
                    }
                    if ((mflags & k_pbr_flag_has_emi_tex) != 0u) {
                        emissive *= pbr_sample_tex_grad_u(mat->tex_emissive, mat->samp_emissive, uv, dux, duy).rgb;
                    }
                    if (need_nrm) {
                        float3 ts_rgb = pbr_sample_tex_grad_u(mat->tex_normal, mat->samp_normal, uv, dux, duy).rgb;
                        float  nscale = mat->normal_scale;
                        if (c_tier2_plus) {
                            toksvig_v = surface_toksvig_roughness_var(ts_rgb, nscale);
                        }
                        if (tbn_ok) {
                            shaded_nrm = pbr_perturb_normal_tbn(tbn_N, tbn_T, tbn_B, ts_rgb.rg, nscale);
                        }
                    }
                }

                out_nrm = shaded_nrm;
                out_alb = base_col.rgb;
                out_emi = emissive;
                out_rgh = sqrt(clamp(roughness * roughness + toksvig_v, 0.0012, 0.9801));
                out_met = metallic;
                out_occ = occlusion;
                out_msh = micro_shadow;
                if (c_alpha_disc) {
                    out_a = ((mflags & k_pbr_flag_alpha_blend) != 0u) ? saturate(base_col.a) : 1.0;
                }
                break;
            }
        }
    }

    // Load non-texture material scalars outside the loop (plain BDA reads, 0 waterfall, packed uint2 for adv_mat!)
    float mat_ior   = 1.5;
    bool  mat_unlit = false;
    uint2 adv_pk    = uint2(0u, 0u);
    if (is_pbr) {
        PbrMaterialGpu *mat_ro = &((PbrMaterialGpu *)pc.pbr_mats_bda)[pin.v_pbr_mat_id];
        mat_ior   = mat_ro->ior;
        mat_unlit = (mat_ro->flags & k_pbr_flag_unlit) != 0u;
        if (c_has_adv_mat) {
            adv_pk = uint2(mat_ro->coat_aniso_packed, mat_ro->sss_packed);
        }
    }

    // Tier 2/3 Kaplanyan-Hill Principal-Curvature Specular AA (computed with full active quads before discard)
    if (c_tier2_plus) {
        float3 dndx_n = ddx(out_nrm);
        float3 dndy_n = ddy(out_nrm);
        out_rgh = surface_curvature_specular_aa(out_rgh, dndx_n, dndy_n, 0.16);
        if (c_has_adv_mat && (adv_pk.x & 0xFFu) != 0u) {
            float cr_in  = float((adv_pk.x >> 8u) & 0xFFu) * (1.0 / 255.0);
            float cr_aa  = surface_curvature_specular_aa(clamp(cr_in, 0.03, 0.95), dndx_n, dndy_n, 0.10);
            uint  cr_u8  = min(uint(round(saturate(cr_aa) * 255.0)), 255u);
            adv_pk.x     = (adv_pk.x & 0xFFFF00FFu) | (cr_u8 << 8u);
        }
    }

    if (c_alpha_disc && alpha_kill) {
        discard;
    }

    PbrSurfaceFragment surf;
    surf.nrm          = out_nrm;
    surf.view_tan     = pin.v_tan.xyz;
    surf.bitan_sign   = tsign;
    surf.has_tan      = has_tan;
    surf.alb_lin      = out_alb;
    surf.emi_lin      = out_emi;
    surf.rgh          = out_rgh;
    surf.metallic     = out_met;
    surf.occlusion    = out_occ;
    surf.micro_shadow = out_msh;
    surf.ior          = mat_ior;
    surf.clearcoat    = 0.0;
    surf.coat_rgh     = 0.06;
    surf.anisotropy   = 0.0;
    surf.aniso_rot    = 0.0;
    surf.sss_color    = float3(0.0);
    surf.sss_strength = 0.0;
    surf.unlit        = mat_unlit;

    float3 col = shade_pbr_fused_ibl_spec(
        surf, is_pbr, pin.sv_pos.xy, pin.v_view_pos.z, pc.view.materials,
        g_shadow_map, g_ibl_env, g_ibl_brdf_lut, g_gi_tex, g_ssr_tex, g_shadow_depth, pin.v_cluster_id,
        c_tier2_plus, c_is_cinema, c_allow_debug, c_has_lights, c_has_adv_mat,
        true, adv_pk);
    return float4(col, c_alpha_disc ? out_a : 1.0);
}
