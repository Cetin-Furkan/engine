#include "lighting/lighting.h"
#include <math.h>
#include <stdbit.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int s_failures = 0;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            fprintf(stderr, "  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));    \
            s_failures++;                                                          \
        }                                                                          \
    } while (0)

static void test_fp16_and_rgb9e5_codecs(void) {
    // IEEE 754 fp16 exact & subnormal checks
    CHECK(lighting_f32_to_f16(0.0f) == 0x0000u, "fp16 +0.0");
    CHECK(lighting_f32_to_f16(1.0f) == 0x3C00u, "fp16 +1.0");
    CHECK(lighting_f32_to_f16(-2.0f) == 0xC000u, "fp16 -2.0");
    CHECK(fabsf(lighting_f16_to_f32(lighting_f32_to_f16(0.00003f)) - 0.00003f) < 1.0e-5f,
          "fp16 subnormal round-trip");

    // Khronos RGB9E5 HDR codec checks across 6 orders of magnitude
    CHECK(lighting_pack_rgb9e5(0.0f, 0.0f, 0.0f) == 0u, "rgb9e5 zero");
    CHECK(lighting_pack_rgb9e5(-5.0f, -1.0f, 0.0f) == 0u, "rgb9e5 negative clamp");

    const float hdr_cases[4][3] = {
        { 0.004f, 0.002f, 0.001f },
        { 0.85f,  0.42f,  0.18f  },
        { 12.5f,  3.75f,  0.50f  },
        { 420.0f, 180.0f, 64.0f  },
    };
    for (int i = 0; i < 4; ++i) {
        uint32_t packed = lighting_pack_rgb9e5(hdr_cases[i][0], hdr_cases[i][1], hdr_cases[i][2]);
        float dec[3] = {0};
        lighting_unpack_rgb9e5(packed, dec);
        float peak = hdr_cases[i][0];
        for (int c = 0; c < 3; ++c) {
            CHECK(fabsf(dec[c] - hdr_cases[i][c]) <= peak * 0.01f + 1.0e-4f,
                  "rgb9e5 HDR relative precision <= 1%");
        }
    }
}

static void test_octahedral_normal_codecs(void) {
    // Test all 8 octants + cardinal axes for both snorm16 and snorm8 octahedral codecs
    for (int ix = -2; ix <= 2; ++ix) {
        for (int iy = -2; iy <= 2; ++iy) {
            for (int iz = -2; iz <= 2; ++iz) {
                if (ix == 0 && iy == 0 && iz == 0) {
                    continue;
                }
                float nx = (float)ix;
                float ny = (float)iy;
                float nz = (float)iz;
                float len = sqrtf(nx * nx + ny * ny + nz * nz);
                nx /= len;
                ny /= len;
                nz /= len;

                float d16[3] = {0};
                float d8[3]  = {0};
                lighting_unpack_oct_snorm16(lighting_pack_oct_snorm16(nx, ny, nz), d16);
                lighting_unpack_oct_snorm8(lighting_pack_oct_snorm8(nx, ny, nz), d8);

                float dot16 = nx * d16[0] + ny * d16[1] + nz * d16[2];
                float dot8  = nx * d8[0]  + ny * d8[1]  + nz * d8[2];
                CHECK(dot16 > 0.9998f, "oct_snorm16 angular fidelity across all 8 octants");
                CHECK(dot8  > 0.994f,  "oct_snorm8 angular fidelity across all 8 octants");
            }
        }
    }
}

static void test_ssilvb_32bit_visibility_bitmask(void) {
    // 1. Exact bitmask span encoding
    CHECK(lighting_ssilvb_sector_mask(0.0f, 0.0f)   == 0x00000000u, "empty span");
    CHECK(lighting_ssilvb_sector_mask(0.0f, 1.0f)   == 0xFFFFFFFFu, "full hemisphere span");
    CHECK(lighting_ssilvb_sector_mask(0.0f, 0.25f)  == 0x000000FFu, "low 8 sectors");
    CHECK(lighting_ssilvb_sector_mask(0.25f, 0.50f) == 0x0000FF00u, "mid-low 8 sectors");
    CHECK(lighting_ssilvb_sector_mask(0.75f, 1.0f)  == 0xFF000000u, "top 8 sectors");

    // 2. Thin foreground occluder pass-through (critical 2026 SSILVB property over legacy HBAO/GTAO):
    // A thin floating pole at (+10, 0, +16) with thickness 3.0 occludes a narrow bit band,
    // leaving the lower horizon bits OPEN so a background lit wall at (+30, 0, +8) STILL
    // transfers indirect bounce light underneath the floating pole!
    const float nrm_up[3] = { 0.0f, 0.0f, 1.0f };
    const LightingSsilvbSample pole_only[1] = {
        {
            .delta_view  = { 10.0f, 0.0f, 16.0f },
            .normal_view = { -1.0f, 0.0f,  0.0f },
            .radiance    = {  0.0f, 0.0f,  0.0f }, // dark foreground pole
        },
    };
    const LightingSsilvbSample pole_plus_bg_wall[2] = {
        pole_only[0],
        {
            .delta_view  = { 30.0f, 0.0f,  8.0f },
            .normal_view = { -1.0f, 0.0f,  0.0f },
            .radiance    = {  4.0f, 2.0f,  1.0f }, // bright sunlit wall behind & below pole!
        },
    };

    LightingSsilvbSliceResult r_pole = lighting_ssilvb_eval_slice(nrm_up, 1.0f, 0.0f, 3.0f, pole_only, 1u);
    LightingSsilvbSliceResult r_both = lighting_ssilvb_eval_slice(nrm_up, 1.0f, 0.0f, 3.0f, pole_plus_bg_wall, 2u);

    CHECK(stdc_count_ones_ui(r_pole.vis_mask) > 0u && stdc_count_ones_ui(r_pole.vis_mask) < 12u,
          "thin foreground pole occupies only a narrow angular sector band");
    CHECK(r_both.visibility < r_pole.visibility,
          "adding background wall monotonically decreases unoccluded visibility");
    CHECK(r_both.indirect_rgb[0] > 0.15f,
          "SSILVB bitmask lets background bounce light pass underneath thin foreground occluder!");
    CHECK(r_both.bent_tilt < -0.05f,
          "bent normal tilts away from +X occluders toward unoccluded -X hemisphere");

    // 3. Duplicate / shadowed sample energy conservation:
    // A second wall directly behind an already-thick occluding wall in the SAME angular bits
    // must contribute ZERO newly_occluded bounce!
    const LightingSsilvbSample thick_front_and_hidden_back[2] = {
        {
            .delta_view  = { 10.0f, 0.0f, 12.0f },
            .normal_view = { -1.0f, 0.0f,  0.0f },
            .radiance    = {  1.0f, 0.0f,  0.0f },
        },
        {
            .delta_view  = { 20.0f, 0.0f, 10.0f },
            .normal_view = { -1.0f, 0.0f,  0.0f },
            .radiance    = {  0.0f, 50.0f, 0.0f }, // completely hidden behind thick front wall!
        },
    };
    LightingSsilvbSliceResult r_occ = lighting_ssilvb_eval_slice(
        nrm_up, 1.0f, 0.0f, 40.0f, thick_front_and_hidden_back, 2u);
    CHECK(r_occ.indirect_rgb[0] > 0.0f && r_occ.indirect_rgb[1] == 0.0f,
          "hidden sample behind thick front wall contributes zero leaked green radiance");
}

static void test_hrc_cascade_merge_and_multibounce(void) {
    // Opaque near interval (beta = 0) completely blocks far cascade radiance (zero light leak!)
    const float near_opaque[3] = { 0.4f, 0.2f, 0.1f };
    const float far_bright[3]  = { 99.0f, 99.0f, 99.0f };
    float out[3] = {0};
    lighting_hrc_merge_ray(near_opaque, 0.0f, far_bright, far_bright, out);
    CHECK(fabsf(out[0] - 0.4f) < 1.0e-6f && fabsf(out[1] - 0.2f) < 1.0e-6f,
          "HRC beta=0 completely blocks far-cascade light leaks");

    // Transparent near interval (beta = 1) preserves exact solid-angle average of child rays
    const float zero_r[3] = { 0.0f, 0.0f, 0.0f };
    const float c_a[3]    = { 1.2f, 0.4f, 0.2f };
    const float c_b[3]    = { 0.8f, 0.6f, 0.6f };
    lighting_hrc_merge_ray(zero_r, 1.0f, c_a, c_b, out);
    CHECK(fabsf(out[0] - 1.0f) < 1.0e-6f &&
          fabsf(out[1] - 0.5f) < 1.0e-6f &&
          fabsf(out[2] - 0.4f) < 1.0e-6f,
          "HRC beta=1 preserves exact average of bifurcated child rays");

    // Jimenez multi-bounce AO preserves boundary endpoints V=0 -> 0, V=1 -> 1, and boosts midtones
    const float red_alb[3] = { 0.9f, 0.1f, 0.1f };
    float mb0[3], mb1[3], mb_half[3];
    lighting_gtao_multibounce(0.0f, red_alb, mb0);
    lighting_gtao_multibounce(1.0f, red_alb, mb1);
    lighting_gtao_multibounce(0.5f, red_alb, mb_half);
    CHECK(mb0[0] == 0.0f && fabsf(mb1[0] - 1.0f) < 1.0e-3f, "GTAO multibounce endpoints");
    CHECK(mb_half[0] > 0.65f && mb_half[0] > mb_half[1], "GTAO multibounce chromatic lift");
}

static void test_rotated_proxy_ray_oracles(void) {
    const float alb[3] = { 0.7f, 0.5f, 0.3f };
    const float emi[3] = { 1.5f, 0.8f, 0.2f };

    // 1. Pitched & yawed OBB intersection + unit outward normal check
    LightingProxy obb = {0};
    const float center[3] = { 40.0f, -25.0f, 120.0f };
    const float ext[3]    = { 60.0f,  60.0f,  60.0f };
    lighting_proxy_fill(&obb, LIGHTING_PROXY_OBB, center, ext, 0.48f, 0.65f, 0.36f, alb, emi);

    const float ro[3] = { 40.0f, -25.0f, 320.0f };
    const float rd[3] = {  0.0f,   0.0f,  -1.0f };
    float t_hit = 0.0f;
    float n_hit[3] = {0};
    bool hit = lighting_ray_proxy_interval(ro, rd, 1.0f, 500.0f, &obb, &t_hit, n_hit);
    CHECK(hit && t_hit > 90.0f && t_hit < 200.0f, "rotated OBB ray hit distance valid");
    float nlen = sqrtf(n_hit[0] * n_hit[0] + n_hit[1] * n_hit[1] + n_hit[2] * n_hit[2]);
    CHECK(fabsf(nlen - 1.0f) < 1.0e-4f && n_hit[2] > 0.2f, "rotated OBB outward unit normal");

    // Interval clipping check: [1.0, t_hit - 5.0] must miss!
    CHECK(!lighting_ray_proxy_interval(ro, rd, 1.0f, t_hit - 5.0f, &obb, nullptr, nullptr),
          "HRC interval [t_min, t_max] clips hits beyond t_max");

    // 2. Squashed ellipsoid intersection check
    LightingProxy ell = {0};
    const float e_rad[3] = { 90.0f, 90.0f, 45.0f }; // 2:1 Z-squashed sphere
    lighting_proxy_fill(&ell, LIGHTING_PROXY_ELLIPSOID, center, e_rad, 0.0f, 0.0f, 0.25f, alb, emi);
    float t_ell = 0.0f;
    float n_ell[3] = {0};
    CHECK(lighting_ray_proxy_interval(ro, rd, 1.0f, 500.0f, &ell, &t_ell, n_ell),
          "squashed ellipsoid hit");
    CHECK(fabsf(t_ell - (320.0f - (120.0f + 45.0f))) < 1.0e-3f && n_ell[2] > 0.999f,
          "squashed ellipsoid exact Z-apex intersection at z = center.z + rz");

    // 3. Full 3D quaternion OBB (45-deg roll around Z + 90-deg pitch) — zero AABB inflation
    LightingProxy qobb = {0};
    const float q_roll45[4] = { 0.0f, 0.0f, sinf(0.39269908f), cosf(0.39269908f) };
    const float c_zero[3]   = { 0.0f, 0.0f, 0.0f };
    const float obb_ext[3]  = { 100.0f, 20.0f, 40.0f };
    lighting_proxy_fill_quat(&qobb, LIGHTING_PROXY_OBB, c_zero, obb_ext, q_roll45, 0.35f, alb, emi);
    // Point (0, 65, 0) is inside the world AABB of the rolled 100x20 bar (~85x85) but OUTSIDE the tight OBB!
    const float ro_miss[3] = { 0.0f, 65.0f, 200.0f };
    CHECK(!lighting_ray_proxy_interval(ro_miss, rd, 1.0f, 500.0f, &qobb, nullptr, nullptr),
          "3D quaternion OBB rejects corner outside tight rotated box (no AABB ballooning)");
    const float ro_hit_bar[3] = { 50.0f, 50.0f, 200.0f }; // rotated local X=(50*sqrt2,0) inside [-100,100]x[-20,20]
    float t_qobb = 0.0f;
    float n_qobb[3] = {0};
    CHECK(lighting_ray_proxy_interval(ro_hit_bar, rd, 1.0f, 500.0f, &qobb, &t_qobb, n_qobb) &&
          fabsf(t_qobb - 160.0f) < 1.0e-2f && n_qobb[2] > 0.999f,
          "3D quaternion OBB hits exact rotated bar face");

    // 4. Hollow Torus proxy (R=70, r=26, rotated 90 deg around X so ring lies in world XY plane)
    LightingProxy tor = {0};
    const float q_rx90[4] = { sinf(0.78539816f), 0.0f, 0.0f, cosf(0.78539816f) };
    const float t_ext[3]  = { 70.0f, 26.0f, 0.0f };
    lighting_proxy_fill_quat(&tor, LIGHTING_PROXY_TORUS, c_zero, t_ext, q_rx90, 0.30f, alb, emi);
    const float ro_hole[3] = { 0.0f, 0.0f, 200.0f };
    CHECK(!lighting_ray_proxy_interval(ro_hole, rd, 1.0f, 500.0f, &tor, nullptr, nullptr),
          "torus proxy is genuinely hollow (ray through center hole misses cleanly)");
    const float ro_ring[3] = { 70.0f, 0.0f, 200.0f };
    float t_tor = 0.0f;
    float n_tor[3] = {0};
    CHECK(lighting_ray_proxy_interval(ro_ring, rd, 1.0f, 500.0f, &tor, &t_tor, n_tor) &&
          fabsf(t_tor - (200.0f - 26.0f)) < 0.1f && n_tor[2] > 0.99f,
          "torus proxy hits exact ring tube crest with outward normal");

    // 5. Cylinder proxy (rx=40, hy=60, rz=40, rotated 90 deg around X -> axis along world +Z)
    LightingProxy cyl = {0};
    const float cyl_ext[3] = { 40.0f, 60.0f, 40.0f };
    lighting_proxy_fill_quat(&cyl, LIGHTING_PROXY_CYLINDER, c_zero, cyl_ext, q_rx90, 0.30f, alb, emi);
    float t_cyl = 0.0f;
    float n_cyl[3] = {0};
    CHECK(lighting_ray_proxy_interval(ro_hole, rd, 1.0f, 500.0f, &cyl, &t_cyl, n_cyl) &&
          fabsf(t_cyl - (200.0f - 60.0f)) < 1.0e-2f && n_cyl[2] > 0.999f,
          "cylinder proxy hits rotated top cap at exact z = +hy");
    const float ro_cyl_side[3] = { 200.0f, 0.0f, 10.0f };
    const float rd_mx[3]       = { -1.0f, 0.0f, 0.0f };
    CHECK(lighting_ray_proxy_interval(ro_cyl_side, rd_mx, 1.0f, 500.0f, &cyl, &t_cyl, n_cyl) &&
          fabsf(t_cyl - (200.0f - 40.0f)) < 1.0e-2f && n_cyl[0] > 0.999f,
          "cylinder proxy hits curved side wall at exact x = +rx");

    // 6. Cone proxy (base r=50, half_h=50, apex at local +Y -> rotated 90 deg around X -> apex at world +Z)
    LightingProxy cone = {0};
    const float cone_ext[3] = { 50.0f, 50.0f, 50.0f };
    lighting_proxy_fill_quat(&cone, LIGHTING_PROXY_CONE, c_zero, cone_ext, q_rx90, 0.30f, alb, emi);
    // At z = 0 (midpoint between apex +50 and base -50), cone radius is exactly 25.0!
    const float ro_cone_mid[3] = { 200.0f, 0.0f, 0.0f };
    float t_cone = 0.0f;
    float n_cone[3] = {0};
    CHECK(lighting_ray_proxy_interval(ro_cone_mid, rd_mx, 1.0f, 500.0f, &cone, &t_cone, n_cone) &&
          fabsf(t_cone - (200.0f - 25.0f)) < 0.05f && n_cone[0] > 0.85f && n_cone[2] > 0.35f,
          "cone proxy tapers accurately to r/2 at midpoint with upward-sloped normal");
    // Near apex (z = +40, cone radius = 5), ray at (0, 20, 40) along -X must miss!
    const float ro_cone_miss[3] = { 200.0f, 20.0f, 40.0f };
    CHECK(!lighting_ray_proxy_interval(ro_cone_miss, rd_mx, 1.0f, 500.0f, &cone, nullptr, nullptr),
          "cone proxy misses empty air beside narrow apex");
}

static void test_scene_geom_abi_layout(void) {
    CHECK(sizeof(LightingSceneGeom) == 64u, "LightingSceneGeom must stay 64 bytes");
    CHECK(sizeof(LightingFrameHeader) == 256u, "LightingFrameHeader must stay 256 bytes");
    CHECK(sizeof(LightingLightGpu) == 64u, "LightingLightGpu must be 64 bytes");
    CHECK(sizeof(LightingExtBlock) == 512u, "LightingExtBlock must be 512 bytes");
    CHECK(offsetof(LightingFrameHeader, scene_geom_bda) == 240u, "scene_geom_bda offset == 240");
    CHECK(offsetof(LightingFrameHeader, scene_inst_count) == 248u, "scene_inst_count offset == 248");
    CHECK(offsetof(LightingFrameHeader, scene_flags) == 252u, "scene_flags offset == 252");
    CHECK(K_LIGHTING_SCENE_OFFSET == 10496u, "K_LIGHTING_SCENE_OFFSET == 10496");
    CHECK(K_LIGHTING_BOUNDS_OFFSET == 10560u, "K_LIGHTING_BOUNDS_OFFSET == 10560");
    CHECK(K_LIGHTING_ENV_SLICE_SIZE == 12608u, "K_LIGHTING_ENV_SLICE_SIZE == 12608");
    CHECK(K_LIGHTING_EXT_OFFSET == 12800u, "K_LIGHTING_EXT_OFFSET == 12800");
    CHECK(K_LIGHTING_LIGHTS_OFFSET == 13312u, "K_LIGHTING_LIGHTS_OFFSET == 13312");
    CHECK(K_LIGHTING_ENV_ALLOC_STRIDE == 21504u, "K_LIGHTING_ENV_ALLOC_STRIDE == 21504");
    CHECK(LIGHTING_DEBUG_CASCADES == 9u && LIGHTING_DEBUG_COUNT == 10u,
          "CSM cascade debug view enum registered");
}

static void test_sky_ibl_csm_and_lights(void) {
    // 1. Octahedral environment map codec exact round-trip across all 8 octants + poles
    for (int ix = -2; ix <= 2; ++ix) {
        for (int iy = -2; iy <= 2; ++iy) {
            for (int iz = -2; iz <= 2; ++iz) {
                if (ix == 0 && iy == 0 && iz == 0) continue;
                float d[3] = { (float)ix, (float)iy, (float)iz };
                float l = sqrtf(d[0]*d[0] + d[1]*d[1] + d[2]*d[2]);
                d[0] /= l; d[1] /= l; d[2] /= l;
                float uv[2] = {0};
                float dec[3] = {0};
                lighting_oct_env_encode(d, uv);
                CHECK(uv[0] >= 0.0f && uv[0] <= 1.0f && uv[1] >= 0.0f && uv[1] <= 1.0f,
                      "oct env UV inside [0, 1]");
                lighting_oct_env_decode(uv[0], uv[1], dec);
                float dot = d[0]*dec[0] + d[1]*dec[1] + d[2]*dec[2];
                CHECK(dot > 0.99995f, "oct env encode/decode exact across all octants");
            }
        }
    }

    // 2. Physical Sun direction & elevation color shift (sunset warmer than noon)
    float s_low[3], s_high[3], c_low[3], c_high[3];
    lighting_sun_dir_from_angles(0.10f, 0.5f, s_low);
    lighting_sun_dir_from_angles(1.10f, 0.5f, s_high);
    CHECK(fabsf(s_low[0]*s_low[0] + s_low[1]*s_low[1] + s_low[2]*s_low[2] - 1.0f) < 1.0e-5f,
          "low sun dir unit length");
    CHECK(s_high[2] > s_low[2] + 0.6f, "higher elevation gives larger sun.z");
    lighting_sun_color_from_elev(0.10f, c_low);
    lighting_sun_color_from_elev(1.10f, c_high);
    CHECK((c_low[0] / fmaxf(c_low[2], 1.0e-4f)) > (c_high[0] / fmaxf(c_high[2], 1.0e-4f)),
          "low sun elevation shifts spectrum warmer (higher R/B ratio)");

    // 3. Analytic light builders (Point, Spot, Directional)
    LightingLightGpu lp = {0}, ls = {0}, ld = {0};
    const float p[3] = { 10.0f, 20.0f, 30.0f };
    const float dir[3] = { 0.0f, 0.0f, -2.0f };
    const float col[3] = { 1.0f, 0.5f, 0.25f };
    lighting_light_fill_point(&lp, p, col, 10.0f, 500.0f, 12.0f, 7u);
    CHECK(lp.kind == LIGHTING_LIGHT_POINT && fabsf(lp.color[0] - 10.0f) < 1.0e-4f && lp.range == 500.0f && lp.entity_id == 7u,
          "point light builder fields");

    lighting_light_fill_spot(&ls, p, dir, col, 20.0f, 800.0f, 0.25f, 0.60f, 16.0f, 9u);
    CHECK(ls.kind == LIGHTING_LIGHT_SPOT && fabsf(ls.dir[2] + 1.0f) < 1.0e-5f && ls.inner_cos > ls.outer_cos,
          "spot light builder normalizes dir and sets inner_cos > outer_cos");

    lighting_light_fill_directional(&ld, dir, col, 3.0f, 11u);
    CHECK(ld.kind == LIGHTING_LIGHT_DIRECTIONAL && fabsf(ld.dir[2] + 1.0f) < 1.0e-5f && ld.entity_id == 11u,
          "directional light builder fields");

    // 4. Stabilized 4-Cascade Shadow Atlas (CSM) plan: monotonic splits, quadrant UV containment, texel snapping
    LightingCsmPlan csm = {0};
    const LightingCameraParams cam = {
        .qx = 0.0f, .qy = 0.0f, .qz = 0.0f, .qw = 1.0f,
        .cam_x = 123.4f, .cam_y = -56.7f, .cam_z = 42.0f,
        .zoom = 0.75f, .persp = 0.0008f,
    };
    const float focus[3] = { 123.4f, -56.7f, 42.0f };
    lighting_csm_build_plan(s_high, &cam, focus, 360.0f, 2048u, &csm);
    CHECK(csm.cascade_count == K_LIGHTING_CSM_CASCADES && csm.quad_dim == 1024u,
          "CSM builds all 4 cascades with 1024px quadrants");
    for (uint32_t c = 0u; c < K_LIGHTING_CSM_CASCADES; ++c) {
        if (c > 0u) {
            CHECK(csm.splits[c] > csm.splits[c - 1u] * 1.15f, "CSM cascade radii strictly monotonic");
        }
        float qx0 = (c & 1u) ? 0.5f : 0.0f;
        float qy0 = (c >= 2u) ? 0.5f : 0.0f;
        CHECK(csm.uv_bounds[c][0] >= qx0 && csm.uv_bounds[c][2] <= qx0 + 0.5f &&
              csm.uv_bounds[c][1] >= qy0 && csm.uv_bounds[c][3] <= qy0 + 0.5f,
              "CSM UV clamp inset stays strictly inside its 2x2 atlas quadrant");
        // Verify focus point projects near the center of each cascade's atlas quadrant
        float u = csm.atlas_vp[c][0]*focus[0] + csm.atlas_vp[c][1]*focus[1] + csm.atlas_vp[c][2]*focus[2] + csm.atlas_vp[c][3];
        float v = csm.atlas_vp[c][4]*focus[0] + csm.atlas_vp[c][5]*focus[1] + csm.atlas_vp[c][6]*focus[2] + csm.atlas_vp[c][7];
        float z = csm.atlas_vp[c][8]*focus[0] + csm.atlas_vp[c][9]*focus[1] + csm.atlas_vp[c][10]*focus[2] + csm.atlas_vp[c][11];
        CHECK(u >= csm.uv_bounds[c][0] && u <= csm.uv_bounds[c][2] &&
              v >= csm.uv_bounds[c][1] && v <= csm.uv_bounds[c][3] &&
              z > 0.1f && z < 0.9f,
              "CSM focus point projects cleanly inside quadrant UV and depth [0.1..0.9]");
    }
}

static void test_render_tier_architecture(void) {
    // 1. Validate all 3 tier config tables (Fast L1, Realistic L2, Cinema L3)
    const LightingTierConfig *c_fast = lighting_tier_config(LIGHTING_TIER_FAST);
    const LightingTierConfig *c_real = lighting_tier_config(LIGHTING_TIER_REALISTIC);
    const LightingTierConfig *c_cine = lighting_tier_config(LIGHTING_TIER_CINEMA);
    CHECK(c_fast != nullptr && c_real != nullptr && c_cine != nullptr, "all 3 tier configs non-null");

    CHECK(c_fast->tier == LIGHTING_TIER_FAST &&
          !c_fast->wide_gamut_rec2020 && !c_fast->enable_eon_diffuse &&
          !c_fast->enable_f82_ms_ggx && !c_fast->enable_pcss &&
          !c_fast->enable_contact_sh && !c_fast->enable_ssr &&
          !c_fast->enable_prev_hdr_gi && c_fast->ssr_max_steps == 0u,
          "Level 1 Fast disables all heavy frontier features cleanly");

    CHECK(c_real->tier == LIGHTING_TIER_REALISTIC &&
          c_real->wide_gamut_rec2020 && c_real->enable_eon_diffuse &&
          c_real->enable_f82_ms_ggx && c_real->enable_specular_aa &&
          c_real->enable_area_spec && c_real->enable_pcss &&
          c_real->enable_contact_sh && c_real->enable_bent_cone_so &&
          c_real->enable_ssr && c_real->enable_prev_hdr_gi &&
          c_real->prefer_scene_hiz && c_real->ssr_max_steps >= 16u &&
          c_real->ssr_roughness_max > 0.5f && c_real->pcss_sun_angle > 0.5f,
          "Level 2 Realistic enables all 7 frontier lighting & reflection features");

    CHECK(c_cine->tier == LIGHTING_TIER_CINEMA &&
          c_cine->wide_gamut_rec2020 && c_cine->enable_ssr &&
          c_cine->ssr_max_steps >= c_real->ssr_max_steps &&
          c_cine->pcss_sun_angle >= c_real->pcss_sun_angle,
          "Level 3 Cinema meets or exceeds Level 2 budgets");

    // Out-of-range clamp safety
    CHECK(lighting_tier_config((LightingRenderTier)99u)->tier == LIGHTING_TIER_REALISTIC,
          "out-of-range tier config clamps safely to Realistic");
    CHECK(strcmp(lighting_tier_name(LIGHTING_TIER_FAST), lighting_tier_name(LIGHTING_TIER_REALISTIC)) != 0,
          "distinct human-readable tier names");

    // 2. Live switching + wrap-around cycling + wide-gamut query
    lighting_set_tier(LIGHTING_TIER_FAST);
    CHECK(lighting_get_tier() == LIGHTING_TIER_FAST && !lighting_tier_is_wide_gamut(),
          "set Fast clears wide_gamut");
    CHECK(lighting_cycle_tier() == LIGHTING_TIER_REALISTIC && lighting_tier_is_wide_gamut(),
          "cycle Fast -> Realistic enables Rec.2020 wide_gamut");
    CHECK(lighting_cycle_tier() == LIGHTING_TIER_CINEMA && lighting_tier_is_wide_gamut(),
          "cycle Realistic -> Cinema keeps Rec.2020 wide_gamut");
    CHECK(lighting_cycle_tier() == LIGHTING_TIER_FAST && !lighting_tier_is_wide_gamut(),
          "cycle Cinema wraps cleanly back to Fast");

    // 3. ENGINE_QUALITY env parsing (1|2|3|fast|realistic|cinema|unset default)
    unsetenv("ENGINE_QUALITY");
    lighting_tier_init_from_env();
    CHECK(lighting_get_tier() == LIGHTING_TIER_REALISTIC, "unset ENGINE_QUALITY defaults to Level 2 Realistic");

    setenv("ENGINE_QUALITY", "1", 1);
    lighting_tier_init_from_env();
    CHECK(lighting_get_tier() == LIGHTING_TIER_FAST, "ENGINE_QUALITY=1 selects Level 1 Fast");

    setenv("ENGINE_QUALITY", "cinema", 1);
    lighting_tier_init_from_env();
    CHECK(lighting_get_tier() == LIGHTING_TIER_CINEMA, "ENGINE_QUALITY=cinema selects Level 3 Cinema");

    setenv("ENGINE_QUALITY", "fast", 1);
    lighting_tier_init_from_env();
    CHECK(lighting_get_tier() == LIGHTING_TIER_FAST, "ENGINE_QUALITY=fast selects Level 1 Fast");

    setenv("ENGINE_QUALITY", "2", 1);
    lighting_tier_init_from_env();
    CHECK(lighting_get_tier() == LIGHTING_TIER_REALISTIC, "ENGINE_QUALITY=2 selects Level 2 Realistic");

    unsetenv("ENGINE_QUALITY");
}

int main(void) {
    CHECK(lighting_self_check(), "lighting_self_check()");
    test_fp16_and_rgb9e5_codecs();
    test_octahedral_normal_codecs();
    test_ssilvb_32bit_visibility_bitmask();
    test_hrc_cascade_merge_and_multibounce();
    test_rotated_proxy_ray_oracles();
    test_scene_geom_abi_layout();
    test_sky_ibl_csm_and_lights();
    test_render_tier_architecture();

    if (s_failures != 0) {
        fprintf(stderr, "[test_lighting] %d assertion(s) failed!\n", s_failures);
        return 1;
    }
    printf("[test_lighting] All 2026 SSILVB, Split HRC, Compute IBL/Sky, 4-Cascade CSM, Multi-Light & 3-Tier Quality tests passed!\n");
    return 0;
}
