#include "scene/geom.h"
#include "scene/geom/geom_int.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int s_failures = 0;

#define CHECK(cond)                                                         \
    do {                                                                    \
        if (!(cond)) {                                                      \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            s_failures++;                                                   \
        }                                                                   \
    } while (0)

static void verify_watertight_manifold(const ScenePbrCorner *corners, uint32_t count,
                                       const char *label) {
    CHECK(corners != nullptr);
    CHECK(count >= 12u && (count % 3u) == 0u);
    if (corners == nullptr || count < 12u) {
        return;
    }

    GeomTopology topo = {0};
    CHECK(geom_topology_build(corners, count, 0.0f, &topo) == 0);

    uint32_t boundary_edges    = 0u;
    uint32_t nonmanifold_edges = 0u;
    for (uint32_t e = 0u; e < topo.edge_count; ++e) {
        if (topo.edges[e].use_count == 1u) {
            boundary_edges++;
        } else if (topo.edges[e].use_count > 2u) {
            nonmanifold_edges++;
        }
    }
    if (boundary_edges != 0u || nonmanifold_edges != 0u) {
        fprintf(stderr, "  [%s] watertight fail: boundary=%u nonmanifold=%u (tris=%u edges=%u)\n",
                label, boundary_edges, nonmanifold_edges, topo.tri_count, topo.edge_count);
    }
    CHECK(boundary_edges == 0u);
    CHECK(nonmanifold_edges == 0u);

    uint32_t bad_winding = 0u;
    uint32_t degen_tris  = 0u;
    for (uint32_t t = 0u; t < topo.tri_count; ++t) {
        if (topo.tri_area[t] <= 1.0e-9f) {
            degen_tris++;
        }
        float an[3] = {
            corners[t * 3u + 0u].nx + corners[t * 3u + 1u].nx + corners[t * 3u + 2u].nx,
            corners[t * 3u + 0u].ny + corners[t * 3u + 1u].ny + corners[t * 3u + 2u].ny,
            corners[t * 3u + 0u].nz + corners[t * 3u + 1u].nz + corners[t * 3u + 2u].nz,
        };
        if (geom_dot3(topo.tri_nrm[t], an) <= 0.0f) {
            bad_winding++;
        }
    }
    if (degen_tris != 0u || bad_winding != 0u) {
        fprintf(stderr, "  [%s] tri fail: degen=%u bad_winding=%u\n", label, degen_tris, bad_winding);
    }
    CHECK(degen_tris == 0u);
    CHECK(bad_winding == 0u);

    uint32_t bad_nrm = 0u;
    uint32_t bad_tan = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        const float n[3] = { corners[i].nx, corners[i].ny, corners[i].nz };
        const float t[3] = { corners[i].tx, corners[i].ty, corners[i].tz };
        if (fabsf(geom_len3(n) - 1.0f) > 1.0e-3f) {
            bad_nrm++;
        }
        if (fabsf(geom_len3(t) - 1.0f) > 1.0e-3f ||
            fabsf(geom_dot3(n, t)) > 2.0e-3f ||
            fabsf(fabsf(corners[i].tw) - 1.0f) > 1.0e-3f) {
            bad_tan++;
        }
    }
    CHECK(bad_nrm == 0u);
    CHECK(bad_tan == 0u);

    geom_topology_free(&topo);
}

static void test_bevel_box_aspect_ratios(void) {
    // Test extreme architectural aspect ratios (cube, thin step, 42m perimeter wall, 1-seg chamfer).
    static const SceneBevelBoxSpec k_cases[] = {
        { .size = { 100.0f, 100.0f, 100.0f }, .bevel_radius = 8.0f, .bevel_segments = 4u, .uv_world_scale = 0.01f, .flat_bottom = false },
        { .size = { 340.0f, 150.0f,  30.0f }, .bevel_radius = 4.5f, .bevel_segments = 4u, .uv_world_scale = 0.01f, .flat_bottom = true  },
        { .size = { 4260.0f, 120.0f, 150.0f }, .bevel_radius = 8.5f, .bevel_segments = 3u, .uv_world_scale = 0.005f, .flat_bottom = true },
        { .size = {  70.0f,  70.0f,  85.0f }, .bevel_radius = 5.0f, .bevel_segments = 1u, .uv_world_scale = 0.01f, .flat_bottom = false },
        { .size = { 260.0f, 260.0f,  95.0f }, .bevel_radius = 7.5f, .bevel_segments = 1u, .uv_world_scale = 0.01f, .flat_bottom = true  },
    };
    static const char *const k_names[] = { "box_cube", "box_step_flatbot", "box_wall_flatbot", "box_chamfer1", "box_chamfer1_flatbot" };

    for (uint32_t ci = 0u; ci < 5u; ++ci) {
        SceneGeomMesh gm = {0};
        CHECK(scene_geom_build_bevel_box(&k_cases[ci], &gm) == 0);
        verify_watertight_manifold(gm.corners, gm.corner_count, k_names[ci]);

        // Verify exact bounding extents match spec->size
        for (int a = 0; a < 3; ++a) {
            float ext = gm.local_max[a] - gm.local_min[a];
            CHECK(fabsf(ext - k_cases[ci].size[a]) < 1.0e-3f);
        }

        // Verify flat top face interior (z == +hz) has exact uniform bevel inset & optically flat normals!
        const float hx = 0.5f * k_cases[ci].size[0];
        const float hy = 0.5f * k_cases[ci].size[1];
        const float hz = 0.5f * k_cases[ci].size[2];
        const float r  = k_cases[ci].bevel_radius;
        uint32_t flat_top_verts = 0u;
        float    max_flat_x = 0.0f, max_flat_y = 0.0f;
        for (uint32_t i = 0u; i < gm.corner_count; ++i) {
            if (fabsf(gm.corners[i].z - hz) < 1.0e-4f) {
                flat_top_verts++;
                CHECK(gm.corners[i].nz > 0.9999f);
                if (fabsf(gm.corners[i].x) > max_flat_x) max_flat_x = fabsf(gm.corners[i].x);
                if (fabsf(gm.corners[i].y) > max_flat_y) max_flat_y = fabsf(gm.corners[i].y);
            }
        }
        CHECK(flat_top_verts >= 6u);
        // Proves uniform world-space bevel radius along BOTH 4260m X and 120m Y axes (zero stretching!).
        CHECK(fabsf((hx - max_flat_x) - r) < 1.0e-3f);
        CHECK(fabsf((hy - max_flat_y) - r) < 1.0e-3f);

        scene_geom_free(&gm);
    }
}

static void test_bevel_cylinder_and_lathe(void) {
    SceneBevelCylSpec cspec = {
        .radius          = 65.0f,
        .height          = 520.0f,
        .bevel_radius    = 6.0f,
        .radial_segments = 40u,
        .bevel_segments  = 4u,
        .uv_world_scale  = 1.0f / 160.0f,
        .center_z        = true,
    };
    SceneGeomMesh cyl = {0};
    CHECK(scene_geom_build_bevel_cylinder(&cspec, &cyl) == 0);
    verify_watertight_manifold(cyl.corners, cyl.corner_count, "bevel_cylinder");
    CHECK(fabsf(cyl.local_max[2] - 260.0f) < 1.0e-3f);
    CHECK(fabsf(cyl.local_min[2] + 260.0f) < 1.0e-3f);
    CHECK(fabsf(cyl.local_max[0] - 65.0f)  < 0.15f);
    scene_geom_free(&cyl);

    // Classical column profile containing BOTH convex AND concave molding transitions!
    const float col_prof[][2] = {
        {  0.0f,   0.0f },
        { 90.0f,   0.0f },
        { 90.0f,  12.0f },
        { 76.0f,  20.0f }, // Concave step inward
        { 76.0f,  84.0f }, // Vertical shaft
        { 88.0f,  92.0f }, // Concave flare outward
        { 88.0f, 100.0f }, // Convex top rim
        {  0.0f, 100.0f },
    };
    SceneBevelLatheSpec lspec = {
        .bevel_radius    = 3.5f,
        .radial_segments = 44u,
        .bevel_segments  = 4u,
        .u_tile          = 2.0f,
        .v_tile          = 1.0f,
    };
    SceneGeomMesh lathe = {0};
    CHECK(scene_geom_build_bevel_lathe(col_prof, 8u, &lspec, &lathe) == 0);
    verify_watertight_manifold(lathe.corners, lathe.corner_count, "bevel_lathe");
    CHECK(fabsf(lathe.local_min[2] - 0.0f)   < 1.0e-3f);
    CHECK(fabsf(lathe.local_max[2] - 100.0f) < 1.0e-3f);
    scene_geom_free(&lathe);
}

static void build_sharp_cylinder(float r, float h, uint32_t seg, ScenePbrCorner **out_c, uint32_t *out_n) {
    uint32_t n = seg * 12u;
    ScenePbrCorner *c = calloc(n, sizeof(*c));
    uint32_t w = 0u;
    for (uint32_t i = 0u; i < seg; ++i) {
        float a0 = ((float)i / (float)seg) * k_geom_tau;
        float a1 = (i + 1u == seg) ? 0.0f : (((float)(i + 1u) / (float)seg) * k_geom_tau);
        float c0 = cosf(a0), s0 = sinf(a0);
        float c1 = cosf(a1), s1 = sinf(a1);
        float hz = 0.5f * h;
        ScenePbrCorner b0 = { .x = r * c0, .y = r * s0, .z = -hz, .nx = c0, .ny = s0, .nz = 0, .u = (float)i / (float)seg, .v = 0, .r = 1, .g = 1, .b = 1, .a = 1 };
        ScenePbrCorner b1 = { .x = r * c1, .y = r * s1, .z = -hz, .nx = c1, .ny = s1, .nz = 0, .u = (float)(i + 1u) / (float)seg, .v = 0, .r = 1, .g = 1, .b = 1, .a = 1 };
        ScenePbrCorner t1 = { .x = r * c1, .y = r * s1, .z =  hz, .nx = c1, .ny = s1, .nz = 0, .u = (float)(i + 1u) / (float)seg, .v = 1, .r = 1, .g = 1, .b = 1, .a = 1 };
        ScenePbrCorner t0 = { .x = r * c0, .y = r * s0, .z =  hz, .nx = c0, .ny = s0, .nz = 0, .u = (float)i / (float)seg, .v = 1, .r = 1, .g = 1, .b = 1, .a = 1 };
        c[w++] = b0; c[w++] = b1; c[w++] = t1;
        c[w++] = b0; c[w++] = t1; c[w++] = t0;

        ScenePbrCorner tc = { .x = 0, .y = 0, .z = hz, .nx = 0, .ny = 0, .nz = 1, .r = 1, .g = 1, .b = 1, .a = 1 };
        ScenePbrCorner ta = { .x = r * c0, .y = r * s0, .z = hz, .nx = 0, .ny = 0, .nz = 1, .r = 1, .g = 1, .b = 1, .a = 1 };
        ScenePbrCorner tb = { .x = r * c1, .y = r * s1, .z = hz, .nx = 0, .ny = 0, .nz = 1, .r = 1, .g = 1, .b = 1, .a = 1 };
        c[w++] = tc; c[w++] = ta; c[w++] = tb;

        ScenePbrCorner bc = { .x = 0, .y = 0, .z = -hz, .nx = 0, .ny = 0, .nz = -1, .r = 1, .g = 1, .b = 1, .a = 1 };
        ScenePbrCorner ba = { .x = r * c1, .y = r * s1, .z = -hz, .nx = 0, .ny = 0, .nz = -1, .r = 1, .g = 1, .b = 1, .a = 1 };
        ScenePbrCorner bb = { .x = r * c0, .y = r * s0, .z = -hz, .nx = 0, .ny = 0, .nz = -1, .r = 1, .g = 1, .b = 1, .a = 1 };
        c[w++] = bc; c[w++] = ba; c[w++] = bb;
    }
    *out_c = c;
    *out_n = w;
}

static void build_sharp_cone(float r, float h, uint32_t seg, ScenePbrCorner **out_c, uint32_t *out_n) {
    uint32_t n = seg * 6u;
    ScenePbrCorner *c = calloc(n, sizeof(*c));
    uint32_t w = 0u;
    for (uint32_t i = 0u; i < seg; ++i) {
        float a0 = ((float)i / (float)seg) * k_geom_tau;
        float a1 = (i + 1u == seg) ? 0.0f : (((float)(i + 1u) / (float)seg) * k_geom_tau);
        float c0 = cosf(a0), s0 = sinf(a0);
        float c1 = cosf(a1), s1 = sinf(a1);
        float sl = sqrtf(r * r + h * h);
        float nr = h / sl, nz = r / sl;

        ScenePbrCorner apex = { .x = 0, .y = 0, .z = h, .nx = 0, .ny = 0, .nz = 1, .r = 1, .g = 1, .b = 1, .a = 1 };
        ScenePbrCorner p0   = { .x = r * c0, .y = r * s0, .z = 0, .nx = c0 * nr, .ny = s0 * nr, .nz = nz, .r = 1, .g = 1, .b = 1, .a = 1 };
        ScenePbrCorner p1   = { .x = r * c1, .y = r * s1, .z = 0, .nx = c1 * nr, .ny = s1 * nr, .nz = nz, .r = 1, .g = 1, .b = 1, .a = 1 };
        c[w++] = p0; c[w++] = p1; c[w++] = apex;

        ScenePbrCorner bc = { .x = 0, .y = 0, .z = 0, .nx = 0, .ny = 0, .nz = -1, .r = 1, .g = 1, .b = 1, .a = 1 };
        ScenePbrCorner ba = { .x = r * c1, .y = r * s1, .z = 0, .nx = 0, .ny = 0, .nz = -1, .r = 1, .g = 1, .b = 1, .a = 1 };
        ScenePbrCorner bb = { .x = r * c0, .y = r * s0, .z = 0, .nx = 0, .ny = 0, .nz = -1, .r = 1, .g = 1, .b = 1, .a = 1 };
        c[w++] = bc; c[w++] = ba; c[w++] = bb;
    }
    *out_c = c;
    *out_n = w;
}

static void build_icosahedron(ScenePbrCorner **out_c, uint32_t *out_n) {
    static const float k_v[12][3] = {
        { -0.52573111f, -0.85065081f,  0.0f },
        { -0.52573111f,  0.85065081f,  0.0f },
        {  0.52573111f, -0.85065081f,  0.0f },
        {  0.52573111f,  0.85065081f,  0.0f },
        {  0.0f, -0.52573111f, -0.85065081f },
        {  0.0f, -0.52573111f,  0.85065081f },
        {  0.0f,  0.52573111f, -0.85065081f },
        {  0.0f,  0.52573111f,  0.85065081f },
        { -0.85065081f,  0.0f, -0.52573111f },
        {  0.85065081f,  0.0f, -0.52573111f },
        { -0.85065081f,  0.0f,  0.52573111f },
        {  0.85065081f,  0.0f,  0.52573111f },
    };
    static const uint32_t k_f[20][3] = {
        { 0, 4, 2 }, { 0, 2, 5 }, { 0, 8, 4 }, { 0, 5, 10 }, { 0, 10, 8 },
        { 1, 3, 6 }, { 1, 7, 3 }, { 1, 6, 8 }, { 1, 10, 7 }, { 1, 8, 10 },
        { 2, 4, 9 }, { 2, 11, 5 }, { 2, 9, 11 },
        { 3, 9, 6 }, { 3, 7, 11 }, { 3, 11, 9 },
        { 4, 8, 6 }, { 4, 6, 9 },
        { 5, 7, 10 }, { 5, 11, 7 },
    };
    ScenePbrCorner *c = calloc(60u, sizeof(*c));
    for (uint32_t f = 0u; f < 20u; ++f) {
        const float *p0 = k_v[k_f[f][0]];
        const float *p1 = k_v[k_f[f][1]];
        const float *p2 = k_v[k_f[f][2]];
        float e1[3] = { p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2] };
        float e2[3] = { p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2] };
        float fn[3];
        geom_cross3(e1, e2, fn);
        float cen[3] = { p0[0] + p1[0] + p2[0], p0[1] + p1[1] + p2[1], p0[2] + p1[2] + p2[2] };
        uint32_t idx[3] = { k_f[f][0], k_f[f][1], k_f[f][2] };
        if (geom_dot3(fn, cen) < 0.0f) {
            uint32_t tmp = idx[1]; idx[1] = idx[2]; idx[2] = tmp;
        }
        for (uint32_t k = 0u; k < 3u; ++k) {
            const float *p = k_v[idx[k]];
            // Deliberate UV seam split across triangles to prove crack-free welding!
            c[f * 3u + k] = (ScenePbrCorner){
                .x = p[0], .y = p[1], .z = p[2],
                .nx = p[0], .ny = p[1], .nz = p[2],
                .tx = 1.0f, .ty = 0.0f, .tz = 0.0f, .tw = 1.0f,
                .u = (float)f * 0.1f + (float)k * 0.3f,
                .v = 0.5f * (p[2] + 1.0f),
                .r = 1.0f, .g = 1.0f, .b = 1.0f, .a = 1.0f,
            };
        }
    }
    *out_c = c;
    *out_n = 60u;
}

static void test_general_crease_bevel(void) {
    // 1. Sharp 12-triangle cube -> 1-seg and 2-seg watertight chamfered/filleted cube!
    SceneBevelBoxSpec sharp_spec = { .size = { 2.0f, 2.0f, 2.0f }, .bevel_radius = 0.0f };
    SceneGeomMesh sharp_cube = {0};
    CHECK(scene_geom_build_bevel_box(&sharp_spec, &sharp_cube) == 0);
    CHECK(sharp_cube.corner_count == 36u);

    for (uint32_t seg = 1u; seg <= 2u; ++seg) {
        SceneCreaseBevelSpec bspec = {
            .crease_angle_deg  = 48.0f,
            .bevel_width       = 0.15f,
            .segments          = seg,
            .normal_area_power = 2.0f,
        };
        SceneGeomMesh out = {0};
        uint32_t bev_edges = 0u;
        CHECK(scene_geom_bevel_creases(sharp_cube.corners, sharp_cube.corner_count,
                                       &bspec, &out, &bev_edges) == 0);
        CHECK(bev_edges == 12u);
        verify_watertight_manifold(out.corners, out.corner_count,
                                   seg == 1u ? "crease_cube_s1" : "crease_cube_s2");
        scene_geom_free(&out);
    }
    scene_geom_free(&sharp_cube);

    // 2. Sharp 24-segment cylinder -> 48 beveled rim edges, 100% watertight!
    ScenePbrCorner *cyl_c = nullptr;
    uint32_t cyl_n = 0u;
    build_sharp_cylinder(1.0f, 2.0f, 24u, &cyl_c, &cyl_n);
    SceneCreaseBevelSpec cbspec = {
        .crease_angle_deg = 48.0f,
        .bevel_width      = 0.06f,
        .segments         = 2u,
    };
    SceneGeomMesh bev_cyl = {0};
    uint32_t cyl_be = 0u;
    CHECK(scene_geom_bevel_creases(cyl_c, cyl_n, &cbspec, &bev_cyl, &cyl_be) == 0);
    CHECK(cyl_be == 48u);
    verify_watertight_manifold(bev_cyl.corners, bev_cyl.corner_count, "crease_cyl_s2");
    free(cyl_c);
    scene_geom_free(&bev_cyl);

    // 3. Sharp 16-segment cone -> 16 beveled base rim edges, apex intact, 100% watertight!
    ScenePbrCorner *cone_c = nullptr;
    uint32_t cone_n = 0u;
    build_sharp_cone(1.0f, 2.0f, 16u, &cone_c, &cone_n);
    SceneGeomMesh bev_cone = {0};
    uint32_t cone_be = 0u;
    CHECK(scene_geom_bevel_creases(cone_c, cone_n, &cbspec, &bev_cone, &cone_be) == 0);
    CHECK(cone_be == 16u);
    verify_watertight_manifold(bev_cone.corners, bev_cone.corner_count, "crease_cone_s2");
    free(cone_c);
    scene_geom_free(&bev_cone);
}

static void test_weighted_normals_fwn(void) {
    // 1-segment chamfered box: large flat faces must stay >0.99 aligned with face normal under FWN!
    SceneBevelBoxSpec spec = { .size = { 100.0f, 100.0f, 100.0f }, .bevel_radius = 4.0f, .bevel_segments = 1u };
    SceneGeomMesh gm = {0};
    CHECK(scene_geom_build_bevel_box(&spec, &gm) == 0);
    // Perturb normals deliberately before testing weighted_normals recomputation.
    for (uint32_t i = 0u; i < gm.corner_count; ++i) {
        gm.corners[i].nx = 0.0f; gm.corners[i].ny = 0.0f; gm.corners[i].nz = 1.0f;
    }
    SceneWeightedNormalSpec wspec = {
        .crease_angle_deg   = 55.0f,
        .area_power         = 2.0f,
        .recompute_tangents = true,
    };
    CHECK(scene_geom_compute_weighted_normals(gm.corners, gm.corner_count, &wspec) == 0);
    // Check flat top face corners (first 6 corners belong to +Z flat face) stay >0.995 flat!
    for (uint32_t i = 0u; i < 6u; ++i) {
        CHECK(gm.corners[i].nz > 0.995f);
    }
    verify_watertight_manifold(gm.corners, gm.corner_count, "fwn_box");
    scene_geom_free(&gm);
}

static void test_pn_smooth_curvature_and_skinning(void) {
    ScenePbrCorner *ico_c = nullptr;
    uint32_t ico_n = 0u;
    build_icosahedron(&ico_c, &ico_n);

    // Assign per-vertex 3-bone skin weights (distinct bones on +/-Z hemispheres)
    uint32_t *ico_skin = calloc(ico_n, sizeof(*ico_skin));
    for (uint32_t i = 0u; i < ico_n; ++i) {
        if (ico_c[i].z >= 0.0f) {
            ico_skin[i] = scene_pack_skin3(1u, 2u, 0u, 0.8f, 0.2f);
        } else {
            ico_skin[i] = scene_pack_skin3(3u, 4u, 0u, 0.7f, 0.3f);
        }
    }

    // 1. Uniform 2-iteration cubic PN-Triangle refinement on coarse icosahedron with UV seams
    SceneSmoothSpec sspec = {
        .crease_angle_deg   = 80.0f,
        .min_curve_deg      = 0.0f, // Uniform split
        .curvature_strength = 1.0f,
        .iterations         = 2u,
        .recompute_normals  = true,
        .normal_area_power  = 1.0f,
    };
    SceneGeomMesh sm = {0};
    CHECK(scene_geom_refine_pn_smooth(ico_c, ico_skin, ico_n, &sspec, &sm) == 0);
    CHECK(sm.corner_count == ico_n * 16u); // 20 tris -> 80 -> 320 tris
    CHECK(sm.skin_packed != nullptr);
    verify_watertight_manifold(sm.corners, sm.corner_count, "pn_ico_2iter");

    // Verify radial convergence onto exact unit sphere (linear midpoint on icosahedron has r = 0.8507;
    // PN-Triangle cubic surface must pull vertices tightly close to R = 1.000!).
    float min_r = 10.0f, max_r = 0.0f, sum_r = 0.0f;
    for (uint32_t i = 0u; i < sm.corner_count; ++i) {
        float p[3] = { sm.corners[i].x, sm.corners[i].y, sm.corners[i].z };
        float r = geom_len3(p);
        if (r < min_r) min_r = r;
        if (r > max_r) max_r = r;
        sum_r += r;

        uint32_t sk = sm.skin_packed[i];
        CHECK((sk & 0x80000000u) != 0u);
        uint32_t q0 = (sk >> 21u) & 0x1Fu;
        uint32_t q1 = (sk >> 26u) & 0x1Fu;
        CHECK(q0 + q1 <= 31u);
    }
    float mean_r = sum_r / (float)sm.corner_count;
    CHECK(mean_r > 0.965f && mean_r < 1.02f);
    CHECK(min_r > 0.94f);
    scene_geom_free(&sm);

    // 2. Curvature-adaptive Red-Green test on a beveled box (flat faces stay 1 tri, curved bevels refine!)
    SceneBevelBoxSpec bspec = { .size = { 4.0f, 4.0f, 4.0f }, .bevel_radius = 0.6f, .bevel_segments = 2u };
    SceneGeomMesh box = {0};
    CHECK(scene_geom_build_bevel_box(&bspec, &box) == 0);
    SceneSmoothSpec aspec = {
        .crease_angle_deg   = 55.0f,
        .min_curve_deg      = 12.0f, // Flat face edges have 0 deg bend -> stay unsplit; bevel edges split!
        .curvature_strength = 0.85f,
        .iterations         = 1u,
        .recompute_normals  = false,
    };
    SceneGeomMesh abox = {0};
    CHECK(scene_geom_refine_pn_smooth(box.corners, nullptr, box.corner_count, &aspec, &abox) == 0);
    // Must strictly increase tris on curved edges while staying well below 4x uniform split!
    CHECK(abox.corner_count > box.corner_count);
    CHECK(abox.corner_count < box.corner_count * 4u);
    verify_watertight_manifold(abox.corners, abox.corner_count, "pn_adaptive_redgreen");

    scene_geom_free(&abox);
    scene_geom_free(&box);
    free(ico_c);
    free(ico_skin);
}

int main(void) {
    test_bevel_box_aspect_ratios();
    test_bevel_cylinder_and_lathe();
    test_general_crease_bevel();
    test_weighted_normals_fwn();
    test_pn_smooth_curvature_and_skinning();

    if (s_failures != 0) {
        fprintf(stderr, "test_geom: %d check(s) failed\n", s_failures);
        return 1;
    }
    printf("test_geom: all checks passed\n");
    return 0;
}
