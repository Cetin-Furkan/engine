#include "gi_studio.h"
#include "lighting/lighting.h"
#include "texture/texture.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int s_fails = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            s_fails++;                                                       \
        }                                                                    \
    } while (0)

// Minimal link stubs so studio_scene.c can be tested purely on CPU without a window!
static uint32_t s_stub_mesh_id = 1u;
static uint32_t s_stub_mat_id  = 1u;
static uint32_t s_stub_submits = 0u;
static uint32_t s_stub_lights  = 0u;

uint32_t scene_register_mesh_pbr(const ScenePbrCorner *corners, uint32_t corner_count,
                                 bool has_uv, bool has_tangent) {
    (void)corners; (void)has_uv; (void)has_tangent;
    if (corner_count == 0u || (corner_count % 3u) != 0u) return K_SCENE_INVALID_MESH;
    return s_stub_mesh_id++;
}
void scene_set_mesh_proxy_shape(uint32_t mesh_id, uint32_t proxy_kind, const float params[3]) {
    (void)mesh_id; (void)proxy_kind; (void)params;
}
void scene_submit_instance_pbr(uint32_t mesh_id, const float world_m[12],
                               uint32_t pbr_mat_id, uint32_t flags, uint32_t entity_id) {
    (void)mesh_id; (void)world_m; (void)pbr_mat_id; (void)flags; (void)entity_id;
    s_stub_submits++;
}
uint32_t texture_register_material(const PbrMaterialGpu *desc) {
    (void)desc;
    return s_stub_mat_id++;
}
void lighting_submit_light(const LightingLightGpu *light) {
    (void)light;
    s_stub_lights++;
}

static void check_mesh(const char *name, const ScenePbrCorner *c, uint32_t n) {
    CHECK(n >= 36u && (n % 3u) == 0u);
    uint32_t bad_nrm = 0u, bad_tan = 0u, bad_fin = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        if (!isfinite(c[i].x) || !isfinite(c[i].y) || !isfinite(c[i].z) ||
            !isfinite(c[i].nx) || !isfinite(c[i].ny) || !isfinite(c[i].nz) ||
            !isfinite(c[i].tx) || !isfinite(c[i].ty) || !isfinite(c[i].tz)) {
            bad_fin++;
            continue;
        }
        float nl = sqrtf(c[i].nx * c[i].nx + c[i].ny * c[i].ny + c[i].nz * c[i].nz);
        float tl = sqrtf(c[i].tx * c[i].tx + c[i].ty * c[i].ty + c[i].tz * c[i].tz);
        if (fabsf(nl - 1.0f) > 1.0e-3f) bad_nrm++;
        if (fabsf(tl - 1.0f) > 1.0e-3f) bad_tan++;
    }
    CHECK(bad_fin == 0u);
    CHECK(bad_nrm == 0u);
    CHECK(bad_tan == 0u);
    printf("[test_gi_studio] %-10s : %5u corners (%4u tris) OK\n", name, n, n / 3u);
}

int main(void) {
    const uint32_t cap = 32768u;
    ScenePbrCorner *buf = malloc((size_t)cap * sizeof(*buf));
    CHECK(buf != nullptr);
    if (buf == nullptr) return 1;

    check_mesh("box",       buf, studio_build_box_corners(buf, cap));
    check_mesh("sphere",    buf, studio_build_sphere_corners(buf, cap, 36u, 22u, 56.0f));
    check_mesh("torusknot", buf, studio_build_torusknot_corners(buf, cap, 96u, 18u, 72.0f, 16.5f));
    check_mesh("cylinder",  buf, studio_build_cylinder_corners(buf, cap, 36u, 42.0f, 130.0f));
    check_mesh("vase",      buf, studio_build_vase_corners(buf, cap, 36u, 24u));
    free(buf);

    StudioScene sc = {0};
    CHECK(studio_scene_init(&sc) == 0);
    CHECK(sc.ready);
    studio_scene_submit(&sc, 1.25f, true, 0.5f);
    CHECK(s_stub_submits >= 18u);
    CHECK(s_stub_lights == 3u);
    studio_scene_shutdown(&sc);

    if (s_fails != 0) {
        fprintf(stderr, "test_gi_studio: %d failure(s)\n", s_fails);
        return 1;
    }
    printf("test_gi_studio: ALL CHECKS PASSED (%u scene instances, %u lights verified)\n",
           s_stub_submits, s_stub_lights);
    return 0;
}
