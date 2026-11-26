#include "world/world_int.h"
#include "frame/camera.h"
#include "lighting/lighting.h"
#include "scene/scene.h"
#include "texture/texture.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

enum : uint32_t {
    k_light_cap = 64u,
};

typedef struct LightRec {
    bool     used;
    char     name[48];
    uint32_t kind;            // LIGHTING_LIGHT_POINT / SPOT / DIRECTIONAL
    float    color[3];        // Linear RGB
    float    intensity;       // Studio HDR intensity
    float    range;           // Influence radius in local units (scaled by world transform)
    float    inner_cone_rad;
    float    outer_cone_rad;
    float    radius;          // Physical emitter sphere radius (for specular broadening)
    uint32_t pbr_mat_id;      // Lazily registered unlit emissive bulb material
} LightRec;

static LightRec      s_lights[k_light_cap];
static uint32_t      s_light_count       = 0u;
static uint32_t      s_interactive_seq   = 0u;
static uint32_t      s_bulb_mesh_id      = K_SCENE_INVALID_MESH;
static uint32_t      s_spot_mesh_id      = K_SCENE_INVALID_MESH;
static bool          s_registered_mat    = false;
static const WorldOps s_ops;

static void push_tri_pbr(ScenePbrCorner *dst, uint32_t *cursor,
                         const float a[3], const float b[3], const float c[3]) {
    float e1[3] = { b[0] - a[0], b[1] - a[1], b[2] - a[2] };
    float e2[3] = { c[0] - a[0], c[1] - a[1], c[2] - a[2] };
    float nx = e1[1] * e2[2] - e1[2] * e2[1];
    float ny = e1[2] * e2[0] - e1[0] * e2[2];
    float nz = e1[0] * e2[1] - e1[1] * e2[0];
    float len = sqrtf(nx * nx + ny * ny + nz * nz);
    if (len > 1.0e-6f) {
        nx /= len; ny /= len; nz /= len;
    } else {
        nx = 0.0f; ny = 0.0f; nz = 1.0f;
    }
    const float *pts[3] = { a, b, c };
    for (int k = 0; k < 3; ++k) {
        dst[(*cursor)++] = (ScenePbrCorner){
            .x = pts[k][0], .y = pts[k][1], .z = pts[k][2],
            .nx = nx, .ny = ny, .nz = nz,
            .tx = 1.0f, .ty = 0.0f, .tz = 0.0f, .tw = 1.0f,
            .u = 0.5f, .v = 0.5f,
            .r = 1.0f, .g = 1.0f, .b = 1.0f, .a = 1.0f,
        };
    }
}

static uint32_t ensure_bulb_mesh(bool is_spot) {
    uint32_t *slot = is_spot ? &s_spot_mesh_id : &s_bulb_mesh_id;
    SceneSlabMark mark = scene_slab_mark();
    if (*slot != K_SCENE_INVALID_MESH && *slot < mark.mesh_count) {
        return *slot;
    }
    *slot = K_SCENE_INVALID_MESH;

    ScenePbrCorner corners[24u]; // 8 triangles for octahedron / directional diamond
    uint32_t n = 0u;
    const float r  = 11.0f;
    const float zp = is_spot ? 8.0f   : r;
    const float zn = is_spot ? -24.0f : -r; // Local -Z is glTF/Blender emission axis

    const float v_top[3] = {  0.0f,  0.0f, zp };
    const float v_bot[3] = {  0.0f,  0.0f, zn };
    const float v_px[3]  = {  r,     0.0f, 0.0f };
    const float v_nx[3]  = { -r,     0.0f, 0.0f };
    const float v_py[3]  = {  0.0f,  r,    0.0f };
    const float v_ny[3]  = {  0.0f, -r,    0.0f };

    // Upper cap (+Z)
    push_tri_pbr(corners, &n, v_top, v_px, v_py);
    push_tri_pbr(corners, &n, v_top, v_py, v_nx);
    push_tri_pbr(corners, &n, v_top, v_nx, v_ny);
    push_tri_pbr(corners, &n, v_top, v_ny, v_px);
    // Lower cone (-Z emission nose)
    push_tri_pbr(corners, &n, v_bot, v_py, v_px);
    push_tri_pbr(corners, &n, v_bot, v_nx, v_py);
    push_tri_pbr(corners, &n, v_bot, v_ny, v_nx);
    push_tri_pbr(corners, &n, v_bot, v_px, v_ny);

    *slot = scene_register_mesh_pbr(corners, n, false, false);
    return *slot;
}

static uint32_t ensure_light_material(LightRec *rec) {
    if (rec->pbr_mat_id != 0u) {
        return rec->pbr_mat_id;
    }
    PbrMaterialGpu mat = texture_pbr_material_default();
    // Bright unlit emissive HDR core so the bulb blooms cleanly without casting shadows
    const float glow_scale = 2.4f;
    mat.base_color_factor[0] = fmaxf(rec->color[0], 0.05f) * glow_scale;
    mat.base_color_factor[1] = fmaxf(rec->color[1], 0.05f) * glow_scale;
    mat.base_color_factor[2] = fmaxf(rec->color[2], 0.05f) * glow_scale;
    mat.base_color_factor[3] = 0.94f;
    mat.emissive_factor[0]   = fmaxf(rec->color[0], 0.05f) * 1.2f;
    mat.emissive_factor[1]   = fmaxf(rec->color[1], 0.05f) * 1.2f;
    mat.emissive_factor[2]   = fmaxf(rec->color[2], 0.05f) * 1.2f;
    mat.metallic_factor      = 0.0f;
    mat.roughness_factor     = 0.25f;
    mat.flags                = PBR_MAT_FLAG_UNLIT | PBR_MAT_FLAG_ALPHA_BLEND | PBR_MAT_FLAG_DOUBLE_SIDED;

    rec->pbr_mat_id = texture_register_material(&mat);
    if (rec->pbr_mat_id != 0u) {
        s_registered_mat = true;
    }
    return rec->pbr_mat_id;
}

static void quat_from_neg_z_dir(const float dir_in[3], float out_q[4]) {
    float dx = dir_in[0], dy = dir_in[1], dz = dir_in[2];
    float len = sqrtf(dx * dx + dy * dy + dz * dz);
    if (len < 1.0e-5f) {
        ecs_quat_identity(out_q);
        return;
    }
    dx /= len; dy /= len; dz /= len;

    // Rotate local (0, 0, -1) -> (dx, dy, dz)
    float dot = -dz;
    if (dot > 0.9999f) {
        ecs_quat_identity(out_q);
        return;
    }
    if (dot < -0.9999f) {
        const float ax[3] = { 1.0f, 0.0f, 0.0f };
        ecs_quat_from_axis_angle(ax, 3.14159265359f, out_q);
        return;
    }
    // cross((0, 0, -1), (dx, dy, dz)) = (dy, -dx, 0)
    float axis[3] = { dy, -dx, 0.0f };
    float alen = sqrtf(axis[0] * axis[0] + axis[1] * axis[1]);
    if (alen > 1.0e-6f) {
        axis[0] /= alen;
        axis[1] /= alen;
    } else {
        axis[0] = 1.0f; axis[1] = 0.0f;
    }
    ecs_quat_from_axis_angle(axis, acosf(fmaxf(-1.0f, fminf(1.0f, dot))), out_q);
}

static bool light_hit(const WorldObj *o, const CameraRay *ray, float *t, Coord *at) {
    if (o == nullptr || o->data == nullptr || ray == nullptr) {
        return false;
    }
    float world_m[12];
    Coord center = o->at;
    if (ecs_get_world_matrix(world_ecs(), o->entity, world_m)) {
        center = (Coord){ world_m[3], world_m[7], world_m[11] };
    }
    if (!coord_sphere_hit(ray, center, 22.0f, t)) {
        return false;
    }
    if (at != nullptr && t != nullptr) {
        *at = (Coord){
            ray->ox + ray->dx * *t,
            ray->oy + ray->dy * *t,
            ray->oz + ray->dz * *t,
        };
    }
    return true;
}

static void light_prepare_scene(const WorldObj *o, bool live) {
    (void)live;
    if (o == nullptr || o->data == nullptr) {
        return;
    }
    LightRec *rec = (LightRec *)o->data;
    if (!rec->used) {
        return;
    }
    float wm[12];
    if (!ecs_get_world_matrix(world_ecs(), o->entity, wm)) {
        return;
    }

    const float pos[3] = { wm[3], wm[7], wm[11] };
    float cx[3] = { wm[0], wm[4], wm[8] };
    float cy[3] = { wm[1], wm[5], wm[9] };
    float cz[3] = { wm[2], wm[6], wm[10] };
    float sx = sqrtf(cx[0] * cx[0] + cx[1] * cx[1] + cx[2] * cx[2]);
    float sy = sqrtf(cy[0] * cy[0] + cy[1] * cy[1] + cy[2] * cy[2]);
    float sz = sqrtf(cz[0] * cz[0] + cz[1] * cz[1] + cz[2] * cz[2]);
    float avg_s = fmaxf((sx + sy + sz) * (1.0f / 3.0f), 0.05f);

    // Local -Z axis rotated into world space = glTF / Blender KHR_lights_punctual forward direction
    float dir[3] = { 0.0f, 0.0f, -1.0f };
    if (sz > 1.0e-5f) {
        dir[0] = -cz[0] / sz;
        dir[1] = -cz[1] / sz;
        dir[2] = -cz[2] / sz;
    }

    LightingLightGpu gpu = {0};
    const float eff_range  = fmaxf(rec->range * avg_s, 10.0f);
    const float eff_radius = fmaxf(rec->radius * fminf(avg_s, 4.0f), 0.0f);
    if (rec->kind == LIGHTING_LIGHT_SPOT) {
        lighting_light_fill_spot(&gpu, pos, dir, rec->color, rec->intensity,
                                 eff_range, rec->inner_cone_rad, rec->outer_cone_rad, eff_radius, o->entity);
    } else if (rec->kind == LIGHTING_LIGHT_DIRECTIONAL) {
        lighting_light_fill_directional(&gpu, dir, rec->color, rec->intensity, o->entity);
    } else {
        lighting_light_fill_point(&gpu, pos, rec->color, rec->intensity, eff_range, eff_radius, o->entity);
    }
    lighting_submit_light(&gpu);

    // Render sleek non-shadow-casting unlit emissive bulb indicator at world position
    if (rec->kind != LIGHTING_LIGHT_DIRECTIONAL) {
        uint32_t mesh_id = ensure_bulb_mesh(rec->kind == LIGHTING_LIGHT_SPOT);
        uint32_t mat_id  = ensure_light_material(rec);
        if (mesh_id != K_SCENE_INVALID_MESH && mat_id != 0u) {
            float inv_sx = sx > 1.0e-5f ? (1.0f / sx) : 1.0f;
            float inv_sy = sy > 1.0e-5f ? (1.0f / sy) : 1.0f;
            float inv_sz = sz > 1.0e-5f ? (1.0f / sz) : 1.0f;
            float vis_m[12] = {
                cx[0] * inv_sx, cy[0] * inv_sy, cz[0] * inv_sz, pos[0],
                cx[1] * inv_sx, cy[1] * inv_sy, cz[1] * inv_sz, pos[1],
                cx[2] * inv_sx, cy[2] * inv_sy, cz[2] * inv_sz, pos[2],
            };
            scene_submit_instance_pbr(mesh_id, vis_m, mat_id,
                                      SCENE_INST_FLAG_PBR | SCENE_INST_FLAG_ALPHA_BLEND | SCENE_INST_FLAG_TWO_SIDED,
                                      o->entity);
        }
    }
}

static bool light_remove(WorldObj *o) {
    if (o == nullptr || o->data == nullptr) {
        return false;
    }
    LightRec *rec = (LightRec *)o->data;
    o->alive  = false;
    rec->used = false;
    printf("[Light] Removed '%s'.\n", rec->name);
    fflush(stdout);
    return true;
}

static uint32_t light_vertices(const WorldObj *o) {
    (void)o;
    return 24u;
}

static const char *light_name(const WorldObj *o) {
    if (o == nullptr || o->data == nullptr) {
        return "Light";
    }
    const LightRec *rec = (const LightRec *)o->data;
    return rec->name[0] != '\0' ? rec->name : "Light";
}

static const WorldOps s_ops = {
    .hit           = light_hit,
    .prepare_scene = light_prepare_scene,
    .remove        = light_remove,
    .vertices      = light_vertices,
    .name          = light_name,
};

const WorldOps *light_ops(void) {
    return &s_ops;
}

void light_kind_reset(void) {
    if (s_registered_mat) {
        texture_reset_scene_assets();
        s_registered_mat = false;
    }
    SceneSlabMark mark = scene_slab_mark();
    if (s_bulb_mesh_id >= mark.mesh_count) {
        s_bulb_mesh_id = K_SCENE_INVALID_MESH;
    }
    if (s_spot_mesh_id >= mark.mesh_count) {
        s_spot_mesh_id = K_SCENE_INVALID_MESH;
    }
    memset(s_lights, 0, sizeof s_lights);
    s_light_count     = 0u;
    s_interactive_seq = 0u;
}

static LightRec *alloc_light_slot(void) {
    for (uint32_t i = 0u; i < k_light_cap; ++i) {
        if (!s_lights[i].used) {
            s_lights[i] = (LightRec){ .used = true };
            if (i + 1u > s_light_count) {
                s_light_count = i + 1u;
            }
            return &s_lights[i];
        }
    }
    return nullptr;
}

int light_kind_spawn_node(const char *name, uint32_t kind, const float color[3],
                          float intensity, float range,
                          float inner_cone_rad, float outer_cone_rad, float radius) {
    LightRec *rec = alloc_light_slot();
    if (rec == nullptr) {
        return -1;
    }
    snprintf(rec->name, sizeof rec->name, "%s",
             (name != nullptr && name[0] != '\0') ? name : "Light");
    rec->kind           = kind;
    rec->color[0]       = color != nullptr ? color[0] : 1.0f;
    rec->color[1]       = color != nullptr ? color[1] : 0.95f;
    rec->color[2]       = color != nullptr ? color[2] : 0.85f;
    rec->intensity      = intensity;
    rec->range          = range > 0.0f ? range : 800.0f;
    rec->inner_cone_rad = inner_cone_rad;
    rec->outer_cone_rad = outer_cone_rad;
    rec->radius         = radius;

    int tidx = table_add(&s_ops, rec, (Coord){ 0.0f, 0.0f, 0.0f }, nullptr);
    if (tidx < 0) {
        rec->used = false;
        return -1;
    }
    const float ext[3] = { 18.0f, 18.0f, 18.0f };
    table_configure_entity(tidx, ECS_KIND_LIGHT, ext, 22.0f, 0.0f);
    return tidx;
}

bool light_kind_spawn_point(const char *name, Coord at, const float color[3],
                            float intensity, float range, float radius) {
    int tidx = light_kind_spawn_node(name, LIGHTING_LIGHT_POINT, color, intensity, range,
                                     0.0f, 0.785398f, radius);
    if (tidx < 0) {
        return false;
    }
    WorldObj *o = table_at(tidx);
    if (o != nullptr) {
        o->at = at;
        float q[4];
        ecs_quat_identity(q);
        const float p[3] = { at.x, at.y, at.z };
        const float s[3] = { 1.0f, 1.0f, 1.0f };
        ecs_set_local_trs(world_ecs(), o->entity, p, q, s);
        ecs_propagate_transforms(world_ecs());
    }
    return true;
}

bool light_kind_spawn_spot(const char *name, Coord at, const float dir[3],
                           const float color[3], float intensity, float range,
                           float inner_cone_rad, float outer_cone_rad, float radius) {
    int tidx = light_kind_spawn_node(name, LIGHTING_LIGHT_SPOT, color, intensity, range,
                                     inner_cone_rad, outer_cone_rad, radius);
    if (tidx < 0) {
        return false;
    }
    WorldObj *o = table_at(tidx);
    if (o != nullptr) {
        o->at = at;
        float q[4];
        if (dir != nullptr) {
            quat_from_neg_z_dir(dir, q);
        } else {
            ecs_quat_identity(q);
        }
        const float p[3] = { at.x, at.y, at.z };
        const float s[3] = { 1.0f, 1.0f, 1.0f };
        ecs_set_local_trs(world_ecs(), o->entity, p, q, s);
        ecs_propagate_transforms(world_ecs());
    }
    return true;
}

typedef struct LightPaletteItem {
    const char *label;
    float       color[3];
} LightPaletteItem;

static const LightPaletteItem k_palette[6] = {
    { "Amber",   { 1.00f, 0.62f, 0.24f } },
    { "Cyan",    { 0.24f, 0.76f, 1.00f } },
    { "Rose",    { 1.00f, 0.30f, 0.56f } },
    { "Emerald", { 0.28f, 0.96f, 0.54f } },
    { "Violet",  { 0.68f, 0.38f, 1.00f } },
    { "Studio",  { 1.00f, 0.95f, 0.88f } },
};

bool light_kind_spawn_interactive(bool spot) {
    uint32_t seq = s_interactive_seq++;
    const LightPaletteItem *pal = &k_palette[seq % 6u];
    float angle = (float)seq * 1.15f;
    float rad   = 260.0f + 50.0f * (float)(seq % 3u);
    Coord pos   = {
        cosf(angle) * rad,
        sinf(angle) * rad,
        spot ? 340.0f : 230.0f,
    };
    char label[48];
    snprintf(label, sizeof label, "%s_%s_%u", spot ? "Spot" : "Point", pal->label, seq + 1u);

    bool ok = false;
    if (spot) {
        float dir[3] = { -pos.x, -pos.y, -pos.z + 40.0f };
        ok = light_kind_spawn_spot(label, pos, dir, pal->color, 26.0f, 1200.0f,
                                   0.26f, 0.54f, 16.0f);
    } else {
        ok = light_kind_spawn_point(label, pos, pal->color, 18.0f, 950.0f, 14.0f);
    }
    if (!ok) {
        return false;
    }
    table_publish();
    int last = table_count() - 1;
    if (last >= 0) {
        table_select_quiet(last);
    }
    printf("[Light] Spawned selectable %s '%s' at (%.0f, %.0f, %.0f) — drag/rotate with 3D gizmo (W/U/I)\n",
           spot ? "Spot Light" : "Point Light", label,
           (double)pos.x, (double)pos.y, (double)pos.z);
    fflush(stdout);
    return true;
}
