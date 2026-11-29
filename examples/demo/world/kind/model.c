#include "world/world_int.h"
#include "gltf/gltf.h"
#include "lighting/lighting.h"
#include "scene/geom.h"
#include "scene/scene.h"
#include "texture/texture.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum : uint32_t {
    k_model_node_cap = 384u,
    k_model_prim_cap = 512u,
    k_model_rig_cap  = 8u,
};

typedef struct ModelPrimSlot {
    uint32_t scene_mesh_id;
    uint32_t pbr_mat_id;
    uint32_t inst_flags;
    uint32_t vertex_count;
    bool     has_skin;
} ModelPrimSlot;

typedef struct ModelNodeRec {
    bool     used;
    bool     is_root;
    char     name[64];
    uint32_t first_prim;
    uint32_t prim_count;
    uint32_t total_verts;
    int32_t  rig_idx;
    int32_t  skin_idx;
    float    local_diag;
} ModelNodeRec;

typedef struct ModelAnimRig {
    bool           used;
    uint32_t       node_count;
    EcsEntity     *node_ents;
    float        (*bind_t)[3];
    float        (*bind_r)[4];
    float        (*bind_s)[3];
    float        (*cur_t)[3];
    float        (*cur_r)[4];
    float        (*cur_s)[3];
    GltfSkin      *skins;
    uint32_t       skin_count;
    GltfAnimation *anims;
    uint32_t       anim_count;
    uint32_t       cur_anim;
    float          anim_time_s;
    uint32_t       last_ms;
    bool           has_time_anchor;
    bool           playing;
} ModelAnimRig;

static ModelNodeRec  s_nodes[k_model_node_cap];
static uint32_t      s_node_count = 0u;
static ModelPrimSlot s_prims[k_model_prim_cap];
static uint32_t      s_prim_count = 0u;
static ModelAnimRig  s_rigs[k_model_rig_cap];
static uint32_t      s_rig_count = 0u;
static const WorldOps s_ops;

static bool ray_aabb_hit(const CameraRay *ray, const EcsAabb *box, float *out_t) {
    float tmin = 0.01f;
    float tmax = 1.0e9f;
    const float ro[3] = { ray->ox, ray->oy, ray->oz };
    const float rd[3] = { ray->dx, ray->dy, ray->dz };
    for (int a = 0; a < 3; ++a) {
        if (fabsf(rd[a]) < 1.0e-7f) {
            if (ro[a] < box->min_v[a] || ro[a] > box->max_v[a]) {
                return false;
            }
        } else {
            float inv = 1.0f / rd[a];
            float t0  = (box->min_v[a] - ro[a]) * inv;
            float t1  = (box->max_v[a] - ro[a]) * inv;
            if (t0 > t1) {
                float tmp = t0; t0 = t1; t1 = tmp;
            }
            if (t0 > tmin) tmin = t0;
            if (t1 < tmax) tmax = t1;
            if (tmin > tmax) {
                return false;
            }
        }
    }
    if (out_t != nullptr) {
        *out_t = tmin;
    }
    return true;
}

static bool model_hit(const WorldObj *o, const CameraRay *ray, float *t, Coord *at) {
    if (o == nullptr || o->data == nullptr || ray == nullptr) {
        return false;
    }
    const ModelNodeRec *n = (const ModelNodeRec *)o->data;
    if (n->prim_count == 0u) {
        return false;
    }
    EcsAabb box = {0};
    if (!ecs_get_world_aabb(world_ecs(), o->entity, &box)) {
        return false;
    }
    float hit_t = 0.0f;
    if (!ray_aabb_hit(ray, &box, &hit_t)) {
        return false;
    }
    if (t != nullptr) {
        *t = hit_t;
    }
    if (at != nullptr) {
        *at = (Coord){
            ray->ox + ray->dx * hit_t,
            ray->oy + ray->dy * hit_t,
            ray->oz + ray->dz * hit_t,
        };
    }
    return true;
}

static void rig_apply_pose(ModelAnimRig *rig, EcsWorld *ecs) {
    if (rig == nullptr || !rig->used || ecs == nullptr ||
        rig->anim_count == 0u || rig->node_count == 0u) {
        return;
    }
    const uint32_t ncnt = rig->node_count;
    memcpy(rig->cur_t, rig->bind_t, (size_t)ncnt * sizeof(rig->cur_t[0]));
    memcpy(rig->cur_r, rig->bind_r, (size_t)ncnt * sizeof(rig->cur_r[0]));
    memcpy(rig->cur_s, rig->bind_s, (size_t)ncnt * sizeof(rig->cur_s[0]));

    const GltfAnimation *clip = &rig->anims[rig->cur_anim % rig->anim_count];
    (void)gltf_sample_animation(clip, rig->anim_time_s, true, ncnt,
                                rig->cur_t, rig->cur_r, rig->cur_s);
    for (uint32_t i = 0u; i < ncnt; ++i) {
        if (rig->node_ents[i] != ECS_NULL_ENTITY && ecs_alive(ecs, rig->node_ents[i])) {
            ecs_set_local_trs(ecs, rig->node_ents[i], rig->cur_t[i], rig->cur_r[i], rig->cur_s[i]);
        }
    }
    ecs_propagate_transforms(ecs);
}

static void model_prepare_scene(const WorldObj *o, bool live) {
    (void)live;
    if (o == nullptr || o->data == nullptr) {
        return;
    }
    const ModelNodeRec *n = (const ModelNodeRec *)o->data;
    if (n->prim_count == 0u) {
        return;
    }
    EcsWorld *ecs = world_ecs();
    float world_m[12];
    if (!ecs_get_world_matrix(ecs, o->entity, world_m)) {
        return;
    }

    uint32_t skin_slot = 0u;
    if (n->rig_idx >= 0 && (uint32_t)n->rig_idx < s_rig_count && n->skin_idx >= 0) {
        const ModelAnimRig *rig = &s_rigs[n->rig_idx];
        if (rig->used && (uint32_t)n->skin_idx < rig->skin_count) {
            const GltfSkin *sk = &rig->skins[n->skin_idx];
            float inv_mesh[12];
            if (sk->joint_count > 0u && sk->joints != nullptr && sk->inv_bind_mats != nullptr &&
                ecs_mat3x4_invert(world_m, inv_mesh)) {
                const uint32_t jcnt = sk->joint_count > K_SCENE_MAX_SKIN_BONES
                                          ? K_SCENE_MAX_SKIN_BONES
                                          : sk->joint_count;
                float bone_m[K_SCENE_MAX_SKIN_BONES][12];
                for (uint32_t j = 0u; j < jcnt; ++j) {
                    const uint32_t jnode = sk->joints[j];
                    float jworld[12];
                    if (jnode < rig->node_count &&
                        rig->node_ents[jnode] != ECS_NULL_ENTITY &&
                        ecs_get_world_matrix(ecs, rig->node_ents[jnode], jworld)) {
                        float rel[12];
                        ecs_mat3x4_mul(inv_mesh, jworld, rel);
                        ecs_mat3x4_mul(rel, &sk->inv_bind_mats[(size_t)j * 12u], bone_m[j]);
                    } else {
                        memset(bone_m[j], 0, sizeof bone_m[j]);
                        bone_m[j][0] = 1.0f; bone_m[j][5] = 1.0f; bone_m[j][10] = 1.0f;
                    }
                }
                const float jpad = fmaxf(n->local_diag * 0.55f, 0.25f);
                skin_slot = scene_submit_skin_palette(bone_m, jcnt, jpad);
            }
        }
    }

    if (n->prim_count == 1u) {
        const ModelPrimSlot *ps = &s_prims[n->first_prim];
        if (ps->scene_mesh_id == K_SCENE_INVALID_MESH) {
            ecs_set_visible(ecs, o->entity, false);
            return;
        }
        uint32_t rflags = (ps->has_skin && skin_slot != 0u)
            ? (ps->inst_flags | SCENE_INST_FLAG_SKINNED)
            : ps->inst_flags;
        ecs_set_renderable(ecs, o->entity, ps->scene_mesh_id, ps->pbr_mat_id, rflags);
        ecs_set_render_skin_deform(ecs, o->entity, 0u,
                                   (ps->has_skin && skin_slot != 0u) ? skin_slot : 0u);
        ecs_set_visible(ecs, o->entity, true);
        return;
    }

    for (uint32_t i = 0u; i < n->prim_count; ++i) {
        const ModelPrimSlot *ps = &s_prims[n->first_prim + i];
        if (ps->scene_mesh_id == K_SCENE_INVALID_MESH) {
            continue;
        }
        if (ps->has_skin && skin_slot != 0u) {
            scene_submit_instance_pbr_skinned(ps->scene_mesh_id, world_m, ps->pbr_mat_id,
                                              ps->inst_flags | SCENE_INST_FLAG_SKINNED,
                                              o->entity, 0u, skin_slot);
        } else {
            scene_submit_instance_pbr(ps->scene_mesh_id, world_m,
                                      ps->pbr_mat_id, ps->inst_flags, o->entity);
        }
    }
}

static bool model_advance(WorldObj *o, uint32_t time_ms) {
    if (o == nullptr || o->data == nullptr) {
        return false;
    }
    const ModelNodeRec *n = (const ModelNodeRec *)o->data;
    if (!n->is_root || n->rig_idx < 0 || (uint32_t)n->rig_idx >= s_rig_count) {
        return false;
    }
    ModelAnimRig *rig = &s_rigs[n->rig_idx];
    if (!rig->used || !rig->playing || rig->anim_count == 0u) {
        rig->has_time_anchor = false;
        return false;
    }
    if (!rig->has_time_anchor) {
        rig->last_ms         = time_ms;
        rig->has_time_anchor = true;
    } else {
        const uint32_t dt_ms = time_ms - rig->last_ms;
        rig->last_ms         = time_ms;
        float dt_s = (float)dt_ms * 0.001f;
        if (dt_s < 0.0f) dt_s = 0.0f;
        if (dt_s > 0.1f) dt_s = 0.1f;
        rig->anim_time_s += dt_s;
        const GltfAnimation *clip = &rig->anims[rig->cur_anim % rig->anim_count];
        if (clip->duration_s > 1.0e-5f) {
            rig->anim_time_s = fmodf(rig->anim_time_s, clip->duration_s);
        }
    }
    rig_apply_pose(rig, world_ecs());
    return true;
}

static bool model_busy(const WorldObj *o) {
    if (o == nullptr || o->data == nullptr) {
        return false;
    }
    const ModelNodeRec *n = (const ModelNodeRec *)o->data;
    if (!n->is_root || n->rig_idx < 0 || (uint32_t)n->rig_idx >= s_rig_count) {
        return false;
    }
    const ModelAnimRig *rig = &s_rigs[n->rig_idx];
    return rig->used && rig->playing && rig->anim_count > 0u;
}

static bool model_toggle_spin(WorldObj *o) {
    if (o == nullptr || o->data == nullptr) {
        return false;
    }
    const ModelNodeRec *n = (const ModelNodeRec *)o->data;
    if (n->rig_idx < 0 || (uint32_t)n->rig_idx >= s_rig_count) {
        return false;
    }
    ModelAnimRig *rig = &s_rigs[n->rig_idx];
    if (!rig->used || rig->anim_count == 0u) {
        return false;
    }
    rig->playing         = !rig->playing;
    rig->has_time_anchor = false;
    const GltfAnimation *clip = &rig->anims[rig->cur_anim % rig->anim_count];
    printf("[Model] Animation '%s' %s (t=%.2fs / %.2fs)\n",
           clip->name, rig->playing ? "PLAYING" : "PAUSED",
           (double)rig->anim_time_s, (double)clip->duration_s);
    fflush(stdout);
    return true;
}

static bool model_respin(WorldObj *o) {
    if (o == nullptr || o->data == nullptr) {
        return false;
    }
    const ModelNodeRec *n = (const ModelNodeRec *)o->data;
    if (n->rig_idx < 0 || (uint32_t)n->rig_idx >= s_rig_count) {
        return false;
    }
    ModelAnimRig *rig = &s_rigs[n->rig_idx];
    if (!rig->used || rig->anim_count == 0u) {
        return false;
    }
    if (rig->anim_count > 1u) {
        rig->cur_anim = (rig->cur_anim + 1u) % rig->anim_count;
    }
    rig->anim_time_s     = 0.0f;
    rig->playing         = true;
    rig->has_time_anchor = false;
    rig_apply_pose(rig, world_ecs());
    const GltfAnimation *clip = &rig->anims[rig->cur_anim % rig->anim_count];
    printf("[Model] Animation clip %u/%u: '%s' (%.2fs, %u channels)\n",
           rig->cur_anim + 1u, rig->anim_count, clip->name,
           (double)clip->duration_s, clip->channel_count);
    fflush(stdout);
    return true;
}

static bool model_remove(WorldObj *o) {
    if (o == nullptr || o->data == nullptr) {
        return false;
    }
    ModelNodeRec *n = (ModelNodeRec *)o->data;
    o->alive = false;
    printf("[Model] Removed '%s'.\n", n->name);
    fflush(stdout);
    return true;
}

static uint32_t model_vertices(const WorldObj *o) {
    if (o == nullptr || o->data == nullptr) {
        return 0u;
    }
    const ModelNodeRec *n = (const ModelNodeRec *)o->data;
    return n->total_verts;
}

static const char *model_name(const WorldObj *o) {
    if (o == nullptr || o->data == nullptr) {
        return "Model";
    }
    const ModelNodeRec *n = (const ModelNodeRec *)o->data;
    return n->name[0] != '\0' ? n->name : "Model";
}

static const WorldOps s_ops = {
    .hit           = model_hit,
    .prepare_scene = model_prepare_scene,
    .advance       = model_advance,
    .busy          = model_busy,
    .toggle_spin   = model_toggle_spin,
    .respin        = model_respin,
    .remove        = model_remove,
    .vertices      = model_vertices,
    .name          = model_name,
    .fallback      = true,
};

static void rig_free_slot(ModelAnimRig *rig) {
    if (rig == nullptr) {
        return;
    }
    free(rig->node_ents);
    free(rig->bind_t);
    free(rig->bind_r);
    free(rig->bind_s);
    free(rig->cur_t);
    free(rig->cur_r);
    free(rig->cur_s);
    if (rig->skins != nullptr) {
        for (uint32_t i = 0u; i < rig->skin_count; ++i) {
            gltf_skin_free(&rig->skins[i]);
        }
        free(rig->skins);
    }
    if (rig->anims != nullptr) {
        for (uint32_t i = 0u; i < rig->anim_count; ++i) {
            gltf_animation_free(&rig->anims[i]);
        }
        free(rig->anims);
    }
    *rig = (ModelAnimRig){0};
}

void model_kind_reset(void) {
    for (uint32_t i = 0u; i < s_rig_count; ++i) {
        rig_free_slot(&s_rigs[i]);
    }
    s_rig_count = 0u;
    memset(s_nodes, 0, sizeof s_nodes);
    memset(s_prims, 0, sizeof s_prims);
    s_node_count = 0u;
    s_prim_count = 0u;
}

static uint32_t upload_gltf_image_cached(const GltfAsset *asset, int32_t img_idx, bool srgb,
                                         uint32_t *cache_srgb, uint32_t *cache_lin) {
    if (img_idx < 0 || (uint32_t)img_idx >= asset->image_count) {
        return srgb ? K_TEX_WHITE_SRGB : K_TEX_WHITE_LINEAR;
    }
    uint32_t *cache = srgb ? cache_srgb : cache_lin;
    if (cache[img_idx] != K_TEX_INVALID) {
        return cache[img_idx];
    }
    const GltfImage *im = &asset->images[img_idx];
    uint32_t tex_id = K_TEX_INVALID;
    if (im->encoded != nullptr && im->encoded_len > 0u) {
        tex_id = texture_create_from_memory(im->encoded, im->encoded_len, srgb);
    } else if (im->uri_path[0] != '\0') {
        tex_id = texture_create_from_file(im->uri_path, srgb);
    }
    if (tex_id == K_TEX_INVALID) {
        tex_id = srgb ? K_TEX_WHITE_SRGB : K_TEX_WHITE_LINEAR;
    }
    cache[img_idx] = tex_id;
    return tex_id;
}

static const char *path_basename(const char *path) {
    if (path == nullptr || path[0] == '\0') {
        return "Model";
    }
    const char *slash = strrchr(path, '/');
    return (slash != nullptr && slash[1] != '\0') ? (slash + 1) : path;
}

bool model_kind_spawn(const char *path, Coord at, float scale, bool auto_fit) {
    if (path == nullptr || path[0] == '\0') {
        return false;
    }
    GltfAsset asset = {0};
    if (gltf_load_file(path, &asset) != 0) {
        return false;
    }
    if (asset.prim_count == 0u || asset.node_count == 0u) {
        fprintf(stderr, "[Model] '%s' contains no renderable mesh primitives.\n", path);
        gltf_asset_free(&asset);
        return false;
    }

    world_scene_assets_acquire_mark();
    (void)texture_ensure_ready();

    // 1. Deduplicated texture upload cache per (image_index, srgb)
    uint32_t *tex_srgb = asset.image_count > 0u ? malloc(asset.image_count * sizeof(uint32_t)) : nullptr;
    uint32_t *tex_lin  = asset.image_count > 0u ? malloc(asset.image_count * sizeof(uint32_t)) : nullptr;
    for (uint32_t i = 0u; i < asset.image_count; ++i) {
        if (tex_srgb != nullptr) tex_srgb[i] = K_TEX_INVALID;
        if (tex_lin  != nullptr) tex_lin[i]  = K_TEX_INVALID;
    }

    // 2. Register default PBR material + all glTF materials in the BDA PBR material table
    PbrMaterialGpu def_mat = texture_pbr_material_default();
    uint32_t def_mat_id = texture_register_material(&def_mat);

    uint32_t *mat_ids   = asset.material_count > 0u ? calloc(asset.material_count, sizeof(uint32_t)) : nullptr;
    uint32_t *mat_flags = asset.material_count > 0u ? calloc(asset.material_count, sizeof(uint32_t)) : nullptr;
    for (uint32_t m = 0u; m < asset.material_count; ++m) {
        const GltfMaterial *gm = &asset.materials[m];
        PbrMaterialGpu gpu = texture_pbr_material_default();
        memcpy(gpu.base_color_factor, gm->base_color, sizeof gpu.base_color_factor);
        memcpy(gpu.emissive_factor, gm->emissive, sizeof gpu.emissive_factor);
        gpu.metallic_factor    = gm->metallic;
        gpu.roughness_factor   = gm->roughness;
        gpu.normal_scale       = gm->normal_scale;
        gpu.occlusion_strength = gm->occlusion_strength;
        gpu.alpha_cutoff       = gm->alpha_cutoff;
        gpu.ior                = gm->ior;
        gpu.flags              = gm->flags;
        gpu.coat_aniso_packed  = texture_pbr_pack_coat_aniso(
            gm->clearcoat, gm->clearcoat_roughness, gm->anisotropy, gm->anisotropy_rotation);
        gpu.sss_packed         = texture_pbr_pack_sss(
            gm->sss_color[0], gm->sss_color[1], gm->sss_color[2], gm->sss_strength);

        if (gm->base_tex.image_index >= 0) {
            gpu.tex_base  = upload_gltf_image_cached(&asset, gm->base_tex.image_index, true, tex_srgb, tex_lin);
            gpu.samp_base = texture_sampler_index(gm->base_tex.wrap_s, gm->base_tex.wrap_t, gm->base_tex.filter);
        }
        if (gm->mr_tex.image_index >= 0) {
            gpu.tex_mr  = upload_gltf_image_cached(&asset, gm->mr_tex.image_index, false, tex_srgb, tex_lin);
            gpu.samp_mr = texture_sampler_index(gm->mr_tex.wrap_s, gm->mr_tex.wrap_t, gm->mr_tex.filter);
        }
        if (gm->normal_tex.image_index >= 0) {
            gpu.tex_normal  = upload_gltf_image_cached(&asset, gm->normal_tex.image_index, false, tex_srgb, tex_lin);
            gpu.samp_normal = texture_sampler_index(gm->normal_tex.wrap_s, gm->normal_tex.wrap_t, gm->normal_tex.filter);
        }
        if (gm->occ_tex.image_index >= 0) {
            gpu.tex_occ  = upload_gltf_image_cached(&asset, gm->occ_tex.image_index, false, tex_srgb, tex_lin);
            gpu.samp_occ = texture_sampler_index(gm->occ_tex.wrap_s, gm->occ_tex.wrap_t, gm->occ_tex.filter);
        }
        if (gm->emissive_tex.image_index >= 0) {
            gpu.tex_emissive  = upload_gltf_image_cached(&asset, gm->emissive_tex.image_index, true, tex_srgb, tex_lin);
            gpu.samp_emissive = texture_sampler_index(gm->emissive_tex.wrap_s, gm->emissive_tex.wrap_t, gm->emissive_tex.filter);
        }

        // Apply KHR_texture_transform (Blender Mapping node) from primary textured slot
        const GltfTextureInfo *xf_src = nullptr;
        if (gm->base_tex.has_transform)          xf_src = &gm->base_tex;
        else if (gm->normal_tex.has_transform)   xf_src = &gm->normal_tex;
        else if (gm->mr_tex.has_transform)       xf_src = &gm->mr_tex;
        else if (gm->occ_tex.has_transform)      xf_src = &gm->occ_tex;
        else if (gm->emissive_tex.has_transform) xf_src = &gm->emissive_tex;
        if (xf_src != nullptr) {
            gpu.uv_offset[0] = xf_src->uv_offset[0];
            gpu.uv_offset[1] = xf_src->uv_offset[1];
            gpu.uv_scale[0]  = xf_src->uv_scale[0];
            gpu.uv_scale[1]  = xf_src->uv_scale[1];
            gpu.uv_cos       = cosf(xf_src->uv_rotation);
            gpu.uv_sin       = sinf(xf_src->uv_rotation);
        }

        mat_ids[m] = texture_register_material(&gpu);
        uint32_t ifl = SCENE_INST_FLAG_PBR;
        if ((gm->flags & PBR_MAT_FLAG_DOUBLE_SIDED) != 0u) ifl |= SCENE_INST_FLAG_TWO_SIDED;
        if ((gm->flags & PBR_MAT_FLAG_ALPHA_MASK)   != 0u) ifl |= SCENE_INST_FLAG_ALPHA_MASK;
        if ((gm->flags & PBR_MAT_FLAG_ALPHA_BLEND)  != 0u) ifl |= SCENE_INST_FLAG_ALPHA_BLEND;
        mat_flags[m] = ifl;
    }

    // 3. Register every glTF primitive with automatic Level 2+ crease beveling & PN curvature smoothing
    uint32_t *prim_mesh_ids = calloc(asset.prim_count, sizeof(uint32_t));
    if (prim_mesh_ids == nullptr) {
        free(tex_srgb); free(tex_lin); free(mat_ids); free(mat_flags);
        gltf_asset_free(&asset);
        return false;
    }
    uint32_t total_tris = 0u;
    for (uint32_t p = 0u; p < asset.prim_count; ++p) {
        const GltfPrimitive *pr = &asset.prims[p];
        const uint32_t in_tris  = pr->corner_count / 3u;
        const bool     skinned  = pr->has_skin && pr->skin_packed != nullptr;

        SceneGeomMesh bev = {0};
        SceneGeomMesh ref = {0};
        const ScenePbrCorner *cur_c = pr->corners;
        const uint32_t       *cur_s = skinned ? pr->skin_packed : nullptr;
        uint32_t              cur_n = pr->corner_count;
        bool                  cur_t = pr->has_tangents;

        // 3a. Physically chamfer sharp >48 deg manifold creases on rigid imported meshes
        if (!skinned && in_tris >= 4u && in_tris <= 12000u) {
            uint32_t bev_edges = 0u;
            const SceneCreaseBevelSpec cspec = {
                .crease_angle_deg  = 48.0f,
                .bevel_width       = 0.0f,
                .bevel_ratio       = 0.016f,
                .segments          = 2u,
                .normal_area_power = 2.0f,
            };
            if (scene_geom_bevel_creases(cur_c, cur_n, &cspec, &bev, &bev_edges) == 0 &&
                bev_edges > 0u && bev.corners != nullptr && bev.corner_count >= 3u) {
                cur_c = bev.corners;
                cur_n = bev.corner_count;
                cur_t = true;
            } else {
                scene_geom_free(&bev);
            }
        }

        // 3b. Curvature-adaptive Red-Green PN-Triangle smoothing for curved low/mid-poly primitives
        if ((cur_n / 3u) >= 8u && (cur_n / 3u) <= (skinned ? 16000u : 6000u)) {
            const SceneSmoothSpec sspec = {
                .crease_angle_deg   = 50.0f,
                .min_curve_deg      = 8.5f,
                .min_edge_len       = 0.0f,
                .curvature_strength = 0.88f,
                .iterations         = 1u,
                .max_output_tris    = 36000u,
                .recompute_normals  = !pr->has_tangents,
                .normal_area_power  = skinned ? 1.0f : 1.5f,
            };
            if (scene_geom_refine_pn_smooth(cur_c, cur_s, cur_n, &sspec, &ref) == 0 &&
                ref.corners != nullptr && ref.corner_count >= 3u) {
                cur_c = ref.corners;
                cur_s = ref.skin_packed;
                cur_n = ref.corner_count;
                cur_t = true;
            } else {
                scene_geom_free(&ref);
            }
        }

        if (skinned && cur_s != nullptr) {
            prim_mesh_ids[p] = scene_register_mesh_skinned_pbr(cur_c, cur_s, cur_n, pr->has_uvs, cur_t);
        } else {
            prim_mesh_ids[p] = scene_register_mesh_pbr(cur_c, cur_n, pr->has_uvs, cur_t);
        }
        total_tris += cur_n / 3u;
        scene_geom_free(&ref);
        scene_geom_free(&bev);
    }

    // 4. Compute studio auto-fit / grounding transform (exact glTF Y-up -> Engine Z-up root)
    float dx = asset.bounds_max[0] - asset.bounds_min[0];
    float dy = asset.bounds_max[1] - asset.bounds_min[1];
    float dz = asset.bounds_max[2] - asset.bounds_min[2];
    float max_ext = fmaxf(dx, fmaxf(dy, dz));

    float root_s = scale;
    float root_pos[3] = { at.x, at.y, at.z };
    if (auto_fit || root_s <= 0.0f) {
        root_s = max_ext > 1.0e-5f ? (280.0f / max_ext) : 100.0f;
        float cx = 0.5f * (asset.bounds_min[0] + asset.bounds_max[0]);
        float cy = 0.5f * (asset.bounds_min[1] + asset.bounds_max[1]);
        root_pos[0] = at.x - cx * root_s;
        root_pos[1] = at.y - cy * root_s;
        root_pos[2] = at.z - asset.bounds_min[2] * root_s;
    }

    // 5. Instantiate Root + Full Blender / glTF Scene Hierarchy into SoA ECS & WorldObj table
    EcsWorld *ecs = world_ecs();
    EcsEntity *node_ents = calloc(asset.node_count, sizeof(EcsEntity));
    int root_tbl_idx = -1;
    EcsEntity root_ent = ECS_NULL_ENTITY;

    int32_t rig_idx = -1;
    if ((asset.skin_count > 0u || asset.animation_count > 0u) &&
        s_rig_count < k_model_rig_cap && node_ents != nullptr) {
        ModelAnimRig *rig = &s_rigs[s_rig_count];
        *rig = (ModelAnimRig){0};
        rig->bind_t = calloc(asset.node_count, sizeof(*rig->bind_t));
        rig->bind_r = calloc(asset.node_count, sizeof(*rig->bind_r));
        rig->bind_s = calloc(asset.node_count, sizeof(*rig->bind_s));
        rig->cur_t  = calloc(asset.node_count, sizeof(*rig->cur_t));
        rig->cur_r  = calloc(asset.node_count, sizeof(*rig->cur_r));
        rig->cur_s  = calloc(asset.node_count, sizeof(*rig->cur_s));
        if (rig->bind_t != nullptr && rig->bind_r != nullptr && rig->bind_s != nullptr &&
            rig->cur_t  != nullptr && rig->cur_r  != nullptr && rig->cur_s  != nullptr) {
            for (uint32_t i = 0u; i < asset.node_count; ++i) {
                memcpy(rig->bind_t[i], asset.nodes[i].translation, sizeof rig->bind_t[i]);
                memcpy(rig->bind_r[i], asset.nodes[i].rotation,    sizeof rig->bind_r[i]);
                memcpy(rig->bind_s[i], asset.nodes[i].scale,       sizeof rig->bind_s[i]);
            }
            rig->used       = true;
            rig->node_count = asset.node_count;
            rig->node_ents  = node_ents; // Rig takes ownership of node_ents
            rig->skins      = asset.skins;
            rig->skin_count = asset.skin_count;
            rig->anims      = asset.animations;
            rig->anim_count = asset.animation_count;
            rig->playing    = (asset.animation_count > 0u);
            asset.skins           = nullptr;
            asset.skin_count      = 0u;
            asset.animations      = nullptr;
            asset.animation_count = 0u;
            rig_idx = (int32_t)s_rig_count++;
        } else {
            rig_free_slot(rig);
        }
    }

    if (s_node_count < k_model_node_cap) {
        ModelNodeRec *rrec = &s_nodes[s_node_count++];
        *rrec = (ModelNodeRec){
            .used     = true,
            .is_root  = true,
            .rig_idx  = rig_idx,
            .skin_idx = -1,
        };
        snprintf(rrec->name, sizeof rrec->name, "%s", path_basename(path));
        root_tbl_idx = table_add(&s_ops, rrec, (Coord){ root_pos[0], root_pos[1], root_pos[2] }, nullptr);
        if (root_tbl_idx >= 0) {
            WorldObj *ro = table_at(root_tbl_idx);
            root_ent = ro != nullptr ? ro->entity : ECS_NULL_ENTITY;
            if (root_ent != ECS_NULL_ENTITY) {
                float q_yup[4];
                gltf_yup_to_zup_quat(q_yup);
                const float scl[3] = { root_s, root_s, root_s };
                const float ext[3] = {
                    fmaxf(dx * 0.5f, 0.25f),
                    fmaxf(dy * 0.5f, 0.25f),
                    fmaxf(dz * 0.5f, 0.25f),
                };
                float rad = sqrtf(ext[0]*ext[0] + ext[1]*ext[1] + ext[2]*ext[2]);
                ecs_set_local_trs(ecs, root_ent, root_pos, q_yup, scl);
                ecs_set_local_bounds(ecs, root_ent, ext, rad);
            }
        }
    }

    uint32_t spawned_nodes  = 0u;
    uint32_t spawned_lights = 0u;
    for (uint32_t i = 0u; i < asset.node_count && s_node_count < k_model_node_cap; ++i) {
        const GltfNode *gn = &asset.nodes[i];
        const bool has_mesh  = (gn->mesh_index >= 0 && (uint32_t)gn->mesh_index < asset.mesh_count);
        const bool has_light = (gn->light_index >= 0 && (uint32_t)gn->light_index < asset.light_count);

        if (!has_mesh && has_light) {
            const GltfLight *gl = &asset.lights[gn->light_index];
            uint32_t lkind = LIGHTING_LIGHT_POINT;
            float    lint  = fmaxf(0.5f, fminf(gl->intensity * 0.28f, 45.0f));
            float    lrng  = gl->range > 0.0f ? gl->range : fmaxf(4.0f, fminf(sqrtf(lint * 25.0f), 18.0f));
            if (gl->kind == GLTF_LIGHT_SPOT) {
                lkind = LIGHTING_LIGHT_SPOT;
            } else if (gl->kind == GLTF_LIGHT_DIRECTIONAL) {
                lkind = LIGHTING_LIGHT_DIRECTIONAL;
                lint  = fmaxf(0.2f, fminf(gl->intensity * 0.35f, 6.0f));
                lrng  = 100.0f;
            }
            const char *lname = gn->name[0] != '\0' ? gn->name : gl->name;
            int ltidx = light_kind_spawn_node(lname, lkind, gl->color, lint, lrng,
                                              gl->inner_cone_rad, gl->outer_cone_rad, 0.14f);
            if (ltidx >= 0) {
                WorldObj *lwo = table_at(ltidx);
                EcsEntity lent = lwo != nullptr ? lwo->entity : ECS_NULL_ENTITY;
                if (node_ents != nullptr) {
                    node_ents[i] = lent;
                }
                if (lent != ECS_NULL_ENTITY) {
                    ecs_set_local_trs(ecs, lent, gn->translation, gn->rotation, gn->scale);
                }
                spawned_lights++;
                spawned_nodes++;
            }
            continue;
        }

        ModelNodeRec *nrec = &s_nodes[s_node_count++];
        *nrec = (ModelNodeRec){
            .used       = true,
            .is_root    = false,
            .first_prim = s_prim_count,
            .prim_count = 0u,
            .rig_idx    = rig_idx,
            .skin_idx   = gn->skin_index,
        };
        snprintf(nrec->name, sizeof nrec->name, "%s", gn->name);

        float lmin[3] = {  1.0e30f,  1.0e30f,  1.0e30f };
        float lmax[3] = { -1.0e30f, -1.0e30f, -1.0e30f };
        bool  have_b  = false;

        if (has_mesh) {
            const GltfMesh *mesh = &asset.meshes[gn->mesh_index];
            for (uint32_t p = 0u; p < mesh->prim_count && s_prim_count < k_model_prim_cap; ++p) {
                uint32_t pid = mesh->first_prim + p;
                const GltfPrimitive *pr = &asset.prims[pid];
                uint32_t mid = def_mat_id;
                uint32_t mfl = SCENE_INST_FLAG_PBR;
                if (pr->material_index >= 0 && (uint32_t)pr->material_index < asset.material_count) {
                    mid = mat_ids[pr->material_index];
                    mfl = mat_flags[pr->material_index];
                }
                s_prims[s_prim_count++] = (ModelPrimSlot){
                    .scene_mesh_id = prim_mesh_ids[pid],
                    .pbr_mat_id    = mid,
                    .inst_flags    = mfl,
                    .vertex_count  = pr->corner_count,
                    .has_skin      = pr->has_skin,
                };
                nrec->prim_count++;
                nrec->total_verts += pr->corner_count;
                for (int a = 0; a < 3; ++a) {
                    if (pr->local_min[a] < lmin[a]) lmin[a] = pr->local_min[a];
                    if (pr->local_max[a] > lmax[a]) lmax[a] = pr->local_max[a];
                }
                have_b = true;
            }
            if (have_b) {
                const float ex = lmax[0] - lmin[0];
                const float ey = lmax[1] - lmin[1];
                const float ez = lmax[2] - lmin[2];
                nrec->local_diag = sqrtf(ex * ex + ey * ey + ez * ez);
            }
        }

        int tidx = table_add(&s_ops, nrec, (Coord){ 0.0f, 0.0f, 0.0f }, nullptr);
        if (tidx < 0) {
            break;
        }
        WorldObj *wo = table_at(tidx);
        EcsEntity ent = wo != nullptr ? wo->entity : ECS_NULL_ENTITY;
        if (node_ents != nullptr) {
            node_ents[i] = ent;
        }
        if (ent != ECS_NULL_ENTITY) {
            uint32_t d = ecs_dense_index(ecs, ent);
            if (d != ECS_INVALID_DENSE) {
                ecs->kind[d] = (uint8_t)(nrec->prim_count > 0u ? ECS_KIND_MESH : ECS_KIND_EMPTY);
            }
            ecs_set_local_trs(ecs, ent, gn->translation, gn->rotation, gn->scale);
            if (have_b) {
                ecs_set_local_bounds_box(ecs, ent, lmin, lmax);
            } else {
                const float ext[3] = { 0.25f, 0.25f, 0.25f };
                float rad = sqrtf(ext[0]*ext[0] + ext[1]*ext[1] + ext[2]*ext[2]);
                ecs_set_local_bounds(ecs, ent, ext, rad);
            }

            if (has_light) {
                const GltfLight *gl = &asset.lights[gn->light_index];
                uint32_t lkind = (gl->kind == GLTF_LIGHT_SPOT) ? LIGHTING_LIGHT_SPOT
                    : ((gl->kind == GLTF_LIGHT_DIRECTIONAL) ? LIGHTING_LIGHT_DIRECTIONAL : LIGHTING_LIGHT_POINT);
                float lint = (lkind == LIGHTING_LIGHT_DIRECTIONAL)
                    ? fmaxf(0.2f, fminf(gl->intensity * 0.35f, 6.0f))
                    : fmaxf(0.5f, fminf(gl->intensity * 0.28f, 45.0f));
                float lrng = gl->range > 0.0f ? gl->range : fmaxf(4.0f, fminf(sqrtf(lint * 25.0f), 18.0f));
                int ltidx = light_kind_spawn_node(gl->name, lkind, gl->color, lint, lrng,
                                                  gl->inner_cone_rad, gl->outer_cone_rad, 0.14f);
                if (ltidx >= 0) {
                    WorldObj *lwo = table_at(ltidx);
                    if (lwo != nullptr && lwo->entity != ECS_NULL_ENTITY) {
                        (void)ecs_set_parent(ecs, lwo->entity, ent, false);
                    }
                    spawned_lights++;
                }
            }
        }
        spawned_nodes++;
    }

    // 6. Wire exact parent-child ECS hierarchy links across all Blender / glTF nodes
    uint32_t hier_links = 0u;
    if (node_ents != nullptr) {
        for (uint32_t i = 0u; i < asset.node_count; ++i) {
            if (node_ents[i] == ECS_NULL_ENTITY) {
                continue;
            }
            int32_t p = asset.nodes[i].parent_index;
            EcsEntity parent_ent = root_ent;
            if (p >= 0 && (uint32_t)p < asset.node_count && node_ents[p] != ECS_NULL_ENTITY) {
                parent_ent = node_ents[p];
            }
            if (parent_ent != ECS_NULL_ENTITY && ecs_set_parent(ecs, node_ents[i], parent_ent, false)) {
                hier_links++;
            }
        }
    }
    ecs_propagate_transforms(ecs);
    uint32_t skin_cnt = 0u;
    uint32_t anim_cnt = 0u;
    if (rig_idx >= 0) {
        ModelAnimRig *rig = &s_rigs[rig_idx];
        skin_cnt = rig->skin_count;
        anim_cnt = rig->anim_count;
        if (rig->anim_count > 0u) {
            rig_apply_pose(rig, ecs);
        }
    }
    table_sync_ecs(true);
    if (root_tbl_idx >= 0) {
        table_select_quiet(root_tbl_idx);
    }

    TextureBenchStats tstat = {0};
    texture_get_stats(&tstat);
    printf("[Model] Loaded '%s'%s: %u nodes (%u hierarchy links), %u prims, %u tris, %u PBR mats, %u lights, %u skins, %u anims, %u bindless textures (scale=%.1f)\n",
           path,
           asset.from_blend ? " [Blender .blend -> cached GLB]" : "",
           spawned_nodes, hier_links, asset.prim_count, total_tris,
           asset.material_count, spawned_lights, skin_cnt, anim_cnt,
           tstat.texture_count, (double)root_s);
    if (anim_cnt > 0u) {
        const ModelAnimRig *rig = &s_rigs[rig_idx];
        printf("[Model] Playing animation 1/%u '%s' (%.2fs) | R = play/pause, F5 = next/restart clip\n",
               anim_cnt, rig->anims[0].name, (double)rig->anims[0].duration_s);
    }
    fflush(stdout);

    if (rig_idx < 0) {
        free(node_ents);
    }
    free(prim_mesh_ids);
    free(tex_srgb);
    free(tex_lin);
    free(mat_ids);
    free(mat_flags);
    gltf_asset_free(&asset);
    return true;
}
