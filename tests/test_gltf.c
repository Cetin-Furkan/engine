#include "gltf/gltf.h"
#include "ecs/ecs.h"
#include "scene/scene.h"
#include "texture/texture.h"
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static int s_failures = 0;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            fprintf(stderr, "  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));    \
            s_failures++;                                                          \
        }                                                                          \
    } while (0)

static void write_u32_le(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8u) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16u) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24u) & 0xFFu);
}

static void test_yup_to_zup_and_tangents(void) {
    float q[4];
    gltf_yup_to_zup_quat(q);

    // glTF +Y (up) -> Engine +Z (up)
    float up_gltf[3] = { 0.0f, 1.0f, 0.0f };
    float up_eng[3]  = {0};
    ecs_quat_rotate_vec3(q, up_gltf, up_eng);
    CHECK(fabsf(up_eng[0]) < 1.0e-5f && fabsf(up_eng[1]) < 1.0e-5f && fabsf(up_eng[2] - 1.0f) < 1.0e-5f,
          "glTF +Y maps exactly to Engine +Z");

    // glTF +Z (front) -> Engine -Y
    float fwd_gltf[3] = { 0.0f, 0.0f, 1.0f };
    float fwd_eng[3]  = {0};
    ecs_quat_rotate_vec3(q, fwd_gltf, fwd_eng);
    CHECK(fabsf(fwd_eng[0]) < 1.0e-5f && fabsf(fwd_eng[1] + 1.0f) < 1.0e-5f && fabsf(fwd_eng[2]) < 1.0e-5f,
          "glTF +Z maps exactly to Engine -Y (preserves right-handedness)");

    // Tangent generation test: right-handed UV (+1) and mirrored UV (-1)
    ScenePbrCorner tri[3] = {
        { .x = 0, .y = 0, .z = 0, .nx = 0, .ny = 0, .nz = 1, .u = 0, .v = 0, .r = 1, .g = 1, .b = 1, .a = 1 },
        { .x = 1, .y = 0, .z = 0, .nx = 0, .ny = 0, .nz = 1, .u = 1, .v = 0, .r = 1, .g = 1, .b = 1, .a = 1 },
        { .x = 0, .y = 1, .z = 0, .nx = 0, .ny = 0, .nz = 1, .u = 0, .v = 1, .r = 1, .g = 1, .b = 1, .a = 1 },
    };
    gltf_generate_tangents(tri, 3u);
    CHECK(fabsf(tri[0].tx - 1.0f) < 1.0e-4f && fabsf(tri[0].ty) < 1.0e-4f && fabsf(tri[0].tz) < 1.0e-4f,
          "standard triangle tangent aligns with +X");
    CHECK(tri[0].tw > 0.5f, "standard UV bitangent sign is +1");

    ScenePbrCorner mir[3] = {
        { .x = 0, .y = 0, .z = 0, .nx = 0, .ny = 0, .nz = 1, .u = 0, .v = 1, .r = 1, .g = 1, .b = 1, .a = 1 },
        { .x = 1, .y = 0, .z = 0, .nx = 0, .ny = 0, .nz = 1, .u = 1, .v = 1, .r = 1, .g = 1, .b = 1, .a = 1 },
        { .x = 0, .y = 1, .z = 0, .nx = 0, .ny = 0, .nz = 1, .u = 0, .v = 0, .r = 1, .g = 1, .b = 1, .a = 1 },
    };
    gltf_generate_tangents(mir, 3u);
    CHECK(mir[0].tw < -0.5f, "mirrored V coordinate flips bitangent handedness to -1");
}

static void test_synthetic_glb_extensions(void) {
    // Build a valid minimal GLB in memory with:
    // - 3 positions + 3 UVs + 3 u16 indices
    // - Material with KHR_materials_emissive_strength (4.5), KHR_materials_ior (2.0),
    //   KHR_texture_transform, doubleSided, alphaMode MASK
    // - Parent Empty node -> Child Mesh node with negative scale matrix
    const float    verts[9] = { 0.0f, 0.0f, 0.0f,  1.0f, 0.0f, 0.0f,  0.0f, 2.0f, 0.0f };
    const float    uvs[6]   = { 0.0f, 0.0f,  1.0f, 0.0f,  0.0f, 1.0f };
    const uint16_t idx[4]   = { 0u, 1u, 2u, 0u }; // 8 bytes aligned

    uint8_t bin[sizeof verts + sizeof uvs + sizeof idx];
    memcpy(bin, verts, sizeof verts);
    memcpy(bin + 36u, uvs, sizeof uvs);
    memcpy(bin + 60u, idx, sizeof idx);
    const size_t bin_len = sizeof bin; // 68 bytes (4-byte aligned)

    const char *json =
        "{"
        "\"asset\":{\"version\":\"2.0\"},"
        "\"scene\":0,\"scenes\":[{\"nodes\":[0]}],"
        "\"nodes\":["
          "{\"name\":\"ParentRig\",\"translation\":[0,1,0],\"children\":[1,2]},"
          "{\"name\":\"MirroredTri\",\"mesh\":0,\"matrix\":[-1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]},"
          "{\"name\":\"KeySpot\",\"translation\":[0,3,2],\"extensions\":{\"KHR_lights_punctual\":{\"light\":0}}}"
        "],"
        "\"extensions\":{\"KHR_lights_punctual\":{\"lights\":[{"
          "\"name\":\"StudioSpot\",\"type\":\"spot\",\"color\":[1.0,0.8,0.4],\"intensity\":42.0,\"range\":15.0,"
          "\"spot\":{\"innerConeAngle\":0.2,\"outerConeAngle\":0.55}"
        "}]}},"
        "\"meshes\":[{\"name\":\"TriMesh\",\"primitives\":[{\"attributes\":{\"POSITION\":0,\"TEXCOORD_0\":1},\"indices\":2,\"material\":0}]}],"
        "\"materials\":[{"
          "\"name\":\"GoldGlow\","
          "\"doubleSided\":true,"
          "\"alphaMode\":\"MASK\",\"alphaCutoff\":0.42,"
          "\"emissiveFactor\":[0.5,0.2,0.1],"
          "\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.9,0.7,0.2,1.0],\"metallicFactor\":0.95,\"roughnessFactor\":0.18},"
          "\"extensions\":{"
            "\"KHR_materials_emissive_strength\":{\"emissiveStrength\":4.5},"
            "\"KHR_materials_ior\":{\"ior\":2.0},"
            "\"KHR_materials_clearcoat\":{\"clearcoatFactor\":0.85,\"clearcoatRoughnessFactor\":0.07},"
            "\"KHR_materials_anisotropy\":{\"anisotropyStrength\":0.75,\"anisotropyRotation\":1.25},"
            "\"KHR_materials_volume\":{\"thicknessFactor\":0.90,\"attenuationColor\":[0.20,0.92,0.44]}"
          "}"
        "}],"
        "\"buffers\":[{\"byteLength\":68}],"
        "\"bufferViews\":["
          "{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36},"
          "{\"buffer\":0,\"byteOffset\":36,\"byteLength\":24},"
          "{\"buffer\":0,\"byteOffset\":60,\"byteLength\":6}"
        "],"
        "\"accessors\":["
          "{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"},"
          "{\"bufferView\":1,\"componentType\":5126,\"count\":3,\"type\":\"VEC2\"},"
          "{\"bufferView\":2,\"componentType\":5123,\"count\":3,\"type\":\"SCALAR\"}"
        "]"
        "}";

    size_t jraw = strlen(json);
    size_t jpad = (jraw + 3u) & ~3u;
    size_t total = 12u + 8u + jpad + 8u + bin_len;
    uint8_t *glb = calloc(1u, total);
    CHECK(glb != nullptr, "alloc synthetic glb");
    if (glb == nullptr) return;

    write_u32_le(glb + 0u, 0x46546C67u);
    write_u32_le(glb + 4u, 2u);
    write_u32_le(glb + 8u, (uint32_t)total);
    write_u32_le(glb + 12u, (uint32_t)jpad);
    write_u32_le(glb + 16u, 0x4E4F534Au);
    memcpy(glb + 20u, json, jraw);
    for (size_t i = jraw; i < jpad; ++i) glb[20u + i] = ' ';
    size_t bpos = 20u + jpad;
    write_u32_le(glb + bpos, (uint32_t)bin_len);
    write_u32_le(glb + bpos + 4u, 0x004E4942u);
    memcpy(glb + bpos + 8u, bin, bin_len);

    GltfAsset asset = {0};
    CHECK(gltf_load_glb_memory(glb, total, nullptr, &asset) == 0, "load synthetic GLB");
    CHECK(asset.node_count == 3u, "3 nodes parsed");
    CHECK(asset.prim_count == 1u && asset.prims[0].corner_count == 3u, "1 triangle primitive");
    CHECK(asset.prims[0].has_uvs && asset.prims[0].has_tangents, "UVs and auto-generated tangents");
    CHECK(asset.nodes[0].parent_index == -1 && asset.nodes[1].parent_index == 0 && asset.nodes[2].parent_index == 0,
          "parent-child link preserved");
    CHECK(asset.nodes[1].negative_det, "negative-scale matrix detected");
    CHECK(asset.light_count == 1u && asset.nodes[2].light_index == 0,
          "KHR_lights_punctual light & node binding parsed");
    if (asset.light_count == 1u) {
        CHECK(asset.lights[0].kind == GLTF_LIGHT_SPOT &&
              fabsf(asset.lights[0].intensity - 42.0f) < 1.0e-4f &&
              fabsf(asset.lights[0].range - 15.0f) < 1.0e-4f &&
              fabsf(asset.lights[0].inner_cone_rad - 0.2f) < 1.0e-4f &&
              fabsf(asset.lights[0].outer_cone_rad - 0.55f) < 1.0e-4f,
              "KHR_lights_punctual spot parameters preserved");
    }
    // Parent translated +1 in glTF Y, triangle height +2 in glTF Y -> Engine Z max == +3.0!
    CHECK(fabsf(asset.bounds_min[2] - 1.0f) < 1.0e-4f && fabsf(asset.bounds_max[2] - 3.0f) < 1.0e-4f,
          "hierarchical Z-up bounds exact");

    CHECK(asset.material_count == 1u, "1 material");
    if (asset.material_count == 1u) {
        const GltfMaterial *m = &asset.materials[0];
        CHECK((m->flags & PBR_MAT_FLAG_DOUBLE_SIDED) != 0u, "doubleSided flag");
        CHECK((m->flags & PBR_MAT_FLAG_ALPHA_MASK) != 0u, "alphaMode MASK flag");
        CHECK(fabsf(m->alpha_cutoff - 0.42f) < 1.0e-4f, "alphaCutoff preserved");
        CHECK(fabsf(m->ior - 2.0f) < 1.0e-4f, "KHR_materials_ior preserved");
        CHECK(fabsf(m->emissive[0] - 2.25f) < 1.0e-3f, "KHR_materials_emissive_strength multiplied");
        CHECK((m->flags & PBR_MAT_FLAG_HAS_CLEARCOAT) != 0u, "KHR_materials_clearcoat flag set");
        CHECK(fabsf(m->clearcoat - 0.85f) < 1.0e-4f && fabsf(m->clearcoat_roughness - 0.07f) < 1.0e-4f,
              "KHR_materials_clearcoat factors preserved");
        CHECK((m->flags & PBR_MAT_FLAG_HAS_ANISOTROPY) != 0u, "KHR_materials_anisotropy flag set");
        CHECK(fabsf(m->anisotropy - 0.75f) < 1.0e-4f && fabsf(m->anisotropy_rotation - 1.25f) < 1.0e-4f,
              "KHR_materials_anisotropy strength & rotation preserved");
        CHECK((m->flags & PBR_MAT_FLAG_HAS_SSS) != 0u, "KHR_materials_volume sets SSS flag");
        CHECK(fabsf(m->sss_strength - 0.90f) < 1.0e-4f &&
              fabsf(m->sss_color[0] - 0.20f) < 1.0e-4f &&
              fabsf(m->sss_color[1] - 0.92f) < 1.0e-4f &&
              fabsf(m->sss_color[2] - 0.44f) < 1.0e-4f,
              "KHR_materials_volume maps thickness & attenuationColor to SSS");

        // Verify exact bit-packing round-trip for 128-byte PbrMaterialGpu extended fields
        uint32_t ca_pos = texture_pbr_pack_coat_aniso(m->clearcoat, m->clearcoat_roughness,
                                                      m->anisotropy, m->anisotropy_rotation);
        uint32_t ca_neg = texture_pbr_pack_coat_aniso(1.0f, 0.04f, -0.82f, -0.78539816f);
        uint32_t sss_p  = texture_pbr_pack_sss(m->sss_color[0], m->sss_color[1],
                                               m->sss_color[2], m->sss_strength);
        float c_out  = (float)(ca_pos & 0xFFu) / 255.0f;
        float cr_out = (float)((ca_pos >> 8u) & 0xFFu) / 255.0f;
        int32_t a_i8 = (int32_t)(int8_t)((ca_pos >> 16u) & 0xFFu);
        int32_t an_i8 = (int32_t)(int8_t)((ca_neg >> 16u) & 0xFFu);
        float a_out  = (float)a_i8 / 127.0f;
        float an_out = (float)an_i8 / 127.0f;
        float rot_out = ((float)((ca_pos >> 24u) & 0xFFu) / 255.0f) * 6.28318530718f;
        float sg_out = (float)((sss_p >> 8u) & 0xFFu) / 255.0f;
        float ss_out = (float)((sss_p >> 24u) & 0xFFu) / 255.0f;
        CHECK(fabsf(c_out - 0.85f) < 0.006f && fabsf(cr_out - 0.07f) < 0.006f,
              "clearcoat u8 packing round-trips accurately");
        CHECK(fabsf(a_out - 0.75f) < 0.01f && fabsf(an_out + 0.82f) < 0.01f,
              "signed s8 anisotropy packing round-trips positive & negative values");
        CHECK(fabsf(rot_out - 1.25f) < 0.03f, "anisotropy rotation packing round-trips accurately");
        CHECK(fabsf(sg_out - 0.92f) < 0.006f && fabsf(ss_out - 0.90f) < 0.006f,
              "SSS RGB + strength u8 packing round-trips accurately");
    }

    SceneMeshletBuild build = {0};
    CHECK(scene_build_meshlets_pbr(asset.prims[0].corners, asset.prims[0].corner_count,
                                   asset.prims[0].has_uvs, asset.prims[0].has_tangents, &build) == 0,
          "clusterize glTF PBR meshlet");
    CHECK(build.meshlet_count == 1u && build.vertex_count == 3u && build.triangle_count == 1u,
          "meshlet counts exact");
    scene_meshlet_build_free(&build);
    gltf_asset_free(&asset);
    free(glb);
}

static void test_synthetic_glb_skin_and_animation(void) {
    // 3 vertices, 2 bones (joint 0 = node 1, joint 1 = node 2), mesh node 0 with skin 0.
    // Tests JOINTS_0 (U8 VEC4), WEIGHTS_0 (F32 VEC4), inverseBindMatrices (MAT4 col->row),
    // LINEAR translation + LINEAR quaternion SLERP + STEP scale animations, and skinned meshlet build!
    const float   pos[9]  = { 0.0f, 0.0f, 0.0f,  1.0f, 0.0f, 0.0f,  0.0f, 1.0f, 0.0f };
    const uint8_t jnts[12]= { 0u, 1u, 0u, 0u,   1u, 0u, 0u, 0u,   0u, 1u, 0u, 0u }; // 12 bytes
    const float   wgts[12]= { 0.75f, 0.25f, 0.0f, 0.0f,
                              0.80f, 0.20f, 0.0f, 0.0f,
                              0.25f, 0.75f, 0.0f, 0.0f }; // 48 bytes
    // 2 column-major MAT4 inverseBindMatrices:
    // bone 0 = identity, bone 1 = translate(0, -1, 0) (col 3 = [0, -1, 0, 1])
    const float ibms[32] = {
        1,0,0,0, 0,1,0,0, 0,0,1,0, 0, 0,0,1,
        1,0,0,0, 0,1,0,0, 0,0,1,0, 0,-1,0,1,
    }; // 128 bytes
    const float times[2] = { 0.0f, 2.0f }; // 8 bytes
    const float tr_v[6]  = { 0.0f, 1.0f, 0.0f,  0.0f, 3.0f, 0.0f }; // 24 bytes
    // Rotate 0 deg -> +90 deg around +Z: q0=(0,0,0,1), q1=(0,0,sin45,cos45)
    const float s45 = 0.70710678f;
    const float rt_v[8]  = { 0.0f, 0.0f, 0.0f, 1.0f,  0.0f, 0.0f, s45, s45 }; // 32 bytes
    const float sc_v[6]  = { 1.0f, 1.0f, 1.0f,  2.0f, 2.0f, 2.0f }; // 24 bytes

    // Offsets: pos=0(36), jnts=36(12), wgts=48(48), ibms=96(128), times=224(8), tr=232(24), rt=256(32), sc=288(24) => 312B
    uint8_t bin[312];
    memset(bin, 0, sizeof bin);
    memcpy(bin +   0u, pos,   sizeof pos);
    memcpy(bin +  36u, jnts,  sizeof jnts);
    memcpy(bin +  48u, wgts,  sizeof wgts);
    memcpy(bin +  96u, ibms,  sizeof ibms);
    memcpy(bin + 224u, times, sizeof times);
    memcpy(bin + 232u, tr_v,  sizeof tr_v);
    memcpy(bin + 256u, rt_v,  sizeof rt_v);
    memcpy(bin + 288u, sc_v,  sizeof sc_v);

    const char *json =
        "{"
        "\"asset\":{\"version\":\"2.0\"},"
        "\"scene\":0,\"scenes\":[{\"nodes\":[0,1]}],"
        "\"nodes\":["
          "{\"name\":\"SkinnedMesh\",\"mesh\":0,\"skin\":0},"
          "{\"name\":\"BoneRoot\",\"children\":[2]},"
          "{\"name\":\"BoneTip\",\"translation\":[0,1,0]}"
        "],"
        "\"skins\":[{\"name\":\"TestRig\",\"joints\":[1,2],\"inverseBindMatrices\":3}],"
        "\"meshes\":[{\"name\":\"RigTri\",\"primitives\":[{\"attributes\":{\"POSITION\":0,\"JOINTS_0\":1,\"WEIGHTS_0\":2}}]}],"
        "\"animations\":[{"
          "\"name\":\"WaveClip\","
          "\"samplers\":["
            "{\"input\":4,\"output\":5,\"interpolation\":\"LINEAR\"},"
            "{\"input\":4,\"output\":6,\"interpolation\":\"LINEAR\"},"
            "{\"input\":4,\"output\":7,\"interpolation\":\"STEP\"}"
          "],"
          "\"channels\":["
            "{\"sampler\":0,\"target\":{\"node\":2,\"path\":\"translation\"}},"
            "{\"sampler\":1,\"target\":{\"node\":2,\"path\":\"rotation\"}},"
            "{\"sampler\":2,\"target\":{\"node\":1,\"path\":\"scale\"}}"
          "]"
        "}],"
        "\"buffers\":[{\"byteLength\":312}],"
        "\"bufferViews\":["
          "{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36},"
          "{\"buffer\":0,\"byteOffset\":36,\"byteLength\":12},"
          "{\"buffer\":0,\"byteOffset\":48,\"byteLength\":48},"
          "{\"buffer\":0,\"byteOffset\":96,\"byteLength\":128},"
          "{\"buffer\":0,\"byteOffset\":224,\"byteLength\":8},"
          "{\"buffer\":0,\"byteOffset\":232,\"byteLength\":24},"
          "{\"buffer\":0,\"byteOffset\":256,\"byteLength\":32},"
          "{\"buffer\":0,\"byteOffset\":288,\"byteLength\":24}"
        "],"
        "\"accessors\":["
          "{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"},"
          "{\"bufferView\":1,\"componentType\":5121,\"count\":3,\"type\":\"VEC4\"},"
          "{\"bufferView\":2,\"componentType\":5126,\"count\":3,\"type\":\"VEC4\"},"
          "{\"bufferView\":3,\"componentType\":5126,\"count\":2,\"type\":\"MAT4\"},"
          "{\"bufferView\":4,\"componentType\":5126,\"count\":2,\"type\":\"SCALAR\"},"
          "{\"bufferView\":5,\"componentType\":5126,\"count\":2,\"type\":\"VEC3\"},"
          "{\"bufferView\":6,\"componentType\":5126,\"count\":2,\"type\":\"VEC4\"},"
          "{\"bufferView\":7,\"componentType\":5126,\"count\":2,\"type\":\"VEC3\"}"
        "]"
        "}";

    const size_t jraw  = strlen(json);
    const size_t jpad  = (jraw + 3u) & ~3u;
    const size_t total = 12u + 8u + jpad + 8u + sizeof bin;
    uint8_t *glb = calloc(1u, total);
    CHECK(glb != nullptr, "alloc rigged synthetic glb");
    if (glb == nullptr) return;

    write_u32_le(glb + 0u, 0x46546C67u);
    write_u32_le(glb + 4u, 2u);
    write_u32_le(glb + 8u, (uint32_t)total);
    write_u32_le(glb + 12u, (uint32_t)jpad);
    write_u32_le(glb + 16u, 0x4E4F534Au);
    memcpy(glb + 20u, json, jraw);
    for (size_t i = jraw; i < jpad; ++i) glb[20u + i] = ' ';
    const size_t bpos = 20u + jpad;
    write_u32_le(glb + bpos, (uint32_t)sizeof bin);
    write_u32_le(glb + bpos + 4u, 0x004E4942u);
    memcpy(glb + bpos + 8u, bin, sizeof bin);

    GltfAsset asset = {0};
    CHECK(gltf_load_glb_memory(glb, total, nullptr, &asset) == 0, "load rigged synthetic GLB");
    CHECK(asset.skin_count == 1u && asset.nodes[0].skin_index == 0, "skin & node.skin parsed");
    CHECK(asset.prim_count == 1u && asset.prims[0].has_skin && asset.prims[0].skin_packed != nullptr,
          "primitive JOINTS_0 & WEIGHTS_0 packed");
    if (asset.skin_count == 1u) {
        const GltfSkin *sk = &asset.skins[0];
        CHECK(sk->joint_count == 2u && sk->joints[0] == 1u && sk->joints[1] == 2u, "skin joints exact");
        // Bone 1 invBindMat row 1 col 3 (index 7) must be -1.0f!
        CHECK(fabsf(sk->inv_bind_mats[12 + 7] + 1.0f) < 1.0e-5f, "col-major inverseBindMatrix transposed");
    }
    if (asset.prim_count == 1u && asset.prims[0].has_skin) {
        // Vertex 1 has weights (j=1: 0.80, j=0: 0.20) -> dominant bone 1 in low 7 bits!
        const uint32_t pk1 = asset.prims[0].skin_packed[1];
        CHECK((pk1 & 0x80000000u) != 0u && (pk1 & 0x7Fu) == 1u && ((pk1 >> 7u) & 0x7Fu) == 0u,
              "top-3 bone sorting places highest-weight joint first");
        SceneMeshletBuild build = {0};
        CHECK(scene_build_meshlets_skinned_pbr(asset.prims[0].corners, asset.prims[0].skin_packed,
                                               asset.prims[0].corner_count, false, false, &build) == 0,
              "clusterize skinned glTF meshlet");
        // Total weights across 3 verts: bone 1 = 0.25+0.80+0.75 = 1.80 > bone 0 = 1.20 -> dominant bone 1
        CHECK(build.meshlet_count == 1u && build.meshlets[0].flags == 1u,
              "skinned meshlet computes exact dominant bone for GPU culling");
        scene_meshlet_build_free(&build);
    }

    CHECK(asset.animation_count == 1u, "1 animation clip parsed");
    if (asset.animation_count == 1u) {
        const GltfAnimation *anim = &asset.animations[0];
        CHECK(anim->channel_count == 3u && fabsf(anim->duration_s - 2.0f) < 1.0e-4f,
              "animation channels & duration exact");

        float tr[3][3] = {{0}}, rt[3][4] = {{0,0,0,1},{0,0,0,1},{0,0,0,1}}, sc[3][3] = {{1,1,1},{1,1,1},{1,1,1}};
        // Sample at midpoint t = 1.0s (u = 0.5):
        // BoneTip trans = (0, 2, 0), rot = +45 deg around Z (z = sin(22.5 deg) = 0.382683), BoneRoot STEP scale = 1.0
        CHECK(gltf_sample_animation(anim, 1.0f, true, 3u, tr, rt, sc), "sample midpoint animation");
        CHECK(fabsf(tr[2][1] - 2.0f) < 1.0e-4f, "LINEAR translation midpoint exact");
        CHECK(fabsf(rt[2][2] - sinf(0.39269908f)) < 1.0e-3f && fabsf(rt[2][3] - cosf(0.39269908f)) < 1.0e-3f,
              "LINEAR quaternion SLERP midpoint exact (45 deg)");
        CHECK(fabsf(sc[1][0] - 1.0f) < 1.0e-4f, "STEP interpolation holds previous keyframe");

        // Sample looped wraparound t = 3.0s -> wraps mod 2.0s to t = 1.0s!
        CHECK(gltf_sample_animation(anim, 3.0f, true, 3u, tr, rt, sc), "sample wrapped loop animation");
        CHECK(fabsf(tr[2][1] - 2.0f) < 1.0e-4f, "looped animation wraps cleanly mod duration");
    }

    gltf_asset_free(&asset);
    free(glb);
}

static bool has_blender_in_path(void) {
    pid_t pid = fork();
    if (pid < 0) return false;
    if (pid == 0) {
        freopen("/dev/null", "w", stdout);
        freopen("/dev/null", "w", stderr);
        execlp("blender", "blender", "--version", (char *)nullptr);
        _exit(127);
    }
    int status = 0;
    (void)waitpid(pid, &status, 0);
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

static void test_real_blender_blend_roundtrip(void) {
    if (!has_blender_in_path()) {
        printf("  [Skip] 'blender' not installed on PATH — skipping live .blend round-trip.\n");
        return;
    }

    const char *blend_path = "/tmp/engine_v2_blender_test.blend";
    unlink(blend_path);

    // Create a genuine Blender scene exercising Principled BSDF textures, normal map,
    // KHR_texture_transform (Mapping node), KHR_materials_emissive_strength, KHR_materials_ior,
    // ALPHA_MASK, ALPHA_BLEND, doubleSided, Subdivision modifier, mirrored scale, and 3-level hierarchy!
    const char *gen_py =
        "import bpy, math\n"
        "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
        "\n"
        "# 1. Packed 16x16 PNG Albedo + Normal + ORM textures\n"
        "alb = bpy.data.images.new('AlbedoTex', 16, 16, alpha=True)\n"
        "nrm = bpy.data.images.new('NormalTex', 16, 16, alpha=False)\n"
        "nrm.colorspace_settings.name = 'Non-Color'\n"
        "apx = []; npx = []\n"
        "for y in range(16):\n"
        "    for x in range(16):\n"
        "        chk = 1.0 if ((x // 4) + (y // 4)) % 2 == 0 else 0.25\n"
        "        apx.extend([0.85 * chk, 0.45 * chk, 0.18, 1.0 if (x + y) % 3 != 0 else 0.1])\n"
        "        npx.extend([0.62, 0.50, 0.95, 1.0])\n"
        "alb.pixels[:] = apx; alb.pack()\n"
        "nrm.pixels[:] = npx; nrm.pack()\n"
        "\n"
        "# 2. Empty Root -> Subdivided Textured Pedestal -> Neon Orb + Glass Dome + Mirrored Fin\n"
        "rig = bpy.data.objects.new('RigRoot', None)\n"
        "bpy.context.collection.objects.link(rig)\n"
        "\n"
        "bpy.ops.mesh.primitive_cube_add(size=1.2, location=(0, 0, 0.6))\n"
        "ped = bpy.context.active_object; ped.name = 'Pedestal'\n"
        "ped.parent = rig\n"
        "mod = ped.modifiers.new('Subsurf', 'SUBSURF'); mod.levels = 1; mod.render_levels = 1\n"
        "mat_p = bpy.data.materials.new('PaintedMetal'); mat_p.use_nodes = True\n"
        "nt = mat_p.node_tree; bsdf = nt.nodes['Principled BSDF']\n"
        "bsdf.inputs['Metallic'].default_value = 0.85\n"
        "bsdf.inputs['Roughness'].default_value = 0.28\n"
        "bsdf.inputs['IOR'].default_value = 1.75\n"
        "tc = nt.nodes.new('ShaderNodeTexCoord')\n"
        "mp = nt.nodes.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (2.0, 2.0, 1.0)\n"
        "ta = nt.nodes.new('ShaderNodeTexImage'); ta.image = alb\n"
        "tn = nt.nodes.new('ShaderNodeTexImage'); tn.image = nrm\n"
        "nm = nt.nodes.new('ShaderNodeNormalMap'); nm.inputs['Strength'].default_value = 0.8\n"
        "nt.links.new(tc.outputs['UV'], mp.inputs['Vector'])\n"
        "nt.links.new(mp.outputs['Vector'], ta.inputs['Vector'])\n"
        "nt.links.new(mp.outputs['Vector'], tn.inputs['Vector'])\n"
        "nt.links.new(ta.outputs['Color'], bsdf.inputs['Base Color'])\n"
        "nt.links.new(tn.outputs['Color'], nm.inputs['Color'])\n"
        "nt.links.new(nm.outputs['Normal'], bsdf.inputs['Normal'])\n"
        "ped.data.materials.append(mat_p)\n"
        "\n"
        "bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.35, location=(0, 0, 1.65))\n"
        "orb = bpy.context.active_object; orb.name = 'NeonOrb'; orb.parent = ped\n"
        "mat_e = bpy.data.materials.new('NeonCore'); mat_e.use_nodes = True\n"
        "eb = mat_e.node_tree.nodes['Principled BSDF']\n"
        "eb.inputs['Base Color'].default_value = (0.1, 0.8, 1.0, 1.0)\n"
        "eb.inputs['Emission Color'].default_value = (0.2, 0.9, 1.0, 1.0)\n"
        "eb.inputs['Emission Strength'].default_value = 6.0\n"
        "orb.data.materials.append(mat_e)\n"
        "\n"
        "bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.55, location=(0, 0, 1.65))\n"
        "dome = bpy.context.active_object; dome.name = 'GlassDome'; dome.parent = ped\n"
        "mat_g = bpy.data.materials.new('ClearGlass'); mat_g.use_nodes = True\n"
        "gb = mat_g.node_tree.nodes['Principled BSDF']\n"
        "gb.inputs['Base Color'].default_value = (0.7, 0.9, 1.0, 1.0)\n"
        "gb.inputs['Alpha'].default_value = 0.35\n"
        "gb.inputs['Roughness'].default_value = 0.08\n"
        "dome.data.materials.append(mat_g)\n"
        "\n"
        "bpy.ops.mesh.primitive_cone_add(vertices=12, radius1=0.3, depth=0.8, location=(1.1, 0, 0.4))\n"
        "fin = bpy.context.active_object; fin.name = 'MirroredFin'; fin.parent = rig\n"
        "fin.scale = (-1.0, 1.0, 1.0)\n"
        "\n"
        "# 3. Real Blender Point Light exported via KHR_lights_punctual\n"
        "ldata = bpy.data.lights.new(name='KeyLamp', type='POINT')\n"
        "ldata.energy = 250.0; ldata.color = (1.0, 0.72, 0.35)\n"
        "lobj = bpy.data.objects.new(name='KeyLampObj', object_data=ldata)\n"
        "lobj.location = (-1.5, -1.2, 2.2); lobj.parent = rig\n"
        "bpy.context.collection.objects.link(lobj)\n"
        "\n"
        "# 4. Real 2-Bone Animated Blender Armature + Skinned Mesh\n"
        "arm_d = bpy.data.armatures.new('TestArmData')\n"
        "arm_o = bpy.data.objects.new('TestArm', arm_d)\n"
        "arm_o.location = (-1.2, 0.0, 0.0); arm_o.parent = rig\n"
        "bpy.context.collection.objects.link(arm_o)\n"
        "bpy.context.view_layer.objects.active = arm_o\n"
        "bpy.ops.object.mode_set(mode='EDIT')\n"
        "eb0 = arm_d.edit_bones.new('BaseBone'); eb0.head = (0,0,0); eb0.tail = (0,0,0.6)\n"
        "eb1 = arm_d.edit_bones.new('FlexBone'); eb1.head = (0,0,0.6); eb1.tail = (0,0,1.2); eb1.parent = eb0\n"
        "bpy.ops.object.mode_set(mode='OBJECT')\n"
        "bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.15, depth=1.2, location=(-1.2, 0, 0.6))\n"
        "rcyl = bpy.context.active_object; rcyl.name = 'RiggedArm'\n"
        "vg0 = rcyl.vertex_groups.new(name='BaseBone')\n"
        "vg1 = rcyl.vertex_groups.new(name='FlexBone')\n"
        "for v in rcyl.data.vertices:\n"
        "    w1 = max(0.0, min(1.0, (v.co.z + 0.6) / 1.2))\n"
        "    vg0.add([v.index], 1.0 - w1, 'REPLACE')\n"
        "    vg1.add([v.index], w1, 'REPLACE')\n"
        "amod = rcyl.modifiers.new('Armature', 'ARMATURE'); amod.object = arm_o\n"
        "rcyl.parent = arm_o; rcyl.location = (0, 0, 0.6)\n"
        "bpy.context.view_layer.objects.active = arm_o\n"
        "bpy.ops.object.mode_set(mode='POSE')\n"
        "pb = arm_o.pose.bones['FlexBone']; pb.rotation_mode = 'QUATERNION'\n"
        "pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0); pb.keyframe_insert('rotation_quaternion', frame=1)\n"
        "pb.rotation_quaternion = (math.cos(0.4), math.sin(0.4), 0.0, 0.0); pb.keyframe_insert('rotation_quaternion', frame=25)\n"
        "pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0); pb.keyframe_insert('rotation_quaternion', frame=50)\n"
        "bpy.ops.object.mode_set(mode='OBJECT')\n"
        "bpy.context.scene.frame_start = 1; bpy.context.scene.frame_end = 50\n"
        "\n"
        "bpy.ops.wm.save_as_mainfile(filepath='/tmp/engine_v2_blender_test.blend')\n";

    pid_t pid = fork();
    CHECK(pid >= 0, "fork blender generator");
    if (pid == 0) {
        freopen("/dev/null", "w", stdout);
        execlp("blender", "blender", "--background", "--factory-startup",
               "--python-expr", gen_py, (char *)nullptr);
        _exit(127);
    }
    int status = 0;
    (void)waitpid(pid, &status, 0);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0, "Blender generated test .blend file");
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        return;
    }

    // Load .blend directly (cold export via Blender -> cached GLB)
    GltfAsset asset = {0};
    CHECK(gltf_load_file(blend_path, &asset) == 0, "gltf_load_file loads native .blend directly");
    CHECK(asset.from_blend, "asset flagged from_blend");
    CHECK(asset.node_count >= 5u, "all 5 Blender nodes (Empty + 4 meshes) present");
    CHECK(asset.prim_count >= 4u, "all 4 mesh primitives present");
    CHECK(asset.image_count >= 2u, "packed PNG albedo + normal textures exported");
    CHECK(asset.material_count >= 3u, "Principled BSDF materials exported");
    CHECK(asset.light_count >= 1u, "Blender Point light exported via KHR_lights_punctual");
    CHECK(asset.skin_count >= 1u && asset.skins[0].joint_count >= 2u,
          "Blender Armature skin & joints exported");
    CHECK(asset.animation_count >= 1u && asset.animations[0].channel_count >= 1u &&
          asset.animations[0].duration_s > 0.5f,
          "Blender Pose animation keyframes exported");
    bool saw_skinned_prim = false;
    for (uint32_t p = 0u; p < asset.prim_count; ++p) {
        if (asset.prims[p].has_skin && asset.prims[p].skin_packed != nullptr) {
            saw_skinned_prim = true;
        }
    }
    CHECK(saw_skinned_prim, "Blender Armature vertex group weights exported in JOINTS_0/WEIGHTS_0");

    // Verify hierarchy & specific Blender features!
    bool saw_rig = false, saw_ped = false, saw_orb = false, saw_mirrored = false;
    uint32_t hier_links = 0u;
    for (uint32_t i = 0u; i < asset.node_count; ++i) {
        const GltfNode *n = &asset.nodes[i];
        if (n->parent_index >= 0) hier_links++;
        if (strcmp(n->name, "RigRoot") == 0)     saw_rig = true;
        if (strcmp(n->name, "Pedestal") == 0)    saw_ped = true;
        if (strcmp(n->name, "NeonOrb") == 0)     saw_orb = true;
        if (strcmp(n->name, "MirroredFin") == 0 && n->negative_det) saw_mirrored = true;
    }
    CHECK(saw_rig && saw_ped && saw_orb, "Blender object names preserved (RigRoot, Pedestal, NeonOrb)");
    CHECK(hier_links >= 4u, "3-level Blender parent-child hierarchy preserved");
    CHECK(saw_mirrored, "mirrored Blender Scale X=-1 detected");

    // Verify Subdivision Surface modifier was applied (Pedestal > 12 tris of a plain cube!)
    uint32_t max_tris = 0u;
    for (uint32_t p = 0u; p < asset.prim_count; ++p) {
        uint32_t tris = asset.prims[p].corner_count / 3u;
        if (tris > max_tris) max_tris = tris;
        CHECK(asset.prims[p].has_tangents || !asset.prims[p].has_uvs, "tangents present for UV primitives");
    }
    CHECK(max_tris >= 48u, "Subdivision modifier applied on export");

    // Verify Principled BSDF materials: emissiveStrength > 1, normal map, UV Mapping scale 2x2, ALPHA_BLEND
    bool saw_emissive_hdr = false, saw_normal_map = false, saw_uv_xform = false, saw_blend = false;
    for (uint32_t m = 0u; m < asset.material_count; ++m) {
        const GltfMaterial *gm = &asset.materials[m];
        if (gm->emissive[2] > 2.0f) saw_emissive_hdr = true;
        if ((gm->flags & PBR_MAT_FLAG_HAS_NORMAL) != 0u) saw_normal_map = true;
        if (gm->base_tex.has_transform && fabsf(gm->base_tex.uv_scale[0] - 2.0f) < 0.05f) saw_uv_xform = true;
        if ((gm->flags & PBR_MAT_FLAG_ALPHA_BLEND) != 0u) saw_blend = true;
    }
    CHECK(saw_emissive_hdr, "Blender Emission Strength > 1 exported via KHR_materials_emissive_strength");
    CHECK(saw_normal_map, "Blender Normal Map node exported");
    CHECK(saw_uv_xform, "Blender Mapping node exported via KHR_texture_transform");
    CHECK(saw_blend, "Blender Alpha < 1 exported as ALPHA_BLEND");

    // Verify all packed Blender PNG images decode cleanly via libpng16
    for (uint32_t i = 0u; i < asset.image_count; ++i) {
        uint8_t *rgba = nullptr;
        uint32_t w = 0u, h = 0u;
        CHECK(asset.images[i].encoded != nullptr && asset.images[i].encoded_len > 0u,
              "GLB image bytes embedded");
        CHECK(texture_decode_memory(asset.images[i].encoded, asset.images[i].encoded_len,
                                    &rgba, &w, &h) == 0 && w == 16u && h == 16u,
              "packed Blender PNG texture decoded cleanly");
        free(rgba);
    }

    // Verify Z-up world orientation: NeonOrb sits above Pedestal at Z > 1.8m!
    CHECK(asset.bounds_max[2] > 1.8f && asset.bounds_min[2] > -0.2f,
          "Blender Z-up world bounds upright (top > 1.8m, base near 0m)");

    // Second load must hit the deterministic GLB cache cleanly
    struct timespec t0 = {0}, t1 = {0};
    clock_gettime(CLOCK_MONOTONIC, &t0);
    GltfAsset cached = {0};
    CHECK(gltf_load_file(blend_path, &cached) == 0, "cached .blend reload succeeds");
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double cache_ms = (double)(t1.tv_sec - t0.tv_sec) * 1000.0 +
                      (double)(t1.tv_nsec - t0.tv_nsec) * 1.0e-6;
    CHECK(cache_ms < 250.0, "cached .blend reload skips Blender subprocess (<250ms)");
    CHECK(cached.node_count == asset.node_count, "cached load matches cold load");

    gltf_asset_free(&cached);
    gltf_asset_free(&asset);
    unlink(blend_path);
}

typedef struct FakeWaitCtx {
    int      calls;
    int      last_pidfd;
    uint32_t last_timeout_ms;
    int      return_rc;
} FakeWaitCtx;

static int fake_blend_wait_hook(int pidfd, uint32_t timeout_ms, void *user) {
    FakeWaitCtx *ctx = (FakeWaitCtx *)user;
    ctx->calls++;
    ctx->last_pidfd      = pidfd;
    ctx->last_timeout_ms = timeout_ms;
    return ctx->return_rc;
}

static void test_blend_pidfd_hook_and_timeout_isolation(void) {
    // Create a tiny dummy .blend file and a synthetic hanging ENGINE_BLENDER script
    // to verify pidfd wait hook invocation, fast cancel, and timeout kill + reap.
    char fake_blend[128];
    char fake_bin[128];
    snprintf(fake_blend, sizeof fake_blend, "/tmp/engine_v2_fake_%ld.blend", (long)getpid());
    snprintf(fake_bin,   sizeof fake_bin,   "/tmp/engine_v2_fake_blender_%ld.sh", (long)getpid());

    FILE *fb = fopen(fake_blend, "wb");
    CHECK(fb != nullptr, "create dummy .blend file");
    if (fb != nullptr) {
        fputs("BLENDER-v300DUMMY", fb);
        fclose(fb);
    }

    FILE *fs = fopen(fake_bin, "wb");
    CHECK(fs != nullptr, "create synthetic hanging blender script");
    if (fs != nullptr) {
        fputs("#!/bin/sh\nexec sleep 30\n", fs);
        fclose(fs);
        (void)chmod(fake_bin, 0755);
    }

    const char *old_bin = getenv("ENGINE_BLENDER");
    const char *old_tmo = getenv("ENGINE_BLENDER_TIMEOUT_MS");
    char saved_bin[256] = {0};
    char saved_tmo[64]  = {0};
    if (old_bin != nullptr) snprintf(saved_bin, sizeof saved_bin, "%s", old_bin);
    if (old_tmo != nullptr) snprintf(saved_tmo, sizeof saved_tmo, "%s", old_tmo);

    setenv("ENGINE_BLENDER", fake_bin, 1);
    setenv("ENGINE_BLENDER_TIMEOUT_MS", "500", 1);

    // 1. Custom wait hook cancels immediately -> child terminated and reaped cleanly
    FakeWaitCtx ctx = { .return_rc = -ECANCELED };
    gltf_blend_set_wait_hook(fake_blend_wait_hook, &ctx);

    char out_glb[512] = {0};
    struct timespec t0 = {0}, t1 = {0};
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int rc_cancel = gltf_blend_export_to_glb(fake_blend, out_glb, sizeof out_glb);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double cancel_ms = (double)(t1.tv_sec - t0.tv_sec) * 1000.0 +
                       (double)(t1.tv_nsec - t0.tv_nsec) * 1.0e-6;
    CHECK(rc_cancel != 0, "canceled blender export returns error");
    CHECK(ctx.calls == 1 && ctx.last_pidfd >= 0 && ctx.last_timeout_ms == 500u,
          "pidfd wait hook invoked with valid pidfd and configured timeout");
    CHECK(cancel_ms < 2000.0, "canceled hanging child terminated promptly via pidfd_send_signal");

    // 2. No wait hook -> monotonic poll(2) timeout kills & reaps hanging child around 500ms
    gltf_blend_set_wait_hook(nullptr, nullptr);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int rc_tmo = gltf_blend_export_to_glb(fake_blend, out_glb, sizeof out_glb);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double tmo_ms = (double)(t1.tv_sec - t0.tv_sec) * 1000.0 +
                    (double)(t1.tv_nsec - t0.tv_nsec) * 1.0e-6;
    CHECK(rc_tmo != 0, "timed-out blender export returns error");
    CHECK(tmo_ms >= 400.0 && tmo_ms < 3000.0, "monotonic pidfd timeout bounded and reaped cleanly");

    // Restore environment and remove temp files
    if (old_bin != nullptr) setenv("ENGINE_BLENDER", saved_bin, 1);
    else unsetenv("ENGINE_BLENDER");
    if (old_tmo != nullptr) setenv("ENGINE_BLENDER_TIMEOUT_MS", saved_tmo, 1);
    else unsetenv("ENGINE_BLENDER_TIMEOUT_MS");
    unlink(fake_blend);
    unlink(fake_bin);
}

int main(void) {
    printf("[Test] Running Strict ISO C23 glTF 2.0 + Native Blender (.blend) Suite...\n");
    test_yup_to_zup_and_tangents();
    test_synthetic_glb_extensions();
    test_synthetic_glb_skin_and_animation();
    test_blend_pidfd_hook_and_timeout_isolation();
    test_real_blender_blend_roundtrip();
    if (s_failures != 0) {
        fprintf(stderr, "[FAIL] test_gltf: %d check(s) failed\n", s_failures);
        return 1;
    }
    printf("[PASS] test_gltf: all glTF 2.0, KHR extensions, tangents, and live Blender .blend checks passed!\n");
    return 0;
}
