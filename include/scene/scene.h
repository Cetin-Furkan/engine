#ifndef ENGINE_SCENE_H
#define ENGINE_SCENE_H

#include "vulkan/types.h"
#include <stddef.h>
#include <stdint.h>

// ============================================================================
// Engine v0.3.3: Unified Meshlet Scene Kernel, Subgroup Hi-Z Pyramid,
// Two-Phase GPU Occlusion Culling, R32_UINT Visibility Buffer & Bindless PBR
// ============================================================================

enum : uint32_t {
    K_SCENE_MESHLET_MAX_VERTS = 64u,
    K_SCENE_MESHLET_MAX_TRIS  = 124u,
    K_SCENE_HIZ_MAX_MIPS      = 12u,
    K_SCENE_MAX_MESHES        = 512u,
    K_SCENE_MAX_MESHLETS      = 16384u,
    K_SCENE_MAX_INSTANCES     = 512u,
    K_SCENE_MAX_DEFORM_SLOTS  = 16u,
    K_SCENE_DEFORM_MAX_NODES  = 24u,
    K_SCENE_MAX_SKIN_BONES    = 128u,
    K_SCENE_SKIN_POOL_BONES   = 256u,
    K_SCENE_MAX_SKIN_SLOTS    = 8u,
    K_SCENE_INVALID_MESH      = 0xFFFFFFFFu,
};

enum : uint32_t {
    SCENE_INST_FLAG_TWO_SIDED    = 1u << 0,
    SCENE_INST_FLAG_ALPHA_MASK   = 1u << 1,
    SCENE_INST_FLAG_ALPHA_BLEND  = 1u << 2,
    SCENE_INST_FLAG_PBR          = 1u << 3,
    SCENE_INST_FLAG_FLIP_WINDING = 1u << 4,
    SCENE_INST_FLAG_NO_GI_PROXY  = 1u << 5,
    SCENE_INST_FLAG_SKINNED      = 1u << 6,
};

enum : uint16_t {
    SCENE_VERT_FLAG_TAN_NEG_SIGN = 1u << 0, // Bitangent sign = -1 (0 => +1)
    SCENE_VERT_FLAG_HAS_TANGENT  = 1u << 1,
    SCENE_VERT_FLAG_HAS_UV       = 1u << 2,
};

// 32-byte quantized PBR vertex (2 coalesced 128-bit BDA loads):
// 16-bit local AABB position, snorm16 octahedral normal & tangent + handedness,
// exact float32 UV0 (preserves tiled Blender Mapping nodes), and RGBA8 vertex color / roughness.
typedef struct ScenePackedVertex {
    alignas(16) uint16_t px;
    uint16_t py;
    uint16_t pz;
    uint16_t tan_flags;
    int16_t  oct_nx;
    int16_t  oct_ny;
    int16_t  oct_tx;
    int16_t  oct_ty;
    float    u;
    float    v;
    uint32_t rgba8; // Legacy: R8|G8<<8|B8<<16|roughness8<<24; glTF PBR: COLOR_0 RGBA8
    uint32_t pad0;
} ScenePackedVertex;

static_assert(sizeof(ScenePackedVertex) == 32u, "ScenePackedVertex must be 32 bytes");

// 64-byte cache-line-aligned meshlet header stored in device-local BDA slab.
typedef struct SceneMeshlet {
    alignas(64) float origin[3]; // Local AABB minimum for 16-bit dequantization
    uint32_t vert_offset;        // First ScenePackedVertex in BDA vertex array
    float    scale[3];           // Local AABB extent (max - min)
    uint32_t tri_offset;         // First packed uint32_t (i0 | i1<<8 | i2<<16) in BDA index array
    float    center[3];          // Conservative post-quantization bounding sphere center
    float    radius;             // Conservative post-quantization bounding sphere radius
    int16_t  cone_axis_oct[2];   // Octahedral snorm16 average face normal axis
    int16_t  cone_cutoff_s16;    // Conservative -sin(half_angle) in snorm16 (-32768 disables cone cull)
    uint8_t  vert_count;         // 1..64
    uint8_t  tri_count;          // 1..124
    uint32_t mesh_id;            // Registered SceneMesh slot
    uint32_t flags;              // Reserved / meshlet flags
} SceneMeshlet;

static_assert(sizeof(SceneMeshlet) == 64u, "SceneMeshlet must be 64 bytes");

// 48-byte camera + material view block (matches ViewPush in shaders/camera.slang).
typedef struct SceneViewParams {
    uint64_t materials_bda;
    uint32_t mat_index;
    float    persp;
    float    qx, qy, qz, qw;
    float    cam_x, cam_y, cam_z;
    float    zoom;
} SceneViewParams;

static_assert(sizeof(SceneViewParams) == 48u, "SceneViewParams must match 48-byte ViewPush");

// 96-byte per-frame instance descriptor uploaded to transient BDA slice.
// Carries the full ECS row-major 3x4 affine world matrix and optional PBR material index.
typedef struct SceneInstance {
    alignas(16) float world_m[12]; // Row-major 3x4 affine local -> world
    float    squash;
    float    roughness;
    float    depth_bias;
    float    bound_scale;          // Provably conservative upper bound on ||M_3x3||_2
    uint32_t mat_index;            // Legacy LightingMatSlot index
    uint32_t mesh_id;
    uint32_t first_meshlet;
    uint32_t meshlet_count;
    uint32_t flags;                // SCENE_INST_FLAG_*
    uint32_t entity_id;
    uint32_t pbr_mat_id;           // 0 = legacy vertex-color path; >0 = PbrMaterialGpu index
    uint32_t deform_slot;          // 0 = rigid; 1..K_SCENE_MAX_DEFORM_SLOTS = GPU BDA soft-body field
} SceneInstance;

static_assert(sizeof(SceneInstance) == 96u, "SceneInstance must be 96 bytes");

// 32-byte volumetric RBF soft-body control node uploaded per frame into SceneCullSlot.
typedef struct SceneDeformNode {
    alignas(16) float rest_pos[3]; // Control center in instance local space
    float             inv_r2;      // 1 / (2 * sigma^2) Gaussian influence sharpness
    float             disp[3];     // Live AVBD displacement (pos - rest) in instance local space
    float             compliance;  // [0=rigid bone .. 1=soft flesh]
} SceneDeformNode;

static_assert(sizeof(SceneDeformNode) == 32u, "SceneDeformNode must be 32 bytes");

// 832-byte (64B-aligned) per-instance soft-body RBF deformation field.
typedef struct SceneDeformSlot {
    alignas(64) uint32_t node_count;
    float                max_disp;   // Conservative max |disp| in local units for meshlet culling
    float                debug_heat; // [0..1] optional compliance heatmap visualization blend
    uint32_t             pad0;
    SceneDeformNode      nodes[K_SCENE_DEFORM_MAX_NODES];
    uint32_t             pad_tail[12];
} SceneDeformSlot;

static_assert(sizeof(SceneDeformSlot) == 832u, "SceneDeformSlot must be 832 bytes");

// 48-byte row-major 3x4 affine skinning delta matrix (live_bone * inverse(bind_bone)).
typedef struct SceneSkinBone {
    alignas(16) float r0[4];
    float             r1[4];
    float             r2[4];
} SceneSkinBone;

static_assert(sizeof(SceneSkinBone) == 48u, "SceneSkinBone must be 48 bytes");

// 16-byte bone palette range header for multi-skeleton frames (up to 8 skeletons, 128 bones each).
typedef struct SceneSkinRange {
    uint32_t bone_offset;
    uint32_t bone_count;
    float    max_joint_pad;
    uint32_t pad0;
} SceneSkinRange;

static_assert(sizeof(SceneSkinRange) == 16u, "SceneSkinRange must be 16 bytes");

// 12480-byte (64B-aligned) unified GPU bone palette pool uploaded per frame into SceneCullSlot.
typedef struct SceneSkinPalette {
    alignas(64) uint32_t total_bones;
    uint32_t             slot_count;
    uint32_t             pad[14];
    SceneSkinRange       slots[K_SCENE_MAX_SKIN_SLOTS];
    SceneSkinBone        bones[K_SCENE_SKIN_POOL_BONES];
} SceneSkinPalette;

static_assert(sizeof(SceneSkinPalette) == 12480u, "SceneSkinPalette must be 12480 bytes");

// Pack 3-bone smooth linear-blend skinning indices (0..127) + weights into ScenePackedVertex.pad0 (0 extra bytes).
// Bit layout: bit 31 = enabled | b0:7 [0..6] | b1:7 [7..13] | b2:7 [14..20] | w0:5 [21..25] | w1:5 [26..30]
static inline uint32_t scene_pack_skin3(uint32_t b0, uint32_t b1, uint32_t b2,
                                        float w0, float w1) {
    if (w0 < 0.0f) w0 = 0.0f; else if (w0 > 1.0f) w0 = 1.0f;
    if (w1 < 0.0f) w1 = 0.0f; else if (w1 > 1.0f - w0) w1 = 1.0f - w0;
    uint32_t q0 = (uint32_t)(w0 * 31.0f + 0.5f);
    uint32_t q1 = (uint32_t)(w1 * 31.0f + 0.5f);
    if (q0 > 31u) {
        q0 = 31u;
    }
    if (q0 + q1 > 31u) {
        q1 = 31u - q0;
    }
    return 0x80000000u |
           (b0 & 0x7Fu) |
           ((b1 & 0x7Fu) << 7u) |
           ((b2 & 0x7Fu) << 14u) |
           ((q0 & 0x1Fu) << 21u) |
           ((q1 & 0x1Fu) << 26u);
}

// Legacy unindexed corner (compatible byte-for-byte with ObjCorner and MeshVertex).
typedef struct SceneCorner {
    float x, y, z;
    float nx, ny, nz;
    float r, g, b;
} SceneCorner;

static_assert(sizeof(SceneCorner) == 36u, "SceneCorner must match 36-byte MeshVertex/ObjCorner");

// Full PBR unindexed corner for glTF 2.0 / Blender meshes (position, normal, tangent+sign, UV0, COLOR_0).
typedef struct ScenePbrCorner {
    float x, y, z;
    float nx, ny, nz;
    float tx, ty, tz, tw; // tw = +1 or -1 when valid; 0 when tangent absent
    float u, v;
    float r, g, b, a;
} ScenePbrCorner;

static_assert(sizeof(ScenePbrCorner) == 64u, "ScenePbrCorner must be 64 bytes");

// CPU-built meshlet clusterization output ready for GPU BDA upload or unit inspection.
typedef struct SceneMeshletBuild {
    SceneMeshlet      *meshlets;
    uint32_t           meshlet_count;
    ScenePackedVertex *vertices;
    uint32_t           vertex_count;
    uint32_t          *triangles; // Packed (i0) | (i1 << 8) | (i2 << 16)
    uint32_t           triangle_count;
} SceneMeshletBuild;

// Analytical 2D / perspective-correct barycentric weights and screen-space partial derivatives.
typedef struct SceneBarycentrics2D {
    float lambda[3];     // Perspective-correct weights (lambda_0, lambda_1, lambda_2)
    float dlambda_dx[3]; // Analytical screen-space d(lambda)/dx (per pixel)
    float dlambda_dy[3]; // Analytical screen-space d(lambda)/dy (per pixel)
    float z_ndc;         // Screen-linear post-divide NDC depth
    bool  valid;         // False on degenerate zero-area triangle
} SceneBarycentrics2D;

// Live GPU culling, Hi-Z, and Visibility Buffer telemetry.
typedef struct SceneBenchStats {
    uint32_t registered_meshes;
    uint32_t slab_meshlets;
    uint64_t slab_bytes;
    uint64_t hiz_bytes;
    uint32_t active_instances;
    uint32_t active_meshlets;
    uint32_t visible_meshlets;
    uint32_t phase1_draws;
    uint32_t phase2_draws;
    uint32_t cone_culled;
    uint32_t frustum_culled;
    uint32_t hiz_culled;
    uint32_t hiz_mips;
    bool     visbuf_enabled;
    bool     hiz_enabled;
} SceneBenchStats;

// Slab watermark for reclaiming dynamically loaded model meshes on reload/switch.
typedef struct SceneSlabMark {
    uint32_t mesh_count;
    uint32_t ml_cursor;
    uint32_t vx_cursor;
    uint32_t tr_cursor;
} SceneSlabMark;

// ---------------------------------------------------------------------------
// 32-Bit Visibility Buffer ID Packing: ((instance_id + 1) : 11) | (meshlet_id : 14) | (prim_id : 7)
// Supports 2,047 instances x 16,384 meshlets (~2M triangles) x 124 tris/meshlet.
// 0u is reserved as the background clear sentinel.
// ---------------------------------------------------------------------------

static inline uint32_t scene_visbuf_pack(uint32_t instance_id, uint32_t meshlet_id, uint32_t prim_id) {
    uint32_t inst_p1 = (instance_id + 1u) & 0x7FFu;
    return (inst_p1 << 21u) | ((meshlet_id & 0x3FFFu) << 7u) | (prim_id & 0x7Fu);
}

static inline bool scene_visbuf_unpack(uint32_t vis_id, uint32_t *out_instance_id,
                                       uint32_t *out_meshlet_id, uint32_t *out_prim_id) {
    uint32_t inst_p1 = (vis_id >> 21u) & 0x7FFu;
    if (inst_p1 == 0u) {
        return false;
    }
    if (out_instance_id != nullptr) {
        *out_instance_id = inst_p1 - 1u;
    }
    if (out_meshlet_id != nullptr) {
        *out_meshlet_id = (vis_id >> 7u) & 0x3FFFu;
    }
    if (out_prim_id != nullptr) {
        *out_prim_id = vis_id & 0x7Fu;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Quantization, Analytical Barycentrics & Meshlet Clusterizer (CPU + Testable)
// ---------------------------------------------------------------------------

void scene_oct_encode_snorm16(float nx, float ny, float nz, int16_t out_oct[2]);
void scene_oct_decode_snorm16(const int16_t oct[2], float out_nrm[3]);

void scene_quantize_pos16(const float pos[3], const float origin[3], const float scale[3],
                          uint16_t out_q[3]);
void scene_dequantize_pos16(const uint16_t q[3], const float origin[3], const float scale[3],
                            float out_pos[3]);

uint32_t scene_pack_rgba8(float r, float g, float b, float roughness);

SceneBarycentrics2D scene_eval_barycentrics_2d(const float clip0[4], const float clip1[4],
                                               const float clip2[4], float px_center,
                                               float py_center, float viewport_w,
                                               float viewport_h);

[[nodiscard]] bool scene_self_check(void);

[[nodiscard]] int scene_build_meshlets(const SceneCorner *corners, uint32_t corner_count,
                                       float default_roughness, SceneMeshletBuild *out_build);
[[nodiscard]] int scene_build_meshlets_pbr(const ScenePbrCorner *corners, uint32_t corner_count,
                                           bool has_uv, bool has_tangent,
                                           SceneMeshletBuild *out_build);
[[nodiscard]] int scene_build_meshlets_skinned_pbr(const ScenePbrCorner *corners,
                                                   const uint32_t *skin_packed,
                                                   uint32_t corner_count,
                                                   bool has_uv, bool has_tangent,
                                                   SceneMeshletBuild *out_build);
[[nodiscard]] int scene_build_meshlets_indexed_skinned_pbr(
    const ScenePbrCorner *verts, const uint32_t *skin_packed, uint32_t vert_count,
    const uint32_t *indices, uint32_t index_count,
    uint32_t meshlet_flags, bool has_uv, bool has_tangent,
    SceneMeshletBuild *out_build);
void scene_meshlet_build_free(SceneMeshletBuild *build);

// ---------------------------------------------------------------------------
// GPU Scene Runtime (BDA Meshlet Slab, Subgroup Hi-Z, Two-Phase Cull, VisBuf)
// ---------------------------------------------------------------------------

[[nodiscard]] int scene_init(VulkanContext *vk, VkFormat color_format,
                             VkFormat depth_format, VkSampleCountFlagBits samples);
void scene_shutdown(VulkanContext *vk);

[[nodiscard]] uint32_t scene_register_mesh(const SceneCorner *corners, uint32_t corner_count,
                                           float default_roughness);
[[nodiscard]] uint32_t scene_register_mesh_pbr(const ScenePbrCorner *corners, uint32_t corner_count,
                                               bool has_uv, bool has_tangent);
[[nodiscard]] uint32_t scene_register_mesh_skinned_pbr(const ScenePbrCorner *corners,
                                                       const uint32_t *skin_packed,
                                                       uint32_t corner_count,
                                                       bool has_uv, bool has_tangent);
[[nodiscard]] uint32_t scene_register_mesh_prebaked(const SceneMeshlet *meshlets, uint32_t ml_cnt,
                                                    const ScenePackedVertex *verts, uint32_t vx_cnt,
                                                    const uint32_t *tris, uint32_t tr_cnt);
[[nodiscard]] uint32_t scene_alloc_stream_slot(uint32_t max_meshlets,
                                               uint32_t max_verts,
                                               uint32_t max_tris);
[[nodiscard]] bool scene_stream_slot_retired(uint32_t mesh_id);
[[nodiscard]] int scene_upload_stream_slot(uint32_t mesh_id,
                                           const SceneMeshlet *meshlets, uint32_t ml_cnt,
                                           const ScenePackedVertex *verts, uint32_t vx_cnt,
                                           const uint32_t *tris, uint32_t tr_cnt);
void scene_set_mesh_proxy_shape(uint32_t mesh_id, uint32_t proxy_kind, const float params[3]);
void scene_submit_gi_proxy(uint32_t proxy_kind, const float local_center[3],
                           const float half_extents[3], const float world_m[12],
                           uint32_t pbr_mat_id);
[[nodiscard]] int scene_update_mesh(uint32_t mesh_id, const SceneCorner *corners,
                                    uint32_t corner_count, float default_roughness);
[[nodiscard]] SceneSlabMark scene_slab_mark(void);
void scene_slab_restore(SceneSlabMark mark);

void scene_claim_frame(VkSemaphore acquire, uint64_t signal_point);
void scene_abort_frame(uint64_t signal_point);
void scene_begin_frame(uint32_t width, uint32_t height, const SceneViewParams *view);
void scene_submit_instance(uint32_t mesh_id, const float world_m[12],
                           float squash, float roughness, float depth_bias,
                           uint32_t mat_index, uint32_t flags, uint32_t entity_id);
void scene_submit_instance_pbr(uint32_t mesh_id, const float world_m[12],
                               uint32_t pbr_mat_id, uint32_t flags, uint32_t entity_id);
[[nodiscard]] uint32_t scene_submit_deform_field(const SceneDeformNode *nodes,
                                                 uint32_t node_count,
                                                 float debug_heat);
[[nodiscard]] uint64_t scene_deform_slot_bda(uint32_t deform_slot);
[[nodiscard]] uint32_t scene_submit_skin_palette(const float bone_matrices[][12], uint32_t bone_count,
                                                 float max_joint_pad);
void scene_submit_instance_pbr_deform(uint32_t mesh_id, const float world_m[12],
                                      uint32_t pbr_mat_id, uint32_t flags,
                                      uint32_t entity_id, uint32_t deform_slot);
void scene_submit_instance_pbr_skinned(uint32_t mesh_id, const float world_m[12],
                                       uint32_t pbr_mat_id, uint32_t flags,
                                       uint32_t entity_id, uint32_t deform_slot,
                                       uint32_t skin_slot);

void scene_prepare_draw(VkCommandBuffer cmd, uint32_t width, uint32_t height);
void scene_draw_shadow(VkCommandBuffer cmd, const float light_clip_vp[16]);
void scene_draw_opaque(VkCommandBuffer cmd, uint32_t width, uint32_t height);
void scene_draw_translucent(VkCommandBuffer cmd, uint32_t width, uint32_t height);

bool scene_visbuf_active(void);
bool scene_toggle_visbuf(void);
void scene_invalidate_hiz(void);
void scene_get_stats(SceneBenchStats *out_stats);

#endif /* ENGINE_SCENE_H */
