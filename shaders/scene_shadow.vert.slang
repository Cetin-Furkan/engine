// Slang 2026 Hardware Directional Shadow Map Vertex Shader for Unified Scene Meshlets
// Pointer-based BDA reads (zero 224B struct copies -> loads ONLY pos, origin/scale, world_r0..2!).

#include "scene_common.slang"

struct SceneShadowPush {
    uint64_t meshlets_bda;
    uint64_t vertices_bda;
    uint64_t triangles_bda;
    uint64_t cull_slot_bda;
    float4   vp_row0;
    float4   vp_row1;
    float4   vp_row2;
    float4   vp_row3;
    uint     indirect_mode;
    uint     pad0;
    uint     pad1;
    uint     pad2;
};

[[vk::push_constant]] SceneShadowPush pc;

[shader("vertex")]
float4 main(uint vert_id : SV_VulkanVertexID, uint vulkan_inst_id : SV_VulkanInstanceID) : SV_Position {
    uint raw_pair = (pc.indirect_mode != 0u)
        ? vulkan_inst_id
        : ((uint *)(pc.cull_slot_bda + k_slot_off_work))[vulkan_inst_id];
    uint prim_id = vert_id / 3u;
    uint corner  = vert_id - prim_id * 3u;

    float4 out_pos = float4(2.0, 2.0, 2.0, 1.0);
    // Subgroup waterfall promotes pair/ml/inst/deform_slot to CONVERGENT (uniform):
    // 1 iteration 100% of the time in DrawIndirectCount, converting all meshlet, instance,
    // and 24-node deform BDA reads from 8-lane scattered sends to 1-lane scalar oword reads!
    for (;;) {
        uint pair = WaveReadLaneFirst(raw_pair);
        if (pair == raw_pair) {
            uint inst_id    = pair >> 16u;
            uint meshlet_id = pair & 0xFFFFu;

            SceneMeshlet *ml = &((SceneMeshlet *)pc.meshlets_bda)[meshlet_id];
            if (prim_id < uint(ml->tri_count)) {
                SceneInstance *inst = &((SceneInstance *)(pc.cull_slot_bda + k_slot_off_instances))[inst_id];
                uint iflags = inst->flags;
                uint c = corner;
                if ((iflags & k_scene_flag_flip_winding) != 0u &&
                    (iflags & k_scene_flag_two_sided) == 0u && c != 0u) {
                    c = 3u - c;
                }
                uint packed_tri       = ((uint *)pc.triangles_bda)[ml->tri_offset + prim_id];
                uint local_v          = (packed_tri >> (c * 8u)) & 0xFFu;
                ScenePackedVertex *pv = &((ScenePackedVertex *)pc.vertices_bda)[ml->vert_offset + local_v];

                float3 local_p = scene_dequantize_pos_ptr(pv, ml);
                uint   dslot   = inst->deform_slot;
                uint   def_s   = dslot & 0xFFu;
                if ((iflags & k_scene_flag_skinned) != 0u) {
                    local_p = scene_skin_point_only(pc.cull_slot_bda, (dslot >> 8u) & 0xFFu, pv->pad0, local_p);
                }
                if (def_s != 0u) {
                    local_p = scene_deform_point_only(pc.cull_slot_bda, def_s, local_p);
                }
                float3 world_p = scene_transform_point_squash_ptr(local_p, inst);

                float4 wp = float4(world_p, 1.0);
                out_pos = float4(dot(pc.vp_row0, wp),
                                 dot(pc.vp_row1, wp),
                                 dot(pc.vp_row2, wp),
                                 dot(pc.vp_row3, wp));
            }
            break;
        }
    }
    return out_pos;
}
