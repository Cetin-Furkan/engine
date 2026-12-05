// Slang 2026 Indirect Meshlet Depth / R32_UINT Visibility Buffer Vertex Shader
// Pointer-based BDA reads eliminate 224B struct copies & unrolled deform loops!

#include "scene_common.slang"

[[vk::push_constant]] SceneDrawPush pc;

struct VisVSOut {
    float4 sv_pos : SV_Position;
    [[vk::location(0)]] nointerpolation uint vis_id       : TEXCOORD0;
    [[vk::location(1)]] float2               v_uv         : TEXCOORD1;
    [[vk::location(2)]] float                v_alpha      : TEXCOORD2;
    [[vk::location(3)]] nointerpolation uint v_pbr_mat_id : TEXCOORD3;
    [[vk::location(4)]] nointerpolation uint v_inst_flags : TEXCOORD4;
};

[shader("vertex")]
VisVSOut main(uint vert_id : SV_VulkanVertexID, uint vulkan_inst_id : SV_VulkanInstanceID) {
    VisVSOut out;
    out.sv_pos       = float4(2.0, 2.0, 2.0, 1.0);
    out.vis_id       = 0u;
    out.v_uv         = float2(0.0, 0.0);
    out.v_alpha      = 1.0;
    out.v_pbr_mat_id = 0u;
    out.v_inst_flags = 0u;

    uint raw_pair = vulkan_inst_id;
    if (pc.phase_cmd_mode != 0u) {
        SceneDrawIndirectCmd *cmds = (pc.phase_cmd_mode == 1u)
            ? (SceneDrawIndirectCmd *)(pc.cull_slot_bda + k_slot_off_cmds1)
            : (SceneDrawIndirectCmd *)(pc.cull_slot_bda + k_slot_off_cmds2);
        SceneDrawIndirectCmd cmd = cmds[vulkan_inst_id];
        if (vert_id >= cmd.vertexCount) {
            return out;
        }
        raw_pair = cmd.firstInstance;
    }

    uint prim_id = vert_id / 3u;
    uint corner  = vert_id - prim_id * 3u;

    for (;;) {
        uint pair = WaveReadLaneFirst(raw_pair);
        if (pair == raw_pair) {
            uint inst_id    = pair >> 16u;
            uint meshlet_id = pair & 0xFFFFu;

            SceneMeshlet *ml = &((SceneMeshlet *)pc.meshlets_bda)[meshlet_id];
            if (prim_id < uint(ml->tri_count)) {
                SceneInstance *inst = &((SceneInstance *)(pc.cull_slot_bda + k_slot_off_instances))[inst_id];
                uint iflags = inst->flags;
                bool keep = true;
                uint c = corner;

                // MSAA Depth Pre-Pass solid filters (draw_flags bit 1 = solid single-sided + flipped;
                // draw_flags bit 2 = solid two-sided; skips alpha-mask cutouts cleanly in vertex stage).
                if ((pc.draw_flags & 2u) != 0u) {
                    if ((iflags & (k_scene_flag_alpha_mask | k_scene_flag_two_sided)) != 0u) {
                        keep = false;
                    } else if ((iflags & k_scene_flag_flip_winding) != 0u && c != 0u) {
                        c = 3u - c;
                    }
                } else if ((pc.draw_flags & 4u) != 0u) {
                    if ((iflags & k_scene_flag_alpha_mask) != 0u ||
                        (iflags & k_scene_flag_two_sided) == 0u) {
                        keep = false;
                    }
                }

                if (keep) {
                    uint packed_tri       = ((uint *)pc.triangles_bda)[ml->tri_offset + prim_id];
                    uint local_v          = (packed_tri >> (c * 8u)) & 0xFFu;
                    ScenePackedVertex *pv = &((ScenePackedVertex *)pc.vertices_bda)[ml->vert_offset + local_v];
                    uint4 v47             = *((uint4 *)(&pv->u));

                    float3 local_p = scene_dequantize_pos_ptr(pv, ml);
                    uint   dslot   = inst->deform_slot;
                    uint   def_s   = dslot & 0xFFu;
                    if ((iflags & k_scene_flag_skinned) != 0u) {
                        local_p = scene_skin_point_only(pc.cull_slot_bda, (dslot >> 8u) & 0xFFu, v47.w, local_p);
                    }
                    if (def_s != 0u) {
                        local_p = scene_deform_point_only(pc.cull_slot_bda, def_s, local_p);
                    }
                    float3 world_p = scene_transform_point_squash_ptr(local_p, inst);
                    float3 vpos    = view_of(world_p, pc.view.q, pc.view.cam);
                    out.sv_pos       = view_ndc_persp(vpos, pc.view.zoom, pc.view.persp, pc.width, pc.height, inst->depth_bias);
                    out.vis_id       = scene_visbuf_pack_id(inst_id, meshlet_id, prim_id);
                    out.v_uv         = float2(asfloat(v47.x), asfloat(v47.y));
                    out.v_alpha      = float((v47.z >> 24u) & 0xFFu) * (1.0 / 255.0);
                    out.v_pbr_mat_id = inst->pbr_mat_id;
                    out.v_inst_flags = iflags;
                }
            }
            break;
        }
    }
    return out;
}
