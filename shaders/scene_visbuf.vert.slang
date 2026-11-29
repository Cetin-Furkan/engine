// Slang 2026 Indirect Meshlet Depth / R32_UINT Visibility Buffer Vertex Shader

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

    uint pair = vulkan_inst_id;
    if (pc.phase_cmd_mode != 0u) {
        SceneDrawIndirectCmd *cmds = (pc.phase_cmd_mode == 1u)
            ? (SceneDrawIndirectCmd *)(pc.cull_slot_bda + k_slot_off_cmds1)
            : (SceneDrawIndirectCmd *)(pc.cull_slot_bda + k_slot_off_cmds2);
        SceneDrawIndirectCmd cmd = cmds[vulkan_inst_id];
        if (vert_id >= cmd.vertexCount) {
            return out;
        }
        pair = cmd.firstInstance;
    }

    uint inst_id    = pair >> 16u;
    uint meshlet_id = pair & 0xFFFFu;
    uint prim_id    = vert_id / 3u;
    uint corner     = vert_id % 3u;

    SceneMeshlet ml = ((SceneMeshlet *)pc.meshlets_bda)[meshlet_id];
    if (prim_id >= uint(ml.tri_count)) {
        return out;
    }

    SceneInstance     inst = ((SceneInstance *)(pc.cull_slot_bda + k_slot_off_instances))[inst_id];

    // MSAA Depth Pre-Pass solid filters (draw_flags bit 1 = solid single-sided + flipped;
    // draw_flags bit 2 = solid two-sided; skips alpha-mask cutouts cleanly in vertex stage).
    if ((pc.draw_flags & 2u) != 0u) {
        if ((inst.flags & (k_scene_flag_alpha_mask | k_scene_flag_two_sided)) != 0u) {
            return out;
        }
        if ((inst.flags & k_scene_flag_flip_winding) != 0u && corner != 0u) {
            corner = 3u - corner;
        }
    } else if ((pc.draw_flags & 4u) != 0u) {
        if ((inst.flags & k_scene_flag_alpha_mask) != 0u ||
            (inst.flags & k_scene_flag_two_sided) == 0u) {
            return out;
        }
    }

    uint packed_tri = ((uint *)pc.triangles_bda)[ml.tri_offset + prim_id];
    uint local_v    = (packed_tri >> (corner * 8u)) & 0xFFu;
    ScenePackedVertex pv   = ((ScenePackedVertex *)pc.vertices_bda)[ml.vert_offset + local_v];

    out.sv_pos       = scene_transform_pos_only(pv, ml, inst, pc.cull_slot_bda, pc.view, pc.width, pc.height);
    out.vis_id       = scene_visbuf_pack_id(inst_id, meshlet_id, prim_id);
    out.v_uv         = float2(pv.u, pv.v);
    out.v_alpha      = float((pv.rgba8 >> 24u) & 0xFFu) * (1.0 / 255.0);
    out.v_pbr_mat_id = inst.pbr_mat_id;
    out.v_inst_flags = inst.flags;
    return out;
}
