#include "sim/rve_gpu.h"
#include "vulkan/pipe.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

alignas(uint32_t) static const unsigned char k_gen_seed_spv[] = {
#embed "rve_gen_seed.comp.spv"
};
alignas(uint32_t) static const unsigned char k_gen_mesh_spv[] = {
#embed "rve_gen_mesh.comp.spv"
};
alignas(uint32_t) static const unsigned char k_grid_clear_spv[] = {
#embed "rve_grid_clear.comp.spv"
};
alignas(uint32_t) static const unsigned char k_grid_insert_spv[] = {
#embed "rve_grid_insert.comp.spv"
};
alignas(uint32_t) static const unsigned char k_dilatation_spv[] = {
#embed "rve_dilatation.comp.spv"
};
alignas(uint32_t) static const unsigned char k_itz_eval_spv[] = {
#embed "rve_itz_eval.comp.spv"
};
alignas(uint32_t) static const unsigned char k_binder_force_spv[] = {
#embed "rve_binder_force.comp.spv"
};
alignas(uint32_t) static const unsigned char k_grain_step_spv[] = {
#embed "rve_grain_step.comp.spv"
};
alignas(uint32_t) static const unsigned char k_integrate_spv[] = {
#embed "rve_integrate.comp.spv"
};
alignas(uint32_t) static const unsigned char k_reduce_boxes_spv[] = {
#embed "rve_reduce_boxes.comp.spv"
};
alignas(uint32_t) static const unsigned char k_reduce_global_spv[] = {
#embed "rve_reduce_global.comp.spv"
};

static_assert(sizeof k_gen_seed_spv      % 4u == 0u, "spv align");
static_assert(sizeof k_gen_mesh_spv      % 4u == 0u, "spv align");
static_assert(sizeof k_grid_clear_spv    % 4u == 0u, "spv align");
static_assert(sizeof k_grid_insert_spv   % 4u == 0u, "spv align");
static_assert(sizeof k_dilatation_spv    % 4u == 0u, "spv align");
static_assert(sizeof k_itz_eval_spv      % 4u == 0u, "spv align");
static_assert(sizeof k_binder_force_spv  % 4u == 0u, "spv align");
static_assert(sizeof k_grain_step_spv    % 4u == 0u, "spv align");
static_assert(sizeof k_integrate_spv     % 4u == 0u, "spv align");
static_assert(sizeof k_reduce_boxes_spv  % 4u == 0u, "spv align");
static_assert(sizeof k_reduce_global_spv % 4u == 0u, "spv align");

typedef struct RveMeshGenPush {
    uint64_t specs_bda;
    uint64_t recipes_bda;
    uint64_t hulls_bda;
    uint64_t verts_bda;
    uint32_t grain_count;
    uint32_t pad0;
} RveMeshGenPush;
static_assert(sizeof(RveMeshGenPush) == 40u, "RveMeshGenPush must be 40B");

static void emit_compute_barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier2 mb = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    };
    VkDependencyInfo dep = {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1u,
        .pMemoryBarriers    = &mb,
    };
    vkCmdPipelineBarrier2(cmd, &dep);
}

static int make_compute_layout(VulkanContext *vk, uint32_t bytes, VkPipelineLayout *out) {
    VkPushConstantRange pr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset     = 0u,
        .size       = bytes,
    };
    VkPipelineLayoutCreateInfo ci = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1u,
        .pPushConstantRanges    = &pr,
    };
    return (vkCreatePipelineLayout(vk->device, &ci, nullptr, out) == VK_SUCCESS) ? 0 : -1;
}

static int alloc_buf(RveGpuSim *sim, VkDeviceSize bytes, VkBufferUsageFlags usage,
                     bool host, DaBuffer *out) {
    VkDeviceSize sz = (bytes > 0u) ? bytes : 64u;
    if (da_buffer_create(sim->vk, sz, usage, host, out) != 0) return -1;
    sim->total_vram_bytes += (size_t)sz;
    return 0;
}

static int upload_meso_to_gpu(RveGpuSim *sim, const RveGridConfig *cfg) {
    rve_meso_free(&sim->meso);
    if (rve_meso_build(cfg, &sim->meso) != 0) return -1;
    const RveMesostructure *m = &sim->meso;

    const VkBufferUsageFlags u_bda = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    VulkanContext *vk = sim->vk;
    da_buffer_destroy(vk, &sim->nodes_buf);
    da_buffer_destroy(vk, &sim->fields_buf);
    da_buffer_destroy(vk, &sim->bonds_buf);
    da_buffer_destroy(vk, &sim->itz_bonds_buf);
    da_buffer_destroy(vk, &sim->node_itz_idx_buf);
    da_buffer_destroy(vk, &sim->grain_itz_idx_buf);
    da_buffer_destroy(vk, &sim->anchor_itz_idx_buf);
    da_buffer_destroy(vk, &sim->anchors_buf);
    da_buffer_destroy(vk, &sim->grains_buf[0]);
    da_buffer_destroy(vk, &sim->grains_buf[1]);
    da_buffer_destroy(vk, &sim->specs_buf);
    da_buffer_destroy(vk, &sim->recipes_buf);
    da_buffer_destroy(vk, &sim->hulls_buf);
    da_buffer_destroy(vk, &sim->verts_buf);
    da_buffer_destroy(vk, &sim->box_mats_buf);
    da_buffer_destroy(vk, &sim->box_meta_buf);
    da_buffer_destroy(vk, &sim->state_buf);
    da_buffer_destroy(vk, &sim->frames_buf);
    da_buffer_destroy(vk, &sim->frames_ring_buf);
    da_buffer_destroy(vk, &sim->engrams_buf);
    da_buffer_destroy(vk, &sim->grid_cnt_buf);
    da_buffer_destroy(vk, &sim->grid_ids_buf);
    da_buffer_destroy(vk, &sim->uniforms_buf);
    sim->total_vram_bytes = 0u;

    uint32_t total_cells = m->grid_cx * m->grid_cy * m->grid_cz;
    VkDeviceSize vert_sz = sim->enable_render
                         ? ((VkDeviceSize)m->grain_count * RVE_MAX_VERTS_PER_SHAPE * sizeof(RveGranMeshVertGpu))
                         : 64u;

    int rc = 0;
    rc |= alloc_buf(sim, (VkDeviceSize)m->node_count * sizeof(RveNodeGpu),                          u_bda, true, &sim->nodes_buf);
    rc |= alloc_buf(sim, (VkDeviceSize)m->node_count * sizeof(RveFieldGpu),                         u_bda, true, &sim->fields_buf);
    rc |= alloc_buf(sim, (VkDeviceSize)m->node_count * RVE_MAX_BINDER_NBRS * sizeof(RveBondGpu),    u_bda, true, &sim->bonds_buf);
    rc |= alloc_buf(sim, (VkDeviceSize)(m->itz_count > 0u ? m->itz_count : 1u) * sizeof(RveItzBondGpu), u_bda, true, &sim->itz_bonds_buf);
    rc |= alloc_buf(sim, (VkDeviceSize)(m->itz_count > 0u ? m->itz_count : 1u) * sizeof(uint32_t),  u_bda, true, &sim->node_itz_idx_buf);
    rc |= alloc_buf(sim, (VkDeviceSize)(m->itz_count > 0u ? m->itz_count : 1u) * sizeof(uint32_t),  u_bda, true, &sim->grain_itz_idx_buf);
    rc |= alloc_buf(sim, (VkDeviceSize)(m->itz_count > 0u ? m->itz_count : 1u) * sizeof(uint32_t),  u_bda, true, &sim->anchor_itz_idx_buf);
    rc |= alloc_buf(sim, (VkDeviceSize)m->anchor_count * sizeof(RveGrainAnchorGpu),                 u_bda, true, &sim->anchors_buf);
    rc |= alloc_buf(sim, (VkDeviceSize)m->grain_count  * sizeof(RveGrainGpu),                       u_bda, true, &sim->grains_buf[0]);
    rc |= alloc_buf(sim, (VkDeviceSize)m->grain_count  * sizeof(RveGrainGpu),                       u_bda, true, &sim->grains_buf[1]);
    rc |= alloc_buf(sim, (VkDeviceSize)m->grain_count  * sizeof(RveGranShapeSpecGpu),               u_bda, true, &sim->specs_buf);
    rc |= alloc_buf(sim, (VkDeviceSize)m->grain_count  * sizeof(RveGranRecipeGpu),                  u_bda, true, &sim->recipes_buf);
    rc |= alloc_buf(sim, (VkDeviceSize)m->grain_count  * sizeof(RveGranHullGpu),                    u_bda, true, &sim->hulls_buf);
    rc |= alloc_buf(sim, vert_sz,                                                                   u_bda, false,&sim->verts_buf);
    rc |= alloc_buf(sim, (VkDeviceSize)m->box_count    * sizeof(RveBoxMatGpu),                      u_bda, true, &sim->box_mats_buf);
    rc |= alloc_buf(sim, (VkDeviceSize)m->box_count    * sizeof(RveBoxMetaGpu),                     u_bda, true, &sim->box_meta_buf);
    rc |= alloc_buf(sim, sizeof(RveSimStateGpu),                                                    u_bda, true, &sim->state_buf);
    rc |= alloc_buf(sim, (VkDeviceSize)(1u + m->box_count) * sizeof(RveGroundTruthFrame),           u_bda, true, &sim->frames_buf);
    rc |= alloc_buf(sim, (VkDeviceSize)RVE_RING_SLOTS * (sizeof(RveGroundTruthFrame) + sizeof(RveSimStateGpu)), u_bda, true, &sim->frames_ring_buf);
    rc |= alloc_buf(sim, (VkDeviceSize)m->box_count * sizeof(RveEngramSample),                      u_bda, true, &sim->engrams_buf);
    rc |= alloc_buf(sim, (VkDeviceSize)total_cells * sizeof(uint32_t),                              u_bda, false,&sim->grid_cnt_buf);
    rc |= alloc_buf(sim, (VkDeviceSize)total_cells * RVE_CELL_CAP * sizeof(uint32_t),               u_bda, false,&sim->grid_ids_buf);
    rc |= alloc_buf(sim, sizeof(RveUniformsGpu),                                                    u_bda, true, &sim->uniforms_buf);
    if (rc != 0) return -1;

    rc |= da_buffer_write(&sim->nodes_buf,  0u, m->nodes,  (VkDeviceSize)m->node_count * sizeof(RveNodeGpu));
    rc |= da_buffer_write(&sim->fields_buf, 0u, m->fields, (VkDeviceSize)m->node_count * sizeof(RveFieldGpu));
    rc |= da_buffer_write(&sim->bonds_buf,  0u, m->bonds,  (VkDeviceSize)m->node_count * RVE_MAX_BINDER_NBRS * sizeof(RveBondGpu));
    if (m->itz_count > 0u) {
        rc |= da_buffer_write(&sim->itz_bonds_buf,      0u, m->itz_bonds,      (VkDeviceSize)m->itz_count * sizeof(RveItzBondGpu));
        rc |= da_buffer_write(&sim->node_itz_idx_buf,   0u, m->node_itz_idx,   (VkDeviceSize)m->itz_count * sizeof(uint32_t));
        rc |= da_buffer_write(&sim->grain_itz_idx_buf,  0u, m->grain_itz_idx,  (VkDeviceSize)m->itz_count * sizeof(uint32_t));
        rc |= da_buffer_write(&sim->anchor_itz_idx_buf, 0u, m->anchor_itz_idx, (VkDeviceSize)m->itz_count * sizeof(uint32_t));
    }
    rc |= da_buffer_write(&sim->anchors_buf,    0u, m->anchors,  (VkDeviceSize)m->anchor_count * sizeof(RveGrainAnchorGpu));
    rc |= da_buffer_write(&sim->grains_buf[0],  0u, m->grains,   (VkDeviceSize)m->grain_count  * sizeof(RveGrainGpu));
    rc |= da_buffer_write(&sim->grains_buf[1],  0u, m->grains,   (VkDeviceSize)m->grain_count  * sizeof(RveGrainGpu));
    rc |= da_buffer_write(&sim->specs_buf,      0u, m->specs,    (VkDeviceSize)m->grain_count  * sizeof(RveGranShapeSpecGpu));
    rc |= da_buffer_write(&sim->recipes_buf,    0u, m->recipes,  (VkDeviceSize)m->grain_count  * sizeof(RveGranRecipeGpu));
    rc |= da_buffer_write(&sim->hulls_buf,      0u, m->hulls,    (VkDeviceSize)m->grain_count  * sizeof(RveGranHullGpu));
    rc |= da_buffer_write(&sim->box_mats_buf,   0u, m->box_mats, (VkDeviceSize)m->box_count    * sizeof(RveBoxMatGpu));
    rc |= da_buffer_write(&sim->box_meta_buf,   0u, m->box_meta, (VkDeviceSize)m->box_count    * sizeof(RveBoxMetaGpu));

    RveSimStateGpu init_st = { .platen_y = (float)m->ny * m->box_size_m };
    rc |= da_buffer_write(&sim->state_buf, 0u, &init_st, sizeof init_st);

    float dt = (cfg->base_spec.dt_s > 1.0e-10f) ? cfg->base_spec.dt_s : m->dt_s;
    sim->total_steps = (cfg->base_spec.total_steps > 0u) ? cfg->base_spec.total_steps : 300u;

    sim->uniforms_cpu = (RveUniformsGpu){
        .nodes_bda          = sim->nodes_buf.address,
        .fields_bda         = sim->fields_buf.address,
        .bonds_bda          = sim->bonds_buf.address,
        .itz_bonds_bda      = sim->itz_bonds_buf.address,
        .node_itz_idx_bda   = sim->node_itz_idx_buf.address,
        .grain_itz_idx_bda  = sim->grain_itz_idx_buf.address,
        .anchors_bda        = sim->anchors_buf.address,
        .specs_bda          = sim->specs_buf.address,
        .recipes_bda        = sim->recipes_buf.address,
        .hulls_bda          = sim->hulls_buf.address,
        .anchor_itz_idx_bda = sim->anchor_itz_idx_buf.address,
        .box_mats_bda       = sim->box_mats_buf.address,
        .box_meta_bda       = sim->box_meta_buf.address,
        .state_bda          = sim->state_buf.address,
        .frames_bda         = sim->frames_buf.address,
        .engrams_bda        = sim->engrams_buf.address,
        .grid_cnt_bda       = sim->grid_cnt_buf.address,
        .grid_ids_bda       = sim->grid_ids_buf.address,
        .node_count         = m->node_count,
        .grain_count        = m->grain_count,
        .anchor_count       = m->anchor_count,
        .itz_count          = m->itz_count,
        .box_count          = m->box_count,
        .nx                 = m->nx,
        .ny                 = m->ny,
        .nz                 = m->nz,
        .grid_n             = m->grid_n,
        .gx                 = m->gx,
        .gy                 = m->gy,
        .gz                 = m->gz,
        .load_mode          = (uint32_t)cfg->base_spec.load_mode,
        .total_steps        = sim->total_steps,
        .dt_s               = dt,
        .spacing_m          = m->spacing_m,
        .horizon_m          = m->horizon_m,
        .particle_vol       = m->particle_vol,
        .target_strain      = cfg->base_spec.target_strain,
        .target_axial_pa    = cfg->base_spec.target_axial_stress_pa,
        .confining_pa       = cfg->base_spec.confining_pressure_pa,
        .platen_mu          = cfg->base_spec.platen_friction_mu,
        .box_size_m         = m->box_size_m,
        .cell_size_m        = m->cell_size_m,
        .m_ref              = m->m_ref,
        .seam_scale         = (cfg->interface_seam_scale > 0.01f) ? cfg->interface_seam_scale : 1.0f,
        .grid_cx            = m->grid_cx,
        .grid_cy            = m->grid_cy,
        .grid_cz            = m->grid_cz,
        .cell_cap           = RVE_CELL_CAP,
        .top_count          = m->top_count,
        .bot_count          = m->bot_count,
    };
    rc |= da_buffer_write(&sim->uniforms_buf, 0u, &sim->uniforms_cpu, sizeof(RveUniformsGpu));

    sim->active_grain_buf = 0u;
    sim->step_idx         = 0u;
    sim->dirty_meshes     = true;
    sim->telem_valid      = false;
    sim->last_state       = init_st;
    memset(&sim->last_frame, 0, sizeof(sim->last_frame));
    for (uint32_t i = 0u; i < RVE_RING_SLOTS; ++i) sim->ring_points[i] = 0u;
    return rc;
}

int rve_gpu_sim_init(VulkanContext *vk, RveGpuSim *sim,
                     const RveGridConfig *cfg, bool enable_render) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE || sim == nullptr || cfg == nullptr) {
        return -1;
    }
    *sim = (RveGpuSim){ .vk = vk, .enable_render = enable_render };

    if (make_compute_layout(vk, sizeof(RvePush), &sim->layout) != 0 ||
        make_compute_layout(vk, sizeof(RveMeshGenPush), &sim->mesh_layout) != 0) {
        rve_gpu_sim_shutdown(sim);
        return -1;
    }

    VulkanComputePipeEx c_mesh = { .spv = k_gen_seed_spv, .spv_bytes = sizeof k_gen_seed_spv, .layout = sim->mesh_layout, .require_full_subgroups = false };
    sim->pipe_gen_seed = vulkan_compute_pipeline_ex(vk, &c_mesh);
    c_mesh.spv = k_gen_mesh_spv; c_mesh.spv_bytes = sizeof k_gen_mesh_spv;
    sim->pipe_gen_mesh = vulkan_compute_pipeline_ex(vk, &c_mesh);

    VulkanComputePipeEx c_sim = { .layout = sim->layout, .require_full_subgroups = false };
    c_sim.spv = k_grid_clear_spv;   c_sim.spv_bytes = sizeof k_grid_clear_spv;   sim->pipe_grid_clear   = vulkan_compute_pipeline_ex(vk, &c_sim);
    c_sim.spv = k_grid_insert_spv;  c_sim.spv_bytes = sizeof k_grid_insert_spv;  sim->pipe_grid_insert  = vulkan_compute_pipeline_ex(vk, &c_sim);
    c_sim.spv = k_dilatation_spv;   c_sim.spv_bytes = sizeof k_dilatation_spv;   sim->pipe_dilatation   = vulkan_compute_pipeline_ex(vk, &c_sim);
    c_sim.spv = k_itz_eval_spv;     c_sim.spv_bytes = sizeof k_itz_eval_spv;     sim->pipe_itz_eval     = vulkan_compute_pipeline_ex(vk, &c_sim);
    c_sim.spv = k_binder_force_spv; c_sim.spv_bytes = sizeof k_binder_force_spv; sim->pipe_binder_force = vulkan_compute_pipeline_ex(vk, &c_sim);
    c_sim.spv = k_grain_step_spv;   c_sim.spv_bytes = sizeof k_grain_step_spv;   sim->pipe_grain_step   = vulkan_compute_pipeline_ex(vk, &c_sim);
    c_sim.spv = k_integrate_spv;    c_sim.spv_bytes = sizeof k_integrate_spv;    sim->pipe_integrate    = vulkan_compute_pipeline_ex(vk, &c_sim);
    c_sim.spv = k_reduce_boxes_spv; c_sim.spv_bytes = sizeof k_reduce_boxes_spv; sim->pipe_reduce_boxes = vulkan_compute_pipeline_ex(vk, &c_sim);
    c_sim.spv = k_reduce_global_spv;c_sim.spv_bytes = sizeof k_reduce_global_spv;sim->pipe_reduce_global= vulkan_compute_pipeline_ex(vk, &c_sim);

    if (!sim->pipe_gen_seed || !sim->pipe_gen_mesh || !sim->pipe_grid_clear ||
        !sim->pipe_grid_insert || !sim->pipe_dilatation || !sim->pipe_itz_eval ||
        !sim->pipe_binder_force || !sim->pipe_grain_step || !sim->pipe_integrate ||
        !sim->pipe_reduce_boxes || !sim->pipe_reduce_global) {
        rve_gpu_sim_shutdown(sim);
        return -1;
    }

    if (upload_meso_to_gpu(sim, cfg) != 0) {
        rve_gpu_sim_shutdown(sim);
        return -1;
    }
    sim->ready = true;
    return 0;
}

void rve_gpu_sim_shutdown(RveGpuSim *sim) {
    if (sim == nullptr) return;
    VulkanContext *vk = sim->vk;
    if (vk != nullptr && vk->device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(vk->device);
        da_buffer_destroy(vk, &sim->nodes_buf);
        da_buffer_destroy(vk, &sim->fields_buf);
        da_buffer_destroy(vk, &sim->bonds_buf);
        da_buffer_destroy(vk, &sim->itz_bonds_buf);
        da_buffer_destroy(vk, &sim->node_itz_idx_buf);
        da_buffer_destroy(vk, &sim->grain_itz_idx_buf);
        da_buffer_destroy(vk, &sim->anchor_itz_idx_buf);
        da_buffer_destroy(vk, &sim->anchors_buf);
        da_buffer_destroy(vk, &sim->grains_buf[0]);
        da_buffer_destroy(vk, &sim->grains_buf[1]);
        da_buffer_destroy(vk, &sim->specs_buf);
        da_buffer_destroy(vk, &sim->recipes_buf);
        da_buffer_destroy(vk, &sim->hulls_buf);
        da_buffer_destroy(vk, &sim->verts_buf);
        da_buffer_destroy(vk, &sim->box_mats_buf);
        da_buffer_destroy(vk, &sim->box_meta_buf);
        da_buffer_destroy(vk, &sim->state_buf);
        da_buffer_destroy(vk, &sim->frames_buf);
        da_buffer_destroy(vk, &sim->frames_ring_buf);
        da_buffer_destroy(vk, &sim->engrams_buf);
        da_buffer_destroy(vk, &sim->grid_cnt_buf);
        da_buffer_destroy(vk, &sim->grid_ids_buf);
        da_buffer_destroy(vk, &sim->uniforms_buf);

        VkPipeline pipes[11] = {
            sim->pipe_gen_seed, sim->pipe_gen_mesh, sim->pipe_grid_clear, sim->pipe_grid_insert,
            sim->pipe_dilatation, sim->pipe_itz_eval, sim->pipe_binder_force, sim->pipe_grain_step,
            sim->pipe_integrate, sim->pipe_reduce_boxes, sim->pipe_reduce_global,
        };
        for (int i = 0; i < 11; ++i) {
            if (pipes[i] != VK_NULL_HANDLE) vulkan_pipe_release(vk, pipes[i]);
        }
        if (sim->layout      != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, sim->layout,      nullptr);
        if (sim->mesh_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, sim->mesh_layout, nullptr);
    }
    rve_meso_free(&sim->meso);
    *sim = (RveGpuSim){0};
}

int rve_gpu_sim_reset(RveGpuSim *sim, const RveGridConfig *cfg) {
    if (sim == nullptr || !sim->ready || sim->vk == nullptr || cfg == nullptr) return -1;
    vkDeviceWaitIdle(sim->vk->device);
    return upload_meso_to_gpu(sim, cfg);
}

static void record_substep_dispatches(RveGpuSim *sim, VkCommandBuffer cmd, bool do_reduce) {
    const uint32_t wg_nodes  = (sim->meso.node_count  + 63u) / 64u;
    const uint32_t wg_grains = (sim->meso.grain_count + 63u) / 64u;
    const uint32_t wg_itz    = (sim->meso.itz_count > 0u) ? ((sim->meso.itz_count + 63u) / 64u) : 1u;
    const uint32_t tot_cells = sim->meso.grid_cx * sim->meso.grid_cy * sim->meso.grid_cz;
    const uint32_t wg_cells  = (tot_cells + 63u) / 64u;

    uint32_t src_g = sim->active_grain_buf;
    uint32_t dst_g = src_g ^ 1u;

    RvePush push = {
        .uniforms_bda   = sim->uniforms_buf.address,
        .grains_in_bda  = sim->grains_buf[src_g].address,
        .grains_out_bda = sim->grains_buf[dst_g].address,
        .step_idx       = sim->step_idx,
        .total_steps    = sim->total_steps,
        .record_flag    = do_reduce ? 1u : 0u,
        .pass_param     = do_reduce ? 0u : 1u,
    };
    vkCmdPushConstants(cmd, sim->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof push, &push);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_grid_clear);
    vkCmdDispatch(cmd, wg_cells, 1u, 1u);
    emit_compute_barrier(cmd);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_grid_insert);
    vkCmdDispatch(cmd, wg_nodes, 1u, 1u);
    emit_compute_barrier(cmd);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_dilatation);
    vkCmdDispatch(cmd, wg_nodes, 1u, 1u);
    emit_compute_barrier(cmd);

    if (sim->meso.itz_count > 0u) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_itz_eval);
        vkCmdDispatch(cmd, wg_itz, 1u, 1u);
        emit_compute_barrier(cmd);
    }

    // Disjoint writes: binder_force writes fields[], bonds[]; grain_step writes grains_out[]
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_binder_force);
    vkCmdDispatch(cmd, wg_nodes, 1u, 1u);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_grain_step);
    vkCmdDispatch(cmd, wg_grains, 1u, 1u);
    emit_compute_barrier(cmd);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_integrate);
    vkCmdDispatch(cmd, wg_nodes, 1u, 1u);
    emit_compute_barrier(cmd);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_reduce_boxes);
    vkCmdDispatch(cmd, sim->meso.box_count, 1u, 1u);
    emit_compute_barrier(cmd);

    if (do_reduce) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_reduce_global);
        vkCmdDispatch(cmd, 1u, 1u, 1u);
        emit_compute_barrier(cmd);
    }

    sim->active_grain_buf = dst_g;
    sim->step_idx++;
}

void rve_gpu_sim_record(RveGpuSim *sim, VkCommandBuffer cmd, uint32_t substeps,
                        VkSemaphore acquire, uint64_t signal_point) {
    if (sim == nullptr || !sim->ready || sim->vk == nullptr) return;

    const VkDeviceSize slot_stride = sizeof(RveGroundTruthFrame) + sizeof(RveSimStateGpu);
    if (acquire != VK_NULL_HANDLE && sim->frames_ring_buf.map != nullptr) {
        uint64_t best_pt = 0u;
        int best_slot = -1;
        for (uint32_t i = 0u; i < RVE_RING_SLOTS; ++i) {
            if (sim->ring_points[i] != 0u && sim->ring_points[i] > best_pt &&
                vulkan_timeline_retired(sim->vk, acquire, sim->ring_points[i])) {
                best_pt   = sim->ring_points[i];
                best_slot = (int)i;
            }
        }
        if (best_slot >= 0) {
            const uint8_t *src = (const uint8_t *)sim->frames_ring_buf.map + (size_t)best_slot * (size_t)slot_stride;
            memcpy(&sim->last_frame, src, sizeof(RveGroundTruthFrame));
            memcpy(&sim->last_state, src + sizeof(RveGroundTruthFrame), sizeof(RveSimStateGpu));
            sim->last_frame.sim_time_s = (double)sim->last_frame.step_index * (double)sim->uniforms_cpu.dt_s;
            sim->telem_valid = (sim->last_state.step_counter > 0u);
        }
    }

    bool did_compute = false;
    if (sim->dirty_meshes) {
        sim->dirty_meshes = false;
        RveMeshGenPush mg = {
            .specs_bda   = sim->specs_buf.address,
            .recipes_bda = sim->recipes_buf.address,
            .hulls_bda   = sim->hulls_buf.address,
            .verts_bda   = sim->verts_buf.address,
            .grain_count = sim->meso.grain_count,
        };
        vkCmdPushConstants(cmd, sim->mesh_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof mg, &mg);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_gen_seed);
        vkCmdDispatch(cmd, (sim->meso.grain_count + 63u) / 64u, 1u, 1u);
        emit_compute_barrier(cmd);

        if (sim->enable_render) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_gen_mesh);
            const uint32_t mesh_tris = sim->meso.grain_count * RVE_COARSE_TRIS;
            vkCmdDispatch(cmd, (mesh_tris + 63u) / 64u, 1u, 1u);
            emit_compute_barrier(cmd);
        }
        did_compute = true;
    }

    if (substeps > 0u) {
        if (substeps > 32u) substeps = 32u;
        for (uint32_t s = 0u; s < substeps; ++s) {
            record_substep_dispatches(sim, cmd, (s + 1u == substeps));
        }
        did_compute = true;
    }

    if (did_compute) {
        VkMemoryBarrier2 to_draw = {
            .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .dstStageMask  = VK_PIPELINE_STAGE_2_COPY_BIT |
                             VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                             VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT |
                             VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
        };
        VkDependencyInfo dep_draw = {
            .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1u,
            .pMemoryBarriers    = &to_draw,
        };
        vkCmdPipelineBarrier2(cmd, &dep_draw);

        uint32_t slot = sim->ring_cursor % RVE_RING_SLOTS;
        VkBufferCopy regions[2] = {
            {
                .srcOffset = sim->frames_buf.offset,
                .dstOffset = sim->frames_ring_buf.offset + (VkDeviceSize)slot * slot_stride,
                .size      = sizeof(RveGroundTruthFrame),
            },
            {
                .srcOffset = sim->state_buf.offset,
                .dstOffset = sim->frames_ring_buf.offset + (VkDeviceSize)slot * slot_stride + sizeof(RveGroundTruthFrame),
                .size      = sizeof(RveSimStateGpu),
            },
        };
        vkCmdCopyBuffer(cmd, sim->frames_buf.buffer, sim->frames_ring_buf.buffer, 1u, &regions[0]);
        vkCmdCopyBuffer(cmd, sim->state_buf.buffer,  sim->frames_ring_buf.buffer, 1u, &regions[1]);
        sim->ring_points[slot] = signal_point;
        sim->ring_cursor++;
    }
}

int rve_gpu_run_headless_reuse(RveGpuSim *sim, const RveGridConfig *cfg,
                               uint32_t steps, uint32_t export_stride,
                               RveHeadlessResult *out_res) {
    if (sim == nullptr || !sim->ready || sim->vk == nullptr || cfg == nullptr || out_res == nullptr || steps == 0u) {
        return -1;
    }
    VulkanContext *vk = sim->vk;
    memset(out_res, 0, sizeof(*out_res));

    RveGridConfig run_cfg = *cfg;
    run_cfg.base_spec.total_steps = steps;
    if (export_stride == 0u) export_stride = steps;

    if (rve_gpu_sim_reset(sim, &run_cfg) != 0) {
        return -1;
    }

    uint32_t max_frames = (steps + export_stride - 1u) / export_stride + 1u;
    RveGroundTruthFrame *frames  = calloc(max_frames, sizeof(RveGroundTruthFrame));
    RveGroundTruthFrame *bframes = calloc(sim->meso.box_count, sizeof(RveGroundTruthFrame));
    RveEngramSample     *engrams = calloc(sim->meso.box_count, sizeof(RveEngramSample));
    RveGrainKinematics  *kins    = calloc(sim->meso.grain_count, sizeof(RveGrainKinematics));
    float              (*fquats)[4] = calloc(max_frames, sizeof(float[4]));
    if (!frames || !bframes || !engrams || !kins || !fquats) {
        free(frames); free(bframes); free(engrams); free(kins); free(fquats);
        return -1;
    }

    bool use_ts = (vk->device_info.graphics_ts_valid_bits > 0u && vk->device_info.limits.timestampPeriod > 0.0f);
    VkQueryPool qp = VK_NULL_HANDLE;
    if (use_ts) {
        VkQueryPoolCreateInfo qci = {
            .sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType  = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = 2u,
        };
        if (vkCreateQueryPool(vk->device, &qci, nullptr, &qp) != VK_SUCCESS) {
            qp = VK_NULL_HANDLE;
            use_ts = false;
        }
    }

    VkCommandBufferAllocateInfo cbai = {
        .sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool        = vk->cmd_pool,
        .level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1u,
    };
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkAllocateCommandBuffers(vk->device, &cbai, &cmd) != VK_SUCCESS ||
        vkCreateFence(vk->device, &fci, nullptr, &fence) != VK_SUCCESS) {
        if (fence != VK_NULL_HANDLE) vkDestroyFence(vk->device, fence, nullptr);
        if (cmd != VK_NULL_HANDLE) vkFreeCommandBuffers(vk->device, vk->cmd_pool, 1u, &cmd);
        if (qp != VK_NULL_HANDLE) vkDestroyQueryPool(vk->device, qp, nullptr);
        free(frames); free(bframes); free(engrams); free(kins); free(fquats);
        return -1;
    }

    double gpu_total_ms = 0.0;
    uint32_t frame_n = 0u;
    float peak_axial = 0.0f, peak_shear = 0.0f;

    const uint32_t max_chunk = (sim->meso.node_count > 20000u) ? 8u : 16u;
    uint32_t remaining = steps;
    bool first_batch = true;
    while (remaining > 0u) {
        uint32_t batch = (remaining > export_stride) ? export_stride : remaining;
        remaining -= batch;

        uint32_t batch_rem = batch;
        while (batch_rem > 0u) {
            uint32_t chunk = (batch_rem > max_chunk) ? max_chunk : batch_rem;
            batch_rem -= chunk;
            bool window_end = (batch_rem == 0u);

            VkResult vr = vkResetFences(vk->device, 1u, &fence);
            if (vr != VK_SUCCESS) {
                fprintf(stderr, "[RVE-GPU] vkResetFences failed (VkResult=%d) at step=%u/%u\n",
                        (int)vr, sim->step_idx, steps);
                goto fail_vk;
            }
            vr = vkResetCommandBuffer(cmd, 0u);
            if (vr != VK_SUCCESS) {
                fprintf(stderr, "[RVE-GPU] vkResetCommandBuffer failed (VkResult=%d) at step=%u/%u\n",
                        (int)vr, sim->step_idx, steps);
                goto fail_vk;
            }
            VkCommandBufferBeginInfo bi = {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            };
            vr = vkBeginCommandBuffer(cmd, &bi);
            if (vr != VK_SUCCESS) {
                fprintf(stderr, "[RVE-GPU] vkBeginCommandBuffer failed (VkResult=%d) at step=%u/%u\n",
                        (int)vr, sim->step_idx, steps);
                goto fail_vk;
            }

            if (use_ts) {
                vkCmdResetQueryPool(cmd, qp, 0u, 2u);
                vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, qp, 0u);
            }

            if (first_batch) {
                first_batch = false;
                sim->dirty_meshes = false;
                RveMeshGenPush mg = {
                    .specs_bda   = sim->specs_buf.address,
                    .recipes_bda = sim->recipes_buf.address,
                    .hulls_bda   = sim->hulls_buf.address,
                    .verts_bda   = sim->verts_buf.address,
                    .grain_count = sim->meso.grain_count,
                };
                vkCmdPushConstants(cmd, sim->mesh_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof mg, &mg);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sim->pipe_gen_seed);
                vkCmdDispatch(cmd, (sim->meso.grain_count + 63u) / 64u, 1u, 1u);
                emit_compute_barrier(cmd);
            }

            for (uint32_t s = 0u; s < chunk; ++s) {
                record_substep_dispatches(sim, cmd, window_end && (s + 1u == chunk));
            }

            if (use_ts) {
                vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, qp, 1u);
            }

            VkMemoryBarrier2 to_host = {
                .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                .dstStageMask  = VK_PIPELINE_STAGE_2_HOST_BIT,
                .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
            };
            VkDependencyInfo dep_host = {
                .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                .memoryBarrierCount = 1u,
                .pMemoryBarriers    = &to_host,
            };
            vkCmdPipelineBarrier2(cmd, &dep_host);
            vr = vkEndCommandBuffer(cmd);
            if (vr != VK_SUCCESS) {
                fprintf(stderr, "[RVE-GPU] vkEndCommandBuffer failed (VkResult=%d) at step=%u/%u\n",
                        (int)vr, sim->step_idx, steps);
                goto fail_vk;
            }

            VkCommandBufferSubmitInfo cbsi = {
                .sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
                .commandBuffer = cmd,
            };
            VkSubmitInfo2 si = {
                .sType                  = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
                .commandBufferInfoCount = 1u,
                .pCommandBufferInfos    = &cbsi,
            };
            vr = vkQueueSubmit2(vk->queues.graphics_queue, 1u, &si, fence);
            if (vr != VK_SUCCESS) {
                fprintf(stderr, "[RVE-GPU] vkQueueSubmit2 failed (VkResult=%d) at step=%u/%u\n",
                        (int)vr, sim->step_idx, steps);
                goto fail_vk;
            }
            vr = vkWaitForFences(vk->device, 1u, &fence, VK_TRUE, UINT64_MAX);
            if (vr != VK_SUCCESS) {
                fprintf(stderr, "[RVE-GPU] vkWaitForFences failed (VkResult=%d) at step=%u/%u\n",
                        (int)vr, sim->step_idx, steps);
                goto fail_vk;
            }

            if (use_ts) {
                uint64_t ts[4] = {0};
                if (vkGetQueryPoolResults(vk->device, qp, 0u, 2u, sizeof ts, ts, sizeof(uint64_t) * 2u,
                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) == VK_SUCCESS) {
                    if (ts[1] != 0u && ts[3] != 0u && ts[2] >= ts[0]) {
                        double ns = (double)(ts[2] - ts[0]) * (double)vk->device_info.limits.timestampPeriod;
                        gpu_total_ms += ns * 1.0e-6;
                    }
                }
            }

            if (window_end) {
                const RveGroundTruthFrame *gpu_frames = (const RveGroundTruthFrame *)sim->frames_buf.map;
                if (gpu_frames != nullptr && frame_n < max_frames) {
                    RveGroundTruthFrame f = gpu_frames[0];
                    f.sim_time_s = (double)f.step_index * (double)sim->uniforms_cpu.dt_s;
                    float syy = fabsf(f.stress_voigt[1]);
                    float sxy = fabsf(f.stress_voigt[3]);
                    if (syy > peak_axial) peak_axial = syy;
                    if (sxy > peak_shear) peak_shear = sxy;
                    const RveGrainGpu *g0_buf = (const RveGrainGpu *)sim->grains_buf[sim->active_grain_buf].map;
                    if (g0_buf != nullptr && sim->meso.grain_count > 0u) {
                        float qx = g0_buf[0].quat[0], qy = g0_buf[0].quat[1];
                        float qz = g0_buf[0].quat[2], qw = g0_buf[0].quat[3];
                        float qn = sqrtf(qx * qx + qy * qy + qz * qz + qw * qw);
                        if (qn > 1e-12f && isfinite(qn)) {
                            fquats[frame_n][0] = qx / qn;
                            fquats[frame_n][1] = qy / qn;
                            fquats[frame_n][2] = qz / qn;
                            fquats[frame_n][3] = qw / qn;
                        } else {
                            fquats[frame_n][3] = 1.0f;
                        }
                    } else {
                        fquats[frame_n][3] = 1.0f;
                    }
                    frames[frame_n++] = f;
                }
            }
        }
    }

    const RveGroundTruthFrame *gpu_frames = (const RveGroundTruthFrame *)sim->frames_buf.map;
    if (gpu_frames != nullptr) {
        for (uint32_t b = 0u; b < sim->meso.box_count; ++b) {
            bframes[b] = gpu_frames[1u + b];
            bframes[b].sim_time_s = (double)bframes[b].step_index * (double)sim->uniforms_cpu.dt_s;
        }
    }
    if (sim->engrams_buf.map != nullptr) {
        memcpy(engrams, sim->engrams_buf.map, (size_t)sim->meso.box_count * sizeof(RveEngramSample));
    }
    const RveGrainGpu *gpu_grains = (const RveGrainGpu *)sim->grains_buf[sim->active_grain_buf].map;
    if (gpu_grains != nullptr) {
        for (uint32_t g = 0u; g < sim->meso.grain_count; ++g) {
            const RveGrainGpu *gr = &gpu_grains[g];
            kins[g] = (RveGrainKinematics){
                .grain_id        = g,
                .arch_id         = gr->arch_id,
                .is_sand         = gr->is_sand,
                .box_index       = gr->box_id,
                .pos             = { gr->pos[0], gr->pos[1], gr->pos[2] },
                .radius          = gr->radius,
                .quat            = { gr->quat[0], gr->quat[1], gr->quat[2], gr->quat[3] },
                .vel             = { gr->vel[0], gr->vel[1], gr->vel[2] },
                .contact_load    = gr->contact_load,
                .omega           = { gr->omega[0], gr->omega[1], gr->omega[2] },
                .itz_intact_frac = gr->itz_intact_frac,
            };
        }
    }

    out_res->box_count            = sim->meso.box_count;
    out_res->grain_count          = sim->meso.grain_count;
    out_res->node_count           = sim->meso.node_count;
    out_res->active_node_count    = sim->meso.active_node_count;
    out_res->binder_bond_count    = sim->meso.total_binder_bonds;
    out_res->itz_bond_count       = sim->meso.itz_count;
    out_res->frame_count          = frame_n;
    out_res->total_vram_bytes     = sim->total_vram_bytes;
    out_res->gpu_total_ms         = gpu_total_ms;
    out_res->gpu_ms_per_step      = (steps > 0u) ? (gpu_total_ms / (double)steps) : 0.0;
    out_res->peak_axial_stress_pa = peak_axial;
    out_res->peak_shear_stress_pa = peak_shear;
    out_res->frames               = frames;
    out_res->box_frames           = bframes;
    out_res->engrams              = engrams;
    out_res->kinematics           = kins;
    out_res->frame_quats          = fquats;

    vkDestroyFence(vk->device, fence, nullptr);
    vkFreeCommandBuffers(vk->device, vk->cmd_pool, 1u, &cmd);
    if (qp != VK_NULL_HANDLE) vkDestroyQueryPool(vk->device, qp, nullptr);
    return 0;

fail_vk:
    (void)vkDeviceWaitIdle(vk->device);
    if (fence != VK_NULL_HANDLE) vkDestroyFence(vk->device, fence, nullptr);
    if (cmd   != VK_NULL_HANDLE) vkFreeCommandBuffers(vk->device, vk->cmd_pool, 1u, &cmd);
    if (qp    != VK_NULL_HANDLE) vkDestroyQueryPool(vk->device, qp, nullptr);
    free(frames); free(bframes); free(engrams); free(kins); free(fquats);
    memset(out_res, 0, sizeof(*out_res));
    return -1;
}

int rve_gpu_run_headless(VulkanContext *vk, const RveGridConfig *cfg,
                         uint32_t steps, uint32_t export_stride,
                         RveHeadlessResult *out_res) {
    if (vk == nullptr || cfg == nullptr || out_res == nullptr || steps == 0u) return -1;
    RveGridConfig run_cfg = *cfg;
    run_cfg.base_spec.total_steps = steps;
    RveGpuSim sim = {0};
    if (rve_gpu_sim_init(vk, &sim, &run_cfg, false) != 0) return -1;
    int rc = rve_gpu_run_headless_reuse(&sim, &run_cfg, steps, export_stride, out_res);
    rve_gpu_sim_shutdown(&sim);
    return rc;
}

void rve_headless_result_free(RveHeadlessResult *res) {
    if (res == nullptr) return;
    free(res->frames);
    free(res->box_frames);
    free(res->engrams);
    free(res->kinematics);
    free(res->frame_quats);
    memset(res, 0, sizeof(*res));
}
