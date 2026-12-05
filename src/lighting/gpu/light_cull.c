#include "lighting_gpu_int.h"

alignas(uint32_t) static const unsigned char k_light_cull_comp_spv[] = {
#embed "lighting_light_cull.comp.spv"
};

static_assert(sizeof k_light_cull_comp_spv % 4u == 0u, "lighting_light_cull.comp.spv align");

typedef struct LightCullPush {
    uint64_t env_bda;
    uint32_t flags;
    uint32_t pad1;
} LightCullPush;

static_assert(sizeof(LightCullPush) == 16u, "LightCullPush 16B");

static bool ensure_light_cull_pipeline(void) {
    if (g_lt.pipe_light_cull != VK_NULL_HANDLE && g_lt.light_cull_layout != VK_NULL_HANDLE) {
        return true;
    }
    if (g_lt.vk == nullptr || g_lt.vk->device == VK_NULL_HANDLE) {
        return false;
    }
    if (g_lt.light_cull_layout == VK_NULL_HANDLE) {
        VkPushConstantRange pr = {
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            .offset     = 0u,
            .size       = sizeof(LightCullPush),
        };
        VkPipelineLayoutCreateInfo li = {
            .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .pushConstantRangeCount = 1u,
            .pPushConstantRanges    = &pr,
        };
        if (vkCreatePipelineLayout(g_lt.vk->device, &li, nullptr, &g_lt.light_cull_layout) != VK_SUCCESS) {
            g_lt.light_cull_layout = VK_NULL_HANDLE;
            return false;
        }
    }
    const VulkanComputePipeEx pex = {
        .spv                    = k_light_cull_comp_spv,
        .spv_bytes              = sizeof k_light_cull_comp_spv,
        .layout                 = g_lt.light_cull_layout,
        .required_subgroup_size = 16u,
    };
    g_lt.pipe_light_cull = vulkan_compute_pipeline_ex(g_lt.vk, &pex);
    return g_lt.pipe_light_cull != VK_NULL_HANDLE;
}

static bool ensure_tile_mask_buffer(uint32_t tile_w, uint32_t tile_h) {
    if (g_lt.vk == nullptr || tile_w == 0u || tile_h == 0u) {
        return false;
    }
    VkDeviceSize need = lt_align_up_size((VkDeviceSize)tile_w * tile_h * 16u, 256u);
    if (g_lt.tile_mask_buf.buffer != VK_NULL_HANDLE && g_lt.tile_mask_buf.bytes >= need) {
        g_lt.tile_w = tile_w;
        g_lt.tile_h = tile_h;
        return true;
    }
    if (g_lt.tile_mask_buf.buffer != VK_NULL_HANDLE) {
        lt_retire_slab(g_lt.vk, &g_lt.tile_mask_buf, g_lt.tile_mask_last_point);
        g_lt.tile_mask_last_point = 0ull;
        g_lt.tile_mask_used       = false;
    }
    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (da_buffer_create(g_lt.vk, need, usage, false, &g_lt.tile_mask_buf) != 0 ||
        g_lt.tile_mask_buf.address == 0ull) {
        da_buffer_destroy(g_lt.vk, &g_lt.tile_mask_buf);
        return false;
    }
    g_lt.tile_w = tile_w;
    g_lt.tile_h = tile_h;
    return true;
}

static void exec_light_cull(VkCommandBuffer cmd, void *user) {
    const LightingGraphCtx *ctx = (const LightingGraphCtx *)user;
    if (cmd == VK_NULL_HANDLE || ctx == nullptr || g_lt.pipe_light_cull == VK_NULL_HANDLE) {
        return;
    }
    LightCullPush push = {
        .env_bda = ctx->env_bda,
        .flags   = ctx->light_cull_flags,
        .pad1    = 0u,
    };
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_lt.pipe_light_cull);
    vulkan_cmd_push(cmd, g_lt.light_cull_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof push, &push);
    // 1 workgroup (8x8 = 64 threads) per 16x16 screen tile (cooperative 2.5D depth + 64-way light test)
    vkCmdDispatch(cmd, ctx->tile_w, ctx->tile_h, 1u);
    lt_cmd_compute_barrier(cmd,
                           VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                           VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
}

bool lt_light_cull_ensure(uint32_t width, uint32_t height) {
    g_lt.tile_cull_ran = false;
    if (g_lt.light_count == 0u || width == 0u || height == 0u) {
        return false;
    }
    uint32_t tw = (width  + K_LIGHTING_TILE_SIZE - 1u) / K_LIGHTING_TILE_SIZE;
    uint32_t th = (height + K_LIGHTING_TILE_SIZE - 1u) / K_LIGHTING_TILE_SIZE;
    if (!ensure_light_cull_pipeline() || !ensure_tile_mask_buffer(tw, th)) {
        return false;
    }
    g_lt.lg_ctx.tile_w = tw;
    g_lt.lg_ctx.tile_h = th;
    return true;
}

void lt_light_cull_schedule(RgGraph *g, RgResHandle gi_gbuf_res, uint64_t env_bda, uint32_t flags) {
    if (g == nullptr || env_bda == 0ull || g_lt.pipe_light_cull == VK_NULL_HANDLE ||
        g_lt.tile_w == 0u || g_lt.tile_h == 0u) {
        return;
    }
    g_lt.lg_ctx.env_bda          = env_bda;
    g_lt.lg_ctx.light_cull_flags = flags;

    RgResHandle tile_res = rg_import_buffer(g, "LightTileMask",
                                            VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE);
    if (tile_res != RG_INVALID_RES && g_lt.tile_mask_used) {
        // Cross-frame WAW + WAR guard: ensure the prior frame's LightCull compute write
        // and SceneHDR fragment reads complete before overwriting the persistent tile mask.
        rg_set_prior_access(g, tile_res,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
    }
    RgAccess acc[2];
    uint32_t acc_n = 0u;
    if (gi_gbuf_res != RG_INVALID_RES) {
        acc[acc_n++] = (RgAccess){ gi_gbuf_res, RG_USE_COMPUTE_READ };
    }
    if (tile_res != RG_INVALID_RES) {
        acc[acc_n++] = (RgAccess){ tile_res, RG_USE_COMPUTE_WRITE };
    }
    rg_add_pass(g, "LightCull", RG_PASS_COMPUTE,
                acc_n > 0u ? acc : nullptr, acc_n,
                exec_light_cull, &g_lt.lg_ctx);
    g_lt.tile_cull_ran        = true;
    g_lt.tile_mask_used       = true;
    g_lt.tile_mask_last_point = g_lt.cur_point;
}

void lt_light_cull_shutdown(VulkanContext *vk) {
    if (vk != nullptr && vk->device != VK_NULL_HANDLE) {
        vulkan_pipe_release(vk, g_lt.pipe_light_cull);
        if (g_lt.light_cull_layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(vk->device, g_lt.light_cull_layout, nullptr);
        }
        da_buffer_destroy(vk, &g_lt.tile_mask_buf);
    }
    g_lt.pipe_light_cull      = VK_NULL_HANDLE;
    g_lt.light_cull_layout    = VK_NULL_HANDLE;
    g_lt.tile_mask_last_point = 0ull;
    g_lt.tile_w               = 0u;
    g_lt.tile_h               = 0u;
    g_lt.tile_mask_used       = false;
    g_lt.tile_cull_ran        = false;
}
