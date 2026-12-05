#include "graph/graph.h"
#include "vulkan/core.h"
#include <stdio.h>
#include <string.h>

// Quad-buffered hardware timestamp query slots: 4 slots x 24 passes x 2 stamps = 192 queries.
// Synchronized against the engine's acquire timeline semaphore (matching the 4-slice BDA ring)
// so host vkResetQueryPool never races an in-flight GPU submission.
enum : uint32_t {
    k_rg_frame_slots   = 4u,
    k_rg_stamps_slot   = RG_MAX_PASSES * 2u,
    k_rg_total_queries = k_rg_frame_slots * k_rg_stamps_slot,
};

typedef struct RgSlotRecord {
    char       names[RG_MAX_PASSES][24];
    RgPassType types[RG_MAX_PASSES];
    uint32_t   pass_count;
    uint64_t   signal_point;
    bool       armed;
} RgSlotRecord;

static VulkanContext               *s_vk              = nullptr;
static VkQueryPool                  s_query_pool      = VK_NULL_HANDLE;
static VkSemaphore                  s_acquire_sem     = VK_NULL_HANDLE;
static uint64_t                     s_cur_signal_pt   = 0u;
static uint64_t                     s_last_prof_pt    = 0u;
static float                        s_ts_period_ns    = 0.0f;
static uint32_t                     s_ts_valid_bits   = 0u;
static bool                         s_ts_host_reset   = false;
static uint32_t                     s_slot_reset_msk  = 0u;
static RgSlotRecord                 s_slot_rec[k_rg_frame_slots];
static RgProfileSnapshot            s_profile         = {0};
static RgPassType                   s_external_type   = RG_PASS_SCENE;
static PFN_vkCmdBeginDebugUtilsLabelEXT s_cmd_begin_label = nullptr;
static PFN_vkCmdEndDebugUtilsLabelEXT   s_cmd_end_label   = nullptr;

typedef struct UsageInfo {
    VkPipelineStageFlags2 stage;
    VkAccessFlags2        access;
    VkImageLayout         layout;
    bool                  is_write;
    bool                  discard_contents;
    bool                  by_region;
} UsageInfo;

static UsageInfo usage_info(RgUsage u, VkImageAspectFlags aspect, bool unified_general) {
    (void)aspect;
    switch (u) {
    case RG_USE_COMPUTE_READ:
        return (UsageInfo){
            .stage    = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .access   = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
            .layout   = VK_IMAGE_LAYOUT_GENERAL,
            .is_write = false,
        };
    case RG_USE_COMPUTE_WRITE:
        return (UsageInfo){
            .stage    = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .access   = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .layout   = VK_IMAGE_LAYOUT_GENERAL,
            .is_write = true,
        };
    case RG_USE_COMPUTE_RW:
        return (UsageInfo){
            .stage    = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .access   = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .layout   = VK_IMAGE_LAYOUT_GENERAL,
            .is_write = true,
        };
    case RG_USE_COMPUTE_SAMPLED:
        return (UsageInfo){
            .stage    = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .access   = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .layout   = unified_general ? VK_IMAGE_LAYOUT_GENERAL
                                        : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .is_write = false,
        };
    case RG_USE_INDIRECT_READ:
        return (UsageInfo){
            .stage    = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
            .access   = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
            .layout   = VK_IMAGE_LAYOUT_UNDEFINED,
            .is_write = false,
        };
    case RG_USE_COLOR_WRITE:
        return (UsageInfo){
            .stage            = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .access           = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .layout           = unified_general ? VK_IMAGE_LAYOUT_GENERAL
                                                : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .is_write         = true,
            .discard_contents = true,
        };
    case RG_USE_COLOR_RW:
        return (UsageInfo){
            .stage    = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            .access   = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            .layout   = unified_general ? VK_IMAGE_LAYOUT_GENERAL
                                        : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .is_write = true,
        };
    case RG_USE_DEPTH_WRITE:
        return (UsageInfo){
            .stage            = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            .access           = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .layout           = unified_general ? VK_IMAGE_LAYOUT_GENERAL
                                                : VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .is_write         = true,
            .discard_contents = true,
        };
    case RG_USE_DEPTH_RW:
        return (UsageInfo){
            .stage            = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            .access           = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .layout           = unified_general ? VK_IMAGE_LAYOUT_GENERAL
                                                : VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .is_write         = true,
            .discard_contents = false,
        };
    case RG_USE_DEPTH_READ:
        return (UsageInfo){
            .stage    = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                        VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            .access   = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
            .layout   = unified_general ? VK_IMAGE_LAYOUT_GENERAL
                                        : VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
            .is_write = false,
        };
    case RG_USE_FRAG_SAMPLED:
        return (UsageInfo){
            .stage    = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .access   = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            .layout   = unified_general ? VK_IMAGE_LAYOUT_GENERAL
                                        : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .is_write = false,
        };
    case RG_USE_GRAPHICS_READ:
        return (UsageInfo){
            .stage    = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .access   = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
            .layout   = VK_IMAGE_LAYOUT_UNDEFINED,
            .is_write = false,
        };
    case RG_USE_PRESENT:
        return (UsageInfo){
            .stage    = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            .access   = VK_ACCESS_2_NONE,
            .layout   = VK_IMAGE_LAYOUT_GENERAL,
            .is_write = false,
        };
    case RG_USE_TRANSFER_SRC:
        return (UsageInfo){
            .stage    = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .access   = VK_ACCESS_2_TRANSFER_READ_BIT,
            .layout   = unified_general ? VK_IMAGE_LAYOUT_GENERAL
                                        : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .is_write = false,
        };
    case RG_USE_TRANSFER_DST:
        return (UsageInfo){
            .stage    = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .access   = VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .layout   = unified_general ? VK_IMAGE_LAYOUT_GENERAL
                                        : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .is_write = true,
        };
    case RG_USE_LOCAL_READ:
        return (UsageInfo){
            .stage     = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            .access    = VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT,
            .layout    = unified_general ? VK_IMAGE_LAYOUT_GENERAL
                                         : VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ,
            .is_write  = false,
            .by_region = true,
        };
    case RG_USE_NONE:
    default:
        return (UsageInfo){
            .stage  = VK_PIPELINE_STAGE_2_NONE,
            .access = VK_ACCESS_2_NONE,
            .layout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
    }
}

static bool stages_are_framebuffer_space(VkPipelineStageFlags2 s) {
    const VkPipelineStageFlags2 k_fb_mask =
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    return s != VK_PIPELINE_STAGE_2_NONE && (s & ~k_fb_mask) == 0ull;
}

static VkPipelineStageFlags2 pass_end_timestamp_stage(const RgPassDesc *pass) {
    if (pass != nullptr && pass->access_count > 0u) {
        bool has_color = false;
        bool has_depth = false;
        bool has_comp  = false;
        bool has_xfer  = false;
        for (uint32_t i = 0u; i < pass->access_count; ++i) {
            switch (pass->accesses[i].usage) {
            case RG_USE_COLOR_WRITE:
            case RG_USE_COLOR_RW:
            case RG_USE_FRAG_SAMPLED:
            case RG_USE_LOCAL_READ:
                has_color = true;
                break;
            case RG_USE_DEPTH_WRITE:
            case RG_USE_DEPTH_RW:
            case RG_USE_DEPTH_READ:
                has_depth = true;
                break;
            case RG_USE_COMPUTE_READ:
            case RG_USE_COMPUTE_WRITE:
            case RG_USE_COMPUTE_RW:
            case RG_USE_COMPUTE_SAMPLED:
                has_comp = true;
                break;
            case RG_USE_TRANSFER_SRC:
            case RG_USE_TRANSFER_DST:
                has_xfer = true;
                break;
            default:
                break;
            }
        }
        if (has_color) return VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        if (has_depth) return VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        if (has_comp)  return VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        if (has_xfer)  return VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    }
    RgPassType t = pass != nullptr ? pass->type : RG_PASS_SCENE;
    switch (t) {
    case RG_PASS_SHADOW:   return VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    case RG_PASS_GI:       return VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    case RG_PASS_TRANSFER: return VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    case RG_PASS_SCENE:
    case RG_PASS_OVERLAY:  return VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    case RG_PASS_COMPUTE:
    case RG_PASS_POST:
    default:               return VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    }
}

static VkPipelineStageFlags2 external_end_timestamp_stage(RgPassType type) {
    switch (type) {
    case RG_PASS_COMPUTE:
    case RG_PASS_GI:       return VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    case RG_PASS_SHADOW:   return VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    case RG_PASS_TRANSFER: return VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    case RG_PASS_SCENE:
    case RG_PASS_POST:
    case RG_PASS_OVERLAY:
    default:               return VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    }
}

static uint64_t rg_delta_ticks(uint64_t later, uint64_t earlier, uint32_t valid_bits) {
    if (valid_bits == 0u) {
        return 0u;
    }
    if (valid_bits >= 64u) {
        return later >= earlier ? (later - earlier) : 0u;
    }
    uint64_t mask = (1ull << valid_bits) - 1ull;
    uint64_t diff = (later - earlier) & mask;
    return (diff > (mask >> 1u)) ? 0u : diff;
}

static void rg_harvest_slot_at(uint32_t slot, uint64_t known_done, bool have_done) {
    if (slot >= k_rg_frame_slots || !s_slot_rec[slot].armed ||
        s_vk == nullptr || s_vk->device == VK_NULL_HANDLE ||
        s_query_pool == VK_NULL_HANDLE || s_ts_period_ns <= 0.0f) {
        return;
    }
    const uint64_t wait_pt = s_slot_rec[slot].signal_point;
    if (wait_pt != 0u) {
        if (s_acquire_sem == VK_NULL_HANDLE) {
            return;
        }
        if (have_done) {
            if (known_done < wait_pt) {
                return;
            }
        } else if (!vulkan_timeline_retired(s_vk, s_acquire_sem, wait_pt)) {
            return;
        }
    }
    const uint32_t count = s_slot_rec[slot].pass_count;
    if (count == 0u || count > RG_MAX_PASSES) {
        s_slot_rec[slot].armed        = false;
        s_slot_rec[slot].signal_point = 0u;
        return;
    }
    const uint32_t first_q = slot * k_rg_stamps_slot;
    const uint32_t q_count = count * 2u;
    uint64_t raw[k_rg_stamps_slot * 2u] = {0};
    VkResult res = vkGetQueryPoolResults(
        s_vk->device, s_query_pool, first_q, q_count,
        q_count * 2u * sizeof(uint64_t), raw, 2u * sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if (res == VK_NOT_READY) {
        return;
    }
    for (uint32_t i = 0u; i < q_count; ++i) {
        if (raw[i * 2u + 1u] == 0u) {
            return;
        }
    }
    s_slot_rec[slot].armed        = false;
    s_slot_rec[slot].signal_point = 0u;
    if (s_ts_host_reset) {
        vkResetQueryPool(s_vk->device, s_query_pool, first_q, k_rg_stamps_slot);
        s_slot_reset_msk |= (1u << slot);
    }
    if (res != VK_SUCCESS) {
        return;
    }
    if (wait_pt != 0u && wait_pt < s_last_prof_pt) {
        return;
    }
    if (wait_pt != 0u) {
        s_last_prof_pt = wait_pt;
    }

    RgProfileSnapshot snap = {0};
    snap.pass_count = count;
    snap.samples    = s_profile.samples + 1u;
    uint64_t total_ns = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        uint64_t t0 = raw[i * 4u + 0u];
        uint64_t t1 = raw[i * 4u + 2u];
        uint64_t dt = rg_delta_ticks(t1, t0, s_ts_valid_bits);
        uint64_t ns = (uint64_t)((double)dt * (double)s_ts_period_ns);
        total_ns += ns;
        snap.passes[i].type   = s_slot_rec[slot].types[i];
        snap.passes[i].gpu_us = (uint32_t)((ns + 500ull) / 1000ull);
        memcpy(snap.passes[i].name, s_slot_rec[slot].names[i], sizeof(snap.passes[i].name));
    }
    snap.total_us = (uint32_t)((total_ns + 500ull) / 1000ull);
    s_profile = snap;
}

static void rg_harvest_slot(uint32_t slot) {
    rg_harvest_slot_at(slot, 0u, false);
}

void rg_init(VulkanContext *vk) {
    rg_shutdown(vk);
    if (vk == nullptr || vk->device == VK_NULL_HANDLE) {
        return;
    }
    s_vk = vk;
    if (vk->instance != VK_NULL_HANDLE) {
        s_cmd_begin_label = (PFN_vkCmdBeginDebugUtilsLabelEXT)vkGetInstanceProcAddr(
            vk->instance, "vkCmdBeginDebugUtilsLabelEXT");
        s_cmd_end_label = (PFN_vkCmdEndDebugUtilsLabelEXT)vkGetInstanceProcAddr(
            vk->instance, "vkCmdEndDebugUtilsLabelEXT");
    }
    const float period = vk->device_info.limits.timestampPeriod;
    const uint32_t bits = vk->device_info.graphics_ts_valid_bits;
    if (period <= 0.0f || bits == 0u) {
        return;
    }
    VkQueryPoolCreateInfo info = {
        .sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType  = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = k_rg_total_queries,
    };
    if (vkCreateQueryPool(vk->device, &info, nullptr, &s_query_pool) != VK_SUCCESS) {
        s_query_pool = VK_NULL_HANDLE;
        return;
    }
    vulkan_name_object(vk, VK_OBJECT_TYPE_QUERY_POOL, (uint64_t)s_query_pool, "RenderGraph:Timestamps");
    s_ts_period_ns  = period;
    s_ts_valid_bits = bits;
    s_ts_host_reset = vk->device_info.supports_host_query_reset;
    if (s_ts_host_reset) {
        vkResetQueryPool(vk->device, s_query_pool, 0u, k_rg_total_queries);
        s_slot_reset_msk = (1u << k_rg_frame_slots) - 1u;
    }
}

void rg_shutdown(VulkanContext *vk) {
    if (vk != nullptr && vk->device != VK_NULL_HANDLE && s_query_pool != VK_NULL_HANDLE) {
        vkDestroyQueryPool(vk->device, s_query_pool, nullptr);
    }
    s_query_pool      = VK_NULL_HANDLE;
    s_acquire_sem     = VK_NULL_HANDLE;
    s_cur_signal_pt   = 0u;
    s_last_prof_pt    = 0u;
    s_vk              = nullptr;
    s_ts_period_ns    = 0.0f;
    s_ts_valid_bits   = 0u;
    s_ts_host_reset   = false;
    s_slot_reset_msk  = 0u;
    s_cmd_begin_label = nullptr;
    s_cmd_end_label   = nullptr;
    s_external_type   = RG_PASS_SCENE;
    memset(s_slot_rec, 0, sizeof s_slot_rec);
    s_profile = (RgProfileSnapshot){0};
}

void rg_claim_frame(VkSemaphore acquire, uint64_t signal_point) {
    if (acquire != VK_NULL_HANDLE) {
        s_acquire_sem = acquire;
    }
    s_cur_signal_pt = signal_point;
    bool any_armed = false;
    for (uint32_t i = 0u; i < k_rg_frame_slots; ++i) {
        if (s_slot_rec[i].armed) {
            any_armed = true;
            break;
        }
    }
    if (!any_armed) {
        return;
    }
    // Hoist timeline query once per frame instead of polling per armed slot.
    const bool have_sem = (s_vk != nullptr && s_vk->device != VK_NULL_HANDLE &&
                           s_acquire_sem != VK_NULL_HANDLE);
    const uint64_t done = have_sem ? vulkan_timeline_poll(s_vk, s_acquire_sem) : 0u;
    for (uint32_t i = 0u; i < k_rg_frame_slots; ++i) {
        if (s_slot_rec[i].armed) {
            rg_harvest_slot_at(i, done, have_sem);
        }
    }
}

void rg_abort_frame(uint64_t signal_point) {
    if (signal_point != 0u) {
        for (uint32_t i = 0u; i < k_rg_frame_slots; ++i) {
            if (s_slot_rec[i].signal_point == signal_point) {
                s_slot_rec[i].armed        = false;
                s_slot_rec[i].signal_point = 0u;
                s_slot_rec[i].pass_count   = 0u;
            }
        }
        if (s_cur_signal_pt == signal_point) {
            s_cur_signal_pt = 0u;
        }
    }
}

void rg_begin_frame(RgGraph *g, uint32_t frame_slot) {
    if (g == nullptr) {
        return;
    }
    uint32_t chosen = frame_slot % k_rg_frame_slots;
    rg_harvest_slot(chosen);
    if (s_slot_rec[chosen].armed) {
        for (uint32_t n = 1u; n < k_rg_frame_slots; ++n) {
            uint32_t cand = (chosen + n) % k_rg_frame_slots;
            rg_harvest_slot(cand);
            if (!s_slot_rec[cand].armed) {
                chosen = cand;
                break;
            }
        }
    }
    g->res_count        = 0u;
    g->pass_count       = 0u;
    g->executed_count   = 0u;
    g->recorded_ts      = 0u;
    g->frame_slot       = chosen;
    g->slot_reset_done  = false;
    g->ts_skip          = false;
    g->external_ts_open = false;
}

RgResHandle rg_import_image(RgGraph *g,
                            const char *name,
                            VkImage image,
                            VkImageAspectFlags aspect,
                            uint32_t mip_base,
                            uint32_t mip_count,
                            VkImageLayout initial_layout,
                            VkImageLayout *persistent_layout,
                            bool unified_general) {
    if (g == nullptr || image == VK_NULL_HANDLE || g->res_count >= RG_MAX_RESOURCES) {
        return RG_INVALID_RES;
    }
    RgResHandle h = g->res_count++;
    g->resources[h] = (RgResourceState){
        .kind            = RG_RES_IMAGE,
        .name            = name != nullptr ? name : "Image",
        .image           = image,
        .aspect          = aspect != 0u ? aspect : VK_IMAGE_ASPECT_COLOR_BIT,
        .mip_base        = mip_base,
        .mip_count       = mip_count != 0u ? mip_count : 1u,
        .layer_base      = 0u,
        .layer_count     = 1u,
        .layout          = persistent_layout != nullptr ? *persistent_layout : initial_layout,
        .external_layout = persistent_layout,
        .unified_general = unified_general,
    };
    return h;
}

RgResHandle rg_import_buffer(RgGraph *g,
                             const char *name,
                             VkPipelineStageFlags2 initial_write_stage,
                             VkAccessFlags2 initial_write_access) {
    if (g == nullptr || g->res_count >= RG_MAX_RESOURCES) {
        return RG_INVALID_RES;
    }
    RgResHandle h = g->res_count++;
    g->resources[h] = (RgResourceState){
        .kind           = RG_RES_BUFFER,
        .name           = name != nullptr ? name : "Buffer",
        .write_stage    = initial_write_stage,
        .write_access   = initial_write_access,
        .visible_stages = VK_PIPELINE_STAGE_2_NONE,
        .visible_access = VK_ACCESS_2_NONE,
        .dirty_write    = (initial_write_stage != VK_PIPELINE_STAGE_2_NONE),
    };
    return h;
}

void rg_set_prior_access(RgGraph *g,
                         RgResHandle res,
                         VkPipelineStageFlags2 write_stage,
                         VkAccessFlags2 write_access,
                         VkPipelineStageFlags2 read_stages) {
    if (g == nullptr || res >= g->res_count) {
        return;
    }
    RgResourceState *r = &g->resources[res];
    r->write_stage    = write_stage;
    r->write_access   = write_access;
    r->dirty_write    = (write_stage != VK_PIPELINE_STAGE_2_NONE);
    r->read_stages    = read_stages;
    r->has_readers    = (read_stages != VK_PIPELINE_STAGE_2_NONE);
    r->visible_stages = VK_PIPELINE_STAGE_2_NONE;
    r->visible_access = VK_ACCESS_2_NONE;
}

void rg_add_pass(RgGraph *g,
                 const char *name,
                 RgPassType type,
                 const RgAccess *accesses,
                 uint32_t access_count,
                 RgPassFn execute,
                 void *user) {
    if (g == nullptr || execute == nullptr || g->pass_count >= RG_MAX_PASSES) {
        return;
    }
    uint32_t n = access_count <= RG_MAX_PASS_ACCESS ? access_count : RG_MAX_PASS_ACCESS;
    RgPassDesc *p = &g->passes[g->pass_count++];
    *p = (RgPassDesc){
        .name         = name != nullptr ? name : "Pass",
        .type         = type,
        .execute      = execute,
        .user         = user,
        .access_count = n,
        .enabled      = true,
    };
    if (accesses != nullptr && n > 0u) {
        memcpy(p->accesses, accesses, (size_t)n * sizeof(RgAccess));
    }
}

static void batch_add_mem_barrier(RgBarrierBatch *batch,
                                  VkPipelineStageFlags2 src_stage,
                                  VkAccessFlags2 src_access,
                                  VkPipelineStageFlags2 dst_stage,
                                  VkAccessFlags2 dst_access) {
    batch->mem_barrier.sType          = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    batch->mem_barrier.srcStageMask  |= src_stage;
    batch->mem_barrier.srcAccessMask |= src_access;
    batch->mem_barrier.dstStageMask  |= dst_stage;
    batch->mem_barrier.dstAccessMask |= dst_access;
    batch->has_mem_barrier            = true;

    for (uint32_t m = 0u; m < batch->mem_count; ++m) {
        if (batch->mem_barriers[m].srcStageMask == src_stage &&
            batch->mem_barriers[m].dstStageMask == dst_stage) {
            batch->mem_barriers[m].srcAccessMask |= src_access;
            batch->mem_barriers[m].dstAccessMask |= dst_access;
            return;
        }
    }
    if (batch->mem_count < RG_MAX_MEM_BARRIERS) {
        batch->mem_barriers[batch->mem_count++] = (VkMemoryBarrier2){
            .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask  = src_stage,
            .srcAccessMask = src_access,
            .dstStageMask  = dst_stage,
            .dstAccessMask = dst_access,
        };
        return;
    }
    VkMemoryBarrier2 *tail = &batch->mem_barriers[RG_MAX_MEM_BARRIERS - 1u];
    tail->srcStageMask  |= src_stage;
    tail->srcAccessMask |= src_access;
    tail->dstStageMask  |= dst_stage;
    tail->dstAccessMask |= dst_access;
}

static void batch_add_image_barrier(RgBarrierBatch *batch, const VkImageMemoryBarrier2 *bar) {
    for (uint32_t i = 0u; i < batch->image_count; ++i) {
        VkImageMemoryBarrier2 *cur = &batch->image_barriers[i];
        if (cur->image == bar->image &&
            cur->oldLayout == bar->oldLayout &&
            cur->newLayout == bar->newLayout &&
            cur->subresourceRange.aspectMask == bar->subresourceRange.aspectMask &&
            cur->subresourceRange.baseMipLevel == bar->subresourceRange.baseMipLevel &&
            cur->subresourceRange.levelCount == bar->subresourceRange.levelCount &&
            cur->subresourceRange.baseArrayLayer == bar->subresourceRange.baseArrayLayer &&
            cur->subresourceRange.layerCount == bar->subresourceRange.layerCount) {
            cur->srcStageMask  |= bar->srcStageMask;
            cur->srcAccessMask |= bar->srcAccessMask;
            cur->dstStageMask  |= bar->dstStageMask;
            cur->dstAccessMask |= bar->dstAccessMask;
            return;
        }
    }
    if (batch->image_count < RG_MAX_BARRIERS) {
        batch->image_barriers[batch->image_count++] = *bar;
    }
}

static void batch_finalize_flags(RgBarrierBatch *batch, bool want_by_region) {
    batch->dependency_flags = 0u;
    if (!want_by_region || (batch->image_count == 0u && batch->mem_count == 0u)) {
        return;
    }
    for (uint32_t i = 0u; i < batch->image_count; ++i) {
        if (!stages_are_framebuffer_space(batch->image_barriers[i].srcStageMask) ||
            !stages_are_framebuffer_space(batch->image_barriers[i].dstStageMask)) {
            return;
        }
    }
    for (uint32_t m = 0u; m < batch->mem_count; ++m) {
        if (!stages_are_framebuffer_space(batch->mem_barriers[m].srcStageMask) ||
            !stages_are_framebuffer_space(batch->mem_barriers[m].dstStageMask)) {
            return;
        }
    }
    batch->dependency_flags = VK_DEPENDENCY_BY_REGION_BIT;
}

static bool rg_vis_covers(const RgResourceState *r, VkPipelineStageFlags2 st, VkAccessFlags2 acc) {
    for (uint32_t i = 0u; i < r->vis_pair_count; ++i) {
        if ((r->vis_pairs[i].stage & st) == st && (r->vis_pairs[i].access & acc) == acc) {
            return true;
        }
    }
    return false;
}

static void rg_vis_record(RgResourceState *r, VkPipelineStageFlags2 st, VkAccessFlags2 acc) {
    r->visible_stages |= st;
    r->visible_access |= acc;
    for (uint32_t i = 0u; i < r->vis_pair_count; ++i) {
        if (r->vis_pairs[i].stage == st) {
            r->vis_pairs[i].access |= acc;
            return;
        }
    }
    if (r->vis_pair_count < RG_MAX_VIS_PAIRS) {
        r->vis_pairs[r->vis_pair_count++] = (RgVisPair){ .stage = st, .access = acc };
    }
}

static void rg_plan_pass_barriers_into(RgGraph *g, uint32_t pass_index,
                                       RgBarrierBatch *out_batch, bool *io_want_by_region) {
    if (g == nullptr || out_batch == nullptr || pass_index >= g->pass_count) {
        return;
    }
    const RgPassDesc *pass = &g->passes[pass_index];
    if (!pass->enabled) {
        return;
    }

    for (uint32_t i = 0u; i < pass->access_count; ++i) {
        RgResHandle h = pass->accesses[i].res;
        RgUsage     u = pass->accesses[i].usage;
        if (h >= g->res_count || u == RG_USE_NONE) {
            continue;
        }
        RgResourceState *r = &g->resources[h];
        UsageInfo req = usage_info(u, r->aspect, r->unified_general);
        if (req.by_region && io_want_by_region != nullptr) {
            *io_want_by_region = true;
        }

        if (r->kind == RG_RES_IMAGE) {
            const bool layout_change = (r->layout != req.layout);
            const bool need_vis      = (!req.is_write) && (r->write_stage != VK_PIPELINE_STAGE_2_NONE) &&
                                       !rg_vis_covers(r, req.stage, req.access);
            const bool need_raw      = (r->dirty_write || need_vis) && !req.is_write;
            const bool need_waw      = r->dirty_write && req.is_write;
            const bool need_war      = r->has_readers && req.is_write;

            VkPipelineStageFlags2 dst_stage  = req.stage;
            VkAccessFlags2        dst_access = req.access;
            RgVisPair             look_pairs[RG_MAX_VIS_PAIRS];
            uint32_t              look_count = 0u;
            if (!req.is_write && (layout_change || need_raw)) {
                look_pairs[look_count++] = (RgVisPair){ .stage = req.stage, .access = req.access };
                for (uint32_t k = pass_index + 1u; k < g->pass_count; ++k) {
                    const RgPassDesc *fp = &g->passes[k];
                    if (!fp->enabled) {
                        continue;
                    }
                    bool stop_scan = false;
                    for (uint32_t a = 0u; a < fp->access_count; ++a) {
                        if (fp->accesses[a].res != h || fp->accesses[a].usage == RG_USE_NONE) {
                            continue;
                        }
                        UsageInfo freq = usage_info(fp->accesses[a].usage, r->aspect, r->unified_general);
                        if (freq.is_write || freq.layout != req.layout ||
                            (req.by_region && (!freq.by_region || !stages_are_framebuffer_space(freq.stage)))) {
                            stop_scan = true;
                            break;
                        }
                        dst_stage  |= freq.stage;
                        dst_access |= freq.access;
                        if (look_count < RG_MAX_VIS_PAIRS) {
                            look_pairs[look_count++] = (RgVisPair){ .stage = freq.stage, .access = freq.access };
                        }
                    }
                    if (stop_scan) {
                        break;
                    }
                }
            }

            if (layout_change || need_raw || need_waw || need_war) {
                VkPipelineStageFlags2 src_stage  = VK_PIPELINE_STAGE_2_NONE;
                VkAccessFlags2        src_access = VK_ACCESS_2_NONE;
                if (req.is_write) {
                    if (r->dirty_write) {
                        src_stage  |= r->write_stage;
                        src_access |= r->write_access;
                    }
                    if (r->has_readers) {
                        src_stage  |= r->read_stages;
                    }
                } else {
                    if (r->dirty_write || need_vis) {
                        src_stage  |= r->write_stage;
                        src_access |= r->write_access;
                    }
                    if (layout_change && r->has_readers) {
                        src_stage  |= r->read_stages;
                    }
                }

                VkImageMemoryBarrier2 bar = {
                    .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .srcStageMask        = src_stage,
                    .srcAccessMask       = src_access,
                    .dstStageMask        = dst_stage,
                    .dstAccessMask       = dst_access,
                    .oldLayout           = req.discard_contents ? VK_IMAGE_LAYOUT_UNDEFINED : r->layout,
                    .newLayout           = req.layout,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image               = r->image,
                    .subresourceRange    = {
                        .aspectMask     = r->aspect,
                        .baseMipLevel   = r->mip_base,
                        .levelCount     = r->mip_count,
                        .baseArrayLayer = r->layer_base,
                        .layerCount     = r->layer_count != 0u ? r->layer_count : 1u,
                    },
                };
                batch_add_image_barrier(out_batch, &bar);
            }

            r->layout = req.layout;
            if (req.is_write) {
                r->write_stage    = req.stage;
                r->write_access   = req.access;
                r->dirty_write    = true;
                r->has_readers    = false;
                r->read_stages    = VK_PIPELINE_STAGE_2_NONE;
                r->visible_stages = VK_PIPELINE_STAGE_2_NONE;
                r->visible_access = VK_ACCESS_2_NONE;
                r->vis_pair_count = 0u;
            } else {
                r->dirty_write     = false;
                if (layout_change || need_raw) {
                    for (uint32_t lp = 0u; lp < look_count; ++lp) {
                        rg_vis_record(r, look_pairs[lp].stage, look_pairs[lp].access);
                    }
                }
                r->has_readers     = true;
                r->read_stages    |= req.stage;
            }
        } else {
            // BDA / buffer hazard tracking coalesced into stage-exact VkMemoryBarrier2 slots
            const bool need_vis = (!req.is_write) && (r->write_stage != VK_PIPELINE_STAGE_2_NONE) &&
                                  !rg_vis_covers(r, req.stage, req.access);
            const bool need_raw = (r->dirty_write || need_vis) && !req.is_write;
            const bool need_waw = r->dirty_write && req.is_write;
            const bool need_war = r->has_readers && req.is_write;

            VkPipelineStageFlags2 dst_stage  = req.stage;
            VkAccessFlags2        dst_access = req.access;
            RgVisPair             look_pairs[RG_MAX_VIS_PAIRS];
            uint32_t              look_count = 0u;
            if (!req.is_write && need_raw) {
                look_pairs[look_count++] = (RgVisPair){ .stage = req.stage, .access = req.access };
                for (uint32_t k = pass_index + 1u; k < g->pass_count; ++k) {
                    const RgPassDesc *fp = &g->passes[k];
                    if (!fp->enabled) {
                        continue;
                    }
                    bool stop_scan = false;
                    for (uint32_t a = 0u; a < fp->access_count; ++a) {
                        if (fp->accesses[a].res != h || fp->accesses[a].usage == RG_USE_NONE) {
                            continue;
                        }
                        UsageInfo freq = usage_info(fp->accesses[a].usage, r->aspect, r->unified_general);
                        if (freq.is_write) {
                            stop_scan = true;
                            break;
                        }
                        dst_stage  |= freq.stage;
                        dst_access |= freq.access;
                        if (look_count < RG_MAX_VIS_PAIRS) {
                            look_pairs[look_count++] = (RgVisPair){ .stage = freq.stage, .access = freq.access };
                        }
                    }
                    if (stop_scan) {
                        break;
                    }
                }
            }

            if (need_raw || need_waw || need_war) {
                VkPipelineStageFlags2 src_stage  = VK_PIPELINE_STAGE_2_NONE;
                VkAccessFlags2        src_access = VK_ACCESS_2_NONE;
                if (req.is_write) {
                    if (r->dirty_write) {
                        src_stage  |= r->write_stage;
                        src_access |= r->write_access;
                    }
                    if (r->has_readers) {
                        src_stage  |= r->read_stages;
                    }
                } else {
                    src_stage  = r->write_stage;
                    src_access = r->write_access;
                }
                batch_add_mem_barrier(out_batch, src_stage, src_access, dst_stage, dst_access);
            }

            if (req.is_write) {
                r->write_stage    = req.stage;
                r->write_access   = req.access;
                r->dirty_write    = true;
                r->has_readers    = false;
                r->read_stages    = VK_PIPELINE_STAGE_2_NONE;
                r->visible_stages = VK_PIPELINE_STAGE_2_NONE;
                r->visible_access = VK_ACCESS_2_NONE;
                r->vis_pair_count = 0u;
            } else {
                r->dirty_write     = false;
                if (need_raw) {
                    for (uint32_t lp = 0u; lp < look_count; ++lp) {
                        rg_vis_record(r, look_pairs[lp].stage, look_pairs[lp].access);
                    }
                }
                r->has_readers     = true;
                r->read_stages    |= req.stage;
            }
        }
    }
}

void rg_plan_pass_barriers(RgGraph *g, uint32_t pass_index, RgBarrierBatch *out_batch) {
    if (out_batch == nullptr) {
        return;
    }
    *out_batch = (RgBarrierBatch){0};
    out_batch->mem_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    bool want_by_region = false;
    rg_plan_pass_barriers_into(g, pass_index, out_batch, &want_by_region);
    batch_finalize_flags(out_batch, want_by_region);
}

static bool pass_has_local_read(const RgPassDesc *pass) {
    if (pass == nullptr) {
        return false;
    }
    for (uint32_t i = 0u; i < pass->access_count; ++i) {
        if (pass->accesses[i].usage == RG_USE_LOCAL_READ) {
            return true;
        }
    }
    return false;
}

uint32_t rg_plan_wave_barriers(RgGraph *g, uint32_t first_pass, RgBarrierBatch *out_batch) {
    if (out_batch == nullptr) {
        return 0u;
    }
    *out_batch = (RgBarrierBatch){0};
    out_batch->mem_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    if (g == nullptr || first_pass >= g->pass_count) {
        return 0u;
    }

    const RgPassDesc *p0 = &g->passes[first_pass];
    uint32_t wave_len = 1u;

    // Opaque passes (access_count == 0) manage internal/external barriers themselves
    // and must never have downstream barriers hoisted across them.
    if (p0->enabled && p0->access_count > 0u) {
        uint64_t wave_read_mask  = 0ull;
        uint64_t wave_write_mask = 0ull;
        VkImageLayout wave_layout[RG_MAX_RESOURCES] = {0};
        uint32_t est_img_barriers = 0u;
        const bool wave_local_read = pass_has_local_read(p0);

        for (uint32_t a = 0u; a < p0->access_count; ++a) {
            RgResHandle h = p0->accesses[a].res;
            RgUsage     u = p0->accesses[a].usage;
            if (h >= g->res_count || h >= 64u || u == RG_USE_NONE) {
                continue;
            }
            const RgResourceState *r = &g->resources[h];
            UsageInfo req = usage_info(u, r->aspect, r->unified_general);
            if (r->kind == RG_RES_IMAGE) {
                est_img_barriers++;
                wave_layout[h] = req.layout;
            }
            if (req.is_write) {
                wave_write_mask |= (1ull << h);
            } else {
                wave_read_mask |= (1ull << h);
            }
        }

        for (uint32_t k = first_pass + 1u; k < g->pass_count; ++k) {
            const RgPassDesc *pk = &g->passes[k];
            if (!pk->enabled) {
                wave_len++;
                continue;
            }
            if (pk->access_count == 0u || pass_has_local_read(pk) != wave_local_read) {
                break;
            }
            bool conflict = false;
            uint64_t pk_read  = 0ull;
            uint64_t pk_write = 0ull;
            uint32_t pk_imgs  = 0u;
            for (uint32_t a = 0u; a < pk->access_count; ++a) {
                RgResHandle h = pk->accesses[a].res;
                RgUsage     u = pk->accesses[a].usage;
                if (h >= g->res_count || h >= 64u || u == RG_USE_NONE) {
                    continue;
                }
                const RgResourceState *r = &g->resources[h];
                UsageInfo req = usage_info(u, r->aspect, r->unified_general);
                const uint64_t bit = (1ull << h);
                if (req.is_write) {
                    if ((wave_write_mask & bit) != 0ull || (wave_read_mask & bit) != 0ull) {
                        conflict = true;
                        break;
                    }
                    pk_write |= bit;
                } else {
                    if ((wave_write_mask & bit) != 0ull) {
                        conflict = true;
                        break;
                    }
                    if (r->kind == RG_RES_IMAGE && (wave_read_mask & bit) != 0ull &&
                        wave_layout[h] != req.layout) {
                        conflict = true;
                        break;
                    }
                    pk_read |= bit;
                }
                if (r->kind == RG_RES_IMAGE) {
                    pk_imgs++;
                }
            }
            if (conflict || (est_img_barriers + pk_imgs > RG_MAX_BARRIERS)) {
                break;
            }
            for (uint32_t a = 0u; a < pk->access_count; ++a) {
                RgResHandle h = pk->accesses[a].res;
                RgUsage     u = pk->accesses[a].usage;
                if (h < g->res_count && h < 64u && u != RG_USE_NONE &&
                    g->resources[h].kind == RG_RES_IMAGE) {
                    UsageInfo req = usage_info(u, g->resources[h].aspect, g->resources[h].unified_general);
                    wave_layout[h] = req.layout;
                }
            }
            wave_read_mask   |= pk_read;
            wave_write_mask  |= pk_write;
            est_img_barriers += pk_imgs;
            wave_len++;
        }
    }

    if (wave_len == 1u) {
        rg_plan_pass_barriers(g, first_pass, out_batch);
        return 1u;
    }

    bool want_by_region = false;
    for (uint32_t k = 0u; k < wave_len; ++k) {
        rg_plan_pass_barriers_into(g, first_pass + k, out_batch, &want_by_region);
    }
    batch_finalize_flags(out_batch, want_by_region);
    return wave_len;
}

static void pass_label_color(RgPassType t, float out_rgba[4]) {
    switch (t) {
    case RG_PASS_COMPUTE:  out_rgba[0] = 0.20f; out_rgba[1] = 0.78f; out_rgba[2] = 0.92f; out_rgba[3] = 1.0f; break;
    case RG_PASS_SHADOW:   out_rgba[0] = 0.95f; out_rgba[1] = 0.76f; out_rgba[2] = 0.22f; out_rgba[3] = 1.0f; break;
    case RG_PASS_GI:       out_rgba[0] = 0.68f; out_rgba[1] = 0.42f; out_rgba[2] = 0.96f; out_rgba[3] = 1.0f; break;
    case RG_PASS_SCENE:    out_rgba[0] = 0.24f; out_rgba[1] = 0.85f; out_rgba[2] = 0.48f; out_rgba[3] = 1.0f; break;
    case RG_PASS_POST:     out_rgba[0] = 0.96f; out_rgba[1] = 0.36f; out_rgba[2] = 0.72f; out_rgba[3] = 1.0f; break;
    case RG_PASS_TRANSFER: out_rgba[0] = 0.36f; out_rgba[1] = 0.62f; out_rgba[2] = 0.96f; out_rgba[3] = 1.0f; break;
    case RG_PASS_OVERLAY:
    default:               out_rgba[0] = 0.88f; out_rgba[1] = 0.90f; out_rgba[2] = 0.94f; out_rgba[3] = 1.0f; break;
    }
}

static bool rg_prepare_slot_ts(RgGraph *g, VkCommandBuffer cmd, bool allow_cmd_reset) {
    if (g->ts_skip) {
        return false;
    }
    const bool use_ts = (s_query_pool != VK_NULL_HANDLE && s_vk != nullptr && s_ts_period_ns > 0.0f);
    if (!use_ts || g->slot_reset_done) {
        return use_ts;
    }
    const uint32_t slot  = g->frame_slot % k_rg_frame_slots;
    const uint32_t qbase = slot * k_rg_stamps_slot;
    if (s_slot_rec[slot].armed) {
        rg_harvest_slot(slot);
        if (s_slot_rec[slot].armed) {
            // All query slots are still executing on the GPU: skip timestamps for this frame
            // rather than ever host-resetting or overwriting an in-flight query slot.
            g->ts_skip = true;
            return false;
        }
    }
    if ((s_slot_reset_msk & (1u << slot)) == 0u) {
        if (s_ts_host_reset && s_vk->device != VK_NULL_HANDLE) {
            vkResetQueryPool(s_vk->device, s_query_pool, qbase, k_rg_stamps_slot);
        } else if (allow_cmd_reset && cmd != VK_NULL_HANDLE) {
            vkCmdResetQueryPool(cmd, s_query_pool, qbase, k_rg_stamps_slot);
        } else {
            // Cannot invoke vkCmdResetQueryPool inside dynamic rendering without hostQueryReset.
            g->ts_skip = true;
            return false;
        }
    }
    s_slot_reset_msk  &= ~(1u << slot);
    g->slot_reset_done = true;
    return true;
}

void rg_flush(RgGraph *g, VkCommandBuffer cmd) {
    if (g == nullptr || cmd == VK_NULL_HANDLE) {
        return;
    }
    const uint32_t slot  = g->frame_slot % k_rg_frame_slots;
    const uint32_t qbase = slot * k_rg_stamps_slot;
    const bool use_ts = rg_prepare_slot_ts(g, cmd, true);

    while (g->executed_count < g->pass_count) {
        const uint32_t first = g->executed_count;
        if (!g->passes[first].enabled || g->passes[first].execute == nullptr) {
            g->executed_count++;
            continue;
        }

        RgBarrierBatch batch = {0};
        const uint32_t wave_len = rg_plan_wave_barriers(g, first, &batch);
        g->executed_count += wave_len > 0u ? wave_len : 1u;

        if (batch.image_count > 0u || batch.mem_count > 0u) {
            VkDependencyInfo dep = {
                .sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                .dependencyFlags         = batch.dependency_flags,
                .memoryBarrierCount      = batch.mem_count,
                .pMemoryBarriers         = batch.mem_count > 0u ? batch.mem_barriers : nullptr,
                .imageMemoryBarrierCount = batch.image_count,
                .pImageMemoryBarriers    = batch.image_count > 0u ? batch.image_barriers : nullptr,
            };
            vkCmdPipelineBarrier2(cmd, &dep);
        }

        for (uint32_t w = 0u; w < wave_len; ++w) {
            const RgPassDesc *pass = &g->passes[first + w];
            if (!pass->enabled || pass->execute == nullptr) {
                continue;
            }

            if (s_cmd_begin_label != nullptr) {
                VkDebugUtilsLabelEXT lbl = {
                    .sType      = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT,
                    .pLabelName = pass->name,
                };
                pass_label_color(pass->type, lbl.color);
                s_cmd_begin_label(cmd, &lbl);
            }

            if (use_ts && g->recorded_ts < RG_MAX_PASSES) {
                vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                                     s_query_pool, qbase + g->recorded_ts * 2u);
            }

            pass->execute(cmd, pass->user);

            if (use_ts && g->recorded_ts < RG_MAX_PASSES) {
                vkCmdWriteTimestamp2(cmd, pass_end_timestamp_stage(pass),
                                     s_query_pool, qbase + g->recorded_ts * 2u + 1u);
                s_slot_rec[slot].types[g->recorded_ts] = pass->type;
                snprintf(s_slot_rec[slot].names[g->recorded_ts],
                         sizeof(s_slot_rec[slot].names[g->recorded_ts]),
                         "%s", pass->name != nullptr ? pass->name : "Pass");
                g->recorded_ts++;
            }

            if (s_cmd_end_label != nullptr) {
                s_cmd_end_label(cmd);
            }
        }
    }
}

void rg_begin_external_pass(RgGraph *g, VkCommandBuffer cmd, const char *name, RgPassType type) {
    if (g == nullptr || cmd == VK_NULL_HANDLE) {
        return;
    }
    const uint32_t slot  = g->frame_slot % k_rg_frame_slots;
    const uint32_t qbase = slot * k_rg_stamps_slot;
    const bool use_ts = rg_prepare_slot_ts(g, cmd, false);
    g->external_ts_open = false;
    s_external_type     = type;
    if (s_cmd_begin_label != nullptr) {
        VkDebugUtilsLabelEXT lbl = {
            .sType      = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT,
            .pLabelName = name != nullptr ? name : "External",
        };
        pass_label_color(type, lbl.color);
        s_cmd_begin_label(cmd, &lbl);
    }
    if (use_ts && g->recorded_ts < RG_MAX_PASSES) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                             s_query_pool, qbase + g->recorded_ts * 2u);
        s_slot_rec[slot].types[g->recorded_ts] = type;
        snprintf(s_slot_rec[slot].names[g->recorded_ts],
                 sizeof(s_slot_rec[slot].names[g->recorded_ts]),
                 "%s", name != nullptr ? name : "External");
        g->external_ts_open = true;
    }
}

void rg_end_external_pass(RgGraph *g, VkCommandBuffer cmd) {
    if (g == nullptr || cmd == VK_NULL_HANDLE) {
        return;
    }
    const uint32_t slot  = g->frame_slot % k_rg_frame_slots;
    const uint32_t qbase = slot * k_rg_stamps_slot;
    if (g->external_ts_open && !g->ts_skip && s_query_pool != VK_NULL_HANDLE &&
        g->slot_reset_done && g->recorded_ts < RG_MAX_PASSES) {
        vkCmdWriteTimestamp2(cmd, external_end_timestamp_stage(s_external_type),
                             s_query_pool, qbase + g->recorded_ts * 2u + 1u);
        g->recorded_ts++;
    }
    g->external_ts_open = false;
    if (s_cmd_end_label != nullptr) {
        s_cmd_end_label(cmd);
    }
}

void rg_end_frame(RgGraph *g) {
    if (g == nullptr) {
        return;
    }
    const uint32_t slot = g->frame_slot % k_rg_frame_slots;
    if (s_query_pool != VK_NULL_HANDLE && g->slot_reset_done && !g->ts_skip && g->recorded_ts > 0u) {
        s_slot_rec[slot].pass_count   = g->recorded_ts;
        s_slot_rec[slot].signal_point = s_cur_signal_pt;
        s_slot_rec[slot].armed        = true;
    }
    for (uint32_t r = 0u; r < g->res_count; ++r) {
        if (g->resources[r].kind == RG_RES_IMAGE && g->resources[r].external_layout != nullptr) {
            *g->resources[r].external_layout = g->resources[r].layout;
        }
    }
}

void rg_get_profile(RgProfileSnapshot *out) {
    if (out == nullptr) {
        return;
    }
    *out = s_profile;
}
