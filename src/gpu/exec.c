#include "gpu/exec.h"
#include "vulkan/bda.h"
#include "vulkan/pipe.h"
#include <stdio.h>
#include <string.h>

// ============================================================================
// Autonomous GPU Instruction & Command Executor (src/gpu/exec.c)
// - Lazily allocates 4 x 16 KiB = 64 KiB host-mapped TrueUMA BDA ring on first
//   gpu_exec_enqueue() (0.00 MiB overhead on Pure Engine World 0; stripped from
//   bin/minimal).
// - Executes batched 64-byte GpuExecInst opcodes autonomously on GPU via one
//   compute dispatch per gpu_exec_record() with zero CPU readback or polling.
// ============================================================================

alignas(uint32_t) static const unsigned char k_gpu_exec_spv[] = {
#embed "gpu_exec.comp.spv"
};

static_assert(sizeof k_gpu_exec_spv % 4u == 0u, "gpu_exec.comp.spv align");

typedef struct GpuExecPush {
    uint64_t inst_bda;
    uint32_t inst_count;
    uint32_t flags;
} GpuExecPush;

static_assert(sizeof(GpuExecPush) == 16u, "GpuExecPush must be 16 bytes");

typedef struct GpuExecRingSlot {
    uint64_t signal_point;
    uint32_t write_cursor;
    uint32_t record_cursor;
    uint32_t batch_count;
    bool     claimed;
    bool     in_flight;
} GpuExecRingSlot;

static VulkanContext   *s_vk                 = nullptr;
static VkPipelineLayout s_layout             = VK_NULL_HANDLE;
static VkPipeline       s_pipe               = VK_NULL_HANDLE;
static VkSemaphore      s_acquire_sem        = VK_NULL_HANDLE;
static DaBuffer         s_ring_buf           = {0};
static bool             s_ready              = false;

static GpuExecRingSlot  s_slots[K_GPU_EXEC_RING_SLOTS];
static uint32_t         s_next_slot          = 0u;
static int              s_active_slot        = -1;
static uint64_t         s_claimed_point      = 0u;

static uint32_t         s_last_frame_insts   = 0u;
static uint32_t         s_last_frame_batches = 0u;
static uint64_t         s_total_insts        = 0u;
static uint64_t         s_total_batches      = 0u;

static void retire_slots(void) {
    if (s_vk == nullptr || s_vk->device == VK_NULL_HANDLE || s_acquire_sem == VK_NULL_HANDLE) {
        for (uint32_t i = 0u; i < K_GPU_EXEC_RING_SLOTS; ++i) {
            if (s_slots[i].in_flight && s_slots[i].signal_point > 0u) {
                s_slots[i] = (GpuExecRingSlot){0};
            }
        }
        return;
    }
    for (uint32_t i = 0u; i < K_GPU_EXEC_RING_SLOTS; ++i) {
        GpuExecRingSlot *slot = &s_slots[i];
        if (!slot->in_flight || slot->signal_point == 0u) {
            continue;
        }
        if (vulkan_timeline_retired(s_vk, s_acquire_sem, slot->signal_point)) {
            *slot = (GpuExecRingSlot){0};
        }
    }
}

static int acquire_free_slot(uint64_t signal_point) {
    retire_slots();
    for (uint32_t step = 0u; step < K_GPU_EXEC_RING_SLOTS; ++step) {
        uint32_t idx = (s_next_slot + step) % K_GPU_EXEC_RING_SLOTS;
        GpuExecRingSlot *slot = &s_slots[idx];
        if (!slot->in_flight && !slot->claimed) {
            *slot = (GpuExecRingSlot){
                .signal_point = signal_point,
                .claimed      = true,
            };
            s_next_slot = (idx + 1u) % K_GPU_EXEC_RING_SLOTS;
            return (int)idx;
        }
    }
    // Wait on the oldest in-flight slot instead of overwriting live GPU ring memory!
    uint32_t oldest_idx = s_next_slot;
    uint64_t oldest_pt  = UINT64_MAX;
    for (uint32_t i = 0u; i < K_GPU_EXEC_RING_SLOTS; ++i) {
        if (s_slots[i].in_flight && s_slots[i].signal_point > 0u &&
            s_slots[i].signal_point < oldest_pt) {
            oldest_pt  = s_slots[i].signal_point;
            oldest_idx = i;
        }
    }
    if (oldest_pt != UINT64_MAX && s_vk != nullptr && s_acquire_sem != VK_NULL_HANDLE) {
        const VkSemaphoreWaitInfo wi = {
            .sType          = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            .semaphoreCount = 1u,
            .pSemaphores    = &s_acquire_sem,
            .pValues        = &oldest_pt,
        };
        (void)vkWaitSemaphores(s_vk->device, &wi, 500000000ull);
    }
    s_slots[oldest_idx] = (GpuExecRingSlot){
        .signal_point = signal_point,
        .claimed      = true,
    };
    s_next_slot = (oldest_idx + 1u) % K_GPU_EXEC_RING_SLOTS;
    return (int)oldest_idx;
}

static bool ensure_gpu_exec_resources(void) {
    if (s_ready) {
        return true;
    }
    if (s_vk == nullptr || s_vk->device == VK_NULL_HANDLE) {
        return false;
    }
    const VkDeviceSize total_bytes =
        (VkDeviceSize)K_GPU_EXEC_RING_SLOTS * (VkDeviceSize)K_GPU_EXEC_MAX_INSTS * sizeof(GpuExecInst);
    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (da_buffer_create(s_vk, total_bytes, usage, true, &s_ring_buf) != 0 ||
        s_ring_buf.map == nullptr || s_ring_buf.address == 0ull) {
        da_buffer_destroy(s_vk, &s_ring_buf);
        return false;
    }
    memset(s_ring_buf.map, 0, (size_t)total_bytes);

    VkPushConstantRange range = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset     = 0u,
        .size       = sizeof(GpuExecPush),
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1u,
        .pPushConstantRanges    = &range,
    };
    if (vkCreatePipelineLayout(s_vk->device, &plci, nullptr, &s_layout) != VK_SUCCESS) {
        da_buffer_destroy(s_vk, &s_ring_buf);
        return false;
    }

    const VulkanComputePipeEx pex = {
        .spv                    = k_gpu_exec_spv,
        .spv_bytes              = sizeof k_gpu_exec_spv,
        .layout                 = s_layout,
        .require_full_subgroups = true,
    };
    s_pipe = vulkan_compute_pipeline_ex(s_vk, &pex);
    if (s_pipe == VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(s_vk->device, s_layout, nullptr);
        s_layout = VK_NULL_HANDLE;
        da_buffer_destroy(s_vk, &s_ring_buf);
        return false;
    }

    s_ready = true;
    return true;
}

int gpu_exec_init(VulkanContext *vk) {
    if (vk == nullptr) {
        return -1;
    }
    if (s_vk == vk) {
        return 0;
    }
    s_vk                 = vk;
    s_layout             = VK_NULL_HANDLE;
    s_pipe               = VK_NULL_HANDLE;
    s_acquire_sem        = VK_NULL_HANDLE;
    s_ring_buf           = (DaBuffer){0};
    s_ready              = false;
    memset(s_slots, 0, sizeof s_slots);
    s_next_slot          = 0u;
    s_active_slot        = -1;
    s_claimed_point      = 0u;
    s_last_frame_insts   = 0u;
    s_last_frame_batches = 0u;
    s_total_insts        = 0u;
    s_total_batches      = 0u;
    return 0;
}

void gpu_exec_shutdown(VulkanContext *vk) {
    VulkanContext *ctx = (vk != nullptr) ? vk : s_vk;
    if (ctx != nullptr && ctx->device != VK_NULL_HANDLE) {
        if (s_pipe != VK_NULL_HANDLE) {
            vulkan_pipe_release(ctx, s_pipe);
        }
        if (s_layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(ctx->device, s_layout, nullptr);
        }
        if (s_ring_buf.buffer != VK_NULL_HANDLE) {
            da_buffer_destroy(ctx, &s_ring_buf);
        }
    }
    s_vk                 = nullptr;
    s_layout             = VK_NULL_HANDLE;
    s_pipe               = VK_NULL_HANDLE;
    s_acquire_sem        = VK_NULL_HANDLE;
    s_ring_buf           = (DaBuffer){0};
    s_ready              = false;
    memset(s_slots, 0, sizeof s_slots);
    s_next_slot          = 0u;
    s_active_slot        = -1;
    s_claimed_point      = 0u;
    s_last_frame_insts   = 0u;
    s_last_frame_batches = 0u;
    s_total_insts        = 0u;
    s_total_batches      = 0u;
}

void gpu_exec_claim_frame(VkSemaphore acquire, uint64_t signal_point) {
    s_acquire_sem = acquire;
    if (signal_point != 0u && signal_point == s_claimed_point) {
        return;
    }

    if (s_active_slot >= 0) {
        GpuExecRingSlot *prev = &s_slots[s_active_slot];
        s_last_frame_insts   = prev->record_cursor;
        s_last_frame_batches = prev->batch_count;
        if (!prev->in_flight) {
            *prev = (GpuExecRingSlot){0};
        } else if (prev->signal_point == 0u) {
            prev->signal_point = signal_point > 0u ? (signal_point - 1u) : 0u;
        }
        s_active_slot = -1;
    } else {
        s_last_frame_insts   = 0u;
        s_last_frame_batches = 0u;
    }

    s_claimed_point = signal_point;
    if (s_ready) {
        retire_slots();
    }
}

void gpu_exec_abort_frame(uint64_t signal_point) {
    for (uint32_t i = 0u; i < K_GPU_EXEC_RING_SLOTS; ++i) {
        if (s_slots[i].signal_point == signal_point ||
            (signal_point == 0u && (int)i == s_active_slot)) {
            s_slots[i] = (GpuExecRingSlot){0};
            if ((int)i == s_active_slot) {
                s_active_slot = -1;
            }
        }
    }
    if (s_claimed_point == signal_point) {
        s_claimed_point = 0u;
    }
}

bool gpu_exec_enqueue(const GpuExecInst *inst) {
    if (inst == nullptr || inst->opcode == GPU_OP_NOP) {
        return false;
    }
    if (!ensure_gpu_exec_resources()) {
        return false;
    }
    if (s_active_slot < 0) {
        s_active_slot = acquire_free_slot(s_claimed_point);
    }
    GpuExecRingSlot *slot = &s_slots[s_active_slot];
    if (slot->write_cursor >= K_GPU_EXEC_MAX_INSTS) {
        return false;
    }
    GpuExecInst *ring = (GpuExecInst *)s_ring_buf.map;
    ring[(size_t)s_active_slot * K_GPU_EXEC_MAX_INSTS + slot->write_cursor] = *inst;
    slot->write_cursor++;
    return true;
}

uint32_t gpu_exec_record(VkCommandBuffer cmd) {
    if (cmd == VK_NULL_HANDLE || !s_ready || s_vk == nullptr || s_active_slot < 0) {
        return 0u;
    }
    GpuExecRingSlot *slot = &s_slots[s_active_slot];
    if (slot->write_cursor <= slot->record_cursor) {
        return 0u;
    }

    const uint32_t first = slot->record_cursor;
    const uint32_t count = slot->write_cursor - first;
    const uint64_t base  = s_ring_buf.address +
                           ((uint64_t)s_active_slot * K_GPU_EXEC_MAX_INSTS + (uint64_t)first) *
                               sizeof(GpuExecInst);

    const GpuExecPush pc = {
        .inst_bda   = base,
        .inst_count = count,
        .flags      = 0u,
    };

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s_pipe);
    vulkan_cmd_push(cmd, s_layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof pc, &pc);
    vkCmdDispatch(cmd, count, 1u, 1u);

    const VkMemoryBarrier2 mem = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                         VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                         VK_ACCESS_2_TRANSFER_READ_BIT,
    };
    const VkDependencyInfo dep = {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1u,
        .pMemoryBarriers    = &mem,
    };
    vkCmdPipelineBarrier2(cmd, &dep);

    slot->record_cursor = slot->write_cursor;
    slot->batch_count++;
    slot->in_flight = true;

    s_last_frame_insts   = slot->record_cursor;
    s_last_frame_batches = slot->batch_count;
    s_total_insts       += count;
    s_total_batches     += 1u;
    return count;
}

void gpu_exec_get_stats(GpuExecStats *out_stats) {
    if (out_stats == nullptr) {
        return;
    }
    *out_stats = (GpuExecStats){
        .ready              = s_ready,
        .active_slot        = s_active_slot >= 0 ? (uint32_t)s_active_slot : 0u,
        .last_frame_insts   = s_last_frame_insts,
        .last_frame_batches = s_last_frame_batches,
        .total_insts        = s_total_insts,
        .total_batches      = s_total_batches,
        .ring_bytes         = s_ready ? (uint64_t)s_ring_buf.bytes : 0u,
    };
}
