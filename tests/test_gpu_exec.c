#include "gpu/exec.h"
#include "vulkan/bda.h"
#include "vulkan/pipe.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int      s_failures        = 0;
static uint64_t s_mock_sem_done   = 0u;
static uint32_t s_mock_dispatches = 0u;
static uint32_t s_mock_last_gx    = 0u;
static uint32_t s_mock_barriers   = 0u;
static uint64_t s_mock_last_bda   = 0u;
static uint32_t s_mock_last_cnt   = 0u;
static uint32_t s_mock_allocs     = 0u;
static uint32_t s_mock_frees      = 0u;
static uint8_t *s_mock_ring_mem   = nullptr;

#define CHECK(cond)                                                         \
    do {                                                                    \
        if (!(cond)) {                                                      \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            s_failures++;                                                   \
        }                                                                   \
    } while (0)

static bool mock_vulkan_timeline_retired(VulkanContext *vk, VkSemaphore sem, uint64_t point) {
    (void)vk;
    (void)sem;
    return s_mock_sem_done >= point;
}

static VkResult mock_vkWaitSemaphores(VkDevice dev, const VkSemaphoreWaitInfo *wi,
                                      uint64_t timeout) {
    (void)dev;
    (void)timeout;
    if (wi != nullptr && wi->semaphoreCount > 0u && wi->pValues != nullptr) {
        if (s_mock_sem_done < wi->pValues[0]) {
            s_mock_sem_done = wi->pValues[0];
        }
    }
    return VK_SUCCESS;
}

static int mock_da_buffer_create(VulkanContext *vk, VkDeviceSize size, VkBufferUsageFlags usage,
                                 bool host_visible, DaBuffer *out) {
    (void)vk;
    (void)usage;
    (void)host_visible;
    s_mock_allocs++;
    s_mock_ring_mem = calloc(1u, (size_t)size);
    if (s_mock_ring_mem == nullptr) {
        return -1;
    }
    *out = (DaBuffer){
        .buffer  = (VkBuffer)(uintptr_t)0xBEEFu,
        .memory  = (VkDeviceMemory)(uintptr_t)0xCAFEu,
        .bytes   = size,
        .address = 0x10000000ull,
        .map     = s_mock_ring_mem,
    };
    return 0;
}

static void mock_da_buffer_destroy(VulkanContext *vk, DaBuffer *buf) {
    (void)vk;
    if (buf != nullptr && buf->map != nullptr) {
        s_mock_frees++;
        free(buf->map);
        s_mock_ring_mem = nullptr;
        *buf = (DaBuffer){0};
    }
}

static VkResult mock_vkCreatePipelineLayout(VkDevice dev, const VkPipelineLayoutCreateInfo *ci,
                                            const VkAllocationCallbacks *alloc,
                                            VkPipelineLayout *out) {
    (void)dev;
    (void)ci;
    (void)alloc;
    *out = (VkPipelineLayout)(uintptr_t)0x1111u;
    return VK_SUCCESS;
}

static void mock_vkDestroyPipelineLayout(VkDevice dev, VkPipelineLayout layout,
                                         const VkAllocationCallbacks *alloc) {
    (void)dev;
    (void)layout;
    (void)alloc;
}

static VkPipeline mock_vulkan_compute_pipeline_ex(const VulkanContext *vk,
                                                  const VulkanComputePipeEx *desc) {
    (void)vk;
    CHECK(desc != nullptr);
    CHECK(desc->spv != nullptr && desc->spv_bytes >= 20u);
    CHECK(desc->require_full_subgroups);
    return (VkPipeline)(uintptr_t)0x2222u;
}

static void mock_vulkan_pipe_release(VulkanContext *vk, VkPipeline pipe) {
    (void)vk;
    (void)pipe;
}

static void mock_vkCmdBindPipeline(VkCommandBuffer cmd, VkPipelineBindPoint bp, VkPipeline p) {
    (void)cmd;
    CHECK(bp == VK_PIPELINE_BIND_POINT_COMPUTE);
    CHECK(p == (VkPipeline)(uintptr_t)0x2222u);
}

static void mock_vulkan_cmd_push(VkCommandBuffer cmd, VkPipelineLayout layout,
                                 VkShaderStageFlags stages, uint32_t size,
                                 const void *values) {
    (void)cmd;
    (void)layout;
    (void)stages;
    CHECK(size == 16u);
    const struct { uint64_t bda; uint32_t cnt; uint32_t flags; } *pc = values;
    s_mock_last_bda = pc->bda;
    s_mock_last_cnt = pc->cnt;
}

static void mock_vkCmdDispatch(VkCommandBuffer cmd, uint32_t gx, uint32_t gy, uint32_t gz) {
    (void)cmd;
    s_mock_dispatches++;
    s_mock_last_gx = gx;
    CHECK(gy == 1u && gz == 1u);
}

static void mock_vkCmdPipelineBarrier2(VkCommandBuffer cmd, const VkDependencyInfo *dep) {
    (void)cmd;
    CHECK(dep != nullptr && dep->memoryBarrierCount == 1u);
    CHECK((dep->pMemoryBarriers[0].dstAccessMask & VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT) != 0ull);
    s_mock_barriers++;
}

#define vulkan_timeline_retired    mock_vulkan_timeline_retired
#define vkWaitSemaphores           mock_vkWaitSemaphores
#define da_buffer_create           mock_da_buffer_create
#define da_buffer_destroy          mock_da_buffer_destroy
#define vkCreatePipelineLayout     mock_vkCreatePipelineLayout
#define vkDestroyPipelineLayout    mock_vkDestroyPipelineLayout
#define vulkan_compute_pipeline_ex mock_vulkan_compute_pipeline_ex
#define vulkan_pipe_release        mock_vulkan_pipe_release
#define vkCmdBindPipeline          mock_vkCmdBindPipeline
#define vulkan_cmd_push            mock_vulkan_cmd_push
#define vkCmdDispatch              mock_vkCmdDispatch
#define vkCmdPipelineBarrier2      mock_vkCmdPipelineBarrier2
#include "../src/gpu/exec.c"
#undef vulkan_timeline_retired
#undef vkWaitSemaphores
#undef da_buffer_create
#undef da_buffer_destroy
#undef vkCreatePipelineLayout
#undef vkDestroyPipelineLayout
#undef vulkan_compute_pipeline_ex
#undef vulkan_pipe_release
#undef vkCmdBindPipeline
#undef vulkan_cmd_push
#undef vkCmdDispatch
#undef vkCmdPipelineBarrier2

static void test_constructors(void) {
    GpuExecInst z = gpu_exec_make_zero_u32(0x4000ull, 128u);
    CHECK(z.opcode == GPU_OP_ZERO_U32_BDA);
    CHECK(z.dst_bda == 0x4000ull && z.count == 128u);

    GpuExecInst d1 = gpu_exec_make_dispatch_1d(0x1000ull, 0x2000ull, 0u, 0u, 0u, 16384u,
                                               GPU_EXEC_FLAG_RESET_SRC);
    CHECK(d1.opcode == GPU_OP_BUILD_DISPATCH_1D);
    CHECK(d1.arg0 == 1u && d1.arg1 == 1u && d1.arg2 == 1u && d1.arg3 == 16384u);
    CHECK((d1.flags & GPU_EXEC_FLAG_RESET_SRC) != 0u);

    GpuExecInst dc = gpu_exec_make_dispatch_cond(0x1000ull, 0x2000ull, 60u, 34u, 1u, 0u);
    CHECK((dc.flags & GPU_EXEC_FLAG_NONZERO_ONLY) != 0u);
    CHECK(dc.arg0 == 60u && dc.arg1 == 34u && dc.arg2 == 1u);

    GpuExecInst dr = gpu_exec_make_draw_indirect(0x1000ull, 0x2000ull, 372u, 0u, 0u, 4096u,
                                                 GPU_EXEC_FLAG_SCALE_VERTEX);
    CHECK(dr.opcode == GPU_OP_BUILD_DRAW_INDIRECT && dr.arg0 == 372u);

    GpuExecInst av = gpu_exec_make_avbd_deform(0x5000ull, 0x6000ull, 0x7000ull, 99u, 4u,
                                               GPU_EXEC_FLAG_SET_NODE_COUNT);
    CHECK(av.opcode == GPU_OP_AVBD_TO_SCENE_DEFORM);
    CHECK(av.count == K_GPU_EXEC_DEFORM_NODES);
    CHECK(av.arg0 == 4u && av.aux_bda == 0x7000ull);

    GpuExecInst cp = gpu_exec_make_copy_strided(0x8000ull, 0x9000ull, 16u, 4u, 8u, 4u);
    CHECK(cp.opcode == GPU_OP_COPY_STRIDED_BDA && cp.count == 16u && cp.arg0 == 4u);

    GpuExecInst tf = gpu_exec_make_terrain_filter_batch(0xA000ull, 0xB000ull, 0u, 0u, 0u, 64u, 0u);
    CHECK(tf.opcode == GPU_OP_TERRAIN_FILTER_BATCH && tf.arg0 == 16u && tf.arg1 == 16u);
}

static void test_ring_lifecycle_and_batches(void) {
    VulkanContext vk = {
        .device = (VkDevice)(uintptr_t)0xDEADu,
    };
    VkSemaphore     sem = (VkSemaphore)(uintptr_t)0x5555u;
    VkCommandBuffer cmd = (VkCommandBuffer)(uintptr_t)0x6666u;

    CHECK(gpu_exec_init(&vk) == 0);

    // Lazy guarantee: 0 allocations on World 0 before first enqueue.
    GpuExecStats st = {0};
    gpu_exec_claim_frame(sem, 1u);
    gpu_exec_get_stats(&st);
    CHECK(!st.ready && st.ring_bytes == 0u && s_mock_allocs == 0u);
    CHECK(gpu_exec_record(cmd) == 0u && s_mock_dispatches == 0u);

    // Enqueue 2 instructions in Batch 1, record, then 1 instruction in Batch 2 on same frame.
    GpuExecInst i0 = gpu_exec_make_zero_u32(0x1000ull, 16u);
    GpuExecInst i1 = gpu_exec_make_dispatch_1d(0x1000ull, 0x1040ull, 256u, 1u, 1u, 16384u, 0u);
    GpuExecInst i2 = gpu_exec_make_dispatch_cond(0x1004ull, 0x1080ull, 60u, 34u, 1u, 0u);

    CHECK(gpu_exec_enqueue(&i0));
    CHECK(gpu_exec_enqueue(&i1));
    CHECK(s_mock_allocs == 1u);

    uint32_t rec1 = gpu_exec_record(cmd);
    CHECK(rec1 == 2u);
    CHECK(s_mock_dispatches == 1u && s_mock_last_gx == 2u && s_mock_last_cnt == 2u);
    CHECK(s_mock_barriers == 1u);
    CHECK(s_mock_last_bda == 0x10000000ull);

    // Second record with nothing new enqueued is a zero-cost no-op.
    CHECK(gpu_exec_record(cmd) == 0u && s_mock_dispatches == 1u);

    // Second batch in same frame advances inst_bda by 2 * 64B = 128B.
    CHECK(gpu_exec_enqueue(&i2));
    uint32_t rec2 = gpu_exec_record(cmd);
    CHECK(rec2 == 1u);
    CHECK(s_mock_dispatches == 2u && s_mock_last_gx == 1u && s_mock_last_cnt == 1u);
    CHECK(s_mock_last_bda == 0x10000000ull + 2u * sizeof(GpuExecInst));

    // Verify exact 64B packets landed in mapped BDA ring.
    const GpuExecInst *ring = (const GpuExecInst *)s_mock_ring_mem;
    CHECK(ring[0].opcode == GPU_OP_ZERO_U32_BDA && ring[0].dst_bda == 0x1000ull);
    CHECK(ring[1].opcode == GPU_OP_BUILD_DISPATCH_1D && ring[1].arg0 == 256u);
    CHECK(ring[2].opcode == GPU_OP_BUILD_DISPATCH_1D && (ring[2].flags & GPU_EXEC_FLAG_NONZERO_ONLY) != 0u);

    // Idempotent claim for same signal_point does not discard active slot.
    gpu_exec_claim_frame(sem, 1u);
    CHECK(s_active_slot == 0);

    // Claiming frame 2 while frame 1 is still in flight picks slot 1.
    gpu_exec_claim_frame(sem, 2u);
    CHECK(gpu_exec_enqueue(&i0));
    CHECK(s_active_slot == 1);
    CHECK(gpu_exec_record(cmd) == 1u);

    // Abort frame 2 frees slot 1 cleanly.
    gpu_exec_abort_frame(2u);
    CHECK(!s_slots[1].in_flight && !s_slots[1].claimed);

    // Advance GPU timeline semaphore so frame 1 retires cleanly on next claim.
    s_mock_sem_done = 2u;
    vk.timeline_cache.valid = false;
    gpu_exec_claim_frame(sem, 3u);
    CHECK(!s_slots[0].in_flight);

    gpu_exec_get_stats(&st);
    CHECK(st.ready && st.total_insts == 4u && st.total_batches == 3u);
    CHECK(st.ring_bytes == (uint64_t)K_GPU_EXEC_RING_SLOTS * K_GPU_EXEC_MAX_INSTS * sizeof(GpuExecInst));

    gpu_exec_shutdown(&vk);
    CHECK(s_mock_frees == 1u);
}

int main(void) {
    test_constructors();
    test_ring_lifecycle_and_batches();
    if (s_failures != 0) {
        fprintf(stderr, "test_gpu_exec: %d failure(s)\n", s_failures);
        return 1;
    }
    printf("test_gpu_exec: PASS (64B GpuExecInst, 576B GpuExecDeformMap, 4-slot BDA ring, multi-batch indirect)\n");
    return 0;
}
