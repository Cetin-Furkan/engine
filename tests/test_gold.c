#include "gold/gold_app_cam3d.h"
#include "gold/gold_app_engram.h"
#include "gold/gold_codec.h"
#include "gold/gold_cpu.h"
#include "vulkan/bda.h"
#include "vulkan/core.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void die(const char *msg) {
    fprintf(stderr, "[test_gold] FAIL: %s\n", msg);
    exit(1);
}

static void test_cpu_gold(void) {
    printf("[test_gold] Active HW profile: %s (%s)\n",
           gold_profile_name(), gold_profile_desc());

    // 1. Atomic 64B store & 64B zero & NT zero
    alignas(64) uint64_t src64[8] = {
        0x1122334455667788ull, 1ull, 2ull, 3ull, 4ull, 5ull, 6ull, 7ull
    };
    alignas(64) uint64_t dst64[8] = {0};
    gold_store64_atomic(dst64, src64);
    if (memcmp(dst64, src64, 64u) != 0) die("gold_store64_atomic mismatch");
    gold_zero64(dst64);
    for (int i = 0; i < 8; ++i) {
        if (dst64[i] != 0ull) die("gold_zero64 non-zero");
    }

    uint8_t *arena = (uint8_t *)aligned_alloc(64u, 8192u);
    if (arena == nullptr) die("aligned_alloc");
    memset(arena, 0xA5, 8192u);
    gold_zero_nt(arena + 7u, 8100u);
    for (size_t i = 0u; i < 7u; ++i) {
        if (arena[i] != 0xA5u) die("gold_zero_nt corrupted head");
    }
    for (size_t i = 7u; i < 8107u; ++i) {
        if (arena[i] != 0u) die("gold_zero_nt missed byte");
    }
    for (size_t i = 8107u; i < 8192u; ++i) {
        if (arena[i] != 0xA5u) die("gold_zero_nt corrupted tail");
    }
    free(arena);

    // 2. AVX-512 / scalar membership search
    uint32_t a32[96];
    uint64_t a64[64];
    for (uint32_t i = 0u; i < 96u; ++i) a32[i] = 1000u + i * 7u;
    for (uint32_t i = 0u; i < 64u; ++i) a64[i] = 0x100000000ull + (uint64_t)i * 13ull;
    for (uint32_t i = 0u; i < 96u; ++i) {
        if (gold_find_u32(a32, 96u, a32[i]) != i) die("gold_find_u32 mismatch");
    }
    if (gold_find_u32(a32, 96u, 999999u) != UINT32_MAX) die("gold_find_u32 false hit");
    for (uint32_t i = 0u; i < 64u; ++i) {
        if (gold_find_u64(a64, 64u, a64[i]) != i) die("gold_find_u64 mismatch");
    }
    if (gold_find_u64(a64, 64u, 0xDEADull) != UINT32_MAX) die("gold_find_u64 false hit");

    // 3. Castagnoli CRC32C check vector ("123456789" -> 0xE3069283 when init=~0 and final^=~0)
    const char *vec = "123456789";
    const uint32_t crc = ~gold_crc32c(~0u, vec, 9u);
    if (crc != 0xE3069283u) {
        fprintf(stderr, "CRC32C got 0x%08X expected 0xE3069283\n", crc);
        die("gold_crc32c vector mismatch");
    }

    // 4. Morton 2D (full 16-bit/axis) & 3D (10-bit/axis)
    for (uint32_t k = 0u; k < 256u; ++k) {
        const uint16_t x = (uint16_t)((k * 257u) ^ 0x5A3Cu);
        const uint16_t y = (uint16_t)((k * 131u) ^ 0xA5C3u);
        const uint32_t m = gold_morton2d_encode32(x, y);
        uint16_t rx = 0u, ry = 0u;
        gold_morton2d_decode32(m, &rx, &ry);
        if (rx != x || ry != y) die("gold_morton2d roundtrip");
    }
    if (gold_morton3d_encode30(1u, 0u, 0u) != 1u ||
        gold_morton3d_encode30(0u, 1u, 0u) != 2u ||
        gold_morton3d_encode30(0u, 0u, 1u) != 4u ||
        gold_morton3d_encode30(511u, 511u, 511u) != 0x07FFFFFFu) {
        die("gold_morton3d check");
    }

    // 5. IEEE-754 binary16 RTNE exact edge cases (including half-min-subnormal -> 0x0000!)
    if (gold_f32_to_f16_rtne(0.0f) != 0x0000u) die("f16 +0");
    if (gold_f32_to_f16_rtne(-0.0f) != 0x8000u) die("f16 -0");
    if (gold_f32_to_f16_rtne(1.0f) != 0x3C00u) die("f16 1.0");
    if (gold_f32_to_f16_rtne(-2.0f) != 0xC000u) die("f16 -2.0");
    if (gold_f32_to_f16_rtne(65504.0f) != 0x7BFFu) die("f16 max finite");
    if (gold_f32_to_f16_rtne(INFINITY) != 0x7C00u) die("f16 +Inf");
    // Half of min subnormal = 2^-25 -> RTNE ties to even (0x0000), NOT 0x0001!
    if (gold_f32_to_f16_rtne(ldexpf(1.0f, -25)) != 0x0000u) die("f16 half-min-subnormal RTNE");
    // 1.5 * min subnormal = 3 * 2^-25 -> RTNE ties to even (0x0002)!
    if (gold_f32_to_f16_rtne(3.0f * ldexpf(1.0f, -25)) != 0x0002u) die("f16 1.5*min-subnormal RTNE");
    // Exhaustive roundtrip on all finite binary16 values
    for (uint32_t h = 0u; h <= 0xFFFFu; ++h) {
        if (((h >> 10u) & 31u) == 31u) continue; // skip Inf/NaN
        const float f = gold_f16_to_f32((uint16_t)h);
        const uint16_t h2 = gold_f32_to_f16_rtne(f);
        if (h2 != (uint16_t)h) {
            fprintf(stderr, "f16 roundtrip fail: 0x%04X -> %g -> 0x%04X\n", h, (double)f, h2);
            die("f16 roundtrip");
        }
    }

    // 6. RGB9E5 dark-range & high-range test (including [2^-24, 2^-16) previously truncated!)
    const float dark = ldexpf(1.0f, -20);
    const uint32_t pk_dark = gold_pack_rgb9e5(dark, dark * 2.0f, dark * 4.0f);
    float rgb_out[3] = {0};
    gold_unpack_rgb9e5(pk_dark, rgb_out);
    if (fabsf(rgb_out[0] - dark) > ldexpf(1.0f, -22) ||
        fabsf(rgb_out[2] - dark * 4.0f) > ldexpf(1.0f, -21)) {
        die("gold_pack_rgb9e5 dark-range precision");
    }

    // 7. Octahedral snorm16 encode/decode accuracy
    const float dirs[5][3] = {
        {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, -1.0f},
        {0.57735027f, -0.57735027f, -0.57735027f},
        {-0.8f, 0.6f, 0.0f}, {0.26726124f, 0.53452248f, -0.80178373f}
    };
    for (int i = 0; i < 5; ++i) {
        int16_t o16[2] = {0};
        float dec[3] = {0};
        gold_oct_encode_snorm16(dirs[i][0], dirs[i][1], dirs[i][2], o16);
        gold_oct_decode_snorm16(o16[0], o16[1], dec);
        const float dot = dirs[i][0] * dec[0] + dirs[i][1] * dec[1] + dirs[i][2] * dec[2];
        if (dot < 0.99995f) die("gold_oct_snorm16 accuracy");
    }

    // 8. ASCII clean scan (AVX-512BW 64B chunks + tail)
    uint8_t txt[200];
    memset(txt, 'A', sizeof txt);
    if (gold_ascii_scan_clean(txt, sizeof txt) != sizeof txt) die("ascii clean all");
    txt[131] = '\n';
    if (gold_ascii_scan_clean(txt, sizeof txt) != 131u) die("ascii clean mid");

    // 9. Batch mat3x4 multiply
    float parents[2][12] = {
        {2.0f, 0.0f, 0.0f, 10.0f,  0.0f, 2.0f, 0.0f, 20.0f,  0.0f, 0.0f, 2.0f, 30.0f},
        {1.0f, 0.0f, 0.0f,  0.0f,  0.0f, 1.0f, 0.0f,  0.0f,  0.0f, 0.0f, 1.0f,  0.0f},
    };
    float locals[2][12] = {
        {1.0f, 0.0f, 0.0f, 1.0f,   0.0f, 1.0f, 0.0f, 2.0f,   0.0f, 0.0f, 1.0f, 3.0f},
        {0.0f, -1.0f, 0.0f, 5.0f,  1.0f, 0.0f, 0.0f, 6.0f,   0.0f, 0.0f, 1.0f, 7.0f},
    };
    float out_m[2][12] = {0};
    const uint32_t pidx[2] = {0u, 0u};
    const uint32_t didx[2] = {0u, 1u};
    gold_mat3x4_mul_batch(out_m, parents, locals, pidx, didx, 2u);
    if (fabsf(out_m[0][3] - 12.0f) > 1e-5f || fabsf(out_m[0][7] - 24.0f) > 1e-5f ||
        fabsf(out_m[0][11] - 36.0f) > 1e-5f || fabsf(out_m[1][1] + 2.0f) > 1e-5f) {
        die("gold_mat3x4_mul_batch");
    }

    // 10. Planar u16 ZigZag delta codec (AVX-512BW / generic)
    constexpr uint32_t k_items = 73u;
    constexpr uint32_t k_bytes = 12u;
    uint8_t prev[k_items * k_bytes];
    uint8_t cur[k_items * k_bytes];
    uint8_t enc[k_items * k_bytes];
    uint8_t dec[k_items * k_bytes];
    for (uint32_t i = 0u; i < k_items * k_bytes; ++i) {
        prev[i] = (uint8_t)((i * 37u + 11u) & 0xFFu);
        cur[i]  = (uint8_t)((prev[i] + ((i % 5u) == 0u ? 3u : 0u)) & 0xFFu);
    }
    gold_planar_delta_encode_u16(enc, cur, prev, k_items, k_bytes);
    gold_planar_delta_decode_u16(dec, enc, prev, k_items, k_bytes);
    if (memcmp(dec, cur, sizeof cur) != 0) die("gold_planar_delta_u16 roundtrip");

    // 11. Engram open-addressing probe test (insert 2048 keys, verify high retention!)
    GoldEngramEntry *table = (GoldEngramEntry *)calloc(GOLD_ENGRAM_TOTAL, sizeof(GoldEngramEntry));
    if (table == nullptr) die("engram calloc");
    GoldEngramEntry v = { .count_w = 1u, .pk_kg = gold_engram_pack_f16x2(1.0f, 1.0f), .c_eff_pa = 1.8e10f };
    for (uint32_t q0 = 0u; q0 < 4u; ++q0) {
        for (uint32_t q1 = 0u; q1 < 4u; ++q1) {
            for (uint32_t q2 = 0u; q2 < 16u; ++q2) {
                for (uint32_t q3 = 0u; q3 < 8u; ++q3) {
                    gold_engram_insert_probed(table, q0, q1, q2, q3, &v);
                }
            }
        }
    }
    uint32_t filled = 0u;
    for (uint32_t i = 0u; i < GOLD_ENGRAM_TOTAL; ++i) {
        if (table[i].count_w > 0u) ++filled;
    }
    free(table);
    if (filled < 3600u) {
        fprintf(stderr, "engram filled=%u (expected >= 3600)\n", filled);
        die("gold_engram_insert_probed retention");
    }

    printf("[test_gold] CPU & Codec Gold checks PASS (engram_filled=%u/%u)\n",
           filled, GOLD_ENGRAM_TOTAL);
}

static void test_gpu_prefix_sum(void) {
    if (vulkan_init() != 0) {
        printf("[test_gold] Skipping GPU prefix sum test (no Vulkan device)\n");
        return;
    }
    VulkanContext *vk = vulkan_get_context();
    constexpr uint32_t k_n = 131073u; // > 512 blocks, non-power-of-two!
    GoldPrefixSumGpu ps = {0};
    if (gold_prefix_sum_init(vk, &ps, k_n) != 0) die("gold_prefix_sum_init");

    DaBuffer cnt_buf = {0}, off_buf = {0};
    if (da_buffer_create(vk, (VkDeviceSize)k_n * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, &cnt_buf) != 0 ||
        da_buffer_create(vk, (VkDeviceSize)k_n * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, &off_buf) != 0) {
        die("prefix sum buffer alloc");
    }

    uint32_t *in_arr = (uint32_t *)cnt_buf.map;
    uint32_t expected_total = 7u; // init_offset = 7
    for (uint32_t i = 0u; i < k_n; ++i) {
        in_arr[i] = (i * 17u + 3u) & 7u;
    }

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    const VkCommandBufferAllocateInfo ai = {
        .sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool        = vk->cmd_pool,
        .level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1u,
    };
    if (vkAllocateCommandBuffers(vk->device, &ai, &cmd) != VK_SUCCESS) die("alloc cmd");
    const VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkBeginCommandBuffer(cmd, &bi);
    gold_prefix_sum_record(vk, cmd, &ps, cnt_buf.address, off_buf.address, k_n, 7u, true);
    const VkMemoryBarrier2 host_mb = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_HOST_BIT,
        .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
    };
    const VkDependencyInfo dep = {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1u,
        .pMemoryBarriers    = &host_mb,
    };
    vkCmdPipelineBarrier2(cmd, &dep);
    vkEndCommandBuffer(cmd);

    const VkCommandBufferSubmitInfo cbsi = {
        .sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = cmd,
    };
    const VkSubmitInfo2 si = {
        .sType                  = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .commandBufferInfoCount = 1u,
        .pCommandBufferInfos    = &cbsi,
    };
    if (vkQueueSubmit2(vk->queues.graphics_queue, 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS ||
        vkQueueWaitIdle(vk->queues.graphics_queue) != VK_SUCCESS) {
        die("prefix sum submit/wait");
    }

    const uint32_t *out_arr = (const uint32_t *)off_buf.map;
    for (uint32_t i = 0u; i < k_n; ++i) {
        if (out_arr[i] != expected_total) {
            fprintf(stderr, "prefix_sum[%u] = %u expected %u\n", i, out_arr[i], expected_total);
            die("gpu prefix sum mismatch");
        }
        if (in_arr[i] != 0u) die("gpu prefix sum did not clear counts");
        expected_total += ((i * 17u + 3u) & 7u);
    }

    vkFreeCommandBuffers(vk->device, vk->cmd_pool, 1u, &cmd);
    da_buffer_destroy(vk, &cnt_buf);
    da_buffer_destroy(vk, &off_buf);
    gold_prefix_sum_shutdown(vk, &ps);
    vulkan_shutdown();
    printf("[test_gold] GPU 3-pass hierarchical Wave prefix sum PASS (N=%u, sum=%u)\n",
           k_n, expected_total);
}

int main(void) {
    test_cpu_gold();
    test_gpu_prefix_sum();
    printf("test_gold: ALL TESTS PASSED (%s)\n", gold_profile_name());
    return 0;
}
