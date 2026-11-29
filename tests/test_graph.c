#include "graph/graph.h"
#include <stdio.h>
#include <string.h>

static int s_failures = 0;

#define CHECK(cond, msg)                                                            \
    do {                                                                            \
        if (!(cond)) {                                                              \
            fprintf(stderr, "  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
            s_failures++;                                                           \
        }                                                                           \
    } while (0)

static void dummy_pass(VkCommandBuffer cmd, void *user) {
    (void)cmd;
    (void)user;
}

static void test_shadow_rar_merge_and_war(void) {
    RgGraph g = {0};
    rg_begin_frame(&g, 0u);

    VkImageLayout shadow_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    RgResHandle shadow = rg_import_image(&g, "ShadowMap", (VkImage)(uintptr_t)0x1001,
                                         VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u,
                                         VK_IMAGE_LAYOUT_UNDEFINED, &shadow_layout, false);
    RgResHandle hdr = rg_import_image(&g, "SceneHDR", (VkImage)(uintptr_t)0x1002,
                                      VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                                      VK_IMAGE_LAYOUT_UNDEFINED, nullptr, false);
    RgResHandle gi_bda = rg_import_buffer(&g, "GiSlab", VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE);

    // Pass 0: Shadow write
    RgAccess a0[] = { { shadow, RG_USE_DEPTH_WRITE } };
    rg_add_pass(&g, "Shadow", RG_PASS_SHADOW, a0, 1u, dummy_pass, nullptr);

    // Pass 1: GI compute samples shadow + writes GI BDA
    RgAccess a1[] = { { shadow, RG_USE_COMPUTE_SAMPLED }, { gi_bda, RG_USE_COMPUTE_WRITE } };
    rg_add_pass(&g, "GI", RG_PASS_GI, a1, 2u, dummy_pass, nullptr);

    // Pass 2: Scene reads shadow (RAR!), reads GI BDA (RAW), writes SceneHDR
    RgAccess a2[] = {
        { shadow, RG_USE_FRAG_SAMPLED },
        { gi_bda, RG_USE_GRAPHICS_READ },
        { hdr,    RG_USE_COLOR_WRITE },
    };
    rg_add_pass(&g, "SceneHDR", RG_PASS_SCENE, a2, 3u, dummy_pass, nullptr);

    // Pass 3: Next-frame shadow write (WAR against COMPUTE + FRAG readers, zero cache flush!)
    RgAccess a3[] = { { shadow, RG_USE_DEPTH_WRITE } };
    rg_add_pass(&g, "ShadowNext", RG_PASS_SHADOW, a3, 1u, dummy_pass, nullptr);

    RgBarrierBatch b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};
    rg_plan_pass_barriers(&g, 0u, &b0);
    CHECK(b0.image_count == 1u, "Shadow pass transitions UNDEFINED -> DEPTH_ATTACHMENT");
    CHECK(b0.image_barriers[0].oldLayout == VK_IMAGE_LAYOUT_UNDEFINED, "Shadow discard oldLayout");
    CHECK(b0.image_barriers[0].newLayout == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, "Shadow newLayout");

    rg_plan_pass_barriers(&g, 1u, &b1);
    CHECK(b1.image_count == 1u, "GI pass emits RAW transition DEPTH -> SHADER_READ_ONLY");
    CHECK(b1.image_barriers[0].oldLayout == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, "GI oldLayout");
    CHECK(b1.image_barriers[0].newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, "GI newLayout");
    CHECK((b1.image_barriers[0].srcAccessMask & VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT) != 0u,
          "GI srcAccess flushes depth write");
    CHECK((b1.image_barriers[0].dstStageMask & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) != 0u,
          "GI dstStage covers compute reader");
    CHECK((b1.image_barriers[0].dstStageMask & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT) != 0u,
          "Look-ahead RAR merge covers downstream fragment reader in single barrier");
    CHECK(!b1.has_mem_barrier, "First BDA write needs no prior barrier");

    rg_plan_pass_barriers(&g, 2u, &b2);
    // RAR on shadow map (same layout SHADER_READ_ONLY_OPTIMAL) MUST emit ZERO barrier for shadow!
    CHECK(b2.image_count == 1u, "SceneHDR emits only HDR image barrier (shadow RAR merged!)");
    CHECK(b2.image_barriers[0].image == (VkImage)(uintptr_t)0x1002, "Only HDR transitioned");
    CHECK(b2.has_mem_barrier, "SceneHDR emits BDA RAW barrier for GI slab");
    CHECK(b2.mem_barrier.srcStageMask == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, "GI srcStage compute");
    CHECK((b2.mem_barrier.dstStageMask & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT) != 0u, "GI dstStage frag");

    rg_plan_pass_barriers(&g, 3u, &b3);
    CHECK(b3.image_count == 1u, "ShadowNext emits WAR execution barrier");
    CHECK(b3.image_barriers[0].srcAccessMask == VK_ACCESS_2_NONE, "WAR uses execution-only barrier (no cache flush)");
    CHECK((b3.image_barriers[0].srcStageMask & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) != 0u, "WAR tracks compute reader");
    CHECK((b3.image_barriers[0].srcStageMask & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT) != 0u, "WAR tracks frag reader");
}

static void test_skipped_producer_undefined_safety(void) {
    RgGraph g = {0};
    rg_begin_frame(&g, 1u);

    // Simulates 2D mode: ShadowMap starts UNDEFINED and ShadowPass is NEVER added;
    // Plane/Scene still declares RG_USE_FRAG_SAMPLED -> graph MUST transition UNDEFINED -> SHADER_READ_ONLY.
    RgResHandle shadow = rg_import_image(&g, "Shadow2D", (VkImage)(uintptr_t)0x2001,
                                         VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u,
                                         VK_IMAGE_LAYOUT_UNDEFINED, nullptr, false);
    RgAccess a0[] = { { shadow, RG_USE_FRAG_SAMPLED } };
    rg_add_pass(&g, "Plane2D", RG_PASS_SCENE, a0, 1u, dummy_pass, nullptr);

    RgBarrierBatch b0 = {0};
    rg_plan_pass_barriers(&g, 0u, &b0);
    CHECK(b0.image_count == 1u, "Skipped producer still triggers safe UNDEFINED -> SHADER_READ_ONLY");
    CHECK(b0.image_barriers[0].oldLayout == VK_IMAGE_LAYOUT_UNDEFINED, "oldLayout UNDEFINED");
    CHECK(b0.image_barriers[0].newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, "newLayout SHADER_READ_ONLY");
    CHECK(b0.image_barriers[0].srcStageMask == VK_PIPELINE_STAGE_2_NONE, "srcStage NONE");
}

static void test_unified_image_layouts(void) {
    RgGraph g = {0};
    rg_begin_frame(&g, 0u);

    RgResHandle img = rg_import_image(&g, "UnifiedHDR", (VkImage)(uintptr_t)0x3001,
                                      VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                                      VK_IMAGE_LAYOUT_GENERAL, nullptr, true);
    RgAccess a0[] = { { img, RG_USE_COLOR_WRITE } };
    RgAccess a1[] = { { img, RG_USE_COMPUTE_SAMPLED } };
    rg_add_pass(&g, "Write", RG_PASS_SCENE, a0, 1u, dummy_pass, nullptr);
    rg_add_pass(&g, "Read",  RG_PASS_POST,  a1, 1u, dummy_pass, nullptr);

    RgBarrierBatch b0 = {0}, b1 = {0};
    rg_plan_pass_barriers(&g, 0u, &b0);
    CHECK(b0.image_count == 0u, "Unified GENERAL already in layout and no prior hazard -> 0 barriers");

    rg_plan_pass_barriers(&g, 1u, &b1);
    CHECK(b1.image_count == 1u, "Unified RAW barrier keeps GENERAL -> GENERAL");
    CHECK(b1.image_barriers[0].oldLayout == VK_IMAGE_LAYOUT_GENERAL, "Unified oldLayout GENERAL");
    CHECK(b1.image_barriers[0].newLayout == VK_IMAGE_LAYOUT_GENERAL, "Unified newLayout GENERAL");
}

static void test_same_stage_distinct_access_visibility_and_war(void) {
    RgGraph g = {0};
    rg_claim_frame(VK_NULL_HANDLE, 1u);
    rg_begin_frame(&g, 3u);
    CHECK(g.frame_slot == 3u, "Quad-buffered slot 3 preserved");

    // 1. Same pipeline stage (COMPUTE_SHADER), distinct access masks added incrementally:
    //    Pass 0 writes unified GENERAL image; Pass 1 reads as SAMPLED; later Pass 2 reads
    //    the same image as STORAGE -> must emit second RAW visibility barrier for STORAGE_READ!
    RgResHandle img = rg_import_image(&g, "ComputeImg", (VkImage)(uintptr_t)0x4001,
                                      VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                                      VK_IMAGE_LAYOUT_GENERAL, nullptr, true);
    RgAccess w0[] = { { img, RG_USE_COMPUTE_WRITE } };
    RgAccess r1[] = { { img, RG_USE_COMPUTE_SAMPLED } };
    rg_add_pass(&g, "WriteImg",  RG_PASS_COMPUTE, w0, 1u, dummy_pass, nullptr);
    rg_add_pass(&g, "SampleImg", RG_PASS_COMPUTE, r1, 1u, dummy_pass, nullptr);

    RgBarrierBatch bw = {0}, br1 = {0}, br_dup = {0}, br2 = {0};
    rg_plan_pass_barriers(&g, 0u, &bw);
    rg_plan_pass_barriers(&g, 1u, &br1);
    CHECK(br1.image_count == 1u &&
          (br1.image_barriers[0].dstAccessMask & VK_ACCESS_2_SHADER_SAMPLED_READ_BIT) != 0u,
          "First compute reader makes write visible to SHADER_SAMPLED_READ");

    // Adding a duplicate SAMPLED reader later must emit 0 barriers (already visible)
    rg_add_pass(&g, "SampleImg2", RG_PASS_COMPUTE, r1, 1u, dummy_pass, nullptr);
    rg_plan_pass_barriers(&g, 2u, &br_dup);
    CHECK(br_dup.image_count == 0u, "Same stage + same access emits 0 redundant barriers");

    // Adding a STORAGE reader later on the SAME COMPUTE stage MUST emit a visibility barrier!
    RgAccess r2[] = { { img, RG_USE_COMPUTE_READ } };
    rg_add_pass(&g, "StorageImg", RG_PASS_COMPUTE, r2, 1u, dummy_pass, nullptr);
    rg_plan_pass_barriers(&g, 3u, &br2);
    CHECK(br2.image_count == 1u &&
          (br2.image_barriers[0].dstAccessMask & VK_ACCESS_2_SHADER_STORAGE_READ_BIT) != 0u,
          "Same stage + new access mask triggers exact visibility barrier");

    // 2. Cross-frame LightTileMask WAW + WAR pattern
    RgResHandle tile = rg_import_buffer(&g, "LightTileMask",
                                        VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE);
    rg_set_prior_access(&g, tile,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
    RgAccess tc[] = { { tile, RG_USE_COMPUTE_WRITE } };
    rg_add_pass(&g, "LightCull", RG_PASS_COMPUTE, tc, 1u, dummy_pass, nullptr);
    RgBarrierBatch btc = {0};
    rg_plan_pass_barriers(&g, 4u, &btc);
    CHECK(btc.has_mem_barrier, "Cross-frame LightTileMask emits WAW+WAR memory barrier");
    CHECK((btc.mem_barrier.srcStageMask & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT) != 0u &&
          (btc.mem_barrier.srcStageMask & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) != 0u,
          "LightTileMask barrier waits for prior fragment readers and compute writer");
    CHECK((btc.mem_barrier.srcAccessMask & VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT) != 0u,
          "LightTileMask barrier flushes prior compute write");
    rg_abort_frame(1u);
}

static void test_v2_usages_local_read_and_layers(void) {
    RgGraph g = {0};
    rg_begin_frame(&g, 0u);

    // 1. Multi-layer array import (e.g. 4-cascade CSM)
    RgResHandle csm = rg_import_image_layers(&g, "CsmArray", (VkImage)(uintptr_t)0x5001,
                                             VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 1u, 4u,
                                             VK_IMAGE_LAYOUT_UNDEFINED, nullptr, false);
    RgAccess ac0[] = { { csm, RG_USE_DEPTH_WRITE } };
    RgAccess ac1[] = { { csm, RG_USE_DEPTH_RW } };
    rg_add_pass(&g, "CsmClear", RG_PASS_SHADOW, ac0, 1u, dummy_pass, nullptr);
    rg_add_pass(&g, "CsmAugment", RG_PASS_SHADOW, ac1, 1u, dummy_pass, nullptr);

    RgBarrierBatch bc0 = {0}, bc1 = {0};
    rg_plan_pass_barriers(&g, 0u, &bc0);
    CHECK(bc0.image_count == 1u, "CSM initial depth write emits 1 barrier");
    CHECK(bc0.image_barriers[0].subresourceRange.baseArrayLayer == 1u &&
          bc0.image_barriers[0].subresourceRange.layerCount == 4u,
          "rg_import_image_layers preserves baseArrayLayer=1 and layerCount=4");

    rg_plan_pass_barriers(&g, 1u, &bc1);
    CHECK(bc1.image_count == 1u, "RG_USE_DEPTH_RW after DEPTH_WRITE emits WAW/RAW barrier");
    CHECK(bc1.image_barriers[0].oldLayout == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
          "RG_USE_DEPTH_RW preserves existing depth layout (never discards to UNDEFINED)");
    CHECK((bc1.image_barriers[0].dstAccessMask & VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT) != 0u &&
          (bc1.image_barriers[0].dstAccessMask & VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT) != 0u,
          "RG_USE_DEPTH_RW covers depth read + write");

    // 2. Vulkan 1.4 Dynamic Rendering Local Read (FB-only sets BY_REGION_BIT; mixed compute clears it)
    RgResHandle gbuf = rg_import_image(&g, "LocalGbuf", (VkImage)(uintptr_t)0x5002,
                                       VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                                       VK_IMAGE_LAYOUT_UNDEFINED, nullptr, false);
    RgResHandle xbuf = rg_import_image(&g, "XferImg", (VkImage)(uintptr_t)0x5003,
                                       VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                                       VK_IMAGE_LAYOUT_UNDEFINED, nullptr, false);
    RgResHandle ind_bda = rg_import_buffer(&g, "IndirectBuf", VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE);

    RgAccess ag0[] = { { gbuf, RG_USE_COLOR_WRITE }, { ind_bda, RG_USE_COMPUTE_WRITE } };
    RgAccess ag1[] = { { gbuf, RG_USE_LOCAL_READ } };
    RgAccess ag2[] = { { gbuf, RG_USE_LOCAL_READ }, { xbuf, RG_USE_TRANSFER_DST }, { ind_bda, RG_USE_INDIRECT_READ } };
    RgAccess ag3[] = { { xbuf, RG_USE_TRANSFER_SRC } };
    rg_add_pass(&g, "GbufWrite",  RG_PASS_SCENE,    ag0, 2u, dummy_pass, nullptr);
    rg_add_pass(&g, "LocalShade", RG_PASS_POST,     ag1, 1u, dummy_pass, nullptr);
    rg_add_pass(&g, "MixedPass",  RG_PASS_TRANSFER, ag2, 3u, dummy_pass, nullptr);
    rg_add_pass(&g, "BlitSrc",    RG_PASS_TRANSFER, ag3, 1u, dummy_pass, nullptr);

    RgBarrierBatch bg0 = {0}, bg1 = {0}, bg2 = {0}, bg3 = {0};
    rg_plan_pass_barriers(&g, 2u, &bg0);
    rg_plan_pass_barriers(&g, 3u, &bg1);
    CHECK(bg1.image_count == 1u, "LocalShade transitions COLOR -> RENDERING_LOCAL_READ");
    CHECK(bg1.image_barriers[0].newLayout == VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ,
          "RG_USE_LOCAL_READ uses VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ");
    CHECK(bg1.image_barriers[0].dstStageMask == VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT &&
          bg1.image_barriers[0].dstAccessMask == VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT,
          "RG_USE_LOCAL_READ targets FRAGMENT_SHADER / INPUT_ATTACHMENT_READ");
    CHECK((bg1.dependency_flags & VK_DEPENDENCY_BY_REGION_BIT) != 0u,
          "Pure framebuffer-space LocalRead barrier sets VK_DEPENDENCY_BY_REGION_BIT");

    rg_plan_pass_barriers(&g, 4u, &bg2);
    CHECK(bg2.dependency_flags == 0u,
          "Batch mixing TRANSFER / DRAW_INDIRECT with FB never sets illegal BY_REGION_BIT");
    CHECK(bg2.image_count == 1u &&
          bg2.image_barriers[0].newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
          "RG_USE_TRANSFER_DST targets TRANSFER_DST_OPTIMAL");
    CHECK(bg2.has_mem_barrier &&
          (bg2.mem_barrier.dstStageMask & VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT) != 0u &&
          (bg2.mem_barrier.dstAccessMask & VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT) != 0u,
          "RG_USE_INDIRECT_READ targets DRAW_INDIRECT / INDIRECT_COMMAND_READ");

    rg_plan_pass_barriers(&g, 5u, &bg3);
    CHECK(bg3.image_count == 1u &&
          bg3.image_barriers[0].oldLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL &&
          bg3.image_barriers[0].newLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
          "RG_USE_TRANSFER_SRC transitions TRANSFER_DST -> TRANSFER_SRC");
}

static void test_v2_stage_exact_mem_barriers_and_wave_coalescing(void) {
    RgGraph g = {0};
    rg_begin_frame(&g, 0u);

    // 1. Stage-exact memory barrier splitting (no cross-stage over-sync)
    RgResHandle buf_a = rg_import_buffer(&g, "CompBuf", VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE);
    RgResHandle buf_b = rg_import_buffer(&g, "XferBuf", VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE);
    RgAccess p0[] = { { buf_a, RG_USE_COMPUTE_WRITE }, { buf_b, RG_USE_TRANSFER_DST } };
    RgAccess p1[] = { { buf_a, RG_USE_INDIRECT_READ }, { buf_b, RG_USE_COMPUTE_READ } };
    rg_add_pass(&g, "Producers", RG_PASS_COMPUTE, p0, 2u, dummy_pass, nullptr);
    rg_add_pass(&g, "Consumers", RG_PASS_COMPUTE, p1, 2u, dummy_pass, nullptr);

    RgBarrierBatch b0 = {0}, b1 = {0};
    rg_plan_pass_barriers(&g, 0u, &b0);
    rg_plan_pass_barriers(&g, 1u, &b1);
    CHECK(b1.has_mem_barrier && b1.mem_count == 2u,
          "Two distinct (srcStage, dstStage) buffer hazards emit 2 stage-exact mem_barriers");
    CHECK(b1.mem_barriers[0].srcStageMask == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT &&
          b1.mem_barriers[0].dstStageMask == VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
          "Slot 0 is exact COMPUTE -> DRAW_INDIRECT");
    CHECK(b1.mem_barriers[1].srcStageMask == VK_PIPELINE_STAGE_2_TRANSFER_BIT &&
          b1.mem_barriers[1].dstStageMask == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
          "Slot 1 is exact TRANSFER -> COMPUTE");

    // 2. Wave barrier hoisting/coalescing across independent passes (e.g. HdrMipFeed + BloomDown)
    RgGraph wg = {0};
    rg_begin_frame(&wg, 0u);
    RgResHandle hdr   = rg_import_image(&wg, "HDR",   (VkImage)(uintptr_t)0x6001,
                                        VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                                        VK_IMAGE_LAYOUT_UNDEFINED, nullptr, false);
    RgResHandle mip   = rg_import_image(&wg, "Mip",   (VkImage)(uintptr_t)0x6002,
                                        VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                                        VK_IMAGE_LAYOUT_UNDEFINED, nullptr, false);
    RgResHandle bloom = rg_import_image(&wg, "Bloom", (VkImage)(uintptr_t)0x6003,
                                        VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                                        VK_IMAGE_LAYOUT_UNDEFINED, nullptr, false);
    RgResHandle swap  = rg_import_image(&wg, "Swap",  (VkImage)(uintptr_t)0x6004,
                                        VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u,
                                        VK_IMAGE_LAYOUT_UNDEFINED, nullptr, false);

    RgAccess w0[] = { { hdr, RG_USE_COLOR_WRITE } };
    RgAccess w1[] = { { hdr, RG_USE_COMPUTE_SAMPLED }, { mip,   RG_USE_COMPUTE_WRITE } };
    RgAccess w2[] = { { hdr, RG_USE_COMPUTE_SAMPLED }, { bloom, RG_USE_COMPUTE_WRITE } };
    RgAccess w3[] = { { mip, RG_USE_FRAG_SAMPLED }, { bloom, RG_USE_FRAG_SAMPLED }, { swap, RG_USE_COLOR_WRITE } };
    RgAccess w5[] = { { swap, RG_USE_FRAG_SAMPLED } };

    rg_add_pass(&wg, "Scene",      RG_PASS_SCENE,   w0, 1u, dummy_pass, nullptr);
    rg_add_pass(&wg, "HdrMipFeed", RG_PASS_POST,    w1, 2u, dummy_pass, nullptr);
    rg_add_pass(&wg, "BloomDown",  RG_PASS_POST,    w2, 2u, dummy_pass, nullptr);
    rg_add_pass(&wg, "Tonemap",    RG_PASS_POST,    w3, 3u, dummy_pass, nullptr);
    rg_add_pass(&wg, "Opaque",     RG_PASS_COMPUTE, nullptr, 0u, dummy_pass, nullptr);
    rg_add_pass(&wg, "PostOpaque", RG_PASS_POST,    w5, 1u, dummy_pass, nullptr);

    RgBarrierBatch wb = {0};
    uint32_t len0 = rg_plan_wave_barriers(&wg, 0u, &wb);
    CHECK(len0 == 1u, "Wave 0 stops before RAW consumer HdrMipFeed");

    uint32_t len1 = rg_plan_wave_barriers(&wg, 1u, &wb);
    CHECK(len1 == 2u, "Wave 1 coalesces independent HdrMipFeed + BloomDown into single wave");
    // 1 barrier for HDR (RAW COLOR->COMPUTE, RAR shared!) + 1 for Mip + 1 for Bloom = 3 total!
    CHECK(wb.image_count == 3u, "Coalesced wave emits 3 image barriers in 1 vkCmdPipelineBarrier2");

    uint32_t len3 = rg_plan_wave_barriers(&wg, 3u, &wb);
    CHECK(len3 == 1u, "Wave 3 stops before opaque pass (access_count == 0)");
    CHECK(wb.image_count == 3u, "Tonemap transitions Mip + Bloom + Swap in one batch");

    uint32_t len4 = rg_plan_wave_barriers(&wg, 4u, &wb);
    CHECK(len4 == 1u, "Opaque pass executes in its own wave (never hoists past)");

    uint32_t len5 = rg_plan_wave_barriers(&wg, 5u, &wb);
    CHECK(len5 == 1u && wb.image_count == 1u, "Post-opaque pass still transitions Swap cleanly");
}

int main(void) {
    test_shadow_rar_merge_and_war();
    test_skipped_producer_undefined_safety();
    test_unified_image_layouts();
    test_same_stage_distinct_access_visibility_and_war();
    test_v2_usages_local_read_and_layers();
    test_v2_stage_exact_mem_barriers_and_wave_coalescing();

    if (s_failures != 0) {
        fprintf(stderr, "[test_graph] %d check(s) failed!\n", s_failures);
        return 1;
    }
    printf("test_graph: all checks passed\n");
    return 0;
}
