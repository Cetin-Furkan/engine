#ifndef ENGINE_GOLD_GPU_DRIVEN_H
#define ENGINE_GOLD_GPU_DRIVEN_H

#include "vulkan/bda.h"
#include "vulkan/core.h"
#include "vulkan/pipe.h"
#include <stdbool.h>
#include <stdint.h>

// ============================================================================
// Engine v0.4.0+ Reusable Gold Module: 100% GPU-Driven Rendering & Two-Phase
// Reverse-Z Hi-Z Occlusion Culling (vkCmdDrawIndirectCount + Wave16 SLM
// Compaction + Dual-LOD Selection + vkCmdDispatchIndirect Disocclusion Rescue).
//
// Zero CPU draw loops! Hardware-aware across Iris Xe (Wave16 full-subgroups,
// TrueUMA) and portable Vulkan 1.4 GPUs (HW_TARGET=generic).
// ============================================================================

enum : uint32_t {
    GOLD_GD_MAX_BUCKETS   = 64u,  // Up to 32 meshes x 2 LODs per GPU-driven pass
    GOLD_GD_MAX_HIZ_MIPS  = 12u,  // Up to 4096x4096 half-res pyramid
    GOLD_GD_RING_SLOTS    = 4u,   // Timeline-guarded zero-stall UBO & stats ring
};

// Compact 32-byte per-instance GPU culling bounds (2 instances per 64B cache line).
// Tight cylindrical/vertical AABB (center +/- (half_xz, half_y, half_xz)) gives exact
// Reverse-Z Hi-Z occlusion & screen-space pixel coverage without oversized sphere inflation!
typedef struct GoldCullInstance {
    alignas(16) float center_half_y[4]; // xyz = world AABB center, w = vertical half-height
    uint32_t          mesh_id;          // mesh/species index -> buckets [2*mesh_id, 2*mesh_id+1]
    float             half_xz;          // horizontal half-extent (incl. sway)
    float             lod_bias;         // scales LOD0 threshold (>1 keeps high-detail further)
    uint32_t          flags;            // bits 0..7 = min_px*4, bit 8 = hero (no subpx/fade), bit 9 = micro-turf density fade
} GoldCullInstance;

static_assert(sizeof(GoldCullInstance) == 32u, "GoldCullInstance ABI must match Slang");

// Per-(mesh, lod) static indirect draw bucket (16 bytes)
typedef struct GoldMeshLodBucket {
    uint32_t first_vertex;   // vertex offset inside global vertex BDA buffer
    uint32_t vertex_count;   // vertex count per instance for this (mesh, lod)
    uint32_t first_instance; // disjoint slice base in visible_ids[]
    uint32_t capacity;       // max instances this bucket can hold
} GoldMeshLodBucket;

static_assert(sizeof(GoldMeshLodBucket) == 16u, "GoldMeshLodBucket ABI must match Slang");

typedef struct GoldHizMipInfo {
    uint32_t width;
    uint32_t height;
    uint32_t offset_floats;
    uint32_t pad;
} GoldHizMipInfo;

static_assert(sizeof(GoldHizMipInfo) == 16u, "GoldHizMipInfo ABI");

typedef struct GoldHizHeader {
    uint32_t       full_width;
    uint32_t       full_height;
    uint32_t       mip_count;
    uint32_t       valid;
    GoldHizMipInfo mips[GOLD_GD_MAX_HIZ_MIPS];
    uint32_t       pad[12];
} GoldHizHeader;

static_assert(sizeof(GoldHizHeader) == 256u, "GoldHizHeader ABI must be 256 bytes");

typedef struct GoldCullUbo {
    alignas(16) float view_proj[16];      // Current frame row-major Reverse-Z VP
    float             prev_view_proj[16]; // Previous frame row-major Reverse-Z VP
    float             planes[6][4];       // 6 normalized world frustum planes (L,R,B,T,Near,Far)
    float             cam_pos_near[4];    // xyz = camera world pos, w = near_z
    float             screen_lod[4];      // x = fb_w, y = fb_h, z = lod0_dist, w = hiz_eps
} GoldCullUbo;

static_assert(sizeof(GoldCullUbo) == 256u, "GoldCullUbo ABI must be 256 bytes");

// Live GPU-written zero-stall telemetry counters (64 bytes)
typedef struct GoldGpuDrivenStats {
    uint32_t total_instances;
    uint32_t p1_visible;
    uint32_t p2_visible;
    uint32_t frustum_culled;
    uint32_t arch_hiz_culled;
    uint32_t prev_hiz_culled;
    uint32_t subpixel_culled;
    uint32_t lod0_visible;
    uint32_t lod1_visible;
    uint32_t p1_draw_calls;
    uint32_t p2_draw_calls;
    uint32_t disoccl_candidates;
    uint32_t pad[4];
} GoldGpuDrivenStats;

static_assert(sizeof(GoldGpuDrivenStats) == 64u, "GoldGpuDrivenStats ABI must be 64 bytes");

typedef struct GoldGpuDriven {
    // Compute pipelines & layouts
    VkDescriptorSetLayout dsl_hiz;
    VkPipelineLayout      pl_hiz;
    VkPipelineLayout      pl_cull;
    VkPipelineLayout      pl_emit;
    VkPipeline            pipe_hiz;
    VkPipeline            pipe_cull;
    VkPipeline            pipe_emit;

    // GPU BDA buffers
    DaBuffer cull_inst_buf;   // [max_instances] GoldCullInstance
    DaBuffer bucket_buf;      // [GOLD_GD_MAX_BUCKETS] GoldMeshLodBucket
    DaBuffer vis_ids_p1;      // [vis_capacity] uint32_t compacted visible IDs (Phase 1)
    DaBuffer vis_ids_p2;      // [vis_capacity] uint32_t compacted visible IDs (Phase 2)
    DaBuffer disoccl_ids;     // [max_instances] uint32_t prev-Hi-Z occluded candidates
    DaBuffer work_buf;        // bucket_cnt_p1[64], bucket_cnt_p2[64], cmds_p1[64], cmds_p2[64], counts[4], dispatch_p2[4]
    DaBuffer ubo_ring;        // 4 x GoldCullUbo (host-visible coherent)
    DaBuffer stats_ring;      // 4 x GoldGpuDrivenStats (host-visible coherent)
    DaBuffer hiz_buf[2];      // Ping-pong flat BDA Hi-Z pyramids (Header 256B + float[])

    uint32_t max_instances;
    uint32_t instance_count;
    uint32_t bucket_count;
    uint32_t vis_capacity;
    uint32_t hiz_w;
    uint32_t hiz_h;
    uint32_t hiz_mip_count;
    uint32_t hiz_cur_idx;     // 0 or 1
    uint32_t frame_idx;
    bool     has_prev_frame;
    float    prev_vp[16];
    GoldHizHeader hiz_hdr;
    bool     ready;
} GoldGpuDriven;

// Pure CPU helper (also unit-testable without a Vulkan device):
// Extract 6 normalized world-space frustum planes from row-major Reverse-Z VP.
void gold_gd_extract_frustum_planes(const float vp[16], float out_planes[6][4]);

// Pure CPU helper: compute Hi-Z mip dimensions & flat float offsets for framebuffer (w, h).
uint32_t gold_gd_compute_hiz_layout(uint32_t full_w, uint32_t full_h, GoldHizHeader *out_hdr);

// Lifecycle
[[nodiscard]] int  gold_gpu_driven_init(VulkanContext *vk, GoldGpuDriven *gd,
                                        uint32_t max_instances, uint32_t bucket_count);
void               gold_gpu_driven_shutdown(VulkanContext *vk, GoldGpuDriven *gd);

// Upload static/dynamic culling descriptors & (mesh, lod) indirect buckets
[[nodiscard]] int  gold_gpu_driven_upload_scene(VulkanContext *vk, GoldGpuDriven *gd,
                                                const GoldCullInstance *instances, uint32_t inst_count,
                                                const GoldMeshLodBucket *buckets, uint32_t bucket_count);

// Ensure ping-pong Hi-Z buffers match framebuffer dimensions (resizes lazily on window resize)
[[nodiscard]] int  gold_gpu_driven_ensure_hiz(VulkanContext *vk, GoldGpuDriven *gd,
                                              uint32_t fb_w, uint32_t fb_h);

// Invalidate temporal Hi-Z (call on camera teleport/reset or resize)
void               gold_gpu_driven_invalidate_history(GoldGpuDriven *gd);

// Frame step 1: Build Reverse-Z Min-Depth Hi-Z pyramid from depth_view (must be SHADER_READ_ONLY_OPTIMAL)
void               gold_gpu_driven_build_hiz(VulkanContext *vk, VkCommandBuffer cmd,
                                             GoldGpuDriven *gd, VkImageView depth_view);

// Frame step 2: Phase 1 GPU Frustum + Arch-Hi-Z + Prev-Hi-Z + Subpixel + LOD Cull & Indirect Emit
void               gold_gpu_driven_cull_phase1(VulkanContext *vk, VkCommandBuffer cmd,
                                               GoldGpuDriven *gd,
                                               const float view_proj[16],
                                               const float cam_pos[3],
                                               float near_z,
                                               float lod0_dist,
                                               bool enable_hiz);

// Frame step 3: Issue 1x vkCmdDrawIndirectCount for ALL Phase 1 visible buckets (zero CPU loops!)
void               gold_gpu_driven_draw_phase1(const VulkanContext *vk, VkCommandBuffer cmd,
                                               const GoldGpuDriven *gd);

// Frame step 4: Rebuild exact current-frame Hi-Z (Arch + Phase 1) and run Phase 2 Disocclusion Rescue
void               gold_gpu_driven_cull_phase2(VulkanContext *vk, VkCommandBuffer cmd,
                                               GoldGpuDriven *gd,
                                               VkImageView depth_view,
                                               bool enable_hiz);

// Frame step 5: Issue 1x vkCmdDrawIndirectCount for Phase 2 rescued disoccluded buckets
void               gold_gpu_driven_draw_phase2(const VulkanContext *vk, VkCommandBuffer cmd,
                                               const GoldGpuDriven *gd);

// Frame step 6: Flip ping-pong Hi-Z & advance ring slot for Frame N+1
void               gold_gpu_driven_end_frame(GoldGpuDriven *gd, const float view_proj[16]);

// BDA addresses of Phase 1 / Phase 2 compacted visible instance ID arrays for vertex shaders
VkDeviceAddress    gold_gpu_driven_vis_ids_p1_bda(const GoldGpuDriven *gd);
VkDeviceAddress    gold_gpu_driven_vis_ids_p2_bda(const GoldGpuDriven *gd);

// Zero-stall readback of previous retired frame's GPU culling telemetry
void               gold_gpu_driven_read_stats(const GoldGpuDriven *gd, GoldGpuDrivenStats *out);

#endif /* ENGINE_GOLD_GPU_DRIVEN_H */
