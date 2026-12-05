#ifndef ENGINE_GOLD_APP_CAM3D_H
#define ENGINE_GOLD_APP_CAM3D_H

#include "vulkan/bda.h"
#include "vulkan/core.h"
#include "vulkan/pipe.h"
#include <stdint.h>

// ============================================================================
// Unified 3D App Gold Infrastructure:
//   - GoldOrbitCam     : Safe orbit camera with zero-guard basis + true projective w=vz
//   - GoldDepthRing    : 4-slot Reverse-Z D32_SFLOAT depth target pool
//   - GoldPrefixSumGpu : Multi-block Wave16/32 hierarchical GPU exclusive prefix sum
//   - GoldComputeUtil  : Sync2 compute barrier & Vulkan 1.4 push-constant layout helper
// ============================================================================

typedef struct GoldOrbitCam {
    float target[3];
    float yaw;
    float pitch;
    float dist;
    float fov_deg;
    float near_z;
    // Computed orthonormal basis
    float eye[3];
    float right[3];
    float up[3];
    float fwd[3];
    float focal_len;
} GoldOrbitCam;

void gold_orbit_cam_update(GoldOrbitCam *c);
void gold_orbit_cam_drag(GoldOrbitCam *c, float dx_px, float dy_px);
void gold_orbit_cam_zoom(GoldOrbitCam *c, float wheel_delta, float min_dist, float max_dist);

// 4-slot Reverse-Z D32_SFLOAT depth target ring (consolidates 5 duplicated DepthSlot arrays).
typedef struct GoldDepthSlot {
    VkImage        image;
    VkDeviceMemory memory;
    VkImageView    view;
    uint32_t       w;
    uint32_t       h;
} GoldDepthSlot;

typedef struct GoldDepthRing {
    GoldDepthSlot slots[4];
} GoldDepthRing;

[[nodiscard]] VkImageView gold_depth_ring_acquire(VulkanContext *vk, GoldDepthRing *ring,
                                                  uint32_t slot_idx, uint32_t w, uint32_t h);
void                      gold_depth_ring_shutdown(VulkanContext *vk, GoldDepthRing *ring);

// Hardware-aware multi-block hierarchical GPU exclusive prefix sum (scales to 16M elements).
typedef struct GoldPrefixSumGpu {
    VkPipelineLayout layout;
    VkPipeline       pipe;
    DaBuffer         block_sums;
    uint32_t         max_blocks;
    bool             ready;
} GoldPrefixSumGpu;

[[nodiscard]] int gold_prefix_sum_init(VulkanContext *vk, GoldPrefixSumGpu *ps, uint32_t max_elements);
void              gold_prefix_sum_shutdown(VulkanContext *vk, GoldPrefixSumGpu *ps);

// Records 1-pass (count <= 256) or 3-pass multi-block exclusive prefix sum with Sync2 barriers.
void gold_prefix_sum_record(const VulkanContext *vk, VkCommandBuffer cmd,
                            const GoldPrefixSumGpu *ps,
                            VkDeviceAddress counts_bda,
                            VkDeviceAddress offsets_bda,
                            uint32_t count,
                            uint32_t init_offset,
                            bool clear_counts);

// Reusable Vulkan 1.4 Sync2 compute-to-compute memory barrier.
void gold_cmd_compute_barrier(VkCommandBuffer cmd);

#endif /* ENGINE_GOLD_APP_CAM3D_H */
