#ifndef RVE_RENDERER_H
#define RVE_RENDERER_H

#include "concrete_rve.h"
#include "sim/rve_gpu.h"
#include "vulkan/types.h"
#include <stdint.h>

[[nodiscard]] int rve_renderer_init(VulkanContext *vk);
void rve_renderer_shutdown(VulkanContext *vk);
void rve_renderer_draw(VulkanContext *vk, VkCommandBuffer cmd,
                       uint32_t width, uint32_t height,
                       const RveGpuSim *sim,
                       const RveConfig *cfg,
                       const RveCamera *cam,
                       float clock_s);

#endif /* RVE_RENDERER_H */
