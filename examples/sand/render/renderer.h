#ifndef SAND_RENDERER_H
#define SAND_RENDERER_H

#include "sand.h"
#include "gpu/sand_gen.h"
#include "vulkan/types.h"

[[nodiscard]] int sand_renderer_init(VulkanContext *vk);
void              sand_renderer_shutdown(VulkanContext *vk);
void              sand_renderer_draw(VulkanContext *vk, VkCommandBuffer cmd,
                                     uint32_t width, uint32_t height,
                                     const SandGpuGen *gen,
                                     const SandAppConfig *cfg,
                                     const SandCamera *cam,
                                     float clock_s);

#endif /* SAND_RENDERER_H */
