#ifndef GRANBOX_RENDER_RENDERER_H
#define GRANBOX_RENDER_RENDERER_H

#include "granbox.h"
#include "gpu/box_sim.h"
#include "vulkan/types.h"

int  gran_renderer_init(VulkanContext *vk);
void gran_renderer_shutdown(VulkanContext *vk);
void gran_renderer_draw(VulkanContext *vk, VkCommandBuffer cmd,
                        uint32_t width, uint32_t height,
                        const GranGpuSim *sim,
                        const GranConfig *cfg,
                        const GranCamera *cam,
                        float clock_s);

#endif /* GRANBOX_RENDER_RENDERER_H */
