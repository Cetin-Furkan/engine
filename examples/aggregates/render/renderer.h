#ifndef AGG_RENDERER_H
#define AGG_RENDERER_H

#include "aggregates.h"
#include "gpu/agg_gen.h"
#include "vulkan/types.h"

[[nodiscard]] int agg_renderer_init(VulkanContext *vk);
void              agg_renderer_shutdown(VulkanContext *vk);
void              agg_renderer_draw(VulkanContext *vk, VkCommandBuffer cmd,
                                    uint32_t width, uint32_t height,
                                    const AggGpuGen *gen,
                                    const AggAppConfig *cfg,
                                    const AggCamera *cam,
                                    float clock_s);

#endif /* AGG_RENDERER_H */
