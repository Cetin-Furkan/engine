#ifndef CONCRETE_RENDERER_H
#define CONCRETE_RENDERER_H

#include "concrete.h"
#include "sim/gpu_sim.h"
#include "vulkan/core.h"
#include <stdint.h>

typedef struct ConcreteCamera {
    float yaw;
    float pitch;
    float dist;
    float target[3];
} ConcreteCamera;

[[nodiscard]] int concrete_renderer_init(VulkanContext *vk);
void              concrete_renderer_shutdown(VulkanContext *vk);
void              concrete_renderer_draw(VulkanContext *vk, VkCommandBuffer cmd,
                                         uint32_t width, uint32_t height,
                                         const ConcreteGpuSim *sim,
                                         const ConcreteConfig *cfg,
                                         const ConcreteCamera *cam,
                                         float clock_s);

#endif /* CONCRETE_RENDERER_H */
