#ifndef FLUID_FLIP_RENDERER_H
#define FLUID_FLIP_RENDERER_H

#include "fluid_flip.h"
#include "gold/gold_app_cam3d.h"
#include "gold/gold_app_ui.h"
#include "gpu/pbf_sim.h"
#include "vulkan/core.h"

typedef struct FluidRenderer {
    VkPipelineLayout part_layout;
    VkPipelineLayout tank_layout;
    VulkanGfxLive    part_pipe;
    VulkanGfxLive    tank_opaque_pipe;
    VulkanGfxLive    tank_glass_pipe;
    GoldUiContext    ui;
    GoldOrbitCam     cam;
    VkFormat         armed_color_fmt;
    bool             ready;
} FluidRenderer;

[[nodiscard]] int  fluid_renderer_init(VulkanContext *vk, FluidRenderer *r);
void               fluid_renderer_shutdown(VulkanContext *vk, FluidRenderer *r);
void               fluid_renderer_draw(VulkanContext *vk, VkCommandBuffer cmd,
                                       FluidRenderer *r, const PbfSim *sim,
                                       FluidVisMode vis_mode,
                                       uint32_t width, uint32_t height,
                                       float fps_ema);

#endif /* FLUID_FLIP_RENDERER_H */
