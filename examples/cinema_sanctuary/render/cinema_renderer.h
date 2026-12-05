#ifndef CINEMA_SANCTUARY_RENDERER_H
#define CINEMA_SANCTUARY_RENDERER_H

#include "cinema_sanctuary.h"
#include "gold/gold_app_ui.h"
#include "gold/gold_gpu_driven.h"
#include "scene/sanctuary_geo.h"
#include "vulkan/bda.h"
#include "vulkan/core.h"
#include "vulkan/pipe.h"

enum : uint32_t {
    CINEMA_SHADOW_DIM  = 1536u,
    CINEMA_BLOOM_MIPS  = 5u,
};

typedef struct CinemaImg {
    VkImage        image;
    VkDeviceMemory memory;
    VkImageView    view;
    VkFormat       format;
    uint32_t       width;
    uint32_t       height;
    VkImageLayout  layout;
} CinemaImg;

typedef struct CinemaRenderer {
    // Persistent static geometry BDA buffers + 4-slot UBO ring
    DaBuffer ubo_ring;
    DaBuffer arch_buf;
    DaBuffer flora_vbuf;
    DaBuffer flora_ibuf;
    DaBuffer water_buf;
    DaBuffer mote_buf;
    uint32_t arch_vert_count;
    uint32_t water_vert_count;
    uint32_t mote_count;
    uint32_t flora_inst_count;
    uint32_t flora_vert_count;

    // 100% GPU-Driven Rendering (Two-Phase Hi-Z + Wave16 Compaction + vkCmdDrawIndirectCount)
    GoldGpuDriven gpu_driven;

    // Samplers & Push-Descriptor Layouts
    VkSampler             samp_linear;
    VkSampler             samp_nearest;
    VkDescriptorSetLayout dsl_1samp;
    VkDescriptorSetLayout dsl_1to1;
    VkDescriptorSetLayout dsl_2to1;
    VkDescriptorSetLayout dsl_post4;

    // Pipeline Layouts
    VkPipelineLayout pl_shadow;
    VkPipelineLayout pl_arch;
    VkPipelineLayout pl_flora;
    VkPipelineLayout pl_water;
    VkPipelineLayout pl_motes;
    VkPipelineLayout pl_vol_rays;
    VkPipelineLayout pl_vol_blur;
    VkPipelineLayout pl_dof_coc;
    VkPipelineLayout pl_dof_bokeh;
    VkPipelineLayout pl_bloom_down;
    VkPipelineLayout pl_bloom_up;
    VkPipelineLayout pl_post;

    // Graphics & Compute Pipelines
    VulkanGfxLive gfx_shadow;
    VulkanGfxLive gfx_arch;
    VulkanGfxLive gfx_flora;
    VulkanGfxLive gfx_water;
    VulkanGfxLive gfx_motes;
    VulkanGfxLive gfx_post;
    VkFormat      armed_swap_fmt;

    VkPipeline comp_vol_rays;
    VkPipeline comp_vol_blur;
    VkPipeline comp_dof_coc;
    VkPipeline comp_dof_bokeh;
    VkPipeline comp_bloom_down;
    VkPipeline comp_bloom_up;

    // Offscreen HDR / Depth / Shadow / Volumetric / DoF / Bloom Images
    CinemaImg shadow_img;
    CinemaImg hdr_img;
    CinemaImg depth_img;
    CinemaImg vol_a;
    CinemaImg vol_b;
    CinemaImg dof_coc_img;
    CinemaImg dof_bokeh_img;
    CinemaImg bloom_down[CINEMA_BLOOM_MIPS];
    CinemaImg bloom_up[CINEMA_BLOOM_MIPS - 1u];

    uint32_t  target_w;
    uint32_t  target_h;
    uint32_t  frame_idx;
    bool      frame_ready;
    uint64_t  last_ubo_bda;

    GoldUiContext ui;
    bool      ready;
} CinemaRenderer;

[[nodiscard]] int  cinema_renderer_init(VulkanContext *vk, CinemaRenderer *r, const SanctuaryGeometry *geo);
void               cinema_renderer_shutdown(VulkanContext *vk, CinemaRenderer *r);

// Runs offscreen passes (Shadow, HDR 3D Scene + Water + Flora + Motes, Raymarched Volumetrics, Bokeh DoF, Bloom)
void               cinema_renderer_render_hdr(VulkanContext *vk, VkCommandBuffer cmd,
                                              CinemaRenderer *r,
                                              const float cam_eye[3], const float cam_target[3],
                                              float fov_deg, float time_s,
                                              const CinemaSettings *cfg,
                                              uint32_t width, uint32_t height);

// Composites final Tonemapped Cinema Image + optional Gold UI HUD into swapchain render pass
void               cinema_renderer_composite(VulkanContext *vk, VkCommandBuffer cmd,
                                             CinemaRenderer *r,
                                             VkFormat swap_fmt,
                                             const CinemaSettings *cfg,
                                             uint32_t width, uint32_t height,
                                             float time_s, float fps_ema, float gpu_ms);

#endif /* CINEMA_SANCTUARY_RENDERER_H */
