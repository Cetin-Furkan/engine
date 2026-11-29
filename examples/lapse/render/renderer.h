#ifndef LAPSE_RENDERER_H
#define LAPSE_RENDERER_H

#include "lapse.h"
#include "vulkan/core.h"
#include <stdint.h>

typedef struct LapseRect {
    float x, y, w, h;
} LapseRect;

typedef struct LapseLayout {
    float     fb_w, fb_h;
    float     card_cx, card_cy;
    float     card_hw, card_hh;
    LapseRect btn_left;
    LapseRect btn_right;
    LapseRect btn_action; // Start Expedition (Title) or Play Again (Ending)
} LapseLayout;

[[nodiscard]] int  lapse_renderer_init(VulkanContext *vk);
void               lapse_renderer_shutdown(VulkanContext *vk);
void               lapse_renderer_draw(VulkanContext *vk, VkCommandBuffer cmd,
                                       uint32_t width, uint32_t height,
                                       const LapseGame *g);

LapseLayout lapse_layout_compute(uint32_t width, uint32_t height);
bool        lapse_rect_contains(LapseRect r, float px, float py);

#endif /* LAPSE_RENDERER_H */
