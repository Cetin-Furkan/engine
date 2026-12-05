#ifndef ENGINE_GOLD_APP_UI_H
#define ENGINE_GOLD_APP_UI_H

#include "gold/gold_app_font.h"
#include "vulkan/pipe.h"

// Unified Vulkan 1.4 2D SDF panel + 4-tap SSAA BDA text batcher.
// Consolidates UI/text pipelines, transient BDA uploads, and vkCmdPushConstants2.

typedef struct GoldUiRect {
    float rect_px[4]; // x0, y0, w, h
    float fill[4];    // sRGB rgba
    float border[4];  // sRGB rgba
    float params[4];  // radius_px, border_px, shadow_px, flags
} GoldUiRect;

static_assert(sizeof(GoldUiRect) == 64u, "GoldUiRect must be 64 bytes");

enum : uint32_t {
    GOLD_UI_MAX_RECTS  = 256u,
    GOLD_UI_MAX_GLYPHS = 4096u,
};

typedef struct GoldUiContext {
    VkPipelineLayout ui_layout;
    VkPipelineLayout text_layout;
    VulkanGfxLive    ui_pipe;
    VulkanGfxLive    text_pipe;
    GoldFont         font;
    VkFormat         armed_format;
    VkFormat         armed_depth_format;
    GoldUiRect       rects[GOLD_UI_MAX_RECTS];
    uint32_t         rect_count;
    GoldGlyphInst    glyphs[GOLD_UI_MAX_GLYPHS];
    uint32_t         glyph_count;
    bool             ready;
} GoldUiContext;

[[nodiscard]] int gold_ui_init(VulkanContext *vk, GoldUiContext *ui);
void              gold_ui_shutdown(VulkanContext *vk, GoldUiContext *ui);

void gold_ui_begin(GoldUiContext *ui);

void gold_ui_rect(GoldUiContext *ui,
                  float x, float y, float w, float h,
                  const float fill[4], const float border[4],
                  float radius_px, float border_px, float shadow_px);

void gold_ui_text(GoldUiContext *ui, const char *text,
                  float x, float y_baseline, float px_size,
                  GoldTextAlign align, const float rgba[4]);

void gold_ui_flush(VulkanContext *vk, VkCommandBuffer cmd, GoldUiContext *ui,
                   VkFormat color_fmt, VkFormat depth_fmt,
                   uint32_t fb_w, uint32_t fb_h, float time_s);

#endif /* ENGINE_GOLD_APP_UI_H */
