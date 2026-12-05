#include "gold/gold_app_ui.h"

#include <string.h>

static const uint8_t k_gold_ui_vert_spv[] = {
#embed "gold_ui.vert.spv"
};
static const uint8_t k_gold_ui_frag_spv[] = {
#embed "gold_ui.frag.spv"
};
static const uint8_t k_gold_text_vert_spv[] = {
#embed "gold_text.vert.spv"
};
static const uint8_t k_gold_text_frag_spv[] = {
#embed "gold_text.frag.spv"
};

typedef struct GoldUiPush {
    uint64_t rects_bda;
    float    fb_w;
    float    fb_h;
    uint32_t rect_count;
    float    time_s;
} GoldUiPush;

typedef struct GoldTextPush {
    uint64_t glyphs_bda;
    uint64_t atlas_bda;
    float    fb_w;
    float    fb_h;
    uint32_t atlas_dim;
    uint32_t glyph_count;
} GoldTextPush;

static VkPipelineLayout make_push_layout(VulkanContext *vk, VkShaderStageFlags stages, uint32_t bytes) {
    const VkPushConstantRange pcr = {
        .stageFlags = stages,
        .offset     = 0u,
        .size       = bytes,
    };
    const VkPipelineLayoutCreateInfo info = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1u,
        .pPushConstantRanges    = &pcr,
    };
    VkPipelineLayout layout = VK_NULL_HANDLE;
    if (vkCreatePipelineLayout(vk->device, &info, nullptr, &layout) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return layout;
}

static void arm_pipes(VulkanContext *vk, GoldUiContext *ui, VkFormat fmt, VkFormat depth_fmt) {
    if (ui->armed_format == fmt && ui->armed_depth_format == depth_fmt &&
        ui->ui_pipe.armed && ui->text_pipe.armed) {
        return;
    }
    vulkan_gfx_disarm(vk, &ui->ui_pipe);
    vulkan_gfx_disarm(vk, &ui->text_pipe);

    const VulkanGfxPipe ui_desc = {
        .vert          = k_gold_ui_vert_spv,
        .vert_bytes    = sizeof(k_gold_ui_vert_spv),
        .frag          = k_gold_ui_frag_spv,
        .frag_bytes    = sizeof(k_gold_ui_frag_spv),
        .layout        = ui->ui_layout,
        .color_format  = fmt,
        .depth_format  = depth_fmt,
        .samples       = VK_SAMPLE_COUNT_1_BIT,
        .cull          = VK_CULL_MODE_NONE,
        .depth_test    = VK_FALSE,
        .depth_write   = VK_FALSE,
        .depth_compare = VK_COMPARE_OP_ALWAYS,
        .blend         = VK_TRUE,
    };
    vulkan_gfx_arm(&ui->ui_pipe, &ui_desc, fmt, nullptr);

    const VulkanGfxPipe text_desc = {
        .vert          = k_gold_text_vert_spv,
        .vert_bytes    = sizeof(k_gold_text_vert_spv),
        .frag          = k_gold_text_frag_spv,
        .frag_bytes    = sizeof(k_gold_text_frag_spv),
        .layout        = ui->text_layout,
        .color_format  = fmt,
        .depth_format  = depth_fmt,
        .samples       = VK_SAMPLE_COUNT_1_BIT,
        .cull          = VK_CULL_MODE_NONE,
        .depth_test    = VK_FALSE,
        .depth_write   = VK_FALSE,
        .depth_compare = VK_COMPARE_OP_ALWAYS,
        .blend         = VK_TRUE,
    };
    vulkan_gfx_arm(&ui->text_pipe, &text_desc, fmt, nullptr);
    ui->armed_format       = fmt;
    ui->armed_depth_format = depth_fmt;
}

int gold_ui_init(VulkanContext *vk, GoldUiContext *ui) {
    if (vk == nullptr || ui == nullptr) {
        return -1;
    }
    *ui = (GoldUiContext){0};
    if (gold_font_init(vk, &ui->font) != 0) {
        return -1;
    }
    ui->ui_layout   = make_push_layout(vk, VK_SHADER_STAGE_VERTEX_BIT, sizeof(GoldUiPush));
    ui->text_layout = make_push_layout(vk, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                       sizeof(GoldTextPush));
    if (ui->ui_layout == VK_NULL_HANDLE || ui->text_layout == VK_NULL_HANDLE) {
        gold_ui_shutdown(vk, ui);
        return -1;
    }
    ui->ready = true;
    return 0;
}

void gold_ui_shutdown(VulkanContext *vk, GoldUiContext *ui) {
    if (ui == nullptr) {
        return;
    }
    if (vk != nullptr) {
        vulkan_gfx_disarm(vk, &ui->ui_pipe);
        vulkan_gfx_disarm(vk, &ui->text_pipe);
        if (ui->ui_layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(vk->device, ui->ui_layout, nullptr);
        }
        if (ui->text_layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(vk->device, ui->text_layout, nullptr);
        }
        gold_font_shutdown(vk, &ui->font);
    }
    *ui = (GoldUiContext){0};
}

void gold_ui_begin(GoldUiContext *ui) {
    if (ui == nullptr) {
        return;
    }
    ui->rect_count  = 0u;
    ui->glyph_count = 0u;
}

void gold_ui_rect(GoldUiContext *ui,
                  float x, float y, float w, float h,
                  const float fill[4], const float border[4],
                  float radius_px, float border_px, float shadow_px) {
    if (ui == nullptr || ui->rect_count >= GOLD_UI_MAX_RECTS) {
        return;
    }
    GoldUiRect *r = &ui->rects[ui->rect_count++];
    r->rect_px[0] = x;
    r->rect_px[1] = y;
    r->rect_px[2] = w;
    r->rect_px[3] = h;
    memcpy(r->fill, fill, sizeof r->fill);
    if (border != nullptr) {
        memcpy(r->border, border, sizeof r->border);
    } else {
        memset(r->border, 0, sizeof r->border);
    }
    r->params[0] = radius_px;
    r->params[1] = border_px;
    r->params[2] = shadow_px;
    r->params[3] = 0.0f;
}

void gold_ui_text(GoldUiContext *ui, const char *text,
                  float x, float y_baseline, float px_size,
                  GoldTextAlign align, const float rgba[4]) {
    if (ui == nullptr || !ui->ready) {
        return;
    }
    gold_font_push_line(&ui->font, ui->glyphs, &ui->glyph_count, GOLD_UI_MAX_GLYPHS,
                        text, x, y_baseline, px_size, align, rgba, 0.0f, 0.0f, 0.0f);
}

void gold_ui_flush(VulkanContext *vk, VkCommandBuffer cmd, GoldUiContext *ui,
                   VkFormat color_fmt, VkFormat depth_fmt,
                   uint32_t fb_w, uint32_t fb_h, float time_s) {
    if (vk == nullptr || ui == nullptr || !ui->ready || fb_w == 0u || fb_h == 0u) {
        return;
    }
    arm_pipes(vk, ui, color_fmt, depth_fmt);

    if (ui->rect_count > 0u) {
        const VkDeviceSize bytes = (VkDeviceSize)ui->rect_count * sizeof(GoldUiRect);
        const BdaSlice sl = bda_alloc_transient(vk, bytes, 16u);
        if (sl.cpu != nullptr && vulkan_gfx_bind(vk, cmd, &ui->ui_pipe)) {
            memcpy(sl.cpu, ui->rects, (size_t)bytes);
            const GoldUiPush pc = {
                .rects_bda  = sl.gpu,
                .fb_w       = (float)fb_w,
                .fb_h       = (float)fb_h,
                .rect_count = ui->rect_count,
                .time_s     = time_s,
            };
            vulkan_cmd_push(cmd, ui->ui_layout, VK_SHADER_STAGE_VERTEX_BIT,
                            sizeof pc, &pc);
            vkCmdDraw(cmd, 6u, ui->rect_count, 0u, 0u);
        }
    }

    if (ui->glyph_count > 0u) {
        const VkDeviceSize bytes = (VkDeviceSize)ui->glyph_count * sizeof(GoldGlyphInst);
        const BdaSlice sl = bda_alloc_transient(vk, bytes, 16u);
        if (sl.cpu != nullptr && vulkan_gfx_bind(vk, cmd, &ui->text_pipe)) {
            memcpy(sl.cpu, ui->glyphs, (size_t)bytes);
            const GoldTextPush pc = {
                .glyphs_bda  = sl.gpu,
                .atlas_bda   = ui->font.atlas_buf.address,
                .fb_w        = (float)fb_w,
                .fb_h        = (float)fb_h,
                .atlas_dim   = ui->font.atlas_dim,
                .glyph_count = ui->glyph_count,
            };
            vulkan_cmd_push(cmd, ui->text_layout,
                            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                            sizeof pc, &pc);
            vkCmdDraw(cmd, 6u, ui->glyph_count, 0u, 0u);
        }
    }
}
