#ifndef GRANBOX_RENDER_FONT_H
#define GRANBOX_RENDER_FONT_H

#include "vulkan/bda.h"
#include "vulkan/types.h"
#include <stdint.h>

typedef enum GranTextAlign : uint32_t {
    GRAN_ALIGN_LEFT   = 0u,
    GRAN_ALIGN_CENTER = 1u,
    GRAN_ALIGN_RIGHT  = 2u,
} GranTextAlign;

typedef struct GranGlyphMetric {
    float advance;
    float bearing_x;
    float bearing_y;
    float w;
    float h;
    float u0, v0, u1, v1;
    bool  valid;
} GranGlyphMetric;

typedef struct GranGlyphInst {
    float rect_px[4];
    float uv_px[4];
    float rgba[4];
    float xform[4];
} GranGlyphInst;

static_assert(sizeof(GranGlyphInst) == 64u, "GranGlyphInst must be 64B");

typedef struct GranFont {
    DaBuffer            atlas_buf;
    uint32_t            atlas_dim;
    float               bake_px;
    GranGlyphMetric     glyphs[128];
    bool                ready;
} GranFont;

int   gran_font_init(VulkanContext *vk, GranFont *f);
void  gran_font_shutdown(VulkanContext *vk, GranFont *f);
float gran_font_measure(const GranFont *f, const char *text, float px_size);
void  gran_font_push(const GranFont *f, GranGlyphInst *out, uint32_t *count, uint32_t cap,
                     const char *text, float x, float y, float px_size,
                     GranTextAlign align, const float rgba[4]);

#endif /* GRANBOX_RENDER_FONT_H */
