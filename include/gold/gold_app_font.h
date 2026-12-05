#ifndef ENGINE_GOLD_APP_FONT_H
#define ENGINE_GOLD_APP_FONT_H

#include "vulkan/bda.h"
#include "vulkan/core.h"
#include <stdint.h>

// Unified pure-BDA FreeType2 font atlas (consolidates 6 duplicated example font modules).
// Packs ASCII 32..126 into a single 1024x1024 R8 BDA buffer (zero descriptors).

typedef struct GoldGlyphInst {
    float rect_px[4]; // x0, y0, width, height
    float uv_px[4];   // atlas u0, v0, u1, v1 (texels)
    float rgba[4];    // sRGB color + alpha
    float xform[4];   // pivot_x, pivot_y, rot_rad, pad
} GoldGlyphInst;

static_assert(sizeof(GoldGlyphInst) == 64u, "GoldGlyphInst must be 64 bytes");

typedef struct GoldGlyphMetric {
    float u0, v0, u1, v1;
    float w, h;
    float bearing_x, bearing_y;
    float advance;
    bool  valid;
} GoldGlyphMetric;

typedef struct GoldFont {
    DaBuffer        atlas_buf;
    uint32_t        atlas_dim;
    float           bake_px;
    GoldGlyphMetric glyphs[128];
    bool            ready;
} GoldFont;

typedef enum GoldTextAlign : uint8_t {
    GOLD_ALIGN_LEFT   = 0u,
    GOLD_ALIGN_CENTER = 1u,
    GOLD_ALIGN_RIGHT  = 2u,
} GoldTextAlign;

[[nodiscard]] int gold_font_init(VulkanContext *vk, GoldFont *f);
void              gold_font_shutdown(VulkanContext *vk, GoldFont *f);

[[nodiscard]] float gold_font_measure(const GoldFont *f, const char *text, float px_size);

void gold_font_push_line(const GoldFont *f,
                         GoldGlyphInst *out, uint32_t *count, uint32_t cap,
                         const char *text, float x, float y_baseline,
                         float px_size, GoldTextAlign align,
                         const float rgba[4],
                         float piv_x, float piv_y, float rot_rad);

// Word-wraps text cleanly (fixes trailing-space before '\n' double-newline bug).
uint32_t gold_font_push_wrapped(const GoldFont *f,
                                GoldGlyphInst *out, uint32_t *count, uint32_t cap,
                                const char *text, float x, float y_top_baseline,
                                float max_w, float px_size, float line_step,
                                GoldTextAlign align, const float rgba[4]);

#endif /* ENGINE_GOLD_APP_FONT_H */
