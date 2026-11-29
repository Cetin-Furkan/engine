#ifndef LAPSE_FONT_H
#define LAPSE_FONT_H

#include "vulkan/bda.h"
#include "vulkan/core.h"
#include <stdint.h>

// Pure-BDA FreeType2 SDF font atlas for Mars 418: The Quiet Earth.
// Packs ASCII 32..126 into a single 1024x1024 BDA buffer (zero descriptors).

typedef struct LapseGlyphInst {
    float rect_px[4]; // x0, y0, width, height
    float uv_px[4];   // atlas u0, v0, u1, v1 (texels)
    float rgba[4];    // sRGB color + alpha
    float xform[4];   // pivot_x, pivot_y, rot_rad, pad
} LapseGlyphInst;

static_assert(sizeof(LapseGlyphInst) == 64u, "LapseGlyphInst must be 64 bytes");

typedef struct LapseGlyphMetric {
    float    u0, v0, u1, v1;
    float    w, h;
    float    bearing_x, bearing_y;
    float    advance;
    bool     valid;
} LapseGlyphMetric;

typedef struct LapseFont {
    DaBuffer         atlas_buf;
    uint32_t         atlas_dim;
    float            bake_px;
    float            spread_px;
    float            ascender;
    float            line_height;
    LapseGlyphMetric glyphs[128];
    bool             ready;
} LapseFont;

typedef enum LapseTextAlign : uint8_t {
    LALIGN_LEFT   = 0u,
    LALIGN_CENTER = 1u,
    LALIGN_RIGHT  = 2u,
} LapseTextAlign;

[[nodiscard]] int lapse_font_init(VulkanContext *vk, LapseFont *f);
void              lapse_font_shutdown(VulkanContext *vk, LapseFont *f);

float lapse_font_measure(const LapseFont *f, const char *text, float px_size);

void lapse_font_push_line(const LapseFont *f,
                          LapseGlyphInst *out, uint32_t *count, uint32_t cap,
                          const char *text, float x, float y_baseline,
                          float px_size, LapseTextAlign align,
                          const float rgba[4],
                          float piv_x, float piv_y, float rot_rad);

// Word-wraps text into lines centered around cx starting at y_top_baseline.
// Returns number of emitted lines.
uint32_t lapse_font_push_wrapped(const LapseFont *f,
                                 LapseGlyphInst *out, uint32_t *count, uint32_t cap,
                                 const char *text, float cx, float y_top_baseline,
                                 float max_w, float px_size, float line_step,
                                 LapseTextAlign align, const float rgba[4]);

#endif /* LAPSE_FONT_H */
