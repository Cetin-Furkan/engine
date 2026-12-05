#ifndef SAND_FONT_H
#define SAND_FONT_H

#include "vulkan/bda.h"
#include "vulkan/types.h"
#include <stdint.h>

typedef enum SandTextAlign : uint32_t {
    SAND_ALIGN_LEFT   = 0u,
    SAND_ALIGN_CENTER = 1u,
    SAND_ALIGN_RIGHT  = 2u,
} SandTextAlign;

typedef struct SandGlyphMetric {
    float u0, v0, u1, v1;
    float advance;
    float bearing_x;
    float bearing_y;
    float w;
    float h;
    bool  valid;
} SandGlyphMetric;

typedef struct SandGlyphInst {
    float rect_px[4];
    float uv_px[4];
    float rgba[4];
    float xform[4];
} SandGlyphInst;

static_assert(sizeof(SandGlyphInst) == 64u, "SandGlyphInst must be 64 bytes");

typedef struct SandFont {
    DaBuffer        atlas_buf;
    uint32_t        atlas_dim;
    float           bake_px;
    SandGlyphMetric glyphs[128];
    bool            ready;
} SandFont;

[[nodiscard]] int sand_font_init(VulkanContext *vk, SandFont *f);
void              sand_font_shutdown(VulkanContext *vk, SandFont *f);
float             sand_font_measure(const SandFont *f, const char *text, float px_size);
void              sand_font_push(const SandFont *f, SandGlyphInst *out, uint32_t *count, uint32_t cap,
                                 const char *text, float x, float y, float px_size,
                                 SandTextAlign align, const float rgba[4]);

#endif /* SAND_FONT_H */
