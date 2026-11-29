#ifndef CONCRETE_FONT_H
#define CONCRETE_FONT_H

#include "vulkan/bda.h"
#include "vulkan/core.h"
#include <stdint.h>

typedef struct ConcreteGlyphInst {
    float rect_px[4];
    float uv_px[4];
    float rgba[4];
    float xform[4];
} ConcreteGlyphInst;

static_assert(sizeof(ConcreteGlyphInst) == 64u, "ConcreteGlyphInst must be 64 bytes");

typedef struct ConcreteGlyphMetric {
    float u0, v0, u1, v1;
    float w, h;
    float bearing_x, bearing_y;
    float advance;
    bool  valid;
} ConcreteGlyphMetric;

typedef struct ConcreteFont {
    DaBuffer            atlas_buf;
    uint32_t            atlas_dim;
    float               bake_px;
    ConcreteGlyphMetric glyphs[128];
    bool                ready;
} ConcreteFont;

typedef enum ConcreteAlign : uint8_t {
    CALIGN_LEFT   = 0u,
    CALIGN_CENTER = 1u,
    CALIGN_RIGHT  = 2u,
} ConcreteAlign;

[[nodiscard]] int concrete_font_init(VulkanContext *vk, ConcreteFont *f);
void              concrete_font_shutdown(VulkanContext *vk, ConcreteFont *f);
void              concrete_font_push(const ConcreteFont *f,
                                     ConcreteGlyphInst *out, uint32_t *count, uint32_t cap,
                                     const char *text, float x, float y_baseline,
                                     float px_size, ConcreteAlign align, const float rgba[4]);

#endif /* CONCRETE_FONT_H */
