#ifndef AGG_FONT_H
#define AGG_FONT_H

#include "vulkan/bda.h"
#include "vulkan/types.h"
#include <stdint.h>

typedef enum AggTextAlign : uint32_t {
    AGG_ALIGN_LEFT   = 0u,
    AGG_ALIGN_CENTER = 1u,
    AGG_ALIGN_RIGHT  = 2u,
} AggTextAlign;

typedef struct AggGlyphMetric {
    float u0, v0, u1, v1;
    float advance;
    float bearing_x;
    float bearing_y;
    float w;
    float h;
    bool  valid;
} AggGlyphMetric;

typedef struct AggGlyphInst {
    float rect_px[4];
    float uv_px[4];
    float rgba[4];
    float xform[4];
} AggGlyphInst;

static_assert(sizeof(AggGlyphInst) == 64u, "AggGlyphInst must be 64 bytes");

typedef struct AggFont {
    DaBuffer       atlas_buf;
    uint32_t       atlas_dim;
    float          bake_px;
    AggGlyphMetric glyphs[128];
    bool           ready;
} AggFont;

[[nodiscard]] int agg_font_init(VulkanContext *vk, AggFont *f);
void              agg_font_shutdown(VulkanContext *vk, AggFont *f);
float             agg_font_measure(const AggFont *f, const char *text, float px_size);
void              agg_font_push(const AggFont *f, AggGlyphInst *out, uint32_t *count, uint32_t cap,
                                const char *text, float x, float y, float px_size,
                                AggTextAlign align, const float rgba[4]);

#endif /* AGG_FONT_H */
