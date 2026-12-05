#ifndef RVE_RENDER_FONT_H
#define RVE_RENDER_FONT_H

#include "vulkan/bda.h"
#include "vulkan/types.h"
#include <stdint.h>

typedef enum RveTextAlign : uint32_t {
    RVE_ALIGN_LEFT   = 0u,
    RVE_ALIGN_CENTER = 1u,
    RVE_ALIGN_RIGHT  = 2u,
} RveTextAlign;

typedef struct RveGlyphMetric {
    float advance;
    float bearing_x;
    float bearing_y;
    float w;
    float h;
    float u0, v0, u1, v1;
    bool  valid;
} RveGlyphMetric;

typedef struct RveGlyphInst {
    float rect_px[4];
    float uv_px[4];
    float rgba[4];
    float xform[4];
} RveGlyphInst;
static_assert(sizeof(RveGlyphInst) == 64u, "RveGlyphInst must be 64B");

typedef struct RveFont {
    DaBuffer       atlas_buf;
    uint32_t       atlas_dim;
    float          bake_px;
    RveGlyphMetric glyphs[128];
    bool           ready;
} RveFont;

[[nodiscard]] int rve_font_init(VulkanContext *vk, RveFont *f);
void  rve_font_shutdown(VulkanContext *vk, RveFont *f);
float rve_font_measure(const RveFont *f, const char *text, float px_size);
void  rve_font_push(const RveFont *f, RveGlyphInst *out, uint32_t *count, uint32_t cap,
                    const char *text, float x, float y, float px_size,
                    RveTextAlign align, const float rgba[4]);

#endif /* RVE_RENDER_FONT_H */
