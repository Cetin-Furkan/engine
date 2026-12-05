#include "render/font.h"
#include <ft2build.h>
#include FT_FREETYPE_H
#include <stdlib.h>
#include <string.h>

static const unsigned char k_inter_ttf[] = {
#embed "InterVariable.ttf"
};
static_assert(sizeof k_inter_ttf > 100000u, "bundled InterVariable.ttf");

enum : uint32_t {
    k_atlas_dim = 1024u,
    k_bake_px   = 64u,
    k_pad_px    = 4u,
};

int agg_font_init(VulkanContext *vk, AggFont *f) {
    if (vk == nullptr || f == nullptr) {
        return -1;
    }
    *f = (AggFont){
        .atlas_dim = k_atlas_dim,
        .bake_px   = (float)k_bake_px,
    };

    FT_Library lib = nullptr;
    if (FT_Init_FreeType(&lib) != 0) {
        return -1;
    }
    FT_Face face = nullptr;
    if (FT_New_Memory_Face(lib, k_inter_ttf, (FT_Long)sizeof k_inter_ttf, 0, &face) != 0) {
        FT_Done_FreeType(lib);
        return -1;
    }
    if (FT_Set_Pixel_Sizes(face, 0u, k_bake_px) != 0) {
        FT_Done_Face(face);
        FT_Done_FreeType(lib);
        return -1;
    }

    const size_t atlas_bytes = (size_t)k_atlas_dim * (size_t)k_atlas_dim;
    uint8_t *pixels = calloc(1u, atlas_bytes);
    if (pixels == nullptr) {
        FT_Done_Face(face);
        FT_Done_FreeType(lib);
        return -1;
    }

    uint32_t pen_x = k_pad_px;
    uint32_t pen_y = k_pad_px;
    uint32_t row_h = 0u;

    for (uint32_t ch = 32u; ch <= 126u; ++ch) {
        FT_UInt gid = FT_Get_Char_Index(face, (FT_ULong)ch);
        if (FT_Load_Glyph(face, gid, FT_LOAD_DEFAULT) != 0 ||
            FT_Render_Glyph(face->glyph, FT_RENDER_MODE_NORMAL) != 0) {
            continue;
        }
        const FT_Bitmap *bm = &face->glyph->bitmap;
        AggGlyphMetric m = {
            .advance   = (float)face->glyph->advance.x / 64.0f,
            .bearing_x = (float)face->glyph->bitmap_left,
            .bearing_y = (float)face->glyph->bitmap_top,
            .w         = (float)bm->width,
            .h         = (float)bm->rows,
            .valid     = true,
        };
        if (bm->width > 0u && bm->rows > 0u && bm->buffer != nullptr) {
            if (pen_x + bm->width + k_pad_px >= k_atlas_dim) {
                pen_x = k_pad_px;
                pen_y += row_h + k_pad_px;
                row_h = 0u;
            }
            if (pen_y + bm->rows + k_pad_px < k_atlas_dim) {
                for (uint32_t y = 0u; y < bm->rows; ++y) {
                    const uint8_t *src = bm->buffer + (size_t)y * (size_t)abs(bm->pitch);
                    uint8_t       *dst = pixels + (size_t)(pen_y + y) * k_atlas_dim + pen_x;
                    memcpy(dst, src, bm->width);
                }
                m.u0 = (float)pen_x;
                m.v0 = (float)pen_y;
                m.u1 = (float)(pen_x + bm->width);
                m.v1 = (float)(pen_y + bm->rows);
                pen_x += bm->width + k_pad_px;
                if (bm->rows > row_h) row_h = bm->rows;
            }
        }
        f->glyphs[ch] = m;
    }

    FT_Done_Face(face);
    FT_Done_FreeType(lib);

    VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (da_buffer_create(vk, (VkDeviceSize)atlas_bytes, usage, true, &f->atlas_buf) != 0) {
        free(pixels);
        return -1;
    }
    int rc = da_buffer_write(&f->atlas_buf, 0u, pixels, (VkDeviceSize)atlas_bytes);
    free(pixels);
    if (rc != 0) {
        da_buffer_destroy(vk, &f->atlas_buf);
        return -1;
    }
    f->ready = true;
    return 0;
}

void agg_font_shutdown(VulkanContext *vk, AggFont *f) {
    if (f == nullptr) return;
    if (vk != nullptr) {
        da_buffer_destroy(vk, &f->atlas_buf);
    }
    *f = (AggFont){0};
}

float agg_font_measure(const AggFont *f, const char *text, float px_size) {
    if (f == nullptr || !f->ready || text == nullptr) return 0.0f;
    float sc = px_size / f->bake_px;
    float w  = 0.0f;
    for (const unsigned char *p = (const unsigned char *)text; *p != 0u; ++p) {
        uint32_t c = *p;
        if (c < 32u || c > 126u || !f->glyphs[c].valid) continue;
        w += f->glyphs[c].advance * sc;
    }
    return w;
}

void agg_font_push(const AggFont *f, AggGlyphInst *out, uint32_t *count, uint32_t cap,
                   const char *text, float x, float y, float px_size,
                   AggTextAlign align, const float rgba[4]) {
    if (f == nullptr || !f->ready || out == nullptr || count == nullptr || text == nullptr) {
        return;
    }
    float sc  = px_size / f->bake_px;
    float pen = x;
    if (align != AGG_ALIGN_LEFT) {
        float w = agg_font_measure(f, text, px_size);
        pen -= (align == AGG_ALIGN_CENTER) ? (w * 0.5f) : w;
    }
    for (const unsigned char *p = (const unsigned char *)text; *p != 0u; ++p) {
        uint32_t c = *p;
        if (c < 32u || c > 126u || !f->glyphs[c].valid) continue;
        const AggGlyphMetric *m = &f->glyphs[c];
        if (m->w > 0.0f && m->h > 0.0f && *count < cap) {
            out[(*count)++] = (AggGlyphInst){
                .rect_px = { pen + m->bearing_x * sc, y - m->bearing_y * sc, m->w * sc, m->h * sc },
                .uv_px   = { m->u0, m->v0, m->u1, m->v1 },
                .rgba    = { rgba[0], rgba[1], rgba[2], rgba[3] },
                .xform   = { 0.0f, 0.0f, 0.0f, 0.0f },
            };
        }
        pen += m->advance * sc;
    }
}
