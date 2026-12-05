#include "render/font.h"
#include <ft2build.h>
#include FT_FREETYPE_H
#include FT_MODULE_H
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Reuses the repository's bundled InterVariable.ttf directly via C23 #embed!
static const unsigned char k_inter_ttf[] = {
#embed "InterVariable.ttf"
};
static_assert(sizeof k_inter_ttf > 100000u, "bundled InterVariable.ttf");

enum : uint32_t {
    k_atlas_dim  = 1024u,
    k_bake_px    = 64u,
    k_sdf_spread = 0u,
    k_pad_px     = 4u,
};

int lapse_font_init(VulkanContext *vk, LapseFont *f) {
    if (vk == nullptr || f == nullptr) {
        return -1;
    }
    *f = (LapseFont){
        .atlas_dim = k_atlas_dim,
        .bake_px   = (float)k_bake_px,
        .spread_px = (float)k_sdf_spread,
    };

    FT_Library lib = nullptr;
    if (FT_Init_FreeType(&lib) != 0) {
        fprintf(stderr, "[Lapse Font] FT_Init_FreeType failed\n");
        return -1;
    }

    FT_Face face = nullptr;
    if (FT_New_Memory_Face(lib, k_inter_ttf, (FT_Long)sizeof k_inter_ttf, 0, &face) != 0) {
        fprintf(stderr, "[Lapse Font] FT_New_Memory_Face failed\n");
        FT_Done_FreeType(lib);
        return -1;
    }
    if (FT_Set_Pixel_Sizes(face, 0u, k_bake_px) != 0) {
        FT_Done_Face(face);
        FT_Done_FreeType(lib);
        return -1;
    }

    f->ascender    = (float)face->size->metrics.ascender  / 64.0f;
    f->line_height = (float)face->size->metrics.height    / 64.0f;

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
        if (FT_Load_Glyph(face, gid, FT_LOAD_DEFAULT) != 0) {
            continue;
        }
        // High-res 64px analytical coverage rasterization handles InterVariable.ttf
        // overlapping contours cleanly with zero SDF sign-flip pinholes!
        if (FT_Render_Glyph(face->glyph, FT_RENDER_MODE_NORMAL) != 0) {
            continue;
        }
        const FT_Bitmap *bm = &face->glyph->bitmap;
        LapseGlyphMetric m = {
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
                if (bm->rows > row_h) {
                    row_h = bm->rows;
                }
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
    int wrc = da_buffer_write(&f->atlas_buf, 0u, pixels, (VkDeviceSize)atlas_bytes);
    free(pixels);
    if (wrc != 0) {
        da_buffer_destroy(vk, &f->atlas_buf);
        return -1;
    }
    f->ready = true;
    return 0;
}

void lapse_font_shutdown(VulkanContext *vk, LapseFont *f) {
    if (f == nullptr) {
        return;
    }
    if (vk != nullptr) {
        da_buffer_destroy(vk, &f->atlas_buf);
    }
    *f = (LapseFont){0};
}

static float measure_span(const LapseFont *f, const char *s, size_t len, float scale) {
    float w = 0.0f;
    for (size_t i = 0u; i < len; ++i) {
        uint8_t ch = (uint8_t)s[i];
        if (ch < 32u || ch > 126u) {
            ch = (uint8_t)' ';
        }
        w += f->glyphs[ch].advance * scale;
    }
    return w;
}

float lapse_font_measure(const LapseFont *f, const char *text, float px_size) {
    if (f == nullptr || !f->ready || text == nullptr) {
        return 0.0f;
    }
    return measure_span(f, text, strlen(text), px_size / f->bake_px);
}

static void push_span(const LapseFont *f,
                      LapseGlyphInst *out, uint32_t *count, uint32_t cap,
                      const char *text, size_t len, float x, float y_baseline,
                      float scale, LapseTextAlign align, const float rgba[4],
                      float piv_x, float piv_y, float rot_rad) {
    float span_w = measure_span(f, text, len, scale);
    float cur_x  = x;
    if (align == LALIGN_CENTER) {
        cur_x -= span_w * 0.5f;
    } else if (align == LALIGN_RIGHT) {
        cur_x -= span_w;
    }

    for (size_t i = 0u; i < len; ++i) {
        uint8_t ch = (uint8_t)text[i];
        if (ch < 32u || ch > 126u) {
            ch = (uint8_t)' ';
        }
        const LapseGlyphMetric *m = &f->glyphs[ch];
        if (m->valid && m->w > 0.0f && m->h > 0.0f && *count < cap) {
            float gx = cur_x + m->bearing_x * scale;
            float gy = y_baseline - m->bearing_y * scale;
            out[(*count)++] = (LapseGlyphInst){
                .rect_px = { gx, gy, m->w * scale, m->h * scale },
                .uv_px   = { m->u0, m->v0, m->u1, m->v1 },
                .rgba    = { rgba[0], rgba[1], rgba[2], rgba[3] },
                .xform   = { piv_x, piv_y, rot_rad, 0.0f },
            };
        }
        cur_x += m->advance * scale;
    }
}

void lapse_font_push_line(const LapseFont *f,
                          LapseGlyphInst *out, uint32_t *count, uint32_t cap,
                          const char *text, float x, float y_baseline,
                          float px_size, LapseTextAlign align,
                          const float rgba[4],
                          float piv_x, float piv_y, float rot_rad) {
    if (f == nullptr || !f->ready || text == nullptr || out == nullptr || count == nullptr) {
        return;
    }
    push_span(f, out, count, cap, text, strlen(text), x, y_baseline,
              px_size / f->bake_px, align, rgba, piv_x, piv_y, rot_rad);
}

uint32_t lapse_font_push_wrapped(const LapseFont *f,
                                 LapseGlyphInst *out, uint32_t *count, uint32_t cap,
                                 const char *text, float cx, float y_top_baseline,
                                 float max_w, float px_size, float line_step,
                                 LapseTextAlign align, const float rgba[4]) {
    if (f == nullptr || !f->ready || text == nullptr || out == nullptr || count == nullptr) {
        return 0u;
    }
    const float scale = px_size / f->bake_px;
    const char *p     = text;
    uint32_t    lines = 0u;

    while (*p != '\0') {
        while (*p == ' ') {
            ++p;
        }
        if (*p == '\0') {
            break;
        }
        const char *line_start = p;
        const char *last_good  = p;
        const char *scan       = p;

        while (*scan != '\0' && *scan != '\n') {
            // Advance one word
            const char *word_end = scan;
            while (*word_end != '\0' && *word_end != ' ' && *word_end != '\n') {
                ++word_end;
            }
            size_t cand_len = (size_t)(word_end - line_start);
            float  cand_w   = measure_span(f, line_start, cand_len, scale);
            if (cand_w <= max_w || last_good == line_start) {
                last_good = word_end;
                scan      = word_end;
                while (*scan == ' ') {
                    ++scan;
                }
            } else {
                break;
            }
        }

        size_t emit_len = (size_t)(last_good - line_start);
        push_span(f, out, count, cap, line_start, emit_len,
                  cx, y_top_baseline + (float)lines * line_step,
                  scale, align, rgba, 0.0f, 0.0f, 0.0f);
        lines++;
        p = last_good;
        while (*p == ' ') {
            ++p;
        }
        if (*p == '\n') {
            ++p;
        }
    }
    return lines;
}
