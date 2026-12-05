#include "gold/gold_app_font.h"

#include <ft2build.h>
#include FT_FREETYPE_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const uint8_t k_gold_font_ttf[] = {
#embed "InterVariable.ttf"
};

int gold_font_init(VulkanContext *vk, GoldFont *f) {
    if (vk == nullptr || f == nullptr) {
        return -1;
    }
    *f = (GoldFont){0};
    constexpr uint32_t k_dim = 1024u;
    constexpr float k_bake_px = 64.0f;
    f->atlas_dim = k_dim;
    f->bake_px   = k_bake_px;

    FT_Library ft = nullptr;
    if (FT_Init_FreeType(&ft) != 0) {
        fprintf(stderr, "[GoldFont] FT_Init_FreeType failed\n");
        return -1;
    }
    FT_Face face = nullptr;
    if (FT_New_Memory_Face(ft, k_gold_font_ttf, (FT_Long)sizeof(k_gold_font_ttf), 0, &face) != 0) {
        fprintf(stderr, "[GoldFont] FT_New_Memory_Face failed\n");
        FT_Done_FreeType(ft);
        return -1;
    }
    FT_Set_Pixel_Sizes(face, 0u, (FT_UInt)k_bake_px);

    uint8_t *pixels = (uint8_t *)calloc((size_t)k_dim * k_dim, 1u);
    if (pixels == nullptr) {
        FT_Done_Face(face);
        FT_Done_FreeType(ft);
        return -1;
    }

    uint32_t pen_x = 2u;
    uint32_t pen_y = 2u;
    uint32_t row_h = 0u;
    constexpr uint32_t k_pad = 3u;

    for (uint32_t ch = 32u; ch < 127u; ++ch) {
        if (FT_Load_Char(face, ch, FT_LOAD_RENDER | FT_LOAD_TARGET_NORMAL) != 0) {
            continue;
        }
        const FT_GlyphSlot g = face->glyph;
        const FT_Bitmap *bm = &g->bitmap;
        const uint32_t bw = bm->width;
        const uint32_t bh = bm->rows;

        if (pen_x + bw + k_pad >= k_dim) {
            pen_x = 2u;
            pen_y += row_h + k_pad;
            row_h = 0u;
        }
        if (pen_y + bh + k_pad >= k_dim) {
            break;
        }
        for (uint32_t r = 0u; r < bh; ++r) {
            const uint8_t *src = bm->buffer + (size_t)r * (size_t)abs(bm->pitch);
            memcpy(pixels + (size_t)(pen_y + r) * k_dim + pen_x, src, bw);
        }

        GoldGlyphMetric *m = &f->glyphs[ch];
        m->u0        = (float)pen_x;
        m->v0        = (float)pen_y;
        m->u1        = (float)(pen_x + bw);
        m->v1        = (float)(pen_y + bh);
        m->w         = (float)bw;
        m->h         = (float)bh;
        m->bearing_x = (float)g->bitmap_left;
        m->bearing_y = (float)g->bitmap_top;
        m->advance   = (float)g->advance.x * (1.0f / 64.0f);
        m->valid     = true;

        pen_x += bw + k_pad;
        if (bh > row_h) {
            row_h = bh;
        }
    }

    FT_Done_Face(face);
    FT_Done_FreeType(ft);

    const VkDeviceSize bytes = (VkDeviceSize)k_dim * (VkDeviceSize)k_dim;
    if (da_buffer_create(vk, bytes,
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         true, &f->atlas_buf) != 0) {
        free(pixels);
        return -1;
    }
    if (da_buffer_write(&f->atlas_buf, 0u, pixels, bytes) != 0) {
        free(pixels);
        da_buffer_destroy(vk, &f->atlas_buf);
        return -1;
    }
    free(pixels);

    f->ready = true;
    return 0;
}

void gold_font_shutdown(VulkanContext *vk, GoldFont *f) {
    if (f == nullptr) {
        return;
    }
    if (vk != nullptr && f->atlas_buf.buffer != VK_NULL_HANDLE) {
        da_buffer_destroy(vk, &f->atlas_buf);
    }
    *f = (GoldFont){0};
}

static inline uint32_t safe_ascii(uint8_t c) {
    return (c >= 32u && c < 127u) ? (uint32_t)c : 32u;
}

float gold_font_measure(const GoldFont *f, const char *text, float px_size) {
    if (f == nullptr || !f->ready || text == nullptr) {
        return 0.0f;
    }
    const float sc = px_size / f->bake_px;
    float w = 0.0f;
    for (const uint8_t *p = (const uint8_t *)text; *p != 0u; ++p) {
        const GoldGlyphMetric *m = &f->glyphs[safe_ascii(*p)];
        if (m->valid) {
            w += m->advance * sc;
        }
    }
    return w;
}

void gold_font_push_line(const GoldFont *f,
                         GoldGlyphInst *out, uint32_t *count, uint32_t cap,
                         const char *text, float x, float y_baseline,
                         float px_size, GoldTextAlign align,
                         const float rgba[4],
                         float piv_x, float piv_y, float rot_rad) {
    if (f == nullptr || !f->ready || out == nullptr || count == nullptr || text == nullptr) {
        return;
    }
    const float sc = px_size / f->bake_px;
    float pen_x = x;
    if (align == GOLD_ALIGN_CENTER) {
        pen_x -= gold_font_measure(f, text, px_size) * 0.5f;
    } else if (align == GOLD_ALIGN_RIGHT) {
        pen_x -= gold_font_measure(f, text, px_size);
    }

    for (const uint8_t *p = (const uint8_t *)text; *p != 0u; ++p) {
        const GoldGlyphMetric *m = &f->glyphs[safe_ascii(*p)];
        if (!m->valid) {
            continue;
        }
        if (m->w > 0.0f && m->h > 0.0f && *count < cap) {
            GoldGlyphInst *g = &out[(*count)++];
            g->rect_px[0] = pen_x + m->bearing_x * sc;
            g->rect_px[1] = y_baseline - m->bearing_y * sc;
            g->rect_px[2] = m->w * sc;
            g->rect_px[3] = m->h * sc;
            g->uv_px[0]   = m->u0;
            g->uv_px[1]   = m->v0;
            g->uv_px[2]   = m->u1;
            g->uv_px[3]   = m->v1;
            g->rgba[0]    = rgba[0];
            g->rgba[1]    = rgba[1];
            g->rgba[2]    = rgba[2];
            g->rgba[3]    = rgba[3];
            g->xform[0]   = piv_x;
            g->xform[1]   = piv_y;
            g->xform[2]   = rot_rad;
            g->xform[3]   = 0.0f;
        }
        pen_x += m->advance * sc;
    }
}

uint32_t gold_font_push_wrapped(const GoldFont *f,
                                GoldGlyphInst *out, uint32_t *count, uint32_t cap,
                                const char *text, float x, float y_top_baseline,
                                float max_w, float px_size, float line_step,
                                GoldTextAlign align, const float rgba[4]) {
    if (f == nullptr || !f->ready || text == nullptr) {
        return 0u;
    }
    const float sc = px_size / f->bake_px;
    const char *p = text;
    uint32_t lines = 0u;
    char line_buf[512];

    while (*p != '\0') {
        // Handle explicit blank newline
        if (*p == '\n') {
            ++lines;
            ++p;
            continue;
        }
        const char *line_start = p;
        const char *last_space = nullptr;
        float w = 0.0f;
        const char *q = p;
        while (*q != '\0' && *q != '\n') {
            const uint8_t ch = (uint8_t)*q;
            const GoldGlyphMetric *m = &f->glyphs[safe_ascii(ch)];
            const float adv = m->valid ? m->advance * sc : 0.0f;
            if (w + adv > max_w && q > line_start) {
                break;
            }
            if (ch == ' ') {
                last_space = q;
            }
            w += adv;
            ++q;
        }

        const char *end = q;
        const char *next = q;
        if (*q != '\0' && *q != '\n' && last_space != nullptr && last_space > line_start) {
            end  = last_space;
            next = last_space + 1;
        }
        // Trim trailing spaces on emitted line without losing explicit '\n'
        while (end > line_start && end[-1] == ' ') {
            --end;
        }
        size_t n = (size_t)(end - line_start);
        if (n >= sizeof(line_buf)) {
            n = sizeof(line_buf) - 1u;
        }
        memcpy(line_buf, line_start, n);
        line_buf[n] = '\0';

        gold_font_push_line(f, out, count, cap, line_buf, x,
                            y_top_baseline + (float)lines * line_step,
                            px_size, align, rgba, 0.0f, 0.0f, 0.0f);
        ++lines;

        if (*next == '\n') {
            ++next;
        } else {
            while (*next == ' ') {
                ++next;
            }
        }
        p = next;
    }
    return lines;
}
