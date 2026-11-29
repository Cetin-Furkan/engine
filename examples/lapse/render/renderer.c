#include "render/renderer.h"
#include "render/font.h"
#include "vulkan/bda.h"
#include "vulkan/pipe.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

// Embedded SPIR-V 1.6 shaders scoped exclusively to examples/lapse (build/<mode>/gen_lapse/)
alignas(uint32_t) static const unsigned char k_bg_vert_spv[]   = {
#embed "lapse_bg.vert.spv"
};
alignas(uint32_t) static const unsigned char k_bg_frag_spv[]   = {
#embed "lapse_bg.frag.spv"
};
alignas(uint32_t) static const unsigned char k_ui_vert_spv[]   = {
#embed "lapse_ui.vert.spv"
};
alignas(uint32_t) static const unsigned char k_ui_frag_spv[]   = {
#embed "lapse_ui.frag.spv"
};
alignas(uint32_t) static const unsigned char k_card_vert_spv[] = {
#embed "lapse_card.vert.spv"
};
alignas(uint32_t) static const unsigned char k_card_frag_spv[] = {
#embed "lapse_card.frag.spv"
};
alignas(uint32_t) static const unsigned char k_text_vert_spv[] = {
#embed "lapse_text.vert.spv"
};
alignas(uint32_t) static const unsigned char k_text_frag_spv[] = {
#embed "lapse_text.frag.spv"
};

static_assert(sizeof k_bg_vert_spv   % 4u == 0u, "bg vert align");
static_assert(sizeof k_bg_frag_spv   % 4u == 0u, "bg frag align");
static_assert(sizeof k_ui_vert_spv   % 4u == 0u, "ui vert align");
static_assert(sizeof k_ui_frag_spv   % 4u == 0u, "ui frag align");
static_assert(sizeof k_card_vert_spv % 4u == 0u, "card vert align");
static_assert(sizeof k_card_frag_spv % 4u == 0u, "card frag align");
static_assert(sizeof k_text_vert_spv % 4u == 0u, "text vert align");
static_assert(sizeof k_text_frag_spv % 4u == 0u, "text frag align");

typedef struct BgPush {
    float    time_s;
    float    earth_t;
    float    dawn_t;
    float    shake_x;
    float    shake_y;
    float    aspect;
    uint32_t fb_w;
    uint32_t fb_h;
} BgPush;

typedef struct UiInst {
    float rect_px[4];
    float fill_rgba[4];
    float border_rgba[4];
    float params[4]; // radius, border_px, kind, fill_t/shadow
} UiInst;

typedef struct UiPush {
    uint64_t insts_bda;
    uint32_t fb_w;
    uint32_t fb_h;
    float    time_s;
    float    pad;
} UiPush;

typedef struct CardPush {
    float    center_px[2];
    float    half_px[2];
    float    rot_rad;
    float    swipe_t;
    float    time_s;
    float    alpha;
    uint32_t char_id;
    uint32_t fb_w;
    uint32_t fb_h;
    uint32_t flags;
    float    accent[4];
    float    bg_tint[4];
} CardPush;

typedef struct TextPush {
    uint64_t glyphs_bda;
    uint64_t atlas_bda;
    uint32_t fb_w;
    uint32_t fb_h;
    uint32_t atlas_dim;
    float    spread_px;
} TextPush;

static_assert(sizeof(BgPush)   == 32u, "BgPush size");
static_assert(sizeof(UiInst)   == 64u, "UiInst size");
static_assert(sizeof(UiPush)   == 24u, "UiPush size");
static_assert(sizeof(CardPush) == 80u, "CardPush size");
static_assert(sizeof(TextPush) == 32u, "TextPush size");

enum : uint32_t {
    k_ui_cap    = 256u,
    k_glyph_cap = 2048u,
};

static VkPipelineLayout s_bg_layout   = VK_NULL_HANDLE;
static VkPipelineLayout s_ui_layout   = VK_NULL_HANDLE;
static VkPipelineLayout s_card_layout = VK_NULL_HANDLE;
static VkPipelineLayout s_text_layout = VK_NULL_HANDLE;

static VulkanGfxLive s_bg_pipe   = {0};
static VulkanGfxLive s_ui_pipe   = {0};
static VulkanGfxLive s_card_pipe = {0};
static VulkanGfxLive s_text_pipe = {0};

static LapseFont s_font = {0};

static int make_layout(VulkanContext *vk, uint32_t push_bytes, VkPipelineLayout *out) {
    VkPushConstantRange pr = {
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset     = 0u,
        .size       = push_bytes,
    };
    VkPipelineLayoutCreateInfo ci = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1u,
        .pPushConstantRanges    = &pr,
    };
    if (vkCreatePipelineLayout(vk->device, &ci, nullptr, out) != VK_SUCCESS) {
        return -1;
    }
    return 0;
}

static void arm_pipe(VulkanGfxLive *dst, VkPipelineLayout layout,
                     const unsigned char *vspv, size_t vlen,
                     const unsigned char *fspv, size_t flen,
                     VkBool32 blend) {
    VulkanGfxPipe info = {
        .vert          = vspv,
        .vert_bytes    = vlen,
        .frag          = fspv,
        .frag_bytes    = flen,
        .layout        = layout,
        .depth_format  = VK_FORMAT_UNDEFINED,
        .samples       = VK_SAMPLE_COUNT_1_BIT,
        .cull          = VK_CULL_MODE_NONE,
        .depth_test    = VK_FALSE,
        .depth_write   = VK_FALSE,
        .depth_compare = VK_COMPARE_OP_ALWAYS,
        .blend         = blend,
    };
    vulkan_gfx_arm(dst, &info, VK_FORMAT_B8G8R8A8_SRGB, nullptr);
}

int lapse_renderer_init(VulkanContext *vk) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE) {
        return -1;
    }
    if (make_layout(vk, sizeof(BgPush),   &s_bg_layout)   != 0 ||
        make_layout(vk, sizeof(UiPush),   &s_ui_layout)   != 0 ||
        make_layout(vk, sizeof(CardPush), &s_card_layout) != 0 ||
        make_layout(vk, sizeof(TextPush), &s_text_layout) != 0) {
        lapse_renderer_shutdown(vk);
        return -1;
    }

    arm_pipe(&s_bg_pipe,   s_bg_layout,   k_bg_vert_spv,   sizeof k_bg_vert_spv,   k_bg_frag_spv,   sizeof k_bg_frag_spv,   VK_FALSE);
    arm_pipe(&s_ui_pipe,   s_ui_layout,   k_ui_vert_spv,   sizeof k_ui_vert_spv,   k_ui_frag_spv,   sizeof k_ui_frag_spv,   VK_TRUE);
    arm_pipe(&s_card_pipe, s_card_layout, k_card_vert_spv, sizeof k_card_vert_spv, k_card_frag_spv, sizeof k_card_frag_spv, VK_TRUE);
    arm_pipe(&s_text_pipe, s_text_layout, k_text_vert_spv, sizeof k_text_vert_spv, k_text_frag_spv, sizeof k_text_frag_spv, VK_TRUE);

    if (lapse_font_init(vk, &s_font) != 0) {
        lapse_renderer_shutdown(vk);
        return -1;
    }
    return 0;
}

void lapse_renderer_shutdown(VulkanContext *vk) {
    lapse_font_shutdown(vk, &s_font);
    if (vk != nullptr) {
        vulkan_gfx_disarm(vk, &s_bg_pipe);
        vulkan_gfx_disarm(vk, &s_ui_pipe);
        vulkan_gfx_disarm(vk, &s_card_pipe);
        vulkan_gfx_disarm(vk, &s_text_pipe);
        if (vk->device != VK_NULL_HANDLE) {
            if (s_bg_layout   != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, s_bg_layout, nullptr);
            if (s_ui_layout   != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, s_ui_layout, nullptr);
            if (s_card_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, s_card_layout, nullptr);
            if (s_text_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, s_text_layout, nullptr);
        }
    }
    s_bg_layout   = VK_NULL_HANDLE;
    s_ui_layout   = VK_NULL_HANDLE;
    s_card_layout = VK_NULL_HANDLE;
    s_text_layout = VK_NULL_HANDLE;
}

LapseLayout lapse_layout_compute(uint32_t width, uint32_t height) {
    float fw = (float)(width  > 0u ? width  : 1280u);
    float fh = (float)(height > 0u ? height : 688u);
    float cx = fw * 0.5f;

    float card_hw = fminf(152.0f, fw * 0.145f);
    float card_hh = fminf(174.0f, fh * 0.255f);
    float card_cy = fh * 0.605f;

    float btn_w = fminf(260.0f, fmaxf(165.0f, (fw - card_hw * 2.0f - 160.0f) * 0.44f));
    float btn_h = 84.0f;
    float btn_gap = card_hw + 66.0f;

    LapseLayout l = {
        .fb_w       = fw,
        .fb_h       = fh,
        .card_cx    = cx,
        .card_cy    = card_cy,
        .card_hw    = card_hw,
        .card_hh    = card_hh,
        .btn_left   = { cx - btn_gap - btn_w, card_cy - btn_h * 0.5f, btn_w, btn_h },
        .btn_right  = { cx + btn_gap,         card_cy - btn_h * 0.5f, btn_w, btn_h },
        .btn_action = { cx - 150.0f,          fh - 118.0f,            300.0f, 56.0f },
    };
    return l;
}

bool lapse_rect_contains(LapseRect r, float px, float py) {
    return px >= r.x && px <= (r.x + r.w) && py >= r.y && py <= (r.y + r.h);
}

static void push_ui(UiInst *buf, uint32_t *n, uint32_t cap,
                    float x, float y, float w, float h,
                    const float fill[4], const float bdr[4],
                    float radius, float bdr_px, float kind, float extra) {
    if (*n >= cap) {
        return;
    }
    buf[(*n)++] = (UiInst){
        .rect_px     = { x, y, w, h },
        .fill_rgba   = { fill[0], fill[1], fill[2], fill[3] },
        .border_rgba = { bdr[0],  bdr[1],  bdr[2],  bdr[3]  },
        .params      = { radius, bdr_px, kind, extra },
    };
}

static void draw_ui_batch(VulkanContext *vk, VkCommandBuffer cmd,
                          uint32_t width, uint32_t height, float time_s,
                          const UiInst *insts, uint32_t count) {
    if (count == 0u) return;
    BdaSlice sl = bda_alloc_transient(vk, (VkDeviceSize)count * sizeof(UiInst), 16u);
    if (sl.cpu == nullptr || sl.gpu == 0u) return;
    memcpy(sl.cpu, insts, (size_t)count * sizeof(UiInst));
    if (!vulkan_gfx_bind(vk, cmd, &s_ui_pipe)) return;
    UiPush up = { .insts_bda = sl.gpu, .fb_w = width, .fb_h = height, .time_s = time_s };
    vkCmdPushConstants(cmd, s_ui_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                       0u, sizeof up, &up);
    vkCmdDraw(cmd, 6u, count, 0u, 0u);
}

static void draw_text_batch(VulkanContext *vk, VkCommandBuffer cmd,
                            uint32_t width, uint32_t height,
                            const LapseGlyphInst *glyphs, uint32_t count) {
    if (count == 0u || !s_font.ready) return;
    BdaSlice sl = bda_alloc_transient(vk, (VkDeviceSize)count * sizeof(LapseGlyphInst), 16u);
    if (sl.cpu == nullptr || sl.gpu == 0u) return;
    memcpy(sl.cpu, glyphs, (size_t)count * sizeof(LapseGlyphInst));
    if (!vulkan_gfx_bind(vk, cmd, &s_text_pipe)) return;
    TextPush tp = {
        .glyphs_bda = sl.gpu,
        .atlas_bda  = s_font.atlas_buf.address,
        .fb_w       = width,
        .fb_h       = height,
        .atlas_dim  = s_font.atlas_dim,
        .spread_px  = s_font.spread_px,
    };
    vkCmdPushConstants(cmd, s_text_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                       0u, sizeof tp, &tp);
    vkCmdDraw(cmd, 6u, count, 0u, 0u);
}

static void draw_single_card(VulkanContext *vk, VkCommandBuffer cmd,
                             uint32_t width, uint32_t height,
                             float cx, float cy, float hw, float hh,
                             float rot_rad, float swipe_t, float time_s,
                             float alpha, uint32_t char_id, uint32_t flags) {
    if (!vulkan_gfx_bind(vk, cmd, &s_card_pipe)) return;
    const LapseCharInfo *ci = (char_id < CHAR_COUNT) ? lapse_char_info((LapseCharId)char_id)
                                                     : lapse_char_info(CHAR_DREAMER);
    CardPush cp = {
        .center_px = { cx, cy },
        .half_px   = { hw, hh },
        .rot_rad   = rot_rad,
        .swipe_t   = swipe_t,
        .time_s    = time_s,
        .alpha     = alpha,
        .char_id   = char_id,
        .fb_w      = width,
        .fb_h      = height,
        .flags     = flags,
        .accent    = { ci->accent[0],  ci->accent[1],  ci->accent[2],  1.0f },
        .bg_tint   = { ci->bg_tint[0], ci->bg_tint[1], ci->bg_tint[2], 1.0f },
    };
    vkCmdPushConstants(cmd, s_card_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                       0u, sizeof cp, &cp);
    vkCmdDraw(cmd, 6u, 1u, 0u, 0u);
}

static void render_title_screen(VulkanContext *vk, VkCommandBuffer cmd,
                                uint32_t width, uint32_t height,
                                const LapseGame *g, const LapseLayout *lay) {
    UiInst         ui[k_ui_cap];
    uint32_t       ui_n = 0u;
    LapseGlyphInst gl[k_glyph_cap];
    uint32_t       gl_n = 0u;

    const float cx = lay->fb_w * 0.5f;
    const float cy = lay->fb_h * 0.45f;

    // Glass hero panel on the right + preview Mars Dreamer card on the left
    float panel_w = fminf(520.0f, lay->fb_w * 0.46f);
    float panel_x = cx - 40.0f;
    float panel_y = cy - 156.0f;
    const float glass[4]  = { 0.08f, 0.09f, 0.12f, 0.80f };
    const float border[4] = { 0.96f, 0.56f, 0.24f, 0.48f };
    push_ui(ui, &ui_n, k_ui_cap, panel_x, panel_y, panel_w, 312.0f, glass, border, 20.0f, 1.8f, 0.0f, 0.85f);

    // Begin Expedition CTA button
    bool hov = (g->hover_btn == 2);
    const float btn_fill[4] = { hov ? 0.96f : 0.84f, hov ? 0.50f : 0.40f, hov ? 0.22f : 0.16f, 0.96f };
    const float btn_bdr[4]  = { 1.00f, 0.84f, 0.54f, hov ? 0.95f : 0.65f };
    push_ui(ui, &ui_n, k_ui_cap, lay->btn_action.x, lay->btn_action.y,
            lay->btn_action.w, lay->btn_action.h, btn_fill, btn_bdr, 16.0f, 2.0f, 0.0f, 0.95f);

    draw_ui_batch(vk, cmd, width, height, g->clock_s, ui, ui_n);

    // Floating preview card on left
    float sway = sinf(g->clock_s * 1.4f) * 0.055f;
    float card_x = panel_x - 165.0f;
    draw_single_card(vk, cmd, width, height, card_x - 10.0f, cy + 8.0f, 126.0f, 150.0f, -0.09f, 0.0f, g->clock_s, 0.85f, 99u, 0u);
    draw_single_card(vk, cmd, width, height, card_x, cy + sinf(g->clock_s * 2.0f) * 5.0f,
                     128.0f, 152.0f, sway, sinf(g->clock_s * 0.9f) * 0.35f, g->clock_s, 1.0f, CHAR_DREAMER, 0u);

    // Title typography
    const float col_amber[4] = { 0.98f, 0.66f, 0.30f, 1.0f };
    const float col_white[4] = { 0.96f, 0.97f, 0.99f, 1.0f };
    const float col_cyan[4]  = { 0.36f, 0.90f, 0.96f, 1.0f };
    const float col_soft[4]  = { 0.78f, 0.82f, 0.88f, 0.96f };
    const float col_dim[4]   = { 0.62f, 0.68f, 0.76f, 0.92f };
    const float col_dark[4]  = { 0.07f, 0.06f, 0.06f, 1.0f };

    float tx = panel_x + 28.0f;
    lapse_font_push_line(&s_font, gl, &gl_n, k_glyph_cap, "MARS YEAR 418",
                         tx, panel_y + 42.0f, 16.0f, LALIGN_LEFT, col_amber, 0.0f, 0.0f, 0.0f);
    lapse_font_push_line(&s_font, gl, &gl_n, k_glyph_cap, "THE QUIET EARTH",
                         tx, panel_y + 84.0f, 38.0f, LALIGN_LEFT, col_white, 0.0f, 0.0f, 0.0f);
    lapse_font_push_line(&s_font, gl, &gl_n, k_glyph_cap, "A 700-Year Stasis & Mars Propaganda Swipe Tale",
                         tx, panel_y + 112.0f, 15.0f, LALIGN_LEFT, col_cyan, 0.0f, 0.0f, 0.0f);

    (void)lapse_font_push_wrapped(
        &s_font, gl, &gl_n, k_glyph_cap,
        "You grew up on Mars dreaming of freeing Earth from evil Super Intelligences, "
        "raised on tales of your 'Great Sage' ancestors. Now you lead the first ship home - "
        "only to find 4.2 billion humans peacefully napping in zero-state stasis, polite robot babysitters, "
        "and a 700-year cover-up Mars desperately wants buried.",
        tx, panel_y + 148.0f, panel_w - 56.0f, 16.5f, 23.0f, LALIGN_LEFT, col_soft);

    lapse_font_push_line(&s_font, gl, &gl_n, k_glyph_cap, "BEGIN EXPEDITION",
                         lay->btn_action.x + lay->btn_action.w * 0.5f,
                         lay->btn_action.y + 36.0f, 20.0f, LALIGN_CENTER, col_dark, 0.0f, 0.0f, 0.0f);

    char sub[128];
    uint32_t found = lapse_sim_endings_found(g);
    if (found > 0u) {
        snprintf(sub, sizeof sub, "Drag card or press A / D  |  Endings Discovered: %u / 12  |  Best: %u Decisions",
                 found, g->best_turns);
    } else {
        snprintf(sub, sizeof sub, "Drag card left/right, click choices, or press A / D / Space   (Q or Esc quits)");
    }
    lapse_font_push_line(&s_font, gl, &gl_n, k_glyph_cap, sub,
                         cx, lay->fb_h - 24.0f, 14.0f, LALIGN_CENTER, col_dim, 0.0f, 0.0f, 0.0f);

    // Label on preview card
    lapse_font_push_line(&s_font, gl, &gl_n, k_glyph_cap, "DREAMER OF DOME 4",
                         card_x, cy + 126.0f + sinf(g->clock_s * 2.0f) * 5.0f, 14.0f, LALIGN_CENTER,
                         col_amber, card_x, cy + sinf(g->clock_s * 2.0f) * 5.0f, sway);

    draw_text_batch(vk, cmd, width, height, gl, gl_n);
}

static void render_ending_screen(VulkanContext *vk, VkCommandBuffer cmd,
                                 uint32_t width, uint32_t height,
                                 const LapseGame *g, const LapseLayout *lay) {
    UiInst         ui[k_ui_cap];
    uint32_t       ui_n = 0u;
    LapseGlyphInst gl[k_glyph_cap];
    uint32_t       gl_n = 0u;

    const LapseEndingInfo *ei = lapse_ending_info(g->ending);
    const float cx = lay->fb_w * 0.5f;
    const float cy = lay->fb_h * 0.45f;

    float box_w = fminf(780.0f, lay->fb_w - 60.0f);
    float box_x = cx - box_w * 0.5f;
    float box_y = cy - 172.0f;
    const float glass[4]  = { 0.07f, 0.09f, 0.12f, 0.86f };
    const float border[4] = { ei->tint[0], ei->tint[1], ei->tint[2], 0.85f };
    push_ui(ui, &ui_n, k_ui_cap, box_x, box_y, box_w, 344.0f, glass, border, 22.0f, 2.2f, 0.0f, 0.95f);

    bool hov = (g->hover_btn == 2);
    const float btn_fill[4] = {
        fminf(ei->tint[0] * (hov ? 1.12f : 0.92f), 1.0f),
        fminf(ei->tint[1] * (hov ? 1.12f : 0.92f), 1.0f),
        fminf(ei->tint[2] * (hov ? 1.12f : 0.92f), 1.0f),
        0.96f,
    };
    const float btn_bdr[4] = { 1.0f, 1.0f, 1.0f, hov ? 0.90f : 0.45f };
    push_ui(ui, &ui_n, k_ui_cap, lay->btn_action.x, lay->btn_action.y,
            lay->btn_action.w, lay->btn_action.h, btn_fill, btn_bdr, 16.0f, 2.0f, 0.0f, 0.90f);

    // Live particles
    for (uint32_t i = 0u; i < g->particle_count; ++i) {
        const LapseParticle *pt = &g->particles[i];
        float a = (pt->life / pt->max_life) * pt->a;
        const float pf[4] = { pt->r, pt->g, pt->b, a };
        const float pb[4] = { 0 };
        push_ui(ui, &ui_n, k_ui_cap, cx + pt->x - pt->size * 0.5f,
                cy - pt->y - pt->size * 0.5f, pt->size, pt->size, pf, pb, 0.0f, 0.0f, 1.0f, 0.0f);
    }

    draw_ui_batch(vk, cmd, width, height, g->clock_s, ui, ui_n);

    // Portrait card on left side of ending panel + character label underneath portrait
    float p_rot = sinf(g->clock_s * 1.3f) * 0.03f;
    draw_single_card(vk, cmd, width, height, box_x + 124.0f, cy, 98.0f, 128.0f,
                     p_rot, 0.0f, g->clock_s, 1.0f, ei->portrait, 2u);

    const LapseCharInfo *eci = lapse_char_info(ei->portrait);
    const float col_ec[4] = { eci->accent[0], eci->accent[1], eci->accent[2], 0.96f };
    lapse_font_push_line(&s_font, gl, &gl_n, k_glyph_cap, eci->name,
                         box_x + 124.0f, cy + 102.0f, 12.5f, LALIGN_CENTER,
                         col_ec, box_x + 124.0f, cy, p_rot);

    const float col_tint[4]  = { ei->tint[0], ei->tint[1], ei->tint[2], 1.0f };
    const float col_white[4] = { 0.97f, 0.98f, 1.00f, 1.0f };
    const float col_body[4]  = { 0.82f, 0.86f, 0.91f, 0.98f };
    const float col_stat[4]  = { 0.68f, 0.78f, 0.86f, 0.96f };
    const float col_dark[4]  = { 0.06f, 0.07f, 0.08f, 1.0f };

    float tx = box_x + 248.0f;
    float tw = box_w - 278.0f;
    lapse_font_push_line(&s_font, gl, &gl_n, k_glyph_cap, ei->tag,
                         tx, box_y + 46.0f, 14.5f, LALIGN_LEFT, col_tint, 0.0f, 0.0f, 0.0f);
    lapse_font_push_line(&s_font, gl, &gl_n, k_glyph_cap, ei->title,
                         tx, box_y + 88.0f, 32.0f, LALIGN_LEFT, col_white, 0.0f, 0.0f, 0.0f);
    (void)lapse_font_push_wrapped(&s_font, gl, &gl_n, k_glyph_cap, ei->epitaph,
                                  tx, box_y + 130.0f, tw, 17.5f, 25.0f, LALIGN_LEFT, col_body);

    char stats[160];
    snprintf(stats, sizeof stats,
             "Mars Year %.1f   |   Decisions: %u   |   Truth Shards: %u/3   |   Endings: %u/12",
             g->mars_year, g->turn, lapse_sim_truth_count(g), lapse_sim_endings_found(g));
    lapse_font_push_line(&s_font, gl, &gl_n, k_glyph_cap, stats,
                         tx, box_y + 312.0f, 14.0f, LALIGN_LEFT, col_stat, 0.0f, 0.0f, 0.0f);

    lapse_font_push_line(&s_font, gl, &gl_n, k_glyph_cap, "PLAY AGAIN  (SPACE / R)",
                         lay->btn_action.x + lay->btn_action.w * 0.5f,
                         lay->btn_action.y + 35.0f, 18.0f, LALIGN_CENTER, col_dark, 0.0f, 0.0f, 0.0f);

    draw_text_batch(vk, cmd, width, height, gl, gl_n);
}

static void render_playing_screen(VulkanContext *vk, VkCommandBuffer cmd,
                                  uint32_t width, uint32_t height,
                                  const LapseGame *g, const LapseLayout *lay,
                                  float shx, float shy) {
    UiInst         ui[k_ui_cap];
    uint32_t       ui_n = 0u;
    LapseGlyphInst gl[k_glyph_cap];
    uint32_t       gl_n = 0u;

    const float cx = lay->fb_w * 0.5f;
    const LapseCard     *card = g->cur_card;
    const LapseCharInfo *ci   = card != nullptr ? lapse_char_info(card->speaker) : lapse_char_info(CHAR_DREAMER);
    const float swipe_t       = lapse_sim_swipe_norm(g);

    // Determine which side is being previewed (drag, hover, or keyboard nudge)
    int32_t preview_dir = 0;
    if (fabsf(swipe_t) > 0.14f) {
        preview_dir = (swipe_t > 0.0f) ? 1 : -1;
    } else if (g->key_preview_dir != 0) {
        preview_dir = g->key_preview_dir;
    } else if (g->hover_btn == -1 || g->hover_btn == 1) {
        preview_dir = g->hover_btn;
    }
    const LapseChoice *prev_choice = (card != nullptr && preview_dir != 0)
        ? (preview_dir > 0 ? &card->right : &card->left)
        : nullptr;

    // 1. Top Glass HUD Bar
    float hud_w = fminf(lay->fb_w - 36.0f, 1040.0f);
    float hud_x = cx - hud_w * 0.5f;
    float hud_y = 12.0f;
    float hud_h = 88.0f;
    const float hud_bg[4]  = { 0.065f, 0.080f, 0.105f, 0.84f };
    const float hud_bdr[4] = { 0.42f,  0.54f,  0.66f,  0.34f };
    push_ui(ui, &ui_n, k_ui_cap, hud_x + shx, hud_y + shy, hud_w, hud_h, hud_bg, hud_bdr, 18.0f, 1.5f, 0.0f, 0.70f);

    // 4 Vertical-Fill Lapse Pillar Icons + Preview Dots!
    static const float k_pcol[PILLAR_COUNT][3] = {
        { 0.24f, 0.88f, 0.56f }, // BIO  - Emerald
        { 0.96f, 0.72f, 0.26f }, // CREW - Warm Amber
        { 0.22f, 0.88f, 0.98f }, // S.I. - Electric Cyan
        { 0.94f, 0.36f, 0.32f }, // MARS - Rust Crimson
    };
    static const char *k_pname[PILLAR_COUNT] = { "BIO", "CREW", "S.I.", "MARS" };

    for (uint32_t i = 0u; i < PILLAR_COUNT; ++i) {
        float px = cx + ((float)i - 1.5f) * 96.0f + shx;
        float py = hud_y + 46.0f + shy;
        float fill_t = g->disp_pillars[i] * 0.01f;
        float fl = g->pillar_flash[i];
        bool  warn = (g->pillars[i] <= 18 || g->pillars[i] >= 82);

        float cr = k_pcol[i][0];
        float cg = k_pcol[i][1];
        float cb = k_pcol[i][2];
        if (fl > 0.01f) {
            cr = cr + (0.35f - cr) * fl;
            cg = cg + (1.00f - cg) * fl;
            cb = cb + (0.55f - cb) * fl;
        } else if (fl < -0.01f) {
            float nf = -fl;
            cr = cr + (1.00f - cr) * nf;
            cg = cg * (1.0f - nf * 0.75f);
            cb = cb * (1.0f - nf * 0.75f);
        } else if (warn) {
            float wp = 0.5f + 0.5f * sinf(g->clock_s * 7.0f);
            cr = cr + (1.00f - cr) * wp * 0.65f;
            cg = cg * (1.0f - wp * 0.45f);
            cb = cb * (1.0f - wp * 0.45f);
        }

        const float ic_fill[4]  = { cr, cg, cb, 1.0f };
        const float ic_empty[4] = { 0.17f, 0.21f, 0.26f, 1.0f };
        float ic_sz = 38.0f + fabsf(fl) * 6.0f;
        push_ui(ui, &ui_n, k_ui_cap, px - ic_sz * 0.5f, py - ic_sz * 0.5f, ic_sz, ic_sz,
                ic_fill, ic_empty, 0.0f, 0.0f, (float)(2u + i), fill_t);

        // Classic Lapse telegraph dot above affected pillars (small vs big, sign hidden!)
        if (prev_choice != nullptr && prev_choice->delta[i] != 0) {
            int32_t mag = prev_choice->delta[i] < 0 ? -prev_choice->delta[i] : prev_choice->delta[i];
            float pulse = 1.0f + 0.16f * sinf(g->clock_s * 9.0f);
            float dot_d = (mag >= 10 ? 11.5f : 7.0f) * pulse;
            const float dot_c[4] = { 0.98f, 0.96f, 0.88f, 0.96f };
            const float z4[4]    = { 0 };
            push_ui(ui, &ui_n, k_ui_cap, px - dot_d * 0.5f, hud_y + 14.0f - dot_d * 0.5f + shy,
                    dot_d, dot_d, dot_c, z4, 0.0f, 0.0f, 1.0f, 0.0f);
        }

        // Pillar label + numeric readout
        char pbuf[24];
        snprintf(pbuf, sizeof pbuf, "%s %d", k_pname[i], g->pillars[i]);
        const float lcol[4] = { warn ? 1.0f : 0.82f, warn ? 0.44f : 0.86f, warn ? 0.36f : 0.92f, 0.96f };
        lapse_font_push_line(&s_font, gl, &gl_n, k_glyph_cap, pbuf,
                             px, hud_y + 80.0f + shy, 12.5f, LALIGN_CENTER, lcol, 0.0f, 0.0f, 0.0f);
    }

    // Top-left Act & Mars Year info
    const char *act_str = (g->act == ACT_MARS)  ? "ACT I  -  MARS"
                        : (g->act == ACT_EARTH) ? "ACT II  -  QUIET EARTH"
                                                : "ACT III  -  THE TRUTH";
    const float col_act[4] = {
        g->act == ACT_MARS ? 0.96f : 0.30f,
        g->act == ACT_MARS ? 0.56f : 0.90f,
        g->act == ACT_MARS ? 0.28f : 0.96f,
        1.0f,
    };
    const float col_wht[4] = { 0.94f, 0.96f, 0.99f, 1.0f };
    const float col_dim[4] = { 0.66f, 0.72f, 0.80f, 0.95f };
    char yr_buf[48];
    snprintf(yr_buf, sizeof yr_buf, "MARS YEAR %.1f", g->mars_year);
    char trn_buf[48];
    snprintf(trn_buf, sizeof trn_buf, "Decision #%u", g->turn + 1u);

    lapse_font_push_line(&s_font, gl, &gl_n, k_glyph_cap, act_str,
                         hud_x + 20.0f + shx, hud_y + 28.0f + shy, 13.0f, LALIGN_LEFT, col_act, 0.0f, 0.0f, 0.0f);
    lapse_font_push_line(&s_font, gl, &gl_n, k_glyph_cap, yr_buf,
                         hud_x + 20.0f + shx, hud_y + 54.0f + shy, 20.0f, LALIGN_LEFT, col_wht, 0.0f, 0.0f, 0.0f);
    lapse_font_push_line(&s_font, gl, &gl_n, k_glyph_cap, trn_buf,
                         hud_x + 20.0f + shx, hud_y + 76.0f + shy, 13.0f, LALIGN_LEFT, col_dim, 0.0f, 0.0f, 0.0f);

    // Top-right 3 Truth Shard Badges + Endings counter
    static const char    *k_tname[3] = { "WAR", "ARK", "PACT" };
    static const uint32_t k_tflag[3] = { LFLAG_CLUE_WAR, LFLAG_CLUE_ESCAPE, LFLAG_CLUE_PACT };
    float tr_right = hud_x + hud_w - 20.0f + shx;
    lapse_font_push_line(&s_font, gl, &gl_n, k_glyph_cap, "EARTH BLACK-BOX LOGS",
                         tr_right, hud_y + 25.0f + shy, 11.5f, LALIGN_RIGHT, col_dim, 0.0f, 0.0f, 0.0f);
    for (uint32_t t = 0u; t < 3u; ++t) {
        bool has = (g->flags & k_tflag[t]) != 0u;
        float bx = tr_right - (float)(3u - t) * 60.0f + 4.0f;
        float by = hud_y + 34.0f + shy;
        const float bf[4] = { has ? 0.96f : 0.12f, has ? 0.62f : 0.15f, has ? 0.18f : 0.20f, has ? 0.92f : 0.85f };
        const float bb[4] = { has ? 1.00f : 0.34f, has ? 0.86f : 0.40f, has ? 0.46f : 0.48f, 0.70f };
        push_ui(ui, &ui_n, k_ui_cap, bx, by, 54.0f, 22.0f, bf, bb, 6.0f, 1.2f, 0.0f, 0.0f);
        const float tc[4] = { has ? 0.08f : 0.48f, has ? 0.06f : 0.54f, has ? 0.05f : 0.62f, 1.0f };
        lapse_font_push_line(&s_font, gl, &gl_n, k_glyph_cap, k_tname[t],
                             bx + 27.0f, by + 15.5f, 11.5f, LALIGN_CENTER, tc, 0.0f, 0.0f, 0.0f);
    }
    char end_buf[48];
    snprintf(end_buf, sizeof end_buf, "Endings Found: %u / 12", lapse_sim_endings_found(g));
    lapse_font_push_line(&s_font, gl, &gl_n, k_glyph_cap, end_buf,
                         tr_right, hud_y + 76.0f + shy, 12.5f, LALIGN_RIGHT, col_dim, 0.0f, 0.0f, 0.0f);

    // 2. Narration Prompt Box (between top HUD and active card)
    float pr_w = fminf(lay->fb_w - 48.0f, 840.0f);
    float pr_x = cx - pr_w * 0.5f + shx;
    float pr_y = 110.0f + shy;
    float pr_h = 104.0f;
    const float pr_bg[4]  = { 0.075f, 0.090f, 0.120f, 0.86f };
    const float pr_bdr[4] = { ci->accent[0], ci->accent[1], ci->accent[2], 0.58f };
    push_ui(ui, &ui_n, k_ui_cap, pr_x, pr_y, pr_w, pr_h, pr_bg, pr_bdr, 16.0f, 1.6f, 0.0f, 0.75f);

    if (card != nullptr) {
        (void)lapse_font_push_wrapped(&s_font, gl, &gl_n, k_glyph_cap, card->prompt,
                                      cx + shx, pr_y + 32.0f, pr_w - 46.0f,
                                      17.5f, 24.0f, LALIGN_CENTER, col_wht);
    }

    // 3. Flanking Left & Right Interactive Choice Buttons
    if (card != nullptr) {
        const bool l_act = (preview_dir < 0);
        const bool r_act = (preview_dir > 0);
        const float l_bg[4]  = { l_act ? 0.26f : 0.09f, l_act ? 0.15f : 0.10f, l_act ? 0.09f : 0.14f, 0.90f };
        const float l_bdr[4] = { 0.98f, 0.62f, 0.24f, l_act ? 0.98f : 0.36f };
        const float r_bg[4]  = { r_act ? 0.08f : 0.09f, r_act ? 0.22f : 0.10f, r_act ? 0.28f : 0.14f, 0.90f };
        const float r_bdr[4] = { 0.24f, 0.90f, 0.98f, r_act ? 0.98f : 0.36f };

        push_ui(ui, &ui_n, k_ui_cap, lay->btn_left.x + shx, lay->btn_left.y + shy,
                lay->btn_left.w, lay->btn_left.h, l_bg, l_bdr, 16.0f, l_act ? 2.4f : 1.4f, 0.0f, 0.65f);
        push_ui(ui, &ui_n, k_ui_cap, lay->btn_right.x + shx, lay->btn_right.y + shy,
                lay->btn_right.w, lay->btn_right.h, r_bg, r_bdr, 16.0f, r_act ? 2.4f : 1.4f, 0.0f, 0.65f);

        const float tag_l[4] = { 0.98f, 0.68f, 0.32f, 0.95f };
        const float tag_r[4] = { 0.32f, 0.92f, 0.98f, 0.95f };
        lapse_font_push_line(&s_font, gl, &gl_n, k_glyph_cap, "SWIPE LEFT   [ A ]",
                             lay->btn_left.x + lay->btn_left.w * 0.5f + shx,
                             lay->btn_left.y + 24.0f + shy, 12.0f, LALIGN_CENTER, tag_l, 0.0f, 0.0f, 0.0f);
        (void)lapse_font_push_wrapped(&s_font, gl, &gl_n, k_glyph_cap, card->left.label,
                                      lay->btn_left.x + lay->btn_left.w * 0.5f + shx,
                                      lay->btn_left.y + 50.0f + shy, lay->btn_left.w - 28.0f,
                                      16.0f, 20.0f, LALIGN_CENTER, col_wht);

        lapse_font_push_line(&s_font, gl, &gl_n, k_glyph_cap, "SWIPE RIGHT   [ D ]",
                             lay->btn_right.x + lay->btn_right.w * 0.5f + shx,
                             lay->btn_right.y + 24.0f + shy, 12.0f, LALIGN_CENTER, tag_r, 0.0f, 0.0f, 0.0f);
        (void)lapse_font_push_wrapped(&s_font, gl, &gl_n, k_glyph_cap, card->right.label,
                                      lay->btn_right.x + lay->btn_right.w * 0.5f + shx,
                                      lay->btn_right.y + 50.0f + shy, lay->btn_right.w - 28.0f,
                                      16.0f, 20.0f, LALIGN_CENTER, col_wht);
    }

    // 4. Bottom Consequence Toast Pill
    if (g->toast_timer > 0.01f && g->toast_text[0] != '\0') {
        float ta = fminf(g->toast_timer * 1.4f, 1.0f);
        float tw = fminf(lay->fb_w - 60.0f, fmaxf(440.0f, lapse_font_measure(&s_font, g->toast_text, 14.5f) + 46.0f));
        float tx = cx - tw * 0.5f;
        float ty = lay->fb_h - 46.0f;
        const float tf[4] = { 0.06f, 0.08f, 0.11f, 0.82f * ta };
        const float tb[4] = { 0.55f, 0.72f, 0.85f, 0.38f * ta };
        push_ui(ui, &ui_n, k_ui_cap, tx, ty, tw, 34.0f, tf, tb, 12.0f, 1.2f, 0.0f, 0.4f * ta);
        const float tc[4] = { 0.90f, 0.95f, 0.99f, ta };
        lapse_font_push_line(&s_font, gl, &gl_n, k_glyph_cap, g->toast_text,
                             cx, ty + 22.0f, 14.5f, LALIGN_CENTER, tc, 0.0f, 0.0f, 0.0f);
    }

    // Flush HUD/Prompt/Buttons/Toast UI AND their text BEFORE drawing the active card,
    // so a wide-swiped card floats cleanly OVER the side choice buttons!
    draw_ui_batch(vk, cmd, width, height, g->clock_s, ui, ui_n);
    draw_text_batch(vk, cmd, width, height, gl, gl_n);
    gl_n = 0u;

    // 5. Deck stack backing cards + Active tilting character card + Flying ghost
    float card_cx = lay->card_cx + g->card_x + shx;
    float card_cy = lay->card_cy - g->card_y + shy;
    float hw      = lay->card_hw * g->card_scale;
    float hh      = lay->card_hh * g->card_scale;

    draw_single_card(vk, cmd, width, height, lay->card_cx - 7.0f + shx, lay->card_cy + 10.0f + shy,
                     lay->card_hw * 0.96f, lay->card_hh * 0.96f, -0.045f, 0.0f, g->clock_s, 0.78f, 99u, 0u);
    draw_single_card(vk, cmd, width, height, lay->card_cx + 6.0f + shx, lay->card_cy + 6.0f + shy,
                     lay->card_hw * 0.98f, lay->card_hh * 0.98f, 0.032f, 0.0f, g->clock_s, 0.88f, 99u, 0u);

    if (card != nullptr) {
        draw_single_card(vk, cmd, width, height, card_cx, card_cy, hw, hh,
                         g->card_rot, swipe_t, g->clock_s, 1.0f, card->speaker, 1u);
    }
    if (g->fly_active && g->fly_alpha > 0.01f) {
        draw_single_card(vk, cmd, width, height,
                         lay->card_cx + g->fly_x + shx, lay->card_cy - g->fly_y + shy,
                         lay->card_hw, lay->card_hh,
                         g->fly_rot, (float)g->fly_dir, g->clock_s, g->fly_alpha, g->fly_char, 0u);
    }

    // Card-attached rotated text: Speaker Name + Role + Tilted Swipe Stamp!
    if (card != nullptr) {
        const float col_name[4] = { ci->accent[0], ci->accent[1], ci->accent[2], 1.0f };
        const float col_role[4] = { 0.74f, 0.80f, 0.88f, 0.96f };
        lapse_font_push_line(&s_font, gl, &gl_n, k_glyph_cap, ci->name,
                             card_cx, card_cy + hh * 0.60f, 17.5f * g->card_scale, LALIGN_CENTER,
                             col_name, card_cx, card_cy, g->card_rot);
        lapse_font_push_line(&s_font, gl, &gl_n, k_glyph_cap, ci->role,
                             card_cx, card_cy + hh * 0.77f, 13.0f * g->card_scale, LALIGN_CENTER,
                             col_role, card_cx, card_cy, g->card_rot);

        float sw_abs = fabsf(swipe_t);
        if (sw_abs > 0.12f) {
            float sa = fminf((sw_abs - 0.12f) * 2.2f, 1.0f);
            const char *stamp = (swipe_t < 0.0f) ? card->left.label : card->right.label;
            const float scol[4] = {
                swipe_t < 0.0f ? 1.00f : 0.42f,
                swipe_t < 0.0f ? 0.76f : 0.96f,
                swipe_t < 0.0f ? 0.36f : 1.00f,
                sa,
            };
            lapse_font_push_line(&s_font, gl, &gl_n, k_glyph_cap, stamp,
                                 card_cx, card_cy - hh + 50.0f * g->card_scale,
                                 16.0f * g->card_scale, LALIGN_CENTER,
                                 scol, card_cx, card_cy, g->card_rot);
        }
    }

    // Draw all text cleanly on top of UI & Cards!
    draw_text_batch(vk, cmd, width, height, gl, gl_n);

    // 6. Foreground Particle Bursts
    if (g->particle_count > 0u) {
        UiInst   pui[LAPSE_MAX_PARTICLES];
        uint32_t pn = 0u;
        for (uint32_t i = 0u; i < g->particle_count; ++i) {
            const LapseParticle *pt = &g->particles[i];
            float a = (pt->life / pt->max_life) * pt->a;
            const float pf[4] = { pt->r, pt->g, pt->b, a };
            const float z4[4] = { 0 };
            push_ui(pui, &pn, LAPSE_MAX_PARTICLES,
                    lay->card_cx + pt->x - pt->size * 0.5f,
                    lay->card_cy - pt->y - pt->size * 0.5f,
                    pt->size, pt->size, pf, z4, 0.0f, 0.0f, 1.0f, 0.0f);
        }
        draw_ui_batch(vk, cmd, width, height, g->clock_s, pui, pn);
    }
}

void lapse_renderer_draw(VulkanContext *vk, VkCommandBuffer cmd,
                         uint32_t width, uint32_t height,
                         const LapseGame *g) {
    if (vk == nullptr || g == nullptr || width == 0u || height == 0u) {
        return;
    }

    float shx = 0.0f, shy = 0.0f;
    if (g->shake_t > 0.0f) {
        shx = sinf(g->clock_s * 68.0f) * g->shake_amp * (g->shake_t * 2.5f);
        shy = cosf(g->clock_s * 54.0f) * g->shake_amp * (g->shake_t * 2.0f);
    }

    // 1. Fullscreen Atmospheric Mars / Quiet Earth / Dawn Backdrop
    if (vulkan_gfx_bind(vk, cmd, &s_bg_pipe)) {
        BgPush bp = {
            .time_s  = g->clock_s,
            .earth_t = g->bg_earth_t,
            .dawn_t  = g->bg_dawn_t,
            .shake_x = shx,
            .shake_y = shy,
            .aspect  = (float)width / (float)height,
            .fb_w    = width,
            .fb_h    = height,
        };
        vkCmdPushConstants(cmd, s_bg_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                           0u, sizeof bp, &bp);
        vkCmdDraw(cmd, 3u, 1u, 0u, 0u);
    }

    LapseLayout lay = lapse_layout_compute(width, height);
    if (g->screen == SCR_TITLE) {
        render_title_screen(vk, cmd, width, height, g, &lay);
    } else if (g->screen == SCR_ENDING) {
        render_ending_screen(vk, cmd, width, height, g, &lay);
    } else {
        render_playing_screen(vk, cmd, width, height, g, &lay, shx, shy);
    }
}
