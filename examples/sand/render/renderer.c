#include "render/renderer.h"
#include "render/font.h"
#include "vulkan/bda.h"
#include "vulkan/pipe.h"
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

alignas(uint32_t) static const unsigned char k_grain_vert_spv[] = {
#embed "sand_grain.vert.spv"
};
alignas(uint32_t) static const unsigned char k_grain_frag_spv[] = {
#embed "sand_grain.frag.spv"
};
alignas(uint32_t) static const unsigned char k_floor_vert_spv[] = {
#embed "sand_floor.vert.spv"
};
alignas(uint32_t) static const unsigned char k_floor_frag_spv[] = {
#embed "sand_floor.frag.spv"
};
alignas(uint32_t) static const unsigned char k_ui_vert_spv[] = {
#embed "sand_ui.vert.spv"
};
alignas(uint32_t) static const unsigned char k_ui_frag_spv[] = {
#embed "sand_ui.frag.spv"
};
alignas(uint32_t) static const unsigned char k_text_vert_spv[] = {
#embed "sand_text.vert.spv"
};
alignas(uint32_t) static const unsigned char k_text_frag_spv[] = {
#embed "sand_text.frag.spv"
};

typedef struct SandDrawPush {
    uint64_t verts_bda;
    uint64_t specs_bda;
    uint32_t vis_mode;
    int32_t  focused_grain;
    float    turntable_angle;
    float    pad0;
    float    cam_right[4];
    float    cam_up[4];
    float    cam_fwd[4];
    float    cam_pos[4];
} SandDrawPush;

typedef struct FloorPush {
    uint64_t stats_bda;
    int32_t  focused_grain;
    uint32_t grain_count;
    float    cam_right[4];
    float    cam_up[4];
    float    cam_fwd[4];
    float    cam_pos[4];
} FloorPush;

typedef struct UiInst {
    float rect_px[4];
    float fill_rgba[4];
    float border_rgba[4];
    float params[4];
} UiInst;

typedef struct UiPush {
    uint64_t insts_bda;
    uint32_t fb_w;
    uint32_t fb_h;
} UiPush;

typedef struct TextPush {
    uint64_t glyphs_bda;
    uint64_t atlas_bda;
    uint32_t fb_w;
    uint32_t fb_h;
    uint32_t atlas_dim;
    float    pad0;
} TextPush;

static_assert(sizeof(SandDrawPush) == 96u, "SandDrawPush size");
static_assert(offsetof(SandDrawPush, cam_right) == 32u, "SandDrawPush cam_right 16B aligned");
static_assert(sizeof(FloorPush) == 80u, "FloorPush size");
static_assert(offsetof(FloorPush, cam_right) == 16u, "FloorPush cam_right 16B aligned");
static_assert(sizeof(UiInst) == 64u, "UiInst size");
static_assert(sizeof(UiPush) == 16u, "UiPush size");
static_assert(sizeof(TextPush) == 32u, "TextPush size");

static VkPipelineLayout s_grain_layout = VK_NULL_HANDLE;
static VkPipelineLayout s_floor_layout = VK_NULL_HANDLE;
static VkPipelineLayout s_ui_layout    = VK_NULL_HANDLE;
static VkPipelineLayout s_text_layout  = VK_NULL_HANDLE;

static VulkanGfxLive s_grain_pipe = {0};
static VulkanGfxLive s_floor_pipe = {0};
static VulkanGfxLive s_ui_pipe    = {0};
static VulkanGfxLive s_text_pipe  = {0};

static SandFont s_font = {0};

static int make_layout(VulkanContext *vk, uint32_t bytes, VkPipelineLayout *out) {
    VkPushConstantRange pr = {
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset     = 0u,
        .size       = bytes,
    };
    VkPipelineLayoutCreateInfo ci = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1u,
        .pPushConstantRanges    = &pr,
    };
    return (vkCreatePipelineLayout(vk->device, &ci, nullptr, out) == VK_SUCCESS) ? 0 : -1;
}

int sand_renderer_init(VulkanContext *vk) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE) return -1;
    if (make_layout(vk, sizeof(SandDrawPush), &s_grain_layout) != 0 ||
        make_layout(vk, sizeof(FloorPush),    &s_floor_layout) != 0 ||
        make_layout(vk, sizeof(UiPush),       &s_ui_layout)    != 0 ||
        make_layout(vk, sizeof(TextPush),     &s_text_layout)  != 0) {
        sand_renderer_shutdown(vk);
        return -1;
    }

    VulkanGfxPipe p_grain = {
        .vert          = k_grain_vert_spv,
        .vert_bytes    = sizeof k_grain_vert_spv,
        .frag          = k_grain_frag_spv,
        .frag_bytes    = sizeof k_grain_frag_spv,
        .layout        = s_grain_layout,
        .depth_format  = VK_FORMAT_D32_SFLOAT,
        .samples       = VK_SAMPLE_COUNT_1_BIT,
        .cull          = VK_CULL_MODE_NONE, // Double-sided safe for ultra-thin concave shell & mica edges!
        .depth_test    = VK_TRUE,
        .depth_write   = VK_TRUE,
        .depth_compare = VK_COMPARE_OP_GREATER_OR_EQUAL,
        .blend         = VK_FALSE,
    };
    vulkan_gfx_arm(&s_grain_pipe, &p_grain, VK_FORMAT_B8G8R8A8_SRGB, nullptr);

    VulkanGfxPipe p_floor = p_grain;
    p_floor.vert       = k_floor_vert_spv;
    p_floor.vert_bytes = sizeof k_floor_vert_spv;
    p_floor.frag       = k_floor_frag_spv;
    p_floor.frag_bytes = sizeof k_floor_frag_spv;
    p_floor.layout     = s_floor_layout;
    vulkan_gfx_arm(&s_floor_pipe, &p_floor, VK_FORMAT_B8G8R8A8_SRGB, nullptr);

    VulkanGfxPipe p_ui = {
        .vert          = k_ui_vert_spv,
        .vert_bytes    = sizeof k_ui_vert_spv,
        .frag          = k_ui_frag_spv,
        .frag_bytes    = sizeof k_ui_frag_spv,
        .layout        = s_ui_layout,
        .depth_format  = VK_FORMAT_D32_SFLOAT,
        .samples       = VK_SAMPLE_COUNT_1_BIT,
        .cull          = VK_CULL_MODE_NONE,
        .depth_test    = VK_FALSE,
        .depth_write   = VK_FALSE,
        .depth_compare = VK_COMPARE_OP_ALWAYS,
        .blend         = VK_TRUE,
    };
    vulkan_gfx_arm(&s_ui_pipe, &p_ui, VK_FORMAT_B8G8R8A8_SRGB, nullptr);

    VulkanGfxPipe p_text = p_ui;
    p_text.vert       = k_text_vert_spv;
    p_text.vert_bytes = sizeof k_text_vert_spv;
    p_text.frag       = k_text_frag_spv;
    p_text.frag_bytes = sizeof k_text_frag_spv;
    p_text.layout     = s_text_layout;
    vulkan_gfx_arm(&s_text_pipe, &p_text, VK_FORMAT_B8G8R8A8_SRGB, nullptr);

    if (sand_font_init(vk, &s_font) != 0) {
        sand_renderer_shutdown(vk);
        return -1;
    }
    return 0;
}

void sand_renderer_shutdown(VulkanContext *vk) {
    sand_font_shutdown(vk, &s_font);
    if (vk != nullptr) {
        vulkan_gfx_disarm(vk, &s_grain_pipe);
        vulkan_gfx_disarm(vk, &s_floor_pipe);
        vulkan_gfx_disarm(vk, &s_ui_pipe);
        vulkan_gfx_disarm(vk, &s_text_pipe);
        if (vk->device != VK_NULL_HANDLE) {
            if (s_grain_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, s_grain_layout, nullptr);
            if (s_floor_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, s_floor_layout, nullptr);
            if (s_ui_layout    != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, s_ui_layout,    nullptr);
            if (s_text_layout  != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, s_text_layout,  nullptr);
        }
    }
    s_grain_layout = VK_NULL_HANDLE;
    s_floor_layout = VK_NULL_HANDLE;
    s_ui_layout    = VK_NULL_HANDLE;
    s_text_layout  = VK_NULL_HANDLE;
}

static void push_ui(UiInst *buf, uint32_t *n, uint32_t cap,
                    float x, float y, float w, float h,
                    const float fill[4], const float bdr[4],
                    float r, float bdr_px) {
    if (*n >= cap) return;
    buf[(*n)++] = (UiInst){
        .rect_px     = { x, y, w, h },
        .fill_rgba   = { fill[0], fill[1], fill[2], fill[3] },
        .border_rgba = { bdr[0],  bdr[1],  bdr[2],  bdr[3]  },
        .params      = { r, bdr_px, 0.0f, 0.0f },
    };
}

static bool project_to_px(const float wp[3], const float eye[3],
                          const float right[3], const float up[3], const float fwd[3],
                          float tan_hf, float aspect, float fw, float fh,
                          float *out_x, float *out_y) {
    float rel[3] = { wp[0] - eye[0], wp[1] - eye[1], wp[2] - eye[2] };
    float vz = rel[0]*fwd[0] + rel[1]*fwd[1] + rel[2]*fwd[2];
    if (vz <= 0.02f) return false;
    float vx = rel[0]*right[0] + rel[1]*right[1] + rel[2]*right[2];
    float vy = rel[0]*up[0]    + rel[1]*up[1]    + rel[2]*up[2];
    float nx =  vx / (vz * tan_hf * aspect);
    float ny = -vy / (vz * tan_hf);
    if (nx < -0.96f || nx > 0.96f || ny < -0.92f || ny > 0.90f) return false;
    *out_x = (nx * 0.5f + 0.5f) * fw;
    *out_y = (ny * 0.5f + 0.5f) * fh;
    return true;
}

void sand_renderer_draw(VulkanContext *vk, VkCommandBuffer cmd,
                        uint32_t width, uint32_t height,
                        const SandGpuGen *gen,
                        const SandAppConfig *cfg,
                        const SandCamera *cam,
                        float clock_s) {
    if (vk == nullptr || gen == nullptr || !gen->ready || cfg == nullptr || cam == nullptr ||
        width == 0u || height == 0u) {
        return;
    }

    float cy = cosf(cam->yaw),   sy = sinf(cam->yaw);
    float cp = cosf(cam->pitch), sp = sinf(cam->pitch);
    float eye[3] = {
        cam->target[0] + cam->dist * cp * sy,
        cam->target[1] + cam->dist * sp,
        cam->target[2] + cam->dist * cp * cy,
    };
    float fwd[3] = { cam->target[0] - eye[0], cam->target[1] - eye[1], cam->target[2] - eye[2] };
    float fl = sqrtf(fwd[0]*fwd[0] + fwd[1]*fwd[1] + fwd[2]*fwd[2]);
    if (fl < 1.0e-5f) fl = 1.0f;
    fwd[0] /= fl; fwd[1] /= fl; fwd[2] /= fl;

    float right[3] = { -fwd[2], 0.0f, fwd[0] };
    float rl = sqrtf(right[0]*right[0] + right[2]*right[2]);
    if (rl < 1.0e-5f) { right[0] = 1.0f; right[2] = 0.0f; rl = 1.0f; }
    right[0] /= rl; right[2] /= rl;

    float up[3] = {
        right[1]*fwd[2] - right[2]*fwd[1],
        right[2]*fwd[0] - right[0]*fwd[2],
        right[0]*fwd[1] - right[1]*fwd[0],
    };

    const float aspect = (float)width / (float)height;
    const float tan_hf = 0.4040262f;
    const float near_z = 0.005f;

    // 1. Draw Studio Floor & Contact Shadows
    if (vulkan_gfx_bind(vk, cmd, &s_floor_pipe)) {
        FloorPush fp = {
            .stats_bda     = gen->stats_buf.address,
            .focused_grain = cfg->focused_grain,
            .grain_count   = SAND_GRAIN_COUNT,
            .cam_right     = { right[0], right[1], right[2], tan_hf },
            .cam_up        = { up[0],    up[1],    up[2],    aspect },
            .cam_fwd       = { fwd[0],   fwd[1],   fwd[2],   near_z },
            .cam_pos       = { eye[0],   eye[1],   eye[2],   clock_s },
        };
        vkCmdPushConstants(cmd, s_floor_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                           0u, sizeof fp, &fp);
        vkCmdDraw(cmd, 6u, 1u, 0u, 0u);
    }

    // 2. Draw ALL 10 GPU-Generated Sand Grains via GPU vkCmdDrawIndirect!
    if (vulkan_gfx_bind(vk, cmd, &s_grain_pipe)) {
        SandDrawPush sp_p = {
            .verts_bda       = gen->verts_buf.address,
            .specs_bda       = gen->specs_buf.address,
            .vis_mode        = (uint32_t)cfg->vis_mode,
            .focused_grain   = cfg->focused_grain,
            .turntable_angle = cfg->turntable_angle,
            .cam_right       = { right[0], right[1], right[2], tan_hf },
            .cam_up          = { up[0],    up[1],    up[2],    aspect },
            .cam_fwd         = { fwd[0],   fwd[1],   fwd[2],   near_z },
            .cam_pos         = { eye[0],   eye[1],   eye[2],   clock_s },
        };
        vkCmdPushConstants(cmd, s_grain_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                           0u, sizeof sp_p, &sp_p);
        vkCmdDrawIndirect(cmd, gen->indirect_buf.buffer, gen->indirect_buf.offset, 1u, sizeof(SandDrawIndirectGpu));
    }

    // 3. Clean Minimal Inspection HUD + Projected Labels
    UiInst        ui[32];
    uint32_t      ui_n = 0u;
    SandGlyphInst gl[2048];
    uint32_t      gl_n = 0u;

    const float fw = (float)width;
    const float fh = (float)height;
    const float glass[4]   = { 0.045f, 0.056f, 0.074f, 0.78f };
    const float pill_bg[4] = { 0.045f, 0.056f, 0.074f, 0.72f };
    const float bdr_a[4]   = { 0.94f,  0.70f,  0.28f,  0.48f };
    const float bdr_c[4]   = { 0.36f,  0.66f,  0.86f,  0.38f };
    const float col_wht[4] = { 0.94f,  0.96f,  0.99f,  1.00f };
    const float col_dim[4] = { 0.68f,  0.75f,  0.84f,  0.96f };
    const float col_amb[4] = { 1.00f,  0.78f,  0.36f,  1.00f };
    const float col_grn[4] = { 0.44f,  0.94f,  0.64f,  1.00f };

    const bool is_focused = (cfg->focused_grain >= 0 && cfg->focused_grain < (int32_t)SAND_GRAIN_COUNT);
    float card_h = is_focused ? 194.0f : 112.0f;
    push_ui(ui, &ui_n, 32u, 14.0f, 14.0f, 476.0f, card_h, glass, bdr_a, 12.0f, 1.3f);

    sand_font_push(&s_font, gl, &gl_n, 2048u, "GPU 3D SAND GRAIN SHAPE GENERATOR (10 REAL MORPHOLOGIES)",
                   28.0f, 36.0f, 12.5f, SAND_ALIGN_LEFT, col_amb);

    char b0[160];
    snprintf(b0, sizeof b0, "100%% GPU Compute  |  %u Tris (%u/grain)  |  Seed #%u  |  %.2f ms",
             SAND_TOTAL_TRIS, SAND_TRIS_PER_GRAIN, cfg->master_seed, gen->gpu_gen_ms);
    sand_font_push(&s_font, gl, &gl_n, 2048u, b0, 28.0f, 58.0f, 11.8f, SAND_ALIGN_LEFT, col_wht);

    snprintf(b0, sizeof b0, "View: %s  |  Turntable: %s",
             sand_vis_mode_name(cfg->vis_mode), cfg->turntable ? "ON" : "OFF");
    sand_font_push(&s_font, gl, &gl_n, 2048u, b0, 28.0f, 79.0f, 11.8f, SAND_ALIGN_LEFT, col_dim);

    if (is_focused) {
        uint32_t g = (uint32_t)cfg->focused_grain;
        sand_font_push(&s_font, gl, &gl_n, 2048u, sand_archetype_name(g),
                       28.0f, 105.0f, 13.5f, SAND_ALIGN_LEFT, col_amb);
        if (gen->stats_valid) {
            const SandStatsGpu *st = &gen->last_stats[g];
            snprintf(b0, sizeof b0, "GPU Volume: %.3f mm^3  |  Surface Area: %.2f mm^2",
                     st->volume_mm3, st->area_mm2);
            sand_font_push(&s_font, gl, &gl_n, 2048u, b0, 28.0f, 129.0f, 12.0f, SAND_ALIGN_LEFT, col_wht);

            snprintf(b0, sizeof b0, "Specific Surface S_s = A/V: %.2f mm^-1   |   Sphericity Psi: %.3f",
                     st->specific_surf, st->sphericity);
            sand_font_push(&s_font, gl, &gl_n, 2048u, b0, 28.0f, 150.0f, 12.0f, SAND_ALIGN_LEFT, col_grn);

            snprintf(b0, sizeof b0, "Powers Roundness: %s   |   d_eq: %.2f mm",
                     sand_powers_roundness(g), st->equiv_diam_mm);
            sand_font_push(&s_font, gl, &gl_n, 2048u, b0, 28.0f, 171.0f, 11.6f, SAND_ALIGN_LEFT, col_wht);

            snprintf(b0, sizeof b0, "Zingg L:I:S = %.2f : %.2f : %.2f mm (I/L=%.2f, S/I=%.2f) [%s]",
                     st->dim_L_mm, st->dim_I_mm, st->dim_S_mm,
                     st->zingg_IL, st->zingg_SI, sand_zingg_class_name(st->zingg_IL, st->zingg_SI));
            sand_font_push(&s_font, gl, &gl_n, 2048u, b0, 28.0f, 192.0f, 11.0f, SAND_ALIGN_LEFT, col_dim);
        }
    } else {
        sand_font_push(&s_font, gl, &gl_n, 2048u, "Press 1-9, 0 to zoom into any grain  |  Press R to GPU-generate 10 new grains",
                       28.0f, 102.0f, 11.5f, SAND_ALIGN_LEFT, col_grn);
    }

    if (!is_focused) {
        for (uint32_t g = 0u; g < SAND_GRAIN_COUNT; ++g) {
            float lp[3] = { gen->specs_cpu[g].stage_pos[0], 0.002f, gen->specs_cpu[g].stage_pos[2] + 0.118f };
            float px = 0.0f, py = 0.0f;
            if (project_to_px(lp, eye, right, up, fwd, tan_hf, aspect, fw, fh, &px, &py)) {
                const char *lbl = sand_archetype_short(g);
                float tw = sand_font_measure(&s_font, lbl, 11.0f) + 14.0f;
                push_ui(ui, &ui_n, 32u, px - tw * 0.5f, py - 11.0f, tw, 20.0f, pill_bg, bdr_c, 6.0f, 1.0f);
                sand_font_push(&s_font, gl, &gl_n, 2048u, lbl, px, py + 3.0f, 11.0f, SAND_ALIGN_CENTER, col_wht);
            }
        }
    }

    push_ui(ui, &ui_n, 32u, 14.0f, fh - 38.0f, fw - 28.0f, 26.0f, glass, bdr_c, 8.0f, 1.0f);
    sand_font_push(&s_font, gl, &gl_n, 2048u,
                   "Drag: Orbit  |  Wheel: Zoom  |  1-9, 0: Inspect Grain #1-#10  |  A / Tab: All 10  |  Left/Right: Next  |  R: GPU Regenerate  |  V: Simple/Clay/Wire  |  Space: Turntable",
                   fw * 0.5f, fh - 21.0f, 11.5f, SAND_ALIGN_CENTER, col_dim);

    if (ui_n > 0u && vulkan_gfx_bind(vk, cmd, &s_ui_pipe)) {
        BdaSlice sl = bda_alloc_transient(vk, (VkDeviceSize)ui_n * sizeof(UiInst), 16u);
        if (sl.cpu != nullptr && sl.gpu != 0u) {
            memcpy(sl.cpu, ui, (size_t)ui_n * sizeof(UiInst));
            UiPush up_p = { .insts_bda = sl.gpu, .fb_w = width, .fb_h = height };
            vkCmdPushConstants(cmd, s_ui_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                               0u, sizeof up_p, &up_p);
            vkCmdDraw(cmd, 6u, ui_n, 0u, 0u);
        }
    }
    if (gl_n > 0u && s_font.ready && vulkan_gfx_bind(vk, cmd, &s_text_pipe)) {
        BdaSlice sl = bda_alloc_transient(vk, (VkDeviceSize)gl_n * sizeof(SandGlyphInst), 16u);
        if (sl.cpu != nullptr && sl.gpu != 0u) {
            memcpy(sl.cpu, gl, (size_t)gl_n * sizeof(SandGlyphInst));
            TextPush tp = {
                .glyphs_bda = sl.gpu,
                .atlas_bda  = s_font.atlas_buf.address,
                .fb_w       = width,
                .fb_h       = height,
                .atlas_dim  = s_font.atlas_dim,
                .pad0       = 0.0f,
            };
            vkCmdPushConstants(cmd, s_text_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                               0u, sizeof tp, &tp);
            vkCmdDraw(cmd, 6u, gl_n, 0u, 0u);
        }
    }
}
