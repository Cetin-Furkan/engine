#include "render/renderer.h"
#include "render/font.h"
#include "vulkan/bda.h"
#include "vulkan/pipe.h"
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

alignas(uint32_t) static const unsigned char k_part_vert_spv[] = {
#embed "concrete_part.vert.spv"
};
alignas(uint32_t) static const unsigned char k_part_frag_spv[] = {
#embed "concrete_part.frag.spv"
};
alignas(uint32_t) static const unsigned char k_box_vert_spv[] = {
#embed "concrete_box.vert.spv"
};
alignas(uint32_t) static const unsigned char k_box_frag_spv[] = {
#embed "concrete_box.frag.spv"
};
alignas(uint32_t) static const unsigned char k_ui_vert_spv[] = {
#embed "concrete_ui.vert.spv"
};
alignas(uint32_t) static const unsigned char k_ui_frag_spv[] = {
#embed "concrete_ui.frag.spv"
};
alignas(uint32_t) static const unsigned char k_text_vert_spv[] = {
#embed "concrete_text.vert.spv"
};
alignas(uint32_t) static const unsigned char k_text_frag_spv[] = {
#embed "concrete_text.frag.spv"
};

typedef struct PartDrawPush {
    uint64_t particles_bda;
    uint64_t fields_bda;
    uint64_t mats_bda;
    uint32_t particle_count;
    uint32_t vis_mode;
    uint32_t slice_axis;
    float    slice_pos;
    float    vis_scale_pa;
    uint32_t pad0;
    float    cam_right[4];
    float    cam_up[4];
    float    cam_fwd[4];
    float    cam_pos[4];
} PartDrawPush;

typedef struct BoxVert {
    float pos[3];
    float pad0;
    float nrm[3];
    float pad1;
    float rgba[4];
} BoxVert;

typedef struct BoxPush {
    uint64_t verts_bda;
    uint64_t pad0;
    float    cam_right[4];
    float    cam_up[4];
    float    cam_fwd[4];
    float    cam_pos[4];
} BoxPush;

typedef struct UiInst {
    float rect_px[4];
    float fill_rgba[4];
    float border_rgba[4];
    float params[4];
} UiInst;

typedef struct UiPush {
    uint64_t insts_bda;
    uint64_t hist_bda;
    uint64_t sensor_bda;
    uint32_t fb_w;
    uint32_t fb_h;
    float    pad0;
    float    pad1;
} UiPush;

typedef struct TextPush {
    uint64_t glyphs_bda;
    uint64_t atlas_bda;
    uint32_t fb_w;
    uint32_t fb_h;
    uint32_t atlas_dim;
    float    spread_px;
} TextPush;

static_assert(sizeof(PartDrawPush) == 112u, "PartDrawPush size");
static_assert(offsetof(PartDrawPush, cam_right) == 48u, "PartDrawPush cam_right 16B aligned");
static_assert(sizeof(BoxVert)      == 48u,  "BoxVert size");
static_assert(sizeof(BoxPush)      == 80u,  "BoxPush size");
static_assert(offsetof(BoxPush, cam_right) == 16u, "BoxPush cam_right 16B aligned");
static_assert(sizeof(UiInst)       == 64u,  "UiInst size");
static_assert(sizeof(UiPush)       == 40u,  "UiPush size");
static_assert(sizeof(TextPush)     == 32u,  "TextPush size");

static VkPipelineLayout s_part_layout = VK_NULL_HANDLE;
static VkPipelineLayout s_box_layout  = VK_NULL_HANDLE;
static VkPipelineLayout s_ui_layout   = VK_NULL_HANDLE;
static VkPipelineLayout s_text_layout = VK_NULL_HANDLE;

static VulkanGfxLive s_part_pipe = {0};
static VulkanGfxLive s_box_pipe  = {0};
static VulkanGfxLive s_ui_pipe   = {0};
static VulkanGfxLive s_text_pipe = {0};

static ConcreteFont s_font = {0};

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

int concrete_renderer_init(VulkanContext *vk) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE) {
        return -1;
    }
    if (make_layout(vk, sizeof(PartDrawPush), &s_part_layout) != 0 ||
        make_layout(vk, sizeof(BoxPush),      &s_box_layout)  != 0 ||
        make_layout(vk, sizeof(UiPush),       &s_ui_layout)   != 0 ||
        make_layout(vk, sizeof(TextPush),     &s_text_layout) != 0) {
        concrete_renderer_shutdown(vk);
        return -1;
    }

    VulkanGfxPipe p3d = {
        .vert          = k_part_vert_spv,
        .vert_bytes    = sizeof k_part_vert_spv,
        .frag          = k_part_frag_spv,
        .frag_bytes    = sizeof k_part_frag_spv,
        .layout        = s_part_layout,
        .depth_format  = VK_FORMAT_D32_SFLOAT,
        .samples       = VK_SAMPLE_COUNT_1_BIT,
        .cull          = VK_CULL_MODE_NONE,
        .depth_test    = VK_TRUE,
        .depth_write   = VK_TRUE,
        .depth_compare = VK_COMPARE_OP_GREATER_OR_EQUAL,
        .blend         = VK_FALSE,
    };
    vulkan_gfx_arm(&s_part_pipe, &p3d, VK_FORMAT_B8G8R8A8_SRGB, nullptr);

    VulkanGfxPipe b3d = p3d;
    b3d.vert       = k_box_vert_spv;
    b3d.vert_bytes = sizeof k_box_vert_spv;
    b3d.frag       = k_box_frag_spv;
    b3d.frag_bytes = sizeof k_box_frag_spv;
    b3d.cull       = VK_CULL_MODE_NONE;
    b3d.blend      = VK_TRUE;
    vulkan_gfx_arm(&s_box_pipe, &b3d, VK_FORMAT_B8G8R8A8_SRGB, nullptr);

    VulkanGfxPipe u2d = {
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
    vulkan_gfx_arm(&s_ui_pipe, &u2d, VK_FORMAT_B8G8R8A8_SRGB, nullptr);

    VulkanGfxPipe t2d = u2d;
    t2d.vert       = k_text_vert_spv;
    t2d.vert_bytes = sizeof k_text_vert_spv;
    t2d.frag       = k_text_frag_spv;
    t2d.frag_bytes = sizeof k_text_frag_spv;
    t2d.layout     = s_text_layout;
    vulkan_gfx_arm(&s_text_pipe, &t2d, VK_FORMAT_B8G8R8A8_SRGB, nullptr);

    if (concrete_font_init(vk, &s_font) != 0) {
        concrete_renderer_shutdown(vk);
        return -1;
    }
    return 0;
}

void concrete_renderer_shutdown(VulkanContext *vk) {
    concrete_font_shutdown(vk, &s_font);
    if (vk != nullptr) {
        vulkan_gfx_disarm(vk, &s_part_pipe);
        vulkan_gfx_disarm(vk, &s_box_pipe);
        vulkan_gfx_disarm(vk, &s_ui_pipe);
        vulkan_gfx_disarm(vk, &s_text_pipe);
        if (vk->device != VK_NULL_HANDLE) {
            if (s_part_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, s_part_layout, nullptr);
            if (s_box_layout  != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, s_box_layout,  nullptr);
            if (s_ui_layout   != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, s_ui_layout,   nullptr);
            if (s_text_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, s_text_layout, nullptr);
        }
    }
    s_part_layout = VK_NULL_HANDLE;
    s_box_layout  = VK_NULL_HANDLE;
    s_ui_layout   = VK_NULL_HANDLE;
    s_text_layout = VK_NULL_HANDLE;
}

static void push_quad(BoxVert *out, uint32_t *n, uint32_t cap,
                      const float a[3], const float b[3], const float c[3], const float d[3],
                      const float nrm[3], const float rgba[4]) {
    if (*n + 6u > cap) return;
    BoxVert va = { .pos = {a[0],a[1],a[2]}, .nrm = {nrm[0],nrm[1],nrm[2]}, .rgba = {rgba[0],rgba[1],rgba[2],rgba[3]} };
    BoxVert vb = { .pos = {b[0],b[1],b[2]}, .nrm = {nrm[0],nrm[1],nrm[2]}, .rgba = {rgba[0],rgba[1],rgba[2],rgba[3]} };
    BoxVert vc = { .pos = {c[0],c[1],c[2]}, .nrm = {nrm[0],nrm[1],nrm[2]}, .rgba = {rgba[0],rgba[1],rgba[2],rgba[3]} };
    BoxVert vd = { .pos = {d[0],d[1],d[2]}, .nrm = {nrm[0],nrm[1],nrm[2]}, .rgba = {rgba[0],rgba[1],rgba[2],rgba[3]} };
    out[(*n)++] = va; out[(*n)++] = vb; out[(*n)++] = vc;
    out[(*n)++] = va; out[(*n)++] = vc; out[(*n)++] = vd;
}

static void push_aabb(BoxVert *out, uint32_t *n, uint32_t cap,
                      float x0, float y0, float z0, float x1, float y1, float z1,
                      const float rgba[4]) {
    float p000[3] = {x0,y0,z0}, p100[3] = {x1,y0,z0}, p110[3] = {x1,y1,z0}, p010[3] = {x0,y1,z0};
    float p001[3] = {x0,y0,z1}, p101[3] = {x1,y0,z1}, p111[3] = {x1,y1,z1}, p011[3] = {x0,y1,z1};
    const float up[3]={0,1,0}, dn[3]={0,-1,0}, ft[3]={0,0,1}, bk[3]={0,0,-1}, rt[3]={1,0,0}, lt[3]={-1,0,0};
    push_quad(out, n, cap, p010, p110, p111, p011, up, rgba);
    push_quad(out, n, cap, p001, p101, p100, p000, dn, rgba);
    push_quad(out, n, cap, p001, p101, p111, p011, ft, rgba);
    push_quad(out, n, cap, p100, p000, p010, p110, bk, rgba);
    push_quad(out, n, cap, p101, p100, p110, p111, rt, rgba);
    push_quad(out, n, cap, p000, p001, p011, p010, lt, rgba);
}

static void push_ui(UiInst *buf, uint32_t *n, uint32_t cap,
                    float x, float y, float w, float h,
                    const float fill[4], const float bdr[4],
                    float r, float bdr_px, float kind, float extra) {
    if (*n >= cap) return;
    buf[(*n)++] = (UiInst){
        .rect_px     = { x, y, w, h },
        .fill_rgba   = { fill[0], fill[1], fill[2], fill[3] },
        .border_rgba = { bdr[0],  bdr[1],  bdr[2],  bdr[3]  },
        .params      = { r, bdr_px, kind, extra },
    };
}

void concrete_renderer_draw(VulkanContext *vk, VkCommandBuffer cmd,
                            uint32_t width, uint32_t height,
                            const ConcreteGpuSim *sim,
                            const ConcreteConfig *cfg,
                            const ConcreteCamera *cam,
                            float clock_s) {
    if (vk == nullptr || sim == nullptr || !sim->ready || cfg == nullptr || cam == nullptr ||
        width == 0u || height == 0u) {
        return;
    }

    // Build orthonormal 3D camera basis
    float cy = cosf(cam->yaw),   sy = sinf(cam->yaw);
    float cp = cosf(cam->pitch), sp = sinf(cam->pitch);
    float eye[3] = {
        cam->target[0] + cam->dist * cp * sy,
        cam->target[1] + cam->dist * sp,
        cam->target[2] + cam->dist * cp * cy,
    };
    float fwd[3] = { cam->target[0] - eye[0], cam->target[1] - eye[1], cam->target[2] - eye[2] };
    float fl = sqrtf(fwd[0]*fwd[0] + fwd[1]*fwd[1] + fwd[2]*fwd[2]);
    fwd[0] /= fl; fwd[1] /= fl; fwd[2] /= fl;

    // right = normalize(cross(fwd, (0,1,0)))
    float right[3] = { -fwd[2], 0.0f, fwd[0] };
    float rl = sqrtf(right[0]*right[0] + right[2]*right[2]);
    if (rl < 1.0e-5f) { right[0] = 1.0f; right[2] = 0.0f; rl = 1.0f; }
    right[0] /= rl; right[2] /= rl;

    // up = cross(right, fwd)
    float up[3] = {
        right[1]*fwd[2] - right[2]*fwd[1],
        right[2]*fwd[0] - right[0]*fwd[2],
        right[0]*fwd[1] - right[1]*fwd[0],
    };

    const float aspect  = (float)width / (float)height;
    const float tan_hf  = 0.4452287f; // tan(24 deg) -> 48 deg clean studio FOV
    const float near_z  = 0.01f;

    const ConcreteSensorGpu *sen = &sim->last_sensor;
    const float bot_kn   = (float)sen->bot_force_n_i * 0.001f;
    const float top_kn   = (float)sen->top_force_n_i * 0.001f;
    const float peak_kn  = (cfg->load_mode == LOAD_CRUSH_1200KN) ? fmaxf(cfg->target_kn, 1200.0f) : cfg->target_kn;
    // Scale heatmap to expected nominal pressure (~peak_kn / 0.04 m^2 * 1.65 for reflection/gravel peaks!)
    const float vis_scale_pa = fmaxf((peak_kn * 1000.0f / k_concrete_area_m2) * 1.45f, 3.0e5f);

    // 1. Draw Immovable Ultra-Hard Bottom Anvil & Top Hydraulic Steel Press Platen
    {
        BoxVert verts[256];
        uint32_t vn = 0u;
        const float anvil_c[4]  = { 0.16f, 0.19f, 0.24f, 1.0f };
        const float base_c[4]   = { 0.09f, 0.11f, 0.14f, 1.0f };
        const float platen_c[4] = { 0.30f, 0.35f, 0.42f, 1.0f };
        const float ram_c[4]    = { 0.42f, 0.48f, 0.56f, 1.0f };

        // Immovable hardened tungsten-carbide bottom anvil directly beneath y = 0.000
        push_aabb(verts, &vn, 256u, -0.17f, -0.036f, -0.17f, 0.17f, 0.000f, 0.17f, anvil_c);
        push_aabb(verts, &vn, 256u, -0.22f, -0.064f, -0.22f, 0.22f, -0.036f, 0.22f, base_c);

        // Hydraulic steel top pressure platen descending onto the 20 cm concrete block!
        float py = (sen->platen_y > 0.10f) ? sen->platen_y : k_concrete_size_m;
        float pz_hi = (cfg->slice_axis == 0u) ? fminf(cfg->slice_pos + 0.004f, 0.125f) : 0.125f;
        push_aabb(verts, &vn, 256u, -0.125f, py + 0.001f, -0.125f, 0.125f, py + 0.026f, pz_hi, platen_c);
        push_aabb(verts, &vn, 256u, -0.048f, py + 0.026f, -0.048f, 0.048f, py + 0.115f, fminf(0.048f, pz_hi), ram_c);

        BdaSlice sl = bda_alloc_transient(vk, (VkDeviceSize)vn * sizeof(BoxVert), 16u);
        if (sl.cpu != nullptr && sl.gpu != 0u && vulkan_gfx_bind(vk, cmd, &s_box_pipe)) {
            memcpy(sl.cpu, verts, (size_t)vn * sizeof(BoxVert));
            float aglow = fminf(bot_kn / fmaxf(peak_kn, 25.0f), 1.4f);
            BoxPush bp = {
                .verts_bda = sl.gpu,
                .cam_right = { right[0], right[1], right[2], tan_hf },
                .cam_up    = { up[0],    up[1],    up[2],    aspect },
                .cam_fwd   = { fwd[0],   fwd[1],   fwd[2],   near_z },
                .cam_pos   = { eye[0],   eye[1],   eye[2],   aglow  },
            };
            vkCmdPushConstants(cmd, s_box_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                               0u, sizeof bp, &bp);
            vkCmdDraw(cmd, vn, 1u, 0u, 0u);
        }
    }

    // 2. Draw 13,824 Sliceable 3D Ray-Cast Concrete Particles (exact Reverse-Z SV_Depth!)
    if (vulkan_gfx_bind(vk, cmd, &s_part_pipe)) {
        PartDrawPush pp = {
            .particles_bda  = sim->particles_buf.address,
            .fields_bda     = sim->fields_buf.address,
            .mats_bda       = sim->mats_buf.address,
            .particle_count = sim->particle_count,
            .vis_mode       = (uint32_t)cfg->vis_mode,
            .slice_axis     = cfg->slice_axis,
            .slice_pos      = cfg->slice_pos,
            .vis_scale_pa   = vis_scale_pa,
            .cam_right      = { right[0], right[1], right[2], tan_hf },
            .cam_up         = { up[0],    up[1],    up[2],    aspect },
            .cam_fwd        = { fwd[0],   fwd[1],   fwd[2],   near_z },
            .cam_pos        = { eye[0],   eye[1],   eye[2],   clock_s },
        };
        vkCmdPushConstants(cmd, s_part_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                           0u, sizeof pp, &pp);
        vkCmdDraw(cmd, 6u, sim->particle_count, 0u, 0u);
    }

    // 3. Draw Crisp Scientific HUD + Live GPU-Direct Acoustic Oscilloscope
    UiInst            ui[32];
    uint32_t          ui_n = 0u;
    ConcreteGlyphInst gl[2048];
    uint32_t          gl_n = 0u;

    const float fw = (float)width;
    const float fh = (float)height;
    const float glass[4]  = { 0.055f, 0.072f, 0.098f, 0.84f };
    const float bdr_c[4]  = { 0.24f,  0.66f,  0.84f,  0.48f };
    const float bdr_a[4]  = { 0.96f,  0.60f,  0.22f,  0.55f };

    const float col_cyan[4]  = { 0.26f, 0.90f, 0.98f, 1.0f };
    const float col_amber[4] = { 0.98f, 0.68f, 0.24f, 1.0f };
    const float col_grn[4]   = { 0.30f, 0.92f, 0.62f, 1.0f };
    const float col_red[4]   = { 0.98f, 0.38f, 0.28f, 1.0f };
    const float col_wht[4]   = { 0.94f, 0.96f, 0.99f, 1.0f };
    const float col_dim[4]   = { 0.66f, 0.74f, 0.82f, 0.96f };

    // Top-Left Panel: 20cm Concrete Mesostructure & Mode Specs
    push_ui(ui, &ui_n, 32u, 14.0f, 14.0f, 434.0f, 198.0f, glass, bdr_c, 14.0f, 1.4f, 0.0f, 0.0f);
    concrete_font_push(&s_font, gl, &gl_n, 2048u, "MESOSCALE CONCRETE ELASTODYNAMICS (OSB-PD)",
                       28.0f, 36.0f, 13.5f, CALIGN_LEFT, col_cyan);
    char b0[128];
    snprintf(b0, sizeof b0, "20x20x20 cm Cube  |  %u pts  |  %u Bonds (%u ITZ)",
             sim->particle_count, sim->total_bonds, sim->itz_bond_count);
    concrete_font_push(&s_font, gl, &gl_n, 2048u, b0, 28.0f, 58.0f, 13.0f, CALIGN_LEFT, col_wht);

    snprintf(b0, sizeof b0, "Preset: %s", concrete_preset_name(cfg->preset));
    concrete_font_push(&s_font, gl, &gl_n, 2048u, b0, 28.0f, 79.0f, 12.5f, CALIGN_LEFT, col_amber);

    snprintf(b0, sizeof b0, "P-Wave c_p: Gravel %.0f | Sand %.0f | Cement %.0f m/s",
             sim->mats[PHASE_GRAVEL].c_p, sim->mats[PHASE_SAND].c_p, sim->mats[PHASE_CEMENT].c_p);
    concrete_font_push(&s_font, gl, &gl_n, 2048u, b0, 28.0f, 99.0f, 12.5f, CALIGN_LEFT, col_grn);

    snprintf(b0, sizeof b0, "Phases: Gravel %.0f%% (%u stones) | Sand %.0f%% | Cement %.0f%%",
             sim->gravel_frac * 100.0f, sim->gravel_stone_count,
             sim->sand_frac * 100.0f, sim->cement_frac * 100.0f);
    concrete_font_push(&s_font, gl, &gl_n, 2048u, b0, 28.0f, 119.0f, 12.0f, CALIGN_LEFT, col_dim);

    snprintf(b0, sizeof b0, "Load: %s (Target %.0f kN)", concrete_load_mode_name(cfg->load_mode), cfg->target_kn);
    concrete_font_push(&s_font, gl, &gl_n, 2048u, b0, 28.0f, 141.0f, 12.5f, CALIGN_LEFT, col_wht);

    snprintf(b0, sizeof b0, "View: %s", concrete_vis_mode_name(cfg->vis_mode));
    concrete_font_push(&s_font, gl, &gl_n, 2048u, b0, 28.0f, 161.0f, 12.5f, CALIGN_LEFT, col_cyan);

    const char *saxis = (cfg->slice_axis == 0u) ? "Z-Cutaway"
                      : (cfg->slice_axis == 1u) ? "X-Cutaway"
                      : (cfg->slice_axis == 2u) ? "Y-Horizontal" : "Full 3D";
    snprintf(b0, sizeof b0, "Slice: %s @ %+.1f cm  |  dt=%.2f us  |  %ux Substeps %s",
             saxis, cfg->slice_pos * 100.0f, cfg->dt_s * 1.0e6f,
             cfg->substeps_per_frame, cfg->paused ? "[PAUSED]" : "[LIVE]");
    concrete_font_push(&s_font, gl, &gl_n, 2048u, b0, 28.0f, 182.0f, 12.0f, CALIGN_LEFT, col_dim);

    // Top-Right Panel: Live Autonomous GPU Acoustic Wave Sensors!
    float rx = fw - 384.0f;
    push_ui(ui, &ui_n, 32u, rx, 14.0f, 370.0f, 224.0f, glass, bdr_a, 14.0f, 1.4f, 0.0f, 0.0f);
    concrete_font_push(&s_font, gl, &gl_n, 2048u, "GPU ACOUSTIC WAVE & ANVIL SENSORS",
                       rx + 14.0f, 36.0f, 13.5f, CALIGN_LEFT, col_amber);

    float sim_us = sen->sim_time_s * 1.0e6f;
    snprintf(b0, sizeof b0, "Physical Time:  %7.2f us   (Substep #%u)", sim_us, sen->step_counter);
    concrete_font_push(&s_font, gl, &gl_n, 2048u, b0, rx + 14.0f, 59.0f, 13.5f, CALIGN_LEFT, col_wht);

    snprintf(b0, sizeof b0, "Top Press Load: %6.1f kN   (%.2f MPa)", top_kn, top_kn * 0.025f);
    concrete_font_push(&s_font, gl, &gl_n, 2048u, b0, rx + 14.0f, 82.0f, 13.5f, CALIGN_LEFT, col_cyan);

    snprintf(b0, sizeof b0, "Bottom Anvil:   %6.1f kN   (%.2f MPa Reflected)", bot_kn, bot_kn * 0.025f);
    concrete_font_push(&s_font, gl, &gl_n, 2048u, b0, rx + 14.0f, 105.0f, 13.5f, CALIGN_LEFT, col_amber);

    if (sen->arrival_step_u > 0u) {
        float arr_us = (float)sen->arrival_step_u * cfg->dt_s * 1.0e6f;
        float eff_cp = k_concrete_size_m / fmaxf(arr_us * 1.0e-6f, 1.0e-9f);
        snprintf(b0, sizeof b0, "Bottom Arrival: %5.2f us  ->  c_p(eff) = %.0f m/s", arr_us, eff_cp);
        concrete_font_push(&s_font, gl, &gl_n, 2048u, b0, rx + 14.0f, 129.0f, 13.0f, CALIGN_LEFT, col_grn);
    } else {
        concrete_font_push(&s_font, gl, &gl_n, 2048u, "Bottom Arrival: Wave traveling downward...",
                           rx + 14.0f, 129.0f, 13.0f, CALIGN_LEFT, col_dim);
    }

    float gb_avg = (sen->gravel_bot_cnt_u > 0u) ? ((float)sen->gravel_bot_kpa_u / (float)sen->gravel_bot_cnt_u) : 0.0f;
    float mm_avg = (sen->mortar_mid_cnt_u > 0u) ? ((float)sen->mortar_mid_kpa_u / (float)sen->mortar_mid_cnt_u) : 0.0f;
    if (mm_avg > 10.0f) {
        snprintf(b0, sizeof b0, "Gravel-Bottom Wave Lead: %.2fx (%.2f vs %.2f MPa)",
                 gb_avg / mm_avg, gb_avg * 0.001f, mm_avg * 0.001f);
    } else {
        snprintf(b0, sizeof b0, "Gravel-Bottom Wave Lead: awaiting mid-wave...");
    }
    concrete_font_push(&s_font, gl, &gl_n, 2048u, b0, rx + 14.0f, 152.0f, 12.5f, CALIGN_LEFT, col_grn);

    float max_mpa = (float)sen->max_pressure_kpa_u * 0.001f;
    snprintf(b0, sizeof b0, "Peak Internal Stress: %.2f MPa", max_mpa);
    concrete_font_push(&s_font, gl, &gl_n, 2048u, b0, rx + 14.0f, 175.0f, 12.5f, CALIGN_LEFT, col_wht);

    float dmg_pct = (sim->total_bonds > 0u) ? (100.0f * (float)sen->broken_bonds_u / (float)sim->total_bonds) : 0.0f;
    snprintf(b0, sizeof b0, "Plastic Yield Bonds: %u   |   Cracked: %.2f%%", sen->yielded_bonds_u, dmg_pct);
    concrete_font_push(&s_font, gl, &gl_n, 2048u, b0, rx + 14.0f, 198.0f, 12.5f, CALIGN_LEFT,
                       dmg_pct > 0.5f ? col_red : col_dim);

    // Pressure Scale Colorbar inside Top-Right Panel
    push_ui(ui, &ui_n, 32u, rx + 14.0f, 211.0f, 342.0f, 12.0f, glass, bdr_c, 6.0f, 1.0f, 1.0f, 0.0f);
    snprintf(b0, sizeof b0, "0 MPa");
    concrete_font_push(&s_font, gl, &gl_n, 2048u, b0, rx + 14.0f, 234.0f, 10.5f, CALIGN_LEFT, col_dim);
    snprintf(b0, sizeof b0, "%.1f+ MPa", vis_scale_pa * 1.0e-6f);
    concrete_font_push(&s_font, gl, &gl_n, 2048u, b0, rx + 356.0f, 234.0f, 10.5f, CALIGN_RIGHT, col_dim);

    // Bottom-Right Live GPU-Direct Oscilloscope (Top Load [Cyan] vs Reflected Bottom Anvil [Amber]!)
    float ox = fw - 384.0f;
    float oy = fh - 178.0f;
    push_ui(ui, &ui_n, 32u, ox, oy, 370.0f, 134.0f, glass, bdr_c, 12.0f, 1.3f, 2.0f, peak_kn * 1.85f);
    concrete_font_push(&s_font, gl, &gl_n, 2048u, "OSCILLOSCOPE: TOP LOAD (CYAN) vs BOTTOM REFLECTION (AMBER)",
                       ox + 10.0f, oy - 6.0f, 10.5f, CALIGN_LEFT, col_dim);

    // Bottom Controls Strip
    push_ui(ui, &ui_n, 32u, 14.0f, fh - 38.0f, fw - 28.0f, 26.0f, glass, bdr_c, 8.0f, 1.0f, 0.0f, 0.0f);
    concrete_font_push(&s_font, gl, &gl_n, 2048u,
                       "RDrag: Orbit  |  Wheel: Zoom  |  [ / ]: Slide Cut  |  C: Slice Axis  |  1-5: View  |  P: Load Mode  |  M: Material  |  Up/Dn: kN  |  T: Speed  |  Space: Pause  |  S: Step  |  R: Reset",
                       fw * 0.5f, fh - 21.0f, 11.5f, CALIGN_CENTER, col_dim);

    // Flush UI & Text batches
    if (ui_n > 0u && vulkan_gfx_bind(vk, cmd, &s_ui_pipe)) {
        BdaSlice sl = bda_alloc_transient(vk, (VkDeviceSize)ui_n * sizeof(UiInst), 16u);
        if (sl.cpu != nullptr && sl.gpu != 0u) {
            memcpy(sl.cpu, ui, (size_t)ui_n * sizeof(UiInst));
            UiPush up_p = {
                .insts_bda  = sl.gpu,
                .hist_bda   = sim->hist_buf.address,
                .sensor_bda = sim->sensor_buf.address,
                .fb_w       = width,
                .fb_h       = height,
            };
            vkCmdPushConstants(cmd, s_ui_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                               0u, sizeof up_p, &up_p);
            vkCmdDraw(cmd, 6u, ui_n, 0u, 0u);
        }
    }

    if (gl_n > 0u && s_font.ready && vulkan_gfx_bind(vk, cmd, &s_text_pipe)) {
        BdaSlice sl = bda_alloc_transient(vk, (VkDeviceSize)gl_n * sizeof(ConcreteGlyphInst), 16u);
        if (sl.cpu != nullptr && sl.gpu != 0u) {
            memcpy(sl.cpu, gl, (size_t)gl_n * sizeof(ConcreteGlyphInst));
            TextPush tp = {
                .glyphs_bda = sl.gpu,
                .atlas_bda  = s_font.atlas_buf.address,
                .fb_w       = width,
                .fb_h       = height,
                .atlas_dim  = s_font.atlas_dim,
                .spread_px  = 0.0f,
            };
            vkCmdPushConstants(cmd, s_text_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                               0u, sizeof tp, &tp);
            vkCmdDraw(cmd, 6u, gl_n, 0u, 0u);
        }
    }
}
