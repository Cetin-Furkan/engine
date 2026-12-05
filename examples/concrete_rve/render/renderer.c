#include "render/renderer.h"
#include "render/font.h"
#include "vulkan/bda.h"
#include "vulkan/pipe.h"
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

alignas(uint32_t) static const unsigned char k_grain_vert_spv[] = {
#embed "rve_grain.vert.spv"
};
alignas(uint32_t) static const unsigned char k_grain_frag_spv[] = {
#embed "rve_grain.frag.spv"
};
alignas(uint32_t) static const unsigned char k_binder_vert_spv[] = {
#embed "rve_binder.vert.spv"
};
alignas(uint32_t) static const unsigned char k_binder_frag_spv[] = {
#embed "rve_binder.frag.spv"
};
alignas(uint32_t) static const unsigned char k_box_vert_spv[] = {
#embed "rve_box.vert.spv"
};
alignas(uint32_t) static const unsigned char k_box_frag_spv[] = {
#embed "rve_box.frag.spv"
};
alignas(uint32_t) static const unsigned char k_ui_vert_spv[] = {
#embed "rve_ui.vert.spv"
};
alignas(uint32_t) static const unsigned char k_ui_frag_spv[] = {
#embed "rve_ui.frag.spv"
};
alignas(uint32_t) static const unsigned char k_text_vert_spv[] = {
#embed "rve_text.vert.spv"
};
alignas(uint32_t) static const unsigned char k_text_frag_spv[] = {
#embed "rve_text.frag.spv"
};

typedef struct RveGrainDrawPush {
    uint64_t verts_bda;
    uint64_t grains_bda;
    uint64_t specs_bda;
    uint32_t grain_count;
    uint32_t vis_mode;
    uint32_t slice_axis;
    float    slice_pos;
    uint32_t pad_align[2];
    float    cam_right[4];
    float    cam_up[4];
    float    cam_fwd[4];
    float    cam_pos[4];
} RveGrainDrawPush;

typedef struct RveBinderDrawPush {
    uint64_t nodes_bda;
    uint64_t fields_bda;
    uint32_t node_count;
    uint32_t vis_mode;
    uint32_t slice_axis;
    float    slice_pos;
    float    vis_scale_pa;
    uint32_t pad0;
    uint32_t pad_align[2];
    float    cam_right[4];
    float    cam_up[4];
    float    cam_fwd[4];
    float    cam_pos[4];
} RveBinderDrawPush;

typedef struct RveBoxInst {
    float center_kind[4];
    float half_ext[4];
    float rgba[4];
    float params[4];
} RveBoxInst;

typedef struct RveBoxPush {
    uint64_t insts_bda;
    uint32_t pad0;
    uint32_t pad1;
    float    cam_right[4];
    float    cam_up[4];
    float    cam_fwd[4];
    float    cam_pos[4];
} RveBoxPush;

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

static_assert(sizeof(RveGrainDrawPush) == 112u, "RveGrainDrawPush size");
static_assert(offsetof(RveGrainDrawPush, cam_right) == 48u, "cam_right align");
static_assert(sizeof(RveBinderDrawPush) == 112u, "RveBinderDrawPush size");
static_assert(offsetof(RveBinderDrawPush, cam_right) == 48u, "cam_right align");
static_assert(sizeof(RveBoxInst) == 64u, "RveBoxInst size");
static_assert(sizeof(RveBoxPush) == 80u, "RveBoxPush size");
static_assert(offsetof(RveBoxPush, cam_right) == 16u, "cam_right align");
static_assert(sizeof(UiInst) == 64u, "UiInst size");
static_assert(sizeof(UiPush) == 16u, "UiPush size");
static_assert(sizeof(TextPush) == 32u, "TextPush size");

static VkPipelineLayout s_grain_layout  = VK_NULL_HANDLE;
static VkPipelineLayout s_binder_layout = VK_NULL_HANDLE;
static VkPipelineLayout s_box_layout    = VK_NULL_HANDLE;
static VkPipelineLayout s_ui_layout     = VK_NULL_HANDLE;
static VkPipelineLayout s_text_layout   = VK_NULL_HANDLE;

static VulkanGfxLive s_grain_pipe      = {0};
static VulkanGfxLive s_binder_pipe     = {0};
static VulkanGfxLive s_box_opaque_pipe = {0};
static VulkanGfxLive s_box_glass_pipe  = {0};
static VulkanGfxLive s_ui_pipe         = {0};
static VulkanGfxLive s_text_pipe       = {0};

static RveFont s_font = {0};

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

int rve_renderer_init(VulkanContext *vk) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE) return -1;
    if (make_layout(vk, sizeof(RveGrainDrawPush),  &s_grain_layout)  != 0 ||
        make_layout(vk, sizeof(RveBinderDrawPush), &s_binder_layout) != 0 ||
        make_layout(vk, sizeof(RveBoxPush),        &s_box_layout)    != 0 ||
        make_layout(vk, sizeof(UiPush),            &s_ui_layout)     != 0 ||
        make_layout(vk, sizeof(TextPush),          &s_text_layout)   != 0) {
        rve_renderer_shutdown(vk);
        return -1;
    }

    VulkanGfxPipe pg = {
        .vert = k_grain_vert_spv, .vert_bytes = sizeof k_grain_vert_spv,
        .frag = k_grain_frag_spv, .frag_bytes = sizeof k_grain_frag_spv,
        .layout = s_grain_layout, .depth_format = VK_FORMAT_D32_SFLOAT,
        .samples = VK_SAMPLE_COUNT_1_BIT, .cull = VK_CULL_MODE_NONE,
        .depth_test = VK_TRUE, .depth_write = VK_TRUE,
        .depth_compare = VK_COMPARE_OP_GREATER_OR_EQUAL, .blend = VK_FALSE,
    };
    vulkan_gfx_arm(&s_grain_pipe, &pg, VK_FORMAT_B8G8R8A8_SRGB, nullptr);

    VulkanGfxPipe pb = pg;
    pb.vert = k_binder_vert_spv; pb.vert_bytes = sizeof k_binder_vert_spv;
    pb.frag = k_binder_frag_spv; pb.frag_bytes = sizeof k_binder_frag_spv;
    pb.layout = s_binder_layout;
    vulkan_gfx_arm(&s_binder_pipe, &pb, VK_FORMAT_B8G8R8A8_SRGB, nullptr);

    VulkanGfxPipe pbo = pg;
    pbo.vert = k_box_vert_spv; pbo.vert_bytes = sizeof k_box_vert_spv;
    pbo.frag = k_box_frag_spv; pbo.frag_bytes = sizeof k_box_frag_spv;
    pbo.layout = s_box_layout;
    vulkan_gfx_arm(&s_box_opaque_pipe, &pbo, VK_FORMAT_B8G8R8A8_SRGB, nullptr);

    VulkanGfxPipe pbg = pbo;
    pbg.cull = VK_CULL_MODE_BACK_BIT; pbg.depth_write = VK_FALSE; pbg.blend = VK_TRUE;
    vulkan_gfx_arm(&s_box_glass_pipe, &pbg, VK_FORMAT_B8G8R8A8_SRGB, nullptr);

    VulkanGfxPipe pui = {
        .vert = k_ui_vert_spv, .vert_bytes = sizeof k_ui_vert_spv,
        .frag = k_ui_frag_spv, .frag_bytes = sizeof k_ui_frag_spv,
        .layout = s_ui_layout, .depth_format = VK_FORMAT_D32_SFLOAT,
        .samples = VK_SAMPLE_COUNT_1_BIT, .cull = VK_CULL_MODE_NONE,
        .depth_test = VK_FALSE, .depth_write = VK_FALSE,
        .depth_compare = VK_COMPARE_OP_ALWAYS, .blend = VK_TRUE,
    };
    vulkan_gfx_arm(&s_ui_pipe, &pui, VK_FORMAT_B8G8R8A8_SRGB, nullptr);

    VulkanGfxPipe pt = pui;
    pt.vert = k_text_vert_spv; pt.vert_bytes = sizeof k_text_vert_spv;
    pt.frag = k_text_frag_spv; pt.frag_bytes = sizeof k_text_frag_spv;
    pt.layout = s_text_layout;
    vulkan_gfx_arm(&s_text_pipe, &pt, VK_FORMAT_B8G8R8A8_SRGB, nullptr);

    if (rve_font_init(vk, &s_font) != 0) {
        rve_renderer_shutdown(vk);
        return -1;
    }
    return 0;
}

void rve_renderer_shutdown(VulkanContext *vk) {
    rve_font_shutdown(vk, &s_font);
    if (vk != nullptr) {
        vulkan_gfx_disarm(vk, &s_grain_pipe);
        vulkan_gfx_disarm(vk, &s_binder_pipe);
        vulkan_gfx_disarm(vk, &s_box_opaque_pipe);
        vulkan_gfx_disarm(vk, &s_box_glass_pipe);
        vulkan_gfx_disarm(vk, &s_ui_pipe);
        vulkan_gfx_disarm(vk, &s_text_pipe);
        if (vk->device != VK_NULL_HANDLE) {
            if (s_grain_layout  != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, s_grain_layout,  nullptr);
            if (s_binder_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, s_binder_layout, nullptr);
            if (s_box_layout    != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, s_box_layout,    nullptr);
            if (s_ui_layout     != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, s_ui_layout,     nullptr);
            if (s_text_layout   != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, s_text_layout,   nullptr);
        }
    }
    s_grain_layout = s_binder_layout = s_box_layout = s_ui_layout = s_text_layout = VK_NULL_HANDLE;
}

static void push_box(RveBoxInst *buf, uint32_t *n, uint32_t cap,
                     float cx, float cy, float cz, float kind,
                     float hx, float hy, float hz,
                     float r, float g, float b, float a) {
    if (*n >= cap) return;
    buf[(*n)++] = (RveBoxInst){
        .center_kind = { cx, cy, cz, kind },
        .half_ext    = { hx, hy, hz, 0.5f },
        .rgba        = { r, g, b, a },
    };
}

static void push_ui(UiInst *buf, uint32_t *n, uint32_t cap,
                    float x, float y, float w, float h,
                    const float fill[4], const float bdr[4], float r, float bdr_px) {
    if (*n >= cap) return;
    buf[(*n)++] = (UiInst){
        .rect_px     = { x, y, w, h },
        .fill_rgba   = { fill[0], fill[1], fill[2], fill[3] },
        .border_rgba = { bdr[0],  bdr[1],  bdr[2],  bdr[3]  },
        .params      = { r, bdr_px, 0.0f, 0.0f },
    };
}

static const char *vis_mode_name(RveVisMode m) {
    switch (m) {
        case RVE_VIS_PRESSURE:  return "2: Pressure & Force Chains";
        case RVE_VIS_DAMAGE:    return "3: Binder & ITZ Damage";
        case RVE_VIS_VON_MISES: return "4: Deviatoric Shear";
        default:                return "1: Real Polyhedral + Binder";
    }
}

void rve_renderer_draw(VulkanContext *vk, VkCommandBuffer cmd,
                       uint32_t width, uint32_t height,
                       const RveGpuSim *sim,
                       const RveConfig *cfg,
                       const RveCamera *cam,
                       float clock_s) {
    (void)clock_s;
    if (vk == nullptr || sim == nullptr || !sim->ready || cfg == nullptr || cam == nullptr ||
        width == 0u || height == 0u) return;

    float cy = cosf(cam->yaw), sy = sinf(cam->yaw);
    float cp = cosf(cam->pitch), sp = sinf(cam->pitch);
    float eye[3] = {
        cam->target[0] + cam->dist * cp * sy,
        cam->target[1] + cam->dist * sp,
        cam->target[2] + cam->dist * cp * cy,
    };
    float fwd[3] = { cam->target[0] - eye[0], cam->target[1] - eye[1], cam->target[2] - eye[2] };
    float fl = sqrtf(fwd[0]*fwd[0] + fwd[1]*fwd[1] + fwd[2]*fwd[2]);
    fwd[0]/=fl; fwd[1]/=fl; fwd[2]/=fl;

    float right[3] = { -fwd[2], 0.0f, fwd[0] };
    float rl = sqrtf(right[0]*right[0] + right[2]*right[2]);
    if (rl < 1.0e-5f) { right[0] = 1.0f; right[2] = 0.0f; rl = 1.0f; }
    right[0]/=rl; right[2]/=rl;

    float up[3] = {
        right[1]*fwd[2] - right[2]*fwd[1],
        right[2]*fwd[0] - right[0]*fwd[2],
        right[0]*fwd[1] - right[1]*fwd[0],
    };

    float aspect = (float)width / (float)height;
    float tan_hf = 0.4452287f;
    float near_z = 0.005f;

    float Lx = (float)sim->meso.nx * sim->meso.box_size_m;
    float Ly = (float)sim->meso.ny * sim->meso.box_size_m;
    float Lz = (float)sim->meso.nz * sim->meso.box_size_m;

    // 1. Anvil + Top Platen + Bounding Chamber
    {
        RveBoxInst boxes[16];
        uint32_t bn = 0u;
        push_box(boxes, &bn, 16u, 0.0f, -0.004f, 0.0f, 1.0f, Lx*0.65f, 0.004f, Lz*0.65f, 0.16f, 0.19f, 0.24f, 1.0f);
        float py = (sim->last_state.platen_y > 0.005f) ? sim->last_state.platen_y : Ly;
        push_box(boxes, &bn, 16u, sim->last_state.platen_x, py + 0.003f, 0.0f, 1.0f,
                 Lx*0.54f, 0.003f, Lz*0.54f, 0.34f, 0.40f, 0.48f, 1.0f);
        uint32_t opaque_cnt = bn;
        push_box(boxes, &bn, 16u, 0.0f, Ly*0.5f, 0.0f, 3.0f, Lx*0.5f, Ly*0.5f, Lz*0.5f, 0.15f, 0.25f, 0.35f, 0.08f);

        BdaSlice sl = bda_alloc_transient(vk, (VkDeviceSize)bn * sizeof(RveBoxInst), 16u);
        if (sl.cpu != nullptr && sl.gpu != 0u) {
            memcpy(sl.cpu, boxes, (size_t)bn * sizeof(RveBoxInst));
            RveBoxPush bp = {
                .insts_bda = sl.gpu,
                .cam_right = { right[0], right[1], right[2], tan_hf },
                .cam_up    = { up[0],    up[1],    up[2],    aspect },
                .cam_fwd   = { fwd[0],   fwd[1],   fwd[2],   near_z },
                .cam_pos   = { eye[0],   eye[1],   eye[2],   0.0f },
            };
            if (vulkan_gfx_bind(vk, cmd, &s_box_opaque_pipe)) {
                vkCmdPushConstants(cmd, s_box_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof bp, &bp);
                vkCmdDraw(cmd, 36u, opaque_cnt, 0u, 0u);
            }
            if (vulkan_gfx_bind(vk, cmd, &s_box_glass_pipe)) {
                vkCmdPushConstants(cmd, s_box_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof bp, &bp);
                vkCmdDraw(cmd, 36u, bn - opaque_cnt, 0u, opaque_cnt);
            }
        }
    }

    // 2. 6-DOF Polyhedral Stone & Sand Grains
    if (cfg->show_grains && vulkan_gfx_bind(vk, cmd, &s_grain_pipe)) {
        RveGrainDrawPush gp = {
            .verts_bda   = sim->verts_buf.address,
            .grains_bda  = sim->grains_buf[sim->active_grain_buf].address,
            .specs_bda   = sim->specs_buf.address,
            .grain_count = sim->meso.grain_count,
            .vis_mode    = (uint32_t)cfg->vis_mode,
            .slice_axis  = cfg->slice_axis,
            .slice_pos   = cfg->slice_pos,
            .cam_right   = { right[0], right[1], right[2], tan_hf },
            .cam_up      = { up[0],    up[1],    up[2],    aspect },
            .cam_fwd     = { fwd[0],   fwd[1],   fwd[2],   near_z },
            .cam_pos     = { eye[0],   eye[1],   eye[2],   0.0f },
        };
        vkCmdPushConstants(cmd, s_grain_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof gp, &gp);
        vkCmdDraw(cmd, RVE_COARSE_TRIS * 3u, sim->meso.grain_count, 0u, 0u);
    }

    // 3. OSB-PD Cementitious Binder Nodes
    if (cfg->show_binder && vulkan_gfx_bind(vk, cmd, &s_binder_pipe)) {
        RveBinderDrawPush bp = {
            .nodes_bda    = sim->nodes_buf.address,
            .fields_bda   = sim->fields_buf.address,
            .node_count   = sim->meso.node_count,
            .vis_mode     = (uint32_t)cfg->vis_mode,
            .slice_axis   = cfg->slice_axis,
            .slice_pos    = cfg->slice_pos,
            .vis_scale_pa = 20.0e6f,
            .cam_right    = { right[0], right[1], right[2], tan_hf },
            .cam_up       = { up[0],    up[1],    up[2],    aspect },
            .cam_fwd      = { fwd[0],   fwd[1],   fwd[2],   near_z },
            .cam_pos      = { eye[0],   eye[1],   eye[2],   0.0f },
        };
        vkCmdPushConstants(cmd, s_binder_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof bp, &bp);
        vkCmdDraw(cmd, 6u, sim->meso.node_count, 0u, 0u);
    }

    // 4. HUD Panel
    UiInst       ui[16];
    uint32_t     ui_n = 0u;
    RveGlyphInst gl[2048];
    uint32_t     gl_n = 0u;
    const float  fw = (float)width, fh = (float)height;
    const float  glass[4] = { 0.055f, 0.072f, 0.098f, 0.84f };
    const float  bdr_c[4] = { 0.24f,  0.66f,  0.84f,  0.48f };
    const float  c_cyan[4]= { 0.26f, 0.90f, 0.98f, 1.0f };
    const float  c_wht[4] = { 0.94f, 0.96f, 0.99f, 1.0f };
    const float  c_amb[4] = { 0.98f, 0.68f, 0.24f, 1.0f };
    const float  c_dim[4] = { 0.66f, 0.74f, 0.82f, 0.96f };

    push_ui(ui, &ui_n, 16u, 14.0f, 14.0f, 450.0f, 194.0f, glass, bdr_c, 12.0f, 1.4f);
    char b0[160];
    rve_font_push(&s_font, gl, &gl_n, 2048u, "MULTI-SCALE CONCRETE RVE PROTOCOL (EXACT)", 28.0f, 36.0f, 13.5f, RVE_ALIGN_LEFT, c_cyan);
    snprintf(b0, sizeof b0, "Level %u (%ux%ux%u) | %u Nodes | %u Grains | %u ITZ",
             (unsigned)cfg->level, sim->meso.nx, sim->meso.ny, sim->meso.nz,
             sim->meso.active_node_count, sim->meso.grain_count, sim->meso.itz_count);
    rve_font_push(&s_font, gl, &gl_n, 2048u, b0, 28.0f, 58.0f, 12.5f, RVE_ALIGN_LEFT, c_wht);
    snprintf(b0, sizeof b0, "Binder: %s | Adh Sand/Stone: %.2f / %.2f",
             rve_binder_strength_name(cfg->grid.base_spec.box.binder_strength),
             cfg->grid.base_spec.box.adhesion.adhesion_sand,
             cfg->grid.base_spec.box.adhesion.adhesion_stone);
    rve_font_push(&s_font, gl, &gl_n, 2048u, b0, 28.0f, 80.0f, 12.5f, RVE_ALIGN_LEFT, c_amb);
    snprintf(b0, sizeof b0, "Load: %s | Step #%u (%.2f us)",
             rve_load_mode_name(cfg->grid.base_spec.load_mode),
             sim->last_state.step_counter, sim->last_state.sim_time_s * 1.0e6f);
    rve_font_push(&s_font, gl, &gl_n, 2048u, b0, 28.0f, 102.0f, 12.5f, RVE_ALIGN_LEFT, c_wht);
    const RveGroundTruthFrame *fr = &sim->last_frame;
    snprintf(b0, sizeof b0, "Stress yy/xy: %.2f / %.2f MPa | eps_yy: %.4f",
             fr->stress_voigt[1] * 1.0e-6f, fr->stress_voigt[3] * 1.0e-6f, fr->strain_voigt[1]);
    rve_font_push(&s_font, gl, &gl_n, 2048u, b0, 28.0f, 124.0f, 12.5f, RVE_ALIGN_LEFT, c_cyan);
    snprintf(b0, sizeof b0, "Dmg Binder: %.1f%% | ITZ Sand: %.1f%% | ITZ Stone: %.1f%%",
             fr->binder_mean_dmg * 100.0f, fr->itz_sand_crack_frac * 100.0f, fr->itz_stone_crack_frac * 100.0f);
    rve_font_push(&s_font, gl, &gl_n, 2048u, b0, 28.0f, 146.0f, 12.5f, RVE_ALIGN_LEFT, c_amb);
    snprintf(b0, sizeof b0, "View: %s  %s", vis_mode_name(cfg->vis_mode), cfg->paused ? "[PAUSED]" : "[LIVE]");
    rve_font_push(&s_font, gl, &gl_n, 2048u, b0, 28.0f, 168.0f, 12.5f, RVE_ALIGN_LEFT, c_dim);
    snprintf(b0, sizeof b0, "VRAM: %.2f MiB | Active Chains: %u",
             (double)sim->total_vram_bytes / (1024.0 * 1024.0), fr->active_force_chains);
    rve_font_push(&s_font, gl, &gl_n, 2048u, b0, 28.0f, 190.0f, 12.0f, RVE_ALIGN_LEFT, c_dim);

    push_ui(ui, &ui_n, 16u, 14.0f, fh - 38.0f, fw - 28.0f, 26.0f, glass, bdr_c, 8.0f, 1.0f);
    rve_font_push(&s_font, gl, &gl_n, 2048u,
                  "Drag: Orbit | Wheel: Zoom | [/]: Cutaway | C: Axis | 1-4: View | B: Toggle Binder | L: Load | M: Binder Str | Space: Pause | R: Reset",
                  fw * 0.5f, fh - 21.0f, 11.5f, RVE_ALIGN_CENTER, c_dim);

    if (ui_n > 0u && vulkan_gfx_bind(vk, cmd, &s_ui_pipe)) {
        BdaSlice sl = bda_alloc_transient(vk, (VkDeviceSize)ui_n * sizeof(UiInst), 16u);
        if (sl.cpu != nullptr && sl.gpu != 0u) {
            memcpy(sl.cpu, ui, (size_t)ui_n * sizeof(UiInst));
            UiPush up_p = { .insts_bda = sl.gpu, .fb_w = width, .fb_h = height };
            vkCmdPushConstants(cmd, s_ui_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof up_p, &up_p);
            vkCmdDraw(cmd, 6u, ui_n, 0u, 0u);
        }
    }

    if (gl_n > 0u && s_font.ready && vulkan_gfx_bind(vk, cmd, &s_text_pipe)) {
        BdaSlice sl = bda_alloc_transient(vk, (VkDeviceSize)gl_n * sizeof(RveGlyphInst), 16u);
        if (sl.cpu != nullptr && sl.gpu != 0u) {
            memcpy(sl.cpu, gl, (size_t)gl_n * sizeof(RveGlyphInst));
            TextPush tp = {
                .glyphs_bda = sl.gpu, .atlas_bda = s_font.atlas_buf.address,
                .fb_w = width, .fb_h = height, .atlas_dim = s_font.atlas_dim,
            };
            vkCmdPushConstants(cmd, s_text_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof tp, &tp);
            vkCmdDraw(cmd, 6u, gl_n, 0u, 0u);
        }
    }
}
