#include "render/renderer.h"
#include "render/font.h"
#include "vulkan/bda.h"
#include "vulkan/pipe.h"
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

alignas(uint32_t) static const unsigned char k_body_vert_spv[] = {
#embed "gran_body.vert.spv"
};
alignas(uint32_t) static const unsigned char k_body_frag_spv[] = {
#embed "gran_body.frag.spv"
};
alignas(uint32_t) static const unsigned char k_box_vert_spv[] = {
#embed "gran_box.vert.spv"
};
alignas(uint32_t) static const unsigned char k_box_frag_spv[] = {
#embed "gran_box.frag.spv"
};
alignas(uint32_t) static const unsigned char k_ui_vert_spv[] = {
#embed "gran_ui.vert.spv"
};
alignas(uint32_t) static const unsigned char k_ui_frag_spv[] = {
#embed "gran_ui.frag.spv"
};
alignas(uint32_t) static const unsigned char k_text_vert_spv[] = {
#embed "gran_text.vert.spv"
};
alignas(uint32_t) static const unsigned char k_text_frag_spv[] = {
#embed "gran_text.frag.spv"
};

typedef struct GranBodyDrawPush {
    uint64_t verts_bda;
    uint64_t bodies_bda;
    uint64_t specs_bda;
    uint32_t body_offset;
    uint32_t vis_mode;
    float    slice_z;
    uint32_t slice_active;
    uint32_t is_mla;
    uint32_t pad1;
    float    cam_right[4];
    float    cam_up[4];
    float    cam_fwd[4];
    float    cam_pos[4];
} GranBodyDrawPush;

typedef struct GranBoxInst {
    float center_kind[4];
    float half_ext[4];
    float rgba[4];
    float params[4];
} GranBoxInst;

typedef struct GranBoxPush {
    uint64_t insts_bda;
    uint32_t pad0;
    uint32_t pad1;
    float    cam_right[4];
    float    cam_up[4];
    float    cam_fwd[4];
    float    cam_pos[4];
} GranBoxPush;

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

static_assert(sizeof(GranBodyDrawPush) == 112u, "GranBodyDrawPush size");
static_assert(offsetof(GranBodyDrawPush, cam_right) == 48u, "GranBodyDrawPush cam_right 16B aligned");
static_assert(sizeof(GranBoxInst) == 64u, "GranBoxInst size");
static_assert(sizeof(GranBoxPush) == 80u, "GranBoxPush size");
static_assert(offsetof(GranBoxPush, cam_right) == 16u, "GranBoxPush cam_right 16B aligned");
static_assert(sizeof(UiInst) == 64u, "UiInst size");
static_assert(sizeof(UiPush) == 16u, "UiPush size");
static_assert(sizeof(TextPush) == 32u, "TextPush size");

static VkPipelineLayout s_body_layout = VK_NULL_HANDLE;
static VkPipelineLayout s_box_layout  = VK_NULL_HANDLE;
static VkPipelineLayout s_ui_layout   = VK_NULL_HANDLE;
static VkPipelineLayout s_text_layout = VK_NULL_HANDLE;

static VulkanGfxLive s_body_pipe       = {0};
static VulkanGfxLive s_box_opaque_pipe = {0};
static VulkanGfxLive s_box_glass_pipe  = {0};
static VulkanGfxLive s_ui_pipe         = {0};
static VulkanGfxLive s_text_pipe       = {0};

static GranFont s_font = {0};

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

int gran_renderer_init(VulkanContext *vk) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE) return -1;
    if (make_layout(vk, sizeof(GranBodyDrawPush), &s_body_layout) != 0 ||
        make_layout(vk, sizeof(GranBoxPush),      &s_box_layout)  != 0 ||
        make_layout(vk, sizeof(UiPush),           &s_ui_layout)   != 0 ||
        make_layout(vk, sizeof(TextPush),         &s_text_layout) != 0) {
        gran_renderer_shutdown(vk);
        return -1;
    }

    VulkanGfxPipe p_body = {
        .vert          = k_body_vert_spv,
        .vert_bytes    = sizeof k_body_vert_spv,
        .frag          = k_body_frag_spv,
        .frag_bytes    = sizeof k_body_frag_spv,
        .layout        = s_body_layout,
        .depth_format  = VK_FORMAT_D32_SFLOAT,
        .samples       = VK_SAMPLE_COUNT_1_BIT,
        .cull          = VK_CULL_MODE_NONE, // Safe for ultra-thin flakes & curved shells!
        .depth_test    = VK_TRUE,
        .depth_write   = VK_TRUE,
        .depth_compare = VK_COMPARE_OP_GREATER_OR_EQUAL,
        .blend         = VK_FALSE,
    };
    vulkan_gfx_arm(&s_body_pipe, &p_body, VK_FORMAT_B8G8R8A8_SRGB, nullptr);

    VulkanGfxPipe p_box_o = p_body;
    p_box_o.vert       = k_box_vert_spv;
    p_box_o.vert_bytes = sizeof k_box_vert_spv;
    p_box_o.frag       = k_box_frag_spv;
    p_box_o.frag_bytes = sizeof k_box_frag_spv;
    p_box_o.layout     = s_box_layout;
    vulkan_gfx_arm(&s_box_opaque_pipe, &p_box_o, VK_FORMAT_B8G8R8A8_SRGB, nullptr);

    VulkanGfxPipe p_box_g = p_box_o;
    p_box_g.cull        = VK_CULL_MODE_BACK_BIT; // Single-layer glass wall pass -> crystal clear!
    p_box_g.depth_write = VK_FALSE;
    p_box_g.blend       = VK_TRUE;
    vulkan_gfx_arm(&s_box_glass_pipe, &p_box_g, VK_FORMAT_B8G8R8A8_SRGB, nullptr);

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

    if (gran_font_init(vk, &s_font) != 0) {
        gran_renderer_shutdown(vk);
        return -1;
    }
    return 0;
}

void gran_renderer_shutdown(VulkanContext *vk) {
    gran_font_shutdown(vk, &s_font);
    if (vk != nullptr) {
        vulkan_gfx_disarm(vk, &s_body_pipe);
        vulkan_gfx_disarm(vk, &s_box_opaque_pipe);
        vulkan_gfx_disarm(vk, &s_box_glass_pipe);
        vulkan_gfx_disarm(vk, &s_ui_pipe);
        vulkan_gfx_disarm(vk, &s_text_pipe);
        if (vk->device != VK_NULL_HANDLE) {
            if (s_body_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, s_body_layout, nullptr);
            if (s_box_layout  != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, s_box_layout,  nullptr);
            if (s_ui_layout   != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, s_ui_layout,   nullptr);
            if (s_text_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(vk->device, s_text_layout, nullptr);
        }
    }
    s_body_layout = VK_NULL_HANDLE;
    s_box_layout  = VK_NULL_HANDLE;
    s_ui_layout   = VK_NULL_HANDLE;
    s_text_layout = VK_NULL_HANDLE;
}

static void push_box(GranBoxInst *buf, uint32_t *n, uint32_t cap,
                     float cx, float cy, float cz, float kind,
                     float hx, float hy, float hz, float rough,
                     float r, float g, float b, float a) {
    if (*n >= cap) return;
    buf[(*n)++] = (GranBoxInst){
        .center_kind = { cx, cy, cz, kind },
        .half_ext    = { hx, hy, hz, rough },
        .rgba        = { r, g, b, a },
        .params      = { 0.0f, 0.0f, 0.0f, 0.0f },
    };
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

void gran_renderer_draw(VulkanContext *vk, VkCommandBuffer cmd,
                        uint32_t width, uint32_t height,
                        const GranGpuSim *sim,
                        const GranConfig *cfg,
                        const GranCamera *cam,
                        float clock_s) {
    if (vk == nullptr || sim == nullptr || !sim->ready || cfg == nullptr || cam == nullptr ||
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
    const float vy_off = sim->vibe_y_cur;

    // 1. Opaque Laboratory Workbench + Vibrating Machined Steel Baseplate + 20 cm Box Frame
    GranBoxInst opq[32];
    uint32_t    opq_n = 0u;
    // Workbench floor
    push_box(opq, &opq_n, 32u, 0.0f, -0.021f, 0.0f, 0.0f, 1.80f, 0.005f, 1.80f, 0.80f,
             0.042f, 0.048f, 0.058f, 1.0f);
    // Heavy machined steel shaker baseplate (top face at y = vy_off matches exact DEM floor!)
    push_box(opq, &opq_n, 32u, 0.0f, -0.008f + vy_off, 0.0f, 1.0f, 0.114f, 0.008f, 0.114f, 0.34f,
             0.115f, 0.125f, 0.142f, 1.0f);

    if (cfg->wall_mode < 2u) {
        const float h = k_gran_box_half_m + 0.0032f;
        const float r = 0.0030f;
        // 4 vertical anodized steel corner posts (0..20.4 cm)
        push_box(opq, &opq_n, 32u, -h, 0.102f + vy_off, -h, 2.0f, r, 0.102f, r, 0.32f, 0.075f, 0.086f, 0.102f, 1.0f);
        push_box(opq, &opq_n, 32u,  h, 0.102f + vy_off, -h, 2.0f, r, 0.102f, r, 0.32f, 0.075f, 0.086f, 0.102f, 1.0f);
        push_box(opq, &opq_n, 32u, -h, 0.102f + vy_off,  h, 2.0f, r, 0.102f, r, 0.32f, 0.075f, 0.086f, 0.102f, 1.0f);
        push_box(opq, &opq_n, 32u,  h, 0.102f + vy_off,  h, 2.0f, r, 0.102f, r, 0.32f, 0.075f, 0.086f, 0.102f, 1.0f);

        // 4 top perimeter steel rails (at y = 20.4 cm)
        push_box(opq, &opq_n, 32u, 0.0f, 0.204f + vy_off, -h, 2.0f, h + r, r, r, 0.32f, 0.085f, 0.098f, 0.116f, 1.0f);
        push_box(opq, &opq_n, 32u, 0.0f, 0.204f + vy_off,  h, 2.0f, h + r, r, r, 0.32f, 0.085f, 0.098f, 0.116f, 1.0f);
        push_box(opq, &opq_n, 32u, -h,   0.204f + vy_off, 0.0f, 2.0f, r, r, h,   0.32f, 0.085f, 0.098f, 0.116f, 1.0f);
        push_box(opq, &opq_n, 32u,  h,   0.204f + vy_off, 0.0f, 2.0f, r, r, h,   0.32f, 0.085f, 0.098f, 0.116f, 1.0f);

        // 4 bottom perimeter steel rails (at y = 0.2 cm)
        push_box(opq, &opq_n, 32u, 0.0f, 0.002f + vy_off, -h, 2.0f, h + r, 0.003f, r, 0.32f, 0.085f, 0.098f, 0.116f, 1.0f);
        push_box(opq, &opq_n, 32u, 0.0f, 0.002f + vy_off,  h, 2.0f, h + r, 0.003f, r, 0.32f, 0.085f, 0.098f, 0.116f, 1.0f);
        push_box(opq, &opq_n, 32u, -h,   0.002f + vy_off, 0.0f, 2.0f, r, 0.003f, h,   0.32f, 0.085f, 0.098f, 0.116f, 1.0f);
        push_box(opq, &opq_n, 32u,  h,   0.002f + vy_off, 0.0f, 2.0f, r, 0.003f, h,   0.32f, 0.085f, 0.098f, 0.116f, 1.0f);

        // Bright brushed-amber 5 cm / 10 cm / 15 cm height gauge collars on front posts!
        for (int k = 1; k <= 3; ++k) {
            float gy = 0.05f * (float)k + vy_off;
            push_box(opq, &opq_n, 32u, -h, gy, h, 2.0f, 0.0042f, 0.0014f, 0.0042f, 0.25f, 0.85f, 0.62f, 0.24f, 1.0f);
            push_box(opq, &opq_n, 32u,  h, gy, h, 2.0f, 0.0042f, 0.0014f, 0.0042f, 0.25f, 0.85f, 0.62f, 0.24f, 1.0f);
        }
    }

    if (opq_n > 0u && vulkan_gfx_bind(vk, cmd, &s_box_opaque_pipe)) {
        BdaSlice sl = bda_alloc_transient(vk, (VkDeviceSize)opq_n * sizeof(GranBoxInst), 16u);
        if (sl.cpu != nullptr && sl.gpu != 0u) {
            memcpy(sl.cpu, opq, (size_t)opq_n * sizeof(GranBoxInst));
            GranBoxPush bp = {
                .insts_bda = sl.gpu,
                .cam_right = { right[0], right[1], right[2], tan_hf },
                .cam_up    = { up[0],    up[1],    up[2],    aspect },
                .cam_fwd   = { fwd[0],   fwd[1],   fwd[2],   near_z },
                .cam_pos   = { eye[0],   eye[1],   eye[2],   clock_s },
            };
            vkCmdPushConstants(cmd, s_box_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                               0u, sizeof bp, &bp);
            vkCmdDraw(cmd, 36u, opq_n, 0u, 0u);
        }
    }

    // 2. Real GPU-Synthesized Non-Spherical Granular Bodies (2 clean instanced draws!)
    if (vulkan_gfx_bind(vk, cmd, &s_body_pipe)) {
        const bool is_mla = (sim->solver == GRAN_SOLVER_MLA);
        GranBodyDrawPush dp = {
            .verts_bda    = sim->verts_buf.address,
            .bodies_bda   = is_mla ? sim->bodies_mla_buf[sim->active_buf].address
                                   : sim->bodies_buf[sim->active_buf].address,
            .specs_bda    = sim->specs_buf.address,
            .body_offset  = 0u,
            .vis_mode     = (uint32_t)cfg->vis_mode,
            .slice_z      = cfg->slice_z,
            .slice_active = cfg->slice_active ? 1u : 0u,
            .is_mla       = is_mla ? 1u : 0u,
            .cam_right    = { right[0], right[1], right[2], tan_hf },
            .cam_up       = { up[0],    up[1],    up[2],    aspect },
            .cam_fwd      = { fwd[0],   fwd[1],   fwd[2],   near_z },
            .cam_pos      = { eye[0],   eye[1],   eye[2],   clock_s },
        };
        const uint32_t c_verts = (sim->coarse_mesh_verts > 0u) ? sim->coarse_mesh_verts : GRAN_COARSE_VERTS;
        const uint32_t s_verts = (sim->sand_mesh_verts > 0u)   ? sim->sand_mesh_verts   : GRAN_SAND_VERTS;
        const uint32_t c_draw  = (sim->coarse_count <= sim->body_count) ? sim->coarse_count : sim->body_count;
        const uint32_t s_rem   = (sim->body_count > c_draw) ? (sim->body_count - c_draw) : 0u;
        const uint32_t s_draw  = (sim->sand_count <= s_rem) ? sim->sand_count : s_rem;
        if (c_draw > 0u) {
            vkCmdPushConstants(cmd, s_body_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                               0u, sizeof dp, &dp);
            vkCmdDraw(cmd, c_verts, c_draw, 0u, 0u);
        }
        if (s_draw > 0u) {
            dp.body_offset = c_draw;
            vkCmdPushConstants(cmd, s_body_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                               0u, sizeof dp, &dp);
            vkCmdDraw(cmd, s_verts, s_draw, 0u, 0u);
        }
    }

    // 3. Translucent Tempered Glass Box Walls (+ Amber 3D Slice Plane Frame when sliced!)
    GranBoxInst gls[8];
    uint32_t    gls_n = 0u;
    if (cfg->wall_mode == 0u) {
        const float gh = k_gran_box_half_m + 0.0018f;
        const float th = 0.0010f;
        // Back wall (-Z)
        push_box(gls, &gls_n, 8u, 0.0f, 0.102f + vy_off, -gh, 3.0f, gh, 0.100f, th, 0.08f,
                 0.22f, 0.32f, 0.42f, 0.024f);
        // Side walls (-X, +X): when sliced, neatly trim to z in [-gh, slice_z]!
        float z_min = -gh;
        float z_max = cfg->slice_active ? fminf(fmaxf(cfg->slice_z, -gh + 0.005f), gh) : gh;
        float z_ctr = 0.5f * (z_min + z_max);
        float z_hlf = 0.5f * (z_max - z_min);
        push_box(gls, &gls_n, 8u, -gh, 0.102f + vy_off, z_ctr, 3.0f, th, 0.100f, z_hlf, 0.08f,
                 0.22f, 0.32f, 0.42f, 0.024f);
        push_box(gls, &gls_n, 8u,  gh, 0.102f + vy_off, z_ctr, 3.0f, th, 0.100f, z_hlf, 0.08f,
                 0.22f, 0.32f, 0.42f, 0.024f);
        // Front wall (+Z): hidden when 3D Z-cutaway slice is active so interior voids are crystal clear!
        if (!cfg->slice_active) {
            push_box(gls, &gls_n, 8u, 0.0f, 0.102f + vy_off, gh, 3.0f, gh, 0.100f, th, 0.08f,
                     0.22f, 0.32f, 0.42f, 0.018f);
        }
    }
    if (cfg->slice_active) {
        // Subtle glowing amber perimeter frame marking the exact 3D Z-slice plane!
        push_box(gls, &gls_n, 8u, 0.0f, 0.102f + vy_off, cfg->slice_z, 4.0f,
                 k_gran_box_half_m + 0.002f, 0.102f, 0.0008f, 0.1f,
                 0.96f, 0.68f, 0.20f, 0.045f);
    }

    if (gls_n > 0u && vulkan_gfx_bind(vk, cmd, &s_box_glass_pipe)) {
        BdaSlice sl = bda_alloc_transient(vk, (VkDeviceSize)gls_n * sizeof(GranBoxInst), 16u);
        if (sl.cpu != nullptr && sl.gpu != 0u) {
            memcpy(sl.cpu, gls, (size_t)gls_n * sizeof(GranBoxInst));
            GranBoxPush bp = {
                .insts_bda = sl.gpu,
                .cam_right = { right[0], right[1], right[2], tan_hf },
                .cam_up    = { up[0],    up[1],    up[2],    aspect },
                .cam_fwd   = { fwd[0],   fwd[1],   fwd[2],   near_z },
                .cam_pos   = { eye[0],   eye[1],   eye[2],   clock_s },
            };
            vkCmdPushConstants(cmd, s_box_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                               0u, sizeof bp, &bp);
            vkCmdDraw(cmd, 36u, gls_n, 0u, 0u);
        }
    }

    // 4. Clean Scientific Packing Telemetry HUD + Controls Bar
    UiInst        ui[16];
    uint32_t      ui_n = 0u;
    GranGlyphInst gl[2048];
    uint32_t      gl_n = 0u;

    const float fw = (float)width;
    const float fh = (float)height;
    const float glass[4]   = { 0.045f, 0.056f, 0.074f, 0.80f };
    const float bdr_a[4]   = { 0.94f,  0.70f,  0.28f,  0.50f };
    const float bdr_c[4]   = { 0.36f,  0.66f,  0.86f,  0.40f };
    const float col_wht[4] = { 0.94f,  0.96f,  0.99f,  1.00f };
    const float col_dim[4] = { 0.68f,  0.75f,  0.84f,  0.96f };
    const float col_amb[4] = { 1.00f,  0.78f,  0.36f,  1.00f };
    const float col_grn[4] = { 0.44f,  0.94f,  0.64f,  1.00f };
    const float col_cyn[4] = { 0.46f,  0.84f,  1.00f,  1.00f };

    push_ui(ui, &ui_n, 16u, 14.0f, 14.0f, 540.0f, 206.0f, glass, bdr_a, 12.0f, 1.3f);

    gran_font_push(&s_font, gl, &gl_n, 2048u,
                   "GPU POLYHEDRAL GRANULAR BOX (20 x 20 x 20 cm)",
                   28.0f, 36.0f, 12.8f, GRAN_ALIGN_LEFT, col_amb);

    char b0[180];
    snprintf(b0, sizeof b0, "%u Bodies: %u Coarse (10 types) + %u Sand (10 types)  |  Seed #%u",
             sim->body_count, sim->coarse_count, sim->sand_count, cfg->seed);
    gran_font_push(&s_font, gl, &gl_n, 2048u, b0, 28.0f, 58.0f, 11.4f, GRAN_ALIGN_LEFT, col_wht);

    const GranTelemGpu *tm = &sim->last_telem;
    snprintf(b0, sizeof b0, "26-pt Zingg Feature Hull vs Covariant SDF (6-DOF DEM)  |  t = %.2f s%s",
             sim->telem_valid ? tm->sim_time_s : 0.0f, cfg->paused ? " [PAUSED]" : "");
    gran_font_push(&s_font, gl, &gl_n, 2048u, b0, 28.0f, 78.0f, 11.2f, GRAN_ALIGN_LEFT, col_dim);

    if (sim->telem_valid) {
        float solid_cm3 = (float)tm->solid_vol_mm3_u * 0.001f;
        // Exact ASTM C29 4x4 (5x5 cm) column surface profilometer bed height!
        uint32_t col_sum = 0u, col_cnt = 0u;
        for (uint32_t c = 0u; c < 16u; ++c) {
            if (tm->col_h_mm[c] > 0u) {
                col_sum += tm->col_h_mm[c];
                col_cnt++;
            }
        }
        float bed_h_cm = (col_cnt > 0u) ? (((float)col_sum / (float)col_cnt) * 0.1f)
                                        : fmaxf((float)tm->max_h_mm_u * 0.1f, 2.0f);
        if (bed_h_cm < 1.5f) bed_h_cm = 1.5f;
        float phi_pct   = (solid_cm3 / (400.0f * bed_h_cm)) * 100.0f;
        if (phi_pct > 85.0f) phi_pct = 85.0f;
        float e_void    = (phi_pct > 1.0f) ? ((100.0f - phi_pct) / phi_pct) : 0.0f;
        float ke_mj     = (float)tm->ke_uj_u * 0.001f;

        snprintf(b0, sizeof b0, "Bed Packing phi: %.1f%% (Void e=%.2f)  |  Solid: %.0f cm^3  |  Bed H: %.1f cm",
                 phi_pct, e_void, solid_cm3, bed_h_cm);
        gran_font_push(&s_font, gl, &gl_n, 2048u, b0, 28.0f, 102.0f, 11.8f, GRAN_ALIGN_LEFT, col_grn);

        uint32_t gg_p = (tm->gg_contacts + 1u) / 2u;
        uint32_t gs_p = (tm->gs_contacts + 1u) / 2u;
        uint32_t ss_p = (tm->ss_contacts + 1u) / 2u;
        float denom   = (tm->bodies_in_box > 0u) ? (float)tm->bodies_in_box : (float)sim->body_count;
        float mean_z  = (float)(tm->total_contacts + tm->wall_contacts) / denom;

        snprintf(b0, sizeof b0, "Contacts: %u G-G  |  %u G-S  |  %u S-S  |  %u Wall  |  Mean Z: %.2f  |  KE: %.1f mJ",
                 gg_p, gs_p, ss_p, tm->wall_contacts, mean_z, ke_mj);
        gran_font_push(&s_font, gl, &gl_n, 2048u, b0, 28.0f, 123.0f, 11.4f, GRAN_ALIGN_LEFT, col_cyn);
    } else {
        gran_font_push(&s_font, gl, &gl_n, 2048u, "Synthesizing 40 real 3D shapes & starting polyhedral DEM pour...",
                       28.0f, 106.0f, 11.6f, GRAN_ALIGN_LEFT, col_grn);
    }

    snprintf(b0, sizeof b0, "Drop: %s  |  40Hz Shake Table: %s",
             gran_drop_mode_name(cfg->drop_mode), cfg->vibrate ? "ON (Compacting)" : "OFF");
    gran_font_push(&s_font, gl, &gl_n, 2048u, b0, 28.0f, 148.0f, 11.3f, GRAN_ALIGN_LEFT, col_wht);

    char slice_str[48];
    if (cfg->slice_active) {
        snprintf(slice_str, sizeof slice_str, "ON (z = %+.1f cm)", cfg->slice_z * 100.0f);
    } else {
        snprintf(slice_str, sizeof slice_str, "OFF");
    }
    snprintf(b0, sizeof b0, "View: %s  |  3D Slice: %s",
             gran_vis_mode_name(cfg->vis_mode), slice_str);
    gran_font_push(&s_font, gl, &gl_n, 2048u, b0, 28.0f, 169.0f, 11.3f, GRAN_ALIGN_LEFT, col_dim);

    snprintf(b0, sizeof b0, "Solver: %s  |  VRAM: %.2f MiB  |  Substeps: %u",
             gran_solver_mode_name(sim->solver),
             (double)sim->sim_vram_bytes / (1024.0 * 1024.0),
             cfg->substeps_per_frame);
    gran_font_push(&s_font, gl, &gl_n, 2048u, b0, 28.0f, 190.0f, 11.3f, GRAN_ALIGN_LEFT, col_amb);

    // Bottom control bar
    push_ui(ui, &ui_n, 16u, 14.0f, fh - 38.0f, fw - 28.0f, 26.0f, glass, bdr_c, 8.0f, 1.0f);
    gran_font_push(&s_font, gl, &gl_n, 2048u,
                   "Orbit/Zoom | Space Pause | S / 1-4 Solver | V Mix/Clay/Forces | G 40Hz Shake | X/[ ] Slice | F Mixed/Staged | W Glass | R Pour",
                   fw * 0.5f, fh - 21.0f, 11.0f, GRAN_ALIGN_CENTER, col_dim);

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
        BdaSlice sl = bda_alloc_transient(vk, (VkDeviceSize)gl_n * sizeof(GranGlyphInst), 16u);
        if (sl.cpu != nullptr && sl.gpu != 0u) {
            memcpy(sl.cpu, gl, (size_t)gl_n * sizeof(GranGlyphInst));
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
