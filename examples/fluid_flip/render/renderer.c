#include "render/renderer.h"
#include "gold/gold_cpu.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

alignas(uint32_t) static const unsigned char k_part_vert_spv[] = {
#embed "fluid_particle.vert.spv"
};
alignas(uint32_t) static const unsigned char k_part_frag_spv[] = {
#embed "fluid_particle.frag.spv"
};
alignas(uint32_t) static const unsigned char k_tank_vert_spv[] = {
#embed "fluid_tank.vert.spv"
};
alignas(uint32_t) static const unsigned char k_tank_frag_spv[] = {
#embed "fluid_tank.frag.spv"
};

static_assert(sizeof k_part_vert_spv % 4u == 0u, "part vert align");
static_assert(sizeof k_part_frag_spv % 4u == 0u, "part frag align");
static_assert(sizeof k_tank_vert_spv % 4u == 0u, "tank vert align");
static_assert(sizeof k_tank_frag_spv % 4u == 0u, "tank frag align");

typedef struct FluidDrawPush {
    uint64_t particles_bda;
    float    eye_fl[4];
    float    right_asp[4];
    float    up_near[4];
    float    fwd_rad[4];
    uint32_t vis_mode;
    float    time_s;
    float    pad0;
    float    pad1;
} FluidDrawPush;

typedef struct TankVert {
    float pos_kind[4];
    float nrm_alpha[4];
    float color[4];
} TankVert;

typedef struct TankPush {
    uint64_t verts_bda;
    float    eye_fl[4];
    float    right_asp[4];
    float    up_near[4];
    float    fwd_time[4];
} TankPush;

static_assert(sizeof(FluidDrawPush) == 88u, "FluidDrawPush ABI");
static_assert(sizeof(TankVert)      == 48u, "TankVert ABI");
static_assert(sizeof(TankPush)      == 72u, "TankPush ABI");

static VkPipelineLayout make_layout(VulkanContext *vk, uint32_t push_bytes) {
    const VkPushConstantRange pr = {
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset     = 0u,
        .size       = push_bytes,
    };
    const VkPipelineLayoutCreateInfo li = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1u,
        .pPushConstantRanges    = &pr,
    };
    VkPipelineLayout out = VK_NULL_HANDLE;
    if (vkCreatePipelineLayout(vk->device, &li, nullptr, &out) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return out;
}

static void arm_pipes(VulkanContext *vk, FluidRenderer *r, VkFormat color_fmt) {
    if (r->armed_color_fmt == color_fmt && r->part_pipe.armed) {
        return;
    }
    vulkan_gfx_disarm(vk, &r->part_pipe);
    vulkan_gfx_disarm(vk, &r->tank_opaque_pipe);
    vulkan_gfx_disarm(vk, &r->tank_glass_pipe);

    const VulkanGfxPipe part_desc = {
        .vert                 = k_part_vert_spv,
        .vert_bytes           = sizeof k_part_vert_spv,
        .frag                 = k_part_frag_spv,
        .frag_bytes           = sizeof k_part_frag_spv,
        .layout               = r->part_layout,
        .color_format         = color_fmt,
        .depth_format         = VK_FORMAT_D32_SFLOAT,
        .samples              = VK_SAMPLE_COUNT_1_BIT,
        .cull                 = VK_CULL_MODE_NONE,
        .depth_test           = VK_TRUE,
        .depth_write          = VK_TRUE,
        .depth_compare        = VK_COMPARE_OP_GREATER_OR_EQUAL,
        .custom_depth_compare = true,
        .blend                = VK_FALSE,
    };
    vulkan_gfx_arm(&r->part_pipe, &part_desc, color_fmt, nullptr);

    const VulkanGfxPipe opaque_desc = {
        .vert                 = k_tank_vert_spv,
        .vert_bytes           = sizeof k_tank_vert_spv,
        .frag                 = k_tank_frag_spv,
        .frag_bytes           = sizeof k_tank_frag_spv,
        .layout               = r->tank_layout,
        .color_format         = color_fmt,
        .depth_format         = VK_FORMAT_D32_SFLOAT,
        .samples              = VK_SAMPLE_COUNT_1_BIT,
        .cull                 = VK_CULL_MODE_NONE,
        .depth_test           = VK_TRUE,
        .depth_write          = VK_TRUE,
        .depth_compare        = VK_COMPARE_OP_GREATER_OR_EQUAL,
        .custom_depth_compare = true,
        .blend                = VK_FALSE,
    };
    vulkan_gfx_arm(&r->tank_opaque_pipe, &opaque_desc, color_fmt, nullptr);

    const VulkanGfxPipe glass_desc = {
        .vert                 = k_tank_vert_spv,
        .vert_bytes           = sizeof k_tank_vert_spv,
        .frag                 = k_tank_frag_spv,
        .frag_bytes           = sizeof k_tank_frag_spv,
        .layout               = r->tank_layout,
        .color_format         = color_fmt,
        .depth_format         = VK_FORMAT_D32_SFLOAT,
        .samples              = VK_SAMPLE_COUNT_1_BIT,
        .cull                 = VK_CULL_MODE_NONE,
        .depth_test           = VK_TRUE,
        .depth_write          = VK_FALSE,
        .depth_compare        = VK_COMPARE_OP_GREATER_OR_EQUAL,
        .custom_depth_compare = true,
        .blend                = VK_TRUE,
    };
    vulkan_gfx_arm(&r->tank_glass_pipe, &glass_desc, color_fmt, nullptr);
    r->armed_color_fmt = color_fmt;
}

static void push_quad(TankVert *v, uint32_t *n, uint32_t cap,
                      const float p0[3], const float p1[3],
                      const float p2[3], const float p3[3],
                      const float nrm[3], float kind, float alpha, const float col[3]) {
    if (*n + 6u > cap) {
        return;
    }
    const float *pts[6] = { p0, p1, p2, p0, p2, p3 };
    for (int i = 0; i < 6; ++i) {
        v[(*n)++] = (TankVert){
            .pos_kind  = { pts[i][0], pts[i][1], pts[i][2], kind },
            .nrm_alpha = { nrm[0], nrm[1], nrm[2], alpha },
            .color     = { col[0], col[1], col[2], 1.0f },
        };
    }
}

static void push_box(TankVert *v, uint32_t *n, uint32_t cap,
                     float x0, float y0, float z0, float x1, float y1, float z1,
                     float kind, float alpha, const float col[3]) {
    const float p000[3] = { x0, y0, z0 }, p100[3] = { x1, y0, z0 };
    const float p110[3] = { x1, y1, z0 }, p010[3] = { x0, y1, z0 };
    const float p001[3] = { x0, y0, z1 }, p101[3] = { x1, y0, z1 };
    const float p111[3] = { x1, y1, z1 }, p011[3] = { x0, y1, z1 };
    const float nx0[3] = { -1, 0, 0 }, nx1[3] = { 1, 0, 0 };
    const float ny0[3] = { 0, -1, 0 }, ny1[3] = { 0, 1, 0 };
    const float nz0[3] = { 0, 0, -1 }, nz1[3] = { 0, 0, 1 };
    push_quad(v, n, cap, p001, p101, p111, p011, nz1, kind, alpha, col);
    push_quad(v, n, cap, p100, p000, p010, p110, nz0, kind, alpha, col);
    push_quad(v, n, cap, p000, p001, p011, p010, nx0, kind, alpha, col);
    push_quad(v, n, cap, p101, p100, p110, p111, nx1, kind, alpha, col);
    push_quad(v, n, cap, p011, p111, p110, p010, ny1, kind, alpha, col);
    push_quad(v, n, cap, p000, p100, p101, p001, ny0, kind, alpha, col);
}

static void push_sphere(TankVert *v, uint32_t *n, uint32_t cap,
                        const float cen[3], float rad, const float col[3]) {
    const int stacks = 12, slices = 20;
    const float pi = 3.14159265358979323846f;
    for (int i = 0; i < stacks; ++i) {
        float th0 = pi * (float)i / (float)stacks;
        float th1 = pi * (float)(i + 1) / (float)stacks;
        for (int j = 0; j < slices; ++j) {
            float ph0 = 2.0f * pi * (float)j / (float)slices;
            float ph1 = 2.0f * pi * (float)(j + 1) / (float)slices;
            float n00[3] = { sinf(th0) * cosf(ph0), cosf(th0), sinf(th0) * sinf(ph0) };
            float n10[3] = { sinf(th1) * cosf(ph0), cosf(th1), sinf(th1) * sinf(ph0) };
            float n11[3] = { sinf(th1) * cosf(ph1), cosf(th1), sinf(th1) * sinf(ph1) };
            float n01[3] = { sinf(th0) * cosf(ph1), cosf(th0), sinf(th0) * sinf(ph1) };
            float p00[3] = { cen[0] + n00[0] * rad, cen[1] + n00[1] * rad, cen[2] + n00[2] * rad };
            float p10[3] = { cen[0] + n10[0] * rad, cen[1] + n10[1] * rad, cen[2] + n10[2] * rad };
            float p11[3] = { cen[0] + n11[0] * rad, cen[1] + n11[1] * rad, cen[2] + n11[2] * rad };
            float p01[3] = { cen[0] + n01[0] * rad, cen[1] + n01[1] * rad, cen[2] + n01[2] * rad };
            if (*n + 6u > cap) return;
            const float *ps[6] = { p00, p10, p11, p00, p11, p01 };
            const float *ns[6] = { n00, n10, n11, n00, n11, n01 };
            for (int k = 0; k < 6; ++k) {
                v[(*n)++] = (TankVert){
                    .pos_kind  = { ps[k][0], ps[k][1], ps[k][2], 3.0f },
                    .nrm_alpha = { ns[k][0], ns[k][1], ns[k][2], 1.0f },
                    .color     = { col[0], col[1], col[2], 1.0f },
                };
            }
        }
    }
}

int fluid_renderer_init(VulkanContext *vk, FluidRenderer *r) {
    if (vk == nullptr || r == nullptr) {
        return -1;
    }
    *r = (FluidRenderer){0};
    r->part_layout = make_layout(vk, sizeof(FluidDrawPush));
    r->tank_layout = make_layout(vk, sizeof(TankPush));
    if (r->part_layout == VK_NULL_HANDLE || r->tank_layout == VK_NULL_HANDLE) {
        fluid_renderer_shutdown(vk, r);
        return -1;
    }
    if (gold_ui_init(vk, &r->ui) != 0) {
        fluid_renderer_shutdown(vk, r);
        return -1;
    }
    r->cam = (GoldOrbitCam){
        .target  = { 0.0f, 0.72f, 0.0f },
        .yaw     = 0.42f,
        .pitch   = 0.34f,
        .dist    = 6.40f,
        .fov_deg = 44.0f,
        .near_z  = 0.08f,
    };
    gold_orbit_cam_update(&r->cam);
    r->ready = true;
    return 0;
}

void fluid_renderer_shutdown(VulkanContext *vk, FluidRenderer *r) {
    if (r == nullptr) {
        return;
    }
    if (vk != nullptr) {
        gold_ui_shutdown(vk, &r->ui);
        vulkan_gfx_disarm(vk, &r->part_pipe);
        vulkan_gfx_disarm(vk, &r->tank_opaque_pipe);
        vulkan_gfx_disarm(vk, &r->tank_glass_pipe);
        if (r->part_layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(vk->device, r->part_layout, nullptr);
        }
        if (r->tank_layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(vk->device, r->tank_layout, nullptr);
        }
    }
    *r = (FluidRenderer){0};
}

void fluid_renderer_draw(VulkanContext *vk, VkCommandBuffer cmd,
                         FluidRenderer *r, const PbfSim *sim,
                         FluidVisMode vis_mode,
                         uint32_t width, uint32_t height,
                         float fps_ema) {
    if (vk == nullptr || r == nullptr || !r->ready || sim == nullptr || !sim->ready ||
        width == 0u || height == 0u) {
        return;
    }
    const VkFormat color_fmt = VK_FORMAT_B8G8R8A8_SRGB;
    arm_pipes(vk, r, color_fmt);
    gold_orbit_cam_update(&r->cam);
    const float aspect = (float)width / (float)height;

    // 1. Build opaque tank floor + metallic corner frame + wave-maker piston + obstacle sphere
    enum : uint32_t { k_opaque_cap = 2400u, k_glass_cap = 64u };
    TankVert opaque_v[k_opaque_cap];
    uint32_t opaque_n = 0u;

    const float x0 = sim->tank_min[0], x1 = sim->tank_max[0];
    const float y0 = sim->tank_min[1], y1 = sim->tank_max[1];
    const float z0 = sim->tank_min[2], z1 = sim->tank_max[2];

    // Stone tiled lab floor (slightly below y0 so water rests flush)
    const float floor_col[3] = { 0.14f, 0.17f, 0.21f };
    const float fl_p0[3] = { x0 - 0.12f, y0 - 0.01f, z0 - 0.12f };
    const float fl_p1[3] = { x1 + 0.12f, y0 - 0.01f, z0 - 0.12f };
    const float fl_p2[3] = { x1 + 0.12f, y0 - 0.01f, z1 + 0.12f };
    const float fl_p3[3] = { x0 - 0.12f, y0 - 0.01f, z1 + 0.12f };
    const float n_up[3]  = { 0.0f, 1.0f, 0.0f };
    push_quad(opaque_v, &opaque_n, k_opaque_cap, fl_p0, fl_p1, fl_p2, fl_p3, n_up, 0.0f, 1.0f, floor_col);

    // Metallic brushed frame struts at 4 vertical corners + bottom rim
    const float frame_col[3] = { 0.26f, 0.30f, 0.36f };
    const float s = 0.032f;
    push_box(opaque_v, &opaque_n, k_opaque_cap, x0 - s, y0 - s, z0 - s, x0, y1 + s, z0, 4.0f, 1.0f, frame_col);
    push_box(opaque_v, &opaque_n, k_opaque_cap, x1, y0 - s, z0 - s, x1 + s, y1 + s, z0, 4.0f, 1.0f, frame_col);
    push_box(opaque_v, &opaque_n, k_opaque_cap, x0 - s, y0 - s, z1, x0, y1 + s, z1 + s, 4.0f, 1.0f, frame_col);
    push_box(opaque_v, &opaque_n, k_opaque_cap, x1, y0 - s, z1, x1 + s, y1 + s, z1 + s, 4.0f, 1.0f, frame_col);
    push_box(opaque_v, &opaque_n, k_opaque_cap, x0 - s, y0 - 0.07f, z0 - s, x1 + s, y0 - 0.01f, z1 + s, 4.0f, 1.0f, frame_col);

    // Wave-maker piston paddle on left wall
    if (sim->wave_on || sim->piston_x > sim->tank_min[0] + 0.005f) {
        const float pis_col[3] = { 0.72f, 0.44f, 0.16f };
        push_box(opaque_v, &opaque_n, k_opaque_cap,
                 sim->piston_x - 0.045f, y0 + 0.005f, z0 + 0.01f,
                 sim->piston_x,          y1 - 0.05f,  z1 - 0.01f,
                 2.0f, 1.0f, pis_col);
    }

    // Plunging / oscillating obstacle sphere
    if (sim->obstacle_on) {
        const float sph_col[3] = { 0.84f, 0.48f, 0.24f };
        push_sphere(opaque_v, &opaque_n, k_opaque_cap, sim->obstacle_pos, sim->obstacle_rad, sph_col);
    }

    if (opaque_n > 0u) {
        const VkDeviceSize bytes = (VkDeviceSize)opaque_n * sizeof(TankVert);
        const BdaSlice sl = bda_alloc_transient(vk, bytes, 16u);
        if (sl.cpu != nullptr && vulkan_gfx_bind(vk, cmd, &r->tank_opaque_pipe)) {
            memcpy(sl.cpu, opaque_v, (size_t)bytes);
            const TankPush tp = {
                .verts_bda = sl.gpu,
                .eye_fl    = { r->cam.eye[0],   r->cam.eye[1],   r->cam.eye[2],   r->cam.focal_len },
                .right_asp = { r->cam.right[0], r->cam.right[1], r->cam.right[2], aspect },
                .up_near   = { r->cam.up[0],    r->cam.up[1],    r->cam.up[2],    r->cam.near_z },
                .fwd_time  = { r->cam.fwd[0],   r->cam.fwd[1],   r->cam.fwd[2],   sim->sim_time_s },
            };
            vulkan_cmd_push(cmd, r->tank_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                            sizeof tp, &tp);
            vkCmdDraw(cmd, opaque_n, 1u, 0u, 0u);
        }
    }

    // 2. Render 3D PBF Fluid Particles (True projective Reverse-Z sphere impostors)
    if (vulkan_gfx_bind(vk, cmd, &r->part_pipe)) {
        const FluidDrawPush fp = {
            .particles_bda = sim->particles_buf.address,
            .eye_fl        = { r->cam.eye[0],   r->cam.eye[1],   r->cam.eye[2],   r->cam.focal_len },
            .right_asp     = { r->cam.right[0], r->cam.right[1], r->cam.right[2], aspect },
            .up_near       = { r->cam.up[0],    r->cam.up[1],    r->cam.up[2],    r->cam.near_z },
            .fwd_rad       = { r->cam.fwd[0],   r->cam.fwd[1],   r->cam.fwd[2],   sim->particle_rad },
            .vis_mode      = (uint32_t)vis_mode,
            .time_s        = sim->sim_time_s,
        };
        vulkan_cmd_push(cmd, r->part_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                        sizeof fp, &fp);
        vkCmdDraw(cmd, 6u, sim->particle_count, 0u, 0u);
    }

    // 3. Render Translucent Tempered Glass Tank Walls
    TankVert glass_v[k_glass_cap];
    uint32_t glass_n = 0u;
    const float gcol[3] = { 0.40f, 0.72f, 0.90f };
    const float g000[3] = { x0, y0, z0 }, g100[3] = { x1, y0, z0 }, g110[3] = { x1, y1, z0 }, g010[3] = { x0, y1, z0 };
    const float g001[3] = { x0, y0, z1 }, g101[3] = { x1, y0, z1 }, g111[3] = { x1, y1, z1 }, g011[3] = { x0, y1, z1 };
    const float gn_z0[3] = { 0, 0, -1 }, gn_z1[3] = { 0, 0, 1 }, gn_x0[3] = { -1, 0, 0 }, gn_x1[3] = { 1, 0, 0 };
    push_quad(glass_v, &glass_n, k_glass_cap, g000, g100, g110, g010, gn_z0, 1.0f, 0.08f, gcol);
    push_quad(glass_v, &glass_n, k_glass_cap, g001, g101, g111, g011, gn_z1, 1.0f, 0.08f, gcol);
    push_quad(glass_v, &glass_n, k_glass_cap, g000, g001, g011, g010, gn_x0, 1.0f, 0.08f, gcol);
    push_quad(glass_v, &glass_n, k_glass_cap, g100, g101, g111, g110, gn_x1, 1.0f, 0.08f, gcol);

    if (glass_n > 0u) {
        const VkDeviceSize bytes = (VkDeviceSize)glass_n * sizeof(TankVert);
        const BdaSlice sl = bda_alloc_transient(vk, bytes, 16u);
        if (sl.cpu != nullptr && vulkan_gfx_bind(vk, cmd, &r->tank_glass_pipe)) {
            memcpy(sl.cpu, glass_v, (size_t)bytes);
            const TankPush tp = {
                .verts_bda = sl.gpu,
                .eye_fl    = { r->cam.eye[0],   r->cam.eye[1],   r->cam.eye[2],   r->cam.focal_len },
                .right_asp = { r->cam.right[0], r->cam.right[1], r->cam.right[2], aspect },
                .up_near   = { r->cam.up[0],    r->cam.up[1],    r->cam.up[2],    r->cam.near_z },
                .fwd_time  = { r->cam.fwd[0],   r->cam.fwd[1],   r->cam.fwd[2],   sim->sim_time_s },
            };
            vulkan_cmd_push(cmd, r->tank_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                            sizeof tp, &tp);
            vkCmdDraw(cmd, glass_n, 1u, 0u, 0u);
        }
    }

    // 4. Gold UI Glass Telemetry HUD
    gold_ui_begin(&r->ui);
    const float panel_fill[4]   = { 0.05f, 0.08f, 0.12f, 0.80f };
    const float panel_border[4] = { 0.22f, 0.68f, 0.86f, 0.55f };
    const float title_c[4]      = { 0.88f, 0.96f, 1.00f, 1.00f };
    const float accent_c[4]     = { 0.34f, 0.86f, 0.96f, 1.00f };
    const float muted_c[4]      = { 0.68f, 0.78f, 0.86f, 0.92f };

    gold_ui_rect(&r->ui, 16.0f, 16.0f, 448.0f, 128.0f, panel_fill, panel_border, 12.0f, 1.5f, 10.0f);
    gold_ui_text(&r->ui, "FLUID FLIP / 3D GPU PBF WAVE TANK  [v0.4.0]",
                 30.0f, 40.0f, 16.0f, GOLD_ALIGN_LEFT, title_c);

    char line1[160], line2[160], line3[160];
    snprintf(line1, sizeof line1, "Preset: %s   |   View: %s",
             fluid_preset_name(sim->preset), fluid_vis_name(vis_mode));
    snprintf(line2, sizeof line2, "Particles: %u  |  GPU Step: %.2f ms  |  FPS: %.0f  |  HW: %s",
             sim->particle_count, (double)sim->last_gpu_ms, (double)fps_ema, gold_profile_name());
    snprintf(line3, sizeof line3, "Wave: %s   |   Obstacle: %s   |   State: %s",
             sim->wave_on ? "ON" : "OFF",
             sim->obstacle_on ? "ACTIVE" : "OFF",
             sim->paused ? "PAUSED" : "LIVE");

    gold_ui_text(&r->ui, line1, 30.0f, 66.0f, 13.0f, GOLD_ALIGN_LEFT, accent_c);
    gold_ui_text(&r->ui, line2, 30.0f, 90.0f, 13.0f, GOLD_ALIGN_LEFT, muted_c);
    gold_ui_text(&r->ui, line3, 30.0f, 114.0f, 13.0f, GOLD_ALIGN_LEFT, muted_c);

    // Bottom keybind bar
    gold_ui_rect(&r->ui, 16.0f, (float)height - 44.0f, 764.0f, 30.0f, panel_fill, panel_border, 8.0f, 1.0f, 6.0f);
    gold_ui_text(&r->ui, "[1-4] Presets  |  [W] Wave Piston  |  [O] Obstacle Sphere  |  [V] Shade Mode  |  [Space] Pause  |  [R] Reset  |  Drag/Wheel Orbit",
                 28.0f, (float)height - 24.0f, 12.0f, GOLD_ALIGN_LEFT, muted_c);

    gold_ui_flush(vk, cmd, &r->ui, color_fmt, VK_FORMAT_D32_SFLOAT, width, height, sim->sim_time_s);
}
