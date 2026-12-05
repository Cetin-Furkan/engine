#include "backend/internal.h"
#include "gpu/exec.h"
#include "ring/ring.h"
#include "system/system.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// ============================================================================
// GPU-Math & Terrain Streaming Backend Lifecycle & Ray-DEM Solver (lifecycle.c)
// ============================================================================

static char  s_custom_overlay_path[1024];
static char  s_custom_pack_path[1024];

static const char *k_default_pack_rel    = "examples/demo/maps/baklan_besparmak.gmpack";
static const char *k_default_survey_rel  = "examples/demo/maps/besparmak_survey.manifest";
static const char *k_default_overlay_rel = "examples/demo/maps/overlay.png";

static void resolve_rel_or_exe_path(const char *rel_path, char *out, size_t cap) {
    if (rel_path == nullptr || rel_path[0] == '\0') {
        out[0] = '\0';
        return;
    }
    int wrote = snprintf(out, cap, "%s", rel_path);
    if (wrote > 0 && (size_t)wrote < cap && access(out, R_OK) == 0) {
        return;
    }
    if (rel_path[0] == '/') {
        return;
    }
    char exe[1024];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1u);
    if (n > 0 && (size_t)n < sizeof exe) {
        exe[n] = '\0';
        for (uint32_t up = 0u; up < 6u; ++up) {
            char *slash = strrchr(exe, '/');
            if (slash == nullptr || slash == exe) {
                break;
            }
            *slash = '\0';
            int w = snprintf(out, cap, "%s/%s", exe, rel_path);
            if (w > 0 && (size_t)w < cap && access(out, R_OK) == 0) {
                return;
            }
        }
    }
    snprintf(out, cap, "%s", rel_path);
}

static void resolve_pack_path(char *out, size_t cap) {
    const char *cand = (s_custom_pack_path[0] != '\0') ? s_custom_pack_path : k_default_pack_rel;
    resolve_rel_or_exe_path(cand, out, cap);
}

static void resolve_epack_path(const char *pack_path, char *out, size_t cap) {
    if (pack_path == nullptr || pack_path[0] == '\0') {
        snprintf(out, cap, "examples/demo/maps/baklan_besparmak.epack");
        return;
    }
    const char *ext = strrchr(pack_path, '.');
    if (ext != nullptr && strcmp(ext, ".epack") == 0) {
        snprintf(out, cap, "%s", pack_path);
        return;
    }
    if (ext != nullptr && strcmp(ext, ".gmpack") == 0) {
        size_t stem_len = (size_t)(ext - pack_path);
        if (stem_len + 7u < cap) {
            memcpy(out, pack_path, stem_len);
            snprintf(out + stem_len, cap - stem_len, ".epack");
            return;
        }
    }
    snprintf(out, cap, "%s.epack", pack_path);
}

static void resolve_survey_manifest_path(const char *pack_path, char *out, size_t cap) {
    const char *env_man = getenv("ENGINE_SURVEY_MANIFEST");
    if (env_man != nullptr && env_man[0] != '\0') {
        snprintf(out, cap, "%s", env_man);
        return;
    }
    if (pack_path != nullptr && pack_path[0] != '\0') {
        const char *slash = strrchr(pack_path, '/');
        if (slash != nullptr) {
            size_t dir_len = (size_t)(slash - pack_path);
            if (dir_len + 28u < cap) {
                memcpy(out, pack_path, dir_len);
                snprintf(out + dir_len, cap - dir_len, "/besparmak_survey.manifest");
                return;
            }
        }
    }
    snprintf(out, cap, "%s", k_default_survey_rel);
}

static void resolve_overlay_image_path(const char *pack_path, char *out, size_t cap) {
    if (s_custom_overlay_path[0] != '\0') {
        snprintf(out, cap, "%s", s_custom_overlay_path);
        return;
    }
    if (pack_path != nullptr && pack_path[0] != '\0') {
        const char *slash = strrchr(pack_path, '/');
        if (slash != nullptr) {
            size_t dir_len = (size_t)(slash - pack_path);
            if (dir_len + 20u < cap) {
                static const char *const k_candidates[] = {
                    "/overlay.png",
                    "/overlay.jpg",
                    "/overlay.jpeg",
                };
                for (size_t i = 0u; i < 3u; ++i) {
                    memcpy(out, pack_path, dir_len);
                    snprintf(out + dir_len, cap - dir_len, "%s", k_candidates[i]);
                    if (access(out, R_OK) == 0) {
                        return;
                    }
                }
                memcpy(out, pack_path, dir_len);
                snprintf(out + dir_len, cap - dir_len, "/overlay.png");
                return;
            }
        }
    }
    snprintf(out, cap, "%s", k_default_overlay_rel);
}

static bool overlay_paths_match(const char *a, const char *b) {
    if (a == nullptr || b == nullptr || a[0] == '\0' || b[0] == '\0') {
        return false;
    }
    if (strcmp(a, b) == 0) {
        return true;
    }
    const char *ba = strrchr(a, '/');
    const char *bb = strrchr(b, '/');
    ba = (ba != nullptr) ? (ba + 1) : a;
    bb = (bb != nullptr) ? (bb + 1) : b;
    return strcmp(ba, bb) == 0;
}

static bool ensure_overlay_buffer(void) {
    if (g_backend.overlay_gpu_pixels != nullptr && g_backend.overlay_buf.address != 0ull) {
        return true;
    }
    if (g_backend.vk == nullptr || g_backend.vk->device == VK_NULL_HANDLE ||
        g_backend.overlay_bda_bytes == 0u) {
        return false;
    }
    if (da_buffer_create(g_backend.vk, g_backend.overlay_bda_bytes,
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                         true, &g_backend.overlay_buf) != 0 ||
        g_backend.overlay_buf.map == nullptr || g_backend.overlay_buf.address == 0ull) {
        da_buffer_destroy(g_backend.vk, &g_backend.overlay_buf);
        fprintf(stderr, "[Backend Error] Failed to allocate lazy GPU BDA bird's-eye overlay buffer\n");
        return false;
    }
    system_vma_set_name(g_backend.overlay_buf.map, g_backend.overlay_bda_bytes, "engine_gpu_math_overlay");
    g_backend.overlay_gpu_pixels = (uint32_t *)g_backend.overlay_buf.map;
    return true;
}

static void sync_committed_ortho_layers_to_bda(void) {
    if (g_backend.gpu_hdr == nullptr) {
        return;
    }
    memset(&g_backend.gpu_hdr->ortho_layers, 0, sizeof g_backend.gpu_hdr->ortho_layers);
    g_backend.gpu_hdr->ortho_layer_count = 0u;
    if (g_backend.survey.ortho_overlay_count == 0u) {
        return;
    }
    if (!ensure_overlay_buffer()) {
        return;
    }

    size_t   arena_off_bytes = (size_t)k_backend_overlay_live_bytes;
    size_t   arena_cap_bytes = g_backend.overlay_bda_bytes > 0u
        ? g_backend.overlay_bda_bytes
        : (size_t)k_backend_overlay_bda_bytes;
    uint8_t *base_ptr        = (uint8_t *)g_backend.overlay_gpu_pixels;
    uint64_t base_bda        = g_backend.overlay_buf.address;

    uint32_t out_cnt = 0u;
    for (uint32_t i = 0u;
         i < g_backend.survey.ortho_overlay_count && out_cnt < k_gmpack_max_ortho_layers;
         ++i) {
        const TerrainOrthoOverlay *ov = &g_backend.survey.ortho_overlays[i];
        if (ov->rgba_pixels == nullptr || ov->width_px == 0u || ov->height_px == 0u) {
            continue;
        }
        uint32_t dst_w = ov->width_px > k_backend_overlay_max_dim ? k_backend_overlay_max_dim : ov->width_px;
        uint32_t dst_h = ov->height_px > k_backend_overlay_max_dim ? k_backend_overlay_max_dim : ov->height_px;
        size_t   bytes = (size_t)dst_w * (size_t)dst_h * sizeof(uint32_t);
        size_t   aligned_off = (arena_off_bytes + 63u) & ~(size_t)63u;
        if (aligned_off + bytes > arena_cap_bytes) {
            break;
        }
        uint32_t *dst_px = (uint32_t *)(base_ptr + aligned_off);
        if (dst_w == ov->width_px && dst_h == ov->height_px) {
            memcpy(dst_px, ov->rgba_pixels, bytes);
        } else {
            for (uint32_t y = 0u; y < dst_h; ++y) {
                uint32_t sy = (uint32_t)(((uint64_t)y * ov->height_px) / dst_h);
                for (uint32_t x = 0u; x < dst_w; ++x) {
                    uint32_t sx = (uint32_t)(((uint64_t)x * ov->width_px) / dst_w);
                    dst_px[y * dst_w + x] = ov->rgba_pixels[sy * ov->width_px + sx];
                }
            }
        }
        // If the live alignment preview is actively shown for this exact image, suppress the
        // committed layer temporarily so WASD movement and O/P transparency show cleanly against
        // the underlying map without a frozen duplicate copy underneath.
        bool is_being_edited = g_backend.overlay_active && !g_backend.overlay_preview_hidden &&
                               overlay_paths_match(ov->image_path, g_backend.overlay_image_path);
        g_backend.gpu_hdr->ortho_layers[out_cnt] = (GpuMathOrthoOverlay){
            .pixels_bda    = base_bda + (uint64_t)aligned_off,
            .width_px      = dst_w,
            .height_px     = dst_h,
            .center_x      = ov->center_x,
            .center_y      = ov->center_y,
            .half_span_x   = ov->half_span_x,
            .half_span_y   = ov->half_span_y,
            .opacity       = fminf(fmaxf(ov->blend_weight, 0.0f), 1.0f),
            .active        = is_being_edited ? 0u : 1u,
            .scale_pct_x   = 100.0f,
            .scale_pct_y   = 100.0f,
            .committed_cnt = out_cnt + 1u,
        };
        arena_off_bytes = aligned_off + bytes;
        out_cnt++;
    }
    g_backend.gpu_hdr->ortho_layer_count = out_cnt;
}

static void sync_gpu_overlay_header(void) {
    if (g_backend.gpu_hdr == nullptr) {
        return;
    }
    if (!g_backend.overlay_active || g_backend.overlay_w == 0u || g_backend.overlay_h == 0u ||
        g_backend.overlay_buf.address == 0ull) {
        memset(&g_backend.gpu_hdr->overlay, 0, sizeof g_backend.gpu_hdr->overlay);
        return;
    }
    float hx = g_backend.overlay_base_half_x * g_backend.overlay_scale_x;
    float hy = g_backend.overlay_base_half_y * g_backend.overlay_scale_y;
    g_backend.gpu_hdr->overlay = (GpuMathOrthoOverlay){
        .pixels_bda    = g_backend.overlay_buf.address,
        .width_px      = g_backend.overlay_w,
        .height_px     = g_backend.overlay_h,
        .center_x      = g_backend.overlay_center_x,
        .center_y      = g_backend.overlay_center_y,
        .half_span_x   = hx,
        .half_span_y   = hy,
        .opacity       = g_backend.overlay_opacity,
        .active        = g_backend.overlay_preview_hidden ? 0u : 1u,
        .scale_pct_x   = g_backend.overlay_scale_x * 100.0f,
        .scale_pct_y   = g_backend.overlay_scale_y * 100.0f,
        .committed_cnt = g_backend.overlay_committed_cnt,
    };
}

static uint32_t sample_tile_rgba_bilinear_raw(const EpackTileBlock *blk, float u, float v) {
    float tx = fminf(fmaxf(u, 0.0f), 1.0f) * (float)(k_gmpack_tile_dim - 1u);
    float ty = fminf(fmaxf(v, 0.0f), 1.0f) * (float)(k_gmpack_tile_dim - 1u);
    uint32_t x0 = (uint32_t)floorf(tx);
    uint32_t y0 = (uint32_t)floorf(ty);
    uint32_t x1 = x0 + 1u < k_gmpack_tile_dim ? x0 + 1u : k_gmpack_tile_dim - 1u;
    uint32_t y1 = y0 + 1u < k_gmpack_tile_dim ? y0 + 1u : k_gmpack_tile_dim - 1u;
    float fx = tx - (float)x0;
    float fy = ty - (float)y0;

    uint32_t c00 = backend_epack_load_rgba8(blk, x0, y0);
    uint32_t c10 = backend_epack_load_rgba8(blk, x1, y0);
    uint32_t c01 = backend_epack_load_rgba8(blk, x0, y1);
    uint32_t c11 = backend_epack_load_rgba8(blk, x1, y1);

    uint32_t out_rgba = 0xFF000000u;
    for (uint32_t ch = 0u; ch < 3u; ++ch) {
        uint32_t shift = ch * 8u;
        float v00 = (float)((c00 >> shift) & 0xFFu);
        float v10 = (float)((c10 >> shift) & 0xFFu);
        float v01 = (float)((c01 >> shift) & 0xFFu);
        float v11 = (float)((c11 >> shift) & 0xFFu);
        float vx0 = v00 + (v10 - v00) * fx;
        float vx1 = v01 + (v11 - v01) * fx;
        float val = vx0 + (vx1 - vx0) * fy;
        uint32_t byte_v = (uint32_t)fminf(fmaxf(lrintf(val), 0L), 255L);
        out_rgba |= (byte_v << shift);
    }
    return out_rgba;
}

static void ensure_default_overlay_image(const char *img_path) {
    if (img_path == nullptr || img_path[0] == '\0' || access(img_path, R_OK) == 0) {
        return;
    }
    if (g_backend.gpu_hdr == nullptr || g_backend.epack_path[0] == '\0') {
        return;
    }
    constexpr uint32_t k_dim = 512u;
    constexpr float    k_cx  = 1595.0f;
    constexpr float    k_cy  = -650.0f;
    constexpr float    k_hx  = 650.0f;
    constexpr float    k_hy  = 650.0f;

    uint32_t *base_px = (uint32_t *)malloc((size_t)k_dim * (size_t)k_dim * sizeof(uint32_t));
    uint32_t *out_px  = (uint32_t *)malloc((size_t)k_dim * (size_t)k_dim * sizeof(uint32_t));
    if (base_px == nullptr || out_px == nullptr) {
        free(base_px);
        free(out_px);
        return;
    }

    // Load up to 4 overlapping LOD-4 .epack tiles covering [k_cx - k_hx, k_cx + k_hx] x [k_cy - k_hy, k_cy + k_hy]
    uint32_t        leaf_ids[4]   = {0u, 0u, 0u, 0u};
    EpackTileBlock *leaf_tiles[4] = {nullptr, nullptr, nullptr, nullptr};
    uint32_t        leaf_cnt      = 0u;
    for (uint32_t idx = 85u; idx < k_gmpack_node_count && leaf_cnt < 4u; ++idx) {
        const GpuMathQuadNode *n = &g_backend.gpu_hdr->nodes[idx];
        if (n->world_max_x < k_cx - k_hx || n->world_min_x > k_cx + k_hx ||
            n->world_max_y < k_cy - k_hy || n->world_min_y > k_cy + k_hy) {
            continue;
        }
        EpackTileBlock *blk = aligned_alloc(4096u, sizeof(EpackTileBlock));
        if (blk != nullptr && backend_terrain_read_epack_tile(g_backend.epack_path, idx, blk) == 0) {
            leaf_ids[leaf_cnt]   = idx;
            leaf_tiles[leaf_cnt] = blk;
            leaf_cnt++;
        } else {
            free(blk);
        }
    }

    for (uint32_t py = 0u; py < k_dim; ++py) {
        float v_img = ((float)py + 0.5f) / (float)k_dim;
        float wy    = k_cy + (0.5f - v_img) * (2.0f * k_hy);
        for (uint32_t px = 0u; px < k_dim; ++px) {
            float u_img = ((float)px + 0.5f) / (float)k_dim;
            float wx    = k_cx + (u_img - 0.5f) * (2.0f * k_hx);

            const GpuMathQuadNode *node = &g_backend.gpu_hdr->nodes[0];
            const EpackTileBlock  *blk  = &g_backend.gpu_tiles[0];
            for (uint32_t k = 0u; k < leaf_cnt; ++k) {
                const GpuMathQuadNode *cand = &g_backend.gpu_hdr->nodes[leaf_ids[k]];
                if (wx >= cand->world_min_x && wx <= cand->world_max_x &&
                    wy >= cand->world_min_y && wy <= cand->world_max_y) {
                    node = cand;
                    blk  = leaf_tiles[k];
                    break;
                }
            }
            float u_tile = (wx - node->world_min_x) / fmaxf(node->world_max_x - node->world_min_x, 1.0f);
            float v_tile = (wy - node->world_min_y) / fmaxf(node->world_max_y - node->world_min_y, 1.0f);
            base_px[py * k_dim + px] = sample_tile_rgba_bilinear_raw(blk, u_tile, v_tile);
        }
    }

    // Apply unsharp mask + sub-meter aerial micro-detail enhancement so default overlay.png is crisp HD
    for (uint32_t py = 0u; py < k_dim; ++py) {
        uint32_t ym = py > 0u ? py - 1u : 0u;
        uint32_t yp = py + 1u < k_dim ? py + 1u : k_dim - 1u;
        for (uint32_t px = 0u; px < k_dim; ++px) {
            uint32_t xm = px > 0u ? px - 1u : 0u;
            uint32_t xp = px + 1u < k_dim ? px + 1u : k_dim - 1u;
            uint32_t cc = base_px[py * k_dim + px];
            uint32_t cl = base_px[py * k_dim + xm];
            uint32_t cr = base_px[py * k_dim + xp];
            uint32_t cd = base_px[ym * k_dim + px];
            uint32_t cu = base_px[yp * k_dim + px];

            uint32_t h = (px * 374761393u + py * 668265263u) ^ 0x9E3779B9u;
            h = (h ^ (h >> 13u)) * 1274126177u;
            float grain = ((float)(h & 0xFFu) / 255.0f - 0.5f) * 7.0f;

            uint32_t packed = 0xFF000000u;
            for (uint32_t ch = 0u; ch < 3u; ++ch) {
                uint32_t s = ch * 8u;
                float vc   = (float)((cc >> s) & 0xFFu);
                float blur = 0.25f * (float)(((cl >> s) & 0xFFu) + ((cr >> s) & 0xFFu) +
                                             ((cd >> s) & 0xFFu) + ((cu >> s) & 0xFFu));
                float sharp = vc + (vc - blur) * 1.45f + grain;
                uint32_t bv = (uint32_t)fminf(fmaxf(lrintf(sharp), 0L), 255L);
                packed |= (bv << s);
            }
            out_px[py * k_dim + px] = packed;
        }
    }

    (void)backend_survey_save_png_file(img_path, out_px, k_dim, k_dim);
    for (uint32_t k = 0u; k < leaf_cnt; ++k) {
        free(leaf_tiles[k]);
    }
    free(base_px);
    free(out_px);
}

static void load_overlay_into_bda(void) {
    if (g_backend.gpu_hdr == nullptr) {
        return;
    }
    resolve_overlay_image_path(g_backend.pack_path,
                               g_backend.overlay_image_path,
                               sizeof g_backend.overlay_image_path);
    ensure_default_overlay_image(g_backend.overlay_image_path);

    uint32_t  raw_w      = 0u;
    uint32_t  raw_h      = 0u;
    uint32_t *raw_pixels = nullptr;
    if (backend_survey_load_image_file(g_backend.overlay_image_path, &raw_pixels, &raw_w, &raw_h) != 0 ||
        raw_pixels == nullptr || raw_w == 0u || raw_h == 0u) {
        g_backend.overlay_active = false;
        sync_gpu_overlay_header();
        return;
    }

    if (!ensure_overlay_buffer()) {
        free(raw_pixels);
        g_backend.overlay_active = false;
        sync_gpu_overlay_header();
        return;
    }

    uint32_t dst_w = raw_w > k_backend_overlay_max_dim ? k_backend_overlay_max_dim : raw_w;
    uint32_t dst_h = raw_h > k_backend_overlay_max_dim ? k_backend_overlay_max_dim : raw_h;
    uint32_t *fit_pixels = raw_pixels;
    if (dst_w != raw_w || dst_h != raw_h) {
        fit_pixels = (uint32_t *)malloc((size_t)dst_w * (size_t)dst_h * sizeof(uint32_t));
        if (fit_pixels == nullptr) {
            free(raw_pixels);
            return;
        }
        for (uint32_t y = 0u; y < dst_h; ++y) {
            uint32_t sy = (uint32_t)(((uint64_t)y * raw_h) / dst_h);
            for (uint32_t x = 0u; x < dst_w; ++x) {
                uint32_t sx = (uint32_t)(((uint64_t)x * raw_w) / dst_w);
                fit_pixels[y * dst_w + x] = raw_pixels[sy * raw_w + sx];
            }
        }
        free(raw_pixels);
    }

    free(g_backend.overlay_cpu_pixels);
    g_backend.overlay_cpu_pixels = fit_pixels;
    g_backend.overlay_w          = dst_w;
    g_backend.overlay_h          = dst_h;
    memcpy(g_backend.overlay_gpu_pixels, fit_pixels, (size_t)dst_w * (size_t)dst_h * sizeof(uint32_t));

    if (!g_backend.overlay_active) {
        float aspect = (float)dst_h / fmaxf((float)dst_w, 1.0f);
        g_backend.overlay_center_x       = 1595.0f;
        g_backend.overlay_center_y       = -650.0f;
        g_backend.overlay_base_half_x    = 650.0f;
        g_backend.overlay_base_half_y    = 650.0f * aspect;
        g_backend.overlay_scale_x        = 1.0f;
        g_backend.overlay_scale_y        = 1.0f;
        g_backend.overlay_opacity        = 0.50f; // Starts at 50% transparency (50% opacity)
        g_backend.overlay_preview_hidden = false;
        for (uint32_t i = 0u; i < g_backend.survey.ortho_overlay_count; ++i) {
            const TerrainOrthoOverlay *saved = &g_backend.survey.ortho_overlays[i];
            if (overlay_paths_match(saved->image_path, g_backend.overlay_image_path)) {
                g_backend.overlay_center_x       = saved->center_x;
                g_backend.overlay_center_y       = saved->center_y;
                g_backend.overlay_scale_x        = saved->half_span_x / fmaxf(g_backend.overlay_base_half_x, 1.0f);
                g_backend.overlay_scale_y        = saved->half_span_y / fmaxf(g_backend.overlay_base_half_y, 1.0f);
                g_backend.overlay_preview_hidden = true;
            }
        }
        g_backend.overlay_active = true;
    } else {
        float aspect = (float)dst_h / fmaxf((float)dst_w, 1.0f);
        g_backend.overlay_base_half_y = g_backend.overlay_base_half_x * aspect;
    }
    sync_committed_ortho_layers_to_bda();
    sync_gpu_overlay_header();
}

static GpuMathTileBlock *ensure_lifecycle_scratch(void) {
    if (g_backend.fuse_scratch == nullptr) {
        g_backend.fuse_scratch = aligned_alloc(4096u, sizeof(GpuMathTileBlock));
    }
    return g_backend.fuse_scratch;
}

static void free_v2_tables(void) {
    free(g_backend.v2_nodes);
    free(g_backend.v2_node_inflight);
    free(g_backend.v2_node_to_slot);
    g_backend.v2_nodes         = nullptr;
    g_backend.v2_node_inflight = nullptr;
    g_backend.v2_node_to_slot  = nullptr;
    g_backend.v2_node_count    = 0u;
    g_backend.v2_max_lod       = 0u;
    g_backend.v2_flags         = 0u;
    g_backend.is_v2            = false;
    memset(g_backend.v2_leaf_disk_ids, 0, sizeof g_backend.v2_leaf_disk_ids);
}

static bool load_archive_into_bda(void) {
    if (g_backend.gpu_hdr == nullptr || g_backend.gpu_tiles == nullptr) {
        return false;
    }
    backend_stream_drain_inflight();
    const uint32_t slot_cap = backend_slot_cap();
    for (uint32_t s = 0u; s < slot_cap; ++s) {
        g_backend.slot_to_node[s]   = UINT32_MAX;
        g_backend.slot_lru_clock[s] = 0u;
        g_backend.slot_dirty[s]     = 0u;
        g_backend.slot_inflight[s]  = 0u;
    }
    memset(g_backend.node_inflight, 0, sizeof g_backend.node_inflight);
    g_backend.pending_needed_count = 0u;
    g_backend.dirty_slot_count     = 0u;
    g_backend.dirty_slots_mask     = 0ull;
    for (uint32_t c = 0u; c < k_backend_cell_ring_cap; ++c) {
        cell64_init(&g_backend.cells[c], (uint8_t)(c + 1u));
    }

    if (g_backend.pack_fd >= 0) {
        close(g_backend.pack_fd);
        g_backend.pack_fd = -1;
    }
    memset(g_backend.node_fuse_state, 0, sizeof g_backend.node_fuse_state);
    for (uint32_t i = 0u; i < k_gmpack_node_count; ++i) {
        free(g_backend.fused_cache[i]);
        g_backend.fused_cache[i] = nullptr;
    }
    free_v2_tables();

    EpackDiskNode *v2_nodes = nullptr;
    uint32_t       v2_count = 0u;
    if (backend_terrain_read_epack_v2(g_backend.epack_path, g_backend.gpu_hdr,
                                      &v2_nodes, &v2_count) == 0) {
        if (backend_terrain_read_epack_tile_v2(g_backend.epack_path, &v2_nodes[0],
                                               &g_backend.gpu_tiles[0]) != 0) {
            free(v2_nodes);
            return false;
        }
        const EpackV2Meta *meta = backend_epack_v2_meta_const(g_backend.gpu_hdr);
        g_backend.is_v2          = true;
        g_backend.v2_nodes       = v2_nodes;
        g_backend.v2_node_count  = v2_count;
        g_backend.v2_max_lod     = meta->max_lod;
        g_backend.v2_flags       = meta->flags;
        g_backend.v2_node_inflight = (uint8_t *)calloc(v2_count, 1u);
        g_backend.v2_node_to_slot  = (uint32_t *)malloc((size_t)v2_count * sizeof(uint32_t));
        if (g_backend.v2_node_inflight == nullptr || g_backend.v2_node_to_slot == nullptr) {
            free_v2_tables();
            return false;
        }
        for (uint32_t i = 0u; i < v2_count; ++i) {
            g_backend.v2_node_to_slot[i] = UINT32_MAX;
        }
        g_backend.v2_node_to_slot[0] = 0u;
        g_backend.slot_to_node[0]    = 0u;
        g_backend.slot_lru_clock[0]  = ++g_backend.lru_tick;
        g_backend.slot_dirty[0]      = 1u;
        g_backend.dirty_slot_count   = 1u;
        g_backend.dirty_slots_mask   = 1ull;

        memset(g_backend.gpu_hdr->nodes, 0, sizeof g_backend.gpu_hdr->nodes);
        float half = fmaxf(g_backend.gpu_hdr->dir.world_half_extent, 1.0f);
        GpuMathQuadNode *root = &g_backend.gpu_hdr->nodes[0];
        root->rel_ssd_payload = relptr2d_pack((int32_t)k_gmpack_header_blocks, 0, 0, 0u, 1u);
        root->rel_gpu_payload = relptr2d_pack((int32_t)k_gmpack_header_blocks, 0, 0, 0u, 1u);
        uint32_t emin_b = 0u, emax_b = 0u;
        memcpy(&emin_b, &v2_nodes[0].elev_min_m, sizeof emin_b);
        memcpy(&emax_b, &v2_nodes[0].elev_max_m, sizeof emax_b);
        root->rel_children = (RelPtr2D)((uint64_t)emin_b | ((uint64_t)emax_b << 32u));
        root->header       = gpumath_tile_header_pack(
            k_gmpack_header_blocks, 0u, 0u, k_tile_flag_resident | k_tile_flag_pinned,
            fmaxf(v2_nodes[0].elev_min_m, 0.0f), fmaxf(v2_nodes[0].elev_max_m, 1.0f));
        root->world_min_x  = -half;
        root->world_min_y  = -half;
        root->world_max_x  = half;
        root->world_max_y  = half;
        root->node_index   = 0u;
        root->parent_index = 0u;
        root->gpu_slot     = 0u;
        root->lod          = 0u;
        root->resident     = 1u;
        root->elev_mean_m  = v2_nodes[0].elev_mean_m;

        g_backend.gpu_hdr->dir.resident_tile_count = 1u;
        g_backend.gpu_hdr->dir.active_leaf_count   = 1u;
        g_backend.gpu_hdr->dir.active_leaves[0]    = 0u;

        backend_survey_dataset_free(&g_backend.survey);
        backend_survey_dataset_init(&g_backend.survey);
        backend_gpu_survey_clear();
        g_backend.survey_manifest_path[0] = '\0';
        g_backend.overlay_active          = false;
        g_backend.gpu_hdr->overlay        = (GpuMathOrthoOverlay){0};
        g_backend.gpu_hdr->ortho_layer_count = 0u;

        float restore_fx   = g_backend.have_focus ? g_backend.last_focus_x : 0.0f;
        float restore_fy   = g_backend.have_focus ? g_backend.last_focus_y : 0.0f;
        float restore_zoom = g_backend.have_focus ? g_backend.last_zoom    : 0.06f;
        g_backend.have_focus = false;
        backend_gpu_directory_sync();
        (void)backend_update_camera_zoom(restore_fx, restore_fy, restore_zoom);

        if (g_backend.indirect_hdr != nullptr) {
            TerrainCullParams init_cull = {
                .width          = 1920u,
                .height         = 1080u,
                .elev_base_m    = backend_elev_base_m(),
                .vertical_scale = backend_vertical_scale(),
                .verts_per_tile = (64u * 64u + 64u) * 6u,
                .qx             = 0.0f,
                .qy             = 0.0f,
                .qz             = 0.0f,
                .qw             = 1.0f,
                .cam_x          = restore_fx,
                .cam_y          = restore_fy,
                .cam_z          = 300.0f,
                .zoom           = restore_zoom,
            };
            (void)backend_stream_cull_frustum(g_backend.gpu_hdr, &init_cull, backend_indirect_slot_cpu(0u));
            for (uint32_t s = 1u; s < k_backend_indirect_slots; ++s) {
                *backend_indirect_slot_cpu(s) = *backend_indirect_slot_cpu(0u);
            }
        }
        return true;
    }

    if (strstr(g_backend.epack_path, "baklan") == nullptr) {
        fprintf(stderr,
                "[Backend] Real .epack v2 map '%s' not found or unreadable (run scripts/build_hydro_maps.py).\n",
                g_backend.epack_path);
        return false;
    }

    if (backend_terrain_read_epack_header(g_backend.epack_path, g_backend.pack_path, g_backend.gpu_hdr) != 0) {
        return false;
    }
    if (backend_terrain_read_epack_tile(g_backend.epack_path, 0u, &g_backend.gpu_tiles[0]) != 0) {
        return false;
    }

    resolve_survey_manifest_path(g_backend.pack_path,
                                 g_backend.survey_manifest_path,
                                 sizeof g_backend.survey_manifest_path);
    backend_survey_dataset_free(&g_backend.survey);
    backend_survey_dataset_init(&g_backend.survey);
    (void)backend_survey_ensure_default_manifest(g_backend.survey_manifest_path, &g_backend.gpu_hdr->dir);
    (void)backend_survey_load_manifest(&g_backend.survey,
                                       &g_backend.gpu_hdr->dir,
                                       g_backend.survey_manifest_path);
    if (g_backend.survey.persist_gmpack) {
        if (backend_survey_apply_to_pack_file(&g_backend.survey,
                                              g_backend.pack_path,
                                              &g_backend.survey.last_stats) == 0) {
            (void)backend_terrain_read_epack_header(g_backend.epack_path, g_backend.pack_path, g_backend.gpu_hdr);
            (void)backend_terrain_read_epack_tile(g_backend.epack_path, 0u, &g_backend.gpu_tiles[0]);
        }
    } else if (backend_survey_tile_may_overlap(&g_backend.survey, &g_backend.gpu_hdr->nodes[0])) {
        GpuMathTileBlock *scratch = ensure_lifecycle_scratch();
        if (scratch != nullptr) {
            backend_epack_decode_tile(&g_backend.gpu_tiles[0], scratch);
            bool changed = backend_survey_fuse_tile(&g_backend.survey,
                                                    g_backend.gpu_hdr,
                                                    0u,
                                                    scratch,
                                                    &g_backend.survey.last_stats);
            if (changed) {
                backend_epack_encode_tile(scratch, &g_backend.gpu_tiles[0]);
                g_backend.fused_cache[0] = (EpackTileBlock *)malloc(sizeof(EpackTileBlock));
                if (g_backend.fused_cache[0] != nullptr) {
                    memcpy(g_backend.fused_cache[0], &g_backend.gpu_tiles[0], sizeof(EpackTileBlock));
                    g_backend.node_fuse_state[0] = 2u;
                }
            } else {
                g_backend.node_fuse_state[0] = 1u;
            }
        }
    } else {
        g_backend.node_fuse_state[0] = 1u;
    }

    // Mark only root node 0 resident in slot 0 initially; finer LODs stream on demand
    for (uint32_t i = 0u; i < k_gmpack_node_count; ++i) {
        GpuMathQuadNode *n = &g_backend.gpu_hdr->nodes[i];
        uint8_t dec_x = 0u;
        uint8_t dec_y = 0u;
        uint32_t blk   = 0u;
        uint16_t mrt   = 0u;
        uint8_t  lod   = 0u;
        uint8_t  flags = 0u;
        float    min_e = 0.0f;
        float    max_e = 0.0f;
        gpumath_tile_header_unpack(n->header, &blk, &mrt, &lod, &flags, &min_e, &max_e);
        relptr2d_morton2d_decode(mrt, &dec_x, &dec_y);
        if (i == 0u) {
            n->rel_gpu_payload = relptr2d_pack((int32_t)k_gmpack_header_blocks, (int16_t)dec_x, (int16_t)dec_y, 0u, 1u);
            n->gpu_slot        = 0u;
            n->resident        = 1u;
        } else {
            n->rel_gpu_payload = k_relptr2d_null;
            n->gpu_slot        = 0u;
            n->resident        = 0u;
        }
    }

    float default_fx = 1595.0f;
    float default_fy = -650.0f;
    if (g_backend.survey.ortho_overlay_count > 0u) {
        const TerrainOrthoOverlay *last_ov =
            &g_backend.survey.ortho_overlays[g_backend.survey.ortho_overlay_count - 1u];
        default_fx = last_ov->center_x;
        default_fy = last_ov->center_y;
    }
    float restore_fx   = g_backend.have_focus ? g_backend.last_focus_x : default_fx;
    float restore_fy   = g_backend.have_focus ? g_backend.last_focus_y : default_fy;
    float restore_zoom = g_backend.have_focus ? g_backend.last_zoom    : 0.16f;

    g_backend.slot_to_node[0]   = 0u;
    g_backend.slot_lru_clock[0] = ++g_backend.lru_tick;
    g_backend.slot_dirty[0]     = 1u;
    g_backend.dirty_slot_count  = 1u;
    g_backend.dirty_slots_mask  = 1u;
    g_backend.have_focus        = false;
    backend_gpu_directory_sync();

    // Perform initial LOD cut for default opening pose (or preserved focus on hot-reload)
    (void)backend_update_camera_zoom(restore_fx, restore_fy, restore_zoom);

    // Load the Bird's-Eye Orthophoto Overlay into GPU BDA and set 50% transparency
    load_overlay_into_bda();

    if (g_backend.indirect_hdr != nullptr) {
        TerrainCullParams init_cull = {
            .width          = 1920u,
            .height         = 1080u,
            .elev_base_m    = k_besparmak_elev_min,
            .vertical_scale = 1.15f,
            .verts_per_tile = (64u * 64u + 64u) * 6u,
            .qx             = 0.0f,
            .qy             = 0.0f,
            .qz             = 0.0f,
            .qw             = 1.0f,
            .cam_x          = restore_fx,
            .cam_y          = restore_fy,
            .cam_z          = 180.0f,
            .zoom           = restore_zoom,
        };
        (void)backend_stream_cull_frustum(g_backend.gpu_hdr, &init_cull, backend_indirect_slot_cpu(0u));
        for (uint32_t s = 1u; s < k_backend_indirect_slots; ++s) {
            *backend_indirect_slot_cpu(s) = *backend_indirect_slot_cpu(0u);
        }
    }

    const uint32_t cap = backend_slot_cap();
    for (uint32_t n = 0u; n < k_gmpack_node_count; ++n) {
        const GpuMathQuadNode *nd = &g_backend.gpu_hdr->nodes[n];
        if (nd->resident != 0u && nd->gpu_slot < cap && g_backend.slot_to_node[nd->gpu_slot] == n) {
            backend_gpu_survey_queue_mvs_tile(nd->gpu_slot, n);
        }
    }
    backend_gpu_survey_rebuild_surfels();
    return true;
}

int backend_init(VulkanContext *vk) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE) {
        return -1;
    }
    if (g_backend.initialized) {
        return 0;
    }
    memset(&g_backend, 0, sizeof g_backend);
    g_backend.vk      = vk;
    g_backend.pack_fd = -1;
    resolve_pack_path(g_backend.pack_path, sizeof g_backend.pack_path);
    resolve_epack_path(g_backend.pack_path, g_backend.epack_path, sizeof g_backend.epack_path);
    resolve_survey_manifest_path(g_backend.pack_path,
                                 g_backend.survey_manifest_path,
                                 sizeof g_backend.survey_manifest_path);

    uint32_t slot_cap = vk->device_info.recommended_terrain_slots > 0u
        ? vk->device_info.recommended_terrain_slots
        : k_gmpack_gpu_slot_cap;
    const char *env_slots = getenv("ENGINE_TERRAIN_SLOTS");
    if (env_slots != nullptr && env_slots[0] != '\0') {
        char *end = nullptr;
        unsigned long v = strtoul(env_slots, &end, 10);
        if (end != env_slots && *end == '\0' && v >= 32ul && v <= (unsigned long)k_gmpack_gpu_slot_cap) {
            slot_cap = (uint32_t)v;
        }
    }
    if (slot_cap < 32u) {
        slot_cap = 32u;
    }
    if (slot_cap > k_gmpack_gpu_slot_cap) {
        slot_cap = k_gmpack_gpu_slot_cap;
    }
    const bool is_uma_prof = (vk->device_info.execution_profile == VULKAN_PROFILE_UMA_IGPU);
    g_backend.slot_cap          = slot_cap;
    g_backend.zero_copy_uma     = vk->device_info.is_true_uma;
    g_backend.bda_bytes         = (size_t)k_gmpack_header_bytes + (size_t)slot_cap * (size_t)k_epack_tile_bytes;
    g_backend.overlay_bda_bytes = is_uma_prof
        ? (size_t)k_backend_overlay_bda_uma_bytes
        : (size_t)k_backend_overlay_bda_bytes;

    if (da_buffer_create(vk, g_backend.bda_bytes,
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                         true, &g_backend.bda_buf) != 0) {
        fprintf(stderr, "[Backend Error] Failed to allocate %zu KiB GPU BDA terrain arena\n",
                g_backend.bda_bytes / 1024u);
        return -1;
    }
    system_vma_set_name(g_backend.bda_buf.map, g_backend.bda_bytes, "engine_gpu_math_terrain");
    memset(g_backend.bda_buf.map, 0, g_backend.bda_bytes);

    const VkDeviceSize indirect_total = (VkDeviceSize)k_backend_indirect_slots * sizeof(GpuMathIndirectBuffer);
    if (da_buffer_create(vk, indirect_total,
                         VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                         true, &g_backend.indirect_buf) != 0) {
        fprintf(stderr, "[Backend Error] Failed to allocate GPU BDA indirect draw ring buffer\n");
        da_buffer_destroy(vk, &g_backend.bda_buf);
        return -1;
    }
    system_vma_set_name(g_backend.indirect_buf.map, (size_t)indirect_total, "engine_gpu_math_indirect");
    memset(g_backend.indirect_buf.map, 0, (size_t)indirect_total);

    // Bird's-eye overlay arena (32 MiB UMA / 64 MiB discrete) is allocated lazily by
    // ensure_overlay_buffer() only when an overlay image or committed ortho layer is loaded.
    g_backend.gpu_hdr            = (GpuMathArchiveHeader *)g_backend.bda_buf.map;
    g_backend.gpu_tiles          = (EpackTileBlock *)((uint8_t *)g_backend.bda_buf.map + k_gmpack_header_bytes);
    g_backend.indirect_hdr       = (GpuMathIndirectBuffer *)g_backend.indirect_buf.map;
    g_backend.overlay_gpu_pixels = nullptr;

    if (g_backend.zero_copy_uma && g_backend.bda_buf.map != nullptr) {
        (void)ring_register_uma_buffer(ring_get_context(), g_backend.bda_buf.map, g_backend.bda_bytes);
    }

    if (backend_gpu_directory_init(vk) != 0) {
        ring_unregister_uma_buffer(ring_get_context());
        da_buffer_destroy(vk, &g_backend.overlay_buf);
        da_buffer_destroy(vk, &g_backend.indirect_buf);
        da_buffer_destroy(vk, &g_backend.bda_buf);
        return -1;
    }

    if (backend_gpu_survey_init(vk) != 0) {
        backend_gpu_directory_shutdown(vk);
        ring_unregister_uma_buffer(ring_get_context());
        da_buffer_destroy(vk, &g_backend.overlay_buf);
        da_buffer_destroy(vk, &g_backend.indirect_buf);
        da_buffer_destroy(vk, &g_backend.bda_buf);
        return -1;
    }

    if (!load_archive_into_bda()) {
        backend_gpu_survey_shutdown(vk);
        backend_gpu_directory_shutdown(vk);
        ring_unregister_uma_buffer(ring_get_context());
        da_buffer_destroy(vk, &g_backend.overlay_buf);
        da_buffer_destroy(vk, &g_backend.indirect_buf);
        da_buffer_destroy(vk, &g_backend.bda_buf);
        return -1;
    }

    g_backend.initialized = true;
    const RingContext *uring = ring_get_context();
    const char *uma_io_mode = !g_backend.zero_copy_uma
        ? "READ_FIXED_STAGED"
        : ((uring != nullptr && uring->uma_buf_registered) ? "READ_FIXED_ZERO_GUP" : "READ_ZERO_COPY");
    uint32_t dir_nodes = g_backend.is_v2 ? g_backend.v2_node_count : k_gmpack_node_count;
    printf("[Backend] GPU-Math Terrain Streamer ready: %s (%.2f MiB BDA arena, %u x 100 KiB .epack%s slots, IO=%s) | BDA=0x%llx | IndirectBDA=0x%llx | %u nodes (%.0f m half) | Elev (%.0f..%.0f m) | Survey: %u photo(s), %u GCP(s), %u tie-pt(s), %u ortho upload(s)\n",
           g_backend.epack_path,
           (double)g_backend.bda_bytes / (1024.0 * 1024.0),
           g_backend.slot_cap,
           g_backend.is_v2 ? " v2" : "",
           uma_io_mode,
           (unsigned long long)g_backend.bda_buf.address,
           (unsigned long long)g_backend.indirect_buf.address,
           dir_nodes,
           (double)backend_world_half_extent(),
           (double)g_backend.gpu_hdr->dir.elev_min_m,
           (double)g_backend.gpu_hdr->dir.elev_max_m,
           g_backend.survey.last_stats.photos_loaded,
           g_backend.survey.last_stats.survey_points_loaded,
           g_backend.survey.last_stats.tiepoints_triangulated,
           g_backend.survey.ortho_overlay_count);
    fflush(stdout);
    return 0;
}

void backend_shutdown(VulkanContext *vk) {
    if (!g_backend.initialized) {
        return;
    }
    backend_stream_drain_inflight();
    ring_unregister_uma_buffer(ring_get_context());
    if (g_backend.pack_fd >= 0) {
        close(g_backend.pack_fd);
        g_backend.pack_fd = -1;
    }
    for (uint32_t i = 0u; i < k_gmpack_node_count; ++i) {
        if (g_backend.fused_cache[i] != nullptr) {
            free(g_backend.fused_cache[i]);
            g_backend.fused_cache[i] = nullptr;
        }
    }
    free(g_backend.fuse_scratch);
    g_backend.fuse_scratch = nullptr;
    free(g_backend.overlay_cpu_pixels);
    g_backend.overlay_cpu_pixels = nullptr;
    free_v2_tables();
    backend_survey_dataset_free(&g_backend.survey);
    backend_gpu_survey_shutdown(vk);
    backend_gpu_directory_shutdown(vk);
    da_buffer_destroy(vk, &g_backend.overlay_buf);
    da_buffer_destroy(vk, &g_backend.indirect_buf);
    da_buffer_destroy(vk, &g_backend.bda_buf);
    memset(&g_backend, 0, sizeof g_backend);
    g_backend.pack_fd = -1;
}

void backend_claim_frame(VkSemaphore acquire, uint64_t signal_point) {
    g_backend.acquire_sem   = acquire;
    g_backend.cur_gpu_point = signal_point;
    gpu_exec_claim_frame(acquire, signal_point);
    backend_gpu_survey_claim_frame(acquire, signal_point);
}

static void stamp_active_terrain_slots_gpu_point(void) {
    if (g_backend.gpu_hdr == nullptr || g_backend.cur_gpu_point == 0ull) {
        return;
    }
    const uint32_t slot_cap = backend_slot_cap();
    const uint64_t pt       = g_backend.cur_gpu_point;
    g_backend.slot_gpu_point[0] = pt;

    const GpuMathArchiveHeader *hdr = g_backend.gpu_hdr;
    if (g_backend.is_v2) {
        const EpackV2Meta *meta = backend_epack_v2_meta_const(hdr);
        uint32_t leaf_cnt = hdr->dir.active_leaf_count;
        if (leaf_cnt > k_epack_v2_cut_cap) {
            leaf_cnt = k_epack_v2_cut_cap;
        }
        for (uint32_t i = 0u; i < leaf_cnt; ++i) {
            uint32_t nid = (i < k_gmpack_active_cut_cap)
                ? hdr->dir.active_leaves[i]
                : meta->active_leaves_hi[i - k_gmpack_active_cut_cap];
            if (nid >= k_gmpack_node_count) {
                continue;
            }
            uint32_t rgb_slot = hdr->nodes[nid].gpu_slot;
            uint32_t dem_slot = hdr->nodes[nid].pad_tail;
            if (rgb_slot < slot_cap) {
                g_backend.slot_gpu_point[rgb_slot] = pt;
            }
            if (dem_slot < slot_cap) {
                g_backend.slot_gpu_point[dem_slot] = pt;
            }
        }
        return;
    }

    uint32_t leaf_cnt = hdr->dir.active_leaf_count;
    if (leaf_cnt > k_gmpack_active_cut_cap) {
        leaf_cnt = k_gmpack_active_cut_cap;
    }
    for (uint32_t i = 0u; i < leaf_cnt; ++i) {
        uint32_t nid = hdr->dir.active_leaves[i];
        for (uint32_t guard = 0u; guard < 8u && nid < k_gmpack_node_count; ++guard) {
            const GpuMathQuadNode *n = &hdr->nodes[nid];
            if (n->resident != 0u && n->gpu_slot < slot_cap) {
                g_backend.slot_gpu_point[n->gpu_slot] = pt;
            }
            if (nid == 0u) {
                break;
            }
            nid = n->parent_index;
        }
    }
}

bool backend_update_camera_zoom(float focus_x, float focus_y, float zoom) {
    if (g_backend.gpu_hdr == nullptr || g_backend.gpu_tiles == nullptr) {
        return false;
    }
    if (g_backend.have_focus &&
        fabsf(focus_x - g_backend.last_focus_x) < 4.0f &&
        fabsf(focus_y - g_backend.last_focus_y) < 4.0f &&
        fabsf(zoom - g_backend.last_zoom) < 0.015f * fmaxf(zoom, 0.005f)) {
        return backend_stream_pump_pending();
    }
    g_backend.last_focus_x = focus_x;
    g_backend.last_focus_y = focus_y;
    g_backend.last_zoom    = zoom;
    g_backend.have_focus   = true;

    uint32_t needed[k_gmpack_gpu_slot_cap] = {0};
    uint32_t needed_count = 0u;
    bool cut_changed = backend_stream_update_lod(g_backend.gpu_hdr, focus_x, focus_y, zoom,
                                                 needed, &needed_count);
    uint64_t newly_paged_mask = 0ull;
    (void)backend_stream_page_ssd_tiles(g_backend.epack_path,
                                        g_backend.gpu_hdr,
                                        g_backend.gpu_tiles,
                                        needed,
                                        needed_count,
                                        &newly_paged_mask);
    g_backend.dirty_slots_mask |= newly_paged_mask;
    if (cut_changed || newly_paged_mask != 0ull) {
        if (!g_backend.is_v2) {
            backend_gpu_survey_rebuild_surfels();
        }
        return true;
    }
    return false;
}

void backend_record_compute(VkCommandBuffer cmd, const TerrainCullParams *cull) {
    if (!g_backend.initialized) {
        return;
    }
    if (g_backend.pending_needed_count > 0u) {
        (void)backend_stream_pump_pending();
    }
    stamp_active_terrain_slots_gpu_point();
    backend_gpu_record_filter(cmd);
    if (cull != nullptr) {
        backend_gpu_record_cull(cmd, cull);
    }
    backend_gpu_survey_record_compute(cmd, cull);
}

uint64_t backend_directory_bda(void) {
    return g_backend.initialized ? g_backend.bda_buf.address : 0ull;
}

uint64_t backend_indirect_bda(void) {
    return g_backend.initialized ? backend_indirect_slot_bda(g_backend.indirect_slot) : 0ull;
}

VkBuffer backend_indirect_buffer(VkDeviceSize *out_base_offset) {
    if (out_base_offset != nullptr) {
        *out_base_offset = g_backend.initialized ? backend_indirect_slot_offset(g_backend.indirect_slot) : 0u;
    }
    return g_backend.initialized ? g_backend.indirect_buf.buffer : VK_NULL_HANDLE;
}

uint32_t backend_active_leaf_count(void) {
    if (!g_backend.initialized || g_backend.gpu_hdr == nullptr) {
        return 0u;
    }
    return g_backend.gpu_hdr->dir.active_leaf_count;
}

uint32_t backend_visible_leaf_count(void) {
    if (!g_backend.initialized || g_backend.indirect_hdr == nullptr) {
        return 0u;
    }
    // Read timeline-retired slot (frame N-3) to avoid any CPU/GPU race on the active cull slot.
    uint32_t read_slot = (g_backend.indirect_frame_count >= 3u)
        ? (uint32_t)((g_backend.indirect_frame_count - 3u) % k_backend_indirect_slots)
        : 0u;
    uint32_t vis = backend_indirect_slot_cpu(read_slot)->draw_count;
    if (vis == 0u && g_backend.gpu_hdr != nullptr) {
        return g_backend.gpu_hdr->dir.active_leaf_count;
    }
    return vis;
}

static float sample_tile_bilinear_m(const EpackTileBlock *blk, float u, float v) {
    float tx = fminf(fmaxf(u, 0.0f), 1.0f) * (float)(k_gmpack_tile_dim - 1u);
    float ty = fminf(fmaxf(v, 0.0f), 1.0f) * (float)(k_gmpack_tile_dim - 1u);
    uint32_t x0 = (uint32_t)floorf(tx);
    uint32_t y0 = (uint32_t)floorf(ty);
    uint32_t x1 = x0 + 1u < k_gmpack_tile_dim ? x0 + 1u : k_gmpack_tile_dim - 1u;
    uint32_t y1 = y0 + 1u < k_gmpack_tile_dim ? y0 + 1u : k_gmpack_tile_dim - 1u;
    float fx = tx - (float)x0;
    float fy = ty - (float)y0;

    float h00 = backend_epack_load_height_m(blk, x0, y0);
    float h10 = backend_epack_load_height_m(blk, x1, y0);
    float h01 = backend_epack_load_height_m(blk, x0, y1);
    float h11 = backend_epack_load_height_m(blk, x1, y1);
    float hx0 = h00 + (h10 - h00) * fx;
    float hx1 = h01 + (h11 - h01) * fx;
    return hx0 + (hx1 - hx0) * fy;
}

bool backend_sample_world_xy(float wx, float wy, TerrainSampleInfo *out) {
    if (!g_backend.initialized || g_backend.gpu_hdr == nullptr || g_backend.gpu_tiles == nullptr) {
        return false;
    }
    float half = g_backend.gpu_hdr->dir.world_half_extent;
    if (wx < -half || wx > half || wy < -half || wy > half) {
        return false;
    }

    const uint32_t slot_cap = backend_slot_cap();
    uint32_t       best_node = 0u;
    uint32_t       slot      = 0u;
    float          min_x     = -half;
    float          min_y     = -half;
    float          max_x     = half;
    float          max_y     = half;
    uint8_t        node_lod  = 0u;
    uint16_t       tile_gx   = 0u;
    uint16_t       tile_gy   = 0u;

    if (g_backend.is_v2 && g_backend.v2_nodes != nullptr) {
        uint32_t cur = 0u;
        uint32_t best_dem_nid = 0u;
        for (uint32_t step = 0u; step <= g_backend.v2_max_lod && cur < g_backend.v2_node_count; ++step) {
            const EpackDiskNode *cn = &g_backend.v2_nodes[cur];
            uint32_t cslot = g_backend.v2_node_to_slot != nullptr ? g_backend.v2_node_to_slot[cur] : UINT32_MAX;
            if (cn->has_dem != 0u && cslot < slot_cap &&
                g_backend.slot_to_node[cslot] == cur && g_backend.slot_inflight[cslot] == 0u) {
                best_dem_nid = cur;
                slot         = cslot;
            }
            if (cn->first_child_idx == UINT32_MAX || cn->first_child_idx + 3u >= g_backend.v2_node_count) {
                break;
            }
            float span = (2.0f * half) / (float)(1u << (cn->lod & 15u));
            float midx = -half + ((float)cn->grid_x + 0.5f) * span;
            float midy = -half + ((float)cn->grid_y + 0.5f) * span;
            uint32_t qx = (wx >= midx) ? 1u : 0u;
            uint32_t qy = (wy >= midy) ? 1u : 0u;
            cur = cn->first_child_idx + (qy * 2u + qx);
        }
        const EpackDiskNode *dn = &g_backend.v2_nodes[best_dem_nid];
        float span = (2.0f * half) / (float)(1u << (dn->lod & 15u));
        min_x     = -half + (float)dn->grid_x * span;
        min_y     = -half + (float)dn->grid_y * span;
        max_x     = min_x + span;
        max_y     = min_y + span;
        best_node = best_dem_nid;
        node_lod  = dn->lod;
        tile_gx   = dn->grid_x;
        tile_gy   = dn->grid_y;
    } else {
        uint32_t leaf_cnt  = g_backend.gpu_hdr->dir.active_leaf_count;
        for (uint32_t i = 0u; i < leaf_cnt; ++i) {
            uint32_t idx = g_backend.gpu_hdr->dir.active_leaves[i];
            if (idx >= k_gmpack_node_count) {
                continue;
            }
            const GpuMathQuadNode *n = &g_backend.gpu_hdr->nodes[idx];
            if (wx >= n->world_min_x && wx <= n->world_max_x &&
                wy >= n->world_min_y && wy <= n->world_max_y) {
                best_node = idx;
                break;
            }
        }
        const GpuMathQuadNode *node = &g_backend.gpu_hdr->nodes[best_node];
        while (node->resident == 0u && node->lod > 0u) {
            best_node = node->parent_index;
            node = &g_backend.gpu_hdr->nodes[best_node];
        }
        slot = (node->resident != 0u && node->gpu_slot < backend_slot_cap() &&
                g_backend.slot_inflight[node->gpu_slot] == 0u)
            ? node->gpu_slot
            : 0u;
        min_x    = node->world_min_x;
        min_y    = node->world_min_y;
        max_x    = node->world_max_x;
        max_y    = node->world_max_y;
        node_lod = node->lod;
        tile_gx  = node->grid_x;
        tile_gy  = node->grid_y;
    }

    const EpackTileBlock *blk = &g_backend.gpu_tiles[slot];
    float span_x = fmaxf(max_x - min_x, 0.5f);
    float span_y = fmaxf(max_y - min_y, 0.5f);
    float u = (wx - min_x) / span_x;
    float v = (wy - min_y) / span_y;

    float elev_m = sample_tile_bilinear_m(blk, u, v);
    float du = 1.0f / (float)(k_gmpack_tile_dim - 1u);
    float hl = sample_tile_bilinear_m(blk, u - du, v);
    float hr = sample_tile_bilinear_m(blk, u + du, v);
    float hd = sample_tile_bilinear_m(blk, u, v - du);
    float hu = sample_tile_bilinear_m(blk, u, v + du);
    float step_m = (2.0f * half) / (float)((1u << (node_lod & 15u)) * (k_gmpack_tile_dim - 1u));
    float dzdx = (hr - hl) / (2.0f * step_m);
    float dzdy = (hu - hd) / (2.0f * step_m);
    float slope_deg = atanf(sqrtf(dzdx * dzdx + dzdy * dzdy)) * 57.2957795f;

    float global_u = (wx + half) / (2.0f * half);
    float global_v = (wy + half) / (2.0f * half);
    double lon = g_backend.gpu_hdr->dir.lon_min_deg +
                 (double)global_u * (g_backend.gpu_hdr->dir.lon_max_deg - g_backend.gpu_hdr->dir.lon_min_deg);
    double lat = g_backend.gpu_hdr->dir.lat_min_deg +
                 (double)global_v * (g_backend.gpu_hdr->dir.lat_max_deg - g_backend.gpu_hdr->dir.lat_min_deg);

    float vscale = backend_vertical_scale();
    float ebase  = backend_elev_base_m();
    if (out != nullptr) {
        *out = (TerrainSampleInfo){
            .latitude_deg  = lat,
            .longitude_deg = lon,
            .world_x       = wx,
            .world_y       = wy,
            .world_z       = (elev_m - ebase) * vscale,
            .elevation_m   = elev_m,
            .slope_deg     = slope_deg,
            .node_index    = best_node,
            .lod           = node_lod,
            .tile_gx       = tile_gx,
            .tile_gy       = tile_gy,
        };
    }
    return true;
}

float backend_sample_elevation_world_z(float wx, float wy) {
    TerrainSampleInfo info = {0};
    if (backend_sample_world_xy(wx, wy, &info)) {
        return info.world_z;
    }
    return g_backend.is_v2 ? 0.0f : 180.0f;
}

bool backend_ray_pick_terrain(float ox, float oy, float oz,
                              float dx, float dy, float dz,
                              TerrainSampleInfo *out) {
    if (!g_backend.initialized || g_backend.gpu_hdr == nullptr) {
        return false;
    }
    float vscale = backend_vertical_scale();
    float ebase  = backend_elev_base_m();
    float max_z  = (g_backend.gpu_hdr->dir.elev_max_m - ebase) * vscale + 60.0f;
    float min_z  = g_backend.is_v2
        ? ((g_backend.gpu_hdr->dir.elev_min_m - ebase) * vscale - 60.0f)
        : -200.0f;
    if (fabsf(dz) < 1.0e-5f) {
        return false;
    }
    float t_start = (max_z - oz) / dz;
    float t_end   = (min_z - oz) / dz;
    if (t_start > t_end) {
        float tmp = t_start;
        t_start = t_end;
        t_end = tmp;
    }
    if (t_end < 0.0f) {
        return false;
    }
    if (t_start < 0.0f) {
        t_start = 0.0f;
    }

    constexpr uint32_t k_steps = 96u;
    float dt = (t_end - t_start) / (float)k_steps;
    float prev_t = t_start;
    for (uint32_t s = 0u; s <= k_steps; ++s) {
        float t = t_start + (float)s * dt;
        float rx = ox + dx * t;
        float ry = oy + dy * t;
        float rz = oz + dz * t;
        TerrainSampleInfo info = {0};
        if (backend_sample_world_xy(rx, ry, &info)) {
            if (rz <= info.world_z) {
                // Binary search refinement across [prev_t, t]
                float lo = prev_t;
                float hi = t;
                for (int b = 0; b < 8; ++b) {
                    float mid = 0.5f * (lo + hi);
                    TerrainSampleInfo m_info = {0};
                    if (backend_sample_world_xy(ox + dx * mid, oy + dy * mid, &m_info) &&
                        (oz + dz * mid) <= m_info.world_z) {
                        hi = mid;
                        info = m_info;
                    } else {
                        lo = mid;
                    }
                }
                if (out != nullptr) {
                    *out = info;
                }
                return true;
            }
        }
        prev_t = t;
    }
    return false;
}

bool backend_compute_terrain_profile(float ax, float ay,
                                     float bx, float by,
                                     TerrainProfileInfo *out) {
    if (out == nullptr) {
        return false;
    }
    TerrainSampleInfo sa = {0};
    TerrainSampleInfo sb = {0};
    if (!backend_sample_world_xy(ax, ay, &sa) || !backend_sample_world_xy(bx, by, &sb)) {
        return false;
    }

    float dx = sb.world_x - sa.world_x;
    float dy = sb.world_y - sa.world_y;
    float horiz_dist_m = sqrtf(dx * dx + dy * dy);
    float elev_delta_m = sb.elevation_m - sa.elevation_m;

    // Compass bearing: 0° = North (+Y), 90° = East (+X), 180° = South (-Y), 270° = West (-X)
    float bearing_deg = atan2f(dx, dy) * 57.2957795f;
    if (bearing_deg < 0.0f) {
        bearing_deg += 360.0f;
    }

    uint32_t steps = (uint32_t)ceilf(horiz_dist_m / 12.0f);
    if (steps < 16u) {
        steps = 16u;
    } else if (steps > 256u) {
        steps = 256u;
    }

    float dist_3d_m     = 0.0f;
    float elev_gain_m   = 0.0f;
    float elev_loss_m   = 0.0f;
    float min_elev_m    = fminf(sa.elevation_m, sb.elevation_m);
    float max_elev_m    = fmaxf(sa.elevation_m, sb.elevation_m);
    float max_grade_pct = 0.0f;
    float max_slope_deg = fmaxf(sa.slope_deg, sb.slope_deg);

    float prev_x = sa.world_x;
    float prev_y = sa.world_y;
    float prev_e = sa.elevation_m;

    for (uint32_t i = 1u; i <= steps; ++i) {
        float t  = (float)i / (float)steps;
        float sx = sa.world_x + dx * t;
        float sy = sa.world_y + dy * t;
        TerrainSampleInfo s = {0};
        if (!backend_sample_world_xy(sx, sy, &s)) {
            continue;
        }
        float seg_dx = sx - prev_x;
        float seg_dy = sy - prev_y;
        float seg_h  = sqrtf(seg_dx * seg_dx + seg_dy * seg_dy);
        float seg_de = s.elevation_m - prev_e;

        dist_3d_m += sqrtf(seg_h * seg_h + seg_de * seg_de);
        if (seg_de > 0.0f) {
            elev_gain_m += seg_de;
        } else {
            elev_loss_m += -seg_de;
        }
        if (s.elevation_m < min_elev_m) {
            min_elev_m = s.elevation_m;
        }
        if (s.elevation_m > max_elev_m) {
            max_elev_m = s.elevation_m;
        }
        if (s.slope_deg > max_slope_deg) {
            max_slope_deg = s.slope_deg;
        }
        if (seg_h > 0.1f) {
            float grade = (fabsf(seg_de) / seg_h) * 100.0f;
            if (grade > max_grade_pct) {
                max_grade_pct = grade;
            }
        }
        prev_x = sx;
        prev_y = sy;
        prev_e = s.elevation_m;
    }

    float avg_grade_pct = horiz_dist_m > 0.1f ? (elev_delta_m / horiz_dist_m) * 100.0f : 0.0f;

    *out = (TerrainProfileInfo){
        .point_a       = sa,
        .point_b       = sb,
        .horiz_dist_m  = horiz_dist_m,
        .dist_3d_m     = dist_3d_m,
        .elev_delta_m  = elev_delta_m,
        .elev_gain_m   = elev_gain_m,
        .elev_loss_m   = elev_loss_m,
        .min_elev_m    = min_elev_m,
        .max_elev_m    = max_elev_m,
        .avg_grade_pct = avg_grade_pct,
        .max_grade_pct = max_grade_pct,
        .max_slope_deg = max_slope_deg,
        .bearing_deg   = bearing_deg,
        .sample_count  = steps + 1u,
    };
    return true;
}

bool backend_reload_pack(void) {
    if (!g_backend.initialized) {
        return false;
    }
    if (g_backend.suppress_manifest_reload) {
        g_backend.suppress_manifest_reload = false;
        return true;
    }
    g_backend.initialized = false;
    bool ok = load_archive_into_bda();
    g_backend.initialized = true;
    if (ok) {
        printf("[Backend] Reloaded Baklan & Beşparmak Dağı .epack + Survey (%u photo(s), %u GCP(s), %u tie-pt(s), %u ortho overlay(s), %u tiles fused).\n",
               g_backend.survey.last_stats.photos_loaded,
               g_backend.survey.last_stats.survey_points_loaded,
               g_backend.survey.last_stats.tiepoints_triangulated,
               g_backend.survey.ortho_overlay_count,
               g_backend.survey.last_stats.tiles_updated);
        fflush(stdout);
    }
    return ok;
}

const char *backend_survey_manifest_path(void) {
    if (g_backend.survey_manifest_path[0] == '\0') {
        resolve_pack_path(g_backend.pack_path, sizeof g_backend.pack_path);
        resolve_survey_manifest_path(g_backend.pack_path,
                                     g_backend.survey_manifest_path,
                                     sizeof g_backend.survey_manifest_path);
    }
    return g_backend.survey_manifest_path;
}

bool backend_survey_get_stats(TerrainSurveyStats *out_stats) {
    if (!g_backend.initialized) {
        return false;
    }
    if (out_stats != nullptr) {
        *out_stats = g_backend.survey.last_stats;
    }
    return true;
}

void backend_overlay_set_custom_path(const char *image_path) {
    if (image_path == nullptr || image_path[0] == '\0') {
        s_custom_overlay_path[0] = '\0';
        return;
    }
    snprintf(s_custom_overlay_path, sizeof s_custom_overlay_path, "%s", image_path);
    if (g_backend.initialized) {
        g_backend.overlay_active = false;
        load_overlay_into_bda();
    }
}

bool backend_overlay_move(float dx_m, float dy_m, bool log_state) {
    if (!g_backend.initialized || !g_backend.overlay_active || g_backend.gpu_hdr == nullptr) {
        return false;
    }
    if (dx_m == 0.0f && dy_m == 0.0f) {
        return false;
    }
    bool was_hidden = g_backend.overlay_preview_hidden;
    g_backend.overlay_preview_hidden = false;
    float half = g_backend.gpu_hdr->dir.world_half_extent;
    g_backend.overlay_center_x = fminf(fmaxf(g_backend.overlay_center_x + dx_m, -half), half);
    g_backend.overlay_center_y = fminf(fmaxf(g_backend.overlay_center_y + dy_m, -half), half);
    if (was_hidden) {
        sync_committed_ortho_layers_to_bda();
    }
    sync_gpu_overlay_header();
    if (log_state) {
        double lat = 0.0;
        double lon = 0.0;
        backend_survey_world_to_wgs84(&g_backend.gpu_hdr->dir,
                                      g_backend.overlay_center_x,
                                      g_backend.overlay_center_y,
                                      &lat,
                                      &lon);
        printf("[Bird's-Eye Overlay] Moved parallel to map -> Center=(%.1f, %.1f m | %.5f°N, %.5f°E) [Hold WASD for smooth glide]\n",
               (double)g_backend.overlay_center_x,
               (double)g_backend.overlay_center_y,
               lat,
               lon);
        fflush(stdout);
    }
    return true;
}

bool backend_overlay_adjust_transparency(float delta_transparency) {
    if (!g_backend.initialized || !g_backend.overlay_active || g_backend.gpu_hdr == nullptr) {
        return false;
    }
    bool was_hidden = g_backend.overlay_preview_hidden;
    g_backend.overlay_preview_hidden = false;
    // transparency = 1.0 - opacity; positive delta_transparency makes the image MORE transparent
    float old_opacity  = g_backend.overlay_opacity;
    float next_opacity = fminf(fmaxf(old_opacity - delta_transparency, 0.0f), 1.0f);
    next_opacity       = roundf(next_opacity * 100.0f) * 0.01f;
    if (!was_hidden && fabsf(next_opacity - old_opacity) < 1.0e-4f) {
        printf("[Bird's-Eye Overlay] Transparency already at %.0f%% (Opacity: %.0f%%)\n",
               (double)((1.0f - old_opacity) * 100.0f),
               (double)(old_opacity * 100.0f));
        fflush(stdout);
        return false;
    }
    g_backend.overlay_opacity = next_opacity;
    if (was_hidden) {
        sync_committed_ortho_layers_to_bda();
    }
    sync_gpu_overlay_header();
    printf("[Bird's-Eye Overlay] Transparency: %.0f%% (Opacity: %.0f%%) | Key 'O' = more transparent, Key 'P' = less transparent\n",
           (double)((1.0f - next_opacity) * 100.0f),
           (double)(next_opacity * 100.0f));
    fflush(stdout);
    return true;
}

bool backend_overlay_stretch_2d(int step_x, int step_y) {
    if (!g_backend.initialized || !g_backend.overlay_active || g_backend.gpu_hdr == nullptr) {
        return false;
    }
    if (step_x == 0 && step_y == 0) {
        return false;
    }
    bool was_hidden = g_backend.overlay_preview_hidden;
    g_backend.overlay_preview_hidden = false;
    // Exact 0.5% (0.005) stretch step in 2 dimensions
    float next_sx = fminf(fmaxf(g_backend.overlay_scale_x + (float)step_x * 0.005f, 0.05f), 20.0f);
    float next_sy = fminf(fmaxf(g_backend.overlay_scale_y + (float)step_y * 0.005f, 0.05f), 20.0f);
    next_sx = roundf(next_sx * 1000.0f) * 0.001f;
    next_sy = roundf(next_sy * 1000.0f) * 0.001f;
    g_backend.overlay_scale_x = next_sx;
    g_backend.overlay_scale_y = next_sy;
    if (was_hidden) {
        sync_committed_ortho_layers_to_bda();
    }
    sync_gpu_overlay_header();

    float span_x = 2.0f * g_backend.overlay_base_half_x * next_sx;
    float span_y = 2.0f * g_backend.overlay_base_half_y * next_sy;
    printf("[Bird's-Eye Overlay] 2D Stretch (0.5%% step): X=%.1f%% (%.1f m), Y=%.1f%% (%.1f m) | Center=(%.1f, %.1f m)\n",
           (double)(next_sx * 100.0f),
           (double)span_x,
           (double)(next_sy * 100.0f),
           (double)span_y,
           (double)g_backend.overlay_center_x,
           (double)g_backend.overlay_center_y);
    fflush(stdout);
    return true;
}

bool backend_overlay_commit_upload(void) {
    if (!g_backend.initialized || !g_backend.overlay_active ||
        g_backend.overlay_cpu_pixels == nullptr || g_backend.gpu_hdr == nullptr) {
        return false;
    }
    float hx = g_backend.overlay_base_half_x * g_backend.overlay_scale_x;
    float hy = g_backend.overlay_base_half_y * g_backend.overlay_scale_y;
    TerrainOrthoOverlay ov = {
        .center_x     = g_backend.overlay_center_x,
        .center_y     = g_backend.overlay_center_y,
        .half_span_x  = hx,
        .half_span_y  = hy,
        .width_px     = g_backend.overlay_w,
        .height_px    = g_backend.overlay_h,
        .rgba_pixels  = g_backend.overlay_cpu_pixels,
        .blend_weight = 1.0f,
    };
    snprintf(ov.image_path, sizeof ov.image_path, "%.*s",
             (int)(sizeof ov.image_path - 1u), g_backend.overlay_image_path);
    (void)backend_survey_add_ortho_overlay(&g_backend.survey, &ov);

    GpuMathTileBlock *scratch = ensure_lifecycle_scratch();
    if (scratch == nullptr) {
        return false;
    }

    uint32_t gpu_slots_baked = 0u;
    uint32_t ssd_tiles_saved = 0u;
    uint32_t texels_baked    = 0u;
    const uint32_t slot_cap = backend_slot_cap();
    for (uint32_t s = 0u; s < slot_cap; ++s) {
        if (g_backend.slot_inflight[s] != 0u) {
            continue;
        }
        uint32_t node_idx = g_backend.slot_to_node[s];
        if (node_idx >= k_gmpack_node_count) {
            continue;
        }
        const GpuMathQuadNode *node = &g_backend.gpu_hdr->nodes[node_idx];
        if (node->world_max_x < ov.center_x - hx || node->world_min_x > ov.center_x + hx ||
            node->world_max_y < ov.center_y - hy || node->world_min_y > ov.center_y + hy) {
            continue;
        }
        backend_epack_decode_tile(&g_backend.gpu_tiles[s], scratch);
        uint32_t n_tex = backend_survey_bake_ortho_tile(node,
                                                        scratch,
                                                        ov.rgba_pixels,
                                                        ov.width_px,
                                                        ov.height_px,
                                                        ov.center_x,
                                                        ov.center_y,
                                                        ov.half_span_x,
                                                        ov.half_span_y,
                                                        ov.blend_weight);
        if (n_tex > 0u) {
            backend_epack_encode_tile(scratch, &g_backend.gpu_tiles[s]);
            if (g_backend.slot_dirty[s] == 0u) {
                g_backend.slot_dirty[s] = 1u;
                if (s < 64u) {
                    g_backend.dirty_slots_mask |= (1ull << s);
                }
                g_backend.dirty_slot_count++;
            }
            gpu_slots_baked++;
            texels_baked += n_tex;
            if (g_backend.fused_cache[node_idx] == nullptr) {
                g_backend.fused_cache[node_idx] = (EpackTileBlock *)malloc(sizeof(EpackTileBlock));
            }
            if (g_backend.fused_cache[node_idx] != nullptr) {
                memcpy(g_backend.fused_cache[node_idx], &g_backend.gpu_tiles[s], sizeof(EpackTileBlock));
                g_backend.node_fuse_state[node_idx] = 2u;
            }
            if (g_backend.pack_path[0] != '\0') {
                (void)backend_terrain_write_tile(g_backend.pack_path, node_idx, scratch);
            }
            if (g_backend.epack_path[0] != '\0' &&
                backend_terrain_write_epack_tile(g_backend.epack_path, node_idx, &g_backend.gpu_tiles[s]) == 0) {
                ssd_tiles_saved++;
            }
        }
    }

    // Also bake and save any non-resident quadtree tiles overlapping the bird's-eye rectangle
    for (uint32_t idx = 0u; idx < k_gmpack_node_count; ++idx) {
        const GpuMathQuadNode *node = &g_backend.gpu_hdr->nodes[idx];
        if (node->resident != 0u && node->gpu_slot < slot_cap &&
            g_backend.slot_inflight[node->gpu_slot] == 0u &&
            g_backend.slot_to_node[node->gpu_slot] == idx) {
            continue;
        }
        if (node->world_max_x < ov.center_x - hx || node->world_min_x > ov.center_x + hx ||
            node->world_max_y < ov.center_y - hy || node->world_min_y > ov.center_y + hy) {
            continue;
        }
        bool have_raw = false;
        if (g_backend.fused_cache[idx] != nullptr) {
            backend_epack_decode_tile(g_backend.fused_cache[idx], scratch);
            have_raw = true;
        } else if (g_backend.pack_path[0] != '\0' &&
                   backend_terrain_read_tile(g_backend.pack_path, idx, scratch) == 0) {
            have_raw = true;
        }
        if (have_raw) {
            uint32_t n_tex = backend_survey_bake_ortho_tile(node,
                                                            scratch,
                                                            ov.rgba_pixels,
                                                            ov.width_px,
                                                            ov.height_px,
                                                            ov.center_x,
                                                            ov.center_y,
                                                            ov.half_span_x,
                                                            ov.half_span_y,
                                                            ov.blend_weight);
            if (n_tex > 0u) {
                if (g_backend.fused_cache[idx] == nullptr) {
                    g_backend.fused_cache[idx] = (EpackTileBlock *)malloc(sizeof(EpackTileBlock));
                }
                if (g_backend.fused_cache[idx] != nullptr) {
                    backend_epack_encode_tile(scratch, g_backend.fused_cache[idx]);
                    g_backend.node_fuse_state[idx] = 2u;
                    if (g_backend.epack_path[0] != '\0' &&
                        backend_terrain_write_epack_tile(g_backend.epack_path, idx, g_backend.fused_cache[idx]) == 0) {
                        ssd_tiles_saved++;
                    }
                }
                texels_baked += n_tex;
                if (g_backend.pack_path[0] != '\0') {
                    (void)backend_terrain_write_tile(g_backend.pack_path, idx, scratch);
                }
            }
        }
    }

    // Persist the uploaded bird's-eye placement to the survey manifest (quoted path for spaces)
    if (g_backend.survey_manifest_path[0] != '\0') {
        const char *rel_img = g_backend.overlay_image_path;
        const char *slash   = strrchr(g_backend.overlay_image_path, '/');
        const char *mslash  = strrchr(g_backend.survey_manifest_path, '/');
        if (slash != nullptr && mslash != nullptr &&
            (size_t)(slash - g_backend.overlay_image_path) == (size_t)(mslash - g_backend.survey_manifest_path) &&
            memcmp(g_backend.overlay_image_path, g_backend.survey_manifest_path,
                   (size_t)(slash - g_backend.overlay_image_path)) == 0) {
            rel_img = slash + 1;
        }
        g_backend.suppress_manifest_reload = true;
        FILE *fp = fopen(g_backend.survey_manifest_path, "a");
        if (fp != nullptr) {
            fprintf(fp,
                    "\northo_overlay \"%s\" wx=%.2f wy=%.2f hx=%.2f hy=%.2f weight=1.00\n",
                    rel_img,
                    (double)ov.center_x,
                    (double)ov.center_y,
                    (double)ov.half_span_x,
                    (double)ov.half_span_y);
            fclose(fp);
        }
    }

    g_backend.overlay_committed_cnt++;
    g_backend.overlay_preview_hidden = true;
    sync_committed_ortho_layers_to_bda();
    sync_gpu_overlay_header();

    double lat = 0.0;
    double lon = 0.0;
    backend_survey_world_to_wgs84(&g_backend.gpu_hdr->dir, ov.center_x, ov.center_y, &lat, &lon);
    printf("[Bird's-Eye Upload] SAVED '%s' (%ux%u) onto map from bird's-eye view! | Center: (%.1f, %.1f m | %.5f°N, %.5f°E) | Size: %.1fx%.1f m (Stretch X=%.1f%%, Y=%.1f%%) | Baked %u GPU tiles + %u SSD .gmpack tiles (%u texels) & saved to %s\n",
           g_backend.overlay_image_path,
           ov.width_px,
           ov.height_px,
           (double)ov.center_x,
           (double)ov.center_y,
           lat,
           lon,
           (double)(2.0f * hx),
           (double)(2.0f * hy),
           (double)(g_backend.overlay_scale_x * 100.0f),
           (double)(g_backend.overlay_scale_y * 100.0f),
           gpu_slots_baked,
           ssd_tiles_saved,
           texels_baked,
           g_backend.survey_manifest_path);
    fflush(stdout);
    return true;
}

bool backend_overlay_get_center(float *out_wx, float *out_wy) {
    if (!g_backend.initialized || !g_backend.overlay_active) {
        return false;
    }
    if (out_wx != nullptr) {
        *out_wx = g_backend.overlay_center_x;
    }
    if (out_wy != nullptr) {
        *out_wy = g_backend.overlay_center_y;
    }
    return true;
}

void backend_get_bench_stats(BackendBenchStats *out) {
    if (out == nullptr) {
        return;
    }
    *out = (BackendBenchStats){0};
    if (!g_backend.initialized) {
        return;
    }
    uint64_t cache_bytes = 0u;
    for (uint32_t i = 0u; i < k_gmpack_node_count; ++i) {
        if (g_backend.fused_cache[i] != nullptr) {
            cache_bytes += sizeof(EpackTileBlock);
        }
    }
    out->initialized            = true;
    out->bda_arena_bytes        = (uint64_t)g_backend.bda_buf.bytes;
    out->indirect_bytes         = (uint64_t)g_backend.indirect_buf.bytes;
    out->overlay_arena_bytes    = (uint64_t)g_backend.overlay_buf.bytes;
    out->fused_cache_bytes      = cache_bytes;
    out->stream_uring_us_total  = g_backend.stream_uring_us_total;
    out->stream_boot_uring_us   = g_backend.stream_boot_uring_us;
    out->slot_capacity          = backend_slot_cap();
    out->resident_tiles         = g_backend.gpu_hdr != nullptr ? g_backend.gpu_hdr->dir.resident_tile_count : 0u;
    out->active_leaves          = backend_active_leaf_count();
    out->visible_leaves         = backend_visible_leaf_count();
    out->stream_loads_total     = g_backend.gpu_hdr != nullptr ? g_backend.gpu_hdr->dir.stream_loads_total : 0u;
    out->stream_uring_turns     = g_backend.stream_uring_turns_total;
    out->stream_async_cqes      = g_backend.stream_async_cqes;
    out->stream_fixed_buf_reads = g_backend.stream_fixed_buf_reads;
    out->zero_copy_uma          = g_backend.zero_copy_uma;
    out->two_dgs_enabled        = backend_2dgs_active();
    backend_gpu_survey_get_stats(&out->surfel_bda_bytes,
                                 &out->surfel_count,
                                 &out->visible_surfels,
                                 &out->mvs_gpu_dispatches);
}

void backend_set_pack_path(const char *pack_path) {
    if (pack_path == nullptr || pack_path[0] == '\0') {
        s_custom_pack_path[0] = '\0';
    } else {
        snprintf(s_custom_pack_path, sizeof s_custom_pack_path, "%s", pack_path);
    }
    if (!g_backend.initialized) {
        return;
    }
    char next_pack[1024]  = {0};
    char next_epack[1024] = {0};
    resolve_pack_path(next_pack, sizeof next_pack);
    resolve_epack_path(next_pack, next_epack, sizeof next_epack);
    if (strcmp(next_epack, g_backend.epack_path) == 0) {
        return;
    }
    snprintf(g_backend.pack_path, sizeof g_backend.pack_path, "%s", next_pack);
    snprintf(g_backend.epack_path, sizeof g_backend.epack_path, "%s", next_epack);
    g_backend.have_focus = false;
    g_backend.initialized = false;
    (void)load_archive_into_bda();
    g_backend.initialized = true;
}

const char *backend_active_pack_path(void) {
    return g_backend.epack_path[0] != '\0' ? g_backend.epack_path : k_default_pack_rel;
}

float backend_elev_base_m(void) {
    if (g_backend.gpu_hdr != nullptr && g_backend.is_v2) {
        return floorf(g_backend.gpu_hdr->dir.elev_min_m);
    }
    return k_besparmak_elev_min;
}

float backend_vertical_scale(void) {
    if (g_backend.gpu_hdr != nullptr && g_backend.gpu_hdr->dir.vertical_scale > 0.01f) {
        return g_backend.gpu_hdr->dir.vertical_scale;
    }
    return g_backend.is_v2 ? 1.0f : 1.15f;
}

float backend_world_half_extent(void) {
    if (g_backend.gpu_hdr != nullptr && g_backend.gpu_hdr->dir.world_half_extent > 1.0f) {
        return g_backend.gpu_hdr->dir.world_half_extent;
    }
    return k_terrain_world_half;
}

bool backend_is_real_measured_map(void) {
    return g_backend.initialized && g_backend.is_v2 &&
           ((g_backend.v2_flags & k_epack_v2_flag_real) != 0u);
}

bool backend_is_v2_archive(void) {
    return g_backend.initialized && g_backend.is_v2;
}
