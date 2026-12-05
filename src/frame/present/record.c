#include "frame/frame_int.h"
#include "vulkan/bda.h"
#include <stdlib.h>

static uint32_t s_shot_frame_seen = 0u;
static bool     s_shot_saved      = false;

static bool screenshot_should_capture(const FrameSlot *frame, bool draw_live, const char **out_path) {
    if (s_shot_saved || !draw_live || frame->prime_image == VK_NULL_HANDLE) {
        return false;
    }
    const char *path = getenv("ENGINE_SCREENSHOT");
    if (path == nullptr || path[0] == '\0') {
        return false;
    }
    uint32_t target = 20u;
    const char *at_env = getenv("ENGINE_SCREENSHOT_FRAME");
    if (at_env != nullptr && at_env[0] != '\0') {
        unsigned long v = strtoul(at_env, nullptr, 10);
        if (v >= 1ul && v <= 10000ul) {
            target = (uint32_t)v;
        }
    }
    s_shot_frame_seen++;
    if (s_shot_frame_seen < target) {
        return false;
    }
    *out_path = path;
    return true;
}

static void screenshot_write_ppm(const char *path, const uint8_t *bgra, uint32_t w, uint32_t h) {
    FILE *fp = fopen(path, "wb");
    if (fp == nullptr) {
        fprintf(stderr, "[Engine Error] Failed to open screenshot path '%s'\n", path);
        return;
    }
    fprintf(fp, "P6\n%u %u\n255\n", w, h);
    uint8_t *row = malloc((size_t)w * 3u);
    if (row != nullptr) {
        for (uint32_t y = 0u; y < h; ++y) {
            const uint8_t *src = bgra + (size_t)y * (size_t)w * 4u;
            for (uint32_t x = 0u; x < w; ++x) {
                row[x * 3u + 0u] = src[x * 4u + 2u];
                row[x * 3u + 1u] = src[x * 4u + 1u];
                row[x * 3u + 2u] = src[x * 4u + 0u];
            }
            (void)fwrite(row, 1u, (size_t)w * 3u, fp);
        }
        free(row);
    }
    fclose(fp);
    fprintf(stdout, "[Engine] Screenshot saved: %s (%ux%u)\n", path, w, h);
    fflush(stdout);
}

// One command buffer: world, clear, HUD, then the acquire signal.
// The bar is a separate surface and is not recorded here.

static void abort_app_frame(const EngineApp *app, uint64_t signal_point) {
    if (app != nullptr && app->release_frame != nullptr) {
        app->release_frame(signal_point);
    } else {
        bda_transient_abort_frame(signal_point);
    }
    if (app != nullptr && app->record_abort != nullptr) {
        app->record_abort();
    }
}

static FrameRect clamp_rect_to_extent(FrameRect r, uint32_t w, uint32_t h) {
    if (r.width == 0u || r.height == 0u) {
        return (FrameRect){ .x = 0, .y = 0, .width = w, .height = h };
    }
    int64_t x0 = r.x < 0 ? 0 : r.x;
    int64_t y0 = r.y < 0 ? 0 : r.y;
    int64_t x1 = (int64_t)r.x + (int64_t)r.width;
    int64_t y1 = (int64_t)r.y + (int64_t)r.height;
    if (x1 > (int64_t)w) {
        x1 = (int64_t)w;
    }
    if (y1 > (int64_t)h) {
        y1 = (int64_t)h;
    }
    if (x0 >= x1 || y0 >= y1) {
        return (FrameRect){ .x = 0, .y = 0, .width = w, .height = h };
    }
    return (FrameRect){
        .x      = (int32_t)x0,
        .y      = (int32_t)y0,
        .width  = (uint32_t)(x1 - x0),
        .height = (uint32_t)(y1 - y0),
    };
}

static FrameRect union_rects_clamped(FrameRect a, FrameRect b, uint32_t w, uint32_t h) {
    FrameRect ca = clamp_rect_to_extent(a, w, h);
    FrameRect cb = clamp_rect_to_extent(b, w, h);
    int64_t x0 = ca.x < cb.x ? ca.x : cb.x;
    int64_t y0 = ca.y < cb.y ? ca.y : cb.y;
    int64_t ax1 = (int64_t)ca.x + (int64_t)ca.width;
    int64_t bx1 = (int64_t)cb.x + (int64_t)cb.width;
    int64_t ay1 = (int64_t)ca.y + (int64_t)ca.height;
    int64_t by1 = (int64_t)cb.y + (int64_t)cb.height;
    int64_t x1 = ax1 > bx1 ? ax1 : bx1;
    int64_t y1 = ay1 > by1 ? ay1 : by1;
    return (FrameRect){
        .x      = (int32_t)x0,
        .y      = (int32_t)y0,
        .width  = (uint32_t)(x1 - x0),
        .height = (uint32_t)(y1 - y0),
    };
}

// heat_dt is the simulation interval accumulated since the last present.
// Zero draws the field as it stands.
int record_and_submit_clear(VulkanContext *vk, FrameSlot *frame, VkSemaphore acquire,
                                   uint64_t signal_point, bool draw_live, uint32_t heat_dt) {
    if (ensure_frame_targets(vk, frame) != 0) {
        return -1;
    }
    FrameRect full_rect = { .x = 0, .y = 0, .width = frame->image.width, .height = frame->image.height };
    FrameRect surf_dmg = full_rect;
    if (draw_live && frame_state.pending_damage_set && !frame_state.pending_damage_full) {
        surf_dmg = clamp_rect_to_extent(frame_state.pending_damage,
                                        frame->image.width, frame->image.height);
    }
    frame->surface_damage = surf_dmg;
    if (!draw_live || !frame->foreign_owned || !frame->has_valid_history) {
        frame->copy_damage = full_rect;
    } else if (frame->stale_rect.width == 0u || frame->stale_rect.height == 0u) {
        frame->copy_damage = surf_dmg;
    } else {
        frame->copy_damage = union_rects_clamped(surf_dmg, frame->stale_rect,
                                                 frame->image.width, frame->image.height);
    }
    const bool srgb_view = frame->view_format == VK_FORMAT_B8G8R8A8_SRGB;
    VkResult res = VK_SUCCESS;

    if (frame->cmd_buf == VK_NULL_HANDLE) {
        VkCommandBufferAllocateInfo alloc_info = {
            .sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .pNext              = nullptr,
            .commandPool        = vk->cmd_pool,
            .level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };

        res = vkAllocateCommandBuffers(vk->device, &alloc_info, &frame->cmd_buf);
        if (res != VK_SUCCESS) {
            fprintf(stderr, "[Engine Error] vkAllocateCommandBuffers failed: %s (%d)\n",
                    vulkan_vkresult_to_str(res), (int)res);
            return -1;
        }
    } else {
        res = vkResetCommandBuffer(frame->cmd_buf, 0);
        if (res != VK_SUCCESS) {
            fprintf(stderr, "[Engine Error] vkResetCommandBuffer failed: %s (%d)\n",
                    vulkan_vkresult_to_str(res), (int)res);
            return -1;
        }
    }

    VkCommandBufferBeginInfo begin_info = {
        .sType            = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .pNext            = nullptr,
        .flags            = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        .pInheritanceInfo = nullptr,
    };

    res = vkBeginCommandBuffer(frame->cmd_buf, &begin_info);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "[Engine Error] vkBeginCommandBuffer failed: %s (%d)\n",
                vulkan_vkresult_to_str(res), (int)res);
        return -1;
    }
    const EngineApp *app = engine_app();
    gpu_timer_begin_frame(vk, frame->cmd_buf, frame);
    const bool async_prime = frame_use_async_prime_transfer(vk, frame);
    uint64_t pre_heat_point = (app != nullptr && app->record_published != nullptr)
        ? app->record_published()
        : 0ull;
    bool heat_synced_in_cmd = false;
    if (pre_heat_point != 0ull && !async_prime &&
        frame_state.last_acquire_signal_queue == vk->queues.graphics_queue) {
        if (vulkan_timeline_retired(vk, acquire, pre_heat_point)) {
            heat_synced_in_cmd = true;
        } else {
            VkMemoryBarrier2 heat_bar = {
                .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                 VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                                 VK_PIPELINE_STAGE_2_COPY_BIT,
                .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                .dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                 VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
                .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                 VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            };
            VkDependencyInfo heat_dep = {
                .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                .memoryBarrierCount = 1u,
                .pMemoryBarriers    = &heat_bar,
            };
            vkCmdPipelineBarrier2(frame->cmd_buf, &heat_dep);
            heat_synced_in_cmd = true;
        }
    }
    if (app != nullptr && app->record_compute != nullptr) {
        app->record_compute(frame->cmd_buf, heat_dt, draw_live);
    }
    if (app != nullptr && app->claim_frame != nullptr) {
        app->claim_frame(acquire, signal_point);
    } else {
        bda_transient_begin_frame(acquire, signal_point);
    }

    // The image is cleared. oldLayout UNDEFINED discards the previous
    // contents, so this is not a queue-family acquire. The release at the
    // end of the buffer is the ownership handoff to the compositor, and
    // the release syncobj is what lets this record start.
    const bool depth_pass       = srgb_view && frame->targets.depth_image != VK_NULL_HANDLE;
    const bool use_hdr          = depth_pass &&
                                  frame->targets.hdr_image != VK_NULL_HANDLE &&
                                  frame->targets.hdr_view  != VK_NULL_HANDLE &&
                                  app != nullptr && app->post_process != nullptr;
    const bool unified_internal = vk->device_info.supports_unified_image_layouts;
    const bool unified_color    = unified_internal && (frame->prime_image != VK_NULL_HANDLE);
    VkImage color_image = frame->prime_image != VK_NULL_HANDLE ? frame->prime_image : frame->image.image;
    VkImageMemoryBarrier2 barriers[3] = {0};
    uint32_t nbar = 0;
    if (use_hdr) {
        frame_fill_discard_color(&barriers[nbar++], frame->targets.hdr_image, unified_internal);
    } else {
        frame_fill_discard_color(&barriers[nbar++], color_image, unified_color);
    }
    if (frame->targets.coverage_image != VK_NULL_HANDLE) {
        frame_fill_discard_color(&barriers[nbar++], frame->targets.coverage_image, unified_internal);
    }
    if (depth_pass) {
        frame_fill_discard_depth(&barriers[nbar++], frame->targets.depth_image, unified_internal);
    }
    frame_cmd_barriers(frame->cmd_buf, barriers, nbar);
    if (depth_pass && app != nullptr && app->prepare_draw != nullptr) {
        app->prepare_draw(frame->cmd_buf, frame->targets.depth_image);
    }
    gpu_timer_mark_compute_end(frame->cmd_buf, frame);

    float clear_rgba[4] = { 0.015f, 0.018f, 0.024f, 1.0f };
    if (app != nullptr && app->clear_color != nullptr) {
        app->clear_color(clear_rgba);
    }
    VkImageView   target_view   = use_hdr ? frame->targets.hdr_view : frame->image_view;
    VkImageLayout target_layout = use_hdr
        ? (unified_internal ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)
        : (unified_color    ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    VkRenderingAttachmentInfo color_attachment = {
        .sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .pNext       = nullptr,
        .imageView   = target_view,
        .imageLayout = target_layout,
        .resolveMode = VK_RESOLVE_MODE_NONE,
        .loadOp      = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp     = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue  = {
            .color = {
                .float32 = {
                    clear_rgba[0],
                    clear_rgba[1],
                    clear_rgba[2],
                    clear_rgba[3],
                },
            },
        },
    };
    VkRenderingInfo rendering_info = {
        .sType                = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .pNext                = nullptr,
        .flags                = 0,
        .renderArea           = {
            .offset = { .x = 0, .y = 0 },
            .extent = { .width = frame->image.width, .height = frame->image.height },
        },
        .layerCount           = 1,
        .viewMask             = 0,
        .colorAttachmentCount = 1,
        .pColorAttachments    = &color_attachment,
        .pDepthAttachment     = nullptr,
        .pStencilAttachment   = nullptr,
    };
    VkRenderingAttachmentInfo depth_attachment = {
        .sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView   = frame->targets.depth_view,
        .imageLayout = unified_internal ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
        .loadOp      = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp     = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .clearValue  = { .depthStencil = { .depth = frame->targets.reverse_z ? 0.0f : 1.0f, .stencil = 0 } },
    };
    if (depth_pass && frame->targets.depth_view != VK_NULL_HANDLE) {
        rendering_info.pDepthAttachment = &depth_attachment;
    }
    if (frame->targets.coverage_view != VK_NULL_HANDLE) {
        color_attachment.imageView          = frame->targets.coverage_view;
        color_attachment.imageLayout        = unified_internal ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color_attachment.resolveMode        = VK_RESOLVE_MODE_AVERAGE_BIT;
        color_attachment.resolveImageView   = target_view;
        color_attachment.resolveImageLayout = target_layout;
        color_attachment.storeOp            = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    }

    gpu_timer_mark_render_begin(frame->cmd_buf, frame);
    vkCmdBeginRendering(frame->cmd_buf, &rendering_info);
    VkViewport viewport = {
        .width    = (float)frame->image.width,
        .height   = (float)frame->image.height,
        .minDepth = 0.0f,
        .maxDepth = 1.0f,
    };
    VkRect2D scissor = {
        .extent = { .width = frame->image.width, .height = frame->image.height },
    };
    vkCmdSetViewport(frame->cmd_buf, 0, 1, &viewport);
    vkCmdSetScissor(frame->cmd_buf, 0, 1, &scissor);
    if (app != nullptr && app->draw != nullptr && srgb_view &&
        (rendering_info.pDepthAttachment != nullptr || app->create_targets == nullptr)) {
        app->draw(frame->cmd_buf, frame->image.width, frame->image.height, draw_live);
    }

    if (use_hdr) {
        vkCmdEndRendering(frame->cmd_buf);

        const uint32_t slot_idx = (frame == &frame_state.slot[1]) ? 1u
                                : (frame == &frame_state.slot[0]) ? 0u
                                : (uint32_t)(frame_state.front ^ 1);
        app->post_process(frame->cmd_buf, slot_idx,
                          frame->targets.hdr_image, frame->targets.hdr_view,
                          color_image, frame->image_view, frame->view_format,
                          frame->image.width, frame->image.height,
                          unified_internal, unified_color);

        if (app->draw_overlay != nullptr) {
            const VkImageLayout swap_layout = unified_color
                ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            VkImageMemoryBarrier2 ov_bar = {
                .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask        = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                .srcAccessMask       = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                .dstStageMask        = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                .dstAccessMask       = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                .oldLayout           = swap_layout,
                .newLayout           = swap_layout,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image               = color_image,
                .subresourceRange    = {
                    .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
                    .baseMipLevel   = 0u,
                    .levelCount     = 1u,
                    .baseArrayLayer = 0u,
                    .layerCount     = 1u,
                },
            };
            frame_cmd_barriers(frame->cmd_buf, &ov_bar, 1u);

            VkRenderingAttachmentInfo ov_color = {
                .sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                .imageView   = frame->image_view,
                .imageLayout = swap_layout,
                .resolveMode = VK_RESOLVE_MODE_NONE,
                .loadOp      = VK_ATTACHMENT_LOAD_OP_LOAD,
                .storeOp     = VK_ATTACHMENT_STORE_OP_STORE,
            };
            VkRenderingInfo ov_info = {
                .sType                = VK_STRUCTURE_TYPE_RENDERING_INFO,
                .renderArea           = { .extent = { .width = frame->image.width, .height = frame->image.height } },
                .layerCount           = 1u,
                .colorAttachmentCount = 1u,
                .pColorAttachments    = &ov_color,
            };
            vkCmdBeginRendering(frame->cmd_buf, &ov_info);
            vkCmdSetViewport(frame->cmd_buf, 0, 1, &viewport);
            vkCmdSetScissor(frame->cmd_buf, 0, 1, &scissor);
            WaylandContext *wl_hud = wayland_get_context();
            bool have_stamp = wl_hud != nullptr && wl_hud->frame_stamp_valid;
            app->draw_overlay(frame->cmd_buf, frame->image.width, frame->image.height,
                              frame->view_format, VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_1_BIT,
                              have_stamp ? wl_hud->frame_time_ms : 0u, have_stamp,
                              frame->image.drm_format_modifier);
            vkCmdEndRendering(frame->cmd_buf);
        }
    } else {
        // The bar is its own surface. This pass is the scene and the readout.
        // Sample shading is off, so one fragment covers every sample and the
        // resolve at vkCmdEndRendering is the only color store.
        VkFormat overlay_depth = VK_FORMAT_UNDEFINED;
        VkSampleCountFlagBits overlay_samples = VK_SAMPLE_COUNT_1_BIT;
        if (rendering_info.pDepthAttachment != nullptr) {
            overlay_depth = frame->targets.depth_format;
            overlay_samples = frame->targets.samples;
        }
        if (app != nullptr && app->draw_overlay != nullptr) {
            WaylandContext *wl_hud = wayland_get_context();
            bool have_stamp = wl_hud != nullptr && wl_hud->frame_stamp_valid;
            app->draw_overlay(frame->cmd_buf, frame->image.width, frame->image.height,
                              frame->view_format, overlay_depth, overlay_samples,
                              have_stamp ? wl_hud->frame_time_ms : 0u, have_stamp,
                              frame->image.drm_format_modifier);
        }
        vkCmdEndRendering(frame->cmd_buf);
    }

    frame_cmd_finish_present(frame->cmd_buf, vk, frame);

    const char *shot_path = nullptr;
    DaBuffer    shot_buf  = {0};
    bool        shot_armed = false;
    if (screenshot_should_capture(frame, draw_live, &shot_path)) {
        VkDeviceSize shot_bytes = (VkDeviceSize)frame->image.width * (VkDeviceSize)frame->image.height * 4ull;
        if (da_buffer_create(vk, shot_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &shot_buf) == 0 &&
            shot_buf.map != nullptr) {
            VkBufferImageCopy2 reg = {
                .sType             = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
                .bufferOffset      = shot_buf.offset,
                .imageSubresource  = {
                    .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
                    .mipLevel       = 0u,
                    .baseArrayLayer = 0u,
                    .layerCount     = 1u,
                },
                .imageExtent = { .width = frame->image.width, .height = frame->image.height, .depth = 1u },
            };
            VkCopyImageToBufferInfo2 ci = {
                .sType          = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
                .srcImage       = frame->prime_image,
                .srcImageLayout = unified_color ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                .dstBuffer      = shot_buf.buffer,
                .regionCount    = 1u,
                .pRegions       = &reg,
            };
            vkCmdCopyImageToBuffer2(frame->cmd_buf, &ci);
            shot_armed = true;
        }
    }

    gpu_timer_end_frame(frame->cmd_buf, frame);

    res = vkEndCommandBuffer(frame->cmd_buf);
    if (res != VK_SUCCESS) {
        if (shot_armed) {
            da_buffer_destroy(vk, &shot_buf);
        }
        frame->ts_armed = false;
        abort_app_frame(app, signal_point);
        fprintf(stderr, "[Engine Error] vkEndCommandBuffer failed: %s (%d)\n",
                vulkan_vkresult_to_str(res), (int)res);
        return -1;
    }

    // On cross-queue paths (async PRIME) or when an un-synced publication
    // point is still in flight, wait on the acquire timeline semaphore.
    // On the same graphics queue, the in-command-buffer barrier (or retired
    // timeline fast-path) above already established visibility without an
    // ALL_COMMANDS pipeline bubble.
    uint64_t heat_point = (app != nullptr && app->record_published != nullptr)
        ? app->record_published()
        : 0ull;
    if (heat_synced_in_cmd && heat_point == pre_heat_point) {
        heat_point = 0ull;
    }
    VkPipelineStageFlags2 wait_stage =
        (app != nullptr && app->record_step_open != nullptr && app->record_step_open())
            ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
            : VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
    if (frame_submit_slot_commands(vk, frame, acquire, signal_point, heat_point, wait_stage) != 0) {
        if (shot_armed) {
            da_buffer_destroy(vk, &shot_buf);
        }
        frame->ts_armed = false;
        frame_state.pending_damage_full = true;
        frame_state.pending_damage_set  = true;
        abort_app_frame(app, signal_point);
        return -1;
    }
    if (shot_armed) {
        (void)wait_acquire_point(vk, signal_point);
        screenshot_write_ppm(shot_path, (const uint8_t *)shot_buf.map,
                             frame->image.width, frame->image.height);
        da_buffer_destroy(vk, &shot_buf);
        s_shot_saved = true;
    }
    frame->acquire_point = signal_point;
    frame_state.sync_point = signal_point;
    frame->foreign_owned = true;
    VkSemaphore *sync_sem = async_prime ? &frame_state.prime_acquire_sync : &frame_state.acquire_sync;
    if (publish_acquire_point_from(vk, sync_sem, signal_point, frame->image.dmabuf_fd) < 0) {
        (void)wait_acquire_point(vk, signal_point);
        frame_state.pending_damage_full = true;
        frame_state.pending_damage_set  = true;
        frame->has_valid_history        = false;
        abort_app_frame(app, signal_point);
        return -1;
    }
    frame->has_valid_history = true;
    frame->stale_rect        = (FrameRect){0};
    for (int i = 0; i < 2; ++i) {
        FrameSlot *other = &frame_state.slot[i];
        if (other == frame) {
            continue;
        }
        if (!draw_live) {
            other->has_valid_history = false;
            other->stale_rect        = (FrameRect){0};
        } else if (other->has_valid_history) {
            uint32_t ow = other->image.width > 0u ? other->image.width : frame->image.width;
            uint32_t oh = other->image.height > 0u ? other->image.height : frame->image.height;
            if (other->stale_rect.width == 0u || other->stale_rect.height == 0u) {
                other->stale_rect = clamp_rect_to_extent(surf_dmg, ow, oh);
            } else {
                other->stale_rect = union_rects_clamped(other->stale_rect, surf_dmg, ow, oh);
            }
        }
    }
    frame_state.pending_damage_set  = false;
    frame_state.pending_damage_full = false;
    frame_state.pending_damage      = (FrameRect){0};
    if (app != nullptr && app->record_ok != nullptr) {
        app->record_ok(signal_point);
    }
    return 0;
}
