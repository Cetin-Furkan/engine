#include "ecs/ecs_gpu.h"
#include "scene/scene.h"
#include <stdbit.h>
#include <string.h>

static constexpr VkDeviceSize k_slice_bytes =
    (VkDeviceSize)ECS_MAX_ENTITIES * (VkDeviceSize)sizeof(EcsGpuRecord);
static constexpr VkDeviceSize k_ring_bytes = k_slice_bytes * (VkDeviceSize)ECS_GPU_SLICES;

static void mark_all_slices_dirty(EcsGpuStream *s, uint32_t count) {
    for (uint32_t sl = 0u; sl < ECS_GPU_SLICES; ++sl) {
        for (uint32_t w = 0u; w < ECS_GPU_DIRTY_WORDS; ++w) {
            uint32_t base = w * 64u;
            if (base >= count) {
                s->dirty_bits[sl][w] = 0ull;
            } else if (base + 64u <= count) {
                s->dirty_bits[sl][w] = UINT64_MAX;
            } else {
                uint32_t rem = count - base;
                s->dirty_bits[sl][w] = (1ull << rem) - 1ull;
            }
        }
    }
}

static bool ensure_stream_allocated(EcsGpuStream *s) {
    if (s->allocated) {
        return true;
    }
    if (s->vk == nullptr || s->vk->device == VK_NULL_HANDLE) {
        return false;
    }
    VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (da_buffer_create(s->vk, k_ring_bytes, usage, true, &s->ring_buf) != 0) {
        return false;
    }
    if (s->ring_buf.map == nullptr || s->ring_buf.address == 0ull) {
        da_buffer_destroy(s->vk, &s->ring_buf);
        return false;
    }
    s->allocated = true;
    mark_all_slices_dirty(s, ECS_MAX_ENTITIES);
    return true;
}

static void pack_ecs_gpu_record(const EcsWorld *w, uint32_t d, EcsGpuRecord *dst) {
    memcpy(dst->world_m, w->world_m[d], sizeof(dst->world_m));
    memcpy(dst->world_sphere, w->world_sphere[d], sizeof(dst->world_sphere));
    dst->mesh_id      = w->render_mesh_id[d];
    dst->pbr_mat_id   = w->render_pbr_mat_id[d];
    dst->render_flags = w->render_flags[d];
    dst->entity_id    = w->dense_entity[d];
    dst->deform_slot  = w->render_deform_slot[d];
    dst->skin_slot    = w->render_skin_slot[d];
    dst->visible      = (uint32_t)w->render_visible[d];
    dst->comp_mask    = w->comp_mask[d];
}

void ecs_gpu_stream_init(EcsGpuStream *s, VulkanContext *vk) {
    if (s == nullptr) {
        return;
    }
    *s = (EcsGpuStream){
        .vk = vk,
    };
}

void ecs_gpu_stream_shutdown(EcsGpuStream *s) {
    if (s == nullptr) {
        return;
    }
    if (s->allocated && s->vk != nullptr) {
        da_buffer_destroy(s->vk, &s->ring_buf);
    }
    *s = (EcsGpuStream){0};
}

void ecs_gpu_stream_claim_frame(EcsGpuStream *s, VkSemaphore acquire, uint64_t signal_point) {
    if (s == nullptr || s->vk == nullptr) {
        return;
    }
    uint32_t slot = (uint32_t)(signal_point & (ECS_GPU_SLICES - 1u));
    s->active_slot         = slot;
    s->active_signal_point = signal_point;
    if (!s->allocated) {
        s->slot_busy = false;
        return;
    }
    uint64_t prev = s->slice_point[slot];
    if (prev != 0ull && acquire != VK_NULL_HANDLE &&
        !vulkan_timeline_retired(s->vk, acquire, prev)) {
        s->slot_busy = true;
        return;
    }
    s->slot_busy         = false;
    s->slice_point[slot] = signal_point;
}

void ecs_gpu_stream_abort_frame(EcsGpuStream *s, uint64_t signal_point) {
    if (s == nullptr) {
        return;
    }
    uint32_t slot = (uint32_t)(signal_point & (ECS_GPU_SLICES - 1u));
    if (s->slice_point[slot] == signal_point) {
        s->slice_point[slot] = 0ull;
    }
    s->slot_busy = false;
}

uint32_t ecs_gpu_stream_sync(EcsGpuStream *s, EcsWorld *w) {
    if (s == nullptr || w == nullptr) {
        return 0u;
    }
    uint32_t count = w->dense_count;
    if (count > ECS_MAX_ENTITIES) {
        count = ECS_MAX_ENTITIES;
    }
    if (count == 0u) {
        s->active_count = 0u;
        s->last_uploads = 0u;
        w->gpu_full_resync = false;
        return 0u;
    }
    if (s->slot_busy || !ensure_stream_allocated(s)) {
        return 0u;
    }

    // Fan out newly mutated ECS dense slots into all 4 ring slices' dirty bitmasks.
    if (w->gpu_full_resync) {
        mark_all_slices_dirty(s, count);
        memset(w->gpu_dirty, 0, count);
        w->gpu_full_resync = false;
    } else {
        for (uint32_t d = 0u; d < count; ++d) {
            if (w->gpu_dirty[d] != 0u) {
                uint32_t word = d >> 6u;
                uint64_t bit  = 1ull << (d & 63u);
                for (uint32_t sl = 0u; sl < ECS_GPU_SLICES; ++sl) {
                    s->dirty_bits[sl][word] |= bit;
                }
                w->gpu_dirty[d] = 0u;
            }
        }
    }

    const uint32_t slot = s->active_slot & (ECS_GPU_SLICES - 1u);
    uint8_t *base = (uint8_t *)s->ring_buf.map + (size_t)slot * (size_t)k_slice_bytes;
    EcsGpuRecord *dst = (EcsGpuRecord *)base;

    uint32_t written = 0u;
    for (uint32_t word = 0u; word < ECS_GPU_DIRTY_WORDS; ++word) {
        uint64_t mask = s->dirty_bits[slot][word];
        s->dirty_bits[slot][word] = 0ull;
        while (mask != 0ull) {
            unsigned bit = stdc_trailing_zeros_ull(mask);
            mask &= (mask - 1ull);
            uint32_t d = (word << 6u) + (uint32_t)bit;
            if (d < count) {
                pack_ecs_gpu_record(w, d, &dst[d]);
                written++;
            }
        }
    }

    s->slice_point[slot] = s->active_signal_point;
    s->slice_count[slot] = count;
    s->active_count      = count;
    s->active_bda        = (uint64_t)s->ring_buf.address + (uint64_t)slot * (uint64_t)k_slice_bytes;
    s->last_uploads      = written;
    return written;
}

uint32_t ecs_gpu_submit_scene(const EcsWorld *w) {
    if (w == nullptr || w->dense_count == 0u) {
        return 0u;
    }
    uint32_t count = w->dense_count;
    if (count > ECS_MAX_ENTITIES) {
        count = ECS_MAX_ENTITIES;
    }
    uint32_t submitted = 0u;
    for (uint32_t d = 0u; d < count; ++d) {
        if ((w->comp_mask[d] & ECS_COMP_RENDER) == 0u || w->render_visible[d] == 0u) {
            continue;
        }
        uint32_t mesh_id = w->render_mesh_id[d];
        if (mesh_id == ECS_INVALID_MESH) {
            continue;
        }
        uint32_t pbr_mat_id  = w->render_pbr_mat_id[d];
        uint32_t flags       = w->render_flags[d];
        uint32_t entity_id   = w->dense_entity[d];
        uint32_t deform_slot = w->render_deform_slot[d];
        uint32_t skin_slot   = w->render_skin_slot[d];
        if (skin_slot != 0u) {
            scene_submit_instance_pbr_skinned(mesh_id, w->world_m[d], pbr_mat_id,
                                              flags, entity_id, deform_slot, skin_slot);
        } else if (deform_slot != 0u) {
            scene_submit_instance_pbr_deform(mesh_id, w->world_m[d], pbr_mat_id,
                                             flags, entity_id, deform_slot);
        } else {
            scene_submit_instance_pbr(mesh_id, w->world_m[d], pbr_mat_id, flags, entity_id);
        }
        submitted++;
    }
    return submitted;
}
