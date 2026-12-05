#include "sim_net/sim_server.h"
#include "sim_net/sim_codec.h"
#include "sim_net/uring_io.h"
#include "vulkan/bda.h"
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <threads.h>
#include <time.h>
#include <unistd.h>

enum : uint32_t {
    SRV_MAX_CONNS      = 16u,
    SRV_MAX_SPECTATORS = 7u,
};

// Generation-tagged io_uring user_data encoding:
//   [63..56]: tag (1=ACCEPT, 2=IDLE_TMO, 3=CONN_RECV)
//   [55..48]: slot index (0..15)
//   [47.. 0]: monotonic slot generation
enum : uint64_t {
    SRV_UD_TAG_ACCEPT    = 1ull,
    SRV_UD_TAG_IDLE_TMO  = 2ull,
    SRV_UD_TAG_CONN_RECV = 3ull,
};

static inline uint64_t srv_ud_make(uint64_t tag, uint32_t slot, uint64_t gen) {
    return (tag << 56u) | ((uint64_t)(slot & 0xFFu) << 48u) | (gen & 0x0000FFFFFFFFFFFFull);
}
static inline uint64_t srv_ud_tag(uint64_t ud)  { return ud >> 56u; }
static inline uint32_t srv_ud_slot(uint64_t ud) { return (uint32_t)((ud >> 48u) & 0xFFu); }
static inline uint64_t srv_ud_gen(uint64_t ud)  { return ud & 0x0000FFFFFFFFFFFFull; }

static volatile sig_atomic_t s_srv_stop = 0;

static void on_srv_signal(int sig) {
    (void)sig;
    s_srv_stop = 1;
}

int sim_server_ensure_buf(uint8_t **buf, size_t *cap, size_t need) {
    if (need == 0u) return 0;
    if (*cap >= need && *buf != nullptr) return 0;
    size_t ncap = (need + 4095u) & ~((size_t)4095u);
    uint8_t *nb = realloc(*buf, ncap);
    if (nb == nullptr) return -ENOMEM;
    *buf = nb;
    *cap = ncap;
    return 0;
}

int sim_server_alloc_readback(VulkanContext *vk, VkDeviceSize size, DaBuffer *out) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE || out == nullptr || size == 0u) return -1;
    *out = (DaBuffer){0};

    VkBufferCreateInfo bci = {
        .sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size        = size,
        .usage       = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (vkCreateBuffer(vk->device, &bci, nullptr, &out->buffer) != VK_SUCCESS) return -1;

    VkMemoryRequirements req = {0};
    vkGetBufferMemoryRequirements(vk->device, out->buffer, &req);

    VkPhysicalDeviceMemoryProperties mp = {0};
    vkGetPhysicalDeviceMemoryProperties(vk->physical_device, &mp);

    const bool is_discrete = (vk->device_info.type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);
    const VkMemoryPropertyFlags want =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
        VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    const VkMemoryPropertyFlags fall =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    uint32_t mt = UINT32_MAX;
    // Pass 1: HOST_VISIBLE | HOST_COHERENT | HOST_CACHED (forbid DEVICE_LOCAL on discrete GPUs!)
    for (uint32_t i = 0u; i < mp.memoryTypeCount; ++i) {
        VkMemoryPropertyFlags pf = mp.memoryTypes[i].propertyFlags;
        if ((req.memoryTypeBits & (1u << i)) != 0u &&
            (pf & want) == want &&
            (!is_discrete || (pf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0u)) {
            mt = i;
            break;
        }
    }
    // Pass 2: Any HOST_VISIBLE | HOST_COHERENT | HOST_CACHED
    if (mt == UINT32_MAX) {
        for (uint32_t i = 0u; i < mp.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) != 0u &&
                (mp.memoryTypes[i].propertyFlags & want) == want) {
                mt = i;
                break;
            }
        }
    }
    // Pass 3: System-RAM HOST_VISIBLE | HOST_COHERENT (avoid WC PCIe BAR on discrete GPUs)
    if (mt == UINT32_MAX) {
        for (uint32_t i = 0u; i < mp.memoryTypeCount; ++i) {
            VkMemoryPropertyFlags pf = mp.memoryTypes[i].propertyFlags;
            if ((req.memoryTypeBits & (1u << i)) != 0u &&
                (pf & fall) == fall &&
                (!is_discrete || (pf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0u)) {
                mt = i;
                break;
            }
        }
    }
    // Pass 4: Ultimate fallback
    if (mt == UINT32_MAX) {
        for (uint32_t i = 0u; i < mp.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) != 0u &&
                (mp.memoryTypes[i].propertyFlags & fall) == fall) {
                mt = i;
                break;
            }
        }
    }
    if (mt == UINT32_MAX) {
        vkDestroyBuffer(vk->device, out->buffer, nullptr);
        *out = (DaBuffer){0};
        return -1;
    }

    VkMemoryAllocateInfo mai = {
        .sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize  = req.size,
        .memoryTypeIndex = mt,
    };
    if (vkAllocateMemory(vk->device, &mai, nullptr, &out->memory) != VK_SUCCESS ||
        vkBindBufferMemory(vk->device, out->buffer, out->memory, 0u) != VK_SUCCESS ||
        vkMapMemory(vk->device, out->memory, 0u, size, 0u, &out->map) != VK_SUCCESS) {
        if (out->memory != VK_NULL_HANDLE) vkFreeMemory(vk->device, out->memory, nullptr);
        vkDestroyBuffer(vk->device, out->buffer, nullptr);
        *out = (DaBuffer){0};
        return -1;
    }
    out->bytes  = size;
    out->offset = 0u;
    return 0;
}

void sim_server_free_readback(VulkanContext *vk, DaBuffer *buf) {
    if (buf == nullptr) return;
    if (vk != nullptr && vk->device != VK_NULL_HANDLE) {
        if (buf->map != nullptr && buf->memory != VK_NULL_HANDLE) {
            vkUnmapMemory(vk->device, buf->memory);
        }
        if (buf->buffer != VK_NULL_HANDLE) vkDestroyBuffer(vk->device, buf->buffer, nullptr);
        if (buf->memory != VK_NULL_HANDLE) vkFreeMemory(vk->device, buf->memory, nullptr);
    }
    *buf = (DaBuffer){0};
}

void sim_server_cmd_readback(VkCommandBuffer cmd, const DaBuffer *src,
                             const DaBuffer *dst, VkDeviceSize bytes) {
    if (cmd == VK_NULL_HANDLE || src == nullptr || dst == nullptr || bytes == 0u ||
        src->buffer == VK_NULL_HANDLE || dst->buffer == VK_NULL_HANDLE) {
        return;
    }
    VkMemoryBarrier2 to_copy = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_COPY_BIT,
        .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
    };
    VkDependencyInfo dep = {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1u,
        .pMemoryBarriers    = &to_copy,
    };
    vkCmdPipelineBarrier2(cmd, &dep);
    VkBufferCopy reg = {
        .srcOffset = src->offset,
        .dstOffset = dst->offset,
        .size      = bytes,
    };
    vkCmdCopyBuffer(cmd, src->buffer, dst->buffer, 1u, &reg);
}

int sim_server_gpu_begin(SimServerGpuCtx *gpu) {
    if (gpu == nullptr || gpu->vk == nullptr || gpu->cmd == VK_NULL_HANDLE) return -EINVAL;
    if (vkResetFences(gpu->vk->device, 1u, &gpu->fence) != VK_SUCCESS) return -1;
    if (vkResetCommandBuffer(gpu->cmd, 0u) != VK_SUCCESS) return -1;

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vkBeginCommandBuffer(gpu->cmd, &bi) != VK_SUCCESS) return -1;
    if (gpu->has_timestamps && gpu->query_pool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(gpu->cmd, gpu->query_pool, 0u, 2u);
        vkCmdWriteTimestamp2(gpu->cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, gpu->query_pool, 0u);
    }
    return 0;
}

int sim_server_gpu_submit_wait(SimServerGpuCtx *gpu, float *out_gpu_ms) {
    if (gpu == nullptr || gpu->vk == nullptr || gpu->cmd == VK_NULL_HANDLE) return -EINVAL;

    VkMemoryBarrier2 to_host = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_HOST_BIT,
        .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
    };
    VkDependencyInfo dep = {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1u,
        .pMemoryBarriers    = &to_host,
    };
    vkCmdPipelineBarrier2(gpu->cmd, &dep);

    if (gpu->has_timestamps && gpu->query_pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(gpu->cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, gpu->query_pool, 1u);
    }
    if (vkEndCommandBuffer(gpu->cmd) != VK_SUCCESS) return -1;

    VkCommandBufferSubmitInfo cbi = {
        .sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = gpu->cmd,
    };
    VkSubmitInfo2 si = {
        .sType                  = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .commandBufferInfoCount = 1u,
        .pCommandBufferInfos    = &cbi,
    };

    uint64_t t0 = uring_net_now_ns();
    if (vkQueueSubmit2(gpu->vk->queues.graphics_queue, 1u, &si, gpu->fence) != VK_SUCCESS) return -1;
    if (vkWaitForFences(gpu->vk->device, 1u, &gpu->fence, VK_TRUE, 15000000000ull) != VK_SUCCESS) {
        return -1;
    }
    uint64_t t1 = uring_net_now_ns();

    float ms = (float)(t1 - t0) * 1.0e-6f;
    if (gpu->has_timestamps && gpu->query_pool != VK_NULL_HANDLE) {
        uint64_t ts[2] = { 0u, 0u };
        if (vkGetQueryPoolResults(gpu->vk->device, gpu->query_pool, 0u, 2u,
                                  sizeof(ts), ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS &&
            ts[1] >= ts[0]) {
            ms = (float)((double)(ts[1] - ts[0]) * (double)gpu->vk->device_info.limits.timestampPeriod * 1.0e-6);
        }
    }
    if (out_gpu_ms != nullptr) *out_gpu_ms = ms;
    return 0;
}

static const SimServerBackend *find_backend(const SimServerBackend *const *backends,
                                            uint32_t count, SimNetKind kind) {
    for (uint32_t i = 0u; i < count; ++i) {
        if (backends[i] != nullptr && backends[i]->kind == kind) {
            return backends[i];
        }
    }
    return nullptr;
}

static void swap_frame_out(SimServerFrameOut *a, SimServerFrameOut *b) {
    SimServerFrameOut tmp = *a;
    *a = *b;
    *b = tmp;
}

static int copy_frame_out(SimServerFrameOut *dst, const SimServerFrameOut *src) {
    if (src->hdr.telem_bytes > 0u) {
        if (sim_server_ensure_buf(&dst->telem_buf, &dst->telem_cap, src->hdr.telem_bytes) != 0) return -ENOMEM;
        memcpy(dst->telem_buf, src->telem_buf, src->hdr.telem_bytes);
    }
    if (src->hdr.raw_wire_bytes > 0u) {
        if (sim_server_ensure_buf(&dst->wire_buf, &dst->wire_cap, src->hdr.raw_wire_bytes) != 0) return -ENOMEM;
        memcpy(dst->wire_buf, src->wire_buf, src->hdr.raw_wire_bytes);
    }
    dst->hdr = src->hdr;
    return 0;
}

static struct timespec realtime_plus_ms(uint32_t ms) {
    struct timespec ts = {0};
    (void)timespec_get(&ts, TIME_UTC);
    uint64_t ns = (uint64_t)ts.tv_nsec + (uint64_t)ms * 1000000ull;
    ts.tv_sec += (time_t)(ns / 1000000000ull);
    ts.tv_nsec = (long)(ns % 1000000000ull);
    return ts;
}

static bool token_matches_ct(const char *expected, const char *provided, size_t max_len) {
    if (expected == nullptr || expected[0] == '\0') return true;
    size_t elen = strnlen(expected, max_len);
    size_t plen = strnlen(provided, max_len);
    uint8_t diff = (uint8_t)(elen != plen);
    for (size_t i = 0u; i < max_len; ++i) {
        uint8_t a = (i < elen) ? (uint8_t)expected[i] : 0u;
        uint8_t b = (i < plen) ? (uint8_t)provided[i] : 0u;
        diff |= (uint8_t)(a ^ b);
    }
    return (diff == 0u);
}

// ============================================================================
// Pipelined Per-Client Async TX Worker (Gold Planar ZigZag Delta + Zero-RLE/LZ77)
//   - Independent per-client credit pacing -> slow spectator NEVER stalls GPU!
//   - Clean instant teardown via shutdown(cfd, SHUT_RDWR) before thrd_join!
// ============================================================================
typedef struct SrvTxPipe {
    int               cfd;
    uint32_t          max_frames;
    mtx_t             mtx;
    cnd_t             cv;
    thrd_t            thr;
    bool              started;
    bool              stop;
    bool              failed;

    bool              prio_pending;
    bool              prio_reset_delta;
    SimNetMsgType     prio_type;
    const uint8_t    *prio_data;
    uint32_t          prio_len;

    bool              has_frame;
    SimServerFrameOut mail;

    atomic_uint       acked_tick;
    atomic_uint       acked_gen;
    atomic_uint       frames_sent;
    atomic_ullong     tx_wire_bytes;
    atomic_bool       tx_failed;
} SrvTxPipe;

static int srv_tx_thread_main(void *arg) {
    SrvTxPipe *p = (SrvTxPipe *)arg;
    UringNet tx_ring = {0};
    if (uring_net_init(&tx_ring, 32u) != 0) {
        mtx_lock(&p->mtx);
        p->failed = true;
        atomic_store_explicit(&p->tx_failed, true, memory_order_release);
        cnd_broadcast(&p->cv);
        mtx_unlock(&p->mtx);
        return -1;
    }

    SimServerFrameOut work = {0};
    uint8_t *prev_wire = nullptr; size_t prev_cap  = 0u; size_t prev_len = 0u;
    uint8_t *delta_buf = nullptr; size_t delta_cap = 0u;
    uint8_t *lz_buf    = nullptr; size_t lz_cap    = 0u;
    uint8_t *pkt_buf   = nullptr; size_t pkt_cap   = 0u;

    uint32_t tx_seq       = 0u;
    uint32_t sent_tick    = 0u;
    uint32_t cur_gen      = 0u;
    uint32_t sent_total   = 0u;
    bool     need_key     = true;
    uint64_t last_send_ns = 0u;

    for (;;) {
        mtx_lock(&p->mtx);
        for (;;) {
            if (p->stop || p->failed) break;
            if (p->prio_pending) break;
            if (p->has_frame) {
                uint32_t ack_t = atomic_load_explicit(&p->acked_tick, memory_order_acquire);
                uint32_t ack_g = atomic_load_explicit(&p->acked_gen, memory_order_acquire);
                uint64_t now   = uring_net_now_ns();
                uint32_t in_flight = (ack_g == cur_gen)
                                   ? ((sent_tick > ack_t) ? (sent_tick - ack_t) : 0u)
                                   : sent_tick;
                bool throttled = (p->max_frames == 0u) &&
                                 (in_flight >= 2u) &&
                                 ((now - last_send_ns) < 350000000ull);
                if (!throttled) break;
                struct timespec wake = realtime_plus_ms(20u);
                (void)cnd_timedwait(&p->cv, &p->mtx, &wake);
                continue;
            }
            struct timespec wake = realtime_plus_ms(40u);
            (void)cnd_timedwait(&p->cv, &p->mtx, &wake);
        }

        if (p->stop || p->failed) {
            mtx_unlock(&p->mtx);
            break;
        }

        if (p->prio_pending) {
            SimNetMsgType  pt = p->prio_type;
            const uint8_t *pd = p->prio_data;
            uint32_t       pl = p->prio_len;
            bool           rd = p->prio_reset_delta;
            mtx_unlock(&p->mtx);

            int rc = sim_net_send_msg(&tx_ring, p->cfd, pt, ++tx_seq, 0u, pd, pl, 10000u);
            if (rc == 0) {
                atomic_fetch_add_explicit(&p->tx_wire_bytes,
                                          (unsigned long long)(sizeof(SimNetHdr) + pl),
                                          memory_order_relaxed);
            }
            if (rd) {
                prev_len     = 0u;
                need_key     = true;
                sent_tick    = 0u;
                last_send_ns = 0u;
            }

            mtx_lock(&p->mtx);
            p->prio_pending = false;
            if (rc != 0) {
                p->failed = true;
                atomic_store_explicit(&p->tx_failed, true, memory_order_release);
            }
            cnd_broadcast(&p->cv);
            mtx_unlock(&p->mtx);
            continue;
        }

        if (!p->has_frame) {
            mtx_unlock(&p->mtx);
            continue;
        }

        swap_frame_out(&work, &p->mail);
        p->has_frame = false;
        cnd_broadcast(&p->cv);
        mtx_unlock(&p->mtx);

        if (work.hdr.scene_gen != cur_gen) {
            cur_gen   = work.hdr.scene_gen;
            prev_len  = 0u;
            need_key  = true;
            sent_tick = 0u;
        }

        sent_tick++;
        work.hdr.tick = sent_tick;

        uint32_t raw_bytes  = work.hdr.raw_wire_bytes;
        uint32_t base_flags = work.hdr.wire_flags & ~(SIM_WIRE_FLAG_LZ | SIM_WIRE_FLAG_DELTA | SIM_WIRE_FLAG_KEY);
        bool     is_planar  = (base_flags & SIM_WIRE_FLAG_PLANAR) != 0u;
        uint32_t stride     = (base_flags & SIM_WIRE_STRIDE_MASK) >> SIM_WIRE_STRIDE_SHIFT;
        bool     use_delta  = (!need_key) && ((sent_tick % 120u) != 0u) &&
                              (prev_len == raw_bytes) && (raw_bytes > 0u);
        uint32_t wire_flags = base_flags | (use_delta ? SIM_WIRE_FLAG_DELTA : SIM_WIRE_FLAG_KEY);

        const uint8_t *src_for_lz = work.wire_buf;
        if (raw_bytes > 0u && (is_planar || use_delta)) {
            if (sim_server_ensure_buf(&delta_buf, &delta_cap, raw_bytes) != 0) {
                mtx_lock(&p->mtx);
                p->failed = true;
                atomic_store_explicit(&p->tx_failed, true, memory_order_release);
                cnd_broadcast(&p->cv);
                mtx_unlock(&p->mtx);
                break;
            }
            if (is_planar) {
                sim_planar_encode(delta_buf, work.wire_buf, use_delta ? prev_wire : nullptr,
                                  raw_bytes, stride);
            } else {
                sim_xor_delta(delta_buf, work.wire_buf, prev_wire, raw_bytes);
            }
            src_for_lz = delta_buf;
        }

        uint32_t packed_bytes = raw_bytes;
        const uint8_t *packed_ptr = src_for_lz;
        if (raw_bytes > 0u) {
            size_t lzb = sim_lz_compress_bound(raw_bytes);
            if (sim_server_ensure_buf(&lz_buf, &lz_cap, lzb) != 0) {
                mtx_lock(&p->mtx);
                p->failed = true;
                atomic_store_explicit(&p->tx_failed, true, memory_order_release);
                cnd_broadcast(&p->cv);
                mtx_unlock(&p->mtx);
                break;
            }
            size_t csz = sim_lz_compress(src_for_lz, raw_bytes, lz_buf, lz_cap);
            if (csz > 0u && csz < raw_bytes) {
                wire_flags  |= SIM_WIRE_FLAG_LZ;
                packed_bytes = (uint32_t)csz;
                packed_ptr   = lz_buf;
            }
            if (sim_server_ensure_buf(&prev_wire, &prev_cap, raw_bytes) != 0) {
                mtx_lock(&p->mtx);
                p->failed = true;
                atomic_store_explicit(&p->tx_failed, true, memory_order_release);
                cnd_broadcast(&p->cv);
                mtx_unlock(&p->mtx);
                break;
            }
            memcpy(prev_wire, work.wire_buf, raw_bytes);
            prev_len = raw_bytes;
            need_key = false;
        }

        work.hdr.wire_flags   = wire_flags;
        work.hdr.packed_bytes = packed_bytes;

        size_t total_pkt = sizeof(SimNetFrameHdr) + (size_t)work.hdr.telem_bytes + (size_t)packed_bytes;
        if (sim_server_ensure_buf(&pkt_buf, &pkt_cap, total_pkt) != 0) {
            mtx_lock(&p->mtx);
            p->failed = true;
            atomic_store_explicit(&p->tx_failed, true, memory_order_release);
            cnd_broadcast(&p->cv);
            mtx_unlock(&p->mtx);
            break;
        }
        memcpy(pkt_buf, &work.hdr, sizeof(SimNetFrameHdr));
        if (work.hdr.telem_bytes > 0u) {
            memcpy(pkt_buf + sizeof(SimNetFrameHdr), work.telem_buf, work.hdr.telem_bytes);
        }
        if (packed_bytes > 0u) {
            memcpy(pkt_buf + sizeof(SimNetFrameHdr) + work.hdr.telem_bytes, packed_ptr, packed_bytes);
        }

        if (sim_net_send_msg(&tx_ring, p->cfd, SIM_MSG_FRAME_STATE, ++tx_seq, 0u,
                             pkt_buf, (uint32_t)total_pkt, 10000u) != 0) {
            mtx_lock(&p->mtx);
            p->failed = true;
            atomic_store_explicit(&p->tx_failed, true, memory_order_release);
            cnd_broadcast(&p->cv);
            mtx_unlock(&p->mtx);
            break;
        }

        last_send_ns = uring_net_now_ns();
        sent_total++;
        atomic_store_explicit(&p->frames_sent, sent_total, memory_order_release);
        atomic_fetch_add_explicit(&p->tx_wire_bytes,
                                  (unsigned long long)(sizeof(SimNetHdr) + total_pkt),
                                  memory_order_relaxed);
    }

    free(work.telem_buf);
    free(work.wire_buf);
    free(prev_wire);
    free(delta_buf);
    free(lz_buf);
    free(pkt_buf);
    uring_net_shutdown(&tx_ring);
    return 0;
}

static int srv_tx_start(SrvTxPipe *p, int cfd, uint32_t max_frames) {
    *p = (SrvTxPipe){ .cfd = cfd, .max_frames = max_frames };
    atomic_init(&p->acked_tick, 0u);
    atomic_init(&p->acked_gen, 0u);
    atomic_init(&p->frames_sent, 0u);
    atomic_init(&p->tx_wire_bytes, 0ull);
    atomic_init(&p->tx_failed, false);
    if (mtx_init(&p->mtx, mtx_plain) != thrd_success) return -1;
    if (cnd_init(&p->cv) != thrd_success) {
        mtx_destroy(&p->mtx);
        return -1;
    }
    if (thrd_create(&p->thr, srv_tx_thread_main, p) != thrd_success) {
        cnd_destroy(&p->cv);
        mtx_destroy(&p->mtx);
        return -1;
    }
    p->started = true;
    return 0;
}

static int srv_tx_send_priority(SrvTxPipe *p, SimNetMsgType type, const void *data,
                                uint32_t len, bool reset_delta) {
    mtx_lock(&p->mtx);
    while (p->prio_pending && !p->failed && !p->stop) {
        cnd_wait(&p->cv, &p->mtx);
    }
    if (p->failed || p->stop) {
        mtx_unlock(&p->mtx);
        return -1;
    }
    if (reset_delta) {
        p->has_frame = false;
    }
    p->prio_type        = type;
    p->prio_data        = (const uint8_t *)data;
    p->prio_len         = len;
    p->prio_reset_delta = reset_delta;
    p->prio_pending     = true;
    cnd_broadcast(&p->cv);
    while (p->prio_pending && !p->failed && !p->stop) {
        cnd_wait(&p->cv, &p->mtx);
    }
    int rc = p->failed ? -1 : 0;
    mtx_unlock(&p->mtx);
    return rc;
}

static int srv_tx_send_scene(SrvTxPipe *p, const SimServerSceneOut *sc,
                             uint8_t **pkt_buf, size_t *pkt_cap) {
    size_t total = sizeof(SimNetSceneHdr) + sc->hdr.static_bytes;
    if (sim_server_ensure_buf(pkt_buf, pkt_cap, total) != 0) return -ENOMEM;
    memcpy(*pkt_buf, &sc->hdr, sizeof(SimNetSceneHdr));
    if (sc->hdr.static_bytes > 0u && sc->static_buf != nullptr) {
        memcpy(*pkt_buf + sizeof(SimNetSceneHdr), sc->static_buf, sc->hdr.static_bytes);
    }
    return srv_tx_send_priority(p, SIM_MSG_INIT_SCENE, *pkt_buf, (uint32_t)total, true);
}

static int srv_tx_publish_copy(SrvTxPipe *p, const SimServerFrameOut *src, bool wait_slot) {
    mtx_lock(&p->mtx);
    if (wait_slot) {
        while (p->has_frame && !p->failed && !p->stop) {
            cnd_wait(&p->cv, &p->mtx);
        }
    }
    if (p->failed || p->stop) {
        mtx_unlock(&p->mtx);
        return -1;
    }
    int rc = copy_frame_out(&p->mail, src);
    if (rc == 0) {
        p->has_frame = true;
        cnd_broadcast(&p->cv);
    }
    mtx_unlock(&p->mtx);
    return rc;
}

static void srv_tx_flush_pending(SrvTxPipe *p) {
    if (!p->started) return;
    mtx_lock(&p->mtx);
    while (p->has_frame && !p->failed && !p->stop) {
        cnd_wait(&p->cv, &p->mtx);
    }
    mtx_unlock(&p->mtx);
}

static void srv_tx_stop(SrvTxPipe *p) {
    if (!p->started) return;
    // Unblock any in-flight TCP send IMMEDIATELY before joining (eliminates 20s disconnect hang!)
    if (p->cfd >= 0) {
        (void)shutdown(p->cfd, SHUT_RDWR);
    }
    mtx_lock(&p->mtx);
    p->stop = true;
    cnd_broadcast(&p->cv);
    mtx_unlock(&p->mtx);
    int trc = 0;
    (void)thrd_join(p->thr, &trc);
    free(p->mail.telem_buf);
    free(p->mail.wire_buf);
    cnd_destroy(&p->cv);
    mtx_destroy(&p->mtx);
    p->started = false;
}

// ============================================================================
// Multi-Client Multiplexed Connection & Simulation Engine
// ============================================================================
typedef enum SrvConnState : uint32_t {
    SRV_CONN_FREE      = 0u,
    SRV_CONN_HANDSHAKE = 1u,
    SRV_CONN_ACTIVE    = 2u,
} SrvConnState;

typedef struct SrvRxState {
    uint8_t   hdr_buf[sizeof(SimNetHdr)];
    SimNetHdr cur_hdr;
    uint8_t  *payload;
    size_t    payload_cap;
    size_t    off;
    size_t    target;
    bool      reading_payload;
    bool      armed;
} SrvRxState;

typedef struct SrvConn {
    SrvConnState     state;
    SimNetClientRole role;
    uint32_t         client_id;
    uint64_t         gen;
    int              cfd;
    uint64_t         connected_ns;
    char             peer[16];
    SrvRxState       rx;
    SrvTxPipe        tx;
} SrvConn;

typedef struct SrvEngine {
    SimServerGpuCtx               *gpu;
    const SimServerOpts           *opts;
    const SimServerBackend *const *backends;
    uint32_t                       backend_count;

    UringNet                       main_ring;
    UringNet                       ctrl_tx_ring;
    int                            listen_fd;
    bool                           accept_armed;
    bool                           idle_tmo_armed;
    struct __kernel_timespec       idle_ts;

    SrvConn                        conns[SRV_MAX_CONNS];
    uint32_t                       next_client_id;
    uint32_t                       max_spectators;

    // Active GPU simulation owned by Controller (shared with up to 7 live Spectators)
    const SimServerBackend        *be;
    void                          *inst;
    int32_t                        controller_slot;
    SimNetConfig                   cur_cfg;
    SimServerSceneOut              scene_out;
    SimServerFrameOut              frame_out;
    SimServerFrameOut              last_frame;
    bool                           has_last_frame;
    uint8_t                       *scene_pkt;
    size_t                         scene_pkt_cap;

    uint32_t                       scene_gen;
    bool                           paused;
    uint32_t                       single_step;
    uint32_t                       gpu_frames_done;
    uint32_t                       target_fps;
    uint64_t                       frame_period_ns;
    uint64_t                       next_frame_ns;

    // Live server-wide telemetry (for Admin Control Plane)
    uint64_t                       start_ns;
    uint64_t                       total_frames;
    uint64_t                       retired_wire_bytes;
    uint32_t                       last_step_counter;
    uint32_t                       last_vram_mb;
    float                          last_gpu_ms;
    float                          measured_fps;
    uint64_t                       last_frame_done_ns;

    uint32_t                       completed_sessions;
    bool                           drain_stop;
} SrvEngine;

static int arm_conn_recv(SrvEngine *eng, uint32_t slot) {
    SrvConn *c = &eng->conns[slot];
    if (c->state == SRV_CONN_FREE || c->rx.armed) return 0;
    uint8_t *dst = c->rx.reading_payload ? (c->rx.payload + c->rx.off) : (c->rx.hdr_buf + c->rx.off);
    size_t rem = c->rx.target - c->rx.off;
    uint32_t chunk = (rem > 65536u) ? 65536u : (uint32_t)rem;
    uint64_t ud = srv_ud_make(SRV_UD_TAG_CONN_RECV, slot, c->gen);
    int rc = uring_net_prep_recv(&eng->main_ring, c->cfd, dst, chunk, 0, ud);
    if (rc != 0) return rc;
    rc = uring_net_submit_and_wait(&eng->main_ring, 0u);
    if (rc < 0) return rc;
    c->rx.armed = true;
    return 0;
}

static void arm_accept_if_needed(SrvEngine *eng) {
    if (eng->accept_armed || eng->listen_fd < 0 || eng->drain_stop) return;
    uint64_t ud = srv_ud_make(SRV_UD_TAG_ACCEPT, 0u, 0u);
    if (uring_net_prep_accept_multishot(&eng->main_ring, eng->listen_fd, ud) == 0) {
        if (uring_net_submit_and_wait(&eng->main_ring, 0u) >= 0) {
            eng->accept_armed = true;
        }
    }
}

static uint32_t count_active_role(const SrvEngine *eng, SimNetClientRole role) {
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < SRV_MAX_CONNS; ++i) {
        if (eng->conns[i].state == SRV_CONN_ACTIVE &&
            (role == SIM_ROLE_NONE || eng->conns[i].role == role)) {
            n++;
        }
    }
    return n;
}

static uint64_t sum_wire_bytes(const SrvEngine *eng) {
    uint64_t tot = eng->retired_wire_bytes;
    for (uint32_t i = 0u; i < SRV_MAX_CONNS; ++i) {
        if (eng->conns[i].state == SRV_CONN_ACTIVE && eng->conns[i].tx.started) {
            tot += (uint64_t)atomic_load_explicit(&eng->conns[i].tx.tx_wire_bytes, memory_order_relaxed);
        }
    }
    return tot;
}

static void teardown_active_sim(SrvEngine *eng);

static void close_conn_slot(SrvEngine *eng, uint32_t slot, bool tear_sim_if_ctrl) {
    SrvConn *c = &eng->conns[slot];
    if (c->state == SRV_CONN_FREE) return;

    bool was_controller = (c->state == SRV_CONN_ACTIVE && c->role == SIM_ROLE_CONTROLLER);
    uint32_t sent = c->tx.started
                  ? atomic_load_explicit(&c->tx.frames_sent, memory_order_acquire)
                  : 0u;
    if (c->tx.started) {
        eng->retired_wire_bytes += (uint64_t)atomic_load_explicit(&c->tx.tx_wire_bytes, memory_order_relaxed);
    }

    // Cancel any in-kernel RECV SQEs for this fd synchronously BEFORE freeing rx.payload (0 kernel UAF!)
    if (c->cfd >= 0) {
        (void)uring_net_sync_cancel(&eng->main_ring, c->cfd, 0u, false);
    }
    srv_tx_stop(&c->tx);
    if (c->cfd >= 0) {
        (void)shutdown(c->cfd, SHUT_RDWR);
        (void)close(c->cfd);
        c->cfd = -1;
    }
    free(c->rx.payload);

    uint64_t next_gen = c->gen + 1ull;
    *c = (SrvConn){ .state = SRV_CONN_FREE, .gen = next_gen, .cfd = -1 };

    if (was_controller && tear_sim_if_ctrl) {
        if (!eng->opts->quiet) {
            printf("[SimServer] Controller session closed after %u streamed frames (%u GPU steps)\n",
                   sent, eng->gpu_frames_done);
            fflush(stdout);
        }
        teardown_active_sim(eng);
        eng->completed_sessions++;
        if (eng->opts->max_sessions > 0u && eng->completed_sessions >= eng->opts->max_sessions) {
            eng->drain_stop = true;
        }
    }
}

static void teardown_active_sim(SrvEngine *eng) {
    // Disconnect all spectators cleanly when the active simulation terminates
    for (uint32_t i = 0u; i < SRV_MAX_CONNS; ++i) {
        if (eng->conns[i].state == SRV_CONN_ACTIVE && eng->conns[i].role == SIM_ROLE_SPECTATOR) {
            close_conn_slot(eng, i, false);
        }
    }
    if (eng->inst != nullptr && eng->be != nullptr && eng->be->destroy != nullptr) {
        (void)vkDeviceWaitIdle(eng->gpu->vk->device);
        eng->be->destroy(eng->inst);
    }
    eng->inst            = nullptr;
    eng->be              = nullptr;
    eng->controller_slot = -1;
    eng->has_last_frame  = false;
    eng->paused          = false;
    eng->single_step     = 0u;
    eng->gpu_frames_done = 0u;
    eng->last_step_counter = 0u;
    eng->last_vram_mb    = 0u;
    eng->last_gpu_ms     = 0.0f;
}

static void broadcast_scene_all(SrvEngine *eng) {
    for (uint32_t i = 0u; i < SRV_MAX_CONNS; ++i) {
        if (eng->conns[i].state != SRV_CONN_ACTIVE) continue;
        if (srv_tx_send_scene(&eng->conns[i].tx, &eng->scene_out,
                              &eng->scene_pkt, &eng->scene_pkt_cap) != 0) {
            close_conn_slot(eng, i, true);
        }
    }
}

static void fill_admin_resp_base(const SrvEngine *eng, SimNetAdminOp op, int32_t status,
                                 const char *msg, SimNetAdminResp *out) {
    uint64_t now = uring_net_now_ns();
    uint32_t ctrl_id = 0u;
    if (eng->controller_slot >= 0 && eng->conns[eng->controller_slot].state == SRV_CONN_ACTIVE) {
        ctrl_id = eng->conns[eng->controller_slot].client_id;
    }
    *out = (SimNetAdminResp){
        .status           = status,
        .op               = (uint32_t)op,
        .active_sim_kind  = (eng->be != nullptr) ? (uint32_t)eng->be->kind : (uint32_t)SIM_KIND_NONE,
        .paused           = eng->paused ? 1u : 0u,
        .client_count     = count_active_role(eng, SIM_ROLE_NONE),
        .controller_id    = ctrl_id,
        .spectator_count  = count_active_role(eng, SIM_ROLE_SPECTATOR),
        .target_fps       = eng->target_fps,
        .step_counter     = eng->last_step_counter,
        .scene_gen        = eng->scene_gen,
        .server_vram_mb   = eng->last_vram_mb,
        .client_info_count = 0u,
        .uptime_ms        = (now >= eng->start_ns) ? ((now - eng->start_ns) / 1000000ull) : 0ull,
        .total_frames     = eng->total_frames,
        .total_wire_bytes = sum_wire_bytes(eng),
        .last_gpu_ms      = eng->last_gpu_ms,
        .measured_fps     = eng->measured_fps,
    };
    snprintf(out->gpu_name, sizeof(out->gpu_name), "%.47s", eng->gpu->vk->device_info.name);
    snprintf(out->message, sizeof(out->message), "%.15s", (msg != nullptr) ? msg : "ok");
}

static void handle_admin_req(SrvEngine *eng, uint32_t slot, const SimNetAdminReq *req) {
    SrvConn *c = &eng->conns[slot];
    uint8_t resp_buf[sizeof(SimNetAdminResp) + SRV_MAX_CONNS * sizeof(SimNetClientInfo)];
    SimNetAdminResp resp = {0};
    size_t resp_len = sizeof(SimNetAdminResp);

    if (!token_matches_ct(eng->opts->admin_token, req->token, sizeof(req->token))) {
        fill_admin_resp_base(eng, (SimNetAdminOp)req->op, -EACCES, "bad_token", &resp);
        memcpy(resp_buf, &resp, sizeof(resp));
        (void)sim_net_send_msg(&eng->ctrl_tx_ring, c->cfd, SIM_MSG_ADMIN_RESP, 1u, 0u,
                               resp_buf, (uint32_t)resp_len, 2000u);
        close_conn_slot(eng, slot, false);
        return;
    }

    int32_t status = 0;
    const char *msg = "ok";
    uint32_t list_n = 0u;
    SimNetClientInfo list[SRV_MAX_CONNS];

    switch ((SimNetAdminOp)req->op) {
        case SIM_ADMIN_HEALTH:
            break;
        case SIM_ADMIN_LIST_CLIENTS: {
            uint64_t now = uring_net_now_ns();
            for (uint32_t i = 0u; i < SRV_MAX_CONNS; ++i) {
                if (eng->conns[i].state != SRV_CONN_ACTIVE) continue;
                const SrvConn *sc = &eng->conns[i];
                list[list_n] = (SimNetClientInfo){
                    .client_id    = sc->client_id,
                    .role         = (uint32_t)sc->role,
                    .acked_tick   = atomic_load_explicit(&sc->tx.acked_tick, memory_order_acquire),
                    .frames_sent  = atomic_load_explicit(&sc->tx.frames_sent, memory_order_acquire),
                    .connected_ms = (now >= sc->connected_ns) ? ((now - sc->connected_ns) / 1000000ull) : 0ull,
                    .tx_bytes     = (uint64_t)atomic_load_explicit(&sc->tx.tx_wire_bytes, memory_order_relaxed),
                };
                memcpy(list[list_n].peer, sc->peer, sizeof(list[list_n].peer));
                list_n++;
            }
            break;
        }
        case SIM_ADMIN_PAUSE:
            if (eng->inst == nullptr) { status = -ENOENT; msg = "no_sim"; }
            else { eng->paused = true; msg = "paused"; }
            break;
        case SIM_ADMIN_RESUME:
            if (eng->inst == nullptr) { status = -ENOENT; msg = "no_sim"; }
            else { eng->paused = false; msg = "resumed"; }
            break;
        case SIM_ADMIN_STEP:
            if (eng->inst == nullptr) { status = -ENOENT; msg = "no_sim"; }
            else {
                uint32_t n = (req->arg0 > 0u) ? req->arg0 : 1u;
                if (n > 64u) n = 64u;
                eng->paused      = true;
                eng->single_step = n;
                msg = "stepped";
            }
            break;
        case SIM_ADMIN_RESET:
            if (eng->inst == nullptr || eng->be == nullptr || eng->be->apply_control == nullptr) {
                status = -ENOENT; msg = "no_sim";
            } else {
                SimNetControl ctrl = { .op = SIM_CTRL_RESET };
                bool rebuilt = false;
                if (eng->be->apply_control(eng->inst, eng->gpu, &ctrl, &rebuilt, &eng->scene_out) != 0) {
                    status = -EIO; msg = "reset_fail";
                } else if (rebuilt) {
                    eng->scene_gen++;
                    eng->scene_out.hdr.scene_gen = eng->scene_gen;
                    broadcast_scene_all(eng);
                    eng->single_step = (eng->single_step == 0u) ? 1u : eng->single_step;
                    msg = "reset";
                }
            }
            break;
        case SIM_ADMIN_SET_FPS:
            if (req->arg0 > 1000u) {
                status = -EINVAL; msg = "bad_fps";
            } else {
                eng->target_fps      = req->arg0;
                eng->frame_period_ns = (eng->target_fps > 0u) ? (1000000000ull / (uint64_t)eng->target_fps) : 0ull;
                eng->next_frame_ns   = uring_net_now_ns();
                msg = "fps_updated";
            }
            break;
        case SIM_ADMIN_KICK_CLIENT: {
            bool found = false;
            for (uint32_t i = 0u; i < SRV_MAX_CONNS; ++i) {
                if (eng->conns[i].state == SRV_CONN_ACTIVE && eng->conns[i].client_id == req->arg0) {
                    close_conn_slot(eng, i, true);
                    found = true;
                    break;
                }
            }
            if (!found) { status = -ENOENT; msg = "not_found"; }
            else        { msg = "kicked"; }
            break;
        }
        case SIM_ADMIN_DRAIN_SHUTDOWN:
            eng->drain_stop = true;
            msg = "draining";
            break;
        default:
            status = -EINVAL;
            msg = "bad_op";
            break;
    }

    fill_admin_resp_base(eng, (SimNetAdminOp)req->op, status, msg, &resp);
    resp.client_info_count = list_n;
    memcpy(resp_buf, &resp, sizeof(resp));
    if (list_n > 0u) {
        size_t lbytes = (size_t)list_n * sizeof(SimNetClientInfo);
        memcpy(resp_buf + sizeof(resp), list, lbytes);
        resp_len += lbytes;
    }

    (void)sim_net_send_msg(&eng->ctrl_tx_ring, c->cfd, SIM_MSG_ADMIN_RESP, 1u, 0u,
                           resp_buf, (uint32_t)resp_len, 2000u);
    close_conn_slot(eng, slot, false);
}

static void handle_handshake_packet(SrvEngine *eng, uint32_t slot) {
    SrvConn *c = &eng->conns[slot];
    const SimNetHdr *hdr = &c->rx.cur_hdr;

    if (hdr->msg_type == SIM_MSG_ADMIN_REQ && hdr->payload_len == sizeof(SimNetAdminReq)) {
        SimNetAdminReq req = {0};
        memcpy(&req, c->rx.payload, sizeof(req));
        handle_admin_req(eng, slot, &req);
        return;
    }

    if (hdr->msg_type != SIM_MSG_HELLO || hdr->payload_len != sizeof(SimNetConfig)) {
        const char *emsg = "expected SIM_MSG_HELLO or SIM_MSG_ADMIN_REQ";
        (void)sim_net_send_msg(&eng->ctrl_tx_ring, c->cfd, SIM_MSG_ERROR, 1u, 0u,
                               emsg, (uint32_t)strlen(emsg), 2000u);
        close_conn_slot(eng, slot, false);
        return;
    }

    SimNetConfig nc = {0};
    memcpy(&nc, c->rx.payload, sizeof(nc));
    bool want_spectator = (nc.flags & SIM_CFG_FLAG_SPECTATOR) != 0u;

    if (want_spectator) {
        if (eng->inst == nullptr || eng->be == nullptr) {
            const char *emsg = "no active simulation to spectate";
            (void)sim_net_send_msg(&eng->ctrl_tx_ring, c->cfd, SIM_MSG_ERROR, 1u, 0u,
                                   emsg, (uint32_t)strlen(emsg), 2000u);
            close_conn_slot(eng, slot, false);
            return;
        }
        if (nc.sim_kind != SIM_KIND_NONE && nc.sim_kind != (uint32_t)eng->be->kind) {
            const char *emsg = "spectator sim_kind does not match active session";
            (void)sim_net_send_msg(&eng->ctrl_tx_ring, c->cfd, SIM_MSG_ERROR, 1u, 0u,
                                   emsg, (uint32_t)strlen(emsg), 2000u);
            close_conn_slot(eng, slot, false);
            return;
        }
        if (count_active_role(eng, SIM_ROLE_SPECTATOR) >= eng->max_spectators) {
            const char *emsg = "spectator limit reached";
            (void)sim_net_send_msg(&eng->ctrl_tx_ring, c->cfd, SIM_MSG_ERROR, 1u, 0u,
                                   emsg, (uint32_t)strlen(emsg), 2000u);
            close_conn_slot(eng, slot, false);
            return;
        }
        if (srv_tx_start(&c->tx, c->cfd, 0u) != 0) {
            close_conn_slot(eng, slot, false);
            return;
        }
        c->role  = SIM_ROLE_SPECTATOR;
        c->state = SRV_CONN_ACTIVE;
        if (!eng->opts->quiet) {
            printf("[SimServer] Spectator #%u joined %s (%s)\n", c->client_id, eng->be->name, c->peer);
            fflush(stdout);
        }
        if (srv_tx_send_scene(&c->tx, &eng->scene_out, &eng->scene_pkt, &eng->scene_pkt_cap) != 0) {
            close_conn_slot(eng, slot, false);
            return;
        }
        if (eng->has_last_frame) {
            (void)srv_tx_publish_copy(&c->tx, &eng->last_frame, false);
        }
        return;
    }

    // Controller handshake
    if (eng->inst != nullptr) {
        const char *emsg = "controller already active; connect with SPECTATOR flag";
        (void)sim_net_send_msg(&eng->ctrl_tx_ring, c->cfd, SIM_MSG_ERROR, 1u, 0u,
                               emsg, (uint32_t)strlen(emsg), 2000u);
        close_conn_slot(eng, slot, false);
        return;
    }

    const SimServerBackend *be = find_backend(eng->backends, eng->backend_count, (SimNetKind)nc.sim_kind);
    if (be == nullptr) {
        char emsg[96];
        snprintf(emsg, sizeof(emsg), "unsupported sim_kind=%u on this server", nc.sim_kind);
        (void)sim_net_send_msg(&eng->ctrl_tx_ring, c->cfd, SIM_MSG_ERROR, 1u, 0u,
                               emsg, (uint32_t)strlen(emsg), 2000u);
        close_conn_slot(eng, slot, false);
        return;
    }

    void *inst = be->create(eng->gpu, &nc, &eng->scene_out);
    if (inst == nullptr) {
        const char *emsg = "server GPU simulation init failed";
        (void)sim_net_send_msg(&eng->ctrl_tx_ring, c->cfd, SIM_MSG_ERROR, 1u, 0u,
                               emsg, (uint32_t)strlen(emsg), 2000u);
        close_conn_slot(eng, slot, false);
        return;
    }

    if (srv_tx_start(&c->tx, c->cfd, eng->opts->max_frames) != 0) {
        if (be->destroy != nullptr) be->destroy(inst);
        close_conn_slot(eng, slot, false);
        return;
    }

    eng->be              = be;
    eng->inst            = inst;
    eng->controller_slot = (int32_t)slot;
    eng->cur_cfg         = nc;
    eng->scene_gen       = 1u;
    eng->scene_out.hdr.scene_gen = eng->scene_gen;
    eng->paused          = (nc.flags & SIM_CFG_FLAG_PAUSED) != 0u;
    eng->single_step     = 0u;
    eng->gpu_frames_done = 0u;
    eng->has_last_frame  = false;
    eng->next_frame_ns   = uring_net_now_ns();

    c->role  = SIM_ROLE_CONTROLLER;
    c->state = SRV_CONN_ACTIVE;

    if (!eng->opts->quiet) {
        printf("[SimServer] Controller #%u started %s | items=%u aux=%u solver=%u seed=%u (%s)\n",
               c->client_id, be->name, eng->scene_out.hdr.item_count,
               eng->scene_out.hdr.aux_count, nc.solver, nc.seed, c->peer);
        fflush(stdout);
    }

    if (srv_tx_send_scene(&c->tx, &eng->scene_out, &eng->scene_pkt, &eng->scene_pkt_cap) != 0) {
        close_conn_slot(eng, slot, true);
    }
}

static void handle_active_packet(SrvEngine *eng, uint32_t slot) {
    SrvConn *c = &eng->conns[slot];
    const SimNetHdr *hdr = &c->rx.cur_hdr;

    if (hdr->msg_type == SIM_MSG_ACK && hdr->payload_len == sizeof(SimNetAck)) {
        SimNetAck ack = {0};
        memcpy(&ack, c->rx.payload, sizeof(ack));
        mtx_lock(&c->tx.mtx);
        atomic_store_explicit(&c->tx.acked_gen, ack.scene_gen, memory_order_release);
        atomic_store_explicit(&c->tx.acked_tick, ack.ack_tick, memory_order_release);
        cnd_broadcast(&c->tx.cv);
        mtx_unlock(&c->tx.mtx);
        return;
    }

    if (hdr->msg_type == SIM_MSG_PING && hdr->payload_len == sizeof(SimNetPing)) {
        SimNetPing p = {0};
        memcpy(&p, c->rx.payload, sizeof(p));
        p.server_ns = uring_net_now_ns();
        if (srv_tx_send_priority(&c->tx, SIM_MSG_PONG, &p, sizeof(p), false) != 0) {
            close_conn_slot(eng, slot, true);
        }
        return;
    }

    // Spectators are strictly read-only (only ACK, PING, or voluntary disconnect)
    if (c->role != SIM_ROLE_CONTROLLER || eng->inst == nullptr || eng->be == nullptr) {
        if (hdr->msg_type == SIM_MSG_CONTROL && hdr->payload_len == sizeof(SimNetControl)) {
            SimNetControl ctrl = {0};
            memcpy(&ctrl, c->rx.payload, sizeof(ctrl));
            if (ctrl.op == SIM_CTRL_SHUTDOWN) {
                close_conn_slot(eng, slot, false);
            }
        }
        return;
    }

    if (hdr->msg_type == SIM_MSG_SET_CONFIG && hdr->payload_len == sizeof(SimNetConfig)) {
        SimNetConfig nc = {0};
        memcpy(&nc, c->rx.payload, sizeof(nc));
        eng->cur_cfg = nc;
        eng->paused  = (nc.flags & SIM_CFG_FLAG_PAUSED) != 0u;
        bool rebuilt = false;
        if (eng->be->apply_config != nullptr) {
            if (eng->be->apply_config(eng->inst, eng->gpu, &nc, &rebuilt, &eng->scene_out) != 0) {
                // Fatal rebuild error: NEVER keep stepping a torn-down backend!
                const char *emsg = "server config rebuild failed";
                (void)srv_tx_send_priority(&c->tx, SIM_MSG_ERROR, emsg, (uint32_t)strlen(emsg), false);
                close_conn_slot(eng, slot, true);
                return;
            }
            if (rebuilt) {
                eng->scene_gen++;
                eng->scene_out.hdr.scene_gen = eng->scene_gen;
                broadcast_scene_all(eng);
                eng->single_step = (eng->single_step == 0u) ? 1u : eng->single_step;
            }
        }
        return;
    }

    if (hdr->msg_type == SIM_MSG_SET_SLICE && hdr->payload_len == sizeof(SimNetSlice)) {
        SimNetSlice sl = {0};
        memcpy(&sl, c->rx.payload, sizeof(sl));
        if (eng->be->apply_slice != nullptr) {
            eng->be->apply_slice(eng->inst, &sl);
        }
        return;
    }

    if (hdr->msg_type == SIM_MSG_CONTROL && hdr->payload_len == sizeof(SimNetControl)) {
        SimNetControl ctrl = {0};
        memcpy(&ctrl, c->rx.payload, sizeof(ctrl));
        if (ctrl.op == SIM_CTRL_PAUSE) {
            eng->paused = true;
        } else if (ctrl.op == SIM_CTRL_RESUME) {
            eng->paused = false;
        } else if (ctrl.op == SIM_CTRL_SINGLE_STEP) {
            uint32_t n = (ctrl.arg0 > 0u) ? ctrl.arg0 : 1u;
            if (n > 64u) n = 64u;
            eng->paused      = true;
            eng->single_step = n;
        } else if (ctrl.op == SIM_CTRL_SHUTDOWN) {
            close_conn_slot(eng, slot, true);
        } else if (eng->be->apply_control != nullptr) {
            bool rebuilt = false;
            if (eng->be->apply_control(eng->inst, eng->gpu, &ctrl, &rebuilt, &eng->scene_out) != 0) {
                const char *emsg = "server control op failed";
                (void)srv_tx_send_priority(&c->tx, SIM_MSG_ERROR, emsg, (uint32_t)strlen(emsg), false);
                close_conn_slot(eng, slot, true);
                return;
            }
            if (rebuilt) {
                eng->scene_gen++;
                eng->scene_out.hdr.scene_gen = eng->scene_gen;
                broadcast_scene_all(eng);
                eng->single_step = (eng->single_step == 0u) ? 1u : eng->single_step;
            }
        }
    }
}

static void on_accept_cqe(SrvEngine *eng, const struct io_uring_cqe *cqe) {
    if ((cqe->flags & IORING_CQE_F_MORE) == 0u) {
        eng->accept_armed = false;
    }
    if (cqe->res < 0) {
        if (cqe->res != -EINTR && cqe->res != -EAGAIN && cqe->res != -ECANCELED && !s_srv_stop) {
            fprintf(stderr, "[SimServer] accept error: %s\n", strerror(-cqe->res));
        }
        arm_accept_if_needed(eng);
        return;
    }

    int cfd = cqe->res;
    uring_net_tune_socket(cfd);

    uint32_t free_slot = UINT32_MAX;
    for (uint32_t i = 0u; i < SRV_MAX_CONNS; ++i) {
        if (eng->conns[i].state == SRV_CONN_FREE) {
            free_slot = i;
            break;
        }
    }
    if (free_slot == UINT32_MAX) {
        (void)close(cfd);
        arm_accept_if_needed(eng);
        return;
    }

    SrvConn *c = &eng->conns[free_slot];
    uint64_t next_gen = c->gen + 1ull;
    *c = (SrvConn){
        .state        = SRV_CONN_HANDSHAKE,
        .role         = SIM_ROLE_NONE,
        .client_id    = ++eng->next_client_id,
        .gen          = next_gen,
        .cfd          = cfd,
        .connected_ns = uring_net_now_ns(),
        .rx           = { .target = sizeof(SimNetHdr) },
    };
    struct sockaddr_in peer_sa = {0};
    socklen_t plen = sizeof(peer_sa);
    if (getpeername(cfd, (struct sockaddr *)&peer_sa, &plen) == 0) {
        (void)inet_ntop(AF_INET, &peer_sa.sin_addr, c->peer, sizeof(c->peer));
    } else {
        snprintf(c->peer, sizeof(c->peer), "unknown");
    }

    if (arm_conn_recv(eng, free_slot) != 0) {
        close_conn_slot(eng, free_slot, false);
    }
    arm_accept_if_needed(eng);
}

static void on_conn_recv_cqe(SrvEngine *eng, const struct io_uring_cqe *cqe) {
    uint32_t slot = srv_ud_slot(cqe->user_data);
    uint64_t gen  = srv_ud_gen(cqe->user_data);
    if (slot >= SRV_MAX_CONNS) return;
    SrvConn *c = &eng->conns[slot];
    if (c->state == SRV_CONN_FREE || c->gen != gen) return; // Stale CQE safely discarded!

    c->rx.armed = false;
    if (cqe->res <= 0) {
        if (cqe->res == -EINTR || cqe->res == -EAGAIN) {
            if (arm_conn_recv(eng, slot) != 0) close_conn_slot(eng, slot, true);
            return;
        }
        close_conn_slot(eng, slot, true);
        return;
    }

    c->rx.off += (size_t)cqe->res;
    if (c->rx.off == c->rx.target) {
        if (!c->rx.reading_payload) {
            memcpy(&c->rx.cur_hdr, c->rx.hdr_buf, sizeof(c->rx.cur_hdr));
            if (sim_net_validate_hdr(&c->rx.cur_hdr) != 0 ||
                c->rx.cur_hdr.payload_len > (1024u * 1024u)) {
                close_conn_slot(eng, slot, true);
                return;
            }
            if (c->rx.cur_hdr.payload_len > 0u) {
                if (sim_server_ensure_buf(&c->rx.payload, &c->rx.payload_cap,
                                          c->rx.cur_hdr.payload_len) != 0) {
                    close_conn_slot(eng, slot, true);
                    return;
                }
                c->rx.reading_payload = true;
                c->rx.off    = 0u;
                c->rx.target = c->rx.cur_hdr.payload_len;
            } else {
                uint64_t calc = sim_net_packet_checksum(&c->rx.cur_hdr, nullptr, 0u);
                if (calc != c->rx.cur_hdr.checksum) {
                    close_conn_slot(eng, slot, true);
                    return;
                }
                if (c->state == SRV_CONN_HANDSHAKE) handle_handshake_packet(eng, slot);
                else                                handle_active_packet(eng, slot);
                if (c->state == SRV_CONN_FREE) return;
                c->rx.off    = 0u;
                c->rx.target = sizeof(SimNetHdr);
            }
        } else {
            uint64_t calc = sim_net_packet_checksum(&c->rx.cur_hdr, c->rx.payload,
                                                    c->rx.cur_hdr.payload_len);
            if (calc != c->rx.cur_hdr.checksum) {
                close_conn_slot(eng, slot, true);
                return;
            }
            if (c->state == SRV_CONN_HANDSHAKE) handle_handshake_packet(eng, slot);
            else                                handle_active_packet(eng, slot);
            if (c->state == SRV_CONN_FREE) return;
            c->rx.reading_payload = false;
            c->rx.off    = 0u;
            c->rx.target = sizeof(SimNetHdr);
        }
    }

    if (arm_conn_recv(eng, slot) != 0) {
        close_conn_slot(eng, slot, true);
    }
}

int sim_server_run(const SimServerOpts *opts,
                   const SimServerBackend *const *backends,
                   uint32_t backend_count) {
    if (opts == nullptr || backends == nullptr || backend_count == 0u) return -EINVAL;

    s_srv_stop = 0;
    struct sigaction sa = { .sa_handler = on_srv_signal };
    (void)sigaction(SIGINT, &sa, nullptr);
    (void)sigaction(SIGTERM, &sa, nullptr);
    (void)signal(SIGPIPE, SIG_IGN);

    VulkanContext vk = {0};
    if (vulkan_context_init(&vk) != VULKAN_SUCCESS) {
        fprintf(stderr, "[SimServer] headless vulkan_context_init failed\n");
        return -1;
    }
    if (bda_system_init(&vk) != 0) {
        fprintf(stderr, "[SimServer] bda_system_init failed\n");
        vulkan_context_shutdown(&vk);
        return -1;
    }

    SimServerGpuCtx gpu = { .vk = &vk };
    VkCommandBufferAllocateInfo cbai = {
        .sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool        = vk.cmd_pool,
        .level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1u,
    };
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkAllocateCommandBuffers(vk.device, &cbai, &gpu.cmd) != VK_SUCCESS ||
        vkCreateFence(vk.device, &fci, nullptr, &gpu.fence) != VK_SUCCESS) {
        fprintf(stderr, "[SimServer] failed creating command buffer / fence\n");
        if (gpu.fence != VK_NULL_HANDLE) vkDestroyFence(vk.device, gpu.fence, nullptr);
        if (gpu.cmd   != VK_NULL_HANDLE) vkFreeCommandBuffers(vk.device, vk.cmd_pool, 1u, &gpu.cmd);
        bda_system_shutdown(&vk);
        vulkan_context_shutdown(&vk);
        return -1;
    }

    if (vk.device_info.graphics_ts_valid_bits > 0u && vk.device_info.limits.timestampPeriod > 0.0f) {
        VkQueryPoolCreateInfo qci = {
            .sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType  = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = 2u,
        };
        if (vkCreateQueryPool(vk.device, &qci, nullptr, &gpu.query_pool) == VK_SUCCESS) {
            gpu.has_timestamps = true;
        }
    }

    uint16_t bound_port = 0u;
    int listen_fd = uring_net_listen_tcp(opts->bind_ip, opts->port, &bound_port);
    if (listen_fd < 0) {
        fprintf(stderr, "[SimServer] listen on %s:%u failed: %s\n",
                opts->bind_ip != nullptr ? opts->bind_ip : "0.0.0.0",
                (unsigned)opts->port, strerror(-listen_fd));
        if (gpu.query_pool != VK_NULL_HANDLE) vkDestroyQueryPool(vk.device, gpu.query_pool, nullptr);
        vkDestroyFence(vk.device, gpu.fence, nullptr);
        vkFreeCommandBuffers(vk.device, vk.cmd_pool, 1u, &gpu.cmd);
        bda_system_shutdown(&vk);
        vulkan_context_shutdown(&vk);
        return -1;
    }

    SrvEngine *eng = calloc(1u, sizeof(SrvEngine));
    if (eng == nullptr) {
        (void)close(listen_fd);
        if (gpu.query_pool != VK_NULL_HANDLE) vkDestroyQueryPool(vk.device, gpu.query_pool, nullptr);
        vkDestroyFence(vk.device, gpu.fence, nullptr);
        vkFreeCommandBuffers(vk.device, vk.cmd_pool, 1u, &gpu.cmd);
        bda_system_shutdown(&vk);
        vulkan_context_shutdown(&vk);
        return -ENOMEM;
    }

    eng->gpu             = &gpu;
    eng->opts            = opts;
    eng->backends        = backends;
    eng->backend_count   = backend_count;
    eng->listen_fd       = listen_fd;
    eng->controller_slot = -1;
    eng->max_spectators  = (opts->max_spectators > 0u && opts->max_spectators <= SRV_MAX_SPECTATORS)
                         ? opts->max_spectators : SRV_MAX_SPECTATORS;
    eng->target_fps      = opts->target_fps;
    eng->frame_period_ns = (eng->target_fps > 0u) ? (1000000000ull / (uint64_t)eng->target_fps) : 0ull;
    eng->idle_ts         = (struct __kernel_timespec){ .tv_sec = 0, .tv_nsec = 25000000LL };
    eng->start_ns        = uring_net_now_ns();
    for (uint32_t i = 0u; i < SRV_MAX_CONNS; ++i) eng->conns[i].cfd = -1;

    if (uring_net_init(&eng->main_ring, 64u) != 0 ||
        uring_net_init(&eng->ctrl_tx_ring, 16u) != 0) {
        uring_net_shutdown(&eng->ctrl_tx_ring);
        uring_net_shutdown(&eng->main_ring);
        free(eng);
        (void)close(listen_fd);
        if (gpu.query_pool != VK_NULL_HANDLE) vkDestroyQueryPool(vk.device, gpu.query_pool, nullptr);
        vkDestroyFence(vk.device, gpu.fence, nullptr);
        vkFreeCommandBuffers(vk.device, vk.cmd_pool, 1u, &gpu.cmd);
        bda_system_shutdown(&vk);
        vulkan_context_shutdown(&vk);
        return -1;
    }

    arm_accept_if_needed(eng);

    if (opts->ready_port_file != nullptr && opts->ready_port_file[0] != '\0') {
        FILE *fp = fopen(opts->ready_port_file, "wb");
        if (fp != nullptr) {
            fprintf(fp, "%u\n", (unsigned)bound_port);
            fclose(fp);
        }
    }

    if (!opts->quiet) {
        const char *io_mode = eng->main_ring.fallback_raw_sock
            ? "raw sockets [seccomp fallback], zero WSI/poll/epoll"
            : (eng->main_ring.no_sqarray
               ? "raw Linux 7.4 io_uring (NO_SQARRAY|DEFER_TASKRUN|MULTISHOT)"
               : "raw io_uring (multishot accept), zero WSI/poll/epoll");
        printf("[SimServer] Headless Vulkan %u.%u Compute Server listening on %s:%u (%s)\n",
               VK_API_VERSION_MAJOR(vk.device_info.api_version),
               VK_API_VERSION_MINOR(vk.device_info.api_version),
               opts->bind_ip != nullptr ? opts->bind_ip : "0.0.0.0",
               (unsigned)bound_port, io_mode);
        printf("[SimServer] GPU: %s | MaxSpectators=%u | AdminAuth=%s | Backends:",
               vk.device_info.name, eng->max_spectators,
               (opts->admin_token != nullptr && opts->admin_token[0] != '\0') ? "token" : "local-open");
        for (uint32_t i = 0u; i < backend_count; ++i) {
            if (backends[i] != nullptr) printf(" %s", backends[i]->name);
        }
        printf("\n");
        fflush(stdout);
    }

    // Main multiplexed Linux 7.4 io_uring event + GPU compute loop
    while (!s_srv_stop && !eng->drain_stop) {
        // Reap any client slots whose async TX worker failed (e.g. broken pipe / dead peer)
        for (uint32_t i = 0u; i < SRV_MAX_CONNS; ++i) {
            if (eng->conns[i].state == SRV_CONN_ACTIVE &&
                atomic_load_explicit(&eng->conns[i].tx.tx_failed, memory_order_acquire)) {
                close_conn_slot(eng, i, true);
            }
        }
        if (s_srv_stop || eng->drain_stop) break;

        bool want_step = (eng->inst != nullptr) &&
                         ((!eng->paused) || (eng->single_step > 0u) || (eng->gpu_frames_done == 0u));

        // Drain all ready CQEs (or sleep cleanly in kernel io_uring when idle/paused!)
        bool waited_idle = false;
        for (;;) {
            struct io_uring_cqe cqe = {0};
            bool have_cqe = uring_net_peek_cqe(&eng->main_ring, &cqe);
            if (!have_cqe) {
                if (!want_step) {
                    if (!eng->idle_tmo_armed) {
                        uint64_t tmo_ud = srv_ud_make(SRV_UD_TAG_IDLE_TMO, 0u, 0u);
                        if (uring_net_prep_timeout(&eng->main_ring, &eng->idle_ts, tmo_ud) == 0) {
                            eng->idle_tmo_armed = true;
                        }
                    }
                    if (uring_net_wait_cqe(&eng->main_ring, &cqe) == 0) {
                        have_cqe = true;
                        waited_idle = true;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }

            uint64_t tag = srv_ud_tag(cqe.user_data);
            if (tag == SRV_UD_TAG_IDLE_TMO) {
                eng->idle_tmo_armed = false;
                if (waited_idle) break;
                continue;
            } else if (tag == SRV_UD_TAG_ACCEPT) {
                on_accept_cqe(eng, &cqe);
            } else if (tag == SRV_UD_TAG_CONN_RECV) {
                on_conn_recv_cqe(eng, &cqe);
            }

            if (s_srv_stop || eng->drain_stop) break;
            want_step = (eng->inst != nullptr) &&
                        ((!eng->paused) || (eng->single_step > 0u) || (eng->gpu_frames_done == 0u));
        }

        if (s_srv_stop || eng->drain_stop || eng->inst == nullptr) continue;

        // Compute next GPU physics frame
        uint32_t step_n = 0u;
        if (!eng->paused) {
            step_n = (eng->cur_cfg.substeps > 0u) ? eng->cur_cfg.substeps : 8u;
            if (step_n > 64u) step_n = 64u;
        } else if (eng->single_step > 0u) {
            step_n = eng->single_step;
            eng->single_step = 0u;
        } else if (eng->gpu_frames_done == 0u) {
            step_n = 0u;
        } else {
            continue;
        }

        if (eng->frame_period_ns > 0u && eng->gpu_frames_done > 0u) {
            uint64_t now = uring_net_now_ns();
            if (now < eng->next_frame_ns) {
                uint64_t wait_ns = eng->next_frame_ns - now;
                struct timespec ts = {
                    .tv_sec  = (time_t)(wait_ns / 1000000000ull),
                    .tv_nsec = (long)(wait_ns % 1000000000ull),
                };
                (void)nanosleep(&ts, nullptr);
            }
            eng->next_frame_ns = uring_net_now_ns() + eng->frame_period_ns;
        }

        eng->frame_out.hdr = (SimNetFrameHdr){0};
        if (eng->be->step_and_pack(eng->inst, eng->gpu, step_n, &eng->frame_out) != 0) {
            if (eng->controller_slot >= 0) {
                const char *emsg = "server GPU step failed";
                (void)srv_tx_send_priority(&eng->conns[eng->controller_slot].tx,
                                           SIM_MSG_ERROR, emsg, (uint32_t)strlen(emsg), false);
                close_conn_slot(eng, (uint32_t)eng->controller_slot, true);
            } else {
                teardown_active_sim(eng);
            }
            continue;
        }

        eng->frame_out.hdr.sim_kind  = (uint32_t)eng->be->kind;
        eng->frame_out.hdr.scene_gen = eng->scene_gen;
        eng->gpu_frames_done++;
        eng->total_frames++;
        eng->last_step_counter = eng->frame_out.hdr.step_counter;
        eng->last_vram_mb      = eng->frame_out.hdr.server_vram_mb;
        eng->last_gpu_ms       = eng->frame_out.hdr.server_gpu_ms;

        uint64_t done_ns = uring_net_now_ns();
        if (eng->last_frame_done_ns > 0u && done_ns > eng->last_frame_done_ns) {
            float inst_fps = 1.0e9f / (float)(done_ns - eng->last_frame_done_ns);
            eng->measured_fps = (eng->measured_fps > 0.0f)
                              ? (0.85f * eng->measured_fps + 0.15f * inst_fps)
                              : inst_fps;
        }
        eng->last_frame_done_ns = done_ns;

        // Keep cached latest frame so late-joining spectators see state immediately even if paused
        if (copy_frame_out(&eng->last_frame, &eng->frame_out) == 0) {
            eng->has_last_frame = true;
        }

        // Fan-out to Controller + all connected Live Spectators (independent TX mailboxes!)
        bool wait_ctrl = (opts->max_frames > 0u) || (eng->gpu_frames_done == 1u) || eng->paused;
        for (uint32_t i = 0u; i < SRV_MAX_CONNS; ++i) {
            if (eng->conns[i].state != SRV_CONN_ACTIVE) continue;
            bool wait_slot = (eng->conns[i].role == SIM_ROLE_CONTROLLER) ? wait_ctrl : false;
            if (srv_tx_publish_copy(&eng->conns[i].tx, &eng->frame_out, wait_slot) != 0) {
                close_conn_slot(eng, i, true);
                if (eng->inst == nullptr) break;
            }
        }

        if (opts->max_frames > 0u && eng->gpu_frames_done >= opts->max_frames &&
            eng->controller_slot >= 0) {
            srv_tx_flush_pending(&eng->conns[eng->controller_slot].tx);
            close_conn_slot(eng, (uint32_t)eng->controller_slot, true);
        }
    }

    // Graceful drain shutdown: cancel all ring ops, stop all clients, destroy sim & Vulkan cleanly!
    (void)uring_net_sync_cancel(&eng->main_ring, -1, 0u, true);
    for (uint32_t i = 0u; i < SRV_MAX_CONNS; ++i) {
        if (eng->conns[i].state != SRV_CONN_FREE) {
            close_conn_slot(eng, i, false);
        }
    }
    teardown_active_sim(eng);
    uring_net_shutdown(&eng->ctrl_tx_ring);
    uring_net_shutdown(&eng->main_ring);
    (void)close(listen_fd);

    free(eng->scene_out.static_buf);
    free(eng->frame_out.telem_buf);
    free(eng->frame_out.wire_buf);
    free(eng->last_frame.telem_buf);
    free(eng->last_frame.wire_buf);
    free(eng->scene_pkt);
    free(eng);

    (void)vkDeviceWaitIdle(vk.device);
    if (gpu.query_pool != VK_NULL_HANDLE) vkDestroyQueryPool(vk.device, gpu.query_pool, nullptr);
    vkDestroyFence(vk.device, gpu.fence, nullptr);
    vkFreeCommandBuffers(vk.device, vk.cmd_pool, 1u, &gpu.cmd);
    bda_system_shutdown(&vk);
    vulkan_context_shutdown(&vk);
    return 0;
}
