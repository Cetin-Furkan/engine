#include "sim_net/sim_client.h"
#include "vulkan/device.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

enum : uint64_t {
    CLIENT_UD_SOCK_RECV = 0x4101ull,
    CLIENT_UD_SOCK_SEND = 0x4102ull,
    CLIENT_UD_WAKE_READ = 0x4103ull,
    CLIENT_UD_CANCEL    = 0x4104ull,
};

static int ensure_buf(uint8_t **buf, size_t *cap, size_t need) {
    if (need == 0u) return 0;
    if (*cap >= need && *buf != nullptr) return 0;
    size_t ncap = (need + 4095u) & ~((size_t)4095u);
    uint8_t *nb = realloc(*buf, ncap);
    if (nb == nullptr) return -ENOMEM;
    *buf = nb;
    *cap = ncap;
    return 0;
}

static void wake_io_thread(SimNetClient *c);
static int  enqueue_tx(SimNetClient *c, SimNetMsgType type, uint32_t flags,
                       const void *data, uint32_t len);

static void record_error(SimNetClient *c, const char *msg) {
    mtx_lock(&c->rx_mtx);
    c->stats.has_error = true;
    c->stats.connected = false;
    snprintf(c->stats.last_error, sizeof(c->stats.last_error), "%s", msg != nullptr ? msg : "error");
    mtx_unlock(&c->rx_mtx);
}

static void handle_rx_packet(SimNetClient *c, const SimNetHdr *hdr, const uint8_t *payload) {
    if (hdr->msg_type == SIM_MSG_INIT_SCENE) {
        if (hdr->payload_len < sizeof(SimNetSceneHdr)) {
            record_error(c, "truncated INIT_SCENE");
            return;
        }
        SimNetSceneHdr sh = {0};
        memcpy(&sh, payload, sizeof(sh));
        if (sizeof(sh) + sh.static_bytes != hdr->payload_len) {
            record_error(c, "INIT_SCENE static_bytes mismatch");
            return;
        }
        mtx_lock(&c->rx_mtx);
        if (ensure_buf(&c->scene.static_data, &c->scene.static_cap, sh.static_bytes) == 0) {
            c->scene.hdr = sh;
            if (sh.static_bytes > 0u) {
                memcpy(c->scene.static_data, payload + sizeof(sh), sh.static_bytes);
            }
            c->scene.valid = true;
            c->stats.scene_gen = sh.scene_gen;
            atomic_fetch_add_explicit(&c->scene_seq, 1u, memory_order_release);
        }
        mtx_unlock(&c->rx_mtx);
        c->prev_wire_len  = 0u;
        c->prev_scene_gen = sh.scene_gen;
        return;
    }

    if (hdr->msg_type == SIM_MSG_FRAME_STATE) {
        if (hdr->payload_len < sizeof(SimNetFrameHdr)) return;
        SimNetFrameHdr fh = {0};
        memcpy(&fh, payload, sizeof(fh));
        size_t need = sizeof(fh) + (size_t)fh.telem_bytes + (size_t)fh.packed_bytes;
        if (need != hdr->payload_len || fh.raw_wire_bytes > k_sim_net_max_payload) {
            record_error(c, "malformed FRAME_STATE sizes");
            return;
        }

        const uint8_t *telem_ptr  = payload + sizeof(fh);
        const uint8_t *packed_ptr = telem_ptr + fh.telem_bytes;

        uint32_t write_idx = 1u - c->latest_idx;
        SimClientFrame *dst = (write_idx == 0u) ? &c->frame_a : &c->frame_b;

        if (ensure_buf(&dst->telem_data, &dst->telem_cap, fh.telem_bytes) != 0 ||
            ensure_buf(&dst->wire_data, &dst->wire_cap, fh.raw_wire_bytes) != 0 ||
            ensure_buf(&c->prev_wire, &c->prev_wire_cap, fh.raw_wire_bytes) != 0) {
            record_error(c, "OOM decoding FRAME_STATE");
            return;
        }

        if (fh.raw_wire_bytes > 0u) {
            bool     is_planar = (fh.wire_flags & SIM_WIRE_FLAG_PLANAR) != 0u;
            bool     is_delta  = (fh.wire_flags & SIM_WIRE_FLAG_DELTA) != 0u;
            uint32_t stride    = (fh.wire_flags & SIM_WIRE_STRIDE_MASK) >> SIM_WIRE_STRIDE_SHIFT;

            if (is_delta && (c->prev_scene_gen != fh.scene_gen || c->prev_wire_len != fh.raw_wire_bytes)) {
                return;
            }

            uint8_t *dec_target = dst->wire_data;
            if (is_planar) {
                if (ensure_buf(&c->lz_tmp, &c->lz_tmp_cap, fh.raw_wire_bytes) != 0) {
                    record_error(c, "OOM planar decode");
                    return;
                }
                dec_target = c->lz_tmp;
            }

            if ((fh.wire_flags & SIM_WIRE_FLAG_LZ) != 0u) {
                size_t dec_len = 0u;
                if (sim_lz_decompress(packed_ptr, fh.packed_bytes,
                                      dec_target, fh.raw_wire_bytes, &dec_len) != 0 ||
                    dec_len != fh.raw_wire_bytes) {
                    record_error(c, "LZ decompress failed on FRAME_STATE");
                    return;
                }
            } else {
                if (fh.packed_bytes != fh.raw_wire_bytes) {
                    record_error(c, "raw wire size mismatch");
                    return;
                }
                memcpy(dec_target, packed_ptr, fh.raw_wire_bytes);
            }

            if (is_planar) {
                sim_planar_decode(dst->wire_data, dec_target,
                                  is_delta ? c->prev_wire : nullptr,
                                  fh.raw_wire_bytes, stride);
            } else if (is_delta) {
                sim_xor_delta(dst->wire_data, dst->wire_data, c->prev_wire, fh.raw_wire_bytes);
            }

            memcpy(c->prev_wire, dst->wire_data, fh.raw_wire_bytes);
            c->prev_wire_len  = fh.raw_wire_bytes;
            c->prev_scene_gen = fh.scene_gen;
        }

        if (fh.telem_bytes > 0u) {
            memcpy(dst->telem_data, telem_ptr, fh.telem_bytes);
        }
        dst->hdr        = fh;
        dst->rx_mono_ns = uring_net_now_ns();
        dst->valid      = true;

        mtx_lock(&c->rx_mtx);
        c->latest_idx = write_idx;
        c->stats.latest_tick        = fh.tick;
        c->stats.scene_gen          = fh.scene_gen;
        c->stats.frames_rx++;
        c->stats.total_wire_bytes  += (uint64_t)hdr->payload_len + sizeof(SimNetHdr);
        c->stats.total_raw_bytes   += (uint64_t)fh.raw_wire_bytes + (uint64_t)fh.telem_bytes;
        c->stats.last_server_gpu_ms = fh.server_gpu_ms;
        c->stats.server_vram_mb     = fh.server_vram_mb;
        if (fh.packed_bytes > 0u) {
            c->stats.last_compression_ratio = (float)fh.raw_wire_bytes / (float)fh.packed_bytes;
        }
        atomic_fetch_add_explicit(&c->frame_seq, 1u, memory_order_release);
        mtx_unlock(&c->rx_mtx);

        SimNetAck ack = { .ack_tick = fh.tick, .scene_gen = fh.scene_gen };
        (void)enqueue_tx(c, SIM_MSG_ACK, 0u, &ack, (uint32_t)sizeof(ack));
        return;
    }

    if (hdr->msg_type == SIM_MSG_PONG && hdr->payload_len == sizeof(SimNetPing)) {
        SimNetPing p = {0};
        memcpy(&p, payload, sizeof(p));
        uint64_t now = uring_net_now_ns();
        if (now >= p.client_ns) {
            float rtt = (float)(now - p.client_ns) * 1.0e-6f;
            mtx_lock(&c->rx_mtx);
            c->stats.rtt_ms = rtt;
            mtx_unlock(&c->rx_mtx);
        }
        return;
    }

    if (hdr->msg_type == SIM_MSG_ERROR && hdr->payload_len > 0u) {
        char buf[128];
        size_t n = (hdr->payload_len < sizeof(buf) - 1u) ? hdr->payload_len : (sizeof(buf) - 1u);
        memcpy(buf, payload, n);
        buf[n] = '\0';
        record_error(c, buf);
    }
}

static bool pop_tx_item(SimNetClient *c, SimTxItem *out) {
    bool got = false;
    mtx_lock(&c->tx_mtx);
    if (c->tx_head != c->tx_tail) {
        *out = c->tx_queue[c->tx_head % SIM_CLIENT_TX_QUEUE_CAP];
        c->tx_head++;
        got = true;
    }
    mtx_unlock(&c->tx_mtx);
    return got;
}

static int client_io_thread_main(void *arg) {
    SimNetClient *c = (SimNetClient *)arg;
    UringNet ring = {0};
    if (uring_net_init(&ring, 64u) != 0) {
        record_error(c, "io_uring_setup failed on client");
        return -1;
    }

    int fd = uring_net_connect_tcp(&ring, c->host, c->port, 5000u);
    if (fd < 0) {
        char msg[128];
        snprintf(msg, sizeof(msg), "connect %.48s:%u failed: %.48s",
                 c->host, (unsigned)c->port, strerror(-fd));
        record_error(c, msg);
        uring_net_shutdown(&ring);
        return -1;
    }
    atomic_store_explicit(&c->sock_fd, fd, memory_order_release);

    if (sim_net_send_msg(&ring, fd, SIM_MSG_HELLO, ++c->tx_seq, 0u,
                         &c->init_cfg, sizeof(c->init_cfg), 5000u) != 0) {
        record_error(c, "HELLO send failed");
        (void)close(fd);
        atomic_store_explicit(&c->sock_fd, -1, memory_order_release);
        uring_net_shutdown(&ring);
        return -1;
    }

    atomic_store_explicit(&c->connected, true, memory_order_release);
    mtx_lock(&c->rx_mtx);
    c->stats.connected = true;
    mtx_unlock(&c->rx_mtx);

    uint8_t   rx_hdr_buf[sizeof(SimNetHdr)];
    SimNetHdr cur_hdr = {0};
    uint8_t  *rx_payload = nullptr;
    size_t    rx_payload_cap = 0u;
    bool      rx_reading_payload = false;
    size_t    rx_off = 0u;
    size_t    rx_target = sizeof(SimNetHdr);

    uint8_t  tx_buf[sizeof(SimNetHdr) + 128u];
    size_t   tx_len = 0u;
    size_t   tx_off = 0u;
    bool     tx_inflight = false;

    uint64_t wake_val = 0u;
    c->last_rx_seq = 0u;

    (void)uring_net_prep_recv(&ring, fd, rx_hdr_buf, (uint32_t)rx_target, 0, CLIENT_UD_SOCK_RECV);
    if (c->wake_efd >= 0) {
        (void)uring_net_prep_read(&ring, c->wake_efd, &wake_val, sizeof(wake_val), CLIENT_UD_WAKE_READ);
    }

    bool alive = true;
    while (alive && !atomic_load_explicit(&c->stop_req, memory_order_acquire)) {
        if (!tx_inflight) {
            SimTxItem item = {0};
            if (pop_tx_item(c, &item)) {
                SimNetHdr th = {
                    .magic       = k_sim_net_magic,
                    .version     = k_sim_net_version,
                    .msg_type    = (uint16_t)item.type,
                    .seq         = ++c->tx_seq,
                    .payload_len = item.len,
                    .checksum    = 0ull,
                    .flags       = item.flags,
                    .reserved    = 0u,
                };
                th.checksum = sim_net_packet_checksum(&th, (item.len > 0u) ? item.data : nullptr, item.len);
                memcpy(tx_buf, &th, sizeof(th));
                if (item.len > 0u) {
                    memcpy(tx_buf + sizeof(th), item.data, item.len);
                }
                tx_len = sizeof(th) + item.len;
                tx_off = 0u;
                if (uring_net_prep_send(&ring, fd, tx_buf, (uint32_t)tx_len, 0, CLIENT_UD_SOCK_SEND) == 0) {
                    tx_inflight = true;
                }
            }
        }

        struct io_uring_cqe cqe = {0};
        int wrc = uring_net_wait_cqe(&ring, &cqe);
        if (wrc < 0) {
            if (wrc == -EINTR) continue;
            break;
        }

        if (cqe.user_data == CLIENT_UD_WAKE_READ) {
            if (atomic_load_explicit(&c->stop_req, memory_order_acquire)) {
                break;
            }
            if (c->wake_efd >= 0) {
                (void)uring_net_prep_read(&ring, c->wake_efd, &wake_val, sizeof(wake_val), CLIENT_UD_WAKE_READ);
            }
            continue;
        }

        if (cqe.user_data == CLIENT_UD_SOCK_SEND) {
            tx_inflight = false;
            if (cqe.res <= 0) {
                if (cqe.res == -EINTR || cqe.res == -EAGAIN) {
                    if (uring_net_prep_send(&ring, fd, tx_buf + tx_off, (uint32_t)(tx_len - tx_off),
                                            0, CLIENT_UD_SOCK_SEND) == 0) {
                        tx_inflight = true;
                    }
                    continue;
                }
                record_error(c, "server connection closed during send");
                alive = false;
                break;
            }
            tx_off += (size_t)cqe.res;
            if (tx_off < tx_len) {
                if (uring_net_prep_send(&ring, fd, tx_buf + tx_off, (uint32_t)(tx_len - tx_off),
                                        0, CLIENT_UD_SOCK_SEND) == 0) {
                    tx_inflight = true;
                }
            }
            continue;
        }

        if (cqe.user_data == CLIENT_UD_SOCK_RECV) {
            if (cqe.res <= 0) {
                if (cqe.res == -EINTR || cqe.res == -EAGAIN) {
                    uint8_t *dst = rx_reading_payload ? (rx_payload + rx_off) : (rx_hdr_buf + rx_off);
                    (void)uring_net_prep_recv(&ring, fd, dst, (uint32_t)(rx_target - rx_off),
                                              0, CLIENT_UD_SOCK_RECV);
                    continue;
                }
                if (!atomic_load_explicit(&c->stop_req, memory_order_acquire)) {
                    record_error(c, "server disconnected");
                }
                alive = false;
                break;
            }

            rx_off += (size_t)cqe.res;
            if (rx_off == rx_target) {
                if (!rx_reading_payload) {
                    memcpy(&cur_hdr, rx_hdr_buf, sizeof(cur_hdr));
                    if (sim_net_validate_hdr(&cur_hdr) != 0) {
                        record_error(c, "invalid SIM1 packet header");
                        alive = false;
                        break;
                    }
                    // Verify monotonic packet sequence numbers (detects corrupted/replayed streams)
                    if (cur_hdr.seq != 0u && c->last_rx_seq != 0u &&
                        (int32_t)(cur_hdr.seq - c->last_rx_seq) <= 0) {
                        record_error(c, "non-monotonic SIM1 sequence number");
                        alive = false;
                        break;
                    }
                    c->last_rx_seq = cur_hdr.seq;

                    if (cur_hdr.payload_len == 0u) {
                        uint64_t calc = sim_net_packet_checksum(&cur_hdr, nullptr, 0u);
                        if (calc != cur_hdr.checksum) {
                            record_error(c, "CRC32C checksum mismatch on empty packet");
                            alive = false;
                            break;
                        }
                        handle_rx_packet(c, &cur_hdr, nullptr);
                        rx_off = 0u;
                        rx_target = sizeof(SimNetHdr);
                    } else {
                        if (ensure_buf(&rx_payload, &rx_payload_cap, cur_hdr.payload_len) != 0) {
                            record_error(c, "OOM for packet payload");
                            alive = false;
                            break;
                        }
                        rx_reading_payload = true;
                        rx_off    = 0u;
                        rx_target = cur_hdr.payload_len;
                    }
                } else {
                    uint64_t calc = sim_net_packet_checksum(&cur_hdr, rx_payload, cur_hdr.payload_len);
                    if (calc != cur_hdr.checksum) {
                        record_error(c, "CRC32C checksum mismatch on packet");
                        alive = false;
                        break;
                    }
                    handle_rx_packet(c, &cur_hdr, rx_payload);
                    rx_reading_payload = false;
                    rx_off    = 0u;
                    rx_target = sizeof(SimNetHdr);
                }
            }

            uint8_t *dst = rx_reading_payload ? (rx_payload + rx_off) : (rx_hdr_buf + rx_off);
            size_t rem = rx_target - rx_off;
            uint32_t chunk = (rem > (2u * 1024u * 1024u)) ? (2u * 1024u * 1024u) : (uint32_t)rem;
            (void)uring_net_prep_recv(&ring, fd, dst, chunk, 0, CLIENT_UD_SOCK_RECV);
        }
    }

    // Cancel all in-kernel SQEs synchronously and destroy the ring BEFORE freeing rx_payload (zero kernel UAF!)
    (void)uring_net_sync_cancel(&ring, -1, 0u, true);
    uring_net_shutdown(&ring);

    free(rx_payload);
    atomic_store_explicit(&c->connected, false, memory_order_release);
    mtx_lock(&c->rx_mtx);
    c->stats.connected = false;
    mtx_unlock(&c->rx_mtx);

    (void)shutdown(fd, SHUT_RDWR);
    (void)close(fd);
    atomic_store_explicit(&c->sock_fd, -1, memory_order_release);
    return 0;
}

static void wake_io_thread(SimNetClient *c) {
    if (c->wake_efd >= 0) {
        uint64_t one = 1ull;
        ssize_t n = write(c->wake_efd, &one, sizeof(one));
        (void)n;
    }
}

static int enqueue_tx(SimNetClient *c, SimNetMsgType type, uint32_t flags,
                      const void *data, uint32_t len) {
    if (c == nullptr || len > 128u) return -EINVAL;
    mtx_lock(&c->tx_mtx);
    if (type == SIM_MSG_ACK && c->tx_tail > c->tx_head) {
        for (uint32_t q = c->tx_head; q < c->tx_tail; ++q) {
            SimTxItem *ex = &c->tx_queue[q % SIM_CLIENT_TX_QUEUE_CAP];
            if (ex->type == SIM_MSG_ACK && len <= sizeof(ex->data)) {
                ex->len = len;
                if (len > 0u && data != nullptr) memcpy(ex->data, data, len);
                mtx_unlock(&c->tx_mtx);
                return 0;
            }
        }
    }
    if (c->tx_tail - c->tx_head >= SIM_CLIENT_TX_QUEUE_CAP) {
        c->tx_head++;
    }
    SimTxItem *slot = &c->tx_queue[c->tx_tail % SIM_CLIENT_TX_QUEUE_CAP];
    slot->type  = type;
    slot->flags = flags;
    slot->len   = len;
    if (len > 0u && data != nullptr) {
        memcpy(slot->data, data, len);
    }
    c->tx_tail++;
    mtx_unlock(&c->tx_mtx);
    wake_io_thread(c);
    return 0;
}

int sim_client_start(SimNetClient *c, const char *host, uint16_t port,
                     const SimNetConfig *init_cfg) {
    if (c == nullptr || host == nullptr || host[0] == '\0' || port == 0u || init_cfg == nullptr) {
        return -EINVAL;
    }
    *c = (SimNetClient){ .wake_efd = -1 };
    atomic_init(&c->sock_fd, -1);
    snprintf(c->host, sizeof(c->host), "%s", host);
    c->port     = port;
    c->init_cfg = *init_cfg;

    if (mtx_init(&c->tx_mtx, mtx_plain) != thrd_success) return -1;
    if (mtx_init(&c->rx_mtx, mtx_plain) != thrd_success) {
        mtx_destroy(&c->tx_mtx);
        return -1;
    }

    c->wake_efd = eventfd(0u, EFD_CLOEXEC | EFD_NONBLOCK);
    if (c->wake_efd < 0) {
        mtx_destroy(&c->rx_mtx);
        mtx_destroy(&c->tx_mtx);
        return -errno;
    }

    atomic_init(&c->stop_req, false);
    atomic_init(&c->connected, false);
    atomic_init(&c->frame_seq, 0u);
    atomic_init(&c->scene_seq, 0u);

    if (thrd_create(&c->io_thread, client_io_thread_main, c) != thrd_success) {
        (void)close(c->wake_efd);
        c->wake_efd = -1;
        mtx_destroy(&c->rx_mtx);
        mtx_destroy(&c->tx_mtx);
        return -1;
    }
    c->thread_started = true;
    return 0;
}

void sim_client_stop(SimNetClient *c) {
    if (c == nullptr) return;
    atomic_store_explicit(&c->stop_req, true, memory_order_release);
    wake_io_thread(c);
    if (c->thread_started) {
        int res = 0;
        (void)thrd_join(c->io_thread, &res);
        c->thread_started = false;
    }
    if (c->wake_efd >= 0) {
        (void)close(c->wake_efd);
        c->wake_efd = -1;
    }
    free(c->scene.static_data);
    free(c->frame_a.telem_data);
    free(c->frame_a.wire_data);
    free(c->frame_b.telem_data);
    free(c->frame_b.wire_data);
    free(c->prev_wire);
    free(c->lz_tmp);
    mtx_destroy(&c->rx_mtx);
    mtx_destroy(&c->tx_mtx);
    *c = (SimNetClient){ .wake_efd = -1 };
    atomic_init(&c->sock_fd, -1);
}

int sim_client_send_config(SimNetClient *c, const SimNetConfig *cfg) {
    return enqueue_tx(c, SIM_MSG_SET_CONFIG, 0u, cfg, (uint32_t)sizeof(*cfg));
}

int sim_client_send_slice(SimNetClient *c, const SimNetSlice *slice) {
    return enqueue_tx(c, SIM_MSG_SET_SLICE, 0u, slice, (uint32_t)sizeof(*slice));
}

int sim_client_send_control(SimNetClient *c, SimNetCtrlOp op, uint32_t arg0) {
    SimNetControl ctrl = { .op = (uint32_t)op, .arg0 = arg0 };
    return enqueue_tx(c, SIM_MSG_CONTROL, 0u, &ctrl, (uint32_t)sizeof(ctrl));
}

int sim_client_send_ping(SimNetClient *c) {
    SimNetPing p = { .client_ns = uring_net_now_ns(), .server_ns = 0u };
    return enqueue_tx(c, SIM_MSG_PING, 0u, &p, (uint32_t)sizeof(p));
}

int sim_client_admin_rpc(const char *host, uint16_t port,
                         const SimNetAdminReq *req,
                         SimNetAdminResp *out_resp,
                         SimNetClientInfo *out_clients,
                         uint32_t max_clients,
                         uint32_t timeout_ms) {
    if (host == nullptr || host[0] == '\0' || port == 0u || req == nullptr || out_resp == nullptr) {
        return -EINVAL;
    }
    if (timeout_ms == 0u) timeout_ms = 5000u;

    UringNet ring = {0};
    int rc = uring_net_init(&ring, 16u);
    if (rc != 0) return rc;

    int fd = uring_net_connect_tcp(&ring, host, port, timeout_ms);
    if (fd < 0) {
        uring_net_shutdown(&ring);
        return fd;
    }

    rc = sim_net_send_msg(&ring, fd, SIM_MSG_ADMIN_REQ, 1u, 0u,
                          req, (uint32_t)sizeof(*req), timeout_ms);
    SimNetHdr hdr = {0};
    uint8_t *buf = nullptr;
    size_t   cap = 0u;
    if (rc == 0) {
        rc = sim_net_recv_msg(&ring, fd, &hdr, &buf, &cap, timeout_ms);
    }
    if (rc == 0) {
        if (hdr.msg_type != SIM_MSG_ADMIN_RESP || hdr.payload_len < sizeof(SimNetAdminResp)) {
            rc = -EPROTO;
        } else {
            memcpy(out_resp, buf, sizeof(*out_resp));
            uint32_t ncli = out_resp->client_info_count;
            size_t avail = (hdr.payload_len - sizeof(SimNetAdminResp)) / sizeof(SimNetClientInfo);
            if (ncli > avail) ncli = (uint32_t)avail;
            if (out_clients != nullptr && max_clients > 0u && ncli > 0u) {
                uint32_t copy_n = (ncli < max_clients) ? ncli : max_clients;
                memcpy(out_clients, buf + sizeof(SimNetAdminResp),
                       (size_t)copy_n * sizeof(SimNetClientInfo));
            }
        }
    }

    free(buf);
    (void)shutdown(fd, SHUT_RDWR);
    (void)close(fd);
    uring_net_shutdown(&ring);
    return rc;
}

static void sleep_ms_tiny(uint32_t ms) {
    struct timespec ts = {
        .tv_sec  = (time_t)(ms / 1000u),
        .tv_nsec = (long)(ms % 1000u) * 1000000L,
    };
    (void)nanosleep(&ts, nullptr);
}

bool sim_client_wait_scene(SimNetClient *c, uint32_t timeout_ms) {
    if (c == nullptr) return false;
    uint64_t deadline = uring_net_now_ns() + (uint64_t)timeout_ms * 1000000ull;
    while (uring_net_now_ns() < deadline) {
        if (atomic_load_explicit(&c->scene_seq, memory_order_acquire) > 0u) return true;
        SimNetStats st = {0};
        sim_client_get_stats(c, &st);
        if (st.has_error) return false;
        sleep_ms_tiny(2u);
    }
    return atomic_load_explicit(&c->scene_seq, memory_order_acquire) > 0u;
}

bool sim_client_wait_frame(SimNetClient *c, uint32_t min_frame_seq, uint32_t timeout_ms) {
    if (c == nullptr) return false;
    uint64_t deadline = uring_net_now_ns() + (uint64_t)timeout_ms * 1000000ull;
    while (uring_net_now_ns() < deadline) {
        if (atomic_load_explicit(&c->frame_seq, memory_order_acquire) >= min_frame_seq) return true;
        SimNetStats st = {0};
        sim_client_get_stats(c, &st);
        if (st.has_error) return false;
        sleep_ms_tiny(2u);
    }
    return atomic_load_explicit(&c->frame_seq, memory_order_acquire) >= min_frame_seq;
}

bool sim_client_copy_scene(SimNetClient *c, uint32_t *io_scene_seq,
                           SimNetSceneHdr *out_hdr,
                           uint8_t **io_static_buf, size_t *io_static_cap) {
    if (c == nullptr || io_scene_seq == nullptr || out_hdr == nullptr) return false;
    uint32_t cur = atomic_load_explicit(&c->scene_seq, memory_order_acquire);
    if (cur == 0u || cur == *io_scene_seq) return false;

    bool ok = false;
    mtx_lock(&c->rx_mtx);
    if (c->scene.valid) {
        *out_hdr = c->scene.hdr;
        if (io_static_buf != nullptr && io_static_cap != nullptr && c->scene.hdr.static_bytes > 0u) {
            if (ensure_buf(io_static_buf, io_static_cap, c->scene.hdr.static_bytes) == 0) {
                memcpy(*io_static_buf, c->scene.static_data, c->scene.hdr.static_bytes);
                ok = true;
            }
        } else {
            ok = true;
        }
        if (ok) *io_scene_seq = cur;
    }
    mtx_unlock(&c->rx_mtx);
    return ok;
}

bool sim_client_copy_frame(SimNetClient *c, uint32_t *io_frame_seq,
                           SimNetFrameHdr *out_hdr,
                           uint8_t **io_telem_buf, size_t *io_telem_cap,
                           uint8_t **io_wire_buf, size_t *io_wire_cap) {
    if (c == nullptr || io_frame_seq == nullptr || out_hdr == nullptr) return false;
    uint32_t cur = atomic_load_explicit(&c->frame_seq, memory_order_acquire);
    if (cur == 0u || cur == *io_frame_seq) return false;

    bool ok = false;
    mtx_lock(&c->rx_mtx);
    const SimClientFrame *src = (c->latest_idx == 0u) ? &c->frame_a : &c->frame_b;
    if (src->valid) {
        *out_hdr = src->hdr;
        bool t_ok = true;
        bool w_ok = true;
        if (io_telem_buf != nullptr && io_telem_cap != nullptr && src->hdr.telem_bytes > 0u) {
            t_ok = (ensure_buf(io_telem_buf, io_telem_cap, src->hdr.telem_bytes) == 0);
            if (t_ok) memcpy(*io_telem_buf, src->telem_data, src->hdr.telem_bytes);
        }
        if (io_wire_buf != nullptr && io_wire_cap != nullptr && src->hdr.raw_wire_bytes > 0u) {
            w_ok = (ensure_buf(io_wire_buf, io_wire_cap, src->hdr.raw_wire_bytes) == 0);
            if (w_ok) memcpy(*io_wire_buf, src->wire_data, src->hdr.raw_wire_bytes);
        }
        if (t_ok && w_ok) {
            *io_frame_seq = cur;
            ok = true;
        }
    }
    mtx_unlock(&c->rx_mtx);
    return ok;
}

void sim_client_get_stats(SimNetClient *c, SimNetStats *out_stats) {
    if (c == nullptr || out_stats == nullptr) return;
    mtx_lock(&c->rx_mtx);
    *out_stats = c->stats;
    mtx_unlock(&c->rx_mtx);
}

// ============================================================================
// 4-Slot Timeline-Guarded Vulkan Staging Upload Ring (Zero SyncVal Hazards)
// ============================================================================

int sim_upload_ring_init(VulkanContext *vk, SimGpuUploadRing *r, VkDeviceSize slot_bytes) {
    if (vk == nullptr || r == nullptr || slot_bytes == 0u) return -EINVAL;
    *r = (SimGpuUploadRing){ .vk = vk, .slot_bytes = slot_bytes };
    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    for (uint32_t i = 0u; i < SIM_UPLOAD_RING_SLOTS; ++i) {
        if (da_buffer_create(vk, slot_bytes, usage, true, &r->slots[i]) != 0 ||
            r->slots[i].map == nullptr) {
            sim_upload_ring_shutdown(r);
            return -1;
        }
    }
    r->ready = true;
    return 0;
}

void sim_upload_ring_shutdown(SimGpuUploadRing *r) {
    if (r == nullptr) return;
    if (r->vk != nullptr) {
        for (uint32_t i = 0u; i < SIM_UPLOAD_RING_SLOTS; ++i) {
            da_buffer_destroy(r->vk, &r->slots[i]);
        }
    }
    *r = (SimGpuUploadRing){0};
}

void *sim_upload_ring_claim(SimGpuUploadRing *r, VkSemaphore acquire,
                            uint64_t signal_point, uint32_t *out_slot) {
    if (r == nullptr || !r->ready || out_slot == nullptr) return nullptr;
    uint32_t slot = r->cursor % SIM_UPLOAD_RING_SLOTS;
    if (acquire != VK_NULL_HANDLE && r->retire_points[slot] != 0ull &&
        !vulkan_timeline_retired(r->vk, acquire, r->retire_points[slot])) {
        return nullptr;
    }
    r->retire_points[slot] = signal_point;
    r->cursor++;
    *out_slot = slot;
    return r->slots[slot].map;
}

void sim_upload_ring_abort_slot(SimGpuUploadRing *r, uint32_t slot) {
    if (r == nullptr || !r->ready || slot >= SIM_UPLOAD_RING_SLOTS) return;
    r->retire_points[slot] = 0ull;
}

void sim_upload_ring_copy(const SimGpuUploadRing *r, uint32_t slot,
                          VkCommandBuffer cmd, VkDeviceSize src_off,
                          const DaBuffer *dst_buf, VkDeviceSize dst_off,
                          VkDeviceSize bytes) {
    if (r == nullptr || !r->ready || slot >= SIM_UPLOAD_RING_SLOTS || dst_buf == nullptr || bytes == 0u) {
        return;
    }
    VkMemoryBarrier2 pre = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_HOST_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                         VK_ACCESS_2_HOST_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_COPY_BIT,
        .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT |
                         VK_ACCESS_2_TRANSFER_WRITE_BIT,
    };
    VkDependencyInfo dep = {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1u,
        .pMemoryBarriers    = &pre,
    };
    vkCmdPipelineBarrier2(cmd, &dep);

    VkBufferCopy reg = {
        .srcOffset = r->slots[slot].offset + src_off,
        .dstOffset = dst_buf->offset + dst_off,
        .size      = bytes,
    };
    vkCmdCopyBuffer(cmd, r->slots[slot].buffer, dst_buf->buffer, 1u, &reg);
}

void sim_upload_ring_barrier_to_draw(VkCommandBuffer cmd) {
    VkMemoryBarrier2 post = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = VK_PIPELINE_STAGE_2_COPY_BIT,
        .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask  = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
    };
    VkDependencyInfo dep = {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1u,
        .pMemoryBarriers    = &post,
    };
    vkCmdPipelineBarrier2(cmd, &dep);
}
