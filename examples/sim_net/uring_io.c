#include "sim_net/uring_io.h"
#include "gold/gold_cpu.h"
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

static long sys_io_uring_setup(uint32_t entries, struct io_uring_params *p) {
    long rc = syscall(__NR_io_uring_setup, (long)entries, (long)p);
    return (rc < 0) ? -errno : rc;
}

static long sys_io_uring_enter(int fd, uint32_t to_submit, uint32_t min_complete, uint32_t flags) {
    long rc = syscall(__NR_io_uring_enter, (long)fd, (long)to_submit,
                      (long)min_complete, (long)flags, (long)0, (long)0);
    return (rc < 0) ? -errno : rc;
}

static long sys_io_uring_register(int fd, uint32_t opcode, void *arg, uint32_t nr_args) {
    long rc = syscall(__NR_io_uring_register, (long)fd, (long)opcode,
                      (long)(uintptr_t)arg, (long)nr_args);
    return (rc < 0) ? -errno : rc;
}

static inline uint32_t load_acq_u32(const uint32_t *p) {
    return atomic_load_explicit((const _Atomic uint32_t *)p, memory_order_acquire);
}

static inline void store_rel_u32(uint32_t *p, uint32_t v) {
    atomic_store_explicit((_Atomic uint32_t *)p, v, memory_order_release);
}

static inline void store_rel_u16(uint16_t *p, uint16_t v) {
    atomic_store_explicit((_Atomic uint16_t *)p, v, memory_order_release);
}

uint64_t uring_net_now_ns(void) {
    struct timespec ts = {0};
    (void)clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void sleep_us_raw(uint32_t us) {
    struct timespec ts = {
        .tv_sec  = (time_t)(us / 1000000u),
        .tv_nsec = (long)(us % 1000000u) * 1000L,
    };
    (void)nanosleep(&ts, nullptr);
}

static void set_sock_timeo_ms(int fd, int optname, uint32_t ms) {
    struct timeval tv = {
        .tv_sec  = (time_t)(ms / 1000u),
        .tv_usec = (suseconds_t)(ms % 1000u) * 1000L,
    };
    (void)setsockopt(fd, SOL_SOCKET, optname, &tv, sizeof(tv));
}

static uint32_t next_pow2_u32(uint32_t v) {
    if (v < 16u) return 16u;
    if (v > 4096u) return 4096u;
    v--;
    v |= v >> 1u;
    v |= v >> 2u;
    v |= v >> 4u;
    v |= v >> 8u;
    v |= v >> 16u;
    return v + 1u;
}

int uring_net_init(UringNet *u, uint32_t sq_entries) {
    if (u == nullptr) return -EINVAL;
    *u = (UringNet){ .fd = -1 };

    const char *force_fb = getenv("SIM_NET_FORCE_RAW_SOCK");
    bool skip_uring = (force_fb != nullptr && strcmp(force_fb, "1") == 0);

    uint32_t entries = next_pow2_u32(sq_entries);
    uint32_t want_cq = entries * 4u;
    if (want_cq > 16384u) want_cq = 16384u;

    // Progressive Linux 7.4 -> 6.6 -> 6.1 -> 5.6 setup flag ladder
    static const uint32_t k_flag_ladder[] = {
        IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN |
            IORING_SETUP_TASKRUN_FLAG | IORING_SETUP_NO_SQARRAY |
            IORING_SETUP_SUBMIT_ALL | IORING_SETUP_CQSIZE | IORING_SETUP_CLAMP,
        IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN |
            IORING_SETUP_TASKRUN_FLAG | IORING_SETUP_SUBMIT_ALL |
            IORING_SETUP_CQSIZE | IORING_SETUP_CLAMP,
        IORING_SETUP_SUBMIT_ALL | IORING_SETUP_CQSIZE | IORING_SETUP_CLAMP,
        0u,
    };

    struct io_uring_params p = {0};
    long fd = -EPERM;
    if (!skip_uring) {
        for (size_t k = 0u; k < sizeof(k_flag_ladder) / sizeof(k_flag_ladder[0]); ++k) {
            memset(&p, 0, sizeof(p));
            p.flags = k_flag_ladder[k];
            if ((p.flags & IORING_SETUP_CQSIZE) != 0u) {
                p.cq_entries = want_cq;
            }
            fd = sys_io_uring_setup(entries, &p);
            if (fd >= 0) break;
            if (fd == -EPERM || fd == -ENOSYS) break;
        }
    }

    if (fd < 0) {
        if (fd == -EPERM || fd == -ENOSYS) {
            // Container seccomp blocked io_uring_setup: raw non-blocking/timed socket fallback (0 poll/epoll!)
            u->fallback_raw_sock = true;
            u->ready             = true;
            return 0;
        }
        fprintf(stderr, "[SimNet] io_uring_setup(%u) failed: %s\n", entries, strerror((int)-fd));
        return (int)fd;
    }

    u->fd            = (int)fd;
    u->features      = p.features;
    u->setup_flags   = p.flags;
    u->sq_entries    = p.sq_entries;
    u->cq_entries    = p.cq_entries;
    u->no_sqarray    = (p.flags & IORING_SETUP_NO_SQARRAY) != 0u;
    u->defer_taskrun = (p.flags & IORING_SETUP_DEFER_TASKRUN) != 0u;
    u->taskrun_flag  = (p.flags & IORING_SETUP_TASKRUN_FLAG) != 0u;

    size_t sq_sz = u->no_sqarray
        ? (size_t)p.sq_off.array
        : ((size_t)p.sq_off.array + (size_t)p.sq_entries * sizeof(uint32_t));
    size_t cq_sz = (size_t)p.cq_off.cqes + (size_t)p.cq_entries * sizeof(struct io_uring_cqe);
    u->single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0u;
    if (u->single_mmap && cq_sz > sq_sz) {
        sq_sz = cq_sz;
    }

    void *sq_ptr = mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_POPULATE, u->fd, IORING_OFF_SQ_RING);
    if (sq_ptr == MAP_FAILED) {
        int err = -errno;
        uring_net_shutdown(u);
        return err;
    }
    u->sq_ptr     = sq_ptr;
    u->sq_map_len = sq_sz;

    if (u->single_mmap) {
        u->cq_ptr     = sq_ptr;
        u->cq_map_len = sq_sz;
    } else {
        void *cq_ptr = mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE,
                            MAP_SHARED | MAP_POPULATE, u->fd, IORING_OFF_CQ_RING);
        if (cq_ptr == MAP_FAILED) {
            int err = -errno;
            uring_net_shutdown(u);
            return err;
        }
        u->cq_ptr     = cq_ptr;
        u->cq_map_len = cq_sz;
    }

    size_t sqes_sz = (size_t)p.sq_entries * sizeof(struct io_uring_sqe);
    void *sqes = mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE,
                      MAP_SHARED | MAP_POPULATE, u->fd, IORING_OFF_SQES);
    if (sqes == MAP_FAILED) {
        int err = -errno;
        uring_net_shutdown(u);
        return err;
    }
    u->sqes         = (struct io_uring_sqe *)sqes;
    u->sqes_map_len = sqes_sz;

    uint8_t *sb = (uint8_t *)u->sq_ptr;
    uint8_t *cb = (uint8_t *)u->cq_ptr;
    u->sq_head  = (uint32_t *)(sb + p.sq_off.head);
    u->sq_tail  = (uint32_t *)(sb + p.sq_off.tail);
    u->sq_mask  = (uint32_t *)(sb + p.sq_off.ring_mask);
    u->sq_flags = (uint32_t *)(sb + p.sq_off.flags);
    u->sq_array = u->no_sqarray ? nullptr : (uint32_t *)(sb + p.sq_off.array);

    u->cq_head  = (uint32_t *)(cb + p.cq_off.head);
    u->cq_tail  = (uint32_t *)(cb + p.cq_off.tail);
    u->cq_mask  = (uint32_t *)(cb + p.cq_off.ring_mask);
    u->cqes     = (struct io_uring_cqe *)(cb + p.cq_off.cqes);

    u->pending_sq = 0u;
    u->ready      = true;
    return 0;
}

int uring_net_sync_cancel(UringNet *u, int fd, uint64_t ud, bool cancel_all) {
    if (u == nullptr || !u->ready) return -EINVAL;
    if (u->fallback_raw_sock) {
        for (uint32_t i = 0u; i < URING_NET_FB_OPS; ++i) {
            if (!u->fb_ops[i].active) continue;
            if (cancel_all || (fd >= 0 && u->fb_ops[i].fd == fd) ||
                (fd < 0 && u->fb_ops[i].user_data == ud)) {
                u->fb_ops[i].active = false;
            }
        }
        return 0;
    }

    struct io_uring_sync_cancel_reg reg = {
        .timeout = { .tv_sec = 0, .tv_nsec = 250000000LL }, // 250 ms hard bound
    };
    if (cancel_all) {
        reg.flags = IORING_ASYNC_CANCEL_ANY | IORING_ASYNC_CANCEL_ALL;
    } else if (fd >= 0) {
        reg.fd    = fd;
        reg.flags = IORING_ASYNC_CANCEL_FD | IORING_ASYNC_CANCEL_ALL;
    } else {
        reg.addr  = ud;
        reg.flags = IORING_ASYNC_CANCEL_ALL;
    }

    long rc = sys_io_uring_register(u->fd, IORING_REGISTER_SYNC_CANCEL, &reg, 1u);
    if (rc == -ENOENT || rc == -EALREADY) return 0;
    if (rc == -EINVAL || rc == -ENOSYS) {
        // Older kernel fallback: async cancel + flush
        struct io_uring_sqe *sqe = uring_net_get_sqe(u);
        if (sqe != nullptr) {
            sqe->opcode       = IORING_OP_ASYNC_CANCEL;
            sqe->fd           = (fd >= 0) ? fd : -1;
            sqe->addr         = ud;
            sqe->cancel_flags = cancel_all ? (IORING_ASYNC_CANCEL_ANY | IORING_ASYNC_CANCEL_ALL)
                              : (fd >= 0)  ? (IORING_ASYNC_CANCEL_FD  | IORING_ASYNC_CANCEL_ALL)
                                           : IORING_ASYNC_CANCEL_ALL;
            sqe->user_data    = 0xCAFEBABE00000001ull;
            (void)uring_net_submit_and_wait(u, 0u);
        }
        return 0;
    }
    return (int)rc;
}

void uring_net_shutdown(UringNet *u) {
    if (u == nullptr) return;
    if (!u->fallback_raw_sock) {
        if (u->ready && u->fd >= 0) {
            (void)uring_net_sync_cancel(u, -1, 0u, true);
        }
        if (u->sqes != nullptr && u->sqes_map_len > 0u) {
            (void)munmap(u->sqes, u->sqes_map_len);
        }
        if (!u->single_mmap && u->cq_ptr != nullptr && u->cq_map_len > 0u) {
            (void)munmap(u->cq_ptr, u->cq_map_len);
        }
        if (u->sq_ptr != nullptr && u->sq_map_len > 0u) {
            (void)munmap(u->sq_ptr, u->sq_map_len);
        }
        if (u->fd >= 0) {
            (void)close(u->fd);
        }
    }
    *u = (UringNet){ .fd = -1 };
}

int uring_net_pbuf_init(UringNet *u, UringBufRing *br,
                        uint16_t bgid, uint32_t buf_count, uint32_t buf_size) {
    if (u == nullptr || !u->ready || br == nullptr || buf_count < 2u || buf_size < 64u) {
        return -EINVAL;
    }
    *br = (UringBufRing){0};
    if (u->fallback_raw_sock) return -ENOSYS;

    uint32_t cnt = next_pow2_u32(buf_count);
    size_t ring_bytes = (size_t)cnt * sizeof(struct io_uring_buf);
    long pg = sysconf(_SC_PAGESIZE);
    size_t page_sz = (pg > 0) ? (size_t)pg : 4096u;
    ring_bytes = (ring_bytes + page_sz - 1u) & ~(page_sz - 1u);

    void *rmem = mmap(nullptr, ring_bytes, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
    if (rmem == MAP_FAILED) return -errno;

    size_t slab_bytes = (size_t)cnt * (size_t)buf_size;
    uint8_t *slab = aligned_alloc(64u, (slab_bytes + 63u) & ~((size_t)63u));
    if (slab == nullptr) {
        (void)munmap(rmem, ring_bytes);
        return -ENOMEM;
    }

    struct io_uring_buf_reg reg = {
        .ring_addr    = (uint64_t)(uintptr_t)rmem,
        .ring_entries = cnt,
        .bgid         = bgid,
        .flags        = IOU_PBUF_RING_INC,
    };
    bool inc = true;
    long rc = sys_io_uring_register(u->fd, IORING_REGISTER_PBUF_RING, &reg, 1u);
    if (rc < 0) {
        reg.flags = 0u;
        inc = false;
        rc = sys_io_uring_register(u->fd, IORING_REGISTER_PBUF_RING, &reg, 1u);
    }
    if (rc < 0) {
        free(slab);
        (void)munmap(rmem, ring_bytes);
        return (int)rc;
    }

    br->ring        = (struct io_uring_buf_ring *)rmem;
    br->ring_bytes  = ring_bytes;
    br->slab        = slab;
    br->slab_bytes  = slab_bytes;
    br->buf_count   = cnt;
    br->buf_size    = buf_size;
    br->mask        = cnt - 1u;
    br->bgid        = bgid;
    br->incremental = inc;
    br->registered  = true;

    for (uint32_t i = 0u; i < cnt; ++i) {
        struct io_uring_buf *b = &br->ring->bufs[i];
        b->addr = (uint64_t)(uintptr_t)(slab + (size_t)i * buf_size);
        b->len  = buf_size;
        b->bid  = (uint16_t)i;
        b->resv = 0u;
    }
    br->tail = (uint16_t)cnt;
    store_rel_u16(&br->ring->tail, br->tail);
    return 0;
}

void uring_net_pbuf_recycle(UringBufRing *br, uint16_t bid) {
    if (br == nullptr || !br->registered || bid >= br->buf_count) return;
    struct io_uring_buf *b = &br->ring->bufs[br->tail & br->mask];
    b->addr = (uint64_t)(uintptr_t)(br->slab + (size_t)bid * br->buf_size);
    b->len  = br->buf_size;
    b->bid  = bid;
    b->resv = 0u;
    br->tail++;
    store_rel_u16(&br->ring->tail, br->tail);
}

void uring_net_pbuf_shutdown(UringNet *u, UringBufRing *br) {
    if (br == nullptr) return;
    if (br->registered && u != nullptr && u->ready && !u->fallback_raw_sock && u->fd >= 0) {
        struct io_uring_buf_reg reg = { .bgid = br->bgid };
        (void)sys_io_uring_register(u->fd, IORING_UNREGISTER_PBUF_RING, &reg, 1u);
    }
    if (br->ring != nullptr && br->ring_bytes > 0u) {
        (void)munmap(br->ring, br->ring_bytes);
    }
    free(br->slab);
    *br = (UringBufRing){0};
}

static UringFallbackOp *fb_alloc_op(UringNet *u) {
    for (uint32_t i = 0u; i < URING_NET_FB_OPS; ++i) {
        if (!u->fb_ops[i].active) {
            memset(&u->fb_ops[i], 0, sizeof(u->fb_ops[i]));
            u->fb_ops[i].active = true;
            return &u->fb_ops[i];
        }
    }
    return nullptr;
}

struct io_uring_sqe *uring_net_get_sqe(UringNet *u) {
    if (u == nullptr || !u->ready || u->fallback_raw_sock) return nullptr;
    uint32_t head = load_acq_u32(u->sq_head);
    uint32_t tail = *u->sq_tail + u->pending_sq;
    if (tail - head >= u->sq_entries) {
        return nullptr;
    }
    uint32_t idx = tail & *u->sq_mask;
    if (!u->no_sqarray && u->sq_array != nullptr) {
        u->sq_array[idx] = idx;
    }
    struct io_uring_sqe *sqe = &u->sqes[idx];
    gold_zero64(sqe);
    u->pending_sq++;
    return sqe;
}

int uring_net_submit_and_wait(UringNet *u, uint32_t min_complete) {
    if (u == nullptr || !u->ready) return -EINVAL;
    if (u->fallback_raw_sock) return 0;

    uint32_t to_submit = u->pending_sq;
    if (to_submit > 0u) {
        uint32_t new_tail = *u->sq_tail + to_submit;
        store_rel_u32(u->sq_tail, new_tail);
        u->pending_sq = 0u;
    }
    uint32_t flags = (min_complete > 0u) ? IORING_ENTER_GETEVENTS : 0u;
    if (to_submit == 0u && min_complete == 0u) {
        return 0;
    }
    for (;;) {
        long rc = sys_io_uring_enter(u->fd, to_submit, min_complete, flags);
        if (rc >= 0) {
            if (to_submit > 0u && (uint32_t)rc < to_submit) {
                to_submit -= (uint32_t)rc;
                continue;
            }
            return (int)rc;
        }
        if (rc == -EINTR) {
            // Recompute exact unconsumed SQEs from shared head/tail (never drop SQEs on EINTR!)
            uint32_t head = load_acq_u32(u->sq_head);
            uint32_t tail = *u->sq_tail;
            to_submit = tail - head;
            if (to_submit == 0u && min_complete == 0u) return 0;
            continue;
        }
        return (int)rc;
    }
}

static bool fb_try_poll_one(UringNet *u, struct io_uring_cqe *out_cqe) {
    uint64_t now = uring_net_now_ns();
    for (uint32_t k = 0u; k < URING_NET_FB_OPS; ++k) {
        uint32_t i = (u->fb_cursor + k) % URING_NET_FB_OPS;
        UringFallbackOp *op = &u->fb_ops[i];
        if (!op->active) continue;

        if (op->opcode == IORING_OP_RECV) {
            ssize_t n = recv(op->fd, op->buf, op->len, op->msg_flags | MSG_DONTWAIT);
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) continue;
            *out_cqe = (struct io_uring_cqe){
                .user_data = op->user_data,
                .res       = (n < 0) ? -errno : (int32_t)n,
            };
            op->active = false;
            u->fb_cursor = (i + 1u) % URING_NET_FB_OPS;
            return true;
        }
        if (op->opcode == IORING_OP_SEND) {
            ssize_t n = send(op->fd, op->buf, op->len, op->msg_flags | MSG_NOSIGNAL | MSG_DONTWAIT);
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) continue;
            *out_cqe = (struct io_uring_cqe){
                .user_data = op->user_data,
                .res       = (n < 0) ? -errno : (int32_t)n,
            };
            op->active = false;
            u->fb_cursor = (i + 1u) % URING_NET_FB_OPS;
            return true;
        }
        if (op->opcode == IORING_OP_READ) {
            ssize_t n = read(op->fd, op->buf, op->len);
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) continue;
            *out_cqe = (struct io_uring_cqe){
                .user_data = op->user_data,
                .res       = (n < 0) ? -errno : (int32_t)n,
            };
            op->active = false;
            u->fb_cursor = (i + 1u) % URING_NET_FB_OPS;
            return true;
        }
        if (op->opcode == IORING_OP_ACCEPT) {
            int lfl = fcntl(op->fd, F_GETFL, 0);
            if (lfl >= 0 && (lfl & O_NONBLOCK) == 0) {
                (void)fcntl(op->fd, F_SETFL, lfl | O_NONBLOCK);
            }
            // Do NOT set SOCK_NONBLOCK on accepted client fd (blocking TX uses SO_SNDTIMEO!)
            int cfd = accept4(op->fd, nullptr, nullptr, SOCK_CLOEXEC);
            if (cfd < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) continue;
            *out_cqe = (struct io_uring_cqe){
                .user_data = op->user_data,
                .res       = (cfd < 0) ? -errno : cfd,
                .flags     = (cfd >= 0 && op->multishot) ? IORING_CQE_F_MORE : 0u,
            };
            if (!(cfd >= 0 && op->multishot)) {
                op->active = false;
            }
            u->fb_cursor = (i + 1u) % URING_NET_FB_OPS;
            return true;
        }
        if (op->opcode == IORING_OP_TIMEOUT) {
            if (now >= op->deadline_ns) {
                *out_cqe = (struct io_uring_cqe){
                    .user_data = op->user_data,
                    .res       = -ETIME,
                };
                op->active = false;
                u->fb_cursor = (i + 1u) % URING_NET_FB_OPS;
                return true;
            }
        }
    }
    return false;
}

bool uring_net_peek_cqe(UringNet *u, struct io_uring_cqe *out_cqe) {
    if (u == nullptr || !u->ready || out_cqe == nullptr) return false;
    if (u->fallback_raw_sock) {
        return fb_try_poll_one(u, out_cqe);
    }
    uint32_t head = *u->cq_head;
    uint32_t tail = load_acq_u32(u->cq_tail);
    if (head == tail) {
        // Under DEFER_TASKRUN + TASKRUN_FLAG, flush deferred kernel task_work when kernel signals it
        if (u->defer_taskrun &&
            (!u->taskrun_flag || (load_acq_u32(u->sq_flags) & IORING_SQ_TASKRUN) != 0u)) {
            (void)sys_io_uring_enter(u->fd, 0u, 0u, IORING_ENTER_GETEVENTS);
            tail = load_acq_u32(u->cq_tail);
        }
        if (head == tail) return false;
    }
    *out_cqe = u->cqes[head & *u->cq_mask];
    store_rel_u32(u->cq_head, head + 1u);
    return true;
}

int uring_net_wait_cqe(UringNet *u, struct io_uring_cqe *out_cqe) {
    if (u == nullptr || !u->ready || out_cqe == nullptr) return -EINVAL;
    if (u->fallback_raw_sock) {
        for (;;) {
            if (fb_try_poll_one(u, out_cqe)) return 0;
            bool any = false;
            for (uint32_t i = 0u; i < URING_NET_FB_OPS; ++i) {
                if (u->fb_ops[i].active) { any = true; break; }
            }
            if (!any) return -ENOENT;
            sleep_us_raw(500u);
        }
    }
    if (u->pending_sq == 0u && uring_net_peek_cqe(u, out_cqe)) {
        return 0;
    }
    int rc = uring_net_submit_and_wait(u, 1u);
    if (rc < 0) return rc;
    return uring_net_peek_cqe(u, out_cqe) ? 0 : -EAGAIN;
}

int uring_net_prep_accept(UringNet *u, int listen_fd, uint64_t ud) {
    if (u == nullptr || !u->ready) return -EINVAL;
    if (u->fallback_raw_sock) {
        UringFallbackOp *op = fb_alloc_op(u);
        if (op == nullptr) return -EBUSY;
        op->opcode    = IORING_OP_ACCEPT;
        op->fd        = listen_fd;
        op->multishot = false;
        op->user_data = ud;
        return 0;
    }
    struct io_uring_sqe *sqe = uring_net_get_sqe(u);
    if (sqe == nullptr) return -EBUSY;
    sqe->opcode       = IORING_OP_ACCEPT;
    sqe->fd           = listen_fd;
    sqe->accept_flags = SOCK_CLOEXEC;
    sqe->user_data    = ud;
    return 0;
}

int uring_net_prep_accept_multishot(UringNet *u, int listen_fd, uint64_t ud) {
    if (u == nullptr || !u->ready) return -EINVAL;
    if (u->fallback_raw_sock) {
        UringFallbackOp *op = fb_alloc_op(u);
        if (op == nullptr) return -EBUSY;
        op->opcode    = IORING_OP_ACCEPT;
        op->fd        = listen_fd;
        op->multishot = true;
        op->user_data = ud;
        return 0;
    }
    struct io_uring_sqe *sqe = uring_net_get_sqe(u);
    if (sqe == nullptr) return -EBUSY;
    sqe->opcode       = IORING_OP_ACCEPT;
    sqe->ioprio       = IORING_ACCEPT_MULTISHOT;
    sqe->fd           = listen_fd;
    sqe->accept_flags = SOCK_CLOEXEC;
    sqe->user_data    = ud;
    return 0;
}

int uring_net_prep_recv(UringNet *u, int fd, void *buf, uint32_t len,
                        int msg_flags, uint64_t ud) {
    if (u == nullptr || !u->ready) return -EINVAL;
    if (u->fallback_raw_sock) {
        UringFallbackOp *op = fb_alloc_op(u);
        if (op == nullptr) return -EBUSY;
        op->opcode    = IORING_OP_RECV;
        op->fd        = fd;
        op->buf       = buf;
        op->len       = len;
        op->msg_flags = msg_flags;
        op->user_data = ud;
        return 0;
    }
    struct io_uring_sqe *sqe = uring_net_get_sqe(u);
    if (sqe == nullptr) return -EBUSY;
    sqe->opcode    = IORING_OP_RECV;
    sqe->fd        = fd;
    sqe->addr      = (uint64_t)(uintptr_t)buf;
    sqe->len       = len;
    sqe->msg_flags = (uint32_t)msg_flags;
    sqe->user_data = ud;
    return 0;
}

int uring_net_prep_recv_multishot(UringNet *u, int fd, uint16_t bgid,
                                  int msg_flags, uint64_t ud) {
    if (u == nullptr || !u->ready || u->fallback_raw_sock) return -ENOSYS;
    struct io_uring_sqe *sqe = uring_net_get_sqe(u);
    if (sqe == nullptr) return -EBUSY;
    sqe->opcode    = IORING_OP_RECV;
    sqe->flags     = IOSQE_BUFFER_SELECT;
    sqe->ioprio    = IORING_RECV_MULTISHOT;
    sqe->fd        = fd;
    sqe->buf_group = bgid;
    sqe->msg_flags = (uint32_t)msg_flags;
    sqe->user_data = ud;
    return 0;
}

int uring_net_prep_send(UringNet *u, int fd, const void *buf, uint32_t len,
                        int msg_flags, uint64_t ud) {
    if (u == nullptr || !u->ready) return -EINVAL;
    if (u->fallback_raw_sock) {
        UringFallbackOp *op = fb_alloc_op(u);
        if (op == nullptr) return -EBUSY;
        op->opcode    = IORING_OP_SEND;
        op->fd        = fd;
        op->buf       = (void *)(uintptr_t)buf;
        op->len       = len;
        op->msg_flags = msg_flags | MSG_NOSIGNAL;
        op->user_data = ud;
        return 0;
    }
    struct io_uring_sqe *sqe = uring_net_get_sqe(u);
    if (sqe == nullptr) return -EBUSY;
    sqe->opcode    = IORING_OP_SEND;
    sqe->fd        = fd;
    sqe->addr      = (uint64_t)(uintptr_t)buf;
    sqe->len       = len;
    sqe->msg_flags = (uint32_t)(msg_flags | MSG_NOSIGNAL);
    sqe->user_data = ud;
    return 0;
}

int uring_net_prep_read(UringNet *u, int fd, void *buf, uint32_t len, uint64_t ud) {
    if (u == nullptr || !u->ready) return -EINVAL;
    if (u->fallback_raw_sock) {
        UringFallbackOp *op = fb_alloc_op(u);
        if (op == nullptr) return -EBUSY;
        op->opcode    = IORING_OP_READ;
        op->fd        = fd;
        op->buf       = buf;
        op->len       = len;
        op->user_data = ud;
        return 0;
    }
    struct io_uring_sqe *sqe = uring_net_get_sqe(u);
    if (sqe == nullptr) return -EBUSY;
    sqe->opcode    = IORING_OP_READ;
    sqe->fd        = fd;
    sqe->addr      = (uint64_t)(uintptr_t)buf;
    sqe->len       = len;
    sqe->off       = 0u;
    sqe->user_data = ud;
    return 0;
}

int uring_net_prep_timeout(UringNet *u, struct __kernel_timespec *ts, uint64_t ud) {
    if (u == nullptr || !u->ready || ts == nullptr) return -EINVAL;
    if (u->fallback_raw_sock) {
        UringFallbackOp *op = fb_alloc_op(u);
        if (op == nullptr) return -EBUSY;
        uint64_t d_ns = (uint64_t)((ts->tv_sec > 0 ? ts->tv_sec : 0) * 1000000000LL) +
                        (uint64_t)(ts->tv_nsec > 0 ? ts->tv_nsec : 0);
        op->opcode      = IORING_OP_TIMEOUT;
        op->fd          = -1;
        op->deadline_ns = uring_net_now_ns() + d_ns;
        op->user_data   = ud;
        return 0;
    }
    struct io_uring_sqe *sqe = uring_net_get_sqe(u);
    if (sqe == nullptr) return -EBUSY;
    sqe->opcode    = IORING_OP_TIMEOUT;
    sqe->fd        = -1;
    sqe->addr      = (uint64_t)(uintptr_t)ts;
    sqe->len       = 1u;
    sqe->off       = 0u;
    sqe->user_data = ud;
    return 0;
}

int uring_net_prep_cancel(UringNet *u, uint64_t target_ud, uint64_t ud) {
    if (u == nullptr || !u->ready) return -EINVAL;
    if (u->fallback_raw_sock) {
        for (uint32_t i = 0u; i < URING_NET_FB_OPS; ++i) {
            if (u->fb_ops[i].active && u->fb_ops[i].user_data == target_ud) {
                u->fb_ops[i].active = false;
            }
        }
        return 0;
    }
    struct io_uring_sqe *sqe = uring_net_get_sqe(u);
    if (sqe == nullptr) return -EBUSY;
    sqe->opcode    = IORING_OP_ASYNC_CANCEL;
    sqe->fd        = -1;
    sqe->addr      = target_ud;
    sqe->user_data = ud;
    return 0;
}

void uring_net_tune_socket(int fd) {
    if (fd < 0) return;
    int one = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    (void)setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
#if defined(TCP_KEEPIDLE)
    int keep_idle = 10;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &keep_idle, sizeof(keep_idle));
#endif
#if defined(TCP_KEEPINTVL)
    int keep_intvl = 3;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &keep_intvl, sizeof(keep_intvl));
#endif
#if defined(TCP_KEEPCNT)
    int keep_cnt = 3;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &keep_cnt, sizeof(keep_cnt));
#endif
#if defined(TCP_USER_TIMEOUT)
    unsigned int user_tmo_ms = 15000u;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_USER_TIMEOUT, &user_tmo_ms, sizeof(user_tmo_ms));
#endif
    int buf_sz = 4 * 1024 * 1024;
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
}

int uring_net_listen_tcp(const char *bind_ip, uint16_t port, uint16_t *out_port) {
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return -errno;

    int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    uring_net_tune_socket(fd);

    struct sockaddr_in sa = {
        .sin_family = AF_INET,
        .sin_port   = htons(port),
        .sin_addr   = { .s_addr = htonl(INADDR_ANY) },
    };
    if (bind_ip != nullptr && bind_ip[0] != '\0' && strcmp(bind_ip, "0.0.0.0") != 0) {
        if (inet_pton(AF_INET, bind_ip, &sa.sin_addr) != 1) {
            (void)close(fd);
            return -EINVAL;
        }
    }

    if (bind(fd, (const struct sockaddr *)&sa, sizeof(sa)) != 0) {
        int err = -errno;
        (void)close(fd);
        return err;
    }
    if (listen(fd, 32) != 0) {
        int err = -errno;
        (void)close(fd);
        return err;
    }

    if (out_port != nullptr) {
        struct sockaddr_in bound = {0};
        socklen_t blen = sizeof(bound);
        if (getsockname(fd, (struct sockaddr *)&bound, &blen) == 0) {
            *out_port = ntohs(bound.sin_port);
        } else {
            *out_port = port;
        }
    }
    return fd;
}

static void fill_timespec_ms(uint32_t ms, struct __kernel_timespec *ts) {
    ts->tv_sec  = (int64_t)(ms / 1000u);
    ts->tv_nsec = (int64_t)(ms % 1000u) * 1000000LL;
}

static int run_linked_op(UringNet *u, struct io_uring_sqe *op_sqe, uint64_t op_ud,
                         uint32_t timeout_ms) {
    struct __kernel_timespec ts = {0};
    bool has_tmo = (timeout_ms > 0u);
    uint64_t tmo_ud = op_ud ^ 0x8000000000000000ull;

    if (has_tmo) {
        op_sqe->flags |= IOSQE_IO_LINK;
        struct io_uring_sqe *tmo = uring_net_get_sqe(u);
        if (tmo == nullptr) {
            // Roll back the queued op_sqe so we never leave a half-built link in SQ
            op_sqe->flags &= (uint8_t)~IOSQE_IO_LINK;
            if (u->pending_sq > 0u) u->pending_sq--;
            return -EBUSY;
        }
        fill_timespec_ms(timeout_ms, &ts);
        tmo->opcode    = IORING_OP_LINK_TIMEOUT;
        tmo->fd        = -1;
        tmo->addr      = (uint64_t)(uintptr_t)&ts;
        tmo->len       = 1u;
        tmo->user_data = tmo_ud;
    }

    int sub = uring_net_submit_and_wait(u, has_tmo ? 2u : 1u);
    if (sub < 0) return sub;

    int op_res = -EIO;
    bool got_op  = false;
    bool got_tmo = !has_tmo;
    while (!got_op || !got_tmo) {
        struct io_uring_cqe cqe = {0};
        int wrc = uring_net_wait_cqe(u, &cqe);
        if (wrc < 0) return wrc;
        if (cqe.user_data == op_ud) {
            op_res = cqe.res;
            got_op = true;
        } else if (has_tmo && cqe.user_data == tmo_ud) {
            got_tmo = true;
        }
    }
    if (op_res == -ECANCELED && has_tmo) {
        return -ETIMEDOUT;
    }
    return op_res;
}

int uring_net_connect_tcp(UringNet *u, const char *host, uint16_t port, uint32_t timeout_ms) {
    if (u == nullptr || !u->ready || host == nullptr || host[0] == '\0' || port == 0u) {
        return -EINVAL;
    }

    struct sockaddr_in sa = {
        .sin_family = AF_INET,
        .sin_port   = htons(port),
    };
    if (inet_pton(AF_INET, host, &sa.sin_addr) != 1) {
        struct addrinfo hints = {
            .ai_family   = AF_INET,
            .ai_socktype = SOCK_STREAM,
        };
        struct addrinfo *res = nullptr;
        char port_str[16];
        snprintf(port_str, sizeof(port_str), "%u", (unsigned)port);
        if (getaddrinfo(host, port_str, &hints, &res) != 0 || res == nullptr) {
            return -EHOSTUNREACH;
        }
        memcpy(&sa, res->ai_addr, sizeof(sa));
        freeaddrinfo(res);
    }

    int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return -errno;
    uring_net_tune_socket(fd);

    if (u->fallback_raw_sock) {
        set_sock_timeo_ms(fd, SO_SNDTIMEO, timeout_ms);
        if (connect(fd, (const struct sockaddr *)&sa, sizeof(sa)) != 0) {
            int err = (errno == EINPROGRESS || errno == EAGAIN) ? -ETIMEDOUT : -errno;
            (void)close(fd);
            return err;
        }
        set_sock_timeo_ms(fd, SO_SNDTIMEO, 0u);
        return fd;
    }

    struct io_uring_sqe *sqe = uring_net_get_sqe(u);
    if (sqe == nullptr) {
        (void)close(fd);
        return -EBUSY;
    }
    sqe->opcode    = IORING_OP_CONNECT;
    sqe->fd        = fd;
    sqe->addr      = (uint64_t)(uintptr_t)&sa;
    sqe->off       = sizeof(sa);
    sqe->user_data = 0x1001ull;

    int rc = run_linked_op(u, sqe, 0x1001ull, timeout_ms);
    if (rc < 0) {
        (void)close(fd);
        return rc;
    }
    return fd;
}

int uring_net_accept_tcp(UringNet *u, int listen_fd, uint32_t timeout_ms) {
    if (u == nullptr || !u->ready || listen_fd < 0) return -EINVAL;
    if (u->fallback_raw_sock) {
        set_sock_timeo_ms(listen_fd, SO_RCVTIMEO, timeout_ms);
        int fd = accept4(listen_fd, nullptr, nullptr, SOCK_CLOEXEC);
        if (fd < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) return -ETIMEDOUT;
            return -errno;
        }
        uring_net_tune_socket(fd);
        return fd;
    }

    struct io_uring_sqe *sqe = uring_net_get_sqe(u);
    if (sqe == nullptr) return -EBUSY;
    sqe->opcode       = IORING_OP_ACCEPT;
    sqe->fd           = listen_fd;
    sqe->accept_flags = SOCK_CLOEXEC;
    sqe->user_data    = 0x1002ull;

    int fd = run_linked_op(u, sqe, 0x1002ull, timeout_ms);
    if (fd >= 0) {
        uring_net_tune_socket(fd);
    }
    return fd;
}

int uring_net_sendv_all(UringNet *u, int fd, const struct iovec *iov,
                        size_t iovcnt, uint32_t timeout_ms) {
    if (u == nullptr || !u->ready || fd < 0 || iov == nullptr || iovcnt == 0u || iovcnt > 8u) {
        return -EINVAL;
    }

    struct iovec vec[8];
    size_t total = 0u;
    for (size_t i = 0u; i < iovcnt; ++i) {
        vec[i] = iov[i];
        total += iov[i].iov_len;
    }
    if (total == 0u) return 0;

    size_t idx = 0u;
    size_t sent = 0u;
    uint64_t deadline = (timeout_ms > 0u) ? (uring_net_now_ns() + (uint64_t)timeout_ms * 1000000ull) : 0u;

    while (sent < total) {
        while (idx < iovcnt && vec[idx].iov_len == 0u) idx++;
        if (idx >= iovcnt) break;

        uint32_t rem_ms = 0u;
        if (timeout_ms > 0u) {
            uint64_t now = uring_net_now_ns();
            if (now >= deadline) return -ETIMEDOUT;
            uint64_t rem = (deadline - now + 999999ull) / 1000000ull;
            rem_ms = (rem > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (uint32_t)rem;
        }

        struct msghdr msg = {
            .msg_iov    = &vec[idx],
            .msg_iovlen = iovcnt - idx,
        };

        int rc = 0;
        if (u->fallback_raw_sock) {
            set_sock_timeo_ms(fd, SO_SNDTIMEO, rem_ms);
            ssize_t n = sendmsg(fd, &msg, MSG_NOSIGNAL);
            if (n < 0) {
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) return -ETIMEDOUT;
                return -errno;
            }
            rc = (int)n;
        } else {
            struct io_uring_sqe *sqe = uring_net_get_sqe(u);
            if (sqe == nullptr) return -EBUSY;
            sqe->opcode    = IORING_OP_SENDMSG;
            sqe->fd        = fd;
            sqe->addr      = (uint64_t)(uintptr_t)&msg;
            sqe->len       = 1u;
            sqe->msg_flags = MSG_NOSIGNAL;
            sqe->user_data = 0x2003ull;

            rc = run_linked_op(u, sqe, 0x2003ull, rem_ms);
            if (rc == -EINTR || rc == -EAGAIN) continue;
            if (rc < 0) return rc;
        }

        if (rc == 0) return -ECONNRESET;
        size_t adv = (size_t)rc;
        sent += adv;
        while (idx < iovcnt && adv > 0u) {
            if (adv >= vec[idx].iov_len) {
                adv -= vec[idx].iov_len;
                vec[idx].iov_len = 0u;
                idx++;
            } else {
                vec[idx].iov_base = (uint8_t *)vec[idx].iov_base + adv;
                vec[idx].iov_len -= adv;
                adv = 0u;
            }
        }
    }
    return 0;
}

int uring_net_send_all(UringNet *u, int fd, const void *buf, size_t len, uint32_t timeout_ms) {
    if (u == nullptr || !u->ready || fd < 0 || (len > 0u && buf == nullptr)) return -EINVAL;
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0u;
    uint64_t deadline = (timeout_ms > 0u) ? (uring_net_now_ns() + (uint64_t)timeout_ms * 1000000ull) : 0u;

    while (sent < len) {
        size_t chunk = len - sent;
        if (chunk > (4u * 1024u * 1024u)) chunk = 4u * 1024u * 1024u;

        uint32_t rem_ms = 0u;
        if (timeout_ms > 0u) {
            uint64_t now = uring_net_now_ns();
            if (now >= deadline) return -ETIMEDOUT;
            uint64_t rem = (deadline - now + 999999ull) / 1000000ull;
            rem_ms = (rem > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (uint32_t)rem;
        }

        if (u->fallback_raw_sock) {
            set_sock_timeo_ms(fd, SO_SNDTIMEO, rem_ms);
            ssize_t n = send(fd, p + sent, chunk, MSG_NOSIGNAL);
            if (n < 0) {
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) return -ETIMEDOUT;
                return -errno;
            }
            if (n == 0) return -ECONNRESET;
            sent += (size_t)n;
            continue;
        }

        struct io_uring_sqe *sqe = uring_net_get_sqe(u);
        if (sqe == nullptr) return -EBUSY;
        sqe->opcode    = IORING_OP_SEND;
        sqe->fd        = fd;
        sqe->addr      = (uint64_t)(uintptr_t)(p + sent);
        sqe->len       = (uint32_t)chunk;
        sqe->msg_flags = MSG_NOSIGNAL;
        sqe->user_data = 0x2001ull;

        int rc = run_linked_op(u, sqe, 0x2001ull, rem_ms);
        if (rc == -EINTR || rc == -EAGAIN) continue;
        if (rc < 0) return rc;
        if (rc == 0) return -ECONNRESET;
        sent += (size_t)rc;
    }
    return 0;
}

int uring_net_recv_all(UringNet *u, int fd, void *buf, size_t len, uint32_t timeout_ms) {
    if (u == nullptr || !u->ready || fd < 0 || (len > 0u && buf == nullptr)) return -EINVAL;
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0u;
    uint64_t deadline = (timeout_ms > 0u) ? (uring_net_now_ns() + (uint64_t)timeout_ms * 1000000ull) : 0u;

    while (got < len) {
        size_t chunk = len - got;
        if (chunk > (4u * 1024u * 1024u)) chunk = 4u * 1024u * 1024u;

        uint32_t rem_ms = 0u;
        if (timeout_ms > 0u) {
            uint64_t now = uring_net_now_ns();
            if (now >= deadline) return -ETIMEDOUT;
            uint64_t rem = (deadline - now + 999999ull) / 1000000ull;
            rem_ms = (rem > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (uint32_t)rem;
        }

        if (u->fallback_raw_sock) {
            set_sock_timeo_ms(fd, SO_RCVTIMEO, rem_ms);
            ssize_t n = recv(fd, p + got, chunk, 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) return -ETIMEDOUT;
                return -errno;
            }
            if (n == 0) return -ECONNRESET;
            got += (size_t)n;
            continue;
        }

        struct io_uring_sqe *sqe = uring_net_get_sqe(u);
        if (sqe == nullptr) return -EBUSY;
        sqe->opcode    = IORING_OP_RECV;
        sqe->fd        = fd;
        sqe->addr      = (uint64_t)(uintptr_t)(p + got);
        sqe->len       = (uint32_t)chunk;
        sqe->msg_flags = 0u;
        sqe->user_data = 0x2002ull;

        int rc = run_linked_op(u, sqe, 0x2002ull, rem_ms);
        if (rc == -EINTR || rc == -EAGAIN) continue;
        if (rc < 0) return rc;
        if (rc == 0) return -ECONNRESET;
        got += (size_t)rc;
    }
    return 0;
}
