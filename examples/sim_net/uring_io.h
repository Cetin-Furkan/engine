#ifndef SIM_NET_URING_IO_H
#define SIM_NET_URING_IO_H

// ============================================================================
// Pure ISO C23 Raw-Syscall Linux 7.4 io_uring Socket Engine
//   - Zero liburing, zero epoll, zero poll, zero select, zero wrapper libs
//   - Direct __NR_io_uring_setup / __NR_io_uring_enter / __NR_io_uring_register
//   - Linux 7.4 native fast-path: SINGLE_ISSUER | DEFER_TASKRUN | TASKRUN_FLAG |
//     NO_SQARRAY | SUBMIT_ALL | CQSIZE | CLAMP, multishot ACCEPT, registered
//     PBUF_RING (with IOU_PBUF_RING_INC), scatter-gather SENDMSG, and
//     synchronous IORING_REGISTER_SYNC_CANCEL (zero kernel UAF on teardown!)
//   - Cleanly degrades to older kernels and container seccomp raw-socket fallback
// ============================================================================

#include <linux/io_uring.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/uio.h>

enum : uint32_t {
    URING_NET_FB_OPS = 32u,
};

typedef struct UringFallbackOp {
    bool     active;
    bool     multishot;
    uint8_t  opcode;
    int      fd;
    void    *buf;
    uint32_t len;
    int      msg_flags;
    uint64_t deadline_ns;
    uint64_t user_data;
} UringFallbackOp;

typedef struct UringBufRing {
    struct io_uring_buf_ring *ring;
    size_t                    ring_bytes;
    uint8_t                  *slab;
    size_t                    slab_bytes;
    uint32_t                  buf_count;
    uint32_t                  buf_size;
    uint32_t                  mask;
    uint16_t                  bgid;
    uint16_t                  tail;
    bool                      incremental;
    bool                      registered;
} UringBufRing;

typedef struct UringNet {
    int                   fd;
    void                 *sq_ptr;
    size_t                sq_map_len;
    void                 *cq_ptr;
    size_t                cq_map_len;
    struct io_uring_sqe  *sqes;
    size_t                sqes_map_len;
    bool                  single_mmap;
    bool                  no_sqarray;
    bool                  defer_taskrun;
    bool                  taskrun_flag;
    bool                  fallback_raw_sock;
    uint32_t              fb_cursor;
    UringFallbackOp       fb_ops[URING_NET_FB_OPS];

    uint32_t             *sq_head;
    uint32_t             *sq_tail;
    uint32_t             *sq_mask;
    uint32_t             *sq_flags;
    uint32_t             *sq_array;

    uint32_t             *cq_head;
    uint32_t             *cq_tail;
    uint32_t             *cq_mask;
    struct io_uring_cqe  *cqes;

    uint32_t              sq_entries;
    uint32_t              cq_entries;
    uint32_t              pending_sq;
    uint32_t              features;
    uint32_t              setup_flags;
    bool                  ready;
} UringNet;

// Monotonic clock helper in nanoseconds (CLOCK_MONOTONIC)
[[nodiscard]] uint64_t uring_net_now_ns(void);

// Initialize / shut down a raw io_uring ring (sq_entries rounded to power of 2, >= 16)
[[nodiscard]] int  uring_net_init(UringNet *u, uint32_t sq_entries);
void               uring_net_shutdown(UringNet *u);

// Synchronous in-kernel cancel via IORING_REGISTER_SYNC_CANCEL (eliminates teardown UAF).
// If cancel_all is true, cancels all in-flight ops on the ring; else cancels matching fd or ud.
int                uring_net_sync_cancel(UringNet *u, int fd, uint64_t ud, bool cancel_all);

// Registered provided buffer ring (IORING_REGISTER_PBUF_RING + optional IOU_PBUF_RING_INC)
[[nodiscard]] int  uring_net_pbuf_init(UringNet *u, UringBufRing *br,
                                       uint16_t bgid, uint32_t buf_count, uint32_t buf_size);
void               uring_net_pbuf_recycle(UringBufRing *br, uint16_t bid);
void               uring_net_pbuf_shutdown(UringNet *u, UringBufRing *br);

// Low-level SQE/CQE ring operations (C23 atomic acquire/release)
[[nodiscard]] struct io_uring_sqe *uring_net_get_sqe(UringNet *u);
[[nodiscard]] int  uring_net_submit_and_wait(UringNet *u, uint32_t min_complete);
[[nodiscard]] bool uring_net_peek_cqe(UringNet *u, struct io_uring_cqe *out_cqe);
[[nodiscard]] int  uring_net_wait_cqe(UringNet *u, struct io_uring_cqe *out_cqe);

// Async SQE submission helpers (zero poll/epoll)
[[nodiscard]] int  uring_net_prep_accept(UringNet *u, int listen_fd, uint64_t ud);
[[nodiscard]] int  uring_net_prep_accept_multishot(UringNet *u, int listen_fd, uint64_t ud);
[[nodiscard]] int  uring_net_prep_recv(UringNet *u, int fd, void *buf, uint32_t len,
                                       int msg_flags, uint64_t ud);
[[nodiscard]] int  uring_net_prep_recv_multishot(UringNet *u, int fd, uint16_t bgid,
                                                 int msg_flags, uint64_t ud);
[[nodiscard]] int  uring_net_prep_send(UringNet *u, int fd, const void *buf, uint32_t len,
                                       int msg_flags, uint64_t ud);
[[nodiscard]] int  uring_net_prep_read(UringNet *u, int fd, void *buf, uint32_t len, uint64_t ud);
[[nodiscard]] int  uring_net_prep_timeout(UringNet *u, struct __kernel_timespec *ts, uint64_t ud);
[[nodiscard]] int  uring_net_prep_cancel(UringNet *u, uint64_t target_ud, uint64_t ud);

// Raw TCP socket setup (SOCK_CLOEXEC, TCP_NODELAY, SO_KEEPALIVE, TCP_USER_TIMEOUT, 4 MiB buffers)
[[nodiscard]] int  uring_net_listen_tcp(const char *bind_ip, uint16_t port, uint16_t *out_port);
[[nodiscard]] int  uring_net_connect_tcp(UringNet *u, const char *host, uint16_t port,
                                         uint32_t timeout_ms);
[[nodiscard]] int  uring_net_accept_tcp(UringNet *u, int listen_fd, uint32_t timeout_ms);

// Synchronous io_uring-backed exact-length send/sendv/recv with kernel link timeout
// Returns 0 on complete transfer, -ETIMEDOUT on timeout, -ECONNRESET on EOF, or -errno
[[nodiscard]] int  uring_net_send_all(UringNet *u, int fd, const void *buf, size_t len,
                                      uint32_t timeout_ms);
[[nodiscard]] int  uring_net_sendv_all(UringNet *u, int fd, const struct iovec *iov,
                                       size_t iovcnt, uint32_t timeout_ms);
[[nodiscard]] int  uring_net_recv_all(UringNet *u, int fd, void *buf, size_t len,
                                      uint32_t timeout_ms);

// Tune a connected TCP socket (TCP_NODELAY + keepalive + user timeout + 4 MiB buffers)
void               uring_net_tune_socket(int fd);

#endif /* SIM_NET_URING_IO_H */
