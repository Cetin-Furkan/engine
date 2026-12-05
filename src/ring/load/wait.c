#include "ring/internal.h"
#include <errno.h>
#include <poll.h>

static void sync_cancel_ud(RingContext *r, uint64_t ud) {
    struct io_uring_sync_cancel_reg reg = {
        .addr  = ud,
        .flags = IORING_ASYNC_CANCEL_ALL,
        .timeout = { .tv_sec = 0, .tv_nsec = 250000000LL },
    };
    (void)ring_register(r, IORING_REGISTER_SYNC_CANCEL, (long)&reg, 1);
}

static int cancel_file_chain(RingContext *r, uint32_t *inflight) {
    static const uint64_t k_file_ops[3] = {
        ENG_UD_FILE_OPEN,
        ENG_UD_FILE_READ,
        ENG_UD_FILE_CLOSE,
    };
    // Prefer synchronous zero-SQE kernel cancel (never fails with -ENOSPC).
    for (uint32_t i = 0; i < 3u; ++i) {
        sync_cancel_ud(r, k_file_ops[i]);
    }
    uint32_t held = r->sq_pending;
    for (uint32_t i = 0; i < 3u; ++i) {
        struct io_uring_sqe *sqe = ring_sqe(r);
        if (sqe == nullptr) {
            r->sq_pending = held;
            return 0; // sync_cancel already issued in-kernel cancel
        }
        sqe->opcode       = IORING_OP_ASYNC_CANCEL;
        sqe->cancel_flags = IORING_ASYNC_CANCEL_ALL;
        sqe->addr         = k_file_ops[i];
        sqe->user_data    = ENG_UD_FILE_CANCEL;
    }
    *inflight += 3u;
    return 0;
}

int ring_read_file_all(RingContext *r, const char *path, void *buf, size_t cap, size_t *out_len,
                       RingCqeFn on_cqe, void *on_user) {
    if (r == nullptr || !r->is_initialized || path == nullptr || path[0] == '\0' ||
        buf == nullptr || out_len == nullptr || cap < 1u || cap > 0xffffffffu) {
        return -EINVAL;
    }

    int sub_rc = ring_submit_read_file(r, path, buf, cap,
                                       ENG_UD_FILE_OPEN, ENG_UD_FILE_READ, ENG_UD_FILE_CLOSE);
    if (sub_rc != 0) {
        return sub_rc;
    }

    RingCqeFn cb      = (on_cqe != nullptr) ? on_cqe : r->default_cqe_fn;
    void     *cb_user = (on_cqe != nullptr) ? on_user : r->default_cqe_user;

    uint32_t inflight      = 2u; // OPENAT + initial READ
    size_t   total         = 0u;
    bool     slot_open     = false;
    bool     read_done     = false;
    bool     close_sent    = false;
    bool     close_done    = false;
    bool     cancel_sent   = false;
    int32_t  root          = 0;
    int      pending_error = 0;
    uint64_t deadline      = ring_mono_ns() + 3000000000ull;

    for (;;) {
        struct io_uring_cqe cqe;
        while (ring_peek(r, &cqe)) {
            if (cqe.user_data == ENG_UD_FILE_OPEN) {
                if (inflight > 0u) {
                    inflight--;
                }
                if (cqe.res < 0) {
                    if (root == 0) {
                        root = cqe.res;
                    }
                } else {
                    slot_open = true;
                }
            } else if (cqe.user_data == ENG_UD_FILE_READ) {
                if (inflight > 0u) {
                    inflight--;
                }
                if (cqe.res < 0) {
                    if (cqe.res != -ECANCELED && root == 0) {
                        root = cqe.res;
                    }
                    read_done = true;
                } else if (cqe.res == 0) {
                    read_done = true;
                } else {
                    total += (size_t)cqe.res;
                    if (total >= cap) {
                        if (root == 0) {
                            root = -EFBIG;
                        }
                        read_done = true;
                    } else if (cancel_sent || pending_error != 0 || root < 0) {
                        read_done = true;
                    } else {
                        int mrc = ring_submit_read_more(r,
                                                        (uint8_t *)buf + total,
                                                        (uint32_t)(cap - total),
                                                        (uint64_t)total,
                                                        ENG_UD_FILE_READ);
                        if (mrc == 0) {
                            inflight++;
                        } else {
                            if (root == 0) {
                                root = mrc;
                            }
                            read_done = true;
                        }
                    }
                }
            } else if (cqe.user_data == ENG_UD_FILE_CLOSE) {
                if (inflight > 0u) {
                    inflight--;
                }
                slot_open  = false;
                close_done = true;
                if (cqe.res < 0 && cqe.res != -ECANCELED && root == 0) {
                    root = cqe.res;
                }
            } else if (cqe.user_data == ENG_UD_FILE_CANCEL) {
                if (inflight > 0u) {
                    inflight--;
                }
            } else if (cb != nullptr) {
                cb(&cqe, cb_user);
            }
        }

        if (read_done && slot_open && !close_sent && !cancel_sent) {
            int clrc = ring_submit_close_scratch(r, ENG_UD_FILE_CLOSE);
            if (clrc == 0) {
                close_sent = true;
                inflight++;
            } else {
                (void)ring_update_file(r, ENG_SCRATCH_FD_SLOT, -1);
                slot_open  = false;
                close_done = true;
            }
        }

        // Never return while any file/cancel SQE is still in flight in the kernel:
        // path and buf may live on the caller's stack.
        if (inflight == 0u && (read_done || cancel_sent)) {
            if (slot_open && !close_done) {
                (void)ring_update_file(r, ENG_SCRATCH_FD_SLOT, -1);
                slot_open  = false;
                close_done = true;
            }
            break;
        }

        if (!cancel_sent && ring_mono_ns() > deadline) {
            int crc = cancel_file_chain(r, &inflight);
            cancel_sent = true;
            if (pending_error == 0) {
                pending_error = (crc != 0) ? crc : -ETIMEDOUT;
            }
        }

        unsigned n = ring_submit(r);
        int rc = ring_enter(r, n, 1, 200);
        if (rc < 0 && rc != -ETIME && rc != -EINTR) {
            if (!cancel_sent) {
                int crc = cancel_file_chain(r, &inflight);
                cancel_sent   = true;
                pending_error = (crc != 0) ? crc : rc;
                continue;
            }
            if (pending_error == 0) {
                pending_error = rc;
            }
            if (inflight == 0u) {
                break;
            }
        }
    }

    if (pending_error != 0) {
        return pending_error;
    }
    if (root < 0) {
        return root;
    }
    if (!read_done) {
        return -EIO;
    }
    if (total >= cap) {
        return -EFBIG;
    }
    ((uint8_t *)buf)[total] = 0;
    *out_len = total;
    return 0;
}

int ring_wait_pidfd(RingContext *r, int pidfd, uint32_t timeout_ms,
                    RingCqeFn on_cqe, void *on_user,
                    RingAbortFn should_abort, void *abort_user) {
    if (r == nullptr || !r->is_initialized || pidfd < 0) {
        return -ENOTSUP;
    }

    static uint32_t s_poll_gen = 0u;
    uint32_t gen = ++s_poll_gen;
    if (gen == 0u) {
        gen = ++s_poll_gen;
    }
    const uint64_t poll_ud   = ring_ud_pack((uint16_t)ENG_UD_PIDFD_POLL,   0u, gen);
    const uint64_t cancel_ud = ring_ud_pack((uint16_t)ENG_UD_PIDFD_CANCEL, 0u, gen);

    RingCqeFn cb      = (on_cqe != nullptr) ? on_cqe : r->default_cqe_fn;
    void     *cb_user = (on_cqe != nullptr) ? on_user : r->default_cqe_user;

    if (should_abort != nullptr && should_abort(abort_user)) {
        return -ECANCELED;
    }

    struct io_uring_sqe *sqe = ring_sqe(r);
    if (sqe == nullptr) {
        unsigned flush_n = ring_submit(r);
        if (flush_n > 0u) {
            (void)ring_enter(r, flush_n, 0u, -1);
        }
        sqe = ring_sqe(r);
        if (sqe == nullptr) {
            return -ENOSPC;
        }
    }
    sqe->opcode        = IORING_OP_POLL_ADD;
    sqe->fd            = pidfd;
    sqe->poll32_events = (uint32_t)POLLIN;
    sqe->user_data     = poll_ud;

    bool     poll_armed      = true;
    bool     cancel_sent     = false;
    bool     cancel_done     = false;
    bool     saw_signal      = false;
    int      outcome         = 0;
    uint64_t deadline_ns     = ring_mono_ns() + (uint64_t)timeout_ms * 1000000ull;
    uint64_t cancel_deadline = 0ull;

    for (;;) {
        struct io_uring_cqe cqe;
        while (ring_peek(r, &cqe)) {
            if (cqe.user_data == poll_ud) {
                poll_armed = false;
                if (outcome == 0 && cqe.res < 0 && cqe.res != -ECANCELED) {
                    outcome = cqe.res;
                }
            } else if (cqe.user_data == cancel_ud) {
                cancel_done = true;
            } else if (ring_ud_tag(cqe.user_data) == (uint16_t)ENG_UD_PIDFD_POLL ||
                       ring_ud_tag(cqe.user_data) == (uint16_t)ENG_UD_PIDFD_CANCEL) {
                // Late CQE from a previously timed-out generation; discard safely.
            } else {
                if (cqe.user_data == ENG_UD_SIGNAL) {
                    saw_signal = true;
                }
                if (cb != nullptr) {
                    cb(&cqe, cb_user);
                }
            }
        }

        if (!poll_armed && (!cancel_sent || cancel_done)) {
            return outcome;
        }

        uint64_t now = ring_mono_ns();
        if (cancel_sent && now >= cancel_deadline) {
            sync_cancel_ud(r, poll_ud);
            return outcome != 0 ? outcome : -ETIMEDOUT;
        }

        bool abort_now = saw_signal || (should_abort != nullptr && should_abort(abort_user));
        if (poll_armed && !cancel_sent && (abort_now || now >= deadline_ns)) {
            outcome = abort_now ? -ECANCELED : -ETIMEDOUT;
            sync_cancel_ud(r, poll_ud);
            struct io_uring_sqe *csqe = ring_sqe(r);
            if (csqe != nullptr) {
                csqe->opcode       = IORING_OP_ASYNC_CANCEL;
                csqe->cancel_flags = IORING_ASYNC_CANCEL_ALL;
                csqe->addr         = poll_ud;
                csqe->user_data    = cancel_ud;
                cancel_sent        = true;
                cancel_deadline    = now + 1000000000ull;
            } else {
                return outcome;
            }
        }

        int wait_ms = 100;
        if (!cancel_sent) {
            uint64_t rem_ns = (deadline_ns > now) ? (deadline_ns - now) : 0ull;
            if (rem_ns < 100000000ull) {
                wait_ms = (int)((rem_ns + 999999ull) / 1000000ull);
                if (wait_ms < 1) {
                    wait_ms = 1;
                }
            }
        }

        unsigned sub = ring_submit(r);
        int rc = ring_enter(r, sub, 1u, wait_ms);
        if (rc < 0 && rc != -EINTR && rc != -ETIME) {
            if (!poll_armed) {
                return outcome;
            }
            if (!cancel_sent) {
                outcome = rc;
                struct io_uring_sqe *csqe = ring_sqe(r);
                if (csqe != nullptr) {
                    csqe->opcode       = IORING_OP_ASYNC_CANCEL;
                    csqe->cancel_flags = IORING_ASYNC_CANCEL_ALL;
                    csqe->addr         = poll_ud;
                    csqe->user_data    = cancel_ud;
                    cancel_sent        = true;
                    cancel_deadline    = ring_mono_ns() + 500000000ull;
                } else {
                    return outcome;
                }
            } else {
                return outcome != 0 ? outcome : rc;
            }
        }
    }
}
