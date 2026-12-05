#include "ring/internal.h"
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>

uint64_t ring_mono_ns(void) {
    struct timespec ts = {0};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static int ring_enter_retry(RingContext *r, unsigned submit, unsigned min_complete,
                            unsigned flags, long arg, size_t argz, uint64_t abs_deadline_ns) {
    int fd = r->enter_fd;
    if (r->ring_registered) {
        flags |= IORING_ENTER_REGISTERED_RING;
    }
    int again   = 0;
    int partial = 0;
    int total   = 0;
    for (;;) {
        long rc = ring_sys6(__NR_io_uring_enter, fd, submit, min_complete, flags, arg, (long)argz);
        if (rc >= 0) {
            total += (int)rc;
            if (submit > 0 && (unsigned)rc < submit && partial++ < 8) {
                uint32_t rem = r->sq_tail - __atomic_load_n(r->sq_khead, __ATOMIC_ACQUIRE);
                if (rem > 0) {
                    submit = rem;
                    continue;
                }
            }
            return total;
        }
        if (rc == -EINTR) {
            if (submit > 0) {
                submit = r->sq_tail - __atomic_load_n(r->sq_khead, __ATOMIC_ACQUIRE);
            }
            if (abs_deadline_ns != 0ull && r->wait != nullptr) {
                const uint64_t now = ring_mono_ns();
                const uint64_t rem = (abs_deadline_ns > now) ? (abs_deadline_ns - now) : 0ull;
                r->wait[0].ts.tv_sec  = (long long)(rem / 1000000000ull);
                r->wait[0].ts.tv_nsec = (long long)(rem % 1000000000ull);
                __atomic_thread_fence(__ATOMIC_RELEASE);
            }
            continue;
        }
        if (rc == -EAGAIN && submit > 0 && again++ < 8) {
            submit = r->sq_tail - __atomic_load_n(r->sq_khead, __ATOMIC_ACQUIRE);
            if (submit == 0) {
                return total;
            }
            continue;
        }
        return total > 0 ? total : (int)rc;
    }
}

int ring_enter(RingContext *r, unsigned submit, unsigned min_complete, int timeout_ms) {
    unsigned flags = 0;
    void *arg      = nullptr;
    size_t argz    = 0;
    uint64_t abs_deadline_ns = 0ull;

    if (min_complete > 0) {
        flags |= IORING_ENTER_GETEVENTS;
    }
    uint32_t sq_flags = __atomic_load_n(r->sq_kflags, __ATOMIC_ACQUIRE);
    if ((sq_flags & (IORING_SQ_TASKRUN | IORING_SQ_CQ_OVERFLOW)) != 0) {
        flags |= IORING_ENTER_GETEVENTS;
    }
    if (timeout_ms >= 0) {
        if (!r->wait_reg_on || r->wait == nullptr) {
            return -EOPNOTSUPP;
        }
        if (timeout_ms > 0) {
            abs_deadline_ns = ring_mono_ns() + (uint64_t)timeout_ms * 1000000ull;
        }
        r->wait[0] = (struct io_uring_reg_wait){
            .ts = {
                .tv_sec  = timeout_ms / 1000,
                .tv_nsec = (long)(timeout_ms % 1000) * 1000000L,
            },
            // Only apply 500us batching window when waiting for >1 completion.
            .min_wait_usec = (min_complete > 1u && timeout_ms > 0) ? 500u : 0u,
            .flags         = IORING_REG_WAIT_TS,
            .sigmask       = 0,
            .sigmask_sz    = 0,
        };
        __atomic_thread_fence(__ATOMIC_RELEASE);
        flags |= IORING_ENTER_GETEVENTS | IORING_ENTER_EXT_ARG | IORING_ENTER_EXT_ARG_REG;
        arg    = (void *)(uintptr_t)0u;
        argz   = sizeof(struct io_uring_reg_wait);
    }
    if ((flags & IORING_ENTER_GETEVENTS) != 0) {
        flags |= r->wait_flags;
    }
    return ring_enter_retry(r, submit, min_complete, flags, (long)arg, argz, abs_deadline_ns);
}

bool ring_peek(RingContext *r, struct io_uring_cqe *out) {
    // CQ overflow parks excess completions in the kernel overflow list until
    // IORING_ENTER_GETEVENTS flushes them into freed CQ ring slots.
    uint32_t overflow = __atomic_load_n(r->cq_koverflow, __ATOMIC_ACQUIRE);
    if (overflow != r->cq_overflow_total) {
        r->cq_overflow_total = overflow;
        if (!r->overflow_warned) {
            r->overflow_warned = true;
            fprintf(stderr,
                    "[Ring] CQ overflow: %u completion(s) parked in kernel overflow list (CQ=%u)\n",
                    overflow, r->cq_entries);
        }
    }
    uint32_t tail = __atomic_load_n(r->cq_ktail, __ATOMIC_ACQUIRE);
    uint32_t head = r->cq_head;
    if (head == tail) {
        // DEFER_TASKRUN holds interrupt completions off the CQ until this
        // thread enters; CQ_OVERFLOW also needs GETEVENTS to drain into CQ.
        uint32_t sq_flags = __atomic_load_n(r->sq_kflags, __ATOMIC_ACQUIRE);
        if ((sq_flags & (IORING_SQ_TASKRUN | IORING_SQ_CQ_OVERFLOW)) != 0) {
            (void)ring_enter_retry(r, 0, 0, IORING_ENTER_GETEVENTS | r->wait_flags, 0, 0, 0ull);
            tail = __atomic_load_n(r->cq_ktail, __ATOMIC_ACQUIRE);
        }
    }
    if (head == tail) {
        return false;
    }
    *out = r->cqes[head & r->cq_mask];
    head++;
    __atomic_store_n(r->cq_khead, head, __ATOMIC_RELEASE);
    r->cq_head = head;
    return true;
}
