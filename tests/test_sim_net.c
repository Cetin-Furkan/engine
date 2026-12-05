// ============================================================================
// Pure ISO C23 End-to-End Verification Suite for 3-Layer Remote Simulation
//   - Zero poll, zero epoll, zero select, zero liburing, zero WSI, zero wrappers
//   - Tests:
//       1. Pure C23 f16 / smallest-3 quaternion / XOR-delta + Zero-RLE/LZ77 codec
//       2. Raw Linux io_uring loopback TCP accept/connect/send/recv/timeout
//       3. ELF & symbol purity of headless bin/sim_server (0 epoll/poll/liburing/WSI/GUI)
//       4. Live 3-layer remote GPU compute over raw io_uring TCP for ALL 3 sims:
//            granbox, concrete, concrete_rve (including LIVE material/ITZ/solver
//            switching, pause/step/reset, PING RTT, and SyncVal-safe client GPU upload!)
// ============================================================================

#include "sim_net/sim_client.h"
#include "sim_net/sim_codec.h"
#include "sim_net/sim_proto.h"
#include "sim_net/uring_io.h"
#include "concrete.h"
#include "granbox.h"
#include "concrete_rve.h"
#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <threads.h>
#include <time.h>
#include <unistd.h>

static int s_fails = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            s_fails++;                                                       \
        }                                                                    \
    } while (0)

static void sleep_ms(uint32_t ms) {
    struct timespec ts = {
        .tv_sec  = (time_t)(ms / 1000u),
        .tv_nsec = (long)(ms % 1000u) * 1000000L,
    };
    (void)nanosleep(&ts, nullptr);
}

static uint32_t xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13u;
    x ^= x >> 17u;
    x ^= x << 5u;
    *s = x;
    return x;
}

// ============================================================================
// 1. Pure C23 Codec, Quaternion, F16, Endpoint & Corrupt-Input Tests
// ============================================================================
static void test_codec_and_proto(void) {
    // IEEE-754 f16 round-trip
    const float vals[] = { 0.0f, -0.0f, 1.0f, -1.0f, 0.25f, 3.14159f, -42.5f, 1234.0f, 65000.0f, 1.0e-5f };
    for (size_t i = 0u; i < sizeof(vals) / sizeof(vals[0]); ++i) {
        uint16_t h = sim_f32_to_f16(vals[i]);
        float    r = sim_f16_to_f32(h);
        CHECK(isfinite(r));
        float tol = fmaxf(fabsf(vals[i]) * 2.0e-3f, 2.0e-5f);
        CHECK(fabsf(r - vals[i]) <= tol);
    }
    // Overflow clamps to finite 65504.0 (never Inf)
    CHECK(isfinite(sim_f16_to_f32(sim_f32_to_f16(1.0e9f))));
    CHECK(isfinite(sim_f16_to_f32(sim_f32_to_f16(-1.0e9f))));

    // Smallest-3 quaternion accuracy across 1000 random rotations
    uint32_t rng = 0x12345678u;
    float max_ang_err = 0.0f;
    for (int i = 0; i < 1000; ++i) {
        float q[4];
        for (int k = 0; k < 4; ++k) {
            q[k] = ((float)(xorshift32(&rng) & 0xFFFFu) / 32767.5f) - 1.0f;
        }
        float n = sqrtf(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
        for (int k = 0; k < 4; ++k) q[k] /= n;
        int16_t s3[3] = {0};
        uint32_t drop = sim_pack_quat_s3(q, s3);
        float uq[4] = {0};
        sim_unpack_quat_s3(s3, drop, uq);
        double dot = (double)q[0]*uq[0] + (double)q[1]*uq[1] + (double)q[2]*uq[2] + (double)q[3]*uq[3];
        double sgn = (dot < 0.0) ? -1.0 : 1.0;
        double d2 = 0.0;
        for (int k = 0; k < 4; ++k) {
            double diff = (double)q[k] - sgn * (double)uq[k];
            d2 += diff * diff;
        }
        float ang = (float)(2.0 * asin(fmin(1.0, 0.5 * sqrt(d2))));
        if (ang > max_ang_err) max_ang_err = ang;
    }
    CHECK(max_ang_err < 1.5e-4f);

    // Hybrid Zero-RLE + LZ77 + XOR-delta compression tests
    const size_t nbytes = 128u * 1024u;
    uint8_t *raw  = calloc(1u, nbytes);
    uint8_t *prev = calloc(1u, nbytes);
    uint8_t *dlt  = calloc(1u, nbytes);
    size_t   cap  = sim_lz_compress_bound(nbytes);
    uint8_t *comp = malloc(cap);
    uint8_t *dec  = malloc(nbytes);
    CHECK(raw != nullptr && prev != nullptr && dlt != nullptr && comp != nullptr && dec != nullptr);

    // (a) All-zero 128 KiB -> ultra-high compression ratio (> 1000x!)
    size_t csz = sim_lz_compress(raw, nbytes, comp, cap);
    CHECK(csz > 0u && csz < 64u);
    size_t dsz = 0u;
    CHECK(sim_lz_decompress(comp, csz, dec, nbytes, &dsz) == 0 && dsz == nbytes);
    CHECK(memcmp(raw, dec, nbytes) == 0);

    // (b) Physics-like XOR-delta (85% unchanged + 15% active wave zone)
    for (size_t i = 0u; i < nbytes; ++i) prev[i] = (uint8_t)(i * 37u + (i >> 5u));
    memcpy(raw, prev, nbytes);
    for (size_t i = 20000u; i < 38000u; ++i) raw[i] ^= (uint8_t)((i * 13u) & 0xFFu);
    sim_xor_delta(dlt, raw, prev, nbytes);
    csz = sim_lz_compress(dlt, nbytes, comp, cap);
    CHECK(csz > 0u && csz < nbytes / 4u);
    CHECK(sim_lz_decompress(comp, csz, dec, nbytes, &dsz) == 0 && dsz == nbytes);
    sim_xor_delta(dec, dec, prev, nbytes);
    CHECK(memcmp(raw, dec, nbytes) == 0);

    // (c) Random incompressible bytes
    for (size_t i = 0u; i < nbytes; ++i) raw[i] = (uint8_t)(xorshift32(&rng) & 0xFFu);
    csz = sim_lz_compress(raw, nbytes, comp, cap);
    CHECK(csz > 0u && csz <= cap);
    CHECK(sim_lz_decompress(comp, csz, dec, nbytes, &dsz) == 0 && dsz == nbytes);
    CHECK(memcmp(raw, dec, nbytes) == 0);

    // (d) 16-bit ZigZag planar delta + SoA byte-plane transpose on 14B GranWireDynBody
    {
        const size_t nb = 4096u;
        const size_t sz = nb * sizeof(GranWireDynBody);
        GranWireDynBody *b0 = calloc(nb, sizeof(GranWireDynBody));
        GranWireDynBody *b1 = calloc(nb, sizeof(GranWireDynBody));
        uint8_t *enc  = malloc(sz);
        uint8_t *dec2 = malloc(sz);
        size_t   pcap = sim_lz_compress_bound(sz);
        uint8_t *pcomp = malloc(pcap);
        CHECK(b0 != nullptr && b1 != nullptr && enc != nullptr && dec2 != nullptr && pcomp != nullptr);
        for (size_t i = 0u; i < nb; ++i) {
            float x = -0.09f + 0.18f * ((float)(i % 64u) / 63.0f);
            float y =  0.01f + 0.30f * ((float)(i / 64u) / 63.0f);
            float z = -0.09f + 0.18f * ((float)((i * 7u) % 64u) / 63.0f);
            b0[i].pos_q[0]   = sim_pack_box_xz(x);
            b0[i].pos_q[1]   = sim_pack_box_y(y);
            b0[i].pos_q[2]   = sim_pack_box_xz(z);
            b0[i].quat_s3[0] = (int16_t)((int)(i * 19u) % 20000 - 10000);
            b0[i].quat_s3[1] = (int16_t)((int)(i * 31u) % 20000 - 10000);
            b0[i].quat_s3[2] = (int16_t)((int)(i * 47u) % 20000 - 10000);
            b0[i].load_u8    = (uint8_t)(i & 31u);
            b0[i].meta_u8    = (uint8_t)(i & 31u);
            // Small physically realistic 1-frame step (pos +- 0.2 mm, small quat delta)
            b1[i] = b0[i];
            b1[i].pos_q[0]   = (uint16_t)(b0[i].pos_q[0] + (uint16_t)((int)(i % 11u) - 5));
            b1[i].pos_q[1]   = (uint16_t)(b0[i].pos_q[1] - (uint16_t)(i % 9u));
            b1[i].quat_s3[0] = (int16_t)(b0[i].quat_s3[0] + (int16_t)((int)(i % 7u) - 3));
        }
        // Keyframe planar round-trip
        sim_planar_encode(enc, (const uint8_t *)b0, nullptr, sz, sizeof(GranWireDynBody));
        sim_planar_decode(dec2, enc, nullptr, sz, sizeof(GranWireDynBody));
        CHECK(memcmp(b0, dec2, sz) == 0);
        // Delta planar + Zero-RLE/LZ77 compression (high byte planes collapse to zeros -> >3x!)
        sim_planar_encode(enc, (const uint8_t *)b1, (const uint8_t *)b0, sz, sizeof(GranWireDynBody));
        size_t pcsz = sim_lz_compress(enc, sz, pcomp, pcap);
        CHECK(pcsz > 0u && pcsz < sz / 3u);
        size_t pdsz = 0u;
        CHECK(sim_lz_decompress(pcomp, pcsz, enc, sz, &pdsz) == 0 && pdsz == sz);
        sim_planar_decode(dec2, enc, (const uint8_t *)b0, sz, sizeof(GranWireDynBody));
        CHECK(memcmp(b1, dec2, sz) == 0);
        // Box quantization precision check (< 15 um)
        CHECK(fabsf(sim_unpack_box_xz(sim_pack_box_xz(-0.0875f)) - (-0.0875f)) < 1.0e-5f);
        CHECK(fabsf(sim_unpack_box_y(sim_pack_box_y(0.4125f)) - 0.4125f) < 1.5e-5f);
        free(b0); free(b1); free(enc); free(dec2); free(pcomp);
    }

    // (e) Corrupt / truncated LZ streams cleanly rejected without OOB
    const uint8_t bad1[] = { 0xFFu, 0x05u };               // truncated zero-RLE
    const uint8_t bad2[] = { 0xFFu, 0x00u, 0x00u };        // zero-length zero-RLE
    const uint8_t bad3[] = { 0x80u, 0x10u, 0x00u };        // match past start of output
    const uint8_t bad4[] = { 0x05u, 0xAAu, 0xBBu };        // truncated literal run
    CHECK(sim_lz_decompress(bad1, sizeof(bad1), dec, 64u, &dsz) != 0);
    CHECK(sim_lz_decompress(bad2, sizeof(bad2), dec, 64u, &dsz) != 0);
    CHECK(sim_lz_decompress(bad3, sizeof(bad3), dec, 64u, &dsz) != 0);
    CHECK(sim_lz_decompress(bad4, sizeof(bad4), dec, 64u, &dsz) != 0);

    free(raw); free(prev); free(dlt); free(comp); free(dec);

    // Endpoint parser checks
    char host[64]; uint16_t port = 0u;
    CHECK(sim_net_parse_endpoint("127.0.0.1:7777", host, sizeof(host), &port) == 0 &&
          strcmp(host, "127.0.0.1") == 0 && port == 7777u);
    CHECK(sim_net_parse_endpoint(":9001", host, sizeof(host), &port) == 0 &&
          strcmp(host, "127.0.0.1") == 0 && port == 9001u);
    CHECK(sim_net_parse_endpoint("8123", host, sizeof(host), &port) == 0 &&
          strcmp(host, "127.0.0.1") == 0 && port == 8123u);
    CHECK(sim_net_parse_endpoint("h100.cloud.internal:7788", host, sizeof(host), &port) == 0 &&
          strcmp(host, "h100.cloud.internal") == 0 && port == 7788u);
    CHECK(sim_net_parse_endpoint("127.0.0.1:0", host, sizeof(host), &port) != 0);
    CHECK(sim_net_parse_endpoint("127.0.0.1:70000", host, sizeof(host), &port) != 0);
    CHECK(sim_net_parse_endpoint("", host, sizeof(host), &port) != 0);

    printf("  [PASS] T1: Pure C23 codec (f16, s3-quat max_err=%.2e rad, Zero-RLE+LZ77, fuzz-reject, parser)\n",
           max_ang_err);
}

// ============================================================================
// 2. Raw Linux io_uring Loopback TCP Accept/Connect/Send/Recv/Timeout Test
// ============================================================================
typedef struct LoopbackPeerArg {
    uint16_t port;
    size_t   payload_len;
    uint64_t expected_hash;
    int      rc;
} LoopbackPeerArg;

static int loopback_peer_fn(void *arg) {
    LoopbackPeerArg *a = (LoopbackPeerArg *)arg;
    UringNet ring = {0};
    if (uring_net_init(&ring, 32u) != 0) { a->rc = -1; return -1; }
    int fd = uring_net_connect_tcp(&ring, "127.0.0.1", a->port, 3000u);
    if (fd < 0) { uring_net_shutdown(&ring); a->rc = fd; return -1; }

    uint8_t *buf = malloc(a->payload_len);
    for (size_t i = 0u; i < a->payload_len; ++i) buf[i] = (uint8_t)((i * 73u + 19u) & 0xFFu);
    int rc = sim_net_send_msg(&ring, fd, SIM_MSG_FRAME_STATE, 42u, 0u,
                              buf, (uint32_t)a->payload_len, 5000u);
    free(buf);

    SimNetHdr ack = {0};
    uint8_t *abuf = nullptr; size_t acap = 0u;
    if (rc == 0) {
        rc = sim_net_recv_msg(&ring, fd, &ack, &abuf, &acap, 5000u);
        if (rc == 0 && ack.msg_type != SIM_MSG_PONG) rc = -EPROTO;
    }
    free(abuf);
    (void)close(fd);
    uring_net_shutdown(&ring);
    a->rc = rc;
    return rc;
}

static void test_raw_uring_tcp(void) {
    UringNet srv_ring = {0};
    CHECK(uring_net_init(&srv_ring, 32u) == 0);

    uint16_t port = 0u;
    int lfd = uring_net_listen_tcp("127.0.0.1", 0u, &port);
    CHECK(lfd >= 0 && port > 0u);

    // Verify IORING_OP_LINK_TIMEOUT works with zero poll/epoll
    int tmo_rc = uring_net_accept_tcp(&srv_ring, lfd, 40u);
    CHECK(tmo_rc == -ETIMEDOUT);

    const size_t plen = 512u * 1024u;
    uint8_t *expected = malloc(plen);
    for (size_t i = 0u; i < plen; ++i) expected[i] = (uint8_t)((i * 73u + 19u) & 0xFFu);

    LoopbackPeerArg parg = {
        .port          = port,
        .payload_len   = plen,
        .expected_hash = sim_fnv1a64(expected, plen),
        .rc            = -999,
    };
    thrd_t thr;
    CHECK(thrd_create(&thr, loopback_peer_fn, &parg) == thrd_success);

    int cfd = uring_net_accept_tcp(&srv_ring, lfd, 3000u);
    CHECK(cfd >= 0);

    SimNetHdr hdr = {0};
    uint8_t *rbuf = nullptr; size_t rcap = 0u;
    if (cfd >= 0) {
        CHECK(sim_net_recv_msg(&srv_ring, cfd, &hdr, &rbuf, &rcap, 5000u) == 0);
        CHECK(hdr.msg_type == SIM_MSG_FRAME_STATE);
        CHECK(hdr.seq == 42u);
        CHECK(hdr.payload_len == plen);
        CHECK(rbuf != nullptr && memcmp(rbuf, expected, plen) == 0);

        SimNetPing pong = { .client_ns = 123u, .server_ns = 456u };
        CHECK(sim_net_send_msg(&srv_ring, cfd, SIM_MSG_PONG, 1u, 0u, &pong, sizeof(pong), 3000u) == 0);
        (void)close(cfd);
    }

    int trc = 0;
    CHECK(thrd_join(thr, &trc) == thrd_success);
    CHECK(parg.rc == 0);

    free(rbuf);
    free(expected);
    (void)close(lfd);
    uring_net_shutdown(&srv_ring);
    printf("  [PASS] T2: Raw io_uring TCP accept/connect/512KiB framed send+recv + LINK_TIMEOUT\n");
}

// ============================================================================
// 3. ELF & Symbol Purity Audit of Headless bin/sim_server
// ============================================================================
static void test_server_elf_purity(const char *server_bin) {
    char cmd[512];
    snprintf(cmd, sizeof(cmd), "readelf -d '%s' 2>&1", server_bin);
    FILE *fp = popen(cmd, "r");
    CHECK(fp != nullptr);
    if (fp != nullptr) {
        bool saw_vulkan = false;
        char line[512];
        while (fgets(line, sizeof(line), fp) != nullptr) {
            if (strstr(line, "(NEEDED)") == nullptr) continue;
            if (strstr(line, "libvulkan.so") != nullptr) saw_vulkan = true;
            // Zero wrapper libraries, zero GUI/display/font libraries!
            CHECK(strstr(line, "liburing")   == nullptr);
            CHECK(strstr(line, "wayland")    == nullptr);
            CHECK(strstr(line, "xkbcommon")  == nullptr);
            CHECK(strstr(line, "freetype")   == nullptr);
            CHECK(strstr(line, "harfbuzz")   == nullptr);
            CHECK(strstr(line, "fontconfig") == nullptr);
            CHECK(strstr(line, "liblz4")     == nullptr);
            CHECK(strstr(line, "libzstd")    == nullptr);
            CHECK(strstr(line, "libuv")      == nullptr);
            CHECK(strstr(line, "libevent")   == nullptr);
            CHECK(strstr(line, "libX11")     == nullptr);
            CHECK(strstr(line, "libxcb")     == nullptr);
        }
        CHECK(pclose(fp) == 0);
        CHECK(saw_vulkan);
    }

    snprintf(cmd, sizeof(cmd), "nm -u '%s' 2>&1", server_bin);
    fp = popen(cmd, "r");
    CHECK(fp != nullptr);
    if (fp != nullptr) {
        static const char *const k_banned[] = {
            "epoll_create", "epoll_create1", "epoll_ctl", "epoll_wait", "epoll_pwait",
            "poll@", "ppoll@", "select@", "pselect@",
            "io_uring_queue_init", "io_uring_submit", "io_uring_wait_cqe",
            "vkCreateWaylandSurfaceKHR", "vkCreateSwapchainKHR",
            "vkAcquireNextImageKHR", "vkQueuePresentKHR",
            "wl_display_connect",
        };
        char line[512];
        while (fgets(line, sizeof(line), fp) != nullptr) {
            for (size_t i = 0u; i < sizeof(k_banned) / sizeof(k_banned[0]); ++i) {
                if (strstr(line, k_banned[i]) != nullptr) {
                    fprintf(stderr, "FAIL: forbidden symbol '%s' in %s (line: %s)",
                            k_banned[i], server_bin, line);
                    s_fails++;
                }
            }
        }
        CHECK(pclose(fp) == 0);
    }
    printf("  [PASS] T3: ELF & symbol purity of %s (0 epoll/poll/select/liburing/WSI/libwayland/GUI)\n",
           server_bin);
}

// ============================================================================
// 4. Live 3-Layer Remote GPU Compute Session Tests (granbox, concrete, rve)
// ============================================================================
static pid_t spawn_sim_server(const char *server_bin, const char *port_file, uint16_t *out_port) {
    (void)unlink(port_file);
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        char pf_arg[256];
        snprintf(pf_arg, sizeof(pf_arg), "--port-file=%s", port_file);
        execl(server_bin, server_bin,
              "--bind=127.0.0.1", "--port=0", "--fps=0", "--once", "--quiet", pf_arg,
              (char *)nullptr);
        _exit(127);
    }

    uint64_t deadline = uring_net_now_ns() + 15000000000ull;
    while (uring_net_now_ns() < deadline) {
        FILE *fp = fopen(port_file, "rb");
        if (fp != nullptr) {
            unsigned p = 0u;
            int got = fscanf(fp, "%u", &p);
            fclose(fp);
            if (got == 1 && p >= 1u && p <= 65535u) {
                *out_port = (uint16_t)p;
                return pid;
            }
        }
        int ws = 0;
        if (waitpid(pid, &ws, WNOHANG) == pid) {
            return -1;
        }
        sleep_ms(10u);
    }
    (void)kill(pid, SIGKILL);
    (void)waitpid(pid, nullptr, 0);
    return -1;
}

static void reap_server(pid_t pid, const char *port_file) {
    if (pid > 0) {
        int ws = 0;
        uint64_t deadline = uring_net_now_ns() + 5000000000ull;
        bool reaped = false;
        while (uring_net_now_ns() < deadline) {
            if (waitpid(pid, &ws, WNOHANG) == pid) {
                reaped = true;
                break;
            }
            sleep_ms(10u);
        }
        if (!reaped) {
            (void)kill(pid, SIGTERM);
            (void)waitpid(pid, &ws, 0);
        }
        CHECK(WIFEXITED(ws) && WEXITSTATUS(ws) == 0);
    }
    (void)unlink(port_file);
}

static void test_remote_granbox(const char *server_bin) {
    char pfile[128];
    snprintf(pfile, sizeof(pfile), "/tmp/sim_net_gran_%d.port", (int)getpid());
    uint16_t port = 0u;
    pid_t spid = spawn_sim_server(server_bin, pfile, &port);
    CHECK(spid > 0 && port > 0u);
    if (spid <= 0) return;

    SimNetConfig cfg = {
        .sim_kind        = SIM_KIND_GRANBOX,
        .solver          = GRAN_SOLVER_NSA,
        .seed            = 1u,
        .substeps        = 4u,
        .count_or_grid   = 500u,
        .material_preset = GRAN_DROP_MIXED,
        .load_mode       = 0u,
    };
    SimNetClient cli = {0};
    CHECK(sim_client_start(&cli, "127.0.0.1", port, &cfg) == 0);
    CHECK(sim_client_wait_scene(&cli, 10000u));
    CHECK(sim_client_wait_frame(&cli, 3u, 10000u));

    uint32_t sseq = 0u, fseq = 0u;
    SimNetSceneHdr sh = {0};
    uint8_t *sbuf = nullptr; size_t scap = 0u;
    CHECK(sim_client_copy_scene(&cli, &sseq, &sh, &sbuf, &scap));
    CHECK(sh.sim_kind == SIM_KIND_GRANBOX && sh.item_count == 500u &&
          sh.static_bytes == GRAN_SHAPE_COUNT * sizeof(GranShapeSpecGpu) + 500u * sizeof(GranWireStaticBody));

    SimNetFrameHdr fh1 = {0};
    uint8_t *tbuf = nullptr, *wbuf = nullptr; size_t tcap = 0u, wcap = 0u;
    CHECK(sim_client_copy_frame(&cli, &fseq, &fh1, &tbuf, &tcap, &wbuf, &wcap));
    CHECK(fh1.item_count == 500u && fh1.raw_wire_bytes == 500u * sizeof(GranWireDynBody));
    CHECK((fh1.wire_flags & SIM_WIRE_FLAG_COMPACT_DYN) != 0u);
    CHECK((fh1.wire_flags & SIM_WIRE_FLAG_PLANAR) != 0u);
    CHECK(fh1.step_counter >= 4u);

    // Live PING + live solver switch NSA -> MLA + 40 Hz vibration on remote GPU!
    CHECK(sim_client_send_ping(&cli) == 0);
    cfg.solver    = GRAN_SOLVER_MLA;
    cfg.load_mode = 1u; // vibrate on
    cfg.flags     = SIM_CFG_FLAG_RESET;
    CHECK(sim_client_send_config(&cli, &cfg) == 0);

    // Wait for server to rebuild scene (scene_gen >= 2) and emit new frames
    uint64_t deadline = uring_net_now_ns() + 10000000000ull;
    bool saw_rebuilt = false;
    while (uring_net_now_ns() < deadline) {
        if (sim_client_copy_scene(&cli, &sseq, &sh, &sbuf, &scap) && sh.scene_gen >= 2u) {
            saw_rebuilt = true;
            break;
        }
        sleep_ms(5u);
    }
    CHECK(saw_rebuilt);
    CHECK(sh.solver == GRAN_SOLVER_MLA && sh.load_mode == 1u);
    CHECK(sim_client_wait_frame(&cli, fseq + 2u, 10000u));

    SimNetStats st = {0};
    sim_client_get_stats(&cli, &st);
    CHECK(st.connected && !st.has_error);
    CHECK(st.frames_rx >= 5u);
    CHECK(st.total_wire_bytes > 0u && st.total_raw_bytes > 0u);
    CHECK(st.rtt_ms >= 0.0f && st.rtt_ms < 500.0f);

    double ratio = (double)(st.frames_rx * (500u * sizeof(GranBodyGpu))) / (double)st.total_wire_bytes;
    printf("  [PASS] T4a: Live remote granbox (NSA->MLA+vibe): frames=%u effective_wire_compression=%.2fx gpu=%.2fms rtt=%.2fms\n",
           st.frames_rx, ratio, st.last_server_gpu_ms, st.rtt_ms);

    (void)sim_client_send_control(&cli, SIM_CTRL_SHUTDOWN, 0u);
    sleep_ms(20u);
    sim_client_stop(&cli);
    free(sbuf); free(tbuf); free(wbuf);
    reap_server(spid, pfile);
}

static void test_remote_concrete(const char *server_bin) {
    char pfile[128];
    snprintf(pfile, sizeof(pfile), "/tmp/sim_net_conc_%d.port", (int)getpid());
    uint16_t port = 0u;
    pid_t spid = spawn_sim_server(server_bin, pfile, &port);
    CHECK(spid > 0 && port > 0u);
    if (spid <= 0) return;

    SimNetConfig cfg = {
        .sim_kind        = SIM_KIND_CONCRETE,
        .solver          = CONCRETE_SOLVER_ENGRAM_NSA,
        .seed            = 42u,
        .substeps        = 8u,
        .count_or_grid   = 16u,
        .grid_nx         = 16u,
        .grid_ny         = 16u,
        .grid_nz         = 16u,
        .material_preset = PRESET_STANDARD,
        .load_mode       = LOAD_ACOUSTIC_PULSE,
        .target_kn       = 100.0f,
    };
    SimNetClient cli = {0};
    CHECK(sim_client_start(&cli, "127.0.0.1", port, &cfg) == 0);
    CHECK(sim_client_wait_scene(&cli, 10000u));
    CHECK(sim_client_wait_frame(&cli, 4u, 10000u));

    uint32_t sseq = 0u, fseq = 0u;
    SimNetSceneHdr sh = {0};
    uint8_t *sbuf = nullptr; size_t scap = 0u;
    CHECK(sim_client_copy_scene(&cli, &sseq, &sh, &sbuf, &scap));
    CHECK(sh.sim_kind == SIM_KIND_CONCRETE && sh.item_count == 16u * 16u * 16u);
    CHECK(sh.static_bytes == PHASE_COUNT * sizeof(ConcreteMatGpu));
    ConcreteMatGpu std_mats[PHASE_COUNT] = {0};
    memcpy(std_mats, sbuf, sizeof(std_mats));

    SimNetFrameHdr fh = {0};
    uint8_t *tbuf = nullptr, *wbuf = nullptr; size_t tcap = 0u, wcap = 0u;
    CHECK(sim_client_copy_frame(&cli, &fseq, &fh, &tbuf, &tcap, &wbuf, &wcap));
    CHECK(fh.item_count == 4096u && fh.raw_wire_bytes == 4096u * sizeof(ConcreteWireParticle));
    CHECK((fh.wire_flags & SIM_WIRE_FLAG_PLANAR) != 0u);
    ConcreteSensorGpu sen = {0};
    memcpy(&sen, tbuf, sizeof(sen));
    CHECK(sen.step_counter >= 16u && sen.max_pressure_kpa_u > 0u);

    // LIVE material switch: Standard C30 -> High-Strength UHPC + 250 kN!
    cfg.material_preset = PRESET_HIGH_STRENGTH;
    cfg.target_kn       = 250.0f;
    cfg.flags           = SIM_CFG_FLAG_RESET;
    CHECK(sim_client_send_config(&cli, &cfg) == 0);

    uint64_t deadline = uring_net_now_ns() + 10000000000ull;
    bool saw_uhpc = false;
    while (uring_net_now_ns() < deadline) {
        if (sim_client_copy_scene(&cli, &sseq, &sh, &sbuf, &scap) && sh.scene_gen >= 2u) {
            saw_uhpc = true;
            break;
        }
        sleep_ms(5u);
    }
    CHECK(saw_uhpc);
    CHECK(sh.material_preset == PRESET_HIGH_STRENGTH);
    ConcreteMatGpu uhpc_mats[PHASE_COUNT] = {0};
    memcpy(uhpc_mats, sbuf, sizeof(uhpc_mats));
    CHECK(uhpc_mats[PHASE_CEMENT].young_E > std_mats[PHASE_CEMENT].young_E);

    CHECK(sim_client_wait_frame(&cli, fseq + 2u, 10000u));
    SimNetStats st = {0};
    sim_client_get_stats(&cli, &st);
    CHECK(st.connected && !st.has_error);

    double raw_gpu_frame = (double)(4096u * (sizeof(ConcreteParticleGpu) + sizeof(ConcreteFieldGpu)));
    double ratio = ((double)st.frames_rx * raw_gpu_frame) / (double)st.total_wire_bytes;
    printf("  [PASS] T4b: Live remote concrete 16^3 (std->UHPC live material): frames=%u effective_wire_compression=%.2fx gpu=%.2fms\n",
           st.frames_rx, ratio, st.last_server_gpu_ms);

    (void)sim_client_send_control(&cli, SIM_CTRL_SHUTDOWN, 0u);
    sleep_ms(20u);
    sim_client_stop(&cli);
    free(sbuf); free(tbuf); free(wbuf);
    reap_server(spid, pfile);
}

static void test_remote_rve(const char *server_bin) {
    char pfile[128];
    snprintf(pfile, sizeof(pfile), "/tmp/sim_net_rve_%d.port", (int)getpid());
    uint16_t port = 0u;
    pid_t spid = spawn_sim_server(server_bin, pfile, &port);
    CHECK(spid > 0 && port > 0u);
    if (spid <= 0) return;

    SimNetConfig cfg = {
        .sim_kind        = SIM_KIND_CONCRETE_RVE,
        .solver          = 0u,
        .seed            = 7u,
        .substeps        = 4u,
        .count_or_grid   = 0u, // Level 0
        .grid_nx         = 1u,
        .grid_ny         = 1u,
        .grid_nz         = 1u,
        .material_preset = RVE_BINDER_WEAK,
        .load_mode       = RVE_LOAD_UNIAXIAL_COMP,
        .adhesion_sand   = 0.25f,
        .adhesion_stone  = 0.25f,
    };
    SimNetClient cli = {0};
    CHECK(sim_client_start(&cli, "127.0.0.1", port, &cfg) == 0);
    CHECK(sim_client_wait_scene(&cli, 10000u));
    CHECK(sim_client_wait_frame(&cli, 3u, 10000u));

    uint32_t sseq = 0u, fseq = 0u;
    SimNetSceneHdr sh = {0};
    CHECK(sim_client_copy_scene(&cli, &sseq, &sh, nullptr, nullptr));
    CHECK(sh.sim_kind == SIM_KIND_CONCRETE_RVE && sh.item_count == 1728u && sh.aux_count == 7u);
    CHECK(sh.material_preset == RVE_BINDER_WEAK);

    SimNetFrameHdr fh = {0};
    uint8_t *tbuf = nullptr, *wbuf = nullptr; size_t tcap = 0u, wcap = 0u;
    CHECK(sim_client_copy_frame(&cli, &fseq, &fh, &tbuf, &tcap, &wbuf, &wcap));
    CHECK(fh.raw_wire_bytes == 7u * sizeof(RveWireGrain) + 1728u * sizeof(RveWireNode));

    // LIVE material + ITZ adhesion + load mode switch: weak -> powerful + strong ITZ + triaxial!
    cfg.material_preset = RVE_BINDER_POWERFUL;
    cfg.load_mode       = RVE_LOAD_TRIAXIAL;
    cfg.adhesion_sand   = 0.95f;
    cfg.adhesion_stone  = 0.95f;
    cfg.flags           = SIM_CFG_FLAG_RESET;
    CHECK(sim_client_send_config(&cli, &cfg) == 0);

    uint64_t deadline = uring_net_now_ns() + 10000000000ull;
    bool saw_pow = false;
    while (uring_net_now_ns() < deadline) {
        if (sim_client_copy_scene(&cli, &sseq, &sh, nullptr, nullptr) && sh.scene_gen >= 2u) {
            saw_pow = true;
            break;
        }
        sleep_ms(5u);
    }
    CHECK(saw_pow);
    CHECK(sh.material_preset == RVE_BINDER_POWERFUL && sh.load_mode == RVE_LOAD_TRIAXIAL);
    CHECK(sh.adhesion_stone > 0.90f && sh.adhesion_sand > 0.90f);

    // Pause + Single-Step verification
    CHECK(sim_client_send_control(&cli, SIM_CTRL_PAUSE, 0u) == 0);
    sleep_ms(40u);
    SimNetStats st_p = {0};
    sim_client_get_stats(&cli, &st_p);
    uint32_t pre_step = st_p.frames_rx;
    CHECK(sim_client_send_control(&cli, SIM_CTRL_SINGLE_STEP, 2u) == 0);
    CHECK(sim_client_wait_frame(&cli, pre_step + 1u, 5000u));

    SimNetStats st = {0};
    sim_client_get_stats(&cli, &st);
    CHECK(st.connected && !st.has_error);

    double raw_gpu_frame = (double)(7u * sizeof(RveGrainGpu) + 1728u * (sizeof(RveNodeGpu) + sizeof(RveFieldGpu)));
    double ratio = ((double)st.frames_rx * raw_gpu_frame) / (double)st.total_wire_bytes;
    printf("  [PASS] T4c: Live remote concrete_rve (weak->powerful+strong ITZ+triaxial+step): frames=%u effective_wire_compression=%.2fx gpu=%.2fms\n",
           st.frames_rx, ratio, st.last_server_gpu_ms);

    (void)sim_client_send_control(&cli, SIM_CTRL_SHUTDOWN, 0u);
    sleep_ms(20u);
    sim_client_stop(&cli);
    free(tbuf); free(wbuf);
    reap_server(spid, pfile);
}

// ============================================================================
// 5. Layer-3 Local Vulkan 1.4 SimGpuUploadRing Transfer & SyncVal Verification
// ============================================================================
static void test_client_upload_ring_vulkan(void) {
    VulkanContext vk = {0};
    CHECK(vulkan_context_init(&vk) == VULKAN_SUCCESS);
    if (!vk.is_initialized) return;
    CHECK(bda_system_init(&vk) == 0);

    const VkDeviceSize sz = 4096u * sizeof(GranBodyGpu);
    SimGpuUploadRing ring = {0};
    DaBuffer dst = {0};
    CHECK(sim_upload_ring_init(&vk, &ring, sz) == 0);
    CHECK(da_buffer_create(&vk, sz,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                           true, &dst) == 0);

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool        = vk.cmd_pool,
        .level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1u,
    };
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    CHECK(vkAllocateCommandBuffers(vk.device, &cbai, &cmd) == VK_SUCCESS);
    CHECK(vkCreateFence(vk.device, &fci, nullptr, &fence) == VK_SUCCESS);

    for (uint32_t f = 0u; f < 6u; ++f) {
        uint32_t slot = 0u;
        uint32_t *ptr = (uint32_t *)sim_upload_ring_claim(&ring, VK_NULL_HANDLE, 0u, &slot);
        CHECK(ptr != nullptr);
        if (ptr != nullptr) {
            ptr[0] = 0xCAFE0000u + f;
            ptr[1023] = 0xBEEF0000u + f;
        }
        VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        CHECK(vkResetFences(vk.device, 1u, &fence) == VK_SUCCESS);
        CHECK(vkResetCommandBuffer(cmd, 0u) == VK_SUCCESS);
        CHECK(vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS);
        sim_upload_ring_copy(&ring, slot, cmd, 0u, &dst, 0u, sz);
        sim_upload_ring_barrier_to_draw(cmd);
        VkMemoryBarrier2 to_host = {
            .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask  = VK_PIPELINE_STAGE_2_COPY_BIT,
            .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask  = VK_PIPELINE_STAGE_2_HOST_BIT,
            .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
        };
        VkDependencyInfo dep = {
            .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1u,
            .pMemoryBarriers    = &to_host,
        };
        vkCmdPipelineBarrier2(cmd, &dep);
        CHECK(vkEndCommandBuffer(cmd) == VK_SUCCESS);

        VkCommandBufferSubmitInfo cbi = {
            .sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
            .commandBuffer = cmd,
        };
        VkSubmitInfo2 si = {
            .sType                  = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
            .commandBufferInfoCount = 1u,
            .pCommandBufferInfos    = &cbi,
        };
        CHECK(vkQueueSubmit2(vk.queues.graphics_queue, 1u, &si, fence) == VK_SUCCESS);
        CHECK(vkWaitForFences(vk.device, 1u, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);

        const uint32_t *out = (const uint32_t *)dst.map;
        CHECK(out != nullptr && out[0] == (0xCAFE0000u + f) && out[1023] == (0xBEEF0000u + f));
    }

    (void)vkDeviceWaitIdle(vk.device);
    vkDestroyFence(vk.device, fence, nullptr);
    vkFreeCommandBuffers(vk.device, vk.cmd_pool, 1u, &cmd);
    da_buffer_destroy(&vk, &dst);
    sim_upload_ring_shutdown(&ring);
    vulkan_context_shutdown(&vk);
    printf("  [PASS] T5: Layer-3 Vulkan 1.4 SimGpuUploadRing 6-frame Sync2 transfer/barrier verified\n");
}

// ============================================================================
// 6. Multi-Client Live Spectator Broadcast & Authenticated Admin Control Plane
// ============================================================================
static pid_t spawn_sim_server_admin(const char *server_bin, const char *port_file,
                                    const char *admin_token, uint16_t *out_port) {
    (void)unlink(port_file);
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        char pf_arg[256];
        char tok_arg[128];
        snprintf(pf_arg, sizeof(pf_arg), "--port-file=%s", port_file);
        snprintf(tok_arg, sizeof(tok_arg), "--admin-token=%s", admin_token);
        execl(server_bin, server_bin,
              "--bind=127.0.0.1", "--port=0", "--fps=0", "--max-spectators=4",
              "--quiet", pf_arg, tok_arg, (char *)nullptr);
        _exit(127);
    }

    uint64_t deadline = uring_net_now_ns() + 15000000000ull;
    while (uring_net_now_ns() < deadline) {
        FILE *fp = fopen(port_file, "rb");
        if (fp != nullptr) {
            unsigned p = 0u;
            int got = fscanf(fp, "%u", &p);
            fclose(fp);
            if (got == 1 && p >= 1u && p <= 65535u) {
                *out_port = (uint16_t)p;
                return pid;
            }
        }
        int ws = 0;
        if (waitpid(pid, &ws, WNOHANG) == pid) return -1;
        sleep_ms(10u);
    }
    (void)kill(pid, SIGKILL);
    (void)waitpid(pid, nullptr, 0);
    return -1;
}

static void test_spectator_and_admin_control(const char *server_bin) {
    char pfile[128];
    snprintf(pfile, sizeof(pfile), "/tmp/sim_net_admin_%d.port", (int)getpid());
    const char *secret = "v04_iris_xe_admin_token";
    uint16_t port = 0u;
    pid_t spid = spawn_sim_server_admin(server_bin, pfile, secret, &port);
    CHECK(spid > 0 && port > 0u);
    if (spid <= 0) return;

    // 1. Verify bad admin token is rejected (-EACCES)
    SimNetAdminReq bad_req = { .op = SIM_ADMIN_HEALTH };
    snprintf(bad_req.token, sizeof(bad_req.token), "wrong_token");
    SimNetAdminResp resp = {0};
    CHECK(sim_client_admin_rpc("127.0.0.1", port, &bad_req, &resp, nullptr, 0u, 3000u) == 0);
    CHECK(resp.status == -EACCES);

    // 2. Connect Controller running granbox NSA
    SimNetConfig ctrl_cfg = {
        .sim_kind        = SIM_KIND_GRANBOX,
        .solver          = GRAN_SOLVER_NSA,
        .seed            = 11u,
        .substeps        = 4u,
        .count_or_grid   = 500u,
        .material_preset = GRAN_DROP_MIXED,
    };
    SimNetClient ctrl = {0};
    CHECK(sim_client_start(&ctrl, "127.0.0.1", port, &ctrl_cfg) == 0);
    CHECK(sim_client_wait_scene(&ctrl, 10000u));
    CHECK(sim_client_wait_frame(&ctrl, 2u, 10000u));

    // 3. Connect Live Spectator joining the SAME active GPU simulation!
    SimNetConfig spec_cfg = {
        .sim_kind = SIM_KIND_GRANBOX,
        .flags    = SIM_CFG_FLAG_SPECTATOR,
    };
    SimNetClient spec = {0};
    CHECK(sim_client_start(&spec, "127.0.0.1", port, &spec_cfg) == 0);
    CHECK(sim_client_wait_scene(&spec, 10000u));
    CHECK(sim_client_wait_frame(&spec, 2u, 10000u));

    uint32_t ss = 0u, sf = 0u;
    SimNetSceneHdr spec_sh = {0};
    SimNetFrameHdr spec_fh = {0};
    CHECK(sim_client_copy_scene(&spec, &ss, &spec_sh, nullptr, nullptr));
    CHECK(spec_sh.sim_kind == SIM_KIND_GRANBOX && spec_sh.item_count == 500u);
    CHECK(sim_client_copy_frame(&spec, &sf, &spec_fh, nullptr, nullptr, nullptr, nullptr));
    CHECK(spec_fh.item_count == 500u && spec_fh.step_counter >= 4u);

    // 4. Admin HEALTH + LIST_CLIENTS RPCs
    SimNetAdminReq req = { .op = SIM_ADMIN_LIST_CLIENTS };
    snprintf(req.token, sizeof(req.token), "%s", secret);
    SimNetClientInfo infos[8] = {0};
    CHECK(sim_client_admin_rpc("127.0.0.1", port, &req, &resp, infos, 8u, 3000u) == 0);
    CHECK(resp.status == 0);
    CHECK(resp.active_sim_kind == SIM_KIND_GRANBOX);
    CHECK(resp.client_count == 2u && resp.spectator_count == 1u && resp.controller_id != 0u);
    CHECK(resp.client_info_count == 2u);
    CHECK(resp.gpu_name[0] != '\0' && resp.total_frames >= 2u);

    uint32_t spec_id = 0u;
    for (uint32_t i = 0u; i < resp.client_info_count; ++i) {
        if (infos[i].role == SIM_ROLE_SPECTATOR) spec_id = infos[i].client_id;
    }
    CHECK(spec_id != 0u);

    // 5. Admin PAUSE + SET_FPS(30) + STEP(4)
    req.op = SIM_ADMIN_PAUSE;
    CHECK(sim_client_admin_rpc("127.0.0.1", port, &req, &resp, nullptr, 0u, 3000u) == 0);
    CHECK(resp.status == 0 && resp.paused == 1u);

    req.op   = SIM_ADMIN_SET_FPS;
    req.arg0 = 30u;
    CHECK(sim_client_admin_rpc("127.0.0.1", port, &req, &resp, nullptr, 0u, 3000u) == 0);
    CHECK(resp.status == 0 && resp.target_fps == 30u);

    SimNetStats st_pre = {0};
    sleep_ms(30u);
    sim_client_get_stats(&ctrl, &st_pre);
    req.op   = SIM_ADMIN_STEP;
    req.arg0 = 4u;
    CHECK(sim_client_admin_rpc("127.0.0.1", port, &req, &resp, nullptr, 0u, 3000u) == 0);
    CHECK(resp.status == 0);
    CHECK(sim_client_wait_frame(&ctrl, st_pre.frames_rx + 1u, 5000u));

    // 6. Admin KICK_CLIENT (kick spectator cleanly while controller stays alive!)
    req.op   = SIM_ADMIN_KICK_CLIENT;
    req.arg0 = spec_id;
    CHECK(sim_client_admin_rpc("127.0.0.1", port, &req, &resp, nullptr, 0u, 3000u) == 0);
    CHECK(resp.status == 0 && resp.spectator_count == 0u && resp.client_count == 1u);

    // 7. Admin DRAIN_SHUTDOWN -> server drains cleanly and exits 0!
    req.op   = SIM_ADMIN_DRAIN_SHUTDOWN;
    req.arg0 = 0u;
    CHECK(sim_client_admin_rpc("127.0.0.1", port, &req, &resp, nullptr, 0u, 3000u) == 0);
    CHECK(resp.status == 0);

    sim_client_stop(&spec);
    sim_client_stop(&ctrl);
    reap_server(spid, pfile);
    printf("  [PASS] T6: Multi-client Controller+Spectator broadcast & Authenticated Admin Control Plane\n");
}

int main(int argc, char **argv) {
    const char *server_bin = "build/debug/bin/sim_server";
    if (argc > 1 && argv[1] != nullptr && argv[1][0] != '\0') {
        server_bin = argv[1];
    } else {
        struct stat st = {0};
        if (stat(server_bin, &st) != 0) {
            server_bin = "build/release/bin/sim_server";
        }
    }

    printf("=== test_sim_net (server=%s) ===\n", server_bin);
    test_codec_and_proto();
    test_raw_uring_tcp();
    test_server_elf_purity(server_bin);
    test_remote_granbox(server_bin);
    test_remote_concrete(server_bin);
    test_remote_rve(server_bin);
    test_client_upload_ring_vulkan();
    test_spectator_and_admin_control(server_bin);

    if (s_fails != 0) {
        fprintf(stderr, "test_sim_net: %d failure(s)\n", s_fails);
        return 1;
    }
    printf("test_sim_net: ALL TESTS PASSED\n");
    return 0;
}
