// ============================================================================
// Standalone Headless Remote GPU Compute Server (Layer 2 — v0.4.0)
//   - Zero Wayland, zero WSI, zero libwayland, zero libxkbcommon, zero FreeType
//   - Zero liburing, zero poll, zero epoll, zero select, zero wrapper libraries
//   - Pure ISO C23 + Raw Linux 7.4 io_uring syscalls + Headless Vulkan 1.4 Compute
//   - Multi-client Controller + Live Spectators + Authenticated Admin Control Plane
//   - Dynamically serves granbox, concrete, and concrete_rve clients live!
// ============================================================================

#include "sim_net/sim_server.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern const SimServerBackend *gran_net_server_backend(void);
extern const SimServerBackend *concrete_net_server_backend(void);
extern const SimServerBackend *rve_net_server_backend(void);

static int parse_u32_exact(const char *s, uint32_t *out) {
    if (s == nullptr || s[0] == '\0' || s[0] == '-') return -1;
    errno = 0;
    char *end = nullptr;
    unsigned long v = strtoul(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v > 0xFFFFFFFFul) return -1;
    *out = (uint32_t)v;
    return 0;
}

static void print_help(void) {
    printf("Headless Vulkan 1.4 Remote Physics Compute Server (Pure C23 + Raw Linux 7.4 io_uring)\n"
           "  --bind=IP             Bind IPv4 address (default: 0.0.0.0; use 127.0.0.1 for SSH tunnel)\n"
           "  --port=PORT           TCP listen port [0..65535] (default: %u; 0 = ephemeral)\n"
           "  --fps=N               Target frame stream cap [0..1000] (default: 60; 0 = uncapped)\n"
           "  --max-spectators=N    Max simultaneous live spectators [0..7] (default: 7)\n"
           "  --admin-token=SECRET  Shared token for SIM_MSG_ADMIN_REQ (or env SIM_SERVER_ADMIN_TOKEN)\n"
           "  --once                Serve a single controller session and exit cleanly\n"
           "  --max-frames=N        Max streamed frames per session (default: 0 = unlimited)\n"
           "  --port-file=PATH      Write bound TCP port number to file once listening\n"
           "  --quiet               Suppress informational logs\n"
           "  --help, -h            Print this help and exit\n",
           (unsigned)k_sim_net_default_port);
}

int main(int argc, char **argv) {
    SimServerOpts opts = {
        .bind_ip        = "0.0.0.0",
        .port           = k_sim_net_default_port,
        .max_sessions   = 0u,
        .max_frames     = 0u,
        .target_fps     = 60u,
        .max_spectators = 7u,
        .quiet          = false,
        .admin_token    = getenv("SIM_SERVER_ADMIN_TOKEN"),
    };

    for (int i = 1; i < argc; ++i) {
        const char *a = argv[i];
        if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) {
            print_help();
            return 0;
        } else if (strncmp(a, "--bind=", 7) == 0) {
            opts.bind_ip = a + 7;
        } else if (strncmp(a, "--port=", 7) == 0) {
            uint32_t p = 0u;
            if (parse_u32_exact(a + 7, &p) != 0 || p > 65535u) {
                fprintf(stderr, "[sim_server] invalid --port='%s'\n", a + 7);
                return 1;
            }
            opts.port = (uint16_t)p;
        } else if (strncmp(a, "--fps=", 6) == 0) {
            uint32_t fps = 0u;
            if (parse_u32_exact(a + 6, &fps) != 0 || fps > 1000u) {
                fprintf(stderr, "[sim_server] invalid --fps='%s'\n", a + 6);
                return 1;
            }
            opts.target_fps = fps;
        } else if (strncmp(a, "--max-spectators=", 17) == 0) {
            uint32_t ms = 0u;
            if (parse_u32_exact(a + 17, &ms) != 0 || ms > 7u) {
                fprintf(stderr, "[sim_server] invalid --max-spectators='%s'\n", a + 17);
                return 1;
            }
            opts.max_spectators = ms;
        } else if (strncmp(a, "--admin-token=", 14) == 0) {
            opts.admin_token = a + 14;
        } else if (strcmp(a, "--once") == 0) {
            opts.max_sessions = 1u;
        } else if (strncmp(a, "--max-frames=", 13) == 0) {
            uint32_t mf = 0u;
            if (parse_u32_exact(a + 13, &mf) != 0) {
                fprintf(stderr, "[sim_server] invalid --max-frames='%s'\n", a + 13);
                return 1;
            }
            opts.max_frames = mf;
        } else if (strncmp(a, "--port-file=", 12) == 0) {
            opts.ready_port_file = a + 12;
        } else if (strcmp(a, "--quiet") == 0) {
            opts.quiet = true;
        } else {
            fprintf(stderr, "[sim_server] unknown argument: '%s'\n", a);
            return 1;
        }
    }

    const SimServerBackend *backends[3] = {
        gran_net_server_backend(),
        concrete_net_server_backend(),
        rve_net_server_backend(),
    };
    return (sim_server_run(&opts, backends, 3u) == 0) ? 0 : 1;
}
