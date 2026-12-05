#ifndef SIM_NET_SERVER_H
#define SIM_NET_SERVER_H

// ============================================================================
// Pure ISO C23 Headless Remote GPU Compute Server (Layer 2 — v0.4.0)
//   - Zero Wayland, zero WSI, zero libwayland, zero liburing, zero poll/epoll
//   - Linux 7.4 raw io_uring event loop: multishot ACCEPT + generation-tagged
//     async RECV + per-client credit-paced TX + IORING_REGISTER_SYNC_CANCEL
//   - Multi-client Session Multiplexer: 1 Controller + up to 7 Live Spectators
//   - Authenticated Live Admin Control Plane (HEALTH/LIST/PAUSE/FPS/KICK/DRAIN)
//   - Generic SimServerBackend vtable supporting granbox, concrete, concrete_rve
// ============================================================================

#include "sim_net/sim_proto.h"
#include "vulkan/bda.h"
#include "vulkan/core.h"
#include <stddef.h>
#include <stdint.h>

typedef struct SimServerGpuCtx {
    VulkanContext  *vk;
    VkCommandBuffer cmd;
    VkFence         fence;
    VkQueryPool     query_pool;
    bool            has_timestamps;
} SimServerGpuCtx;

typedef struct SimServerSceneOut {
    SimNetSceneHdr hdr;
    uint8_t       *static_buf;
    size_t         static_cap;
} SimServerSceneOut;

typedef struct SimServerFrameOut {
    SimNetFrameHdr hdr;
    uint8_t       *telem_buf;
    size_t         telem_cap;
    uint8_t       *wire_buf;
    size_t         wire_cap;
} SimServerFrameOut;

// Generic headless GPU compute backend vtable
typedef struct SimServerBackend {
    SimNetKind  kind;
    const char *name;
    void       *(*create)(SimServerGpuCtx *gpu, const SimNetConfig *cfg, SimServerSceneOut *out_scene);
    int         (*apply_config)(void *inst, SimServerGpuCtx *gpu, const SimNetConfig *cfg,
                                bool *out_scene_rebuilt, SimServerSceneOut *out_scene);
    int         (*apply_control)(void *inst, SimServerGpuCtx *gpu, const SimNetControl *ctrl,
                                 bool *out_scene_rebuilt, SimServerSceneOut *out_scene);
    void        (*apply_slice)(void *inst, const SimNetSlice *slice);
    int         (*step_and_pack)(void *inst, SimServerGpuCtx *gpu, uint32_t substeps,
                                 SimServerFrameOut *out_frame);
    void        (*destroy)(void *inst);
} SimServerBackend;

typedef struct SimServerOpts {
    const char *bind_ip;        // nullptr or "0.0.0.0" for all interfaces, "127.0.0.1" for local
    uint16_t    port;           // TCP listen port (0 = ephemeral OS port)
    uint32_t    max_sessions;   // 0 = serve forever, 1 = exit after 1 controller session (testing)
    uint32_t    max_frames;     // 0 = unlimited frames per session
    uint32_t    target_fps;     // Optional frame pacing cap (0 = uncapped / max GPU speed, default 60)
    uint32_t    max_spectators; // Max simultaneous spectators (0 = default 7, capped at 7)
    bool        quiet;
    const char *ready_port_file;// Optional path to write actual bound port (for automated tests)
    const char *admin_token;    // Optional shared secret for SIM_MSG_ADMIN_REQ (nullptr = open local)
} SimServerOpts;

// Helper for backends to allocate/grow output buffers cleanly
[[nodiscard]] int sim_server_ensure_buf(uint8_t **buf, size_t *cap, size_t need);

// Helper for backends to execute a recorded compute command buffer with GPU timestamps
[[nodiscard]] int sim_server_gpu_begin(SimServerGpuCtx *gpu);
[[nodiscard]] int sim_server_gpu_submit_wait(SimServerGpuCtx *gpu, float *out_gpu_ms);

// Fast HOST_CACHED DMA readback helpers for discrete GPUs (never falls into WC PCIe BAR)
[[nodiscard]] int  sim_server_alloc_readback(VulkanContext *vk, VkDeviceSize size, DaBuffer *out);
void               sim_server_free_readback(VulkanContext *vk, DaBuffer *buf);
void               sim_server_cmd_readback(VkCommandBuffer cmd, const DaBuffer *src,
                                           const DaBuffer *dst, VkDeviceSize bytes);

// Run the headless raw-io_uring compute server with one or more registered backends
[[nodiscard]] int sim_server_run(const SimServerOpts *opts,
                                 const SimServerBackend *const *backends,
                                 uint32_t backend_count);

#endif /* SIM_NET_SERVER_H */
