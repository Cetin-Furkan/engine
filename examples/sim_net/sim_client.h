#ifndef SIM_NET_CLIENT_H
#define SIM_NET_CLIENT_H

// ============================================================================
// Pure ISO C23 Non-Blocking Remote Simulation Client (Layer 1 & Layer 3)
//   - C23 <threads.h> background I/O thread driven 100% by raw Linux 7.4 io_uring
//     (IORING_OP_RECV + IORING_OP_SEND + IORING_OP_READ on eventfd + SYNC_CANCEL)
//   - Zero poll, zero epoll, zero liburing, zero external compression libs
//   - Supports Controller mode, Read-Only Spectator mode, and Live Admin RPCs
//   - Lock-free/mailbox latest-frame delivery + 4-slot Vulkan timeline-guarded
//     staging upload ring for 0-stall, 0-SyncVal-hazard local rendering
// ============================================================================

#include "sim_net/sim_codec.h"
#include "sim_net/sim_proto.h"
#include "vulkan/bda.h"
#include "vulkan/core.h"
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <threads.h>

enum : uint32_t {
    SIM_CLIENT_TX_QUEUE_CAP = 32u,
    SIM_UPLOAD_RING_SLOTS   = 4u,
};

typedef struct SimNetStats {
    bool     connected;
    bool     has_error;
    uint32_t scene_gen;
    uint32_t latest_tick;
    uint32_t frames_rx;
    uint64_t total_wire_bytes;
    uint64_t total_raw_bytes;
    float    last_server_gpu_ms;
    float    last_compression_ratio;
    float    rtt_ms;
    uint32_t server_vram_mb;
    char     last_error[128];
} SimNetStats;

typedef struct SimClientScene {
    SimNetSceneHdr hdr;
    uint8_t       *static_data;
    size_t         static_cap;
    bool           valid;
} SimClientScene;

typedef struct SimClientFrame {
    SimNetFrameHdr hdr;
    uint8_t       *telem_data;
    size_t         telem_cap;
    uint8_t       *wire_data;
    size_t         wire_cap;
    uint64_t       rx_mono_ns;
    bool           valid;
} SimClientFrame;

typedef struct SimTxItem {
    SimNetMsgType type;
    uint32_t      flags;
    uint32_t      len;
    uint8_t       data[128];
} SimTxItem;

typedef struct SimNetClient {
    char             host[128];
    uint16_t         port;
    SimNetConfig     init_cfg;

    atomic_int       sock_fd;
    int              wake_efd;
    thrd_t           io_thread;
    bool             thread_started;
    atomic_bool      stop_req;
    atomic_bool      connected;
    atomic_uint      frame_seq;
    atomic_uint      scene_seq;

    mtx_t            tx_mtx;
    SimTxItem        tx_queue[SIM_CLIENT_TX_QUEUE_CAP];
    uint32_t         tx_head;
    uint32_t         tx_tail;

    mtx_t            rx_mtx;
    SimClientScene   scene;
    SimClientFrame   frame_a;
    SimClientFrame   frame_b;
    uint32_t         latest_idx; // 0 = frame_a, 1 = frame_b
    SimNetStats      stats;

    // Network thread private delta & planar reconstruction buffers
    uint8_t         *prev_wire;
    size_t           prev_wire_cap;
    size_t           prev_wire_len;
    uint8_t         *lz_tmp;
    size_t           lz_tmp_cap;
    uint32_t         prev_scene_gen;
    uint32_t         tx_seq;
    uint32_t         last_rx_seq;
} SimNetClient;

// 4-slot timeline-guarded Vulkan staging ring for SyncVal-clean SSBO uploads
typedef struct SimGpuUploadRing {
    VulkanContext *vk;
    DaBuffer       slots[SIM_UPLOAD_RING_SLOTS];
    uint64_t       retire_points[SIM_UPLOAD_RING_SLOTS];
    VkDeviceSize   slot_bytes;
    uint32_t       cursor;
    bool           ready;
} SimGpuUploadRing;

// Start / stop background raw-io_uring connection to remote compute server
[[nodiscard]] int  sim_client_start(SimNetClient *c, const char *host, uint16_t port,
                                    const SimNetConfig *init_cfg);
void               sim_client_stop(SimNetClient *c);

// Non-blocking Layer 1 -> Layer 2 live control sends (wakes io_uring immediately via eventfd)
[[nodiscard]] int  sim_client_send_config(SimNetClient *c, const SimNetConfig *cfg);
[[nodiscard]] int  sim_client_send_slice(SimNetClient *c, const SimNetSlice *slice);
[[nodiscard]] int  sim_client_send_control(SimNetClient *c, SimNetCtrlOp op, uint32_t arg0);
[[nodiscard]] int  sim_client_send_ping(SimNetClient *c);

// Synchronous authenticated Admin Control Plane RPC over raw io_uring TCP
[[nodiscard]] int  sim_client_admin_rpc(const char *host, uint16_t port,
                                        const SimNetAdminReq *req,
                                        SimNetAdminResp *out_resp,
                                        SimNetClientInfo *out_clients,
                                        uint32_t max_clients,
                                        uint32_t timeout_ms);

// Blocking helper for initial handshake or headless verification (--connect-bench)
[[nodiscard]] bool sim_client_wait_scene(SimNetClient *c, uint32_t timeout_ms);
[[nodiscard]] bool sim_client_wait_frame(SimNetClient *c, uint32_t min_frame_seq, uint32_t timeout_ms);

// Copy out latest scene metadata / frame snapshot under lock (returns true if newer than *io_seq)
[[nodiscard]] bool sim_client_copy_scene(SimNetClient *c, uint32_t *io_scene_seq,
                                         SimNetSceneHdr *out_hdr,
                                         uint8_t **io_static_buf, size_t *io_static_cap);
[[nodiscard]] bool sim_client_copy_frame(SimNetClient *c, uint32_t *io_frame_seq,
                                         SimNetFrameHdr *out_hdr,
                                         uint8_t **io_telem_buf, size_t *io_telem_cap,
                                         uint8_t **io_wire_buf, size_t *io_wire_cap);
void               sim_client_get_stats(SimNetClient *c, SimNetStats *out_stats);

// Timeline-guarded Vulkan staging ring helpers for Layer 3 local rendering
[[nodiscard]] int  sim_upload_ring_init(VulkanContext *vk, SimGpuUploadRing *r, VkDeviceSize slot_bytes);
void               sim_upload_ring_shutdown(SimGpuUploadRing *r);
// Claim a retired host-mapped staging slot for this frame (returns nullptr if busy/unready)
[[nodiscard]] void *sim_upload_ring_claim(SimGpuUploadRing *r, VkSemaphore acquire,
                                          uint64_t signal_point, uint32_t *out_slot);
// Release a claimed staging slot if frame recording aborts before submission
void               sim_upload_ring_abort_slot(SimGpuUploadRing *r, uint32_t slot);
// Record barrier + vkCmdCopyBuffer from staging slot into destination GPU SSBO
void               sim_upload_ring_copy(const SimGpuUploadRing *r, uint32_t slot,
                                        VkCommandBuffer cmd, VkDeviceSize src_off,
                                        const DaBuffer *dst_buf, VkDeviceSize dst_off,
                                        VkDeviceSize bytes);
// Emit post-transfer barrier making copied SSBOs visible to graphics shaders
void               sim_upload_ring_barrier_to_draw(VkCommandBuffer cmd);

#endif /* SIM_NET_CLIENT_H */
