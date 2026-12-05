#ifndef SIM_NET_PROTO_H
#define SIM_NET_PROTO_H

// ============================================================================
// Pure ISO C23 3-Layer Simulation Wire Protocol ("SIM1" v0.4.0)
//   Layer 1 (Client Control/UI + Spectators + Live Admin Plane) ->
//   Layer 2 (Remote GPU Compute Server) ->
//   Layer 3 (Local Native Vulkan 1.4 Render) over raw Linux 7.4 io_uring TCP
// ============================================================================

#include "sim_net/uring_io.h"
#include <stddef.h>
#include <stdint.h>

static constexpr uint32_t k_sim_net_magic        = 0x314D4953u; // "SIM1" little-endian
static constexpr uint16_t k_sim_net_version      = 1u;
static constexpr uint32_t k_sim_net_max_payload  = 32u * 1024u * 1024u; // 32 MiB hard safety cap
static constexpr uint16_t k_sim_net_default_port = 7777u;

typedef enum SimNetKind : uint32_t {
    SIM_KIND_NONE         = 0u,
    SIM_KIND_GRANBOX      = 1u,
    SIM_KIND_CONCRETE     = 2u,
    SIM_KIND_CONCRETE_RVE = 3u,
} SimNetKind;

typedef enum SimNetMsgType : uint16_t {
    SIM_MSG_HELLO       = 1u,  // Client -> Server: SimNetConfig
    SIM_MSG_INIT_SCENE  = 2u,  // Server -> Client: SimNetSceneHdr + static scene specs
    SIM_MSG_FRAME_STATE = 3u,  // Server -> Client: SimNetFrameHdr + telem + compressed last layer
    SIM_MSG_SET_CONFIG  = 4u,  // Client -> Server: SimNetConfig (live material/load/solver changes)
    SIM_MSG_SET_SLICE   = 5u,  // Client -> Server: SimNetSlice (live 3D saw-cut plane)
    SIM_MSG_CONTROL     = 6u,  // Client -> Server: SimNetControl (pause/resume/step/reset/shutdown)
    SIM_MSG_PING        = 7u,  // Client -> Server: SimNetPing
    SIM_MSG_PONG        = 8u,  // Server -> Client: SimNetPing
    SIM_MSG_ERROR       = 9u,  // Server -> Client: NUL-terminated error message
    SIM_MSG_ACK         = 10u, // Client -> Server: SimNetAck (flow-control credit)
    SIM_MSG_ADMIN_REQ   = 11u, // Admin  -> Server: SimNetAdminReq (authenticated control plane)
    SIM_MSG_ADMIN_RESP  = 12u, // Server -> Admin : SimNetAdminResp [+ SimNetClientInfo[]]
} SimNetMsgType;

typedef enum SimNetCtrlOp : uint32_t {
    SIM_CTRL_PAUSE       = 1u,
    SIM_CTRL_RESUME      = 2u,
    SIM_CTRL_SINGLE_STEP = 3u,
    SIM_CTRL_RESET       = 4u,
    SIM_CTRL_NEW_SEED    = 5u,
    SIM_CTRL_SHUTDOWN    = 6u,
} SimNetCtrlOp;

typedef enum SimNetAdminOp : uint32_t {
    SIM_ADMIN_HEALTH         = 1u, // Query GPU/sim health & telemetry snapshot
    SIM_ADMIN_LIST_CLIENTS   = 2u, // List active controller + spectator slots
    SIM_ADMIN_PAUSE          = 3u, // Pause active simulation
    SIM_ADMIN_RESUME         = 4u, // Resume active simulation
    SIM_ADMIN_STEP           = 5u, // Single-step active simulation by arg0 substeps [1..64]
    SIM_ADMIN_RESET          = 6u, // Reset active simulation
    SIM_ADMIN_SET_FPS        = 7u, // Dynamically set target_fps cap (arg0, 0 = uncapped)
    SIM_ADMIN_KICK_CLIENT    = 8u, // Disconnect client by client_id (arg0)
    SIM_ADMIN_DRAIN_SHUTDOWN = 9u, // Gracefully drain sessions & shut down server
} SimNetAdminOp;

typedef enum SimNetClientRole : uint32_t {
    SIM_ROLE_NONE       = 0u,
    SIM_ROLE_CONTROLLER = 1u,
    SIM_ROLE_SPECTATOR  = 2u,
} SimNetClientRole;

enum : uint32_t {
    SIM_CFG_FLAG_PAUSED       = 1u << 0,
    SIM_CFG_FLAG_RESET        = 1u << 1,
    SIM_CFG_FLAG_REGEN_SHAPES = 1u << 2,
    SIM_CFG_FLAG_SPECTATOR    = 1u << 3, // Read-only spectator joining active simulation
};

enum : uint32_t {
    SIM_WIRE_FLAG_LZ          = 1u << 0,
    SIM_WIRE_FLAG_DELTA       = 1u << 1,
    SIM_WIRE_FLAG_KEY         = 1u << 2,
    SIM_WIRE_FLAG_PLANAR      = 1u << 3, // 16-bit ZigZag subtractive delta + byte-plane SoA transpose
    SIM_WIRE_FLAG_COMPACT_DYN = 1u << 4, // granbox 14B GranWireDynBody (static meta sent in INIT_SCENE)
    SIM_WIRE_STRIDE_SHIFT     = 8u,      // (wire_flags >> 8) & 0xFF = item stride in bytes for PLANAR
    SIM_WIRE_STRIDE_MASK      = 0xFF00u,
};

// 32-byte fixed framed packet header
typedef struct SimNetHdr {
    uint32_t magic;       // k_sim_net_magic ("SIM1")
    uint16_t version;     // k_sim_net_version (1)
    uint16_t msg_type;    // SimNetMsgType
    uint32_t seq;         // Monotonic per-direction sequence number
    uint32_t payload_len; // Exact payload bytes following this header
    uint64_t checksum;    // Gold HW CRC32C 64-bit integrity tag over header metadata + payload
    uint32_t flags;       // Message-specific flags
    uint32_t reserved;
} SimNetHdr;
static_assert(sizeof(SimNetHdr) == 32u, "SimNetHdr must be 32 bytes");

// 64-byte unified live simulation & material configuration (Layer 1 -> Layer 2)
typedef struct SimNetConfig {
    uint32_t sim_kind;        // SimNetKind
    uint32_t solver;          // Simulator-specific solver enum
    uint32_t seed;            // Master PRNG seed (>= 1)
    uint32_t substeps;        // Substeps per streamed frame [1..64]

    uint32_t count_or_grid;   // granbox: body_count | concrete: grid_n | rve: level (0..1)
    uint32_t grid_nx;         // concrete_rve nx (or concrete grid_n)
    uint32_t grid_ny;         // concrete_rve ny
    uint32_t grid_nz;         // concrete_rve nz

    uint32_t material_preset; // concrete: preset | rve: binder_strength | granbox: drop_mode
    uint32_t load_mode;       // concrete: load_mode | rve: load_mode | granbox: vibrate (0/1)
    uint32_t ablation_flags;  // DeepSeek ablation bitmask
    uint32_t flags;           // SIM_CFG_FLAG_*

    float    target_kn;       // concrete: target platen force [kN] | rve: target_stress_mpa
    float    adhesion_sand;   // rve: sand ITZ adhesion [0.05..1.0]
    float    adhesion_stone;  // rve: stone ITZ adhesion [0.05..1.0]
    float    confine_mpa;     // rve: confining pressure [MPa]
} SimNetConfig;
static_assert(sizeof(SimNetConfig) == 64u, "SimNetConfig must be 64 bytes");

// 16-byte live 3D saw-cut slice plane notification
typedef struct SimNetSlice {
    uint32_t slice_axis;   // 0=Z, 1=X, 2=Y, 3=off
    uint32_t slice_active; // 0/1
    float    slice_pos;    // meters
    uint32_t pad0;
} SimNetSlice;
static_assert(sizeof(SimNetSlice) == 16u, "SimNetSlice must be 16 bytes");

// 16-byte runtime control RPC
typedef struct SimNetControl {
    uint32_t op;    // SimNetCtrlOp
    uint32_t arg0;  // e.g., single-step substep count or new seed
    uint32_t arg1;
    uint32_t pad0;
} SimNetControl;
static_assert(sizeof(SimNetControl) == 16u, "SimNetControl must be 16 bytes");

// 16-byte ping/pong RTT probe
typedef struct SimNetPing {
    uint64_t client_ns;
    uint64_t server_ns;
} SimNetPing;
static_assert(sizeof(SimNetPing) == 16u, "SimNetPing must be 16 bytes");

// 8-byte client frame receipt credit (prevents WAN/SSH TCP bufferbloat)
typedef struct SimNetAck {
    uint32_t ack_tick;
    uint32_t scene_gen;
} SimNetAck;
static_assert(sizeof(SimNetAck) == 8u, "SimNetAck must be 8 bytes");

// 96-byte authenticated Live Admin Control Plane request
typedef struct SimNetAdminReq {
    uint32_t op;           // SimNetAdminOp
    uint32_t arg0;         // op-specific integer arg (fps, client_id, substeps)
    uint32_t arg1;
    uint32_t flags;
    float    farg0;
    uint32_t pad0;
    char     token[64];    // NUL-padded shared secret token
    uint8_t  reserved[8];
} SimNetAdminReq;
static_assert(sizeof(SimNetAdminReq) == 96u, "SimNetAdminReq must be 96 bytes");

// 48-byte per-client session descriptor returned by SIM_ADMIN_LIST_CLIENTS
typedef struct SimNetClientInfo {
    uint32_t client_id;
    uint32_t role;         // SimNetClientRole
    uint32_t acked_tick;
    uint32_t frames_sent;
    uint64_t connected_ms;
    uint64_t tx_bytes;
    char     peer[16];     // IPv4 string
} SimNetClientInfo;
static_assert(sizeof(SimNetClientInfo) == 48u, "SimNetClientInfo must be 48 bytes");

// 144-byte Live Admin Control Plane response (optionally followed by client_info_count * SimNetClientInfo)
typedef struct SimNetAdminResp {
    int32_t  status;            // 0 = OK, -EACCES, -ENOENT, -EINVAL
    uint32_t op;                // Echoed SimNetAdminOp
    uint32_t active_sim_kind;   // SimNetKind
    uint32_t paused;            // 0/1

    uint32_t client_count;      // Total active clients (controller + spectators)
    uint32_t controller_id;     // Client ID of active controller (0 if none)
    uint32_t spectator_count;   // Active spectator count
    uint32_t target_fps;        // Active server FPS cap

    uint32_t step_counter;      // Current simulation step counter
    uint32_t scene_gen;         // Current scene generation
    uint32_t server_vram_mb;    // Current sim VRAM footprint [MiB]
    uint32_t client_info_count; // Number of trailing SimNetClientInfo entries

    uint64_t uptime_ms;         // Server uptime [ms]
    uint64_t total_frames;      // Total GPU frames computed across session
    uint64_t total_wire_bytes;  // Total compressed wire bytes transmitted

    float    last_gpu_ms;       // Last GPU compute frame time [ms]
    float    measured_fps;      // Smoothed server GPU frame rate [Hz]

    char     gpu_name[48];
    char     message[16];
} SimNetAdminResp;
static_assert(sizeof(SimNetAdminResp) == 144u, "SimNetAdminResp must be 144 bytes");

// 64-byte static scene initialization header (Server -> Client, sent on connect/reset)
typedef struct SimNetSceneHdr {
    uint32_t sim_kind;
    uint32_t scene_gen;       // Increments on every scene rebuild/reset
    uint32_t item_count;      // granbox: bodies | concrete: particles | rve: nodes
    uint32_t aux_count;       // granbox: coarse_count | concrete: grid_n | rve: grains

    uint32_t grid_nx;
    uint32_t grid_ny;
    uint32_t grid_nz;
    uint32_t solver;

    uint32_t seed;
    uint32_t material_preset;
    uint32_t load_mode;
    uint32_t static_bytes;    // Static metadata payload bytes following this header

    float    box_size_m;
    float    spacing_m;
    float    adhesion_sand;
    float    adhesion_stone;
} SimNetSceneHdr;
static_assert(sizeof(SimNetSceneHdr) == 64u, "SimNetSceneHdr must be 64 bytes");

// 64-byte per-frame last-layer state header (Server -> Client)
typedef struct SimNetFrameHdr {
    uint32_t sim_kind;
    uint32_t scene_gen;
    uint32_t tick;
    uint32_t step_counter;

    uint32_t item_count;      // granbox: bodies | concrete: particles | rve: nodes
    uint32_t aux_count;       // granbox: coarse_count | concrete: hist_valid | rve: grains
    uint32_t raw_wire_bytes;  // Uncompressed size of wire last-layer block
    uint32_t wire_flags;      // SIM_WIRE_FLAG_*

    double   sim_time_s;      // Exact simulation time [s]

    float    server_gpu_ms;   // Remote GPU compute time [ms/frame]
    float    disp_scale;      // Dynamic max-abs displacement scale [m] for int16 unpacking
    float    aux_scalar;      // granbox: vibe_y_cur | concrete/rve: platen_y
    uint32_t telem_bytes;     // Raw telemetry block immediately following this header

    uint32_t packed_bytes;    // Compressed (or raw) wire bytes immediately following telem
    uint32_t server_vram_mb;  // Server physics VRAM footprint [MiB] (for HUD telemetry)
} SimNetFrameHdr;
static_assert(sizeof(SimNetFrameHdr) == 64u, "SimNetFrameHdr must be 64 bytes");

// Parse "host:port", ":port", or "port" into (host, port). Returns 0 on success.
[[nodiscard]] int sim_net_parse_endpoint(const char *spec, char *out_host, size_t host_cap,
                                         uint16_t *out_port);

// Validate SIM1 packet header magic, version, msg_type, and per-type payload bounds BEFORE alloc.
[[nodiscard]] int sim_net_validate_hdr(const SimNetHdr *hdr);

// Hardware-accelerated Gold CRC32C 64-bit integrity checksum over header fields + payload.
[[nodiscard]] uint64_t sim_net_packet_checksum(const SimNetHdr *hdr,
                                               const void *payload, uint32_t payload_len);

// Single-syscall scatter-gather framed packet send/recv over raw io_uring
[[nodiscard]] int sim_net_send_msg(UringNet *u, int fd, SimNetMsgType type, uint32_t seq,
                                   uint32_t flags, const void *payload, uint32_t payload_len,
                                   uint32_t timeout_ms);
[[nodiscard]] int sim_net_recv_msg(UringNet *u, int fd, SimNetHdr *out_hdr,
                                   uint8_t **io_buf, size_t *io_cap, uint32_t timeout_ms);

[[nodiscard]] const char *sim_net_kind_name(SimNetKind kind);

#endif /* SIM_NET_PROTO_H */
