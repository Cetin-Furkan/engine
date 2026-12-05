#ifndef GRANBOX_NET_BACKEND_H
#define GRANBOX_NET_BACKEND_H

#include "granbox.h"
#include "gpu/box_sim.h"
#include "sim_net/sim_client.h"
#include "sim_net/sim_codec.h"
#include "sim_net/sim_server.h"

// Layer 2: Headless Vulkan 1.4 server backend for granbox
[[nodiscard]] const SimServerBackend *gran_net_server_backend(void);

// Layer 1: Convert local GranConfig <-> wire SimNetConfig
void gran_net_pack_config(const GranConfig *cfg, bool reset_req, bool regen_shapes, SimNetConfig *out);

// Layer 3: Unpack received last-layer wire snapshot & upload via 4-slot SyncVal-safe staging ring
[[nodiscard]] int gran_net_client_upload_frame(GranGpuSim *sim, SimGpuUploadRing *ring,
                                               VkCommandBuffer cmd,
                                               VkSemaphore acquire, uint64_t signal_point,
                                               const SimNetFrameHdr *hdr,
                                               const uint8_t *telem_buf,
                                               const uint8_t *wire_buf,
                                               const GranWireStaticBody *static_bodies,
                                               uint32_t static_body_count);

#endif /* GRANBOX_NET_BACKEND_H */
