#ifndef RVE_NET_BACKEND_H
#define RVE_NET_BACKEND_H

#include "concrete_rve.h"
#include "sim/rve_gpu.h"
#include "sim_net/sim_client.h"
#include "sim_net/sim_server.h"

typedef struct RveClientRestCache {
    uint32_t     grain_count;
    uint32_t     node_count;
    RveGrainGpu *base_grains;
    RveNodeGpu  *base_nodes;
    RveFieldGpu *base_fields;
} RveClientRestCache;

// Layer 2: Headless Vulkan 1.4 server backend for concrete_rve (Level 0 & Level 1)
[[nodiscard]] const SimServerBackend *rve_net_server_backend(void);

// Layer 1: Pack RveConfig -> wire SimNetConfig
void rve_net_pack_config(const RveConfig *cfg, bool reset_req, SimNetConfig *out);

// Layer 3: Cache rest geometry on client & upload decoded remote frames safely
[[nodiscard]] int  rve_net_client_cache_rest(const RveGpuSim *sim, RveClientRestCache *cache);
void               rve_net_client_free_rest(RveClientRestCache *cache);
[[nodiscard]] int  rve_net_client_upload_frame(RveGpuSim *sim,
                                               const RveClientRestCache *cache,
                                               SimGpuUploadRing *ring,
                                               VkCommandBuffer cmd,
                                               VkSemaphore acquire, uint64_t signal_point,
                                               const SimNetFrameHdr *hdr,
                                               const uint8_t *telem_buf,
                                               const uint8_t *wire_buf);

#endif /* RVE_NET_BACKEND_H */
