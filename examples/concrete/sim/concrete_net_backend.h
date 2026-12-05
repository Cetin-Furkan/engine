#ifndef CONCRETE_NET_BACKEND_H
#define CONCRETE_NET_BACKEND_H

#include "concrete.h"
#include "sim/gpu_sim.h"
#include "sim_net/sim_client.h"
#include "sim_net/sim_server.h"

// Static rest attributes cached on client so only 16B/particle dynamic state travels over wire
typedef struct ConcreteClientRestCache {
    uint32_t             particle_count;
    ConcreteParticleGpu *base_particles;
    ConcreteFieldGpu    *base_fields;
} ConcreteClientRestCache;

// Layer 2: Headless Vulkan 1.4 server backend for concrete (OSB-PD / MLA-PD / Engram-NSA)
[[nodiscard]] const SimServerBackend *concrete_net_server_backend(void);

// Layer 1: Convert local ConcreteConfig -> wire SimNetConfig
void concrete_net_pack_config(const ConcreteConfig *cfg, uint32_t seed,
                              bool reset_req, SimNetConfig *out);

// Layer 3: Cache static rest geometry on client & upload decoded remote frames safely
[[nodiscard]] int  concrete_net_client_cache_rest(const ConcreteGpuSim *sim,
                                                  ConcreteClientRestCache *cache);
void               concrete_net_client_free_rest(ConcreteClientRestCache *cache);
[[nodiscard]] int  concrete_net_client_upload_frame(ConcreteGpuSim *sim,
                                                    const ConcreteClientRestCache *cache,
                                                    SimGpuUploadRing *ring,
                                                    VkCommandBuffer cmd,
                                                    VkSemaphore acquire, uint64_t signal_point,
                                                    const SimNetFrameHdr *hdr,
                                                    const uint8_t *telem_buf,
                                                    const uint8_t *wire_buf);

#endif /* CONCRETE_NET_BACKEND_H */
