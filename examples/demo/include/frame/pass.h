#ifndef ENGINE_FRAME_PASS_H
#define ENGINE_FRAME_PASS_H

#include "engine/runtime3d.h"
#include "vulkan/types.h"

// Thin demo compatibility facade forwarding active 3D pass formats/MSAA sample
// count from the engine-owned Engine3DRuntime target pool.
void pass_bind_runtime(const Engine3DRuntime *rt);

VkFormat              pass_depth_format(void);
VkFormat              pass_hdr_format(void);
VkSampleCountFlagBits pass_raster_samples(void);

#endif /* ENGINE_FRAME_PASS_H */
