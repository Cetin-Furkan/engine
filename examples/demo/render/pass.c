#include "frame/pass.h"

static const Engine3DRuntime *s_bound_rt = nullptr;

void pass_bind_runtime(const Engine3DRuntime *rt) {
    s_bound_rt = rt;
}

VkFormat pass_depth_format(void) {
    return engine_3d_depth_format(s_bound_rt);
}

VkFormat pass_hdr_format(void) {
    return engine_3d_hdr_format(s_bound_rt);
}

VkSampleCountFlagBits pass_raster_samples(void) {
    return engine_3d_samples(s_bound_rt);
}
