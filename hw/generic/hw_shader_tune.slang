#pragma once
// Portable Vulkan 1.4 / SPIR-V 1.6 hardware tuning macros (HW_TARGET=generic).

#define HW_IS_IRIS_XE       0
#define HW_PREFER_WAVE16    0
#define HW_SLM_STRIDE_PAD   0u
#define HW_USE_FP16_SHADE   0
#define HW_USE_DP4A         0
#define HW_TRUE_UMA         0
#define HW_MAX_WG_SUBGROUPS 32u

// Safe float type for non-positional shading/filter intermediates
typedef float  hw_f;
typedef float2 hw_f2;
typedef float3 hw_f3;
typedef float4 hw_f4;
