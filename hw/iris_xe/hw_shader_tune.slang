#pragma once
// Intel Iris Xe Graphics (Gen12 / TGL GT2) hardware-aware tuning macros (HW_TARGET=iris_xe).
// Architecture specs: 96 EUs, 128 GRFs/thread, 64 KiB SLM/subslice (32 x 4B banks),
// native Wave16/Wave32 subgroup execution, native DP4a, 2x-throughput FP16 ALU, 5.55 GiB TrueUMA.

#define HW_IS_IRIS_XE       1
#define HW_PREFER_WAVE16    1
#define HW_SLM_STRIDE_PAD   1u
#define HW_USE_FP16_SHADE   1
#define HW_USE_DP4A         1
#define HW_TRUE_UMA         1
#define HW_MAX_WG_SUBGROUPS 32u

// Native 2x-throughput FP16 shading/filter intermediates on Iris Xe (positional math stays fp32)
typedef float16_t  hw_f;
typedef vector<float16_t, 2> hw_f2;
typedef vector<float16_t, 3> hw_f3;
typedef vector<float16_t, 4> hw_f4;
