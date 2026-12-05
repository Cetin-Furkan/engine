# Intel Iris Xe (TGL GT2) + 11th Gen Tiger Lake Hardware-Aware Profile
# Targets:
#   CPU: AVX-512F/DQ/BW/VL/VBMI/VBMI2/VNNI/VPOPCNTDQ, AVX2, FMA, BMI1/2, F16C, MOVDIRI, MOVDIR64B, CRC32C, CLWB
#   GPU: Intel Iris Xe TGL GT2 (96 EUs, 64 KiB SLM/subslice, SIMD16/32 subgroup control, DP4a, 2x FP16, TrueUMA)
HW_ARCH_FLAG      := -march=tigerlake -mtune=tigerlake
HW_CFLAGS         := -DENG_HW_TARGET=1 -Ihw
HW_SLANG_FLAGS    := -DENG_HW_TARGET_IRIS_XE=1 -Ihw/iris_xe -Ishaders/gold
HW_GOLD_CPU_SRC   := hw/iris_xe/gold_cpu_backend.c
HW_GOLD_APP_SRC   := hw/iris_xe/gold_codec_backend.c
HW_BUILD_SUFFIX   := -iris_xe
