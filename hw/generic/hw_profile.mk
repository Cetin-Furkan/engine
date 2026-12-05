# Portable Generic Hardware Profile (runs on every x86-64 Linux + Vulkan 1.4 device)
HW_ARCH_FLAG      := -march=x86-64
HW_CFLAGS         := -DENG_HW_TARGET=0 -Ihw
HW_SLANG_FLAGS    := -DENG_HW_TARGET_GENERIC=1 -Ihw/generic -Ishaders/gold
HW_GOLD_CPU_SRC   := hw/generic/gold_cpu_backend.c
HW_GOLD_APP_SRC   := hw/generic/gold_codec_backend.c
HW_BUILD_SUFFIX   :=
