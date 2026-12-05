#ifndef ENGINE_HW_CONFIG_H
#define ENGINE_HW_CONFIG_H

#include <stdint.h>

// Hardware-aware compile-time target selector.
// Built via:
//   make HW_TARGET=generic   (default: portable baseline x86-64 + SPIR-V 1.6)
//   make HW_TARGET=iris_xe   (Intel Core i7-1165G7 Tiger Lake + Intel Iris Xe TGL GT2)
// Future targets (e.g., rdna4, xe2, blackwell) plug into hw/<name>/ with the exact same ABI.

#define ENG_HW_TARGET_GENERIC 0
#define ENG_HW_TARGET_IRIS_XE 1

#ifndef ENG_HW_TARGET
#define ENG_HW_TARGET ENG_HW_TARGET_GENERIC
#endif

#if ENG_HW_TARGET == ENG_HW_TARGET_IRIS_XE
    #define ENG_HW_TARGET_NAME             "iris_xe"
    #define ENG_HW_TARGET_DESC             "Intel Iris Xe TGL GT2 (Wave16/32, DP4a, FP16, TrueUMA) + Tiger Lake AVX-512"
    #define ENG_HW_PREFERRED_SUBGROUP_SIZE 16u
    #define ENG_HW_BULK_SUBGROUP_SIZE      32u
    #define ENG_HW_MAX_SLM_BYTES           49152u
    #define ENG_HW_IS_TRUE_UMA_HINT        1
    #define ENG_HW_PREFER_FP16             1
    #define ENG_HW_HAS_DP4A                1
    #define ENG_HW_CPU_AVX512              1
    #define ENG_HW_CPU_BMI2                1
    #define ENG_HW_CPU_F16C                1
    #define ENG_HW_CPU_MOVDIR64B           1
    #define ENG_HW_CPU_CRC32C              1
#else
    #define ENG_HW_TARGET_NAME             "generic"
    #define ENG_HW_TARGET_DESC             "Portable x86-64 ISO C23 + Portable Vulkan 1.4 SPIR-V 1.6"
    #define ENG_HW_PREFERRED_SUBGROUP_SIZE 0u
    #define ENG_HW_BULK_SUBGROUP_SIZE      0u
    #define ENG_HW_MAX_SLM_BYTES           32768u
    #define ENG_HW_IS_TRUE_UMA_HINT        0
    #define ENG_HW_PREFER_FP16             0
    #define ENG_HW_HAS_DP4A                0
    #define ENG_HW_CPU_AVX512              0
    #define ENG_HW_CPU_BMI2                0
    #define ENG_HW_CPU_F16C                0
    #define ENG_HW_CPU_MOVDIR64B           0
    #define ENG_HW_CPU_CRC32C              0
#endif

#endif /* ENGINE_HW_CONFIG_H */
