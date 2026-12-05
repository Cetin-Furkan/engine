#pragma once
#include "hw_shader_tune.slang"

// ============================================================================
// Engine v0.4.0 Shared Slang 2026 "Gold Subgroup" Primitives
// Safe across SIMD8, SIMD16 (Intel Iris Xe preferred), SIMD32, and SIMD64!
// Replaces bank-conflicted groupshared[64][32] serial lane-0 reduction loops.
// ============================================================================

// Workgroup-wide FP32 sum using caller-provided groupshared float s_wave[32].
// Works for any workgroup size <= 256 regardless of runtime subgroup width (8..64).
static inline float gold_wg_sum_f32(float val, uint tid, uint wg_size,
                                    inout float s_wave[HW_MAX_WG_SUBGROUPS]) {
    uint w_sz  = WaveGetLaneCount();
    uint w_id  = tid / w_sz;
    uint w_cnt = (wg_size + w_sz - 1u) / w_sz;
    float ws = WaveActiveSum(val);
    if (WaveIsFirstLane()) {
        s_wave[w_id] = ws;
    }
    GroupMemoryBarrierWithGroupSync();

    // Handle up to 32 waves cleanly even when w_sz == 8!
    float total = 0.0;
    if (tid == 0u) {
        for (uint i = 0u; i < w_cnt; ++i) {
            total += s_wave[i];
        }
        s_wave[0] = total;
    }
    GroupMemoryBarrierWithGroupSync();
    return s_wave[0];
}

// Workgroup-wide exclusive uint32 prefix sum + total sum (safe for SIMD8/16/32/64).
static inline uint gold_wg_exclusive_scan_u32(uint val, uint tid, uint wg_size,
                                              inout uint s_wave[HW_MAX_WG_SUBGROUPS],
                                              out uint out_block_total) {
    uint w_sz  = WaveGetLaneCount();
    uint w_id  = tid / w_sz;
    uint w_cnt = (wg_size + w_sz - 1u) / w_sz;

    uint w_scan = WavePrefixSum(val);
    uint w_sum  = WaveActiveSum(val);
    if (WaveIsFirstLane()) {
        s_wave[w_id] = w_sum;
    }
    GroupMemoryBarrierWithGroupSync();

    // Sequential scan of <= 32 wave totals on lane 0 (avoids Wave8 w_cnt > w_sz bug!)
    if (tid == 0u) {
        uint acc = 0u;
        for (uint i = 0u; i < w_cnt; ++i) {
            uint v = s_wave[i];
            s_wave[i] = acc;
            acc += v;
        }
        s_wave[w_cnt] = acc; // store block total at s_wave[w_cnt] (requires w_cnt < 32, or keep <= 256)
    }
    GroupMemoryBarrierWithGroupSync();

    out_block_total = s_wave[w_cnt];
    return s_wave[w_id] + w_scan;
}
