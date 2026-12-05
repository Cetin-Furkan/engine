#include "gold_subgroup.slang"

// ============================================================================
// Engine v0.4.0 Gold 3-Pass Multi-Block Hierarchical Exclusive Prefix Sum
// Uses ALL Intel Iris Xe EUs (instead of 1 WG serial loop) and scales to
// 256 * 256 = 65,536 -> 16,777,216 elements with zero Wave8/16/32 hazards!
//
// Pass 0: [num_blocks WGs] local scan counts -> offsets; write block sums; optional clear counts.
// Pass 1: [1 WG]           scan block_sums[0..num_blocks-1] in place (supports up to 65536 blocks).
// Pass 2: [num_blocks WGs] add scanned block_sums[gid] + init_offset to offsets[idx].
// ============================================================================

struct GoldPrefixSumPush {
    uint64_t counts_bda;
    uint64_t offsets_bda;
    uint64_t block_sums_bda;
    uint     count;
    uint     init_offset;
    uint     pass_id;      // 0 = local scan, 1 = scan block_sums, 2 = add block offsets
    uint     clear_counts; // 1 = zero counts[idx] during pass 0
};

[[vk::push_constant]] GoldPrefixSumPush pc;

// Separate read/write SLM arrays (zero in-place aliasing, GPU-AV clean, SIMD8/16/32/64 safe!)
groupshared uint s_wave_sum[32];
groupshared uint s_wave_off[32];
groupshared uint s_block_tot;

static inline uint scan_block_256(uint val, uint tid, out uint block_total) {
    uint w_sz  = WaveGetLaneCount();
    uint w_id  = tid / w_sz;
    uint w_cnt = (256u + w_sz - 1u) / w_sz;

    uint w_scan = WavePrefixSum(val);
    uint w_sum  = WaveActiveSum(val);
    if (WaveIsFirstLane()) {
        s_wave_sum[w_id] = w_sum;
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid == 0u) {
        uint acc = 0u;
        for (uint i = 0u; i < w_cnt; ++i) {
            s_wave_off[i] = acc;
            acc += s_wave_sum[i];
        }
        s_block_tot = acc;
    }
    GroupMemoryBarrierWithGroupSync();

    block_total = s_block_tot;
    return s_wave_off[w_id] + w_scan;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_DispatchThreadID,
          uint3 ltid : SV_GroupThreadID,
          uint3 gid  : SV_GroupID) {
    uint tid = ltid.x;

    if (pc.pass_id == 0u) {
        uint *cnt = (uint *)pc.counts_bda;
        uint *off = (uint *)pc.offsets_bda;
        uint *bs  = (uint *)pc.block_sums_bda;

        uint idx = gtid.x;
        uint val = (idx < pc.count) ? cnt[idx] : 0u;
        uint btot = 0u;
        uint local_off = scan_block_256(val, tid, btot);

        if (idx < pc.count) {
            off[idx] = local_off;
            if (pc.clear_counts != 0u) {
                cnt[idx] = 0u;
            }
        }
        if (tid == 0u && bs != nullptr) {
            bs[gid.x] = btot;
        }
        return;
    }

    if (pc.pass_id == 1u) {
        uint *bs = (uint *)pc.block_sums_bda;
        uint num_blocks = pc.count;
        uint running = pc.init_offset;
        [loop]
        for (uint base = 0u; base < num_blocks; base += 256u) {
            uint idx = base + tid;
            uint val = (idx < num_blocks) ? bs[idx] : 0u;
            uint btot = 0u;
            uint local_off = scan_block_256(val, tid, btot);
            if (idx < num_blocks) {
                bs[idx] = running + local_off;
            }
            running += btot;
            GroupMemoryBarrierWithGroupSync();
        }
        return;
    }

    // Pass 2: add scanned block offsets
    uint *off = (uint *)pc.offsets_bda;
    uint *bs  = (uint *)pc.block_sums_bda;
    uint idx = gtid.x;
    if (idx < pc.count) {
        off[idx] += bs[gid.x];
    }
}
