#include "gran_common.slang"

[[vk::push_constant]] GranDeepSeekPush pc;

groupshared uint sh_wave[32];
groupshared uint sh_wave_off[32];
groupshared uint sh_block_tot;

uint wg_exclusive_scan_256(uint val, uint tid, out uint out_block_total) {
    uint w_sz  = WaveGetLaneCount();
    uint w_id  = tid / w_sz;
    uint lane  = WaveGetLaneIndex();
    uint w_cnt = (256u + w_sz - 1u) / w_sz;

    uint w_scan = WavePrefixSum(val);
    uint w_sum  = WaveActiveSum(val);
    if (lane == 0u) {
        sh_wave[w_id] = w_sum;
    }
    GroupMemoryBarrierWithGroupSync();

    if (w_cnt <= w_sz) {
        if (tid < w_cnt) {
            uint ws = sh_wave[tid];
            uint wo = WavePrefixSum(ws);
            sh_wave_off[tid] = wo;
            if (tid == w_cnt - 1u) {
                sh_block_tot = wo + ws;
            }
        }
    } else if (tid == 0u) {
        uint acc = 0u;
        [loop]
        for (uint w = 0u; w < w_cnt; ++w) {
            sh_wave_off[w] = acc;
            acc += sh_wave[w];
        }
        sh_block_tot = acc;
    }
    GroupMemoryBarrierWithGroupSync();
    out_block_total = sh_block_tot;
    return sh_wave_off[w_id] + w_scan;
}

// 3-Stage Multi-Block Wave16 Hierarchical Exclusive Prefix Sum
//   pass_arg0 bits [3:2] = stage (0: block scan + clear cnt, 1: scan blk_sums, 2: add block offsets)
//   pass_arg0 bit  [4]   = grid  (0: coarse grid [init=0], 1: fine grid [init=u->coarse_count])
//   pass_arg0 bit  [5]   = single_block fast-path (num_blocks == 1 -> add init_offset in stage 0)
[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 ltid : SV_GroupThreadID, uint3 wgid : SV_GroupID) {
    GranDeepSeekUniformsGpu *u = (GranDeepSeekUniformsGpu *)pc.uniforms_bda;
    uint tid          = ltid.x;
    uint stage        = (pc.pass_arg0 >> 2u) & 3u;
    bool is_fine      = ((pc.pass_arg0 >> 4u) & 1u) != 0u;
    bool single_block = ((pc.pass_arg0 >> 5u) & 1u) != 0u;

    uint *cnt         = is_fine ? (uint *)u->fine_cnt_bda   : (uint *)u->coarse_cnt_bda;
    uint *off         = is_fine ? (uint *)u->fine_off_bda   : (uint *)u->coarse_off_bda;
    uint  total_cells = is_fine ? u->fine_cells             : u->coarse_cells;
    uint  init_offset = is_fine ? u->coarse_count           : 0u;
    uint *blk_sums    = ((uint *)u->counters_bda) + 16u;
    uint  num_blocks  = (total_cells + 255u) / 256u;

    if (stage == 0u) {
        uint idx = wgid.x * 256u + tid;
        uint val = (idx < total_cells) ? cnt[idx] : 0u;
        uint btot = 0u;
        uint excl = wg_exclusive_scan_256(val, tid, btot);
        if (idx < total_cells) {
            off[idx] = single_block ? (init_offset + excl) : excl;
            cnt[idx] = 0u;
        }
        if (!single_block && tid == 0u && wgid.x < 512u) {
            blk_sums[wgid.x] = btot;
        }
    } else if (stage == 1u) {
        uint running = 0u;
        [loop]
        for (uint base = 0u; base < num_blocks; base += 256u) {
            uint bidx = base + tid;
            uint val  = (bidx < num_blocks) ? blk_sums[bidx] : 0u;
            uint btot = 0u;
            uint excl = wg_exclusive_scan_256(val, tid, btot);
            if (bidx < num_blocks) {
                blk_sums[bidx] = running + excl;
            }
            running += btot;
            GroupMemoryBarrierWithGroupSync();
        }
    } else {
        uint idx = wgid.x * 256u + tid;
        if (idx < total_cells) {
            off[idx] += init_offset + blk_sums[wgid.x];
        }
    }
}
