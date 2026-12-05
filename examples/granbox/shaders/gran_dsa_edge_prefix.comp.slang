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

void write_indirect_counters(GranDeepSeekUniformsGpu *u, uint total_edges) {
    uint *counters = (uint *)u->counters_bda;
    uint  pcnt     = min(counters[0], u->max_pairs);
    counters[0] = pcnt;
    counters[1] = total_edges;
    counters[4] = max((pcnt + 63u) / 64u, 1u);
    counters[5] = 1u;
    counters[6] = 1u;
}

// 3-Stage Multi-Block Wave16 Hierarchical Exclusive Prefix Sum for CSR body edges
//   pass_arg0 bits [3:2] = stage (0: block scan + clear cnt, 1: scan blk_sums + indirect args, 2: add offsets)
//   pass_arg0 bit  [5]   = single_block fast-path (body_count <= 256 -> stage 0 writes indirect args)
[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 ltid : SV_GroupThreadID, uint3 wgid : SV_GroupID) {
    GranDeepSeekUniformsGpu *u = (GranDeepSeekUniformsGpu *)pc.uniforms_bda;
    uint tid          = ltid.x;
    uint stage        = (pc.pass_arg0 >> 2u) & 3u;
    bool single_block = ((pc.pass_arg0 >> 5u) & 1u) != 0u;

    uint *cnt        = (uint *)u->body_edge_cnt_bda;
    uint *off        = (uint *)u->body_edge_off_bda;
    uint *blk_sums   = ((uint *)u->counters_bda) + 16u;
    uint  num_blocks = (u->body_count + 255u) / 256u;

    if (stage == 0u) {
        uint idx = wgid.x * 256u + tid;
        uint val = (idx < u->body_count) ? cnt[idx] : 0u;
        uint btot = 0u;
        uint excl = wg_exclusive_scan_256(val, tid, btot);
        if (idx < u->body_count) {
            off[idx] = excl;
            cnt[idx] = 0u;
        }
        if (tid == 0u) {
            if (single_block) {
                write_indirect_counters(u, btot);
            } else if (wgid.x < 512u) {
                blk_sums[wgid.x] = btot;
            }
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
        if (tid == 0u) {
            write_indirect_counters(u, running);
        }
    } else {
        uint idx = wgid.x * 256u + tid;
        if (idx < u->body_count) {
            off[idx] += blk_sums[wgid.x];
        }
    }
}
