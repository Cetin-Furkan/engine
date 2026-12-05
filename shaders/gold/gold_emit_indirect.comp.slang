// Engine v0.4.0+ Gold Wave16 Subgroup Indirect Draw Command Compactor
// Single 64-thread workgroup compacts all non-empty (mesh, lod) buckets into tightly packed
// VkDrawIndirectCommand entries + exact draw_count for vkCmdDrawIndirectCount, plus writes
// Phase-2 VkDispatchIndirectCommand (zero workgroups launched when disoccl_cnt == 0!).

#include "hw_shader_tune.slang"
#include "gold_gpu_driven_abi.slang"

struct GoldEmitPush {
    uint64_t bucket_bda;
    uint64_t work_bda;
    uint64_t stats_bda;
    uint     bucket_count;
    uint     phase;      // 0 = Phase 1, 1 = Phase 2
    uint     inst_total;
    uint     pad;
};
[[vk::push_constant]] GoldEmitPush pc;

// Separate module-scope SLM arrays (zero inout copy-back aliasing, 100% GPU-AV clean!)
groupshared uint s_wave_sum[HW_MAX_WG_SUBGROUPS];
groupshared uint s_wave_off[HW_MAX_WG_SUBGROUPS];
groupshared uint s_total_draws;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;

    uint *g_bucket_cnt = (pc.phase == 0u)
        ? (uint *)(pc.work_bda + k_gd_off_cnt_p1)
        : (uint *)(pc.work_bda + k_gd_off_cnt_p2);
    GoldDrawIndirectCmd *g_cmds = (pc.phase == 0u)
        ? (GoldDrawIndirectCmd *)(pc.work_bda + k_gd_off_cmds_p1)
        : (GoldDrawIndirectCmd *)(pc.work_bda + k_gd_off_cmds_p2);
    uint *g_counts = (uint *)(pc.work_bda + k_gd_off_counts);

    uint inst_cnt = 0u;
    GoldMeshLodBucket b = { 0u, 0u, 0u, 0u };
    if (tid < pc.bucket_count) {
        b        = ((GoldMeshLodBucket *)pc.bucket_bda)[tid];
        inst_cnt = min(g_bucket_cnt[tid], b.capacity);
    }
    uint non_empty = (inst_cnt > 0u && b.vertex_count > 0u) ? 1u : 0u;

    // Subgroup-accelerated exclusive scan (SIMD8/16/32/64 safe, zero SLM data races!)
    uint w_sz   = WaveGetLaneCount();
    uint w_id   = tid / w_sz;
    uint w_cnt  = (64u + w_sz - 1u) / w_sz;
    uint w_scan = WavePrefixSum(non_empty);
    uint w_sum  = WaveActiveSum(non_empty);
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
        s_total_draws = acc;
    }
    GroupMemoryBarrierWithGroupSync();

    uint out_idx     = s_wave_off[w_id] + w_scan;
    uint total_draws = s_total_draws;

    if (non_empty != 0u) {
        GoldDrawIndirectCmd cmd;
        cmd.vertexCount   = b.vertex_count;
        cmd.instanceCount = inst_cnt;
        cmd.firstVertex   = b.first_vertex;
        cmd.firstInstance = b.first_instance;
        g_cmds[out_idx]   = cmd;
    }

    if (tid == 0u) {
        g_counts[pc.phase] = total_draws;
        if (pc.phase == 0u) {
            uint disoccl = g_counts[2];
            GoldDispatchIndirectCmd *disp = (GoldDispatchIndirectCmd *)(pc.work_bda + k_gd_off_disp_p2);
            disp[0].x   = (disoccl + 63u) / 64u;
            disp[0].y   = 1u;
            disp[0].z   = 1u;
            disp[0].pad = 0u;
            if (pc.stats_bda != 0ull) {
                GoldGpuDrivenStats *st = (GoldGpuDrivenStats *)pc.stats_bda;
                st[0].total_instances    = pc.inst_total;
                st[0].p1_draw_calls      = total_draws;
                st[0].disoccl_candidates = disoccl;
            }
        } else if (pc.stats_bda != 0ull) {
            GoldGpuDrivenStats *st = (GoldGpuDrivenStats *)pc.stats_bda;
            st[0].p2_draw_calls = total_draws;
        }
    }
}
