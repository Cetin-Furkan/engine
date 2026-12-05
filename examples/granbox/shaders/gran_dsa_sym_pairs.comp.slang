#include "gran_common.slang"

[[vk::push_constant]] GranDeepSeekPush pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    GranDeepSeekUniformsGpu *u = (GranDeepSeekUniformsGpu *)pc.uniforms_bda;
    uint i = gid.x;
    if (i >= u->body_count) {
        return;
    }

    uint *tk_ids    = (uint *)u->topk_ids_bda;
    uint *tk_cnt    = (uint *)u->topk_cnt_bda;
    uint *counters  = (uint *)u->counters_bda;
    uint *edge_cnt  = (uint *)u->body_edge_cnt_bda;
    GranPairEdgeGpu *pairs = (GranPairEdgeGpu *)u->pairs_bda;
    GranBodyGpu     *b_in  = (GranBodyGpu *)ds_bodies_in_bda(u, pc);

    uint cnt_i  = min(tk_cnt[i], GRAN_DSA_TOPK);
    uint base_i = i * GRAN_DSA_TOPK;
    bool onesided = (u->ablation_flags & GRAN_ABLATION_ONESIDED_TOPK) != 0u;
    uint sand_i = b_in[i].is_sand;

    [loop]
    for (uint m = 0u; m < cnt_i; ++m) {
        uint j = tk_ids[base_i + m];
        if (j >= u->body_count || j == i) {
            continue;
        }

        if (onesided) {
            uint e = 0u;
            InterlockedAdd(counters[0], 1u, e);
            if (e < u->max_pairs) {
                uint sand_j = b_in[j].is_sand;
                uint pt = (sand_i == 0u && sand_j == 0u) ? 0u : ((sand_i != 0u && sand_j != 0u) ? 2u : 1u);
                GranPairEdgeGpu pe = (GranPairEdgeGpu)0;
                pe.a     = i;
                pe.b     = j;
                pe.flags = pt | 0x80000000u; // One-sided directed edge: breaks Newton's 3rd law!
                pairs[e] = pe;
                InterlockedAdd(edge_cnt[i], 1u);
            } else {
                InterlockedAdd(counters[7], 1u);
                InterlockedAdd(counters[13], 1u);
            }
            continue;
        }

        bool emit = (i < j);
        if (!emit) {
            uint cnt_j  = min(tk_cnt[j], GRAN_DSA_TOPK);
            uint base_j = j * GRAN_DSA_TOPK;
            bool j_has_i = false;
            [loop]
            for (uint n = 0u; n < cnt_j; ++n) {
                if (tk_ids[base_j + n] == i) {
                    j_has_i = true;
                    break;
                }
            }
            emit = !j_has_i;
        }

        if (emit) {
            uint a = min(i, j);
            uint b = max(i, j);
            uint e = 0u;
            InterlockedAdd(counters[0], 1u, e);
            if (e < u->max_pairs) {
                uint sand_j = b_in[j].is_sand;
                uint pt = (sand_i == 0u && sand_j == 0u) ? 0u : ((sand_i != 0u && sand_j != 0u) ? 2u : 1u);
                GranPairEdgeGpu pe = (GranPairEdgeGpu)0;
                pe.a     = a;
                pe.b     = b;
                pe.flags = pt;
                pairs[e] = pe;
                InterlockedAdd(edge_cnt[a], 1u);
                InterlockedAdd(edge_cnt[b], 1u);
            } else {
                InterlockedAdd(counters[7], 1u);
                InterlockedAdd(counters[13], 1u);
            }
        }
    }
}
