#include "gran_common.slang"

[[vk::push_constant]] GranDeepSeekPush pc;

// MLA-DEM Pass 2 (v3 Canonical): Indirect Canonical Pair Narrowphase + int32 Force/Torque Scatter
//   - 1 thread per canonical pair e < min(counters[0], u->max_pairs) (numthreads(64), zero SLM).
//   - Precomputes 3x3 relative affine transform R_sd, t_d once per side.
//   - Accumulates exact symmetric +qf / -qf via int32 InterlockedAdd into GranMlaAccumGpu
//     aliasing ds_mla_out_bda(u, pc) (zero extra VRAM, zero float32 atomics!).
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    GranDeepSeekUniformsGpu *u = (GranDeepSeekUniformsGpu *)pc.uniforms_bda;
    uint *counters = (uint *)u->counters_bda;
    uint  pair_cnt = min(counters[0], u->max_pairs);
    uint  e        = gid.x;
    if (e >= pair_cnt) {
        return;
    }

    uint            *pairs_mla  = (uint            *)u->topk_ids_bda;
    GranBodyMlaGpu  *b_in       = (GranBodyMlaGpu  *)ds_mla_in_bda(u, pc);
    GranMlaAccumGpu *acc        = (GranMlaAccumGpu *)ds_mla_out_bda(u, pc);
    GranMlaShapeGpu *mla_shapes = (GranMlaShapeGpu *)u->mla_shapes_bda;

    uint pk = pairs_mla[e];
    uint a  = pk & 0xFFFFu;
    uint b  = pk >> 16u;

    mla_eval_pair_narrowphase(a, b, u, b_in, acc, mla_shapes);
}
