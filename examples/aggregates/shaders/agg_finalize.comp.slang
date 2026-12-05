#include "agg_common.slang"

[[vk::push_constant]] AggGenPush pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint v_idx       = gid.x;
    uint total_verts = pc.stone_count * AGG_VERTS_PER_STONE;
    if (v_idx >= total_verts) {
        return;
    }

    uint stone_idx = v_idx / AGG_VERTS_PER_STONE;

    AggregateSpecGpu   *specs = (AggregateSpecGpu   *)pc.specs_bda;
    AggregateVertGpu   *verts = (AggregateVertGpu   *)pc.verts_bda;
    AggregateStatsGpu  *stats = (AggregateStatsGpu  *)pc.stats_bda;

    AggregateSpecGpu sp = specs[stone_idx];

    // Read finalized integer morphometry accumulators (written in Pass 2, strictly read-only here!)
    float min_x  = float(stats[stone_idx].min_x_i)  * 1.0e-6;
    float max_x  = float(stats[stone_idx].max_x_i)  * 1.0e-6;
    float min_y  = float(stats[stone_idx].min_y_i)  * 1.0e-6;
    float max_y  = float(stats[stone_idx].max_y_i)  * 1.0e-6;
    float min_z  = float(stats[stone_idx].min_z_i)  * 1.0e-6;
    float max_z  = float(stats[stone_idx].max_z_i)  * 1.0e-6;
    float min_ly = float(stats[stone_idx].min_ly_i) * 1.0e-6;
    float max_ly = float(stats[stone_idx].max_ly_i) * 1.0e-6;

    float vol_signed = float(stats[stone_idx].vol_acc_i) * 1.0e-7;
    float vol_raw    = max(abs(vol_signed), 1.0e-5);
    float vol_div    = (abs(vol_signed) > 1.0e-5) ? vol_signed : 1.0e-5;
    float area_raw   = max(float(stats[stone_idx].area_acc_u) * 1.0e-6, 1.0e-5);
    float3 ctr_raw   = float3(float(stats[stone_idx].cx_acc_i),
                              float(stats[stone_idx].cy_acc_i),
                              float(stats[stone_idx].cz_acc_i)) * (1.0e-7 / vol_div);

    // Pure rotation-invariant local principal extents for exact ASTM Zingg L:I:S!
    float3 ext_raw = max(float3(max_x - min_x, max_ly - min_ly, max_z - min_z), float3(1.0e-3));
    float  max_dim = max(ext_raw.x, max(ext_raw.y, ext_raw.z));
    float  disp_s  = (sp.zingg_scale.w * 2.0) / max_dim;

    // Ground the stone cleanly on y = 0.000 and center XZ on its true volume centroid!
    float3 p = verts[v_idx].pos_edge.xyz;
    float3 p_grounded = float3((p.x - ctr_raw.x) * disp_s,
                               (p.y - min_y)     * disp_s,
                               (p.z - ctr_raw.z) * disp_s);

    // Store world position at its gallery stage slot (x, 0, z)
    verts[v_idx].pos_edge.xyz = p_grounded + float3(sp.stage_pos.x, 0.0, sp.stage_pos.z);

    // One single thread per stone writes finalized SI rock morphometry (disjoint float fields!)
    uint v_local = v_idx - stone_idx * AGG_VERTS_PER_STONE;
    if (v_local == 0u) {
        // Real physical coarse aggregate scale (nominal diameter sp.stage_pos.w [mm], e.g. 28..45 mm)
        float mm_scale  = sp.stage_pos.w / max_dim; // [mm per raw unit]
        float cm_scale  = mm_scale * 0.1;           // [cm per raw unit]
        float vol_cm3   = vol_raw  * (cm_scale * cm_scale * cm_scale);
        float area_cm2  = area_raw * (cm_scale * cm_scale);

        // Exact Wadell True Sphericity Psi = pi^(1/3) * (6 V)^(2/3) / A  in (0..1]
        float psi = 1.46459189 * pow(6.0 * vol_raw, 2.0 / 3.0) / area_raw;
        float deq_mm = pow((6.0 * vol_cm3) / 3.14159265, 1.0 / 3.0) * 10.0;

        // Sort extents L >= I >= S [mm] (combine true bounding extents with Zingg principal ratios)
        float d0 = ext_raw.x * mm_scale;
        float d1 = ext_raw.y * mm_scale;
        float d2 = ext_raw.z * mm_scale;
        // Sort 3 numbers descending: L >= I >= S
        float a = max(d0, max(d1, d2));
        float c = min(d0, min(d1, d2));
        float b = d0 + d1 + d2 - a - c;

        stats[stone_idx].volume_cm3     = vol_cm3;
        stats[stone_idx].area_cm2       = area_cm2;
        stats[stone_idx].sphericity     = clamp(psi, 0.05, 1.0);
        stats[stone_idx].equiv_diam_mm  = deq_mm;
        stats[stone_idx].dim_L_mm       = a;
        stats[stone_idx].dim_I_mm       = b;
        stats[stone_idx].dim_S_mm       = c;
        stats[stone_idx].zingg_IL       = b / max(a, 1.0e-3);
        stats[stone_idx].zingg_SI       = c / max(b, 1.0e-3);
        stats[stone_idx].scale_to_stage = disp_s;
        stats[stone_idx].centroid_raw_x = ctr_raw.x;
        stats[stone_idx].centroid_raw_z = ctr_raw.z;
        stats[stone_idx].center_stage   = float4(sp.stage_pos.x,
                                                 (max_y - min_y) * disp_s * 0.5,
                                                 sp.stage_pos.z,
                                                 max_dim * disp_s * 0.5);
        stats[stone_idx].ready_flag     = 1u;
    }

    // Thread 0 fills the GPU VkDrawIndirectCommand for zero-CPU draw invocation!
    if (v_idx == 0u) {
        AggDrawIndirectGpu *ind = (AggDrawIndirectGpu *)pc.indirect_bda;
        ind[0].vertex_count   = total_verts;
        ind[0].instance_count = 1u;
        ind[0].first_vertex   = 0u;
        ind[0].first_instance = 0u;
    }
}
