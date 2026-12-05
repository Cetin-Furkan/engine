#include "sand_common.slang"

[[vk::push_constant]] SandGenPush pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint v_idx       = gid.x;
    uint total_verts = pc.grain_count * SAND_VERTS_PER_GRAIN;
    if (v_idx >= total_verts) {
        return;
    }

    uint grain_idx = v_idx / SAND_VERTS_PER_GRAIN;

    SandSpecGpu  *specs = (SandSpecGpu  *)pc.specs_bda;
    SandVertGpu  *verts = (SandVertGpu  *)pc.verts_bda;
    SandStatsGpu *stats = (SandStatsGpu *)pc.stats_bda;

    SandSpecGpu sp = specs[grain_idx];

    float min_x  = float(stats[grain_idx].min_x_i)  * 1.0e-6;
    float max_x  = float(stats[grain_idx].max_x_i)  * 1.0e-6;
    float min_y  = float(stats[grain_idx].min_y_i)  * 1.0e-6;
    float max_y  = float(stats[grain_idx].max_y_i)  * 1.0e-6;
    float min_z  = float(stats[grain_idx].min_z_i)  * 1.0e-6;
    float max_z  = float(stats[grain_idx].max_z_i)  * 1.0e-6;
    float min_ly = float(stats[grain_idx].min_ly_i) * 1.0e-6;
    float max_ly = float(stats[grain_idx].max_ly_i) * 1.0e-6;

    float  vol_signed = float(stats[grain_idx].vol_acc_i) * 1.0e-7;
    float  vol_raw    = max(abs(vol_signed), 1.0e-5);
    float  vol_div    = (abs(vol_signed) > 1.0e-5) ? vol_signed : 1.0e-5;
    float  area_raw   = max(float(stats[grain_idx].area_acc_u) * 1.0e-6, 1.0e-5);
    float3 ctr_raw    = float3(float(stats[grain_idx].cx_acc_i),
                               float(stats[grain_idx].cy_acc_i),
                               float(stats[grain_idx].cz_acc_i)) * (1.0e-7 / vol_div);

    // Pure rotation-invariant local principal extents for exact ASTM Zingg L:I:S!
    float3 ext_raw = max(float3(max_x - min_x, max_ly - min_ly, max_z - min_z), float3(1.0e-3));
    float  max_dim = max(ext_raw.x, max(ext_raw.y, ext_raw.z));
    float  disp_s  = (sp.zingg_scale.w * 2.0) / max_dim;

    // Ground every grain flush on y = 0.000 and center XZ on its centroid!
    float3 p = verts[v_idx].pos_edge.xyz;
    float3 p_grounded = float3((p.x - ctr_raw.x) * disp_s,
                               (p.y - min_y)     * disp_s,
                               (p.z - ctr_raw.z) * disp_s);

    verts[v_idx].pos_edge.xyz = p_grounded + float3(sp.stage_pos.x, 0.0, sp.stage_pos.z);

    // One thread per grain writes finalized SI micro-morphometry [mm, mm^2, mm^3, mm^-1]!
    uint v_local = v_idx - grain_idx * SAND_VERTS_PER_GRAIN;
    if (v_local == 0u) {
        float mm_scale = sp.stage_pos.w / max_dim; // Real sand scale [mm per raw unit]
        float vol_mm3  = vol_raw  * (mm_scale * mm_scale * mm_scale);
        float area_mm2 = area_raw * (mm_scale * mm_scale);
        float ss_mm1   = area_mm2 / max(vol_mm3, 1.0e-6); // Specific Surface Area S_s = A/V [mm^-1]!

        // Exact Wadell True Sphericity Psi = pi^(1/3) * (6 V)^(2/3) / A
        float psi    = 1.46459189 * pow(6.0 * vol_raw, 2.0 / 3.0) / area_raw;
        float deq_mm = pow((6.0 * vol_mm3) / 3.14159265, 1.0 / 3.0);

        // Sort extents L >= I >= S [mm]
        float d0 = ext_raw.x * mm_scale;
        float d1 = ext_raw.y * mm_scale;
        float d2 = ext_raw.z * mm_scale;
        float a  = max(d0, max(d1, d2));
        float c  = min(d0, min(d1, d2));
        float b  = d0 + d1 + d2 - a - c;

        stats[grain_idx].volume_mm3     = vol_mm3;
        stats[grain_idx].area_mm2       = area_mm2;
        stats[grain_idx].specific_surf  = ss_mm1;
        stats[grain_idx].sphericity     = clamp(psi, 0.05, 1.0);
        stats[grain_idx].dim_L_mm       = a;
        stats[grain_idx].dim_I_mm       = b;
        stats[grain_idx].dim_S_mm       = c;
        stats[grain_idx].zingg_IL       = b / max(a, 1.0e-4);
        stats[grain_idx].zingg_SI       = c / max(b, 1.0e-4);
        stats[grain_idx].equiv_diam_mm  = deq_mm;
        stats[grain_idx].scale_to_stage = disp_s;
        stats[grain_idx].center_stage   = float4(sp.stage_pos.x,
                                                 (max_y - min_y) * disp_s * 0.5,
                                                 sp.stage_pos.z,
                                                 max_dim * disp_s * 0.5);
        stats[grain_idx].ready_flag     = 1u;
    }

    if (v_idx == 0u) {
        SandDrawIndirectGpu *ind = (SandDrawIndirectGpu *)pc.indirect_bda;
        ind[0].vertex_count   = total_verts;
        ind[0].instance_count = 1u;
        ind[0].first_vertex   = 0u;
        ind[0].first_instance = 0u;
    }
}
