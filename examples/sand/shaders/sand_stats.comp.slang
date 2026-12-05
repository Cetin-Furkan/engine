#include "sand_common.slang"

[[vk::push_constant]] SandGenPush pc;

// Wave-first SLM reduction (max 8 waves for 64 threads; 4 waves on Iris Xe Wave16, zero bank conflicts!)
// SAND_TRIS_PER_GRAIN = 5120 = 80 * 64 -> every workgroup belongs strictly to one grain.
groupshared float sh_w[8][13];

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID, uint3 lid3 : SV_GroupThreadID) {
    uint tri_global = gid.x;
    uint lid        = lid3.x;
    uint total_tris = pc.grain_count * SAND_TRIS_PER_GRAIN;

    float3 lo_l  = float3( 1.0e9,  1.0e9,  1.0e9);
    float3 hi_l  = float3(-1.0e9, -1.0e9, -1.0e9);
    float  wy_lo =  1.0e9;
    float  wy_hi = -1.0e9;
    float  vol   = 0.0;
    float  area  = 0.0;
    float3 cvol  = float3(0.0);

    if (tri_global < total_tris) {
        uint grain_idx = tri_global / SAND_TRIS_PER_GRAIN;
        SandVertGpu   *verts = (SandVertGpu   *)pc.verts_bda;
        SandRecipeGpu *rc    = &((SandRecipeGpu *)pc.recipes_bda)[grain_idx];

        uint vbase = tri_global * 3u;
        float3 p0  = verts[vbase + 0u].pos_edge.xyz;
        float3 p1  = verts[vbase + 1u].pos_edge.xyz;
        float3 p2  = verts[vbase + 2u].pos_edge.xyz;

        // Recover full 3D rotation-invariant local principal coords via transpose(rot) * p
        float3 c0 = rc->rot_col0.xyz;
        float3 c1 = rc->rot_col1.xyz;
        float3 c2 = rc->rot_col2.xyz;
        float3 l0 = float3(dot(p0, c0), dot(p0, c1), dot(p0, c2));
        float3 l1 = float3(dot(p1, c0), dot(p1, c1), dot(p1, c2));
        float3 l2 = float3(dot(p2, c0), dot(p2, c1), dot(p2, c2));

        lo_l  = min(l0, min(l1, l2));
        hi_l  = max(l0, max(l1, l2));
        wy_lo = min(p0.y, min(p1.y, p2.y));
        wy_hi = max(p0.y, max(p1.y, p2.y));

        float v6 = dot(p0, cross(p1, p2));
        vol      = v6 * (1.0 / 6.0);
        cvol     = vol * (p0 + p1 + p2) * 0.25;
        area     = 0.5 * length(cross(p1 - p0, p2 - p0));
    }

    uint w_sz  = WaveGetLaneCount();
    uint w_id  = lid / w_sz;
    uint w_cnt = (64u + w_sz - 1u) / w_sz;

    float w0  = WaveActiveMin(lo_l.x);
    float w1  = WaveActiveMin(wy_lo);
    float w2  = WaveActiveMin(lo_l.z);
    float w3  = WaveActiveMax(hi_l.x);
    float w4  = WaveActiveMax(wy_hi);
    float w5  = WaveActiveMax(hi_l.z);
    float w6  = WaveActiveSum(vol);
    float w7  = WaveActiveSum(area);
    float w8  = WaveActiveSum(cvol.x);
    float w9  = WaveActiveSum(cvol.y);
    float w10 = WaveActiveSum(cvol.z);
    float w11 = WaveActiveMin(lo_l.y);
    float w12 = WaveActiveMax(hi_l.y);

    if (WaveIsFirstLane()) {
        sh_w[w_id][0]  = w0;  sh_w[w_id][1]  = w1;  sh_w[w_id][2]  = w2;
        sh_w[w_id][3]  = w3;  sh_w[w_id][4]  = w4;  sh_w[w_id][5]  = w5;
        sh_w[w_id][6]  = w6;  sh_w[w_id][7]  = w7;  sh_w[w_id][8]  = w8;
        sh_w[w_id][9]  = w9;  sh_w[w_id][10] = w10;
        sh_w[w_id][11] = w11; sh_w[w_id][12] = w12;
    }
    GroupMemoryBarrierWithGroupSync();

    if (lid == 0u && tri_global < total_tris) {
        float r_min_x  = sh_w[0][0],  r_min_wy = sh_w[0][1],  r_min_z  = sh_w[0][2];
        float r_max_x  = sh_w[0][3],  r_max_wy = sh_w[0][4],  r_max_z  = sh_w[0][5];
        float r_vol    = sh_w[0][6],  r_ar     = sh_w[0][7];
        float r_cx     = sh_w[0][8],  r_cy     = sh_w[0][9],  r_cz     = sh_w[0][10];
        float r_min_ly = sh_w[0][11], r_max_ly = sh_w[0][12];

        for (uint w = 1u; w < w_cnt; ++w) {
            r_min_x  = min(r_min_x,  sh_w[w][0]);
            r_min_wy = min(r_min_wy, sh_w[w][1]);
            r_min_z  = min(r_min_z,  sh_w[w][2]);
            r_max_x  = max(r_max_x,  sh_w[w][3]);
            r_max_wy = max(r_max_wy, sh_w[w][4]);
            r_max_z  = max(r_max_z,  sh_w[w][5]);
            r_vol   += sh_w[w][6];
            r_ar    += sh_w[w][7];
            r_cx    += sh_w[w][8];
            r_cy    += sh_w[w][9];
            r_cz    += sh_w[w][10];
            r_min_ly = min(r_min_ly, sh_w[w][11]);
            r_max_ly = max(r_max_ly, sh_w[w][12]);
        }

        uint grain_idx = tri_global / SAND_TRIS_PER_GRAIN;
        SandStatsGpu *stats = (SandStatsGpu *)pc.stats_bda;

        InterlockedMin(stats[grain_idx].min_x_i,  int(round(r_min_x  * 1000000.0)));
        InterlockedMax(stats[grain_idx].max_x_i,  int(round(r_max_x  * 1000000.0)));
        InterlockedMin(stats[grain_idx].min_y_i,  int(round(r_min_wy * 1000000.0)));
        InterlockedMax(stats[grain_idx].max_y_i,  int(round(r_max_wy * 1000000.0)));
        InterlockedMin(stats[grain_idx].min_z_i,  int(round(r_min_z  * 1000000.0)));
        InterlockedMax(stats[grain_idx].max_z_i,  int(round(r_max_z  * 1000000.0)));
        InterlockedMin(stats[grain_idx].min_ly_i, int(round(r_min_ly * 1000000.0)));
        InterlockedMax(stats[grain_idx].max_ly_i, int(round(r_max_ly * 1000000.0)));

        InterlockedAdd(stats[grain_idx].vol_acc_i,  int(round(r_vol * 10000000.0)));
        InterlockedAdd(stats[grain_idx].area_acc_u, uint(max(round(r_ar * 1000000.0), 0.0)));
        InterlockedAdd(stats[grain_idx].cx_acc_i,   int(round(r_cx  * 10000000.0)));
        InterlockedAdd(stats[grain_idx].cy_acc_i,   int(round(r_cy  * 10000000.0)));
        InterlockedAdd(stats[grain_idx].cz_acc_i,   int(round(r_cz  * 10000000.0)));
    }
}
