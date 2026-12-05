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

    float3 pos;
    uint   is_sand;
    if (u->solver_mode == GRAN_SOLVER_MLA) {
        GranBodyMlaGpu m = ((GranBodyMlaGpu *)ds_mla_in_bda(u, pc))[i];
        pos     = m.pos;
        is_sand = (m.meta_q >> 30u) & 1u;
    } else {
        GranBodyGpu b = ((GranBodyGpu *)ds_bodies_in_bda(u, pc))[i];
        pos     = b.pos;
        is_sand = b.is_sand;
    }

    if (is_sand != 0u) {
        int3 cc = pos_to_cell_coord(pos, u->fine_origin_x, u->grid_origin_y, u->fine_origin_z,
                                    u->fine_cell_m, u->fine_gx, u->fine_gy, u->fine_gz);
        uint cidx = brick_z_cell(cc, u->fine_gx, u->fine_gy, u->fine_gz);
        InterlockedAdd(((uint *)u->fine_cnt_bda)[cidx], 1u);
    } else {
        int3 cc = pos_to_cell_coord(pos, u->coarse_origin_x, u->grid_origin_y, u->coarse_origin_z,
                                    u->coarse_cell_m, u->coarse_gx, u->coarse_gy, u->coarse_gz);
        uint cidx = brick_z_cell(cc, u->coarse_gx, u->coarse_gy, u->coarse_gz);
        InterlockedAdd(((uint *)u->coarse_cnt_bda)[cidx], 1u);
    }
}
