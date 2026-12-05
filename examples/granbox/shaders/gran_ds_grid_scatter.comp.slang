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
    bool   need_packed = (u->sorted_packed_bda != 0u && u->specs_bda != 0u);

    float  rad      = 0.0;
    float4 quat     = float4(0.0, 0.0, 0.0, 1.0);
    float3 vel      = float3(0.0);
    uint   shape_id = 0u;
    uint   arch_id  = 0u;

    if (u->solver_mode == GRAN_SOLVER_MLA) {
        GranBodyMlaGpu m = ((GranBodyMlaGpu *)ds_mla_in_bda(u, pc))[i];
        pos     = m.pos;
        is_sand = (m.meta_q >> 30u) & 1u;
        if (need_packed) {
            rad      = unpack_r20_q(m.rad_q);
            quat     = m.quat;
            uint   exp_v = (m.rad_q >> 20u) & 0xFu;
            float  sv    = exp2(float(exp_v) - 12.0) / 524287.0;
            uint   vy_u  = (m.vq0 >> 20u) | ((m.vq1 & 0xFFu) << 12u);
            vel      = float3(float(int(m.vq0 << 12u) >> 12), float(int(vy_u << 12u) >> 12), float(int(m.vq1 << 4u) >> 12)) * sv;
            shape_id = (m.meta_q >> 24u) & 0x3Fu;
        }
    } else {
        GranBodyGpu b = ((GranBodyGpu *)ds_bodies_in_bda(u, pc))[i];
        pos     = b.pos;
        is_sand = b.is_sand;
        if (need_packed) {
            rad      = b.radius;
            quat     = b.quat;
            vel      = b.vel;
            shape_id = b.shape_id;
            arch_id  = b.arch_id;
        }
    }

    uint dst;
    if (is_sand != 0u) {
        int3 cc = pos_to_cell_coord(pos, u->fine_origin_x, u->grid_origin_y, u->fine_origin_z,
                                    u->fine_cell_m, u->fine_gx, u->fine_gy, u->fine_gz);
        uint cidx = brick_z_cell(cc, u->fine_gx, u->fine_gy, u->fine_gz);
        uint slot = 0u;
        InterlockedAdd(((uint *)u->fine_cnt_bda)[cidx], 1u, slot);
        dst = ((uint *)u->fine_off_bda)[cidx] + slot;
    } else {
        int3 cc = pos_to_cell_coord(pos, u->coarse_origin_x, u->grid_origin_y, u->coarse_origin_z,
                                    u->coarse_cell_m, u->coarse_gx, u->coarse_gy, u->coarse_gz);
        uint cidx = brick_z_cell(cc, u->coarse_gx, u->coarse_gy, u->coarse_gz);
        uint slot = 0u;
        InterlockedAdd(((uint *)u->coarse_cnt_bda)[cidx], 1u, slot);
        dst = ((uint *)u->coarse_off_bda)[cidx] + slot;
    }

    ((uint *)u->sorted_ids_bda)[dst] = i;

    if (need_packed) {
        GranShapeSpecGpu sp = ((GranShapeSpecGpu *)u->specs_bda)[shape_id];
        float3 zs = max(sp.zingg_scale.xyz, float3(0.10));
        float  zm = max(zs.x, max(zs.y, zs.z));
        float3 ax_len = (zs / zm) * rad;

        float3 ax0 = quat_rot(quat, float3(1.0, 0.0, 0.0));
        float3 ax1 = quat_rot(quat, float3(0.0, 1.0, 0.0));
        float3 ax2 = quat_rot(quat, float3(0.0, 0.0, 1.0));

        float3 v_norm = clamp(vel * 0.25, float3(-1.0), float3(1.0)); // scale 4 m/s -> 1.0
        float  ang    = clamp(sp.shape_params.x * 0.005, 0.0, 1.0);

        GranBodyPackedGpu pk;
        pk.pos             = pos;
        pk.radius          = rad;
        pk.quat            = quat;
        pk.axes_i8[0]      = pack_i8x4(ax0, 0.0);
        pk.axes_i8[1]      = pack_i8x4(ax1, 0.0);
        pk.axes_i8[2]      = pack_i8x4(ax2, 0.0);
        pk.vel_i8          = pack_i8x4(v_norm, 0.0);
        pk.orig_id         = i;
        pk.shape_meta      = (shape_id & 0xFFu) | ((is_sand & 1u) << 8u) | ((arch_id & 0xFFu) << 16u);
        pk.zingg_f16_xy    = pack_f16x2(ax_len.x, ax_len.y);
        pk.zingg_f16_z_ang = pack_f16x2(ax_len.z, ang);

        ((GranBodyPackedGpu *)u->sorted_packed_bda)[dst] = pk;
    }
}
