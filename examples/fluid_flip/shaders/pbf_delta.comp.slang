#include "pbf_common.slang"

[[vk::push_constant]] PbfComputePush pc;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_DispatchThreadID) {
    uint idx = gtid.x;
    if (idx >= pc.count) {
        return;
    }
    PbfParams    p    = *((PbfParams *)pc.params_bda);
    PbfParticle *src  = (PbfParticle *)pc.sorted_bda;
    PbfParticle *dst  = (PbfParticle *)pc.particles_bda; // ping-pong target for updated pred_lam!
    uint        *offs = (uint *)pc.cell_offsets_bda;
    uint        *curs = (uint *)pc.cell_cursors_bda;

    PbfParticle pi = src[idx];
    float3 xi      = pi.pred_lam.xyz;
    float  lam_i   = pi.pred_lam.w;

    float h        = p.tank_min_h.w;
    float h2       = h * h;
    float poly6_k  = p.sph_k.x;
    float spiky_k  = p.sph_k.y;
    float inv_rho0 = 1.0 / max(p.sph_k.z, 1.0e-3);
    float k_corr   = p.scorr_k.x;
    float inv_w_dq = p.scorr_k.y;

    uint3 dim = p.grid_dim_n.xyz;
    int3  cc  = int3(pbf_cell_coord(xi, p));

    float3 dp = float3(0.0, 0.0, 0.0);

    [loop]
    for (int dz = -1; dz <= 1; ++dz) {
        int cz = cc.z + dz;
        if (cz < 0 || cz >= int(dim.z)) continue;
        [loop]
        for (int dy = -1; dy <= 1; ++dy) {
            int cy = cc.y + dy;
            if (cy < 0 || cy >= int(dim.y)) continue;
            [loop]
            for (int dx = -1; dx <= 1; ++dx) {
                int cx = cc.x + dx;
                if (cx < 0 || cx >= int(dim.x)) continue;
                uint cell = pbf_cell_linear(uint3(cx, cy, cz), dim);
                uint beg  = offs[cell];
                uint end  = curs[cell];
                [loop]
                for (uint j = beg; j < end; ++j) {
                    if (j == idx) continue;
                    float4 pj = src[j].pred_lam;
                    float3 r_vec = xi - pj.xyz;
                    float  r2    = dot(r_vec, r_vec);
                    if (r2 < h2 && r2 > 1.0e-10) {
                        float r = sqrt(r2);
                        // Macklin & Muller tensile instability artificial pressure s_corr
                        float ratio = pbf_poly6(r2, h2, poly6_k) * inv_w_dq;
                        float r2_q  = ratio * ratio;
                        float s_corr = -k_corr * (r2_q * r2_q);
                        float3 g = pbf_spiky_grad(r_vec, r, h, spiky_k);
                        dp += (lam_i + pj.w + s_corr) * g;
                    }
                }
            }
        }
    }

    dp *= inv_rho0;
    // Clamp per-iteration correction for rock-solid unconditional stability
    float dp_len = length(dp);
    float max_dp = h * 0.35;
    if (dp_len > max_dp) {
        dp *= (max_dp / dp_len);
    }

    float3 new_pred = xi + dp;
    float3 dummy_v  = pi.vel_foam.xyz;
    pbf_enforce_bounds(new_pred, dummy_v, p, false);

    pi.pred_lam.xyz = new_pred;
    dst[idx] = pi;
}
