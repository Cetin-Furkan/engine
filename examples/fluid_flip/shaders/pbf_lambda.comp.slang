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
    PbfParticle *pts  = (PbfParticle *)pc.sorted_bda;
    uint        *offs = (uint *)pc.cell_offsets_bda;
    uint        *curs = (uint *)pc.cell_cursors_bda;

    PbfParticle pi = pts[idx];
    float3 xi = pi.pred_lam.xyz;

    float h       = p.tank_min_h.w;
    float h2      = h * h;
    float poly6_k = p.sph_k.x;
    float spiky_k = p.sph_k.y;
    float inv_rho0 = 1.0 / max(p.sph_k.z, 1.0e-3);

    uint3 dim = p.grid_dim_n.xyz;
    int3  cc  = int3(pbf_cell_coord(xi, p));

    float  rho        = 0.0;
    float3 grad_i     = float3(0.0, 0.0, 0.0);
    float  sum_grad2  = 0.0;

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
                    float3 r_vec = xi - pts[j].pred_lam.xyz;
                    float  r2    = dot(r_vec, r_vec);
                    if (r2 < h2) {
                        rho += pbf_poly6(r2, h2, poly6_k);
                        if (j != idx && r2 > 1.0e-10) {
                            float  r = sqrt(r2);
                            float3 g = pbf_spiky_grad(r_vec, r, h, spiky_k) * inv_rho0;
                            grad_i    += g;
                            sum_grad2 += dot(g, g);
                        }
                    }
                }
            }
        }
    }

    sum_grad2 += dot(grad_i, grad_i);
    float c_i = max(rho * inv_rho0 - 1.0, 0.0);
    float lambda_i = -c_i / (sum_grad2 + p.sph_k.w);

    pts[idx].pos_dens.w = rho * inv_rho0;
    pts[idx].pred_lam.w = lambda_i;
}
