#include "pbf_common.slang"

[[vk::push_constant]] PbfComputePush pc;

// Finalize PBF step:
//   Pass mode 0 (bit31 == 0): Compute velocity v = (x* - x)/dt + vorticity curl omega_i -> sorted_bda
//   Pass mode 1 (bit31 == 1): Apply XSPH viscosity + vorticity confinement + foam energy -> particles_bda

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_DispatchThreadID) {
    uint idx = gtid.x;
    if (idx >= pc.count) {
        return;
    }
    PbfParams p = *((PbfParams *)pc.params_bda);
    uint mode = pc.total_cells >> 31u;

    float h       = p.tank_min_h.w;
    float h2      = h * h;
    float poly6_k = p.sph_k.x;
    float spiky_k = p.sph_k.y;
    float dt      = max(p.tank_max_dt.w, 1.0e-5);
    float inv_dt  = 1.0 / dt;
    uint3 dim     = p.grid_dim_n.xyz;

    if (mode == 0u) {
        // Read updated predicted positions from particles_bda (written by pbf_delta),
        // update velocity & write to sorted_bda so XSPH/vorticity reads coherent velocities.
        PbfParticle *src = (PbfParticle *)pc.particles_bda;
        PbfParticle *dst = (PbfParticle *)pc.sorted_bda;
        PbfParticle pi = src[idx];
        float3 x_old = pi.pos_dens.xyz;
        float3 x_new = pi.pred_lam.xyz;
        float3 vel   = (x_new - x_old) * inv_dt;
        pbf_enforce_bounds(x_new, vel, p, true);
        pi.pos_dens.xyz = x_new;
        pi.pred_lam.xyz = x_new;
        pi.vel_foam.xyz = vel;
        dst[idx] = pi;
        return;
    }

    // Mode 1: XSPH Viscosity + Vorticity Confinement + Aerated Foam Energy
    PbfParticle *src  = (PbfParticle *)pc.sorted_bda;
    PbfParticle *dst  = (PbfParticle *)pc.particles_bda;
    uint        *offs = (uint *)pc.cell_offsets_bda;
    uint        *curs = (uint *)pc.cell_cursors_bda;

    PbfParticle pi = src[idx];
    float3 xi = pi.pos_dens.xyz;
    float3 vi = pi.vel_foam.xyz;
    int3   cc = int3(pbf_cell_coord(xi, p));

    float3 xsph  = float3(0.0, 0.0, 0.0);
    float3 omega = float3(0.0, 0.0, 0.0);
    float  w_sum = 0.0;
    uint   nbrs  = 0u;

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
                    float3 xj    = src[j].pos_dens.xyz;
                    float3 r_vec = xi - xj;
                    float  r2    = dot(r_vec, r_vec);
                    if (r2 < h2 && r2 > 1.0e-10) {
                        float  r   = sqrt(r2);
                        float  w   = pbf_poly6(r2, h2, poly6_k);
                        float3 vij = src[j].vel_foam.xyz - vi;
                        xsph  += vij * w;
                        w_sum += w;
                        float3 g = pbf_spiky_grad(r_vec, r, h, spiky_k);
                        omega += cross(vij, g);
                        nbrs++;
                    }
                }
            }
        }
    }

    // Apply XSPH viscosity smoothing
    if (w_sum > 1.0e-5) {
        vi += xsph * (p.scorr_k.z / (w_sum + 1.0));
    }

    // Gentle vorticity curl kick to keep lively wave crests & eddies without exploding
    float om_len = length(omega);
    if (om_len > 1.0e-3 && nbrs >= 4u) {
        float3 eta = normalize(float3(omega.y - omega.z, omega.z - omega.x, omega.x - omega.y) + float3(0.0, 1.0e-4, 0.0));
        float3 f_vort = cross(eta, omega) * (p.scorr_k.w * min(om_len, 40.0) / max(om_len, 1.0e-3));
        vi += f_vort * dt;
    }

    // Update aerated foam energy: ONLY true surface spray & fast crashing crests (low neighbor count + high speed)
    float spd      = length(vi);
    float crest    = saturate((14.0 - float(nbrs)) / 11.0);
    float fast_t   = saturate((spd - 2.35) / 3.4);
    float gen_foam = crest * crest * (0.25 + 0.95 * fast_t) + saturate((spd - 4.2) / 3.0) * 0.45 * crest;
    float foam     = max(pi.vel_foam.w * exp(-dt * 2.8), saturate(gen_foam));

    pbf_enforce_bounds(xi, vi, p, true);
    pi.pos_dens.xyz = xi;
    pi.pred_lam.xyz = xi;
    pi.vel_foam.xyz = vi;
    pi.vel_foam.w   = foam;
    pi.vort_misc.xyz = omega;
    dst[idx] = pi;
}
