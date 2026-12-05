#include "pbf_common.slang"

[[vk::push_constant]] PbfComputePush pc;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_DispatchThreadID) {
    uint idx = gtid.x;
    if (idx >= pc.count) {
        return;
    }
    PbfParams   p     = *((PbfParams *)pc.params_bda);
    PbfParticle *pts  = (PbfParticle *)pc.particles_bda;
    uint        *cnts = (uint *)pc.cell_counts_bda;
    uint        *pcel = (uint *)pc.particle_cells_bda;

    PbfParticle pt = pts[idx];
    float dt = p.tank_max_dt.w;

    float3 pos = pt.pos_dens.xyz;
    float3 vel = pt.vel_foam.xyz;

    // External forces (gravity) + semi-implicit Euler prediction
    vel.y += p.obstacle_vel.w * dt;
    // Gentle air drag on airborne spray prevents numerical runaway
    float spd2 = dot(vel, vel);
    if (spd2 > 144.0) {
        vel *= (12.0 * rsqrt(spd2));
    }

    float3 pred = pos + vel * dt;
    pbf_enforce_bounds(pred, vel, p, false);

    pt.pred_lam.xyz = pred;
    pt.pred_lam.w   = 0.0;
    pt.vel_foam.xyz = vel;
    pts[idx]        = pt;

    uint3 cc = pbf_cell_coord(pred, p);
    uint  ci = pbf_cell_linear(cc, p.grid_dim_n.xyz);
    pcel[idx] = ci;
    InterlockedAdd(cnts[ci], 1u);
}
