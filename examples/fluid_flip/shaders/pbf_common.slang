#pragma once
#include "hw_shader_tune.slang"
#include "gold_math.slang"
#include "gold_subgroup.slang"

// ============================================================================
// Engine v0.4.0 Standalone Showcase — 100% GPU 3D Position-Based Fluid (PBF)
// Shared ABI structures (64-byte cache-line aligned, scalar block layout)
// ============================================================================

struct PbfParticle {
    float4 pos_dens;   // xyz = world position [m], w = SPH density / rest_density
    float4 pred_lam;   // xyz = predicted position x*, w = Lagrange multiplier lambda_i
    float4 vel_foam;   // xyz = velocity [m/s], w = aerated foam energy [0..1]
    float4 vort_misc;  // xyz = vorticity omega, w = original particle id / color seed
};

struct PbfParams {
    float4 tank_min_h;     // xyz = tank min [m], w = smoothing radius h [m]
    float4 tank_max_dt;    // xyz = tank max [m], w = substep dt [s]
    float4 sph_k;          // x = poly6_k, y = spiky_grad_k, z = rest_dens, w = eps_relax
    float4 scorr_k;        // x = k_corr, y = inv_w_dq, z = xsph_c, w = vort_eps
    float4 wave_piston;    // x = piston_x_min [m], y = piston_vx [m/s], z = time_s, w = wave_on
    float4 obstacle;       // xyz = sphere center [m], w = sphere radius [m] (<=0 disabled)
    float4 obstacle_vel;   // xyz = sphere vel [m/s], w = gravity_y (negative)
    uint4  grid_dim_n;     // xyz = grid cells (nx, ny, nz), w = particle count N
};

struct PbfComputePush {
    uint64_t params_bda;
    uint64_t particles_bda;
    uint64_t sorted_bda;
    uint64_t cell_counts_bda;
    uint64_t cell_offsets_bda;
    uint64_t cell_cursors_bda;
    uint64_t particle_cells_bda;
    uint     count;
    uint     total_cells;
};

static inline uint3 pbf_cell_coord(float3 pos, PbfParams p) {
    float inv_h = 1.0 / max(p.tank_min_h.w, 1.0e-4);
    int3 c = int3(floor((pos - p.tank_min_h.xyz) * inv_h));
    int3 hi = int3(int(p.grid_dim_n.x) - 1, int(p.grid_dim_n.y) - 1, int(p.grid_dim_n.z) - 1);
    c = clamp(c, int3(0, 0, 0), hi);
    return uint3(c);
}

static inline uint pbf_cell_linear(uint3 c, uint3 dim) {
    return (c.z * dim.y + c.y) * dim.x + c.x;
}

static inline float pbf_poly6(float r2, float h2, float poly6_k) {
    float d = h2 - r2;
    return (d > 0.0) ? (poly6_k * d * d * d) : 0.0;
}

static inline float3 pbf_spiky_grad(float3 r_vec, float r, float h, float spiky_k) {
    if (r <= 1.0e-5 || r >= h) {
        return float3(0.0, 0.0, 0.0);
    }
    float d = h - r;
    return r_vec * ((spiky_k * d * d) / r);
}

static inline void pbf_enforce_bounds(inout float3 pos, inout float3 vel, PbfParams p, bool adjust_vel) {
    float pad = 0.015;
    float x_min = max(p.tank_min_h.x, p.wave_piston.x) + pad;
    float x_max = p.tank_max_dt.x - pad;
    float y_min = p.tank_min_h.y + pad;
    float y_max = p.tank_max_dt.y - pad;
    float z_min = p.tank_min_h.z + pad;
    float z_max = p.tank_max_dt.z - pad;

    if (pos.x < x_min) {
        pos.x = x_min;
        if (adjust_vel) vel.x = max(vel.x * -0.15, p.wave_piston.y);
    } else if (pos.x > x_max) {
        pos.x = x_max;
        if (adjust_vel && vel.x > 0.0) vel.x *= -0.18;
    }

    if (pos.y < y_min) {
        pos.y = y_min;
        if (adjust_vel && vel.y < 0.0) {
            vel.y *= -0.12;
            vel.xz *= 0.96;
        }
    } else if (pos.y > y_max) {
        pos.y = y_max;
        if (adjust_vel && vel.y > 0.0) vel.y *= -0.15;
    }

    if (pos.z < z_min) {
        pos.z = z_min;
        if (adjust_vel && vel.z < 0.0) vel.z *= -0.18;
    } else if (pos.z > z_max) {
        pos.z = z_max;
        if (adjust_vel && vel.z > 0.0) vel.z *= -0.18;
    }

    // Moving solid sphere obstacle
    if (p.obstacle.w > 0.001) {
        float3 d = pos - p.obstacle.xyz;
        float dist2 = dot(d, d);
        float rad = p.obstacle.w + 0.02;
        if (dist2 < rad * rad) {
            float dist = sqrt(max(dist2, 1.0e-8));
            float3 n = (dist > 1.0e-4) ? (d / dist) : float3(0.0, 1.0, 0.0);
            pos = p.obstacle.xyz + n * rad;
            if (adjust_vel) {
                float3 vrel = vel - p.obstacle_vel.xyz;
                float vn = dot(vrel, n);
                if (vn < 0.0) {
                    vel -= n * (1.25 * vn);
                }
            }
        }
    }
}
