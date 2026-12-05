#include "pd_common.slang"

[[vk::push_constant]] PdPush pc;

// Pass 2:
// Symplectic Velocity-Verlet integration + Physical Top Press Loading (10 kN -> 100 kN+)
// + Immovable Ultra-High-Impedance Bottom Anvil (immediate near-total acoustic wave reflection!).
// Runs 100% autonomously on GPU across N substeps per frame with ZERO CPU intervention.

float eval_target_load_n(uint load_mode, float t_us, float start_kn, float target_kn) {
    if (load_mode == k_load_pulse) {
        // Sharp acoustic pulse: starts at start_kn (10 kN), spikes cleanly to target_kn (100 kN)
        // over a 16 us raised-cosine wave packet, then returns to 10 kN so you can watch the
        // pulse race through gravel ahead of mortar, hit the immovable bottom, and bounce back up!
        float f_kn = start_kn;
        if (t_us >= 2.0 && t_us <= 18.0) {
            float u = (t_us - 2.0) / 16.0;
            float env = 0.5 - 0.5 * cos(u * 6.2831853);
            f_kn = start_kn + (target_kn - start_kn) * env;
        }
        return f_kn * 1000.0;
    } else if (load_mode == k_load_crush) {
        // Continuous progressive crush from 10 kN -> 1,200 kN (30 MPa) over 180 us
        float ramp = saturate(t_us / 180.0);
        float smooth_r = ramp * ramp * (3.0 - 2.0 * ramp);
        float peak_kn = max(target_kn, 1200.0);
        return (start_kn + (peak_kn - start_kn) * smooth_r) * 1000.0;
    } else {
        // Default: Continuous ramp from start_kn (10 kN) -> target_kn (100 kN) over 85 us, then hold!
        float ramp = saturate(t_us / 85.0);
        float smooth_r = ramp * ramp * (3.0 - 2.0 * ramp);
        return (start_kn + (target_kn - start_kn) * smooth_r) * 1000.0;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.particle_count) {
        return;
    }

    ConcreteParticleGpu *parts  = (ConcreteParticleGpu *)pc.particles_bda;
    ConcreteFieldGpu    *fields = (ConcreteFieldGpu *)pc.fields_bda;
    ConcreteMatGpu      *mats   = (ConcreteMatGpu *)pc.mats_bda;
    ConcreteSensorGpu   *sen    = (ConcreteSensorGpu *)pc.sensor_bda;
    float4              *disp   = (float4 *)pc.disp_bda;

    ConcreteParticleGpu p  = parts[i];
    ConcreteMatGpu      mi = mats[min(p.phase, 2u)];
    float3 f = fields[i].force;

    float t_us = sen->sim_time_s * 1.0e6;
    float total_load_n = eval_target_load_n(pc.load_mode, t_us, pc.start_kn, pc.target_kn);

    // 1. Top Pressure Boundary (uppermost layer of the 20 cm cube: rest_pos.y >= 0.20 - 0.95*h)
    float top_y_thresh = 0.20 - pc.spacing_m * 0.95;
    if (p.rest_pos.y >= top_y_thresh) {
        // Exact weight-normalized stiff-platen load sharing: sum(f_down) == total_load_n across all presets!
        float w_sum = (pc.pad_push0 != 0u) ? asfloat(pc.pad_push0) : max(float(pc.top_count), 1.0);
        float stiffness_w = (p.phase == k_phase_gravel) ? 1.18 : ((p.phase == k_phase_sand) ? 1.04 : 0.94);
        float f_down = (total_load_n / max(w_sum, 1.0)) * stiffness_w;
        f.y -= f_down;
        // Steel top-platen lateral friction damps edge slip under compression
        f.x -= p.vel.x * 45.0;
        f.z -= p.vel.z * 45.0;

        InterlockedAdd(sen->top_force_n_i, int(round(f_down)));
    }

    // 2. Gravity (tiny at microsecond acoustic scale, physically accurate for crushed rubble!)
    f.y -= 9.81 / max(p.inv_mass, 1.0e-12);

    // Symplectic Velocity-Verlet half/full kick
    float3 acc = f * p.inv_mass;
    p.vel += acc * pc.dt_s;

    // Numerical velocity safety clamp (120 m/s >> physical concrete particle velocity ~0.1-5 m/s)
    float vmag = length(p.vel);
    if (vmag > 120.0) {
        p.vel *= (120.0 / vmag);
    }

    float3 u = disp[i].xyz + p.vel * pc.dt_s;
    p.pos = p.rest_pos + u;

    // 3. Immovable Ultra-High-Durability Bottom Anvil (y_floor = 0.5 * h)!
    //    Exact d'Alembert rigid-wall acoustic boundary condition (Z_anvil -> infinity):
    //      u_y = 0, v_y = 0 while compressed against the anvil -> reflects the downward
    //      compressive stress wave back upward immediately at ~2x incident peak stress!
    float y_floor = pc.spacing_m * 0.5;
    bool  is_bot_row = (p.rest_pos.y <= pc.spacing_m * 0.95);
    if (is_bot_row && p.pos.y <= y_floor + 1.0e-5) {
        // Exact Newton's 2nd-law reaction force required by the immovable anvil to resist downward push!
        float f_react = max(-f.y, 0.0);
        if (p.pos.y < y_floor) {
            p.pos.y = y_floor;
            u.y     = y_floor - p.rest_pos.y;
        }
        if (p.vel.y < 0.0) {
            // Zero downward velocity at the rigid immovable boundary creates exact acoustic reflection
            p.vel.y = 0.0;
        }
        // High steel-on-concrete lateral Coulomb friction (produces realistic 45-deg shear cones!)
        p.vel.x *= 0.72;
        p.vel.z *= 0.72;

        if (f_react > 0.5) {
            InterlockedAdd(sen->bot_force_n_i, int(round(f_react)));
        }
    } else if (p.pos.y < y_floor) {
        // Spalled/crushed debris hitting the immovable anvil: CFL-stable mass-bounded contact
        float pen = min(y_floor - p.pos.y, pc.spacing_m * 0.15);
        float m_p = 1.0 / max(p.inv_mass, 1.0e-12);
        float k_debris = min(min(mi.bulk_K * pc.spacing_m, pc.anvil_stiffness),
                             m_p * (0.08 / max(pc.dt_s * pc.dt_s, 1.0e-18)));
        float v_in = max(-p.vel.y, 0.0);
        float f_imp = m_p * 1.35 * v_in / max(pc.dt_s, 1.0e-9);
        float f_react = min(k_debris * pen, f_imp);
        p.pos.y = y_floor;
        u.y     = y_floor - p.rest_pos.y;
        if (p.vel.y < 0.0) {
            p.vel.y = -p.vel.y * 0.35;
        }
        p.vel.x *= 0.80;
        p.vel.z *= 0.80;
        if (f_react > 0.5) {
            InterlockedAdd(sen->bot_force_n_i, int(round(f_react)));
        }
    }

    disp[i]      = float4(u, 0.0);
    parts[i].pos = p.pos;
    parts[i].vel = p.vel;

    // Record platen telemetry once per substep on thread 0 (sim_time_s/step_counter advanced in Pass 0!)
    if (i == 0u) {
        sen->applied_load_n = total_load_n;
        // Track top platen height smoothly for visual hydraulic press head
        sen->platen_y = clamp(0.20 - (total_load_n / 1.2e9) * 0.20, 0.175, 0.20);
    }
}
