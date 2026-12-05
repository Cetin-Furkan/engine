#include "rve_common.slang"

[[vk::push_constant]] RvePush pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RveUniformsGpu *u      = (RveUniformsGpu *)pc.uniforms_bda;
    uint            i      = tid.x;
    if (i >= u->node_count) {
        return;
    }

    RveNodeGpu     *nodes  = (RveNodeGpu     *)u->nodes_bda;
    RveFieldGpu    *fields = (RveFieldGpu    *)u->fields_bda;
    RveSimStateGpu *st     = (RveSimStateGpu *)u->state_bda;

    RveNodeGpu n = nodes[i];
    float  dt  = u->dt_s;
    float  h   = u->spacing_m;
    float  A_n = h * h;

    float Lx = float(u->nx) * u->box_size_m;
    float Ly = float(u->ny) * u->box_size_m;
    float Lz = float(u->nz) * u->box_size_m;

    float ramp_main  = eval_smooth_ramp(pc.step_idx, pc.total_steps);
    float ramp_conf  = (u->load_mode == RVE_LOAD_DIRECT_SHEAR)
                     ? eval_smooth_ramp(pc.step_idx, max(pc.total_steps / 5u, 1u))
                     : eval_confine_ramp(pc.step_idx, pc.total_steps);
    float ramp_shear = eval_shear_ramp(pc.step_idx, pc.total_steps);

    float disp_y_top = u->target_strain * Ly * ramp_main;
    float p_conf_cur = u->confining_pa * ramp_conf;
    float p_ax_cur   = u->target_axial_pa * ramp_main;

    if (i == 0u) {
        st->step_counter         = st->step_counter + 1u;
        st->sim_time_s           = st->sim_time_s + dt;
        st->platen_y             = (u->load_mode == RVE_LOAD_UNIAXIAL_COMP || u->load_mode == RVE_LOAD_TRIAXIAL)
                                 ? (Ly - disp_y_top) : Ly;
        st->platen_x             = (u->load_mode == RVE_LOAD_DIRECT_SHEAR) ? (u->target_strain * Ly * 1.5 * ramp_shear) : 0.0;
        st->current_confining_pa = p_conf_cur;
        st->current_axial_pa     = (u->load_mode == RVE_LOAD_HYDROSTATIC) ? ((u->target_axial_pa > 1.0e3) ? p_ax_cur : p_conf_cur) : p_ax_cur;
        st->current_strain       = u->target_strain * ((u->load_mode == RVE_LOAD_DIRECT_SHEAR) ? ramp_shear : ramp_main);
        (void)Lx; (void)Lz;
    }

    if (n.node_type != RVE_NODE_BINDER) {
        return;
    }

    float3 f = fields[i].force;

    if (u->load_mode == RVE_LOAD_UNIAXIAL_COMP) {
        if ((n.bmask & RVE_BMASK_Y_POS) != 0u) {
            float y_target = n.rest_pos.y - disp_y_top;
            float f_up = max(f.y, 0.0);
            n.vel.y = (y_target - n.pos.y) / max(dt, 1.0e-12);
            n.pos.y = y_target;
            f.y = 0.0;
            // Mild platen friction
            f.x -= n.vel.x * u->platen_mu * 30.0;
            f.z -= n.vel.z * u->platen_mu * 30.0;
            if (f_up > 0.005) InterlockedAdd(st->top_force_n_i, int(round(f_up * 100.0)));
        }
    } else if (u->load_mode == RVE_LOAD_TRIAXIAL) {
        // Lateral confinement pressure on +-X and +-Z faces
        if ((n.bmask & RVE_BMASK_X_NEG) != 0u) f.x += p_conf_cur * A_n;
        if ((n.bmask & RVE_BMASK_X_POS) != 0u) f.x -= p_conf_cur * A_n;
        if ((n.bmask & RVE_BMASK_Z_NEG) != 0u) f.z += p_conf_cur * A_n;
        if ((n.bmask & RVE_BMASK_Z_POS) != 0u) f.z -= p_conf_cur * A_n;

        if ((n.bmask & RVE_BMASK_Y_POS) != 0u) {
            float y_target = n.rest_pos.y - disp_y_top;
            float f_up = max(f.y, 0.0);
            n.vel.y = (y_target - n.pos.y) / max(dt, 1.0e-12);
            n.pos.y = y_target;
            f.y = 0.0;
            f.x -= n.vel.x * u->platen_mu * 25.0;
            f.z -= n.vel.z * u->platen_mu * 25.0;
            if (f_up > 0.005) InterlockedAdd(st->top_force_n_i, int(round(f_up * 100.0)));
        }
    } else if (u->load_mode == RVE_LOAD_DIRECT_SHEAR) {
        // Genuine split-box direct shear kinematics (preload decoupled from shear ramp):
        //   Phase 1 (t_frac <= 0.25): ramp normal confining stress p_conf_cur on Y_POS with disp_x_top = 0
        //   Phase 2 (t_frac >  0.25): hold p_conf steady and smoothly ramp disp_x_top
        float disp_x_top = u->target_strain * Ly * 1.5 * ramp_shear;
        bool is_side = (n.bmask & (RVE_BMASK_X_NEG | RVE_BMASK_X_POS | RVE_BMASK_Z_NEG | RVE_BMASK_Z_POS)) != 0u;
        if (n.rest_pos.y >= 0.55 * Ly) {
            if ((n.bmask & RVE_BMASK_Y_POS) != 0u) {
                f.y -= p_conf_cur * A_n;
            }
            if ((n.bmask & RVE_BMASK_Y_POS) != 0u || is_side) {
                float x_target = n.rest_pos.x + disp_x_top;
                float f_shear  = max(-f.x, 0.0);
                n.vel.x = (x_target - n.pos.x) / max(dt, 1.0e-12);
                n.pos.x = x_target;
                f.x = 0.0;
                n.vel.z = 0.0;
                n.pos.z = n.rest_pos.z;
                f.z = 0.0;
                if (f_shear > 0.005) InterlockedAdd(st->top_force_n_i, int(round(f_shear * 100.0)));
            }
        } else if (n.rest_pos.y <= 0.45 * Ly && (n.bmask & RVE_BMASK_Y_NEG) == 0u && is_side) {
            float f_react = max(f.x, 0.0);
            n.vel.x = 0.0;
            n.pos.x = n.rest_pos.x;
            f.x = 0.0;
            n.vel.z = 0.0;
            n.pos.z = n.rest_pos.z;
            f.z = 0.0;
            if (f_react > 0.005) InterlockedAdd(st->bot_force_n_i, int(round(f_react * 100.0)));
        }
    } else {
        // RVE_LOAD_HYDROSTATIC: equal inward pressure on all 6 faces
        float p_iso = (u->target_axial_pa > 1.0e3) ? p_ax_cur : p_conf_cur;
        if ((n.bmask & RVE_BMASK_X_NEG) != 0u) f.x += p_iso * A_n;
        if ((n.bmask & RVE_BMASK_X_POS) != 0u) f.x -= p_iso * A_n;
        if ((n.bmask & RVE_BMASK_Z_NEG) != 0u) f.z += p_iso * A_n;
        if ((n.bmask & RVE_BMASK_Z_POS) != 0u) f.z -= p_iso * A_n;
        if ((n.bmask & RVE_BMASK_Y_NEG) != 0u) f.y += p_iso * A_n;
        if ((n.bmask & RVE_BMASK_Y_POS) != 0u) {
            f.y -= p_iso * A_n;
            if (p_iso * A_n > 0.005) InterlockedAdd(st->top_force_n_i, int(round(p_iso * A_n * 100.0)));
        }
    }

    // Symplectic Velocity-Verlet integration
    float3 acc = f * n.inv_mass;
    n.vel += acc * dt;
    // Gentle quasi-static background damping + vertical preload collar damping in direct shear
    n.vel *= (1.0 - 0.0025);
    if (u->load_mode == RVE_LOAD_DIRECT_SHEAR && (n.bmask & RVE_BMASK_Y_POS) != 0u) {
        n.vel.y *= (ramp_shear <= 0.0) ? 0.960 : 0.980;
    }

    float vmag = length(n.vel);
    if (vmag > 60.0) n.vel *= (60.0 / vmag);

    if (u->load_mode == RVE_LOAD_DIRECT_SHEAR &&
        (((n.rest_pos.y >= 0.55 * Ly) && ((n.bmask & (RVE_BMASK_Y_POS | RVE_BMASK_X_NEG | RVE_BMASK_X_POS | RVE_BMASK_Z_NEG | RVE_BMASK_Z_POS)) != 0u)) ||
         ((n.rest_pos.y <= 0.45 * Ly) && ((n.bmask & RVE_BMASK_Y_NEG) == 0u) && ((n.bmask & (RVE_BMASK_X_NEG | RVE_BMASK_X_POS | RVE_BMASK_Z_NEG | RVE_BMASK_Z_POS)) != 0u)))) {
        n.pos.y += n.vel.y * dt;
    } else if ((u->load_mode == RVE_LOAD_UNIAXIAL_COMP || u->load_mode == RVE_LOAD_TRIAXIAL) &&
               (n.bmask & RVE_BMASK_Y_POS) != 0u) {
        n.pos.x += n.vel.x * dt;
        n.pos.z += n.vel.z * dt;
    } else {
        n.pos += n.vel * dt;
    }

    // Bottom anvil boundary conditions
    if (u->load_mode == RVE_LOAD_DIRECT_SHEAR && (n.bmask & RVE_BMASK_Y_NEG) != 0u) {
        float f_react = max(f.x, 0.0);
        n.pos = n.rest_pos;
        n.vel = float3(0.0);
        if (f_react > 0.005) InterlockedAdd(st->bot_force_n_i, int(round(f_react * 100.0)));
    } else if (u->load_mode != RVE_LOAD_HYDROSTATIC && (n.bmask & RVE_BMASK_Y_NEG) != 0u) {
        float f_react = max(-f.y, 0.0);
        n.pos.y = n.rest_pos.y;
        if (n.vel.y < 0.0) n.vel.y = 0.0;
        n.vel.x *= 0.85;
        n.vel.z *= 0.85;
        if (f_react > 0.005) InterlockedAdd(st->bot_force_n_i, int(round(f_react * 100.0)));
    } else if (u->load_mode == RVE_LOAD_HYDROSTATIC) {
        // Prevent rigid-body center drift while keeping isotropic compression free
        if (n.pos.y < 0.0) { n.pos.y = 0.0; if (n.vel.y < 0.0) n.vel.y = 0.0; }
    }

    nodes[i].pos = n.pos;
    nodes[i].vel = n.vel;
}
