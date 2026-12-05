#include "pd_common.slang"

[[vk::push_constant]] PdPush pc;

// Pass 1:
// Exact antisymmetric 3D Ordinary State-Based Peridynamics (OSB-PD) dual force states:
//   F_ij = (t_i<j> + t_j<i>) * M_ij * w(xi_ij) * V_j * V_i
// With:
//   - Independent bulk (K) & shear (G) moduli per phase (Gravel, Sand, Cement) -> exact c_p & c_s!
//   - Drucker-Prager pressure-dependent shear plasticity (permanent bond plastic_ed state)
//   - Silling-Askari fracture-energy G_f cohesive softening + ITZ weak gravel-mortar interfaces
//   - Unilateral compressive Hertzian repulsion on broken rubble bonds
//   - Acoustic Kelvin-Voigt viscoelastic shock stabilization (suppresses lattice ringing)

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= pc.particle_count) {
        return;
    }

    ConcreteParticleGpu *parts  = (ConcreteParticleGpu *)pc.particles_bda;
    ConcreteFieldGpu    *fields = (ConcreteFieldGpu *)pc.fields_bda;
    ConcreteBondGpu     *bonds  = (ConcreteBondGpu *)pc.bonds_bda;
    ConcreteMatGpu      *mats   = (ConcreteMatGpu *)pc.mats_bda;
    ConcreteSensorGpu   *sen    = (ConcreteSensorGpu *)pc.sensor_bda;
    uint                *gmask  = (uint *)pc.gmask_bda;
    float4              *disp   = (float4 *)pc.disp_bda;

    ConcreteParticleGpu pi = parts[i];
    float3 ui     = disp[i].xyz;
    ConcreteMatGpu      mi = mats[min(pi.phase, 2u)];
    float theta_i = fields[i].dilatation;
    float p_i     = fields[i].pressure_pa;
    float inv_mi  = 1.0 / max(pi.weighted_m, 1.0e-18);

    uint base_b = i * k_max_neighbors;
    uint bcnt   = min(pi.bond_count, k_max_neighbors);

    float3 f_total     = float3(0.0, 0.0, 0.0);
    float  shear_acc   = 0.0;
    float  plastic_acc = 0.0;
    float  dmg_acc     = 0.0;
    uint   broken_loc  = 0u;
    uint   yield_loc   = 0u;

    for (uint k = 0u; k < bcnt; ++k) {
        ConcreteBondGpu b  = bonds[base_b + k];
        ConcreteParticleGpu pj = parts[b.nbr_idx];
        ConcreteMatGpu      mj = mats[min(pj.phase, 2u)];

        float theta_j = fields[b.nbr_idx].dilatation;
        float p_j     = fields[b.nbr_idx].pressure_pa;
        float inv_mj  = 1.0 / max(pj.weighted_m, 1.0e-18);

        float3 d0 = pj.rest_pos - pi.rest_pos;
        float3 du = disp[b.nbr_idx].xyz - ui;
        float3 yv = d0 + du;
        float  yl = length(yv);
        if (yl < 1.0e-7) {
            continue;
        }
        float3 dir = yv / yl;
        float  xi  = length(d0);
        float  e   = (2.0 * dot(d0, du) + dot(du, du)) / max(yl + xi, 1.0e-12);
        float  s   = e / max(xi, 1.0e-7); // Engineering bond stretch

        // Deviatoric extensions at endpoints i and j (exact 3D OSB-PD decomposition!)
        float ed_i = e - (theta_i * (1.0 / 3.0)) * xi;
        float ed_j = e - (theta_j * (1.0 / 3.0)) * xi;

        // Interface harmonic/averaged material properties for plasticity & fracture
        float K_ij    = (2.0 * mi.bulk_K  * mj.bulk_K)  / max(mi.bulk_K  + mj.bulk_K,  1.0);
        float G_ij    = (2.0 * mi.shear_G * mj.shear_G) / max(mi.shear_G + mj.shear_G, 1.0);
        float Gf_ij   = min(mi.fracture_Gf, mj.fracture_Gf) * b.eff_scale;
        float sy0_ij  = min(mi.yield_shear, mj.yield_shear) * b.eff_scale;
        float mu_ij   = 0.5 * (mi.dp_friction + mj.dp_friction);
        float hard_ij = 0.5 * (mi.hardening   + mj.hardening);

        // 1. Drucker-Prager Pressure-Dependent Shear Yield (permanent plastic shape deformation!)
        float ed_avg  = 0.5 * (ed_i + ed_j);
        float ed_tr   = ed_avg - b.plastic_ed;
        float p_conf  = max(0.5 * (p_i + p_j), 0.0); // Hydrostatic confinement strengthens concrete in shear!
        float sy_eff  = sy0_ij + mu_ij * (p_conf / max(G_ij, 1.0e6));
        float ed_lim  = sy_eff * xi;

        float pl_ed = b.plastic_ed;
        float dmg   = b.damage;
        if (dmg < 0.99 && abs(ed_tr) > ed_lim) {
            float excess = abs(ed_tr) - ed_lim;
            pl_ed += sign(ed_tr) * excess * (1.0 - hard_ij);
            pl_ed  = clamp(pl_ed, -0.06 * xi, 0.06 * xi);
            yield_loc++;
        }

        // 2. Silling-Askari Energy-Consistent Cohesive Fracture (G_f) + Shear Rupture
        //    ITZ bonds (eff_scale = 0.58) crack first right along angular gravel boundaries!
        float s0 = sqrt(max((5.0 * Gf_ij) / max(9.0 * K_ij * pc.horizon_m, 1.0), 1.0e-10));
        float s_pl = abs(pl_ed) / xi;
        float s_pl_crit = sy0_ij * 2.2;
        if (dmg < 1.0) {
            float d_tens = (s > s0) ? saturate((s - s0) / max(s0 * 1.25, 1.0e-5)) : 0.0;
            float d_shr  = (s_pl > s_pl_crit) ? saturate((s_pl - s_pl_crit) / max(s_pl_crit * 1.4, 1.0e-5)) : 0.0;
            float d_new  = max(dmg, max(d_tens, d_shr));
            if (d_new >= 0.96) {
                d_new = 1.0;
            }
            dmg = d_new;
        }
        if (dmg >= 0.96) {
            broken_loc++;
        }

        // Persist updated plastic & fracture state on bond
        if (pl_ed != b.plastic_ed || dmg != b.damage) {
            bonds[base_b + k].plastic_ed = pl_ed;
            bonds[base_b + k].damage     = dmg;
        }

        // 3. Exact Antisymmetric OSB-PD Scalar Force Density States (strict momentum conservation!)
        float ed_e_i = ed_i - pl_ed;
        float ed_e_j = ed_j - pl_ed;

        // Interface stiffness scaling: ITZ slightly softer (0.88) while keeping gravel interior full rock stiffness!
        float k_scale = (b.eff_scale < 0.80) ? 0.88 : min(b.eff_scale, 1.08);

        float t_i = ((3.0 * mi.bulk_K * theta_i * inv_mi) * xi + (15.0 * mi.shear_G * inv_mi) * ed_e_i);
        float t_j = ((3.0 * mj.bulk_K * theta_j * inv_mj) * xi + (15.0 * mj.shear_G * inv_mj) * ed_e_j);
        float t_intact = (t_i + t_j) * k_scale * (1.0 - dmg);

        // Unilateral compressive contact on broken bonds (crushed concrete resists interpenetration!)
        float t_comp = 0.0;
        if (dmg > 0.001 && e < 0.0) {
            float c_bond = (18.0 * K_ij / max(3.14159265 * pow(pc.horizon_m, 4.0), 1.0e-18));
            t_comp = dmg * c_bond * (e / xi);
        }

        // 4. Acoustic Kelvin-Voigt Rate Damping (stabilizes shock front without slowing c_p!)
        float v_rel = dot(pj.vel - pi.vel, dir);
        float beta  = 0.5 * (mi.damping_beta + mj.damping_beta);
        float cp_ij = 0.5 * (mi.c_p + mj.c_p);
        float rho_ij = 0.5 * (mi.density + mj.density);
        // Scale damping to critical acoustic fraction across cell spacing h
        float c_damp = beta * rho_ij * cp_ij * (3.0 * (inv_mi + inv_mj) * 0.5 * xi * xi);
        float t_damp = c_damp * v_rel * ((e < 0.0) ? 1.0 : (1.0 - dmg));

        float f_mag = (t_intact + t_comp + t_damp) * b.weight_vol * pc.particle_vol;
        f_total += dir * f_mag;

        // Track deviatoric shear stress & damage diagnostics
        shear_acc   += abs(ed_e_i / xi) * (2.0 * mi.shear_G) * (1.0 - dmg);
        plastic_acc += s_pl;
        dmg_acc     += dmg;
    }

    float inv_cnt = (bcnt > 0u) ? (1.0 / float(bcnt)) : 0.0;
    float shear_pa = shear_acc * inv_cnt * 1.45;
    float dmg_avg  = dmg_acc * inv_cnt;
    float pl_avg   = plastic_acc * inv_cnt;

    // Combined acoustic wave-front intensity (compressive pressure + acoustic impedance downward velocity)
    // Makes BOTH the downward P-wave and upward reflected bottom wave razor-clear!
    float z_acoust  = mi.density * mi.c_p;
    float wave_pa   = p_i + 0.35 * z_acoust * (-pi.vel.y);

    fields[i].force      = f_total;
    fields[i].shear_pa   = shear_pa;
    fields[i].plastic_eq = pl_avg;
    fields[i].damage     = dmg_avg;
    fields[i].wave_front = wave_pa;

    // Autonomous GPU-side sensor telemetry (zero CPU readbacks!)
    if (broken_loc > 0u) {
        InterlockedAdd(sen->broken_bonds_u, broken_loc);
    }
    if (yield_loc > 0u) {
        InterlockedAdd(sen->yielded_bonds_u, yield_loc);
    }
    uint pk_kpa = uint(max(p_i, 0.0) * 0.001);
    if (pk_kpa > 0u) {
        InterlockedMax(sen->max_pressure_kpa_u, pk_kpa);
    }
    uint gm = gmask[i];
    if (gm == 1u) {
        uint wk = uint(max(wave_pa, 0.0) * 0.001);
        InterlockedAdd(sen->gravel_bot_kpa_u, wk);
        InterlockedAdd(sen->gravel_bot_cnt_u, 1u);
    } else if (gm == 2u) {
        uint wk = uint(max(wave_pa, 0.0) * 0.001);
        InterlockedAdd(sen->mortar_mid_kpa_u, wk);
        InterlockedAdd(sen->mortar_mid_cnt_u, 1u);
    }
}
