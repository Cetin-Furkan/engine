#include "pd_common.slang"

[[vk::push_constant]] ConcreteDsPush pc;

// Pass 1 (Physics Engram + NSA 3-Branch + Acoustic/Damage Lightning Indexer):
// - Unpromoted bulk bricks (slc_core == 0 && slc_core(j) == 0):
//     evaluates 18-bond inner win shell with Matrix-Absorbed + Engram-modulated (K_eff, G_eff),
//     skipping Drucker-Prager & G_f branches cleanly (~2x fewer bonds + low ALU).
// - Promoted crack-tip/shock/ITZ bricks (slc_core(B_i) || slc_core(B_j)):
//     evaluates full 32-bond exact OSB-PD + Drucker-Prager + G_f softening symmetrically!

groupshared float sh_pair_K[9];
groupshared float sh_pair_G[9];
groupshared float sh_pair_mu[9];
groupshared float sh_pair_hard[9];
groupshared float sh_pair_cp[9];
groupshared float sh_pair_rho[9];
groupshared float sh_pair_s0_base[9];
groupshared float sh_pair_sy0_base[9];

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 ltid : SV_GroupThreadID) {
    ConcreteDeepSeekUniformsGpu *u = (ConcreteDeepSeekUniformsGpu *)pc.uniforms_bda;

    if (ltid.x < 9u) {
        uint k = ltid.x;
        sh_pair_K[k]        = u->pair_K[k];
        sh_pair_G[k]        = u->pair_G[k];
        sh_pair_mu[k]       = u->pair_mu[k];
        sh_pair_hard[k]     = u->pair_hard[k];
        sh_pair_cp[k]       = u->pair_cp[k];
        sh_pair_rho[k]      = u->pair_rho[k];
        sh_pair_s0_base[k]  = u->pair_s0_base[k];
        sh_pair_sy0_base[k] = u->pair_sy0_base[k];
    }
    GroupMemoryBarrierWithGroupSync();

    uint i = tid.x;
    if (i >= u->particle_count) {
        return;
    }

    ConcreteParticleGpu *parts  = (ConcreteParticleGpu *)u->particles_bda;
    ConcreteFieldGpu    *fields = (ConcreteFieldGpu    *)u->fields_bda;
    ConcreteBondMlaGpu  *bonds  = (ConcreteBondMlaGpu  *)u->bonds_bda;
    ConcreteMatGpu      *mats   = (ConcreteMatGpu      *)u->mats_bda;
    ConcreteSensorGpu   *sen    = (ConcreteSensorGpu   *)u->sensor_bda;
    uint                *gmask  = (uint                *)u->gmask_bda;
    ConcreteMlaBrickGpu *bricks = (ConcreteMlaBrickGpu *)u->bricks_bda;
    float4              *disp   = (float4              *)u->disp_bda;

    ConcreteParticleGpu pi = parts[i];
    float3 ui     = disp[i].xyz;
    uint phi = min(pi.phase, 2u);
    ConcreteMatGpu      mi = mats[phi];
    float theta_i = fields[i].dilatation;
    float p_i     = fields[i].pressure_pa;
    float inv_mi  = 1.0 / max(fields[i].pad1, 1.0e-18);

    uint gn       = u->grid_n;
    uint bnx      = u->brick_nx;
    uint ix       = i % gn;
    uint iz       = (i / gn) % gn;
    uint iy       = i / (gn * gn);
    uint bx       = ix >> 1u;
    uint by       = iy >> 1u;
    uint bz       = iz >> 1u;
    uint bi       = (by * bnx + bz) * bnx + bx;
    ConcreteMlaBrickGpu bri = bricks[bi];
    bool slc_i      = (bri.flags_meta & 1u) != 0u;
    bool halo_i     = (bri.flags_meta & 2u) != 0u;
    uint slc_m27    = bri.pad0;

    uint base_b = i * k_mla_neighbors;
    uint bcnt   = min(pi.bond_count, k_mla_neighbors);

    bool fp16_acc     = (u->ablation_flags & k_ablation_fp16_accum) != 0u;
    bool coarse_quant = (u->ablation_flags & k_ablation_coarse_quant) != 0u;
    bool no_absorb    = (u->ablation_flags & k_ablation_no_matrix_absorb) != 0u;
    float horizon_m   = u->horizon_m;
    float inv_horizon = 1.0 / horizon_m;
    float spacing_m   = u->spacing_m;
    float p_vol       = u->particle_vol;
    float inv_h4_pi   = u->inv_horizon4_pi;

    float3 f_total     = float3(0.0, 0.0, 0.0);
    float  shear_acc   = 0.0;
    float  plastic_acc = 0.0;
    float  dmg_acc     = 0.0;
    uint   broken_loc  = 0u;
    uint   yield_loc   = 0u;
    uint   eval_cnt    = 0u;

    [loop]
    for (uint k = 0u; k < bcnt; ++k) {
        ConcreteBondMlaGpu b = bonds[base_b + k];
        bool is_win = ((b.pk_topo >> 9u) & 1u) != 0u;
        if (!is_win && !halo_i) {
            break;
        }

        int dx_i = int(b.pk_topo & 7u) - 2;
        int dy_i = int((b.pk_topo >> 3u) & 7u) - 2;
        int dz_i = int((b.pk_topo >> 6u) & 7u) - 2;
        uint jx = uint(int(ix) + dx_i);
        uint jy = uint(int(iy) + dy_i);
        uint jz = uint(int(iz) + dz_i);
        int dbx = int(jx >> 1u) - int(bx);
        int dby = int(jy >> 1u) - int(by);
        int dbz = int(jz >> 1u) - int(bz);
        uint bit = uint((dby + 1) * 9 + (dbz + 1) * 3 + (dbx + 1));
        bool slc_j = ((slc_m27 >> bit) & 1u) != 0u;
        bool slc_pair = slc_i || slc_j;
        if (!is_win && !slc_pair) {
            continue;
        }
        uint j = (jy * gn + jz) * gn + jx;
        uint bj = (uint(int(by) + dby) * bnx + uint(int(bz) + dbz)) * bnx + uint(int(bx) + dbx);
        eval_cnt++;

        float3 pj_rest = parts[j].rest_pos;
        float3 pj_vel  = parts[j].vel;
        uint   phj     = min(parts[j].phase, 2u);
        ConcreteMatGpu      mj = mats[phj];

        float theta_j = fields[j].dilatation;
        float p_j     = fields[j].pressure_pa;
        float inv_mj  = 1.0 / max(fields[j].pad1, 1.0e-18);

        float3 d0 = pj_rest - pi.rest_pos;
        float3 du = disp[j].xyz - ui;
        float3 yv = coarse_quant ? (parts[j].pos - pi.pos) : (d0 + du);
        float  yl = length(yv);
        if (yl < 1.0e-7) {
            continue;
        }
        float3 dir = yv / yl;

        float xi = 0.0;
        float e  = 0.0;
        if (coarse_quant) {
            xi = max((float((b.pk_topo >> 26u) & 0x3Fu) * (1.0 / 63.0)) * horizon_m, spacing_m * 0.5);
            e  = yl - xi;
        } else {
            xi = length(d0);
            e  = (2.0 * dot(d0, du) + dot(du, du)) / max(yl + xi, 1.0e-12);
        }
        float q  = max(1.0 - (xi * inv_horizon), 0.05);
        float wv = (q * q) * p_vol;

        float eff_scale = unpack_bond_eff(b.pk_topo, coarse_quant);
        float pl_ed_old = 0.0, dmg_old = 0.0;
        if (b.pk_state != 0u) {
            unpack_bond_state(b.pk_state, horizon_m, coarse_quant, pl_ed_old, dmg_old);
        }

        float s = e / max(xi, 1.0e-7);

        float ed_i = e - (theta_i * (1.0 / 3.0)) * xi;
        float ed_j = e - (theta_j * (1.0 / 3.0)) * xi;

        uint pidx = phi * 3u + phj;
        float K_ij    = no_absorb ? mats[0].bulk_K  : sh_pair_K[pidx];
        float G_ij    = no_absorb ? mats[0].shear_G : sh_pair_G[pidx];
        float mu_ij   = sh_pair_mu[pidx];
        float hard_ij = sh_pair_hard[pidx];
        float cp_ij   = sh_pair_cp[pidx];
        float rho_ij  = sh_pair_rho[pidx];

        float pl_ed = pl_ed_old;
        float dmg   = dmg_old;

        if (slc_pair) {
            float sy0_ij  = sh_pair_sy0_base[pidx] * eff_scale;
            float ed_avg  = 0.5 * (ed_i + ed_j);
            float ed_tr   = ed_avg - pl_ed_old;
            float p_conf  = max(0.5 * (p_i + p_j), 0.0);
            float sy_eff  = sy0_ij + mu_ij * (p_conf / max(G_ij, 1.0e6));
            float ed_lim  = sy_eff * xi;

            if (dmg < 0.99 && abs(ed_tr) > ed_lim) {
                float excess = abs(ed_tr) - ed_lim;
                pl_ed += sign(ed_tr) * excess * (1.0 - hard_ij);
                pl_ed  = clamp(pl_ed, -0.06 * xi, 0.06 * xi);
                yield_loc++;
            }

            float s_pl      = abs(pl_ed) / max(xi, 1.0e-7);
            float s_pl_crit = sy0_ij * 2.2;
            if (dmg < 1.0) {
                float s0     = sh_pair_s0_base[pidx] * sqrt(max(eff_scale, 0.05));
                float d_tens = (s > s0) ? saturate((s - s0) / max(s0 * 1.25, 1.0e-5)) : 0.0;
                float d_shr  = (s_pl > s_pl_crit) ? saturate((s_pl - s_pl_crit) / max(s_pl_crit * 1.4, 1.0e-5)) : 0.0;
                float d_new  = max(dmg, max(d_tens, d_shr));
                if (d_new >= 0.96) d_new = 1.0;
                dmg = d_new;
            }
            if (dmg >= 0.96) {
                broken_loc++;
            }
            if (pl_ed != pl_ed_old || dmg != dmg_old) {
                uint new_pk = pack_bond_state(pl_ed, dmg, horizon_m);
                if (new_pk != b.pk_state) {
                    bonds[base_b + k].pk_state = new_pk;
                }
            }
        } else if (dmg >= 0.96) {
            broken_loc++;
        }

        float ed_e_i = ed_i - pl_ed;
        float ed_e_j = ed_j - pl_ed;
        float k_scale = no_absorb ? 1.0 : ((eff_scale < 0.80) ? 0.88 : min(eff_scale, 1.08));

        float Ki_use = mi.bulk_K, Gi_use = mi.shear_G;
        float Kj_use = mj.bulk_K, Gj_use = mj.shear_G;
        if (!slc_pair && !no_absorb) {
            Ki_use *= bri.k_eff_scale;
            Gi_use *= bri.g_eff_scale;
            Kj_use *= bricks[bj].k_eff_scale;
            Gj_use *= bricks[bj].g_eff_scale;
        }

        float t_i = ((3.0 * Ki_use * theta_i * inv_mi) * xi + (15.0 * Gi_use * inv_mi) * ed_e_i);
        float t_j = ((3.0 * Kj_use * theta_j * inv_mj) * xi + (15.0 * Gj_use * inv_mj) * ed_e_j);
        float t_intact = (t_i + t_j) * k_scale * (1.0 - dmg);

        float t_comp = 0.0;
        if (dmg > 0.001 && e < 0.0) {
            float c_bond = 18.0 * K_ij * inv_h4_pi;
            t_comp = dmg * c_bond * s;
        }

        float v_rel  = dot(pj_vel - pi.vel, dir);
        float beta   = 0.5 * (mi.damping_beta + mj.damping_beta);
        float c_damp = beta * rho_ij * cp_ij * (3.0 * (inv_mi + inv_mj) * 0.5 * xi * xi);
        float t_damp = c_damp * v_rel * ((e < 0.0) ? 1.0 : (1.0 - dmg));

        float  f_mag = (t_intact + t_comp + t_damp) * wv * p_vol;
        float3 f_vec = dir * f_mag;
        if (fp16_acc) {
            f_total = quant_fp16_vec3(f_total + quant_fp16_vec3(f_vec));
        } else {
            f_total += f_vec;
        }

        shear_acc   += abs(ed_e_i / max(xi, 1.0e-7)) * (2.0 * Gi_use) * (1.0 - dmg);
        plastic_acc += abs(pl_ed) / max(xi, 1.0e-7);
        dmg_acc     += dmg;
    }

    float inv_cnt  = (eval_cnt > 0u) ? (1.0 / float(eval_cnt)) : 0.0;
    float shear_pa = shear_acc * inv_cnt * 1.45;
    float dmg_avg  = dmg_acc * inv_cnt;
    float pl_avg   = plastic_acc * inv_cnt;

    float z_acoust = mi.density * mi.c_p;
    float wave_pa  = p_i + 0.35 * z_acoust * (-pi.vel.y);

    fields[i].force      = f_total;
    fields[i].shear_pa   = shear_pa;
    fields[i].plastic_eq = pl_avg;
    fields[i].damage     = dmg_avg;
    fields[i].wave_front = wave_pa;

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
