#include "pd_common.slang"

[[vk::push_constant]] ConcreteDsPush pc;

// Physics Engram + NSA cmp + Acoustic/Damage Lightning Indexer:
//   pass_arg0 == 0: Reduces 2x2x2 brick state -> 4-head prime-hashed Physics Engram lookup
//                   -> context gate alpha_B -> Lightning Indexer I_B setting slc_core (bit0)
//   pass_arg0 == 1: 6-neighbor win smoothing + 3x3x3 halo dilation setting any_27_nbr_core (bit1)

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    ConcreteDeepSeekUniformsGpu *u = (ConcreteDeepSeekUniformsGpu *)pc.uniforms_bda;
    uint b = tid.x;
    if (b >= u->brick_count) {
        return;
    }

    ConcreteMlaBrickGpu    *bricks = (ConcreteMlaBrickGpu    *)u->bricks_bda;
    ConcreteParticleGpu    *parts  = (ConcreteParticleGpu    *)u->particles_bda;
    ConcreteFieldGpu       *fields = (ConcreteFieldGpu       *)u->fields_bda;
    ConcreteMatGpu         *mats   = (ConcreteMatGpu         *)u->mats_bda;
    PhysicsEngramEntryGpu  *engram = (PhysicsEngramEntryGpu  *)u->engram_bda;

    uint bnx = u->brick_nx;
    uint bx  = b % bnx;
    uint bz  = (b / bnx) % bnx;
    uint by  = b / (bnx * bnx);

    if (pc.pass_arg0 == 0u) {
        uint gn = u->grid_n;
        float theta_sum = 0.0;
        float dmg_sum   = 0.0;
        float max_str   = 0.0;
        float p_min     = 1.0e20;
        float p_max     = -1.0e20;
        float3 v_min    = float3( 1.0e20,  1.0e20,  1.0e20);
        float3 v_max    = float3(-1.0e20, -1.0e20, -1.0e20);
        float cnt_f     = 0.0;
        bool  has_gravel = false;
        bool  has_mortar = false;

        [loop]
        for (uint dy = 0u; dy < 2u; ++dy) {
            uint iy = by * 2u + dy;
            if (iy >= gn) continue;
            for (uint dz = 0u; dz < 2u; ++dz) {
                uint iz = bz * 2u + dz;
                if (iz >= gn) continue;
                for (uint dx = 0u; dx < 2u; ++dx) {
                    uint ix = bx * 2u + dx;
                    if (ix >= gn) continue;
                    uint i = (iy * gn + iz) * gn + ix;
                    ConcreteParticleGpu pi = parts[i];
                    ConcreteFieldGpu    fi = fields[i];
                    ConcreteMatGpu      mi = mats[min(pi.phase, 2u)];

                    theta_sum += fi.dilatation;
                    dmg_sum   += fi.damage;
                    p_min      = min(p_min, fi.pressure_pa);
                    p_max      = max(p_max, fi.pressure_pa);
                    v_min      = min(v_min, pi.vel.xyz);
                    v_max      = max(v_max, pi.vel.xyz);

                    float str_eq = (fi.shear_pa / max(2.0 * mi.shear_G * mi.yield_shear, 1.0)) +
                                   abs(fi.dilatation) / max(mi.yield_shear * 2.5, 1.0e-5);
                    max_str = max(max_str, str_eq);
                    if (pi.phase == k_phase_gravel) has_gravel = true;
                    else                            has_mortar = true;
                    cnt_f += 1.0;
                }
            }
        }

        float inv_c      = (cnt_f > 0.5) ? (1.0 / cnt_f) : 0.0;
        float theta_mean = theta_sum * inv_c;
        float dmg_mean   = dmg_sum * inv_c;
        float grad_p     = (cnt_f > 0.5) ? max(p_max - p_min, 0.0) : 0.0;
        float dv_len     = (cnt_f > 0.5) ? length(v_max - v_min) : 0.0;
        float v_jump_imp = (mats[0].density * mats[0].c_p * dv_len) / max(u->ref_pressure_pa, 1.0e5);
        bool  has_itz    = (has_gravel && has_mortar);
        bool  is_bnd     = (by == 0u || by + 1u >= bnx);

        // 4-head prime-hashed Physics Engram O(1) lookup
        bool no_gate    = (u->ablation_flags & k_ablation_no_engram_gate) != 0u;
        bool no_promote = (u->ablation_flags & k_ablation_no_crack_promote) != 0u;

        uint q0 = (u->preset_id & 3u) | ((u->load_mode & 3u) << 4u);
        uint q1 = min(uint(abs(theta_mean) / 0.0005), 15u);
        uint q2 = min(uint(dmg_mean / 0.12), 7u);
        uint q3 = uint(round(clamp(mats[0].young_E * 1.0e-9, 1.0, 60.0)));
        uint sig = engram_tag_sig_gpu(q0, q1, q2, q3);

        float ek_sum = 0.0, eg_sum = 0.0, ed_sum = 0.0, hit_w = 0.0;
        for (uint h = 0u; h < 4u; ++h) {
            uint p_h   = (h == 0u) ? u->engram_primes.x  : ((h == 1u) ? u->engram_primes.y  : ((h == 2u) ? u->engram_primes.z  : u->engram_primes.w));
            uint o_h   = (h == 0u) ? u->engram_offsets.x : ((h == 1u) ? u->engram_offsets.y : ((h == 2u) ? u->engram_offsets.z : u->engram_offsets.w));
            uint base  = engram_head_slot_gpu(h, u->engram_primes, u->engram_offsets, q0, q1, q2, q3) - o_h;
            for (uint probe = 0u; probe < 4u; ++probe) {
                uint slot = o_h + ((base + probe) % p_h);
                PhysicsEngramEntryGpu e = engram[slot];
                if (e.count_w == 0u) {
                    break;
                }
                bool match = no_gate ? true : (e.tag_sig == sig);
                if (match) {
                    float2 sk = unpack_f16x2_u(e.stiff_pk);
                    float2 dk = unpack_f16x2_u(e.dmg_pk);
                    float  w  = float(min(e.count_w, 16u));
                    ek_sum += clamp(sk.x, 0.25, 1.5) * w;
                    eg_sum += clamp(sk.y, 0.20, 1.5) * w;
                    ed_sum += saturate(dk.y) * w;
                    hit_w  += w;
                    break;
                }
            }
        }
        float ek = (hit_w > 0.0) ? (ek_sum / hit_w) : 1.0;
        float eg = (hit_w > 0.0) ? (eg_sum / hit_w) : 1.0;
        float sig_match = (hit_w > 0.0) ? 1.0 : 0.0;

        float grad_rel = grad_p / max(u->ref_pressure_pa, 1.0e5);
        float alpha    = 1.0;
        float k_scale  = 1.0;
        float g_scale  = 1.0;
        bool no_absorb  = (u->ablation_flags & k_ablation_no_matrix_absorb) != 0u;
        float win_k_cal = 1.0;
        float win_g_cal = no_absorb ? 1.0 : 0.90;
        if (no_gate) {
            // Un-gated Engram ablation: blind stiffness perturbation without collision guard or context attenuation
            alpha   = 1.0;
            k_scale = (hit_w > 0.0) ? (ek * 0.68) : 0.68;
            g_scale = (hit_w > 0.0) ? (eg * 0.62) : 0.62;
        } else {
            float gate_z = 3.0 - 4.0 * grad_rel - 6.0 * dmg_mean - 5.0 * max(max_str - 0.85, 0.0);
            alpha   = sig_match * (1.0 / (1.0 + exp(-clamp(gate_z, -12.0, 12.0))));
            k_scale = win_k_cal * lerp(1.0, ek, 0.15 * alpha);
            g_scale = win_g_cal * lerp(1.0, eg, 0.15 * alpha);
        }

        // Acoustic/Damage Lightning Indexer:
        //   1) Cohesive damage / plastic yield: dmg_mean > 0.001 or max_str > 0.30
        //   2) Dynamic acoustic wave front: excess velocity jump above quasi-static elastic baseline
        //      with peak-hold decay across standing-wave velocity nodes so wake bricks do not flicker.
        float prev_vj_mem = asfloat(bricks[b].edev_pk[1]);
        float vj_net = max(v_jump_imp - 0.65 * min(max_str, 0.18), 0.0);
        float vj_mem = max(vj_net, 0.94 * prev_vj_mem);
        float score = 2.0 * max(max_str - 0.30, 0.0) +
                      4.0 * max(dmg_mean - 0.001, 0.0) +
                      6.5 * max(vj_mem - 0.058, 0.0) +
                      0.10 * max(grad_rel - 0.90, 0.0) +
                      ((is_bnd && (max_str > 0.28 || vj_mem > 0.078)) ? 0.18 : 0.0) +
                      ((has_itz && (max_str > 0.34 || vj_mem > 0.088)) ? 0.08 : 0.0);

        bool slc_core = (!no_promote) && (dmg_mean > 0.001 || (score > 0.16));
        bool need_scale = no_gate || (!no_absorb && (abs(k_scale - 1.0) > 1.0e-4 || abs(g_scale - 1.0) > 1.0e-4));

        ConcreteMlaBrickGpu out_b = (ConcreteMlaBrickGpu)0;
        out_b.theta_mean   = theta_mean;
        out_b.dmg_mean     = dmg_mean;
        out_b.max_stretch  = max_str;
        out_b.grad_p       = grad_p;
        // Store Pass-0 immutable inputs in ceff_pk so Pass 1 reads strictly from ceff_pk with zero RAW/WAR race!
        out_b.ceff_pk      = uint4(asuint(k_scale), asuint(g_scale), slc_core ? 1u : 0u, 0u);
        out_b.flags_meta   = (slc_core ? 1u : 0u) | (has_itz ? 4u : 0u) | (need_scale ? 8u : 0u);
        out_b.k_eff_scale  = k_scale;
        out_b.g_eff_scale  = g_scale;
        out_b.engram_alpha = alpha;
        out_b.edev_pk[1]   = asuint(vj_mem);
        bricks[b] = out_b;
    } else {
        // Pass 1: Race-free 6-neighbor win smoothing + exact 3x3x3 slc_mask27 halo (reads immutable ceff_pk only!)
        ConcreteMlaBrickGpu cur = bricks[b];
        bool no_gate = (u->ablation_flags & k_ablation_no_engram_gate) != 0u;
        float k_self = asfloat(cur.ceff_pk.x);
        float g_self = asfloat(cur.ceff_pk.y);

        if (!no_gate) {
            float ks = k_self, gs = g_self, ncnt = 1.0;
            const int3 offs[6] = {
                int3(-1,0,0), int3(1,0,0), int3(0,-1,0), int3(0,1,0), int3(0,0,-1), int3(0,0,1)
            };
            for (uint d = 0u; d < 6u; ++d) {
                int nx = int(bx) + offs[d].x;
                int ny = int(by) + offs[d].y;
                int nz = int(bz) + offs[d].z;
                if (nx >= 0 && nx < int(bnx) && ny >= 0 && ny < int(bnx) && nz >= 0 && nz < int(bnx)) {
                    uint nb = (uint(ny) * bnx + uint(nz)) * bnx + uint(nx);
                    uint4 nce = bricks[nb].ceff_pk;
                    ks += asfloat(nce.x);
                    gs += asfloat(nce.y);
                    ncnt += 1.0;
                }
            }
            cur.k_eff_scale = 0.5 * k_self + 0.5 * (ks / ncnt);
            cur.g_eff_scale = 0.5 * g_self + 0.5 * (gs / ncnt);
        }

        uint slc_mask27   = 0u;
        uint any_nbr_core = 0u;
        for (int dy = -1; dy <= 1; ++dy) {
            int ny = int(by) + dy;
            if (ny < 0 || ny >= int(bnx)) continue;
            for (int dz = -1; dz <= 1; ++dz) {
                int nz = int(bz) + dz;
                if (nz < 0 || nz >= int(bnx)) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    int nx = int(bx) + dx;
                    if (nx < 0 || nx >= int(bnx)) continue;
                    uint nb = (uint(ny) * bnx + uint(nz)) * bnx + uint(nx);
                    if (bricks[nb].ceff_pk.z != 0u) {
                        uint bit = uint((dy + 1) * 9 + (dz + 1) * 3 + (dx + 1));
                        slc_mask27 |= (1u << bit);
                        any_nbr_core = 1u;
                    }
                }
            }
        }
        if (any_nbr_core != 0u) {
            cur.flags_meta |= 2u;
        }
        cur.pad0 = slc_mask27;
        bricks[b] = cur;
    }
}
