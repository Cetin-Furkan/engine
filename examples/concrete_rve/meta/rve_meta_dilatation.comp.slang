#include "rve_meta_common.slang"

[[vk::push_constant]] RveMetaPush pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RveMetaUniformsGpu *u       = (RveMetaUniformsGpu *)pc.uniforms_bda;
    RveNodeGpu         *nodes   = (RveNodeGpu         *)u->nodes_bda;
    RveFieldGpu        *fields  = (RveFieldGpu        *)u->fields_bda;
    RveMlaBondGpu      *bonds   = (RveMlaBondGpu      *)u->bonds_bda;
    RveItzBondGpu      *itz     = (RveItzBondGpu      *)u->itz_bonds_bda;
    uint               *n_itz   = (uint               *)u->node_itz_idx_bda;
    uint               *a_itz   = (uint               *)u->anchor_itz_idx_bda;
    RveGrainAnchorGpu  *anchors = (RveGrainAnchorGpu  *)u->anchors_bda;
    RveGrainGpu        *grains  = (RveGrainGpu        *)pc.grains_in_bda;
    RveBoxMatGpu       *mats    = (RveBoxMatGpu       *)u->box_mats_bda;
    RveMetaBoxStateGpu *mboxes  = (RveMetaBoxStateGpu *)u->meta_boxes_bda;

    uint i = tid.x;
    bool fp16_acc     = (u->ablation_flags & RVE_ABLATION_FP16_ACCUM) != 0u;
    bool coarse_quant = (u->ablation_flags & RVE_ABLATION_COARSE_QUANT) != 0u;
    bool no_absorb    = (u->ablation_flags & RVE_ABLATION_NO_MATRIX_ABSORB) != 0u;
    bool use_nsa      = (u->solver_mode == RVE_SOLVER_ENGRAM_NSA || u->solver_mode == RVE_SOLVER_META);

    if (i < u->node_count) {
        RveNodeGpu ni = nodes[i];
        bool slot_idle = false;
        if (u->pad_u0 == 1u) {
            RveL2PromoSlotGpu pslot = ((RveL2PromoSlotGpu *)u->macro_boxes_bda)[ni.box_id];
            slot_idle = (pslot.active == 0u);
        }
        if (!slot_idle && ni.node_type == RVE_NODE_BINDER) {
            uint base_b = i * RVE_MLA_BINDER_NBRS;
            uint bcnt   = min(ni.bond_count, RVE_MLA_BINDER_NBRS);

            uint gx = u->gx, gz = u->gz, gxz = gx * gz;
            uint iy = i / gxz;
            uint rem = i - iy * gxz;
            uint iz = rem / gx;
            uint ix = rem - iz * gx;

            uint bflags = mboxes[ni.box_id].flags_meta;
            bool slc_i  = (!use_nsa) || ((bflags & 1u) != 0u);
            uint gn = u->grid_n;
            uint lx = ix % gn, ly = iy % gn, lz = iz % gn;
            bool on_seam = (lx < 2u || lx + 2u >= gn || ly < 2u || ly + 2u >= gn || lz < 2u || lz + 2u >= gn);
            bool halo_i = (!use_nsa) || (on_seam && ((bflags & 2u) != 0u));

            float theta_num = 0.0;
            float m_active  = 0.0;

            [loop]
            for (uint k = 0u; k < bcnt; ++k) {
                RveMlaBondGpu b = bonds[base_b + k];
                bool is_win = ((b.pk_topo >> 9u) & 1u) != 0u;
                if (use_nsa && !is_win && !slc_i && !halo_i) {
                    break;
                }
                int dx = int(b.pk_topo & 7u) - 2;
                int dy = int((b.pk_topo >> 3u) & 7u) - 2;
                int dz = int((b.pk_topo >> 6u) & 7u) - 2;
                if (use_nsa && !is_win && !slc_i) {
                    int nbx = int(lx) + dx;
                    int nby = int(ly) + dy;
                    int nbz = int(lz) + dz;
                    if (nbx >= 0 && nbx < int(gn) && nby >= 0 && nby < int(gn) && nbz >= 0 && nbz < int(gn)) {
                        continue;
                    }
                }
                uint j = uint(int(ix) + dx) + gx * (uint(int(iz) + dz) + gz * uint(int(iy) + dy));
                RveNodeGpu nj = nodes[j];
                if (use_nsa && !is_win && !slc_i) {
                    uint nj_flags = (nj.box_id == ni.box_id) ? bflags : mboxes[nj.box_id].flags_meta;
                    if ((nj_flags & 1u) == 0u) {
                        continue;
                    }
                }

                float xi = coarse_quant
                    ? max((float((b.pk_topo >> 26u) & 0x3Fu) / 63.0) * u->horizon_m, u->spacing_m * 0.5)
                    : length(nj.rest_pos - ni.rest_pos);
                float q  = max(1.0 - (xi / u->horizon_m), 0.05);
                float wv = (q * q) * u->particle_vol;

                float pl_ed = 0.0, dmg = 0.0;
                if (b.pk_state != 0u) {
                    rve_unpack_bond_state(b.pk_state, u->horizon_m, coarse_quant, pl_ed, dmg);
                }

                float yl    = length(nj.pos - ni.pos);
                float e     = yl - xi;
                float eff_e = (dmg >= 0.99) ? min(e, 0.0) : (e * (1.0 - dmg) + min(e, 0.0) * dmg);
                float term  = wv * xi * eff_e;
                if (fp16_acc) {
                    theta_num = rve_quant_fp16(theta_num + rve_quant_fp16(term));
                } else {
                    theta_num += term;
                }
                m_active += wv * xi * xi;
            }

            [loop]
            for (uint k = 0u; k < ni.itz_cnt; ++k) {
                uint          bi = n_itz[ni.itz_off + k];
                RveItzBondGpu ib = itz[bi];
                float3        pa = anchors[ib.anchor_idx].world_pos;
                float         yl = length(pa - ni.pos);
                float         e  = yl - ib.rest_len;
                float         eff_e = (ib.damage >= 0.99) ? min(e, 0.0) : (e * (1.0 - ib.damage) + min(e, 0.0) * ib.damage);
                float         term  = ib.weight_vol_node * ib.rest_len * eff_e;
                if (fp16_acc) {
                    theta_num = rve_quant_fp16(theta_num + rve_quant_fp16(term));
                } else {
                    theta_num += term;
                }
                m_active += ib.weight_vol_node * ib.rest_len * ib.rest_len;
            }

            float m_norm = (no_absorb || !use_nsa || slc_i)
                         ? max(ni.weighted_m, 1.0e-18)
                         : max(m_active, 0.505 * u->m_ref);
            float theta  = clamp((3.0 / m_norm) * theta_num, -0.25, 0.25);
            RveBoxMatGpu mi = mats[ni.box_id];
            fields[i].dilatation  = theta;
            fields[i].pressure_pa = -mi.bulk_K * theta;
            nodes[i].pad0         = m_norm;
        } else {
            fields[i].dilatation  = 0.0;
            fields[i].pressure_pa = 0.0;
            nodes[i].pad0         = 1.0;
        }
    }

    if (i < u->anchor_count) {
        RveGrainAnchorGpu an = anchors[i];
        if (u->pad_u0 == 1u) {
            uint box_id = grains[an.grain_id].box_id;
            RveL2PromoSlotGpu pslot = ((RveL2PromoSlotGpu *)u->macro_boxes_bda)[box_id];
            if (pslot.active == 0u) {
                anchors[i].dilatation  = 0.0;
                anchors[i].pressure_pa = 0.0;
                return;
            }
        }
        float theta_num = 0.0;
        [loop]
        for (uint k = 0u; k < an.itz_cnt; ++k) {
            uint          bi = a_itz[an.itz_off + k];
            RveItzBondGpu ib = itz[bi];
            float3        pi = nodes[ib.node_idx].pos;
            float         yl = length(an.world_pos - pi);
            float         e  = yl - ib.rest_len;
            float         eff_e = (ib.damage >= 0.99) ? min(e, 0.0) : (e * (1.0 - ib.damage) + min(e, 0.0) * ib.damage);
            float         term_a = ib.weight_vol_anchor * ib.rest_len * eff_e;
            if (fp16_acc) {
                theta_num = rve_quant_fp16(theta_num + rve_quant_fp16(term_a));
            } else {
                theta_num += term_a;
            }
        }
        float ma      = max(an.weighted_m, 1.0e-18);
        float theta_a = clamp((3.0 / ma) * theta_num, -0.25, 0.25);
        float Ka      = grains[an.grain_id].bulk_K;
        anchors[i].dilatation  = theta_a;
        anchors[i].pressure_pa = -Ka * theta_a;
    }
}
