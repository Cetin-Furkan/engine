#include "rve_common.slang"

[[vk::push_constant]] RvePush pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    RveUniformsGpu    *u       = (RveUniformsGpu    *)pc.uniforms_bda;
    RveNodeGpu        *nodes   = (RveNodeGpu        *)u->nodes_bda;
    RveFieldGpu       *fields  = (RveFieldGpu       *)u->fields_bda;
    RveBondGpu        *bonds   = (RveBondGpu        *)u->bonds_bda;
    RveItzBondGpu     *itz     = (RveItzBondGpu     *)u->itz_bonds_bda;
    uint              *n_itz   = (uint              *)u->node_itz_idx_bda;
    uint              *a_itz   = (uint              *)u->anchor_itz_idx_bda;
    RveGrainAnchorGpu *anchors = (RveGrainAnchorGpu *)u->anchors_bda;
    RveGrainGpu       *grains  = (RveGrainGpu       *)pc.grains_in_bda;
    RveBoxMatGpu      *mats    = (RveBoxMatGpu      *)u->box_mats_bda;

    uint i = tid.x;

    // 1. Binder node dilatation theta_i (binder-binder + binder-ITZ contributions)
    if (i < u->node_count) {
        RveNodeGpu ni = nodes[i];
        if (ni.node_type == RVE_NODE_BINDER) {
            uint base_b = i * RVE_MAX_BINDER_NBRS;
            uint bcnt   = min(ni.bond_count, RVE_MAX_BINDER_NBRS);
            float theta_num = 0.0;

            [loop]
            for (uint k = 0u; k < bcnt; ++k) {
                RveBondGpu b  = bonds[base_b + k];
                float3     pj = nodes[b.nbr_idx].pos;
                float      yl = length(pj - ni.pos);
                float      e  = yl - b.rest_len;
                float      eff_e = (b.damage >= 0.99) ? min(e, 0.0) : (e * (1.0 - b.damage) + min(e, 0.0) * b.damage);
                theta_num += b.weight_vol * b.rest_len * eff_e;
            }

            [loop]
            for (uint k = 0u; k < ni.itz_cnt; ++k) {
                uint          bi = n_itz[ni.itz_off + k];
                RveItzBondGpu ib = itz[bi];
                float3        pa = anchors[ib.anchor_idx].world_pos;
                float         yl = length(pa - ni.pos);
                float         e  = yl - ib.rest_len;
                float         eff_e = (ib.damage >= 0.99) ? min(e, 0.0) : (e * (1.0 - ib.damage) + min(e, 0.0) * ib.damage);
                theta_num += ib.weight_vol_node * ib.rest_len * eff_e;
            }

            float theta = clamp((3.0 / max(ni.weighted_m, 1.0e-18)) * theta_num, -0.25, 0.25);
            RveBoxMatGpu mi = mats[ni.box_id];
            fields[i].dilatation  = theta;
            fields[i].pressure_pa = -mi.bulk_K * theta;
        } else {
            fields[i].dilatation  = 0.0;
            fields[i].pressure_pa = 0.0;
        }
    }

    // 2. Grain surface anchor dilatation theta_{g,a} (full-sphere m_ref normalization)
    if (i < u->anchor_count) {
        RveGrainAnchorGpu an = anchors[i];
        float theta_num = 0.0;
        [loop]
        for (uint k = 0u; k < an.itz_cnt; ++k) {
            uint          bi = a_itz[an.itz_off + k];
            RveItzBondGpu ib = itz[bi];
            float3        pi = nodes[ib.node_idx].pos;
            float         yl = length(an.world_pos - pi);
            float         e  = yl - ib.rest_len;
            float         eff_e = (ib.damage >= 0.99) ? min(e, 0.0) : (e * (1.0 - ib.damage) + min(e, 0.0) * ib.damage);
            theta_num += ib.weight_vol_anchor * ib.rest_len * eff_e;
        }

        float ma      = max(an.weighted_m, 1.0e-18);
        float theta_a = clamp((3.0 / ma) * theta_num, -0.25, 0.25);
        float Ka      = grains[an.grain_id].bulk_K;
        anchors[i].dilatation  = theta_a;
        anchors[i].pressure_pa = -Ka * theta_a;
    }
}
