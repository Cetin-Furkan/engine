#include "gran_common.slang"

[[vk::push_constant]] GranDeepSeekPush pc;

// NSA-DEM Pass 1: Aggregate each coarse spatial cell into a 48B GranNsaCellCmpGpu token
// with zero-cost scalar importance p_cmp (reused directly for force-chain slc routing!)
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    GranDeepSeekUniformsGpu *u = (GranDeepSeekUniformsGpu *)pc.uniforms_bda;
    uint c_idx = gid.x;
    if (c_idx >= u->coarse_cells) {
        return;
    }

    GranNsaCellCmpGpu *cells      = (GranNsaCellCmpGpu *)u->nsa_cells_bda;
    GranBodyGpu       *b_in       = (GranBodyGpu       *)ds_bodies_in_bda(u, pc);
    uint              *coarse_cnt = (uint              *)u->coarse_cnt_bda;
    uint              *coarse_off = (uint              *)u->coarse_off_bda;
    uint              *sorted_ids = (uint              *)u->sorted_ids_bda;

    uint cnt = coarse_cnt[c_idx];
    if (cnt == 0u) {
        GranNsaCellCmpGpu empty = (GranNsaCellCmpGpu)0;
        cells[c_idx] = empty;
        return;
    }

    uint   off      = coarse_off[c_idx];
    float3 pos_sum  = float3(0.0);
    float3 mom_sum  = float3(0.0);
    float  mass_sum = 0.0;
    float  r_sum    = 0.0;
    float  load_sum = 0.0;

    [loop]
    for (uint k = 0u; k < cnt; ++k) {
        uint bi_idx = sorted_ids[off + k];
        GranBodyGpu b = b_in[bi_idx];
        float m = 1.0 / max(b.inv_mass, 1.0e-5);
        mass_sum += m;
        pos_sum  += m * b.pos;
        mom_sum  += m * b.vel;
        r_sum    += b.radius;
        load_sum += b.contact_load * b.radius;
    }

    float inv_m  = 1.0 / max(mass_sum, 1.0e-6);
    float3 vel_a = mom_sum * inv_m;
    float  vol_c = u->coarse_cell_m * u->coarse_cell_m * u->coarse_cell_m;
    float  stress_pa = load_sum / max(vol_c, 1.0e-6);
    float  ke_pa     = 0.5 * mass_sum * dot(vel_a, vel_a) / max(vol_c, 1.0e-6);
    float  p_cmp     = (stress_pa + 0.5 * ke_pa) * 1.0e-3; // Normalized dimensionless chain score

    GranNsaCellCmpGpu tok;
    tok.com        = pos_sum * inv_m;
    tok.mass_sum   = mass_sum;
    tok.vel_avg    = vel_a;
    tok.stress_pa  = stress_pa;
    tok.r_eff      = r_sum / float(cnt);
    tok.p_cmp      = p_cmp;
    tok.count      = cnt;
    tok.coarse_cnt = cnt;
    cells[c_idx]   = tok;
}
