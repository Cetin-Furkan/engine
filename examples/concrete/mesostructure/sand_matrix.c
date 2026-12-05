#include "mesostructure/mesostructure.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}

static float hash_f01(uint32_t x) {
    return (float)(hash_u32(x) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

int concrete_meso_build_ex(uint32_t seed, uint32_t grid_n, bool quant_bonds,
                           const ConcreteMatGpu mats[PHASE_COUNT],
                           ConcreteMesostructure *out) {
    if (out == nullptr || mats == nullptr ||
        grid_n < CONCRETE_MIN_GRID_N || grid_n > CONCRETE_MAX_GRID_N) {
        return -1;
    }
    *out = (ConcreteMesostructure){0};

    const uint32_t N = grid_n;
    const uint32_t total = N * N * N;
    const float h      = k_concrete_size_m / (float)N;
    const float vol    = h * h * h;
    const float half   = k_concrete_size_m * 0.5f;
    // Non-local horizon radius delta = 2.02 * h (< min d^2=5 jittered distance 2.048*h)
    // guarantees cn <= 32 < CONCRETE_MAX_NEIGHBORS and 100% exact bond symmetry (j in H(i) <=> i in H(j))!
    const float delta  = 2.02f * h;

    ConcreteParticleGpu *parts  = calloc(total, sizeof(ConcreteParticleGpu));
    ConcreteFieldGpu    *fields = calloc(total, sizeof(ConcreteFieldGpu));
    ConcreteBondGpu     *bonds  = quant_bonds ? nullptr
                                : calloc((size_t)total * CONCRETE_MAX_NEIGHBORS, sizeof(ConcreteBondGpu));
    ConcreteBondMlaGpu  *bonds_mla = quant_bonds
                                ? calloc((size_t)total * CONCRETE_MLA_NEIGHBORS, sizeof(ConcreteBondMlaGpu))
                                : nullptr;
    uint32_t            *gmask  = calloc(total, sizeof(uint32_t));
    if (parts == nullptr || fields == nullptr || gmask == nullptr ||
        (!quant_bonds && bonds == nullptr) || (quant_bonds && bonds_mla == nullptr)) {
        free(parts);
        free(fields);
        free(bonds);
        free(bonds_mla);
        free(gmask);
        return -1;
    }

    // 1. Generate angular multi-size polyhedral coarse gravel stones
    ConcreteGravelStone stones[96];
    uint32_t stone_count = 0u;
    concrete_gravel_generate(seed, k_concrete_size_m, stones, 96u, &stone_count);

    // 2. Populate 3D material points with subtle organic jitter (breaks grid wave anisotropy!)
    uint32_t n_gravel = 0u, n_sand = 0u, n_cement = 0u;
    uint32_t n_top = 0u, n_bot = 0u;

    for (uint32_t iy = 0u; iy < N; ++iy) {
        for (uint32_t iz = 0u; iz < N; ++iz) {
            for (uint32_t ix = 0u; ix < N; ++ix) {
                uint32_t idx = (iy * N + iz) * N + ix;
                uint32_t hkey = seed ^ (idx * 2654435761u);

                // Keep top & bottom boundary faces perfectly flat for true platen/anvil contact!
                float jx = (ix == 0u || ix == N - 1u) ? 0.0f : (hash_f01(hkey + 11u) - 0.5f) * h * 0.14f;
                float jy = (iy == 0u || iy == N - 1u) ? 0.0f : (hash_f01(hkey + 23u) - 0.5f) * h * 0.14f;
                float jz = (iz == 0u || iz == N - 1u) ? 0.0f : (hash_f01(hkey + 37u) - 0.5f) * h * 0.14f;

                float p[3] = {
                    -half + ((float)ix + 0.5f) * h + jx,
                    ((float)iy + 0.5f) * h + jy,
                    -half + ((float)iz + 0.5f) * h + jz,
                };

                // Classify material phase: Gravel stone > Sand grain (varied size & surface area) > Cement matrix
                uint32_t phase    = PHASE_CEMENT;
                uint32_t grain_id = 0u;
                float    surf_a   = 1.0f;
                float    rad      = h * 0.56f;
                float    tint     = hash_f01(hkey + 71u);

                for (uint32_t s = 0u; s < stone_count; ++s) {
                    if (concrete_gravel_contains(&stones[s], p)) {
                        phase    = PHASE_GRAVEL;
                        grain_id = stones[s].grain_id;
                        // Angular coarse gravel has high interlocking surface roughness
                        surf_a   = 1.08f + 0.14f * hash_f01(grain_id * 919u + 5u);
                        rad      = h * 0.62f;
                        tint     = hash_f01(grain_id * 431u + 17u);
                        break;
                    }
                }

                if (phase == PHASE_CEMENT) {
                    // ~28% of non-gravel space is fine silica Sand grains with varied grain sizes & surface area!
                    float sand_r = hash_f01(hkey + 101u);
                    if (sand_r < 0.28f) {
                        phase    = PHASE_SAND;
                        grain_id = 1000u + (hash_u32(hkey + 131u) & 0xFFFFu);
                        // Finer angular sand grains have higher specific surface area -> stronger surface bonding!
                        float ang = hash_f01(hkey + 149u);
                        surf_a   = 0.88f + 0.44f * ang;
                        rad      = h * (0.48f + 0.14f * (1.0f - ang));
                    } else {
                        // Hydrated cement paste matrix
                        surf_a   = 0.96f + 0.08f * hash_f01(hkey + 173u);
                        rad      = h * 0.55f;
                    }
                }

                if (phase == PHASE_GRAVEL) n_gravel++;
                else if (phase == PHASE_SAND) n_sand++;
                else n_cement++;

                if (iy == N - 1u) n_top++;
                if (iy == 0u)     n_bot++;

                float mass = mats[phase].density * vol;
                parts[idx] = (ConcreteParticleGpu){
                    .pos        = { p[0], p[1], p[2] },
                    .radius     = rad,
                    .vel        = { 0.0f, 0.0f, 0.0f },
                    .inv_mass   = 1.0f / mass,
                    .rest_pos   = { p[0], p[1], p[2] },
                    .weighted_m = 0.0f,
                    .phase      = phase,
                    .grain_id   = grain_id,
                    .surf_area  = surf_a,
                    .bond_count = 0u,
                };
                fields[idx].grav_contrast = tint;
            }
        }
    }

    // 3. Build non-local OSB-PD horizon bond graph (strictly symmetric: j in H(i) <=> i in H(j)!)
    //    AND compute exact weighted volume m_i = sum_j omega(xi_ij) * xi_ij^2 * V_j.
    uint32_t total_bonds = 0u;
    uint32_t itz_bonds   = 0u;
    const float delta_sq = delta * delta;
    const uint32_t probe_y_lo = (N == 24u) ? 8u  : (N / 3u);
    uint32_t       probe_y_hi = (N == 24u) ? 14u : ((N * 7u) / 12u);
    if (probe_y_hi + 3u >= N) {
        probe_y_hi = (N > 4u) ? (N - 4u) : 0u;
    }

    for (uint32_t iy = 0u; iy < N; ++iy) {
        for (uint32_t iz = 0u; iz < N; ++iz) {
            for (uint32_t ix = 0u; ix < N; ++ix) {
                uint32_t i = (iy * N + iz) * N + ix;
                const ConcreteParticleGpu *pi = &parts[i];

                // Tag mortar particles directly underneath a substantial (>=2 cell) gravel bottom face
                // in the mid-depth acoustic slice vs pure-mortar columns at the exact same elevation!
                if (pi->phase != PHASE_GRAVEL && iy >= probe_y_lo && iy <= probe_y_hi && iy + 3u < N) {
                    uint32_t up1 = ((iy + 1u) * N + iz) * N + ix;
                    uint32_t up2 = ((iy + 2u) * N + iz) * N + ix;
                    uint32_t up3 = ((iy + 3u) * N + iz) * N + ix;
                    if (parts[up1].phase == PHASE_GRAVEL && parts[up2].phase == PHASE_GRAVEL) {
                        gmask[i] = 1u; // Directly beneath a tall gravel stone bottom!
                    } else if (parts[up1].phase != PHASE_GRAVEL && parts[up2].phase != PHASE_GRAVEL &&
                               parts[up3].phase != PHASE_GRAVEL) {
                        gmask[i] = 2u; // Surrounding pure-mortar column at the exact same elevation!
                    }
                }

                // Collect all neighbors within horizon delta (radius 2 in grid indices guarantees exact capture)
                typedef struct Cand {
                    uint32_t j;
                    int32_t  dx_i;
                    int32_t  dy_i;
                    int32_t  dz_i;
                    uint32_t is_win;
                    float    dist;
                } Cand;
                Cand cands[125];
                uint32_t cn = 0u;

                int32_t x0 = (int32_t)ix - 2; if (x0 < 0) x0 = 0;
                int32_t x1 = (int32_t)ix + 2; if (x1 >= (int32_t)N) x1 = (int32_t)N - 1;
                int32_t y0 = (int32_t)iy - 2; if (y0 < 0) y0 = 0;
                int32_t y1 = (int32_t)iy + 2; if (y1 >= (int32_t)N) y1 = (int32_t)N - 1;
                int32_t z0 = (int32_t)iz - 2; if (z0 < 0) z0 = 0;
                int32_t z1 = (int32_t)iz + 2; if (z1 >= (int32_t)N) z1 = (int32_t)N - 1;

                for (int32_t ny = y0; ny <= y1; ++ny) {
                    for (int32_t nz = z0; nz <= z1; ++nz) {
                        for (int32_t nx = x0; nx <= x1; ++nx) {
                            uint32_t j = ((uint32_t)ny * N + (uint32_t)nz) * N + (uint32_t)nx;
                            if (j == i) continue;
                            float dx = parts[j].rest_pos[0] - pi->rest_pos[0];
                            float dy = parts[j].rest_pos[1] - pi->rest_pos[1];
                            float dz = parts[j].rest_pos[2] - pi->rest_pos[2];
                            float d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 <= delta_sq && d2 > 1.0e-12f && cn < 125u) {
                                int32_t dxi = nx - (int32_t)ix;
                                int32_t dyi = ny - (int32_t)iy;
                                int32_t dzi = nz - (int32_t)iz;
                                uint32_t win = (uint32_t)(dxi * dxi + dyi * dyi + dzi * dzi <= 2) ? 1u : 0u;
                                cands[cn++] = (Cand){
                                    .j = j, .dx_i = dxi, .dy_i = dyi, .dz_i = dzi,
                                    .is_win = win, .dist = sqrtf(d2),
                                };
                            }
                        }
                    }
                }

                // Sort: for quant_bonds put inner win shell first, then by distance
                for (uint32_t a = 1u; a < cn; ++a) {
                    Cand key = cands[a];
                    uint32_t b = a;
                    while (b > 0u) {
                        bool swap = false;
                        if (quant_bonds) {
                            if (cands[b - 1u].is_win < key.is_win ||
                                (cands[b - 1u].is_win == key.is_win && cands[b - 1u].dist > key.dist)) {
                                swap = true;
                            }
                        } else if (cands[b - 1u].dist > key.dist) {
                            swap = true;
                        }
                        if (!swap) break;
                        cands[b] = cands[b - 1u];
                        --b;
                    }
                    cands[b] = key;
                }

                uint32_t max_nbr = quant_bonds ? CONCRETE_MLA_NEIGHBORS : CONCRETE_MAX_NEIGHBORS;
                uint32_t keep = cn < max_nbr ? cn : max_nbr;
                float m_i = 0.0f;
                ConcreteBondGpu    *row     = quant_bonds ? nullptr : &bonds[(size_t)i * CONCRETE_MAX_NEIGHBORS];
                ConcreteBondMlaGpu *row_mla = quant_bonds ? &bonds_mla[(size_t)i * CONCRETE_MLA_NEIGHBORS] : nullptr;

                for (uint32_t k = 0u; k < keep; ++k) {
                    uint32_t j  = cands[k].j;
                    float    xi = cands[k].dist;
                    // Smooth quadratic Peridynamic influence function omega(xi) = (1 - xi/delta)^2 + floor
                    float q = 1.0f - (xi / delta);
                    if (q < 0.05f) q = 0.05f;
                    float w = q * q;
                    float wv = w * vol;

                    // Compute physical interfacial strength/cohesion multiplier:
                    //   - Same gravel stone interior: 1.15 (monolithic rock crystal!)
                    //   - Gravel <-> Cement / Sand (ITZ): 0.42 (real weak Interfacial Transition Zone!)
                    //   - Sand <-> Cement: scaled by sand particle's specific surface area factor!
                    float eff = 1.0f;
                    const uint32_t pi_ph = pi->phase;
                    const uint32_t pj_ph = parts[j].phase;
                    if (pi_ph == PHASE_GRAVEL && pj_ph == PHASE_GRAVEL && pi->grain_id == parts[j].grain_id) {
                        eff = 1.15f;
                    } else if ((pi_ph == PHASE_GRAVEL) != (pj_ph == PHASE_GRAVEL) ||
                               (pi_ph == PHASE_GRAVEL && pj_ph == PHASE_GRAVEL && pi->grain_id != parts[j].grain_id)) {
                        // Interfacial Transition Zone (ITZ): real porous mortar rim (~42% paste fracture toughness)
                        eff = 0.42f;
                        itz_bonds++;
                    } else if (pi_ph == PHASE_SAND || pj_ph == PHASE_SAND) {
                        // Sand grain surface area enhances cement-to-sand mechanical grip
                        eff = 0.5f * (pi->surf_area + parts[j].surf_area);
                    }

                    if (quant_bonds) {
                        uint32_t dx_u = (uint32_t)(cands[k].dx_i + 2) & 7u;
                        uint32_t dy_u = (uint32_t)(cands[k].dy_i + 2) & 7u;
                        uint32_t dz_u = (uint32_t)(cands[k].dz_i + 2) & 7u;
                        float eff_norm = fminf(fmaxf(eff * 0.5f, 0.0f), 1.0f);
                        uint32_t eff_u16 = (uint32_t)lroundf(eff_norm * 65535.0f) & 0xFFFFu;
                        float rest_norm = fminf(fmaxf(xi / delta, 0.0f), 1.0f);
                        uint32_t rest_q6 = (uint32_t)lroundf(rest_norm * 63.0f) & 0x3Fu;
                        uint32_t pk_topo = dx_u | (dy_u << 3u) | (dz_u << 6u) |
                                           (cands[k].is_win << 9u) | (eff_u16 << 10u) | (rest_q6 << 26u);
                        row_mla[k] = (ConcreteBondMlaGpu){
                            .pk_topo  = pk_topo,
                            .pk_state = 0u,
                        };
                    } else {
                        row[k] = (ConcreteBondGpu){
                            .nbr_idx    = j,
                            .rest_len   = xi,
                            .weight_vol = wv,
                            .eff_scale  = eff,
                            .plastic_ed = 0.0f,
                            .damage     = 0.0f,
                        };
                    }
                    m_i += wv * xi * xi;
                }
                parts[i].bond_count = keep;
                parts[i].weighted_m = m_i > 1.0e-18f ? m_i : 1.0e-18f;
                total_bonds += keep;
            }
        }
    }

    out->particles          = parts;
    out->fields             = fields;
    out->bonds              = bonds;
    out->bonds_mla          = bonds_mla;
    out->gravel_bot_mask    = gmask;
    out->grid_n             = N;
    out->particle_count     = total;
    out->total_bonds        = total_bonds;
    out->top_count          = n_top;
    out->bot_count          = n_bot;
    out->gravel_stone_count = stone_count;
    out->spacing_m          = h;
    out->horizon_m          = delta;
    out->particle_vol       = vol;
    out->gravel_frac        = (float)n_gravel / (float)total;
    out->sand_frac          = (float)n_sand   / (float)total;
    out->cement_frac        = (float)n_cement / (float)total;
    out->itz_bond_count     = itz_bonds;
    out->quant_bonds        = quant_bonds;
    return 0;
}

int concrete_meso_build(uint32_t seed, const ConcreteMatGpu mats[PHASE_COUNT],
                        ConcreteMesostructure *out) {
    return concrete_meso_build_ex(seed, CONCRETE_GRID_N, false, mats, out);
}

void concrete_meso_free(ConcreteMesostructure *m) {
    if (m == nullptr) {
        return;
    }
    free(m->particles);
    free(m->fields);
    free(m->bonds);
    free(m->bonds_mla);
    free(m->gravel_bot_mask);
    *m = (ConcreteMesostructure){0};
}
