#include "physics/physics.h"
#include <math.h>
#include <string.h>

// ============================================================================
// 2026 Augmented Vertex Block Descent (AVBD) Mathematical Kernel (avbd_math.c)
// Reference: Giles, Diaz & Yuksel, "Augmented Vertex Block Descent" (SIGGRAPH 2025/2026)
// ============================================================================

static float clamp_f32(float v, float lo, float hi) {
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

static uint32_t avbd_fmix32(uint32_t h) {
    h ^= h >> 16u;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13u;
    h *= 0xC2B2AE35u;
    h ^= h >> 16u;
    return h;
}

static uint32_t avbd_hash_u32(uint32_t kind, uint32_t a, uint32_t b) {
    if ((kind == AVBD_CON_SPRING_3D || kind == AVBD_CON_CONTACT_PAIR) && a > b) {
        uint32_t tmp = a;
        a = b;
        b = tmp;
    }
    uint32_t h = 0x811C9DC5u;
    h = (h ^ kind) * 0x01000193u;
    h = (h ^ a)    * 0x01000193u;
    h = (h ^ b)    * 0x01000193u;
    h = avbd_fmix32(h);
    return h == 0u ? 1u : h;
}

void avbd_solve_sym3x3(const float h_diag[3],
                       const float h_off[3],
                       const float rhs[3],
                       float       out_dx[3]) {
    // Square-root-free 3x3 LDL^T factorization with scale-invariant relative diagonal regularization:
    //   H = [ h00  h01  h02 ]
    //       [ h01  h11  h12 ]
    //       [ h02  h12  h22 ]
    // Scaling-invariant up to k = 1e30 in IEEE fp32 (no O(k^3) determinant overflow, 0 sqrt stalls).
    const float trace = fmaxf(h_diag[0], 0.0f) + fmaxf(h_diag[1], 0.0f) + fmaxf(h_diag[2], 0.0f);
    const float eps   = fmaxf(1.0e-12f, 1.0e-6f * trace);

    const float h00 = fmaxf(h_diag[0], eps);
    const float h11 = h_diag[1];
    const float h22 = h_diag[2];
    const float h01 = h_off[0];
    const float h02 = h_off[1];
    const float h12 = h_off[2];

    const float d0     = h00;
    const float inv_d0 = 1.0f / d0;
    const float l10    = h01 * inv_d0;
    const float l20    = h02 * inv_d0;

    const float d1     = fmaxf(h11 - l10 * h01, eps);
    const float inv_d1 = 1.0f / d1;
    const float l21    = (h12 - l20 * h01) * inv_d1;

    const float d2     = fmaxf(h22 - l20 * h02 - d1 * l21 * l21, eps);
    const float inv_d2 = 1.0f / d2;

    // Forward substitution: L * y = rhs
    const float y0 = rhs[0];
    const float y1 = rhs[1] - l10 * y0;
    const float y2 = rhs[2] - l20 * y0 - l21 * y1;

    // Diagonal solve: D * z = y
    const float z0 = y0 * inv_d0;
    const float z1 = y1 * inv_d1;
    const float z2 = y2 * inv_d2;

    // Back substitution: L^T * dx = z
    const float dx2 = z2;
    const float dx1 = z1 - l21 * dx2;
    const float dx0 = z0 - l10 * dx1 - l20 * dx2;

    out_dx[0] = isfinite(dx0) ? dx0 : 0.0f;
    out_dx[1] = isfinite(dx1) ? dx1 : 0.0f;
    out_dx[2] = isfinite(dx2) ? dx2 : 0.0f;
}

uint32_t avbd_build_csr(uint32_t              vert_count,
                        const AvbdConstraint *cons,
                        uint32_t              con_count,
                        uint32_t             *out_row_ptr,
                        uint32_t             *out_col_con,
                        uint32_t              col_cap) {
    if (out_row_ptr == nullptr || vert_count == 0u || vert_count > K_AVBD_MAX_VERTS) {
        if (out_row_ptr != nullptr) {
            out_row_ptr[0] = 0u;
        }
        return 0u;
    }

    uint32_t counts[K_AVBD_MAX_VERTS];
    memset(counts, 0, (size_t)vert_count * sizeof(uint32_t));

    for (uint32_t c = 0u; c < con_count; ++c) {
        uint32_t va = cons[c].vert_a;
        uint32_t vb = cons[c].vert_b;
        if (va < vert_count) {
            counts[va]++;
        }
        if (vb < vert_count && vb != va &&
            (cons[c].kind == AVBD_CON_SPRING_3D || cons[c].kind == AVBD_CON_CONTACT_PAIR)) {
            counts[vb]++;
        }
    }

    uint32_t running = 0u;
    for (uint32_t v = 0u; v < vert_count; ++v) {
        out_row_ptr[v] = running;
        uint32_t add = counts[v];
        if (running + add > col_cap) {
            add = col_cap > running ? (col_cap - running) : 0u;
        }
        counts[v] = running;
        running  += add;
    }
    out_row_ptr[vert_count] = running;

    if (out_col_con == nullptr || running == 0u) {
        return running;
    }

    for (uint32_t c = 0u; c < con_count; ++c) {
        uint32_t va = cons[c].vert_a;
        uint32_t vb = cons[c].vert_b;
        if (va < vert_count && counts[va] < out_row_ptr[va + 1u]) {
            out_col_con[counts[va]++] = c;
        }
        if (vb < vert_count && vb != va &&
            (cons[c].kind == AVBD_CON_SPRING_3D || cons[c].kind == AVBD_CON_CONTACT_PAIR) &&
            counts[vb] < out_row_ptr[vb + 1u]) {
            out_col_con[counts[vb]++] = c;
        }
    }
    return running;
}

uint32_t avbd_color_graph(const AvbdVertex     *verts,
                          uint32_t              vert_count,
                          const AvbdConstraint *cons,
                          uint32_t              con_count,
                          const uint32_t       *csr_row_ptr,
                          const uint32_t       *csr_col_con,
                          uint32_t             *out_color_verts,
                          uint32_t              out_color_start[K_AVBD_MAX_COLORS],
                          uint32_t              out_color_count[K_AVBD_MAX_COLORS]) {
    memset(out_color_start, 0, K_AVBD_MAX_COLORS * sizeof(uint32_t));
    memset(out_color_count, 0, K_AVBD_MAX_COLORS * sizeof(uint32_t));
    if (verts == nullptr || out_color_verts == nullptr ||
        vert_count == 0u || vert_count > K_AVBD_MAX_VERTS) {
        return 0u;
    }

    // Welsh-Powell Largest-Degree-First O(V) counting-sort ordering minimizes chromatic count
    uint32_t order[K_AVBD_MAX_VERTS];
    uint32_t active_dynamic = 0u;
    if (csr_row_ptr != nullptr && csr_col_con != nullptr) {
        enum : uint32_t { k_deg_buckets = 64u };
        uint32_t bucket_cnt[k_deg_buckets] = {0};
        uint32_t bucket_off[k_deg_buckets];
        for (uint32_t v = 0u; v < vert_count; ++v) {
            if (!(verts[v].inv_mass > 0.0f)) {
                continue;
            }
            uint32_t deg = csr_row_ptr[v + 1u] - csr_row_ptr[v];
            if (deg >= k_deg_buckets) {
                deg = k_deg_buckets - 1u;
            }
            bucket_cnt[deg]++;
            active_dynamic++;
        }
        uint32_t run = 0u;
        for (int b = (int)k_deg_buckets - 1; b >= 0; --b) {
            bucket_off[b] = run;
            run += bucket_cnt[b];
        }
        for (uint32_t v = 0u; v < vert_count; ++v) {
            if (!(verts[v].inv_mass > 0.0f)) {
                continue;
            }
            uint32_t deg = csr_row_ptr[v + 1u] - csr_row_ptr[v];
            if (deg >= k_deg_buckets) {
                deg = k_deg_buckets - 1u;
            }
            order[bucket_off[deg]++] = v;
        }
    } else {
        for (uint32_t v = 0u; v < vert_count; ++v) {
            if (verts[v].inv_mass > 0.0f) {
                order[active_dynamic++] = v;
            }
        }
    }

    uint8_t  v_color[K_AVBD_MAX_VERTS];
    memset(v_color, 0xFF, (size_t)vert_count);
    uint32_t max_color_used = 0u;

    for (uint32_t oi = 0u; oi < active_dynamic; ++oi) {
        uint32_t v = order[oi];
        uint32_t forbidden = 0u;
        uint16_t color_conflicts[K_AVBD_MAX_COLORS] = {0};
        if (csr_row_ptr != nullptr && csr_col_con != nullptr) {
            uint32_t beg = csr_row_ptr[v];
            uint32_t end = csr_row_ptr[v + 1u];
            for (uint32_t e = beg; e < end; ++e) {
                uint32_t cid = csr_col_con[e];
                if (cid >= con_count) {
                    continue;
                }
                const AvbdConstraint *con = &cons[cid];
                if (con->kind != AVBD_CON_SPRING_3D && con->kind != AVBD_CON_CONTACT_PAIR) {
                    continue;
                }
                uint32_t nbr = (con->vert_a == v) ? con->vert_b : con->vert_a;
                if (nbr < vert_count && v_color[nbr] < K_AVBD_MAX_COLORS) {
                    forbidden |= (1u << v_color[nbr]);
                    color_conflicts[v_color[nbr]]++;
                }
            }
        }
        uint32_t chosen = 0u;
        if (forbidden != ((1u << K_AVBD_MAX_COLORS) - 1u)) {
            chosen = (uint32_t)__builtin_ctz(~forbidden);
        } else {
            // Pathological degree >= K_AVBD_MAX_COLORS: pick minimum-conflict color (never dump all into slot 15)
            uint32_t best_c = 0u;
            uint16_t best_n = color_conflicts[0];
            for (uint32_t c = 1u; c < K_AVBD_MAX_COLORS; ++c) {
                if (color_conflicts[c] < best_n) {
                    best_n = color_conflicts[c];
                    best_c = c;
                }
            }
            chosen = best_c;
        }
        v_color[v] = (uint8_t)chosen;
        out_color_count[chosen]++;
        if (chosen + 1u > max_color_used) {
            max_color_used = chosen + 1u;
        }
    }

    if (active_dynamic == 0u || max_color_used == 0u) {
        return 0u;
    }

    uint32_t write_cursor[K_AVBD_MAX_COLORS];
    uint32_t prefix = 0u;
    for (uint32_t c = 0u; c < max_color_used; ++c) {
        out_color_start[c] = prefix;
        write_cursor[c]    = prefix;
        prefix            += out_color_count[c];
    }
    for (uint32_t v = 0u; v < vert_count; ++v) {
        uint8_t c = v_color[v];
        if (c < max_color_used) {
            out_color_verts[write_cursor[c]++] = v;
        }
    }
    return max_color_used;
}

void avbd_warm_cache_reset(AvbdWarmCache *cache) {
    if (cache != nullptr) {
        memset(cache, 0, sizeof(*cache));
    }
}

void avbd_warm_apply(const AvbdWarmCache *cache,
                     AvbdConstraint      *cons,
                     uint32_t             con_count,
                     float                warm_gamma) {
    if (cache == nullptr || cons == nullptr || cache->count == 0u) {
        return;
    }
    static_assert((K_AVBD_WARM_CACHE & (K_AVBD_WARM_CACHE - 1u)) == 0u,
                  "K_AVBD_WARM_CACHE must be power of two");
    const uint32_t mask  = K_AVBD_WARM_CACHE - 1u;
    const float    gamma = clamp_f32(warm_gamma, 0.0f, 0.98f);
    for (uint32_t c = 0u; c < con_count; ++c) {
        uint32_t key = cons[c].hash_key;
        if (key == 0u) {
            continue;
        }
        uint32_t slot = avbd_fmix32(key) & mask;
        for (uint32_t probe = 0u; probe < K_AVBD_WARM_CACHE; ++probe) {
            const AvbdWarmEntry *e = &cache->entries[slot];
            if (e->hash_key == 0u) {
                break;
            }
            if (e->hash_key == key) {
                cons[c].lambda[0] = e->lambda[0] * gamma;
                cons[c].lambda[1] = e->lambda[1] * gamma;
                cons[c].lambda[2] = e->lambda[2] * gamma;
                float warm_k = e->penalty_k * gamma;
                cons[c].penalty_k = clamp_f32(warm_k, cons[c].stiffness_min, cons[c].stiffness_max);
                break;
            }
            slot = (slot + 1u) & mask;
        }
    }
}

void avbd_warm_store(AvbdWarmCache        *cache,
                     const AvbdConstraint *cons,
                     uint32_t              con_count) {
    if (cache == nullptr || cons == nullptr) {
        return;
    }
    memset(cache->entries, 0, sizeof cache->entries);
    cache->count = 0u;
    const uint32_t mask = K_AVBD_WARM_CACHE - 1u;
    const uint32_t cap  = K_AVBD_WARM_CACHE - 1u; // Keep >= 1 empty slot for O(1) termination
    for (uint32_t c = 0u; c < con_count && cache->count < cap; ++c) {
        uint32_t key = cons[c].hash_key;
        if (key == 0u) {
            continue;
        }
        uint32_t slot = avbd_fmix32(key) & mask;
        for (uint32_t probe = 0u; probe < K_AVBD_WARM_CACHE; ++probe) {
            uint32_t cur = cache->entries[slot].hash_key;
            if (cur == 0u || cur == key) {
                if (cur == 0u) {
                    cache->count++;
                }
                cache->entries[slot] = (AvbdWarmEntry){
                    .hash_key  = key,
                    .age       = 0u,
                    .penalty_k = cons[c].penalty_k,
                    .lambda    = { cons[c].lambda[0], cons[c].lambda[1], cons[c].lambda[2] },
                };
                break;
            }
            slot = (slot + 1u) & mask;
        }
    }
}

static void avbd_accum_coulomb_friction(float       sgn,
                                        float       f_normal_mag,
                                        float       mu,
                                        const float n[3],
                                        const float disp[3],
                                        float       h_diag[3],
                                        float       h_off[3],
                                        float       grad[3]) {
    // Giles, Diaz & Yuksel (AVBD 2025/2026) C1-mollified Coulomb stick-slip friction using the
    // physical dual normal reaction |lambda_n| (immune to penalty-k spikes on iteration 0!).
    if (!(mu > 1.0e-4f) || !(f_normal_mag > 1.0e-6f)) {
        return;
    }
    const float dn = disp[0] * n[0] + disp[1] * n[1] + disp[2] * n[2];
    const float tx = disp[0] - dn * n[0];
    const float ty = disp[1] - dn * n[1];
    const float tz = disp[2] - dn * n[2];
    const float t_len = sqrtf(tx * tx + ty * ty + tz * tz);
    const float f_lim = mu * f_normal_mag;
    const float eps_d = 1.0e-3f;

    // Tangential projector T = I - n n^T
    const float t00 = 1.0f - n[0] * n[0];
    const float t11 = 1.0f - n[1] * n[1];
    const float t22 = 1.0f - n[2] * n[2];
    const float t01 = -n[0] * n[1];
    const float t02 = -n[0] * n[2];
    const float t12 = -n[1] * n[2];

    if (t_len <= eps_d) {
        // Sticking regime (|disp_t| <= eps_d): smooth isotropic tangent stiffness k_stick = f_lim / eps_d
        const float k_stick = f_lim / eps_d;
        grad[0]   += sgn * k_stick * tx;
        grad[1]   += sgn * k_stick * ty;
        grad[2]   += sgn * k_stick * tz;
        h_diag[0] += k_stick * t00;
        h_diag[1] += k_stick * t11;
        h_diag[2] += k_stick * t22;
        h_off[0]  += k_stick * t01;
        h_off[1]  += k_stick * t02;
        h_off[2]  += k_stick * t12;
    } else {
        // Sliding regime: exact clamped Coulomb cone force + SPD tangent-orthogonal Hessian
        const float inv_t = 1.0f / t_len;
        const float ux = tx * inv_t;
        const float uy = ty * inv_t;
        const float uz = tz * inv_t;
        const float k_slide = f_lim * inv_t;
        grad[0]   += sgn * f_lim * ux;
        grad[1]   += sgn * f_lim * uy;
        grad[2]   += sgn * f_lim * uz;
        h_diag[0] += k_slide * fmaxf(t00 - ux * ux, 0.0f);
        h_diag[1] += k_slide * fmaxf(t11 - uy * uy, 0.0f);
        h_diag[2] += k_slide * fmaxf(t22 - uz * uz, 0.0f);
        h_off[0]  += k_slide * (t01 - ux * uy);
        h_off[1]  += k_slide * (t02 - ux * uz);
        h_off[2]  += k_slide * (t12 - uy * uz);
    }
}

static void avbd_accum_constraint_for_vert(uint32_t              vid,
                                           const AvbdVertex     *verts,
                                           const AvbdConstraint *con,
                                           float                 h_diag[3],
                                           float                 h_off[3],
                                           float                 grad[3]) {
    const float k = fmaxf(con->penalty_k, con->stiffness_min);
    if (!(k > 0.0f)) {
        return;
    }

    switch (con->kind) {
    case AVBD_CON_SPRING_3D: {
        const uint32_t va = con->vert_a;
        const uint32_t vb = con->vert_b;
        const float sgn = (vid == vb) ? 1.0f : -1.0f;
        const float dx  = verts[vb].pos[0] - verts[va].pos[0];
        const float dy  = verts[vb].pos[1] - verts[va].pos[1];
        const float dz  = verts[vb].pos[2] - verts[va].pos[2];
        const float len = sqrtf(dx * dx + dy * dy + dz * dz);
        if (len < 1.0e-6f) {
            // Deterministic zero-length fallback axis prevents primal skip / dual lambda explosion
            const uint32_t axis = (va ^ vb) % 3u;
            const float ux = axis == 0u ? 1.0f : 0.0f;
            const float uy = axis == 1u ? 1.0f : 0.0f;
            const float uz = axis == 2u ? 1.0f : 0.0f;
            const float force = k * (-con->rest_or_offset) + con->lambda[0];
            grad[0] += force * sgn * ux;
            grad[1] += force * sgn * uy;
            grad[2] += force * sgn * uz;
            const float k_iso = 0.25f * k;
            h_diag[0] += k * ux * ux + k_iso * (1.0f - ux * ux);
            h_diag[1] += k * uy * uy + k_iso * (1.0f - uy * uy);
            h_diag[2] += k * uz * uz + k_iso * (1.0f - uz * uz);
            return;
        }
        const float inv_l = 1.0f / len;
        const float ux    = dx * inv_l;
        const float uy    = dy * inv_l;
        const float uz    = dz * inv_l;
        const float viol  = len - con->rest_or_offset;
        const float force = k * viol + con->lambda[0];
        // Exact Teran/Giles SPD geometric stiffness: only tension (force > 0) adds positive curvature;
        // cancellation-free H = k*(u u^T) + k_geo*(I - u u^T) preserves axial stiffness at any k!
        const float k_geo = fmaxf(force, 0.0f) * inv_l;
        const float ux2   = ux * ux;
        const float uy2   = uy * uy;
        const float uz2   = uz * uz;

        grad[0] += force * sgn * ux;
        grad[1] += force * sgn * uy;
        grad[2] += force * sgn * uz;

        h_diag[0] += k * ux2 + k_geo * (1.0f - ux2);
        h_diag[1] += k * uy2 + k_geo * (1.0f - uy2);
        h_diag[2] += k * uz2 + k_geo * (1.0f - uz2);
        h_off[0]  += (k - k_geo) * (ux * uy);
        h_off[1]  += (k - k_geo) * (ux * uz);
        h_off[2]  += (k - k_geo) * (uy * uz);
        break;
    }
    case AVBD_CON_ANCHOR_3D: {
        const float rx = verts[vid].pos[0] - con->normal_or_target[0];
        const float ry = verts[vid].pos[1] - con->normal_or_target[1];
        const float rz = verts[vid].pos[2] - con->normal_or_target[2];
        grad[0]   += k * rx + con->lambda[0];
        grad[1]   += k * ry + con->lambda[1];
        grad[2]   += k * rz + con->lambda[2];
        h_diag[0] += k;
        h_diag[1] += k;
        h_diag[2] += k;
        break;
    }
    case AVBD_CON_CONTACT_PLANE: {
        // Unilateral half-space C(x) = n . x - d >= 0; dual force f_hat = min(0, k C + lambda)
        const float n[3] = {
            con->normal_or_target[0],
            con->normal_or_target[1],
            con->normal_or_target[2],
        };
        const float gap  = n[0] * verts[vid].pos[0] + n[1] * verts[vid].pos[1] + n[2] * verts[vid].pos[2] - con->rest_or_offset;
        const float fhat = k * gap + con->lambda[0];
        if (fhat < 0.0f) {
            grad[0]   += fhat * n[0];
            grad[1]   += fhat * n[1];
            grad[2]   += fhat * n[2];
            h_diag[0] += k * n[0] * n[0];
            h_diag[1] += k * n[1] * n[1];
            h_diag[2] += k * n[2] * n[2];
            h_off[0]  += k * n[0] * n[1];
            h_off[1]  += k * n[0] * n[2];
            h_off[2]  += k * n[1] * n[2];

            const float mu = clamp_f32(con->compliance_pad, 0.0f, 2.0f);
            if (mu > 1.0e-4f && con->lambda[0] < -1.0e-6f) {
                const float disp[3] = {
                    verts[vid].pos[0] - verts[vid].prev_pos[0],
                    verts[vid].pos[1] - verts[vid].prev_pos[1],
                    verts[vid].pos[2] - verts[vid].prev_pos[2],
                };
                avbd_accum_coulomb_friction(1.0f, -con->lambda[0], mu, n, disp, h_diag, h_off, grad);
            }
        }
        break;
    }
    case AVBD_CON_CONTACT_PAIR: {
        // Unilateral pair separation C(x) = n . (x_b - x_a) - d_sep >= 0
        const uint32_t va  = con->vert_a;
        const uint32_t vb  = con->vert_b;
        const float    sgn = (vid == vb) ? 1.0f : -1.0f;
        const float    n[3] = {
            con->normal_or_target[0],
            con->normal_or_target[1],
            con->normal_or_target[2],
        };
        const float    dx  = verts[vb].pos[0] - verts[va].pos[0];
        const float    dy  = verts[vb].pos[1] - verts[va].pos[1];
        const float    dz  = verts[vb].pos[2] - verts[va].pos[2];
        const float    gap = (n[0] * dx + n[1] * dy + n[2] * dz) - con->rest_or_offset;
        const float    fhat = k * gap + con->lambda[0];
        if (fhat < 0.0f) {
            grad[0]   += fhat * sgn * n[0];
            grad[1]   += fhat * sgn * n[1];
            grad[2]   += fhat * sgn * n[2];
            h_diag[0] += k * n[0] * n[0];
            h_diag[1] += k * n[1] * n[1];
            h_diag[2] += k * n[2] * n[2];
            h_off[0]  += k * n[0] * n[1];
            h_off[1]  += k * n[0] * n[2];
            h_off[2]  += k * n[1] * n[2];

            const float mu = clamp_f32(con->compliance_pad, 0.0f, 2.0f);
            if (mu > 1.0e-4f && con->lambda[0] < -1.0e-6f) {
                const float disp[3] = {
                    (verts[vb].pos[0] - verts[vb].prev_pos[0]) - (verts[va].pos[0] - verts[va].prev_pos[0]),
                    (verts[vb].pos[1] - verts[vb].prev_pos[1]) - (verts[va].pos[1] - verts[va].prev_pos[1]),
                    (verts[vb].pos[2] - verts[vb].prev_pos[2]) - (verts[va].pos[2] - verts[va].prev_pos[2]),
                };
                avbd_accum_coulomb_friction(sgn, -con->lambda[0], mu, n, disp, h_diag, h_off, grad);
            }
        }
        break;
    }
    default:
        break;
    }
}

static float avbd_dual_update_all(const AvbdVertex *verts,
                                  uint32_t          vert_count,
                                  AvbdConstraint   *cons,
                                  uint32_t          con_count) {
    float max_viol = 0.0f;
    for (uint32_t c = 0u; c < con_count; ++c) {
        AvbdConstraint *con = &cons[c];
        const float k    = clamp_f32(con->penalty_k, con->stiffness_min, con->stiffness_max);
        const float beta = con->beta_ramp > 1.0f ? con->beta_ramp : 1.0f;

        switch (con->kind) {
        case AVBD_CON_SPRING_3D: {
            if (con->vert_a >= vert_count || con->vert_b >= vert_count) {
                break;
            }
            const float dx   = verts[con->vert_b].pos[0] - verts[con->vert_a].pos[0];
            const float dy   = verts[con->vert_b].pos[1] - verts[con->vert_a].pos[1];
            const float dz   = verts[con->vert_b].pos[2] - verts[con->vert_a].pos[2];
            const float viol = sqrtf(dx * dx + dy * dy + dz * dz) - con->rest_or_offset;
            const float av   = fabsf(viol);
            if (av > max_viol) {
                max_viol = av;
            }
            if (con->stiffness_max > con->stiffness_min) {
                con->lambda[0] += k * viol;
                if (av > 1.0e-4f) {
                    con->penalty_k = fminf(con->stiffness_max, k * beta);
                }
            }
            break;
        }
        case AVBD_CON_ANCHOR_3D: {
            if (con->vert_a >= vert_count) {
                break;
            }
            const float rx = verts[con->vert_a].pos[0] - con->normal_or_target[0];
            const float ry = verts[con->vert_a].pos[1] - con->normal_or_target[1];
            const float rz = verts[con->vert_a].pos[2] - con->normal_or_target[2];
            const float av = sqrtf(rx * rx + ry * ry + rz * rz);
            if (av > max_viol) {
                max_viol = av;
            }
            if (con->stiffness_max > con->stiffness_min) {
                con->lambda[0] += k * rx;
                con->lambda[1] += k * ry;
                con->lambda[2] += k * rz;
                if (av > 1.0e-4f) {
                    con->penalty_k = fminf(con->stiffness_max, k * beta);
                }
            }
            break;
        }
        case AVBD_CON_CONTACT_PLANE: {
            if (con->vert_a >= vert_count) {
                break;
            }
            const float nx  = con->normal_or_target[0];
            const float ny  = con->normal_or_target[1];
            const float nz  = con->normal_or_target[2];
            const float gap = nx * verts[con->vert_a].pos[0] +
                              ny * verts[con->vert_a].pos[1] +
                              nz * verts[con->vert_a].pos[2] - con->rest_or_offset;
            if (gap < 0.0f && -gap > max_viol) {
                max_viol = -gap;
            }
            const float next_l = fminf(0.0f, con->lambda[0] + k * gap);
            con->lambda[0] = next_l;
            if (gap < -1.0e-4f) {
                con->penalty_k = fminf(con->stiffness_max, k * beta);
            }
            break;
        }
        case AVBD_CON_CONTACT_PAIR: {
            if (con->vert_a >= vert_count || con->vert_b >= vert_count) {
                break;
            }
            const float nx  = con->normal_or_target[0];
            const float ny  = con->normal_or_target[1];
            const float nz  = con->normal_or_target[2];
            const float dx  = verts[con->vert_b].pos[0] - verts[con->vert_a].pos[0];
            const float dy  = verts[con->vert_b].pos[1] - verts[con->vert_a].pos[1];
            const float dz  = verts[con->vert_b].pos[2] - verts[con->vert_a].pos[2];
            const float gap = (nx * dx + ny * dy + nz * dz) - con->rest_or_offset;
            if (gap < 0.0f && -gap > max_viol) {
                max_viol = -gap;
            }
            const float next_l = fminf(0.0f, con->lambda[0] + k * gap);
            con->lambda[0] = next_l;
            if (gap < -1.0e-4f) {
                con->penalty_k = fminf(con->stiffness_max, k * beta);
            }
            break;
        }
        default:
            break;
        }
    }
    return max_viol;
}

float avbd_solve_step(AvbdVertex     *verts,
                      uint32_t        vert_count,
                      AvbdConstraint *cons,
                      uint32_t        con_count,
                      float           dt,
                      const float     gravity[3],
                      uint32_t        iterations) {
    if (verts == nullptr || vert_count == 0u || vert_count > K_AVBD_MAX_VERTS || !(dt > 1.0e-6f)) {
        return 0.0f;
    }
    const uint32_t safe_cons  = con_count > K_AVBD_MAX_CONS ? K_AVBD_MAX_CONS : con_count;
    const uint32_t safe_iters = iterations == 0u ? 4u : (iterations > 32u ? 32u : iterations);
    const float    gx         = gravity != nullptr ? gravity[0] : 0.0f;
    const float    gy         = gravity != nullptr ? gravity[1] : 0.0f;
    const float    gz         = gravity != nullptr ? gravity[2] : 0.0f;
    const float    dt2        = dt * dt;
    const float    inv_dt     = 1.0f / dt;
    const float    inv_dt2    = 1.0f / dt2;

    // 1. Inertial prediction y_i = x_i^t + h v_i^t + h^2 g
    for (uint32_t i = 0u; i < vert_count; ++i) {
        AvbdVertex *v = &verts[i];
        v->prev_pos[0] = v->pos[0];
        v->prev_pos[1] = v->pos[1];
        v->prev_pos[2] = v->pos[2];
        if (v->inv_mass > 0.0f) {
            v->inert_y[0] = v->pos[0] + dt * v->vel[0] + dt2 * gx;
            v->inert_y[1] = v->pos[1] + dt * v->vel[1] + dt2 * gy;
            v->inert_y[2] = v->pos[2] + dt * v->vel[2] + dt2 * gz;
            v->pos[0]     = v->inert_y[0];
            v->pos[1]     = v->inert_y[1];
            v->pos[2]     = v->inert_y[2];
        } else {
            v->inert_y[0] = v->pos[0];
            v->inert_y[1] = v->pos[1];
            v->inert_y[2] = v->pos[2];
        }
    }

    if (cons == nullptr || safe_cons == 0u) {
        for (uint32_t i = 0u; i < vert_count; ++i) {
            if (verts[i].inv_mass > 0.0f) {
                verts[i].vel[0] = (verts[i].pos[0] - verts[i].prev_pos[0]) * inv_dt;
                verts[i].vel[1] = (verts[i].pos[1] - verts[i].prev_pos[1]) * inv_dt;
                verts[i].vel[2] = (verts[i].pos[2] - verts[i].prev_pos[2]) * inv_dt;
            }
        }
        return 0.0f;
    }

    for (uint32_t c = 0u; c < safe_cons; ++c) {
        if (cons[c].penalty_k < cons[c].stiffness_min) {
            cons[c].penalty_k = cons[c].stiffness_min;
        }
    }

    // 2. Build CSR vertex-to-constraint incidence & greedy conflict graph coloring
    uint32_t csr_row[K_AVBD_MAX_VERTS + 1u];
    uint32_t csr_col[K_AVBD_MAX_CSR_EDGES];
    (void)avbd_build_csr(vert_count, cons, safe_cons, csr_row, csr_col, K_AVBD_MAX_CSR_EDGES);

    uint32_t color_verts[K_AVBD_MAX_VERTS];
    uint32_t color_start[K_AVBD_MAX_COLORS];
    uint32_t color_count[K_AVBD_MAX_COLORS];
    uint32_t num_colors = avbd_color_graph(verts, vert_count, cons, safe_cons,
                                           csr_row, csr_col,
                                           color_verts, color_start, color_count);

    // 3. Primal-Dual Augmented Vertex Block Descent sweeps
    float max_viol = 0.0f;
    for (uint32_t iter = 0u; iter < safe_iters; ++iter) {
        for (uint32_t col = 0u; col < num_colors; ++col) {
            const uint32_t start = color_start[col];
            const uint32_t cnt   = color_count[col];
            for (uint32_t lane = 0u; lane < cnt; ++lane) {
                const uint32_t vid = color_verts[start + lane];
                AvbdVertex *v      = &verts[vid];
                const float alpha  = 1.0f / (v->inv_mass * dt2 + 1.0e-20f);
                float h_diag[3]    = { alpha, alpha, alpha };
                float h_off[3]     = { 0.0f, 0.0f, 0.0f };
                float grad[3]      = {
                    alpha * (v->pos[0] - v->inert_y[0]),
                    alpha * (v->pos[1] - v->inert_y[1]),
                    alpha * (v->pos[2] - v->inert_y[2]),
                };

                const uint32_t e_beg = csr_row[vid];
                const uint32_t e_end = csr_row[vid + 1u];
                for (uint32_t e = e_beg; e < e_end; ++e) {
                    avbd_accum_constraint_for_vert(vid, verts, &cons[csr_col[e]], h_diag, h_off, grad);
                }

                const float rhs[3] = { -grad[0], -grad[1], -grad[2] };
                float dx[3]        = { 0.0f, 0.0f, 0.0f };
                avbd_solve_sym3x3(h_diag, h_off, rhs, dx);
                v->pos[0] += dx[0];
                v->pos[1] += dx[1];
                v->pos[2] += dx[2];
            }
        }
        max_viol = avbd_dual_update_all(verts, vert_count, cons, safe_cons);
    }

    // 4. Implicit Euler primal velocity extraction + resting-gated velocity-level restitution
    (void)inv_dt2;
    for (uint32_t i = 0u; i < vert_count; ++i) {
        if (verts[i].inv_mass > 0.0f) {
            verts[i].vel[0] = (verts[i].pos[0] - verts[i].prev_pos[0]) * inv_dt;
            verts[i].vel[1] = (verts[i].pos[1] - verts[i].prev_pos[1]) * inv_dt;
            verts[i].vel[2] = (verts[i].pos[2] - verts[i].prev_pos[2]) * inv_dt;
        }
    }

    const float grav_mag = sqrtf(gx * gx + gy * gy + gz * gz);
    const float v_thresh = sqrtf(2.0f * fmaxf(grav_mag, 1.0f) * 0.04f) + 0.15f;
    for (uint32_t c = 0u; c < safe_cons; ++c) {
        const AvbdConstraint *con = &cons[c];
        if (!(con->lambda[0] < -1.0e-4f)) {
            continue;
        }
        if (con->kind == AVBD_CON_CONTACT_PLANE && con->vert_a < vert_count) {
            AvbdVertex *va = &verts[con->vert_a];
            const float e  = clamp_f32(va->restitution, 0.0f, 0.98f);
            if (!(va->inv_mass > 0.0f) || !(e > 1.0e-3f)) {
                continue;
            }
            const float nx = con->normal_or_target[0];
            const float ny = con->normal_or_target[1];
            const float nz = con->normal_or_target[2];
            const float vpre_x = (va->inert_y[0] - va->prev_pos[0] - dt2 * gx) * inv_dt;
            const float vpre_y = (va->inert_y[1] - va->prev_pos[1] - dt2 * gy) * inv_dt;
            const float vpre_z = (va->inert_y[2] - va->prev_pos[2] - dt2 * gz) * inv_dt;
            const float vn_in  = vpre_x * nx + vpre_y * ny + vpre_z * nz;
            if (vn_in < -v_thresh) {
                const float vn_cur = va->vel[0] * nx + va->vel[1] * ny + va->vel[2] * nz;
                const float dv     = fmaxf(0.0f, -e * vn_in - vn_cur);
                va->vel[0] += dv * nx;
                va->vel[1] += dv * ny;
                va->vel[2] += dv * nz;
            }
        } else if (con->kind == AVBD_CON_CONTACT_PAIR &&
                   con->vert_a < vert_count && con->vert_b < vert_count) {
            AvbdVertex *va = &verts[con->vert_a];
            AvbdVertex *vb = &verts[con->vert_b];
            const float im_sum = va->inv_mass + vb->inv_mass;
            const float e      = clamp_f32(fmaxf(va->restitution, vb->restitution), 0.0f, 0.98f);
            if (!(im_sum > 0.0f) || !(e > 1.0e-3f)) {
                continue;
            }
            const float nx = con->normal_or_target[0];
            const float ny = con->normal_or_target[1];
            const float nz = con->normal_or_target[2];
            const float vpa_x = (va->inert_y[0] - va->prev_pos[0] - dt2 * gx) * inv_dt;
            const float vpa_y = (va->inert_y[1] - va->prev_pos[1] - dt2 * gy) * inv_dt;
            const float vpa_z = (va->inert_y[2] - va->prev_pos[2] - dt2 * gz) * inv_dt;
            const float vpb_x = (vb->inert_y[0] - vb->prev_pos[0] - dt2 * gx) * inv_dt;
            const float vpb_y = (vb->inert_y[1] - vb->prev_pos[1] - dt2 * gy) * inv_dt;
            const float vpb_z = (vb->inert_y[2] - vb->prev_pos[2] - dt2 * gz) * inv_dt;
            const float vn_in = (vpb_x - vpa_x) * nx + (vpb_y - vpa_y) * ny + (vpb_z - vpa_z) * nz;
            if (vn_in < -v_thresh) {
                const float vn_cur = (vb->vel[0] - va->vel[0]) * nx +
                                     (vb->vel[1] - va->vel[1]) * ny +
                                     (vb->vel[2] - va->vel[2]) * nz;
                const float j = fmaxf(0.0f, -e * vn_in - vn_cur) / im_sum;
                va->vel[0] -= j * va->inv_mass * nx;
                va->vel[1] -= j * va->inv_mass * ny;
                va->vel[2] -= j * va->inv_mass * nz;
                vb->vel[0] += j * vb->inv_mass * nx;
                vb->vel[1] += j * vb->inv_mass * ny;
                vb->vel[2] += j * vb->inv_mass * nz;
            }
        }
    }
    return max_viol;
}

static void push_grid_spring(AvbdConstraint *cons,
                             uint32_t       *io_count,
                             uint32_t        cap,
                             uint32_t        va,
                             uint32_t        vb,
                             float           rest,
                             float           stiff) {
    if (*io_count >= cap) {
        return;
    }
    cons[(*io_count)++] = (AvbdConstraint){
        .kind           = AVBD_CON_SPRING_3D,
        .vert_a         = va,
        .vert_b         = vb,
        .hash_key       = avbd_hash_u32(AVBD_CON_SPRING_3D, va, vb),
        .rest_or_offset = rest,
        .stiffness_min  = stiff,
        .stiffness_max  = stiff, // Elastic physical compliance (finite Hookean stiffness)
        .penalty_k      = stiff,
        .beta_ramp      = 1.0f,
    };
}

static void push_self_contact_pair(AvbdConstraint *cons,
                                   uint32_t       *io_count,
                                   uint32_t        cap,
                                   uint32_t        va,
                                   uint32_t        vb,
                                   float           nx,
                                   float           ny,
                                   float           min_sep,
                                   float           k_min) {
    if (*io_count >= cap) {
        return;
    }
    cons[(*io_count)++] = (AvbdConstraint){
        .kind             = AVBD_CON_CONTACT_PAIR,
        .vert_a           = va,
        .vert_b           = vb,
        .hash_key         = avbd_hash_u32(AVBD_CON_CONTACT_PAIR, va, vb),
        .normal_or_target = { nx, ny, 0.0f },
        .rest_or_offset   = min_sep,
        .stiffness_min    = k_min,
        .stiffness_max    = 1.0e8f,
        .penalty_k        = k_min,
        .beta_ramp        = 4.0f,
    };
}

void avbd_prepare_soft_grid_2d(const float    *in_x,
                               const float    *in_y,
                               const float    *in_vx,
                               const float    *in_vy,
                               uint32_t        cols,
                               uint32_t        rows,
                               float           spacing,
                               float           spring_stiff,
                               AvbdVertex     *out_verts,
                               uint32_t       *out_vert_count,
                               AvbdConstraint *out_cons,
                               uint32_t       *out_con_count) {
    if (out_vert_count != nullptr) *out_vert_count = 0u;
    if (out_con_count != nullptr)  *out_con_count  = 0u;

    const uint32_t count = cols * rows;
    if (in_x == nullptr || in_y == nullptr || in_vx == nullptr || in_vy == nullptr ||
        out_verts == nullptr || out_cons == nullptr ||
        cols < 2u || rows < 2u || count > K_AVBD_MAX_VERTS) {
        return;
    }

    memset(out_verts, 0, (size_t)count * sizeof(AvbdVertex));
    for (uint32_t k = 0u; k < count; ++k) {
        out_verts[k].pos[0]   = in_x[k];
        out_verts[k].pos[1]   = in_y[k];
        out_verts[k].pos[2]   = 0.0f;
        out_verts[k].vel[0]   = in_vx[k];
        out_verts[k].vel[1]   = in_vy[k];
        out_verts[k].vel[2]   = 0.0f;
        out_verts[k].inv_mass = 1.0f;
    }

    const float k_base  = fmaxf(spring_stiff, 4.0f) * 24.0f;
    const float k_shear = k_base * 0.90f;
    const float k_bend  = k_base * 0.55f;
    const float diag    = spacing * 1.41421356237f;
    uint32_t    con_cnt = 0u;

    // 1. Structural horizontal & vertical Hookean springs
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t c = 0u; c + 1u < cols; ++c) {
            uint32_t a = r * cols + c;
            push_grid_spring(out_cons, &con_cnt, K_AVBD_MAX_CONS, a, a + 1u, spacing, k_base);
        }
    }
    for (uint32_t r = 0u; r + 1u < rows; ++r) {
        for (uint32_t c = 0u; c < cols; ++c) {
            uint32_t a = r * cols + c;
            push_grid_spring(out_cons, &con_cnt, K_AVBD_MAX_CONS, a, a + cols, spacing, k_base);
        }
    }
    // 2. Diagonal shear springs (eliminates 2D quad shear zero-energy modes)
    for (uint32_t r = 0u; r + 1u < rows; ++r) {
        for (uint32_t c = 0u; c + 1u < cols; ++c) {
            uint32_t a = r * cols + c;
            push_grid_spring(out_cons, &con_cnt, K_AVBD_MAX_CONS, a, a + cols + 1u, diag, k_shear);
            push_grid_spring(out_cons, &con_cnt, K_AVBD_MAX_CONS, a + 1u, a + cols, diag, k_shear);
        }
    }
    // 3. 2-hop flexion / bending springs (prevents grid inversion under high-speed impact)
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t c = 0u; c + 2u < cols; ++c) {
            uint32_t a = r * cols + c;
            push_grid_spring(out_cons, &con_cnt, K_AVBD_MAX_CONS, a, a + 2u, spacing * 2.0f, k_bend);
        }
    }
    for (uint32_t r = 0u; r + 2u < rows; ++r) {
        for (uint32_t c = 0u; c < cols; ++c) {
            uint32_t a = r * cols + c;
            push_grid_spring(out_cons, &con_cnt, K_AVBD_MAX_CONS, a, a + 2u * cols, spacing * 2.0f, k_bend);
        }
    }
    // 4. O(1) Spatial-Hash Broadphase for unilateral self-collision at predicted positions (anti-tunneling!)
    const float    min_sep     = spacing * 0.48f;
    const float    min_sep_sq  = min_sep * min_sep;
    const uint32_t safe_con_hi = K_AVBD_MAX_CONS - 32u;
    if (spacing > 1.0e-3f) {
        enum : uint32_t { k_sh_buckets = 256u, k_sh_mask = 255u };
        int16_t head[k_sh_buckets];
        int16_t next[K_AVBD_MAX_VERTS];
        float   pred_x[K_AVBD_MAX_VERTS];
        float   pred_y[K_AVBD_MAX_VERTS];
        int32_t cell_x[K_AVBD_MAX_VERTS];
        int32_t cell_y[K_AVBD_MAX_VERTS];
        for (uint32_t b = 0u; b < k_sh_buckets; ++b) {
            head[b] = -1;
        }
        const float inv_cell = 1.0f / fmaxf(spacing * 0.75f, 1.0e-3f);
        const float dt_pred  = 1.0f / 60.0f;
        for (uint32_t i = 0u; i < count; ++i) {
            pred_x[i] = in_x[i] + in_vx[i] * dt_pred;
            pred_y[i] = in_y[i] + in_vy[i] * dt_pred;
            cell_x[i] = (int32_t)floorf(pred_x[i] * inv_cell);
            cell_y[i] = (int32_t)floorf(pred_y[i] * inv_cell);
            uint32_t h = (((uint32_t)cell_x[i] * 73856093u) ^ ((uint32_t)cell_y[i] * 19349663u)) & k_sh_mask;
            next[i] = head[h];
            head[h] = (int16_t)i;
        }

        for (uint32_t a = 0u; a < count && con_cnt < safe_con_hi; ++a) {
            uint32_t ra = a / cols, ca = a % cols;
            for (int32_t oy = -1; oy <= 1 && con_cnt < safe_con_hi; ++oy) {
                for (int32_t ox = -1; ox <= 1 && con_cnt < safe_con_hi; ++ox) {
                    int32_t  cx = cell_x[a] + ox;
                    int32_t  cy = cell_y[a] + oy;
                    uint32_t h  = (((uint32_t)cx * 73856093u) ^ ((uint32_t)cy * 19349663u)) & k_sh_mask;
                    for (int16_t bi = head[h]; bi >= 0 && con_cnt < safe_con_hi; bi = next[bi]) {
                        uint32_t b = (uint32_t)bi;
                        if (b <= a || cell_x[b] != cx || cell_y[b] != cy) {
                            continue;
                        }
                        float dx = pred_x[b] - pred_x[a];
                        float dy = pred_y[b] - pred_y[a];
                        float d2 = dx * dx + dy * dy;
                        if (d2 >= min_sep_sq) {
                            float dx0 = in_x[b] - in_x[a];
                            float dy0 = in_y[b] - in_y[a];
                            float d20 = dx0 * dx0 + dy0 * dy0;
                            if (d20 >= min_sep_sq) {
                                continue;
                            }
                            dx = dx0;
                            dy = dy0;
                            d2 = d20;
                        }
                        float nx, ny;
                        if (d2 > 1.0e-6f) {
                            float inv_d = 1.0f / sqrtf(d2);
                            nx = dx * inv_d;
                            ny = dy * inv_d;
                        } else {
                            uint32_t rb = b / cols, cb = b % cols;
                            float rx = (float)((int32_t)cb - (int32_t)ca);
                            float ry = (float)((int32_t)rb - (int32_t)ra);
                            float rl = hypotf(rx, ry);
                            nx = rl > 1.0e-4f ? (rx / rl) : 1.0f;
                            ny = rl > 1.0e-4f ? (ry / rl) : 0.0f;
                        }
                        push_self_contact_pair(out_cons, &con_cnt, safe_con_hi,
                                               a, b, nx, ny, min_sep, k_base * 6.0f);
                    }
                }
            }
        }
    }

    if (out_vert_count != nullptr) *out_vert_count = count;
    if (out_con_count != nullptr)  *out_con_count  = con_cnt;
}

void avbd_step_soft_grid_2d(float          *io_x,
                            float          *io_y,
                            float          *io_vx,
                            float          *io_vy,
                            uint32_t        cols,
                            uint32_t        rows,
                            float           spacing,
                            float           spring_stiff,
                            float           damp_rate,
                            float           gx,
                            float           gy,
                            float           dt,
                            uint32_t        iterations,
                            AvbdVertex     *opt_gpu_verts,
                            uint32_t       *opt_vert_count,
                            AvbdConstraint *opt_gpu_cons,
                            uint32_t       *opt_con_count) {
    const uint32_t count = cols * rows;
    if (io_x == nullptr || io_y == nullptr || io_vx == nullptr || io_vy == nullptr ||
        cols < 2u || rows < 2u || count > K_AVBD_MAX_VERTS || !(dt > 0.0f)) {
        if (opt_vert_count != nullptr) *opt_vert_count = 0u;
        if (opt_con_count != nullptr)  *opt_con_count  = 0u;
        return;
    }

    AvbdVertex     verts[K_AVBD_MAX_VERTS];
    AvbdConstraint cons[K_AVBD_MAX_CONS];
    uint32_t       vert_cnt = 0u;
    uint32_t       con_cnt  = 0u;
    avbd_prepare_soft_grid_2d(io_x, io_y, io_vx, io_vy,
                              cols, rows, spacing, spring_stiff,
                              verts, &vert_cnt, cons, &con_cnt);
    if (vert_cnt == 0u) {
        return;
    }

    if (opt_gpu_verts != nullptr && opt_vert_count != nullptr &&
        opt_gpu_cons != nullptr && opt_con_count != nullptr) {
        memcpy(opt_gpu_verts, verts, (size_t)vert_cnt * sizeof(AvbdVertex));
        memcpy(opt_gpu_cons, cons, (size_t)con_cnt * sizeof(AvbdConstraint));
        *opt_vert_count = vert_cnt;
        *opt_con_count  = con_cnt;
    }

    const float grav[3] = { gx, gy, 0.0f };
    (void)avbd_solve_step(verts, vert_cnt, cons, con_cnt, dt, grav, iterations);

    const float keep = expf(-fmaxf(damp_rate, 0.1f) * dt);
    for (uint32_t k = 0u; k < vert_cnt; ++k) {
        if (isfinite(verts[k].pos[0]) && isfinite(verts[k].pos[1])) {
            io_x[k]  = verts[k].pos[0];
            io_y[k]  = verts[k].pos[1];
            io_vx[k] = verts[k].vel[0] * keep;
            io_vy[k] = verts[k].vel[1] * keep;
        }
    }
}

uint32_t avbd_build_heterogeneous_soft_3d(const AvbdTissueNodeDesc *nodes,
                                          uint32_t                  node_count,
                                          const AvbdTissueEdgeDesc *edges,
                                          uint32_t                  edge_count,
                                          bool                      enable_floor,
                                          float                     floor_z,
                                          AvbdVertex               *out_verts,
                                          AvbdConstraint           *out_cons,
                                          uint32_t                  con_cap) {
    if (nodes == nullptr || out_verts == nullptr || out_cons == nullptr ||
        node_count == 0u || node_count > K_AVBD_MAX_VERTS) {
        return 0u;
    }
    const uint32_t max_c = con_cap < K_AVBD_MAX_CONS ? con_cap : K_AVBD_MAX_CONS;
    memset(out_verts, 0, (size_t)node_count * sizeof(AvbdVertex));

    uint32_t con_n = 0u;

    // 1. Populate primal vertices: rigid bone anchors (inv_mass = 0) & dynamic heterogeneous tissue nodes
    for (uint32_t i = 0u; i < node_count; ++i) {
        const AvbdTissueNodeDesc *d = &nodes[i];
        AvbdVertex *v = &out_verts[i];
        if (d->mass > 0.0f) {
            v->pos[0]   = d->pos[0];
            v->pos[1]   = d->pos[1];
            v->pos[2]   = d->pos[2];
            v->vel[0]   = d->vel[0];
            v->vel[1]   = d->vel[1];
            v->vel[2]   = d->vel[2];
            v->inv_mass = 1.0f / d->mass;
        } else {
            // Rigid kinematic bone tracks its exact skeletal target with zero compliance
            v->pos[0]   = d->anchor_target[0];
            v->pos[1]   = d->anchor_target[1];
            v->pos[2]   = d->anchor_target[2];
            v->inv_mass = 0.0f;
        }
    }

    // 2. Per-region Hookean skeletal tether anchors + unilateral bone-core penetration barriers + floor
    for (uint32_t i = 0u; i < node_count; ++i) {
        const AvbdTissueNodeDesc *d = &nodes[i];
        if (!(d->mass > 0.0f)) {
            continue;
        }
        if (d->anchor_stiff > 0.0f && con_n < max_c) {
            const bool  hard_ligament = (d->compliance <= 0.05f);
            const float k_min = d->anchor_stiff;
            const float k_max = hard_ligament ? 1.0e6f : k_min;
            out_cons[con_n++] = (AvbdConstraint){
                .kind             = AVBD_CON_ANCHOR_3D,
                .vert_a           = i,
                .vert_b           = UINT32_MAX,
                .hash_key         = avbd_hash_u32(AVBD_CON_ANCHOR_3D, i, 0u),
                .normal_or_target = { d->anchor_target[0], d->anchor_target[1], d->anchor_target[2] },
                .stiffness_min    = k_min,
                .stiffness_max    = k_max,
                .penalty_k        = k_min,
                .beta_ramp        = hard_ligament ? 4.0f : 1.0f,
                .compliance_pad   = clamp_f32(d->compliance, 0.0f, 1.0f),
            };
        }

        // Unilateral bone-core barrier: tissue squishes against the rigid skeleton without passing through it
        if (d->bone_anchor_idx < node_count && d->bone_anchor_idx != i &&
            d->min_bone_clearance > 1.0e-3f && con_n < max_c) {
            const float *bp = out_verts[d->bone_anchor_idx].pos;
            float rx = d->pos[0] - bp[0];
            float ry = d->pos[1] - bp[1];
            float rz = d->pos[2] - bp[2];
            float r2 = rx * rx + ry * ry + rz * rz;
            if (r2 < 1.0e-4f) {
                rx = d->anchor_target[0] - bp[0];
                ry = d->anchor_target[1] - bp[1];
                rz = d->anchor_target[2] - bp[2];
                r2 = rx * rx + ry * ry + rz * rz;
            }
            if (r2 > 1.0e-4f) {
                const float inv_r = 1.0f / sqrtf(r2);
                const float k_bar = fmaxf(d->anchor_stiff * 10.0f, 2400.0f);
                out_cons[con_n++] = (AvbdConstraint){
                    .kind             = AVBD_CON_CONTACT_PAIR,
                    .vert_a           = d->bone_anchor_idx,
                    .vert_b           = i,
                    .hash_key         = avbd_hash_u32(AVBD_CON_CONTACT_PAIR, d->bone_anchor_idx, i),
                    .normal_or_target = { rx * inv_r, ry * inv_r, rz * inv_r },
                    .rest_or_offset   = d->min_bone_clearance,
                    .stiffness_min    = k_bar,
                    .stiffness_max    = 1.0e6f,
                    .penalty_k        = k_bar,
                    .beta_ramp        = 4.0f,
                };
            }
        }

        if (enable_floor && con_n < max_c) {
            out_cons[con_n++] = (AvbdConstraint){
                .kind             = AVBD_CON_CONTACT_PLANE,
                .vert_a           = i,
                .vert_b           = UINT32_MAX,
                .hash_key         = avbd_hash_u32(AVBD_CON_CONTACT_PLANE, i, 0u),
                .normal_or_target = { 0.0f, 0.0f, 1.0f },
                .rest_or_offset   = floor_z,
                .stiffness_min    = 2500.0f,
                .stiffness_max    = 1.0e6f,
                .penalty_k        = 2500.0f,
                .beta_ramp        = 4.0f,
            };
        }
    }

    // 3. Coupled neighboring tissue Hookean springs (wave propagation + lateral Poisson bulge)
    if (edges != nullptr) {
        for (uint32_t e = 0u; e < edge_count && con_n < max_c; ++e) {
            const AvbdTissueEdgeDesc *ed = &edges[e];
            if (ed->vert_a >= node_count || ed->vert_b >= node_count ||
                ed->vert_a == ed->vert_b || !(ed->stiff > 0.0f) || !(ed->rest_len > 1.0e-4f)) {
                continue;
            }
            // Skip redundant bone-to-bone springs where both endpoints are kinematic
            if (!(nodes[ed->vert_a].mass > 0.0f) && !(nodes[ed->vert_b].mass > 0.0f)) {
                continue;
            }
            push_grid_spring(out_cons, &con_n, max_c, ed->vert_a, ed->vert_b, ed->rest_len, ed->stiff);
        }
    }

    return con_n;
}

bool physics_self_check(void) {
    // 1. Verify LDL^T 3x3 solver at extreme stiffness k = 1e18 (where Cramer det = 1e54 overflows fp32!)
    const float k_huge    = 1.0e18f;
    const float h_diag[3] = { 2.0f * k_huge, 3.0f * k_huge, 4.0f * k_huge };
    const float h_off[3]  = { 0.5f * k_huge, 0.25f * k_huge, 0.5f * k_huge };
    const float x_ref[3]  = { 1.25f, -2.50f, 0.75f };
    const float rhs[3]    = {
        h_diag[0] * x_ref[0] + h_off[0]  * x_ref[1] + h_off[1]  * x_ref[2],
        h_off[0]  * x_ref[0] + h_diag[1] * x_ref[1] + h_off[2]  * x_ref[2],
        h_off[1]  * x_ref[0] + h_off[2]  * x_ref[1] + h_diag[2] * x_ref[2],
    };
    float dx[3] = {0};
    avbd_solve_sym3x3(h_diag, h_off, rhs, dx);
    if (fabsf(dx[0] - x_ref[0]) > 1.0e-4f ||
        fabsf(dx[1] - x_ref[1]) > 1.0e-4f ||
        fabsf(dx[2] - x_ref[2]) > 1.0e-4f) {
        return false;
    }

    // 2. Verify 1000:1 high-mass-ratio stack + warm-start cache roundtrip
    AvbdWarmCache warm;
    avbd_warm_cache_reset(&warm);
    AvbdVertex stack[2] = {
        { .pos = { 0.0f, 0.0f, 0.5f }, .inv_mass = 1.0f },     // Light 1 kg block on bottom
        { .pos = { 0.0f, 0.0f, 1.4f }, .inv_mass = 0.001f },   // Heavy 1000 kg block on top
    };
    AvbdConstraint stack_cons[2] = {
        {
            .kind              = AVBD_CON_CONTACT_PLANE,
            .vert_a            = 0u,
            .vert_b            = UINT32_MAX,
            .hash_key          = 101u,
            .normal_or_target  = { 0.0f, 0.0f, 1.0f },
            .rest_or_offset    = 0.5f,
            .stiffness_min     = 1.0e5f,
            .stiffness_max     = 1.0e9f,
            .penalty_k         = 1.0e5f,
            .beta_ramp         = 8.0f,
        },
        {
            .kind              = AVBD_CON_CONTACT_PAIR,
            .vert_a            = 0u,
            .vert_b            = 1u,
            .hash_key          = 102u,
            .normal_or_target  = { 0.0f, 0.0f, 1.0f },
            .rest_or_offset    = 1.0f,
            .stiffness_min     = 1.0e5f,
            .stiffness_max     = 1.0e9f,
            .penalty_k         = 1.0e5f,
            .beta_ramp         = 8.0f,
        },
    };
    const float g_earth[3] = { 0.0f, 0.0f, -9.81f };
    for (uint32_t step = 0u; step < 8u; ++step) {
        avbd_warm_apply(&warm, stack_cons, 2u, 0.85f);
        (void)avbd_solve_step(stack, 2u, stack_cons, 2u, 0.008f, g_earth, 8u);
        avbd_warm_store(&warm, stack_cons, 2u);
    }
    if (stack[0].pos[2] < 0.495f || (stack[1].pos[2] - stack[0].pos[2]) < 0.990f) {
        return false;
    }

    // 3. Verify 3D anchor pin convergence
    AvbdVertex pin_v = { .pos = { 4.0f, -3.0f, 2.0f }, .inv_mass = 1.0f };
    AvbdConstraint pin_c = {
        .kind             = AVBD_CON_ANCHOR_3D,
        .vert_a           = 0u,
        .vert_b           = UINT32_MAX,
        .hash_key         = 201u,
        .normal_or_target = { 0.0f, 0.0f, 0.0f },
        .stiffness_min    = 1.0e6f,
        .stiffness_max    = 1.0e9f,
        .penalty_k        = 1.0e6f,
        .beta_ramp        = 4.0f,
    };
    float viol = avbd_solve_step(&pin_v, 1u, &pin_c, 1u, 0.01f, g_earth, 4u);
    return viol < 0.01f && fabsf(pin_v.pos[0]) < 0.01f;
}
