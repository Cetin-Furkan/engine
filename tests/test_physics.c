#include "physics/physics.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    // 1. Built-in self-check: 1e18 LDL^T conditioning, 1000:1 mass-ratio stack, 3D anchor pin
    if (!physics_self_check()) {
        fprintf(stderr, "FAIL: physics_self_check failed\n");
        return 1;
    }

    // 2. CSR incidence + greedy conflict graph coloring on an 8x8 structural+shear+bend grid
    enum {
        k_cols = 8,
        k_rows = 8,
        k_vcap = k_cols * k_rows,
        k_ccap = 512,
    };
    AvbdVertex     grid_v[k_vcap];
    AvbdConstraint grid_c[k_ccap];
    uint32_t       con_n = 0u;
    memset(grid_v, 0, sizeof grid_v);
    memset(grid_c, 0, sizeof grid_c);

    for (uint32_t r = 0u; r < k_rows; ++r) {
        for (uint32_t c = 0u; c < k_cols; ++c) {
            uint32_t idx         = r * k_cols + c;
            grid_v[idx].pos[0]   = (float)c * 0.5f;
            grid_v[idx].pos[1]   = (float)r * 0.5f;
            grid_v[idx].pos[2]   = 0.0f;
            grid_v[idx].inv_mass = (r == 0u && (c == 0u || c == k_cols - 1u)) ? 0.0f : 1.0f;
        }
    }

    for (uint32_t r = 0u; r < k_rows; ++r) {
        for (uint32_t c = 0u; ++c <= k_cols;) {
            uint32_t col = c - 1u;
            uint32_t i   = r * k_cols + col;
            if (col + 1u < k_cols) {
                grid_c[con_n++] = (AvbdConstraint){
                    .kind = AVBD_CON_SPRING_3D, .vert_a = i, .vert_b = i + 1u,
                    .rest_or_offset = 0.5f, .stiffness_min = 400.0f, .stiffness_max = 1.0e6f, .penalty_k = 400.0f
                };
            }
            if (r + 1u < k_rows) {
                grid_c[con_n++] = (AvbdConstraint){
                    .kind = AVBD_CON_SPRING_3D, .vert_a = i, .vert_b = i + k_cols,
                    .rest_or_offset = 0.5f, .stiffness_min = 400.0f, .stiffness_max = 1.0e6f, .penalty_k = 400.0f
                };
            }
            if (col + 1u < k_cols && r + 1u < k_rows) {
                grid_c[con_n++] = (AvbdConstraint){
                    .kind = AVBD_CON_SPRING_3D, .vert_a = i, .vert_b = i + k_cols + 1u,
                    .rest_or_offset = 0.70710678f, .stiffness_min = 250.0f, .stiffness_max = 1.0e6f, .penalty_k = 250.0f
                };
                grid_c[con_n++] = (AvbdConstraint){
                    .kind = AVBD_CON_SPRING_3D, .vert_a = i + 1u, .vert_b = i + k_cols,
                    .rest_or_offset = 0.70710678f, .stiffness_min = 250.0f, .stiffness_max = 1.0e6f, .penalty_k = 250.0f
                };
            }
            if (col + 2u < k_cols) {
                grid_c[con_n++] = (AvbdConstraint){
                    .kind = AVBD_CON_SPRING_3D, .vert_a = i, .vert_b = i + 2u,
                    .rest_or_offset = 1.0f, .stiffness_min = 120.0f, .stiffness_max = 1.0e6f, .penalty_k = 120.0f
                };
            }
            if (r + 2u < k_rows) {
                grid_c[con_n++] = (AvbdConstraint){
                    .kind = AVBD_CON_SPRING_3D, .vert_a = i, .vert_b = i + 2u * k_cols,
                    .rest_or_offset = 1.0f, .stiffness_min = 120.0f, .stiffness_max = 1.0e6f, .penalty_k = 120.0f
                };
            }
        }
    }

    uint32_t csr_row[k_vcap + 1];
    uint32_t csr_col[K_AVBD_MAX_CSR_EDGES];
    uint32_t nnz = avbd_build_csr(k_vcap, grid_c, con_n, csr_row, csr_col, K_AVBD_MAX_CSR_EDGES);
    if (nnz != con_n * 2u) {
        fprintf(stderr, "FAIL: CSR incidence count mismatch (%u vs %u)\n", nnz, con_n * 2u);
        return 1;
    }

    uint32_t color_verts[k_vcap];
    uint32_t color_start[K_AVBD_MAX_COLORS];
    uint32_t color_count[K_AVBD_MAX_COLORS];
    uint32_t num_colors = avbd_color_graph(grid_v, k_vcap, grid_c, con_n,
                                           csr_row, csr_col,
                                           color_verts, color_start, color_count);
    if (num_colors == 0u || num_colors > K_AVBD_MAX_COLORS) {
        fprintf(stderr, "FAIL: invalid graph color count %u\n", num_colors);
        return 1;
    }

    uint32_t color_of[k_vcap];
    uint8_t  seen[k_vcap] = {0};
    uint32_t total_colored = 0u;
    for (uint32_t c = 0u; c < num_colors; ++c) {
        for (uint32_t k = 0u; k < color_count[c]; ++k) {
            uint32_t v = color_verts[color_start[c] + k];
            if (v >= k_vcap || seen[v] != 0u || grid_v[v].inv_mass <= 0.0f) {
                fprintf(stderr, "FAIL: graph coloring vertex bijection broken at v=%u\n", v);
                return 1;
            }
            seen[v]     = 1u;
            color_of[v] = c;
            total_colored++;
        }
    }
    if (total_colored != (uint32_t)(k_vcap - 2)) {
        fprintf(stderr, "FAIL: colored %u / %u dynamic vertices\n", total_colored, (uint32_t)(k_vcap - 2));
        return 1;
    }

    for (uint32_t ci = 0u; ci < con_n; ++ci) {
        uint32_t a = grid_c[ci].vert_a;
        uint32_t b = grid_c[ci].vert_b;
        if (grid_v[a].inv_mass > 0.0f && grid_v[b].inv_mass > 0.0f && color_of[a] == color_of[b]) {
            fprintf(stderr, "FAIL: monochromatic conflict edge (%u, %u) in color %u\n",
                    a, b, color_of[a]);
            return 1;
        }
    }

    // 3. Rockafellar-Wets unilateral contact release + AvbdWarmCache persistence check
    AvbdWarmCache warm;
    avbd_warm_cache_reset(&warm);
    AvbdVertex uv = {
        .pos = {0.0f, 0.0f, 0.35f},
        .vel = {0.0f, 0.0f, -2.0f},
        .inv_mass = 0.1f,
        .radius = 0.5f,
    };
    AvbdConstraint uc = {
        .kind             = AVBD_CON_CONTACT_PLANE,
        .vert_a           = 0u,
        .vert_b           = UINT32_MAX,
        .hash_key         = 0xCAFE1234u,
        .normal_or_target = {0.0f, 0.0f, 1.0f},
        .rest_or_offset   = 0.5f,
        .stiffness_min    = 1.0e3f,
        .stiffness_max    = 1.0e8f,
        .penalty_k        = 5.0e4f,
        .beta_ramp        = 4.0f,
    };
    const float grav_down[3] = {0.0f, 0.0f, -9.81f};
    float cold_res = avbd_solve_step(&uv, 1u, &uc, 1u, 1.0f / 60.0f, grav_down, 4u);
    avbd_warm_store(&warm, &uc, 1u);
    if (uc.lambda[0] >= 0.0f || uv.pos[2] < 0.495f || !isfinite(cold_res)) {
        fprintf(stderr, "FAIL: unilateral contact failed to resolve penetration (z=%.4f, lambda=%.4f)\n",
                (double)uv.pos[2], (double)uc.lambda[0]);
        return 1;
    }

    // Apply upward impulse: unilateral Rockafellar-Wets contact MUST release cleanly to 0
    uv.vel[2]    = 6.0f;
    uc.lambda[0] = 0.0f;
    avbd_warm_apply(&warm, &uc, 1u, 0.90f);
    const float grav_zero[3] = {0.0f, 0.0f, 0.0f};
    (void)avbd_solve_step(&uv, 1u, &uc, 1u, 1.0f / 60.0f, grav_zero, 4u);
    if (uv.pos[2] <= 0.55f || uc.lambda[0] != 0.0f) {
        fprintf(stderr, "FAIL: unilateral Rockafellar-Wets contact stuck on separation (z=%.4f, lambda=%.4f)\n",
                (double)uv.pos[2], (double)uc.lambda[0]);
        return 1;
    }

    // 4. 2D deformable soft-body mass-spring patch stability & GPU export
    enum { s_cols = 6, s_rows = 4, s_n = s_cols * s_rows };
    float sx[s_n], sy[s_n], svx[s_n], svy[s_n];
    for (uint32_t r = 0u; r < s_rows; ++r) {
        for (uint32_t c = 0u; c < s_cols; ++c) {
            uint32_t i = r * s_cols + c;
            sx[i]  = (float)c * 24.0f;
            sy[i]  = (float)r * 24.0f;
            svx[i] = 0.0f;
            svy[i] = 0.0f;
        }
    }
    AvbdVertex     exp_v[K_AVBD_MAX_VERTS];
    AvbdConstraint exp_c[K_AVBD_MAX_CONS];
    uint32_t       exp_vn = 0u, exp_cn = 0u;
    for (uint32_t step = 0u; step < 30u; ++step) {
        avbd_step_soft_grid_2d(sx, sy, svx, svy, s_cols, s_rows, 24.0f,
                               180.0f, 3.0f, 0.0f, 120.0f, 1.0f / 60.0f, 4u,
                               exp_v, &exp_vn, exp_c, &exp_cn);
    }
    if (exp_vn != s_n || exp_cn < 60u || !isfinite(sx[s_n - 1]) || !isfinite(sy[s_n - 1])) {
        fprintf(stderr, "FAIL: soft_grid_2d export/stability failed (vn=%u, cn=%u)\n", exp_vn, exp_cn);
        return 1;
    }

    // 5. Stage 2 Heterogeneous 3D volumetric soft-body: rigid bone vs firm muscle vs soft flesh
    AvbdTissueNodeDesc tissue[3] = {
        { // 0: Rigid bone core
            .pos = { 0.0f, 0.0f, 100.0f }, .anchor_target = { 0.0f, 0.0f, 100.0f },
            .mass = 0.0f, .anchor_stiff = 0.0f, .compliance = 0.0f,
            .bone_anchor_idx = UINT32_MAX, .min_bone_clearance = 0.0f,
        },
        { // 1: Firm muscle (stiff Hookean tether)
            .pos = { -16.0f, -20.0f, 100.0f }, .vel = { 0.0f, 260.0f, 0.0f },
            .anchor_target = { -16.0f, -20.0f, 100.0f },
            .mass = 1.0f, .anchor_stiff = 520.0f, .compliance = 0.40f,
            .bone_anchor_idx = 0u, .min_bone_clearance = 14.0f,
        },
        { // 2: Soft flesh (compliant Hookean tether)
            .pos = { 16.0f, -20.0f, 100.0f }, .vel = { 0.0f, 260.0f, 0.0f },
            .anchor_target = { 16.0f, -20.0f, 100.0f },
            .mass = 1.0f, .anchor_stiff = 55.0f, .compliance = 0.98f,
            .bone_anchor_idx = 0u, .min_bone_clearance = 14.0f,
        },
    };
    AvbdTissueEdgeDesc t_edges[1] = {
        { .vert_a = 1u, .vert_b = 2u, .rest_len = 32.0f, .stiff = 40.0f },
    };
    AvbdVertex     tv[3];
    AvbdConstraint tc[16];
    float peak_muscle = 0.0f;
    float peak_flesh  = 0.0f;
    for (uint32_t step = 0u; step < 16u; ++step) {
        uint32_t tcn = avbd_build_heterogeneous_soft_3d(tissue, 3u, t_edges, 1u, true, 50.0f, tv, tc, 16u);
        if (tcn < 5u) {
            fprintf(stderr, "FAIL: heterogeneous soft 3D built too few constraints (%u)\n", tcn);
            return 1;
        }
        (void)avbd_solve_step(tv, 3u, tc, tcn, 1.0f / 60.0f, grav_zero, 6u);
        for (uint32_t i = 0u; i < 3u; ++i) {
            memcpy(tissue[i].pos, tv[i].pos, sizeof(float) * 3u);
            memcpy(tissue[i].vel, tv[i].vel, sizeof(float) * 3u);
        }
        float dm = fabsf(tissue[1].pos[1] - tissue[1].anchor_target[1]);
        float df = fabsf(tissue[2].pos[1] - tissue[2].anchor_target[1]);
        if (dm > peak_muscle) peak_muscle = dm;
        if (df > peak_flesh)  peak_flesh  = df;
    }
    const float bone_err = fabsf(tissue[0].pos[0]) + fabsf(tissue[0].pos[1]) + fabsf(tissue[0].pos[2] - 100.0f);
    if (bone_err > 1.0e-5f || peak_flesh < peak_muscle * 1.6f || peak_muscle < 0.5f) {
        fprintf(stderr, "FAIL: heterogeneous compliance contrast failed (bone=%.5f, muscle=%.3f, flesh=%.3f)\n",
                (double)bone_err, (double)peak_muscle, (double)peak_flesh);
        return 1;
    }
    // Verify unilateral bone-core clearance barrier stops extreme inward smash from collapsing into bone
    tissue[2].vel[1] = 3500.0f;
    uint32_t bcn = avbd_build_heterogeneous_soft_3d(tissue, 3u, t_edges, 1u, true, 50.0f, tv, tc, 16u);
    (void)avbd_solve_step(tv, 3u, tc, bcn, 1.0f / 60.0f, grav_zero, 8u);
    const float bone_dist = sqrtf(tv[2].pos[0] * tv[2].pos[0] + tv[2].pos[1] * tv[2].pos[1] +
                                  (tv[2].pos[2] - 100.0f) * (tv[2].pos[2] - 100.0f));
    if (bone_dist < 13.5f) {
        fprintf(stderr, "FAIL: unilateral bone clearance barrier penetrated (dist=%.3f < 13.5)\n", (double)bone_dist);
        return 1;
    }

    // 6. v0.4.0 Realism checks: Coulomb stick-slip friction, velocity restitution, & zero-length spring safety
    AvbdVertex fric_v = { .pos = {0.0f, 0.0f, 0.50f}, .vel = {4.0f, 0.0f, -1.0f}, .inv_mass = 1.0f };
    AvbdConstraint fric_c = {
        .kind             = AVBD_CON_CONTACT_PLANE,
        .vert_a           = 0u,
        .vert_b           = UINT32_MAX,
        .hash_key         = 9001u,
        .normal_or_target = {0.0f, 0.0f, 1.0f},
        .rest_or_offset   = 0.5f,
        .stiffness_min    = 2.0e4f,
        .stiffness_max    = 1.0e8f,
        .penalty_k        = 2.0e4f,
        .beta_ramp        = 4.0f,
        .compliance_pad   = 0.65f, // Coulomb mu = 0.65
    };
    for (uint32_t s = 0u; s < 30u; ++s) {
        (void)avbd_solve_step(&fric_v, 1u, &fric_c, 1u, 1.0f / 60.0f, grav_down, 6u);
    }
    if (!isfinite(fric_v.vel[0]) || fabsf(fric_v.vel[0]) >= 3.2f) {
        fprintf(stderr, "FAIL: Coulomb friction did not decelerate sliding body (vx=%.3f)\n", (double)fric_v.vel[0]);
        return 1;
    }

    AvbdVertex bounce_v = {
        .pos = {0.0f, 0.0f, 0.52f}, .vel = {0.0f, 0.0f, -6.0f},
        .inv_mass = 1.0f, .restitution = 0.75f,
    };
    AvbdConstraint bounce_c = {
        .kind             = AVBD_CON_CONTACT_PLANE,
        .vert_a           = 0u,
        .vert_b           = UINT32_MAX,
        .hash_key         = 9002u,
        .normal_or_target = {0.0f, 0.0f, 1.0f},
        .rest_or_offset   = 0.5f,
        .stiffness_min    = 5.0e4f,
        .stiffness_max    = 1.0e8f,
        .penalty_k        = 5.0e4f,
        .beta_ramp        = 4.0f,
    };
    (void)avbd_solve_step(&bounce_v, 1u, &bounce_c, 1u, 1.0f / 60.0f, grav_down, 6u);
    if (!isfinite(bounce_v.vel[2]) || bounce_v.vel[2] < 3.0f) {
        fprintf(stderr, "FAIL: velocity-level restitution failed to bounce (vz=%.3f)\n", (double)bounce_v.vel[2]);
        return 1;
    }

    AvbdVertex z_v[2] = {
        { .pos = {0.0f, 0.0f, 0.0f}, .inv_mass = 1.0f },
        { .pos = {0.0f, 0.0f, 0.0f}, .inv_mass = 1.0f },
    };
    AvbdConstraint z_c = {
        .kind = AVBD_CON_SPRING_3D, .vert_a = 0u, .vert_b = 1u,
        .rest_or_offset = 1.0f, .stiffness_min = 1000.0f, .stiffness_max = 1.0e6f,
        .penalty_k = 1000.0f, .beta_ramp = 4.0f,
    };
    (void)avbd_solve_step(z_v, 2u, &z_c, 1u, 1.0f / 60.0f, grav_zero, 6u);
    float z_sep = sqrtf((z_v[1].pos[0] - z_v[0].pos[0]) * (z_v[1].pos[0] - z_v[0].pos[0]) +
                        (z_v[1].pos[1] - z_v[0].pos[1]) * (z_v[1].pos[1] - z_v[0].pos[1]) +
                        (z_v[1].pos[2] - z_v[0].pos[2]) * (z_v[1].pos[2] - z_v[0].pos[2]));
    if (!isfinite(z_sep) || z_sep < 0.85f) {
        fprintf(stderr, "FAIL: zero-length collapsed spring did not separate cleanly (sep=%.3f)\n", (double)z_sep);
        return 1;
    }

    printf("test_physics: ok (AVBD 3x3 LDL^T 1e18 + 1000:1 mass stack + %u-color CSR graph [%u verts, %u cons] + Rockafellar-Wets contact + Coulomb friction + restitution + zero-len spring + 2D soft patch + 3D heterogeneous [%.2f vs %.2f])\n",
           num_colors, (uint32_t)k_vcap, con_n, (double)peak_muscle, (double)peak_flesh);
    return 0;
}
