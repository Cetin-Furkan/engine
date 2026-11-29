#include "concrete.h"
#include "mesostructure/mesostructure.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int s_failures = 0;

#define CHECK(cond)                                                         \
    do {                                                                    \
        if (!(cond)) {                                                      \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            s_failures++;                                                   \
        }                                                                   \
    } while (0)

static void test_materials_and_wave_speeds(void) {
    for (uint32_t p = 0u; p < PRESET_COUNT; ++p) {
        ConcreteMatGpu m[PHASE_COUNT];
        concrete_fill_preset_materials((ConcretePreset)p, m);
        // Physical ordering: Gravel P-wave > Sand P-wave > Cement P-wave!
        CHECK(m[PHASE_GRAVEL].c_p > m[PHASE_SAND].c_p);
        CHECK(m[PHASE_SAND].c_p   > m[PHASE_CEMENT].c_p);
        CHECK(m[PHASE_GRAVEL].c_p > 5000.0f);
        CHECK(m[PHASE_CEMENT].c_p > 2200.0f);

        for (uint32_t k = 0u; k < PHASE_COUNT; ++k) {
            // Verify exact continuum ratio c_p / c_s = sqrt(2(1-nu)/(1-2nu))
            float nu = m[k].poisson_nu;
            float expect_ratio = sqrtf(2.0f * (1.0f - nu) / (1.0f - 2.0f * nu));
            float actual_ratio = m[k].c_p / m[k].c_s;
            CHECK(fabsf(actual_ratio - expect_ratio) < 1.0e-4f);
        }

        float dt = concrete_cfl_dt(m, k_concrete_size_m / (float)CONCRETE_GRID_N);
        CHECK(dt >= 0.08e-6f && dt <= 0.25e-6f);
    }
}

static void test_3phase_mesostructure_and_symmetry(void) {
    ConcreteMatGpu mats[PHASE_COUNT];
    concrete_fill_preset_materials(PRESET_STANDARD, mats);

    ConcreteMesostructure meso = {0};
    CHECK(concrete_meso_build(0x20C04E71u, mats, &meso) == 0);
    CHECK(meso.particle_count == CONCRETE_MAX_PARTICLES);
    CHECK(meso.gravel_stone_count >= 25u);
    CHECK(meso.gravel_frac > 0.12f && meso.gravel_frac < 0.65f);
    CHECK(meso.sand_frac   > 0.12f && meso.sand_frac   < 0.40f);
    CHECK(meso.cement_frac > 0.25f && meso.cement_frac < 0.70f);
    CHECK(meso.itz_bond_count > 5000u);
    CHECK(meso.top_count == CONCRETE_GRID_N * CONCRETE_GRID_N);
    CHECK(meso.bot_count == CONCRETE_GRID_N * CONCRETE_GRID_N);

    // Verify 100.0% EXACT non-local bond graph symmetry (j in H(i) <=> i in H(j))!
    uint32_t asym = 0u;
    uint32_t gb_probe_cnt = 0u, mm_probe_cnt = 0u;
    for (uint32_t i = 0u; i < meso.particle_count; ++i) {
        if (meso.gravel_bot_mask[i] == 1u) gb_probe_cnt++;
        else if (meso.gravel_bot_mask[i] == 2u) mm_probe_cnt++;

        uint32_t cnt_i = meso.particles[i].bond_count;
        CHECK(cnt_i >= 7u && cnt_i <= CONCRETE_MAX_NEIGHBORS);
        const ConcreteBondGpu *bi = &meso.bonds[(size_t)i * CONCRETE_MAX_NEIGHBORS];
        for (uint32_t k = 0u; k < cnt_i; ++k) {
            uint32_t j = bi[k].nbr_idx;
            const ConcreteBondGpu *bj = &meso.bonds[(size_t)j * CONCRETE_MAX_NEIGHBORS];
            uint32_t cnt_j = meso.particles[j].bond_count;
            bool found = false;
            for (uint32_t m = 0u; m < cnt_j; ++m) {
                if (bj[m].nbr_idx == i) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                asym++;
            }
        }
    }
    CHECK(asym == 0u);
    CHECK(gb_probe_cnt > 50u && mm_probe_cnt > 200u);

    concrete_meso_free(&meso);
}

// Reference 1D/3D column OSB-PD acoustic wave propagation test proving:
//  (1) Momentum conservation (sum internal forces == 0)
//  (2) Gravel column conducts pressure wave strictly faster than Cement column
//  (3) Immovable rigid bottom reflects wave constructively (peak bottom > applied top load!)
static float simulate_column_arrival_us(const ConcreteMatGpu *mat, float *out_peak_reflect_ratio) {
    constexpr uint32_t N = 24u;
    const float h   = k_concrete_size_m / (float)N;
    const float vol = h * h * h;
    const float dlt = 2.02f * h;
    const float dt  = 0.15e-6f;
    const float mass = mat->density * vol;

    float y0[N], y[N], vy[N], theta[N], f[N], m_w[N];
    for (uint32_t i = 0u; i < N; ++i) {
        y0[i] = ((float)i + 0.5f) * h;
        y[i]  = y0[i];
        vy[i] = 0.0f;
        m_w[i] = 0.0f;
    }
    for (uint32_t i = 0u; i < N; ++i) {
        for (uint32_t j = 0u; j < N; ++j) {
            if (i == j) continue;
            float xi = fabsf(y0[j] - y0[i]);
            if (xi <= dlt) {
                float q = 1.0f - xi / dlt; if (q < 0.05f) q = 0.05f;
                m_w[i] += (q * q * vol) * xi * xi;
            }
        }
    }

    // 1D P-wave modulus M = K + 4/3 G (exact continuum longitudinal wave modulus!)
    const float M_mod = mat->bulk_K + (4.0f / 3.0f) * mat->shear_G;
    const float top_f = (100000.0f / k_concrete_area_m2) * (h * h); // 100 kN scaled to 1 column cross-section!

    float arrival_us = 0.0f;
    float max_bot_f  = 0.0f;
    bool  checked_mom = false;

    for (uint32_t step = 1u; step <= 600u; ++step) {
        for (uint32_t i = 0u; i < N; ++i) {
            float num = 0.0f;
            for (uint32_t j = 0u; j < N; ++j) {
                if (i == j) continue;
                float xi = fabsf(y0[j] - y0[i]);
                if (xi <= dlt) {
                    float q = 1.0f - xi / dlt; if (q < 0.05f) q = 0.05f;
                    float yl = fabsf(y[j] - y[i]);
                    num += (q * q * vol) * xi * (yl - xi);
                }
            }
            theta[i] = num / m_w[i];
        }

        double sum_int = 0.0;
        for (uint32_t i = 0u; i < N; ++i) {
            float fi = 0.0f;
            for (uint32_t j = 0u; j < N; ++j) {
                if (i == j) continue;
                float xi = fabsf(y0[j] - y0[i]);
                if (xi <= dlt) {
                    float q   = 1.0f - xi / dlt; if (q < 0.05f) q = 0.05f;
                    float wv  = q * q * vol;
                    float dir = (y[j] > y[i]) ? 1.0f : -1.0f;
                    float t_i = (M_mod * theta[i] / m_w[i]) * xi;
                    float t_j = (M_mod * theta[j] / m_w[j]) * xi;
                    fi += (t_i + t_j) * wv * vol * dir;
                }
            }
            f[i] = fi;
            sum_int += (double)fi;
        }
        if (!checked_mom && step == 40u) {
            CHECK(fabs(sum_int) < 1.0e-3); // Strict Newton's 3rd law internal momentum conservation!
            checked_mom = true;
        }

        // Apply top pressure load
        f[N - 1u] -= top_f;

        for (uint32_t i = 0u; i < N; ++i) {
            vy[i] += (f[i] / mass) * dt;
            y[i]  += vy[i] * dt;
        }
        // Immovable rigid bottom anvil at i = 0
        float f_bot = f[0] < 0.0f ? -f[0] : 0.0f;
        if (y[0] < y0[0]) y[0] = y0[0];
        if (vy[0] < 0.0f) vy[0] = 0.0f;

        if (f_bot > max_bot_f) max_bot_f = f_bot;
        if (arrival_us <= 0.0f && f_bot >= top_f * 0.25f) {
            arrival_us = (float)step * dt * 1.0e6f;
        }
    }

    if (out_peak_reflect_ratio != nullptr) {
        *out_peak_reflect_ratio = max_bot_f / top_f;
    }
    return arrival_us;
}

static void test_osb_pd_wave_lead_and_reflection(void) {
    ConcreteMatGpu mats[PHASE_COUNT];
    concrete_fill_preset_materials(PRESET_STANDARD, mats);

    float refl_gravel = 0.0f, refl_cement = 0.0f;
    float t_gravel = simulate_column_arrival_us(&mats[PHASE_GRAVEL], &refl_gravel);
    float t_cement = simulate_column_arrival_us(&mats[PHASE_CEMENT], &refl_cement);

    // 20cm column analytical transit: Gravel = 0.20/5672 = 35.3 us, Cement = 0.20/3215 = 62.2 us
    CHECK(t_gravel > 25.0f && t_gravel < 46.0f);
    CHECK(t_cement > 48.0f && t_cement < 78.0f);
    // Gravel wave strictly leads cement wave (~1.76x faster)!
    CHECK(t_gravel < t_cement * 0.72f);
    // Rigid immovable bottom reflects wave constructively (near 2x incident load!)
    CHECK(refl_gravel > 1.45f);
    CHECK(refl_cement > 1.45f);
    printf("  [OSB-PD Wave Physics] 20cm arrival: Gravel=%.2f us (refl=%.2fx) vs Cement=%.2f us (refl=%.2fx)\n",
           t_gravel, refl_gravel, t_cement, refl_cement);
}

int main(void) {
    test_materials_and_wave_speeds();
    test_3phase_mesostructure_and_symmetry();
    test_osb_pd_wave_lead_and_reflection();
    if (s_failures != 0) {
        fprintf(stderr, "test_concrete: %d failure(s)\n", s_failures);
        return 1;
    }
    printf("test_concrete: all checks passed\n");
    return 0;
}
