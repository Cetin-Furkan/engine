#include "texture/relief.h"
#include "texture/texture.h"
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

static constexpr float k_tau = 6.28318530717958647692f;

static void test_pom_flag_packing(void) {
    CHECK(sizeof(PbrMaterialGpu) == 128u);
    CHECK(PBR_MAT_FLAG_HAS_POM == (1u << 13u));

    // Zero depth disables POM completely.
    CHECK(texture_pbr_pack_pom_flags(0.0f, 0.90f) == 0u);
    CHECK(texture_pbr_pack_pom_flags(-0.02f, 0.90f) == 0u);

    // Normal operating depth & self-shadow strength round-trip cleanly without touching bits 0..12.
    uint32_t f = texture_pbr_pack_pom_flags(0.036f, 0.92f);
    CHECK((f & 0x1FFFu) == 0u);
    CHECK((f & PBR_MAT_FLAG_HAS_POM) != 0u);
    float depth_u = (float)((f >> 16u) & 0xFFu) * (0.16f / 255.0f);
    float sh_u    = (float)((f >> 24u) & 0xFFu) * (1.0f / 255.0f);
    CHECK(fabsf(depth_u - 0.036f) < 0.001f);
    CHECK(fabsf(sh_u - 0.92f) < 0.005f);

    // Upper bounds clamp cleanly.
    uint32_t fmax = texture_pbr_pack_pom_flags(0.75f, 2.5f);
    CHECK(((fmax >> 16u) & 0xFFu) == 255u);
    CHECK(((fmax >> 24u) & 0xFFu) == 255u);

    // Negative shadow clamps to 0 while keeping POM enabled.
    uint32_t fzero_sh = texture_pbr_pack_pom_flags(0.02f, -1.0f);
    CHECK((fzero_sh & PBR_MAT_FLAG_HAS_POM) != 0u);
    CHECK(((fzero_sh >> 24u) & 0xFFu) == 0u);
}

static void test_scharr_baker_and_cavity_ao(void) {
    constexpr uint32_t N = 64u;
    float *h = malloc((size_t)N * (size_t)N * sizeof(float));
    uint8_t *nh = nullptr;
    uint8_t *occ = nullptr;
    CHECK(h != nullptr);

    // 1. Periodic 4-cycle X sine wave: h(x,y) = 0.5 + 0.4 * sin(4 * 2*pi*x/N).
    // At x=0, dh/dx > 0 => tangent-space normal tilts toward -X (nx < 0).
    // At x=N/8 (half-cycle), dh/dx < 0 => nx > 0.
    for (uint32_t y = 0u; y < N; ++y) {
        for (uint32_t x = 0u; x < N; ++x) {
            float u = (float)x / (float)N;
            h[y * N + x] = 0.5f + 0.4f * sinf(4.0f * u * k_tau);
        }
    }
    CHECK(texture_relief_bake_nh_from_height(h, N, 6.0f, &nh, &occ) == 0);
    CHECK(nh != nullptr && occ != nullptr);

    size_t i_pos = ((size_t)(N / 2u) * N + 0u) * 4u;
    float nx0 = ((float)nh[i_pos + 0u] / 255.0f) * 2.0f - 1.0f;
    float ny0 = ((float)nh[i_pos + 1u] / 255.0f) * 2.0f - 1.0f;
    float nz0 = ((float)nh[i_pos + 2u] / 255.0f) * 2.0f - 1.0f;
    float len0 = sqrtf(nx0 * nx0 + ny0 * ny0 + nz0 * nz0);
    CHECK(nx0 < -0.15f);
    CHECK(fabsf(ny0) < 0.02f);
    CHECK(nz0 > 0.50f);
    CHECK(fabsf(len0 - 1.0f) < 0.03f);

    size_t i_neg = ((size_t)(N / 2u) * N + (N / 8u)) * 4u;
    float nx1 = ((float)nh[i_neg + 0u] / 255.0f) * 2.0f - 1.0f;
    CHECK(nx1 > 0.15f);

    // Exact height alpha round-trip check.
    for (uint32_t i = 0u; i < N * N; ++i) {
        float h_out = (float)nh[(size_t)i * 4u + 3u] / 255.0f;
        CHECK(fabsf(h_out - h[i]) <= (1.0f / 255.0f) + 1.0e-4f);
    }
    free(nh); nh = nullptr;
    free(occ); occ = nullptr;

    // 2. Periodic 4-cycle Y sine wave: at y=0, dh/dy > 0 => ny < 0.
    for (uint32_t y = 0u; y < N; ++y) {
        float v = (float)y / (float)N;
        float val = 0.5f + 0.4f * sinf(4.0f * v * k_tau);
        for (uint32_t x = 0u; x < N; ++x) {
            h[y * N + x] = val;
        }
    }
    CHECK(texture_relief_bake_nh_from_height(h, N, 6.0f, &nh, &occ) == 0);
    CHECK(nh != nullptr && occ != nullptr);
    size_t i_ypos = (0u * N + (N / 2u)) * 4u;
    float nxy = ((float)nh[i_ypos + 0u] / 255.0f) * 2.0f - 1.0f;
    float nyy = ((float)nh[i_ypos + 1u] / 255.0f) * 2.0f - 1.0f;
    CHECK(fabsf(nxy) < 0.02f);
    CHECK(nyy < -0.15f);
    free(nh); nh = nullptr;
    free(occ); occ = nullptr;

    // 3. Recessed V-groove channel verifies horizon micro-cavity AO.
    for (uint32_t y = 0u; y < N; ++y) {
        for (uint32_t x = 0u; x < N; ++x) {
            int dx = (int)x - (int)(N / 2u);
            if (dx < 0) dx = -dx;
            float t = (float)dx / 6.0f;
            if (t > 1.0f) t = 1.0f;
            h[y * N + x] = 0.08f + 0.87f * t;
        }
    }
    CHECK(texture_relief_bake_nh_from_height(h, N, 6.0f, &nh, &occ) == 0);
    CHECK(nh != nullptr && occ != nullptr);
    float ao_groove  = (float)occ[((size_t)(N / 2u) * N + (N / 2u)) * 4u] / 255.0f;
    float ao_plateau = (float)occ[((size_t)(N / 2u) * N + 4u) * 4u] / 255.0f;
    CHECK(ao_groove < ao_plateau - 0.15f);
    CHECK(ao_plateau > 0.90f);

    free(h);
    free(nh);
    free(occ);
}

static void verify_relief_pack(const TextureReliefPack *p, uint32_t expected_dim,
                               float min_height_span, const char *label) {
    CHECK(p != nullptr);
    CHECK(p->dim == expected_dim);
    CHECK(p->albedo_rgba != nullptr);
    CHECK(p->mr_rgba != nullptr);
    CHECK(p->nh_rgba != nullptr);
    CHECK(p->occ_rgba != nullptr);
    if (p->albedo_rgba == nullptr || p->mr_rgba == nullptr ||
        p->nh_rgba == nullptr || p->occ_rgba == nullptr) {
        return;
    }

    const uint32_t N = p->dim;
    float min_h = 1.0f, max_h = 0.0f;
    float min_ao = 1.0f, max_ao = 0.0f;
    uint32_t bad_normals = 0u;
    uint32_t bad_mr      = 0u;
    uint32_t bad_occ     = 0u;

    for (uint32_t y = 0u; y < N; ++y) {
        for (uint32_t x = 0u; x < N; ++x) {
            size_t o = ((size_t)y * N + x) * 4u;
            float nx = ((float)p->nh_rgba[o + 0u] / 255.0f) * 2.0f - 1.0f;
            float ny = ((float)p->nh_rgba[o + 1u] / 255.0f) * 2.0f - 1.0f;
            float nz = ((float)p->nh_rgba[o + 2u] / 255.0f) * 2.0f - 1.0f;
            float h  = (float)p->nh_rgba[o + 3u] / 255.0f;
            float len = sqrtf(nx * nx + ny * ny + nz * nz);
            if (nz < 0.15f || len < 0.92f || len > 1.08f) {
                bad_normals++;
            }
            if (h < min_h) min_h = h;
            if (h > max_h) max_h = h;

            if (p->mr_rgba[o + 1u] == 0u || p->mr_rgba[o + 3u] != 255u) {
                bad_mr++;
            }
            if (p->occ_rgba[o + 0u] == 0u ||
                p->occ_rgba[o + 0u] != p->occ_rgba[o + 1u] ||
                p->occ_rgba[o + 0u] != p->occ_rgba[o + 2u]) {
                bad_occ++;
            }
            float ao = (float)p->occ_rgba[o + 0u] / 255.0f;
            if (ao < min_ao) min_ao = ao;
            if (ao > max_ao) max_ao = ao;
        }
    }

    // Periodic tile continuity check: compare wrap-seam step vs interior adjacent step.
    double seam_x_diff = 0.0, int_x_diff = 0.0;
    double seam_y_diff = 0.0, int_y_diff = 0.0;
    for (uint32_t i = 0u; i < N; ++i) {
        float h_x0   = (float)p->nh_rgba[((size_t)i * N + 0u) * 4u + 3u] / 255.0f;
        float h_xend = (float)p->nh_rgba[((size_t)i * N + (N - 1u)) * 4u + 3u] / 255.0f;
        float h_xmid0 = (float)p->nh_rgba[((size_t)i * N + (N / 2u)) * 4u + 3u] / 255.0f;
        float h_xmid1 = (float)p->nh_rgba[((size_t)i * N + (N / 2u - 1u)) * 4u + 3u] / 255.0f;
        seam_x_diff += fabsf(h_x0 - h_xend);
        int_x_diff  += fabsf(h_xmid0 - h_xmid1);

        float h_y0   = (float)p->nh_rgba[(0u * N + i) * 4u + 3u] / 255.0f;
        float h_yend = (float)p->nh_rgba[((size_t)(N - 1u) * N + i) * 4u + 3u] / 255.0f;
        float h_ymid0 = (float)p->nh_rgba[((size_t)(N / 2u) * N + i) * 4u + 3u] / 255.0f;
        float h_ymid1 = (float)p->nh_rgba[((size_t)(N / 2u - 1u) * N + i) * 4u + 3u] / 255.0f;
        seam_y_diff += fabsf(h_y0 - h_yend);
        int_y_diff  += fabsf(h_ymid0 - h_ymid1);
    }
    seam_x_diff /= (double)N;
    int_x_diff  /= (double)N;
    seam_y_diff /= (double)N;
    int_y_diff  /= (double)N;

    if (bad_normals != 0u || bad_mr != 0u || bad_occ != 0u ||
        (max_h - min_h) < min_height_span ||
        seam_x_diff > int_x_diff + 0.045 || seam_y_diff > int_y_diff + 0.045) {
        fprintf(stderr,
                "  [%s] range=[%.3f..%.3f] ao=[%.3f..%.3f] bad_n=%u bad_mr=%u bad_occ=%u "
                "seam_dx=%.4f (int=%.4f) seam_dy=%.4f (int=%.4f)\n",
                label, min_h, max_h, min_ao, max_ao, bad_normals, bad_mr, bad_occ,
                seam_x_diff, int_x_diff, seam_y_diff, int_y_diff);
    }
    CHECK(bad_normals == 0u);
    CHECK(bad_mr == 0u);
    CHECK(bad_occ == 0u);
    CHECK((max_h - min_h) >= min_height_span);
    CHECK(seam_x_diff <= int_x_diff + 0.045);
    CHECK(seam_y_diff <= int_y_diff + 0.045);
    CHECK(max_ao > min_ao + 0.02f);
}

static void test_procedural_relief_builders(void) {
    TextureReliefPack p = {0};

    CHECK(texture_relief_build_flagstone(128u, 42u, &p) == 0);
    verify_relief_pack(&p, 128u, 0.55f, "flagstone");
    texture_relief_free_pack(&p);
    CHECK(p.albedo_rgba == nullptr && p.nh_rgba == nullptr && p.dim == 0u);

    CHECK(texture_relief_build_masonry(128u, 107u, &p) == 0);
    verify_relief_pack(&p, 128u, 0.55f, "masonry");
    texture_relief_free_pack(&p);

    CHECK(texture_relief_build_brushed_metal(128u, 211u, false, &p) == 0);
    verify_relief_pack(&p, 128u, 0.25f, "brushed_metal_studio");
    texture_relief_free_pack(&p);

    CHECK(texture_relief_build_brushed_metal(128u, 313u, true, &p) == 0);
    verify_relief_pack(&p, 128u, 0.55f, "brushed_metal_panels");
    texture_relief_free_pack(&p);

    CHECK(texture_relief_build_basalt(128u, 419u, false, &p) == 0);
    verify_relief_pack(&p, 128u, 0.35f, "basalt_honed");
    texture_relief_free_pack(&p);

    CHECK(texture_relief_build_basalt(128u, 523u, true, &p) == 0);
    verify_relief_pack(&p, 128u, 0.50f, "basalt_carved");
    texture_relief_free_pack(&p);
}

int main(void) {
    test_pom_flag_packing();
    test_scharr_baker_and_cavity_ao();
    test_procedural_relief_builders();
    if (s_failures != 0) {
        fprintf(stderr, "test_relief: %d failure(s)\n", s_failures);
        return 1;
    }
    printf("test_relief: all checks passed\n");
    return 0;
}
