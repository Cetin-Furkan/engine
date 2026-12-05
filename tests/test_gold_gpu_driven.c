#include "gold/gold_gpu_driven.h"
#include <math.h>
#include <stdio.h>

static int s_fail = 0;
#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            s_fail++;                                                        \
        }                                                                    \
    } while (0)

// Build simple Reverse-Z row-major VP looking down +Z from origin
static void make_test_vp_revz(float fov_deg, float aspect, float near_z, float far_z, float vp[16]) {
    const float rad = fov_deg * 0.5f * 3.14159265358979323846f / 180.0f;
    const float fl  = 1.0f / tanf(rad);
    const float sx  = fl / aspect;
    const float sy  = -fl;
    const float a   = -near_z / (far_z - near_z);
    const float b   = (near_z * far_z) / (far_z - near_z);
    for (int i = 0; i < 16; ++i) vp[i] = 0.0f;
    vp[0]  = sx;
    vp[5]  = sy;
    vp[10] = a; vp[11] = b;
    vp[14] = 1.0f;
}

static bool point_in_frustum(const float planes[6][4], float x, float y, float z, float r) {
    for (int p = 0; p < 6; ++p) {
        if (planes[p][0] * x + planes[p][1] * y + planes[p][2] * z + planes[p][3] < -r) {
            return false;
        }
    }
    return true;
}

int main(void) {
    // 1. Validate Reverse-Z frustum plane extraction
    float vp[16], planes[6][4];
    make_test_vp_revz(60.0f, 16.0f / 9.0f, 0.1f, 32.0f, vp);
    gold_gd_extract_frustum_planes(vp, planes);
    for (int p = 0; p < 6; ++p) {
        float l = sqrtf(planes[p][0] * planes[p][0] + planes[p][1] * planes[p][1] + planes[p][2] * planes[p][2]);
        CHECK(fabsf(l - 1.0f) < 1e-4f);
    }
    CHECK(point_in_frustum(planes,  0.0f,  0.0f,  5.0f, 0.1f));  // squarely inside
    CHECK(!point_in_frustum(planes, 0.0f,  0.0f, -2.0f, 0.1f));  // behind camera
    CHECK(!point_in_frustum(planes, 0.0f,  0.0f, 40.0f, 0.1f));  // past far plane
    CHECK(!point_in_frustum(planes, 9.0f,  0.0f,  3.0f, 0.1f));  // far right outside FOV
    CHECK(!point_in_frustum(planes, 0.0f, -8.0f,  3.0f, 0.1f));  // far below FOV

    // 2. Validate non-power-of-two Hi-Z mip pyramid layout (1280x688)
    GoldHizHeader hdr = {0};
    uint32_t total_floats = gold_gd_compute_hiz_layout(1280u, 688u, &hdr);
    CHECK(hdr.full_width == 1280u && hdr.full_height == 688u);
    CHECK(hdr.mip_count >= 9u && hdr.mip_count <= GOLD_GD_MAX_HIZ_MIPS);
    CHECK(hdr.mips[0].width == 640u && hdr.mips[0].height == 344u && hdr.mips[0].offset_floats == 0u);
    CHECK(hdr.mips[hdr.mip_count - 1u].width == 1u && hdr.mips[hdr.mip_count - 1u].height == 1u);
    CHECK(total_floats > 640u * 344u && total_floats < 640u * 344u * 2u);

    if (s_fail != 0) {
        fprintf(stderr, "test_gold_gpu_driven: %d failure(s)\n", s_fail);
        return 1;
    }
    printf("test_gold_gpu_driven: PASS (frustum=6 planes ok, hiz 1280x688 -> %u mips / %u floats)\n",
           hdr.mip_count, total_floats);
    return 0;
}
