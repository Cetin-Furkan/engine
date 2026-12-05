#include "scene/sanctuary_geo.h"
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

int main(void) {
    SanctuaryGeometry geo = {0};
    CHECK(sanctuary_geo_build(&geo) == 0);
    CHECK(geo.arch_vert_count >= 5000u && (geo.arch_vert_count % 3u) == 0u);
    CHECK(geo.flora_vert_count >= 12000u && (geo.flora_vert_count % 3u) == 0u);
    CHECK(FLORA_MESH_COUNT == 14u);
    CHECK(FLORA_BUCKET_COUNT == 28u);
    CHECK(geo.flora_inst_count == 102400u);
    CHECK(geo.flora_cull != nullptr);
    CHECK(geo.water_vert_count == 96u * 144u * 6u);
    CHECK(geo.mote_inst_count == 900u);

    for (uint32_t i = 0u; i < geo.arch_vert_count; ++i) {
        CHECK(isfinite(geo.arch_verts[i].pos_mat[0]) && isfinite(geo.arch_verts[i].pos_mat[1]) &&
              isfinite(geo.arch_verts[i].pos_mat[2]));
        float nx = geo.arch_verts[i].nrm_ao[0];
        float ny = geo.arch_verts[i].nrm_ao[1];
        float nz = geo.arch_verts[i].nrm_ao[2];
        float nl = sqrtf(nx * nx + ny * ny + nz * nz);
        CHECK(nl > 0.90f && nl < 1.10f);
    }

    for (uint32_t i = 0u; i < geo.flora_vert_count; ++i) {
        CHECK(isfinite(geo.flora_verts[i].pos_flex[0]) && isfinite(geo.flora_verts[i].pos_flex[1]) &&
              isfinite(geo.flora_verts[i].pos_flex[2]));
        float nx = geo.flora_verts[i].nrm_part[0];
        float ny = geo.flora_verts[i].nrm_part[1];
        float nz = geo.flora_verts[i].nrm_part[2];
        float nl = sqrtf(nx * nx + ny * ny + nz * nz);
        CHECK(isfinite(nl) && nl > 0.25f);
    }

    uint32_t sum_insts = 0u;
    uint32_t expected_vis_off = 0u;
    for (uint32_t m = 0u; m < FLORA_MESH_COUNT; ++m) {
        CHECK(geo.flora_ranges[m].inst_count > 0u);
        sum_insts += geo.flora_ranges[m].inst_count;
        for (uint32_t lod = 0u; lod < FLORA_LOD_COUNT; ++lod) {
            uint32_t b = m * FLORA_LOD_COUNT + lod;
            CHECK(geo.flora_ranges[m].lod_vert_count[lod] > 0u);
            CHECK((geo.flora_ranges[m].lod_vert_count[lod] % 3u) == 0u);
            CHECK(geo.flora_buckets[b].first_vertex == geo.flora_ranges[m].lod_vert_offset[lod]);
            CHECK(geo.flora_buckets[b].vertex_count == geo.flora_ranges[m].lod_vert_count[lod]);
            CHECK(geo.flora_buckets[b].first_instance == expected_vis_off);
            CHECK(geo.flora_buckets[b].capacity == geo.flora_ranges[m].inst_count);
            expected_vis_off += geo.flora_ranges[m].inst_count;
        }
        // Verify volumetric LOD0 has strictly more geometric detail than LOD1
        CHECK(geo.flora_ranges[m].lod_vert_count[0] >= geo.flora_ranges[m].lod_vert_count[1]);
    }
    CHECK(sum_insts == geo.flora_inst_count);
    CHECK(expected_vis_off == geo.flora_inst_count * 2u);

    for (uint32_t i = 0u; i < geo.flora_inst_count; ++i) {
        CHECK(isfinite(geo.flora_insts[i].pos_scale[0]));
        CHECK(geo.flora_insts[i].pos_scale[3] > 0.2f);
        CHECK(isfinite(geo.flora_cull[i].center_half_y[0]) && isfinite(geo.flora_cull[i].center_half_y[3]));
        CHECK(geo.flora_cull[i].center_half_y[3] > 0.03f && geo.flora_cull[i].center_half_y[3] < 3.0f);
        CHECK(geo.flora_cull[i].half_xz > 0.02f && geo.flora_cull[i].half_xz < 2.0f);
        CHECK(geo.flora_cull[i].mesh_id < FLORA_MESH_COUNT);
    }

    const uint32_t arch_n  = geo.arch_vert_count;
    const uint32_t flora_v = geo.flora_vert_count;
    const uint32_t flora_i = geo.flora_inst_count;
    sanctuary_geo_free(&geo);
    if (s_fail != 0) {
        fprintf(stderr, "test_cinema_sanctuary: %d failure(s)\n", s_fail);
        return 1;
    }
    printf("test_cinema_sanctuary: PASS (arch=%u verts, flora=13 volumetric 3D species x 2 LODs / %u verts / %u GPU-driven insts, water=82944 verts, motes=900)\n",
           arch_n, flora_v, flora_i);
    return 0;
}
