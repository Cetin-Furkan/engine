#include "texture/relief/relief_int.h"
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <unistd.h>

typedef struct RelRowTask {
    RelRowRangeFn fn;
    void         *ctx;
    uint32_t      y0;
    uint32_t      y1;
} RelRowTask;

static void *rel_worker_entry(void *arg) {
    const RelRowTask *t = (const RelRowTask *)arg;
    t->fn(t->y0, t->y1, t->ctx);
    return nullptr;
}

void rel_parallel_rows(uint32_t rows, RelRowRangeFn fn, void *ctx) {
    if (rows == 0u || fn == nullptr) {
        return;
    }
    if (rows < 128u) {
        fn(0u, rows, ctx);
        return;
    }
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    uint32_t nthreads = (ncpu > 1L) ? (uint32_t)ncpu : 1u;
    if (nthreads > 8u) {
        nthreads = 8u;
    }
    if (nthreads > rows / 32u) {
        nthreads = rows / 32u;
    }
    if (nthreads <= 1u) {
        fn(0u, rows, ctx);
        return;
    }

    pthread_t  threads[8];
    RelRowTask tasks[8];
    uint32_t   spawned = 0u;
    uint32_t   base = rows / nthreads;
    uint32_t   rem  = rows % nthreads;

    uint32_t cur = 0u;
    for (uint32_t t = 0u; t < nthreads; ++t) {
        uint32_t count = base + (t < rem ? 1u : 0u);
        tasks[t] = (RelRowTask){
            .fn  = fn,
            .ctx = ctx,
            .y0  = cur,
            .y1  = cur + count,
        };
        cur += count;
    }

    for (uint32_t t = 1u; t < nthreads; ++t) {
        if (pthread_create(&threads[t], nullptr, rel_worker_entry, &tasks[t]) == 0) {
            spawned++;
        } else {
            // Fallback synchronously on caller if thread creation fails
            fn(tasks[t].y0, tasks[t].y1, ctx);
            tasks[t].y0 = tasks[t].y1;
        }
    }

    fn(tasks[0].y0, tasks[0].y1, ctx);

    for (uint32_t t = 1u; t < nthreads; ++t) {
        if (tasks[t].y0 < tasks[t].y1) {
            (void)pthread_join(threads[t], nullptr);
        }
    }
    (void)spawned;
}

void texture_relief_free_pack(TextureReliefPack *pack) {
    if (pack == nullptr) {
        return;
    }
    free(pack->albedo_rgba);
    free(pack->nh_rgba);
    free(pack->mr_rgba);
    free(pack->occ_rgba);
    *pack = (TextureReliefPack){0};
}

typedef struct BakeNhCtx {
    const float *height;
    uint8_t     *nh;
    uint8_t     *occ;
    uint32_t     dim;
    float        slope_scale;
} BakeNhCtx;

static void bake_nh_rows(uint32_t y0, uint32_t y1, void *vctx) {
    const BakeNhCtx *ctx = (const BakeNhCtx *)vctx;
    const float *height = ctx->height;
    uint8_t     *nh     = ctx->nh;
    uint8_t     *occ    = ctx->occ;
    const uint32_t dim  = ctx->dim;
    const int32_t  idim = (int32_t)dim;
    const float    slope_scale = ctx->slope_scale;
    const float    occ_scale   = slope_scale * 0.55f;

    // 8-direction multi-ring horizon occlusion offsets for realistic micro-cavity AO.
    static const int32_t k_dirs[8][2] = {
        { 1, 0 }, { -1, 0 }, { 0, 1 }, { 0, -1 },
        { 1, 1 }, { -1, 1 }, { 1, -1 }, { -1, -1 },
    };

    const int32_t r1 = dim >= 256u ? 2 : 1;
    const int32_t r2 = dim >= 256u ? 6 : 3;
    float inv_r1[8];
    float inv_r2[8];
    int32_t dx1[8];
    int32_t dx2[8];
    for (int d = 0; d < 8; ++d) {
        const float diag_len = (d < 4) ? 1.0f : 1.41421356f;
        inv_r1[d] = 1.0f / ((float)r1 * diag_len);
        inv_r2[d] = 1.0f / ((float)r2 * diag_len);
        dx1[d] = k_dirs[d][0] * r1;
        dx2[d] = k_dirs[d][0] * r2;
    }

    for (int32_t y = (int32_t)y0; y < (int32_t)y1; ++y) {
        const int32_t ym = (y == 0) ? (idim - 1) : (y - 1);
        const int32_t yp = (y + 1 == idim) ? 0 : (y + 1);
        const float *row_ym = height + (size_t)ym * dim;
        const float *row_y  = height + (size_t)y  * dim;
        const float *row_yp = height + (size_t)yp * dim;

        const float *row_y1[8];
        const float *row_y2[8];
        if (occ != nullptr) {
            for (int d = 0; d < 8; ++d) {
                int32_t ry1 = rel_wrap(y + k_dirs[d][1] * r1, idim);
                int32_t ry2 = rel_wrap(y + k_dirs[d][1] * r2, idim);
                row_y1[d] = height + (size_t)ry1 * dim;
                row_y2[d] = height + (size_t)ry2 * dim;
            }
        }

        uint8_t *nh_row  = nh  + ((size_t)y * dim) * 4u;
        uint8_t *occ_row = (occ != nullptr) ? (occ + ((size_t)y * dim) * 4u) : nullptr;

        for (int32_t x = 0; x < idim; ++x) {
            const int32_t xm = (x == 0) ? (idim - 1) : (x - 1);
            const int32_t xp = (x + 1 == idim) ? 0 : (x + 1);

            const float h00 = row_ym[xm];
            const float h10 = row_ym[x];
            const float h20 = row_ym[xp];
            const float h01 = row_y[xm];
            const float hc  = row_y[x];
            const float h21 = row_y[xp];
            const float h02 = row_yp[xm];
            const float h12 = row_yp[x];
            const float h22 = row_yp[xp];

            // Rotationally isotropic 3x3 Scharr gradient (eliminates diagonal stair-stepping).
            const float dhdx = ((3.0f * (h20 - h00) + 10.0f * (h21 - h01) + 3.0f * (h22 - h02)) * (1.0f / 32.0f)) * slope_scale;
            const float dhdy = ((3.0f * (h02 - h00) + 10.0f * (h12 - h10) + 3.0f * (h22 - h20)) * (1.0f / 32.0f)) * slope_scale;

            float nx = -dhdx;
            float ny = -dhdy;
            float nz = 1.0f;
            const float inv = 1.0f / sqrtf(nx * nx + ny * ny + 1.0f);
            nx *= inv;
            ny *= inv;
            nz *= inv;

            const size_t ox = (size_t)x * 4u;
            nh_row[ox + 0u] = rel_u8(nx * 0.5f + 0.5f);
            nh_row[ox + 1u] = rel_u8(ny * 0.5f + 0.5f);
            nh_row[ox + 2u] = rel_u8(nz * 0.5f + 0.5f);
            nh_row[ox + 3u] = rel_u8(hc);

            if (occ_row != nullptr) {
                float occ_acc = 0.0f;
                for (int d = 0; d < 8; ++d) {
                    int32_t x1 = rel_wrap(x + dx1[d], idim);
                    int32_t x2 = rel_wrap(x + dx2[d], idim);
                    float dh1 = fmaxf(row_y1[d][x1] - hc, 0.0f) * inv_r1[d];
                    float dh2 = fmaxf(row_y2[d][x2] - hc, 0.0f) * inv_r2[d];
                    float slope = fmaxf(dh1, dh2 * 1.4f) * occ_scale;
                    occ_acc += slope / sqrtf(1.0f + slope * slope);
                }
                float cavity = 1.0f - rel_clampf(occ_acc * (1.0f / 8.0f) * 1.15f, 0.0f, 0.72f);
                float ao_val = rel_clampf(cavity * (0.68f + 0.32f * sqrtf(rel_clampf(hc, 0.0f, 1.0f))), 0.22f, 1.0f);
                uint8_t ao_u8 = rel_u8(ao_val);
                occ_row[ox + 0u] = ao_u8;
                occ_row[ox + 1u] = ao_u8;
                occ_row[ox + 2u] = ao_u8;
                occ_row[ox + 3u] = 255u;
            }
        }
    }
}

int texture_relief_bake_nh_from_height(const float *height, uint32_t dim,
                                       float normal_strength,
                                       uint8_t **out_nh_rgba,
                                       uint8_t **out_occ_rgba) {
    if (height == nullptr || dim < 4u || out_nh_rgba == nullptr) {
        return -1;
    }
    const size_t nbytes = (size_t)dim * (size_t)dim * 4u;
    uint8_t *nh  = malloc(nbytes);
    uint8_t *occ = (out_occ_rgba != nullptr) ? malloc(nbytes) : nullptr;
    if (nh == nullptr || (out_occ_rgba != nullptr && occ == nullptr)) {
        free(nh);
        free(occ);
        return -1;
    }

    BakeNhCtx ctx = {
        .height      = height,
        .nh          = nh,
        .occ         = occ,
        .dim         = dim,
        .slope_scale = normal_strength * ((float)dim * (1.0f / 256.0f)),
    };
    rel_parallel_rows(dim, bake_nh_rows, &ctx);

    *out_nh_rgba = nh;
    if (out_occ_rgba != nullptr) {
        *out_occ_rgba = occ;
    }
    return 0;
}
