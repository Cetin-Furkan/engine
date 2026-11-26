#include "lighting/lighting.h"
#include <math.h>
#include <stdbit.h>
#include <string.h>

static constexpr float k_pi      = 3.14159265358979323846f;
static constexpr float k_half_pi = 1.57079632679489661923f;

static float clampf(float v, float lo, float hi) {
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

uint16_t lighting_f32_to_f16(float v) {
    uint32_t bits = 0u;
    memcpy(&bits, &v, sizeof bits);
    uint32_t sign = (bits >> 16u) & 0x8000u;
    int32_t  exp  = (int32_t)((bits >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) {
            return (uint16_t)sign;
        }
        mant = (mant | 0x00800000u) >> (uint32_t)(1 - exp);
        if ((mant & 0x00001000u) != 0u) {
            mant += 0x00002000u;
        }
        return (uint16_t)(sign | (mant >> 13u));
    }
    if (exp >= 31) {
        if (((bits >> 23u) & 0xFFu) == 0xFFu && mant != 0u) {
            return (uint16_t)(sign | 0x7E00u); // Quiet NaN
        }
        return (uint16_t)(sign | 0x7C00u);     // Clamp overflow to Inf
    }
    if ((mant & 0x00001000u) != 0u) {
        mant += 0x00002000u;
        if ((mant & 0x00800000u) != 0u) {
            mant = 0u;
            exp += 1;
            if (exp >= 31) {
                return (uint16_t)(sign | 0x7C00u);
            }
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10u) | (mant >> 13u));
}

float lighting_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16u;
    uint32_t exp  = (h >> 10u) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out  = 0u;

    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1u;
                exp -= 1u;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13u);
    } else {
        out = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
    }

    float res = 0.0f;
    memcpy(&res, &out, sizeof res);
    return res;
}

// Khronos / Vulkan standard shared-exponent RGB9E5 [0 .. 65408]:
// 9-bit unsigned mantissas (R[8:0], G[17:9], B[26:18]) + 5-bit biased exponent E[31:27], bias=15.
uint32_t lighting_pack_rgb9e5(float r, float g, float b) {
    const float k_max_rgb9e5 = 65408.0f;
    float rc = isfinite(r) ? clampf(r, 0.0f, k_max_rgb9e5) : 0.0f;
    float gc = isfinite(g) ? clampf(g, 0.0f, k_max_rgb9e5) : 0.0f;
    float bc = isfinite(b) ? clampf(b, 0.0f, k_max_rgb9e5) : 0.0f;

    float max_c = fmaxf(rc, fmaxf(gc, bc));
    if (max_c < 1.52587890625e-5f) { // < 2^-16
        return 0u;
    }

    int exp_unbiased = 0;
    (void)frexpf(max_c, &exp_unbiased); // max_c = m * 2^exp_unbiased, m in [0.5, 1)
    int exp_shared = exp_unbiased + 15;
    if (exp_shared < 0) {
        exp_shared = 0;
    }
    if (exp_shared > 31) {
        exp_shared = 31;
    }

    float denom = ldexpf(1.0f, exp_shared - 15 - 9);
    uint32_t max_m = (uint32_t)lrintf(max_c / denom);
    if (max_m >= 512u && exp_shared < 31) {
        exp_shared += 1;
        denom *= 2.0f;
    }

    uint32_t rm = (uint32_t)clampf(roundf(rc / denom), 0.0f, 511.0f);
    uint32_t gm = (uint32_t)clampf(roundf(gc / denom), 0.0f, 511.0f);
    uint32_t bm = (uint32_t)clampf(roundf(bc / denom), 0.0f, 511.0f);
    return rm | (gm << 9u) | (bm << 18u) | ((uint32_t)exp_shared << 27u);
}

void lighting_unpack_rgb9e5(uint32_t packed, float out_rgb[3]) {
    uint32_t rm  =  packed         & 0x1FFu;
    uint32_t gm  = (packed >>  9u) & 0x1FFu;
    uint32_t bm  = (packed >> 18u) & 0x1FFu;
    int32_t  exp = (int32_t)((packed >> 27u) & 0x1Fu) - 15 - 9;
    float scale  = ldexpf(1.0f, exp);
    out_rgb[0]   = (float)rm * scale;
    out_rgb[1]   = (float)gm * scale;
    out_rgb[2]   = (float)bm * scale;
}

static void oct_encode_unit(float nx, float ny, float nz, float *out_ex, float *out_ey) {
    float len = sqrtf(nx * nx + ny * ny + nz * nz);
    if (len < 1.0e-8f) {
        *out_ex = 0.0f;
        *out_ey = 0.0f;
        return;
    }
    nx /= len;
    ny /= len;
    nz /= len;
    float inv_l1 = 1.0f / (fabsf(nx) + fabsf(ny) + fabsf(nz));
    float ex = nx * inv_l1;
    float ey = ny * inv_l1;
    if (nz < 0.0f) {
        float sx = ex >= 0.0f ? 1.0f : -1.0f;
        float sy = ey >= 0.0f ? 1.0f : -1.0f;
        float tx = (1.0f - fabsf(ey)) * sx;
        float ty = (1.0f - fabsf(ex)) * sy;
        ex = tx;
        ey = ty;
    }
    *out_ex = clampf(ex, -1.0f, 1.0f);
    *out_ey = clampf(ey, -1.0f, 1.0f);
}

static void oct_decode_unit(float ex, float ey, float out_nrm[3]) {
    ex = clampf(ex, -1.0f, 1.0f);
    ey = clampf(ey, -1.0f, 1.0f);
    float vx = ex;
    float vy = ey;
    float vz = 1.0f - fabsf(ex) - fabsf(ey);
    if (vz < 0.0f) {
        float sx = vx >= 0.0f ? 1.0f : -1.0f;
        float sy = vy >= 0.0f ? 1.0f : -1.0f;
        float tx = (1.0f - fabsf(vy)) * sx;
        float ty = (1.0f - fabsf(vx)) * sy;
        vx = tx;
        vy = ty;
    }
    float len = sqrtf(vx * vx + vy * vy + vz * vz);
    if (len < 1.0e-8f) {
        out_nrm[0] = 0.0f;
        out_nrm[1] = 0.0f;
        out_nrm[2] = 1.0f;
        return;
    }
    out_nrm[0] = vx / len;
    out_nrm[1] = vy / len;
    out_nrm[2] = vz / len;
}

uint32_t lighting_pack_oct_snorm16(float nx, float ny, float nz) {
    float ex = 0.0f;
    float ey = 0.0f;
    oct_encode_unit(nx, ny, nz, &ex, &ey);
    int16_t qx = (int16_t)lrintf(ex * 32767.0f);
    int16_t qy = (int16_t)lrintf(ey * 32767.0f);
    return ((uint32_t)(uint16_t)qx) | (((uint32_t)(uint16_t)qy) << 16u);
}

void lighting_unpack_oct_snorm16(uint32_t packed, float out_nrm[3]) {
    int16_t qx = (int16_t)(packed & 0xFFFFu);
    int16_t qy = (int16_t)((packed >> 16u) & 0xFFFFu);
    oct_decode_unit((float)qx / 32767.0f, (float)qy / 32767.0f, out_nrm);
}

uint16_t lighting_pack_oct_snorm8(float nx, float ny, float nz) {
    float ex = 0.0f;
    float ey = 0.0f;
    oct_encode_unit(nx, ny, nz, &ex, &ey);
    int8_t qx = (int8_t)lrintf(ex * 127.0f);
    int8_t qy = (int8_t)lrintf(ey * 127.0f);
    return ((uint16_t)(uint8_t)qx) | (((uint16_t)(uint8_t)qy) << 8u);
}

void lighting_unpack_oct_snorm8(uint16_t packed, float out_nrm[3]) {
    int8_t qx = (int8_t)(packed & 0xFFu);
    int8_t qy = (int8_t)((packed >> 8u) & 0xFFu);
    oct_decode_unit((float)qx / 127.0f, (float)qy / 127.0f, out_nrm);
}

uint32_t lighting_ssilvb_sector_mask(float alpha_min, float alpha_max) {
    float a0 = clampf(alpha_min, 0.0f, 1.0f);
    float a1 = clampf(alpha_max, 0.0f, 1.0f);
    if (a1 <= a0) {
        return 0u;
    }
    uint32_t b0  = (uint32_t)floorf(a0 * 32.0f);
    uint32_t b1  = (uint32_t)ceilf(a1 * 32.0f);
    if (b0 >= 32u) {
        return 0u;
    }
    if (b1 > 32u) {
        b1 = 32u;
    }
    if (b1 <= b0) {
        return 0u;
    }
    uint32_t cnt = b1 - b0;
    if (cnt >= 32u) {
        return 0xFFFFFFFFu;
    }
    return ((1u << cnt) - 1u) << b0;
}

LightingSsilvbSliceResult lighting_ssilvb_eval_slice(const float center_nrm[3],
                                                     float slice_cos,
                                                     float slice_sin,
                                                     float thickness,
                                                     const LightingSsilvbSample *samples,
                                                     uint32_t sample_count) {
    LightingSsilvbSliceResult res = {0};

    // Slice plane contains view vector V=(0,0,1) and tangent T=(slice_cos, slice_sin, 0).
    // Slice plane normal is P_n = (-slice_sin, slice_cos, 0).
    float pnx = -slice_sin;
    float pny =  slice_cos;
    float ndp = center_nrm[0] * pnx + center_nrm[1] * pny;
    float proj_x = center_nrm[0] - ndp * pnx;
    float proj_y = center_nrm[1] - ndp * pny;
    float proj_z = center_nrm[2];
    float proj_len = sqrtf(proj_x * proj_x + proj_y * proj_y + proj_z * proj_z);
    if (proj_len < 1.0e-5f) {
        res.visibility = 0.0f;
        return res;
    }

    float n_t = (proj_x * slice_cos + proj_y * slice_sin) / proj_len;
    float n_v = proj_z / proj_len;
    // Signed tilt of projected normal relative to V=(0,0,1) in [-pi/2, +pi/2].
    float n_ang = atan2f(n_t, fmaxf(n_v, 1.0e-4f));

    uint32_t vis_mask = 0u;
    float    ind_r    = 0.0f;
    float    ind_g    = 0.0f;
    float    ind_b    = 0.0f;
    float    thick    = fmaxf(thickness, 1.0e-3f);

    for (uint32_t i = 0u; i < sample_count && samples != nullptr; ++i) {
        const LightingSsilvbSample *s = &samples[i];
        float dx = s->delta_view[0];
        float dy = s->delta_view[1];
        float dz_front = s->delta_view[2];
        float dz_back  = dz_front - thick;

        float d_tan = dx * slice_cos + dy * slice_sin;
        float dist2 = dx * dx + dy * dy + dz_front * dz_front;
        if (dist2 < 1.0e-8f) {
            continue;
        }

        // Measure angle theta in [-pi/2, +pi/2] relative to the projected surface normal:
        // theta = 0 along projected normal, -pi/2 along -tangent horizon, +pi/2 along +tangent horizon.
        // In (T, V) slice coordinates, ray direction is (d_tan, dz), so angle from V toward +T is atan2(d_tan, dz)?
        // Careful: when d_tan > 0 and dz == 0, ray is at +pi/2 from V; when dz -> -inf (behind), ray approaches +-pi.
        float ang_f = atan2f(d_tan, dz_front) - n_ang;
        float ang_b = atan2f(d_tan, dz_back)  - n_ang;
        float lo    = fminf(ang_f, ang_b);
        float hi    = fmaxf(ang_f, ang_b);

        float alpha_min = (lo + k_half_pi) / k_pi;
        float alpha_max = (hi + k_half_pi) / k_pi;
        uint32_t hit_bits = lighting_ssilvb_sector_mask(alpha_min, alpha_max);
        uint32_t newly_occluded = hit_bits & ~vis_mask;
        if (newly_occluded != 0u) {
            float sector_w = (float)stdc_count_ones_ui(newly_occluded) * (1.0f / 32.0f);
            float inv_dist = 1.0f / sqrtf(dist2);
            float dir_to_center_x = -dx * inv_dist;
            float dir_to_center_y = -dy * inv_dist;
            float dir_to_center_z = -dz_front * inv_dist;
            float emit_cos = s->normal_view[0] * dir_to_center_x +
                             s->normal_view[1] * dir_to_center_y +
                             s->normal_view[2] * dir_to_center_z;
            // Allow both front-lit bounce and grazing emissive transfer
            float facing = clampf(emit_cos, 0.0f, 1.0f);
            float w = sector_w * facing;
            ind_r += s->radiance[0] * w;
            ind_g += s->radiance[1] * w;
            ind_b += s->radiance[2] * w;
            vis_mask |= hit_bits;
        }
    }

    uint32_t occ_bits = stdc_count_ones_ui(vis_mask);
    uint32_t unocc_lo = 16u - stdc_count_ones_ui(vis_mask & 0x0000FFFFu);
    uint32_t unocc_hi = 16u - stdc_count_ones_ui((vis_mask >> 16u) & 0x0000FFFFu);

    res.vis_mask        = vis_mask;
    res.visibility      = clampf(proj_len * (1.0f - (float)occ_bits * (1.0f / 32.0f)), 0.0f, 1.0f);
    res.bent_tilt       = ((float)unocc_hi - (float)unocc_lo) * (1.0f / 16.0f);
    res.indirect_rgb[0] = ind_r;
    res.indirect_rgb[1] = ind_g;
    res.indirect_rgb[2] = ind_b;
    return res;
}

void lighting_hrc_merge_ray(const float near_rad[3], float near_beta,
                            const float far_rad_a[3], const float far_rad_b[3],
                            float out_rad[3]) {
    float beta = clampf(near_beta, 0.0f, 1.0f);
    for (int c = 0; c < 3; ++c) {
        float far_avg = 0.5f * (far_rad_a[c] + far_rad_b[c]);
        out_rad[c] = near_rad[c] + beta * far_avg;
    }
}

void lighting_gtao_multibounce(float visibility, const float albedo[3], float out_ao_rgb[3]) {
    float v = clampf(visibility, 0.0f, 1.0f);
    for (int c = 0; c < 3; ++c) {
        float rho = clampf(albedo[c], 0.0f, 0.99f);
        // Jimenez et al. analytical multi-bounce polynomial fit
        float a =  2.0404f * rho - 0.3324f;
        float b = -4.7951f * rho + 0.6417f;
        float d =  2.7552f * rho + 0.6903f;
        out_ao_rgb[c] = clampf(fmaxf(v, ((v * a + b) * v + d) * v), 0.0f, 1.0f);
    }
}

static void proxy_quat_norm(float q[4]) {
    float n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if (!isfinite(n2) || n2 < 1.0e-12f) {
        q[0] = 0.0f;
        q[1] = 0.0f;
        q[2] = 0.0f;
        q[3] = 1.0f;
        return;
    }
    float inv = 1.0f / sqrtf(n2);
    q[0] *= inv;
    q[1] *= inv;
    q[2] *= inv;
    q[3] *= inv;
}

static void proxy_quat_from_pose(float pitch_rad, float yaw_rad, float out_q[4]) {
    float hp = pitch_rad * 0.5f;
    float hy = yaw_rad   * 0.5f;
    float sp = sinf(hp), cp = cosf(hp);
    float sy = sinf(hy), cy = cosf(hy);
    // Exact q_y(yaw) * q_x(pitch) matching Ry(yaw) * Rx(pitch)
    out_q[0] =  cy * sp;
    out_q[1] =  sy * cp;
    out_q[2] = -sy * sp;
    out_q[3] =  cy * cp;
    proxy_quat_norm(out_q);
}

static uint32_t proxy_pack_snorm16x2(float a, float b) {
    int32_t qa = (int32_t)lroundf(clampf(a, -1.0f, 1.0f) * 32767.0f);
    int32_t qb = (int32_t)lroundf(clampf(b, -1.0f, 1.0f) * 32767.0f);
    if (qa < -32767) qa = -32767;
    if (qa >  32767) qa =  32767;
    if (qb < -32767) qb = -32767;
    if (qb >  32767) qb =  32767;
    return ((uint32_t)(uint16_t)(int16_t)qa) | (((uint32_t)(uint16_t)(int16_t)qb) << 16u);
}

static void proxy_unpack_quat(const LightingProxy *p, float out_q[4]) {
    if ((p->flags & K_LIGHTING_PROXY_FLAG_QUAT) != 0u) {
        int16_t qx = (int16_t)(uint16_t)(p->trig_pitch & 0xFFFFu);
        int16_t qy = (int16_t)(uint16_t)((p->trig_pitch >> 16u) & 0xFFFFu);
        int16_t qz = (int16_t)(uint16_t)(p->trig_yaw   & 0xFFFFu);
        int16_t qw = (int16_t)(uint16_t)((p->trig_yaw   >> 16u) & 0xFFFFu);
        out_q[0] = (float)qx * (1.0f / 32767.0f);
        out_q[1] = (float)qy * (1.0f / 32767.0f);
        out_q[2] = (float)qz * (1.0f / 32767.0f);
        out_q[3] = (float)qw * (1.0f / 32767.0f);
        proxy_quat_norm(out_q);
        return;
    }
    proxy_quat_from_pose(p->pitch_rad, p->yaw_rad, out_q);
}

static void proxy_quat_rotate(const float q[4], const float v[3], float out_v[3]) {
    float tx = 2.0f * (q[1] * v[2] - q[2] * v[1]);
    float ty = 2.0f * (q[2] * v[0] - q[0] * v[2]);
    float tz = 2.0f * (q[0] * v[1] - q[1] * v[0]);
    out_v[0] = v[0] + q[3] * tx + (q[1] * tz - q[2] * ty);
    out_v[1] = v[1] + q[3] * ty + (q[2] * tx - q[0] * tz);
    out_v[2] = v[2] + q[3] * tz + (q[0] * ty - q[1] * tx);
}

static void proxy_quat_inv_rotate(const float q[4], const float v[3], float out_v[3]) {
    const float qi[4] = { -q[0], -q[1], -q[2], q[3] };
    proxy_quat_rotate(qi, v, out_v);
}

static float proxy_bound_radius_calc(uint32_t kind, float ex, float ey, float ez) {
    if (kind == LIGHTING_PROXY_OBB) {
        return sqrtf(ex * ex + ey * ey + ez * ez) * 1.015f;
    }
    if (kind == LIGHTING_PROXY_TORUS) {
        return (ex + ey) * 1.015f;
    }
    if (kind == LIGHTING_PROXY_CYLINDER || kind == LIGHTING_PROXY_CONE) {
        float rxz = fmaxf(ex, ez);
        return sqrtf(rxz * rxz + ey * ey) * 1.015f;
    }
    return fmaxf(ex, fmaxf(ey, ez)) * 1.015f;
}

static void proxy_write_world_nrm(const float pq[4], const float ln[3], float out_nrm[3]) {
    if (out_nrm == nullptr) {
        return;
    }
    float wn[3];
    proxy_quat_rotate(pq, ln, wn);
    float nlen = sqrtf(wn[0] * wn[0] + wn[1] * wn[1] + wn[2] * wn[2]);
    if (nlen > 1.0e-8f) {
        out_nrm[0] = wn[0] / nlen;
        out_nrm[1] = wn[1] / nlen;
        out_nrm[2] = wn[2] / nlen;
    } else {
        out_nrm[0] = 0.0f;
        out_nrm[1] = 0.0f;
        out_nrm[2] = 1.0f;
    }
}

bool lighting_ray_proxy_interval(const float ro[3], const float rd[3],
                                 float t_min, float t_max,
                                 const LightingProxy *proxy,
                                 float *out_t, float out_nrm[3]) {
    if (proxy == nullptr || t_max <= t_min) {
        return false;
    }
    float rel[3] = {
        ro[0] - proxy->center[0],
        ro[1] - proxy->center[1],
        ro[2] - proxy->center[2],
    };
    float pq[4];
    proxy_unpack_quat(proxy, pq);

    float lo[3];
    float ld[3];
    proxy_quat_inv_rotate(pq, rel, lo);
    proxy_quat_inv_rotate(pq, rd,  ld);

    if (proxy->kind == LIGHTING_PROXY_OBB) {
        float t0 = t_min;
        float t1 = t_max;
        int   hit_axis = -1;
        float hit_sign = 1.0f;

        for (int a = 0; a < 3; ++a) {
            float ext = fmaxf(proxy->extents[a], 1.0e-4f);
            if (fabsf(ld[a]) < 1.0e-8f) {
                if (lo[a] < -ext || lo[a] > ext) {
                    return false;
                }
                continue;
            }
            float inv_d = 1.0f / ld[a];
            float s0    = (-ext - lo[a]) * inv_d;
            float s1    = ( ext - lo[a]) * inv_d;
            float sign0 = -1.0f;
            if (s0 > s1) {
                float tmp = s0;
                s0 = s1;
                s1 = tmp;
                sign0 = 1.0f;
            }
            if (s0 > t0) {
                t0       = s0;
                hit_axis = a;
                hit_sign = sign0;
            }
            if (s1 < t1) {
                t1 = s1;
            }
            if (t0 > t1) {
                return false;
            }
        }
        if (t0 < t_min || t0 > t_max) {
            return false;
        }
        float ln[3] = { 0.0f, 0.0f, 0.0f };
        if (hit_axis >= 0) {
            ln[hit_axis] = hit_sign;
        } else {
            // Ray started inside OBB at t_min: pick closest face normal
            int best_a = 0;
            float best_d = 1.0e30f;
            for (int a = 0; a < 3; ++a) {
                float p = lo[a] + ld[a] * t0;
                float rem = fabsf(proxy->extents[a] - fabsf(p));
                if (rem < best_d) {
                    best_d = rem;
                    best_a = a;
                }
            }
            float p = lo[best_a] + ld[best_a] * t0;
            ln[best_a] = p >= 0.0f ? 1.0f : -1.0f;
        }
        if (out_t != nullptr) {
            *out_t = t0;
        }
        proxy_write_world_nrm(pq, ln, out_nrm);
        return true;
    }

    if (proxy->kind == LIGHTING_PROXY_TORUS) {
        const float R     = fmaxf(proxy->extents[0], 1.0e-3f);
        const float r     = fmaxf(proxy->extents[1], 1.0e-3f);
        const float r_out = R + r;

        float ty0 = t_min;
        float ty1 = t_max;
        if (fabsf(ld[1]) < 1.0e-7f) {
            if (fabsf(lo[1]) > r) {
                return false;
            }
        } else {
            float inv_dy = 1.0f / ld[1];
            float s0 = (-r - lo[1]) * inv_dy;
            float s1 = ( r - lo[1]) * inv_dy;
            if (s0 > s1) { float tmp = s0; s0 = s1; s1 = tmp; }
            ty0 = s0;
            ty1 = s1;
        }

        float tc0 = t_min;
        float tc1 = t_max;
        float qa  = ld[0] * ld[0] + ld[2] * ld[2];
        float qb  = lo[0] * ld[0] + lo[2] * ld[2];
        float qc  = lo[0] * lo[0] + lo[2] * lo[2] - r_out * r_out;
        if (qa < 1.0e-10f) {
            if (qc > 0.0f) {
                return false;
            }
        } else {
            float disc = qb * qb - qa * qc;
            if (disc < 0.0f) {
                return false;
            }
            float root = sqrtf(disc);
            tc0 = (-qb - root) / qa;
            tc1 = (-qb + root) / qa;
        }

        float t_a = fmaxf(t_min, fmaxf(ty0, tc0));
        float t_b = fminf(t_max, fminf(ty1, tc1));
        if (t_a > t_b) {
            return false;
        }

        const float eps = fmaxf(r_out * 5.0e-4f, 1.0e-3f);
        float t = t_a;
        for (int iter = 0; iter < 28; ++iter) {
            float px  = lo[0] + ld[0] * t;
            float py  = lo[1] + ld[1] * t;
            float pz  = lo[2] + ld[2] * t;
            float pxz = sqrtf(px * px + pz * pz);
            float qr  = pxz - R;
            float d   = sqrtf(qr * qr + py * py) - r;
            if (d <= eps) {
                if (out_t != nullptr) {
                    *out_t = t;
                }
                float rc_x = pxz > 1.0e-6f ? (px * (R / pxz)) : R;
                float rc_z = pxz > 1.0e-6f ? (pz * (R / pxz)) : 0.0f;
                const float ln[3] = { px - rc_x, py, pz - rc_z };
                proxy_write_world_nrm(pq, ln, out_nrm);
                return true;
            }
            t += d;
            if (t > t_b) {
                return false;
            }
        }
        return false;
    }

    if (proxy->kind == LIGHTING_PROXY_CYLINDER) {
        const float inv_r[3] = {
            1.0f / fmaxf(proxy->extents[0], 1.0e-4f),
            1.0f / fmaxf(proxy->extents[1], 1.0e-4f),
            1.0f / fmaxf(proxy->extents[2], 1.0e-4f),
        };
        const float so[3] = { lo[0] * inv_r[0], lo[1] * inv_r[1], lo[2] * inv_r[2] };
        const float sd[3] = { ld[0] * inv_r[0], ld[1] * inv_r[1], ld[2] * inv_r[2] };

        float t_cap0  = -1.0e30f;
        float t_cap1  =  1.0e30f;
        float cap_sgn =  1.0f;
        if (fabsf(sd[1]) < 1.0e-8f) {
            if (fabsf(so[1]) > 1.0f) {
                return false;
            }
        } else {
            float inv_dy = 1.0f / sd[1];
            float s0 = (-1.0f - so[1]) * inv_dy;
            float s1 = ( 1.0f - so[1]) * inv_dy;
            cap_sgn = -1.0f;
            if (s0 > s1) { float tmp = s0; s0 = s1; s1 = tmp; cap_sgn = 1.0f; }
            t_cap0 = s0;
            t_cap1 = s1;
        }

        float t_cyl0 = -1.0e30f;
        float t_cyl1 =  1.0e30f;
        float qa = sd[0] * sd[0] + sd[2] * sd[2];
        float qb = so[0] * sd[0] + so[2] * sd[2];
        float qc = so[0] * so[0] + so[2] * so[2] - 1.0f;
        if (qa < 1.0e-10f) {
            if (qc > 0.0f) {
                return false;
            }
        } else {
            float disc = qb * qb - qa * qc;
            if (disc < 0.0f) {
                return false;
            }
            float root = sqrtf(disc);
            t_cyl0 = (-qb - root) / qa;
            t_cyl1 = (-qb + root) / qa;
        }

        float t_enter = fmaxf(t_min, fmaxf(t_cap0, t_cyl0));
        float t_exit  = fminf(t_max, fminf(t_cap1, t_cyl1));
        if (t_enter > t_exit) {
            return false;
        }
        if (out_t != nullptr) {
            *out_t = t_enter;
        }
        float ln[3];
        if (t_cap0 >= t_cyl0 && t_cap0 >= t_min) {
            ln[0] = 0.0f;
            ln[1] = cap_sgn * inv_r[1];
            ln[2] = 0.0f;
        } else if (t_cyl0 >= t_min) {
            float hx = lo[0] + ld[0] * t_enter;
            float hz = lo[2] + ld[2] * t_enter;
            ln[0] = hx * inv_r[0] * inv_r[0];
            ln[1] = 0.0f;
            ln[2] = hz * inv_r[2] * inv_r[2];
        } else {
            float hx = lo[0] + ld[0] * t_enter;
            float hy = lo[1] + ld[1] * t_enter;
            float hz = lo[2] + ld[2] * t_enter;
            float sy = fabsf(hy * inv_r[1]);
            float sr = sqrtf((hx * inv_r[0]) * (hx * inv_r[0]) + (hz * inv_r[2]) * (hz * inv_r[2]));
            if (sy >= sr) {
                ln[0] = 0.0f;
                ln[1] = (hy >= 0.0f ? 1.0f : -1.0f) * inv_r[1];
                ln[2] = 0.0f;
            } else {
                ln[0] = hx * inv_r[0] * inv_r[0];
                ln[1] = 0.0f;
                ln[2] = hz * inv_r[2] * inv_r[2];
            }
        }
        proxy_write_world_nrm(pq, ln, out_nrm);
        return true;
    }

    if (proxy->kind == LIGHTING_PROXY_CONE) {
        const float inv_r[3] = {
            1.0f / fmaxf(proxy->extents[0], 1.0e-4f),
            1.0f / fmaxf(proxy->extents[1], 1.0e-4f),
            1.0f / fmaxf(proxy->extents[2], 1.0e-4f),
        };
        const float so[3] = { lo[0] * inv_r[0], lo[1] * inv_r[1], lo[2] * inv_r[2] };
        const float sd[3] = { ld[0] * inv_r[0], ld[1] * inv_r[1], ld[2] * inv_r[2] };

        float best_t  = t_max + 1.0f;
        bool  hit     = false;
        bool  hit_cap = false;

        float u0 = 0.5f * (1.0f - so[1]);
        float u1 = -0.5f * sd[1];
        float qa = sd[0] * sd[0] + sd[2] * sd[2] - u1 * u1;
        float qb = so[0] * sd[0] + so[2] * sd[2] - u0 * u1;
        float qc = so[0] * so[0] + so[2] * so[2] - u0 * u0;
        if (fabsf(qa) > 1.0e-8f) {
            float disc = qb * qb - qa * qc;
            if (disc >= 0.0f) {
                float root = sqrtf(disc);
                float cand[2] = { (-qb - root) / qa, (-qb + root) / qa };
                for (int k = 0; k < 2; ++k) {
                    float tc = cand[k];
                    if (tc >= t_min && tc <= t_max && tc < best_t) {
                        float yc = so[1] + tc * sd[1];
                        if (yc >= -1.0f && yc <= 1.0f) {
                            best_t  = tc;
                            hit     = true;
                            hit_cap = false;
                        }
                    }
                }
            }
        } else if (fabsf(qb) > 1.0e-8f) {
            float tc = -qc / (2.0f * qb);
            if (tc >= t_min && tc <= t_max && tc < best_t) {
                float yc = so[1] + tc * sd[1];
                if (yc >= -1.0f && yc <= 1.0f) {
                    best_t  = tc;
                    hit     = true;
                    hit_cap = false;
                }
            }
        }

        if (fabsf(sd[1]) > 1.0e-7f) {
            float tc = (-1.0f - so[1]) / sd[1];
            if (tc >= t_min && tc <= t_max && tc < best_t) {
                float px = so[0] + tc * sd[0];
                float pz = so[2] + tc * sd[2];
                if (px * px + pz * pz <= 1.0f) {
                    best_t  = tc;
                    hit     = true;
                    hit_cap = true;
                }
            }
        }

        if (!hit) {
            return false;
        }
        if (out_t != nullptr) {
            *out_t = best_t;
        }
        float ln[3];
        if (hit_cap) {
            ln[0] = 0.0f;
            ln[1] = -inv_r[1];
            ln[2] = 0.0f;
        } else {
            float hx = lo[0] + ld[0] * best_t;
            float hy = lo[1] + ld[1] * best_t;
            float hz = lo[2] + ld[2] * best_t;
            float uh = fmaxf(0.5f * (1.0f - hy * inv_r[1]), 1.0e-4f);
            ln[0] = hx * inv_r[0] * inv_r[0];
            ln[1] = 0.5f * uh * inv_r[1];
            ln[2] = hz * inv_r[2] * inv_r[2];
        }
        proxy_write_world_nrm(pq, ln, out_nrm);
        return true;
    }

    // LIGHTING_PROXY_ELLIPSOID: (x/rx)^2 + (y/ry)^2 + (z/rz)^2 = 1
    float inv_r[3] = {
        1.0f / fmaxf(proxy->extents[0], 1.0e-4f),
        1.0f / fmaxf(proxy->extents[1], 1.0e-4f),
        1.0f / fmaxf(proxy->extents[2], 1.0e-4f),
    };
    float so[3] = { lo[0] * inv_r[0], lo[1] * inv_r[1], lo[2] * inv_r[2] };
    float sd[3] = { ld[0] * inv_r[0], ld[1] * inv_r[1], ld[2] * inv_r[2] };
    float qa    = sd[0] * sd[0] + sd[1] * sd[1] + sd[2] * sd[2];
    if (qa < 1.0e-10f) {
        return false;
    }
    float qb   = so[0] * sd[0] + so[1] * sd[1] + so[2] * sd[2];
    float qc   = so[0] * so[0] + so[1] * so[1] + so[2] * so[2] - 1.0f;
    float disc = qb * qb - qa * qc;
    if (disc < 0.0f) {
        return false;
    }
    float root = sqrtf(disc);
    float t_hit = (-qb - root) / qa;
    if (t_hit < t_min || t_hit > t_max) {
        t_hit = (-qb + root) / qa;
        if (t_hit < t_min || t_hit > t_max) {
            return false;
        }
    }
    if (out_t != nullptr) {
        *out_t = t_hit;
    }
    if (out_nrm != nullptr) {
        float hp[3] = {
            lo[0] + ld[0] * t_hit,
            lo[1] + ld[1] * t_hit,
            lo[2] + ld[2] * t_hit,
        };
        float ln[3] = {
            hp[0] * inv_r[0] * inv_r[0],
            hp[1] * inv_r[1] * inv_r[1],
            hp[2] * inv_r[2] * inv_r[2],
        };
        proxy_write_world_nrm(pq, ln, out_nrm);
    }
    return true;
}

void lighting_proxy_fill_quat(LightingProxy *out, uint32_t kind,
                              const float center[3], const float extents[3],
                              const float rot_q[4], float roughness,
                              const float albedo[3], const float emissive[3]) {
    if (out == nullptr) {
        return;
    }
    const float ex = fmaxf(extents[0], 1.0e-4f);
    const float ey = fmaxf(extents[1], 1.0e-4f);
    const float ez = fmaxf(extents[2], 1.0e-4f);
    const float bound_r = proxy_bound_radius_calc(kind, ex, ey, ez);

    float q[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
    if (rot_q != nullptr) {
        q[0] = rot_q[0];
        q[1] = rot_q[1];
        q[2] = rot_q[2];
        q[3] = rot_q[3];
        proxy_quat_norm(q);
    }
    if (q[3] < 0.0f) {
        q[0] = -q[0];
        q[1] = -q[1];
        q[2] = -q[2];
        q[3] = -q[3];
    }

    *out = (LightingProxy){
        .center           = { center[0], center[1], center[2] },
        .kind             = kind,
        .extents          = { ex, ey, ez },
        .roughness        = clampf(roughness, 0.04f, 1.0f),
        .pitch_rad        = 0.0f,
        .yaw_rad          = 0.0f,
        .alb_f16          = {
            lighting_f32_to_f16(clampf(albedo[0], 0.0f, 1.0f)),
            lighting_f32_to_f16(clampf(albedo[1], 0.0f, 1.0f)),
            lighting_f32_to_f16(clampf(albedo[2], 0.0f, 1.0f)),
        },
        .flags            = K_LIGHTING_PROXY_FLAG_QUAT,
        .emi_f16          = {
            lighting_f32_to_f16(fmaxf(emissive[0], 0.0f)),
            lighting_f32_to_f16(fmaxf(emissive[1], 0.0f)),
            lighting_f32_to_f16(fmaxf(emissive[2], 0.0f)),
        },
        .bound_radius_f16 = lighting_f32_to_f16(bound_r),
        .trig_pitch       = proxy_pack_snorm16x2(q[0], q[1]),
        .trig_yaw         = proxy_pack_snorm16x2(q[2], q[3]),
    };
}

void lighting_proxy_fill(LightingProxy *out, uint32_t kind,
                         const float center[3], const float extents[3],
                         float pitch_rad, float yaw_rad, float roughness,
                         const float albedo[3], const float emissive[3]) {
    if (out == nullptr) {
        return;
    }
    float q[4];
    proxy_quat_from_pose(pitch_rad, yaw_rad, q);
    lighting_proxy_fill_quat(out, kind, center, extents, q, roughness, albedo, emissive);
    out->pitch_rad = pitch_rad;
    out->yaw_rad   = yaw_rad;
}

bool lighting_self_check(void) {
    // 1. IEEE fp16 round-trip check
    uint16_t h1 = lighting_f32_to_f16(0.625f);
    if (fabsf(lighting_f16_to_f32(h1) - 0.625f) > 1.0e-4f) {
        return false;
    }

    // 2. RGB9E5 HDR round-trip check
    uint32_t e5 = lighting_pack_rgb9e5(4.5f, 1.25f, 0.125f);
    float rgb[3] = {0};
    lighting_unpack_rgb9e5(e5, rgb);
    if (fabsf(rgb[0] - 4.5f) > 0.05f || fabsf(rgb[1] - 1.25f) > 0.03f ||
        fabsf(rgb[2] - 0.125f) > 0.02f) {
        return false;
    }

    // 3. Octahedral snorm16 & snorm8 normal codecs
    const float ref_n[3] = { 0.48f, -0.64f, 0.60f };
    float dec16[3] = {0};
    float dec8[3]  = {0};
    lighting_unpack_oct_snorm16(lighting_pack_oct_snorm16(ref_n[0], ref_n[1], ref_n[2]), dec16);
    lighting_unpack_oct_snorm8(lighting_pack_oct_snorm8(ref_n[0], ref_n[1], ref_n[2]), dec8);
    float dot16 = ref_n[0] * dec16[0] + ref_n[1] * dec16[1] + ref_n[2] * dec16[2];
    float dot8  = ref_n[0] * dec8[0]  + ref_n[1] * dec8[1]  + ref_n[2] * dec8[2];
    if (dot16 < 0.9999f || dot8 < 0.995f) {
        return false;
    }

    // 4. 32-Bit SSILVB sector mask & thin-occluder pass-through check
    if (lighting_ssilvb_sector_mask(0.0f, 1.0f) != 0xFFFFFFFFu ||
        lighting_ssilvb_sector_mask(0.0f, 0.5f) != 0x0000FFFFu ||
        lighting_ssilvb_sector_mask(0.5f, 1.0f) != 0xFFFF0000u) {
        return false;
    }

    const float up_n[3] = { 0.0f, 0.0f, 1.0f };
    const LightingSsilvbSample thin_pole = {
        .delta_view  = { 12.0f, 0.0f, 18.0f },
        .normal_view = { -1.0f, 0.0f, 0.0f },
        .radiance    = { 2.0f, 1.0f, 0.5f },
    };
    LightingSsilvbSliceResult sr = lighting_ssilvb_eval_slice(up_n, 1.0f, 0.0f, 6.0f, &thin_pole, 1u);
    if (sr.vis_mask == 0u || sr.vis_mask == 0xFFFFFFFFu ||
        sr.visibility <= 0.5f || sr.visibility >= 1.0f || sr.indirect_rgb[0] <= 0.0f) {
        return false;
    }

    // 5. Split Radiance Cascade interval merge & GTAO multi-bounce check
    const float near_l[3] = { 0.2f, 0.1f, 0.0f };
    const float far_a[3]  = { 0.8f, 0.6f, 0.4f };
    const float far_b[3]  = { 0.4f, 0.2f, 0.4f };
    float merged[3] = {0};
    lighting_hrc_merge_ray(near_l, 0.5f, far_a, far_b, merged);
    if (fabsf(merged[0] - 0.5f) > 1.0e-5f || fabsf(merged[1] - 0.3f) > 1.0e-5f ||
        fabsf(merged[2] - 0.2f) > 1.0e-5f) {
        return false;
    }

    const float alb[3] = { 0.8f, 0.2f, 0.2f };
    float ao_mb[3] = {0};
    lighting_gtao_multibounce(0.5f, alb, ao_mb);
    if (ao_mb[0] <= 0.5f || ao_mb[0] <= ao_mb[1]) {
        return false;
    }

    // 6. Analytical OBB & Ellipsoid interval oracle check
    LightingProxy obb = {0};
    const float c0[3] = { 0.0f, 0.0f, 100.0f };
    const float e0[3] = { 50.0f, 50.0f, 50.0f };
    const float em[3] = { 0.0f, 0.0f, 0.0f };
    lighting_proxy_fill(&obb, LIGHTING_PROXY_OBB, c0, e0, 0.0f, 0.0f, 0.35f, alb, em);
    const float ro[3] = { 0.0f, 0.0f, 250.0f };
    const float rd[3] = { 0.0f, 0.0f, -1.0f };
    float t_hit = 0.0f;
    float n_hit[3] = {0};
    if (!lighting_ray_proxy_interval(ro, rd, 10.0f, 300.0f, &obb, &t_hit, n_hit) ||
        fabsf(t_hit - 100.0f) > 1.0e-3f || n_hit[2] < 0.99f) {
        return false;
    }

    // 7. 1280x720 HRC ray budget invariant check (UMA=107,520, Discrete=431,360)
    if (lighting_compute_hrc_rays(1280u, 720u, LIGHTING_ORACLE_ANALYTICAL_UMA,
                                  nullptr, nullptr, nullptr, nullptr, nullptr) != 107520u ||
        lighting_compute_hrc_rays(1280u, 720u, LIGHTING_ORACLE_DISCRETE_HIGH,
                                  nullptr, nullptr, nullptr, nullptr, nullptr) != 431360u) {
        return false;
    }

    // 8. Octahedral environment codec round-trip + stabilized 4-cascade CSM sanity check
    const float test_d[3] = { 0.35f, -0.52f, 0.779f };
    float oct_uv[2] = {0};
    float oct_dec[3] = {0};
    lighting_oct_env_encode(test_d, oct_uv);
    lighting_oct_env_decode(oct_uv[0], oct_uv[1], oct_dec);
    float dlen = sqrtf(test_d[0] * test_d[0] + test_d[1] * test_d[1] + test_d[2] * test_d[2]);
    float dot_o = (test_d[0] * oct_dec[0] + test_d[1] * oct_dec[1] + test_d[2] * oct_dec[2]) / dlen;
    if (dot_o < 0.9999f) {
        return false;
    }

    LightingCsmPlan plan = {0};
    const LightingCameraParams cam_chk = { .qw = 1.0f, .zoom = 1.0f, .persp = 0.000833f };
    const float sc[3] = { 0.0f, 0.0f, 0.0f };
    float sdir[3] = {0};
    lighting_sun_dir_from_angles(0.82f, 0.97f, sdir);
    lighting_csm_build_plan(sdir, &cam_chk, sc, 600.0f, 2048u, &plan);
    if (plan.cascade_count != K_LIGHTING_CSM_CASCADES || plan.quad_dim != 1024u ||
        !(plan.splits[0] < plan.splits[1] && plan.splits[1] < plan.splits[2] && plan.splits[2] < plan.splits[3])) {
        return false;
    }

    return true;
}

void lighting_light_fill_point(LightingLightGpu *out, const float pos[3], const float color[3],
                               float intensity, float range, float radius, uint32_t entity_id) {
    if (out == nullptr) {
        return;
    }
    *out = (LightingLightGpu){0};
    float intens = isfinite(intensity) ? fmaxf(intensity, 0.0f) : 0.0f;
    float r = (isfinite(range) && range > 1.0f) ? range : fmaxf(sqrtf(fmaxf(intens, 1.0f)) * 18.0f, 120.0f);
    out->pos[0]    = pos != nullptr ? pos[0] : 0.0f;
    out->pos[1]    = pos != nullptr ? pos[1] : 0.0f;
    out->pos[2]    = pos != nullptr ? pos[2] : 0.0f;
    out->range     = r;
    out->dir[2]    = -1.0f;
    out->kind      = LIGHTING_LIGHT_POINT;
    out->color[0]  = (color != nullptr ? fmaxf(color[0], 0.0f) : 1.0f) * intens;
    out->color[1]  = (color != nullptr ? fmaxf(color[1], 0.0f) : 1.0f) * intens;
    out->color[2]  = (color != nullptr ? fmaxf(color[2], 0.0f) : 1.0f) * intens;
    out->inner_cos = -1.0f;
    out->outer_cos = -1.0f;
    out->radius    = isfinite(radius) ? fmaxf(radius, 0.0f) : 0.0f;
    out->flags     = K_LIGHTING_LIGHT_ENABLED | K_LIGHTING_LIGHT_SPECULAR;
    out->entity_id = entity_id;
}

void lighting_light_fill_spot(LightingLightGpu *out, const float pos[3], const float dir[3],
                              const float color[3], float intensity, float range,
                              float inner_rad, float outer_rad, float radius, uint32_t entity_id) {
    if (out == nullptr) {
        return;
    }
    lighting_light_fill_point(out, pos, color, intensity, range, radius, entity_id);
    out->kind = LIGHTING_LIGHT_SPOT;
    float dx = dir != nullptr ? dir[0] : 0.0f;
    float dy = dir != nullptr ? dir[1] : 0.0f;
    float dz = dir != nullptr ? dir[2] : -1.0f;
    float dl = sqrtf(dx * dx + dy * dy + dz * dz);
    if (dl > 1.0e-6f) {
        out->dir[0] = dx / dl;
        out->dir[1] = dy / dl;
        out->dir[2] = dz / dl;
    } else {
        out->dir[0] = 0.0f;
        out->dir[1] = 0.0f;
        out->dir[2] = -1.0f;
    }
    float oc = clampf(outer_rad, 0.02f, k_half_pi - 0.01f);
    float ic = clampf(inner_rad, 0.0f, oc - 0.005f);
    out->inner_cos = cosf(ic);
    out->outer_cos = cosf(oc);
}

void lighting_light_fill_directional(LightingLightGpu *out, const float dir[3],
                                     const float color[3], float intensity, uint32_t entity_id) {
    if (out == nullptr) {
        return;
    }
    *out = (LightingLightGpu){0};
    float intens = isfinite(intensity) ? fmaxf(intensity, 0.0f) : 0.0f;
    float dx = dir != nullptr ? dir[0] : -0.38f;
    float dy = dir != nullptr ? dir[1] : -0.56f;
    float dz = dir != nullptr ? dir[2] : -0.735f;
    float dl = sqrtf(dx * dx + dy * dy + dz * dz);
    if (dl > 1.0e-6f) {
        out->dir[0] = dx / dl;
        out->dir[1] = dy / dl;
        out->dir[2] = dz / dl;
    } else {
        out->dir[2] = -1.0f;
    }
    out->kind      = LIGHTING_LIGHT_DIRECTIONAL;
    out->range     = 1.0e9f;
    out->color[0]  = (color != nullptr ? fmaxf(color[0], 0.0f) : 1.0f) * intens;
    out->color[1]  = (color != nullptr ? fmaxf(color[1], 0.0f) : 1.0f) * intens;
    out->color[2]  = (color != nullptr ? fmaxf(color[2], 0.0f) : 1.0f) * intens;
    out->inner_cos = -1.0f;
    out->outer_cos = -1.0f;
    out->flags     = K_LIGHTING_LIGHT_ENABLED | K_LIGHTING_LIGHT_SPECULAR;
    out->entity_id = entity_id;
}

void lighting_sun_dir_from_angles(float elev_rad, float azim_rad, float out_dir[3]) {
    if (out_dir == nullptr) {
        return;
    }
    float el = clampf(elev_rad, -0.06f, k_half_pi - 0.03f);
    float ce = cosf(el);
    out_dir[0] = ce * cosf(azim_rad);
    out_dir[1] = ce * sinf(azim_rad);
    out_dir[2] = sinf(el);
}

void lighting_sun_color_from_elev(float elev_rad, float out_color[3]) {
    if (out_color == nullptr) {
        return;
    }
    // Physical atmospheric transmittance approximation (Rayleigh + Mie optical airmass)
    float sin_e = clampf(sinf(clampf(elev_rad, 0.01f, k_half_pi)), 0.01f, 1.0f);
    float airmass = 1.0f / (sin_e + 0.15f * powf(sin_e * 57.29578f + 3.885f, -1.253f));
    float tr_r = expf(-0.095f * airmass);
    float tr_g = expf(-0.185f * airmass);
    float tr_b = expf(-0.345f * airmass);
    float fade = clampf((sin_e - 0.01f) / 0.12f, 0.08f, 1.0f);
    float gain = 3.35f * fade;
    out_color[0] = tr_r * gain;
    out_color[1] = tr_g * gain;
    out_color[2] = tr_b * gain;
}

void lighting_oct_env_encode(const float dir[3], float out_uv[2]) {
    if (dir == nullptr || out_uv == nullptr) {
        return;
    }
    float x = dir[0], y = dir[1], z = dir[2];
    float len = sqrtf(x * x + y * y + z * z);
    if (len < 1.0e-8f) {
        out_uv[0] = 0.5f;
        out_uv[1] = 0.5f;
        return;
    }
    x /= len;
    y /= len;
    z /= len;
    float inv_l1 = 1.0f / (fabsf(x) + fabsf(y) + fabsf(z));
    float ex = x * inv_l1;
    float ey = y * inv_l1;
    if (z < 0.0f) {
        float sx = ex >= 0.0f ? 1.0f : -1.0f;
        float sy = ey >= 0.0f ? 1.0f : -1.0f;
        float ox = (1.0f - fabsf(ey)) * sx;
        float oy = (1.0f - fabsf(ex)) * sy;
        ex = ox;
        ey = oy;
    }
    out_uv[0] = clampf(ex * 0.5f + 0.5f, 0.0f, 1.0f);
    out_uv[1] = clampf(ey * 0.5f + 0.5f, 0.0f, 1.0f);
}

void lighting_oct_env_decode(float u, float v, float out_dir[3]) {
    if (out_dir == nullptr) {
        return;
    }
    float ex = u * 2.0f - 1.0f;
    float ey = v * 2.0f - 1.0f;
    float z  = 1.0f - fabsf(ex) - fabsf(ey);
    if (z < 0.0f) {
        float sx = ex >= 0.0f ? 1.0f : -1.0f;
        float sy = ey >= 0.0f ? 1.0f : -1.0f;
        float ox = (1.0f - fabsf(ey)) * sx;
        float oy = (1.0f - fabsf(ex)) * sy;
        ex = ox;
        ey = oy;
    }
    float len = sqrtf(ex * ex + ey * ey + z * z);
    if (len > 1.0e-8f) {
        out_dir[0] = ex / len;
        out_dir[1] = ey / len;
        out_dir[2] = z  / len;
    } else {
        out_dir[0] = 0.0f;
        out_dir[1] = 0.0f;
        out_dir[2] = 1.0f;
    }
}

void lighting_csm_build_plan(const float sun_dir[3],
                             const LightingCameraParams *cam,
                             const float scene_center[3],
                             float scene_radius,
                             uint32_t atlas_dim,
                             LightingCsmPlan *out_plan) {
    if (sun_dir == nullptr || out_plan == nullptr || atlas_dim < 256u) {
        return;
    }
    *out_plan = (LightingCsmPlan){0};

    float slen = sqrtf(sun_dir[0] * sun_dir[0] + sun_dir[1] * sun_dir[1] + sun_dir[2] * sun_dir[2]);
    if (slen < 1.0e-6f) {
        return;
    }
    const float fwd[3] = { -sun_dir[0] / slen, -sun_dir[1] / slen, -sun_dir[2] / slen };
    float ref[3] = { 0.0f, 0.0f, 1.0f };
    if (fabsf(fwd[2]) > 0.98f) {
        ref[1] = 1.0f;
        ref[2] = 0.0f;
    }

    float right[3] = {
        fwd[1] * ref[2] - fwd[2] * ref[1],
        fwd[2] * ref[0] - fwd[0] * ref[2],
        fwd[0] * ref[1] - fwd[1] * ref[0],
    };
    float rlen = sqrtf(right[0] * right[0] + right[1] * right[1] + right[2] * right[2]);
    if (rlen > 1.0e-7f) {
        right[0] /= rlen; right[1] /= rlen; right[2] /= rlen;
    }
    float up[3] = {
        right[1] * fwd[2] - right[2] * fwd[1],
        right[2] * fwd[0] - right[0] * fwd[2],
        right[0] * fwd[1] - right[1] * fwd[0],
    };
    float ulen = sqrtf(up[0] * up[0] + up[1] * up[1] + up[2] * up[2]);
    if (ulen > 1.0e-7f) {
        up[0] /= ulen; up[1] /= ulen; up[2] /= ulen;
    }

    const float sc[3] = {
        scene_center != nullptr ? scene_center[0] : 0.0f,
        scene_center != nullptr ? scene_center[1] : 0.0f,
        scene_center != nullptr ? scene_center[2] : 0.0f,
    };
    const float cam_p[3] = {
        cam != nullptr ? cam->cam_x : sc[0],
        cam != nullptr ? cam->cam_y : sc[1],
        cam != nullptr ? cam->cam_z : sc[2],
    };
    const float zoom = (cam != nullptr && cam->zoom > 1.0e-3f) ? cam->zoom : 1.0f;
    const float z_inv = clampf(1.0f / zoom, 0.12f, 8.0f);
    const float s_rad = clampf(scene_radius, 220.0f, 3600.0f);

    // 4 rotation-invariant concentric cascade radii:
    //   c0: ultra-crisp hero detail around camera focus
    //   c1: mid-range neighborhood
    //   c2: wide foreground + floor shadow catchers
    //   c3: full scene bounding sphere + cast floor shadows
    float r_full = clampf(s_rad + 240.0f, 520.0f, 3800.0f);
    float r0 = clampf(210.0f * z_inv, 140.0f, r_full * 0.34f);
    float r1 = clampf(fmaxf(460.0f * z_inv, r0 * 1.90f), r0 * 1.65f, r_full * 0.58f);
    float r2 = clampf(fmaxf(920.0f * z_inv, r1 * 1.75f), r1 * 1.55f, r_full * 0.84f);
    float r3 = fmaxf(r_full, r2 * 1.25f);
    const float radii[K_LIGHTING_CSM_CASCADES] = { r0, r1, r2, r3 };

    const uint32_t quad_dim = atlas_dim / 2u;
    const float    scene_lz = sc[0] * fwd[0] + sc[1] * fwd[1] + sc[2] * fwd[2];
    const float    z_min    = scene_lz - s_rad - 950.0f;
    const float    z_max    = scene_lz + s_rad + 1050.0f;
    const float    inv_z    = 1.0f / fmaxf(z_max - z_min, 1.0f);
    const float    uv_inset = 2.75f / (float)atlas_dim;

    out_plan->cascade_count = K_LIGHTING_CSM_CASCADES;
    out_plan->quad_dim      = quad_dim;

    for (uint32_t c = 0u; c < K_LIGHTING_CSM_CASCADES; ++c) {
        const float *focus = (c < 3u) ? cam_p : sc;
        const float  half_xy = radii[c];
        const float  texel_w = (2.0f * half_xy) / (float)quad_dim;

        float lx = focus[0] * right[0] + focus[1] * right[1] + focus[2] * right[2];
        float ly = focus[0] * up[0]    + focus[1] * up[1]    + focus[2] * up[2];
        // Texel-snap light-space center to exact texel grid -> 0.00 px edge shimmer on orbit/pan
        float cx = floorf(lx / texel_w + 0.5f) * texel_w;
        float cy = floorf(ly / texel_w + 0.5f) * texel_w;
        float inv_xy = 1.0f / half_xy;

        float *cvp = out_plan->clip_vp[c];
        cvp[0]  =  right[0] * inv_xy;
        cvp[1]  =  right[1] * inv_xy;
        cvp[2]  =  right[2] * inv_xy;
        cvp[3]  = -cx * inv_xy;

        cvp[4]  = -up[0] * inv_xy;
        cvp[5]  = -up[1] * inv_xy;
        cvp[6]  = -up[2] * inv_xy;
        cvp[7]  =  cy * inv_xy;

        cvp[8]  =  fwd[0] * inv_z;
        cvp[9]  =  fwd[1] * inv_z;
        cvp[10] =  fwd[2] * inv_z;
        cvp[11] = -z_min * inv_z;

        cvp[12] = 0.0f;
        cvp[13] = 0.0f;
        cvp[14] = 0.0f;
        cvp[15] = 1.0f;

        // Direct 2x2 atlas UV+Depth matrix for quadrant c: (qx, qy) in {0.0, 0.5}
        const float qx = (float)(c & 1u) * 0.5f;
        const float qy = (float)(c >> 1u) * 0.5f;
        float *avp = out_plan->atlas_vp[c];
        avp[0]  = 0.25f * cvp[0];
        avp[1]  = 0.25f * cvp[1];
        avp[2]  = 0.25f * cvp[2];
        avp[3]  = 0.25f * cvp[3] + qx + 0.25f;

        avp[4]  = 0.25f * cvp[4];
        avp[5]  = 0.25f * cvp[5];
        avp[6]  = 0.25f * cvp[6];
        avp[7]  = 0.25f * cvp[7] + qy + 0.25f;

        avp[8]  = cvp[8];
        avp[9]  = cvp[9];
        avp[10] = cvp[10];
        avp[11] = cvp[11];

        avp[12] = 0.0f;
        avp[13] = 0.0f;
        avp[14] = 0.0f;
        avp[15] = 1.0f;

        out_plan->uv_bounds[c][0] = qx + uv_inset;
        out_plan->uv_bounds[c][1] = qy + uv_inset;
        out_plan->uv_bounds[c][2] = qx + 0.5f - uv_inset;
        out_plan->uv_bounds[c][3] = qy + 0.5f - uv_inset;
        out_plan->splits[c]       = half_xy;
        out_plan->bias[c]         = texel_w * 1.45f;
    }
}

static uint32_t clamp_u32_math(uint32_t v, uint32_t lo, uint32_t hi) {
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

uint32_t lighting_compute_hrc_rays(uint32_t width, uint32_t height,
                                   uint32_t oracle_mode,
                                   uint32_t *out_gi_w, uint32_t *out_gi_h,
                                   uint32_t *out_hrc_w0, uint32_t *out_hrc_h0,
                                   uint32_t out_offsets[K_LIGHTING_MAX_CASCADES]) {
    if (width == 0u || height == 0u) {
        if (out_gi_w != nullptr) *out_gi_w = 0u;
        if (out_gi_h != nullptr) *out_gi_h = 0u;
        if (out_hrc_w0 != nullptr) *out_hrc_w0 = 0u;
        if (out_hrc_h0 != nullptr) *out_hrc_h0 = 0u;
        if (out_offsets != nullptr) {
            for (uint32_t c = 0u; c < K_LIGHTING_MAX_CASCADES; ++c) {
                out_offsets[c] = 0u;
            }
        }
        return 0u;
    }

    uint32_t target_gi_w  = 0u;
    uint32_t target_gi_h  = 0u;
    uint32_t target_hrc_w = 0u;
    uint32_t target_hrc_h = 0u;

    if (oracle_mode == LIGHTING_ORACLE_DISCRETE_HIGH) {
        target_gi_w  = clamp_u32_math((width  * 3u + 3u) / 4u, 64u, 1440u);
        target_gi_h  = clamp_u32_math((height * 3u + 3u) / 4u, 64u, 810u);
        target_hrc_w = clamp_u32_math((width  + 3u) / 4u,      16u, 360u);
        target_hrc_h = clamp_u32_math((height + 3u) / 4u,      16u, 204u);
    } else {
        target_gi_w  = clamp_u32_math((width  + 1u) / 2u,      64u, 960u);
        target_gi_h  = clamp_u32_math((height + 1u) / 2u,      64u, 540u);
        target_hrc_w = clamp_u32_math((width  + 7u) / 8u,      16u, 240u);
        target_hrc_h = clamp_u32_math((height + 7u) / 8u,      16u, 136u);
    }

    uint32_t ray_off = 0u;
    for (uint32_t c = 0u; c < K_LIGHTING_MAX_CASCADES; ++c) {
        uint32_t cw    = target_hrc_w >> c;
        uint32_t ch    = target_hrc_h >> c;
        if (cw == 0u) cw = 1u;
        if (ch == 0u) ch = 1u;
        uint32_t m_cnt = 4u << c;
        if (out_offsets != nullptr) {
            out_offsets[c] = ray_off;
        }
        ray_off += cw * ch * m_cnt;
    }

    if (out_gi_w != nullptr) *out_gi_w = target_gi_w;
    if (out_gi_h != nullptr) *out_gi_h = target_gi_h;
    if (out_hrc_w0 != nullptr) *out_hrc_w0 = target_hrc_w;
    if (out_hrc_h0 != nullptr) *out_hrc_h0 = target_hrc_h;
    return ray_off;
}
