#include "gi_studio.h"
#include "lighting/lighting.h"
#include "texture/texture.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static constexpr float k_pi  = 3.14159265358979323846f;
static constexpr float k_tau = 6.28318530717958647692f;

static inline void v3_norm(float v[3]) {
    float l = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (l > 1.0e-6f) {
        float inv = 1.0f / l;
        v[0] *= inv; v[1] *= inv; v[2] *= inv;
    } else {
        v[0] = 0.0f; v[1] = 0.0f; v[2] = 1.0f;
    }
}

static inline void v3_cross(const float a[3], const float b[3], float out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

static inline void push_corner(ScenePbrCorner *out, uint32_t *n, uint32_t cap,
                               const float p[3], const float nrm[3],
                               const float tan[3], float u, float v) {
    if (*n >= cap) return;
    out[(*n)++] = (ScenePbrCorner){
        .x = p[0], .y = p[1], .z = p[2],
        .nx = nrm[0], .ny = nrm[1], .nz = nrm[2],
        .u = u, .v = v,
        .r = 1.0f, .g = 1.0f, .b = 1.0f, .a = 1.0f,
        .tx = tan[0], .ty = tan[1], .tz = tan[2], .tw = 1.0f,
    };
}

static void push_quad(ScenePbrCorner *out, uint32_t *n, uint32_t cap,
                      const float p0[3], const float p1[3],
                      const float p2[3], const float p3[3],
                      const float nrm[3], const float tan[3]) {
    push_corner(out, n, cap, p0, nrm, tan, 0.0f, 0.0f);
    push_corner(out, n, cap, p1, nrm, tan, 1.0f, 0.0f);
    push_corner(out, n, cap, p2, nrm, tan, 1.0f, 1.0f);
    push_corner(out, n, cap, p0, nrm, tan, 0.0f, 0.0f);
    push_corner(out, n, cap, p2, nrm, tan, 1.0f, 1.0f);
    push_corner(out, n, cap, p3, nrm, tan, 0.0f, 1.0f);
}

uint32_t studio_build_box_corners(ScenePbrCorner *out, uint32_t cap) {
    uint32_t n = 0u;
    const float h = 0.5f;
    const float p000[3] = { -h, -h, -h }, p100[3] = {  h, -h, -h };
    const float p110[3] = {  h,  h, -h }, p010[3] = { -h,  h, -h };
    const float p001[3] = { -h, -h,  h }, p101[3] = {  h, -h,  h };
    const float p111[3] = {  h,  h,  h }, p011[3] = { -h,  h,  h };
    const float tx[3] = { 1, 0, 0 }, ty[3] = { 0, 1, 0 };
    const float tnx[3] = { -1, 0, 0 }, tny[3] = { 0, -1, 0 };
    const float nz1[3] = { 0, 0,  1 }, nz0[3] = { 0, 0, -1 };
    const float ny1[3] = { 0,  1, 0 }, ny0[3] = { 0, -1, 0 };
    const float nx1[3] = {  1, 0, 0 }, nx0[3] = { -1, 0, 0 };

    push_quad(out, &n, cap, p001, p101, p111, p011, nz1, tx);   // +Z top
    push_quad(out, &n, cap, p100, p000, p010, p110, nz0, tnx);  // -Z bottom
    push_quad(out, &n, cap, p000, p100, p101, p001, ny0, tx);   // -Y front
    push_quad(out, &n, cap, p110, p010, p011, p111, ny1, tnx);  // +Y back
    push_quad(out, &n, cap, p100, p110, p111, p101, nx1, ty);   // +X right
    push_quad(out, &n, cap, p010, p000, p001, p011, nx0, tny);  // -X left
    return n;
}

uint32_t studio_build_sphere_corners(ScenePbrCorner *out, uint32_t cap,
                                     uint32_t seg_u, uint32_t seg_v, float radius) {
    uint32_t n = 0u;
    for (uint32_t iv = 0u; iv < seg_v; ++iv) {
        const float v0 = (float)iv / (float)seg_v;
        const float v1 = (float)(iv + 1u) / (float)seg_v;
        const float th0 = (v0 - 0.5f) * k_pi;
        const float th1 = (v1 - 0.5f) * k_pi;
        for (uint32_t iu = 0u; iu < seg_u; ++iu) {
            const float u0 = (float)iu / (float)seg_u;
            const float u1 = (float)(iu + 1u) / (float)seg_u;
            const float ph0 = u0 * k_tau;
            const float ph1 = u1 * k_tau;

            float n00[3] = { cosf(th0) * cosf(ph0), cosf(th0) * sinf(ph0), sinf(th0) };
            float n10[3] = { cosf(th0) * cosf(ph1), cosf(th0) * sinf(ph1), sinf(th0) };
            float n11[3] = { cosf(th1) * cosf(ph1), cosf(th1) * sinf(ph1), sinf(th1) };
            float n01[3] = { cosf(th1) * cosf(ph0), cosf(th1) * sinf(ph0), sinf(th1) };

            float t00[3] = { -sinf(ph0), cosf(ph0), 0.0f };
            float t10[3] = { -sinf(ph1), cosf(ph1), 0.0f };

            float p00[3] = { n00[0] * radius, n00[1] * radius, n00[2] * radius };
            float p10[3] = { n10[0] * radius, n10[1] * radius, n10[2] * radius };
            float p11[3] = { n11[0] * radius, n11[1] * radius, n11[2] * radius };
            float p01[3] = { n01[0] * radius, n01[1] * radius, n01[2] * radius };

            if (iv > 0u) {
                push_corner(out, &n, cap, p00, n00, t00, u0 * 2.0f, v0);
                push_corner(out, &n, cap, p10, n10, t10, u1 * 2.0f, v0);
                push_corner(out, &n, cap, p11, n11, t10, u1 * 2.0f, v1);
            }
            if (iv + 1u < seg_v) {
                push_corner(out, &n, cap, p00, n00, t00, u0 * 2.0f, v0);
                push_corner(out, &n, cap, p11, n11, t10, u1 * 2.0f, v1);
                push_corner(out, &n, cap, p01, n01, t00, u0 * 2.0f, v1);
            }
        }
    }
    return n;
}

static void eval_trefoil(float t, float major_r, float out[3]) {
    const float p = 2.0f * t;
    const float q = 3.0f * t;
    const float r = (2.0f + cosf(q)) * (major_r * 0.36f);
    out[0] = r * cosf(p);
    out[1] = r * sinf(p);
    out[2] = sinf(q) * (major_r * 0.42f);
}

uint32_t studio_build_torusknot_corners(ScenePbrCorner *out, uint32_t cap,
                                        uint32_t seg_u, uint32_t seg_v,
                                        float major_r, float minor_r) {
    uint32_t n = 0u;
    const float eps = 1.0e-3f;
    for (uint32_t iu = 0u; iu < seg_u; ++iu) {
        const float u0 = (float)iu / (float)seg_u;
        const float u1 = (float)(iu + 1u) / (float)seg_u;
        float tvals[2] = { u0 * k_tau, u1 * k_tau };
        float C[2][3], T[2][3], N[2][3], B[2][3];
        for (int k = 0; k < 2; ++k) {
            float cm[3], cp[3];
            eval_trefoil(tvals[k], major_r, C[k]);
            eval_trefoil(tvals[k] - eps, major_r, cm);
            eval_trefoil(tvals[k] + eps, major_r, cp);
            T[k][0] = cp[0] - cm[0]; T[k][1] = cp[1] - cm[1]; T[k][2] = cp[2] - cm[2];
            v3_norm(T[k]);
            float up[3] = { 0.0f, 0.0f, 1.0f };
            if (fabsf(T[k][2]) > 0.92f) { up[0] = 1.0f; up[2] = 0.0f; }
            v3_cross(T[k], up, B[k]);
            v3_norm(B[k]);
            v3_cross(B[k], T[k], N[k]);
            v3_norm(N[k]);
        }

        for (uint32_t iv = 0u; iv < seg_v; ++iv) {
            const float v0 = (float)iv / (float)seg_v;
            const float v1 = (float)(iv + 1u) / (float)seg_v;
            const float a0 = v0 * k_tau;
            const float a1 = v1 * k_tau;
            float ca[2] = { cosf(a0), cosf(a1) };
            float sa[2] = { sinf(a0), sinf(a1) };

            float pos[2][2][3], nrm[2][2][3];
            for (int ku = 0; ku < 2; ++ku) {
                for (int kv = 0; kv < 2; ++kv) {
                    for (int c = 0; c < 3; ++c) {
                        nrm[ku][kv][c] = N[ku][c] * ca[kv] + B[ku][c] * sa[kv];
                        pos[ku][kv][c] = C[ku][c] + nrm[ku][kv][c] * minor_r;
                    }
                    v3_norm(nrm[ku][kv]);
                }
            }
            push_corner(out, &n, cap, pos[0][0], nrm[0][0], T[0], u0 * 8.0f, v0 * 2.0f);
            push_corner(out, &n, cap, pos[1][0], nrm[1][0], T[1], u1 * 8.0f, v0 * 2.0f);
            push_corner(out, &n, cap, pos[1][1], nrm[1][1], T[1], u1 * 8.0f, v1 * 2.0f);

            push_corner(out, &n, cap, pos[0][0], nrm[0][0], T[0], u0 * 8.0f, v0 * 2.0f);
            push_corner(out, &n, cap, pos[1][1], nrm[1][1], T[1], u1 * 8.0f, v1 * 2.0f);
            push_corner(out, &n, cap, pos[0][1], nrm[0][1], T[0], u0 * 8.0f, v1 * 2.0f);
        }
    }
    return n;
}

uint32_t studio_build_cylinder_corners(ScenePbrCorner *out, uint32_t cap,
                                       uint32_t seg_u, float radius, float height) {
    uint32_t n = 0u;
    const float z0 = 0.0f, z1 = height;
    const float up[3] = { 0, 0, 1 }, dn[3] = { 0, 0, -1 }, tx[3] = { 1, 0, 0 };
    const float ctop[3] = { 0, 0, z1 }, cbot[3] = { 0, 0, z0 };

    for (uint32_t i = 0u; i < seg_u; ++i) {
        const float u0 = (float)i / (float)seg_u;
        const float u1 = (float)(i + 1u) / (float)seg_u;
        const float a0 = u0 * k_tau, a1 = u1 * k_tau;
        float n0[3] = { cosf(a0), sinf(a0), 0.0f };
        float n1[3] = { cosf(a1), sinf(a1), 0.0f };
        float t0[3] = { -sinf(a0), cosf(a0), 0.0f };
        float t1[3] = { -sinf(a1), cosf(a1), 0.0f };
        float b0[3] = { n0[0] * radius, n0[1] * radius, z0 };
        float b1[3] = { n1[0] * radius, n1[1] * radius, z0 };
        float p0[3] = { n0[0] * radius, n0[1] * radius, z1 };
        float p1[3] = { n1[0] * radius, n1[1] * radius, z1 };

        push_corner(out, &n, cap, b0, n0, t0, u0 * 2.0f, 0.0f);
        push_corner(out, &n, cap, b1, n1, t1, u1 * 2.0f, 0.0f);
        push_corner(out, &n, cap, p1, n1, t1, u1 * 2.0f, 1.0f);
        push_corner(out, &n, cap, b0, n0, t0, u0 * 2.0f, 0.0f);
        push_corner(out, &n, cap, p1, n1, t1, u1 * 2.0f, 1.0f);
        push_corner(out, &n, cap, p0, n0, t0, u0 * 2.0f, 1.0f);

        push_corner(out, &n, cap, ctop, up, tx, 0.5f, 0.5f);
        push_corner(out, &n, cap, p0,   up, tx, 0.5f + 0.5f * n0[0], 0.5f + 0.5f * n0[1]);
        push_corner(out, &n, cap, p1,   up, tx, 0.5f + 0.5f * n1[0], 0.5f + 0.5f * n1[1]);

        push_corner(out, &n, cap, cbot, dn, tx, 0.5f, 0.5f);
        push_corner(out, &n, cap, b1,   dn, tx, 0.5f + 0.5f * n1[0], 0.5f + 0.5f * n1[1]);
        push_corner(out, &n, cap, b0,   dn, tx, 0.5f + 0.5f * n0[0], 0.5f + 0.5f * n0[1]);
    }
    return n;
}

static float vase_radius(float v) {
    // Classical Greek amphora profile (z in [0..145])
    return 24.0f + 22.0f * sinf(v * k_pi) + 10.0f * sinf(v * k_tau - 0.6f) * (1.0f - 0.4f * v);
}

uint32_t studio_build_vase_corners(ScenePbrCorner *out, uint32_t cap,
                                   uint32_t seg_u, uint32_t seg_v) {
    uint32_t n = 0u;
    const float H = 148.0f;
    for (uint32_t iv = 0u; iv < seg_v; ++iv) {
        const float v0 = (float)iv / (float)seg_v;
        const float v1 = (float)(iv + 1u) / (float)seg_v;
        const float r0 = vase_radius(v0), r1 = vase_radius(v1);
        const float dr0 = (vase_radius(fminf(v0 + 0.01f, 1.0f)) - vase_radius(fmaxf(v0 - 0.01f, 0.0f))) / (0.02f * H);
        const float dr1 = (vase_radius(fminf(v1 + 0.01f, 1.0f)) - vase_radius(fmaxf(v1 - 0.01f, 0.0f))) / (0.02f * H);
        const float z0 = v0 * H, z1 = v1 * H;

        for (uint32_t iu = 0u; iu < seg_u; ++iu) {
            const float u0 = (float)iu / (float)seg_u;
            const float u1 = (float)(iu + 1u) / (float)seg_u;
            const float a0 = u0 * k_tau, a1 = u1 * k_tau;
            float c0 = cosf(a0), s0 = sinf(a0);
            float c1 = cosf(a1), s1 = sinf(a1);

            float p00[3] = { c0 * r0, s0 * r0, z0 };
            float p10[3] = { c1 * r0, s1 * r0, z0 };
            float p11[3] = { c1 * r1, s1 * r1, z1 };
            float p01[3] = { c0 * r1, s0 * r1, z1 };

            float n00[3] = { c0, s0, -dr0 }, n10[3] = { c1, s1, -dr0 };
            float n11[3] = { c1, s1, -dr1 }, n01[3] = { c0, s0, -dr1 };
            v3_norm(n00); v3_norm(n10); v3_norm(n11); v3_norm(n01);

            float t0[3] = { -s0, c0, 0.0f };
            float t1[3] = { -s1, c1, 0.0f };

            push_corner(out, &n, cap, p00, n00, t0, u0 * 2.0f, v0);
            push_corner(out, &n, cap, p10, n10, t1, u1 * 2.0f, v0);
            push_corner(out, &n, cap, p11, n11, t1, u1 * 2.0f, v1);
            push_corner(out, &n, cap, p00, n00, t0, u0 * 2.0f, v0);
            push_corner(out, &n, cap, p11, n11, t1, u1 * 2.0f, v1);
            push_corner(out, &n, cap, p01, n01, t0, u0 * 2.0f, v1);
        }
    }
    return n;
}

static uint32_t reg_mat(const float base[3], float rough, float metal,
                        float clearcoat, float cc_rough, float aniso,
                        const float sss[3], const float emit[3]) {
    uint32_t flags = 0u;
    if (clearcoat > 0.01f) flags |= PBR_MAT_FLAG_HAS_CLEARCOAT;
    if (fabsf(aniso) > 0.01f) flags |= PBR_MAT_FLAG_HAS_ANISOTROPY;
    if (sss != nullptr) flags |= PBR_MAT_FLAG_HAS_SSS;

    PbrMaterialGpu m = {
        .base_color_factor  = { base[0], base[1], base[2], 1.0f },
        .emissive_factor    = { emit ? emit[0] : 0.0f, emit ? emit[1] : 0.0f, emit ? emit[2] : 0.0f },
        .metallic_factor    = metal,
        .roughness_factor   = rough,
        .normal_scale       = 1.0f,
        .occlusion_strength = 1.0f,
        .alpha_cutoff       = 0.5f,
        .ior                = 1.5f,
        .uv_cos             = 1.0f,
        .uv_sin             = 0.0f,
        .flags              = flags,
        .uv_offset          = { 0.0f, 0.0f },
        .uv_scale           = { 1.0f, 1.0f },
        .tex_base           = K_TEX_WHITE_SRGB,
        .tex_mr             = K_TEX_WHITE_LINEAR,
        .tex_normal         = K_TEX_FLAT_NORMAL,
        .tex_occ            = K_TEX_WHITE_LINEAR,
        .tex_emissive       = K_TEX_WHITE_SRGB,
        .coat_aniso_packed  = texture_pbr_pack_coat_aniso(clearcoat, cc_rough, aniso, 0.0f),
        .sss_packed         = sss != nullptr ? texture_pbr_pack_sss(sss[0], sss[1], sss[2], 0.65f) : 0u,
    };
    return texture_register_material(&m);
}

static uint32_t upload_corners(const ScenePbrCorner *c, uint32_t count,
                               uint32_t proxy_kind, const float ext[3]) {
    uint32_t mid = scene_register_mesh_pbr(c, count, true, true);
    if (mid != K_SCENE_INVALID_MESH && ext != nullptr) {
        scene_set_mesh_proxy_shape(mid, proxy_kind, ext);
    }
    return mid;
}

static void make_xform(float m[12], float x, float y, float z,
                       float sx, float sy, float sz, float yaw) {
    const float c = cosf(yaw), s = sinf(yaw);
    m[0] =  c * sx; m[1] = -s * sy; m[2]  = 0.0f; m[3]  = x;
    m[4] =  s * sx; m[5] =  c * sy; m[6]  = 0.0f; m[7]  = y;
    m[8] =  0.0f;   m[9] =  0.0f;   m[10] = sz;   m[11] = z;
}

int studio_scene_init(StudioScene *sc) {
    if (sc == nullptr) {
        return -1;
    }
    *sc = (StudioScene){0};

    const uint32_t cap = 32768u;
    ScenePbrCorner *tmp = malloc((size_t)cap * sizeof(*tmp));
    if (tmp == nullptr) {
        return -1;
    }

    const float box_e[3] = { 0.5f, 0.5f, 0.5f };
    uint32_t nb = studio_build_box_corners(tmp, cap);
    sc->mesh_box = upload_corners(tmp, nb, LIGHTING_PROXY_OBB, box_e);

    const float sph_e[3] = { 56.0f, 56.0f, 56.0f };
    uint32_t ns = studio_build_sphere_corners(tmp, cap, 36u, 22u, 56.0f);
    sc->mesh_sphere = upload_corners(tmp, ns, LIGHTING_PROXY_ELLIPSOID, sph_e);

    const float tk_e[3] = { 76.0f, 76.0f, 44.0f };
    uint32_t nt = studio_build_torusknot_corners(tmp, cap, 96u, 18u, 72.0f, 16.5f);
    sc->mesh_torusknot = upload_corners(tmp, nt, LIGHTING_PROXY_ELLIPSOID, tk_e);

    const float cy_e[3] = { 42.0f, 42.0f, 65.0f };
    uint32_t nc = studio_build_cylinder_corners(tmp, cap, 36u, 42.0f, 130.0f);
    sc->mesh_cylinder = upload_corners(tmp, nc, LIGHTING_PROXY_CYLINDER, cy_e);

    const float pd_e[3] = { 58.0f, 58.0f, 36.0f };
    uint32_t np = studio_build_cylinder_corners(tmp, cap, 32u, 58.0f, 72.0f);
    sc->mesh_pedestal = upload_corners(tmp, np, LIGHTING_PROXY_CYLINDER, pd_e);

    const float va_e[3] = { 48.0f, 48.0f, 74.0f };
    uint32_t nv = studio_build_vase_corners(tmp, cap, 36u, 24u);
    sc->mesh_vase = upload_corners(tmp, nv, LIGHTING_PROXY_ELLIPSOID, va_e);

    free(tmp);

    // Rich physically calibrated PBR material suite
    const float c_floor[3]  = { 0.055f, 0.062f, 0.075f }; // Wet obsidian-basalt mirror floor -> vivid SSR!
    const float c_red[3]    = { 0.72f,  0.075f, 0.055f }; // Cornell Crimson GI bounce wall
    const float c_teal[3]   = { 0.055f, 0.56f,  0.46f  }; // Cornell Teal GI bounce wall
    const float c_stone[3]  = { 0.62f,  0.58f,  0.52f  }; // Warm travertine limestone back wall & skylight
    const float c_gold[3]   = { 1.00f,  0.765f, 0.336f }; // Brushed 24K Gold (F82 + Anisotropy)
    const float c_ti[3]     = { 0.76f,  0.78f,  0.82f  }; // Brushed Titanium
    const float c_cu[3]     = { 0.955f, 0.637f, 0.538f }; // Spun Rose Copper
    const float c_car[3]    = { 0.62f,  0.035f, 0.055f }; // Candy Crimson Clearcoat
    const float c_jade[3]   = { 0.12f,  0.48f,  0.28f  }; // Imperial Jade SSS
    const float sss_jade[3] = { 0.20f,  0.92f,  0.48f  };
    const float c_marb[3]   = { 0.84f,  0.82f,  0.78f  }; // Carrara Marble SSS
    const float sss_marb[3] = { 0.96f,  0.84f,  0.72f  };
    const float c_plinth[3] = { 0.10f,  0.11f,  0.13f  };
    const float c_ea[3]     = { 1.00f,  0.65f,  0.22f  };
    const float e_ea[3]     = { 14.0f,  7.2f,   1.8f   };
    const float c_ec[3]     = { 0.24f,  0.86f,  1.00f  };
    const float e_ec[3]     = { 2.2f,   10.5f,  14.0f  };

    sc->mat_floor_ssr  = reg_mat(c_floor,  0.055f, 0.0f,  0.85f, 0.04f, 0.0f,  nullptr,  nullptr);
    sc->mat_wall_red   = reg_mat(c_red,    0.88f,  0.0f,  0.0f,  0.0f,  0.0f,  nullptr,  nullptr);
    sc->mat_wall_teal  = reg_mat(c_teal,   0.88f,  0.0f,  0.0f,  0.0f,  0.0f,  nullptr,  nullptr);
    sc->mat_wall_stone = reg_mat(c_stone,  0.82f,  0.0f,  0.0f,  0.0f,  0.0f,  nullptr,  nullptr);
    sc->mat_gold       = reg_mat(c_gold,   0.22f,  1.0f,  0.0f,  0.0f,  0.84f, nullptr,  nullptr);
    sc->mat_titanium   = reg_mat(c_ti,     0.24f,  1.0f,  0.0f,  0.0f,  0.88f, nullptr,  nullptr);
    sc->mat_copper     = reg_mat(c_cu,     0.20f,  1.0f,  0.0f,  0.0f,  0.76f, nullptr,  nullptr);
    sc->mat_carpaint   = reg_mat(c_car,    0.34f,  0.25f, 1.0f,  0.04f, 0.0f,  nullptr,  nullptr);
    sc->mat_jade       = reg_mat(c_jade,   0.22f,  0.0f,  0.45f, 0.08f, 0.0f,  sss_jade, nullptr);
    sc->mat_marble     = reg_mat(c_marb,   0.28f,  0.0f,  0.30f, 0.12f, 0.0f,  sss_marb, nullptr);
    sc->mat_plinth     = reg_mat(c_plinth, 0.18f,  0.0f,  0.55f, 0.08f, 0.0f,  nullptr,  nullptr);
    sc->mat_emit_amber = reg_mat(c_ea,     0.12f,  0.0f,  0.0f,  0.0f,  0.0f,  nullptr,  e_ea);
    sc->mat_emit_cyan  = reg_mat(c_ec,     0.12f,  0.0f,  0.0f,  0.0f,  0.0f,  nullptr,  e_ec);

    sc->ready = (sc->mesh_box != K_SCENE_INVALID_MESH &&
                 sc->mesh_sphere != K_SCENE_INVALID_MESH &&
                 sc->mesh_torusknot != K_SCENE_INVALID_MESH);
    return sc->ready ? 0 : -1;
}

void studio_scene_shutdown(StudioScene *sc) {
    if (sc != nullptr) {
        *sc = (StudioScene){0};
    }
}

void studio_scene_submit(const StudioScene *sc, float time_s,
                         bool orbit_lights, float bounce_impulse) {
    if (sc == nullptr || !sc->ready) {
        return;
    }
    float m[12];
    uint32_t eid = 1u;

    // 1. Cornell Light Vault Shell (6.8m wide x 6.4m deep x 4.4m tall, open front + sunlit skylight!)
    make_xform(m, 0.0f, 40.0f, -12.0f, 700.0f, 680.0f, 24.0f, 0.0f);
    scene_submit_instance_pbr(sc->mesh_box, m, sc->mat_floor_ssr, 0u, eid++);

    // Left Crimson GI Bounce Wall
    make_xform(m, -340.0f, 40.0f, 220.0f, 24.0f, 680.0f, 440.0f, 0.0f);
    scene_submit_instance_pbr(sc->mesh_box, m, sc->mat_wall_red, 0u, eid++);

    // Right Teal GI Bounce Wall
    make_xform(m,  340.0f, 40.0f, 220.0f, 24.0f, 680.0f, 440.0f, 0.0f);
    scene_submit_instance_pbr(sc->mesh_box, m, sc->mat_wall_teal, 0u, eid++);

    // Rear Limestone Wall + Twin Framing Pilasters
    make_xform(m, 0.0f, 370.0f, 220.0f, 700.0f, 24.0f, 440.0f, 0.0f);
    scene_submit_instance_pbr(sc->mesh_box, m, sc->mat_wall_stone, 0u, eid++);
    make_xform(m, -190.0f, 342.0f, 220.0f, 36.0f, 44.0f, 440.0f, 0.0f);
    scene_submit_instance_pbr(sc->mesh_box, m, sc->mat_wall_stone, 0u, eid++);
    make_xform(m,  190.0f, 342.0f, 220.0f, 36.0f, 44.0f, 440.0f, 0.0f);
    scene_submit_instance_pbr(sc->mesh_box, m, sc->mat_wall_stone, 0u, eid++);

    // Overhead Skylight Ceiling Frame (4 beams leaving a sunlit 320x260 skylight aperture!)
    make_xform(m, -250.0f,  40.0f, 432.0f, 190.0f, 680.0f, 22.0f, 0.0f);
    scene_submit_instance_pbr(sc->mesh_box, m, sc->mat_wall_stone, 0u, eid++);
    make_xform(m,  250.0f,  40.0f, 432.0f, 190.0f, 680.0f, 22.0f, 0.0f);
    scene_submit_instance_pbr(sc->mesh_box, m, sc->mat_wall_stone, 0u, eid++);
    make_xform(m,    0.0f, 275.0f, 432.0f, 340.0f, 210.0f, 22.0f, 0.0f);
    scene_submit_instance_pbr(sc->mesh_box, m, sc->mat_wall_stone, 0u, eid++);
    make_xform(m,    0.0f,-195.0f, 432.0f, 340.0f, 210.0f, 22.0f, 0.0f);
    scene_submit_instance_pbr(sc->mesh_box, m, sc->mat_wall_stone, 0u, eid++);

    // 2. Hero Centerpiece: Obsidian Pedestal + Rotating 24K Anisotropic Gold Trefoil
    make_xform(m, 0.0f, 70.0f, 0.0f, 1.15f, 1.15f, 1.0f, 0.0f);
    scene_submit_instance_pbr(sc->mesh_pedestal, m, sc->mat_plinth, 0u, eid++);
    const float bob = 10.0f * sinf(time_s * 1.4f) + bounce_impulse * 36.0f * sinf(time_s * 14.0f);
    make_xform(m, 0.0f, 70.0f, 168.0f + bob, 1.15f, 1.15f, 1.15f, time_s * 0.55f);
    scene_submit_instance_pbr(sc->mesh_torusknot, m, sc->mat_gold, 0u, eid++);

    // 3. Material Gallery Quartet Flanking the Vault
    // Front-Left: Imperial Jade SSS Sphere (catching crimson wall bounce + skylight!)
    make_xform(m, -185.0f, -65.0f, 56.0f, 1.0f, 1.0f, 1.0f, 0.0f);
    scene_submit_instance_pbr(sc->mesh_sphere, m, sc->mat_jade, 0u, eid++);

    // Front-Right: Candy Crimson Clearcoat Sphere (dual-lobe SSR + specular test!)
    make_xform(m,  185.0f, -65.0f, 56.0f, 1.0f, 1.0f, 1.0f, 0.0f);
    scene_submit_instance_pbr(sc->mesh_sphere, m, sc->mat_carpaint, 0u, eid++);

    // Mid-Left: Brushed Anisotropic Titanium Cylinder
    make_xform(m, -210.0f, 175.0f, 0.0f, 1.05f, 1.05f, 1.25f, time_s * 0.3f);
    scene_submit_instance_pbr(sc->mesh_cylinder, m, sc->mat_titanium, 0u, eid++);

    // Mid-Right: Spun Rose Copper Sphere on Pedestal
    make_xform(m,  210.0f, 175.0f, 0.0f, 0.90f, 0.90f, 0.85f, 0.0f);
    scene_submit_instance_pbr(sc->mesh_pedestal, m, sc->mat_plinth, 0u, eid++);
    make_xform(m,  210.0f, 175.0f, 118.0f, 0.92f, 0.92f, 0.92f, -time_s * 0.4f);
    scene_submit_instance_pbr(sc->mesh_sphere, m, sc->mat_copper, 0u, eid++);

    // Rear Center Alcove: Carrara Marble SSS Classical Amphora Vase
    make_xform(m, 0.0f, 270.0f, 0.0f, 1.0f, 1.0f, 1.0f, 0.0f);
    scene_submit_instance_pbr(sc->mesh_pedestal, m, sc->mat_plinth, 0u, eid++);
    make_xform(m, 0.0f, 270.0f, 72.0f, 1.10f, 1.10f, 1.10f, 0.0f);
    scene_submit_instance_pbr(sc->mesh_vase, m, sc->mat_marble, 0u, eid++);

    // 4. Orbiting Emissive GI Beacons & Analytic Area Lights
    const float ang = orbit_lights ? (time_s * 0.65f) : 0.45f;
    const float lx0 = cosf(ang) * 230.0f;
    const float ly0 = 60.0f + sinf(ang) * 190.0f;
    const float lz0 = 235.0f + 42.0f * sinf(ang * 2.0f);

    const float lx1 = cosf(ang + k_pi) * 230.0f;
    const float ly1 = 60.0f + sinf(ang + k_pi) * 190.0f;
    const float lz1 = 235.0f + 42.0f * cosf(ang * 2.0f);

    make_xform(m, lx0, ly0, lz0, 0.28f, 0.28f, 0.28f, 0.0f);
    scene_submit_instance_pbr(sc->mesh_sphere, m, sc->mat_emit_amber, 0u, eid++);

    make_xform(m, lx1, ly1, lz1, 0.28f, 0.28f, 0.28f, 0.0f);
    scene_submit_instance_pbr(sc->mesh_sphere, m, sc->mat_emit_cyan, 0u, eid++);

    // Submit analytic tiled lights matching the glowing emitters + overhead skylight spot
    const LightingLightGpu l_amber = {
        .pos            = { lx0, ly0, lz0 },
        .range          = 920.0f,
        .dir            = { 0.0f, 0.0f, -1.0f },
        .kind           = LIGHTING_LIGHT_POINT,
        .color          = { 1.00f * 32.0f, 0.62f * 32.0f, 0.24f * 32.0f },
        .radius         = 16.0f,
        .flags          = K_LIGHTING_LIGHT_ENABLED | K_LIGHTING_LIGHT_SPECULAR,
    };
    const LightingLightGpu l_cyan = {
        .pos            = { lx1, ly1, lz1 },
        .range          = 920.0f,
        .dir            = { 0.0f, 0.0f, -1.0f },
        .kind           = LIGHTING_LIGHT_POINT,
        .color          = { 0.24f * 30.0f, 0.84f * 30.0f, 1.00f * 30.0f },
        .radius         = 16.0f,
        .flags          = K_LIGHTING_LIGHT_ENABLED | K_LIGHTING_LIGHT_SPECULAR,
    };
    const LightingLightGpu l_sky_spot = {
        .pos            = { 0.0f, 65.0f, 405.0f },
        .range          = 1100.0f,
        .dir            = { 0.0f, 0.05f, -0.9987f },
        .kind           = LIGHTING_LIGHT_SPOT,
        .color          = { 1.00f * 42.0f, 0.92f * 42.0f, 0.78f * 42.0f },
        .inner_cos      = cosf(0.42f),
        .outer_cos      = cosf(0.86f),
        .radius         = 28.0f,
        .flags          = K_LIGHTING_LIGHT_ENABLED | K_LIGHTING_LIGHT_SPECULAR,
    };
    lighting_submit_light(&l_amber);
    lighting_submit_light(&l_cyan);
    lighting_submit_light(&l_sky_spot);
}
