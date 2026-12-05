#include "gran_common.slang"

[[vk::push_constant]] GranGenPush pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint s = gid.x;
    if (s >= pc.shape_count) {
        return;
    }

    GranShapeSpecGpu *specs   = (GranShapeSpecGpu *)pc.specs_bda;
    GranRecipeGpu    *recipes = (GranRecipeGpu    *)pc.recipes_bda;
    GranHullGpu      *hulls   = (GranHullGpu      *)pc.hulls_bda;

    GranShapeSpecGpu sp_val = specs[s];
    GranShapeSpecGpu *sp    = &sp_val;
    uint rng  = pcg_hash(sp->seed ^ (s * 0x9E3779B9u + 0x517CC1B7u));
    uint arch = sp->arch_id;

    GranRecipeGpu rc = (GranRecipeGpu)0;

    float ta = rand_range(rng, -0.35, 0.35);
    rc.taper_axis = float4(normalize(float3(cos(ta), 0.08 * rand_range(rng, -1.0, 1.0), sin(ta))), sp->extra.z);

    uint pcnt = clamp(sp->plane_count, 8u, GRAN_MAX_PLANES);
    [loop]
    for (uint k = 0u; k < pcnt; ++k) {
        float3 n = float3(0.0, 1.0, 0.0);
        float  d = 0.85;

        if (arch == 2u && k < 6u) {
            static const float3 k_box[6] = {
                float3( 1,0,0), float3(-1,0,0), float3(0, 1,0), float3(0,-1,0), float3(0,0, 1), float3(0,0,-1)
            };
            n = normalize(k_box[k] + float3(rand_range(rng,-0.20,0.20), rand_range(rng,-0.15,0.15), rand_range(rng,-0.20,0.20)));
            d = rand_range(rng, 0.72, 0.94);
        } else if (arch == 11u && k < 6u) {
            static const float3 k_rh[6] = {
                float3( 0.96, 0.22, 0.16), float3(-0.96,-0.22,-0.16),
                float3(-0.18, 0.97, 0.15), float3( 0.18,-0.97,-0.15),
                float3( 0.14,-0.20, 0.97), float3(-0.14, 0.20,-0.97)
            };
            n = normalize(k_rh[k] + float3(rand_range(rng,-0.14,0.14), rand_range(rng,-0.14,0.14), rand_range(rng,-0.14,0.14)));
            d = rand_range(rng, 0.72, 0.94);
        } else if ((arch == 3u || arch == 15u || arch == 17u) && k < 2u) {
            float sgn = (k == 0u) ? 1.0 : -1.0;
            n = normalize(float3(rand_range(rng,-0.06,0.06), sgn, rand_range(rng,-0.06,0.06)));
            d = rand_range(rng, 0.74, 0.84);
        } else if (arch == 3u || arch == 15u || arch == 17u) {
            float ang  = (float(k - 2u) / float(max(pcnt - 2u, 1u))) * 6.2831853 + rand_range(rng, -0.25, 0.25);
            float tilt = rand_range(rng, -0.32, 0.32);
            n = normalize(float3(cos(ang), tilt, sin(ang)));
            d = rand_range(rng, 0.68, 1.02);
        } else if ((arch == 4u || arch == 19u) && k < 6u) {
            float ang = (float(k) / 6.0) * 6.2831853 + rand_range(rng, -0.30, 0.30);
            n = normalize(float3(rand_range(rng,-0.18,0.18), cos(ang), sin(ang)));
            d = rand_range(rng, 0.70, 0.96);
        } else if (arch == 16u && k < 4u) {
            static const float3 k_lt[4] = {
                float3(0, 1, 0.04), float3(0,-1,-0.04), float3(0, 0.04, 1), float3(0,-0.04,-1)
            };
            n = normalize(k_lt[k] + float3(rand_range(rng,-0.08,0.08), rand_range(rng,-0.10,0.10), rand_range(rng,-0.10,0.10)));
            d = rand_range(rng, 0.74, 0.94);
        } else if (arch == 4u || arch == 16u || arch == 19u) {
            float sgn = ((k & 1u) == 0u) ? 1.0 : -1.0;
            n = normalize(float3(sgn * rand_range(rng, 0.74, 1.0), rand_range(rng,-0.55,0.55), rand_range(rng,-0.55,0.55)));
            d = rand_range(rng, 0.72, 0.98);
        } else if (arch == 5u && k < 4u) {
            float sgnY = ((k & 1u) == 0u) ? 1.0 : -1.0;
            float sgnZ = (k < 2u) ? 0.50 : -0.30;
            n = normalize(float3(rand_range(rng,-0.22,0.22), sgnY, sgnZ + rand_range(rng,-0.16,0.16)));
            d = rand_range(rng, 0.66, 0.90);
        } else {
            float t   = (float(k) + 0.5) / float(pcnt);
            float phi = acos(clamp(1.0 - 2.0 * t, -1.0, 1.0)) + rand_range(rng, -0.32, 0.32);
            float th  = 2.39996323 * float(k) + rand_range(rng, -0.46, 0.46);
            n = normalize(float3(sin(phi) * cos(th), cos(phi), sin(phi) * sin(th)));
            float spread = (arch == 7u || arch == 14u) ? 0.14 : 0.28;
            d = rand_range(rng, 0.86 - spread, 0.86 + spread * 0.72);
        }
        rc.planes[k] = float4(n, d);
    }

    uint scnt = min(sp->scoop_count, GRAN_MAX_SCOOPS);
    [loop]
    for (uint m = 0u; m < scnt; ++m) {
        float t   = (float(m) + 0.5) / float(max(scnt, 1u));
        float phi = acos(clamp(1.0 - 2.0 * t, -1.0, 1.0)) + rand_range(rng, -0.35, 0.35);
        float th  = 2.39996323 * float(m) + rand_range(rng, 0.0, 6.2831853);
        float3 sd = normalize(float3(sin(phi) * cos(th), cos(phi), sin(phi) * sin(th)));
        float cw  = (arch == 6u) ? rand_range(rng, 0.54, 0.80) : rand_range(rng, 0.34, 0.54);
        rc.scoops[m] = float4(sd, cw);
    }

    // Evaluate all 26 Zingg-aligned extreme surface feature directions to measure exact max_r!
    float3 raw_pts[GRAN_HULL_PTS];
    float  max_r = 0.10;
    [loop]
    for (uint k = 0u; k < GRAN_HULL_PTS; ++k) {
        float3 u = hull_dir_26(k);
        GranSurfacePt pt = eval_gran_surface_raw_val(sp_val, rc, u);
        raw_pts[k] = pt.pos_raw;
        max_r      = max(max_r, length(pt.pos_raw));
    }

    float norm_s = 1.0 / max(max_r * 1.03, 0.10);

    if (pc.hulls_bda != 0u) {
        GranHullGpu hl;
        [loop]
        for (uint k = 0u; k < GRAN_HULL_PTS; ++k) {
            hl.pts[k] = float4(raw_pts[k] * norm_s, 1.0);
        }
        hulls[s] = hl;
    }

    // 64-point uniform Fibonacci sphere solid-volume & inertia quadrature using exact anisotropic Jacobian:
    //   dV_q = r_poly(u)^3 * tfac_y * tfac_z * (sx * sy * sz) * norm_s^3  (shell bend is volume-preserving shear)
    float  dv_sum   = 0.0;
    float3 sum_sq_v = float3(0.0);
    float  det_base = sp_val.zingg_scale.x * sp_val.zingg_scale.y * sp_val.zingg_scale.z * (norm_s * norm_s * norm_s);
    float  wedge_q  = sp_val.extra.z;
    [loop]
    for (uint q = 0u; q < 64u; ++q) {
        float  y_f = 1.0 - (2.0 * (float(q) + 0.5)) / 64.0;
        float  rad = sqrt(max(1.0 - y_f * y_f, 0.0));
        float  th  = 2.39996323 * float(q);
        float3 uf  = float3(cos(th) * rad, y_f, sin(th) * rad);
        float  r_p = eval_poly_radius_val(sp_val, rc, uf).r;
        float  tf_y = 1.0;
        float  tf_z = 1.0;
        if (abs(wedge_q) > 0.001) {
            float tf = clamp(1.0 + wedge_q * dot(uf, rc.taper_axis.xyz), 0.20, 1.48);
            tf_y = tf;
            tf_z = lerp(1.0, tf, 0.45);
        }
        float3 pf  = eval_gran_surface_raw_val(sp_val, rc, uf).pos_raw * norm_s;
        float  dvq = (r_p * r_p * r_p) * tf_y * tf_z * det_base;
        dv_sum    += dvq;
        sum_sq_v  += (pf * pf) * dvq;
    }
    float  unit_vol = clamp((4.0 / 3.0) * 3.14159265 * (dv_sum / 64.0), 0.06, 4.18);
    float3 var_xyz  = (sum_sq_v / max(dv_sum, 1.0e-8)) * 0.60;
    float  Ix = max(var_xyz.y + var_xyz.z, 0.04);
    float  Iy = max(var_xyz.x + var_xyz.z, 0.04);
    float  Iz = max(var_xyz.x + var_xyz.y, 0.04);

    rc.norm_info        = float4(norm_s, unit_vol, 0.0, 0.0);
    rc.inv_inertia_unit = float4(1.0 / Ix, 1.0 / Iy, 1.0 / Iz, max_r);

    if (pc.recipes_bda != 0u) {
        recipes[s] = rc;
    }

    // MLA-Shape: Project exact polyhedral SDF zero-surface onto Degree-4 Real SH (512-pt refined LS)
    // and absorb the exact 26-pt FP16 hull vertices into GranMlaShapeGpu
    if (pc.mla_shapes_bda != 0u) {
        float c_acc[25];
        [unroll]
        for (uint k = 0u; k < 25u; ++k) {
            c_acc[k] = 0.0;
        }
        float beta      = max(sp->shape_params.x, 4.0);
        float round_pad = (beta < 25.0) ? (0.48 / beta) : 0.0;

        float r_max_un = 0.25;
        float w_q      = (4.0 * 3.14159265) / 512.0;

        [loop]
        for (uint iter = 0u; iter < 6u; ++iter) {
            float c_delta[25];
            [unroll]
            for (uint k = 0u; k < 25u; ++k) {
                c_delta[k] = 0.0;
            }
            [loop]
            for (uint q = 0u; q < 512u; ++q) {
                float  y_f = 1.0 - (2.0 * (float(q) + 0.5)) / 512.0;
                float  rad = sqrt(max(1.0 - y_f * y_f, 0.0));
                float  th  = 2.39996323 * float(q);
                float3 uf  = float3(cos(th) * rad, y_f, sin(th) * rad);

                float r_bound = 2.5;
                [loop]
                for (uint kp = 0u; kp < pcnt; ++kp) {
                    float4 pl = rc.planes[kp];
                    float  du = dot(uf, pl.xyz);
                    if (du > 1.0e-4) {
                        float d_eff = max(pl.w - round_pad, 0.12);
                        r_bound = min(r_bound, d_eff / du);
                    }
                }
                r_bound = clamp(r_bound, 0.18, 2.2);
                if (iter == 0u) {
                    r_max_un = max(r_max_un, r_bound);
                }

                float Y[25];
                eval_sh_l4_basis(uf, Y);
                float r_cur = 0.0;
                if (iter > 0u) {
                    [unroll]
                    for (uint k = 0u; k < 25u; ++k) {
                        r_cur += c_acc[k] * Y[k];
                    }
                }
                float res = r_bound - r_cur;
                [unroll]
                for (uint k = 0u; k < 25u; ++k) {
                    c_delta[k] += w_q * res * Y[k];
                }
            }
            [unroll]
            for (uint k = 0u; k < 25u; ++k) {
                c_acc[k] += c_delta[k];
            }
        }

        c_acc[0] += 0.015 / 0.2820947918;
        float s_l3 = 0.0, s_l4 = 0.0;
        [unroll] for (uint k = 9u;  k < 16u; ++k) s_l3 += c_acc[k] * c_acc[k];
        [unroll] for (uint k = 16u; k < 25u; ++k) s_l4 += c_acc[k] * c_acc[k];
        float delta_34 = sqrt((7.0 / 12.5663706) * s_l3) + sqrt((9.0 / 12.5663706) * s_l4) + 0.008;

        float3 e_dir_a = max(sp->zingg_scale.xyz * norm_s, float3(0.08));
        float  e_sc_a  = 0.01;
        float3 max_abs = float3(0.05);
        [loop]
        for (uint k = 0u; k < GRAN_HULL_PTS; ++k) {
            float3 hp = raw_pts[k] * norm_s;
            max_abs = max(max_abs, abs(hp));
            e_sc_a  = max(e_sc_a, length(hp / e_dir_a));
        }
        [loop]
        for (uint q = 0u; q < 512u; ++q) {
            float  y_f = 1.0 - (2.0 * (float(q) + 0.5)) / 512.0;
            float  rad = sqrt(max(1.0 - y_f * y_f, 0.0));
            float  th  = 2.39996323 * float(q);
            float3 uf  = float3(cos(th) * rad, y_f, sin(th) * rad);
            float  Y[25]; eval_sh_l4_basis(uf, Y);
            float  r_sh = 0.0;
            [unroll] for (uint k = 0u; k < 25u; ++k) r_sh += c_acc[k] * Y[k];
            float3 p_un = uf * max(r_sh, 0.18);
            if (abs(sp->extra.z) > 0.001) {
                float tf = clamp(1.0 + sp->extra.z * dot(uf, rc.taper_axis.xyz), 0.20, 1.48);
                p_un.y *= tf; p_un.z *= lerp(1.0, tf, 0.45);
            }
            float3 p_raw = p_un * sp->zingg_scale.xyz;
            if (sp->arch_id == 17u && abs(sp->extra.x) > 0.001) {
                p_raw.y += sp->extra.x * (p_raw.x * p_raw.x + 0.52 * p_raw.z * p_raw.z - 0.28);
            }
            float3 pu = p_raw * norm_s;
            max_abs = max(max_abs, abs(pu));
            e_sc_a  = max(e_sc_a, length(pu / e_dir_a));
        }
        float3 ell_A = max(e_dir_a * (e_sc_a * 1.03), float3(0.05));

        float3 e_dir_b = max(max_abs, float3(0.05));
        float  e_sc_b  = 0.01;
        [loop]
        for (uint k = 0u; k < GRAN_HULL_PTS; ++k) {
            e_sc_b = max(e_sc_b, length((raw_pts[k] * norm_s) / e_dir_b));
        }
        [loop]
        for (uint q = 0u; q < 512u; ++q) {
            float  y_f = 1.0 - (2.0 * (float(q) + 0.5)) / 512.0;
            float  rad = sqrt(max(1.0 - y_f * y_f, 0.0));
            float  th  = 2.39996323 * float(q);
            float3 uf  = float3(cos(th) * rad, y_f, sin(th) * rad);
            float  Y[25]; eval_sh_l4_basis(uf, Y);
            float  r_sh = 0.0;
            [unroll] for (uint k = 0u; k < 25u; ++k) r_sh += c_acc[k] * Y[k];
            float3 p_un = uf * max(r_sh, 0.18);
            if (abs(sp->extra.z) > 0.001) {
                float tf = clamp(1.0 + sp->extra.z * dot(uf, rc.taper_axis.xyz), 0.20, 1.48);
                p_un.y *= tf; p_un.z *= lerp(1.0, tf, 0.45);
            }
            float3 p_raw = p_un * sp->zingg_scale.xyz;
            if (sp->arch_id == 17u && abs(sp->extra.x) > 0.001) {
                p_raw.y += sp->extra.x * (p_raw.x * p_raw.x + 0.52 * p_raw.z * p_raw.z - 0.28);
            }
            e_sc_b = max(e_sc_b, length((p_raw * norm_s) / e_dir_b));
        }
        float3 ell_B = max(e_dir_b * (e_sc_b * 1.03), float3(0.05));

        float  vol_a = ell_A.x * ell_A.y * ell_A.z;
        float  vol_b = ell_B.x * ell_B.y * ell_B.z;
        float3 ell   = (vol_b < vol_a) ? ell_B : ell_A;

        GranMlaShapeGpu msh = (GranMlaShapeGpu)0;
        [unroll]
        for (uint k = 0u; k < 12u; ++k) {
            msh.c_sh_pk[k] = pack_f16x2(c_acc[2u * k + 0u], c_acc[2u * k + 1u]);
        }
        msh.c_sh_pk[12] = pack_f16x2(c_acc[24], delta_34);
        msh.c_sh_pk[13] = pack_f16x2(r_max_un * 1.08, ell.z);

        msh.zingg_norm = float4(sp->zingg_scale.x, sp->zingg_scale.y, sp->zingg_scale.z, norm_s);
        msh.inv_I_vol  = float4(1.0 / Ix, 1.0 / Iy, 1.0 / Iz, unit_vol);
        msh.params_q   = float4(sp->density, sp->friction_mu, sp->extra.x, sp->extra.z);
        msh.taper_q    = float4(rc.taper_axis.x, rc.taper_axis.y, rc.taper_axis.z, round_pad);
        msh.arch_flags = (sp->arch_id & 0xFFu) | ((sp->is_sand & 1u) << 8u);
        msh.pad0       = pack_f16x2(ell.x, ell.y);

        [loop]
        for (uint k = 0u; k < GRAN_HULL_PTS; ++k) {
            float3 hp = raw_pts[k] * norm_s;
            int ix = clamp(int(round(hp.x * 32767.0)), -32767, 32767);
            int iy = clamp(int(round(hp.y * 32767.0)), -32767, 32767);
            int iz = clamp(int(round(hp.z * 32767.0)), -32767, 32767);
            uint b0 = 3u * k;
            if ((b0 & 1u) == 0u) {
                msh.hull_i16_pk[b0 >> 1u]        = (uint(ix) & 0xFFFFu) | ((uint(iy) & 0xFFFFu) << 16u);
                msh.hull_i16_pk[(b0 >> 1u) + 1u] = (uint(iz) & 0xFFFFu);
            } else {
                msh.hull_i16_pk[b0 >> 1u]       |= ((uint(ix) & 0xFFFFu) << 16u);
                msh.hull_i16_pk[(b0 >> 1u) + 1u] = (uint(iy) & 0xFFFFu) | ((uint(iz) & 0xFFFFu) << 16u);
            }
        }

        GranMlaShapeGpu *mla_shapes = (GranMlaShapeGpu *)pc.mla_shapes_bda;
        mla_shapes[s] = msh;
    }
}
