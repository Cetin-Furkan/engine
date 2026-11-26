// Analytical OBB / Ellipsoid Proxy Ray Intersection & Studio Sky Environment Radiance.

float3 lighting_proxy_albedo(LightingProxyGpu p) {
    return float3(
        f16tof32(p.alb_rg & 0xFFFFu),
        f16tof32((p.alb_rg >> 16u) & 0xFFFFu),
        f16tof32(p.alb_b_flags & 0xFFFFu)
    );
}

float3 lighting_proxy_emissive(LightingProxyGpu p) {
    return float3(
        f16tof32(p.emi_rg & 0xFFFFu),
        f16tof32((p.emi_rg >> 16u) & 0xFFFFu),
        f16tof32(p.emi_b_rad & 0xFFFFu)
    );
}

float lighting_proxy_bound_radius(LightingProxyGpu p) {
    float r = f16tof32((p.emi_b_rad >> 16u) & 0xFFFFu);
    if (r > 1.0e-4) {
        return r;
    }
    if (p.kind == k_lighting_proxy_torus) {
        return (p.extents.x + p.extents.y) * 1.02;
    }
    return length(p.extents) * 1.02;
}

float4 lighting_proxy_quat(LightingProxyGpu p) {
    int qx = (int(p.trig_pitch << 16u)) >> 16;
    int qy =  int(p.trig_pitch)         >> 16;
    int qz = (int(p.trig_yaw   << 16u)) >> 16;
    int qw =  int(p.trig_yaw)           >> 16;
    float4 q = float4(float(qx), float(qy), float(qz), float(qw)) * (1.0 / 32767.0);
    float l2 = dot(q, q);
    return l2 > 1.0e-6 ? (q * rsqrt(l2)) : float4(0.0, 0.0, 0.0, 1.0);
}

// Fast exact analytical OBB / Ellipsoid / Torus / Cylinder / Cone proxy ray intersection
// using full 3D unit-quaternion orientation (zero AABB inflation under arbitrary rotation).
bool lighting_ray_proxy(
    float3           ro,
    float3           rd,
    float            t_min,
    float            t_max,
    LightingProxyGpu proxy,
    out float        out_t,
    out float3       out_world_nrm)
{
    out_t         = t_max;
    out_world_nrm = float3(0.0, 0.0, 1.0);

    float3 rel   = ro - proxy.center;
    float  r_sph = lighting_proxy_bound_radius(proxy);
    float  b_sph = dot(rel, rd);
    float  c_sph = dot(rel, rel) - r_sph * r_sph;
    if (c_sph > 0.0 && b_sph > 0.0) {
        return false;
    }
    if (b_sph * b_sph - c_sph < 0.0) {
        return false;
    }
    if (-b_sph > t_max + r_sph || -b_sph < t_min - r_sph) {
        return false;
    }

    float4 pq = lighting_proxy_quat(proxy);
    float3 lo = lighting_q_inv_rotate(pq, rel);
    float3 ld = lighting_q_inv_rotate(pq, rd);

    if (proxy.kind == k_lighting_proxy_obb) {
        float t0 = t_min;
        float t1 = t_max;
        int   hit_axis = -1;
        float hit_sign = 1.0;

        [unroll]
        for (int a = 0; a < 3; ++a) {
            float ext = max(proxy.extents[a], 1.0e-4);
            if (abs(ld[a]) < 1.0e-7) {
                if (lo[a] < -ext || lo[a] > ext) {
                    return false;
                }
            } else {
                float inv_d = 1.0 / ld[a];
                float s0    = (-ext - lo[a]) * inv_d;
                float s1    = ( ext - lo[a]) * inv_d;
                float sgn   = -1.0;
                if (s0 > s1) {
                    float tmp = s0; s0 = s1; s1 = tmp;
                    sgn = 1.0;
                }
                if (s0 > t0) {
                    t0       = s0;
                    hit_axis = a;
                    hit_sign = sgn;
                }
                t1 = min(t1, s1);
                if (t0 > t1) {
                    return false;
                }
            }
        }
        if (t0 < t_min || t0 > t_max) {
            return false;
        }
        float3 ln;
        if (hit_axis == 0)      ln = float3(hit_sign, 0.0, 0.0);
        else if (hit_axis == 1) ln = float3(0.0, hit_sign, 0.0);
        else if (hit_axis == 2) ln = float3(0.0, 0.0, hit_sign);
        else {
            float3 hp  = lo + ld * t0;
            float3 rem = abs(proxy.extents - abs(hp));
            if (rem.x <= rem.y && rem.x <= rem.z)      ln = float3(hp.x >= 0.0 ? 1.0 : -1.0, 0.0, 0.0);
            else if (rem.y <= rem.z)                   ln = float3(0.0, hp.y >= 0.0 ? 1.0 : -1.0, 0.0);
            else                                       ln = float3(0.0, 0.0, hp.z >= 0.0 ? 1.0 : -1.0);
        }
        out_t         = t0;
        out_world_nrm = normalize(lighting_q_rotate(pq, ln));
        return true;
    }

    if (proxy.kind == k_lighting_proxy_torus) {
        float R     = max(proxy.extents.x, 1.0e-3);
        float r     = max(proxy.extents.y, 1.0e-3);
        float r_out = R + r;

        float ty0 = t_min;
        float ty1 = t_max;
        if (abs(ld.y) < 1.0e-7) {
            if (abs(lo.y) > r) {
                return false;
            }
        } else {
            float inv_dy = 1.0 / ld.y;
            float s0 = (-r - lo.y) * inv_dy;
            float s1 = ( r - lo.y) * inv_dy;
            if (s0 > s1) { float tmp = s0; s0 = s1; s1 = tmp; }
            ty0 = s0;
            ty1 = s1;
        }

        float tc0 = t_min;
        float tc1 = t_max;
        float qa  = ld.x * ld.x + ld.z * ld.z;
        float qb  = lo.x * ld.x + lo.z * ld.z;
        float qc  = lo.x * lo.x + lo.z * lo.z - r_out * r_out;
        if (qa < 1.0e-10) {
            if (qc > 0.0) {
                return false;
            }
        } else {
            float disc = qb * qb - qa * qc;
            if (disc < 0.0) {
                return false;
            }
            float root = sqrt(disc);
            tc0 = (-qb - root) / qa;
            tc1 = (-qb + root) / qa;
        }

        float t_a = max(t_min, max(ty0, tc0));
        float t_b = min(t_max, min(ty1, tc1));
        if (t_a > t_b) {
            return false;
        }

        float eps = max(r_out * 5.0e-4, 1.0e-3);
        float t   = t_a;
        for (int iter = 0; iter < 28; ++iter) {
            float3 p   = lo + ld * t;
            float  pxz = length(p.xz);
            float  qr  = pxz - R;
            float  d   = sqrt(qr * qr + p.y * p.y) - r;
            if (d <= eps) {
                float3 ring_c = pxz > 1.0e-6
                              ? float3(p.x * (R / pxz), 0.0, p.z * (R / pxz))
                              : float3(R, 0.0, 0.0);
                float3 ln     = normalize(p - ring_c);
                out_t         = t;
                out_world_nrm = normalize(lighting_q_rotate(pq, ln));
                return true;
            }
            t += d;
            if (t > t_b) {
                return false;
            }
        }
        return false;
    }

    if (proxy.kind == k_lighting_proxy_cylinder) {
        float3 inv_r = 1.0 / max(proxy.extents, float3(1.0e-4));
        float3 so    = lo * inv_r;
        float3 sd    = ld * inv_r;

        float t_cap0  = -1.0e30;
        float t_cap1  =  1.0e30;
        float cap_sgn =  1.0;
        if (abs(sd.y) < 1.0e-7) {
            if (abs(so.y) > 1.0) {
                return false;
            }
        } else {
            float inv_dy = 1.0 / sd.y;
            float s0 = (-1.0 - so.y) * inv_dy;
            float s1 = ( 1.0 - so.y) * inv_dy;
            cap_sgn = -1.0;
            if (s0 > s1) { float tmp = s0; s0 = s1; s1 = tmp; cap_sgn = 1.0; }
            t_cap0 = s0;
            t_cap1 = s1;
        }

        float t_cyl0 = -1.0e30;
        float t_cyl1 =  1.0e30;
        float qa = sd.x * sd.x + sd.z * sd.z;
        float qb = so.x * sd.x + so.z * sd.z;
        float qc = so.x * so.x + so.z * so.z - 1.0;
        if (qa < 1.0e-10) {
            if (qc > 0.0) {
                return false;
            }
        } else {
            float disc = qb * qb - qa * qc;
            if (disc < 0.0) {
                return false;
            }
            float root = sqrt(disc);
            t_cyl0 = (-qb - root) / qa;
            t_cyl1 = (-qb + root) / qa;
        }

        float t_enter = max(t_min, max(t_cap0, t_cyl0));
        float t_exit  = min(t_max, min(t_cap1, t_cyl1));
        if (t_enter > t_exit) {
            return false;
        }
        float3 ln;
        if (t_cap0 >= t_cyl0 && t_cap0 >= t_min) {
            ln = float3(0.0, cap_sgn * inv_r.y, 0.0);
        } else if (t_cyl0 >= t_min) {
            float3 hp = lo + ld * t_enter;
            ln = float3(hp.x * inv_r.x * inv_r.x, 0.0, hp.z * inv_r.z * inv_r.z);
        } else {
            float3 hp = lo + ld * t_enter;
            float  sy = abs(hp.y * inv_r.y);
            float  sr = length(float2(hp.x * inv_r.x, hp.z * inv_r.z));
            ln = (sy >= sr)
               ? float3(0.0, (hp.y >= 0.0 ? 1.0 : -1.0) * inv_r.y, 0.0)
               : float3(hp.x * inv_r.x * inv_r.x, 0.0, hp.z * inv_r.z * inv_r.z);
        }
        out_t         = t_enter;
        out_world_nrm = normalize(lighting_q_rotate(pq, normalize(ln)));
        return true;
    }

    if (proxy.kind == k_lighting_proxy_cone) {
        float3 inv_r = 1.0 / max(proxy.extents, float3(1.0e-4));
        float3 so    = lo * inv_r;
        float3 sd    = ld * inv_r;

        float best_t  = t_max + 1.0;
        bool  hit     = false;
        bool  hit_cap = false;

        float u0 = 0.5 * (1.0 - so.y);
        float u1 = -0.5 * sd.y;
        float qa = sd.x * sd.x + sd.z * sd.z - u1 * u1;
        float qb = so.x * sd.x + so.z * sd.z - u0 * u1;
        float qc = so.x * so.x + so.z * so.z - u0 * u0;
        if (abs(qa) > 1.0e-8) {
            float disc = qb * qb - qa * qc;
            if (disc >= 0.0) {
                float root = sqrt(disc);
                float t0 = (-qb - root) / qa;
                float t1 = (-qb + root) / qa;
                if (t0 >= t_min && t0 <= t_max && t0 < best_t) {
                    float yc = so.y + t0 * sd.y;
                    if (yc >= -1.0 && yc <= 1.0) {
                        best_t  = t0;
                        hit     = true;
                        hit_cap = false;
                    }
                }
                if (t1 >= t_min && t1 <= t_max && t1 < best_t) {
                    float yc = so.y + t1 * sd.y;
                    if (yc >= -1.0 && yc <= 1.0) {
                        best_t  = t1;
                        hit     = true;
                        hit_cap = false;
                    }
                }
            }
        } else if (abs(qb) > 1.0e-8) {
            float tc = -qc / (2.0 * qb);
            if (tc >= t_min && tc <= t_max && tc < best_t) {
                float yc = so.y + tc * sd.y;
                if (yc >= -1.0 && yc <= 1.0) {
                    best_t  = tc;
                    hit     = true;
                    hit_cap = false;
                }
            }
        }

        if (abs(sd.y) > 1.0e-7) {
            float tc = (-1.0 - so.y) / sd.y;
            if (tc >= t_min && tc <= t_max && tc < best_t) {
                float px = so.x + tc * sd.x;
                float pz = so.z + tc * sd.z;
                if (px * px + pz * pz <= 1.0) {
                    best_t  = tc;
                    hit     = true;
                    hit_cap = true;
                }
            }
        }

        if (!hit) {
            return false;
        }
        float3 ln;
        if (hit_cap) {
            ln = float3(0.0, -inv_r.y, 0.0);
        } else {
            float3 hp = lo + ld * best_t;
            float  uh = max(0.5 * (1.0 - hp.y * inv_r.y), 1.0e-4);
            ln = float3(hp.x * inv_r.x * inv_r.x, 0.5 * uh * inv_r.y, hp.z * inv_r.z * inv_r.z);
        }
        out_t         = best_t;
        out_world_nrm = normalize(lighting_q_rotate(pq, normalize(ln)));
        return true;
    }

    float3 inv_r = 1.0 / max(proxy.extents, float3(1.0e-4));
    float3 so    = lo * inv_r;
    float3 sd    = ld * inv_r;
    float  qa    = dot(sd, sd);
    if (qa < 1.0e-10) {
        return false;
    }
    float qb   = dot(so, sd);
    float qc   = dot(so, so) - 1.0;
    float disc = qb * qb - qa * qc;
    if (disc < 0.0) {
        return false;
    }
    float root  = sqrt(disc);
    float t_hit = (-qb - root) / qa;
    if (t_hit < t_min || t_hit > t_max) {
        t_hit = (-qb + root) / qa;
        if (t_hit < t_min || t_hit > t_max) {
            return false;
        }
    }
    float3 hp     = lo + ld * t_hit;
    float3 ln     = normalize(hp * inv_r * inv_r);
    out_t         = t_hit;
    out_world_nrm = normalize(lighting_q_rotate(pq, ln));
    return true;
}

// Studio atmospheric / sky dome radiance (linear HDR) for backdrop, reflections, and HRC sky
float3 lighting_eval_sky_studio(float3 world_dir, float3 sun_dir, float3 sky_top,
                                float3 sky_horizon, float3 sky_ground, float roughness) {
    float z_up = world_dir.z;
    float3 dome;
    if (z_up >= 0.0) {
        float t = pow(clamp(z_up, 0.0, 1.0), lerp(0.58, 1.0, roughness));
        dome = lerp(sky_horizon, sky_top, t);
    } else {
        float t = pow(clamp(-z_up, 0.0, 1.0), lerp(0.55, 1.0, roughness));
        dome = lerp(sky_horizon * 0.68, sky_ground, t);
    }
    float sun_dot = max(dot(world_dir, sun_dir), 0.0);
    float sun_exp = lerp(110.0, 6.0, roughness);
    float sun_amp = lerp(1.45, 0.28, roughness);
    float halo    = pow(sun_dot, 7.0) * 0.22;
    return dome + float3(1.00, 0.90, 0.72) * (pow(sun_dot, sun_exp) * sun_amp + halo);
}

float3 lighting_eval_sky_env_hdr(LightingFrameHeader hdr, float3 world_dir) {
    if (hdr.terrain_dir_bda != 0ull) {
        float3 sun_dir = lighting_terrain_sun_dir();
        float  up      = clamp(world_dir.z * 0.5 + 0.5, 0.0, 1.0);
        float  sun     = pow(max(dot(world_dir, sun_dir), 0.0), 8.0);
        float3 sky     = lerp(float3(0.18, 0.16, 0.14), float3(0.36, 0.46, 0.62), up);
        return sky + float3(0.55, 0.48, 0.36) * sun;
    }
    return lighting_eval_physical_sky(world_dir, lighting_world_sun_dir(), 2.2, false);
}
