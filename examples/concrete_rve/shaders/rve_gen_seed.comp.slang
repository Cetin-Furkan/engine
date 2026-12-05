#include "rve_common.slang"

[[vk::push_constant]] RveMeshGenPush pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint s = gid.x;
    if (s >= pc.grain_count) {
        return;
    }

    RveGranShapeSpecGpu *specs   = (RveGranShapeSpecGpu *)pc.specs_bda;
    RveGranRecipeGpu    *recipes = (RveGranRecipeGpu    *)pc.recipes_bda;
    RveGranHullGpu      *hulls   = (RveGranHullGpu      *)pc.hulls_bda;

    RveGranShapeSpecGpu *sp = &specs[s];
    uint rng  = pcg_hash(sp->seed ^ (s * 0x9E3779B9u + 0x517CC1B7u));
    uint arch = sp->arch_id;

    RveGranRecipeGpu rc = (RveGranRecipeGpu)0;

    float ta = rand_range(rng, -0.35, 0.35);
    rc.taper_axis = float4(normalize(float3(cos(ta), 0.08 * rand_range(rng, -1.0, 1.0), sin(ta))), sp->extra.z);

    uint pcnt = clamp(sp->plane_count, 8u, RVE_MAX_PLANES);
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

    uint scnt = min(sp->scoop_count, RVE_MAX_SCOOPS);
    [loop]
    for (uint m = 0u; m < scnt; ++m) {
        float t   = (float(m) + 0.5) / float(max(scnt, 1u));
        float phi = acos(clamp(1.0 - 2.0 * t, -1.0, 1.0)) + rand_range(rng, -0.35, 0.35);
        float th  = 2.39996323 * float(m) + rand_range(rng, 0.0, 6.2831853);
        float3 sd = normalize(float3(sin(phi) * cos(th), cos(phi), sin(phi) * sin(th)));
        float cw  = (arch == 6u) ? rand_range(rng, 0.54, 0.80) : rand_range(rng, 0.34, 0.54);
        rc.scoops[m] = float4(sd, cw);
    }

    recipes[s] = rc;

    float3 raw_pts[RVE_HULL_PTS];
    float  max_r = 0.10;
    [loop]
    for (uint k = 0u; k < RVE_HULL_PTS; ++k) {
        float3 u = hull_dir_26(k);
        RveGranSurfacePt pt = eval_gran_surface_raw(sp, &recipes[s], u);
        raw_pts[k] = pt.pos_raw;
        max_r      = max(max_r, length(pt.pos_raw));
    }

    float norm_s = 1.0 / max(max_r * 1.03, 0.10);

    RveGranHullGpu hl;
    [loop]
    for (uint k = 0u; k < RVE_HULL_PTS; ++k) {
        hl.pts[k] = float4(raw_pts[k] * norm_s, 1.0);
    }
    hulls[s] = hl;

    // 128-point Fibonacci sphere quadrature for volume (divergence theorem), unit_area (norm_info.z), sphericity & inertia
    float  vol_sum  = 0.0;
    float  area_sum = 0.0;
    float3 sum_sq   = float3(0.0);
    const float eps = 0.012;

    [loop]
    for (uint q = 0u; q < 128u; ++q) {
        float  y_f = 1.0 - (2.0 * (float(q) + 0.5)) / 128.0;
        float  rad = sqrt(max(1.0 - y_f * y_f, 0.0));
        float  th  = 2.39996323 * float(q);
        float3 uf  = float3(cos(th) * rad, y_f, sin(th) * rad);
        float3 p0  = eval_gran_surface_raw(sp, &recipes[s], uf).pos_raw * norm_s;

        float3 ref_v = (abs(uf.y) < 0.9) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        float3 t1    = normalize(cross(ref_v, uf));
        float3 t2    = normalize(cross(uf, t1));
        float3 u1    = normalize(uf + eps * t1);
        float3 u2    = normalize(uf + eps * t2);
        float3 p1    = eval_gran_surface_raw(sp, &recipes[s], u1).pos_raw * norm_s;
        float3 p2    = eval_gran_surface_raw(sp, &recipes[s], u2).pos_raw * norm_s;
        float3 d1    = p1 - p0;
        float3 d2    = p2 - p0;
        float3 cr    = cross(d1, d2);
        float  inv_eps2 = 1.0 / (eps * eps);
        float  dv_q  = abs(dot(p0, cr)) * inv_eps2;
        vol_sum  += dot(p0, cr) * inv_eps2;
        area_sum += length(cr) * inv_eps2;
        sum_sq   += (p0 * p0) * dv_q;
    }

    float unit_vol   = clamp((4.0 * 3.14159265 / (3.0 * 128.0)) * abs(vol_sum), 0.05, 4.18);
    float unit_area  = clamp(4.0 * 3.14159265 * (area_sum / 128.0), 0.60, 14.0);
    float sphericity = clamp(pow(36.0 * 3.14159265 * unit_vol * unit_vol, 1.0 / 3.0) / unit_area, 0.25, 1.0);

    float  vol_wt_sum = max(abs(vol_sum), 1.0e-8);
    float3 var_xyz    = (sum_sq / vol_wt_sum) * 0.60;
    float  Ix = max(var_xyz.y + var_xyz.z, 0.015);
    float  Iy = max(var_xyz.x + var_xyz.z, 0.015);
    float  Iz = max(var_xyz.x + var_xyz.y, 0.015);

    recipes[s].norm_info        = float4(norm_s, unit_vol, unit_area, sphericity);
    recipes[s].inv_inertia_unit = float4(1.0 / Ix, 1.0 / Iy, 1.0 / Iz, max_r);
}
