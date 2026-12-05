#include "agg_common.slang"

[[vk::push_constant]] AggGenPush pc;

// Build orthonormal 3x3 rotation from yaw (Y), pitch (X), roll (Z)
void make_euler_basis(float yaw, float pitch, float roll,
                      out float3 c0, out float3 c1, out float3 c2) {
    float cy = cos(yaw),   sy = sin(yaw);
    float cp = cos(pitch), sp = sin(pitch);
    float cr = cos(roll),  sr = sin(roll);

    c0 = float3(cy * cr + sy * sp * sr,  cp * sr, -sy * cr + cy * sp * sr);
    c1 = float3(-cy * sr + sy * sp * cr, cp * cr,  sy * sr + cy * sp * cr);
    c2 = float3(sy * cp,                -sp,       cy * cp);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint s = gid.x;
    if (s >= pc.stone_count) {
        return;
    }

    AggregateSpecGpu   *specs   = (AggregateSpecGpu   *)pc.specs_bda;
    AggregateRecipeGpu *recipes = (AggregateRecipeGpu *)pc.recipes_bda;
    AggregateStatsGpu  *stats   = (AggregateStatsGpu  *)pc.stats_bda;

    AggregateSpecGpu sp = specs[s];
    uint rng = pcg_hash(sp.seed ^ (s * 0x9E3779B9u + 0x517CC1B7u));

    AggregateRecipeGpu rc = (AggregateRecipeGpu)0;

    // 1. Physically stable resting 3D quarry orientation (full 360 yaw + natural resting tilt,
    //    never awkwardly balancing upright on a single pinhead tip!)
    float yaw   = rand_range(rng, -3.14159265, 3.14159265);
    float pitch = 0.0;
    float roll  = 0.0;
    if (sp.geology_kind == AGG_GEO_SLATE_FLAKY || sp.geology_kind == AGG_GEO_QUARTZITE_BLADE ||
        sp.geology_kind == AGG_GEO_RIVER_COBBLE) {
        pitch = rand_range(rng, -0.18, 0.18);
        roll  = rand_range(rng, -0.16, 0.16);
    } else if (sp.geology_kind == AGG_GEO_TRAPROCK_ROD || sp.geology_kind == AGG_GEO_LIMESTONE_BLOCKY) {
        pitch = rand_range(rng, -0.24, 0.24);
        roll  = rand_range(rng, -0.22, 0.22);
    } else {
        pitch = rand_range(rng, -0.44, 0.44);
        roll  = rand_range(rng, -0.44, 0.44);
    }

    float3 c0, c1, c2;
    make_euler_basis(yaw, pitch, roll, c0, c1, c2);
    rc.rot_col0 = float4(c0, 0.0);
    rc.rot_col1 = float4(c1, 0.0);
    rc.rot_col2 = float4(c2, 0.0);

    // Random horizontal wedge taper direction
    float ta = rand_range(rng, -3.14159265, 3.14159265);
    rc.taper_axis = float4(cos(ta), 0.12 * rand_range(rng, -1.0, 1.0), sin(ta), sp.extra.z);
    rc.taper_axis.xyz = normalize(rc.taper_axis.xyz);

    // 2. Generate Geology-Specific Fracture / Cleavage Half-Spaces!
    uint pcnt = clamp(sp.plane_count, 8u, AGG_MAX_PLANES);
    for (uint k = 0u; k < pcnt; ++k) {
        float3 n = float3(0.0, 1.0, 0.0);
        float  d = 1.0;

        if (sp.geology_kind == AGG_GEO_LIMESTONE_BLOCKY && k < 6u) {
            // Orthogonal sedimentary bedding & vertical jointing planes!
            static const float3 k_box[6] = {
                float3( 1, 0, 0), float3(-1, 0, 0),
                float3( 0, 1, 0), float3( 0,-1, 0),
                float3( 0, 0, 1), float3( 0, 0,-1),
            };
            float3 jit = float3(rand_range(rng, -0.22, 0.22),
                                rand_range(rng, -0.16, 0.16),
                                rand_range(rng, -0.22, 0.22));
            n = normalize(k_box[k] + jit);
            d = rand_range(rng, 0.72, 0.96);
        } else if (sp.geology_kind == AGG_GEO_SLATE_FLAKY && k < 2u) {
            // Dominant flat laminar cleavage top & bottom faces!
            float sgn = (k == 0u) ? 1.0 : -1.0;
            n = normalize(float3(rand_range(rng, -0.08, 0.08), sgn, rand_range(rng, -0.08, 0.08)));
            d = rand_range(rng, 0.70, 0.84);
        } else if (sp.geology_kind == AGG_GEO_SLATE_FLAKY) {
            // Steep serrated snap faces around the flaky perimeter!
            float ang = (float(k - 2u) / float(max(pcnt - 2u, 1u))) * 6.2831853 + rand_range(rng, -0.28, 0.28);
            float tilt = rand_range(rng, -0.45, 0.45);
            n = normalize(float3(cos(ang), tilt, sin(ang)));
            d = rand_range(rng, 0.68, 1.04);
        } else if (sp.geology_kind == AGG_GEO_TRAPROCK_ROD && k < 7u) {
            // Prismatic columnar longitudinal faces around X rod axis!
            float ang = (float(k) / 7.0) * 6.2831853 + rand_range(rng, -0.32, 0.32);
            n = normalize(float3(rand_range(rng, -0.16, 0.16), cos(ang), sin(ang)));
            d = rand_range(rng, 0.70, 0.98);
        } else if (sp.geology_kind == AGG_GEO_TRAPROCK_ROD) {
            // Sharp diagonal snapped rod ends!
            float sgn = ((k & 1u) == 0u) ? 1.0 : -1.0;
            n = normalize(float3(sgn * rand_range(rng, 0.75, 1.0),
                                 rand_range(rng, -0.58, 0.58),
                                 rand_range(rng, -0.58, 0.58)));
            d = rand_range(rng, 0.72, 0.98);
        } else if (sp.geology_kind == AGG_GEO_QUARTZITE_BLADE && k < 4u) {
            // Acute converging wedge cleavage faces forming sharp blade bevels!
            float sgnY = ((k & 1u) == 0u) ? 1.0 : -1.0;
            float sgnZ = (k < 2u) ? 0.52 : -0.32;
            n = normalize(float3(rand_range(rng, -0.25, 0.25), sgnY, sgnZ + rand_range(rng, -0.18, 0.18)));
            d = rand_range(rng, 0.66, 0.92);
        } else {
            // Fibonacci-jittered quarry blast cleavage planes -> irregular angular polyhedron!
            float t   = (float(k) + 0.5) / float(pcnt);
            float phi = acos(clamp(1.0 - 2.0 * t, -1.0, 1.0)) + rand_range(rng, -0.32, 0.32);
            float th  = 2.39996323 * float(k) + rand_range(rng, -0.48, 0.48);
            n = normalize(float3(sin(phi) * cos(th), cos(phi), sin(phi) * sin(th)));
            // Wider support distance variation makes genuinely irregular asymmetric stone facets!
            float spread = (sp.geology_kind == AGG_GEO_RIVER_COBBLE) ? 0.16 : 0.32;
            d = rand_range(rng, 0.88 - spread, 0.88 + spread * 0.75);
        }
        rc.planes[k] = float4(n, d);
    }

    // 3. Generate Concave Quarry Spalls & Conchoidal Fracture Scar Centers (unit dir + angular half-width!)
    uint scnt = min(sp.scoop_count, AGG_MAX_SCOOPS);
    for (uint m = 0u; m < scnt; ++m) {
        float t   = (float(m) + 0.5) / float(max(scnt, 1u));
        float phi = acos(clamp(1.0 - 2.0 * t, -1.0, 1.0)) + rand_range(rng, -0.35, 0.35);
        float th  = 2.39996323 * float(m) + rand_range(rng, 0.0, 6.2831853);
        float3 sd = normalize(float3(sin(phi) * cos(th), cos(phi), sin(phi) * sin(th)));

        float chord_w = (sp.geology_kind == AGG_GEO_FLINT_CONCHOIDAL)
                      ? rand_range(rng, 0.56, 0.86)
                      : rand_range(rng, 0.34, 0.56);
        rc.scoops[m] = float4(sd, chord_w);
    }

    recipes[s] = rc;

    // 4. Zero atomic morphometry accumulators for Pass 2 (agg_stats.comp)
    AggregateStatsGpu st = (AggregateStatsGpu)0;
    st.min_x_i  =  2147483640;
    st.max_x_i  = -2147483640;
    st.min_y_i  =  2147483640;
    st.max_y_i  = -2147483640;
    st.min_z_i  =  2147483640;
    st.max_z_i  = -2147483640;
    st.min_ly_i =  2147483640;
    st.max_ly_i = -2147483640;
    stats[s]    = st;
}
