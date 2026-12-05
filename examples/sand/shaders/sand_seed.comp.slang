#include "sand_common.slang"

[[vk::push_constant]] SandGenPush pc;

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
    if (s >= pc.grain_count) {
        return;
    }

    SandSpecGpu   *specs   = (SandSpecGpu   *)pc.specs_bda;
    SandRecipeGpu *recipes = (SandRecipeGpu *)pc.recipes_bda;
    SandStatsGpu  *stats   = (SandStatsGpu  *)pc.stats_bda;

    SandSpecGpu sp = specs[s];
    uint rng = pcg_hash(sp.seed ^ (s * 0x9E3779B9u + 0x7F4A7C15u));

    SandRecipeGpu rc = (SandRecipeGpu)0;

    // 1. Physically stable resting pose (full 360 yaw + natural resting tilt on tabletop)
    float yaw   = rand_range(rng, -3.14159265, 3.14159265);
    float pitch = 0.0;
    float roll  = 0.0;
    if (sp.archetype == SAND_MICA_FLAKE || sp.archetype == SAND_SHELL_SHARD || sp.archetype == SAND_DESERT_DUNE) {
        pitch = rand_range(rng, -0.14, 0.14);
        roll  = rand_range(rng, -0.14, 0.14);
    } else if (sp.archetype == SAND_FELDSPAR_LATH || sp.archetype == SAND_SILICA_SPLINTER) {
        pitch = rand_range(rng, -0.20, 0.20);
        roll  = rand_range(rng, -0.22, 0.22);
    } else {
        pitch = rand_range(rng, -0.38, 0.38);
        roll  = rand_range(rng, -0.38, 0.38);
    }

    float3 c0, c1, c2;
    make_euler_basis(yaw, pitch, roll, c0, c1, c2);
    rc.rot_col0 = float4(c0, 0.0);
    rc.rot_col1 = float4(c1, 0.0);
    rc.rot_col2 = float4(c2, 0.0);

    // Taper axis along local X (so elongated splinter tapers toward one sharp tip!)
    float ta = rand_range(rng, -0.35, 0.35);
    rc.taper_axis = float4(normalize(float3(cos(ta), 0.08 * rand_range(rng, -1.0, 1.0), sin(ta))), sp.extra.z);

    // 2. Generate Sand-Archetype-Specific Cleavage / Abrasion Half-Spaces!
    uint pcnt = clamp(sp.plane_count, 8u, SAND_MAX_PLANES);
    [loop]
    for (uint k = 0u; k < pcnt; ++k) {
        float3 n = float3(0.0, 1.0, 0.0);
        float  d = 0.85;

        if (sp.archetype == SAND_LIMESTONE_MSAND && k < 6u) {
            // Classic rhombohedral calcite/limestone cleavage (~75 deg oblique shear!)
            static const float3 k_rhomb[6] = {
                float3( 0.96,  0.22,  0.16), float3(-0.96, -0.22, -0.16),
                float3(-0.18,  0.97,  0.15), float3( 0.18, -0.97, -0.15),
                float3( 0.14, -0.20,  0.97), float3(-0.14,  0.20, -0.97),
            };
            float3 jit = float3(rand_range(rng, -0.14, 0.14),
                                rand_range(rng, -0.14, 0.14),
                                rand_range(rng, -0.14, 0.14));
            n = normalize(k_rhomb[k] + jit);
            d = rand_range(rng, 0.72, 0.94);
        } else if (sp.archetype == SAND_MICA_FLAKE && k < 2u) {
            // Perfect basal (001) parallel mica cleavage sheets!
            float sgn = (k == 0u) ? 1.0 : -1.0;
            n = normalize(float3(rand_range(rng, -0.04, 0.04), sgn, rand_range(rng, -0.04, 0.04)));
            d = rand_range(rng, 0.78, 0.86);
        } else if (sp.archetype == SAND_MICA_FLAKE) {
            // Pseudo-hexagonal 60-degree stepped mica sheet edges!
            float ang  = (float(k - 2u) / float(max(pcnt - 2u, 1u))) * 6.2831853 + rand_range(rng, -0.18, 0.18);
            float tilt = rand_range(rng, -0.15, 0.15);
            n = normalize(float3(cos(ang), tilt, sin(ang)));
            d = rand_range(rng, 0.72, 1.02);
        } else if (sp.archetype == SAND_FELDSPAR_LATH && k < 4u) {
            // Classic 2-direction orthogonal monoclinic feldspar cleavage (001) & (010) along X lath!
            static const float3 k_lath[4] = {
                float3(0.0,  1.0,  0.04), float3(0.0, -1.0, -0.04),
                float3(0.0,  0.05, 1.0 ), float3(0.0, -0.05,-1.0 ),
            };
            float3 jit = float3(rand_range(rng, -0.08, 0.08),
                                rand_range(rng, -0.10, 0.10),
                                rand_range(rng, -0.10, 0.10));
            n = normalize(k_lath[k] + jit);
            d = rand_range(rng, 0.74, 0.94);
        } else if (sp.archetype == SAND_FELDSPAR_LATH) {
            // Jagged snapped ends & angled corner facets of the feldspar lath
            float sgn = ((k & 1u) == 0u) ? 1.0 : -1.0;
            n = normalize(float3(sgn * rand_range(rng, 0.72, 1.0),
                                 rand_range(rng, -0.55, 0.55),
                                 rand_range(rng, -0.55, 0.55)));
            d = rand_range(rng, 0.74, 0.98);
        } else if (sp.archetype == SAND_SHELL_SHARD && k < 2u) {
            // Thin flat shell wall prior to parabolic shell-cup bend!
            float sgn = (k == 0u) ? 1.0 : -1.0;
            n = normalize(float3(rand_range(rng, -0.06, 0.06), sgn, rand_range(rng, -0.06, 0.06)));
            d = 0.78;
        } else if (sp.archetype == SAND_SHELL_SHARD) {
            // Broken irregular carbonate shell perimeter edges
            float ang  = (float(k - 2u) / float(max(pcnt - 2u, 1u))) * 6.2831853 + rand_range(rng, -0.35, 0.35);
            float tilt = rand_range(rng, -0.25, 0.25);
            n = normalize(float3(cos(ang), tilt, sin(ang)));
            d = rand_range(rng, 0.62, 1.04);
        } else if (sp.archetype == SAND_SILICA_SPLINTER && k < 5u) {
            // Acute converging brittle quartz splinter facets along X needle axis!
            float ang = (float(k) / 5.0) * 6.2831853 + rand_range(rng, -0.30, 0.30);
            n = normalize(float3(rand_range(rng, -0.22, 0.22), cos(ang), sin(ang)));
            d = rand_range(rng, 0.68, 0.96);
        } else {
            // Fibonacci-jittered cleavage/abrasion facets across Powers Roundness spectrum
            float t   = (float(k) + 0.5) / float(pcnt);
            float phi = acos(clamp(1.0 - 2.0 * t, -1.0, 1.0)) + rand_range(rng, -0.34, 0.34);
            float th  = 2.39996323 * float(k) + rand_range(rng, -0.45, 0.45);
            n = normalize(float3(sin(phi) * cos(th), cos(phi), sin(phi) * sin(th)));
            float spread = (sp.archetype == SAND_DESERT_DUNE) ? 0.14 : 0.30;
            d = rand_range(rng, 0.86 - spread, 0.86 + spread * 0.72);
        }
        rc.planes[k] = float4(n, d);
    }

    // 3. Concave Micro-Chips / Fracture Dimples
    uint scnt = min(sp.scoop_count, SAND_MAX_SCOOPS);
    [loop]
    for (uint m = 0u; m < scnt; ++m) {
        float t   = (float(m) + 0.5) / float(max(scnt, 1u));
        float phi = acos(clamp(1.0 - 2.0 * t, -1.0, 1.0)) + rand_range(rng, -0.35, 0.35);
        float th  = 2.39996323 * float(m) + rand_range(rng, 0.0, 6.2831853);
        float3 sd = normalize(float3(sin(phi) * cos(th), cos(phi), sin(phi) * sin(th)));
        rc.scoops[m] = float4(sd, rand_range(rng, 0.34, 0.58));
    }

    recipes[s] = rc;

    // 4. Zero atomic morphometry accumulators for Pass 2 (sand_stats.comp)
    SandStatsGpu st = (SandStatsGpu)0;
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
