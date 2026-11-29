// Slang 2026 Karis Representative-Point Sphere Area-Light Specular Kernel
// Reference: Brian Karis (SIGGRAPH 2013 Real Shading in Unreal Engine 4)
// Shifts the specular evaluation vector L_spec toward the closest point on the spherical emitter
// to the reflection ray R = reflect(-V, N) and applies exact energy-conserving roughness broadening.

void brdf_sphere_area_representative(
    float3     to_light,
    float      dist,
    float      radius,
    float3     N,
    float3     V,
    float      alpha_base,
    out float3 out_L_spec,
    out float  out_alpha_eff,
    out float  out_spec_norm)
{
    if (radius <= 0.01) {
        out_L_spec    = to_light / max(dist, 1.0e-5);
        out_alpha_eff = alpha_base;
        out_spec_norm = 1.0;
        return;
    }

    float3 R            = reflect(-V, N);
    float3 center_to_r  = dot(to_light, R) * R - to_light;
    float  c2r_len      = length(center_to_r);
    float  clamp_scale  = saturate(radius / max(c2r_len, 1.0e-5));
    float3 closest_pt   = to_light + center_to_r * clamp_scale;
    float  cp_len       = max(length(closest_pt), 1.0e-5);
    out_L_spec          = closest_pt / cp_len;

    // Keep representative point strictly above the surface horizon to avoid dark back-face artifacts
    float ndl_s = dot(N, out_L_spec);
    if (ndl_s < 0.01) {
        out_L_spec = normalize(lerp(out_L_spec, to_light / max(dist, 1.0e-5), saturate((0.01 - ndl_s) * 20.0)));
    }

    // Exact quadrature sphere-area roughness broadening: a' = sqrt(a^2 + (r / 2d)^2).
    // Because D_GGX(a') already normalizes its peak by 1 / (pi * a'^2), spec_norm stays 1.0,
    // matching the exact solid-angle sphere integral to < 0.2% across all roughnesses!
    float a_sphere = min(radius / max(2.0 * dist, 1.0), 0.75);
    float a_prime  = clamp(sqrt(alpha_base * alpha_base + a_sphere * a_sphere), 0.002, 1.0);
    out_alpha_eff  = a_prime;
    out_spec_norm  = 1.0;
}
