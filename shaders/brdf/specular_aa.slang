// Slang 2026 Kaplanyan & Hill Geometric Specular Anti-Aliasing
// Filters high-frequency geometric & normal-map curvature into perceptual roughness variance
// to eliminate sub-pixel specular sparkle and edge shimmering in both MSAA and VisBuf paths.
// Pure stage-agnostic math (safe in both compute and fragment shaders; fragment callers pass ddx/ddy
// or analytical barycentric derivatives directly).

float brdf_specular_aa_roughness_from_derivs(float perceptual_rgh, float3 dn_dx, float3 dn_dy, float max_var) {
    float r    = clamp(perceptual_rgh, 0.03, 0.99);
    float var  = min(0.45 * (dot(dn_dx, dn_dx) + dot(dn_dy, dn_dy)), max_var);
    float a2   = r * r;
    float a2_f = clamp(a2 + var, 0.0012, 0.9801);
    return sqrt(a2_f);
}
