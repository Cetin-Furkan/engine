// Shared Slang 2026 Vulkan 1.4 Bindless PBR Texture & Material Module.
// Matches PbrMaterialGpu (128B) in include/texture/texture.h byte-for-byte.

static const uint k_pbr_flag_double_sided = 1u << 0u;
static const uint k_pbr_flag_alpha_mask   = 1u << 1u;
static const uint k_pbr_flag_alpha_blend  = 1u << 2u;
static const uint k_pbr_flag_unlit        = 1u << 3u;
static const uint k_pbr_flag_has_tangents = 1u << 4u;
static const uint k_pbr_flag_has_normal   = 1u << 5u;
static const uint k_pbr_flag_has_occ      = 1u << 6u;
static const uint k_pbr_flag_has_base_tex = 1u << 7u;
static const uint k_pbr_flag_has_mr_tex   = 1u << 8u;
static const uint k_pbr_flag_has_emi_tex  = 1u << 9u;
static const uint k_pbr_flag_has_clearcoat  = 1u << 10u;
static const uint k_pbr_flag_has_anisotropy = 1u << 11u;
static const uint k_pbr_flag_has_sss        = 1u << 12u;
static const uint k_pbr_flag_has_pom        = 1u << 13u;

struct PbrMaterialGpu {
    float4 base_color_factor;
    float3 emissive_factor;
    float  metallic_factor;
    float  roughness_factor;
    float  normal_scale;
    float  occlusion_strength;
    float  alpha_cutoff;
    float  ior;
    float  uv_cos;
    float  uv_sin;
    uint   flags;
    float2 uv_offset;
    float2 uv_scale;
    uint   tex_base;
    uint   samp_base;
    uint   tex_mr;
    uint   samp_mr;
    uint   tex_normal;
    uint   samp_normal;
    uint   tex_occ;
    uint   samp_occ;
    uint   tex_emissive;
    uint   samp_emissive;
    uint   coat_aniso_packed;
    uint   sss_packed;
};

void pbr_unpack_coat_aniso(uint packed, out float out_coat, out float out_coat_rgh,
                           out float out_aniso, out float out_aniso_rot) {
    out_coat     = float( packed         & 0xFFu) * (1.0 / 255.0);
    out_coat_rgh = float((packed >>  8u) & 0xFFu) * (1.0 / 255.0);
    int a_s8     = (int(((packed >> 16u) & 0xFFu) << 24u)) >> 24;
    out_aniso    = clamp(float(a_s8) * (1.0 / 127.0), -1.0, 1.0);
    out_aniso_rot = float((packed >> 24u) & 0xFFu) * (6.28318530718 / 255.0);
}

void pbr_unpack_sss(uint packed, out float3 out_sss_col, out float out_sss_str) {
    out_sss_col = float3(
        float( packed         & 0xFFu),
        float((packed >>  8u) & 0xFFu),
        float((packed >> 16u) & 0xFFu)) * (1.0 / 255.0);
    out_sss_str = float((packed >> 24u) & 0xFFu) * (1.0 / 255.0);
}

[[vk::binding(0, 1)]] Texture2D    g_bindless_tex[1024];
[[vk::binding(1, 1)]] SamplerState g_bindless_samp[18];

float2 pbr_transform_uv(float2 uv, PbrMaterialGpu *mat) {
    float2 s = uv * mat->uv_scale;
    float  c = mat->uv_cos;
    float  sn = mat->uv_sin;
    float2 r = float2(s.x * c + s.y * sn,
                     -s.x * sn + s.y * c);
    return r + mat->uv_offset;
}

float2 pbr_transform_duv(float2 duv, PbrMaterialGpu *mat) {
    float2 s = duv * mat->uv_scale;
    float  c = mat->uv_cos;
    float  sn = mat->uv_sin;
    return float2(s.x * c + s.y * sn,
                 -s.x * sn + s.y * c);
}

float4 pbr_sample_tex(uint tex_id, uint samp_id, float2 uv) {
    uint t = min(tex_id, 1023u);
    uint s = min(samp_id, 17u);
    return g_bindless_tex[NonUniformResourceIndex(t)].Sample(
        g_bindless_samp[NonUniformResourceIndex(s)], uv);
}

float4 pbr_sample_tex_grad(uint tex_id, uint samp_id, float2 uv, float2 dux, float2 duy) {
    uint t = min(tex_id, 1023u);
    uint s = min(samp_id, 17u);
    return g_bindless_tex[NonUniformResourceIndex(t)].SampleGrad(
        g_bindless_samp[NonUniformResourceIndex(s)], uv, dux, duy);
}

#ifdef PBR_BINDLESS_SUBGROUP_UNIFORM
// Dynamically-uniform bindless sample (caller MUST guarantee all active subgroup lanes share tex_id & samp_id,
// e.g. inside a WaveReadLaneFirst(pbr_mat_id) dispatch loop). Eliminates per-tap ANV waterfall loops!
float4 pbr_sample_tex_grad_u(uint tex_id, uint samp_id, float2 uv, float2 dux, float2 duy) {
    uint t = WaveReadLaneFirst(min(tex_id, 1023u));
    uint s = WaveReadLaneFirst(min(samp_id, 17u));
    return g_bindless_tex[t].SampleGrad(g_bindless_samp[s], uv, dux, duy);
}
#else
float4 pbr_sample_tex_grad_u(uint tex_id, uint samp_id, float2 uv, float2 dux, float2 duy) {
    return pbr_sample_tex_grad(tex_id, samp_id, uv, dux, duy);
}
#endif

bool pbr_build_tbn(
    float3     view_nrm,
    float3     view_tan,
    float      bitan_sign,
    bool       has_tan,
    float3     dp_dx,
    float3     dp_dy,
    float2     duv_dx,
    float2     duv_dy,
    out float3 out_N,
    out float3 out_T,
    out float3 out_B)
{
    out_N = normalize(view_nrm);
    if (has_tan && dot(view_tan, view_tan) > 1.0e-8) {
        float3 T = view_tan - out_N * dot(out_N, view_tan);
        float  tl2 = dot(T, T);
        if (tl2 > 1.0e-8) {
            out_T = T * rsqrt(tl2);
            out_B = cross(out_N, out_T) * bitan_sign;
            return true;
        }
    }

    // Cotangent-frame fallback when mesh lacks explicit vertex tangents.
    // Vulkan screen-Y points downward (dp_dy points toward -view_y), so det(dp_dx, dp_dy, N)
    // = dot(dp_dx, dp2perp) is negative on front-facing surfaces; restore exact +U/+V sign!
    float3 dp2perp = cross(dp_dy, out_N);
    float3 dp1perp = cross(out_N, dp_dx);
    float3 T = dp2perp * duv_dx.x + dp1perp * duv_dy.x;
    float3 B = dp2perp * duv_dx.y + dp1perp * duv_dy.y;
    float  invmax = max(dot(T, T), dot(B, B));
    if (invmax <= 1.0e-12) {
        out_T = float3(1.0, 0.0, 0.0);
        out_B = float3(0.0, 1.0, 0.0);
        return false;
    }
    float hand = (dot(dp_dx, dp2perp) < 0.0) ? -1.0 : 1.0;
    float s    = rsqrt(invmax) * hand;
    out_T = T * s;
    out_B = B * s;
    return true;
}

float3 pbr_perturb_normal_tbn(
    float3 N,
    float3 T,
    float3 B,
    float2 ts_rg,
    float  normal_scale)
{
    // glTF 2.0 spec: reconstruct unit tangent-space Z BEFORE scaling XY by normal_scale.
    float2 xy_raw = ts_rg * 2.0 - float2(1.0);
    float  z_raw  = sqrt(max(1.0 - dot(xy_raw, xy_raw), 0.0));
    float3 ts_n   = normalize(float3(xy_raw * normal_scale, z_raw));
    return normalize(T * ts_n.x + B * ts_n.y + N * ts_n.z);
}

float3 pbr_perturb_normal(
    float3 view_nrm,
    float3 view_tan,
    float  bitan_sign,
    bool   has_tan,
    float2 ts_rg,
    float  normal_scale,
    float3 dp_dx,
    float3 dp_dy,
    float2 duv_dx,
    float2 duv_dy)
{
    float3 N, T, B;
    if (!pbr_build_tbn(view_nrm, view_tan, bitan_sign, has_tan, dp_dx, dp_dy, duv_dx, duv_dy, N, T, B)) {
        return N;
    }
    return pbr_perturb_normal_tbn(N, T, B, ts_rg, normal_scale);
}
