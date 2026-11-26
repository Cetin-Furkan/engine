// Slang 2026 Compute Split-Sum GGX BRDF Integration LUT (128x128 R16G16_SFLOAT)
// Dispatched lazily once on first 3D frame; paired with Fdez-Aguera multi-scattering.

[[vk::binding(0, 0)]]
RWTexture2D<float2> g_out_lut;

struct BrdfLutPush {
    uint dim;
    uint samples;
    uint pad0;
    uint pad1;
};
[[vk::push_constant]] BrdfLutPush pc;

static const float k_lut_pi = 3.14159265359;

float radical_inverse_vdc(uint bits) {
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return float(bits) * 2.3283064365386963e-10;
}

float2 hammersley_2d(uint i, uint n) {
    return float2(float(i) / float(n), radical_inverse_vdc(i));
}

float3 importance_sample_ggx(float2 xi, float roughness) {
    float a     = roughness * roughness;
    float phi   = 2.0 * k_lut_pi * xi.x;
    float cos_t = sqrt(max((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y), 0.0));
    float sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
    return float3(cos(phi) * sin_t, sin(phi) * sin_t, cos_t);
}

float geom_smith_ibl(float ndv, float ndl, float roughness) {
    float a  = roughness * roughness;
    float k  = (a * a) * 0.5;
    float gv = ndv / max(ndv * (1.0 - k) + k, 1.0e-5);
    float gl = ndl / max(ndl * (1.0 - k) + k, 1.0e-5);
    return gv * gl;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint dim = max(pc.dim, 1u);
    if (tid.x >= dim || tid.y >= dim) {
        return;
    }
    float ndv       = clamp((float(tid.x) + 0.5) / float(dim), 0.002, 1.0);
    float roughness = clamp((float(tid.y) + 0.5) / float(dim), 0.02,  1.0);

    float3 V = float3(sqrt(max(1.0 - ndv * ndv, 0.0)), 0.0, ndv);
    float  scale = 0.0;
    float  bias  = 0.0;
    uint   cnt   = clamp(pc.samples, 32u, 256u);

    for (uint i = 0u; i < cnt; ++i) {
        float2 xi = hammersley_2d(i, cnt);
        float3 H  = importance_sample_ggx(xi, roughness);
        float3 L  = normalize(2.0 * dot(V, H) * H - V);

        float ndl = max(L.z, 0.0);
        float ndh = max(H.z, 0.0);
        float vdh = max(dot(V, H), 0.0);
        if (ndl > 0.0) {
            float G     = geom_smith_ibl(ndv, ndl, roughness);
            float G_vis = (G * vdh) / max(ndh * ndv, 1.0e-5);
            float t     = 1.0 - vdh;
            float t2    = t * t;
            float Fc    = t2 * t2 * t;
            scale += (1.0 - Fc) * G_vis;
            bias  += Fc * G_vis;
        }
    }

    float inv_n = 1.0 / float(cnt);
    g_out_lut[tid.xy] = clamp(float2(scale * inv_n, bias * inv_n), float2(0.0), float2(1.0));
}
