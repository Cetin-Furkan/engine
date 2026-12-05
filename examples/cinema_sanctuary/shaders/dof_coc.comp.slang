#include "cinema_common.slang"

[[vk::binding(0, 0)]] Sampler2D           g_hdr_in;
[[vk::binding(1, 0)]] Sampler2D           g_depth_in;
[[vk::binding(2, 0)]] RWTexture2D<float4> g_coc_hdr_out; // half-res rgb = HDR, a = signed CoC (-near, +far) in half-res px

struct CocPush {
    uint64_t ubo_bda;
    uint     half_w;
    uint     half_h;
};
[[vk::push_constant]] CocPush pc;

// Linearize Reverse-Z perspective depth (z_ndc = near*far / (d*(far-near)) - near/(far-near) -> simple exact formula)
static inline float linearize_revz(float z_ndc, float near_z, float far_z) {
    // Reverse-Z matrix with P[2][2] = near/(far-near), P[2][3] = near*far/(far-near) -> z_ndc = (near*d + near*far - near*d)/(d*(far-near))?
    // Our matrix uses standard Reverse-Z: z_ndc = near / d (infinite far) OR exact finite Reverse-Z:
    // z_ndc = near * (far - d) / (d * (far - near))  =>  d = (near * far) / (near + z_ndc * (far - near))
    float denom = near_z + saturate(z_ndc) * (far_z - near_z);
    return (near_z * far_z) / max(denom, 1.0e-5);
}

[shader("compute")]
[numthreads(16, 4, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.half_w || tid.y >= pc.half_h) {
        return;
    }
    CinemaFrameUbo *ubo = (CinemaFrameUbo *)pc.ubo_bda;
    float2 inv_half = 1.0 / float2(float(pc.half_w), float(pc.half_h));
    float2 uv       = (float2(tid.xy) + 0.5) * inv_half;

    // Sample 2x2 full-res footprint (max-depth = closest Reverse-Z for near foreground flowers!)
    float2 q = inv_half * 0.25;
    float3 c0 = g_hdr_in.SampleLevel(uv + float2(-q.x, -q.y), 0.0).rgb;
    float3 c1 = g_hdr_in.SampleLevel(uv + float2( q.x, -q.y), 0.0).rgb;
    float3 c2 = g_hdr_in.SampleLevel(uv + float2(-q.x,  q.y), 0.0).rgb;
    float3 c3 = g_hdr_in.SampleLevel(uv + float2( q.x,  q.y), 0.0).rgb;

    float d0 = g_depth_in.SampleLevel(uv + float2(-q.x, -q.y), 0.0).r;
    float d1 = g_depth_in.SampleLevel(uv + float2( q.x, -q.y), 0.0).r;
    float d2 = g_depth_in.SampleLevel(uv + float2(-q.x,  q.y), 0.0).r;
    float d3 = g_depth_in.SampleLevel(uv + float2( q.x,  q.y), 0.0).r;

    // Closest pixel wins depth (largest Reverse-Z) so foreground bokeh never clips against background!
    float near_z  = ubo->cam_fwd_near.w;
    float far_z   = ubo->cam_right_far.w;
    float max_rz  = max(max(d0, d1), max(d2, d3));
    float dist    = linearize_revz(max_rz, near_z, far_z);

    // Physical thin-lens signed Circle of Confusion with crisp mid-field focus zone:
    //   - dist < 2.65m : Smooth creamy foreground bokeh ONLY on the closest corner wildflowers!
    //   - 2.65m .. 9.5m: Tack-sharp tiled walls, sharp mid-meadow flowers, crisp wet stairs & handrail!
    //   - dist > 9.5m  : Whisper-soft atmospheric far-wall softening
    float4 dof_p  = ubo->dof_params;
    float focus_d = dof_p.x;
    float apert   = dof_p.y;
    float max_coc = dof_p.z;

    float coc = 0.0;
    float near_edge = focus_d * 0.62; // ~3.0m
    float far_edge  = focus_d * 2.05; // ~9.8m
    if (dist < near_edge) {
        float t = (near_edge - dist) / max(dist, 0.30);
        coc = clamp(-t * apert * 1.95, -max_coc, 0.0);
    } else if (dist > far_edge) {
        float t = (dist - far_edge) / max(dist, 1.0);
        coc = clamp(t * apert * 0.75, 0.0, max_coc * 0.25);
    }

    // Weight close foreground pixels slightly higher when downsampling mixed edge
    float3 avg_c = (c0 + c1 + c2 + c3) * 0.25;
    if (coc < -1.5) {
        float w0 = (d0 >= max_rz - 0.015) ? 1.0 : 0.15;
        float w1 = (d1 >= max_rz - 0.015) ? 1.0 : 0.15;
        float w2 = (d2 >= max_rz - 0.015) ? 1.0 : 0.15;
        float w3 = (d3 >= max_rz - 0.015) ? 1.0 : 0.15;
        avg_c = (c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3) / (w0 + w1 + w2 + w3);
    }

    g_coc_hdr_out[tid.xy] = float4(avg_c, coc);
}
