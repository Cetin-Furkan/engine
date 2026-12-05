#include "cinema_common.slang"
#include "hw_shader_tune.slang"

[[vk::binding(0, 0)]] Sampler2D           g_coc_hdr;
[[vk::binding(1, 0)]] RWTexture2D<float4> g_bokeh_out; // rgb = blurred bokeh color, a = effective blur blend alpha

struct BokehPush {
    uint64_t ubo_bda;
    uint     half_w;
    uint     half_h;
};
[[vk::push_constant]] BokehPush pc;

[shader("compute")]
[numthreads(16, 4, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.half_w || tid.y >= pc.half_h) {
        return;
    }
    CinemaFrameUbo *ubo = (CinemaFrameUbo *)pc.ubo_bda;
    float2 inv_half = 1.0 / float2(float(pc.half_w), float(pc.half_h));
    float2 uv0      = (float2(tid.xy) + 0.5) * inv_half;
    float4 center   = g_coc_hdr.SampleLevel(uv0, 0.0);

    uint4 uflags = ubo->flags;
    if ((uflags.x & 2u) == 0u) {
        g_bokeh_out[tid.xy] = float4(center.rgb, 0.0);
        return;
    }

    float max_coc = ubo->dof_params.z;
    float c_coc   = center.a;

    // Golden-Angle Vogel Optical Bokeh Disc with IGN rotation + exact 2x2 angle recurrence
    // (1 sincos instead of 22 sincos -> saves 42 SFU ops/pixel!) + Iris Xe FP16 accumulation.
#if HW_IS_IRIS_XE
    const uint k_taps = 22u;
#else
    const uint k_taps = 28u;
#endif
    const float k_cos_g = -0.73736888; // cos(2.39996323)
    const float k_sin_g =  0.67549029; // sin(2.39996323)
    float rot = ign_noise(float2(tid.xy), uflags.w) * 6.2831853;
    float dir_s, dir_c;
    sincos(rot, dir_s, dir_c);
    float2 dir = float2(dir_c, dir_s);

    hw_f3 near_acc = hw_f3(float3(0.0, 0.0, 0.0));
    hw_f  near_w   = hw_f(0.0f);
    hw_f3 far_acc  = hw_f3(center.rgb * 0.25);
    hw_f  far_w    = hw_f(0.25f);
    hw_f  near_cov = hw_f((c_coc < -0.5) ? saturate(-c_coc / max(max_coc * 0.45, 1.0)) : 0.0);

    float search_r = max(abs(c_coc), max_coc * 0.85);
    [loop]
    for (uint i = 0u; i < k_taps; ++i) {
        float fi = (float(i) + 0.5) * (1.0 / float(k_taps));
        float d_px = sqrt(fi) * search_r;

        float2 px_off = dir * d_px;
        float4 smp    = g_coc_hdr.SampleLevel(uv0 + px_off * inv_half, 0.0);
        float  s_coc  = smp.a;

        if (s_coc < -0.35) {
            float nr = -s_coc;
            float w  = smoothstep(d_px - 1.25, d_px + 1.25, nr);
            float lb = 1.0 + 0.35 * saturate(dot(smp.rgb, float3(0.3, 0.5, 0.2)));
            hw_f  hw = hw_f(w * lb);
            near_acc += hw_f3(smp.rgb) * hw;
            near_w   += hw;
            near_cov  = max(near_cov, hw_f(w * saturate(nr * (1.0 / 3.2))));
        }

        if (c_coc > 0.35 && s_coc > 0.15) {
            float fr = min(c_coc, s_coc * 1.25);
            hw_f  w  = hw_f(smoothstep(d_px - 1.0, d_px + 1.0, fr));
            far_acc += hw_f3(smp.rgb) * w;
            far_w   += w;
        }
        dir = float2(dir.x * k_cos_g - dir.y * k_sin_g,
                     dir.x * k_sin_g + dir.y * k_cos_g);
    }

    float3 far_col  = float3(far_acc)  / max(float(far_w), 1.0e-5);
    float3 near_col = (float(near_w) > 1.0e-4) ? (float3(near_acc) / float(near_w)) : center.rgb;

    float far_alpha  = saturate((c_coc - 0.5) / 4.5);
    float near_alpha = saturate(float(near_cov) * 1.15);

    float3 out_col   = lerp(far_col, near_col, near_alpha);
    float  out_alpha = max(far_alpha, near_alpha);
    g_bokeh_out[tid.xy] = float4(out_col, out_alpha);
}
