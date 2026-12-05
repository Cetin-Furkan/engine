#include "cinema_common.slang"
#include "hw_shader_tune.slang"

[[vk::binding(0, 0)]] Sampler2D             g_depth_tex;
[[vk::binding(1, 0)]] Sampler2D             g_shadow_tex;
[[vk::binding(2, 0)]] RWTexture2D<float4>   g_vol_out;

struct VolPush {
    uint64_t ubo_bda;
    uint     vol_w;
    uint     vol_h;
};
[[vk::push_constant]] VolPush pc;

static inline float hg_phase(float cos_theta, float g) {
    float g2 = g * g;
    float d  = max(1.0 + g2 - 2.0 * g * cos_theta, 0.02);
    return (1.0 - g2) / (4.0 * 3.14159265 * d * sqrt(d));
}

[shader("compute")]
[numthreads(16, 4, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.vol_w || tid.y >= pc.vol_h) {
        return;
    }
    CinemaFrameUbo *ubo = (CinemaFrameUbo *)pc.ubo_bda;
    uint4 uflags = ubo->flags;
    if ((uflags.x & 1u) == 0u) {
        g_vol_out[tid.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    float2 uv = (float2(tid.xy) + 0.5) / float2(float(pc.vol_w), float(pc.vol_h));
    float  raw_z = g_depth_tex.SampleLevel(uv, 0.0).r;

    // Reconstruct world-space ray from Reverse-Z NDC
    float2 ndc_xy = uv * 2.0 - 1.0;
    float4 p_near = mul_rm_ptr(&ubo->inv_view_proj[0], float4(ndc_xy, 0.999, 1.0));
    float4 p_far  = mul_rm_ptr(&ubo->inv_view_proj[0], float4(ndc_xy, max(raw_z, 0.0005), 1.0));
    float4 cpt    = ubo->cam_pos_time;
    float3 cam    = cpt.xyz;
    float3 w_end  = p_far.xyz * rcp(max(p_far.w, 1.0e-5));
    float3 ray_v  = w_end - cam;
    float  max_d  = min(length(ray_v), 14.5);
    float3 rd     = (max_d > 1.0e-4) ? (ray_v * rcp(max_d)) : normalize(p_near.xyz * rcp(max(p_near.w, 1.0e-5)) - cam);

    float3 sun_dir  = normalize(ubo->sun_dir_int.xyz);
    float  time_s   = cpt.w;
    float4 wp_prm   = ubo->water_params;
    float  water_y  = wp_prm.x;
    float  caust_k  = ((uflags.x & 4u) != 0u) ? wp_prm.z : 0.25;
    float  fog_dens = wp_prm.w;

    // Dual-lobe Henyey-Greenstein phase: piercing forward sunbeam + milky underwater scatter
    float cos_th = dot(rd, sun_dir);
    float phase  = lerp(hg_phase(cos_th, 0.22), hg_phase(cos_th, 0.72), 0.55) * 4.2 + 0.34;

#if HW_IS_IRIS_XE
    const uint k_steps = 36u; // IGN-dithered + bilateral-filtered -> visually identical at 25% less EU cost!
#else
    const uint k_steps = 48u;
#endif
    float t_start = 0.45;
    float t_span  = max(max_d - t_start, 0.0);
    float dt      = t_span * (1.0 / float(k_steps));
    float jitter  = ign_noise(float2(tid.xy), uflags.w);

    hw_f3 accum = hw_f3(float3(0.0, 0.0, 0.0));
    hw_f  trans = hw_f(1.0f);
    hw_f  ext_k = hw_f(exp(-fog_dens * 0.48 * dt));
    hw_f  ph_dt = hw_f(phase * fog_dens * 0.98 * dt);

    if (t_span > 0.05) {
        float  inv_sy  = rcp(max(sun_dir.y, 0.15));
        float3 wp      = cam + rd * (t_start + jitter * dt);
        float3 wp_step = rd * dt;
        [loop]
        for (uint i = 0u; i < k_steps; ++i) {
            if (wp.y <= water_y + 0.05) {
                // Shadow early-out skips caustic/noise/stripes inside occluded wall/stair shadows!
                float sh = sample_shadow_fast_ptr(g_shadow_tex, &ubo->shadow_vp[0], wp);
                if (sh > 0.004) {
                    float  dy      = max(water_y - wp.y, 0.0);
                    float2 proj_xz = wp.xz + sun_dir.xz * (dy * inv_sy);
                    float  beam    = evaluate_sunbeam_caustic_proj(proj_xz, dy, time_s, caust_k);
                    if (beam > 1.0e-4) {
                        float stripes = 0.50 + 0.50 * sin(proj_xz.x * 9.2 + proj_xz.y * 4.6 + time_s * 0.75)
                                                    * cos(proj_xz.x * 13.4 - proj_xz.y * 3.8 - time_s * 0.55);
                        stripes = pow(saturate(stripes), 1.45);

                        float mist  = 0.82 + 0.38 * noise2d(wp.xz * 0.85 + float2(wp.y * 0.45, time_s * 0.08));
                        float h_att = lerp(0.68, 1.55, smoothstep(0.3, water_y, wp.y));
                        hw_f  energy = hw_f(sh * beam * (0.52 + 1.25 * stripes) * h_att * mist);

                        hw_f3 shaft_col = lerp(hw_f3(float3(0.42, 0.90, 0.84)),
                                               hw_f3(float3(0.98, 1.00, 0.92)),
                                               hw_f(smoothstep(2.4, water_y, wp.y)));
                        accum += shaft_col * (energy * ph_dt * trans);
                    }
                }
                trans *= ext_k;
            }
            wp += wp_step;
        }
    }

    // Store volumetric scatter RGB + linear depth in alpha for bilateral blur!
    float lin_d = min(max_d, 20.0);
    g_vol_out[tid.xy] = float4(float3(accum) * ubo->post_params.z, lin_d);
}
