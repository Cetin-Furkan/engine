#include "pd_common.slang"

struct PartDrawPush {
    uint64_t particles_bda;
    uint64_t fields_bda;
    uint64_t mats_bda;
    uint     particle_count;
    uint     vis_mode;
    uint     slice_axis;
    float    slice_pos;
    float    vis_scale_pa;
    uint     pad0;
    float4   cam_right;
    float4   cam_up;
    float4   cam_fwd;
    float4   cam_pos;
};
[[vk::push_constant]] PartDrawPush pc;

struct FragOut {
    float4 color : SV_Target0;
    float  depth : SV_Depth;
};

float srgb_to_lin(float c) {
    c = saturate(c);
    return (c <= 0.04045) ? (c / 12.92) : pow((c + 0.055) / 1.055, 2.4);
}
float3 srgb3(float3 c) {
    return float3(srgb_to_lin(c.r), srgb_to_lin(c.g), srgb_to_lin(c.b));
}

// Perceptually uniform scientific heatmap (deep navy -> teal -> emerald -> gold -> white-hot)
float3 heatmap_pressure(float t) {
    t = saturate(t);
    float3 c0 = float3(0.06, 0.11, 0.22); // Unstressed concrete
    float3 c1 = float3(0.06, 0.44, 0.68); // Leading acoustic wave edge
    float3 c2 = float3(0.14, 0.80, 0.56); // Medium wave front
    float3 c3 = float3(0.98, 0.78, 0.18); // High pressure wave crest
    float3 c4 = float3(1.00, 0.28, 0.14); // Peak concentrated gravel-tip / reflection spike
    float3 c5 = float3(1.00, 0.96, 0.86); // Extreme peak
    if (t < 0.22) return lerp(c0, c1, t / 0.22);
    if (t < 0.48) return lerp(c1, c2, (t - 0.22) / 0.26);
    if (t < 0.72) return lerp(c2, c3, (t - 0.48) / 0.24);
    if (t < 0.90) return lerp(c3, c4, (t - 0.72) / 0.18);
    return lerp(c4, c5, (t - 0.90) / 0.10);
}

[shader("fragment")]
FragOut main(
    [[vk::location(0)]] float2 local_uv   : TEXCOORD0,
    [[vk::location(1)]] float3 world_ctr  : TEXCOORD1,
    [[vk::location(2)]] float  radius     : TEXCOORD2,
    [[vk::location(3)]] nointerpolation uint  phase       : TEXCOORD3,
    [[vk::location(4)]] nointerpolation float pressure_pa : TEXCOORD4,
    [[vk::location(5)]] nointerpolation float shear_pa    : TEXCOORD5,
    [[vk::location(6)]] nointerpolation float plastic_eq  : TEXCOORD6,
    [[vk::location(7)]] nointerpolation float damage      : TEXCOORD7,
    [[vk::location(8)]] nointerpolation float vel_y       : TEXCOORD8,
    [[vk::location(9)]] nointerpolation float contrast    : TEXCOORD9,
    [[vk::location(10)]] nointerpolation float is_cut     : TEXCOORD10)
{
    // Exact analytical 3D ray-sphere / faceted-grain intersection!
    float r2 = dot(local_uv, local_uv);
    if (r2 > 1.0) {
        discard;
    }
    float nz = sqrt(max(1.0 - r2, 0.0));
    float3 n_view = normalize(float3(local_uv.x, local_uv.y, nz));
    float3 n_world = normalize(pc.cam_right.xyz * n_view.x + pc.cam_up.xyz * n_view.y - pc.cam_fwd.xyz * n_view.z);
    float3 hit_w   = world_ctr + n_world * radius;

    // If clipped by the active 3D slice plane, project fragment cleanly onto a flat diamond-sawed cross-section!
    bool sliced_face = false;
    if (pc.slice_axis < 3u) {
        float3 plane_n = (pc.slice_axis == 0u) ? float3(0.0, 0.0, 1.0)
                       : (pc.slice_axis == 1u) ? float3(1.0, 0.0, 0.0)
                                               : float3(0.0, 1.0, 0.0);
        float plane_d  = (pc.slice_axis == 2u) ? (pc.slice_pos + 0.10) : pc.slice_pos;
        float h_coord  = dot(hit_w, plane_n);
        if (h_coord > plane_d) {
            // Intersect camera ray with the cut plane so the cross-section is dead-flat and crisp!
            float3 ray_d = normalize(hit_w - pc.cam_pos.xyz);
            float  denom = dot(ray_d, plane_n);
            if (abs(denom) < 1.0e-5) {
                discard;
            }
            float t_pl = (plane_d - dot(pc.cam_pos.xyz, plane_n)) / denom;
            float3 pl_hit = pc.cam_pos.xyz + ray_d * t_pl;
            if (length(pl_hit - world_ctr) > radius * 1.04) {
                discard;
            }
            hit_w       = pl_hit;
            n_world     = plane_n;
            sliced_face = true;
        }
    }

    float vz = dot(hit_w - pc.cam_pos.xyz, pc.cam_fwd.xyz);
    if (vz <= pc.cam_fwd.w) {
        discard;
    }

    // Subtle angular stone faceting modulation on gravel & sand normals
    if (!sliced_face && phase == k_phase_gravel) {
        float facet = sin(n_world.x * 9.0 + contrast * 6.0) * sin(n_world.y * 9.0) * 0.14;
        n_world = normalize(n_world + float3(facet, -facet * 0.7, facet * 0.5));
    }

    // Base realistic 3-phase material albedo
    ConcreteMatGpu mat = ((ConcreteMatGpu *)pc.mats_bda)[min(phase, 2u)];
    float shade_var = 0.84 + 0.30 * contrast;
    float3 base_alb = mat.base_rgb * shade_var;
    if (phase == k_phase_gravel) {
        // Distinct darker slate-basalt crushed rock with slight crystalline contrast
        base_alb = lerp(float3(0.20, 0.23, 0.27), float3(0.38, 0.41, 0.45), contrast);
    } else if (phase == k_phase_sand) {
        // Warm golden-tan quartz sand grains
        base_alb = lerp(float3(0.72, 0.60, 0.42), float3(0.88, 0.77, 0.58), contrast);
    } else {
        // Smooth Portland cement paste matrix
        base_alb = lerp(float3(0.50, 0.51, 0.49), float3(0.62, 0.63, 0.60), contrast);
    }

    // Compute visualization albedo & emissive glow based on active scientific mode
    float scale_pa = max(pc.vis_scale_pa, 2.0e5);
    float p_norm   = saturate(max(pressure_pa, 0.0) / scale_pa);
    // Gentle nonlinear compression lift so early acoustic wave fronts (10 kN) and peaks (100+ kN) BOTH read clearly!
    float p_vis    = pow(p_norm, 0.62);

    float3 alb = base_alb;
    float3 emi = float3(0.0);

    if (pc.vis_mode == 0u) {
        // Mode 1: Acoustic Pressure Wave Heatmap (with crisp gravel stone silhouette delineation!)
        float3 hcol = heatmap_pressure(p_vis);
        // Subtle phase contrast lets you ALWAYS see the gravel stones inside the pressure wave!
        float ph_mod = (phase == k_phase_gravel) ? 1.16 : ((phase == k_phase_sand) ? 0.96 : 0.84);
        alb = saturate(hcol * ph_mod);
        if (phase == k_phase_gravel && sliced_face) {
            // Subtle crisp highlight on sliced gravel stone interiors so gravel wave-lead jumps right out!
            float edge = smoothstep(0.58, 0.95, r2);
            alb = lerp(alb, float3(0.95, 0.98, 1.0), edge * 0.28);
        }
        emi = hcol * pow(p_vis, 1.8) * 0.42;
    } else if (pc.vis_mode == 1u) {
        // Mode 2: Realistic 3-Phase Concrete + Glowing Stress Wave + Crack Highlight
        float3 wcol = heatmap_pressure(p_vis);
        alb = lerp(base_alb, wcol, saturate(p_vis * 0.58));
        emi = wcol * pow(p_vis, 2.0) * 0.35;
        if (damage > 0.15) {
            alb = lerp(alb, float3(0.96, 0.22, 0.10), saturate(damage * 1.4));
            emi += float3(0.95, 0.18, 0.06) * damage * 0.45;
        }
    } else if (pc.vis_mode == 2u) {
        // Mode 3: Von Mises Shear Stress & Drucker-Prager Permanent Plastic Yielding
        float sh_n = pow(saturate(shear_pa / (scale_pa * 0.85)), 0.65);
        float pl_n = saturate(plastic_eq / 0.0025);
        float3 scol = lerp(float3(0.08, 0.09, 0.18), float3(0.68, 0.18, 0.78), sh_n);
        scol = lerp(scol, float3(1.00, 0.82, 0.22), pl_n);
        alb = scol * ((phase == k_phase_gravel) ? 1.12 : 0.90);
        emi = float3(1.0, 0.62, 0.14) * pl_n * 0.50;
    } else if (pc.vis_mode == 3u) {
        // Mode 4: ITZ Micro-Cracks & Cohesive Fracture Damage
        float3 intact_c = base_alb * 0.65;
        float3 dmg_c    = lerp(float3(0.96, 0.66, 0.14), float3(1.0, 0.14, 0.08), saturate(damage * 1.4));
        alb = lerp(intact_c, dmg_c, saturate(damage * 2.2));
        emi = dmg_c * saturate(damage * 1.8) * 0.65;
    } else {
        // Mode 5: Signed Acoustic Particle Velocity Wave!
        //   Cyan/Blue  = Downward incident compression wave (-vel_y)
        //   Gold/Red   = Upward reflected wave bouncing off immovable bottom anvil (+vel_y)!
        float v_scale = max(scale_pa / 9.0e6, 0.06);
        float vn = clamp(vel_y / v_scale, -1.0, 1.0);
        float3 down_c = float3(0.10, 0.86, 1.00);
        float3 up_c   = float3(1.00, 0.56, 0.12);
        float3 zero_c = base_alb * 0.34;
        alb = (vn < 0.0) ? lerp(zero_c, down_c, pow(-vn, 0.65))
                         : lerp(zero_c, up_c,   pow( vn, 0.65));
        emi = ((vn < 0.0) ? down_c : up_c) * pow(abs(vn), 1.3) * 0.48;
    }

    // Studio directional + hemisphere PBR-like shading
    float3 sun_d = normalize(float3(0.55, 0.78, 0.42));
    float3 view_d = normalize(pc.cam_pos.xyz - hit_w);
    float3 half_v = normalize(sun_d + view_d);

    float ndl  = max(dot(n_world, sun_d), 0.0);
    float hemi = 0.5 + 0.5 * n_world.y;
    float spec = pow(max(dot(n_world, half_v), 0.0), (phase == k_phase_gravel) ? 42.0 : 18.0) *
                 ((phase == k_phase_gravel) ? 0.24 : 0.10);

    // Subtle cavity darkening near sphere rim on uncut particles; crisp flat illumination on cut face
    float ao = sliced_face ? 0.96 : (0.72 + 0.28 * nz);
    float3 lit = alb * (0.28 + 0.26 * hemi + 0.72 * ndl) * ao + float3(spec) + emi;

    FragOut o;
    o.color = float4(srgb3(lit), 1.0);
    o.depth = pc.cam_fwd.w / vz; // Exact Reverse-Z analytical depth!
    return o;
}
