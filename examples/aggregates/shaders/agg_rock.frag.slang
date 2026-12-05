#include "agg_common.slang"

struct RockDrawPush {
    uint64_t verts_bda;
    uint64_t specs_bda;
    uint64_t stats_bda;
    uint     vis_mode;
    int      focused_stone;
    float    turntable_angle;
    float    pad0;
    float    pad1;
    float    pad2;
    float4   cam_right;
    float4   cam_up;
    float4   cam_fwd;
    float4   cam_pos;
};
[[vk::push_constant]] RockDrawPush pc;

float3 aces_tonemap(float3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

float ggx_spec(float ndh, float ndv, float ndl, float rough) {
    float a  = max(rough * rough, 0.03);
    float a2 = a * a;
    float d_den = ndh * ndh * (a2 - 1.0) + 1.0;
    float D  = a2 / max(3.14159265 * d_den * d_den, 1.0e-5);
    float k  = (rough + 1.0) * (rough + 1.0) * 0.125;
    float Gv = ndv / (ndv * (1.0 - k) + k);
    float Gl = ndl / (ndl * (1.0 - k) + k);
    return (D * Gv * Gl) / max(4.0 * ndv * ndl, 1.0e-4);
}

[shader("fragment")]
float4 main(
    [[vk::location(0)]] float3 world_p   : TEXCOORD0,
    [[vk::location(1)]] float3 world_n   : TEXCOORD1,
    [[vk::location(2)]] float3 local_p   : TEXCOORD2,
    [[vk::location(3)]] float3 bary      : TEXCOORD3,
    [[vk::location(4)]] float  edge_wear : TEXCOORD4,
    [[vk::location(5)]] float  cavity_ao : TEXCOORD5,
    [[vk::location(6)]] nointerpolation uint stone_idx : TEXCOORD6) : SV_Target0
{
    AggregateSpecGpu sp = ((AggregateSpecGpu *)pc.specs_bda)[stone_idx];

    float3 n = normalize(world_n);
    float3 v = normalize(pc.cam_pos.xyz - world_p);
    if (dot(n, v) < 0.0) {
        n = -n;
    }

    // World-scale-invariant Mikkelsen surface-gradient micro-grain normal perturbation (authentic stony grit!)
    float3 lp = local_p * 7.5 + float3(float(sp.seed & 127u) * 0.19);
    float grain_n = fbm3(lp * 2.2);
    float micro_amp = (pc.vis_mode == 1u) ? 0.0 : (sp.geology_kind == AGG_GEO_RIVER_COBBLE ? 0.0022 : 0.0075);
    if (micro_amp > 0.0) {
        float3 dpdx = ddx(world_p);
        float3 dpdy = ddy(world_p);
        float  dgdx = ddx(grain_n);
        float  dgdy = ddy(grain_n);
        float3 r1   = cross(dpdy, n);
        float3 r2   = cross(n, dpdx);
        float  det  = dot(dpdx, r1);
        float  adet = abs(det);
        if (adet > 1.0e-10) {
            float3 surf_grad = (sign(det) * (r1 * dgdx + r2 * dgdy)) / adet;
            float  g_mag     = length(surf_grad);
            if (g_mag > 1.0e-6) {
                float scale = min(micro_amp * sp.zingg_scale.w * 12.0, 0.45 / g_mag);
                n = normalize(n - surf_grad * scale);
            }
        }
    }

    // View 3: Diagnostic World Normals + GPU Triangle Wireframe!
    if (pc.vis_mode == 2u) {
        float3 d_bary = fwidth(bary);
        float3 a3     = smoothstep(float3(0.0), d_bary * 1.15, bary);
        float  edge   = 1.0 - min(a3.x, min(a3.y, a3.z));
        float3 ncol   = (n * 0.5 + 0.5) * (0.45 + 0.55 * cavity_ao);
        float3 wire   = float3(0.04, 0.06, 0.09);
        return float4(lerp(ncol, wire, edge * 0.65), 1.0);
    }

    // Determine physically-based Linear Albedo, Roughness, and F0 for this stone's geology!
    float3 albedo = float3(0.36, 0.37, 0.39);
    float  rough  = 0.72;
    float  f0     = 0.04;

    if (pc.vis_mode == 1u) {
        // Pure Matte Laboratory Clay (strips all rock color so pure 3D shape/facets/concavities shine!)
        albedo = float3(0.38, 0.39, 0.41);
        rough  = 0.62;
        f0     = 0.035;
        // Subtle bevel highlight on sharp quarry ridges even in clay mode
        albedo += float3(0.05) * saturate(edge_wear);
    } else {
        float3 ca = sp.color_a.rgb;
        float3 cb = sp.color_b.rgb;
        rough     = sp.color_a.w;
        float sp_hint = sp.color_b.w;

        if (sp.geology_kind == AGG_GEO_GRANITE_ANGULAR) {
            // Coarse crystalline interlocking Voronoi mosaic (quartz + pink/cream feldspar + black biotite!)
            float3 w = worley3d(local_p * 18.0 + float3(float(sp.seed & 63u)));
            float  cid = w.z;
            if (cid < 0.24) {
                albedo = float3(0.035, 0.036, 0.040); // Glossy black biotite mica
                rough  = 0.34;
                f0     = 0.06;
            } else if (cid < 0.64) {
                albedo = lerp(ca, float3(0.46, 0.34, 0.29), (cid - 0.24) * 2.5); // Orthoclase feldspar
                rough  = 0.62;
            } else {
                albedo = cb * (0.85 + 0.30 * grain_n); // Translucent pale quartz grains
                rough  = 0.44;
                f0     = 0.05;
            }
            albedo = lerp(albedo, float3(0.55, 0.54, 0.52), saturate(edge_wear) * 0.32);
        } else if (sp.geology_kind == AGG_GEO_FLINT_CONCHOIDAL) {
            // Fresh conchoidal scoops (edge_wear < 0) reveal dark glossy obsidian-like flint interior;
            // unchipped outer rock shows matte pale chalky limestone cortex!
            float fresh = saturate(-edge_wear);
            float cortex_n = saturate(0.5 + 0.5 * fbm3(local_p * 4.2) - fresh * 1.4);
            float3 flint_in = ca * (0.78 + 0.30 * vnoise3(local_p * 14.0));
            float3 cortex   = cb * (0.86 + 0.22 * grain_n);
            albedo = lerp(flint_in, cortex, smoothstep(0.32, 0.68, cortex_n));
            rough  = lerp(0.24, 0.86, smoothstep(0.32, 0.68, cortex_n));
            f0     = lerp(0.055, 0.03, smoothstep(0.32, 0.68, cortex_n));
        } else if (sp.geology_kind == AGG_GEO_SLATE_FLAKY) {
            // Foliated laminar layers + subtle anisotropic mica shimmer
            float bands = 0.5 + 0.5 * sin(local_p.y * 55.0 + fbm3(local_p * 6.0) * 3.0);
            albedo = lerp(ca, cb, bands * 0.55 + 0.25 * saturate(grain_n + 0.5));
            rough  = lerp(0.42, 0.68, bands);
            f0     = 0.055;
            albedo = lerp(albedo, float3(0.42, 0.45, 0.50), saturate(edge_wear) * 0.35);
        } else if (sp.geology_kind == AGG_GEO_RIVER_COBBLE) {
            // Smooth sedimentary river bands + thin mineral quartz vein
            float band = 0.5 + 0.5 * sin(local_p.y * 14.0 + local_p.x * 5.0 + fbm3(local_p * 3.5) * 2.4);
            float vein = exp(-42.0 * abs(local_p.x * 0.7 + local_p.y * 0.5 - 0.12 + 0.14 * fbm3(local_p * 4.0)));
            albedo = lerp(ca, cb, band);
            albedo = lerp(albedo, float3(0.68, 0.66, 0.60), vein * 0.72);
            rough  = lerp(0.36, 0.52, band);
            f0     = 0.048;
        } else if (sp.geology_kind == AGG_GEO_SCORIA_VESICULAR) {
            // Iron-rich reddish-charcoal vesicular volcanic lava; deep pores darken dramatically
            float rust = saturate(0.5 + 0.6 * fbm3(local_p * 5.5));
            albedo = lerp(ca, cb, rust * 0.65) * (0.45 + 0.55 * cavity_ao);
            rough  = 0.88;
            f0     = 0.03;
        } else if (sp.geology_kind == AGG_GEO_QUARTZITE_BLADE) {
            // Pale crystalline quartzite with crisp sub-vitreous glint on fracture planes
            float3 w = worley3d(local_p * 24.0);
            albedo = lerp(ca, cb, saturate(0.45 + 0.4 * grain_n + 0.25 * (w.y - w.x)));
            rough  = lerp(0.38, 0.56, w.z);
            f0     = 0.055;
            albedo = lerp(albedo, float3(0.75, 0.76, 0.78), saturate(edge_wear) * 0.38);
        } else {
            // Basalt, Limestone, Traprock, Glacial Gravel: multi-scale mineral grain + quarry edge scuff!
            float3 w = worley3d(local_p * 16.0);
            float m  = saturate(0.5 + 0.45 * fbm3(local_p * 6.5) + 0.18 * (w.z - 0.5));
            albedo = lerp(ca, cb, m);
            // Smooth cellular micro-crystalline mineral sparkle on basalt/traprock (zero voxel aliasing!)
            float3 w_fine = worley3d(local_p * 52.0 + float3(3.7, 8.1, 2.3));
            float  speck  = smoothstep(0.24, 0.04, w_fine.x) * step(0.76, w_fine.z);
            albedo += float3(0.055) * speck * sp_hint;
            rough = clamp(rough + 0.12 * grain_n - 0.18 * speck * sp_hint, 0.28, 0.94);
            // Dusty pale quarry scuff right along sharp fractured ridges!
            float3 scuff = lerp(albedo * 1.45 + float3(0.08), float3(0.52, 0.53, 0.55), 0.45);
            albedo = lerp(albedo, scuff, saturate(edge_wear) * 0.52);
        }
    }

    // 3-Point Architectural Studio Lighting (designed specifically to sculpt sharp rock facets!)
    float3 key_dir  = normalize(float3( 0.62,  0.76,  0.52)); // Warm laboratory key
    float3 fill_dir = normalize(float3(-0.78,  0.42,  0.28)); // Cool sky fill
    float3 rim_dir  = normalize(float3(-0.18,  0.54, -0.82)); // Crisp silhouette back-rim

    float3 key_col  = float3(2.45, 2.34, 2.18);
    float3 fill_col = float3(0.72, 0.86, 1.08);
    float3 rim_col  = float3(1.18, 1.28, 1.42);

    float ndv = max(dot(n, v), 0.001);

    // Key light
    float  ndl_k = max(dot(n, key_dir), 0.0);
    float3 h_k   = normalize(key_dir + v);
    float  ndh_k = max(dot(n, h_k), 0.0);
    float  fr_k  = f0 + (1.0 - f0) * pow(1.0 - max(dot(h_k, v), 0.0), 5.0);
    float3 l_key = (albedo * (1.0 - fr_k) * (1.0 / 3.14159265) + float3(fr_k * ggx_spec(ndh_k, ndv, ndl_k, rough)))
                 * key_col * ndl_k;

    // Fill light
    float  ndl_f = max(dot(n, fill_dir), 0.0);
    float3 h_f   = normalize(fill_dir + v);
    float  ndh_f = max(dot(n, h_f), 0.0);
    float3 l_fil = (albedo * (1.0 / 3.14159265) + float3(f0 * ggx_spec(ndh_f, ndv, ndl_f, min(rough + 0.15, 0.95))))
                 * fill_col * ndl_f;

    // Grazing Rim light (illuminates angular rock silhouettes and sharp fracture ridges!)
    float  ndl_r = max(dot(n, rim_dir), 0.0);
    float3 h_r   = normalize(rim_dir + v);
    float  ndh_r = max(dot(n, h_r), 0.0);
    float  fres  = pow(1.0 - ndv, 3.2);
    float3 l_rim = (albedo * 0.22 + float3((f0 + 0.12 * fres) * ggx_spec(ndh_r, ndv, ndl_r, max(rough * 0.85, 0.22))))
                 * rim_col * ndl_r;

    // Grounded hemisphere ambient + soft laboratory tabletop bounce on rock undersides!
    float floor_ao = smoothstep(0.0, 0.032, world_p.y);
    float hemi     = 0.5 + 0.5 * n.y;
    float3 sky_amb = lerp(float3(0.095, 0.105, 0.120), float3(0.17, 0.20, 0.25), hemi);
    float3 l_amb   = albedo * sky_amb * (0.58 + 0.42 * floor_ao);

    // Combine with GPU-baked cavity/spall/vesicle AO
    float ao = cavity_ao * (0.64 + 0.36 * floor_ao);
    float3 color = (l_key + l_fil + l_rim) * (0.34 + 0.66 * ao) + l_amb * ao;

    // Gently dim unfocused stones only slightly? No — keep all 10 stones crisp and vibrant!
    return float4(aces_tonemap(color), 1.0);
}
