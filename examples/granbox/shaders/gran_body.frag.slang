#include "gran_common.slang"

struct GranBodyDrawPush {
    uint64_t verts_bda;
    uint64_t bodies_bda;
    uint64_t specs_bda;
    uint     body_offset;
    uint     vis_mode;
    float    slice_z;
    uint     slice_active;
    uint     is_mla;
    uint     pad1;
    float4   cam_right;
    float4   cam_up;
    float4   cam_fwd;
    float4   cam_pos;
};
[[vk::push_constant]] GranBodyDrawPush pc;

// Scientific force-chain load palette (unloaded deep slate -> cyan -> warm amber -> hot yellow-white)
float3 force_chain_color(float t) {
    t = saturate(t);
    float3 c0 = float3(0.05, 0.09, 0.19);
    float3 c1 = float3(0.08, 0.42, 0.62);
    float3 c2 = float3(0.92, 0.48, 0.08);
    float3 c3 = float3(1.00, 0.94, 0.48);
    if (t < 0.35) return lerp(c0, c1, t / 0.35);
    if (t < 0.72) return lerp(c1, c2, (t - 0.35) / 0.37);
    return lerp(c2, c3, (t - 0.72) / 0.28);
}

// Fast, crisp, lightweight shape-first granular shader (zero heavy textures!)
[shader("fragment")]
float4 main(
    [[vk::location(0)]] float3 world_p   : TEXCOORD0,
    [[vk::location(1)]] float3 world_n   : TEXCOORD1,
    [[vk::location(2)]] float  edge_fac  : TEXCOORD2,
    [[vk::location(3)]] float  cavity_ao : TEXCOORD3,
    [[vk::location(4)]] nointerpolation uint   shape_id     : TEXCOORD4,
    [[vk::location(5)]] nointerpolation uint   is_sand      : TEXCOORD5,
    [[vk::location(6)]] nointerpolation float  contact_load : TEXCOORD6,
    [[vk::location(7)]] nointerpolation uint   contact_cnt  : TEXCOORD7) : SV_Target0
{
    float3 n = normalize(world_n);
    float3 v = normalize(pc.cam_pos.xyz - world_p);
    if (dot(n, v) < 0.0) {
        n = -n;
    }

    GranShapeSpecGpu sp = ((GranShapeSpecGpu *)pc.specs_bda)[shape_id];

    float3 base_c;
    float  rough;

    if (pc.vis_mode == 1u) {
        // View 2: Matte Clay (subtle cool-grey coarse vs warm-ivory sand contrast for shape clarity!)
        base_c = (is_sand != 0u) ? float3(0.56, 0.50, 0.42) : float3(0.36, 0.39, 0.43);
        rough  = 0.66;
        base_c = lerp(base_c, base_c * 1.28 + float3(0.04), saturate(edge_fac) * 0.45);
    } else if (pc.vis_mode == 2u) {
        // View 3: Live Force-Chain & Contact Load Heatmap!
        // Normalize load relative to typical grain weight (coarse carries N, sand carries mN-cN)
        float load_scale = (is_sand != 0u) ? 45.0 : 5.5;
        float t_load     = saturate(log2(1.0 + max(contact_load, 0.0) * load_scale) * 0.24);
        float t_coord    = saturate(float(contact_cnt) * 0.12);
        float heat       = saturate(max(t_load, t_coord * 0.55));
        base_c = force_chain_color(heat);
        base_c = lerp(base_c, base_c * 1.25 + float3(0.06), saturate(edge_fac) * 0.35);
        rough  = 0.48;
    } else {
        // View 1: Realistic Mix (distinct real mineral hues for all 10 coarse + 10 sand archetypes!)
        float grain_mix = saturate(edge_fac * 0.65 + (1.0 - cavity_ao) * 0.35);
        base_c = lerp(sp.color_a.rgb, sp.color_b.rgb, grain_mix * 0.55);
        base_c = lerp(base_c, base_c * 1.32 + float3(0.045), saturate(edge_fac) * 0.42);
        rough  = sp.color_a.w;
    }

    // Crisp 3-point laboratory lighting + box depth ambient occlusion
    float3 l_key  = normalize(float3( 0.58,  0.78,  0.46));
    float3 l_fill = normalize(float3(-0.72,  0.44,  0.30));
    float3 l_rim  = normalize(float3(-0.18,  0.55, -0.82));

    float ndl_k = max(dot(n, l_key),  0.0);
    float ndl_f = max(dot(n, l_fill), 0.0);
    float ndl_r = max(dot(n, l_rim),  0.0);
    float ndv   = max(dot(n, v),      0.001);

    float3 h_k  = normalize(l_key + v);
    float  shin = lerp(92.0, 14.0, rough);
    float  spec = pow(max(dot(n, h_k), 0.0), shin) * lerp(0.30, 0.04, rough);
    float  rim  = pow(1.0 - ndv, 3.0) * ndl_r * 0.22;

    // Physical cavity + box-floor + box-interior height AO so deep voids read with strong depth!
    float floor_ao = 0.60 + 0.40 * smoothstep(0.0, 0.055, world_p.y);
    float box_rad  = max(abs(world_p.x), abs(world_p.z)) / GRAN_BOX_HALF;
    float wall_ao  = 1.0 - 0.14 * smoothstep(0.70, 1.00, box_rad) * (1.0 - smoothstep(0.0, 0.14, world_p.y));
    float ao       = cavity_ao * floor_ao * wall_ao;

    float  hemi = 0.5 + 0.5 * n.y;
    float3 diff = base_c * (float3(0.96, 0.92, 0.86) * ndl_k * 0.96 +
                            float3(0.32, 0.39, 0.48) * ndl_f * 0.54 +
                            lerp(float3(0.10, 0.11, 0.14), float3(0.21, 0.24, 0.29), hemi));
    float3 col  = (diff + float3(spec) + float3(0.76, 0.84, 0.96) * rim) * ao;

    // Subtle emissive glow for high-stress force chains in View 3
    if (pc.vis_mode == 2u) {
        float load_scale = (is_sand != 0u) ? 45.0 : 5.5;
        float glow = saturate(log2(1.0 + max(contact_load, 0.0) * load_scale) * 0.24 - 0.50);
        col += base_c * glow * 0.55;
    }

    col = col / (col + float3(0.68));
    return float4(saturate(col * 1.16), 1.0);
}
