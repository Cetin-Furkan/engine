#include "cinema_common.slang"
#include "hw_shader_tune.slang"

[[vk::binding(0, 0)]] Sampler2D g_shadow_tex;

struct FloraPush {
    uint64_t ubo_bda;
    uint64_t verts_bda;
    uint64_t insts_bda;
    uint64_t vis_ids_bda;
};
[[vk::push_constant]] FloraPush pc;

[shader("fragment")]
float4 main(
    [[vk::location(0)]] float3 world_pos  : TEXCOORD0,
    [[vk::location(1)]] float3 world_nrm  : TEXCOORD1,
    [[vk::location(2)]] float4 petal_spec : TEXCOORD2,
    [[vk::location(3)]] float4 stem_part  : TEXCOORD3,
    [[vk::location(4)]] float4 uv_ao_sss  : TEXCOORD4,
    bool is_front : SV_IsFrontFace) : SV_Target0
{
    CinemaFrameUbo *ubo = (CinemaFrameUbo *)pc.ubo_bda;
    float4 cpt      = ubo->cam_pos_time;
    float4 sdi      = ubo->sun_dir_int;
    float4 wp_prm   = ubo->water_params;
    float3 cam_pos  = cpt.xyz;
    float  time_s   = cpt.w;
    float3 sun_dir  = normalize(sdi.xyz);
    float  sun_int  = sdi.w;
    float  water_y  = wp_prm.x;
    float  caust_k  = ((ubo->flags.x & 4u) != 0u) ? wp_prm.z : 0.0;
    float  fog_dens = wp_prm.w;

    float3 N    = normalize(is_front ? world_nrm : -world_nrm);
    float3 V    = normalize(cam_pos - world_pos);
    float  dist = length(cam_pos - world_pos);

    int    part    = int(stem_part.w + 0.5);
    int    species = int(petal_spec.w + 0.5);
    float2 uv      = uv_ao_sss.xy;
    float  ao      = uv_ao_sss.z;
    float  sss_w   = uv_ao_sss.w;

    float3 base_c    = float3(0.0, 0.0, 0.0);
    float  rough     = 0.42;
    float  extra_sss = 1.0;
    float  rim_mult  = 1.0;

    if (part == 0) {
        // Grass blade / stem: darker mossy green near soil, luminous fresh green at tips
        float tip_t = saturate(uv.y);
        float3 root_c = stem_part.rgb * 0.24;
        float3 tip_c  = stem_part.rgb * float3(1.18, 1.32, 0.92);
        base_c = lerp(root_c, tip_c, tip_t * tip_t);
        rough  = 0.34;
    } else if (part == 1) {
        // Multi-species cinematic petal shader with botanical gradients, veining, speckles & velvet micro-texture!
        float rad_t  = saturate(uv.y);
        float edge_x = abs(uv.x - 0.5) * 2.0; // 0 along midrib, 1 at petal edges
        float vein   = 0.90 + 0.12 * sin(uv.x * 18.0 + rad_t * 2.5);
        float3 core_t = petal_spec.rgb * 0.55;
        float3 edge_t = petal_spec.rgb * 1.24;

        if (species == 2) {
            // Oxeye Daisy: warm cream throat -> crisp snow-white petal tips
            core_t = float3(0.76, 0.72, 0.50);
            edge_t = float3(0.96, 0.98, 0.96);
        } else if (species == 3) {
            // Blush Pink Cosmos: magenta throat -> glowing pastel pink tip
            core_t = petal_spec.rgb * float3(0.85, 0.35, 0.58);
            edge_t = petal_spec.rgb * float3(1.18, 1.15, 1.15);
        } else if (species == 7) {
            // Velvet Cup Tulip: deep dark plum/crimson chalice base -> silky flamed streaks -> glowing rim!
            float flame = 0.5 + 0.5 * sin(uv.x * 22.0 + sin(rad_t * 7.0) * 1.4);
            core_t = petal_spec.rgb * float3(0.24, 0.10, 0.22);
            edge_t = lerp(petal_spec.rgb * 1.08, float3(0.96, 0.78, 0.42), flame * 0.22 * rad_t);
            rough  = 0.28;
            extra_sss = 1.12;
        } else if (species == 8) {
            // Starlight Trumpet Lily: lime-gold throat midrib + delicate crimson freckles + pearl tips!
            float midrib  = exp(-edge_x * edge_x * 9.0) * (1.0 - 0.55 * rad_t);
            float speck_h = hash12(floor(float2(uv.x * 18.0, uv.y * 28.0)));
            float speck   = step(0.84, speck_h) * smoothstep(0.08, 0.26, rad_t) * (1.0 - smoothstep(0.45, 0.78, rad_t));
            core_t = lerp(petal_spec.rgb * 0.74, float3(0.48, 0.70, 0.18), 0.65);
            edge_t = petal_spec.rgb * 1.04;
            float3 lc = lerp(core_t, edge_t, smoothstep(0.0, 0.85, rad_t));
            lc = lerp(lc, float3(0.80, 0.86, 0.36), midrib * 0.40);
            lc = lerp(lc, float3(0.38, 0.03, 0.12), speck * 0.72);
            base_c = lc * vein;
            rough  = 0.24;
            extra_sss = 1.10;
            rim_mult  = 1.10;
        } else if (species == 9) {
            // Tall Spire Lavender: deep royal indigo calyx -> velvety luminous violet tips
            core_t = float3(0.14, 0.08, 0.30);
            edge_t = petal_spec.rgb * float3(1.10, 1.06, 1.18);
            rough  = 0.56;
            extra_sss = 1.05;
        } else if (species == 10) {
            // Nodding Woodland Bluebell: sapphire cobalt bell -> glowing translucent icy-periwinkle lip!
            core_t = petal_spec.rgb * float3(0.36, 0.42, 0.78);
            edge_t = lerp(petal_spec.rgb * 1.14, float3(0.56, 0.76, 1.00), smoothstep(0.68, 1.0, rad_t) * 0.42);
            rough  = 0.28;
            extra_sss = 1.28;
            rim_mult  = 1.25;
        } else if (species == 11) {
            // Silken Bowl Wild Poppy: dramatic velvety black basal blotch + crinkled crepe-paper crimson!
            float crinkle = 0.84 + 0.18 * sin(uv.x * 34.0 + rad_t * 9.0) * sin(rad_t * 14.0);
            float blotch  = 1.0 - smoothstep(0.15, 0.30, rad_t + 0.06 * sin(uv.x * 16.0));
            core_t = petal_spec.rgb * 0.74;
            edge_t = petal_spec.rgb * float3(1.18, 1.02, 0.88);
            float3 pc_col = lerp(core_t, edge_t, rad_t) * crinkle;
            base_c = lerp(pc_col, float3(0.020, 0.012, 0.018), blotch * 0.94);
            rough  = 0.30;
            extra_sss = 1.32 * (1.0 - blotch * 0.85);
            rim_mult  = 1.18;
        } else if (species == 12) {
            // Cathedral Foxglove Spire: velvety orchid-rose outer bell, pale speckled throat inside!
            float spot_h = hash12(floor(float2(uv.x * 14.0, uv.y * 18.0)));
            float spots  = step(0.82, spot_h) * smoothstep(0.25, 0.85, rad_t);
            core_t = petal_spec.rgb * 0.54;
            edge_t = lerp(petal_spec.rgb * 1.08, float3(0.92, 0.82, 0.84), is_front ? 0.10 : 0.45);
            float3 fc = lerp(core_t, edge_t, rad_t);
            if (!is_front) {
                fc = lerp(fc, float3(0.28, 0.02, 0.14), spots * 0.76);
            }
            base_c = fc * vein;
            rough  = 0.46;
            extra_sss = 1.15;
        } else if (species == 13) {
            // Submerged Sacred Water Lotus: glowing ivory-gold base blushing into ethereal rose-magenta tips!
            core_t = float3(0.84, 0.80, 0.66);
            edge_t = lerp(petal_spec.rgb * 1.04, float3(0.94, 0.24, 0.52), smoothstep(0.50, 1.0, rad_t) * 0.72);
            rough  = 0.25;
            extra_sss = 1.28;
            rim_mult  = 1.25;
        } else if (species == 14) {
            // Dew / Moth Orchid: pearlescent wings with fine radiating magenta tiger veins!
            float tvein = pow(0.5 + 0.5 * sin(uv.x * 28.0), 6.0) * (1.0 - 0.35 * rad_t);
            core_t = petal_spec.rgb * float3(0.76, 0.58, 0.76);
            edge_t = petal_spec.rgb * 1.08;
            base_c = lerp(lerp(core_t, edge_t, rad_t), float3(0.62, 0.08, 0.42), tvein * 0.38);
            rough  = 0.24;
            extra_sss = 1.16;
            rim_mult  = 1.15;
        } else if (species == 15) {
            // Golden Meadow Coneflower / Rudbeckia: fiery copper-sienna base -> radiant sunflower gold tips!
            core_t = float3(0.68, 0.20, 0.015);
            edge_t = petal_spec.rgb * float3(1.08, 1.06, 0.85);
            rough  = 0.38;
            extra_sss = 1.14;
        }

        if (species != 8 && species != 11 && species != 12 && species != 14) {
            base_c = lerp(core_t, edge_t, rad_t) * vein;
        }
    } else if (part == 2) {
        // Textured golden / amber / velvet-espresso pollen disc, cone, or lily anthers
        float grain = 0.78 + 0.38 * hash12(floor(uv * 16.0));
        if (species == 2 || species == 3 || species == 4) {
            base_c = float3(0.82, 0.58, 0.06) * grain; // warm golden daisy/cosmos pollen
        } else if (species == 5 || species == 11) {
            base_c = float3(0.035, 0.022, 0.028) * grain; // obsidian velvet poppy crown
        } else if (species == 7) {
            base_c = float3(0.10, 0.06, 0.12) * grain; // dark plum tulip stamens
        } else if (species == 8) {
            // Glowing cinnamon-gold lily pollen anthers at filament tips!
            base_c = lerp(float3(0.45, 0.58, 0.22), float3(0.95, 0.42, 0.04), smoothstep(0.65, 0.95, uv.y));
            extra_sss = 1.10;
        } else if (species == 13) {
            base_c = float3(0.76, 0.68, 0.12) * grain; // golden-lime sacred lotus receptacle
        } else if (species == 15) {
            base_c = float3(0.07, 0.035, 0.015) * grain; // velvety dark-espresso coneflower cone!
        } else {
            base_c = float3(0.62, 0.28, 0.03) * grain; // rich marigold center
        }
        rough = 0.62;
    } else if (part == 4) {
        // Special luminous botanical accents: Orchid sculpted labellum OR Dandelion backlit gossamer halo!
        if (species == 14) {
            // Vivid saffron-gold & crimson-magenta orchid lip!
            float rad_t = saturate(uv.y);
            base_c    = lerp(float3(0.92, 0.66, 0.04), float3(0.78, 0.06, 0.38), smoothstep(0.25, 0.85, rad_t));
            rough     = 0.26;
            extra_sss = 1.22;
            rim_mult  = 1.20;
        } else {
            // Dandelion clock: delicate backlit silver-ivory gossamer pappus halo (luminous without blowing out!)
            float tip_t = saturate(uv.y);
            base_c    = lerp(float3(0.48, 0.50, 0.44), float3(0.84, 0.87, 0.84), tip_t);
            rough     = 0.36;
            extra_sss = 1.48;
            rim_mult  = 1.65;
        }
    } else {
        // Leaf / calyx / lotus pad
        base_c = stem_part.rgb * float3(0.72, 0.95, 0.68);
        if (species == 13) {
            base_c = float3(0.048, 0.175, 0.092) * (0.78 + 0.32 * saturate(uv.y)); // waxy emerald lily pad
            rough  = 0.24;
        } else {
            rough  = 0.36;
        }
    }

    // Direct sunbeam + underwater shadow + caustic highlight (balanced photographic exposure, zero white blowout!)
    float shadow = sample_shadow_fast_ptr(g_shadow_tex, &ubo->shadow_vp[0], world_pos + float3(0.0, 0.04, 0.0));
    float beam   = (shadow > 0.001) ? evaluate_sunbeam_caustic(world_pos, sun_dir, water_y, time_s, caust_k) : 0.0;
    // Dappled sunlight pocket on left-center meadow with natural dark shadow contrast & velvety right bank
    float dapple = 0.72 + 0.28 * sin(world_pos.x * 3.8 + world_pos.z * 2.6 + time_s * 0.45);
    float meadow_pool = exp(-dot((world_pos.xz - float2(-0.72, 3.55)) / float2(1.45, 1.85),
                                 (world_pos.xz - float2(-0.72, 3.55)) / float2(1.45, 1.85))) * 0.46 * dapple
                      + exp(-dot((world_pos.xz - float2( 0.95, 4.15)) / float2(1.10, 1.45),
                                 (world_pos.xz - float2( 0.95, 4.15)) / float2(1.10, 1.45))) * 0.22;
    float direct_k = min(1.05, max(shadow * beam * 0.76, shadow * meadow_pool * (0.36 + 0.64 * saturate(world_pos.y * 1.15))));

    // Hardware-aware BRDF / SSS / Rim lighting: native 2x-throughput FP16 on Iris Xe (FP32 on generic)!
    hw_f3 h_base    = hw_f3(base_c);
    hw_f3 h_sun     = hw_f3(float3(1.00, 0.96, 0.82) * sun_int);
    hw_f  h_dk      = hw_f(direct_k);
    hw_f  h_wrap    = hw_f(saturate((dot(N, sun_dir) + 0.32) / 1.32));

    // Backlit subsurface petal & grass translucency (rich jewel-toned translucency without clipping!)
    hw_f  h_back    = hw_f(pow(saturate(dot(V, -sun_dir + N * 0.32)), 2.5));
    hw_f  h_trans   = (hw_f(0.28f) + hw_f(1.18f) * h_back) * hw_f(sss_w * extra_sss);
    hw_f3 h_sss     = h_base * h_sun * (h_trans * h_dk * hw_f(0.34f));

    // Wet dewdrop / glossy petal specular glint
    float3 H        = normalize(V + sun_dir);
    hw_f  h_spec    = hw_f(pow(max(dot(N, H), 0.0), lerp(36.0, 96.0, 1.0 - rough)) * 0.30) * h_dk;

    // Deep lush forest-teal ambient inside the meadow bed (strong vertical height AO so bases stay velvety dark!)
    hw_f  h_hao     = hw_f(saturate(0.10 + 0.90 * smoothstep(0.0, 0.78, world_pos.y)));
    hw_f  h_ao      = hw_f(ao) * h_hao;
    hw_f3 h_sky     = lerp(hw_f3(float3(0.008, 0.032, 0.032)), hw_f3(float3(0.068, 0.155, 0.138)),
                           hw_f(saturate(N.y * 0.5 + 0.5)));
    hw_f3 h_amb     = h_base * h_sky * h_ao;

    // Crisp rim light outlining individual 3D volumetric petals & dandelion gossamer in the sunbeam
    hw_f  h_fres    = hw_f(pow(1.0 - max(dot(N, V), 0.0), 3.0));
    hw_f3 h_rim_c   = (part == 1 || part == 4) ? h_base : hw_f3(float3(0.42, 0.82, 0.70));
    hw_f3 h_rim     = h_rim_c * (h_fres * hw_f(rim_mult) * (hw_f(0.09f) + hw_f(0.34f) * h_dk) * h_hao);

    float3 col = float3(h_amb + h_base * h_sun * (h_wrap * h_dk * hw_f(0.34f)) + h_sss + h_sun * h_spec + h_rim);
    // Soft filmic shoulder on flower highlights so saturated petals never bleach white in bloom pass!
    float  lum = dot(col, float3(0.2126, 0.7152, 0.0722));
    if (lum > 1.35) {
        float target_l = 1.35 + (lum - 1.35) / (1.0 + (lum - 1.35) * 0.75);
        col *= (target_l / lum);
    }
    col = apply_underwater_fog(col, dist, world_pos.y, fog_dens * 0.90);
    return float4(max(col, float3(0.0, 0.0, 0.0)), 1.0);
}
