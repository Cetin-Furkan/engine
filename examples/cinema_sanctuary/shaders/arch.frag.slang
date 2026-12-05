#include "cinema_common.slang"

[[vk::binding(0, 0)]] Sampler2D g_shadow_tex;

struct ArchPush {
    uint64_t ubo_bda;
    uint64_t verts_bda;
};
[[vk::push_constant]] ArchPush pc;

// Build an orthonormal tangent frame from world normal
static inline void make_tbn(float3 n, out float3 t, out float3 b) {
    float3 up = abs(n.y) < 0.92 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    t = normalize(cross(up, n));
    b = cross(n, t);
}

// GGX microfacet specular (Isotropic + Clearcoat wet glaze)
static inline float3 eval_ggx(float3 n, float3 v, float3 l, float rough, float3 f0) {
    float3 h = normalize(v + l);
    float ndotl = max(dot(n, l), 0.0);
    float ndotv = max(dot(n, v), 1.0e-4);
    float ndoth = max(dot(n, h), 0.0);
    float vdoth = max(dot(v, h), 0.0);

    float a  = max(rough * rough, 0.002);
    float a2 = a * a;
    float d  = ndoth * ndoth * (a2 - 1.0) + 1.0;
    float D  = a2 / (3.14159265 * d * d + 1.0e-6);

    float k  = (rough + 1.0) * (rough + 1.0) * 0.125;
    float gv = ndotv / (ndotv * (1.0 - k) + k);
    float gl = ndotl / (ndotl * (1.0 - k) + k);
    float G  = gv * gl;

    float3 F = f0 + (1.0 - f0) * pow(1.0 - vdoth, 5.0);
    return (D * G * F) / (4.0 * ndotv * ndotl + 1.0e-4) * ndotl;
}

[shader("fragment")]
float4 main(
    [[vk::location(0)]] float3 world_pos : TEXCOORD0,
    [[vk::location(1)]] float3 world_nrm : TEXCOORD1,
    [[vk::location(2)]] float4 uv_misc   : TEXCOORD2,
    [[vk::location(3)]] float2 mat_ao    : TEXCOORD3) : SV_Target0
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

    float3 N = normalize(world_nrm);
    float3 T, B;
    make_tbn(N, T, B);

    float3 V    = normalize(cam_pos - world_pos);
    float  dist = length(cam_pos - world_pos);
    int    mat  = int(mat_ao.x + 0.5);
    float  ao   = mat_ao.y;
    float2 uv   = uv_misc.xy;

    float3 albedo = float3(0.25, 0.30, 0.30);
    float  rough  = 0.35;
    float  metal  = 0.0;
    float  coat   = 0.0; // wet specular clearcoat
    float3 N_pert = N;

    if (mat == 0) {
        // ---- MATERIAL 0: Wet Submerged Glazed Ceramic Square Tiles (0.215m grid) ----
        float  tile_sz = 0.215;
        float2 t_uv    = uv / tile_sz;
        float2 t_id    = floor(t_uv);
        float2 t_f     = frac(t_uv);

        // Recessed dark grout groove + crisp beveled tile rim
        float2 edge_d  = min(t_f, 1.0 - t_f);
        float  grout   = 1.0 - smoothstep(0.022, 0.044, min(edge_d.x, edge_d.y));
        float  bevel_x = smoothstep(0.095, 0.025, t_f.x) - smoothstep(0.905, 0.975, t_f.x);
        float  bevel_y = smoothstep(0.095, 0.025, t_f.y) - smoothstep(0.905, 0.975, t_f.y);

        // Per-tile subtle installation tilt & glaze micro-undulation
        float2 h2      = hash22(t_id + float2(uv_misc.z * 7.1, 3.7));
        float  wav     = fbm2d(uv * 2.8) * 2.0 - 1.0;
        float2 slope   = float2(bevel_x, bevel_y) * 0.42 + (h2 - 0.5) * 0.055 + float2(wav, -wav) * 0.025;
        N_pert = normalize(N + T * slope.x + B * slope.y);

        // Cool weathered hospital/pool mint-ivory glaze with subtle per-tile tint
        float3 tile_col = lerp(float3(0.36, 0.48, 0.46), float3(0.48, 0.59, 0.56), h2.x);
        tile_col *= (0.90 + 0.16 * h2.y);

        // Organic water-damage grime & dark algae stains bleeding down from upper ceiling
        float  stain_n  = fbm2d(float2(uv.x * 0.72 + uv_misc.z, uv.y * 0.42));
        float  drip_n   = fbm2d(float2(uv.x * 3.1, uv.y * 0.55));
        float  top_band = smoothstep(2.9, 4.80, world_pos.y);
        float  bot_band = smoothstep(1.1, 0.0, world_pos.y);
        float  grime    = saturate(top_band * smoothstep(0.34, 0.72, stain_n * 0.75 + drip_n * 0.35) * 1.15);
        // Dark chipped/stained water-damage blotch on right upper wall (matching reference!)
        float  patch_r  = (world_pos.x > 0.5)
            ? smoothstep(0.46, 0.76, fbm2d(float2(world_pos.z * 0.55 - 1.8, world_pos.y * 0.65))) * smoothstep(2.3, 4.1, world_pos.y)
            : 0.0;
        grime = saturate(grime + patch_r * 0.88 + bot_band * smoothstep(0.45, 0.80, stain_n) * 0.55);

        float3 grout_c  = float3(0.014, 0.026, 0.026);
        float3 grime_c  = float3(0.024, 0.042, 0.036);
        albedo = lerp(tile_col, grime_c, grime * 0.86);
        albedo = lerp(albedo, grout_c, grout * 0.96);

        rough = lerp(0.10, 0.44, grime);
        rough = lerp(rough, 0.82, grout);
        coat  = (1.0 - grout) * lerp(0.92, 0.25, grime);
    } else if (mat == 1) {
        // ---- MATERIAL 1: Wet Worn Concrete Stair Treads & Risers ----
        float f1 = fbm2d(uv * 2.4);
        float f2 = fbm2d(uv * 9.5);
        float edge_wear = saturate(uv_misc.w); // 1.0 right along stair nosing!

        float3 conc_dry = lerp(float3(0.18, 0.23, 0.22), float3(0.28, 0.34, 0.31), f1);
        float3 moss_c   = float3(0.042, 0.115, 0.058);
        // Moss/algae creeps up from the outer edges of the steps
        float  side_moss = smoothstep(0.55, 1.35, abs(world_pos.x)) * smoothstep(0.32, 0.68, f1);
        float  low_moss  = smoothstep(1.2, 0.0, world_pos.y) * smoothstep(0.35, 0.72, f1);
        float  moss_k    = saturate(side_moss * 0.85 + low_moss * 0.75) * (1.0 - edge_wear * 0.7);

        albedo = lerp(conc_dry, moss_c, moss_k);
        // Slightly lighter, smoother worn concrete along each stair nosing catching rim light
        albedo = lerp(albedo, float3(0.40, 0.48, 0.45), edge_wear * 0.55);

        float2 bump = float2(f2 - 0.5, fbm2d(uv * 9.5 + float2(7.3, 4.1)) - 0.5) * 0.16;
        N_pert = normalize(N + T * bump.x + B * bump.y);
        rough  = lerp(0.24, 0.09, edge_wear) + moss_k * 0.32;
        coat   = lerp(0.65, 0.98, edge_wear) * (1.0 - moss_k * 0.6);
    } else if (mat == 2) {
        // ---- MATERIAL 2: Wet Weathered Galvanized / Painted Steel Handrail ----
        float f1 = fbm2d(uv * 6.0);
        albedo = lerp(float3(0.18, 0.24, 0.23), float3(0.34, 0.40, 0.38), f1);
        metal  = 0.62;
        rough  = lerp(0.16, 0.34, f1);
        coat   = 0.85;
    } else if (mat == 3) {
        // ---- MATERIAL 3: Dark Submerged Mossy Stone Floor / Central Path ----
        float f1 = fbm2d(uv * 1.9);
        float f2 = fbm2d(uv * 6.8);
        float3 stone = lerp(float3(0.035, 0.058, 0.055), float3(0.085, 0.135, 0.115), f1);
        float3 moss  = lerp(float3(0.025, 0.088, 0.045), float3(0.065, 0.165, 0.072), f2);
        albedo = lerp(stone, moss, smoothstep(0.32, 0.72, f1 * 0.6 + f2 * 0.4));
        float2 bump = float2(f2 - 0.5, fbm2d(uv * 6.8 + 5.1) - 0.5) * 0.24;
        N_pert = normalize(N + T * bump.x + B * bump.y);
        rough  = 0.18;
        coat   = 0.80;
    } else {
        // ---- MATERIAL 4: Dark Submerged Concrete Beams / Under-Stair Soffit ----
        float f1 = fbm2d(uv * 2.0);
        albedo = lerp(float3(0.035, 0.052, 0.052), float3(0.080, 0.105, 0.102), f1);
        rough  = 0.45;
        coat   = 0.35;
    }

    // ---- Lighting Evaluation ----
    float shadow = sample_shadow_pcf_ptr(g_shadow_tex, &ubo->shadow_vp[0], world_pos, N, sun_dir);
    float beam   = evaluate_sunbeam_caustic(world_pos, sun_dir, water_y, time_s, caust_k);

    // Extra dappled caustic glow directly onto stair nosings & left tiled wall patch
    float ndotl  = max(dot(N_pert, sun_dir), 0.0);
    // Slight grazing wrap for wet micro-bevels on stair edges
    float wrap_l = saturate((dot(N_pert, sun_dir) + 0.18) / 1.18);

    float3 sun_col = float3(0.84, 1.00, 0.94) * sun_int;
    float3 f0      = lerp(float3(0.04, 0.04, 0.04), albedo, metal);
    float3 diff_k  = albedo * (1.0 - metal) * (1.0 / 3.14159265);

    float  direct_mask = shadow * beam;
    float3 direct_diff = diff_k * sun_col * (ndotl * direct_mask);
    float3 direct_spec = eval_ggx(N_pert, V, sun_dir, rough, f0) * sun_col * direct_mask;
    float3 coat_spec   = eval_ggx(N_pert, V, sun_dir, 0.06, float3(0.04, 0.04, 0.04)) * sun_col * (coat * direct_mask * 1.45);

    // Stair-nosing & handrail grazing rim highlight from the overhead Snell's window glow
    float  fres = pow(1.0 - max(dot(N_pert, V), 0.0), 4.0);
    float3 rim_dir = normalize(float3(0.24, 0.90, 0.36));
    float  rim_hit = pow(max(dot(reflect(-V, N_pert), rim_dir), 0.0), 22.0);
    // Crisp glowing stair nosings across the stairs, refined metallic edge on handrail (never over-clipped!)
    float  stair_rim = (mat == 1) ? (uv_misc.w * (0.28 + 0.72 * shadow) * (0.45 + 1.55 * beam)) : 0.0;
    float  rail_rim  = (mat == 2) ? (uv_misc.w * (0.25 + 0.75 * shadow) * (0.25 + 0.65 * beam)) : 0.0;
    float3 rim_glow  = float3(0.76, 0.96, 0.90) * (rim_hit * coat * (0.22 + 0.85 * direct_mask) + stair_rim * 0.95 + rail_rim * 0.58);

    // Submerged bounced GI ambient (rich chiaroscuro: deep dark upper corners, glowing misty core!)
    float  corridor_open = smoothstep(-2.45, 0.45, world_pos.x) * 0.35 + 0.65;
    float  shaft_prox    = exp(-length(world_pos.xz - float2(0.15, 7.2)) * 0.21);
    float3 sky_bounce    = lerp(float3(0.012, 0.042, 0.044), float3(0.072, 0.175, 0.168),
                                saturate(N_pert.y * 0.45 + 0.55)) * (0.42 + 0.95 * shaft_prox) * corridor_open;
    // Gentle vertical falloff on side tiled walls so upper corners stay moody & photographic
    float  wall_facing   = abs(N_pert.x);
    float  wall_mid_z    = exp(-abs(world_pos.z - 5.4) * 0.24);
    float  wall_glow     = wall_facing * (0.35 + 0.55 * wall_mid_z) * smoothstep(4.85, 2.2, world_pos.y) * smoothstep(0.1, 1.4, world_pos.y);
    sky_bounce          += float3(0.032, 0.095, 0.092) * wall_glow;

    // Soft warm botanical bounce onto lower walls & floor near the wildflower banks
    float  meadow_prox   = exp(-max(world_pos.y - 0.35, 0.0) * 1.45) * smoothstep(7.2, 2.5, world_pos.z);
    float3 meadow_bounce = float3(0.024, 0.054, 0.028) * meadow_prox;

    float3 ambient = albedo * (sky_bounce + meadow_bounce) * ao;
    // Wet tile specular reflection of the glowing teal corridor mist & water ceiling
    float3 refl_d   = reflect(-V, N_pert);
    float  refl_up  = saturate(refl_d.y * 0.7 + 0.3);
    float3 env_refl = lerp(float3(0.010, 0.028, 0.030), float3(0.11, 0.24, 0.23), refl_up)
                    * (0.38 + 0.65 * shaft_prox) * ao;
    float3 spec_amb = env_refl * (fres * coat * 0.90 + 0.04);

    // Subtle secondary caustic bounce on left wall & floor
    float  caust_soft = (caust_k > 1.0e-4)
        ? caust_k * caustic_pattern(world_pos.xz * 0.78 + world_pos.y * 0.25, time_s * 0.65)
        : 0.0;
    float3 caust_fill = albedo * float3(0.24, 0.48, 0.44) * (caust_soft * shadow * wrap_l * shaft_prox * 0.28);

    // Organic sunlit window/dappled foliage light patch on the left tiled wall (soft botanical shadow breakup!)
    float  left_wall_patch = 0.0;
    if (mat == 0 && world_pos.x < -2.2) {
        float2 p_lp = (world_pos.zy - float2(2.35, 1.85)) / float2(1.05, 0.92);
        float  env  = exp(-dot(p_lp, p_lp) * 1.45);
        float  org  = fbm2d(float2(world_pos.z * 1.15 + world_pos.y * 0.65, world_pos.y * 1.45 - world_pos.z * 0.45));
        float  dapple = smoothstep(0.32, 0.64, org);
        left_wall_patch = env * (0.22 + 0.78 * dapple);
    }
    float3 patch_lit = albedo * float3(0.92, 1.00, 0.95) * (left_wall_patch * 1.55 * (0.78 + 0.45 * caust_soft));

    float3 col = ambient + spec_amb + direct_diff + direct_spec + coat_spec + rim_glow + caust_fill + patch_lit;
    col = apply_underwater_fog(col, dist, world_pos.y, fog_dens);
    return float4(max(col, float3(0.0, 0.0, 0.0)), 1.0);
}
