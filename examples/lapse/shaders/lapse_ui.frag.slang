struct UiPush {
    uint64_t insts_bda;
    uint     fb_w;
    uint     fb_h;
    float    time_s;
    float    pad;
};
[[vk::push_constant]] UiPush pc;

float srgb_to_lin(float c) {
    c = saturate(c);
    return (c <= 0.04045) ? (c / 12.92) : pow((c + 0.055) / 1.055, 2.4);
}
float3 srgb3(float3 c) {
    return float3(srgb_to_lin(c.r), srgb_to_lin(c.g), srgb_to_lin(c.b));
}

float sd_round_box(float2 p, float2 b, float r) {
    float2 q = abs(p) - b + float2(r, r);
    return length(max(q, float2(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

float sd_seg(float2 p, float2 a, float2 b) {
    float2 pa = p - a;
    float2 ba = b - a;
    float  h  = saturate(dot(pa, ba) / max(dot(ba, ba), 1.0e-5));
    return length(pa - ba * h);
}

// Analytical SDF icons in normalized [-1..+1] space (+Y down)
float sd_icon_bio(float2 p) {
    // Stylized leaf / biosphere dome
    float2 q = float2(p.x, p.y + 0.05);
    float d1 = length((q - float2(-0.46, 0.0)) * float2(1.0, 0.85)) - 0.86;
    float d2 = length((q - float2( 0.46, 0.0)) * float2(1.0, 0.85)) - 0.86;
    float leaf = max(d1, d2);
    // Subtract center vein cut
    float vein = sd_seg(q, float2(0.0, 0.65), float2(0.0, -0.45)) - 0.055;
    float stem = sd_seg(q, float2(0.0, 0.60), float2(0.0,  0.82)) - 0.065;
    return min(max(leaf, -vein), stem);
}

float sd_icon_crew(float2 p) {
    // Stylized astronaut helmet + shoulders
    float head = length(p - float2(0.0, -0.36)) - 0.30;
    float body = sd_round_box(p - float2(0.0, 0.38), float2(0.56, 0.36), 0.28);
    // Cut visor slit out of helmet for unmistakable sci-fi silhouette
    float visor = sd_round_box(p - float2(0.0, -0.36), float2(0.18, 0.08), 0.05);
    return min(max(head, -visor), body);
}

float sd_icon_si(float2 p) {
    // Concentric Super-Intelligence optical iris + neural diamond
    float outer = abs(length(p) - 0.64) - 0.11;
    float core  = length(p) - 0.25;
    float hbar  = sd_round_box(p, float2(0.84, 0.07), 0.03);
    float vbar  = sd_round_box(p, float2(0.07, 0.84), 0.03);
    float cross = min(hbar, vbar);
    float ring  = min(outer, core);
    return min(ring, max(cross, -(length(p) - 0.56)));
}

float sd_icon_mars(float2 p) {
    // Stylized Mars planet + orbital ring + rocket chevron
    float planet = length(p - float2(0.0, 0.06)) - 0.46;
    float2 rp = float2(p.x * 0.88 + p.y * 0.45, -p.x * 0.45 + p.y * 0.88);
    float ring = abs(length(rp * float2(0.85, 2.6)) - 0.68) - 0.075;
    float star = length(p - float2(0.54, -0.48)) - 0.13;
    return min(min(planet, ring), star);
}

[shader("fragment")]
float4 main(
    [[vk::location(0)]] float2 local_px    : TEXCOORD0,
    [[vk::location(1)]] float2 half_px     : TEXCOORD1,
    [[vk::location(2)]] float4 fill_rgba   : TEXCOORD2,
    [[vk::location(3)]] float4 border_rgba : TEXCOORD3,
    [[vk::location(4)]] float4 params      : TEXCOORD4) : SV_Target0
{
    int kind = int(round(params.z));

    // Kind 0: Rounded rectangle with optional soft shadow & border
    if (kind == 0) {
        float r = min(params.x, min(half_px.x, half_px.y));
        float d = sd_round_box(local_px, half_px, r);
        float aa = max(fwidth(d), 0.75);

        // Soft drop shadow outside box if params.w > 0.01
        float sh_str = params.w;
        float sh_d   = sd_round_box(local_px - float2(0.0, 4.0), half_px, r);
        float sh_a   = (sh_str > 0.01) ? (smoothstep(10.0, -2.0, sh_d) * sh_str * 0.45) : 0.0;

        float body_a = smoothstep(aa, -aa, d);
        float3 rgb   = srgb3(fill_rgba.rgb);
        float  alpha = fill_rgba.a * body_a;

        if (params.y > 0.1 && border_rgba.a > 0.001) {
            float inner = smoothstep(aa, -aa, d + params.y);
            float bmask = saturate(body_a - inner);
            float3 brgb = srgb3(border_rgba.rgb);
            float ba    = border_rgba.a * bmask;
            float comb_a = alpha + ba * (1.0 - alpha);
            rgb   = lerp(rgb, brgb, ba / max(comb_a, 1.0e-4));
            alpha = comb_a;
        }

        // Composite drop shadow behind body
        float out_a = alpha + sh_a * (1.0 - alpha);
        if (out_a <= 0.002) {
            discard;
        }
        float3 out_rgb = (rgb * alpha) / max(out_a, 1.0e-4);
        return float4(out_rgb, out_a);
    }

    // Kind 1: Smooth glowing circle (preview dot / particle / badge pip)
    if (kind == 1) {
        float rad = min(half_px.x, half_px.y);
        float d   = length(local_px) - rad;
        float aa  = max(fwidth(d), 0.85);
        float a   = smoothstep(aa, -aa, d) * fill_rgba.a;
        if (a <= 0.002) {
            discard;
        }
        return float4(srgb3(fill_rgba.rgb), a);
    }

    // Kind 2..5: Lapse Vertical-Fill Pillar Icons!
    float sc = min(half_px.x, half_px.y);
    float2 np = local_px / max(sc, 1.0);
    float d = 1.0;
    if (kind == 2)      d = sd_icon_bio(np);
    else if (kind == 3) d = sd_icon_crew(np);
    else if (kind == 4) d = sd_icon_si(np);
    else                d = sd_icon_mars(np);

    float aa = max(fwidth(d), 0.035);
    float mask = smoothstep(aa, -aa, d);
    if (mask <= 0.002) {
        discard;
    }

    // Vertical fill line: np.y goes from +0.85 (bottom) to -0.85 (top)
    float y01    = saturate((0.85 - np.y) / 1.70);
    float fill_t = saturate(params.w);
    float filled = smoothstep(fill_t + 0.025, fill_t - 0.025, y01);

    // Subtle glass specular highlight across upper-left of icon
    float sheen = smoothstep(0.65, -0.55, np.x + np.y) * 0.14;
    float3 empty_c = srgb3(border_rgba.rgb);
    float3 full_c  = srgb3(fill_rgba.rgb);
    float3 col     = lerp(empty_c, full_c, filled) + float3(sheen) * filled;

    // Bright meniscus line right at the liquid level
    float meniscus = smoothstep(0.045, 0.0, abs(y01 - fill_t)) * step(0.03, fill_t) * step(fill_t, 0.97);
    col += float3(0.45) * meniscus;

    return float4(col, mask * fill_rgba.a);
}
