struct CardPush {
    float2 center_px;
    float2 half_px;
    float  rot_rad;
    float  swipe_t;
    float  time_s;
    float  alpha;
    uint   char_id;
    uint   fb_w;
    uint   fb_h;
    uint   flags;
    float4 accent;
    float4 bg_tint;
};
[[vk::push_constant]] CardPush pc;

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

float sd_tri(float2 p, float2 a, float2 b, float2 c) {
    float2 e0 = b - a, e1 = c - b, e2 = a - c;
    float2 v0 = p - a, v1 = p - b, v2 = p - c;
    float2 pq0 = v0 - e0 * saturate(dot(v0, e0) / dot(e0, e0));
    float2 pq1 = v1 - e1 * saturate(dot(v1, e1) / dot(e1, e1));
    float2 pq2 = v2 - e2 * saturate(dot(v2, e2) / dot(e2, e2));
    float s = sign(e0.x * e2.y - e0.y * e2.x);
    float2 d = min(min(float2(dot(pq0, pq0), s * (v0.x * e0.y - v0.y * e0.x)),
                       float2(dot(pq1, pq1), s * (v1.x * e1.y - v1.y * e1.x))),
                       float2(dot(pq2, pq2), s * (v2.x * e2.y - v2.y * e2.x)));
    return -sqrt(d.x) * sign(d.y);
}

float fill_mask(float d) {
    float aa = max(fwidth(d), 0.008);
    return smoothstep(aa, -aa, d);
}

// Expressive procedural SDF portraits in normalized portrait space [-1..+1], +Y down
float3 draw_portrait(float2 p, uint cid, float t, float swipe, float3 accent, float3 bg_tint) {
    // Stylized backdrop with subtle radial spotlight & tech grid
    float rad = length(p * float2(0.85, 1.0));
    float3 col = lerp(bg_tint * 1.45, bg_tint * 0.42, saturate(rad * 0.92));
    float2 grid = abs(frac(p * 6.0) - 0.5);
    float  gline = smoothstep(0.47, 0.495, max(grid.x, grid.y));
    col += accent * gline * 0.045;

    // Gentle breathing bob & natural periodic blink
    float bob   = sin(t * 2.2) * 0.018;
    float bcyc  = frac(t * 0.24 + float(cid) * 0.17);
    float blink = (bcyc > 0.94) ? smoothstep(0.94, 0.97, bcyc) * smoothstep(1.0, 0.97, bcyc) : 0.0;
    float2 gaze = float2(swipe * 0.055, abs(swipe) * 0.015);
    float2 q    = p - float2(0.0, bob);

    if (cid == 0u) {
        // CHAR_DREAMER: Mars Kid / Expedition Commander in orange-white space helmet
        float suit = sd_round_box(q - float2(0.0, 0.78), float2(0.58, 0.36), 0.26);
        col = lerp(col, float3(0.84, 0.40, 0.20), fill_mask(suit));
        float collar = sd_round_box(q - float2(0.0, 0.44), float2(0.38, 0.10), 0.05);
        col = lerp(col, float3(0.28, 0.30, 0.34), fill_mask(collar));
        // Helmet outer shell
        float helm = length(q - float2(0.0, -0.02)) - 0.50;
        col = lerp(col, float3(0.92, 0.90, 0.86), fill_mask(helm));
        // Helmet orange stripe
        float stripe = max(helm, abs(q.x) - 0.09);
        col = lerp(col, float3(0.92, 0.44, 0.16), fill_mask(stripe) * step(q.y, -0.25));
        // Dark reflective visor
        float visor = sd_round_box(q - float2(0.0, 0.02), float2(0.36, 0.25), 0.17);
        col = lerp(col, float3(0.09, 0.14, 0.20), fill_mask(visor));
        // Warm skin face visible softly inside visor
        float face = length((q - float2(0.0, 0.03)) * float2(1.15, 1.0)) - 0.24;
        col = lerp(col, float3(0.82, 0.62, 0.48), fill_mask(max(visor, face)) * 0.88);
        // Expressive eyes following swipe
        float eye_h = lerp(0.048, 0.008, blink);
        float le = sd_round_box(q - float2(-0.10, 0.00) - gaze, float2(0.038, eye_h), eye_h * 0.8);
        float re = sd_round_box(q - float2( 0.10, 0.00) - gaze, float2(0.038, eye_h), eye_h * 0.8);
        col = lerp(col, float3(0.10, 0.12, 0.16), max(fill_mask(le), fill_mask(re)));
        // Hopeful smile
        float sm = abs(length(q - float2(0.0, 0.07)) - 0.085) - 0.015;
        col = lerp(col, float3(0.32, 0.18, 0.14), fill_mask(sm) * step(0.10, q.y));
        // Visor specular arc + tiny pale blue Earth dot reflected!
        float glint = sd_seg(q, float2(-0.24, -0.14), float2(-0.08, -0.17)) - 0.018;
        col = lerp(col, float3(0.82, 0.94, 1.0), fill_mask(glint) * 0.65);
        float earth_dot = length(q - float2(0.20, -0.11)) - 0.032;
        col = lerp(col, float3(0.25, 0.78, 0.98), fill_mask(earth_dot));
    } else if (cid == 1u) {
        // CHAR_GRANDPA: "Great Sage" Vander golden hologram bust (with sly scanline glitch!)
        float scan = 0.82 + 0.18 * sin(p.y * 120.0 + t * 8.0);
        float glitch = step(0.92, sin(t * 2.7) * sin(t * 7.3));
        float2 gq = q + float2(glitch * 0.03 * sin(p.y * 50.0), 0.0);
        // Pedestal + pompous tall robe collar
        float robe = sd_round_box(gq - float2(0.0, 0.72), float2(0.54, 0.34), 0.16);
        float colL = sd_tri(gq, float2(-0.46, 0.45), float2(-0.22, 0.45), float2(-0.36, 0.02));
        float colR = sd_tri(gq, float2( 0.46, 0.45), float2( 0.22, 0.45), float2( 0.36, 0.02));
        float head = length((gq - float2(0.0, -0.04)) * float2(1.12, 0.94)) - 0.33;
        // Grandiose swoop hair
        float hair = sd_round_box(gq - float2(0.0, -0.32), float2(0.33, 0.14), 0.12);
        float sil  = min(min(robe, min(colL, colR)), min(head, hair));
        float3 holo_c = float3(0.98, 0.80, 0.28) * scan;
        col = lerp(col, holo_c * 0.82, fill_mask(sil));
        // Smug eyes + thick mustache
        float le = sd_seg(gq, float2(-0.14, -0.08), float2(-0.05, -0.06)) - 0.022;
        float re = sd_seg(gq, float2( 0.14, -0.08), float2( 0.05, -0.06)) - 0.022;
        float mustL = sd_seg(gq, float2(-0.02, 0.08), float2(-0.18, 0.13)) - 0.032;
        float mustR = sd_seg(gq, float2( 0.02, 0.08), float2( 0.18, 0.13)) - 0.032;
        col = lerp(col, float3(0.35, 0.22, 0.05), max(max(fill_mask(le), fill_mask(re)), max(fill_mask(mustL), fill_mask(mustR))));
        // Periodic glitch reveals hidden champagne glass!
        if (glitch > 0.5) {
            float flute = sd_tri(p, float2(0.45, -0.10), float2(0.65, -0.10), float2(0.55, 0.14));
            float stem  = sd_seg(p, float2(0.55, 0.12), float2(0.55, 0.30)) - 0.015;
            col = lerp(col, float3(0.30, 0.95, 0.98), max(fill_mask(flute), fill_mask(stem)));
        }
    } else if (cid == 2u) {
        // CHAR_TUTOR: Tutor Vex (angular glasses, floating gold star, stern collar)
        float body = sd_round_box(q - float2(0.0, 0.74), float2(0.48, 0.34), 0.14);
        col = lerp(col, float3(0.36, 0.16, 0.20), fill_mask(body));
        float head = sd_round_box(q - float2(0.0, -0.04), float2(0.28, 0.34), 0.18);
        col = lerp(col, float3(0.84, 0.72, 0.64), fill_mask(head));
        float bun = length(q - float2(0.0, -0.42)) - 0.14;
        float hair = sd_round_box(q - float2(0.0, -0.27), float2(0.31, 0.13), 0.10);
        col = lerp(col, float3(0.22, 0.18, 0.24), max(fill_mask(bun), fill_mask(hair)));
        // Sharp angular glasses
        float gl = sd_round_box(q - float2(-0.12, -0.04), float2(0.105, 0.065), 0.02);
        float gr = sd_round_box(q - float2( 0.12, -0.04), float2(0.105, 0.065), 0.02);
        float br = sd_seg(q, float2(-0.02, -0.04), float2(0.02, -0.04)) - 0.014;
        col = lerp(col, float3(0.96, 0.88, 0.74), max(fill_mask(gl), fill_mask(gr)));
        col = lerp(col, float3(0.16, 0.12, 0.16), max(fill_mask(abs(gl) - 0.016), max(fill_mask(abs(gr) - 0.016), fill_mask(br))));
        // Stern pupils + straight mouth
        float lp = length(q - float2(-0.12, -0.04) - gaze * 0.6) - 0.028;
        float rp = length(q - float2( 0.12, -0.04) - gaze * 0.6) - 0.028;
        float mo = sd_seg(q, float2(-0.09, 0.15), float2(0.09, 0.15)) - 0.015;
        col = lerp(col, float3(0.12, 0.08, 0.10), max(max(fill_mask(lp), fill_mask(rp)), fill_mask(mo)));
        // Floating holographic gold propaganda star!
        float2 sp = q - float2(0.54, -0.32 + sin(t * 3.0) * 0.04);
        float  st = min(sd_tri(sp, float2(0.0, -0.14), float2(-0.12, 0.08), float2(0.12, 0.08)),
                        sd_tri(sp, float2(0.0,  0.14), float2(-0.12,-0.08), float2(0.12,-0.08)));
        col = lerp(col, float3(0.98, 0.82, 0.25), fill_mask(st));
    } else if (cid == 3u) {
        // CHAR_SENATOR: High Councilor Vance (crimson cape, gold monocle, fake smile!)
        float cape = sd_round_box(q - float2(0.0, 0.76), float2(0.62, 0.36), 0.18);
        col = lerp(col, float3(0.62, 0.12, 0.18), fill_mask(cape));
        float trim = sd_tri(q, float2(-0.22, 0.42), float2(0.22, 0.42), float2(0.0, 0.85));
        col = lerp(col, float3(0.94, 0.78, 0.32), fill_mask(trim));
        float head = sd_round_box(q - float2(0.0, -0.02), float2(0.32, 0.34), 0.20);
        col = lerp(col, float3(0.86, 0.68, 0.56), fill_mask(head));
        float hair = sd_round_box(q - float2(0.02, -0.31), float2(0.34, 0.12), 0.10);
        col = lerp(col, float3(0.76, 0.78, 0.82), fill_mask(hair));
        // Eyes + gleaming gold monocle on right eye
        float le = length(q - float2(-0.11, -0.05) - gaze * 0.6) - 0.032;
        float re = length(q - float2( 0.12, -0.05) - gaze * 0.6) - 0.038;
        col = lerp(col, float3(0.12, 0.10, 0.12), max(fill_mask(le), fill_mask(re)));
        float mono = abs(length(q - float2(0.12, -0.05)) - 0.105) - 0.018;
        float chain = sd_seg(q, float2(0.22, -0.02), float2(0.26, 0.36)) - 0.008;
        col = lerp(col, float3(0.98, 0.82, 0.26), max(fill_mask(mono), fill_mask(chain)));
        // Overly wide blinding white politician grin
        float grin = sd_round_box(q - float2(0.0, 0.14), float2(0.16, 0.055), 0.045);
        col = lerp(col, float3(0.98, 0.98, 0.99), fill_mask(grin));
    } else if (cid == 4u) {
        // CHAR_ENGINEER: Mira (brass goggles on forehead, tired eyes, headset)
        float jacket = sd_round_box(q - float2(0.0, 0.74), float2(0.52, 0.34), 0.20);
        col = lerp(col, float3(0.24, 0.32, 0.42), fill_mask(jacket));
        float hair = length((q - float2(0.0, -0.06)) * float2(0.92, 0.98)) - 0.38;
        col = lerp(col, float3(0.20, 0.14, 0.12), fill_mask(hair));
        float face = length((q - float2(0.0, 0.02)) * float2(1.06, 0.96)) - 0.30;
        col = lerp(col, float3(0.84, 0.64, 0.50), fill_mask(face));
        // Brass welding goggles pushed up on forehead!
        float strap = sd_round_box(q - float2(0.0, -0.25), float2(0.36, 0.055), 0.03);
        col = lerp(col, float3(0.30, 0.22, 0.16), fill_mask(strap));
        float gl = length(q - float2(-0.14, -0.25)) - 0.105;
        float gr = length(q - float2( 0.14, -0.25)) - 0.105;
        col = lerp(col, float3(0.86, 0.64, 0.24), max(fill_mask(gl), fill_mask(gr)));
        col = lerp(col, float3(0.22, 0.78, 0.74), max(fill_mask(gl + 0.03), fill_mask(gr + 0.03)));
        // Determined slightly-sleepy eyes + wry smirk + boom mic
        float eye_h = lerp(0.036, 0.008, blink);
        float le = sd_round_box(q - float2(-0.11, 0.02) - gaze * 0.7, float2(0.042, eye_h), eye_h * 0.7);
        float re = sd_round_box(q - float2( 0.11, 0.02) - gaze * 0.7, float2(0.042, eye_h), eye_h * 0.7);
        col = lerp(col, float3(0.14, 0.12, 0.14), max(fill_mask(le), fill_mask(re)));
        float sm = sd_seg(q, float2(-0.08, 0.16), float2(0.10, 0.13)) - 0.016;
        col = lerp(col, float3(0.42, 0.22, 0.18), fill_mask(sm));
        float mic = sd_seg(q, float2(0.32, 0.06), float2(0.10, 0.20)) - 0.015;
        col = lerp(col, float3(0.20, 0.22, 0.26), fill_mask(mic));
    } else if (cid == 5u) {
        // CHAR_SI_WARDEN: A.E.G.I.S.-7 (obsidian monolith + luminous cyan concentric iris!)
        float mono = sd_round_box(q - float2(0.0, 0.05), float2(0.46, 0.66), 0.10);
        col = lerp(col, float3(0.08, 0.12, 0.16), fill_mask(mono));
        float rim  = abs(mono) - 0.018;
        col = lerp(col, float3(0.18, 0.72, 0.86), fill_mask(rim) * 0.75);
        // Rotating orbital telemetry ring
        float2 ep = q - float2(0.0, -0.05);
        float ang = atan2(ep.y, ep.x) + t * 0.7;
        float dash = smoothstep(-0.1, 0.1, sin(ang * 6.0));
        float oring = abs(length(ep) - 0.34) - 0.016;
        col += float3(0.20, 0.86, 0.96) * fill_mask(oring) * dash * 0.75;
        // Main glowing cyan iris following swipe!
        float2 ip = ep - gaze * 1.3;
        float  iris_r = 0.21 + 0.02 * sin(t * 3.0) + abs(swipe) * 0.025;
        float  glow = exp(-length(ip) * 5.2);
        col += float3(0.16, 0.85, 0.98) * glow * 0.75;
        float  iris = abs(length(ip) - iris_r) - 0.032;
        float  core = length(ip) - 0.095;
        float3 eye_c = lerp(float3(0.24, 0.94, 1.0), float3(1.0, 0.65, 0.22), saturate(abs(swipe) * 0.55));
        col = lerp(col, eye_c, max(fill_mask(iris), fill_mask(core)));
        // Polite calm LED indicator bar near base
        for (int k = -2; k <= 2; ++k) {
            float ld = length(q - float2(float(k) * 0.10, 0.48)) - 0.022;
            float lp = 0.45 + 0.55 * sin(t * 3.5 + float(k) * 0.9);
            col = lerp(col, float3(0.22, 0.92, 0.88) * lp, fill_mask(ld));
        }
    } else if (cid == 6u) {
        // CHAR_SI_NURSE: L.U.L.L.A.B.Y.-9 (soft ceramic medical pod + live heartbeat wave!)
        float halo = abs(length(q - float2(0.0, -0.02)) - 0.54) - 0.025;
        col += float3(0.36, 0.95, 0.76) * fill_mask(halo) * 0.55;
        float body = sd_round_box(q - float2(0.0, 0.02), float2(0.42, 0.44), 0.34);
        col = lerp(col, float3(0.86, 0.94, 0.93), fill_mask(body));
        float scr = sd_round_box(q - float2(0.0, -0.02), float2(0.32, 0.24), 0.14);
        col = lerp(col, float3(0.06, 0.18, 0.19), fill_mask(scr));
        // Live scrolling gentle heartbeat / lullaby wave inside screen!
        float2 wp = q - float2(0.0, -0.02);
        float wx = wp.x * 9.0 - t * 3.2;
        float pulse_d = frac(wx * 0.25) - 0.5;
        float wy = sin(wx) * 0.045 + exp(-(pulse_d * pulse_d) * 90.0) * 0.095;
        float wave_d = abs(wp.y + wy) - 0.015;
        col = lerp(col, float3(0.32, 0.98, 0.78), fill_mask(max(scr, wave_d)));
        // Cute medical cross emblem on forehead
        float ch = sd_round_box(q - float2(0.0, -0.34), float2(0.075, 0.022), 0.01);
        float cv = sd_round_box(q - float2(0.0, -0.34), float2(0.022, 0.075), 0.01);
        col = lerp(col, float3(0.22, 0.82, 0.66), max(fill_mask(ch), fill_mask(cv)));
    } else if (cid == 7u) {
        // CHAR_POD: Sleeper Pod #4,812,009 (frosted glass cylinder + peaceful zero-state human!)
        float capT = sd_round_box(q - float2(0.0, -0.60), float2(0.44, 0.10), 0.05);
        float capB = sd_round_box(q - float2(0.0,  0.64), float2(0.44, 0.10), 0.05);
        float tube = sd_round_box(q - float2(0.0,  0.02), float2(0.38, 0.58), 0.16);
        col = lerp(col, float3(0.12, 0.30, 0.42), fill_mask(tube));
        // Soft cryo mist glow inside
        float mist = exp(-length((q - float2(0.0, 0.10)) * float2(1.4, 0.9)) * 2.2);
        col += float3(0.34, 0.80, 0.98) * mist * fill_mask(tube) * 0.55;
        // Peaceful unaging sleeping human silhouette (zero distress, closed eyes!)
        float sh = sd_round_box(q - float2(0.0, 0.44), float2(0.28, 0.22), 0.16);
        float hd = length((q - float2(0.0, 0.02)) * float2(1.08, 0.92)) - 0.19;
        col = lerp(col, float3(0.68, 0.88, 0.96), fill_mask(max(tube, min(sh, hd))) * 0.72);
        // Serene closed sleeping eyelids
        float le = sd_seg(q, float2(-0.10, 0.02), float2(-0.03, 0.035)) - 0.011;
        float re = sd_seg(q, float2( 0.03, 0.035), float2( 0.10, 0.02)) - 0.011;
        col = lerp(col, float3(0.14, 0.30, 0.42), max(fill_mask(le), fill_mask(re)));
        // Vertical glass reflection streak + metallic caps
        float refl = sd_seg(q, float2(-0.26, -0.44), float2(-0.26, 0.44)) - 0.025;
        col = lerp(col, float3(0.88, 0.96, 1.0), fill_mask(refl) * 0.35);
        col = lerp(col, float3(0.36, 0.44, 0.50), max(fill_mask(capT), fill_mask(capB)));
    } else if (cid == 8u) {
        // CHAR_BLACKBOX: Year-0 Charred Flight Recorder (orange titanium + live audio waveform)
        float box = sd_round_box(q - float2(0.0, 0.02), float2(0.50, 0.40), 0.08);
        col = lerp(col, float3(0.86, 0.42, 0.12), fill_mask(box));
        float scorch = length(q - float2(0.32, -0.24)) - 0.26;
        col = lerp(col, float3(0.14, 0.11, 0.10), fill_mask(max(box, scorch)) * 0.72);
        // Recessed amber oscilloscope screen
        float scr = sd_round_box(q - float2(0.0, -0.02), float2(0.36, 0.19), 0.04);
        col = lerp(col, float3(0.10, 0.08, 0.06), fill_mask(scr));
        float aw = sin(q.x * 26.0 + t * 9.0) * sin(q.x * 7.0 - t * 3.0) * 0.10;
        float wave = abs((q.y + 0.02) - aw) - 0.015;
        col = lerp(col, float3(1.0, 0.72, 0.22), fill_mask(max(scr, wave)));
        // Blinking amber REC LED
        float led = length(q - float2(-0.34, 0.28)) - 0.036;
        float rec_p = 0.35 + 0.65 * step(0.0, sin(t * 5.0));
        col = lerp(col, float3(1.0, 0.24, 0.18) * rec_p, fill_mask(led));
    } else {
        // CHAR_DRONE: BEEP-04 (adorable beat-up cube janitor bot + tiny broom!)
        // Little broom sticking out the right side!
        float handle = sd_seg(q, float2(0.34, 0.24), float2(0.68, -0.32)) - 0.024;
        float brist  = sd_tri(q, float2(0.62, -0.26), float2(0.76, -0.44), float2(0.50, -0.42));
        col = lerp(col, float3(0.64, 0.46, 0.26), fill_mask(handle));
        col = lerp(col, float3(0.92, 0.80, 0.40), fill_mask(brist));
        // Antenna with glowing tip
        float ant = sd_seg(q, float2(0.0, -0.30), float2(-0.08 + swipe * 0.06, -0.58)) - 0.018;
        float tip = length(q - float2(-0.08 + swipe * 0.06, -0.59)) - 0.048;
        col = lerp(col, float3(0.45, 0.50, 0.46), fill_mask(ant));
        col = lerp(col, float3(0.76, 0.98, 0.34), fill_mask(tip));
        // Cube chassis + wheels
        float wl = sd_round_box(q - float2(-0.28, 0.42), float2(0.12, 0.09), 0.05);
        float wr = sd_round_box(q - float2( 0.28, 0.42), float2(0.12, 0.09), 0.05);
        col = lerp(col, float3(0.16, 0.18, 0.18), max(fill_mask(wl), fill_mask(wr)));
        float body = sd_round_box(q - float2(0.0, 0.04), float2(0.42, 0.36), 0.11);
        col = lerp(col, float3(0.52, 0.60, 0.50), fill_mask(body));
        float face = sd_round_box(q - float2(0.0, 0.00), float2(0.32, 0.21), 0.07);
        col = lerp(col, float3(0.08, 0.12, 0.10), fill_mask(face));
        // Huge adorable glowing LED eyes tracking swipe!
        float eh = lerp(0.075, 0.012, blink);
        float le = sd_round_box(q - float2(-0.12, 0.00) - gaze * 0.9, float2(0.062, eh), eh * 0.85);
        float re = sd_round_box(q - float2( 0.12, 0.00) - gaze * 0.9, float2(0.062, eh), eh * 0.85);
        col = lerp(col, float3(0.74, 0.98, 0.38), max(fill_mask(le), fill_mask(re)));
    }

    // Subtle portrait inner vignette
    col *= (1.0 - 0.28 * saturate(rad * rad * 0.85));
    return col;
}

[shader("fragment")]
float4 main([[vk::location(0)]] float2 local_px : TEXCOORD0) : SV_Target0 {
    float  r  = 22.0;
    float  d  = sd_round_box(local_px, pc.half_px, r);
    float  aa = max(fwidth(d), 0.85);

    // Soft elevated drop shadow
    float  sh_d = sd_round_box(local_px - float2(0.0, 12.0), pc.half_px, r);
    float  sh_a = smoothstep(24.0, -4.0, sh_d) * 0.50 * pc.alpha;

    float body_m = smoothstep(aa, -aa, d);
    if (body_m <= 0.002 && sh_a <= 0.002) {
        discard;
    }

    // Card back (deck stack layer underneath active card)
    if (pc.char_id >= 99u) {
        float3 back_col = float3(0.11, 0.13, 0.17);
        float  bdr      = smoothstep(aa, -aa, d) - smoothstep(aa, -aa, d + 2.5);
        back_col = lerp(back_col, float3(0.24, 0.28, 0.34), saturate(bdr));
        float3 rgb = srgb3(back_col);
        float  a   = body_m * pc.alpha;
        float  oa  = a + sh_a * (1.0 - a);
        return float4((rgb * a) / max(oa, 1.0e-4), oa);
    }

    // Active card surface: dark obsidian slate card body with warm bevel
    float3 card_col = float3(0.10, 0.115, 0.145);
    // Subtle vertical paper-tech gradient
    float  gy = saturate((local_px.y + pc.half_px.y) / max(pc.half_px.y * 2.0, 1.0));
    card_col = lerp(float3(0.135, 0.15, 0.185), float3(0.085, 0.095, 0.125), gy);

    // Portrait frame rectangle occupying upper portion of card
    float  pad_x  = 16.0;
    float  port_w = pc.half_px.x - pad_x;
    float  port_h = pc.half_px.y * 0.62;
    float2 port_c = float2(0.0, -pc.half_px.y + pad_x + port_h);
    float2 port_p = local_px - port_c;
    float  pd     = sd_round_box(port_p, float2(port_w, port_h), 14.0);
    float  pmask  = smoothstep(aa, -aa, pd);

    if (pmask > 0.001) {
        float2 norm_p = port_p / max(min(port_w, port_h), 1.0);
        float3 pcol   = draw_portrait(norm_p, pc.char_id, pc.time_s, pc.swipe_t, pc.accent.rgb, pc.bg_tint.rgb);

        // Translucent swipe-decision banner at top of portrait when swiping!
        float sw_abs = abs(pc.swipe_t);
        if ((pc.flags & 1u) != 0u && sw_abs > 0.06) {
            float ban_y = port_p.y + port_h; // 0 at top of portrait
            float ban_m = smoothstep(74.0, 56.0, ban_y);
            float3 ban_c = (pc.swipe_t < 0.0) ? float3(0.18, 0.10, 0.06) : float3(0.05, 0.14, 0.18);
            pcol = lerp(pcol, ban_c, ban_m * saturate(sw_abs * 1.35) * 0.86);
        }

        card_col = lerp(card_col, pcol, pmask);
    }

    // Crisp portrait inner border
    float pbdr = saturate(smoothstep(aa, -aa, pd) - smoothstep(aa, -aa, pd + 2.0));
    card_col   = lerp(card_col, pc.accent.rgb * 0.72, pbdr * 0.65);

    // Outer card border glows toward swipe choice color as you lean!
    float3 border_c = lerp(pc.accent.rgb * 0.55,
                           (pc.swipe_t < 0.0) ? float3(0.98, 0.62, 0.24) : float3(0.24, 0.92, 0.96),
                           saturate(abs(pc.swipe_t)));
    float obdr = saturate(smoothstep(aa, -aa, d) - smoothstep(aa, -aa, d + 2.6));
    card_col   = lerp(card_col, border_c, obdr * 0.92);

    float3 rgb = srgb3(card_col);
    float  a   = body_m * pc.alpha;
    float  oa  = a + sh_a * (1.0 - a);
    return float4((rgb * a) / max(oa, 1.0e-4), oa);
}
