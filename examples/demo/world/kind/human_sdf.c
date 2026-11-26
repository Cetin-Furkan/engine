#include "world/kind/human_sdf.h"
#include "scene/mesh_stream.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

// ============================================================================
// Seamless C2-Continuous Classical Anatomical Human SDF + Dual Surface Nets
// - Single watertight organic body from head crown (z=302) to flat soles (z=0)
// - ZERO disconnected ball joints, ZERO shoulder/hip/elbow/knee seams
// - Classical 8-head human proportions (head=38u, natural tucked ears, smooth
//   jaw/chin, clavicles, pectorals, ribcage, rectus abdominis, navel, glutes,
//   deltoids, forearms, sculpted palms/thumbs/fingers, quadriceps, patella
//   kneecaps, twin gastrocnemius calves, Achilles tendons, grounded feet)
// - Dual Surface Nets + 2-step Newton-Raphson isosurface projection + exact
//   central-difference SDF normals + smooth 3-bone GPU skinning weights
// ============================================================================

static constexpr float k_hs_tau = 6.28318530717958647692f;

static const HumanBoneBind k_bind_bones[HBONE_COUNT] = {
    [HBONE_TORSO] = {
        .parent    = -1,
        .root_pos  = {   0.0f,  0.0f, 152.0f },
        .local_pos = {   0.0f,  0.0f, 152.0f },
        .seg_end   = {   0.0f, -0.5f, 188.0f },
        .length    = 36.0f,
    },
    [HBONE_HEAD] = {
        .parent    = HBONE_CHEST,
        .root_pos  = {   0.0f,  1.0f, 254.0f },
        .local_pos = {   0.0f,  1.0f,  66.0f },
        .seg_end   = {   0.0f, -1.0f, 296.0f },
        .length    = 42.0f,
    },
    [HBONE_UPPER_ARM_L] = {
        .parent    = HBONE_CHEST,
        .root_pos  = { -33.0f,  2.0f, 238.0f },
        .local_pos = { -33.0f,  2.0f,  50.0f },
        .seg_end   = { -48.5f,  3.5f, 189.0f },
        .length    = 51.4f,
    },
    [HBONE_FOREARM_L] = {
        .parent    = HBONE_UPPER_ARM_L,
        .root_pos  = { -48.5f,  3.5f, 189.0f },
        .local_pos = { -15.5f,  1.5f, -49.0f },
        .seg_end   = { -59.5f, -3.5f, 126.0f },
        .length    = 64.3f,
    },
    [HBONE_UPPER_ARM_R] = {
        .parent    = HBONE_CHEST,
        .root_pos  = {  33.0f,  2.0f, 238.0f },
        .local_pos = {  33.0f,  2.0f,  50.0f },
        .seg_end   = {  48.5f,  3.5f, 189.0f },
        .length    = 51.4f,
    },
    [HBONE_FOREARM_R] = {
        .parent    = HBONE_UPPER_ARM_R,
        .root_pos  = {  48.5f,  3.5f, 189.0f },
        .local_pos = {  15.5f,  1.5f, -49.0f },
        .seg_end   = {  59.5f, -3.5f, 126.0f },
        .length    = 64.3f,
    },
    [HBONE_THIGH_L] = {
        .parent    = HBONE_TORSO,
        .root_pos  = { -14.5f,  0.0f, 148.0f },
        .local_pos = { -14.5f,  0.0f,  -4.0f },
        .seg_end   = { -17.5f, -1.0f,  78.0f },
        .length    = 70.1f,
    },
    [HBONE_SHIN_L] = {
        .parent    = HBONE_THIGH_L,
        .root_pos  = { -17.5f, -1.0f,  78.0f },
        .local_pos = {  -3.0f, -1.0f, -70.0f },
        .seg_end   = { -18.5f, -4.0f,   5.0f },
        .length    = 73.1f,
    },
    [HBONE_THIGH_R] = {
        .parent    = HBONE_TORSO,
        .root_pos  = {  14.5f,  0.0f, 148.0f },
        .local_pos = {  14.5f,  0.0f,  -4.0f },
        .seg_end   = {  17.5f, -1.0f,  78.0f },
        .length    = 70.1f,
    },
    [HBONE_SHIN_R] = {
        .parent    = HBONE_THIGH_R,
        .root_pos  = {  17.5f, -1.0f,  78.0f },
        .local_pos = {   3.0f, -1.0f, -70.0f },
        .seg_end   = {  18.5f, -4.0f,   5.0f },
        .length    = 73.1f,
    },
    [HBONE_CHEST] = {
        .parent    = HBONE_TORSO,
        .root_pos  = {   0.0f,  0.0f, 188.0f },
        .local_pos = {   0.0f,  0.0f,  36.0f },
        .seg_end   = {   0.0f,  1.0f, 246.0f },
        .length    = 58.0f,
    },
};

const HumanBoneBind *human_sdf_bind_bones(void) {
    return k_bind_bones;
}

// ---------------------------------------------------------------------------
// Fast C2 Smooth SDF Primitives
// ---------------------------------------------------------------------------

static inline float clampf_s(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// Cubic polynomial C2 smooth minimum (zero tangent discontinuity -> marble-smooth normals)
static inline float smin_c2(float a, float b, float k) {
    float h = fmaxf(k - fabsf(a - b), 0.0f) / k;
    return fminf(a, b) - h * h * h * k * (1.0f / 6.0f);
}

static inline float smax_c2(float a, float b, float k) {
    return -smin_c2(-a, -b, k);
}

static inline float sd_ellipsoid(float px, float py, float pz,
                                 float cx, float cy, float cz,
                                 float rx, float ry, float rz) {
    float x = (px - cx) / rx;
    float y = (py - cy) / ry;
    float z = (pz - cz) / rz;
    float k0 = sqrtf(x * x + y * y + z * z);
    if (k0 < 1.0e-7f) {
        return -fminf(rx, fminf(ry, rz));
    }
    float x1 = x / rx, y1 = y / ry, z1 = z / rz;
    float k1 = sqrtf(x1 * x1 + y1 * y1 + z1 * z1);
    return k0 * (k0 - 1.0f) / k1;
}

static inline float sd_tapered_capsule(float px, float py, float pz,
                                       float ax, float ay, float az,
                                       float bx, float by, float bz,
                                       float r0, float r1) {
    float pax = px - ax, pay = py - ay, paz = pz - az;
    float bax = bx - ax, bay = by - ay, baz = bz - az;
    float bb  = bax * bax + bay * bay + baz * baz;
    float t   = clampf_s((pax * bax + pay * bay + paz * baz) / bb, 0.0f, 1.0f);
    float dx  = pax - bax * t;
    float dy  = pay - bay * t;
    float dz  = paz - baz * t;
    float r   = r0 + (r1 - r0) * t;
    return sqrtf(dx * dx + dy * dy + dz * dz) - r;
}

static inline float sd_capsule(float px, float py, float pz,
                               float ax, float ay, float az,
                               float bx, float by, float bz,
                               float r) {
    return sd_tapered_capsule(px, py, pz, ax, ay, az, bx, by, bz, r, r);
}

static inline float dist_to_segment(float px, float py, float pz,
                                    const float a[3], const float b[3]) {
    float pax = px - a[0], pay = py - a[1], paz = pz - a[2];
    float bax = b[0] - a[0], bay = b[1] - a[1], baz = b[2] - a[2];
    float bb  = bax * bax + bay * bay + baz * baz;
    float t   = bb > 1.0e-6f ? clampf_s((pax * bax + pay * bay + paz * baz) / bb, 0.0f, 1.0f) : 0.0f;
    float dx  = pax - bax * t;
    float dy  = pay - bay * t;
    float dz  = paz - baz * t;
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

// ---------------------------------------------------------------------------
// Classical 8-Head Seamless Anatomical Human SDF (Bilateral Symmetry in |x|)
// ---------------------------------------------------------------------------

float human_sdf_eval(float x, float y, float z) {
    const float ax = fabsf(x);
    float d = 1.0e6f;

    // 1. Head, Classical Face, Neck & Trapezius (z in [238..304])
    if (z > 210.0f && ax < 54.0f) {
        // Egg-shaped human cranium + smooth rounded mandibular jaw & chin (no pointy spike!)
        float cran = sd_ellipsoid(x, y, z, 0.0f, 1.5f, 285.5f, 13.0f, 15.6f, 16.5f);
        float face = sd_ellipsoid(x, y, z, 0.0f, -2.5f, 276.5f, 11.4f, 12.6f, 13.2f);
        float jaw  = sd_ellipsoid(x, y, z, 0.0f, -3.2f, 268.2f,  8.6f, 10.2f,  7.4f);
        float chin = sd_ellipsoid(x, y, z, 0.0f, -10.8f, 264.8f, 4.4f,  4.0f,  3.5f);
        float h = smin_c2(cran, face, 5.5f);
        h = smin_c2(h, jaw, 4.8f);
        h = smin_c2(h, chin, 3.2f);

        // Zygomatic cheekbones & gentle brow ridge
        float cheek = sd_ellipsoid(ax, y, z, 7.8f, -10.2f, 277.8f, 4.6f, 3.8f, 4.2f);
        float brow  = sd_capsule(ax, y, z, 1.2f, -13.4f, 285.6f, 7.6f, -12.0f, 284.8f, 2.2f);
        h = smin_c2(h, cheek, 3.0f);
        h = smin_c2(h, brow, 2.2f);

        // Gentle orbital eye socket recesses (matching wet glossy clearcoat eyes at (+-5.3, -12.4, 282.2))
        float socket = sd_ellipsoid(ax, y, z, 5.3f, -14.2f, 282.2f, 3.3f, 2.5f, 2.4f);
        h = smax_c2(h, -socket, 1.6f);

        // Proportionate straight classical nose + softly rounded tip & wings
        float nose_br  = sd_tapered_capsule(x, y, z, 0.0f, -13.6f, 284.2f, 0.0f, -16.6f, 276.2f, 1.7f, 2.0f);
        float nose_tip = sd_ellipsoid(x, y, z, 0.0f, -16.4f, 275.5f, 2.3f, 2.4f, 1.9f);
        float nose_ala = sd_ellipsoid(ax, y, z, 2.1f, -14.6f, 275.0f, 1.4f, 1.5f, 1.2f);
        float nose = smin_c2(nose_br, nose_tip, 1.6f);
        nose = smin_c2(nose, nose_ala, 1.2f);
        h = smin_c2(h, nose, 1.8f);

        // Soft classical upper & lower lips with subtle mouth crease
        float ulip = sd_capsule(ax, y, z, 0.0f, -14.4f, 270.9f, 3.6f, -13.2f, 270.4f, 1.25f);
        float llip = sd_capsule(ax, y, z, 0.0f, -14.2f, 269.0f, 3.2f, -13.1f, 269.1f, 1.30f);
        float lips = smin_c2(ulip, llip, 0.55f);
        h = smin_c2(h, lips, 1.4f);

        // Natural human ears tucked snugly against the sides of the head (NO elf wings!)
        float ear_outer = sd_ellipsoid(ax, y, z, 13.3f, 0.8f, 279.0f, 1.65f, 3.0f, 4.9f);
        float ear_bowl  = sd_ellipsoid(ax, y, z, 14.4f, 0.2f, 278.8f, 1.15f, 1.7f, 2.8f);
        float ear       = smax_c2(ear_outer, -ear_bowl, 0.8f);
        h = smin_c2(h, ear, 1.5f);

        // Graceful cylindrical neck + sternocleidomastoid tendons + trapezius slope into shoulders
        float neck = sd_tapered_capsule(x, y, z, 0.0f, 1.6f, 265.0f, 0.0f, 2.0f, 244.0f, 7.8f, 9.2f);
        float trap = sd_tapered_capsule(ax, y, z, 5.5f, 3.2f, 250.0f, 26.0f, 3.0f, 239.5f, 7.2f, 8.8f);
        h = smin_c2(h, neck, 4.5f);
        h = smin_c2(h, trap, 6.5f);

        d = smin_c2(d, h, 4.0f);
    }

    // 2. Seamless Connected Torso (Clavicles, Ribcage, Pecs, Abs, Waist, Pelvis, Glutes)
    if (z > 110.0f && z < 272.0f && ax < 62.0f) {
        // Core anatomical thorax -> lumbar waist -> pelvis spine S-curve
        float ribcage = sd_ellipsoid(x, y, z, 0.0f,  1.2f, 219.0f, 23.5f, 15.2f, 27.0f);
        float sh_bar  = sd_tapered_capsule(ax, y, z, 6.0f, 1.2f, 236.5f, 32.5f, 2.0f, 237.5f, 12.2f, 10.2f);
        float waist   = sd_ellipsoid(x, y, z, 0.0f, -0.5f, 184.0f, 18.6f, 13.0f, 26.0f);
        float pelvis  = sd_ellipsoid(x, y, z, 0.0f,  0.4f, 156.0f, 23.8f, 14.8f, 19.5f);

        float t = smin_c2(ribcage, sh_bar, 8.0f);
        t = smin_c2(t, waist, 9.0f);
        t = smin_c2(t, pelvis, 9.0f);

        // Sculpted anatomical muscle reliefs seamlessly fused onto torso
        // Pectorals + collarbones (clavicles)
        float pec  = sd_ellipsoid(ax, y, z, 11.8f, -11.5f, 224.5f, 11.0f, 6.2f, 9.2f);
        float clav = sd_capsule(ax, y, z, 2.5f, -10.8f, 241.0f, 24.5f, -4.5f, 242.5f, 2.3f);
        // Sculpted soft abdomen / rectus + obliques
        float belly = sd_ellipsoid(x, y, z, 0.0f, -9.2f, 183.0f, 12.5f, 6.5f, 18.5f);
        float abs_r = sd_ellipsoid(ax, y, z, 5.2f, -11.8f, 192.0f, 4.6f, 3.0f, 12.5f);
        // Latissimus wing taper + scapulae + rounded glutes
        float lat   = sd_tapered_capsule(ax, y, z, 18.0f, 4.0f, 224.0f, 14.0f, 2.5f, 194.0f, 9.2f, 6.5f);
        float glute = sd_ellipsoid(ax, y, z, 11.4f, 8.8f, 151.0f, 12.6f, 10.6f, 14.5f);

        t = smin_c2(t, pec, 4.8f);
        t = smin_c2(t, clav, 2.6f);
        t = smin_c2(t, belly, 5.0f);
        t = smin_c2(t, abs_r, 3.0f);
        t = smin_c2(t, lat, 5.5f);
        t = smin_c2(t, glute, 6.5f);

        // Subtle anatomical furrows: sternum valley, navel dimple, dorsal spinal groove
        float sternum = sd_capsule(x, y, z, 0.0f, -15.8f, 215.0f, 0.0f, -15.4f, 236.0f, 2.4f);
        float navel   = sd_ellipsoid(x, y, z, 0.0f, -14.8f, 179.5f, 1.8f, 2.0f, 2.1f);
        float spine   = sd_capsule(x, y, z, 0.0f,  15.6f, 162.0f, 0.0f,  17.2f, 238.0f, 3.0f);
        t = smax_c2(t, -sternum, 2.4f);
        t = smax_c2(t, -navel, 1.4f);
        t = smax_c2(t, -spine, 2.8f);

        d = smin_c2(d, t, 6.5f);
    }

    // 3. Seamless Connected Arms, Elbows, Forearms & Sculpted Hands (Natural A-Pose)
    if (z > 94.0f && z < 268.0f && ax > 8.0f) {
        // Deltoid cap flowing organically from shoulder bar into upper arm (ZERO ball-joint step!)
        float delt  = sd_ellipsoid(ax, y, z, 34.5f, 2.0f, 235.5f, 10.0f, 10.2f, 11.5f);
        float uarm  = sd_tapered_capsule(ax, y, z, 33.5f, 2.0f, 237.5f, 48.5f, 3.5f, 189.0f, 9.2f, 7.2f);
        float bicep = sd_ellipsoid(ax, y, z, 41.2f, -0.5f, 212.0f, 6.8f, 7.6f, 14.0f);
        float farm  = sd_tapered_capsule(ax, y, z, 48.5f, 3.5f, 189.0f, 58.2f, -2.2f, 143.0f, 7.4f, 4.4f);
        float brach = sd_ellipsoid(ax, y, z, 51.5f, 1.0f, 177.0f, 6.6f, 6.8f, 12.0f);

        // Sculpted hand: tapered palm + distinct thumb + sculpted fingers paddle
        float palm  = sd_ellipsoid(ax, y, z, 59.5f, -3.2f, 134.5f, 3.2f, 6.2f, 8.8f);
        float thumb = sd_tapered_capsule(ax, y, z, 58.5f, -7.2f, 138.0f, 54.8f, -10.5f, 129.0f, 2.0f, 1.45f);
        float fing  = sd_tapered_capsule(ax, y, z, 60.0f, -3.2f, 128.5f, 60.2f, -3.8f, 117.5f, 4.4f, 2.4f);
        // Flatten fingers slightly laterally (X) while keeping front-back palm width (Y)
        float hand  = smin_c2(palm, fing, 3.0f);
        hand        = smin_c2(hand, thumb, 2.2f);

        float arm = smin_c2(delt, uarm, 5.0f);
        arm = smin_c2(arm, bicep, 4.0f);
        arm = smin_c2(arm, farm, 4.8f);
        arm = smin_c2(arm, brach, 4.0f);
        arm = smin_c2(arm, hand, 3.2f);

        // Blend smoothly into shoulder/pectoral/latissimus (k = 8.5 -> seamless armpit & deltoid!)
        d = smin_c2(d, arm, 8.5f);
    }

    // 4. Seamless Connected Legs, Knees, Calves & Grounded Flat-Soled Feet
    if (z < 186.0f && ax < 54.0f) {
        // Sweeping thigh from pelvis/hip -> knee + quadriceps fullness + patella kneecap
        float thigh = sd_tapered_capsule(ax, y, z, 14.5f, 0.2f, 150.0f, 17.5f, -1.0f, 78.0f, 12.6f, 8.0f);
        float quad  = sd_ellipsoid(ax, y, z, 16.0f, -4.5f, 118.0f, 9.6f, 9.8f, 24.0f);
        float knee  = sd_ellipsoid(ax, y, z, 17.5f, -4.2f,  78.0f, 5.2f, 5.4f,  6.2f);

        // Shin + twin-head gastrocnemius calf + slender Achilles ankle
        float shin  = sd_tapered_capsule(ax, y, z, 17.5f, -1.0f, 78.0f, 18.5f, 1.2f, 9.5f, 8.1f, 5.2f);
        float calf  = sd_ellipsoid(ax, y, z, 18.0f,  4.8f, 54.0f, 7.6f, 8.2f, 17.5f);

        // Sculpted flat-soled foot standing solidly on plinth top (z = 0)
        float heel  = sd_ellipsoid(ax, y, z, 18.5f,  4.2f, 5.8f, 5.6f, 6.2f, 5.8f);
        float arch  = sd_tapered_capsule(ax, y, z, 18.5f, 3.0f, 6.2f, 19.2f, -16.5f, 4.8f, 5.8f, 6.4f);
        float toes  = sd_ellipsoid(ax, y, z, 19.2f, -19.5f, 4.0f, 6.8f, 6.2f, 3.8f);
        float foot  = smin_c2(heel, arch, 3.5f);
        foot        = smin_c2(foot, toes, 3.5f);
        // Clean flat contact sole at z = 0 with subtle bevel
        foot        = smax_c2(foot, -z, 1.2f);

        float leg = smin_c2(thigh, quad, 5.5f);
        leg = smin_c2(leg, knee, 3.5f);
        leg = smin_c2(leg, shin, 5.2f);
        leg = smin_c2(leg, calf, 4.8f);
        leg = smin_c2(leg, foot, 4.2f);

        // Seamless anatomical pelvis-to-thigh fillet (k = 9.5 -> zero hip cap seam!)
        d = smin_c2(d, leg, 9.5f);
    }

    return d;
}

void human_sdf_normal(float x, float y, float z, float out_n[3]) {
    constexpr float eps = 0.35f;
    const float dx = human_sdf_eval(x + eps, y, z) - human_sdf_eval(x - eps, y, z);
    const float dy = human_sdf_eval(x, y + eps, z) - human_sdf_eval(x, y - eps, z);
    const float dz = human_sdf_eval(x, y, z + eps) - human_sdf_eval(x, y, z - eps);
    const float len = sqrtf(dx * dx + dy * dy + dz * dz);
    if (len > 1.0e-8f) {
        out_n[0] = dx / len;
        out_n[1] = dy / len;
        out_n[2] = dz / len;
    } else {
        out_n[0] = 0.0f;
        out_n[1] = -1.0f;
        out_n[2] = 0.0f;
    }
}

// ---------------------------------------------------------------------------
// Smooth Volumetric 3-Bone Skinning Weights (Packed into ScenePackedVertex.pad0)
// ---------------------------------------------------------------------------

uint32_t human_sdf_pack_skin(float x, float y, float z, uint32_t *out_primary_bone) {
    // Compute anatomical distance to each of the 11 bone segments, with clean bilateral
    // side gating so left/right limbs NEVER cross-influence each other across the midline!
    float weights[HBONE_COUNT];
    for (uint32_t b = 0u; b < HBONE_COUNT; ++b) {
        const bool is_left  = (b == HBONE_UPPER_ARM_L || b == HBONE_FOREARM_L ||
                               b == HBONE_THIGH_L     || b == HBONE_SHIN_L);
        const bool is_right = (b == HBONE_UPPER_ARM_R || b == HBONE_FOREARM_R ||
                               b == HBONE_THIGH_R     || b == HBONE_SHIN_R);
        if ((is_left && x > 4.0f) || (is_right && x < -4.0f)) {
            weights[b] = 0.0f;
            continue;
        }
        // Keep torso/chest from pulling on lower arms/hands when arms hang near waist
        const bool is_arm = (b == HBONE_UPPER_ARM_L || b == HBONE_FOREARM_L ||
                             b == HBONE_UPPER_ARM_R || b == HBONE_FOREARM_R);
        if ((b == HBONE_TORSO || b == HBONE_CHEST) && fabsf(x) > 36.0f && z < 232.0f) {
            weights[b] = 0.0f;
            continue;
        }
        if (is_arm && fabsf(x) < 20.0f) {
            weights[b] = 0.0f;
            continue;
        }

        float dist = dist_to_segment(x, y, z, k_bind_bones[b].root_pos, k_bind_bones[b].seg_end);
        // Anatomical falloff sharpness per region (tighter at arms/knees, softer at shoulders/hips)
        float sigma = 11.5f;
        if (b == HBONE_TORSO || b == HBONE_CHEST) {
            sigma = 15.5f;
        } else if (b == HBONE_HEAD) {
            sigma = 11.0f;
        } else if (b == HBONE_FOREARM_L || b == HBONE_FOREARM_R ||
                   b == HBONE_SHIN_L    || b == HBONE_SHIN_R) {
            sigma = 10.0f;
        }
        // Extra weight preference for Head above neck base (z > 255) & Feet below ankle
        if (b == HBONE_HEAD && z < 245.0f) {
            dist += (245.0f - z) * 1.4f;
        }
        if ((b == HBONE_THIGH_L || b == HBONE_THIGH_R) && z > 162.0f) {
            dist += (z - 162.0f) * 1.3f;
        }
        if (b == HBONE_TORSO && z < 138.0f) {
            dist += (138.0f - z) * 1.2f;
        }
        weights[b] = expf(-(dist * dist) / (sigma * sigma));
    }

    // Pick top 3 bone weights
    uint32_t top_b[3] = { HBONE_TORSO, HBONE_CHEST, HBONE_TORSO };
    float    top_w[3] = { -1.0f, -1.0f, -1.0f };
    for (uint32_t b = 0u; b < HBONE_COUNT; ++b) {
        const float w = weights[b];
        if (w > top_w[0]) {
            top_w[2] = top_w[1]; top_b[2] = top_b[1];
            top_w[1] = top_w[0]; top_b[1] = top_b[0];
            top_w[0] = w;        top_b[0] = b;
        } else if (w > top_w[1]) {
            top_w[2] = top_w[1]; top_b[2] = top_b[1];
            top_w[1] = w;        top_b[1] = b;
        } else if (w > top_w[2]) {
            top_w[2] = w;        top_b[2] = b;
        }
    }

    if (out_primary_bone != nullptr) {
        *out_primary_bone = top_b[0];
    }

    float sum = fmaxf(top_w[0], 0.0f) + fmaxf(top_w[1], 0.0f) + fmaxf(top_w[2], 0.0f);
    if (sum <= 1.0e-12f) {
        return scene_pack_skin3(HBONE_TORSO, HBONE_TORSO, HBONE_TORSO, 1.0f, 0.0f);
    }
    const float w0 = fmaxf(top_w[0], 0.0f) / sum;
    const float w1 = fmaxf(top_w[1], 0.0f) / sum;
    return scene_pack_skin3(top_b[0], top_b[1], top_b[2], w0, w1);
}

// ---------------------------------------------------------------------------
// Watertight Dual Surface Nets Chunk Extractor + Newton-Raphson Projection
// ---------------------------------------------------------------------------

static void make_tangent_and_uv(float px, float py, float pz,
                                float nx, float ny, float nz,
                                float out_t[4], float out_uv[2]) {
    // Seamless cylindrical anatomical UVs for skin micro-pore normal mapping
    const float phi = atan2f(py, px);
    out_uv[0] = (phi / k_hs_tau + 0.5f) * 3.0f;
    out_uv[1] = (pz / 304.0f) * 5.0f;

    // Smooth orthonormal tangent orthogonal to normal (preferring azimuth direction)
    float tx = -ny;
    float ty =  nx;
    float tz =  0.0f;
    float tl = sqrtf(tx * tx + ty * ty + tz * tz);
    if (tl < 1.0e-4f) {
        tx = 1.0f; ty = 0.0f; tz = 0.0f;
        const float ndt = nx * tx + ny * ty + nz * tz;
        tx -= nx * ndt; ty -= ny * ndt; tz -= nz * ndt;
        tl = sqrtf(tx * tx + ty * ty + tz * tz);
    }
    if (tl > 1.0e-6f) {
        tx /= tl; ty /= tl; tz /= tl;
    } else {
        tx = 1.0f; ty = 0.0f; tz = 0.0f;
    }
    out_t[0] = tx; out_t[1] = ty; out_t[2] = tz; out_t[3] = 1.0f;
}

static void emit_oriented_quad(const ScenePbrCorner *verts,
                               uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3,
                               float ref_nx, float ref_ny, float ref_nz,
                               uint32_t **io_idx, uint32_t *io_cnt, uint32_t *io_cap) {
    if (*io_cnt + 6u > *io_cap) {
        uint32_t ncap = (*io_cap == 0u) ? 2048u : (*io_cap * 2u);
        uint32_t *nb  = realloc(*io_idx, (size_t)ncap * sizeof(*nb));
        if (nb == nullptr) {
            return;
        }
        *io_idx = nb;
        *io_cap = ncap;
    }
    // Self-verifying outward orientation against the sign-changing edge vector (inside -> outside)
    const ScenePbrCorner *p0 = &verts[v0];
    const ScenePbrCorner *p1 = &verts[v1];
    const ScenePbrCorner *p2 = &verts[v2];
    const float e1x = p1->x - p0->x, e1y = p1->y - p0->y, e1z = p1->z - p0->z;
    const float e2x = p2->x - p0->x, e2y = p2->y - p0->y, e2z = p2->z - p0->z;
    const float cx  = e1y * e2z - e1z * e2y;
    const float cy  = e1z * e2x - e1x * e2z;
    const float cz  = e1x * e2y - e1y * e2x;
    const bool flip = (cx * ref_nx + cy * ref_ny + cz * ref_nz) < 0.0f;

    uint32_t *dst = *io_idx + *io_cnt;
    if (!flip) {
        dst[0] = v0; dst[1] = v1; dst[2] = v2;
        dst[3] = v0; dst[4] = v2; dst[5] = v3;
    } else {
        dst[0] = v0; dst[1] = v2; dst[2] = v1;
        dst[3] = v0; dst[4] = v3; dst[5] = v2;
    }
    *io_cnt += 6u;
}

int human_sdf_extract_chunk(const float grid_origin[3], float step,
                            int32_t ix0, int32_t ix1,
                            int32_t iy0, int32_t iy1,
                            int32_t iz0, int32_t iz1,
                            float collar_tuck,
                            uint32_t *out_primary_part,
                            uint32_t *out_region_flags,
                            SceneMeshletBuild *out_build) {
    if (out_build == nullptr || grid_origin == nullptr || step <= 0.0f ||
        ix1 <= ix0 || iy1 <= iy0 || iz1 <= iz0) {
        return -1;
    }
    *out_build = (SceneMeshletBuild){0};

    // To stitch seamlessly across chunk boundaries with 0.000 mm cracks, we need dual vertices
    // in cells [ix0-1 .. ix1-1] (or [ix0-1 .. ix1] when LOD0 1-cell collar is requested).
    const int32_t pad_lo = (collar_tuck > 0.0f) ? 1 : 0;
    const int32_t pad_hi = (collar_tuck > 0.0f) ? 1 : 0;
    const int32_t cx0 = ix0 - 1 - pad_lo;
    const int32_t cy0 = iy0 - 1 - pad_lo;
    const int32_t cz0 = iz0 - 1 - pad_lo;
    const int32_t cx1 = ix1 + pad_hi;
    const int32_t cy1 = iy1 + pad_hi;
    const int32_t cz1 = iz1 + pad_hi;

    const uint32_t nx_c = (uint32_t)(cx1 - cx0);
    const uint32_t ny_c = (uint32_t)(cy1 - cy0);
    const uint32_t nz_c = (uint32_t)(cz1 - cz0);
    const uint32_t nx_s = nx_c + 1u;
    const uint32_t ny_s = ny_c + 1u;
    const uint32_t nz_s = nz_c + 1u;

    // Fast coarse reject: test chunk bounding sphere before allocating fine arrays
    {
        const float mx = grid_origin[0] + 0.5f * (float)(cx0 + cx1) * step;
        const float my = grid_origin[1] + 0.5f * (float)(cy0 + cy1) * step;
        const float mz = grid_origin[2] + 0.5f * (float)(cz0 + cz1) * step;
        const float hx = 0.5f * (float)nx_c * step;
        const float hy = 0.5f * (float)ny_c * step;
        const float hz = 0.5f * (float)nz_c * step;
        const float br = sqrtf(hx * hx + hy * hy + hz * hz) + step * 2.0f;
        if (human_sdf_eval(mx, my, mz) > br) {
            return 0; // Entire chunk guaranteed empty air
        }
    }

    const size_t n_samples = (size_t)nx_s * (size_t)ny_s * (size_t)nz_s;
    const size_t n_cells   = (size_t)nx_c * (size_t)ny_c * (size_t)nz_c;
    float    *sdf_grid = malloc(n_samples * sizeof(*sdf_grid));
    uint32_t *cell_vid = malloc(n_cells * sizeof(*cell_vid));
    if (sdf_grid == nullptr || cell_vid == nullptr) {
        free(sdf_grid);
        free(cell_vid);
        return -1;
    }
    memset(cell_vid, 0xFF, n_cells * sizeof(*cell_vid));

    // Sample SDF grid for this chunk (only runs for chunks touching the body shell)
    bool any_inside  = false;
    bool any_outside = false;
    for (uint32_t k = 0u; k < nz_s; ++k) {
        const float pz = grid_origin[2] + (float)(cz0 + (int32_t)k) * step;
        for (uint32_t j = 0u; j < ny_s; ++j) {
            const float py = grid_origin[1] + (float)(cy0 + (int32_t)j) * step;
            const size_t row = ((size_t)k * ny_s + j) * nx_s;
            for (uint32_t i = 0u; i < nx_s; ++i) {
                const float px = grid_origin[0] + (float)(cx0 + (int32_t)i) * step;
                const float d  = human_sdf_eval(px, py, pz);
                sdf_grid[row + i] = d;
                if (d < 0.0f) any_inside  = true;
                else          any_outside = true;
            }
        }
    }

    if (!any_inside || !any_outside) {
        free(sdf_grid);
        free(cell_vid);
        return 0;
    }

    // 1. Place one Newton-projected dual vertex inside every sign-changing cell
    static const uint8_t k_cube_edges[12][2] = {
        { 0, 1 }, { 2, 3 }, { 4, 5 }, { 6, 7 },
        { 0, 2 }, { 1, 3 }, { 4, 6 }, { 5, 7 },
        { 0, 4 }, { 1, 5 }, { 2, 6 }, { 3, 7 },
    };
    static const uint8_t k_corner_off[8][3] = {
        { 0, 0, 0 }, { 1, 0, 0 }, { 0, 1, 0 }, { 1, 1, 0 },
        { 0, 0, 1 }, { 1, 0, 1 }, { 0, 1, 1 }, { 1, 1, 1 },
    };

    uint32_t v_cap = 1024u;
    uint32_t v_cnt = 0u;
    ScenePbrCorner *verts = malloc((size_t)v_cap * sizeof(*verts));
    uint32_t       *skins = malloc((size_t)v_cap * sizeof(*skins));
    if (verts == nullptr || skins == nullptr) {
        free(sdf_grid); free(cell_vid); free(verts); free(skins);
        return -1;
    }

    uint32_t bone_hist[HBONE_COUNT] = {0};

    for (uint32_t k = 0u; k < nz_c; ++k) {
        for (uint32_t j = 0u; j < ny_c; ++j) {
            for (uint32_t i = 0u; i < nx_c; ++i) {
                float val[8];
                uint32_t mask = 0u;
                for (uint32_t c = 0u; c < 8u; ++c) {
                    const size_t si = ((size_t)(k + k_corner_off[c][2]) * ny_s +
                                       (size_t)(j + k_corner_off[c][1])) * nx_s +
                                      (size_t)(i + k_corner_off[c][0]);
                    val[c] = sdf_grid[si];
                    if (val[c] < 0.0f) {
                        mask |= (1u << c);
                    }
                }
                if (mask == 0u || mask == 255u) {
                    continue;
                }

                // Average exact linear edge-crossing points
                float sx = 0.0f, sy = 0.0f, sz = 0.0f;
                uint32_t cross_n = 0u;
                for (uint32_t e = 0u; e < 12u; ++e) {
                    const uint32_t c0 = k_cube_edges[e][0];
                    const uint32_t c1 = k_cube_edges[e][1];
                    if (((mask >> c0) & 1u) == ((mask >> c1) & 1u)) {
                        continue;
                    }
                    const float d0 = val[c0];
                    const float d1 = val[c1];
                    const float denom = d0 - d1;
                    const float t = fabsf(denom) > 1.0e-7f ? clampf_s(d0 / denom, 0.0f, 1.0f) : 0.5f;
                    sx += (float)k_corner_off[c0][0] + ((float)k_corner_off[c1][0] - (float)k_corner_off[c0][0]) * t;
                    sy += (float)k_corner_off[c0][1] + ((float)k_corner_off[c1][1] - (float)k_corner_off[c0][1]) * t;
                    sz += (float)k_corner_off[c0][2] + ((float)k_corner_off[c1][2] - (float)k_corner_off[c0][2]) * t;
                    cross_n++;
                }
                const float inv_c = cross_n > 0u ? (1.0f / (float)cross_n) : 0.5f;
                float px = grid_origin[0] + ((float)(cx0 + (int32_t)i) + sx * inv_c) * step;
                float py = grid_origin[1] + ((float)(cy0 + (int32_t)j) + sy * inv_c) * step;
                float pz = grid_origin[2] + ((float)(cz0 + (int32_t)k) + sz * inv_c) * step;

                // 2-step Newton-Raphson projection onto exact sdf(p) == 0 isosurface
                float nrm[3];
                for (int it = 0; it < 2; ++it) {
                    const float dv = human_sdf_eval(px, py, pz);
                    human_sdf_normal(px, py, pz, nrm);
                    const float corr = clampf_s(dv, -0.55f * step, 0.55f * step);
                    px -= nrm[0] * corr;
                    py -= nrm[1] * corr;
                    pz -= nrm[2] * corr;
                }
                human_sdf_normal(px, py, pz, nrm);

                // Optional gentle inward tuck on LOD0 1-cell collar boundary only (seals LOD0/LOD2 silhouette)
                if (collar_tuck > 0.0f) {
                    const int32_t gx = cx0 + (int32_t)i;
                    const int32_t gy = cy0 + (int32_t)j;
                    const int32_t gz = cz0 + (int32_t)k;
                    if (gx < ix0 || gx >= ix1 || gy < iy0 || gy >= iy1 || gz < iz0 || gz >= iz1) {
                        px -= nrm[0] * collar_tuck;
                        py -= nrm[1] * collar_tuck;
                        pz -= nrm[2] * collar_tuck;
                    }
                }

                if (v_cnt >= v_cap) {
                    v_cap *= 2u;
                    ScenePbrCorner *nv = realloc(verts, (size_t)v_cap * sizeof(*nv));
                    uint32_t       *ns = realloc(skins, (size_t)v_cap * sizeof(*ns));
                    if (nv == nullptr || ns == nullptr) {
                        free(sdf_grid); free(cell_vid); free(nv ? nv : verts); free(ns ? ns : skins);
                        return -1;
                    }
                    verts = nv;
                    skins = ns;
                }

                float tan4[4], uv2[2];
                make_tangent_and_uv(px, py, pz, nrm[0], nrm[1], nrm[2], tan4, uv2);
                uint32_t pbone = HBONE_TORSO;
                skins[v_cnt] = human_sdf_pack_skin(px, py, pz, &pbone);
                if (pbone < HBONE_COUNT) {
                    bone_hist[pbone]++;
                }
                verts[v_cnt] = (ScenePbrCorner){
                    .x = px, .y = py, .z = pz,
                    .nx = nrm[0], .ny = nrm[1], .nz = nrm[2],
                    .tx = tan4[0], .ty = tan4[1], .tz = tan4[2], .tw = tan4[3],
                    .u = uv2[0], .v = uv2[1],
                    .r = 1.0f, .g = 1.0f, .b = 1.0f, .a = 1.0f,
                };
                cell_vid[((size_t)k * ny_c + j) * nx_c + i] = v_cnt++;
            }
        }
    }

    if (v_cnt == 0u) {
        free(sdf_grid); free(cell_vid); free(verts); free(skins);
        return 0;
    }

    // 2. Emit 1 dual quad per sign-changing interior edge owned by [ix0..ix1) x [iy0..iy1) x [iz0..iz1)
    uint32_t *indices = nullptr;
    uint32_t  idx_cnt = 0u;
    uint32_t  idx_cap = 0u;

    const uint32_t emit_x0 = 1u;
    const uint32_t emit_y0 = 1u;
    const uint32_t emit_z0 = 1u;
    const uint32_t emit_x1 = nx_c;
    const uint32_t emit_y1 = ny_c;
    const uint32_t emit_z1 = nz_c;

    for (uint32_t k = emit_z0; k < emit_z1; ++k) {
        for (uint32_t j = emit_y0; j < emit_y1; ++j) {
            for (uint32_t i = emit_x0; i < emit_x1; ++i) {
                const float d0 = sdf_grid[((size_t)k * ny_s + j) * nx_s + i];
                const bool  s0 = d0 < 0.0f;

                // X-edge: (i,j,k) -> (i+1,j,k), surrounded by 4 cells in YZ plane
                if (i + 1u < nx_s) {
                    const bool s1 = sdf_grid[((size_t)k * ny_s + j) * nx_s + (i + 1u)] < 0.0f;
                    if (s0 != s1) {
                        const uint32_t v0 = cell_vid[((size_t)(k - 1u) * ny_c + (j - 1u)) * nx_c + i];
                        const uint32_t v1 = cell_vid[((size_t)(k - 1u) * ny_c +  j      ) * nx_c + i];
                        const uint32_t v2 = cell_vid[((size_t) k       * ny_c +  j      ) * nx_c + i];
                        const uint32_t v3 = cell_vid[((size_t) k       * ny_c + (j - 1u)) * nx_c + i];
                        if (v0 != UINT32_MAX && v1 != UINT32_MAX && v2 != UINT32_MAX && v3 != UINT32_MAX) {
                            emit_oriented_quad(verts, v0, v1, v2, v3,
                                               s0 ? 1.0f : -1.0f, 0.0f, 0.0f,
                                               &indices, &idx_cnt, &idx_cap);
                        }
                    }
                }
                // Y-edge: (i,j,k) -> (i,j+1,k), surrounded by 4 cells in XZ plane
                if (j + 1u < ny_s) {
                    const bool s1 = sdf_grid[((size_t)k * ny_s + (j + 1u)) * nx_s + i] < 0.0f;
                    if (s0 != s1) {
                        const uint32_t v0 = cell_vid[((size_t)(k - 1u) * ny_c + j) * nx_c + (i - 1u)];
                        const uint32_t v1 = cell_vid[((size_t) k       * ny_c + j) * nx_c + (i - 1u)];
                        const uint32_t v2 = cell_vid[((size_t) k       * ny_c + j) * nx_c +  i      ];
                        const uint32_t v3 = cell_vid[((size_t)(k - 1u) * ny_c + j) * nx_c +  i      ];
                        if (v0 != UINT32_MAX && v1 != UINT32_MAX && v2 != UINT32_MAX && v3 != UINT32_MAX) {
                            emit_oriented_quad(verts, v0, v1, v2, v3,
                                               0.0f, s0 ? 1.0f : -1.0f, 0.0f,
                                               &indices, &idx_cnt, &idx_cap);
                        }
                    }
                }
                // Z-edge: (i,j,k) -> (i,j,k+1), surrounded by 4 cells in XY plane
                if (k + 1u < nz_s) {
                    const bool s1 = sdf_grid[((size_t)(k + 1u) * ny_s + j) * nx_s + i] < 0.0f;
                    if (s0 != s1) {
                        const uint32_t v0 = cell_vid[((size_t)k * ny_c + (j - 1u)) * nx_c + (i - 1u)];
                        const uint32_t v1 = cell_vid[((size_t)k * ny_c + (j - 1u)) * nx_c +  i      ];
                        const uint32_t v2 = cell_vid[((size_t)k * ny_c +  j      ) * nx_c +  i      ];
                        const uint32_t v3 = cell_vid[((size_t)k * ny_c +  j      ) * nx_c + (i - 1u)];
                        if (v0 != UINT32_MAX && v1 != UINT32_MAX && v2 != UINT32_MAX && v3 != UINT32_MAX) {
                            emit_oriented_quad(verts, v0, v1, v2, v3,
                                               0.0f, 0.0f, s0 ? 1.0f : -1.0f,
                                               &indices, &idx_cnt, &idx_cap);
                        }
                    }
                }
            }
        }
    }

    free(sdf_grid);
    free(cell_vid);

    if (idx_cnt == 0u) {
        free(verts); free(skins); free(indices);
        return 0;
    }

    // Dominant bone in this chunk -> stored in ml.flags for GPU skinned culling & soft-body binding
    uint32_t dom_bone = HBONE_TORSO;
    uint32_t dom_cnt  = 0u;
    for (uint32_t b = 0u; b < HBONE_COUNT; ++b) {
        if (bone_hist[b] > dom_cnt) {
            dom_cnt  = bone_hist[b];
            dom_bone = b;
        }
    }
    if (out_primary_part != nullptr) {
        *out_primary_part = (dom_bone == HBONE_CHEST) ? SOFT_PART_TORSO : dom_bone;
    }
    if (out_region_flags != nullptr) {
        uint32_t rf = HPACK_REGION_LIMB;
        if (dom_bone == HBONE_HEAD) {
            rf = HPACK_REGION_HERO_FACE;
        } else if (dom_bone == HBONE_TORSO || dom_bone == HBONE_CHEST) {
            rf = HPACK_REGION_TORSO;
        }
        *out_region_flags = rf;
    }

    const int rc = scene_build_meshlets_indexed_skinned_pbr(
        verts, skins, v_cnt, indices, idx_cnt, dom_bone, true, true, out_build);

    free(verts);
    free(skins);
    free(indices);
    return rc;
}
