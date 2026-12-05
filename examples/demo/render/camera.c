#include "frame/camera.h"
#include "backend/backend.h"
#include "frame/material.h"
#include "frame/policy.h"
#include "engine/app.h"
#include "input/pointer.h"
#include <linux/input-event-codes.h>
#include <math.h>
#include <stdio.h>

// Yaw and pitch are the pose. The quaternion is Ry(yaw) * Rx(-pitch).
// Positive pitch raises the look direction. The view quaternion rotates
// world into camera, and a positive X rotation points camera -Z downward,
// so the stored X half-angle is the negation of the pitch angle. Pitch
// Interactive pitch stops short of the plane, where the unproject ray
// would run along z = 0. A snapped top or bottom view sits on the pole.
// The first key back toward the range walks in from there. A key
// outward cannot pass the pole.

enum : uint32_t {
    k_gap_ms = 1000u,
};

static constexpr float k_pitch_limit    = 1.15f;
static constexpr float k_yaw_rate       = 1.15f;
static constexpr float k_pitch_rate     = 0.85f;
static constexpr float k_zoom_rate      = 1.35f;
static constexpr float k_move_speed     = 720.0f;
static constexpr float k_persp_focal_px = 1200.0f;


typedef struct Vec3 {
    float x;
    float y;
    float z;
} Vec3;

typedef struct Quat {
    float x;
    float y;
    float z;
    float w;
} Quat;

typedef struct Pose {
    float qx;
    float qy;
    float qz;
    float qw;
    float x;
    float y;
    float z;
    float zoom;
} Pose;

static Pose     s_live;
static Pose     s_shown;
static bool     s_bind_live = false;
static uint32_t s_t0 = 0;
static bool     s_have_t0 = false;
static float    s_held_yaw = 0.0f;
static float    s_held_pitch = 0.0f;
static float    s_home_x = 0.0f;
static float    s_home_y = 0.0f;
static float    s_home_z = 0.0f;
static float    s_home_yaw = 0.0f;
static float    s_home_pitch = 0.0f;
static float    s_home_zoom = 1.0f;
static bool     s_turntable_z    = false;
static bool     s_persp_on       = false;
static bool     s_terrain_follow = false;
static bool     s_logged = false;
// The last numpad 5 put the view on the front. The next 5, while it
// is still there, sets the back. Home, another view, or a yaw or
// pitch key clears it.
static bool     s_kp5_front = false;

static float turntable_pitch_min(void) {
    return s_terrain_follow ? 0.0f : 0.04f;
}

static float turntable_pitch_max(void) {
    return s_terrain_follow ? 1.36f : 1.44f;
}

static float active_zoom_min(void) {
    if (s_terrain_follow) {
        return 0.025f;
    }
    return s_turntable_z ? 0.12f : k_camera_zoom_min;
}

static float active_zoom_max(void) {
    if (s_terrain_follow) {
        return 24.0f;
    }
    return s_turntable_z ? 6.0f : k_camera_zoom_max;
}

static float clampf(float v, float lo, float hi) {
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

static Vec3 cross3(Vec3 a, Vec3 b) {
    return (Vec3){
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

static Quat quat_of(const Pose *p) {
    return (Quat){ p->qx, p->qy, p->qz, p->qw };
}

static void quat_store(Pose *p, Quat q) {
    p->qx = q.x;
    p->qy = q.y;
    p->qz = q.z;
    p->qw = q.w;
}

static Quat conjugate(Quat q) {
    return (Quat){ -q.x, -q.y, -q.z, q.w };
}

static Quat mul_q(Quat a, Quat b) {
    return (Quat){
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    };
}

static Quat normalize_q(Quat q) {
    float n = sqrtf(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (n < 1.0e-8f) {
        return (Quat){ 0.0f, 0.0f, 0.0f, 1.0f };
    }
    float s = 1.0f / n;
    return (Quat){ q.x * s, q.y * s, q.z * s, q.w * s };
}

// Same formula as view_rotate in shaders/camera.inc.
static Vec3 rotate_q(Quat q, Vec3 v) {
    Vec3 u = { q.x, q.y, q.z };
    Vec3 t = cross3(u, v);
    t.x *= 2.0f;
    t.y *= 2.0f;
    t.z *= 2.0f;
    Vec3 c = cross3(u, t);
    return (Vec3){
        v.x + q.w * t.x + c.x,
        v.y + q.w * t.y + c.y,
        v.z + q.w * t.z + c.z,
    };
}

// Columns of the inverse view: camera right, camera up, and the look
// direction. Pan and the click ray both use this, so an arrow and a
// pixel stay on the same axes.
static void view_basis(Quat q, Vec3 *right, Vec3 *up, Vec3 *look) {
    Quat inv = conjugate(q);
    *right = rotate_q(inv, (Vec3){ 1.0f, 0.0f, 0.0f });
    *up = rotate_q(inv, (Vec3){ 0.0f, 1.0f, 0.0f });
    *look = rotate_q(inv, (Vec3){ 0.0f, 0.0f, -1.0f });
}

static Vec3 look_dir(Quat q) {
    Vec3 right;
    Vec3 up;
    Vec3 look;
    view_basis(q, &right, &up, &look);
    (void)right;
    (void)up;
    return look;
}

static Vec3 unit_or(Vec3 v, Vec3 fallback) {
    float n = sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
    if (n < 1.0e-8f) {
        return fallback;
    }
    float s = 1.0f / n;
    return (Vec3){ v.x * s, v.y * s, v.z * s };
}

// q rotates world into camera. Rx(+pitch) sends the look direction down,
// so the stored X rotation is the opposite of the pitch angle.
// In Z-up turntable map mode (s_turntable_z), yaw rotates around the vertical
// world Z axis first, followed by tilt Rx(-pitch), keeping the horizon level.
static void store_yaw_pitch(Pose *p, float yaw, float pitch) {
    float hy = yaw * 0.5f;
    float hp = -pitch * 0.5f;
    Quat qp = { sinf(hp), 0.0f, 0.0f, cosf(hp) };
    if (s_turntable_z) {
        Quat qz = { 0.0f, 0.0f, sinf(hy), cosf(hy) };
        quat_store(p, normalize_q(mul_q(qp, qz)));
        return;
    }
    Quat qy = { 0.0f, sinf(hy), 0.0f, cosf(hy) };
    quat_store(p, normalize_q(mul_q(qy, qp)));
}

static float wrap_pi(float a) {
    const float pi = 3.14159265f;
    const float turn = 6.28318531f;
    if (a > pi || a < -pi) {
        a = remainderf(a, turn);
    }
    return a;
}

static bool pose_same(const Pose *a, const Pose *b) {
    return a->qx == b->qx && a->qy == b->qy && a->qz == b->qz && a->qw == b->qw &&
           a->x == b->x && a->y == b->y && a->z == b->z && a->zoom == b->zoom;
}

static const Pose *bound_pose(void) {
    return s_bind_live ? &s_live : &s_shown;
}

static bool shift_down(void) {
    return pointer_key_down(KEY_LEFTSHIFT) || pointer_key_down(KEY_RIGHTSHIFT);
}

static bool cam_key_down(uint16_t key, void *user) {
    (void)user;
    return pointer_key_down(key);
}

typedef struct CamAxes {
    int pan_x;
    int pan_y;
    int yaw;
    int pitch;
    int zoom;
} CamAxes;

// lock_2d_quat forces the yaw and pitch axes to zero even when a key
// is still bound. The permission mask and the pose lock are separate:
// granting yaw on a flat profile does not tilt the plane.
static CamAxes cam_axes(void) {
    const WorkspacePolicy *p = policy_active();
    bool shift = shift_down();
    bool flat = p->lock_2d_quat;
    CamAxes axes = {0};
    if (!flat) {
        axes.yaw = policy_held_axis(p, ACT_YAW_CW, ACT_YAW_CCW, shift, cam_key_down, nullptr);
        axes.pitch = policy_held_axis(p, ACT_PITCH_UP, ACT_PITCH_DOWN, shift, cam_key_down, nullptr);
    }
    axes.pan_x = policy_held_axis(p, ACT_PAN_RIGHT, ACT_PAN_LEFT, shift, cam_key_down, nullptr);
    axes.pan_y = policy_held_axis(p, ACT_PAN_UP, ACT_PAN_DOWN, shift, cam_key_down, nullptr);
    axes.zoom = policy_held_axis(p, ACT_ZOOM_IN, ACT_ZOOM_OUT, shift, cam_key_down, nullptr);
    return axes;
}

static void hold_flat(void) {
    s_live.qx = 0.0f;
    s_live.qy = 0.0f;
    s_live.qz = 0.0f;
    s_live.qw = 1.0f;
    s_live.z = 0.0f;
    s_held_yaw = 0.0f;
    s_held_pitch = 0.0f;
}

static void sync_turntable_ground_z(void) {
    if (!s_turntable_z || !s_terrain_follow) {
        return;
    }
    float half = backend_world_half_extent();
    s_live.x = clampf(s_live.x, -half, half);
    s_live.y = clampf(s_live.y, -half, half);
    s_live.z = backend_sample_elevation_world_z(s_live.x, s_live.y);
}

static void translate_view(float dt, int move_x, int move_y) {
    if (move_x == 0 && move_y == 0) {
        return;
    }
    float scale = k_move_speed * dt / s_live.zoom;
    float sx = (float)move_x * scale;
    float sy = (float)move_y * scale;
    if (s_turntable_z) {
        float cy = cosf(s_held_yaw);
        float sy_w = sinf(s_held_yaw);
        float dy1 = sy / fmaxf(cosf(s_held_pitch), 0.25f);
        s_live.x += sx * cy + dy1 * sy_w;
        s_live.y += -sx * sy_w + dy1 * cy;
        sync_turntable_ground_z();
        return;
    }
    Vec3 right;
    Vec3 up;
    Vec3 look;
    view_basis(quat_of(&s_live), &right, &up, &look);
    (void)look;
    s_live.x += right.x * sx + up.x * sy;
    s_live.y += right.y * sx + up.y * sy;
    s_live.z += right.z * sx + up.z * sy;
}

// A snapped pole is outside the interactive limit. Clamping it on the
// first step would jump the view. Outward motion stops at ±π/2.
static float add_pitch(float pitch, float delta) {
    const float pole = 1.57079633f;
    float next = pitch + delta;
    bool outside = pitch > k_pitch_limit || pitch < -k_pitch_limit;
    bool outward = (pitch > 0.0f && delta > 0.0f) || (pitch < 0.0f && delta < 0.0f);
    if (outside && outward) {
        return clampf(pitch, -pole, pole);
    }
    if (outside) {
        if (next > k_pitch_limit || next < -k_pitch_limit) {
            return clampf(next, -pole, pole);
        }
        return clampf(next, -k_pitch_limit, k_pitch_limit);
    }
    return clampf(next, -k_pitch_limit, k_pitch_limit);
}

static float step_pitch(float pitch, int axis, float dt) {
    const float pole = 1.57079633f;
    float next = pitch + (float)axis * k_pitch_rate * dt;
    bool outside = pitch > k_pitch_limit || pitch < -k_pitch_limit;
    bool outward = (pitch > 0.0f && axis > 0) || (pitch < 0.0f && axis < 0);
    if (outside && outward) {
        return clampf(pitch, -pole, pole);
    }
    if (outside) {
        if (next > k_pitch_limit || next < -k_pitch_limit) {
            return clampf(next, -pole, pole);
        }
        return clampf(next, -k_pitch_limit, k_pitch_limit);
    }
    return clampf(next, -k_pitch_limit, k_pitch_limit);
}

static void integrate(float dt) {
    if (policy_active()->lock_2d_quat) {
        hold_flat();
    }
    CamAxes axes = cam_axes();
    if (axes.yaw != 0 || axes.pitch != 0) {
        s_kp5_front = false;
        if (axes.yaw != 0) {
            s_held_yaw = wrap_pi(s_held_yaw + (float)axes.yaw * k_yaw_rate * dt);
        }
        if (axes.pitch != 0) {
            if (s_turntable_z) {
                s_held_pitch = clampf(s_held_pitch + (float)axes.pitch * k_pitch_rate * dt,
                                      turntable_pitch_min(), turntable_pitch_max());
            } else {
                s_held_pitch = step_pitch(s_held_pitch, axes.pitch, dt);
            }
        }
        store_yaw_pitch(&s_live, s_held_yaw, s_held_pitch);
    }

    if (axes.zoom != 0) {
        s_live.zoom *= expf((float)axes.zoom * k_zoom_rate * dt);
        s_live.zoom = clampf(s_live.zoom, active_zoom_min(), active_zoom_max());
    }

    translate_view(dt, axes.pan_x, axes.pan_y);
}

static void check_identity(void) {
    Quat id = { 0.0f, 0.0f, 0.0f, 1.0f };
    Vec3 r = rotate_q(id, (Vec3){ 3.0f, -2.0f, 7.0f });
    float hy = 0.78539816339f;
    Quat yaw = { 0.0f, sinf(hy), 0.0f, cosf(hy) };
    Vec3 x = rotate_q(yaw, (Vec3){ 1.0f, 0.0f, 0.0f });
    Vec3 right;
    Vec3 up;
    Vec3 look;
    view_basis(id, &right, &up, &look);
    bool basis = fabsf(right.x - 1.0f) < 1.0e-4f && fabsf(right.y) < 1.0e-4f &&
                 fabsf(right.z) < 1.0e-4f && fabsf(up.x) < 1.0e-4f &&
                 fabsf(up.y - 1.0f) < 1.0e-4f && fabsf(up.z) < 1.0e-4f &&
                 fabsf(look.x) < 1.0e-4f && fabsf(look.y) < 1.0e-4f &&
                 fabsf(look.z + 1.0f) < 1.0e-4f;
    Pose pitched = { .qw = 1.0f, .zoom = 1.0f };
    store_yaw_pitch(&pitched, 0.0f, 0.40f);
    Vec3 look_up = look_dir(quat_of(&pitched));
    store_yaw_pitch(&pitched, 0.0f, -0.40f);
    Vec3 look_down = look_dir(quat_of(&pitched));
    store_yaw_pitch(&pitched, 0.70f, 0.40f);
    Vec3 look_both = look_dir(quat_of(&pitched));
    store_yaw_pitch(&pitched, 0.0f, -1.57079633f);
    Vec3 look_top = look_dir(quat_of(&pitched));
    store_yaw_pitch(&pitched, 0.0f, 1.57079633f);
    Vec3 look_bottom = look_dir(quat_of(&pitched));
    store_yaw_pitch(&pitched, 3.14159265f, 0.0f);
    Vec3 look_back = look_dir(quat_of(&pitched));
    store_yaw_pitch(&pitched, 1.57079633f, 0.0f);
    Vec3 look_left = look_dir(quat_of(&pitched));
    store_yaw_pitch(&pitched, -1.57079633f, 0.0f);
    Vec3 look_right = look_dir(quat_of(&pitched));
    bool pitched_ok = look_up.y > 0.30f && look_down.y < -0.30f &&
                      look_both.y > 0.25f && look_both.x > 0.50f;
    bool views_ok = look_top.y < -0.9f && look_bottom.y > 0.9f &&
                    look_back.z > 0.9f && look_left.x > 0.9f && look_right.x < -0.9f;
    bool ok = basis && pitched_ok && views_ok && fabsf(r.x - 3.0f) < 1.0e-4f &&
              fabsf(r.y + 2.0f) < 1.0e-4f && fabsf(r.z - 7.0f) < 1.0e-4f &&
              fabsf(x.x) < 1.0e-4f && fabsf(x.y) < 1.0e-4f &&
              fabsf(x.z + 1.0f) < 1.0e-4f;
    float wx = 0.0f;
    float wy = 0.0f;
    camera_unproject(12.0f, -4.0f, 1280u, 720u, &wx, &wy);
    if (!ok || fabsf(wx - 12.0f) > 1.0e-3f || fabsf(wy + 4.0f) > 1.0e-3f) {
        fprintf(stderr, "[Camera Error] Identity view failed the self-check\n");
    }
}

void camera_reset(void) {
    Pose id = {
        .qw   = 1.0f,
        .zoom = 1.0f,
    };
    s_live = id;
    s_shown = id;
    s_bind_live = false;
    s_t0 = 0;
    s_have_t0 = false;
    s_held_yaw = 0.0f;
    s_held_pitch = 0.0f;
    s_home_x = 0.0f;
    s_home_y = 0.0f;
    s_home_z = 0.0f;
    s_home_yaw = 0.0f;
    s_home_pitch = 0.0f;
    s_home_zoom = 1.0f;
    s_turntable_z = false;
    s_persp_on = false;
    s_terrain_follow = false;
    s_kp5_front = false;
    check_identity();
}

void camera_bind(bool live) {
    s_bind_live = live;
}

void camera_bound_xy(float *x, float *y) {
    const Pose *p = bound_pose();
    if (x != nullptr) {
        *x = p->x;
    }
    if (y != nullptr) {
        *y = p->y;
    }
}

void camera_map_basis(float *right_x, float *right_y, float *fwd_x, float *fwd_y, float *out_zoom) {
    float cy = cosf(s_held_yaw);
    float sy = sinf(s_held_yaw);
    if (right_x != nullptr) {
        *right_x = cy;
    }
    if (right_y != nullptr) {
        *right_y = -sy;
    }
    if (fwd_x != nullptr) {
        *fwd_x = sy;
    }
    if (fwd_y != nullptr) {
        *fwd_y = cy;
    }
    if (out_zoom != nullptr) {
        *out_zoom = fmaxf(s_live.zoom, k_camera_zoom_min);
    }
}

bool camera_snap_birdseye(float focus_x, float focus_y) {
    float half   = backend_world_half_extent();
    s_live.x     = clampf(focus_x, -half, half);
    s_live.y     = clampf(focus_y, -half, half);
    s_held_yaw   = 0.0f;
    s_held_pitch = 0.0f;
    store_yaw_pitch(&s_live, s_held_yaw, s_held_pitch);
    sync_turntable_ground_z();
    s_kp5_front = false;
    printf("[Camera] Bird's-Eye top-down view centered at (%.1f, %.1f m).\n",
           (double)s_live.x, (double)s_live.y);
    fflush(stdout);
    return true;
}

void view_push_fill(ViewPush *out, uint32_t mat_index) {
    if (out == nullptr) {
        return;
    }
    if (!s_logged) {
        printf("[Camera] Yaw and pitch on the view, exponential zoom, view-plane move. "
               "Home restores the opening pose. The wheel zooms. "
               "Right-drag orbits. Middle-drag pans.\n");
        fflush(stdout);
        s_logged = true;
    }
    const Pose *p = bound_pose();
    float persp = s_persp_on ? (fmaxf(p->zoom, k_camera_zoom_min) / k_persp_focal_px) : 0.0f;
    *out = (ViewPush){
        .materials = material_address(),
        .mat_index = mat_index,
        .persp     = persp,
        .qx        = p->qx,
        .qy        = p->qy,
        .qz        = p->qz,
        .qw        = p->qw,
        .cam_x     = p->x,
        .cam_y     = p->y,
        .cam_z     = p->z,
        .zoom      = p->zoom,
    };
}

bool camera_advance(uint32_t time_ms) {
    if (!s_have_t0) {
        s_t0 = time_ms;
        s_have_t0 = true;
        return !pose_same(&s_live, &s_shown);
    }
    uint32_t step = time_ms - s_t0;
    if (step == 0u) {
        return !pose_same(&s_live, &s_shown);
    }
    if (step > k_gap_ms) {
        step = 16u;
    }
    s_t0 = time_ms;
    integrate((float)step / 1000.0f);
    return !pose_same(&s_live, &s_shown);
}

bool camera_busy(void) {
    return !pose_same(&s_live, &s_shown);
}

void camera_commit(void) {
    s_shown = s_live;
}

bool camera_snap_front(void) {
    bool changed = s_live.qx != 0.0f || s_live.qy != 0.0f || s_live.qz != 0.0f ||
                   s_live.qw != 1.0f || s_live.z != 0.0f;
    s_live.qx = 0.0f;
    s_live.qy = 0.0f;
    s_live.qz = 0.0f;
    s_live.qw = 1.0f;
    s_live.z = 0.0f;
    s_held_yaw = 0.0f;
    s_held_pitch = 0.0f;
    s_kp5_front = false;
    if (!changed) {
        return false;
    }
    printf("[Camera] Front view.\n");
    fflush(stdout);
    return true;
}

void camera_set_scene_3d(bool turntable_z, bool perspective, bool terrain_follow) {
    s_turntable_z    = turntable_z;
    s_persp_on       = perspective;
    s_terrain_follow = turntable_z && terrain_follow;
    if (s_turntable_z) {
        s_held_pitch = clampf(s_held_pitch, turntable_pitch_min(), turntable_pitch_max());
        s_live.zoom  = clampf(s_live.zoom, active_zoom_min(), active_zoom_max());
    }
    store_yaw_pitch(&s_live, s_held_yaw, s_held_pitch);
    s_shown = s_live;
}

void camera_set_turntable_mode(bool enabled) {
    // Preserve perspective projection and keep terrain_follow decoupled so
    // 3D showcases (e.g. showcase.world) orbit naturally without snapping cam_z to 0.
    camera_set_scene_3d(enabled, true, false);
}

bool camera_refresh_turntable_home_z(void) {
    if (!s_turntable_z || !s_terrain_follow) {
        return false;
    }
    float z = backend_sample_elevation_world_z(s_home_x, s_home_y);
    s_home_z = z;
    s_live.z = z;
    s_shown.z = z;
    return true;
}

void camera_set_home_pose(float x, float y, float z, float yaw, float pitch, float zoom) {
    s_home_x = x;
    s_home_y = y;
    s_home_z = z;
    s_home_yaw = wrap_pi(yaw);
    s_home_pitch = s_turntable_z
                 ? clampf(pitch, turntable_pitch_min(), turntable_pitch_max())
                 : clampf(pitch, -k_pitch_limit, k_pitch_limit);
    s_home_zoom = clampf(zoom, active_zoom_min(), active_zoom_max());

    s_live = (Pose){
        .x    = s_home_x,
        .y    = s_home_y,
        .z    = s_home_z,
        .zoom = s_home_zoom,
    };
    s_held_yaw = s_home_yaw;
    s_held_pitch = s_home_pitch;
    store_yaw_pitch(&s_live, s_held_yaw, s_held_pitch);
    s_shown = s_live;
    s_kp5_front = false;
}

bool camera_home(void) {
    Pose target = {
        .x    = s_home_x,
        .y    = s_home_y,
        .z    = s_home_z,
        .zoom = s_home_zoom,
    };
    store_yaw_pitch(&target, s_home_yaw, s_home_pitch);
    bool changed = !pose_same(&s_live, &target) ||
                   s_held_yaw != s_home_yaw || s_held_pitch != s_home_pitch;
    s_live = target;
    s_held_yaw = s_home_yaw;
    s_held_pitch = s_home_pitch;
    s_kp5_front = false;
    if (!changed) {
        return false;
    }
    printf("[Camera] Home.\n");
    fflush(stdout);
    return true;
}

static bool near_held(float yaw, float pitch) {
    return fabsf(wrap_pi(s_held_yaw - yaw)) < 0.02f &&
           fabsf(wrap_pi(s_held_pitch - pitch)) < 0.02f;
}

static bool apply_view(float yaw, float pitch, const char *label) {
    if (policy_active()->lock_2d_quat) {
        return false;
    }
    bool changed = !near_held(yaw, pitch);
    s_held_yaw = yaw;
    s_held_pitch = pitch;
    store_yaw_pitch(&s_live, yaw, pitch);
    if (!changed) {
        return false;
    }
    printf("[Camera] %s\n", label);
    fflush(stdout);
    return true;
}

bool camera_view_top(void) {
    s_kp5_front = false;
    if (s_turntable_z) {
        return apply_view(0.0f, turntable_pitch_min(), "Top view.");
    }
    return apply_view(0.0f, -1.57079633f, "Top view.");
}

bool camera_view_bottom(void) {
    s_kp5_front = false;
    if (s_turntable_z) {
        return apply_view(0.0f, turntable_pitch_max(), "Horizon view.");
    }
    return apply_view(0.0f, 1.57079633f, "Bottom view.");
}

bool camera_view_left(void) {
    s_kp5_front = false;
    if (s_turntable_z) {
        return apply_view(-1.57079633f, 1.15f, "Left view.");
    }
    return apply_view(1.57079633f, 0.0f, "Left view.");
}

bool camera_view_right(void) {
    s_kp5_front = false;
    if (s_turntable_z) {
        return apply_view(1.57079633f, 1.15f, "Right view.");
    }
    return apply_view(-1.57079633f, 0.0f, "Right view.");
}

bool camera_view_front(void) {
    if (policy_active()->lock_2d_quat) {
        return false;
    }
    float fp = s_turntable_z ? 1.18f : 0.0f;
    if (s_kp5_front && near_held(0.0f, fp)) {
        s_kp5_front = false;
        return apply_view(3.14159265f, fp, "Back view.");
    }
    bool changed = apply_view(0.0f, fp, "Front view.");
    s_kp5_front = true;
    if (!changed) {
        printf("[Camera] Front view.\n");
        fflush(stdout);
    }
    return changed;
}

bool camera_pointer_drag(float dx, float dy, uint32_t buttons) {
    if ((dx == 0.0f && dy == 0.0f) || buttons == 0) {
        return false;
    }
    bool changed = false;
    bool flat = policy_active()->lock_2d_quat;
    uint32_t orbit_buttons = ENG_BUTTON_RIGHT | ((s_turntable_z && !s_terrain_follow) ? ENG_BUTTON_LEFT : 0u);
    if ((buttons & orbit_buttons) != 0u && !flat) {
        if (s_turntable_z) {
            float yaw_d   = policy_allows(PERM_CAM_YAW) ? -dx * 0.0055f : 0.0f;
            float pitch_d = policy_allows(PERM_CAM_PITCH) ? -dy * 0.0050f : 0.0f;
            if (yaw_d != 0.0f || pitch_d != 0.0f) {
                s_kp5_front = false;
                s_held_yaw = wrap_pi(s_held_yaw + yaw_d);
                s_held_pitch = clampf(s_held_pitch + pitch_d,
                                      turntable_pitch_min(), turntable_pitch_max());
                store_yaw_pitch(&s_live, s_held_yaw, s_held_pitch);
                changed = true;
            }
        } else {
            float yaw_d = policy_allows(PERM_CAM_YAW) ? dx * 0.005f : 0.0f;
            float pitch_d = policy_allows(PERM_CAM_PITCH) ? -dy * 0.005f : 0.0f;
            if (yaw_d != 0.0f || pitch_d != 0.0f) {
                s_kp5_front = false;
                s_held_yaw = wrap_pi(s_held_yaw + yaw_d);
                s_held_pitch = add_pitch(s_held_pitch, pitch_d);
                store_yaw_pitch(&s_live, s_held_yaw, s_held_pitch);
                changed = true;
            }
        }
    }
    uint32_t pan_buttons = ENG_BUTTON_MIDDLE | ((s_terrain_follow || flat) ? ENG_BUTTON_LEFT : 0u);
    if ((buttons & pan_buttons) != 0u) {
        if (s_turntable_z) {
            float sx = policy_allows(PERM_CAM_PAN_X) ? -dx : 0.0f;
            float sy = policy_allows(PERM_CAM_PAN_Y) ? dy : 0.0f;
            if ((sx != 0.0f || sy != 0.0f) && s_live.zoom > 0.0f) {
                float dx1 = sx / s_live.zoom;
                float dy1 = sy / (s_live.zoom * fmaxf(cosf(s_held_pitch), 0.22f));
                float cy  = cosf(s_held_yaw);
                float syw = sinf(s_held_yaw);
                s_live.x += dx1 * cy + dy1 * syw;
                s_live.y += -dx1 * syw + dy1 * cy;
                sync_turntable_ground_z();
                changed = true;
            }
        } else {
            float sx = policy_allows(PERM_CAM_PAN_X) ? -dx : 0.0f;
            float sy = policy_allows(PERM_CAM_PAN_Y) ? dy : 0.0f;
            if ((sx != 0.0f || sy != 0.0f) && s_live.zoom != 0.0f) {
                Vec3 right;
                Vec3 up;
                Vec3 look;
                view_basis(quat_of(&s_live), &right, &up, &look);
                (void)look;
                float scale = 1.0f / s_live.zoom;
                s_live.x += (right.x * sx + up.x * sy) * scale;
                s_live.y += (right.y * sx + up.y * sy) * scale;
                s_live.z += (right.z * sx + up.z * sy) * scale;
                changed = true;
            }
        }
    }
    return changed;
}

bool camera_zoom_steps(float steps) {
    if (steps == 0.0f || !policy_allows(PERM_CAM_ZOOM)) {
        return false;
    }
    float old_zoom = s_live.zoom;
    float next = clampf(old_zoom * expf(steps * 0.22f), active_zoom_min(), active_zoom_max());
    if (next == old_zoom) {
        return false;
    }
    if (s_turntable_z) {
        int32_t px = 0;
        int32_t py = 0;
        const WaylandContext *w = wayland_get_context();
        uint32_t sw = (w != nullptr && w->scene_phys_w != 0u) ? w->scene_phys_w
                    : (w != nullptr ? w->scene_opaque_w : 0u);
        uint32_t sh = (w != nullptr && w->scene_phys_h != 0u) ? w->scene_phys_h
                    : (w != nullptr ? w->scene_opaque_h : 0u);
        if (w != nullptr && sw > 0u && sh > 0u &&
            pointer_client_xy(&px, &py) && py >= 0) {
            float scene_w = (float)sw;
            float scene_h = (float)sh;
            float cx = (float)px - scene_w * 0.5f;
            float cy = scene_h * 0.5f - (float)py;
            if (s_persp_on) {
                Vec3 right, up, look;
                view_basis(quat_of(&s_live), &right, &up, &look);
                look = unit_or(look, (Vec3){ 0.0f, 0.0f, -1.0f });
                float d_old = k_persp_focal_px / fmaxf(old_zoom, k_camera_zoom_min);
                float sx_o  = cx / old_zoom;
                float sy_o  = cy / old_zoom;
                Vec3 eye_o  = {
                    s_live.x - look.x * d_old,
                    s_live.y - look.y * d_old,
                    s_live.z - look.z * d_old,
                };
                Vec3 dir_o  = unit_or((Vec3){
                    sx_o * right.x + sy_o * up.x + look.x * d_old,
                    sx_o * right.y + sy_o * up.y + look.y * d_old,
                    sx_o * right.z + sy_o * up.z + look.z * d_old,
                }, look);
                if (fabsf(dir_o.z) > 0.05f) {
                    float t = (s_live.z - eye_o.z) / dir_o.z;
                    if (t > 0.0f && t < 16000.0f) {
                        float hx = eye_o.x + dir_o.x * t;
                        float hy = eye_o.y + dir_o.y * t;
                        float k  = 1.0f - (old_zoom / next);
                        s_live.x += (hx - s_live.x) * k;
                        s_live.y += (hy - s_live.y) * k;
                    }
                }
            } else {
                float inv_delta = (1.0f / old_zoom) - (1.0f / next);
                float dx1 = cx * inv_delta;
                float dy1 = (cy / fmaxf(cosf(s_held_pitch), 0.25f)) * inv_delta;
                float cyaw = cosf(s_held_yaw);
                float syaw = sinf(s_held_yaw);
                s_live.x += dx1 * cyaw + dy1 * syaw;
                s_live.y += -dx1 * syaw + dy1 * cyaw;
                sync_turntable_ground_z();
            }
        }
    }
    s_live.zoom = next;
    return true;
}

bool camera_motion_down(void) {
    CamAxes axes = cam_axes();
    return axes.pan_x != 0 || axes.pan_y != 0 || axes.yaw != 0 ||
           axes.pitch != 0 || axes.zoom != 0;
}

float camera_zoom_shown(void) {
    float z = s_shown.zoom;
    if (z < k_camera_zoom_min) {
        return k_camera_zoom_min;
    }
    return z;
}

// Far enough on the camera side that a pan across the plane still starts
// in front of the meshes. Float32 at this magnitude still resolves a pixel.
static const float k_ray_near = 65536.0f;

void camera_click_ray(float screen_x, float screen_y, CameraRay *out) {
    if (out == nullptr) {
        return;
    }
    const Pose *p = &s_shown;
    float zoom = p->zoom;
    if (zoom < k_camera_zoom_min) {
        zoom = k_camera_zoom_min;
    }
    float sx = screen_x / zoom;
    float sy = screen_y / zoom;
    Vec3 right;
    Vec3 up;
    Vec3 look;
    view_basis(quat_of(p), &right, &up, &look);
    look = unit_or(look, (Vec3){ 0.0f, 0.0f, -1.0f });
    CameraRay ray = {0};
    if (s_persp_on) {
        float d_cam = k_persp_focal_px / zoom;
        Vec3 dir = unit_or((Vec3){
            sx * right.x + sy * up.x + look.x * d_cam,
            sx * right.y + sy * up.y + look.y * d_cam,
            sx * right.z + sy * up.z + look.z * d_cam,
        }, look);
        ray = (CameraRay){
            .ox = p->x - look.x * d_cam,
            .oy = p->y - look.y * d_cam,
            .oz = p->z - look.z * d_cam,
            .dx = dir.x,
            .dy = dir.y,
            .dz = dir.z,
        };
    } else {
        ray = (CameraRay){
            .ox = p->x + sx * right.x + sy * up.x - look.x * k_ray_near,
            .oy = p->y + sx * right.y + sy * up.y - look.y * k_ray_near,
            .oz = p->z + sx * right.z + sy * up.z - look.z * k_ray_near,
            .dx = look.x,
            .dy = look.y,
            .dz = look.z,
        };
    }
    if (fabsf(ray.dz) > 1.0e-4f) {
        float t = -ray.oz / ray.dz;
        ray.plane_x = ray.ox + t * ray.dx;
        ray.plane_y = ray.oy + t * ray.dy;
    } else {
        ray.plane_x = p->x + sx * right.x + sy * up.x;
        ray.plane_y = p->y + sx * right.y + sy * up.y;
    }
    *out = ray;
}

void camera_unproject(float ox, float oy, uint32_t width, uint32_t height,
                      float *wx, float *wy) {
    if (wx == nullptr || wy == nullptr) {
        return;
    }
    (void)width;
    (void)height;
    CameraRay ray;
    camera_click_ray(ox, oy, &ray);
    *wx = ray.plane_x;
    *wy = ray.plane_y;
}
