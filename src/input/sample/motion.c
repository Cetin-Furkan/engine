#include "input/internal.h"
#include "chrome/layer.h"
#include "engine/app.h"
#include <linux/input-event-codes.h>

static float fixed_to_px(int32_t v) {
    return (float)v / 256.0f;
}

static bool want_mouse_capture(void) {
    const EngineApp *app = engine_app();
    return app != nullptr && app->mouse_capture != nullptr && app->mouse_capture();
}

static int32_t px_floor_i32(float v) {
    int32_t i = (int32_t)v;
    return (v < (float)i) ? (i - 1) : i;
}

static uint32_t button_bit(uint32_t button) {
    if (button == BTN_LEFT) {
        return ENG_BUTTON_LEFT;
    }
    if (button == BTN_RIGHT) {
        return ENG_BUTTON_RIGHT;
    }
    if (button == BTN_MIDDLE) {
        return ENG_BUTTON_MIDDLE;
    }
    return 0;
}

static void retarget(WaylandContext *w, bool entering) {
    ChromeHit hit;
    chrome_hit_test(w, s_ptr.focus, px_floor_i32(s_ptr.x), px_floor_i32(s_ptr.y), &hit);
    s_ptr.wanted_shape = hit.cursor_shape;
    s_ptr.edge = hit.resize_edge;
    s_ptr.close_hit = hit.close;
    s_ptr.title_hit = hit.title;
    bool same_inflight = s_ptr.cursor_inflight &&
                         s_ptr.inflight_shape == hit.cursor_shape &&
                         s_ptr.inflight_serial == s_ptr.enter_serial;
    if (entering || !s_ptr.have_last || (hit.cursor_shape != s_ptr.last_shape && !same_inflight)) {
        s_ptr.cursor_dirty = true;
    }
}

bool input_on_pointer(WaylandContext *w, uint16_t opcode,
                      const unsigned char *payload, uint16_t len) {
    const unsigned char *p = payload;
    const unsigned char *end = payload + len;
    if (opcode == 0u) {
        // wl_pointer.enter
        uint32_t serial = 0, surface = 0;
        int32_t fx = 0, fy = 0;
        if (!input_take_u32(&p, end, &serial) || !input_take_u32(&p, end, &surface) ||
            !input_take_i32(&p, end, &fx) || !input_take_i32(&p, end, &fy)) {
            wayland_fail(w, "truncated wl_pointer.enter");
            return true;
        }
        s_ptr.enter_serial = serial;
        s_ptr.have_enter = true;
        s_ptr.focus = surface;
        s_ptr.x = fixed_to_px(fx);
        s_ptr.y = fixed_to_px(fy);
        s_ptr.frame_pending_retarget = true;
        s_ptr.frame_entering = true;
        retarget(w, true);
        return true;
    }
    if (opcode == 1u) {
        // wl_pointer.leave
        s_ptr.focus = 0;
        s_ptr.buttons = 0;
        s_ptr.cursor_dirty = false;
        s_ptr.frame_pending_retarget = false;
        s_ptr.frame_entering = false;
        s_ptr.close_hit = false;
        s_ptr.close_pressed = false;
        s_ptr.title_hit = false;
        s_ptr.edge = 0;
        s_ptr.left_client_down = false;
        s_ptr.left_dragged = false;
        s_ptr.rel_frame_seen = false;
        s_ptr.lock_wanted = false;
        s_ptr.hover_dirty = false;
        s_ptr.cursor_hidden = false;
        return true;
    }
    if (opcode == 2u) {
        // wl_pointer.motion
        uint32_t time_ms = 0;
        int32_t fx = 0, fy = 0;
        if (!input_take_u32(&p, end, &time_ms) || !input_take_i32(&p, end, &fx) ||
            !input_take_i32(&p, end, &fy)) {
            wayland_fail(w, "truncated wl_pointer.motion");
            return true;
        }
        s_ptr.sample_ms = time_ms;
        if (s_ptr.focus == 0) {
            return true;
        }
        float nx = fixed_to_px(fx);
        float ny = fixed_to_px(fy);
        float dx = nx - s_ptr.x;
        float dy = ny - s_ptr.y;
        uint32_t prior_drag = s_ptr.buttons & (ENG_BUTTON_RIGHT | ENG_BUTTON_MIDDLE);
        if (s_ptr.left_client_down && !s_ptr.left_dragged && (s_ptr.buttons & ENG_BUTTON_LEFT) != 0u) {
            float ldx = nx - s_ptr.left_down_x;
            float ldy = ny - s_ptr.left_down_y;
            if (ldx * ldx + ldy * ldy >= 16.0f) {
                s_ptr.left_dragged = true;
                // Only back-fill the initial 4 px deadzone when right/middle drag was not already accumulating.
                if (prior_drag == 0u) {
                    dx = ldx;
                    dy = ldy;
                }
            }
        }
        uint32_t drag = prior_drag;
        if (s_ptr.left_dragged && (s_ptr.buttons & ENG_BUTTON_LEFT) != 0u) {
            drag |= ENG_BUTTON_LEFT;
        }
        const bool capture = (s_ptr.focus == w->surface_id) && want_mouse_capture();
        if (capture && (dx != 0.0f || dy != 0.0f) && !s_ptr.rel_frame_seen) {
            float scale = wayland_scale_factor(w);
            s_drag_dx += dx * scale;
            s_drag_dy += dy * scale;
            s_drag_buttons |= s_ptr.buttons;
        } else if (s_ptr.focus == w->surface_id && drag != 0 && (dx != 0.0f || dy != 0.0f) &&
            !(s_ptr.rel_frame_seen && drag == ENG_BUTTON_RIGHT)) {
            float scale = wayland_scale_factor(w);
            s_drag_dx += dx * scale;
            s_drag_dy += dy * scale;
            s_drag_buttons |= drag;
        } else if (s_ptr.focus == w->surface_id && s_ptr.buttons == 0u &&
                   (dx != 0.0f || dy != 0.0f)) {
            s_ptr.hover_dirty = true;
        }
        s_ptr.x = nx;
        s_ptr.y = ny;
        s_ptr.frame_pending_retarget = true;
        retarget(w, false);
        if (w->seat_bound_version < 5u) {
            s_ptr.rel_frame_seen = false;
        }
        return true;
    }
    if (opcode == 3u) {
        // wl_pointer.button
        uint32_t serial = 0, time_ms = 0, button = 0, state = 0;
        if (!input_take_u32(&p, end, &serial) || !input_take_u32(&p, end, &time_ms) ||
            !input_take_u32(&p, end, &button) || !input_take_u32(&p, end, &state)) {
            wayland_fail(w, "truncated wl_pointer.button");
            return true;
        }
        s_ptr.sample_ms = time_ms;
        uint32_t bit = button_bit(button);
        if (bit != 0) {
            if (state == 1u) {
                s_ptr.buttons |= bit;
            } else {
                s_ptr.buttons &= ~bit;
            }
        }
        s_ptr.lock_wanted = (s_ptr.focus != 0u && s_ptr.focus == w->surface_id) &&
                            ((s_ptr.buttons & ENG_BUTTON_RIGHT) != 0u) &&
                            ((s_ptr.buttons & (ENG_BUTTON_MIDDLE | ENG_BUTTON_LEFT)) == 0u);
        if (button == BTN_LEFT) {
            if (state == 1u) {
                if (s_ptr.frame_pending_retarget && s_ptr.focus != 0) {
                    retarget(w, s_ptr.frame_entering);
                    s_ptr.frame_pending_retarget = false;
                    s_ptr.frame_entering = false;
                }
                if (s_ptr.close_hit) {
                    // Latch on press; trigger clean exit only if released while still inside [X].
                    s_ptr.close_pressed = true;
                    s_ptr.resize_pending = false;
                    s_ptr.move_pending = false;
                    s_ptr.left_client_down = false;
                    s_ptr.left_dragged = false;
                } else if (s_ptr.edge != 0 && w->xdg_toplevel_id != 0) {
                    s_ptr.close_pressed = false;
                    s_ptr.move_pending = false;
                    s_ptr.resize_pending = true;
                    s_ptr.resize_serial = serial;
                    s_ptr.resize_edge = s_ptr.edge;
                    s_ptr.left_client_down = false;
                    s_ptr.left_dragged = false;
                } else if (s_ptr.title_hit && w->xdg_toplevel_id != 0) {
                    s_ptr.close_pressed = false;
                    s_ptr.resize_pending = false;
                    s_ptr.move_pending = true;
                    s_ptr.move_serial = serial;
                    s_ptr.left_client_down = false;
                    s_ptr.left_dragged = false;
                } else if (s_ptr.focus == w->surface_id) {
                    s_ptr.close_pressed = false;
                    if (want_mouse_capture()) {
                        // In mouse-capture mode (games), fire click immediately on button press
                        // with zero release lag so simultaneous camera motion never swallows clicks.
                        s_ptr.left_client_down = false;
                        s_ptr.left_dragged = false;
                        if (s_spawn_n < k_spawn_cap) {
                            float scale = wayland_scale_factor(w);
                            s_spawn[s_spawn_n].x = px_floor_i32(s_ptr.x * scale);
                            s_spawn[s_spawn_n].y = px_floor_i32(s_ptr.y * scale);
                            s_spawn_n++;
                        }
                    } else {
                        s_ptr.left_client_down = true;
                        s_ptr.left_dragged = false;
                        s_ptr.left_down_x = s_ptr.x;
                        s_ptr.left_down_y = s_ptr.y;
                    }
                }
            } else {
                if (s_ptr.close_pressed) {
                    if (s_ptr.frame_pending_retarget && s_ptr.focus != 0) {
                        retarget(w, s_ptr.frame_entering);
                        s_ptr.frame_pending_retarget = false;
                        s_ptr.frame_entering = false;
                    }
                    s_ptr.close_pressed = false;
                    if (s_ptr.focus != 0 && s_ptr.close_hit) {
                        w->toplevel_closed = true;
                    }
                } else if (s_ptr.left_client_down && !s_ptr.left_dragged &&
                           s_ptr.focus == w->surface_id && s_spawn_n < k_spawn_cap) {
                    float scale = wayland_scale_factor(w);
                    s_spawn[s_spawn_n].x = px_floor_i32(s_ptr.left_down_x * scale);
                    s_spawn[s_spawn_n].y = px_floor_i32(s_ptr.left_down_y * scale);
                    s_spawn_n++;
                }
                s_ptr.left_client_down = false;
                s_ptr.left_dragged = false;
            }
        }
        return true;
    }
    if (opcode == 4u) {
        // wl_pointer.axis (since v5): time, axis, wl_fixed value.
        // Axis 0 is vertical. Opcode 9 (axis_value120) is the same
        // gesture in detent units and is left unread so it is not applied twice.
        uint32_t time_ms = 0;
        uint32_t axis = 0;
        int32_t value = 0;
        if (!input_take_u32(&p, end, &time_ms) || !input_take_u32(&p, end, &axis) ||
            !input_take_i32(&p, end, &value)) {
            wayland_fail(w, "truncated wl_pointer.axis");
            return true;
        }
        s_ptr.sample_ms = time_ms;
        // The bar is its own surface. A wheel there must not zoom the scene.
        if (axis == 0u && s_ptr.focus == w->surface_id) {
            s_scroll += (double)value / 256.0;
        }
        return true;
    }
    if (opcode == 5u) {
        // wl_pointer.frame (since wl_seat v5): atomic end of a pointer event group.
        if (s_ptr.frame_pending_retarget && s_ptr.focus != 0) {
            retarget(w, s_ptr.frame_entering);
        }
        s_ptr.frame_pending_retarget = false;
        s_ptr.frame_entering = false;
        s_ptr.rel_frame_seen = false;
        return true;
    }
    return true;
}

bool input_on_relative_pointer(WaylandContext *w, uint16_t opcode,
                               const unsigned char *payload, uint16_t len) {
    if (opcode != 0u) {
        return true;
    }
    // zwp_relative_pointer_v1.relative_motion: utime_hi, utime_lo, dx, dy, dx_unaccel, dy_unaccel
    const unsigned char *p   = payload;
    const unsigned char *end = payload + len;
    uint32_t ut_hi = 0, ut_lo = 0;
    int32_t  dx = 0, dy = 0, dx_unaccel = 0, dy_unaccel = 0;
    if (!input_take_u32(&p, end, &ut_hi) || !input_take_u32(&p, end, &ut_lo) ||
        !input_take_i32(&p, end, &dx) || !input_take_i32(&p, end, &dy) ||
        !input_take_i32(&p, end, &dx_unaccel) || !input_take_i32(&p, end, &dy_unaccel)) {
        wayland_fail(w, "truncated zwp_relative_pointer_v1.relative_motion");
        return true;
    }
    (void)ut_hi;
    (void)ut_lo;
    (void)dx;
    (void)dy;
    const bool capture = (s_ptr.focus == w->surface_id) && want_mouse_capture();
    const bool rmb_orbit = (s_ptr.focus == w->surface_id) &&
                           (s_ptr.buttons & ENG_BUTTON_RIGHT) != 0u &&
                           (s_ptr.buttons & (ENG_BUTTON_MIDDLE | ENG_BUTTON_LEFT)) == 0u;
    if (capture || rmb_orbit) {
        float scale = wayland_scale_factor(w);
        float rdx   = fixed_to_px(dx_unaccel) * scale;
        float rdy   = fixed_to_px(dy_unaccel) * scale;
        if (rdx != 0.0f || rdy != 0.0f) {
            s_drag_dx += rdx;
            s_drag_dy += rdy;
            s_drag_buttons |= capture ? s_ptr.buttons : ENG_BUTTON_RIGHT;
        }
        s_ptr.rel_frame_seen = true;
    }
    return true;
}

bool pointer_take_drag(float *dx, float *dy, uint32_t *buttons) {
    if (dx == nullptr || dy == nullptr || buttons == nullptr) {
        return false;
    }
    if (s_drag_dx == 0.0f && s_drag_dy == 0.0f) {
        return false;
    }
    *dx = s_drag_dx;
    *dy = s_drag_dy;
    *buttons = s_drag_buttons;
    s_drag_dx = 0.0f;
    s_drag_dy = 0.0f;
    s_drag_buttons = 0;
    input_page_publish();
    return true;
}

bool pointer_take_spawn(int32_t *x, int32_t *y) {
    if (s_spawn_n == 0 || x == nullptr || y == nullptr) {
        return false;
    }
    *x = s_spawn[0].x;
    *y = s_spawn[0].y;
    for (uint32_t i = 1; i < s_spawn_n; ++i) {
        s_spawn[i - 1] = s_spawn[i];
    }
    s_spawn_n--;
    return true;
}

bool pointer_take_scroll(float *steps) {
    if (steps == nullptr || s_scroll == 0.0) {
        return false;
    }
    *steps = (float)(-s_scroll / 10.0);
    s_scroll = 0.0;
    input_page_publish();
    return *steps != 0.0f;
}

bool pointer_take_hover(int32_t *x, int32_t *y) {
    if (x == nullptr || y == nullptr || !s_ptr.hover_dirty || s_ptr.focus == 0u) {
        return false;
    }
    s_ptr.hover_dirty = false;
    const WaylandContext *w = wayland_get_context();
    if (w == nullptr || s_ptr.focus != w->surface_id) {
        return false;
    }
    float scale = wayland_scale_factor(w);
    *x = px_floor_i32(s_ptr.x * scale);
    *y = px_floor_i32(s_ptr.y * scale);
    return true;
}

bool pointer_client_xy(int32_t *x, int32_t *y) {
    if (x == nullptr || y == nullptr || s_ptr.focus == 0) {
        return false;
    }
    const WaylandContext *w = wayland_get_context();
    float lx = s_ptr.x;
    float ly = s_ptr.y;
    if (w != nullptr && w->bar_surface_id != 0 && s_ptr.focus == w->bar_surface_id) {
        ly -= (float)w->bar_px;
    }
    float scale = wayland_scale_factor(w);
    *x = px_floor_i32(lx * scale);
    *y = px_floor_i32(ly * scale);
    return true;
}

bool pointer_left_drag_origin(int32_t *x, int32_t *y) {
    if (x == nullptr || y == nullptr ||
        !s_ptr.left_dragged || (s_ptr.buttons & ENG_BUTTON_LEFT) == 0u) {
        return false;
    }
    const WaylandContext *w = wayland_get_context();
    float scale = wayland_scale_factor(w);
    *x = px_floor_i32(s_ptr.left_down_x * scale);
    *y = px_floor_i32(s_ptr.left_down_y * scale);
    return true;
}

uint32_t pointer_buttons(void) {
    return s_ptr.buttons;
}
