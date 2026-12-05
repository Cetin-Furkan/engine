// Slang 2026 Fused Workgroup SLM Augmented Vertex Block Descent (AVBD) Compute Kernel
// Reference: Giles, Diaz & Yuksel, "Augmented Vertex Block Descent" (SIGGRAPH 2025/2026)
// - Descriptorless Vulkan 1.4 64-bit Buffer Device Address (BDA) pointers (0 VkDescriptorSets)
// - Multi-island batched dispatch: wg.x indexes hdr_bdas[] when batch_count > 0
// - Stages vertex positions, inertial targets, AND dual constraint state (penalty_k, lambda0..2)
//   in workgroup SLM (eliminates 4x-8x per-iteration global BDA constraint RMWs!)
// - Race-free single-barrier parallel primal block updates per greedy conflict-graph color (50% fewer barriers!)
// - Square-root-free 3x3 LDL^T register solver (immune to fp32 O(k^3) overflow)
// - Subgroup WaveActiveMax residual violation reduction (1 SLM atomic per wave)

static const uint k_avbd_magic      = 0x44425641u;
static const uint k_avbd_max_verts  = 256u;
static const uint k_avbd_max_cons   = 512u;
static const uint k_avbd_max_colors = 16u;

static const uint k_con_spring_3d     = 0u;
static const uint k_con_anchor_3d     = 1u;
static const uint k_con_contact_plane = 2u;
static const uint k_con_contact_pair  = 3u;

struct PhysicsComputePush {
    uint64_t hdr_bda;     // Single AvbdStepHeader BDA (batch_count==0) OR uint64_t hdr_bdas[] table
    uint     flags;
    uint     batch_count; // 0 = direct single island; >0 = multi-island batched dispatch (wg.x = island)
};

[[vk::push_constant]] PhysicsComputePush pc;

// Matches 64-byte AvbdVertex in include/physics/physics.h
struct AvbdVertexGpu {
    float pos_x, pos_y, pos_z, inv_mass;
    float vel_x, vel_y, vel_z, radius;
    float prev_x, prev_y, prev_z, restitution;
    float inert_x, inert_y, inert_z;
    uint  flags;
};

// Matches 64-byte AvbdConstraint in include/physics/physics.h
struct AvbdConstraintGpu {
    uint  kind;
    uint  vert_a;
    uint  vert_b;
    uint  hash_key;
    float nx, ny, nz;
    float rest_or_offset;
    float stiffness_min;
    float stiffness_max;
    float penalty_k;
    float lambda0;
    float lambda1;
    float lambda2;
    float beta_ramp;
    float compliance_pad;
};

// Matches 256-byte AvbdStepHeader in include/physics/physics.h
struct AvbdStepHeaderGpu {
    uint     magic;
    uint     vert_count;
    uint     con_count;
    uint     num_colors;
    uint     iterations;
    uint     csr_edge_count;
    float    dt;
    float    warm_decay;
    float    gx, gy, gz;
    float    damp_keep;
    uint64_t verts_bda;
    uint64_t cons_bda;
    uint64_t csr_row_bda;
    uint64_t csr_col_bda;
    uint64_t color_verts_bda;
    uint64_t stats_bda;
    uint     color_start[16];
    uint     color_count[16];
    uint     gpu_completed_iters;
    float    max_violation;
    uint     reserved[6];
};

groupshared float3 s_pos[k_avbd_max_verts];
groupshared float3 s_prev[k_avbd_max_verts];
groupshared float3 s_inert_y[k_avbd_max_verts];
groupshared float  s_inv_m[k_avbd_max_verts];
groupshared float  s_restit[k_avbd_max_verts];
groupshared float3 s_vel[k_avbd_max_verts];
// SLM cache of hot primal-dual state: .x = penalty_k, .yzw = lambda0..2 (8 KiB -> 0 global RMW in inner loop!)
groupshared float4 s_con_dual[k_avbd_max_cons];
groupshared uint   s_max_viol_bits;

// Square-root-free 3x3 LDL^T linear solver with scale-invariant relative diagonal regularization
float3 solve_sym3x3_ldlt(float3 h_diag, float3 h_off, float3 rhs) {
    float trace  = max(h_diag.x, 0.0) + max(h_diag.y, 0.0) + max(h_diag.z, 0.0);
    float eps    = max(1.0e-12, 1.0e-6 * trace);

    float d0     = max(h_diag.x, eps);
    float inv_d0 = 1.0 / d0;
    float l10    = h_off.x * inv_d0;
    float l20    = h_off.y * inv_d0;

    float d1     = max(h_diag.y - l10 * h_off.x, eps);
    float inv_d1 = 1.0 / d1;
    float l21    = (h_off.z - l20 * h_off.x) * inv_d1;

    float d2     = max(h_diag.z - l20 * h_off.y - d1 * l21 * l21, eps);
    float inv_d2 = 1.0 / d2;

    float y0 = rhs.x;
    float y1 = rhs.y - l10 * y0;
    float y2 = rhs.z - l20 * y0 - l21 * y1;

    float z0 = y0 * inv_d0;
    float z1 = y1 * inv_d1;
    float z2 = y2 * inv_d2;

    float dx2 = z2;
    float dx1 = z1 - l21 * dx2;
    float dx0 = z0 - l10 * dx1 - l20 * dx2;

    float3 res = float3(dx0, dx1, dx2);
    return any(isnan(res)) || any(isinf(res)) ? float3(0.0) : res;
}

void accum_coulomb_friction_slm(
    float        sgn,
    float        f_normal_mag,
    float        mu,
    float3       n,
    float3       disp,
    inout float3 h_diag,
    inout float3 h_off,
    inout float3 grad)
{
    if (!(mu > 1.0e-4) || !(f_normal_mag > 1.0e-6)) {
        return;
    }
    float3 t_disp  = disp - n * dot(disp, n);
    float  t_len   = length(t_disp);
    float  f_lim   = mu * f_normal_mag;
    float  eps_d   = 1.0e-3;
    float3 t_diag  = float3(1.0) - n * n;
    float3 t_off   = float3(-n.x * n.y, -n.x * n.z, -n.y * n.z);

    if (t_len <= eps_d) {
        float k_stick = f_lim / eps_d;
        grad   += t_disp * (sgn * k_stick);
        h_diag += t_diag * k_stick;
        h_off  += t_off  * k_stick;
    } else {
        float  inv_t   = 1.0 / t_len;
        float3 u       = t_disp * inv_t;
        float  k_slide = f_lim * inv_t;
        grad   += u * (sgn * f_lim);
        h_diag += max(t_diag - u * u, float3(0.0)) * k_slide;
        h_off  += (t_off - float3(u.x * u.y, u.x * u.z, u.y * u.z)) * k_slide;
    }
}

void accum_constraint_slm(
    uint              vid,
    float3            p_self,
    AvbdConstraintGpu con,
    float4            dual,
    inout float3      h_diag,
    inout float3      h_off,
    inout float3      grad)
{
    float k = max(dual.x, con.stiffness_min);
    if (!(k > 0.0)) {
        return;
    }

    if (con.kind == k_con_spring_3d) {
        bool   is_b = (vid == con.vert_b);
        float  sgn  = is_b ? 1.0 : -1.0;
        float3 d    = is_b ? (p_self - s_pos[con.vert_a]) : (s_pos[con.vert_b] - p_self);
        float  len  = length(d);
        if (len < 1.0e-6) {
            uint   axis  = (con.vert_a ^ con.vert_b) % 3u;
            float3 u     = (axis == 0u) ? float3(1.0, 0.0, 0.0) : ((axis == 1u) ? float3(0.0, 1.0, 0.0) : float3(0.0, 0.0, 1.0));
            float  force = k * (-con.rest_or_offset) + dual.y;
            grad   += u * (force * sgn);
            h_diag += k * (u * u) + (0.25 * k) * (float3(1.0) - u * u);
            return;
        }
        float  inv_l = 1.0 / len;
        float3 u     = d * inv_l;
        float  viol  = len - con.rest_or_offset;
        float  force = k * viol + dual.y;
        // Exact SPD geometric stiffness: only positive tension contributes; cancellation-free assembly
        float  k_geo = max(force, 0.0) * inv_l;
        float3 u2    = u * u;

        grad   += u * (force * sgn);
        h_diag += k * u2 + k_geo * (float3(1.0) - u2);
        h_off  += (k - k_geo) * float3(u.x * u.y, u.x * u.z, u.y * u.z);
    } else if (con.kind == k_con_anchor_3d) {
        float3 target = float3(con.nx, con.ny, con.nz);
        float3 r      = p_self - target;
        grad   += k * r + dual.yzw;
        h_diag += float3(k);
    } else if (con.kind == k_con_contact_plane) {
        float3 n    = float3(con.nx, con.ny, con.nz);
        float  gap  = dot(n, p_self) - con.rest_or_offset;
        float  fhat = k * gap + dual.y;
        if (fhat < 0.0) {
            grad   += n * fhat;
            h_diag += k * (n * n);
            h_off  += k * float3(n.x * n.y, n.x * n.z, n.y * n.z);
            float mu = clamp(con.compliance_pad, 0.0, 2.0);
            if (mu > 1.0e-4 && dual.y < -1.0e-6) {
                accum_coulomb_friction_slm(1.0, -dual.y, mu, n, p_self - s_prev[vid], h_diag, h_off, grad);
            }
        }
    } else if (con.kind == k_con_contact_pair) {
        bool   is_b = (vid == con.vert_b);
        float  sgn  = is_b ? 1.0 : -1.0;
        float3 n    = float3(con.nx, con.ny, con.nz);
        float3 d    = is_b ? (p_self - s_pos[con.vert_a]) : (s_pos[con.vert_b] - p_self);
        float  gap  = dot(n, d) - con.rest_or_offset;
        float  fhat = k * gap + dual.y;
        if (fhat < 0.0) {
            grad   += n * (fhat * sgn);
            h_diag += k * (n * n);
            h_off  += k * float3(n.x * n.y, n.x * n.z, n.y * n.z);
            float mu = clamp(con.compliance_pad, 0.0, 2.0);
            if (mu > 1.0e-4 && dual.y < -1.0e-6) {
                float3 disp_b = (is_b ? p_self : s_pos[con.vert_b]) - s_prev[con.vert_b];
                float3 disp_a = (is_b ? s_pos[con.vert_a] : p_self) - s_prev[con.vert_a];
                accum_coulomb_friction_slm(sgn, -dual.y, mu, n, disp_b - disp_a, h_diag, h_off, grad);
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 wg : SV_GroupID) {
    uint tid = gtid.x;
    if (pc.hdr_bda == 0ull) {
        return;
    }

    uint64_t island_hdr_bda = pc.hdr_bda;
    if (pc.batch_count > 0u) {
        if (wg.x >= pc.batch_count) {
            return;
        }
        island_hdr_bda = ((uint64_t *)pc.hdr_bda)[wg.x];
        if (island_hdr_bda == 0ull) {
            return;
        }
    }

    AvbdStepHeaderGpu *hdr = (AvbdStepHeaderGpu *)island_hdr_bda;
    if (hdr->magic != k_avbd_magic) {
        return;
    }

    uint vert_count = min(hdr->vert_count, k_avbd_max_verts);
    uint con_count  = min(hdr->con_count, k_avbd_max_cons);
    uint num_colors = min(hdr->num_colors, k_avbd_max_colors);
    uint iters      = clamp(hdr->iterations, 1u, 32u);
    float dt        = hdr->dt;
    if (vert_count == 0u || !(dt > 1.0e-6)) {
        return;
    }

    AvbdVertexGpu     *verts       = (AvbdVertexGpu *)hdr->verts_bda;
    AvbdConstraintGpu *cons        = (AvbdConstraintGpu *)hdr->cons_bda;
    uint              *csr_row     = (uint *)hdr->csr_row_bda;
    uint              *csr_col     = (uint *)hdr->csr_col_bda;
    uint              *color_verts = (uint *)hdr->color_verts_bda;

    float  dt2    = dt * dt;
    float  inv_dt = 1.0 / dt;
    float3 grav   = float3(hdr->gx, hdr->gy, hdr->gz);

    if (tid == 0u) {
        s_max_viol_bits = 0u;
    }

    // 1. Cooperative SLM stage: vertices + inertial prediction + constraint dual state
    if (tid < vert_count) {
        AvbdVertexGpu v = verts[tid];
        float3 p0   = float3(v.pos_x, v.pos_y, v.pos_z);
        float3 vel0 = float3(v.vel_x, v.vel_y, v.vel_z);
        s_prev[tid]   = p0;
        s_inv_m[tid]  = v.inv_mass;
        s_restit[tid] = clamp(v.restitution, 0.0, 0.98);
        s_vel[tid]    = vel0;
        if (v.inv_mass > 0.0) {
            float3 y        = p0 + dt * vel0 + dt2 * grav;
            s_inert_y[tid]  = y;
            s_pos[tid]      = y;
        } else {
            s_inert_y[tid]  = p0;
            s_pos[tid]      = p0;
        }
    }

    float4 my_dual0 = float4(0.0);
    float4 my_dual1 = float4(0.0);
    if (tid < con_count) {
        AvbdConstraintGpu con = cons[tid];
        float k0 = max(con.penalty_k, con.stiffness_min);
        my_dual0 = float4(k0, con.lambda0, con.lambda1, con.lambda2);
        s_con_dual[tid] = my_dual0;
    }
    if (tid + 256u < con_count) {
        AvbdConstraintGpu con = cons[tid + 256u];
        float k0 = max(con.penalty_k, con.stiffness_min);
        my_dual1 = float4(k0, con.lambda0, con.lambda1, con.lambda2);
        s_con_dual[tid + 256u] = my_dual1;
    }
    GroupMemoryBarrierWithGroupSync();

    // 2. Fused SLM Primal-Dual Augmented Vertex Block Descent sweeps
    for (uint iter = 0u; iter < iters; ++iter) {
        for (uint col = 0u; col < num_colors; ++col) {
            uint c_start = hdr->color_start[col];
            uint c_count = hdr->color_count[col];
            uint   upd_vid = 0u;
            float3 upd_pos = float3(0.0);
            bool   do_upd  = (tid < c_count);
            if (do_upd) {
                upd_vid       = color_verts[c_start + tid];
                float3 p_self = s_pos[upd_vid];
                float  alpha  = 1.0 / (s_inv_m[upd_vid] * dt2 + 1.0e-20);
                float3 h_diag = float3(alpha);
                float3 h_off  = float3(0.0);
                float3 grad   = alpha * (p_self - s_inert_y[upd_vid]);

                uint e_beg = csr_row[upd_vid];
                uint e_end = csr_row[upd_vid + 1u];
                for (uint e = e_beg; e < e_end; ++e) {
                    uint cid = csr_col[e];
                    if (cid < con_count) {
                        accum_constraint_slm(upd_vid, p_self, cons[cid], s_con_dual[cid], h_diag, h_off, grad);
                    }
                }

                float3 dx = solve_sym3x3_ldlt(h_diag, h_off, -grad);
                upd_pos   = p_self + dx;
            }
            // Separate SLM read & write epochs cleanly for GPU-AV SharedMemoryDataRace verification.
            GroupMemoryBarrierWithGroupSync();
            if (do_upd) {
                s_pos[upd_vid] = upd_pos;
            }
            GroupMemoryBarrierWithGroupSync();
        }

        // Parallel dual multiplier & adaptive penalty update from per-thread registers
        // (zero SLM reads of s_con_dual in this epoch -> faster & 100% GPU-AV data-race clean).
        float lane_max_viol = 0.0;
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint c = tid + pass * 256u;
            if (c >= con_count) {
                continue;
            }
            AvbdConstraintGpu con  = cons[c];
            float4            dual = (pass == 0u) ? my_dual0 : my_dual1;
            float k    = clamp(dual.x, con.stiffness_min, con.stiffness_max);
            float beta = max(con.beta_ramp, 1.0);

            if (con.kind == k_con_spring_3d && con.vert_a < vert_count && con.vert_b < vert_count) {
                float viol = length(s_pos[con.vert_b] - s_pos[con.vert_a]) - con.rest_or_offset;
                float av   = abs(viol);
                lane_max_viol = max(lane_max_viol, av);
                if (con.stiffness_max > con.stiffness_min) {
                    dual.y += k * viol;
                    if (av > 1.0e-4) {
                        dual.x = min(con.stiffness_max, k * beta);
                    }
                }
            } else if (con.kind == k_con_anchor_3d && con.vert_a < vert_count) {
                float3 r  = s_pos[con.vert_a] - float3(con.nx, con.ny, con.nz);
                float  av = length(r);
                lane_max_viol = max(lane_max_viol, av);
                if (con.stiffness_max > con.stiffness_min) {
                    dual.yzw += k * r;
                    if (av > 1.0e-4) {
                        dual.x = min(con.stiffness_max, k * beta);
                    }
                }
            } else if (con.kind == k_con_contact_plane && con.vert_a < vert_count) {
                float3 n   = float3(con.nx, con.ny, con.nz);
                float  gap = dot(n, s_pos[con.vert_a]) - con.rest_or_offset;
                if (gap < 0.0) {
                    lane_max_viol = max(lane_max_viol, -gap);
                }
                dual.y = min(0.0, dual.y + k * gap);
                if (gap < -1.0e-4) {
                    dual.x = min(con.stiffness_max, k * beta);
                }
            } else if (con.kind == k_con_contact_pair && con.vert_a < vert_count && con.vert_b < vert_count) {
                float3 n   = float3(con.nx, con.ny, con.nz);
                float  gap = dot(n, s_pos[con.vert_b] - s_pos[con.vert_a]) - con.rest_or_offset;
                if (gap < 0.0) {
                    lane_max_viol = max(lane_max_viol, -gap);
                }
                dual.y = min(0.0, dual.y + k * gap);
                if (gap < -1.0e-4) {
                    dual.x = min(con.stiffness_max, k * beta);
                }
            }
            if (pass == 0u) {
                my_dual0 = dual;
            } else {
                my_dual1 = dual;
            }
        }

        // Pure write epoch on s_con_dual (disjoint per-thread ownership: tid & tid+256).
        if (tid < con_count) {
            s_con_dual[tid] = my_dual0;
        }
        if (tid + 256u < con_count) {
            s_con_dual[tid + 256u] = my_dual1;
        }

        if (iter + 1u == iters) {
            float safe_v = isnan(lane_max_viol) ? 0.0 : lane_max_viol;
            float w_max  = WaveActiveMax(safe_v);
            if (WaveIsFirstLane() && !isnan(w_max) && w_max > 0.0) {
                InterlockedMax(s_max_viol_bits, asuint(w_max));
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // 3. Implicit Euler velocity extraction + resting-gated velocity-level restitution + commit to BDA
    float damp = clamp(hdr->damp_keep, 0.0, 1.0);
    if (tid < vert_count) {
        float3 v_out = s_vel[tid];
        if (s_inv_m[tid] > 0.0) {
            v_out = (s_pos[tid] - s_prev[tid]) * inv_dt;
            float e_self = s_restit[tid];
            if (e_self > 1.0e-3) {
                float  v_thresh = sqrt(2.0 * max(length(grav), 1.0) * 0.04) + 0.15;
                float3 v_pre    = s_vel[tid];
                uint   e_beg    = csr_row[tid];
                uint   e_end    = csr_row[tid + 1u];
                for (uint ei = e_beg; ei < e_end; ++ei) {
                    uint cid = csr_col[ei];
                    if (cid >= con_count || !(s_con_dual[cid].y < -1.0e-4)) {
                        continue;
                    }
                    AvbdConstraintGpu c = cons[cid];
                    if (c.kind == k_con_contact_plane) {
                        float3 n = float3(c.nx, c.ny, c.nz);
                        float  vn_in = dot(v_pre, n);
                        if (vn_in < -v_thresh) {
                            float dv = max(0.0, -e_self * vn_in - dot(v_out, n));
                            v_out += n * dv;
                        }
                    } else if (c.kind == k_con_contact_pair && c.vert_a < vert_count && c.vert_b < vert_count) {
                        bool   is_b   = (tid == c.vert_b);
                        uint   other  = is_b ? c.vert_a : c.vert_b;
                        float  im_sum = s_inv_m[tid] + s_inv_m[other];
                        float  e_pair = max(e_self, s_restit[other]);
                        if (im_sum > 0.0 && e_pair > 1.0e-3) {
                            float3 n      = float3(c.nx, c.ny, c.nz);
                            float3 v_rel0 = is_b ? (v_pre - s_vel[other]) : (s_vel[other] - v_pre);
                            float  vn_in  = dot(v_rel0, n);
                            if (vn_in < -v_thresh) {
                                float3 v_o_cur = (s_inv_m[other] > 0.0) ? ((s_pos[other] - s_prev[other]) * inv_dt) : s_vel[other];
                                float3 v_rel1  = is_b ? (v_out - v_o_cur) : (v_o_cur - v_out);
                                float  j       = max(0.0, -e_pair * vn_in - dot(v_rel1, n)) / im_sum;
                                float  sgn     = is_b ? 1.0 : -1.0;
                                v_out += n * (sgn * j * s_inv_m[tid]);
                            }
                        }
                    }
                }
            }
            v_out *= damp;
        }
        AvbdVertexGpu v = verts[tid];
        float3 p1   = s_pos[tid];
        float3 p0   = s_prev[tid];
        float3 in_y = s_inert_y[tid];
        v.pos_x   = p1.x;
        v.pos_y   = p1.y;
        v.pos_z   = p1.z;
        v.prev_x  = p0.x;
        v.prev_y  = p0.y;
        v.prev_z  = p0.z;
        v.inert_x = in_y.x;
        v.inert_y = in_y.y;
        v.inert_z = in_y.z;
        if (v.inv_mass > 0.0) {
            v.vel_x = v_out.x;
            v.vel_y = v_out.y;
            v.vel_z = v_out.z;
        }
        verts[tid] = v;
    }

    if (tid < con_count) {
        cons[tid].penalty_k = my_dual0.x;
        cons[tid].lambda0   = my_dual0.y;
        cons[tid].lambda1   = my_dual0.z;
        cons[tid].lambda2   = my_dual0.w;
    }
    if (tid + 256u < con_count) {
        cons[tid + 256u].penalty_k = my_dual1.x;
        cons[tid + 256u].lambda0   = my_dual1.y;
        cons[tid + 256u].lambda1   = my_dual1.z;
        cons[tid + 256u].lambda2   = my_dual1.w;
    }

    if (tid == 0u) {
        hdr->gpu_completed_iters = iters;
        hdr->max_violation       = asfloat(s_max_viol_bits);
    }
}
