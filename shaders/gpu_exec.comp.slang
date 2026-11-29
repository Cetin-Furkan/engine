// Autonomous GPU Instruction & Command Executor (Vulkan 1.4 TrueUMA BDA Ring)
// Executes queued 64-byte GpuExecInst packets directly on the GPU with ZERO CPU
// intervention, generating VkDispatchIndirectCommand / VkDrawIndirectCommand
// records, resetting BDA counters, and transferring solved GPU AVBD soft-body
// poses straight into SceneDeformSlot on the same frame.

static const uint GPU_OP_NOP                  = 0u;
static const uint GPU_OP_ZERO_U32_BDA         = 1u;
static const uint GPU_OP_BUILD_DISPATCH_1D    = 2u;
static const uint GPU_OP_BUILD_DRAW_INDIRECT  = 3u;
static const uint GPU_OP_AVBD_TO_SCENE_DEFORM = 4u;
static const uint GPU_OP_COPY_STRIDED_BDA     = 5u;
static const uint GPU_OP_TERRAIN_FILTER_BATCH = 6u;

static const uint GPU_EXEC_FLAG_NONZERO_ONLY   = 1u << 0;
static const uint GPU_EXEC_FLAG_RESET_SRC      = 1u << 1;
static const uint GPU_EXEC_FLAG_ZERO_AUX       = 1u << 2;
static const uint GPU_EXEC_FLAG_SCALE_VERTEX   = 1u << 3;
static const uint GPU_EXEC_FLAG_SET_NODE_COUNT = 1u << 4;

static const uint K_MAX_DEFORM_NODES = 24u;

struct GpuExecInst {
    uint     opcode;
    uint     flags;
    uint     count;
    uint     arg0;
    uint     arg1;
    uint     arg2;
    uint     arg3;
    uint     pad0;
    uint64_t src_bda;
    uint64_t dst_bda;
    uint64_t aux_bda;
    uint64_t param_bda;
};

struct GpuExecPush {
    uint64_t inst_bda;
    uint     inst_count;
    uint     flags;
};

[[vk::push_constant]]
ConstantBuffer<GpuExecPush> pc;

groupshared uint s_max_disp_bits;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint tid = gtid.x;
    uint idx = gid.x;
    if (idx >= pc.inst_count || pc.inst_bda == 0ull) {
        return;
    }

    GpuExecInst *insts = (GpuExecInst *)pc.inst_bda;
    GpuExecInst  inst  = insts[idx];

    switch (inst.opcode) {
    case GPU_OP_ZERO_U32_BDA: {
        if (inst.dst_bda == 0ull || inst.count == 0u) {
            return;
        }
        uint *dst = (uint *)inst.dst_bda;
        for (uint i = tid; i < inst.count; i += 64u) {
            dst[i] = 0u;
        }
        break;
    }

    case GPU_OP_BUILD_DISPATCH_1D: {
        if (tid != 0u || inst.dst_bda == 0ull) {
            return;
        }
        uint cnt = (inst.src_bda != 0ull) ? *((uint *)inst.src_bda) : inst.count;
        if (inst.arg3 > 0u && cnt > inst.arg3) {
            cnt = inst.arg3;
        }
        uint *dst = (uint *)inst.dst_bda;
        if ((inst.flags & GPU_EXEC_FLAG_NONZERO_ONLY) != 0u) {
            if (cnt > 0u) {
                dst[0] = inst.arg0;
                dst[1] = max(inst.arg1, 1u);
                dst[2] = max(inst.arg2, 1u);
            } else {
                dst[0] = 0u;
                dst[1] = 0u;
                dst[2] = 0u;
            }
        } else {
            uint wg = max(inst.arg0, 1u);
            uint gx = (cnt > 0u) ? ((cnt + wg - 1u) / wg) : 0u;
            if (gx > 0u) {
                dst[0] = gx;
                dst[1] = max(inst.arg1, 1u);
                dst[2] = max(inst.arg2, 1u);
            } else {
                dst[0] = 0u;
                dst[1] = 0u;
                dst[2] = 0u;
            }
        }
        if ((inst.flags & GPU_EXEC_FLAG_RESET_SRC) != 0u && inst.src_bda != 0ull) {
            *((uint *)inst.src_bda) = 0u;
        }
        if (inst.aux_bda != 0ull) {
            *((uint *)inst.aux_bda) = ((inst.flags & GPU_EXEC_FLAG_ZERO_AUX) != 0u) ? 0u : cnt;
        }
        break;
    }

    case GPU_OP_BUILD_DRAW_INDIRECT: {
        if (tid != 0u || inst.dst_bda == 0ull) {
            return;
        }
        uint cnt = (inst.src_bda != 0ull) ? *((uint *)inst.src_bda) : inst.count;
        if (inst.arg3 > 0u && cnt > inst.arg3) {
            cnt = inst.arg3;
        }
        uint *dst = (uint *)inst.dst_bda;
        if ((inst.flags & GPU_EXEC_FLAG_SCALE_VERTEX) != 0u) {
            dst[0] = cnt * max(inst.arg0, 1u);
            dst[1] = (cnt > 0u) ? 1u : 0u;
            dst[2] = inst.arg1;
            dst[3] = inst.arg2;
        } else {
            dst[0] = inst.arg0;
            dst[1] = cnt;
            dst[2] = inst.arg1;
            dst[3] = inst.arg2;
        }
        if ((inst.flags & GPU_EXEC_FLAG_RESET_SRC) != 0u && inst.src_bda != 0ull) {
            *((uint *)inst.src_bda) = 0u;
        }
        if (inst.aux_bda != 0ull && (inst.flags & GPU_EXEC_FLAG_ZERO_AUX) != 0u) {
            *((uint *)inst.aux_bda) = 0u;
        }
        break;
    }

    case GPU_OP_AVBD_TO_SCENE_DEFORM: {
        if (inst.src_bda == 0ull || inst.dst_bda == 0ull) {
            return;
        }
        if (tid == 0u) {
            s_max_disp_bits = 0u;
        }
        GroupMemoryBarrierWithGroupSync();

        uint n = inst.count;
        uint map_flags = 0u;
        float map_heat = 0.0f;
        float inv_m0 = 1.0f, inv_m1 = 0.0f, inv_m2 = 0.0f;
        float inv_m3 = 0.0f, inv_m4 = 1.0f, inv_m5 = 0.0f;
        float inv_m6 = 0.0f, inv_m7 = 0.0f, inv_m8 = 1.0f;

        if (inst.aux_bda != 0ull) {
            float *mf = (float *)inst.aux_bda;
            uint  *mu = (uint *)inst.aux_bda;
            inv_m0 = mf[0]; inv_m1 = mf[1]; inv_m2 = mf[2];
            inv_m3 = mf[3]; inv_m4 = mf[4]; inv_m5 = mf[5];
            inv_m6 = mf[6]; inv_m7 = mf[7]; inv_m8 = mf[8];
            if (n == 0u) {
                n = mu[9];
            }
            map_heat  = mf[10];
            map_flags = mu[11];
        }
        if (n > K_MAX_DEFORM_NODES) {
            n = K_MAX_DEFORM_NODES;
        }

        float local_len = 0.0f;
        if (tid < n) {
            uint v_idx = inst.arg0 + tid;
            float3 w_rest = float3(0.0f, 0.0f, 0.0f);
            bool have_rest = false;
            if (inst.aux_bda != 0ull) {
                uint  *mu = (uint *)inst.aux_bda;
                float *mf = (float *)inst.aux_bda;
                v_idx = mu[16u + tid];
                uint rb = 48u + tid * 4u;
                w_rest = float3(mf[rb + 0u], mf[rb + 1u], mf[rb + 2u]);
                have_rest = true;
            }

            // AvbdVertex is 64 bytes (16 floats): pos[0..2] at +0, prev_pos[0..2] at +8.
            float *avbd_f = (float *)(inst.src_bda + uint64_t(v_idx) * 64ull);
            float3 w_pos  = float3(avbd_f[0], avbd_f[1], avbd_f[2]);
            if (!have_rest) {
                w_rest = float3(avbd_f[8], avbd_f[9], avbd_f[10]);
            }
            float3 wd = w_pos - w_rest;
            float3 ld = float3(
                inv_m0 * wd.x + inv_m1 * wd.y + inv_m2 * wd.z,
                inv_m3 * wd.x + inv_m4 * wd.y + inv_m5 * wd.z,
                inv_m6 * wd.x + inv_m7 * wd.y + inv_m8 * wd.z
            );
            local_len = length(ld);

            // SceneDeformSlot: 16B header + 24 * 32B nodes (disp[0..2] at node + 16B = float[4..6]).
            float *slot_f = (float *)inst.dst_bda;
            uint   nb     = 4u + tid * 8u;
            slot_f[nb + 4u] = ld.x;
            slot_f[nb + 5u] = ld.y;
            slot_f[nb + 6u] = ld.z;
        }

        // Subgroup-accelerated non-negative float max across arbitrary wave widths (8/16/32/64).
        float w_max = WaveActiveMax(local_len);
        if (WaveIsFirstLane()) {
            uint dummy;
            InterlockedMax(s_max_disp_bits, asuint(max(w_max, 0.0f)), dummy);
        }
        GroupMemoryBarrierWithGroupSync();

        if (tid == 0u) {
            uint  *slot_u = (uint *)inst.dst_bda;
            float *slot_f = (float *)inst.dst_bda;
            if ((inst.flags & GPU_EXEC_FLAG_SET_NODE_COUNT) != 0u) {
                slot_u[0] = n;
            }
            slot_f[1] = asfloat(s_max_disp_bits);
            if ((map_flags & 1u) != 0u) {
                slot_f[2] = map_heat;
            }
        }
        break;
    }

    case GPU_OP_COPY_STRIDED_BDA: {
        if (inst.src_bda == 0ull || inst.dst_bda == 0ull || inst.count == 0u || inst.arg0 == 0u) {
            return;
        }
        uint words      = inst.arg0;
        uint src_stride = (inst.arg1 >= words) ? inst.arg1 : words;
        uint dst_stride = (inst.arg2 >= words) ? inst.arg2 : words;
        uint *src       = (uint *)inst.src_bda;
        uint *dst       = (uint *)inst.dst_bda;
        uint total      = inst.count * words;
        for (uint e = tid; e < total; e += 64u) {
            uint rec = e / words;
            uint w   = e - rec * words;
            dst[rec * dst_stride + w] = src[rec * src_stride + w];
        }
        break;
    }

    case GPU_OP_TERRAIN_FILTER_BATCH: {
        if (tid != 0u || inst.dst_bda == 0ull) {
            return;
        }
        uint n = (inst.src_bda != 0ull) ? *((uint *)inst.src_bda) : inst.count;
        if (inst.arg2 > 0u && n > inst.arg2) {
            n = inst.arg2;
        }
        uint gx = (inst.arg0 > 0u) ? inst.arg0 : 16u;
        uint gy = (inst.arg1 > 0u) ? inst.arg1 : 16u;
        uint *dst = (uint *)inst.dst_bda;
        if (n > 0u) {
            dst[0] = gx;
            dst[1] = gy;
            dst[2] = n;
        } else {
            dst[0] = 0u;
            dst[1] = 0u;
            dst[2] = 0u;
        }
        if ((inst.flags & GPU_EXEC_FLAG_RESET_SRC) != 0u) {
            if (inst.aux_bda != 0ull) {
                *((uint *)inst.aux_bda) = 0u;
            } else if (inst.src_bda != 0ull) {
                *((uint *)inst.src_bda) = 0u;
            }
        }
        break;
    }

    default:
        break;
    }
}
