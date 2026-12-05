#include "pbf_common.slang"

[[vk::push_constant]] PbfComputePush pc;

// Copy offsets -> cursors (pass_type 0) or scatter particles into sorted grid slots (pass_type 1)
// We use total_cells bit 31 as mode flag to keep push-constant struct identical across all PBF kernels!

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_DispatchThreadID) {
    uint idx = gtid.x;
    uint mode = pc.total_cells >> 31u;
    uint ncells = pc.total_cells & 0x7FFFFFFFu;

    if (mode == 0u) {
        // Initialize atomic scatter cursors from Gold prefix-sum offsets
        if (idx < ncells) {
            uint *offs = (uint *)pc.cell_offsets_bda;
            uint *curs = (uint *)pc.cell_cursors_bda;
            curs[idx] = offs[idx];
        }
        return;
    }

    if (idx >= pc.count) {
        return;
    }
    PbfParticle *src  = (PbfParticle *)pc.particles_bda;
    PbfParticle *dst  = (PbfParticle *)pc.sorted_bda;
    uint        *curs = (uint *)pc.cell_cursors_bda;
    uint        *pcel = (uint *)pc.particle_cells_bda;

    uint ci = pcel[idx];
    uint dst_slot = 0u;
    InterlockedAdd(curs[ci], 1u, dst_slot);
    if (dst_slot < pc.count) {
        dst[dst_slot] = src[idx];
    }
}
