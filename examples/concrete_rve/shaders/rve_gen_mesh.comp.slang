#include "rve_common.slang"

[[vk::push_constant]] RveMeshGenPush pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint tri_global  = gid.x;
    uint total_slots = pc.grain_count * RVE_COARSE_TRIS;
    if (tri_global >= total_slots) {
        return;
    }

    uint shape_idx = tri_global / RVE_COARSE_TRIS;
    uint tri_local = tri_global - shape_idx * RVE_COARSE_TRIS;

    RveGranShapeSpecGpu *sp = &((RveGranShapeSpecGpu *)pc.specs_bda)[shape_idx];
    RveGranRecipeGpu    *rc = &((RveGranRecipeGpu    *)pc.recipes_bda)[shape_idx];

    uint subdiv   = (sp->is_sand != 0u) ? RVE_SAND_SUBDIV : RVE_COARSE_SUBDIV;
    uint max_tris = 20u * subdiv * subdiv;
    if (tri_local >= max_tris) {
        RveGranMeshVertGpu *verts = (RveGranMeshVertGpu *)pc.verts_bda;
        uint vbase = shape_idx * RVE_MAX_VERTS_PER_SHAPE + tri_local * 3u;
        [loop]
        for (uint out_i = 0u; out_i < 3u; ++out_i) {
            verts[vbase + out_i].pos_edge = float4(0.0);
            verts[vbase + out_i].nrm_ao   = float4(0.0, 1.0, 0.0, 1.0);
        }
        return;
    }

    uint tpf      = subdiv * subdiv;
    uint face_idx = tri_local / tpf;
    uint f_tri    = tri_local - face_idx * tpf;

    uint row = uint(floor(sqrt(float(f_tri))));
    if ((row + 1u) * (row + 1u) <= f_tri) row++;
    if (row * row > f_tri) row--;
    uint col = f_tri - row * row;

    uint r0, c0, r1, c1, r2, c2;
    if ((col & 1u) == 0u) {
        uint j = col >> 1u;
        r0 = row;      c0 = j;
        r1 = row + 1u; c1 = j;
        r2 = row + 1u; c2 = j + 1u;
    } else {
        uint j = col >> 1u;
        r0 = row;      c0 = j;
        r1 = row + 1u; c1 = j + 1u;
        r2 = row;      c2 = j + 1u;
    }

    float3 u_tri[3];
    u_tri[0] = ico_subdiv_dir(face_idx, subdiv, r0, c0);
    u_tri[1] = ico_subdiv_dir(face_idx, subdiv, r1, c1);
    u_tri[2] = ico_subdiv_dir(face_idx, subdiv, r2, c2);
    float3 uc = normalize(u_tri[0] + u_tri[1] + u_tri[2]);

    float3 probe_u[12];
    const float eps = 0.008;
    [loop]
    for (uint i = 0u; i < 3u; ++i) {
        probe_u[i] = u_tri[i];
        float3 u_in  = normalize(lerp(u_tri[i], uc, 0.10));
        float3 ref_v = (abs(u_in.y) < 0.9) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        float3 t1    = normalize(cross(ref_v, u_in));
        float3 t2    = normalize(cross(u_in, t1));
        probe_u[3u + i * 3u + 0u] = u_in;
        probe_u[3u + i * 3u + 1u] = normalize(u_in + t1 * eps);
        probe_u[3u + i * 3u + 2u] = normalize(u_in + t2 * eps);
    }

    RveGranSurfacePt corners[3];
    float3           grad_p[9];
    [loop]
    for (uint k = 0u; k < 12u; ++k) {
        RveGranSurfacePt ev = eval_gran_surface_raw(sp, rc, probe_u[k]);
        if (k < 3u) {
            corners[k] = ev;
        } else {
            grad_p[k - 3u] = ev.pos_raw;
        }
    }

    float  norm_s = max(rc->norm_info.x, 0.05);
    float3 p0     = corners[0].pos_raw * norm_s;
    float3 p1     = corners[1].pos_raw * norm_s;
    float3 p2     = corners[2].pos_raw * norm_s;

    float3 n_face = cross(p1 - p0, p2 - p0);
    float  nf_len = length(n_face);
    n_face = (nf_len > 1.0e-8) ? (n_face / nf_len) : uc;

    uint idx_map[3] = { 0u, 1u, 2u };
    if (dot(n_face, uc) < 0.0) {
        idx_map[1] = 2u;
        idx_map[2] = 1u;
        n_face = -n_face;
    }

    float cos_crease = sp->shape_params.w;
    RveGranMeshVertGpu *verts = (RveGranMeshVertGpu *)pc.verts_bda;
    uint vbase = shape_idx * RVE_MAX_VERTS_PER_SHAPE + tri_local * 3u;

    [loop]
    for (uint out_i = 0u; out_i < 3u; ++out_i) {
        uint src    = idx_map[out_i];
        float3 pc_g = grad_p[src * 3u + 0u];
        float3 pa_g = grad_p[src * 3u + 1u];
        float3 pb_g = grad_p[src * 3u + 2u];
        float3 ng   = cross(pa_g - pc_g, pb_g - pc_g);
        float  gl   = length(ng);
        float3 nv   = n_face;
        if (gl > 1.0e-7) {
            ng /= gl;
            if (dot(ng, n_face) < 0.0) ng = -ng;
            float sw = smoothstep(cos_crease, min(cos_crease + 0.14, 0.999), dot(ng, n_face));
            nv = normalize(lerp(n_face, ng, sw));
        }

        verts[vbase + out_i].pos_edge = float4(corners[src].pos_raw * norm_s, corners[src].edge_wear);
        verts[vbase + out_i].nrm_ao   = float4(nv,                            corners[src].cavity_ao);
    }
}
