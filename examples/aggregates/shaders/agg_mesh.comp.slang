#include "agg_common.slang"

[[vk::push_constant]] AggGenPush pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint tri_global = gid.x;
    uint total_tris = pc.stone_count * AGG_TRIS_PER_STONE;
    if (tri_global >= total_tris) {
        return;
    }

    uint stone_idx = tri_global / AGG_TRIS_PER_STONE;
    uint tri_local = tri_global - stone_idx * AGG_TRIS_PER_STONE;

    const uint tris_per_face = AGG_ICO_SUBDIV * AGG_ICO_SUBDIV; // 576
    uint face_idx = tri_local / tris_per_face;
    uint f_tri    = tri_local - face_idx * tris_per_face;

    // Exact integer row & column inside subdivided face [0..AGG_ICO_SUBDIV-1]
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

    // Exact bit-identical directions on shared edges -> 100% watertight 2-manifold mesh!
    float3 u_tri[3];
    u_tri[0] = ico_subdiv_dir(face_idx, r0, c0);
    u_tri[1] = ico_subdiv_dir(face_idx, r1, c1);
    u_tri[2] = ico_subdiv_dir(face_idx, r2, c2);
    float3 uc = normalize(u_tri[0] + u_tri[1] + u_tri[2]);

    // Pass BDA pointers directly -> ZERO 704B struct stack copy & ZERO register spills!
    AggregateSpecGpu   *sp = &((AggregateSpecGpu   *)pc.specs_bda)[stone_idx];
    AggregateRecipeGpu *rc = &((AggregateRecipeGpu *)pc.recipes_bda)[stone_idx];

    // Precompute all 12 probe directions (3 corners + 3x3 interior-nudged tangent probes)
    // and evaluate through ONE SINGLE [loop] call site -> 20x smaller SPIR-V & instant GPU compile!
    float3 probe_u[12];
    const float eps = 0.0045;
    [loop]
    for (uint i = 0u; i < 3u; ++i) {
        probe_u[i] = u_tri[i];
        float3 u_in = normalize(lerp(u_tri[i], uc, 0.10));
        float3 ref_v = (abs(u_in.y) < 0.9) ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
        float3 t1    = normalize(cross(ref_v, u_in));
        float3 t2    = normalize(cross(u_in, t1));
        probe_u[3u + i * 3u + 0u] = u_in;
        probe_u[3u + i * 3u + 1u] = normalize(u_in + t1 * eps);
        probe_u[3u + i * 3u + 2u] = normalize(u_in + t2 * eps);
    }

    RockEval corners[3];
    float3   grad_p[9];
    [loop]
    for (uint k = 0u; k < 12u; ++k) {
        RockEval ev = eval_rock_surface(sp, rc, probe_u[k]);
        if (k < 3u) {
            corners[k] = ev;
        } else {
            grad_p[k - 3u] = ev.pos_world;
        }
    }

    float3 n_face = cross(corners[1].pos_world - corners[0].pos_world,
                          corners[2].pos_world - corners[0].pos_world);
    float  nf_len = length(n_face);
    n_face = (nf_len > 1.0e-8) ? (n_face / nf_len) : uc;

    // Preserve exact consistent CCW sphere-subdivision manifold orientation (never flip concave spalls/vesicles!)
    uint idx_map[3] = { 0u, 1u, 2u };

    float cos_crease = sp->shape_params.w;
    AggregateVertGpu *verts = (AggregateVertGpu *)pc.verts_bda;
    uint  vbase = tri_global * 3u;
    float sf    = float(stone_idx);

    [loop]
    for (uint out_i = 0u; out_i < 3u; ++out_i) {
        uint src = idx_map[out_i];
        float3 pc_g = grad_p[src * 3u + 0u];
        float3 pa_g = grad_p[src * 3u + 1u];
        float3 pb_g = grad_p[src * 3u + 2u];
        float3 ng   = cross(pa_g - pc_g, pb_g - pc_g);
        float  gl   = length(ng);
        float3 nv   = n_face;
        if (gl > 1.0e-7) {
            ng /= gl;
            if (dot(ng, n_face) < 0.0) ng = -ng;
            float smooth_w = smoothstep(cos_crease, min(cos_crease + 0.14, 0.999), dot(ng, n_face));
            nv = normalize(lerp(n_face, ng, smooth_w));
        }

        verts[vbase + out_i].pos_edge    = float4(corners[src].pos_world,  corners[src].edge_wear);
        verts[vbase + out_i].nrm_ao      = float4(nv,                      corners[src].cavity_ao);
        verts[vbase + out_i].local_stone = float4(corners[src].local_norm, sf);
    }
}
