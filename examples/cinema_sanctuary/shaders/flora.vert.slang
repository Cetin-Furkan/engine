#include "cinema_common.slang"

struct FloraPush {
    uint64_t ubo_bda;
    uint64_t verts_bda;
    uint64_t insts_bda;
    uint64_t vis_ids_bda; // GPU-compacted visible instance IDs (Phase 1 or Phase 2)
};
[[vk::push_constant]] FloraPush pc;

struct VsOut {
    float4 pos        : SV_Position;
    [[vk::location(0)]] float3 world_pos  : TEXCOORD0;
    [[vk::location(1)]] float3 world_nrm  : TEXCOORD1;
    [[vk::location(2)]] float4 petal_spec : TEXCOORD2; // rgb=petal color, w=species
    [[vk::location(3)]] float4 stem_part  : TEXCOORD3; // rgb=stem color, w=part_id
    [[vk::location(4)]] float4 uv_ao_sss  : TEXCOORD4; // xy=uv, z=combined AO, w=translucency
};

[shader("vertex")]
VsOut main(uint vid : SV_VulkanVertexID, uint iid : SV_VulkanInstanceID) {
    CinemaFrameUbo *ubo    = (CinemaFrameUbo *)pc.ubo_bda;
    FloraVertex    *v      = &((FloraVertex   *)pc.verts_bda)[vid];
    uint           inst_id = ((uint           *)pc.vis_ids_bda)[iid];
    FloraInstance  *inst   = &((FloraInstance *)pc.insts_bda)[inst_id];

    float4 ps   = inst->pos_scale;
    float4 rl   = inst->rot_lean;
    float4 pf   = v->pos_flex;
    float4 np   = v->nrm_part;
    float4 uao  = v->uv_ao;
    float4 sm   = inst->stem_misc;

    float t     = ubo->cam_pos_time.w;
    float scale = ps.w;
    float yaw   = rl.x;
    float lean  = rl.y;
    float h_str = rl.z;
    float phase = rl.w;
    float flex  = pf.w;

    // Local stretched position
    float3 lp = pf.xyz;
    lp.y *= h_str;
    lp   *= scale;

    // Organic pitch lean (tilting flowers gently toward the central mossy aisle & light)
    float sl, cl;
    sincos(lean * flex, sl, cl);
    float3 p_lean = float3(lp.x, lp.y * cl - lp.z * sl, lp.y * sl + lp.z * cl);
    float3 n_lean = float3(np.x, np.y * cl - np.z * sl, np.y * sl + np.z * cl);

    // Yaw around Y
    float sy, cy;
    sincos(yaw, sy, cy);
    float3 p_rot = float3(p_lean.x * cy - p_lean.z * sy, p_lean.y, p_lean.x * sy + p_lean.z * cy);
    float3 n_rot = normalize(float3(n_lean.x * cy - n_lean.z * sy, n_lean.y, n_lean.x * sy + n_lean.z * cy));

    // Gentle underwater current sway (smooth, slow, hypnotic drift!)
    float3 wp_base = ps.xyz;
    float  wave_p  = t * 1.15 + wp_base.x * 1.35 + wp_base.z * 0.95 + phase;
    float  sway_x  = sin(wave_p) * 0.042 + cos(wave_p * 1.73 + phase) * 0.016;
    float  sway_z  = cos(wave_p * 0.84 - phase) * 0.028;
    float  flex2   = flex * flex;
    float3 wp      = wp_base + p_rot + float3(sway_x, -abs(sway_x) * 0.25, sway_z) * (flex2 * scale * h_str);

    VsOut o;
    o.pos        = mul_rm_ptr(&ubo->view_proj[0], float4(wp, 1.0));
    o.world_pos  = wp;
    o.world_nrm  = n_rot;
    o.petal_spec = inst->petal_rgb;
    o.stem_part  = float4(sm.rgb, np.w);
    o.uv_ao_sss  = float4(uao.xy, uao.z * sm.w, uao.w);
    return o;
}
