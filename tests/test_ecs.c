#include "ecs/ecs.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static int s_failures = 0;

#define CHECK(cond, msg)                                                            \
    do {                                                                            \
        if (!(cond)) {                                                              \
            fprintf(stderr, "  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
            s_failures++;                                                           \
        }                                                                           \
    } while (0)

static bool near_f(float a, float b, float eps) {
    return fabsf(a - b) <= eps;
}

static EcsWorld s_world;

static void test_generational_handles_and_soa_swap_remove(void) {
    ecs_world_init(&s_world);

    EcsEntity e0 = ecs_spawn(&s_world, "Root", ECS_KIND_CUBE, ECS_COMP_RENDER | ECS_COMP_PHYSICS, 0);
    EcsEntity e1 = ecs_spawn(&s_world, "Mid",  ECS_KIND_SOLID, ECS_COMP_RENDER, 1);
    EcsEntity e2 = ecs_spawn(&s_world, "Leaf", ECS_KIND_MESH,  ECS_COMP_RENDER, 2);

    CHECK(ecs_alive(&s_world, e0) && ecs_alive(&s_world, e1) && ecs_alive(&s_world, e2), "All spawned alive");
    CHECK(ecs_entity_count(&s_world) == 3u, "Dense count is 3");
    CHECK(strcmp(ecs_get_name(&s_world, e1), "Mid") == 0, "Name preserved");

    // Destroy middle entity -> triggers O(1) swap-remove of e2 into slot 1
    ecs_destroy(&s_world, e1);
    CHECK(!ecs_alive(&s_world, e1), "Destroyed handle rejected");
    CHECK(ecs_alive(&s_world, e2),  "Swapped tail entity still alive");
    CHECK(ecs_entity_count(&s_world) == 2u, "Dense count is 2");
    CHECK(ecs_get_user_slot(&s_world, e2) == 2, "Swapped entity user_slot intact");

    // Re-spawning reuses the freed sparse slot with a bumped generation
    EcsEntity e3 = ecs_spawn(&s_world, "Reused", ECS_KIND_SOLID, ECS_COMP_RENDER, 3);
    CHECK(e3 != e1, "Reused slot must have bumped generation");
    CHECK(!ecs_alive(&s_world, e1), "Old stale handle still rejected after reuse");
    CHECK(ecs_alive(&s_world, e3),  "New handle alive");

    // Bitmask query filters physics vs render
    EcsEntity phys_out[8];
    uint32_t np = ecs_query_mask(&s_world, ECS_COMP_PHYSICS, phys_out, 8u);
    CHECK(np == 1u && phys_out[0] == e0, "Bitmask query finds exact physics entity");
}

static void test_deep_hierarchy_and_dirty_caching(void) {
    ecs_world_reset(&s_world);

    EcsEntity r = ecs_spawn(&s_world, "Root", ECS_KIND_CUBE,  ECS_COMP_RENDER, 0);
    EcsEntity c = ecs_spawn(&s_world, "Mid",  ECS_KIND_SOLID, ECS_COMP_RENDER, 1);
    EcsEntity g = ecs_spawn(&s_world, "Tip",  ECS_KIND_SOLID, ECS_COMP_RENDER, 2);

    // Build 3-level chain: r -> c -> g
    CHECK(ecs_set_parent(&s_world, c, r, false), "Attach c to r");
    CHECK(ecs_set_parent(&s_world, g, c, false), "Attach g to c");
    // Cycle rejection: r cannot become child of g or itself
    CHECK(!ecs_set_parent(&s_world, r, g, false), "Reject ancestor-to-descendant cycle");
    CHECK(!ecs_set_parent(&s_world, r, r, false), "Reject self-parent cycle");

    // Root at (100, 0, 0) rotated +90 deg around Z, scaled 2x
    float qz90[4];
    ecs_quat_from_axis_angle((const float[3]){ 0.0f, 0.0f, 1.0f }, 1.57079632679f, qz90);
    ecs_set_local_trs(&s_world, r, (const float[3]){ 100.0f, 0.0f, 0.0f }, qz90,
                      (const float[3]){ 2.0f, 2.0f, 2.0f });
    // Mid at local (10, 0, 0) -> rotated +90Z & scaled 2x -> world (100, 20, 0)
    ecs_set_local_pos(&s_world, c, 10.0f, 0.0f, 0.0f);
    // Tip at local (0, 5, 0) -> rotated +90Z -> (-10, 0, 0) from Mid -> world (90, 20, 0)
    ecs_set_local_pos(&s_world, g, 0.0f, 5.0f, 0.0f);

    ecs_propagate_transforms(&s_world);
    CHECK(s_world.propagate_writes == 3u, "All 3 dirty transforms propagated");
    CHECK(ecs_get_depth(&s_world, r) == 0u && ecs_get_depth(&s_world, c) == 1u &&
          ecs_get_depth(&s_world, g) == 2u, "Depth buckets exact");

    EcsTrs trs_c = {0}, trs_g = {0};
    CHECK(ecs_get_world_trs(&s_world, c, &trs_c), "Get Mid world TRS");
    CHECK(ecs_get_world_trs(&s_world, g, &trs_g), "Get Tip world TRS");
    CHECK(near_f(trs_c.pos[0], 100.0f, 1e-3f) && near_f(trs_c.pos[1], 20.0f, 1e-3f) && near_f(trs_c.pos[2], 0.0f, 1e-3f),
          "Mid world pos exact");
    CHECK(near_f(trs_g.pos[0], 90.0f, 1e-3f) && near_f(trs_g.pos[1], 20.0f, 1e-3f) && near_f(trs_g.pos[2], 0.0f, 1e-3f),
          "Tip world pos exact");

    // Second propagation with nothing dirty must skip all work (0 writes)
    ecs_propagate_transforms(&s_world);
    CHECK(s_world.propagate_writes == 0u, "Clean hierarchy skips 100% of matrix math");

    // World-pose-preserving detach: detaching Tip from Mid must NOT change Tip's world position
    CHECK(ecs_set_parent(&s_world, g, ECS_NULL_ENTITY, true), "Detach Tip preserving world pose");
    ecs_propagate_transforms(&s_world);
    EcsTrs trs_g_after = {0};
    CHECK(ecs_get_world_trs(&s_world, g, &trs_g_after), "Get Tip world TRS after detach");
    CHECK(near_f(trs_g_after.pos[0], 90.0f, 1e-2f) && near_f(trs_g_after.pos[1], 20.0f, 1e-2f) &&
          near_f(trs_g_after.pos[2], 0.0f, 1e-2f), "Keep-world-pose detach prevents teleport");
    CHECK(near_f(trs_g_after.scale[0], 2.0f, 1e-2f), "Keep-world-pose preserves inherited scale");
}

static void test_nonuniform_cofactor_normals_and_world_setter(void) {
    ecs_world_reset(&s_world);

    EcsEntity p = ecs_spawn(&s_world, "Parent", ECS_KIND_CUBE,  ECS_COMP_RENDER, 0);
    EcsEntity c = ecs_spawn(&s_world, "Child",  ECS_KIND_SOLID, ECS_COMP_RENDER, 1);
    ecs_set_local_trs(&s_world, p, (const float[3]){ 50.0f, -20.0f, 30.0f },
                      (const float[4]){ 0.0f, 0.0f, 0.0f, 1.0f },
                      (const float[3]){ 2.0f, 0.5f, 1.0f });
    ecs_set_local_bounds(&s_world, p, (const float[3]){ 10.0f, 10.0f, 10.0f }, 17.32f);
    CHECK(ecs_set_parent(&s_world, c, p, false), "Parent child");
    ecs_propagate_transforms(&s_world);

    // Check cofactor normal matrix preserves perpendicularity to transformed tangent
    // Tangent along (1, 1, 0) scaled by (2, 0.5, 1) -> world tangent (2, 0.5, 0)
    // Original normal (-1, 1, 0) -> transformed by cofactor must be orthogonal to (2, 0.5, 0)!
    uint32_t pd = ecs_dense_index(&s_world, p);
    const float *nm = s_world.world_nrm[pd];
    float wn[3] = {
        nm[0] * (-1.0f) + nm[1] * 1.0f,
        nm[3] * (-1.0f) + nm[4] * 1.0f,
        nm[6] * (-1.0f) + nm[7] * 1.0f,
    };
    float dot_tn = wn[0] * 2.0f + wn[1] * 0.5f;
    CHECK(near_f(dot_tn, 0.0f, 1e-4f), "Cofactor normal matrix stays orthogonal under non-uniform scale");

    // Arvo AABB check: half-ext (10,10,10) scaled by (2, 0.5, 1) -> (20, 5, 10)
    EcsAabb aabb = {0};
    CHECK(ecs_get_world_aabb(&s_world, p, &aabb), "Get AABB");
    CHECK(near_f(aabb.max_v[0] - aabb.min_v[0], 40.0f, 1e-3f) &&
          near_f(aabb.max_v[1] - aabb.min_v[1], 10.0f, 1e-3f) &&
          near_f(aabb.max_v[2] - aabb.min_v[2], 20.0f, 1e-3f), "Arvo AABB extents exact");

    // World-space setter on nested child converts cleanly through inv(M_parent)
    ecs_set_world_pos(&s_world, c, 70.0f, -15.0f, 40.0f);
    ecs_propagate_transforms(&s_world);
    EcsTrs c_world = {0};
    CHECK(ecs_get_world_trs(&s_world, c, &c_world), "Child world TRS");
    CHECK(near_f(c_world.pos[0], 70.0f, 1e-3f) && near_f(c_world.pos[1], -15.0f, 1e-3f) &&
          near_f(c_world.pos[2], 40.0f, 1e-3f), "World pos setter accurate on non-uniformly scaled child");
}

static void test_mirrored_small_scale_bounds_and_live_depth(void) {
    ecs_world_reset(&s_world);

    // 1. Mirrored negative scale and sub-0.05 glTF scale preserved without clamping
    EcsEntity mir = ecs_spawn(&s_world, "Mirrored", ECS_KIND_MESH, ECS_COMP_RENDER, 0);
    ecs_set_local_trs(&s_world, mir,
                      (const float[3]){ 1.0f, 2.0f, 3.0f },
                      (const float[4]){ 0.0f, 0.0f, 0.0f, 1.0f },
                      (const float[3]){ -1.0f, 0.01f, 0.002f });
    ecs_propagate_transforms(&s_world);

    EcsTrs m_local = {0}, m_world = {0};
    CHECK(ecs_get_local_trs(&s_world, mir, &m_local), "Get mirrored local TRS");
    CHECK(ecs_get_world_trs(&s_world, mir, &m_world), "Get mirrored world TRS");
    CHECK(near_f(m_local.scale[0], -1.0f, 1e-5f) &&
          near_f(m_local.scale[1],  0.01f, 1e-5f) &&
          near_f(m_local.scale[2],  0.002f, 1e-6f),
          "Negative and sub-0.05 local scales preserved exactly");
    CHECK(m_world.scale[0] < -0.99f && near_f(m_world.scale[1], 0.01f, 1e-5f),
          "Mirrored world scale keeps negative handedness");

    // 2. Small uniform scale (1e-4 -> det = 1e-12) still inverts cleanly via double precision
    EcsEntity tiny_p = ecs_spawn(&s_world, "TinyParent", ECS_KIND_EMPTY, ECS_COMP_RENDER, 1);
    EcsEntity tiny_c = ecs_spawn(&s_world, "TinyChild",  ECS_KIND_MESH,  ECS_COMP_RENDER, 2);
    ecs_set_local_scale(&s_world, tiny_p, 1.0e-4f, 1.0e-4f, 1.0e-4f);
    CHECK(ecs_set_parent(&s_world, tiny_c, tiny_p, false), "Attach tiny child");
    ecs_propagate_transforms(&s_world);
    ecs_set_world_pos(&s_world, tiny_c, 0.02f, -0.03f, 0.04f);
    ecs_propagate_transforms(&s_world);
    EcsTrs tiny_w = {0};
    CHECK(ecs_get_world_trs(&s_world, tiny_c, &tiny_w), "Get tiny child world TRS");
    CHECK(near_f(tiny_w.pos[0], 0.02f, 1e-4f) &&
          near_f(tiny_w.pos[1], -0.03f, 1e-4f) &&
          near_f(tiny_w.pos[2], 0.04f, 1e-4f),
          "Double-precision matrix inversion accurate at 1e-4 scale (det=1e-12)");

    // 3. Off-center sub-meter local AABB box preserves exact center & sub-meter extents
    EcsEntity prop = ecs_spawn(&s_world, "SmallProp", ECS_KIND_MESH, ECS_COMP_RENDER, 3);
    ecs_set_local_pos(&s_world, prop, 5.0f, 0.0f, 0.0f);
    ecs_set_local_bounds_box(&s_world, prop,
                             (const float[3]){ 0.2f, 0.0f, 0.1f },
                             (const float[3]){ 0.6f, 0.4f, 0.5f });
    ecs_propagate_transforms(&s_world);
    EcsAabb paabb = {0};
    EcsSphere psph = {0};
    CHECK(ecs_get_world_aabb(&s_world, prop, &paabb), "Get off-center sub-meter AABB");
    CHECK(ecs_get_world_sphere(&s_world, prop, &psph), "Get off-center sub-meter sphere");
    CHECK(near_f(paabb.min_v[0], 5.2f, 1e-4f) && near_f(paabb.max_v[0], 5.6f, 1e-4f) &&
          near_f(paabb.min_v[1], 0.0f, 1e-4f) && near_f(paabb.max_v[1], 0.4f, 1e-4f) &&
          near_f(paabb.min_v[2], 0.1f, 1e-4f) && near_f(paabb.max_v[2], 0.5f, 1e-4f),
          "Off-center sub-meter AABB exact without 1.0m clamping");
    CHECK(near_f(psph.center[0], 5.4f, 1e-4f) && near_f(psph.center[1], 0.2f, 1e-4f) &&
          near_f(psph.center[2], 0.3f, 1e-4f) && psph.radius < 0.4f,
          "Bounding sphere centered on local_center with sub-meter radius");

    // 4. Live depth & subtree height guard enforced even while topo_dirty is true
    ecs_world_reset(&s_world);
    EcsEntity chain[ECS_MAX_DEPTH];
    for (uint32_t i = 0u; i < ECS_MAX_DEPTH; ++i) {
        chain[i] = ecs_spawn(&s_world, "Link", ECS_KIND_EMPTY, ECS_COMP_RENDER, (int32_t)i);
    }
    // Build 13-node chain [0..12] (depths 0..12) WITHOUT calling ecs_propagate_transforms!
    for (uint32_t i = 1u; i < 13u; ++i) {
        CHECK(ecs_set_parent(&s_world, chain[i], chain[i - 1u], false), "Build unpropagated chain");
    }
    CHECK(ecs_get_depth(&s_world, chain[12]) == 12u, "Live ecs_get_depth accurate while topo_dirty");

    // Build separate 4-node subtree [13->14->15] (height = 2) and try attaching at depth 13 -> max depth 16!
    EcsEntity extra = ecs_spawn(&s_world, "ExtraLeaf", ECS_KIND_EMPTY, ECS_COMP_RENDER, 99);
    CHECK(ecs_set_parent(&s_world, chain[14], chain[13], false), "Subtree link 1");
    CHECK(ecs_set_parent(&s_world, chain[15], chain[14], false), "Subtree link 2");
    CHECK(ecs_set_parent(&s_world, extra,     chain[15], false), "Subtree link 3 (height=3)");
    // Attaching height-3 subtree under depth-12 node would place `extra` at depth 12+1+3 = 16 >= ECS_MAX_DEPTH!
    CHECK(!ecs_set_parent(&s_world, chain[13], chain[12], false),
          "Reject unpropagated subtree attachment exceeding ECS_MAX_DEPTH");
    // Attaching under depth-11 node places `extra` at depth 11+1+3 = 15 < ECS_MAX_DEPTH -> allowed!
    CHECK(ecs_set_parent(&s_world, chain[13], chain[11], false),
          "Accept unpropagated subtree fitting within ECS_MAX_DEPTH");
}

static void test_renderable_soa_dirty_list_and_swap_remove(void) {
    ecs_world_reset(&s_world);

    EcsEntity e0 = ecs_spawn(&s_world, "Floor",  ECS_KIND_PROP,  ECS_COMP_NONE, 0);
    EcsEntity e1 = ecs_spawn(&s_world, "Column", ECS_KIND_PROP,  ECS_COMP_NONE, 1);
    EcsEntity e2 = ecs_spawn(&s_world, "Hero",   ECS_KIND_ACTOR, ECS_COMP_NONE, 2);

    // Default spawned entity has ECS_INVALID_MESH
    EcsRenderable r0 = {0};
    CHECK(ecs_get_renderable(&s_world, e0, &r0) && r0.mesh_id == ECS_INVALID_MESH && r0.visible,
          "Fresh entity defaults to invalid mesh and visible=true");

    ecs_set_renderable(&s_world, e0, 10u, 1u, 0x08u);
    ecs_set_renderable(&s_world, e1, 11u, 2u, 0x08u);
    ecs_set_renderable(&s_world, e2, 12u, 3u, 0x48u);
    ecs_set_render_skin_deform(&s_world, e2, 2u, 1u);
    ecs_set_visible(&s_world, e1, false);
    CHECK(ecs_set_parent(&s_world, e2, e1, false), "Parent Hero to Column");

    // First propagation marks all 3 dirty in topological order
    ecs_propagate_transforms(&s_world);
    CHECK(ecs_dirty_count(&s_world) == 3u, "All 3 newly spawned entities reported in dirty_list");
    const EcsEntity *dirty = ecs_dirty_entities(&s_world);
    CHECK(dirty != nullptr, "dirty_entities non-null");

    // Clean pass reports 0 dirty entities while preserving gpu_dirty[] until GPU consumer clears it
    ecs_propagate_transforms(&s_world);
    CHECK(ecs_dirty_count(&s_world) == 0u, "Clean propagation reports 0 dirty entities");
    CHECK(s_world.gpu_dirty[ecs_dense_index(&s_world, e2)] == 1u,
          "gpu_dirty stays latched across redundant propagate calls");

    // Moving parent cascades into dirty_list for parent + child only (not sibling e0)
    ecs_set_local_pos(&s_world, e1, 25.0f, 0.0f, 0.0f);
    ecs_propagate_transforms(&s_world);
    CHECK(ecs_dirty_count(&s_world) == 2u, "Only moved parent and child enter dirty_list");
    CHECK(dirty[0] == e1 && dirty[1] == e2, "dirty_list preserves topological parent->child order");

    // Destroy middle entity e1 -> O(1) swap-remove moves e2 into dense slot 1, keeping all renderable fields intact!
    ecs_destroy(&s_world, e1);
    EcsRenderable r2 = {0};
    CHECK(ecs_get_renderable(&s_world, e2, &r2), "Read swapped tail entity renderable");
    CHECK(r2.mesh_id == 12u && r2.pbr_mat_id == 3u && r2.flags == 0x48u &&
          r2.deform_slot == 2u && r2.skin_slot == 1u && r2.visible,
          "Swap-remove preserves full renderable SoA + skin/deform slots");
    CHECK(s_world.gpu_full_resync, "Destroy flags gpu_full_resync");
}

int main(void) {
    test_generational_handles_and_soa_swap_remove();
    test_deep_hierarchy_and_dirty_caching();
    test_nonuniform_cofactor_normals_and_world_setter();
    test_mirrored_small_scale_bounds_and_live_depth();
    test_renderable_soa_dirty_list_and_swap_remove();

    if (s_failures != 0) {
        fprintf(stderr, "[test_ecs] %d check(s) failed!\n", s_failures);
        return 1;
    }
    printf("test_ecs: all checks passed\n");
    return 0;
}
