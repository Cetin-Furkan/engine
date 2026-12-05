#ifndef CINEMA_SANCTUARY_GEO_H
#define CINEMA_SANCTUARY_GEO_H

#include "cinema_sanctuary.h"
#include "gold/gold_gpu_driven.h"
#include <stdint.h>

enum : uint32_t {
    FLORA_MESH_GRASS     = 0u,
    FLORA_MESH_DAISY     = 1u,
    FLORA_MESH_ROSETTE   = 2u,
    FLORA_MESH_UMBEL     = 3u,
    FLORA_MESH_TULIP     = 4u,
    FLORA_MESH_LILY      = 5u,
    FLORA_MESH_LAVENDER  = 6u,
    FLORA_MESH_BLUEBELL  = 7u,
    FLORA_MESH_POPPY     = 8u,
    FLORA_MESH_FOXGLOVE  = 9u,
    FLORA_MESH_LOTUS     = 10u,
    FLORA_MESH_ORCHID    = 11u,
    FLORA_MESH_SUNFLOWER = 12u,
    FLORA_MESH_DANDELION = 13u,
    FLORA_MESH_COUNT     = 14u,
    FLORA_LOD_COUNT      = 2u,
    FLORA_BUCKET_COUNT   = FLORA_MESH_COUNT * FLORA_LOD_COUNT, // 28 GPU-driven indirect buckets
};

typedef struct FloraMeshRange {
    uint32_t lod_vert_offset[FLORA_LOD_COUNT];
    uint32_t lod_vert_count[FLORA_LOD_COUNT];
    uint32_t inst_offset;
    uint32_t inst_count;
} FloraMeshRange;

typedef struct SanctuaryGeometry {
    ArchVertex       *arch_verts;
    uint32_t          arch_vert_count;

    FloraVertex      *flora_verts;
    uint32_t          flora_vert_count;

    FloraInstance    *flora_insts;
    GoldCullInstance *flora_cull;
    uint32_t          flora_inst_count;
    FloraMeshRange    flora_ranges[FLORA_MESH_COUNT];
    GoldMeshLodBucket flora_buckets[FLORA_BUCKET_COUNT];

    WaterVertex      *water_verts;
    uint32_t          water_vert_count;

    MoteInstance     *mote_insts;
    uint32_t          mote_inst_count;
} SanctuaryGeometry;

[[nodiscard]] int  sanctuary_geo_build(SanctuaryGeometry *out);
void               sanctuary_geo_free(SanctuaryGeometry *geo);

#endif /* CINEMA_SANCTUARY_GEO_H */
