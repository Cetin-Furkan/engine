#include "vulkan/pipe.h"
#include "gold/gold_cpu.h"
#include <errno.h>
#include <fcntl.h>
#include <malloc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// Versioned, per-executable, build-fingerprinted, size-bounded pipeline cache:
// magic ('AGP2'), vendor, device, pipelineCacheUUID, exe_fingerprint, then blob.
// Any mismatch or oversized legacy file starts an empty cache and replaces disk state.

enum : uint32_t {
    k_pipe_magic           = 0x32504741u, // 'AGP2' little-endian
    k_pipe_cache_max_bytes = 8u * 1024u * 1024u,
    k_bank_cap             = 128u,
    k_spec_bytes           = VULKAN_GFX_SPEC_BYTES,
    k_spec_maps            = VULKAN_GFX_SPEC_MAPS,
};

typedef struct PipeHeader {
    uint32_t magic;
    uint32_t vendor;
    uint32_t device;
    uint32_t reserved;
    uint8_t  uuid[VK_UUID_SIZE];
    uint64_t exe_fingerprint;
} PipeHeader;

static_assert(sizeof(PipeHeader) == 40u, "pipeline cache header");

// One bank slot is one compiled VkPipeline. Cull mode, front face, depth
// test/write/compare, and depth-bias enable are Vulkan 1.4 Extended Dynamic
// State, so PSOs only key on SPIR-V, layout, attachment formats, MSAA samples,
// blend, specialization, subgroup control, and local-read mapping.
typedef struct PipeSlot {
    bool                             used;
    bool                             compute;
    uint32_t                         ref;
    uint64_t                         hash;
    const void                      *code_a;
    size_t                           code_a_bytes;
    const void                      *code_b;
    size_t                           code_b_bytes;
    VkPipelineLayout                 layout;
    VkFormat                         color;
    uint32_t                         extra_color_count;
    VkFormat                         extra_colors[3];
    VkFormat                         depth;
    VkSampleCountFlagBits            samples;
    VkBool32                         blend;
    uint32_t                         req_subgroup_size;
    VkPipelineShaderStageCreateFlags stage_flags;
    bool                             has_local_read;
    uint32_t                         lr_loc_count;
    uint32_t                         lr_locs[4];
    uint32_t                         lr_in_count;
    uint32_t                         lr_inputs[4];
    bool                             lr_has_depth_in;
    uint32_t                         lr_depth_in;
    uint32_t                         spec_bytes;
    uint32_t                         spec_maps;
    uint8_t                          spec[k_spec_bytes];
    VkSpecializationMapEntry         maps[k_spec_maps];
    VkPipeline                       pipeline;
} PipeSlot;

static PipeSlot s_bank[k_bank_cap];
static size_t   s_loaded_blob_bytes = 0u;
static bool     s_cache_stale       = false;

static uint64_t fnv_mem(uint64_t h, const void *p, size_t n) {
    // Combine Gold FNV-1a 64-bit with hardware Castagnoli CRC32C for strong pipeline cache keys.
    const uint64_t f = gold_fnv1a64(h, p, n);
    const uint32_t c = gold_crc32c((uint32_t)f, p, n);
    return f ^ ((uint64_t)c << 32u);
}

static void exe_identity(char *out_name, size_t name_cap, uint64_t *out_fp) {
    const char *fallback = "engine";
    char exe[512];
    ssize_t len = readlink("/proc/self/exe", exe, sizeof exe - 1u);
    if (out_name != nullptr && name_cap > 1u) {
        const char *base = fallback;
        if (len > 0 && (size_t)len < sizeof exe) {
            exe[len] = '\0';
            const char *slash = strrchr(exe, '/');
            if (slash != nullptr && slash[1] != '\0') {
                base = slash + 1;
            }
        }
        size_t o = 0u;
        for (size_t i = 0u; base[i] != '\0' && o + 1u < name_cap && o < 64u; ++i) {
            unsigned char c = (unsigned char)base[i];
            bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                      (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.';
            if (ok) {
                out_name[o++] = (char)c;
            }
        }
        if (o == 0u) {
            snprintf(out_name, name_cap, "%s", fallback);
        } else {
            out_name[o] = '\0';
        }
    }
    if (out_fp != nullptr) {
        uint64_t h = 14695981039346656037ull;
        struct stat st;
        if (stat("/proc/self/exe", &st) == 0) {
            uint64_t sz   = (uint64_t)st.st_size;
            uint64_t sec  = (uint64_t)st.st_mtim.tv_sec;
            uint64_t nsec = (uint64_t)st.st_mtim.tv_nsec;
            uint64_t ino  = (uint64_t)st.st_ino;
            h = fnv_mem(h, &sz, sizeof sz);
            h = fnv_mem(h, &sec, sizeof sec);
            h = fnv_mem(h, &nsec, sizeof nsec);
            h = fnv_mem(h, &ino, sizeof ino);
        }
        *out_fp = h;
    }
}

static void cache_path(char *dst, size_t cap) {
    char name[80];
    exe_identity(name, sizeof name, nullptr);
    const char *base = getenv("XDG_CACHE_HOME");
    if (base != nullptr && base[0] != '\0') {
        snprintf(dst, cap, "%s/engine/%s.pipeline", base, name);
        return;
    }
    const char *home = getenv("HOME");
    if (home != nullptr && home[0] != '\0') {
        snprintf(dst, cap, "%s/.cache/engine/%s.pipeline", home, name);
        return;
    }
    snprintf(dst, cap, "/tmp/%s.pipeline", name);
}

static bool write_full(int fd, const void *buf, size_t n) {
    const uint8_t *p = buf;
    size_t sent = 0u;
    while (sent < n) {
        ssize_t w = write(fd, p + sent, n - sent);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        sent += (size_t)w;
    }
    return true;
}

static void cache_dir(char *dst, size_t cap) {
    char path[512];
    cache_path(path, sizeof path);
    snprintf(dst, cap, "%s", path);
    char *slash = strrchr(dst, '/');
    if (slash != nullptr) {
        *slash = '\0';
    }
}

static void mkdir_p(const char *dir) {
    char tmp[512];
    snprintf(tmp, sizeof tmp, "%s", dir);
    size_t n = strlen(tmp);
    if (n == 0u) {
        return;
    }
    for (size_t i = 1u; i < n; ++i) {
        if (tmp[i] != '/') {
            continue;
        }
        tmp[i] = '\0';
        mkdir(tmp, 0700);
        tmp[i] = '/';
    }
    mkdir(tmp, 0700);
}

static bool header_matches(const PipeHeader *hdr, const VulkanDeviceInfo *info, uint64_t exe_fp) {
    return hdr->magic == k_pipe_magic &&
           hdr->vendor == info->vendor_id &&
           hdr->device == info->device_id &&
           hdr->reserved == 0u &&
           hdr->exe_fingerprint == exe_fp &&
           memcmp(hdr->uuid, info->pipeline_cache_uuid, VK_UUID_SIZE) == 0;
}

void vulkan_pipe_cache_open(VulkanContext *vk) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE || vk->pipe_cache != VK_NULL_HANDLE) {
        return;
    }

    s_loaded_blob_bytes = 0u;
    s_cache_stale       = false;

    uint64_t exe_fp = 0ull;
    exe_identity(nullptr, 0u, &exe_fp);

    void   *mapped     = MAP_FAILED;
    size_t  map_bytes  = 0u;
    const void *blob   = nullptr;
    size_t  blob_bytes = 0u;

    char path[512];
    cache_path(path, sizeof path);
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        struct stat st;
        if (fstat(fd, &st) == 0 && st.st_size > (off_t)sizeof(PipeHeader)) {
            size_t file_bytes = (size_t)st.st_size;
            size_t payload    = file_bytes - sizeof(PipeHeader);
            if (payload <= k_pipe_cache_max_bytes) {
                mapped = mmap(nullptr, file_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
                if (mapped != MAP_FAILED) {
                    map_bytes = file_bytes;
                    (void)madvise(mapped, file_bytes, MADV_SEQUENTIAL);
                    PipeHeader hdr = {0};
                    memcpy(&hdr, mapped, sizeof hdr);
                    if (header_matches(&hdr, &vk->device_info, exe_fp)) {
                        blob                = (const uint8_t *)mapped + sizeof hdr;
                        blob_bytes          = payload;
                        s_loaded_blob_bytes = payload;
                    } else {
                        s_cache_stale = true;
                    }
                }
            } else {
                // Reject bloated legacy/stale cache files before Mesa deserializes them onto [heap]
                s_cache_stale = true;
            }
        } else {
            s_cache_stale = true;
        }
        close(fd);
    }

    VkPipelineCacheCreateInfo info = {
        .sType           = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
        .flags           = vk->device_info.supports_pipeline_cache_control
                               ? VK_PIPELINE_CACHE_CREATE_EXTERNALLY_SYNCHRONIZED_BIT
                               : 0u,
        .initialDataSize = blob_bytes,
        .pInitialData    = blob,
    };
    VkResult res = vkCreatePipelineCache(vk->device, &info, nullptr, &vk->pipe_cache);
    if (mapped != MAP_FAILED) {
        munmap(mapped, map_bytes);
    }
    if (res != VK_SUCCESS) {
        vk->pipe_cache = VK_NULL_HANDLE;
        fprintf(stderr, "[Vulkan Warn] Pipeline cache was not created: %s (%d)\n",
                vulkan_vkresult_to_str(res), (int)res);
    }
    (void)malloc_trim(0u);
}

static bool bytes_match(const void *a, size_t a_n, const void *b, size_t b_n) {
    if (a_n != b_n) {
        return false;
    }
    if (a_n == 0u || a == b) {
        return true;
    }
    if (a == nullptr || b == nullptr) {
        return false;
    }
    return memcmp(a, b, a_n) == 0;
}

static bool spec_valid(const VkSpecializationInfo *spec) {
    if (spec == nullptr || spec->dataSize == 0u) {
        return spec == nullptr || spec->mapEntryCount == 0u;
    }
    if (spec->pData == nullptr || spec->dataSize > k_spec_bytes ||
        spec->mapEntryCount == 0u || spec->mapEntryCount > k_spec_maps ||
        spec->pMapEntries == nullptr) {
        return false;
    }
    for (uint32_t i = 0u; i < spec->mapEntryCount; ++i) {
        const VkSpecializationMapEntry *e = &spec->pMapEntries[i];
        if (e->offset > spec->dataSize || e->size == 0u || e->size > spec->dataSize - e->offset) {
            return false;
        }
    }
    return true;
}

static bool spec_store(const VkSpecializationInfo *spec, PipeSlot *slot) {
    slot->spec_bytes = 0u;
    slot->spec_maps = 0u;
    if (spec == nullptr || (spec->dataSize == 0u && spec->mapEntryCount == 0u)) {
        return true;
    }
    if (!spec_valid(spec)) {
        fprintf(stderr, "[Vulkan Error] Invalid specialization (%zu bytes, %u map entries; bank max %u/%u)\n",
                spec->dataSize, spec->mapEntryCount, k_spec_bytes, k_spec_maps);
        return false;
    }
    memcpy(slot->spec, spec->pData, spec->dataSize);
    slot->spec_bytes = (uint32_t)spec->dataSize;
    memcpy(slot->maps, spec->pMapEntries, spec->mapEntryCount * sizeof(VkSpecializationMapEntry));
    slot->spec_maps = spec->mapEntryCount;
    return true;
}

static bool spec_match(const PipeSlot *slot, const VkSpecializationInfo *spec) {
    uint32_t bytes = 0u;
    uint32_t maps = 0u;
    const void *data = nullptr;
    const VkSpecializationMapEntry *entries = nullptr;
    if (spec != nullptr && spec->dataSize > 0u) {
        bytes = (uint32_t)spec->dataSize;
        maps = spec->mapEntryCount;
        data = spec->pData;
        entries = spec->pMapEntries;
    }
    if (slot->spec_bytes != bytes || slot->spec_maps != maps) {
        return false;
    }
    if (bytes > 0u && (data == nullptr || memcmp(slot->spec, data, bytes) != 0)) {
        return false;
    }
    if (maps > 0u && (entries == nullptr ||
                      memcmp(slot->maps, entries, maps * sizeof(VkSpecializationMapEntry)) != 0)) {
        return false;
    }
    return true;
}

static void local_read_store(const VulkanGfxPipe *info, PipeSlot *slot) {
    slot->has_local_read  = false;
    slot->lr_loc_count    = 0u;
    slot->lr_in_count     = 0u;
    slot->lr_has_depth_in = false;
    slot->lr_depth_in     = 0u;
    if (info == nullptr) {
        return;
    }
    if (info->local_read_locations != nullptr) {
        slot->has_local_read = true;
        uint32_t n = info->local_read_locations->colorAttachmentCount;
        if (n > 4u) n = 4u;
        slot->lr_loc_count = n;
        if (info->local_read_locations->pColorAttachmentLocations != nullptr && n > 0u) {
            memcpy(slot->lr_locs, info->local_read_locations->pColorAttachmentLocations, n * sizeof(uint32_t));
        }
    }
    if (info->local_read_inputs != nullptr) {
        slot->has_local_read = true;
        uint32_t n = info->local_read_inputs->colorAttachmentCount;
        if (n > 4u) n = 4u;
        slot->lr_in_count = n;
        if (info->local_read_inputs->pColorAttachmentInputIndices != nullptr && n > 0u) {
            memcpy(slot->lr_inputs, info->local_read_inputs->pColorAttachmentInputIndices, n * sizeof(uint32_t));
        }
        if (info->local_read_inputs->pDepthInputAttachmentIndex != nullptr) {
            slot->lr_has_depth_in = true;
            slot->lr_depth_in     = *info->local_read_inputs->pDepthInputAttachmentIndex;
        }
    }
}

static bool local_read_match(const PipeSlot *a, const PipeSlot *b) {
    if (a->has_local_read != b->has_local_read) {
        return false;
    }
    if (!a->has_local_read) {
        return true;
    }
    if (a->lr_loc_count != b->lr_loc_count ||
        a->lr_in_count != b->lr_in_count ||
        a->lr_has_depth_in != b->lr_has_depth_in ||
        (a->lr_has_depth_in && a->lr_depth_in != b->lr_depth_in)) {
        return false;
    }
    if (a->lr_loc_count > 0u &&
        memcmp(a->lr_locs, b->lr_locs, a->lr_loc_count * sizeof(uint32_t)) != 0) {
        return false;
    }
    if (a->lr_in_count > 0u &&
        memcmp(a->lr_inputs, b->lr_inputs, a->lr_in_count * sizeof(uint32_t)) != 0) {
        return false;
    }
    return true;
}

static uint64_t hash_key(bool compute, const void *a, size_t a_n,
                         const void *b, size_t b_n, VkPipelineLayout layout,
                         VkFormat color, uint32_t extra_color_count, const VkFormat extra_colors[3],
                         VkFormat depth, VkSampleCountFlagBits samples,
                         VkBool32 blend, uint32_t req_sg, VkPipelineShaderStageCreateFlags stage_flags,
                         const PipeSlot *meta_slot) {
    uint64_t h = 14695981039346656037ull;
    uint32_t flags = compute ? 1u : 0u;
    h = fnv_mem(h, &flags, sizeof flags);
    h = fnv_mem(h, a, a_n);
    h = fnv_mem(h, b, b_n);
    h = fnv_mem(h, &layout, sizeof layout);
    h = fnv_mem(h, &color, sizeof color);
    h = fnv_mem(h, &extra_color_count, sizeof extra_color_count);
    if (extra_color_count > 0u && extra_colors != nullptr) {
        uint32_t n = extra_color_count <= 3u ? extra_color_count : 3u;
        h = fnv_mem(h, extra_colors, n * sizeof(VkFormat));
    }
    h = fnv_mem(h, &depth, sizeof depth);
    h = fnv_mem(h, &samples, sizeof samples);
    h = fnv_mem(h, &blend, sizeof blend);
    h = fnv_mem(h, &req_sg, sizeof req_sg);
    h = fnv_mem(h, &stage_flags, sizeof stage_flags);
    if (meta_slot != nullptr) {
        if (meta_slot->spec_bytes > 0u) {
            h = fnv_mem(h, meta_slot->spec, meta_slot->spec_bytes);
            h = fnv_mem(h, meta_slot->maps, meta_slot->spec_maps * sizeof(VkSpecializationMapEntry));
        }
        if (meta_slot->has_local_read) {
            h = fnv_mem(h, &meta_slot->lr_loc_count, sizeof meta_slot->lr_loc_count);
            h = fnv_mem(h, meta_slot->lr_locs, meta_slot->lr_loc_count * sizeof(uint32_t));
            h = fnv_mem(h, &meta_slot->lr_in_count, sizeof meta_slot->lr_in_count);
            h = fnv_mem(h, meta_slot->lr_inputs, meta_slot->lr_in_count * sizeof(uint32_t));
            h = fnv_mem(h, &meta_slot->lr_has_depth_in, sizeof meta_slot->lr_has_depth_in);
            h = fnv_mem(h, &meta_slot->lr_depth_in, sizeof meta_slot->lr_depth_in);
        }
    }
    return h;
}

static PipeSlot *bank_find(uint64_t hash, bool compute, const void *a, size_t a_n,
                           const void *b, size_t b_n, VkPipelineLayout layout,
                           VkFormat color, uint32_t extra_color_count, const VkFormat extra_colors[3],
                           VkFormat depth, VkSampleCountFlagBits samples,
                           VkBool32 blend, uint32_t req_sg, VkPipelineShaderStageCreateFlags stage_flags,
                           const VkSpecializationInfo *spec, const PipeSlot *lr_meta) {
    uint32_t extra_n = extra_color_count <= 3u ? extra_color_count : 3u;
    for (uint32_t i = 0u; i < k_bank_cap; ++i) {
        PipeSlot *slot = &s_bank[i];
        if (!slot->used || slot->hash != hash || slot->compute != compute) {
            continue;
        }
        if (slot->layout != layout || slot->color != color || slot->depth != depth ||
            slot->samples != samples || slot->blend != blend ||
            slot->extra_color_count != extra_n ||
            slot->req_subgroup_size != req_sg || slot->stage_flags != stage_flags) {
            continue;
        }
        if (extra_n > 0u &&
            (extra_colors == nullptr || memcmp(slot->extra_colors, extra_colors, extra_n * sizeof(VkFormat)) != 0)) {
            continue;
        }
        if (lr_meta != nullptr && !local_read_match(slot, lr_meta)) {
            continue;
        }
        if (!bytes_match(slot->code_a, slot->code_a_bytes, a, a_n) ||
            !bytes_match(slot->code_b, slot->code_b_bytes, b, b_n) ||
            !spec_match(slot, spec)) {
            continue;
        }
        return slot;
    }
    return nullptr;
}

static PipeSlot *bank_empty(void) {
    for (uint32_t i = 0u; i < k_bank_cap; ++i) {
        if (!s_bank[i].used) {
            return &s_bank[i];
        }
    }
    fprintf(stderr, "[Vulkan Error] Pipeline bank is full (%u)\n", k_bank_cap);
    return nullptr;
}

static void bank_drop_all(VulkanContext *vk) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE) {
        return;
    }
    for (uint32_t i = 0u; i < k_bank_cap; ++i) {
        if (!s_bank[i].used || s_bank[i].pipeline == VK_NULL_HANDLE) {
            s_bank[i] = (PipeSlot){0};
            continue;
        }
        vkDestroyPipeline(vk->device, s_bank[i].pipeline, nullptr);
        s_bank[i] = (PipeSlot){0};
    }
}

void vulkan_pipe_release(VulkanContext *vk, VkPipeline pipeline) {
    if (pipeline == VK_NULL_HANDLE) {
        return;
    }
    for (uint32_t i = 0u; i < k_bank_cap; ++i) {
        PipeSlot *slot = &s_bank[i];
        if (!slot->used || slot->pipeline != pipeline) {
            continue;
        }
        if (slot->ref > 0u) {
            slot->ref--;
        }
        if (slot->ref == 0u) {
            if (vk != nullptr && vk->device != VK_NULL_HANDLE) {
                vkDestroyPipeline(vk->device, slot->pipeline, nullptr);
            }
            *slot = (PipeSlot){0};
        }
        return;
    }
    fprintf(stderr, "[Vulkan Error] Pipeline release missed the bank\n");
}

static VkShaderModuleCreateInfo module_info(const void *code, size_t bytes) {
    return (VkShaderModuleCreateInfo){
        .sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = bytes,
        .pCode    = code,
    };
}

static VkPipeline create_graphics(const VulkanContext *vk, const VulkanGfxPipe *info, VkFormat format,
                                  const VkSpecializationInfo *spec) {
    const bool has_color = (format != VK_FORMAT_UNDEFINED);
    const bool has_frag  = (info->frag != nullptr && info->frag_bytes > 0u);
    VkFormat color_fmts[4] = { format, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED };
    uint32_t color_count = has_color ? 1u : 0u;
    if (has_color && info->extra_color_count > 0u) {
        uint32_t extra_n = info->extra_color_count <= 3u ? info->extra_color_count : 3u;
        for (uint32_t i = 0u; i < extra_n; ++i) {
            color_fmts[color_count++] = info->extra_color_formats[i];
        }
    }

    VkShaderModuleCreateInfo vert_mod = module_info(info->vert, info->vert_bytes);
    VkShaderModuleCreateInfo frag_mod = module_info(info->frag, info->frag_bytes);
    VkPipelineShaderStageCreateInfo stages[2] = {
        {
            .sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext  = &vert_mod,
            .stage  = VK_SHADER_STAGE_VERTEX_BIT,
            .module = VK_NULL_HANDLE,
            .pName  = "main",
        },
        {
            .sType               = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext               = &frag_mod,
            .stage               = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module              = VK_NULL_HANDLE,
            .pName               = "main",
            .pSpecializationInfo = spec,
        },
    };
    VkPipelineVertexInputStateCreateInfo vertex = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
    };
    VkPipelineInputAssemblyStateCreateInfo assembly = {
        .sType    = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    VkPipelineViewportStateCreateInfo viewport = {
        .sType         = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1u,
        .scissorCount  = 1u,
    };
    VkSampleCountFlagBits samples = info->samples == 0 ? VK_SAMPLE_COUNT_1_BIT : info->samples;
    VkPipelineRasterizationStateCreateInfo raster = {
        .sType           = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode     = VK_POLYGON_MODE_FILL,
        .cullMode        = info->cull,
        .frontFace       = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .depthBiasEnable = info->depth_bias_enable ? VK_TRUE : VK_FALSE,
        .lineWidth       = 1.0f,
    };
    VkPipelineMultisampleStateCreateInfo sample_state = {
        .sType                = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = samples,
    };
    VkPipelineDepthStencilStateCreateInfo depth = {
        .sType            = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable  = info->depth_test,
        .depthWriteEnable = info->depth_write,
        .depthCompareOp   = VK_COMPARE_OP_LESS,
    };
    VkPipelineColorBlendAttachmentState blend_att = {
        .blendEnable         = info->blend,
        .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
        .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        .colorBlendOp        = VK_BLEND_OP_ADD,
        .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
        .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        .alphaBlendOp        = VK_BLEND_OP_ADD,
        .colorWriteMask      = has_frag
            ? (VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
               VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT)
            : 0u,
    };
    VkPipelineColorBlendAttachmentState blend_atts[4] = {
        blend_att, blend_att, blend_att, blend_att,
    };
    VkPipelineColorBlendStateCreateInfo blend = {
        .sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = color_count,
        .pAttachments    = color_count > 0u ? blend_atts : nullptr,
    };
    VkDynamicState dynamics[9] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_CULL_MODE,
        VK_DYNAMIC_STATE_FRONT_FACE,
        VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
        VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_BIAS,
    };
    VkPipelineDynamicStateCreateInfo dynamic = {
        .sType             = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 9u,
        .pDynamicStates    = dynamics,
    };
    VkRenderingInputAttachmentIndexInfo lr_in_copy  = {0};
    VkRenderingAttachmentLocationInfo   lr_loc_copy = {0};
    const void *rendering_next = nullptr;
    if (vk->device_info.supports_dynamic_rendering_local_read) {
        if (info->local_read_inputs != nullptr) {
            lr_in_copy       = *info->local_read_inputs;
            lr_in_copy.sType = VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO;
            lr_in_copy.pNext = rendering_next;
            rendering_next   = &lr_in_copy;
        }
        if (info->local_read_locations != nullptr) {
            lr_loc_copy       = *info->local_read_locations;
            lr_loc_copy.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO;
            lr_loc_copy.pNext = rendering_next;
            rendering_next    = &lr_loc_copy;
        }
    }
    VkPipelineRenderingCreateInfo rendering = {
        .sType                   = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .pNext                   = rendering_next,
        .colorAttachmentCount    = color_count,
        .pColorAttachmentFormats = color_count > 0u ? color_fmts : nullptr,
        .depthAttachmentFormat   = info->depth_format,
    };
    VkPipelineCreateFlags2CreateInfo flags2 = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO,
        .pNext = &rendering,
        .flags = 0u,
    };
    VkGraphicsPipelineCreateInfo pipe = {
        .sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext               = vk->device_info.supports_maintenance5 ? (const void *)&flags2 : (const void *)&rendering,
        .stageCount          = has_frag ? 2u : 1u,
        .pStages             = stages,
        .pVertexInputState   = &vertex,
        .pInputAssemblyState = &assembly,
        .pViewportState      = &viewport,
        .pRasterizationState = &raster,
        .pMultisampleState   = &sample_state,
        .pDepthStencilState  = &depth,
        .pColorBlendState    = &blend,
        .pDynamicState       = &dynamic,
        .layout              = info->layout,
    };
    VkPipeline out = VK_NULL_HANDLE;
    VkResult res = vkCreateGraphicsPipelines(vk->device, vk->pipe_cache, 1u, &pipe, nullptr, &out);
    if (res != VK_SUCCESS) {
        if (out != VK_NULL_HANDLE) {
            vkDestroyPipeline(vk->device, out, nullptr);
        }
        fprintf(stderr, "[Vulkan Error] vkCreateGraphicsPipelines failed: %s (%d)\n",
                vulkan_vkresult_to_str(res), (int)res);
        return VK_NULL_HANDLE;
    }
    return out;
}

static void resolve_compute_subgroup_opts(const VulkanContext *vk, const VulkanComputePipeEx *desc,
                                          uint32_t *out_req_sg,
                                          VkPipelineShaderStageCreateFlags *out_stage_flags) {
    *out_req_sg      = 0u;
    *out_stage_flags = 0u;
    if (vk == nullptr || desc == nullptr || !vk->device_info.supports_subgroup_size_control) {
        return;
    }
    const uint32_t req = desc->required_subgroup_size;
    const bool valid_req =
        (req != 0u) &&
        ((req & (req - 1u)) == 0u) &&
        ((vk->device_info.required_subgroup_size_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u) &&
        (req >= vk->device_info.min_subgroup_size) &&
        (req <= vk->device_info.max_subgroup_size);
    if (valid_req) {
        *out_req_sg = req;
    } else if (desc->allow_varying_subgroup_size) {
        *out_stage_flags |= VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT;
    }
    if (desc->require_full_subgroups && vk->device_info.supports_compute_full_subgroups) {
        *out_stage_flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    }
}

static VkPipeline create_compute(const VulkanContext *vk, const VulkanComputePipeEx *desc,
                                 uint32_t req_sg, VkPipelineShaderStageCreateFlags stage_flags) {
    VkShaderModuleCreateInfo mod = module_info(desc->spv, desc->spv_bytes);
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg_info = {
        .sType                = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        .pNext                = &mod,
        .requiredSubgroupSize = req_sg,
    };
    VkPipelineShaderStageCreateInfo stage = {
        .sType               = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .pNext               = (req_sg != 0u) ? (const void *)&sg_info : (const void *)&mod,
        .flags               = stage_flags,
        .stage               = VK_SHADER_STAGE_COMPUTE_BIT,
        .module              = VK_NULL_HANDLE,
        .pName               = "main",
        .pSpecializationInfo = desc->spec,
    };
    VkPipelineCreateFlags2CreateInfo flags2 = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO,
        .flags = 0u,
    };
    VkComputePipelineCreateInfo pipe = {
        .sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .pNext  = vk->device_info.supports_maintenance5 ? (const void *)&flags2 : nullptr,
        .stage  = stage,
        .layout = desc->layout,
    };
    VkPipeline out = VK_NULL_HANDLE;
    VkResult res = vkCreateComputePipelines(vk->device, vk->pipe_cache, 1u, &pipe, nullptr, &out);
    if (res != VK_SUCCESS) {
        if (out != VK_NULL_HANDLE) {
            vkDestroyPipeline(vk->device, out, nullptr);
        }
        fprintf(stderr, "[Vulkan Error] vkCreateComputePipelines failed: %s (%d)\n",
                vulkan_vkresult_to_str(res), (int)res);
        return VK_NULL_HANDLE;
    }
    return out;
}

static VkPipeline bank_hold_graphics(const VulkanContext *vk, const VulkanGfxPipe *info, VkFormat format,
                                     const VkSpecializationInfo *spec) {
    VkSampleCountFlagBits samples = info->samples == 0 ? VK_SAMPLE_COUNT_1_BIT : info->samples;
    uint32_t extra_n = info->extra_color_count <= 3u ? info->extra_color_count : 3u;
    PipeSlot meta_tmp = {0};
    if (!spec_store(spec, &meta_tmp)) {
        return VK_NULL_HANDLE;
    }
    local_read_store(info, &meta_tmp);

    uint64_t hash = hash_key(false,
                             info->vert, info->vert_bytes, info->frag, info->frag_bytes,
                             info->layout, format, extra_n, info->extra_color_formats,
                             info->depth_format, samples, info->blend, 0u, 0u, &meta_tmp);
    PipeSlot *hit = bank_find(hash, false,
                              info->vert, info->vert_bytes, info->frag, info->frag_bytes,
                              info->layout, format, extra_n, info->extra_color_formats,
                              info->depth_format, samples, info->blend, 0u, 0u, spec, &meta_tmp);
    if (hit != nullptr) {
        hit->ref++;
        return hit->pipeline;
    }
    PipeSlot *slot = bank_empty();
    if (slot == nullptr) {
        return VK_NULL_HANDLE;
    }
    VkPipeline pipe = create_graphics(vk, info, format, spec);
    if (pipe == VK_NULL_HANDLE) {
        return VK_NULL_HANDLE;
    }
    *slot = meta_tmp;
    slot->used              = true;
    slot->compute           = false;
    slot->ref               = 1u;
    slot->hash              = hash;
    slot->code_a            = info->vert;
    slot->code_a_bytes      = info->vert_bytes;
    slot->code_b            = info->frag;
    slot->code_b_bytes      = info->frag_bytes;
    slot->layout            = info->layout;
    slot->color             = format;
    slot->extra_color_count = extra_n;
    if (extra_n > 0u) {
        memcpy(slot->extra_colors, info->extra_color_formats, extra_n * sizeof(VkFormat));
    }
    slot->depth             = info->depth_format;
    slot->samples           = samples;
    slot->blend             = info->blend;
    slot->pipeline          = pipe;
    printf("[Vulkan] Graphics pipeline created (color %d, depth %d, EDS 1.4)\n",
           (int)format, (int)info->depth_format);
    fflush(stdout);
    return pipe;
}

static VkPipeline bank_hold_compute(const VulkanContext *vk, const VulkanComputePipeEx *desc) {
    PipeSlot spec_tmp = {0};
    if (!spec_store(desc->spec, &spec_tmp)) {
        return VK_NULL_HANDLE;
    }
    uint32_t req_sg = 0u;
    VkPipelineShaderStageCreateFlags stage_flags = 0u;
    resolve_compute_subgroup_opts(vk, desc, &req_sg, &stage_flags);

    uint64_t hash = hash_key(true, desc->spv, desc->spv_bytes, nullptr, 0u, desc->layout,
                             VK_FORMAT_UNDEFINED, 0u, nullptr,
                             VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_1_BIT, VK_FALSE,
                             req_sg, stage_flags, &spec_tmp);
    PipeSlot *hit = bank_find(hash, true, desc->spv, desc->spv_bytes, nullptr, 0u, desc->layout,
                              VK_FORMAT_UNDEFINED, 0u, nullptr,
                              VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_1_BIT, VK_FALSE,
                              req_sg, stage_flags, desc->spec, nullptr);
    if (hit != nullptr) {
        hit->ref++;
        return hit->pipeline;
    }
    PipeSlot *slot = bank_empty();
    if (slot == nullptr) {
        return VK_NULL_HANDLE;
    }
    VkPipeline pipe = create_compute(vk, desc, req_sg, stage_flags);
    if (pipe == VK_NULL_HANDLE) {
        return VK_NULL_HANDLE;
    }
    *slot = spec_tmp;
    slot->used              = true;
    slot->compute           = true;
    slot->ref               = 1u;
    slot->hash              = hash;
    slot->code_a            = desc->spv;
    slot->code_a_bytes      = desc->spv_bytes;
    slot->layout            = desc->layout;
    slot->color             = VK_FORMAT_UNDEFINED;
    slot->depth             = VK_FORMAT_UNDEFINED;
    slot->samples           = VK_SAMPLE_COUNT_1_BIT;
    slot->req_subgroup_size = req_sg;
    slot->stage_flags       = stage_flags;
    slot->pipeline          = pipe;
    if (req_sg != 0u) {
        printf("[Vulkan] Compute pipeline created (SIMD%u%s)\n",
               req_sg,
               (stage_flags & VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT)
                   ? ", full-subgroups" : "");
    } else {
        printf("[Vulkan] Compute pipeline created\n");
    }
    fflush(stdout);
    return pipe;
}

void vulkan_pipe_cache_close(VulkanContext *vk) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE) {
        return;
    }
    if (vk->pipe_cache != VK_NULL_HANDLE) {
        size_t bytes = 0u;
        VkResult res = vkGetPipelineCacheData(vk->device, vk->pipe_cache, &bytes, nullptr);
        char path[512];
        cache_path(path, sizeof path);
        if (res == VK_SUCCESS && bytes > 0u && bytes <= k_pipe_cache_max_bytes) {
            if (s_cache_stale || s_loaded_blob_bytes == 0u || bytes != s_loaded_blob_bytes) {
                void *blob = malloc(bytes);
                if (blob != nullptr) {
                    res = vkGetPipelineCacheData(vk->device, vk->pipe_cache, &bytes, blob);
                    if (res == VK_SUCCESS && bytes > 0u && bytes <= k_pipe_cache_max_bytes) {
                        uint64_t exe_fp = 0ull;
                        exe_identity(nullptr, 0u, &exe_fp);
                        char dir[512];
                        cache_dir(dir, sizeof dir);
                        mkdir_p(dir);
                        char tmp[560];
                        snprintf(tmp, sizeof tmp, "%s.%d.tmp", path, (int)getpid());
                        int out_fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
                        if (out_fd >= 0) {
                            PipeHeader hdr = {
                                .magic           = k_pipe_magic,
                                .vendor          = vk->device_info.vendor_id,
                                .device          = vk->device_info.device_id,
                                .reserved        = 0u,
                                .exe_fingerprint = exe_fp,
                            };
                            memcpy(hdr.uuid, vk->device_info.pipeline_cache_uuid, VK_UUID_SIZE);
                            bool ok = write_full(out_fd, &hdr, sizeof hdr) &&
                                      write_full(out_fd, blob, bytes);
                            close(out_fd);
                            if (!ok || rename(tmp, path) != 0) {
                                unlink(tmp);
                            }
                        }
                    }
                    free(blob);
                }
            }
        } else if (s_cache_stale || bytes > k_pipe_cache_max_bytes) {
            unlink(path);
        }
    }
    s_loaded_blob_bytes = 0u;
    s_cache_stale       = false;
    bank_drop_all(vk);
    if (vk->pipe_cache != VK_NULL_HANDLE) {
        vkDestroyPipelineCache(vk->device, vk->pipe_cache, nullptr);
        vk->pipe_cache = VK_NULL_HANDLE;
    }
}

VkPipeline vulkan_compute_pipeline_ex(const VulkanContext *vk, const VulkanComputePipeEx *desc) {
    if (vk == nullptr || desc == nullptr || desc->spv == nullptr ||
        desc->spv_bytes == 0u || desc->layout == VK_NULL_HANDLE) {
        return VK_NULL_HANDLE;
    }
    return bank_hold_compute(vk, desc);
}

VkPipeline vulkan_compute_pipeline(VulkanContext *vk, const void *spv, size_t bytes,
                                   VkPipelineLayout layout) {
    VulkanComputePipeEx desc = {
        .spv       = spv,
        .spv_bytes = bytes,
        .layout    = layout,
    };
    return vulkan_compute_pipeline_ex(vk, &desc);
}

void vulkan_gfx_arm(VulkanGfxLive *live, const VulkanGfxPipe *info, VkFormat format,
                    const VkSpecializationInfo *spec) {
    if (live == nullptr || info == nullptr) {
        return;
    }
    *live = (VulkanGfxLive){0};
    live->info = *info;
    live->info.color_format = format;
    live->info.frag_spec = nullptr;
    live->format = format;
    live->armed = true;

    const VkSpecializationInfo *src_spec = (spec != nullptr) ? spec : info->frag_spec;
    if (src_spec != nullptr && (src_spec->dataSize > 0u || src_spec->mapEntryCount > 0u)) {
        if (!spec_valid(src_spec)) {
            fprintf(stderr, "[Vulkan Error] Invalid specialization passed to vulkan_gfx_arm\n");
            live->failed = true;
            return;
        }
        memcpy(live->spec_data, src_spec->pData, src_spec->dataSize);
        memcpy(live->spec_maps, src_spec->pMapEntries,
               src_spec->mapEntryCount * sizeof(VkSpecializationMapEntry));
        live->owned_spec = (VkSpecializationInfo){
            .mapEntryCount = src_spec->mapEntryCount,
            .pMapEntries   = live->spec_maps,
            .dataSize      = src_spec->dataSize,
            .pData         = live->spec_data,
        };
        live->has_spec = true;
    }
}

bool vulkan_gfx_bind(VulkanContext *vk, VkCommandBuffer cmd, VulkanGfxLive *live) {
    if (vk == nullptr || cmd == VK_NULL_HANDLE || live == nullptr || !live->armed || live->failed) {
        return false;
    }
    if (live->pipeline == VK_NULL_HANDLE) {
        if (live->info.vert == nullptr || live->info.layout == VK_NULL_HANDLE ||
            (live->format != VK_FORMAT_UNDEFINED && live->info.frag == nullptr)) {
            live->failed = true;
            return false;
        }
        const VkSpecializationInfo *spec = nullptr;
        if (live->has_spec) {
            live->owned_spec.pMapEntries = live->spec_maps;
            live->owned_spec.pData       = live->spec_data;
            spec                         = &live->owned_spec;
        }
        live->pipeline = bank_hold_graphics(vk, &live->info, live->format, spec);
        if (live->pipeline == VK_NULL_HANDLE) {
            live->failed = true;
            return false;
        }
    }

    VkCompareOp compare = live->info.custom_depth_compare
        ? live->info.depth_compare
        : (live->info.depth_compare == 0 ? VK_COMPARE_OP_LESS : live->info.depth_compare);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, live->pipeline);
    vkCmdSetCullMode(cmd, live->info.cull);
    vkCmdSetFrontFace(cmd, VK_FRONT_FACE_COUNTER_CLOCKWISE);
    vkCmdSetDepthTestEnable(cmd, live->info.depth_test);
    vkCmdSetDepthWriteEnable(cmd, live->info.depth_write);
    vkCmdSetDepthCompareOp(cmd, compare);
    vkCmdSetDepthBiasEnable(cmd, live->info.depth_bias_enable ? VK_TRUE : VK_FALSE);
    if (!live->info.depth_bias_enable) {
        vkCmdSetDepthBias(cmd, 0.0f, 0.0f, 0.0f);
    }
    return true;
}

void vulkan_gfx_disarm(VulkanContext *vk, VulkanGfxLive *live) {
    if (live == nullptr) {
        return;
    }
    if (live->pipeline != VK_NULL_HANDLE) {
        vulkan_pipe_release(vk, live->pipeline);
    }
    *live = (VulkanGfxLive){0};
}
