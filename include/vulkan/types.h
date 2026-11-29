#ifndef ENGINE_VULKAN_TYPES_H
#define ENGINE_VULKAN_TYPES_H

#include <stdint.h>
#include <stddef.h>
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_core.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief High-granularity status and error codes for the Vulkan subsystem.
 */
typedef enum VulkanResult : uint32_t {
    VULKAN_SUCCESS = 0u,
    VULKAN_ERROR_INVALID_ARGUMENT,
    VULKAN_ERROR_OUT_OF_HOST_MEMORY,
    VULKAN_ERROR_OUT_OF_DEVICE_MEMORY,
    VULKAN_ERROR_INSTANCE_CREATION_FAILED,
    VULKAN_ERROR_LAYER_NOT_SUPPORTED,
    VULKAN_ERROR_DEBUG_MESSENGER_CREATION_FAILED,
    VULKAN_ERROR_NO_SUITABLE_GPU,
    VULKAN_ERROR_REQUIRED_EXTENSION_MISSING,
    VULKAN_ERROR_REQUIRED_FEATURE_MISSING,
    VULKAN_ERROR_DEVICE_CREATION_FAILED,
    VULKAN_ERROR_QUEUE_NOT_FOUND,
    VULKAN_ERROR_MEMORY_TYPE_NOT_FOUND,
    VULKAN_ERROR_FUNCTION_POINTER_MISSING,
    VULKAN_ERROR_INITIALIZATION_FAILED,
    VULKAN_ERROR_FORMAT_NOT_SUPPORTED,
    VULKAN_ERROR_UNKNOWN
} VulkanResult;

/**
 * @brief Converts a VulkanResult enum into a human-readable string.
 * @param res The status or error code.
 * @return A statically allocated string describing the result.
 */
[[nodiscard]] const char *vulkan_result_to_str(VulkanResult res);

/**
 * @brief Stable name for a VkResult. Unknown codes return "unrecognized VkResult".
 */
[[nodiscard]] const char *vulkan_vkresult_to_str(VkResult result);

/**
 * @brief Maps a VkResult onto the engine's VulkanResult. VK_SUCCESS maps to VULKAN_SUCCESS.
 */
[[nodiscard]] VulkanResult vulkan_result_from_vkresult(VkResult result);

/**
 * @brief Writes a driver version into buf.
 * NVIDIA packs driverVersion differently from VK_API_VERSION_*. Other vendors
 * use the Khronos packing.
 */
void vulkan_format_driver_version(uint32_t vendor_id, uint32_t driver_version,
                                  char *buf, size_t buf_size);

/**
 * @brief Table of dynamically resolved non-static Vulkan extension function pointers.
 * These function pointers are loaded via vkGetInstanceProcAddr or vkGetDeviceProcAddr
 * to ensure bulletproof portability and prevent unresolved symbol errors or
 * null-pointer crashes across different Vulkan loader implementations.
 */
typedef struct VulkanDispatchTable {
    // --- Instance-Level Extensions: Debug Utils (VK_EXT_debug_utils) ---
    PFN_vkCreateDebugUtilsMessengerEXT  vkCreateDebugUtilsMessengerEXT;
    PFN_vkDestroyDebugUtilsMessengerEXT vkDestroyDebugUtilsMessengerEXT;
    PFN_vkSetDebugUtilsObjectNameEXT    vkSetDebugUtilsObjectNameEXT;

    // --- Device-Level Extensions: Linux DMA-BUF (VK_KHR_external_memory_fd) ---
    PFN_vkGetMemoryFdKHR                vkGetMemoryFdKHR;
    PFN_vkGetMemoryFdPropertiesKHR      vkGetMemoryFdPropertiesKHR;

    // --- Device-Level Extensions: DRM Format Modifiers (VK_EXT_image_drm_format_modifier) ---
    PFN_vkGetImageDrmFormatModifierPropertiesEXT vkGetImageDrmFormatModifierPropertiesEXT;

    // --- Device-Level Extensions: Linux DRM Syncobj (VK_KHR_external_semaphore_fd) ---
    PFN_vkGetSemaphoreFdKHR             vkGetSemaphoreFdKHR;
    PFN_vkImportSemaphoreFdKHR          vkImportSemaphoreFdKHR;

    // --- Device-Level Extensions: Crash Diagnostics & Memory Priority ---
    PFN_vkGetDeviceFaultInfoEXT         vkGetDeviceFaultInfoEXT;
    PFN_vkSetDeviceMemoryPriorityEXT    vkSetDeviceMemoryPriorityEXT;

    // --- Vulkan 1.4 Core: Push Descriptors (1.4 maintenance6 + core) & Host Image Copy ---
    PFN_vkCmdPushDescriptorSet                  vkCmdPushDescriptorSet;
    PFN_vkCmdPushDescriptorSet2                 vkCmdPushDescriptorSet2;
    PFN_vkTransitionImageLayout                 vkTransitionImageLayout;
    PFN_vkCopyMemoryToImage                     vkCopyMemoryToImage;

    // --- Vulkan 1.4 Core: Maintenance6 BindDescriptorSets2 & Dynamic Rendering Local Read ---
    PFN_vkCmdBindDescriptorSets2                vkCmdBindDescriptorSets2;
    PFN_vkCmdSetRenderingAttachmentLocations    vkCmdSetRenderingAttachmentLocations;
    PFN_vkCmdSetRenderingInputAttachmentIndices vkCmdSetRenderingInputAttachmentIndices;
} VulkanDispatchTable;

/**
 * @brief Monotonic per-context timeline counter cache avoiding redundant
 *        vkGetSemaphoreCounterValue kernel ioctls within a single frame.
 */
typedef struct VulkanTimelineCache {
    VkSemaphore semaphore;
    uint64_t    completed;
    bool        valid;
} VulkanTimelineCache;

/**
 * @brief Queue handles and queue family indices discovered on the hardware.
 * A role keeps its own queue index when its family has one queue per role.
 * submission_aliased is set when two roles still received the same VkQueue.
 * Those handles are externally synchronized: do not submit them at once.
 */
typedef struct VulkanQueueInfo {
    VkQueue  graphics_queue;
    uint32_t graphics_family_index;
    uint32_t graphics_queue_index;
    VkQueue  compute_queue;
    uint32_t compute_family_index;
    uint32_t compute_queue_index;
    VkQueue  transfer_queue;
    uint32_t transfer_family_index;
    uint32_t transfer_queue_index;
    bool     has_dedicated_compute;
    bool     has_dedicated_transfer;
    bool     submission_aliased;
} VulkanQueueInfo;

/**
 * @brief Hardware-adaptive execution profile selected at boot (auto-probed or
 * overridden via ENGINE_GPU_PROFILE=auto|uma|discrete|hybrid).
 */
typedef enum VulkanExecutionProfile : uint32_t {
    VULKAN_PROFILE_DISCRETE_DIRECT = 0u, // Dedicated PCIe VRAM, direct display scanout
    VULKAN_PROFILE_UMA_IGPU        = 1u, // Unified system + GPU memory (zero-copy LLC/BDA)
    VULKAN_PROFILE_HYBRID_MUXLESS  = 2u, // Discrete render GPU -> PCIe PRIME copy to iGPU scanout
} VulkanExecutionProfile;

static inline const char *vulkan_profile_to_str(VulkanExecutionProfile profile) {
    switch (profile) {
    case VULKAN_PROFILE_UMA_IGPU:        return "UMA_IGPU (Zero-Copy Shared LLC/BDA)";
    case VULKAN_PROFILE_HYBRID_MUXLESS:  return "HYBRID_MUXLESS (Discrete Render + Cross-GPU PRIME)";
    case VULKAN_PROFILE_DISCRETE_DIRECT:
    default:                             return "DISCRETE_DIRECT (Dedicated PCIe VRAM)";
    }
}

/**
 * @brief Hardware identity and verified capability flags for the selected physical device.
 */
typedef struct VulkanDeviceInfo {
    char                             name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
    VkPhysicalDeviceType             type;
    uint32_t                         vendor_id;
    uint32_t                         device_id;
    uint32_t                         driver_version;
    uint32_t                         api_version;
    uint8_t                          pipeline_cache_uuid[VK_UUID_SIZE];
    VkPhysicalDeviceLimits           limits;
    uint32_t                         graphics_ts_valid_bits;
    uint32_t                         transfer_ts_valid_bits;
    VkPhysicalDeviceMemoryProperties memory_properties;

    // Hardware-adaptive execution profile and tuned resource budgets (v0.2 Milestone 1).
    VulkanExecutionProfile           execution_profile;
    bool                             profile_locked;
    bool                             is_true_uma;
    bool                             has_uma_cached;
    uint32_t                         recommended_msaa;
    uint32_t                         recommended_bda_slab_mib;
    uint32_t                         recommended_terrain_slots;

    // Features and extensions enabled on the logical device. A true flag was
    // reported by the physical device and turned on at vkCreateDevice.
    bool supports_dma_buf;
    bool supports_drm_format_modifiers;
    bool supports_external_syncobj;
    bool supports_queue_family_foreign;
    bool supports_buffer_device_address;
    bool supports_scalar_block_layout;
    bool supports_sampler_anisotropy;
    bool supports_dynamic_rendering;
    bool supports_synchronization2;
    bool supports_pipeline_cache_control;
    bool supports_timeline_semaphore;
    bool supports_maintenance5;
    bool supports_maintenance6;
    bool supports_maintenance4;
    bool supports_subgroup_size_control;
    bool supports_compute_full_subgroups;
    bool supports_shader_integer_dot_product;
    bool supports_index_type_uint8;
    bool supports_dynamic_rendering_unused_attachments;
    bool supports_shader_maximal_reconvergence;
    bool supports_shader_fma_f16;
    bool supports_shader_fma_f32;
    bool supports_shader_fma_f64;
    bool supports_push_descriptors;
    bool supports_bindless_textures;
    bool supports_host_image_copy;
    bool supports_dynamic_rendering_local_read;
    bool supports_storage_write_without_format;
    bool supports_shader_int16;
    bool supports_shader_int64;
    bool supports_storage_buffer_16bit;
    bool supports_shader_float16;
    bool supports_shader_expect_assume;
    bool supports_shader_float_controls2;
    bool supports_shader_subgroup_rotate;
    bool supports_shader_subgroup_rotate_clustered;
    bool supports_shader_demote;
    bool supports_shader_draw_parameters;
    bool supports_multi_draw_indirect;
    bool supports_draw_indirect_count;
    bool supports_draw_indirect_first_instance;
    bool supports_acceleration_structure;
    bool supports_ray_query;
    bool supports_host_query_reset;
    bool supports_memory_budget;
    bool supports_memory_priority;
    bool supports_pageable_device_memory;
    bool supports_unified_image_layouts;
    bool supports_device_fault;
    bool supports_device_fault_vendor_binary;

    // Vulkan 1.3 & 1.4 queried subgroup, push-descriptor, local-read, and host-image-copy properties.
    uint32_t           min_subgroup_size;
    uint32_t           max_subgroup_size;
    uint32_t           max_compute_workgroup_subgroups;
    VkShaderStageFlags required_subgroup_size_stages;
    uint32_t           max_push_descriptors;
    bool               local_read_depth_stencil;
    bool               local_read_multisampled;
    bool               host_image_copy_identical_mem_reqs;
    bool               host_copy_dst_shader_read_only;
    bool               host_copy_dst_transfer_src;
    bool               host_copy_dst_transfer_dst;
    bool               host_copy_dst_general;

    // Linux DRM device node identity (VK_EXT_physical_device_drm) for Wayland matching.
    bool    has_drm_primary_node;
    bool    has_drm_render_node;
    int64_t drm_primary_major;
    int64_t drm_primary_minor;
    int64_t drm_render_major;
    int64_t drm_render_minor;
} VulkanDeviceInfo;

/**
 * @brief Master Vulkan subsystem state context.
 * Encapsulates all Vulkan handles, queue dispatches, device properties,
 * and dynamic function pointers required for the engine.
 */
typedef struct VulkanContext {
    VkInstance               instance;
    VkDebugUtilsMessengerEXT debug_messenger;
    VkPhysicalDevice         physical_device;
    VkDevice                 device;
    VkCommandPool            cmd_pool;
    VkCommandPool            compute_cmd_pool;
    VkCommandPool            transfer_cmd_pool;
    VulkanQueueInfo          queues;
    VulkanDeviceInfo         device_info;
    VulkanDispatchTable      dispatch;
    VkPipelineCache          pipe_cache;
    VulkanTimelineCache      timeline_cache;
    bool                     validation_enabled;
    bool                     is_initialized;
} VulkanContext;

// Monotonic cached timeline semaphore helpers: avoid redundant kernel ioctls
// across subsystems polling the same acquire timeline within a frame.
static inline uint64_t vulkan_timeline_poll(VulkanContext *vk, VkSemaphore sem) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE || sem == VK_NULL_HANDLE) {
        return 0u;
    }
    uint64_t done = 0u;
    if (vkGetSemaphoreCounterValue(vk->device, sem, &done) != VK_SUCCESS) {
        return (vk->timeline_cache.valid && vk->timeline_cache.semaphore == sem)
            ? vk->timeline_cache.completed
            : 0u;
    }
    if (!vk->timeline_cache.valid || vk->timeline_cache.semaphore != sem ||
        done >= vk->timeline_cache.completed) {
        vk->timeline_cache.semaphore = sem;
        vk->timeline_cache.completed = done;
        vk->timeline_cache.valid     = true;
    }
    return vk->timeline_cache.completed;
}

static inline uint64_t vulkan_timeline_cached(const VulkanContext *vk, VkSemaphore sem) {
    if (vk == nullptr || sem == VK_NULL_HANDLE ||
        !vk->timeline_cache.valid || vk->timeline_cache.semaphore != sem) {
        return 0u;
    }
    return vk->timeline_cache.completed;
}

static inline bool vulkan_timeline_retired(VulkanContext *vk, VkSemaphore sem, uint64_t point) {
    if (point == 0u) {
        return true;
    }
    if (vk == nullptr || vk->device == VK_NULL_HANDLE || sem == VK_NULL_HANDLE) {
        return false;
    }
    if (vk->timeline_cache.valid && vk->timeline_cache.semaphore == sem &&
        vk->timeline_cache.completed >= point) {
        return true;
    }
    return vulkan_timeline_poll(vk, sem) >= point;
}

static inline void vulkan_timeline_invalidate(VulkanContext *vk, VkSemaphore sem) {
    if (vk != nullptr && (sem == VK_NULL_HANDLE || vk->timeline_cache.semaphore == sem)) {
        vk->timeline_cache = (VulkanTimelineCache){0};
    }
}

// Vulkan 1.4 maintenance6. The device refuses to start without it.
static inline void vulkan_cmd_push(VkCommandBuffer cmd, VkPipelineLayout layout,
                                   VkShaderStageFlags stage, uint32_t size, const void *values) {
    VkPushConstantsInfo info = {
        .sType      = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO,
        .layout     = layout,
        .stageFlags = stage,
        .offset     = 0u,
        .size       = size,
        .pValues    = values,
    };
    vkCmdPushConstants2(cmd, &info);
}

// Vulkan 1.4 core push descriptors (uses maintenance6 vkCmdPushDescriptorSet2 when resolved).
static inline void vulkan_cmd_push_descriptors(
    const VulkanContext        *vk,
    VkCommandBuffer             cmd,
    VkPipelineBindPoint         bind_point,
    VkPipelineLayout            layout,
    uint32_t                    set,
    uint32_t                    write_count,
    const VkWriteDescriptorSet *writes
) {
    if (vk == nullptr || cmd == VK_NULL_HANDLE || writes == nullptr || write_count == 0u) {
        return;
    }
    if (vk->dispatch.vkCmdPushDescriptorSet2 != nullptr) {
        VkShaderStageFlags stages = (bind_point == VK_PIPELINE_BIND_POINT_COMPUTE)
            ? VK_SHADER_STAGE_COMPUTE_BIT
            : VK_SHADER_STAGE_ALL_GRAPHICS;
        VkPushDescriptorSetInfo info = {
            .sType                = VK_STRUCTURE_TYPE_PUSH_DESCRIPTOR_SET_INFO,
            .stageFlags           = stages,
            .layout               = layout,
            .set                  = set,
            .descriptorWriteCount = write_count,
            .pDescriptorWrites    = writes,
        };
        vk->dispatch.vkCmdPushDescriptorSet2(cmd, &info);
        return;
    }
    if (vk->dispatch.vkCmdPushDescriptorSet != nullptr) {
        vk->dispatch.vkCmdPushDescriptorSet(cmd, bind_point, layout, set, write_count, writes);
    }
}

// Vulkan 1.4 core maintenance6 vkCmdBindDescriptorSets2 with fallback to core 1.0.
static inline void vulkan_cmd_bind_descriptors2(
    const VulkanContext   *vk,
    VkCommandBuffer        cmd,
    VkPipelineBindPoint    bind_point,
    VkPipelineLayout       layout,
    uint32_t               first_set,
    uint32_t               set_count,
    const VkDescriptorSet *sets
) {
    if (cmd == VK_NULL_HANDLE || layout == VK_NULL_HANDLE || sets == nullptr || set_count == 0u) {
        return;
    }
    if (vk != nullptr && vk->dispatch.vkCmdBindDescriptorSets2 != nullptr) {
        VkShaderStageFlags stages = (bind_point == VK_PIPELINE_BIND_POINT_COMPUTE)
            ? VK_SHADER_STAGE_COMPUTE_BIT
            : VK_SHADER_STAGE_ALL_GRAPHICS;
        VkBindDescriptorSetsInfo info = {
            .sType              = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
            .stageFlags         = stages,
            .layout             = layout,
            .firstSet           = first_set,
            .descriptorSetCount = set_count,
            .pDescriptorSets    = sets,
        };
        vk->dispatch.vkCmdBindDescriptorSets2(cmd, &info);
        return;
    }
    vkCmdBindDescriptorSets(cmd, bind_point, layout, first_set, set_count, sets, 0u, nullptr);
}

// Vulkan 1.4 core dynamic rendering local read dynamic attachment/input remapping.
static inline void vulkan_cmd_set_local_read(
    const VulkanContext *vk,
    VkCommandBuffer      cmd,
    uint32_t             color_count,
    const uint32_t      *color_locations,
    const uint32_t      *color_input_indices,
    const uint32_t      *depth_input_index
) {
    if (vk == nullptr || cmd == VK_NULL_HANDLE || !vk->device_info.supports_dynamic_rendering_local_read) {
        return;
    }
    if (color_locations != nullptr && vk->dispatch.vkCmdSetRenderingAttachmentLocations != nullptr) {
        VkRenderingAttachmentLocationInfo loc_info = {
            .sType                     = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO,
            .colorAttachmentCount      = color_count,
            .pColorAttachmentLocations = color_locations,
        };
        vk->dispatch.vkCmdSetRenderingAttachmentLocations(cmd, &loc_info);
    }
    if ((color_input_indices != nullptr || depth_input_index != nullptr) &&
        vk->dispatch.vkCmdSetRenderingInputAttachmentIndices != nullptr) {
        VkRenderingInputAttachmentIndexInfo in_info = {
            .sType                        = VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO,
            .colorAttachmentCount         = color_count,
            .pColorAttachmentInputIndices = color_input_indices,
            .pDepthInputAttachmentIndex   = depth_input_index,
        };
        vk->dispatch.vkCmdSetRenderingInputAttachmentIndices(cmd, &in_info);
    }
}

static inline void vulkan_name_object(const VulkanContext *vk, VkObjectType type,
                                      uint64_t handle, const char *name) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE || handle == 0u ||
        name == nullptr || vk->dispatch.vkSetDebugUtilsObjectNameEXT == nullptr) {
        return;
    }
    VkDebugUtilsObjectNameInfoEXT info = {
        .sType        = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT,
        .objectType   = type,
        .objectHandle = handle,
        .pObjectName  = name,
    };
    (void)vk->dispatch.vkSetDebugUtilsObjectNameEXT(vk->device, &info);
}

static inline const void *vulkan_chain_memory_priority(
    const VulkanContext             *vk,
    VkMemoryPriorityAllocateInfoEXT *out_prio,
    float                            priority,
    const void                      *next
) {
    if (vk == nullptr || out_prio == nullptr || !vk->device_info.supports_memory_priority) {
        return next;
    }
    *out_prio = (VkMemoryPriorityAllocateInfoEXT){
        .sType    = VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT,
        .pNext    = next,
        .priority = priority,
    };
    return out_prio;
}

#ifdef __cplusplus
}
#endif

#endif /* ENGINE_VULKAN_TYPES_H */