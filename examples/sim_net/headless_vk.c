// ============================================================================
// Pure ISO C23 Headless Compute Vulkan 1.3 / 1.4 Runtime (for bin/sim_server)
//   - Zero WSI, zero DMA-BUF, zero DRM render-node, zero sync-fd requirements
//   - Runs cleanly on Google Colab (NVIDIA T4/L4/A100 Vulkan 1.3),
//     rented NVIDIA H100/RTX servers (Vulkan 1.3/1.4), and Intel Iris Xe
//   - Uses strictly Vulkan 1.3 Core symbols (vkMapMemory, vkCreateShaderModule,
//     vkQueueSubmit2, vkCmdPipelineBarrier2, vkCmdWriteTimestamp2, BDA)
//   - Leaves src/vulkan/, bin/engine, and bin/minimal 100% untouched
// ============================================================================

#include "vulkan/bda.h"
#include "vulkan/core.h"
#include "vulkan/device.h"
#include "vulkan/pipe.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

static bool has_dev_ext(const VkExtensionProperties *exts, uint32_t cnt, const char *name) {
    for (uint32_t i = 0u; i < cnt; ++i) {
        if (strcmp(exts[i].extensionName, name) == 0) return true;
    }
    return false;
}

#if defined(ENGINE_DEBUG)
static bool has_layer(const char *name) {
    uint32_t cnt = 0u;
    if (vkEnumerateInstanceLayerProperties(&cnt, nullptr) != VK_SUCCESS || cnt == 0u) return false;
    VkLayerProperties *lp = malloc((size_t)cnt * sizeof(VkLayerProperties));
    if (lp == nullptr) return false;
    bool found = false;
    if (vkEnumerateInstanceLayerProperties(&cnt, lp) == VK_SUCCESS) {
        for (uint32_t i = 0u; i < cnt; ++i) {
            if (strcmp(lp[i].layerName, name) == 0) { found = true; break; }
        }
    }
    free(lp);
    return found;
}

static bool has_inst_ext(const char *layer, const char *name) {
    uint32_t cnt = 0u;
    if (vkEnumerateInstanceExtensionProperties(layer, &cnt, nullptr) != VK_SUCCESS || cnt == 0u) return false;
    VkExtensionProperties *ep = malloc((size_t)cnt * sizeof(VkExtensionProperties));
    if (ep == nullptr) return false;
    bool found = false;
    if (vkEnumerateInstanceExtensionProperties(layer, &cnt, ep) == VK_SUCCESS) {
        for (uint32_t i = 0u; i < cnt; ++i) {
            if (strcmp(ep[i].extensionName, name) == 0) { found = true; break; }
        }
    }
    free(ep);
    return found;
}

static bool env_flag_on(const char *name) {
    const char *v = getenv(name);
    return (v != nullptr && v[0] != '\0' && strcmp(v, "0") != 0 && strcasecmp(v, "false") != 0);
}

static VKAPI_ATTR VkBool32 VKAPI_CALL dbg_cb(
    VkDebugUtilsMessageSeverityFlagBitsEXT sev,
    VkDebugUtilsMessageTypeFlagsEXT        type,
    const VkDebugUtilsMessengerCallbackDataEXT *data,
    void *user) {
    (void)type; (void)user;
    if ((sev & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0u) {
        fprintf(stderr, "[Vulkan Error] (%s): %s\n",
                data->pMessageIdName ? data->pMessageIdName : "unknown",
                data->pMessage ? data->pMessage : "");
    } else if ((sev & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) != 0u) {
        fprintf(stderr, "[Vulkan Warn] (%s): %s\n",
                data->pMessageIdName ? data->pMessageIdName : "unknown",
                data->pMessage ? data->pMessage : "");
    }
    return VK_FALSE;
}
#endif

static uint32_t pick_memory_type_skip(const VulkanContext *vk, uint32_t type_bits,
                                      VkMemoryPropertyFlags want, VkMemoryPropertyFlags forbid,
                                      uint32_t skip_idx) {
    VkPhysicalDeviceMemoryProperties mp = {0};
    vkGetPhysicalDeviceMemoryProperties(vk->physical_device, &mp);
    for (uint32_t i = 0u; i < mp.memoryTypeCount; ++i) {
        if (i == skip_idx) continue;
        if ((type_bits & (1u << i)) != 0u &&
            (mp.memoryTypes[i].propertyFlags & want) == want &&
            (mp.memoryTypes[i].propertyFlags & forbid) == 0u) {
            return i;
        }
    }
    return UINT32_MAX;
}

static uint32_t pick_memory_type(const VulkanContext *vk, uint32_t type_bits,
                                 VkMemoryPropertyFlags want, VkMemoryPropertyFlags fallback) {
    uint32_t mt = pick_memory_type_skip(vk, type_bits, want, 0u, UINT32_MAX);
    if (mt != UINT32_MAX) return mt;
    return pick_memory_type_skip(vk, type_bits, fallback, 0u, UINT32_MAX);
}

VulkanResult vulkan_context_init(VulkanContext *ctx) {
    if (ctx == nullptr) return VULKAN_ERROR_INVALID_ARGUMENT;
    *ctx = (VulkanContext){0};

    uint32_t loader_ver = VK_API_VERSION_1_0;
    if (vkEnumerateInstanceVersion(&loader_ver) != VK_SUCCESS || loader_ver < VK_API_VERSION_1_3) {
        fprintf(stderr, "[HeadlessVk] Vulkan 1.3+ loader required (found %u.%u.%u)\n",
                VK_API_VERSION_MAJOR(loader_ver),
                VK_API_VERSION_MINOR(loader_ver),
                VK_API_VERSION_PATCH(loader_ver));
        return VULKAN_ERROR_INSTANCE_CREATION_FAILED;
    }

#if defined(VK_API_VERSION_1_4)
    uint32_t req_api = (loader_ver >= VK_API_VERSION_1_4) ? VK_API_VERSION_1_4 : VK_API_VERSION_1_3;
#else
    uint32_t req_api = VK_API_VERSION_1_3;
#endif

    VkApplicationInfo app = {
        .sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName   = "sim_server",
        .applicationVersion = VK_MAKE_API_VERSION(0, 1, 0, 0),
        .pEngineName        = "engine-headless-compute",
        .engineVersion      = VK_MAKE_API_VERSION(0, 1, 0, 0),
        .apiVersion         = req_api,
    };

    const char *layers[1] = { "VK_LAYER_KHRONOS_validation" };
    const char *iexts[4];
    uint32_t layer_cnt = 0u;
    uint32_t iext_cnt  = 0u;
    const void *inst_pnext = nullptr;

#if defined(ENGINE_DEBUG)
    VkValidationFeatureEnableEXT enables[4];
    uint32_t en_cnt = 0u;
    VkValidationFeaturesEXT val_feats = {
        .sType = VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT,
    };
    bool syncval = env_flag_on("ENGINE_SYNCVAL");
    bool gpuav   = env_flag_on("ENGINE_GPUAV");
    if (has_layer("VK_LAYER_KHRONOS_validation")) {
        layer_cnt = 1u;
        ctx->validation_enabled = true;
        if (has_inst_ext(nullptr, VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
            iexts[iext_cnt++] = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
        }
        if ((syncval || gpuav) && has_inst_ext("VK_LAYER_KHRONOS_validation", VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME)) {
            iexts[iext_cnt++] = VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME;
            if (syncval) enables[en_cnt++] = VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT;
            if (gpuav)   enables[en_cnt++] = VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_EXT;
            val_feats.enabledValidationFeatureCount = en_cnt;
            val_feats.pEnabledValidationFeatures    = enables;
            inst_pnext = &val_feats;
            fprintf(stderr, "[Vulkan Debug] Khronos validation features: SyncVal=%s, GPU-AV=%s (headless)\n",
                    syncval ? "on" : "off", gpuav ? "on" : "off");
        }
    }
#endif

    VkInstanceCreateInfo ici = {
        .sType                   = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pNext                   = inst_pnext,
        .pApplicationInfo        = &app,
        .enabledLayerCount       = layer_cnt,
        .ppEnabledLayerNames     = (layer_cnt > 0u) ? layers : nullptr,
        .enabledExtensionCount   = iext_cnt,
        .ppEnabledExtensionNames = (iext_cnt > 0u) ? iexts : nullptr,
    };
    if (vkCreateInstance(&ici, nullptr, &ctx->instance) != VK_SUCCESS) {
        fprintf(stderr, "[HeadlessVk] vkCreateInstance failed\n");
        return VULKAN_ERROR_INSTANCE_CREATION_FAILED;
    }

#if defined(ENGINE_DEBUG)
    if (ctx->validation_enabled) {
        PFN_vkCreateDebugUtilsMessengerEXT fn =
            (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(ctx->instance, "vkCreateDebugUtilsMessengerEXT");
        if (fn != nullptr) {
            VkDebugUtilsMessengerCreateInfoEXT dci = {
                .sType           = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
                .messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT |
                                   VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT,
                .messageType     = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                                   VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT,
                .pfnUserCallback = dbg_cb,
            };
            (void)fn(ctx->instance, &dci, nullptr, &ctx->debug_messenger);
            ctx->dispatch.vkDestroyDebugUtilsMessengerEXT =
                (PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr(ctx->instance, "vkDestroyDebugUtilsMessengerEXT");
        }
    }
#endif

    uint32_t dev_cnt = 0u;
    if (vkEnumeratePhysicalDevices(ctx->instance, &dev_cnt, nullptr) != VK_SUCCESS || dev_cnt == 0u) {
        fprintf(stderr, "[HeadlessVk] No Vulkan physical devices found (check nvidia_icd.json / VK_ICD_FILENAMES)\n");
        vulkan_context_shutdown(ctx);
        return VULKAN_ERROR_NO_SUITABLE_GPU;
    }
    VkPhysicalDevice *devs = malloc((size_t)dev_cnt * sizeof(VkPhysicalDevice));
    if (devs == nullptr || vkEnumeratePhysicalDevices(ctx->instance, &dev_cnt, devs) != VK_SUCCESS) {
        free(devs);
        vulkan_context_shutdown(ctx);
        return VULKAN_ERROR_NO_SUITABLE_GPU;
    }

    const char *allow_sw_env = getenv("ENGINE_ALLOW_SW");
    bool allow_sw = (allow_sw_env != nullptr && strcmp(allow_sw_env, "1") == 0);

    VkPhysicalDevice best_dev = VK_NULL_HANDLE;
    int best_score = -1;
    uint32_t best_qf = UINT32_MAX;
    VkPhysicalDeviceProperties best_props = {0};

    for (uint32_t d = 0u; d < dev_cnt; ++d) {
        VkPhysicalDeviceProperties props = {0};
        vkGetPhysicalDeviceProperties(devs[d], &props);
        if (props.apiVersion < VK_API_VERSION_1_3) continue;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU && !allow_sw) continue;

        uint32_t qf_cnt = 0u;
        vkGetPhysicalDeviceQueueFamilyProperties(devs[d], &qf_cnt, nullptr);
        if (qf_cnt == 0u) continue;
        VkQueueFamilyProperties *qfs = malloc((size_t)qf_cnt * sizeof(VkQueueFamilyProperties));
        if (qfs == nullptr) continue;
        vkGetPhysicalDeviceQueueFamilyProperties(devs[d], &qf_cnt, qfs);

        uint32_t chosen_qf = UINT32_MAX;
        for (uint32_t q = 0u; q < qf_cnt; ++q) {
            if ((qfs[q].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u) {
                chosen_qf = q;
                if ((qfs[q].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0u) break;
            }
        }
        free(qfs);
        if (chosen_qf == UINT32_MAX) continue;

        int score = 1000;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)   score = 50000;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 20000;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU)    score = 15000;
        if (score > best_score) {
            best_score = score;
            best_dev   = devs[d];
            best_qf    = chosen_qf;
            best_props = props;
        }
    }
    free(devs);

    if (best_dev == VK_NULL_HANDLE) {
        fprintf(stderr, "[HeadlessVk] No Vulkan 1.3+ compute GPU found\n");
        vulkan_context_shutdown(ctx);
        return VULKAN_ERROR_NO_SUITABLE_GPU;
    }

    ctx->physical_device = best_dev;

    // Probe supported Vulkan 1.1 / 1.2 / 1.3 features
    VkPhysicalDeviceVulkan13Features sup13 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
    VkPhysicalDeviceVulkan12Features sup12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &sup13 };
    VkPhysicalDeviceVulkan11Features sup11 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &sup12 };
    VkPhysicalDeviceFeatures2 sup2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &sup11 };
    vkGetPhysicalDeviceFeatures2(best_dev, &sup2);

    VkPhysicalDeviceSubgroupSizeControlProperties sg_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES,
    };
    VkPhysicalDeviceProperties2 props2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &sg_props,
    };
    vkGetPhysicalDeviceProperties2(best_dev, &props2);

    if (!sup12.bufferDeviceAddress || !sup12.scalarBlockLayout || !sup13.synchronization2) {
        fprintf(stderr, "[HeadlessVk] GPU '%s' lacks required BDA / ScalarBlockLayout / Sync2\n",
                best_props.deviceName);
        vulkan_context_shutdown(ctx);
        return VULKAN_ERROR_DEVICE_CREATION_FAILED;
    }

    // Enable ONLY core compute features actually supported by this GPU (zero WSI/DRM extensions!)
    VkPhysicalDeviceVulkan13Features en13 = {
        .sType                   = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .synchronization2        = VK_TRUE,
        .subgroupSizeControl     = sup13.subgroupSizeControl,
        .computeFullSubgroups    = sup13.computeFullSubgroups,
        .shaderIntegerDotProduct = sup13.shaderIntegerDotProduct,
    };
    VkPhysicalDeviceVulkan12Features en12 = {
        .sType                    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext                    = &en13,
        .bufferDeviceAddress      = VK_TRUE,
        .scalarBlockLayout        = VK_TRUE,
        .timelineSemaphore        = sup12.timelineSemaphore,
        .hostQueryReset           = sup12.hostQueryReset,
        .shaderFloat16            = sup12.shaderFloat16,
        .shaderInt8               = sup12.shaderInt8,
        .storageBuffer8BitAccess  = sup12.storageBuffer8BitAccess,
        .uniformAndStorageBuffer8BitAccess = sup12.uniformAndStorageBuffer8BitAccess,
    };
    VkPhysicalDeviceVulkan11Features en11 = {
        .sType                    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext                    = &en12,
        .storageBuffer16BitAccess = sup11.storageBuffer16BitAccess,
    };
    VkPhysicalDeviceFeatures2 en2 = {
        .sType    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext    = &en11,
        .features = {
            .shaderInt16 = sup2.features.shaderInt16,
            .shaderInt64 = sup2.features.shaderInt64,
        },
    };

    uint32_t ext_cnt = 0u;
    (void)vkEnumerateDeviceExtensionProperties(best_dev, nullptr, &ext_cnt, nullptr);
    VkExtensionProperties *exts = (ext_cnt > 0u) ? malloc((size_t)ext_cnt * sizeof(VkExtensionProperties)) : nullptr;
    if (exts != nullptr) {
        (void)vkEnumerateDeviceExtensionProperties(best_dev, nullptr, &ext_cnt, exts);
    }
    const char *dev_exts[2];
    uint32_t dev_ext_cnt = 0u;
    if (exts != nullptr && has_dev_ext(exts, ext_cnt, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) {
        dev_exts[dev_ext_cnt++] = VK_EXT_MEMORY_BUDGET_EXTENSION_NAME;
    }
    free(exts);

    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = best_qf,
        .queueCount       = 1u,
        .pQueuePriorities = &q_prio,
    };
    VkDeviceCreateInfo dci = {
        .sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext                   = &en2,
        .queueCreateInfoCount    = 1u,
        .pQueueCreateInfos       = &qci,
        .enabledExtensionCount   = dev_ext_cnt,
        .ppEnabledExtensionNames = (dev_ext_cnt > 0u) ? dev_exts : nullptr,
    };
    if (vkCreateDevice(best_dev, &dci, nullptr, &ctx->device) != VK_SUCCESS) {
        fprintf(stderr, "[HeadlessVk] vkCreateDevice failed on '%s'\n", best_props.deviceName);
        vulkan_context_shutdown(ctx);
        return VULKAN_ERROR_DEVICE_CREATION_FAILED;
    }

    VkQueue q = VK_NULL_HANDLE;
    vkGetDeviceQueue(ctx->device, best_qf, 0u, &q);
    ctx->queues = (VulkanQueueInfo){
        .graphics_queue        = q,
        .graphics_family_index = best_qf,
        .compute_queue         = q,
        .compute_family_index  = best_qf,
        .transfer_queue        = q,
        .transfer_family_index = best_qf,
        .submission_aliased    = true,
    };

    VkCommandPoolCreateInfo cpci = {
        .sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = best_qf,
    };
    if (vkCreateCommandPool(ctx->device, &cpci, nullptr, &ctx->cmd_pool) != VK_SUCCESS) {
        vulkan_context_shutdown(ctx);
        return VULKAN_ERROR_INITIALIZATION_FAILED;
    }

    // Query queue timestamp valid bits
    uint32_t qf_cnt = 0u;
    vkGetPhysicalDeviceQueueFamilyProperties(best_dev, &qf_cnt, nullptr);
    uint32_t ts_bits = 0u;
    if (qf_cnt > best_qf) {
        VkQueueFamilyProperties *qfs = malloc((size_t)qf_cnt * sizeof(VkQueueFamilyProperties));
        if (qfs != nullptr) {
            vkGetPhysicalDeviceQueueFamilyProperties(best_dev, &qf_cnt, qfs);
            ts_bits = qfs[best_qf].timestampValidBits;
            free(qfs);
        }
    }

    snprintf(ctx->device_info.name, sizeof(ctx->device_info.name), "%s", best_props.deviceName);
    ctx->device_info.type                       = best_props.deviceType;
    ctx->device_info.vendor_id                  = best_props.vendorID;
    ctx->device_info.device_id                  = best_props.deviceID;
    ctx->device_info.driver_version             = best_props.driverVersion;
    ctx->device_info.api_version                = best_props.apiVersion;
    ctx->device_info.limits                     = best_props.limits;
    ctx->device_info.graphics_ts_valid_bits     = ts_bits;
    ctx->device_info.min_subgroup_size          = sg_props.minSubgroupSize;
    ctx->device_info.max_subgroup_size          = sg_props.maxSubgroupSize;
    ctx->device_info.max_compute_workgroup_subgroups = sg_props.maxComputeWorkgroupSubgroups;
    ctx->device_info.required_subgroup_size_stages = sg_props.requiredSubgroupSizeStages;
    ctx->device_info.supports_subgroup_size_control = (en13.subgroupSizeControl == VK_TRUE);
    ctx->device_info.supports_compute_full_subgroups = (en13.computeFullSubgroups == VK_TRUE);
    ctx->device_info.supports_shader_integer_dot_product = (en13.shaderIntegerDotProduct == VK_TRUE);
    ctx->device_info.supports_buffer_device_address = true;
    ctx->device_info.supports_scalar_block_layout   = true;
    ctx->device_info.supports_synchronization2      = true;
    ctx->device_info.supports_shader_float16        = (en12.shaderFloat16 == VK_TRUE);
    ctx->device_info.supports_shader_int16          = (en2.features.shaderInt16 == VK_TRUE);
    ctx->device_info.supports_shader_int64          = (en2.features.shaderInt64 == VK_TRUE);
    ctx->device_info.supports_storage_buffer_16bit  = (en11.storageBuffer16BitAccess == VK_TRUE);
    ctx->is_initialized                             = true;
    return VULKAN_SUCCESS;
}

void vulkan_context_shutdown(VulkanContext *ctx) {
    if (ctx == nullptr) return;
    if (ctx->device != VK_NULL_HANDLE) {
        (void)vkDeviceWaitIdle(ctx->device);
        if (ctx->cmd_pool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(ctx->device, ctx->cmd_pool, nullptr);
            ctx->cmd_pool = VK_NULL_HANDLE;
        }
        vkDestroyDevice(ctx->device, nullptr);
        ctx->device = VK_NULL_HANDLE;
    }
    if (ctx->instance != VK_NULL_HANDLE) {
        if (ctx->debug_messenger != VK_NULL_HANDLE &&
            ctx->dispatch.vkDestroyDebugUtilsMessengerEXT != nullptr) {
            ctx->dispatch.vkDestroyDebugUtilsMessengerEXT(ctx->instance, ctx->debug_messenger, nullptr);
            ctx->debug_messenger = VK_NULL_HANDLE;
        }
        vkDestroyInstance(ctx->instance, nullptr);
        ctx->instance = VK_NULL_HANDLE;
    }
    ctx->is_initialized = false;
}

int bda_system_init(VulkanContext *vk) {
    return (vk != nullptr && vk->device != VK_NULL_HANDLE) ? 0 : -1;
}

void bda_system_shutdown(VulkanContext *vk) {
    (void)vk;
}

int da_buffer_create(VulkanContext *vk, VkDeviceSize size,
                     VkBufferUsageFlags usage, bool host, DaBuffer *out) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE || out == nullptr || size == 0u) return -1;
    *out = (DaBuffer){0};

    VkBufferUsageFlags u = usage |
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                           VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VkBufferCreateInfo bci = {
        .sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size        = size,
        .usage       = u,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (vkCreateBuffer(vk->device, &bci, nullptr, &out->buffer) != VK_SUCCESS) return -1;

    VkMemoryRequirements req = {0};
    vkGetBufferMemoryRequirements(vk->device, out->buffer, &req);

    // On TrueUMA (Iris Xe): DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT succeeds for host=true.
    // On discrete NVIDIA T4/L4/A100/H100: host=true falls back cleanly to HOST_VISIBLE|HOST_COHERENT!
    VkMemoryPropertyFlags want = host
        ? (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
        : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    VkMemoryPropertyFlags fall = host
        ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
        : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    uint32_t mt = pick_memory_type(vk, req.memoryTypeBits, want, fall);
    if (mt == UINT32_MAX) {
        vkDestroyBuffer(vk->device, out->buffer, nullptr);
        *out = (DaBuffer){0};
        return -1;
    }

    VkMemoryAllocateFlagsInfo afi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
    };
    VkMemoryAllocateInfo mai = {
        .sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext           = &afi,
        .allocationSize  = req.size,
        .memoryTypeIndex = mt,
    };
    VkResult alloc_rc = vkAllocateMemory(vk->device, &mai, nullptr, &out->memory);
    if (alloc_rc != VK_SUCCESS && host) {
        // On discrete GPUs (NVIDIA T4/L4/A100/H100) with a 256 MiB PCIe BAR, fall back
        // to non-BAR HOST_VISIBLE|HOST_COHERENT system RAM if the BAR heap fills up.
        uint32_t mt_sys = pick_memory_type_skip(vk, req.memoryTypeBits, fall,
                                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, mt);
        if (mt_sys == UINT32_MAX) {
            mt_sys = pick_memory_type_skip(vk, req.memoryTypeBits, fall, 0u, mt);
        }
        if (mt_sys != UINT32_MAX) {
            mai.memoryTypeIndex = mt_sys;
            alloc_rc = vkAllocateMemory(vk->device, &mai, nullptr, &out->memory);
        }
    }
    if (alloc_rc != VK_SUCCESS ||
        vkBindBufferMemory(vk->device, out->buffer, out->memory, 0u) != VK_SUCCESS) {
        if (out->memory != VK_NULL_HANDLE) vkFreeMemory(vk->device, out->memory, nullptr);
        vkDestroyBuffer(vk->device, out->buffer, nullptr);
        *out = (DaBuffer){0};
        return -1;
    }

    if (host) {
        if (vkMapMemory(vk->device, out->memory, 0u, size, 0u, &out->map) != VK_SUCCESS) {
            vkFreeMemory(vk->device, out->memory, nullptr);
            vkDestroyBuffer(vk->device, out->buffer, nullptr);
            *out = (DaBuffer){0};
            return -1;
        }
    }

    VkBufferDeviceAddressInfo bdai = {
        .sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .buffer = out->buffer,
    };
    out->address = vkGetBufferDeviceAddress(vk->device, &bdai);
    out->bytes   = size;
    out->offset  = 0u;
    return 0;
}

void da_buffer_destroy(VulkanContext *vk, DaBuffer *buf) {
    if (buf == nullptr) return;
    if (vk != nullptr && vk->device != VK_NULL_HANDLE) {
        if (buf->map != nullptr && buf->memory != VK_NULL_HANDLE) {
            vkUnmapMemory(vk->device, buf->memory);
        }
        if (buf->buffer != VK_NULL_HANDLE) vkDestroyBuffer(vk->device, buf->buffer, nullptr);
        if (buf->memory != VK_NULL_HANDLE) vkFreeMemory(vk->device, buf->memory, nullptr);
    }
    *buf = (DaBuffer){0};
}

int da_buffer_write(DaBuffer *buf, VkDeviceSize offset, const void *src, VkDeviceSize bytes) {
    if (buf == nullptr || buf->map == nullptr || src == nullptr || offset + bytes > buf->bytes) return -1;
    memcpy((uint8_t *)buf->map + offset, src, (size_t)bytes);
    return 0;
}

VkPipeline vulkan_compute_pipeline_ex(const VulkanContext *vk, const VulkanComputePipeEx *desc) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE || desc == nullptr ||
        desc->spv == nullptr || desc->spv_bytes < 4u || desc->layout == VK_NULL_HANDLE) {
        return VK_NULL_HANDLE;
    }

    VkShaderModuleCreateInfo smci = {
        .sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = desc->spv_bytes,
        .pCode    = (const uint32_t *)desc->spv,
    };
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(vk->device, &smci, nullptr, &mod) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }

    uint32_t req_sg = 0u;
    VkPipelineShaderStageCreateFlags sflags = 0u;
    if (vk->device_info.supports_subgroup_size_control) {
        const uint32_t req = desc->required_subgroup_size;
        if (req != 0u && (req & (req - 1u)) == 0u &&
            (vk->device_info.required_subgroup_size_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u &&
            req >= vk->device_info.min_subgroup_size &&
            req <= vk->device_info.max_subgroup_size) {
            req_sg = req;
        } else if (desc->allow_varying_subgroup_size) {
            sflags |= VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT;
        }
        if (desc->require_full_subgroups && vk->device_info.supports_compute_full_subgroups &&
            (req == 0u || req_sg == req)) {
            sflags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        }
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg_info = {
        .sType                = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        .requiredSubgroupSize = req_sg,
    };
    VkComputePipelineCreateInfo pci = {
        .sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage  = {
            .sType               = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext               = (req_sg != 0u) ? (const void *)&sg_info : nullptr,
            .flags               = sflags,
            .stage               = VK_SHADER_STAGE_COMPUTE_BIT,
            .module              = mod,
            .pName               = "main",
            .pSpecializationInfo = desc->spec,
        },
        .layout = desc->layout,
    };

    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult res = vkCreateComputePipelines(vk->device, VK_NULL_HANDLE, 1u, &pci, nullptr, &pipe);
    vkDestroyShaderModule(vk->device, mod, nullptr);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "[HeadlessVk] vkCreateComputePipelines failed (%d)\n", (int)res);
        return VK_NULL_HANDLE;
    }
    return pipe;
}

void vulkan_pipe_release(VulkanContext *vk, VkPipeline pipeline) {
    if (vk != nullptr && vk->device != VK_NULL_HANDLE && pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(vk->device, pipeline, nullptr);
    }
}
