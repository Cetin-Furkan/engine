#include "game.h"
#include "post/post.h"
#include "vulkan/memory.h"
#include <stdio.h>
#include <stdlib.h>

enum : uint32_t { k_game_target_cap = 16u };

typedef struct GameTargetImg {
    VkImage        image;
    VkDeviceMemory memory;
    VkImageView    view;
} GameTargetImg;

typedef struct GameTargetSlot {
    GameTargetImg depth;
    GameTargetImg coverage;
    GameTargetImg hdr;
    uint32_t      width;
    uint32_t      height;
    bool          used;
} GameTargetSlot;

static GameTargetSlot        s_slots[k_game_target_cap];
static VkFormat              s_depth_fmt = VK_FORMAT_UNDEFINED;
static VkFormat              s_hdr_fmt   = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
static VkSampleCountFlagBits s_samples   = VK_SAMPLE_COUNT_1_BIT;

static bool depth_fmt_ok(VulkanContext *vk, VkFormat fmt) {
    VkFormatProperties p = {0};
    vkGetPhysicalDeviceFormatProperties(vk->physical_device, fmt, &p);
    return (p.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0u;
}

static VkSampleCountFlags fmt_samples(VulkanContext *vk, VkFormat fmt, VkImageUsageFlags usage) {
    VkImageFormatProperties p = {0};
    if (vkGetPhysicalDeviceImageFormatProperties(vk->physical_device, fmt, VK_IMAGE_TYPE_2D,
                                                 VK_IMAGE_TILING_OPTIMAL, usage, 0u, &p) != VK_SUCCESS) {
        return 0u;
    }
    return p.sampleCounts;
}

static uint32_t resolve_msaa(const VulkanContext *vk) {
    const char *env = getenv("ENGINE_MSAA");
    if (env != nullptr && env[0] != '\0') {
        char *end = nullptr;
        unsigned long v = strtoul(env, &end, 10);
        if (end != env && *end == '\0' && (v == 1ul || v == 2ul || v == 4ul || v == 8ul)) {
            return (uint32_t)v;
        }
    }
    if (vk != nullptr && vk->device_info.recommended_msaa >= 1u) {
        return vk->device_info.recommended_msaa;
    }
    return 2u;
}

int game_targets_init(VulkanContext *vk) {
    if (vk == nullptr || vk->device == VK_NULL_HANDLE || vk->physical_device == VK_NULL_HANDLE) {
        return -1;
    }
    if (depth_fmt_ok(vk, VK_FORMAT_D32_SFLOAT)) {
        s_depth_fmt = VK_FORMAT_D32_SFLOAT;
    } else if (depth_fmt_ok(vk, VK_FORMAT_D24_UNORM_S8_UINT)) {
        s_depth_fmt = VK_FORMAT_D24_UNORM_S8_UINT;
    } else {
        return -1;
    }
    VkFormat phdr = post_hdr_format();
    s_hdr_fmt = (phdr != VK_FORMAT_UNDEFINED) ? phdr : VK_FORMAT_R16G16B16A16_SFLOAT;

    VkSampleCountFlags both = fmt_samples(vk, s_hdr_fmt, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) &
                              fmt_samples(vk, s_depth_fmt, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
    uint32_t want = resolve_msaa(vk);
    if (want >= 8u && (both & VK_SAMPLE_COUNT_8_BIT) != 0u)      s_samples = VK_SAMPLE_COUNT_8_BIT;
    else if (want >= 4u && (both & VK_SAMPLE_COUNT_4_BIT) != 0u) s_samples = VK_SAMPLE_COUNT_4_BIT;
    else if (want >= 2u && (both & VK_SAMPLE_COUNT_2_BIT) != 0u) s_samples = VK_SAMPLE_COUNT_2_BIT;
    else                                                         s_samples = VK_SAMPLE_COUNT_1_BIT;
    return 0;
}

static void destroy_img(VulkanContext *vk, GameTargetImg *img) {
    if (vk != nullptr && vk->device != VK_NULL_HANDLE) {
        if (img->view != VK_NULL_HANDLE)   vkDestroyImageView(vk->device, img->view, nullptr);
        if (img->image != VK_NULL_HANDLE)  vkDestroyImage(vk->device, img->image, nullptr);
        if (img->memory != VK_NULL_HANDLE) vkFreeMemory(vk->device, img->memory, nullptr);
    }
    *img = (GameTargetImg){0};
}

static int create_img(VulkanContext *vk, GameTargetImg *out, uint32_t w, uint32_t h,
                      VkFormat fmt, VkSampleCountFlagBits samples,
                      VkImageUsageFlags usage, VkImageAspectFlags aspect, bool allow_lazy) {
    *out = (GameTargetImg){0};
    VkImageCreateInfo ici = {
        .sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType     = VK_IMAGE_TYPE_2D,
        .format        = fmt,
        .extent        = { w, h, 1u },
        .mipLevels     = 1u,
        .arrayLayers   = 1u,
        .samples       = samples,
        .tiling        = VK_IMAGE_TILING_OPTIMAL,
        .usage         = usage,
        .sharingMode   = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (vkCreateImage(vk->device, &ici, nullptr, &out->image) != VK_SUCCESS) {
        return -1;
    }
    VkMemoryRequirements req = {0};
    vkGetImageMemoryRequirements(vk->device, out->image, &req);

    uint32_t mem_type = 0u;
    VulkanResult mr = VULKAN_ERROR_UNKNOWN;
    if (allow_lazy) {
        mr = vulkan_find_memory_type(vk, req.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                     VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT, &mem_type);
    }
    if (mr != VULKAN_SUCCESS) {
        mr = vulkan_find_memory_type(vk, req.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &mem_type);
    }
    if (mr != VULKAN_SUCCESS) {
        mr = vulkan_find_memory_type(vk, req.memoryTypeBits, 0u, &mem_type);
    }
    if (mr != VULKAN_SUCCESS) {
        destroy_img(vk, out);
        return -1;
    }
    VkMemoryAllocateInfo ai = {
        .sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize  = req.size,
        .memoryTypeIndex = mem_type,
    };
    if (vkAllocateMemory(vk->device, &ai, nullptr, &out->memory) != VK_SUCCESS ||
        vkBindImageMemory(vk->device, out->image, out->memory, 0u) != VK_SUCCESS) {
        destroy_img(vk, out);
        return -1;
    }
    VkImageViewCreateInfo vci = {
        .sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image            = out->image,
        .viewType         = VK_IMAGE_VIEW_TYPE_2D,
        .format           = fmt,
        .subresourceRange = {
            .aspectMask     = aspect,
            .baseMipLevel   = 0u,
            .levelCount     = 1u,
            .baseArrayLayer = 0u,
            .layerCount     = 1u,
        },
    };
    if (vkCreateImageView(vk->device, &vci, nullptr, &out->view) != VK_SUCCESS) {
        destroy_img(vk, out);
        return -1;
    }
    return 0;
}

static GameTargetSlot *find_slot(VkImage depth_image) {
    if (depth_image == VK_NULL_HANDLE) {
        return nullptr;
    }
    for (uint32_t i = 0u; i < k_game_target_cap; ++i) {
        if (s_slots[i].used && s_slots[i].depth.image == depth_image) {
            return &s_slots[i];
        }
    }
    return nullptr;
}

int game_targets_create(VulkanContext *vk, EngineTargets *targets, uint32_t width, uint32_t height) {
    if (vk == nullptr || targets == nullptr || width == 0u || height == 0u) {
        return -1;
    }
    GameTargetSlot *slot = find_slot(targets->depth_image);
    if (slot == nullptr) {
        for (uint32_t i = 0u; i < k_game_target_cap; ++i) {
            if (!s_slots[i].used) {
                slot = &s_slots[i];
                break;
            }
        }
    }
    if (slot == nullptr) {
        return -1;
    }
    destroy_img(vk, &slot->depth);
    destroy_img(vk, &slot->coverage);
    destroy_img(vk, &slot->hdr);

    if (create_img(vk, &slot->depth, width, height, s_depth_fmt, s_samples,
                   VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT,
                   VK_IMAGE_ASPECT_DEPTH_BIT, true) != 0) {
        return -1;
    }
    if (s_samples != VK_SAMPLE_COUNT_1_BIT) {
        if (create_img(vk, &slot->coverage, width, height, s_hdr_fmt, s_samples,
                       VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT,
                       VK_IMAGE_ASPECT_COLOR_BIT, true) != 0) {
            destroy_img(vk, &slot->depth);
            return -1;
        }
    }
    if (create_img(vk, &slot->hdr, width, height, s_hdr_fmt, VK_SAMPLE_COUNT_1_BIT,
                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT, false) != 0) {
        destroy_img(vk, &slot->depth);
        destroy_img(vk, &slot->coverage);
        return -1;
    }

    slot->width  = width;
    slot->height = height;
    slot->used   = true;

    targets->depth_image    = slot->depth.image;
    targets->depth_view     = slot->depth.view;
    targets->coverage_image = slot->coverage.image;
    targets->coverage_view  = slot->coverage.view;
    targets->hdr_image      = slot->hdr.image;
    targets->hdr_view       = slot->hdr.view;
    targets->depth_format   = s_depth_fmt;
    targets->hdr_format     = s_hdr_fmt;
    targets->samples        = s_samples;
    targets->reverse_z      = true;
    return 0;
}

void game_targets_destroy(VulkanContext *vk, EngineTargets *targets) {
    if (targets == nullptr) {
        return;
    }
    GameTargetSlot *slot = find_slot(targets->depth_image);
    if (slot != nullptr) {
        destroy_img(vk, &slot->depth);
        destroy_img(vk, &slot->coverage);
        destroy_img(vk, &slot->hdr);
        slot->used = false;
    }
    *targets = (EngineTargets){0};
}

bool game_targets_find_size(VkImage depth_image, uint32_t *out_w, uint32_t *out_h) {
    const GameTargetSlot *slot = find_slot(depth_image);
    if (slot == nullptr) {
        return false;
    }
    if (out_w != nullptr) *out_w = slot->width;
    if (out_h != nullptr) *out_h = slot->height;
    return true;
}

void game_targets_shutdown(VulkanContext *vk) {
    for (uint32_t i = 0u; i < k_game_target_cap; ++i) {
        if (s_slots[i].used) {
            destroy_img(vk, &s_slots[i].depth);
            destroy_img(vk, &s_slots[i].coverage);
            destroy_img(vk, &s_slots[i].hdr);
            s_slots[i].used = false;
        }
    }
    s_depth_fmt = VK_FORMAT_UNDEFINED;
    s_hdr_fmt   = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    s_samples   = VK_SAMPLE_COUNT_1_BIT;
}

VkFormat game_targets_depth_format(void) { return s_depth_fmt; }
VkFormat game_targets_hdr_format(void)   { return s_hdr_fmt; }
VkSampleCountFlagBits game_targets_samples(void) { return s_samples; }
