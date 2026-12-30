#include "Texture.hpp"
#include "Device.hpp"
#include "PhysicalDevice.hpp"
#include <glm/gtc/packing.hpp>

#define STB_IMAGE_IMPLEMENTATION
#include "stb/stb_image.h"

namespace Lynn::Core {

    TextureCpu::TextureCpu(uint32_t w, uint32_t h, std::shared_ptr<uint8_t[]> px,
                           VkFormat fmt,
                           VkSamplerAddressMode addrU,
                           VkSamplerAddressMode addrV,
                           bool genMips)
        : width(w), height(h), pixels(std::move(px)), vkFormat(fmt),
          addressModeU(addrU), addressModeV(addrV), generateMipmaps(genMips) {}

    TextureCpu::TextureCpu(const std::string& filePath, VkFormat fmt)
        : vkFormat(fmt) {
        int w = 0, h = 0, ch = 0;
        stbi_uc* raw = stbi_load(filePath.c_str(), &w, &h, &ch, STBI_rgb_alpha);
        LYNN_ASSERT(raw != nullptr && w > 0 && h > 0,
            "TextureCpu", "TextureCpu", "Failed to load texture: " + filePath);
        width = static_cast<uint32_t>(w);
        height = static_cast<uint32_t>(h);
        pixels = std::shared_ptr<uint8_t[]>(raw, [](uint8_t* p) { stbi_image_free(p); });
    }

    TextureCpu TextureCpu::fromMemory(const uint8_t* data, size_t sizeBytes, VkFormat fmt) {
        int w = 0, h = 0, ch = 0;
        stbi_uc* raw = stbi_load_from_memory(
            data, static_cast<int>(sizeBytes), &w, &h, &ch, STBI_rgb_alpha);
        LYNN_ASSERT(raw != nullptr && w > 0 && h > 0,
            "TextureCpu", "fromMemory", "Failed to decode texture from memory buffer.");
        std::shared_ptr<uint8_t[]> px(raw, [](uint8_t* p) { stbi_image_free(p); });
        return TextureCpu(static_cast<uint32_t>(w), static_cast<uint32_t>(h), std::move(px), fmt);
    }

    TextureCpu TextureCpu::fromFloatRgba(uint32_t w, uint32_t h,
                                         const glm::vec4* linearPixels,
                                         VkSamplerAddressMode addrU,
                                         VkSamplerAddressMode addrV,
                                         bool genMips) {
        const size_t n = static_cast<size_t>(w) * h;
        std::shared_ptr<uint8_t[]> raw(new uint8_t[n * 8u]);
        auto* dst = reinterpret_cast<uint64_t*>(raw.get());
        for (size_t i = 0; i < n; ++i) {
            dst[i] = glm::packHalf4x16(linearPixels[i]);
        }
        return TextureCpu(w, h, std::move(raw), VK_FORMAT_R16G16B16A16_SFLOAT, addrU, addrV, genMips);
    }

    Texture::Texture(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags imageUsage,
                     VkImageAspectFlags imageAspect, const TextureParameters& params)
        : width(w), height(h), format(fmt), usage(imageUsage), aspect(imageAspect), parameters(params) {
        mipLevels = 1u;
        if (parameters.generateMipmaps && width > 1u && height > 1u &&
            (aspect & VK_IMAGE_ASPECT_COLOR_BIT) != 0u) {
            VkFormatProperties fmtProps{};
            vkGetPhysicalDeviceFormatProperties(vkPhysicalDevice, format, &fmtProps);
            const VkFormatFeatureFlags needed =
                VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                VK_FORMAT_FEATURE_BLIT_SRC_BIT |
                VK_FORMAT_FEATURE_BLIT_DST_BIT;
            if ((fmtProps.optimalTilingFeatures & needed) == needed) {
                mipLevels = static_cast<uint32_t>(std::floor(std::log2(std::max(width, height)))) + 1u;
                usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            }
        }

        VkImageCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.extent = {width, height, 1u};
        ci.mipLevels = mipLevels;
        ci.arrayLayers = 1u;
        ci.format = format;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ci.usage = usage;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo allocInfo{};
        allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
        LYNN_CHECK_VULKAN(
            vmaCreateImage(vmaAllocator, &ci, &allocInfo, &vkImage, &vmaAllocation, nullptr),
            "Texture::Texture", "vmaCreateImage");

        VkImageViewCreateInfo iv{};
        iv.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        iv.viewType = VK_IMAGE_VIEW_TYPE_2D;
        iv.format = format;
        iv.image = vkImage;
        iv.subresourceRange = {aspect, 0u, mipLevels, 0u, 1u};
        LYNN_CHECK_VULKAN(
            vkCreateImageView(vkDevice, &iv, nullptr, &vkImageView),
            "Texture::Texture", "vkCreateImageView");

        VkSamplerCreateInfo sc{};
        sc.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sc.minFilter = parameters.minFilter;
        sc.magFilter = parameters.magFilter;
        sc.mipmapMode = parameters.mipmapMode;
        sc.addressModeU = parameters.addressModeU;
        sc.addressModeV = parameters.addressModeV;
        sc.addressModeW = parameters.addressModeW;
        sc.anisotropyEnable = parameters.anisotropyEnable;
        sc.maxAnisotropy = std::min(parameters.maxAnisotropy, vkPhysicalDeviceProperties.limits.maxSamplerAnisotropy);
        sc.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
        sc.minLod = 0.0f;
        sc.maxLod = mipLevels > 1u ? static_cast<float>(mipLevels) : 0.0f;
        LYNN_CHECK_VULKAN(
            vkCreateSampler(vkDevice, &sc, nullptr, &vkSampler),
            "Texture::Texture", "vkCreateSampler");
    }

    void Texture::recordCopy(VkCommandBuffer cmd, VkBuffer srcBuffer, VkDeviceSize srcOffset) const {
        auto barrier2 = [&](VkImageLayout oldL, VkImageLayout newL,
                            VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                            VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess,
                            uint32_t baseMip, uint32_t levelCount) {
            VkImageMemoryBarrier2 b{};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            b.srcStageMask = srcStage;
            b.srcAccessMask = srcAccess;
            b.dstStageMask = dstStage;
            b.dstAccessMask = dstAccess;
            b.oldLayout = oldL;
            b.newLayout = newL;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = vkImage;
            b.subresourceRange = {aspect, baseMip, levelCount, 0u, 1u};
            VkDependencyInfo dep{};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.imageMemoryBarrierCount = 1u;
            dep.pImageMemoryBarriers = &b;
            vkCmdPipelineBarrier2(cmd, &dep);
        };

        barrier2(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_PIPELINE_STAGE_2_NONE, 0,
                 VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                 0u, mipLevels);

        VkBufferImageCopy copy{};
        copy.bufferOffset = srcOffset;
        copy.imageSubresource = {aspect, 0u, 0u, 1u};
        copy.imageExtent = {width, height, 1u};
        vkCmdCopyBufferToImage(cmd, srcBuffer, vkImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &copy);

        const VkPipelineStageFlags2 sampledDstStage =
            VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;

        if (mipLevels > 1u) {
            int32_t mipW = static_cast<int32_t>(width);
            int32_t mipH = static_cast<int32_t>(height);

            for (uint32_t i = 1u; i < mipLevels; ++i) {
                barrier2(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                         i - 1u, 1u);

                const int32_t nextW = std::max(1, mipW / 2);
                const int32_t nextH = std::max(1, mipH / 2);
                VkImageBlit blit{};
                blit.srcOffsets[0] = {0, 0, 0};
                blit.srcOffsets[1] = {mipW, mipH, 1};
                blit.srcSubresource = {aspect, i - 1u, 0u, 1u};
                blit.dstOffsets[0] = {0, 0, 0};
                blit.dstOffsets[1] = {nextW, nextH, 1};
                blit.dstSubresource = {aspect, i, 0u, 1u};
                vkCmdBlitImage(cmd,
                    vkImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    vkImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    1u, &blit, VK_FILTER_LINEAR);

                barrier2(VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, parameters.sampledLayout,
                         VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                         sampledDstStage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                         i - 1u, 1u);

                mipW = nextW;
                mipH = nextH;
            }

            barrier2(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, parameters.sampledLayout,
                     VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                     sampledDstStage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                     mipLevels - 1u, 1u);
        } else {
            barrier2(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, parameters.sampledLayout,
                     VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                     sampledDstStage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                     0u, 1u);
        }
    }

    void Texture::destroy() {
        if (vkSampler != VK_NULL_HANDLE) {
            vkDestroySampler(vkDevice, vkSampler, nullptr);
            vkSampler = VK_NULL_HANDLE;
        }
        if (vkImageView != VK_NULL_HANDLE) {
            vkDestroyImageView(vkDevice, vkImageView, nullptr);
            vkImageView = VK_NULL_HANDLE;
        }
        if (vkImage != VK_NULL_HANDLE && vmaAllocation != VK_NULL_HANDLE) {
            vmaDestroyImage(vmaAllocator, vkImage, vmaAllocation);
            vkImage = VK_NULL_HANDLE;
            vmaAllocation = VK_NULL_HANDLE;
        }
    }

} // namespace Lynn::Core
