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

    TextureCpu TextureCpu::buildLowMipTail(const TextureCpu& src, uint32_t maxDim) {
        if (!src.pixels || src.width == 0u || src.height == 0u) return TextureCpu{};
        if (src.width <= maxDim && src.height <= maxDim) {
            // Shallow share pixels with generateMipmaps=false for fast single-mip base tail
            return TextureCpu(src.width, src.height, src.pixels, src.vkFormat,
                              src.addressModeU, src.addressModeV, /*genMips=*/false);
        }

        const uint32_t bpp = bytesPerPixel(src.vkFormat);
        const float scale  = static_cast<float>(maxDim) / static_cast<float>(std::max(src.width, src.height));
        const uint32_t dstW = std::max(1u, static_cast<uint32_t>(std::round(src.width * scale)));
        const uint32_t dstH = std::max(1u, static_cast<uint32_t>(std::round(src.height * scale)));
        std::shared_ptr<uint8_t[]> dst(new uint8_t[static_cast<size_t>(dstW) * dstH * bpp]);

        if (bpp == 4u) {
            for (uint32_t y = 0u; y < dstH; ++y) {
                const uint32_t sy0 = (y * src.height) / dstH;
                const uint32_t sy1 = std::max(sy0 + 1u, ((y + 1u) * src.height) / dstH);
                for (uint32_t x = 0u; x < dstW; ++x) {
                    const uint32_t sx0 = (x * src.width) / dstW;
                    const uint32_t sx1 = std::max(sx0 + 1u, ((x + 1u) * src.width) / dstW);
                    uint32_t acc[4]{0u, 0u, 0u, 0u};
                    uint32_t cnt = 0u;
                    for (uint32_t sy = sy0; sy < sy1 && sy < src.height; ++sy) {
                        for (uint32_t sx = sx0; sx < sx1 && sx < src.width; ++sx) {
                            const uint8_t* p = src.pixels.get() + (static_cast<size_t>(sy) * src.width + sx) * 4u;
                            acc[0] += p[0]; acc[1] += p[1]; acc[2] += p[2]; acc[3] += p[3];
                            ++cnt;
                        }
                    }
                    cnt = std::max(1u, cnt);
                    uint8_t* out = dst.get() + (static_cast<size_t>(y) * dstW + x) * 4u;
                    out[0] = static_cast<uint8_t>(acc[0] / cnt);
                    out[1] = static_cast<uint8_t>(acc[1] / cnt);
                    out[2] = static_cast<uint8_t>(acc[2] / cnt);
                    out[3] = static_cast<uint8_t>(acc[3] / cnt);
                }
            }
        } else {
            // Point-sample fallback for 16F/32F formats
            for (uint32_t y = 0u; y < dstH; ++y) {
                const uint32_t sy = std::min(src.height - 1u, (y * src.height) / dstH);
                for (uint32_t x = 0u; x < dstW; ++x) {
                    const uint32_t sx = std::min(src.width - 1u, (x * src.width) / dstW);
                    std::memcpy(
                        dst.get() + (static_cast<size_t>(y) * dstW + x) * bpp,
                        src.pixels.get() + (static_cast<size_t>(sy) * src.width + sx) * bpp,
                        bpp);
                }
            }
        }
        return TextureCpu(dstW, dstH, std::move(dst), src.vkFormat,
                          src.addressModeU, src.addressModeV, /*genMips=*/false);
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

        // Enable VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT on single-mip color textures when VK_EXT_host_image_copy is active
#ifdef VK_EXT_HOST_IMAGE_COPY_EXTENSION_NAME
        if (supportsHostImageCopy && mipLevels == 1u && (aspect & VK_IMAGE_ASPECT_COLOR_BIT) != 0u) {
            VkFormatProperties3 fmtProps3{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
            VkFormatProperties2 fmtProps2{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2};
            fmtProps2.pNext = &fmtProps3;
            vkGetPhysicalDeviceFormatProperties2(vkPhysicalDevice, format, &fmtProps2);
            if ((fmtProps3.optimalTilingFeatures & VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT_EXT) != 0u) {
                usage |= VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT;
                hostTransferEnabled = true;
            }
        }
#endif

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

    bool Texture::tryUploadHostImageCopy(const void* pixels, size_t byteSize) const {
#ifdef VK_EXT_HOST_IMAGE_COPY_EXTENSION_NAME
        if (!supportsHostImageCopy || !hostTransferEnabled || !pixels || byteSize == 0u ||
            mipLevels != 1u || !rtProcs.vkTransitionImageLayoutEXT || !rtProcs.vkCopyMemoryToImageEXT) {
            return false;
        }
        VkHostImageLayoutTransitionInfoEXT tr{};
        tr.sType            = VK_STRUCTURE_TYPE_HOST_IMAGE_LAYOUT_TRANSITION_INFO_EXT;
        tr.image            = vkImage;
        tr.oldLayout        = VK_IMAGE_LAYOUT_UNDEFINED;
        tr.newLayout        = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        tr.subresourceRange = {aspect, 0u, 1u, 0u, 1u};
        if (rtProcs.vkTransitionImageLayoutEXT(vkDevice, 1u, &tr) != VK_SUCCESS) {
            return false;
        }

        VkMemoryToImageCopyEXT region{};
        region.sType            = VK_STRUCTURE_TYPE_MEMORY_TO_IMAGE_COPY_EXT;
        region.pHostPointer     = pixels;
        region.memoryRowLength  = 0u;
        region.memoryImageHeight = 0u;
        region.imageSubresource = {aspect, 0u, 0u, 1u};
        region.imageOffset      = {0, 0, 0};
        region.imageExtent      = {width, height, 1u};

        VkCopyMemoryToImageInfoEXT copyInfo{};
        copyInfo.sType          = VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INFO_EXT;
        copyInfo.dstImage       = vkImage;
        copyInfo.dstImageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        copyInfo.regionCount    = 1u;
        copyInfo.pRegions       = &region;
        return rtProcs.vkCopyMemoryToImageEXT(vkDevice, &copyInfo) == VK_SUCCESS;
#else
        (void)pixels; (void)byteSize;
        return false;
#endif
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
