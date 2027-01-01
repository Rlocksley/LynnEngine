#pragma once

#include "Global.hpp"
#include "Allocator.hpp"

namespace Lynn::Core {

    struct TextureCpu {
        uint32_t width{0u};
        uint32_t height{0u};
        std::shared_ptr<uint8_t[]> pixels{nullptr};
        VkFormat vkFormat{VK_FORMAT_R8G8B8A8_SRGB};
        VkSamplerAddressMode addressModeU{VK_SAMPLER_ADDRESS_MODE_REPEAT};
        VkSamplerAddressMode addressModeV{VK_SAMPLER_ADDRESS_MODE_REPEAT};
        bool generateMipmaps{true};

        TextureCpu() = default;
        TextureCpu(uint32_t w, uint32_t h, std::shared_ptr<uint8_t[]> px,
                   VkFormat fmt = VK_FORMAT_R8G8B8A8_SRGB,
                   VkSamplerAddressMode addrU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
                   VkSamplerAddressMode addrV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
                   bool genMips = true);
        explicit TextureCpu(const std::string& filePath,
                            VkFormat fmt = VK_FORMAT_R8G8B8A8_SRGB);

        static TextureCpu fromMemory(const uint8_t* data, size_t sizeBytes,
                                     VkFormat fmt = VK_FORMAT_R8G8B8A8_SRGB);

        // Packs linear float RGBA pixels into IEEE-754 half-floats (VK_FORMAT_R16G16B16A16_SFLOAT, 8 bytes/px).
        static TextureCpu fromFloatRgba(uint32_t w, uint32_t h,
                                        const glm::vec4* linearPixels,
                                        VkSamplerAddressMode addrU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
                                        VkSamplerAddressMode addrV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
                                        bool genMips = true);

        // Box-filter downsamples RGBA8 / RGBA16F texture to <= maxDim (e.g. 64x64) for instant Tier 5 mip-tail residency.
        static TextureCpu buildLowMipTail(const TextureCpu& src, uint32_t maxDim = 64u);

        static uint32_t bytesPerPixel(VkFormat fmt) {
            switch (fmt) {
                case VK_FORMAT_R16G16B16A16_SFLOAT:
                case VK_FORMAT_R16G16B16A16_UNORM:
                    return 8u;
                case VK_FORMAT_R32G32B32A32_SFLOAT:
                    return 16u;
                default:
                    return 4u;
            }
        }

        size_t byteSize() const {
            return static_cast<size_t>(width) * height * bytesPerPixel(vkFormat);
        }
    };

    struct TextureParameters {
        VkImageLayout sampledLayout{VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkFilter minFilter{VK_FILTER_LINEAR};
        VkFilter magFilter{VK_FILTER_LINEAR};
        VkSamplerMipmapMode mipmapMode{VK_SAMPLER_MIPMAP_MODE_LINEAR};
        VkBool32 anisotropyEnable{VK_TRUE};
        float maxAnisotropy{16.0f};
        bool generateMipmaps{false};
        VkSamplerAddressMode addressModeU{VK_SAMPLER_ADDRESS_MODE_REPEAT};
        VkSamplerAddressMode addressModeV{VK_SAMPLER_ADDRESS_MODE_REPEAT};
        VkSamplerAddressMode addressModeW{VK_SAMPLER_ADDRESS_MODE_REPEAT};
    };

    struct Texture {
        uint32_t width{0u};
        uint32_t height{0u};
        uint32_t mipLevels{1u};
        VkImage vkImage{VK_NULL_HANDLE};
        VkFormat format{VK_FORMAT_UNDEFINED};
        VkImageUsageFlags usage{0u};
        VkImageAspectFlags aspect{VK_IMAGE_ASPECT_COLOR_BIT};
        VmaAllocation vmaAllocation{VK_NULL_HANDLE};
        VkImageView vkImageView{VK_NULL_HANDLE};
        VkSampler vkSampler{VK_NULL_HANDLE};
        bool     hostTransferEnabled{false};
        TextureParameters parameters{};

        Texture() = default;
        Texture(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags imageUsage,
                VkImageAspectFlags imageAspect = VK_IMAGE_ASPECT_COLOR_BIT,
                const TextureParameters& params = {});
        ~Texture() { destroy(); }

        Texture(const Texture&) = delete;
        Texture& operator=(const Texture&) = delete;

        // Direct CPU->GPU upload via VK_EXT_host_image_copy (zero staging buffer, zero queue submit).
        // Returns true if uploaded on host; returns false if caller should fall back to recordCopy().
        bool tryUploadHostImageCopy(const void* pixels, size_t byteSize) const;
        void recordCopy(VkCommandBuffer cmd, VkBuffer srcBuffer, VkDeviceSize srcOffset = 0u) const;
        void destroy();
    };

} // namespace Lynn::Core
