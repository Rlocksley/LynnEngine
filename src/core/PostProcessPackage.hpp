#pragma once

#include "Global.hpp"
#include "Allocator.hpp"
#include "Command.hpp"
#include "DescriptorSet.hpp"

namespace Lynn::Core {

    // Clean extension hook for future 2D/UI overlays (e.g. LuEngine-inspired 2D SDF UI
    // for Game, Loading, and Menu worlds) rendered via VK_KHR_dynamic_rendering right after
    // ACES tone-mapping while the swapchain image is in COLOR_ATTACHMENT_OPTIMAL.
    struct IPostToneMapOverlayPass {
        virtual ~IPostToneMapOverlayPass() = default;
        virtual void onSwapchainRecreated(VkExtent2D extent, VkFormat swapchainFormat) = 0;
        virtual void recordOverlay(uint32_t frameIndex, VkCommandBuffer cmd,
                                   VkImageView swapchainView, VkExtent2D extent) = 0;
    };

    // Owns the linear HDR R16G16B16A16_SFLOAT ray tracing output image, an optional 4-mip
    // compute Kawase HDR bloom pyramid, and executes the VK_KHR_dynamic_rendering ACES Filmic
    // tone-mapping + sRGB present pass directly onto the swapchain.
    class PostProcessPackage {
    public:
        static constexpr uint32_t BLOOM_MIPS = 4u;

        PostProcessPackage();
        ~PostProcessPackage();

        PostProcessPackage(const PostProcessPackage&) = delete;
        PostProcessPackage& operator=(const PostProcessPackage&) = delete;

        void onSwapchainRecreated();
        void setOverlayPass(IPostToneMapOverlayPass* overlay) { overlayPass_ = overlay; }
        IPostToneMapOverlayPass* getOverlayPass() const { return overlayPass_; }

        void transitionHdrForRayTracing(VkCommandBuffer cmd);
        void recordToneMapAndPresent(
            uint32_t frameIndex,
            float exposure,
            float bloomIntensity,
            float bloomThreshold,
            const Command& cmd);

        VkImage getHdrImage() const { return hdrImage_; }
        const VkImageView& getHdrImageView() const { return hdrImageView_; }

    private:
        struct BloomMip {
            VkImage       image{VK_NULL_HANDLE};
            VmaAllocation alloc{VK_NULL_HANDLE};
            VkImageView   view{VK_NULL_HANDLE};
            VkExtent2D    extent{1u, 1u};
            VkImageLayout layout{VK_IMAGE_LAYOUT_UNDEFINED};
        };

        void createHdrImage();
        void destroyHdrImage();
        void createBloomImages();
        void destroyBloomImages();
        void createBloomPipelines();
        void destroyBloomPipelines();
        void createToneMapPipeline();
        void destroyToneMapPipeline();

        VkImage       hdrImage_{VK_NULL_HANDLE};
        VmaAllocation hdrAlloc_{VK_NULL_HANDLE};
        VkImageView   hdrImageView_{VK_NULL_HANDLE};
        VkSampler     hdrSampler_{VK_NULL_HANDLE};
        VkImageLayout hdrLayout_{VK_IMAGE_LAYOUT_UNDEFINED};

        std::array<BloomMip, BLOOM_MIPS>           bloomMips_{};
        std::array<DescriptorSet, BLOOM_MIPS>      bloomDownSets_{};
        std::array<DescriptorSet, BLOOM_MIPS - 1u> bloomUpSets_{};
        VkPipeline                                 bloomDownPipe_{VK_NULL_HANDLE};
        VkPipeline                                 bloomUpPipe_{VK_NULL_HANDLE};

        DescriptorSet toneMapDescrSet_;
        VkPipeline    toneMapPipeline_{VK_NULL_HANDLE};
        VkFormat      pipelineFormat_{VK_FORMAT_UNDEFINED};
        IPostToneMapOverlayPass* overlayPass_{nullptr};
    };

} // namespace Lynn::Core
