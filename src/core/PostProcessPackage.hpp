#pragma once

#include "Global.hpp"
#include "Allocator.hpp"
#include "Command.hpp"
#include "DescriptorSet.hpp"

namespace Lynn::Core {

    // Owns the linear HDR R16G16B16A16_SFLOAT ray tracing output image and executes the
    // VK_KHR_dynamic_rendering ACES Filmic tone-mapping + sRGB present pass directly onto the swapchain.
    class PostProcessPackage {
    public:
        PostProcessPackage();
        ~PostProcessPackage();

        PostProcessPackage(const PostProcessPackage&) = delete;
        PostProcessPackage& operator=(const PostProcessPackage&) = delete;

        void onSwapchainRecreated();

        void transitionHdrForRayTracing(VkCommandBuffer cmd);
        void recordToneMapAndPresent(uint32_t frameIndex, float exposure, const Command& cmd);

        VkImage getHdrImage() const { return hdrImage_; }
        const VkImageView& getHdrImageView() const { return hdrImageView_; }

    private:
        void createHdrImage();
        void destroyHdrImage();
        void createToneMapPipeline();
        void destroyToneMapPipeline();

        VkImage       hdrImage_{VK_NULL_HANDLE};
        VmaAllocation hdrAlloc_{VK_NULL_HANDLE};
        VkImageView   hdrImageView_{VK_NULL_HANDLE};
        VkSampler     hdrSampler_{VK_NULL_HANDLE};
        VkImageLayout hdrLayout_{VK_IMAGE_LAYOUT_UNDEFINED};

        DescriptorSet toneMapDescrSet_;
        VkPipeline    toneMapPipeline_{VK_NULL_HANDLE};
        VkFormat      pipelineFormat_{VK_FORMAT_UNDEFINED};
    };

} // namespace Lynn::Core
