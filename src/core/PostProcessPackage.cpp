#include "PostProcessPackage.hpp"
#include "Device.hpp"
#include "PhysicalDevice.hpp"
#include "Swapchain.hpp"
#include "Shader.hpp"

namespace Lynn::Core {

    namespace {
        struct ToneMapPushConstants {
            float    exposure{1.0f};
            uint32_t applyManualSrgb{0u};
            float    bloomIntensity{0.0f};
            float    vignetteStrength{0.0f};
        };

        struct BloomPushConstants {
            float    texelSizeX{0.0f};
            float    texelSizeY{0.0f};
            float    param{1.0f};   // threshold on downsample, filterRadius on upsample
            uint32_t passIndex{0u};
        };

        bool isSrgbFormat(VkFormat fmt) {
            return fmt == VK_FORMAT_B8G8R8A8_SRGB ||
                   fmt == VK_FORMAT_R8G8B8A8_SRGB ||
                   fmt == VK_FORMAT_A8B8G8R8_SRGB_PACK32;
        }

        void transitionImage2(
            VkCommandBuffer cmd,
            VkImage image,
            VkImageLayout oldLayout,
            VkImageLayout newLayout,
            VkPipelineStageFlags2 srcStage,
            VkAccessFlags2 srcAccess,
            VkPipelineStageFlags2 dstStage,
            VkAccessFlags2 dstAccess) {
            VkImageMemoryBarrier2 b{};
            b.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            b.srcStageMask        = srcStage;
            b.srcAccessMask       = srcAccess;
            b.dstStageMask        = dstStage;
            b.dstAccessMask       = dstAccess;
            b.oldLayout           = oldLayout;
            b.newLayout           = newLayout;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image               = image;
            b.subresourceRange    = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};

            VkDependencyInfo dep{};
            dep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.imageMemoryBarrierCount = 1u;
            dep.pImageMemoryBarriers    = &b;
            vkCmdPipelineBarrier2(cmd, &dep);
        }
    }

    PostProcessPackage::PostProcessPackage() {
        VkSamplerCreateInfo sc{};
        sc.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sc.magFilter    = VK_FILTER_LINEAR;
        sc.minFilter    = VK_FILTER_LINEAR;
        sc.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sc.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sc.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sc.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        LYNN_CHECK_VULKAN(vkCreateSampler(vkDevice, &sc, nullptr, &hdrSampler_),
            "PostProcessPackage", "vkCreateSampler");

        createHdrImage();
        createBloomImages();

        for (uint32_t i = 0u; i < BLOOM_MIPS; ++i) {
            const VkImageView& srcView = (i == 0u) ? hdrImageView_ : bloomMips_[i - 1u].view;
            bloomDownSets_[i]
                .addSampledImage(0u, hdrSampler_, srcView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_SHADER_STAGE_COMPUTE_BIT)
                .addStorageImage(1u, bloomMips_[i].view, VK_IMAGE_LAYOUT_GENERAL,
                    VK_SHADER_STAGE_COMPUTE_BIT)
                .addPushConstantRange(VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(BloomPushConstants))
                .build();
        }

        for (uint32_t s = 0u; s < BLOOM_MIPS - 1u; ++s) {
            const uint32_t srcMip = (BLOOM_MIPS - 1u) - s;
            const uint32_t dstMip = srcMip - 1u;
            bloomUpSets_[s]
                .addSampledImage(0u, hdrSampler_, bloomMips_[srcMip].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_SHADER_STAGE_COMPUTE_BIT)
                .addStorageImage(1u, bloomMips_[dstMip].view, VK_IMAGE_LAYOUT_GENERAL,
                    VK_SHADER_STAGE_COMPUTE_BIT)
                .addPushConstantRange(VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(BloomPushConstants))
                .build();
        }

        toneMapDescrSet_
            .addSampledImage(0u, hdrSampler_, hdrImageView_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_SHADER_STAGE_FRAGMENT_BIT)
            .addSampledImage(1u, hdrSampler_, bloomMips_[0].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_SHADER_STAGE_FRAGMENT_BIT)
            .addPushConstantRange(VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(ToneMapPushConstants))
            .build();

        createBloomPipelines();
        createToneMapPipeline();
    }

    PostProcessPackage::~PostProcessPackage() {
        destroyToneMapPipeline();
        destroyBloomPipelines();
        destroyBloomImages();
        destroyHdrImage();
        if (hdrSampler_ != VK_NULL_HANDLE) {
            vkDestroySampler(vkDevice, hdrSampler_, nullptr);
            hdrSampler_ = VK_NULL_HANDLE;
        }
    }

    void PostProcessPackage::createHdrImage() {
        const uint32_t w = std::max(1u, vkExtent2D.width);
        const uint32_t h = std::max(1u, vkExtent2D.height);

        VkImageCreateInfo ci{};
        ci.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType     = VK_IMAGE_TYPE_2D;
        ci.format        = VK_FORMAT_R16G16B16A16_SFLOAT;
        ci.extent        = {w, h, 1u};
        ci.mipLevels     = 1u;
        ci.arrayLayers   = 1u;
        ci.samples       = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling        = VK_IMAGE_TILING_OPTIMAL;
        ci.usage         = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        ci.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        VmaAllocationCreateInfo alloc{};
        alloc.usage = VMA_MEMORY_USAGE_AUTO;
        LYNN_CHECK_VULKAN(
            vmaCreateImage(vmaAllocator, &ci, &alloc, &hdrImage_, &hdrAlloc_, nullptr),
            "PostProcessPackage::createHdrImage", "vmaCreateImage");

        VkImageViewCreateInfo iv{};
        iv.sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        iv.image            = hdrImage_;
        iv.viewType         = VK_IMAGE_VIEW_TYPE_2D;
        iv.format           = VK_FORMAT_R16G16B16A16_SFLOAT;
        iv.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        LYNN_CHECK_VULKAN(
            vkCreateImageView(vkDevice, &iv, nullptr, &hdrImageView_),
            "PostProcessPackage::createHdrImage", "vkCreateImageView");

        hdrLayout_ = VK_IMAGE_LAYOUT_UNDEFINED;
    }

    void PostProcessPackage::destroyHdrImage() {
        if (hdrImageView_ != VK_NULL_HANDLE) {
            vkDestroyImageView(vkDevice, hdrImageView_, nullptr);
            hdrImageView_ = VK_NULL_HANDLE;
        }
        if (hdrImage_ != VK_NULL_HANDLE && hdrAlloc_ != VK_NULL_HANDLE) {
            vmaDestroyImage(vmaAllocator, hdrImage_, hdrAlloc_);
            hdrImage_ = VK_NULL_HANDLE;
            hdrAlloc_ = VK_NULL_HANDLE;
        }
        hdrLayout_ = VK_IMAGE_LAYOUT_UNDEFINED;
    }

    void PostProcessPackage::createBloomImages() {
        uint32_t w = std::max(1u, vkExtent2D.width);
        uint32_t h = std::max(1u, vkExtent2D.height);

        for (uint32_t i = 0u; i < BLOOM_MIPS; ++i) {
            w = std::max(1u, w / 2u);
            h = std::max(1u, h / 2u);

            auto& mip = bloomMips_[i];
            mip.extent = {w, h};
            mip.layout = VK_IMAGE_LAYOUT_UNDEFINED;

            VkImageCreateInfo ci{};
            ci.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ci.imageType     = VK_IMAGE_TYPE_2D;
            ci.format        = VK_FORMAT_R16G16B16A16_SFLOAT;
            ci.extent        = {w, h, 1u};
            ci.mipLevels     = 1u;
            ci.arrayLayers   = 1u;
            ci.samples       = VK_SAMPLE_COUNT_1_BIT;
            ci.tiling        = VK_IMAGE_TILING_OPTIMAL;
            ci.usage         = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            ci.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
            ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

            VmaAllocationCreateInfo alloc{};
            alloc.usage = VMA_MEMORY_USAGE_AUTO;
            LYNN_CHECK_VULKAN(
                vmaCreateImage(vmaAllocator, &ci, &alloc, &mip.image, &mip.alloc, nullptr),
                "PostProcessPackage::createBloomImages", "vmaCreateImage");

            VkImageViewCreateInfo iv{};
            iv.sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            iv.image            = mip.image;
            iv.viewType         = VK_IMAGE_VIEW_TYPE_2D;
            iv.format           = VK_FORMAT_R16G16B16A16_SFLOAT;
            iv.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
            LYNN_CHECK_VULKAN(
                vkCreateImageView(vkDevice, &iv, nullptr, &mip.view),
                "PostProcessPackage::createBloomImages", "vkCreateImageView");
        }
    }

    void PostProcessPackage::destroyBloomImages() {
        for (auto& mip : bloomMips_) {
            if (mip.view != VK_NULL_HANDLE) {
                vkDestroyImageView(vkDevice, mip.view, nullptr);
                mip.view = VK_NULL_HANDLE;
            }
            if (mip.image != VK_NULL_HANDLE && mip.alloc != VK_NULL_HANDLE) {
                vmaDestroyImage(vmaAllocator, mip.image, mip.alloc);
                mip.image = VK_NULL_HANDLE;
                mip.alloc = VK_NULL_HANDLE;
            }
            mip.layout = VK_IMAGE_LAYOUT_UNDEFINED;
        }
    }

    void PostProcessPackage::createBloomPipelines() {
        destroyBloomPipelines();

        auto buildCompute = [](const std::string& path, VkPipelineLayout layout, VkPipeline& outPipe) {
            Shader comp(path);
            VkShaderModule mod = comp.createShaderModule();

            VkPipelineShaderStageCreateInfo stage{};
            stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
            stage.module = mod;
            stage.pName  = "main";

            VkComputePipelineCreateInfo ci{};
            ci.sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            ci.stage  = stage;
            ci.layout = layout;

            LYNN_CHECK_VULKAN(
                vkCreateComputePipelines(vkDevice, VK_NULL_HANDLE, 1u, &ci, nullptr, &outPipe),
                "PostProcessPackage::createBloomPipelines", "vkCreateComputePipelines");

            vkDestroyShaderModule(vkDevice, mod, nullptr);
        };

        buildCompute("shader/bloom_downsample.comp.spv", bloomDownSets_[0].getVkPipelineLayout(), bloomDownPipe_);
        buildCompute("shader/bloom_upsample.comp.spv",   bloomUpSets_[0].getVkPipelineLayout(),   bloomUpPipe_);
    }

    void PostProcessPackage::destroyBloomPipelines() {
        if (bloomUpPipe_ != VK_NULL_HANDLE) {
            vkDestroyPipeline(vkDevice, bloomUpPipe_, nullptr);
            bloomUpPipe_ = VK_NULL_HANDLE;
        }
        if (bloomDownPipe_ != VK_NULL_HANDLE) {
            vkDestroyPipeline(vkDevice, bloomDownPipe_, nullptr);
            bloomDownPipe_ = VK_NULL_HANDLE;
        }
    }

    void PostProcessPackage::createToneMapPipeline() {
        destroyToneMapPipeline();

        Shader vert("shader/post_tonemap.vert.spv");
        Shader frag("shader/post_tonemap.frag.spv");
        VkShaderModule vertMod = vert.createShaderModule();
        VkShaderModule fragMod = frag.createShaderModule();

        std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
        stages[0].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage  = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vertMod;
        stages[0].pName  = "main";
        stages[1].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage  = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fragMod;
        stages[1].pName  = "main";

        VkPipelineVertexInputStateCreateInfo vertexInput{};
        vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

        VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
        inputAssembly.sType    = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineViewportStateCreateInfo viewportState{};
        viewportState.sType         = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        viewportState.viewportCount = 1u;
        viewportState.scissorCount  = 1u;

        std::array<VkDynamicState, 2> dynStates = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dynamicState{};
        dynamicState.sType             = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dynamicState.dynamicStateCount = static_cast<uint32_t>(dynStates.size());
        dynamicState.pDynamicStates    = dynStates.data();

        VkPipelineRasterizationStateCreateInfo raster{};
        raster.sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        raster.polygonMode = VK_POLYGON_MODE_FILL;
        raster.cullMode    = VK_CULL_MODE_NONE;
        raster.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        raster.lineWidth   = 1.0f;

        VkPipelineMultisampleStateCreateInfo msaa{};
        msaa.sType                = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        msaa.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineColorBlendAttachmentState blendAtt{};
        blendAtt.colorWriteMask =
            VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
            VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

        VkPipelineColorBlendStateCreateInfo blend{};
        blend.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        blend.attachmentCount = 1u;
        blend.pAttachments    = &blendAtt;

        pipelineFormat_ = vkSurfaceFormatKHR.format;
        VkPipelineRenderingCreateInfo renderingInfo{};
        renderingInfo.sType                   = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        renderingInfo.colorAttachmentCount    = 1u;
        renderingInfo.pColorAttachmentFormats = &pipelineFormat_;

        VkGraphicsPipelineCreateInfo ci{};
        ci.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        ci.pNext               = &renderingInfo;
        ci.stageCount          = static_cast<uint32_t>(stages.size());
        ci.pStages             = stages.data();
        ci.pVertexInputState   = &vertexInput;
        ci.pInputAssemblyState = &inputAssembly;
        ci.pViewportState      = &viewportState;
        ci.pRasterizationState = &raster;
        ci.pMultisampleState   = &msaa;
        ci.pColorBlendState    = &blend;
        ci.pDynamicState       = &dynamicState;
        ci.layout              = toneMapDescrSet_.getVkPipelineLayout();

        LYNN_CHECK_VULKAN(
            vkCreateGraphicsPipelines(vkDevice, VK_NULL_HANDLE, 1u, &ci, nullptr, &toneMapPipeline_),
            "PostProcessPackage::createToneMapPipeline", "vkCreateGraphicsPipelines");

        vkDestroyShaderModule(vkDevice, fragMod, nullptr);
        vkDestroyShaderModule(vkDevice, vertMod, nullptr);
    }

    void PostProcessPackage::destroyToneMapPipeline() {
        if (toneMapPipeline_ != VK_NULL_HANDLE) {
            vkDestroyPipeline(vkDevice, toneMapPipeline_, nullptr);
            toneMapPipeline_ = VK_NULL_HANDLE;
        }
    }

    void PostProcessPackage::onSwapchainRecreated() {
        destroyBloomImages();
        destroyHdrImage();
        createHdrImage();
        createBloomImages();

        for (auto& ds : bloomDownSets_) {
            ds.updateDescriptorSetWrites();
        }
        for (auto& ds : bloomUpSets_) {
            ds.updateDescriptorSetWrites();
        }
        toneMapDescrSet_.updateDescriptorSetWrites();

        if (pipelineFormat_ != vkSurfaceFormatKHR.format) {
            createToneMapPipeline();
        }
        if (overlayPass_) {
            overlayPass_->onSwapchainRecreated(vkExtent2D, vkSurfaceFormatKHR.format);
        }
    }

    void PostProcessPackage::transitionHdrForRayTracing(VkCommandBuffer cmd) {
        const VkPipelineStageFlags2 srcStage = (hdrLayout_ == VK_IMAGE_LAYOUT_UNDEFINED)
            ? VK_PIPELINE_STAGE_2_NONE
            : (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        const VkAccessFlags2 srcAccess = (hdrLayout_ == VK_IMAGE_LAYOUT_UNDEFINED)
            ? 0
            : VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;

        transitionImage2(
            cmd,
            hdrImage_,
            hdrLayout_,
            VK_IMAGE_LAYOUT_GENERAL,
            srcStage,
            srcAccess,
            VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        hdrLayout_ = VK_IMAGE_LAYOUT_GENERAL;
    }

    void PostProcessPackage::recordToneMapAndPresent(
        uint32_t frameIndex,
        float exposure,
        float bloomIntensity,
        float bloomThreshold,
        const Command& cmd) {
        const VkImage swapImage = swapchain.vkImages[swapchain.imageIndex];
        const VkImageView swapView = swapchain.vkImageViews[swapchain.imageIndex];
        const bool enableBloom = (bloomIntensity > 0.001f);

        // 1. HDR GENERAL (RT write) -> SHADER_READ_ONLY (Compute bloom + Fragment tonemap)
        transitionImage2(
            cmd.vkCommandBuffer,
            hdrImage_,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        hdrLayout_ = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        // 2. Optional 4-mip Compute Kawase HDR Bloom
        if (enableBloom) {
            vkCmdBindPipeline(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, bloomDownPipe_);
            const VkPipelineLayout downLayout = bloomDownSets_[0].getVkPipelineLayout();

            for (uint32_t i = 0u; i < BLOOM_MIPS; ++i) {
                auto& dst = bloomMips_[i];
                const VkExtent2D srcExt = (i == 0u) ? vkExtent2D : bloomMips_[i - 1u].extent;

                const VkPipelineStageFlags2 srcStage = (dst.layout == VK_IMAGE_LAYOUT_UNDEFINED)
                    ? VK_PIPELINE_STAGE_2_NONE
                    : (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
                const VkAccessFlags2 srcAccess = (dst.layout == VK_IMAGE_LAYOUT_UNDEFINED)
                    ? 0
                    : VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;

                transitionImage2(
                    cmd.vkCommandBuffer,
                    dst.image,
                    dst.layout,
                    VK_IMAGE_LAYOUT_GENERAL,
                    srcStage,
                    srcAccess,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
                dst.layout = VK_IMAGE_LAYOUT_GENERAL;

                const VkDescriptorSet ds = bloomDownSets_[i].getVkDescriptorSet(frameIndex);
                vkCmdBindDescriptorSets(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                    downLayout, 0u, 1u, &ds, 0u, nullptr);

                BloomPushConstants bpc{};
                bpc.texelSizeX = 1.0f / static_cast<float>(std::max(1u, srcExt.width));
                bpc.texelSizeY = 1.0f / static_cast<float>(std::max(1u, srcExt.height));
                bpc.param      = bloomThreshold;
                bpc.passIndex  = i;
                vkCmdPushConstants(cmd.vkCommandBuffer, downLayout,
                    VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(BloomPushConstants), &bpc);

                vkCmdDispatch(
                    cmd.vkCommandBuffer,
                    (dst.extent.width  + 7u) / 8u,
                    (dst.extent.height + 7u) / 8u,
                    1u);

                transitionImage2(
                    cmd.vkCommandBuffer,
                    dst.image,
                    VK_IMAGE_LAYOUT_GENERAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
                dst.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            }

            vkCmdBindPipeline(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, bloomUpPipe_);
            const VkPipelineLayout upLayout = bloomUpSets_[0].getVkPipelineLayout();

            for (uint32_t s = 0u; s < BLOOM_MIPS - 1u; ++s) {
                const uint32_t srcMip = (BLOOM_MIPS - 1u) - s;
                const uint32_t dstMip = srcMip - 1u;
                auto& src = bloomMips_[srcMip];
                auto& dst = bloomMips_[dstMip];

                transitionImage2(
                    cmd.vkCommandBuffer,
                    dst.image,
                    dst.layout,
                    VK_IMAGE_LAYOUT_GENERAL,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
                dst.layout = VK_IMAGE_LAYOUT_GENERAL;

                const VkDescriptorSet ds = bloomUpSets_[s].getVkDescriptorSet(frameIndex);
                vkCmdBindDescriptorSets(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                    upLayout, 0u, 1u, &ds, 0u, nullptr);

                BloomPushConstants bpc{};
                bpc.texelSizeX = 1.0f / static_cast<float>(std::max(1u, src.extent.width));
                bpc.texelSizeY = 1.0f / static_cast<float>(std::max(1u, src.extent.height));
                bpc.param      = 1.25f; // tent upsample radius in src texels
                bpc.passIndex  = s;
                vkCmdPushConstants(cmd.vkCommandBuffer, upLayout,
                    VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(BloomPushConstants), &bpc);

                vkCmdDispatch(
                    cmd.vkCommandBuffer,
                    (dst.extent.width  + 7u) / 8u,
                    (dst.extent.height + 7u) / 8u,
                    1u);

                const VkPipelineStageFlags2 nextStage = (dstMip == 0u)
                    ? VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
                    : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                transitionImage2(
                    cmd.vkCommandBuffer,
                    dst.image,
                    VK_IMAGE_LAYOUT_GENERAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    nextStage,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
                dst.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            }
        } else if (bloomMips_[0].layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            // Keep binding 1 in valid SHADER_READ_ONLY_OPTIMAL layout even when bloom is disabled
            transitionImage2(
                cmd.vkCommandBuffer,
                bloomMips_[0].image,
                bloomMips_[0].layout,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_NONE,
                0,
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            bloomMips_[0].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }

        // 3. Swapchain UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL
        transitionImage2(
            cmd.vkCommandBuffer,
            swapImage,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            0,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

        VkRenderingAttachmentInfo colorAtt{};
        colorAtt.sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        colorAtt.imageView   = swapView;
        colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        colorAtt.loadOp      = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        colorAtt.storeOp     = VK_ATTACHMENT_STORE_OP_STORE;

        VkRenderingInfo ri{};
        ri.sType                = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea           = {{0, 0}, vkExtent2D};
        ri.layerCount           = 1u;
        ri.colorAttachmentCount = 1u;
        ri.pColorAttachments    = &colorAtt;

        vkCmdBeginRendering(cmd.vkCommandBuffer, &ri);

        VkViewport vp{};
        vp.width    = static_cast<float>(vkExtent2D.width);
        vp.height   = static_cast<float>(vkExtent2D.height);
        vp.maxDepth = 1.0f;
        vkCmdSetViewport(cmd.vkCommandBuffer, 0u, 1u, &vp);

        VkRect2D scissor{{0, 0}, vkExtent2D};
        vkCmdSetScissor(cmd.vkCommandBuffer, 0u, 1u, &scissor);

        vkCmdBindPipeline(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, toneMapPipeline_);
        const VkDescriptorSet ds = toneMapDescrSet_.getVkDescriptorSet(frameIndex);
        vkCmdBindDescriptorSets(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
            toneMapDescrSet_.getVkPipelineLayout(), 0u, 1u, &ds, 0u, nullptr);

        ToneMapPushConstants pc{};
        pc.exposure         = exposure;
        pc.applyManualSrgb  = isSrgbFormat(vkSurfaceFormatKHR.format) ? 0u : 1u;
        pc.bloomIntensity   = enableBloom ? bloomIntensity : 0.0f;
        pc.vignetteStrength = enableBloom ? 0.18f : 0.0f;
        vkCmdPushConstants(cmd.vkCommandBuffer, toneMapDescrSet_.getVkPipelineLayout(),
            VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(ToneMapPushConstants), &pc);

        vkCmdDraw(cmd.vkCommandBuffer, 3u, 1u, 0u, 0u);
        vkCmdEndRendering(cmd.vkCommandBuffer);

        // 3B. Optional post-tonemap overlay pass seam (future 2D UI / HUD for Game/Loading/Menu worlds)
        if (overlayPass_) {
            overlayPass_->recordOverlay(frameIndex, cmd.vkCommandBuffer, swapView, vkExtent2D);
        }

        // 4. Swapchain COLOR_ATTACHMENT_OPTIMAL -> PRESENT_SRC_KHR
        transitionImage2(
            cmd.vkCommandBuffer,
            swapImage,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
            0);
    }

} // namespace Lynn::Core
