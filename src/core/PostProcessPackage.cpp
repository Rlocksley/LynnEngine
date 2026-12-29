#include "PostProcessPackage.hpp"
#include "Device.hpp"
#include "PhysicalDevice.hpp"
#include "Swapchain.hpp"
#include "Shader.hpp"

namespace Lynn::Core {

    namespace {
        struct ToneMapPushConstants {
            float exposure{1.0f};
            uint32_t applyManualSrgb{0u};
        };

        bool isSrgbFormat(VkFormat fmt) {
            return fmt == VK_FORMAT_B8G8R8A8_SRGB ||
                   fmt == VK_FORMAT_R8G8B8A8_SRGB ||
                   fmt == VK_FORMAT_A8B8G8R8_SRGB_PACK32;
        }
    }

    PostProcessPackage::PostProcessPackage() {
        VkSamplerCreateInfo sc{};
        sc.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sc.magFilter = VK_FILTER_NEAREST;
        sc.minFilter = VK_FILTER_NEAREST;
        sc.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sc.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sc.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        LYNN_CHECK_VULKAN(vkCreateSampler(vkDevice, &sc, nullptr, &hdrSampler_),
            "PostProcessPackage", "vkCreateSampler");

        createHdrImage();

        toneMapDescrSet_
            .addSampledImage(0u, hdrSampler_, hdrImageView_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_SHADER_STAGE_FRAGMENT_BIT)
            .addPushConstantRange(VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(ToneMapPushConstants))
            .build();

        createToneMapPipeline();
    }

    PostProcessPackage::~PostProcessPackage() {
        destroyToneMapPipeline();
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
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        ci.extent = {w, h, 1u};
        ci.mipLevels = 1u;
        ci.arrayLayers = 1u;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        VmaAllocationCreateInfo alloc{};
        alloc.usage = VMA_MEMORY_USAGE_AUTO;
        LYNN_CHECK_VULKAN(
            vmaCreateImage(vmaAllocator, &ci, &alloc, &hdrImage_, &hdrAlloc_, nullptr),
            "PostProcessPackage::createHdrImage", "vmaCreateImage");

        VkImageViewCreateInfo iv{};
        iv.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        iv.image = hdrImage_;
        iv.viewType = VK_IMAGE_VIEW_TYPE_2D;
        iv.format = VK_FORMAT_R16G16B16A16_SFLOAT;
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

    void PostProcessPackage::createToneMapPipeline() {
        destroyToneMapPipeline();

        Shader vert("shader/post_tonemap.vert.spv");
        Shader frag("shader/post_tonemap.frag.spv");
        VkShaderModule vertMod = vert.createShaderModule();
        VkShaderModule fragMod = frag.createShaderModule();

        std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vertMod;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fragMod;
        stages[1].pName = "main";

        VkPipelineVertexInputStateCreateInfo vertexInput{};
        vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

        VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
        inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineViewportStateCreateInfo viewportState{};
        viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        viewportState.viewportCount = 1u;
        viewportState.scissorCount = 1u;

        std::array<VkDynamicState, 2> dynStates = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dynamicState{};
        dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dynamicState.dynamicStateCount = static_cast<uint32_t>(dynStates.size());
        dynamicState.pDynamicStates = dynStates.data();

        VkPipelineRasterizationStateCreateInfo raster{};
        raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        raster.polygonMode = VK_POLYGON_MODE_FILL;
        raster.cullMode = VK_CULL_MODE_NONE;
        raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        raster.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo msaa{};
        msaa.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        msaa.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineColorBlendAttachmentState blendAtt{};
        blendAtt.colorWriteMask =
            VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
            VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

        VkPipelineColorBlendStateCreateInfo blend{};
        blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        blend.attachmentCount = 1u;
        blend.pAttachments = &blendAtt;

        pipelineFormat_ = vkSurfaceFormatKHR.format;
        VkPipelineRenderingCreateInfo renderingInfo{};
        renderingInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        renderingInfo.colorAttachmentCount = 1u;
        renderingInfo.pColorAttachmentFormats = &pipelineFormat_;

        VkGraphicsPipelineCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        ci.pNext = &renderingInfo;
        ci.stageCount = static_cast<uint32_t>(stages.size());
        ci.pStages = stages.data();
        ci.pVertexInputState = &vertexInput;
        ci.pInputAssemblyState = &inputAssembly;
        ci.pViewportState = &viewportState;
        ci.pRasterizationState = &raster;
        ci.pMultisampleState = &msaa;
        ci.pColorBlendState = &blend;
        ci.pDynamicState = &dynamicState;
        ci.layout = toneMapDescrSet_.getVkPipelineLayout();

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
        destroyHdrImage();
        createHdrImage();
        toneMapDescrSet_.updateDescriptorSetWrites();
        if (pipelineFormat_ != vkSurfaceFormatKHR.format) {
            createToneMapPipeline();
        }
    }

    void PostProcessPackage::transitionHdrForRayTracing(VkCommandBuffer cmd) {
        VkImageMemoryBarrier2 b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        b.srcStageMask = (hdrLayout_ == VK_IMAGE_LAYOUT_UNDEFINED)
            ? VK_PIPELINE_STAGE_2_NONE
            : VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        b.srcAccessMask = (hdrLayout_ == VK_IMAGE_LAYOUT_UNDEFINED)
            ? 0
            : VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
        b.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        b.oldLayout = hdrLayout_;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = hdrImage_;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};

        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.imageMemoryBarrierCount = 1u;
        dep.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cmd, &dep);
        hdrLayout_ = VK_IMAGE_LAYOUT_GENERAL;
    }

    void PostProcessPackage::recordToneMapAndPresent(uint32_t frameIndex, float exposure, const Command& cmd) {
        const VkImage swapImage = swapchain.vkImages[swapchain.imageIndex];
        const VkImageView swapView = swapchain.vkImageViews[swapchain.imageIndex];

        std::array<VkImageMemoryBarrier2, 2> preBarriers{};
        // HDR GENERAL (RT write) -> SHADER_READ_ONLY (Fragment read)
        preBarriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        preBarriers[0].srcStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
        preBarriers[0].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        preBarriers[0].dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        preBarriers[0].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        preBarriers[0].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        preBarriers[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        preBarriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        preBarriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        preBarriers[0].image = hdrImage_;
        preBarriers[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};

        // Swapchain UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL
        preBarriers[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        preBarriers[1].srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        preBarriers[1].srcAccessMask = 0;
        preBarriers[1].dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        preBarriers[1].dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        preBarriers[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        preBarriers[1].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        preBarriers[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        preBarriers[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        preBarriers[1].image = swapImage;
        preBarriers[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};

        VkDependencyInfo preDep{};
        preDep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        preDep.imageMemoryBarrierCount = static_cast<uint32_t>(preBarriers.size());
        preDep.pImageMemoryBarriers = preBarriers.data();
        vkCmdPipelineBarrier2(cmd.vkCommandBuffer, &preDep);
        hdrLayout_ = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        VkRenderingAttachmentInfo colorAtt{};
        colorAtt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        colorAtt.imageView = swapView;
        colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        colorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        colorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, vkExtent2D};
        ri.layerCount = 1u;
        ri.colorAttachmentCount = 1u;
        ri.pColorAttachments = &colorAtt;

        vkCmdBeginRendering(cmd.vkCommandBuffer, &ri);

        VkViewport vp{};
        vp.width = static_cast<float>(vkExtent2D.width);
        vp.height = static_cast<float>(vkExtent2D.height);
        vp.maxDepth = 1.0f;
        vkCmdSetViewport(cmd.vkCommandBuffer, 0u, 1u, &vp);

        VkRect2D scissor{{0, 0}, vkExtent2D};
        vkCmdSetScissor(cmd.vkCommandBuffer, 0u, 1u, &scissor);

        vkCmdBindPipeline(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, toneMapPipeline_);
        const VkDescriptorSet ds = toneMapDescrSet_.getVkDescriptorSet(frameIndex);
        vkCmdBindDescriptorSets(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
            toneMapDescrSet_.getVkPipelineLayout(), 0u, 1u, &ds, 0u, nullptr);

        ToneMapPushConstants pc{};
        pc.exposure = exposure;
        pc.applyManualSrgb = isSrgbFormat(vkSurfaceFormatKHR.format) ? 0u : 1u;
        vkCmdPushConstants(cmd.vkCommandBuffer, toneMapDescrSet_.getVkPipelineLayout(),
            VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(ToneMapPushConstants), &pc);

        vkCmdDraw(cmd.vkCommandBuffer, 3u, 1u, 0u, 0u);
        vkCmdEndRendering(cmd.vkCommandBuffer);

        // Swapchain COLOR_ATTACHMENT_OPTIMAL -> PRESENT_SRC_KHR
        VkImageMemoryBarrier2 postBarrier{};
        postBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        postBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        postBarrier.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        postBarrier.dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
        postBarrier.dstAccessMask = 0;
        postBarrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        postBarrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        postBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        postBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        postBarrier.image = swapImage;
        postBarrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};

        VkDependencyInfo postDep{};
        postDep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        postDep.imageMemoryBarrierCount = 1u;
        postDep.pImageMemoryBarriers = &postBarrier;
        vkCmdPipelineBarrier2(cmd.vkCommandBuffer, &postDep);
    }

} // namespace Lynn::Core
