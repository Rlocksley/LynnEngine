#include "ComputePipeline.hpp"
#include "Device.hpp"
#include "Shader.hpp"

namespace Lynn::Core {

    void ComputePipeline::create(VkPipelineLayout pipelineLayout, const ComputePipelineConfig& config) {
        PipelineBase::destroy();
        LYNN_ASSERT(!config.computeShader.empty(), "ComputePipeline", "create", "computeShader path is empty.");

        Shader shader(config.computeShader);
        VkShaderModule mod = shader.createShaderModule();

        VkPipelineShaderStageCreateInfo stage{};
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage.module = mod;
        stage.pName = "main";

        VkComputePipelineCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.stage = stage;
        ci.layout = pipelineLayout;
        ci.basePipelineIndex = -1;

        LYNN_CHECK_VULKAN(
            vkCreateComputePipelines(vkDevice, VK_NULL_HANDLE, 1u, &ci, nullptr, &pipeline_),
            "ComputePipeline::create", "vkCreateComputePipelines");

        vkDestroyShaderModule(vkDevice, mod, nullptr);
    }

} // namespace Lynn::Core
