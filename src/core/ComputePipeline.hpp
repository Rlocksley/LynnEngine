#pragma once

#include "PipelineBase.hpp"
#include "PipelineConfig.hpp"

namespace Lynn::Core {
    class ComputePipeline : public PipelineBase {
    public:
        ComputePipeline() = default;
        ~ComputePipeline() override = default;

        void create(VkPipelineLayout pipelineLayout, const ComputePipelineConfig& config);
    };
}
