#pragma once

#include "Global.hpp"

namespace Lynn::Core {
    class PipelineBase {
    public:
        PipelineBase() = default;
        virtual ~PipelineBase() { destroy(); }

        PipelineBase(const PipelineBase&) = delete;
        PipelineBase& operator=(const PipelineBase&) = delete;

        VkPipeline getVkPipeline() const { return pipeline_; }

        VkPipeline detach() {
            VkPipeline old = pipeline_;
            pipeline_ = VK_NULL_HANDLE;
            return old;
        }

        void destroy();

    protected:
        VkPipeline pipeline_{VK_NULL_HANDLE};
    };
}
