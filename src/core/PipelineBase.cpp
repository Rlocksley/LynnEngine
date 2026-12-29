#include "PipelineBase.hpp"
#include "Device.hpp"

namespace Lynn::Core {
    void PipelineBase::destroy() {
        if (pipeline_ != VK_NULL_HANDLE) {
            vkDestroyPipeline(vkDevice, pipeline_, nullptr);
            pipeline_ = VK_NULL_HANDLE;
        }
    }
}
