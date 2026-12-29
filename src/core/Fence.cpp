#include "Fence.hpp"
#include "Device.hpp"

namespace Lynn::Core {
    VkFence createFence(VkFenceCreateFlags flags) {
        VkFenceCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        ci.flags = flags;
        VkFence fence = VK_NULL_HANDLE;
        LYNN_CHECK_VULKAN(vkCreateFence(vkDevice, &ci, nullptr, &fence), "createFence", "vkCreateFence");
        return fence;
    }

    void destroyFence(VkFence fence) {
        if (fence != VK_NULL_HANDLE) {
            vkDestroyFence(vkDevice, fence, nullptr);
        }
    }
}
