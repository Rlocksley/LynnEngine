#include "Semaphore.hpp"
#include "Device.hpp"

namespace Lynn::Core {
    VkSemaphore createSemaphore() {
        VkSemaphoreCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        VkSemaphore sem = VK_NULL_HANDLE;
        LYNN_CHECK_VULKAN(vkCreateSemaphore(vkDevice, &ci, nullptr, &sem), "createSemaphore", "vkCreateSemaphore");
        return sem;
    }

    void destroySemaphore(VkSemaphore semaphore) {
        if (semaphore != VK_NULL_HANDLE) {
            vkDestroySemaphore(vkDevice, semaphore, nullptr);
        }
    }
}
