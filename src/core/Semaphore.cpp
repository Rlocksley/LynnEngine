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

    VkSemaphore createTimelineSemaphore(uint64_t initialValue) {
        VkSemaphoreTypeCreateInfo typeInfo{};
        typeInfo.sType         = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        typeInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        typeInfo.initialValue  = initialValue;

        VkSemaphoreCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        ci.pNext = &typeInfo;

        VkSemaphore sem = VK_NULL_HANDLE;
        LYNN_CHECK_VULKAN(vkCreateSemaphore(vkDevice, &ci, nullptr, &sem),
            "createTimelineSemaphore", "vkCreateSemaphore");
        return sem;
    }

    void destroySemaphore(VkSemaphore semaphore) {
        if (semaphore != VK_NULL_HANDLE) {
            vkDestroySemaphore(vkDevice, semaphore, nullptr);
        }
    }

    void waitTimelineSemaphore(VkSemaphore semaphore, uint64_t value, uint64_t timeoutNs) {
        if (semaphore == VK_NULL_HANDLE || value == 0u) return;
        VkSemaphoreWaitInfo wi{};
        wi.sType          = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = 1u;
        wi.pSemaphores    = &semaphore;
        wi.pValues        = &value;
        LYNN_CHECK_VULKAN(vkWaitSemaphores(vkDevice, &wi, timeoutNs),
            "waitTimelineSemaphore", "vkWaitSemaphores");
    }

    uint64_t getTimelineSemaphoreValue(VkSemaphore semaphore) {
        if (semaphore == VK_NULL_HANDLE) return 0u;
        uint64_t val = 0u;
        LYNN_CHECK_VULKAN(vkGetSemaphoreCounterValue(vkDevice, semaphore, &val),
            "getTimelineSemaphoreValue", "vkGetSemaphoreCounterValue");
        return val;
    }

    void signalTimelineSemaphore(VkSemaphore semaphore, uint64_t value) {
        if (semaphore == VK_NULL_HANDLE) return;
        VkSemaphoreSignalInfo si{};
        si.sType     = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
        si.semaphore = semaphore;
        si.value     = value;
        LYNN_CHECK_VULKAN(vkSignalSemaphore(vkDevice, &si),
            "signalTimelineSemaphore", "vkSignalSemaphore");
    }
}
