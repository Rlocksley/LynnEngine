#pragma once

#include "Global.hpp"

namespace Lynn::Core {
    VkSemaphore createSemaphore();
    VkSemaphore createTimelineSemaphore(uint64_t initialValue = 0u);
    void        destroySemaphore(VkSemaphore semaphore);
    void        waitTimelineSemaphore(VkSemaphore semaphore, uint64_t value, uint64_t timeoutNs = UINT64_MAX);
    uint64_t    getTimelineSemaphoreValue(VkSemaphore semaphore);
    void        signalTimelineSemaphore(VkSemaphore semaphore, uint64_t value);
}
