#include "Queue.hpp"
#include "Device.hpp"
#include "PhysicalDevice.hpp"

namespace Lynn::Core {
    void getQueue() {
        vkGetDeviceQueue(vkDevice, queueFamilyIndex, 0u, &vkQueue);
        LYNN_ASSERT(vkQueue != VK_NULL_HANDLE, "Queue", "getQueue", "vkGetDeviceQueue(graphics) returned null.");

        if (hasDedicatedTransferQueue) {
            vkGetDeviceQueue(vkDevice, transferQueueFamilyIndex, 0u, &vkTransferQueue);
            LYNN_ASSERT(vkTransferQueue != VK_NULL_HANDLE, "Queue", "getQueue", "vkGetDeviceQueue(transfer) returned null.");
        } else {
            vkTransferQueue = vkQueue;
        }

        if (hasDedicatedComputeQueue) {
            vkGetDeviceQueue(vkDevice, computeQueueFamilyIndex, 0u, &vkAsyncComputeQueue);
            LYNN_ASSERT(vkAsyncComputeQueue != VK_NULL_HANDLE, "Queue", "getQueue", "vkGetDeviceQueue(compute) returned null.");
        } else {
            vkAsyncComputeQueue = vkQueue;
        }
    }
}
