#pragma once

#include "Global.hpp"
#include "PhysicalDevice.hpp"

namespace Lynn::Core {
    inline VkQueue    vkQueue{VK_NULL_HANDLE};                // Primary Graphics + Compute + Present
    inline VkQueue    vkTransferQueue{VK_NULL_HANDLE};        // Dedicated Async Transfer DMA (or vkQueue)
    inline VkQueue    vkAsyncComputeQueue{VK_NULL_HANDLE};    // Dedicated Async Compute (or vkQueue)

    inline std::mutex vkQueueMutex{};                         // Guards vkQueue submissions & present
    inline std::mutex vkTransferQueueMutex{};                 // Guards vkTransferQueue when dedicated
    inline std::mutex vkAsyncComputeQueueMutex{};             // Guards vkAsyncComputeQueue when dedicated

    inline VkQueue getQueueForRole(QueueRole role) noexcept {
        switch (role) {
            case QueueRole::Transfer:     return vkTransferQueue;
            case QueueRole::AsyncCompute: return vkAsyncComputeQueue;
            case QueueRole::Graphics:
            default:                      return vkQueue;
        }
    }

    inline std::mutex& getQueueMutexForRole(QueueRole role) noexcept {
        if (role == QueueRole::Transfer && hasDedicatedTransferQueue) {
            return vkTransferQueueMutex;
        }
        if (role == QueueRole::AsyncCompute && hasDedicatedComputeQueue) {
            return vkAsyncComputeQueueMutex;
        }
        return vkQueueMutex;
    }

    void getQueue();
} // namespace Lynn::Core
