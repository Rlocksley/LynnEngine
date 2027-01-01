#pragma once

#include "Global.hpp"

namespace Lynn::Core {

    enum class QueueRole : uint8_t {
        Graphics     = 0,
        Transfer     = 1,
        AsyncCompute = 2
    };

    inline VkPhysicalDevice vkPhysicalDevice{VK_NULL_HANDLE};
    inline uint32_t queueFamilyIndex{UINT32_MAX};          // Graphics + Compute + Present
    inline uint32_t transferQueueFamilyIndex{UINT32_MAX};  // Dedicated DMA Transfer (or fallback to graphics)
    inline uint32_t computeQueueFamilyIndex{UINT32_MAX};   // Dedicated Async Compute (or fallback to graphics)
    inline bool     hasDedicatedTransferQueue{false};
    inline bool     hasDedicatedComputeQueue{false};

    inline VkSurfaceFormatKHR vkSurfaceFormatKHR{};
    inline VkPresentModeKHR   vkPresentModeKHR{VK_PRESENT_MODE_FIFO_KHR};
    inline VkExtent2D         vkExtent2D{1280u, 800u};
    inline VkSurfaceCapabilitiesKHR vkSurfaceCapabilitiesKHR{};

    inline VkPhysicalDeviceProperties vkPhysicalDeviceProperties{};
    inline VkPhysicalDeviceMemoryProperties vkPhysicalDeviceMemoryProperties{};
    inline VkPhysicalDeviceRayTracingPipelinePropertiesKHR rtPipelineProps{};
    inline VkPhysicalDeviceAccelerationStructurePropertiesKHR accelStructProps{};
    inline VkPhysicalDeviceClusterAccelerationStructurePropertiesNV clasProps{};
    inline VkPhysicalDevicePartitionedAccelerationStructurePropertiesNV ptlasProps{};
    inline VkPhysicalDeviceRayTracingInvocationReorderPropertiesNV serProps{};

    // Verified optional AAA streaming extensions (detected per physical device)
    inline bool supportsPipelineLibrary{false};
    inline bool supportsPipelineLibraryGroupHandles{false};
    inline bool supportsMemoryBudget{false};
    inline bool supportsMemoryPriority{false};
    inline bool supportsPageableDeviceLocalMemory{false};
    inline bool supportsHostImageCopy{false};
    inline bool supportsCopyMemoryIndirect{false};

    // Runtime-clamped spatial PTLAS partition count (up to 256 static spatial cells + HLOD + Dynamic + Skeleton)
    inline uint32_t effectiveSpatialPtlasPartitions{64u};

    inline const std::vector<const char*> requiredDeviceExtensions = {
        VK_KHR_SWAPCHAIN_EXTENSION_NAME,
        VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
        VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
        VK_KHR_RAY_QUERY_EXTENSION_NAME,
        VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME,
        VK_KHR_RAY_TRACING_POSITION_FETCH_EXTENSION_NAME,
        VK_NV_CLUSTER_ACCELERATION_STRUCTURE_EXTENSION_NAME,
        VK_NV_PARTITIONED_ACCELERATION_STRUCTURE_EXTENSION_NAME,
        VK_NV_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME
    };

    inline uint32_t getQueueFamilyForRole(QueueRole role) noexcept {
        switch (role) {
            case QueueRole::Transfer:     return transferQueueFamilyIndex;
            case QueueRole::AsyncCompute: return computeQueueFamilyIndex;
            case QueueRole::Graphics:
            default:                      return queueFamilyIndex;
        }
    }

    void pickPhysicalDevice();
    void refreshSurfaceState();

} // namespace Lynn::Core
