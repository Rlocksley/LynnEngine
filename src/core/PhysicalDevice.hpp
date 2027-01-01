#pragma once

#include "Global.hpp"

namespace Lynn::Core {

    inline VkPhysicalDevice vkPhysicalDevice{VK_NULL_HANDLE};
    inline uint32_t queueFamilyIndex{UINT32_MAX};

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

    inline bool supportsPipelineLibrary{false};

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

    void pickPhysicalDevice();
    void refreshSurfaceState();

} // namespace Lynn::Core
