#pragma once

#include "Global.hpp"

namespace Lynn::Core {

    struct RayTracingProcs {
        PFN_vkCreateAccelerationStructureKHR              vkCreateAccelerationStructureKHR{nullptr};
        PFN_vkDestroyAccelerationStructureKHR             vkDestroyAccelerationStructureKHR{nullptr};
        PFN_vkGetAccelerationStructureBuildSizesKHR       vkGetAccelerationStructureBuildSizesKHR{nullptr};
        PFN_vkGetAccelerationStructureDeviceAddressKHR    vkGetAccelerationStructureDeviceAddressKHR{nullptr};
        PFN_vkCmdBuildAccelerationStructuresKHR           vkCmdBuildAccelerationStructuresKHR{nullptr};
        PFN_vkCmdCopyAccelerationStructureKHR             vkCmdCopyAccelerationStructureKHR{nullptr};
        PFN_vkCmdWriteAccelerationStructuresPropertiesKHR vkCmdWriteAccelerationStructuresPropertiesKHR{nullptr};
        PFN_vkCreateRayTracingPipelinesKHR                vkCreateRayTracingPipelinesKHR{nullptr};
        PFN_vkGetRayTracingShaderGroupHandlesKHR          vkGetRayTracingShaderGroupHandlesKHR{nullptr};
        PFN_vkCmdTraceRaysKHR                             vkCmdTraceRaysKHR{nullptr};
    };

    inline VkDevice vkDevice{VK_NULL_HANDLE};
    inline RayTracingProcs rtProcs{};

    void createDevice();
    void destroyDevice();

} // namespace Lynn::Core
