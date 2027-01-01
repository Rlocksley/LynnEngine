#pragma once

#include "Global.hpp"

namespace Lynn::Core {

    struct RayTracingProcs {
        PFN_vkCreateRayTracingPipelinesKHR                      vkCreateRayTracingPipelinesKHR{nullptr};
        PFN_vkGetRayTracingShaderGroupHandlesKHR                vkGetRayTracingShaderGroupHandlesKHR{nullptr};
        PFN_vkCmdTraceRaysKHR                                   vkCmdTraceRaysKHR{nullptr};
        PFN_vkGetClusterAccelerationStructureBuildSizesNV       vkGetClusterAccelerationStructureBuildSizesNV{nullptr};
        PFN_vkCmdBuildClusterAccelerationStructureIndirectNV    vkCmdBuildClusterAccelerationStructureIndirectNV{nullptr};
        PFN_vkGetPartitionedAccelerationStructuresBuildSizesNV  vkGetPartitionedAccelerationStructuresBuildSizesNV{nullptr};
        PFN_vkCmdBuildPartitionedAccelerationStructuresNV       vkCmdBuildPartitionedAccelerationStructuresNV{nullptr};
    };

    inline VkDevice vkDevice{VK_NULL_HANDLE};
    inline RayTracingProcs rtProcs{};

    void createDevice();
    void destroyDevice();

} // namespace Lynn::Core
