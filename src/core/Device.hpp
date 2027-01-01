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

        // Optional AAA Streaming Procs (null if extension unsupported)
#ifdef VK_EXT_HOST_IMAGE_COPY_EXTENSION_NAME
        PFN_vkCopyMemoryToImageEXT                              vkCopyMemoryToImageEXT{nullptr};
        PFN_vkTransitionImageLayoutEXT                          vkTransitionImageLayoutEXT{nullptr};
#endif
#ifdef VK_KHR_COPY_MEMORY_INDIRECT_EXTENSION_NAME
        PFN_vkCmdCopyMemoryIndirectKHR                          vkCmdCopyMemoryIndirectKHR{nullptr};
#endif
#ifdef VK_EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION_NAME
        PFN_vkSetDeviceMemoryPriorityEXT                        vkSetDeviceMemoryPriorityEXT{nullptr};
#endif
    };

    inline VkDevice vkDevice{VK_NULL_HANDLE};
    inline RayTracingProcs rtProcs{};

    void createDevice();
    void destroyDevice();

} // namespace Lynn::Core
