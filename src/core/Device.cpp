#include "Device.hpp"
#include "PhysicalDevice.hpp"

namespace Lynn::Core {

    void createDevice() {
        const float priority = 1.0f;

        // Collect unique queue families (Graphics, Dedicated Transfer DMA, Dedicated Async Compute)
        std::vector<uint32_t> uniqueFamilies;
        auto addUnique = [&](uint32_t fam) {
            if (std::find(uniqueFamilies.begin(), uniqueFamilies.end(), fam) == uniqueFamilies.end()) {
                uniqueFamilies.push_back(fam);
            }
        };
        addUnique(queueFamilyIndex);
        addUnique(transferQueueFamilyIndex);
        addUnique(computeQueueFamilyIndex);

        std::vector<VkDeviceQueueCreateInfo> queueInfos;
        queueInfos.reserve(uniqueFamilies.size());
        for (uint32_t fam : uniqueFamilies) {
            VkDeviceQueueCreateInfo qi{};
            qi.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            qi.queueFamilyIndex = fam;
            qi.queueCount       = 1u;
            qi.pQueuePriorities = &priority;
            queueInfos.push_back(qi);
        }

        std::vector<const char*> enabledExtensions = requiredDeviceExtensions;
        if (supportsPipelineLibrary) {
            enabledExtensions.push_back(VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME);
        }
#ifdef VK_EXT_PIPELINE_LIBRARY_GROUP_HANDLES_EXTENSION_NAME
        if (supportsPipelineLibraryGroupHandles) {
            enabledExtensions.push_back(VK_EXT_PIPELINE_LIBRARY_GROUP_HANDLES_EXTENSION_NAME);
        }
#endif
#ifdef VK_EXT_MEMORY_BUDGET_EXTENSION_NAME
        if (supportsMemoryBudget) {
            enabledExtensions.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
        }
#endif
#ifdef VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME
        if (supportsMemoryPriority) {
            enabledExtensions.push_back(VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME);
        }
#endif
#ifdef VK_EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION_NAME
        if (supportsPageableDeviceLocalMemory) {
            enabledExtensions.push_back(VK_EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION_NAME);
        }
#endif
#ifdef VK_EXT_HOST_IMAGE_COPY_EXTENSION_NAME
        if (supportsHostImageCopy) {
            enabledExtensions.push_back(VK_EXT_HOST_IMAGE_COPY_EXTENSION_NAME);
        }
#endif
#ifdef VK_KHR_COPY_MEMORY_INDIRECT_EXTENSION_NAME
        if (supportsCopyMemoryIndirect) {
            enabledExtensions.push_back(VK_KHR_COPY_MEMORY_INDIRECT_EXTENSION_NAME);
        }
#endif

        VkPhysicalDeviceRayTracingInvocationReorderFeaturesNV serFeat{};
        serFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_NV;
        serFeat.rayTracingInvocationReorder = VK_TRUE;

        void* tail = &serFeat;

#ifdef VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME
        VkPhysicalDeviceMemoryPriorityFeaturesEXT memPrioFeat{};
        memPrioFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT;
        memPrioFeat.memoryPriority = VK_TRUE;
        if (supportsMemoryPriority) {
            memPrioFeat.pNext = tail;
            tail = &memPrioFeat;
        }
#endif
#ifdef VK_EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION_NAME
        VkPhysicalDevicePageableDeviceLocalMemoryFeaturesEXT pageableFeat{};
        pageableFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT;
        pageableFeat.pageableDeviceLocalMemory = VK_TRUE;
        if (supportsPageableDeviceLocalMemory) {
            pageableFeat.pNext = tail;
            tail = &pageableFeat;
        }
#endif
#ifdef VK_EXT_PIPELINE_LIBRARY_GROUP_HANDLES_EXTENSION_NAME
        VkPhysicalDevicePipelineLibraryGroupHandlesFeaturesEXT pipeLibHandlesFeat{};
        pipeLibHandlesFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_LIBRARY_GROUP_HANDLES_FEATURES_EXT;
        pipeLibHandlesFeat.pipelineLibraryGroupHandles = VK_TRUE;
        if (supportsPipelineLibraryGroupHandles) {
            pipeLibHandlesFeat.pNext = tail;
            tail = &pipeLibHandlesFeat;
        }
#endif
#ifdef VK_EXT_HOST_IMAGE_COPY_EXTENSION_NAME
        VkPhysicalDeviceHostImageCopyFeaturesEXT hostImgCopyFeat{};
        hostImgCopyFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_FEATURES_EXT;
        hostImgCopyFeat.hostImageCopy = VK_TRUE;
        if (supportsHostImageCopy) {
            hostImgCopyFeat.pNext = tail;
            tail = &hostImgCopyFeat;
        }
#endif
#ifdef VK_KHR_COPY_MEMORY_INDIRECT_EXTENSION_NAME
        VkPhysicalDeviceCopyMemoryIndirectFeaturesKHR copyMemIndirectFeat{};
        copyMemIndirectFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COPY_MEMORY_INDIRECT_FEATURES_KHR;
        copyMemIndirectFeat.indirectMemoryCopy = VK_TRUE;
        if (supportsCopyMemoryIndirect) {
            copyMemIndirectFeat.pNext = tail;
            tail = &copyMemIndirectFeat;
        }
#endif

        VkPhysicalDevicePartitionedAccelerationStructureFeaturesNV ptlasFeat{};
        ptlasFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PARTITIONED_ACCELERATION_STRUCTURE_FEATURES_NV;
        ptlasFeat.partitionedAccelerationStructure = VK_TRUE;
        ptlasFeat.pNext = tail;

        VkPhysicalDeviceClusterAccelerationStructureFeaturesNV clasFeat{};
        clasFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_FEATURES_NV;
        clasFeat.clusterAccelerationStructure = VK_TRUE;
        clasFeat.pNext = &ptlasFeat;

        VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR posFetchFeat{};
        posFetchFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR;
        posFetchFeat.rayTracingPositionFetch = VK_TRUE;
        posFetchFeat.pNext = &clasFeat;

        VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR rtMaint1Feat{};
        rtMaint1Feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR;
        rtMaint1Feat.rayTracingMaintenance1 = VK_TRUE;
        rtMaint1Feat.pNext = &posFetchFeat;

        VkPhysicalDeviceRayQueryFeaturesKHR rayQueryFeat{};
        rayQueryFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
        rayQueryFeat.rayQuery = VK_TRUE;
        rayQueryFeat.pNext = &rtMaint1Feat;

        VkPhysicalDeviceRayTracingPipelineFeaturesKHR rtPipeFeat{};
        rtPipeFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR;
        rtPipeFeat.rayTracingPipeline = VK_TRUE;
        rtPipeFeat.pNext = &rayQueryFeat;

        VkPhysicalDeviceAccelerationStructureFeaturesKHR accelFeat{};
        accelFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
        accelFeat.accelerationStructure = VK_TRUE;
        accelFeat.pNext = &rtPipeFeat;

        VkPhysicalDeviceVulkan13Features vk13{};
        vk13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        vk13.dynamicRendering = VK_TRUE;
        vk13.synchronization2 = VK_TRUE;
        vk13.maintenance4 = VK_TRUE;
        vk13.pNext = &accelFeat;

        VkPhysicalDeviceVulkan12Features vk12{};
        vk12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        vk12.bufferDeviceAddress = VK_TRUE;
        vk12.descriptorIndexing = VK_TRUE;
        vk12.runtimeDescriptorArray = VK_TRUE;
        vk12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
        vk12.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
        vk12.descriptorBindingPartiallyBound = VK_TRUE;
        vk12.scalarBlockLayout = VK_TRUE;
        vk12.timelineSemaphore = VK_TRUE;
        vk12.shaderInt8 = VK_TRUE;
        vk12.storageBuffer8BitAccess = VK_TRUE;
        vk12.pNext = &vk13;

        VkPhysicalDeviceFeatures2 feat2{};
        feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        feat2.features.samplerAnisotropy = VK_TRUE;
        feat2.features.shaderInt64 = VK_TRUE;
        feat2.pNext = &vk12;

        VkDeviceCreateInfo createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        createInfo.pNext = &feat2;
        createInfo.queueCreateInfoCount = static_cast<uint32_t>(queueInfos.size());
        createInfo.pQueueCreateInfos = queueInfos.data();
        createInfo.enabledExtensionCount = static_cast<uint32_t>(enabledExtensions.size());
        createInfo.ppEnabledExtensionNames = enabledExtensions.data();

        LYNN_CHECK_VULKAN(
            vkCreateDevice(vkPhysicalDevice, &createInfo, nullptr, &vkDevice),
            "createDevice", "vkCreateDevice");

        auto loadProc = [](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(vkGetDeviceProcAddr(vkDevice, name));
            LYNN_ASSERT(fn != nullptr, "Device", "loadProc", std::string("Missing required proc: ") + name);
        };
        auto loadOptionalProc = [](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(vkGetDeviceProcAddr(vkDevice, name));
        };

        loadProc(rtProcs.vkCreateRayTracingPipelinesKHR,                     "vkCreateRayTracingPipelinesKHR");
        loadProc(rtProcs.vkGetRayTracingShaderGroupHandlesKHR,               "vkGetRayTracingShaderGroupHandlesKHR");
        loadProc(rtProcs.vkCmdTraceRaysKHR,                                  "vkCmdTraceRaysKHR");
        loadProc(rtProcs.vkGetClusterAccelerationStructureBuildSizesNV,      "vkGetClusterAccelerationStructureBuildSizesNV");
        loadProc(rtProcs.vkCmdBuildClusterAccelerationStructureIndirectNV,   "vkCmdBuildClusterAccelerationStructureIndirectNV");
        loadProc(rtProcs.vkGetPartitionedAccelerationStructuresBuildSizesNV, "vkGetPartitionedAccelerationStructuresBuildSizesNV");
        loadProc(rtProcs.vkCmdBuildPartitionedAccelerationStructuresNV,      "vkCmdBuildPartitionedAccelerationStructuresNV");

#ifdef VK_EXT_HOST_IMAGE_COPY_EXTENSION_NAME
        if (supportsHostImageCopy) {
            loadOptionalProc(rtProcs.vkCopyMemoryToImageEXT,     "vkCopyMemoryToImageEXT");
            loadOptionalProc(rtProcs.vkTransitionImageLayoutEXT, "vkTransitionImageLayoutEXT");
            if (!rtProcs.vkCopyMemoryToImageEXT || !rtProcs.vkTransitionImageLayoutEXT) {
                supportsHostImageCopy = false;
            }
        }
#endif
#ifdef VK_KHR_COPY_MEMORY_INDIRECT_EXTENSION_NAME
        if (supportsCopyMemoryIndirect) {
            loadOptionalProc(rtProcs.vkCmdCopyMemoryIndirectKHR, "vkCmdCopyMemoryIndirectKHR");
            if (!rtProcs.vkCmdCopyMemoryIndirectKHR) {
                supportsCopyMemoryIndirect = false;
            }
        }
#endif
#ifdef VK_EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION_NAME
        if (supportsPageableDeviceLocalMemory) {
            loadOptionalProc(rtProcs.vkSetDeviceMemoryPriorityEXT, "vkSetDeviceMemoryPriorityEXT");
        }
#endif

        #ifdef LYNN_DEBUG
        LYNN_LOGI("Device", "created",
            "Vulkan 1.3 + MultiQueue(" + std::to_string(uniqueFamilies.size()) +
            ") + CLAS + PTLAS + SER + PositionFetch + Streaming Extensions loaded");
        #endif
    }

    void destroyDevice() {
        if (vkDevice != VK_NULL_HANDLE) {
            vkDestroyDevice(vkDevice, nullptr);
            vkDevice = VK_NULL_HANDLE;
            rtProcs = {};
        }
    }

} // namespace Lynn::Core
