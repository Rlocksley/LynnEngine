#include "Device.hpp"
#include "PhysicalDevice.hpp"

namespace Lynn::Core {

    void createDevice() {
        const float priority = 1.0f;
        VkDeviceQueueCreateInfo queueInfo{};
        queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queueInfo.queueFamilyIndex = queueFamilyIndex;
        queueInfo.queueCount = 1u;
        queueInfo.pQueuePriorities = &priority;

        std::vector<const char*> enabledExtensions = requiredDeviceExtensions;
        if (supportsPipelineLibrary) {
            enabledExtensions.push_back(VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME);
        }

        VkPhysicalDeviceRayTracingInvocationReorderFeaturesNV serFeat{};
        serFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_NV;
        serFeat.rayTracingInvocationReorder = VK_TRUE;

        VkPhysicalDevicePartitionedAccelerationStructureFeaturesNV ptlasFeat{};
        ptlasFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PARTITIONED_ACCELERATION_STRUCTURE_FEATURES_NV;
        ptlasFeat.partitionedAccelerationStructure = VK_TRUE;
        ptlasFeat.pNext = &serFeat;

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
        createInfo.queueCreateInfoCount = 1u;
        createInfo.pQueueCreateInfos = &queueInfo;
        createInfo.enabledExtensionCount = static_cast<uint32_t>(enabledExtensions.size());
        createInfo.ppEnabledExtensionNames = enabledExtensions.data();

        LYNN_CHECK_VULKAN(
            vkCreateDevice(vkPhysicalDevice, &createInfo, nullptr, &vkDevice),
            "createDevice", "vkCreateDevice");

        auto loadProc = [](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(vkGetDeviceProcAddr(vkDevice, name));
            LYNN_ASSERT(fn != nullptr, "Device", "loadProc", std::string("Missing KHR RT proc: ") + name);
        };

        loadProc(rtProcs.vkCreateRayTracingPipelinesKHR,                   "vkCreateRayTracingPipelinesKHR");
        loadProc(rtProcs.vkGetRayTracingShaderGroupHandlesKHR,             "vkGetRayTracingShaderGroupHandlesKHR");
        loadProc(rtProcs.vkCmdTraceRaysKHR,                                "vkCmdTraceRaysKHR");
        loadProc(rtProcs.vkGetClusterAccelerationStructureBuildSizesNV,    "vkGetClusterAccelerationStructureBuildSizesNV");
        loadProc(rtProcs.vkCmdBuildClusterAccelerationStructureIndirectNV, "vkCmdBuildClusterAccelerationStructureIndirectNV");
        loadProc(rtProcs.vkGetPartitionedAccelerationStructuresBuildSizesNV, "vkGetPartitionedAccelerationStructuresBuildSizesNV");
        loadProc(rtProcs.vkCmdBuildPartitionedAccelerationStructuresNV,    "vkCmdBuildPartitionedAccelerationStructuresNV");

        #ifdef LYNN_DEBUG
        LYNN_LOGI("Device", "created", "Vulkan 1.3 + CLAS + PTLAS + SER + PositionFetch procs loaded");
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
