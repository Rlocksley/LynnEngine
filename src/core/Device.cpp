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

        // Strict policy: zero VK_NV_* vendor extensions
        for (const char* ext : enabledExtensions) {
            LYNN_ASSERT(std::strncmp(ext, "VK_NV_", 6) != 0,
                "Device", "createDevice", "VK_NV_* vendor extensions are forbidden.");
        }

        VkPhysicalDeviceRayQueryFeaturesKHR rayQueryFeat{};
        rayQueryFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
        rayQueryFeat.rayQuery = VK_TRUE;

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

        loadProc(rtProcs.vkCreateAccelerationStructureKHR,              "vkCreateAccelerationStructureKHR");
        loadProc(rtProcs.vkDestroyAccelerationStructureKHR,             "vkDestroyAccelerationStructureKHR");
        loadProc(rtProcs.vkGetAccelerationStructureBuildSizesKHR,       "vkGetAccelerationStructureBuildSizesKHR");
        loadProc(rtProcs.vkGetAccelerationStructureDeviceAddressKHR,    "vkGetAccelerationStructureDeviceAddressKHR");
        loadProc(rtProcs.vkCmdBuildAccelerationStructuresKHR,           "vkCmdBuildAccelerationStructuresKHR");
        loadProc(rtProcs.vkCmdCopyAccelerationStructureKHR,             "vkCmdCopyAccelerationStructureKHR");
        loadProc(rtProcs.vkCmdWriteAccelerationStructuresPropertiesKHR, "vkCmdWriteAccelerationStructuresPropertiesKHR");
        loadProc(rtProcs.vkCreateRayTracingPipelinesKHR,                "vkCreateRayTracingPipelinesKHR");
        loadProc(rtProcs.vkGetRayTracingShaderGroupHandlesKHR,          "vkGetRayTracingShaderGroupHandlesKHR");
        loadProc(rtProcs.vkCmdTraceRaysKHR,                             "vkCmdTraceRaysKHR");

        #ifdef LYNN_DEBUG
        LYNN_LOGI("Device", "created", "Vulkan 1.3 + KHR RT procs loaded");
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
