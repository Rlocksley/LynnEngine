#include "PhysicalDevice.hpp"
#include "Instance.hpp"
#include "Surface.hpp"
#include "Window.hpp"

namespace Lynn::Core {

    namespace {
        bool findGraphicsComputePresentQueue(VkPhysicalDevice device, uint32_t& outFamily) {
            uint32_t count = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(device, &count, nullptr);
            if (count == 0) return false;
            std::vector<VkQueueFamilyProperties> props(count);
            vkGetPhysicalDeviceQueueFamilyProperties(device, &count, props.data());

            for (uint32_t i = 0; i < count; ++i) {
                const bool graphics = (props[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;
                const bool compute  = (props[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
                VkBool32 present = VK_FALSE;
                vkGetPhysicalDeviceSurfaceSupportKHR(device, i, vkSurfaceKHR, &present);
                if (graphics && compute && present == VK_TRUE) {
                    outFamily = i;
                    return true;
                }
            }
            return false;
        }

        bool hasExtension(const std::vector<VkExtensionProperties>& exts, const char* name) {
            return std::any_of(exts.begin(), exts.end(), [name](const VkExtensionProperties& e) {
                return std::strcmp(e.extensionName, name) == 0;
            });
        }

        bool hasAllRequiredExtensions(VkPhysicalDevice device, bool& outHasPipelineLib) {
            uint32_t count = 0;
            vkEnumerateDeviceExtensionProperties(device, nullptr, &count, nullptr);
            std::vector<VkExtensionProperties> available(count);
            vkEnumerateDeviceExtensionProperties(device, nullptr, &count, available.data());

            for (const char* req : requiredDeviceExtensions) {
                if (!hasExtension(available, req)) return false;
            }
            outHasPipelineLib = hasExtension(available, VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME);
            return true;
        }

        bool hasAllRequiredFeatures(VkPhysicalDevice device) {
            VkPhysicalDeviceRayTracingInvocationReorderFeaturesNV serFeat{};
            serFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_NV;

            VkPhysicalDevicePartitionedAccelerationStructureFeaturesNV ptlasFeat{};
            ptlasFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PARTITIONED_ACCELERATION_STRUCTURE_FEATURES_NV;
            ptlasFeat.pNext = &serFeat;

            VkPhysicalDeviceClusterAccelerationStructureFeaturesNV clasFeat{};
            clasFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_FEATURES_NV;
            clasFeat.pNext = &ptlasFeat;

            VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR posFetchFeat{};
            posFetchFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR;
            posFetchFeat.pNext = &clasFeat;

            VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR rtMaint1Feat{};
            rtMaint1Feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR;
            rtMaint1Feat.pNext = &posFetchFeat;

            VkPhysicalDeviceRayQueryFeaturesKHR rayQueryFeat{};
            rayQueryFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
            rayQueryFeat.pNext = &rtMaint1Feat;

            VkPhysicalDeviceRayTracingPipelineFeaturesKHR rtPipeFeat{};
            rtPipeFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR;
            rtPipeFeat.pNext = &rayQueryFeat;

            VkPhysicalDeviceAccelerationStructureFeaturesKHR accelFeat{};
            accelFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
            accelFeat.pNext = &rtPipeFeat;

            VkPhysicalDeviceVulkan13Features vk13{};
            vk13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
            vk13.pNext = &accelFeat;

            VkPhysicalDeviceVulkan12Features vk12{};
            vk12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
            vk12.pNext = &vk13;

            VkPhysicalDeviceFeatures2 feat2{};
            feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            feat2.pNext = &vk12;

            vkGetPhysicalDeviceFeatures2(device, &feat2);

            return feat2.features.samplerAnisotropy &&
                   feat2.features.shaderInt64 &&
                   vk12.bufferDeviceAddress &&
                   vk12.descriptorIndexing &&
                   vk12.runtimeDescriptorArray &&
                   vk12.shaderSampledImageArrayNonUniformIndexing &&
                   vk12.descriptorBindingSampledImageUpdateAfterBind &&
                   vk12.descriptorBindingPartiallyBound &&
                   vk12.scalarBlockLayout &&
                   vk12.timelineSemaphore &&
                   vk12.shaderInt8 &&
                   vk12.storageBuffer8BitAccess &&
                   vk13.dynamicRendering &&
                   vk13.synchronization2 &&
                   vk13.maintenance4 &&
                   accelFeat.accelerationStructure &&
                   rtPipeFeat.rayTracingPipeline &&
                   rayQueryFeat.rayQuery &&
                   rtMaint1Feat.rayTracingMaintenance1 &&
                   posFetchFeat.rayTracingPositionFetch &&
                   clasFeat.clusterAccelerationStructure &&
                   ptlasFeat.partitionedAccelerationStructure &&
                   serFeat.rayTracingInvocationReorder;
        }

        bool hasSurfaceSupport(VkPhysicalDevice device) {
            uint32_t fmtCount = 0, modeCount = 0;
            vkGetPhysicalDeviceSurfaceFormatsKHR(device, vkSurfaceKHR, &fmtCount, nullptr);
            vkGetPhysicalDeviceSurfacePresentModesKHR(device, vkSurfaceKHR, &modeCount, nullptr);
            return fmtCount > 0 && modeCount > 0;
        }

        void pickSurfaceFormat() {
            uint32_t count = 0;
            vkGetPhysicalDeviceSurfaceFormatsKHR(vkPhysicalDevice, vkSurfaceKHR, &count, nullptr);
            std::vector<VkSurfaceFormatKHR> formats(count);
            vkGetPhysicalDeviceSurfaceFormatsKHR(vkPhysicalDevice, vkSurfaceKHR, &count, formats.data());

            for (const auto& f : formats) {
                if (f.format == VK_FORMAT_B8G8R8A8_SRGB && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                    vkSurfaceFormatKHR = f;
                    return;
                }
            }
            for (const auto& f : formats) {
                if (f.format == VK_FORMAT_B8G8R8A8_UNORM && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                    vkSurfaceFormatKHR = f;
                    return;
                }
            }
            vkSurfaceFormatKHR = formats[0];
        }

        void pickPresentMode() {
            uint32_t count = 0;
            vkGetPhysicalDeviceSurfacePresentModesKHR(vkPhysicalDevice, vkSurfaceKHR, &count, nullptr);
            std::vector<VkPresentModeKHR> modes(count);
            vkGetPhysicalDeviceSurfacePresentModesKHR(vkPhysicalDevice, vkSurfaceKHR, &count, modes.data());

            vkPresentModeKHR = VK_PRESENT_MODE_FIFO_KHR;
            for (const auto m : modes) {
                if (m == VK_PRESENT_MODE_MAILBOX_KHR) {
                    vkPresentModeKHR = VK_PRESENT_MODE_MAILBOX_KHR;
                    return;
                }
            }
        }

        void chooseExtent() {
            vkGetPhysicalDeviceSurfaceCapabilitiesKHR(vkPhysicalDevice, vkSurfaceKHR, &vkSurfaceCapabilitiesKHR);
            if (vkSurfaceCapabilitiesKHR.currentExtent.width != UINT32_MAX &&
                vkSurfaceCapabilitiesKHR.currentExtent.height != UINT32_MAX) {
                vkExtent2D = vkSurfaceCapabilitiesKHR.currentExtent;
                return;
            }
            int w = 0, h = 0;
            glfwGetFramebufferSize(pGLFWwindow, &w, &h);
            vkExtent2D.width = std::clamp(
                static_cast<uint32_t>(w),
                vkSurfaceCapabilitiesKHR.minImageExtent.width,
                vkSurfaceCapabilitiesKHR.maxImageExtent.width);
            vkExtent2D.height = std::clamp(
                static_cast<uint32_t>(h),
                vkSurfaceCapabilitiesKHR.minImageExtent.height,
                vkSurfaceCapabilitiesKHR.maxImageExtent.height);
        }
    }

    void refreshSurfaceState() {
        pickSurfaceFormat();
        pickPresentMode();
        chooseExtent();
    }

    void pickPhysicalDevice() {
        uint32_t count = 0;
        vkEnumeratePhysicalDevices(vkInstance, &count, nullptr);
        LYNN_ASSERT(count > 0, "PhysicalDevice", "pickPhysicalDevice", "No Vulkan physical devices found.");

        std::vector<VkPhysicalDevice> devices(count);
        vkEnumeratePhysicalDevices(vkInstance, &count, devices.data());

        // Prefer discrete GPU with full Vulkan 1.3 + KHR RT support
        VkPhysicalDevice bestDevice = VK_NULL_HANDLE;
        uint32_t bestQueue = UINT32_MAX;
        bool bestPipelineLib = false;
        int bestScore = -1;

        for (VkPhysicalDevice dev : devices) {
            uint32_t qFamily = UINT32_MAX;
            bool hasPipeLib = false;
            if (!findGraphicsComputePresentQueue(dev, qFamily)) continue;
            if (!hasSurfaceSupport(dev)) continue;
            if (!hasAllRequiredExtensions(dev, hasPipeLib)) continue;
            if (!hasAllRequiredFeatures(dev)) continue;

            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(dev, &props);
            int score = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 1000 : 100) +
                        (hasPipeLib ? 10 : 0);
            if (score > bestScore) {
                bestScore = score;
                bestDevice = dev;
                bestQueue = qFamily;
                bestPipelineLib = hasPipeLib;
            }
        }

        LYNN_ASSERT(bestDevice != VK_NULL_HANDLE,
            "PhysicalDevice", "pickPhysicalDevice",
            "No GPU supports Vulkan 1.3 + CLAS (VK_NV_cluster_acceleration_structure) + PTLAS (VK_NV_partitioned_acceleration_structure) + SER + PositionFetch.");

        vkPhysicalDevice = bestDevice;
        queueFamilyIndex = bestQueue;
        supportsPipelineLibrary = bestPipelineLib;

        vkGetPhysicalDeviceMemoryProperties(vkPhysicalDevice, &vkPhysicalDeviceMemoryProperties);

        serProps = {};
        serProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_PROPERTIES_NV;
        ptlasProps = {};
        ptlasProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PARTITIONED_ACCELERATION_STRUCTURE_PROPERTIES_NV;
        ptlasProps.pNext = &serProps;
        clasProps = {};
        clasProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_PROPERTIES_NV;
        clasProps.pNext = &ptlasProps;
        rtPipelineProps = {};
        rtPipelineProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR;
        rtPipelineProps.pNext = &clasProps;
        accelStructProps = {};
        accelStructProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;
        accelStructProps.pNext = &rtPipelineProps;

        VkPhysicalDeviceProperties2 props2{};
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = &accelStructProps;
        vkGetPhysicalDeviceProperties2(vkPhysicalDevice, &props2);
        vkPhysicalDeviceProperties = props2.properties;

        refreshSurfaceState();

        #ifdef LYNN_DEBUG
        LYNN_LOGI("PhysicalDevice", "picked",
            std::string(vkPhysicalDeviceProperties.deviceName) +
            " | handleSize=" + std::to_string(rtPipelineProps.shaderGroupHandleSize) +
            " baseAlign=" + std::to_string(rtPipelineProps.shaderGroupBaseAlignment) +
            " scratchAlign=" + std::to_string(accelStructProps.minAccelerationStructureScratchOffsetAlignment) +
            " | CLAS(maxV=" + std::to_string(clasProps.maxVerticesPerCluster) +
            ",maxT=" + std::to_string(clasProps.maxTrianglesPerCluster) +
            ",cAlign=" + std::to_string(clasProps.clusterByteAlignment) +
            ",tAlign=" + std::to_string(clasProps.clusterTemplateByteAlignment) +
            ",bAlign=" + std::to_string(clasProps.clusterBottomLevelByteAlignment) +
            ",sAlign=" + std::to_string(clasProps.clusterScratchByteAlignment) + ")" +
            " | PTLAS(maxPart=" + std::to_string(ptlasProps.maxPartitionCount) + ")" +
            " | SER(hint=" + std::to_string(static_cast<uint32_t>(serProps.rayTracingInvocationReorderReorderingHint)) + ")" +
            " pipelineLibrary=" + (supportsPipelineLibrary ? "YES" : "NO"));
        #endif
    }

} // namespace Lynn::Core
