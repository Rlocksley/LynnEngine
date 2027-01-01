#include "PhysicalDevice.hpp"
#include "Instance.hpp"
#include "Surface.hpp"
#include "Window.hpp"

namespace Lynn::Core {

    namespace {
        struct QueueSelection {
            uint32_t graphics{UINT32_MAX};
            uint32_t transfer{UINT32_MAX};
            uint32_t compute{UINT32_MAX};
            bool     dedicatedTransfer{false};
            bool     dedicatedCompute{false};
        };

        bool selectQueueFamilies(VkPhysicalDevice device, QueueSelection& out) {
            uint32_t count = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(device, &count, nullptr);
            if (count == 0) return false;
            std::vector<VkQueueFamilyProperties> props(count);
            vkGetPhysicalDeviceQueueFamilyProperties(device, &count, props.data());

            // 1. Primary Graphics + Compute + Present queue family
            for (uint32_t i = 0; i < count; ++i) {
                const bool graphics = (props[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;
                const bool compute  = (props[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
                VkBool32 present = VK_FALSE;
                vkGetPhysicalDeviceSurfaceSupportKHR(device, i, vkSurfaceKHR, &present);
                if (graphics && compute && present == VK_TRUE) {
                    out.graphics = i;
                    break;
                }
            }
            if (out.graphics == UINT32_MAX) return false;

            // 2. Prefer dedicated Transfer DMA family (TRANSFER && !GRAPHICS && !COMPUTE)
            out.transfer = out.graphics;
            for (uint32_t i = 0; i < count; ++i) {
                if (i == out.graphics) continue;
                const VkQueueFlags f = props[i].queueFlags;
                if ((f & VK_QUEUE_TRANSFER_BIT) && !(f & VK_QUEUE_GRAPHICS_BIT) && !(f & VK_QUEUE_COMPUTE_BIT)) {
                    out.transfer = i;
                    out.dedicatedTransfer = true;
                    break;
                }
            }

            // 3. Prefer dedicated Async Compute family (COMPUTE && !GRAPHICS)
            out.compute = out.graphics;
            for (uint32_t i = 0; i < count; ++i) {
                if (i == out.graphics) continue;
                const VkQueueFlags f = props[i].queueFlags;
                if ((f & VK_QUEUE_COMPUTE_BIT) && !(f & VK_QUEUE_GRAPHICS_BIT)) {
                    out.compute = i;
                    out.dedicatedCompute = true;
                    break;
                }
            }

            return true;
        }

        bool hasExtension(const std::vector<VkExtensionProperties>& exts, const char* name) {
            return std::any_of(exts.begin(), exts.end(), [name](const VkExtensionProperties& e) {
                return std::strcmp(e.extensionName, name) == 0;
            });
        }

        struct OptionalExtSupport {
            bool pipelineLibrary{false};
            bool pipelineLibraryGroupHandles{false};
            bool memoryBudget{false};
            bool memoryPriority{false};
            bool pageableDeviceLocalMemory{false};
            bool hostImageCopy{false};
            bool copyMemoryIndirect{false};
        };

        bool checkExtensions(VkPhysicalDevice device, OptionalExtSupport& opt) {
            uint32_t count = 0;
            vkEnumerateDeviceExtensionProperties(device, nullptr, &count, nullptr);
            std::vector<VkExtensionProperties> available(count);
            vkEnumerateDeviceExtensionProperties(device, nullptr, &count, available.data());

            for (const char* req : requiredDeviceExtensions) {
                if (!hasExtension(available, req)) return false;
            }

            opt.pipelineLibrary = hasExtension(available, VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME);
#ifdef VK_EXT_PIPELINE_LIBRARY_GROUP_HANDLES_EXTENSION_NAME
            opt.pipelineLibraryGroupHandles = opt.pipelineLibrary &&
                hasExtension(available, VK_EXT_PIPELINE_LIBRARY_GROUP_HANDLES_EXTENSION_NAME);
#endif
#ifdef VK_EXT_MEMORY_BUDGET_EXTENSION_NAME
            opt.memoryBudget = hasExtension(available, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
#endif
#ifdef VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME
            opt.memoryPriority = hasExtension(available, VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME);
#endif
#ifdef VK_EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION_NAME
            opt.pageableDeviceLocalMemory = opt.memoryPriority &&
                hasExtension(available, VK_EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION_NAME);
#endif
#ifdef VK_EXT_HOST_IMAGE_COPY_EXTENSION_NAME
            opt.hostImageCopy = hasExtension(available, VK_EXT_HOST_IMAGE_COPY_EXTENSION_NAME);
#endif
#ifdef VK_KHR_COPY_MEMORY_INDIRECT_EXTENSION_NAME
            opt.copyMemoryIndirect = hasExtension(available, VK_KHR_COPY_MEMORY_INDIRECT_EXTENSION_NAME);
#endif
            return true;
        }

        bool checkFeatures(VkPhysicalDevice device, OptionalExtSupport& opt) {
            VkPhysicalDeviceRayTracingInvocationReorderFeaturesNV serFeat{};
            serFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_NV;

            void* tail = &serFeat;

#ifdef VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME
            VkPhysicalDeviceMemoryPriorityFeaturesEXT memPrioFeat{};
            memPrioFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT;
            if (opt.memoryPriority) {
                memPrioFeat.pNext = tail;
                tail = &memPrioFeat;
            }
#endif
#ifdef VK_EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION_NAME
            VkPhysicalDevicePageableDeviceLocalMemoryFeaturesEXT pageableFeat{};
            pageableFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT;
            if (opt.pageableDeviceLocalMemory) {
                pageableFeat.pNext = tail;
                tail = &pageableFeat;
            }
#endif
#ifdef VK_EXT_PIPELINE_LIBRARY_GROUP_HANDLES_EXTENSION_NAME
            VkPhysicalDevicePipelineLibraryGroupHandlesFeaturesEXT pipeLibHandlesFeat{};
            pipeLibHandlesFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_LIBRARY_GROUP_HANDLES_FEATURES_EXT;
            if (opt.pipelineLibraryGroupHandles) {
                pipeLibHandlesFeat.pNext = tail;
                tail = &pipeLibHandlesFeat;
            }
#endif
#ifdef VK_EXT_HOST_IMAGE_COPY_EXTENSION_NAME
            VkPhysicalDeviceHostImageCopyFeaturesEXT hostImgCopyFeat{};
            hostImgCopyFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_FEATURES_EXT;
            if (opt.hostImageCopy) {
                hostImgCopyFeat.pNext = tail;
                tail = &hostImgCopyFeat;
            }
#endif
#ifdef VK_KHR_COPY_MEMORY_INDIRECT_EXTENSION_NAME
            VkPhysicalDeviceCopyMemoryIndirectFeaturesKHR copyMemIndirectFeat{};
            copyMemIndirectFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COPY_MEMORY_INDIRECT_FEATURES_KHR;
            if (opt.copyMemoryIndirect) {
                copyMemIndirectFeat.pNext = tail;
                tail = &copyMemIndirectFeat;
            }
#endif

            VkPhysicalDevicePartitionedAccelerationStructureFeaturesNV ptlasFeat{};
            ptlasFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PARTITIONED_ACCELERATION_STRUCTURE_FEATURES_NV;
            ptlasFeat.pNext = tail;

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

            // Gate optional extensions by their actual reported feature bits
#ifdef VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME
            opt.memoryPriority = opt.memoryPriority && (memPrioFeat.memoryPriority == VK_TRUE);
#endif
#ifdef VK_EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION_NAME
            opt.pageableDeviceLocalMemory = opt.pageableDeviceLocalMemory && opt.memoryPriority &&
                (pageableFeat.pageableDeviceLocalMemory == VK_TRUE);
#endif
#ifdef VK_EXT_PIPELINE_LIBRARY_GROUP_HANDLES_EXTENSION_NAME
            opt.pipelineLibraryGroupHandles = opt.pipelineLibraryGroupHandles &&
                (pipeLibHandlesFeat.pipelineLibraryGroupHandles == VK_TRUE);
#endif
#ifdef VK_EXT_HOST_IMAGE_COPY_EXTENSION_NAME
            opt.hostImageCopy = opt.hostImageCopy && (hostImgCopyFeat.hostImageCopy == VK_TRUE);
#endif
#ifdef VK_KHR_COPY_MEMORY_INDIRECT_EXTENSION_NAME
            opt.copyMemoryIndirect = opt.copyMemoryIndirect && (copyMemIndirectFeat.indirectMemoryCopy == VK_TRUE);
#endif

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

        VkPhysicalDevice bestDevice = VK_NULL_HANDLE;
        QueueSelection bestQueues{};
        OptionalExtSupport bestOpt{};
        int bestScore = -1;

        for (VkPhysicalDevice dev : devices) {
            QueueSelection qs{};
            OptionalExtSupport opt{};
            if (!selectQueueFamilies(dev, qs)) continue;
            if (!hasSurfaceSupport(dev)) continue;
            if (!checkExtensions(dev, opt)) continue;
            if (!checkFeatures(dev, opt)) continue;

            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(dev, &props);
            int score = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 1000 : 100) +
                        (qs.dedicatedTransfer ? 20 : 0) +
                        (qs.dedicatedCompute ? 20 : 0) +
                        (opt.pipelineLibrary ? 10 : 0) +
                        (opt.memoryBudget ? 5 : 0);
            if (score > bestScore) {
                bestScore = score;
                bestDevice = dev;
                bestQueues = qs;
                bestOpt = opt;
            }
        }

        LYNN_ASSERT(bestDevice != VK_NULL_HANDLE,
            "PhysicalDevice", "pickPhysicalDevice",
            "No GPU supports Vulkan 1.3 + CLAS + PTLAS + SER + PositionFetch.");

        vkPhysicalDevice            = bestDevice;
        queueFamilyIndex            = bestQueues.graphics;
        transferQueueFamilyIndex    = bestQueues.transfer;
        computeQueueFamilyIndex     = bestQueues.compute;
        hasDedicatedTransferQueue   = bestQueues.dedicatedTransfer;
        hasDedicatedComputeQueue    = bestQueues.dedicatedCompute;

        supportsPipelineLibrary             = bestOpt.pipelineLibrary;
        supportsPipelineLibraryGroupHandles = bestOpt.pipelineLibraryGroupHandles;
        supportsMemoryBudget                = bestOpt.memoryBudget;
        supportsMemoryPriority              = bestOpt.memoryPriority;
        supportsPageableDeviceLocalMemory   = bestOpt.pageableDeviceLocalMemory;
        supportsHostImageCopy               = bestOpt.hostImageCopy;
        supportsCopyMemoryIndirect          = bestOpt.copyMemoryIndirect;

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

        // Clamp spatial PTLAS partitions to hardware maxPartitionCount minus reserved partitions (HLOD+Dyn+Skel+1)
        const uint32_t maxSpatial = (ptlasProps.maxPartitionCount > 4u)
            ? (ptlasProps.maxPartitionCount - 4u)
            : 64u;
        effectiveSpatialPtlasPartitions = std::min<uint32_t>(256u, maxSpatial);

        refreshSurfaceState();

        #ifdef LYNN_DEBUG
        LYNN_LOGI("PhysicalDevice", "picked",
            std::string(vkPhysicalDeviceProperties.deviceName) +
            " | Queues(G=" + std::to_string(queueFamilyIndex) +
            ", T=" + std::to_string(transferQueueFamilyIndex) + (hasDedicatedTransferQueue ? "[ded]" : "[shared]") +
            ", C=" + std::to_string(computeQueueFamilyIndex) + (hasDedicatedComputeQueue ? "[ded]" : "[shared]") + ")" +
            " | PTLAS(maxPart=" + std::to_string(ptlasProps.maxPartitionCount) +
            ", spatial=" + std::to_string(effectiveSpatialPtlasPartitions) + ")" +
            " | Ext(pipeLib=" + (supportsPipelineLibrary ? "1" : "0") +
            ", grpHnd=" + (supportsPipelineLibraryGroupHandles ? "1" : "0") +
            ", memBudg=" + (supportsMemoryBudget ? "1" : "0") +
            ", memPrio=" + (supportsMemoryPriority ? "1" : "0") +
            ", pageMem=" + (supportsPageableDeviceLocalMemory ? "1" : "0") +
            ", hostImg=" + (supportsHostImageCopy ? "1" : "0") +
            ", copyInd=" + (supportsCopyMemoryIndirect ? "1" : "0") + ")");
        #endif
    }

} // namespace Lynn::Core
