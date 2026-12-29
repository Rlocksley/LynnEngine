#include "Allocator.hpp"
#include "Instance.hpp"
#include "PhysicalDevice.hpp"
#include "Device.hpp"

#define VMA_IMPLEMENTATION
#include "vma/vk_mem_alloc.h"

namespace Lynn::Core {

    void createAllocator() {
        VmaAllocatorCreateInfo createInfo{};
        createInfo.vulkanApiVersion = VK_API_VERSION_1_3;
        createInfo.instance = vkInstance;
        createInfo.physicalDevice = vkPhysicalDevice;
        createInfo.device = vkDevice;
        // Thread-safe VMA (omits EXTERNALLY_SYNCHRONIZED_BIT) + BDA enabled for RT buffers/AS
        createInfo.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;

        LYNN_CHECK_VULKAN(
            vmaCreateAllocator(&createInfo, &vmaAllocator),
            "createAllocator", "vmaCreateAllocator");

        // Create an isolated VmaPool exclusively for VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR
        // buffers so BLAS/TLAS memory never shares pages with SBT or general SSBO/staging allocations.
        VkBufferCreateInfo sampleAsBuf{};
        sampleAsBuf.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        sampleAsBuf.size = 4096u;
        sampleAsBuf.usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        sampleAsBuf.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo sampleAlloc{};
        sampleAlloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

        uint32_t asMemTypeIndex = 0u;
        LYNN_CHECK_VULKAN(
            vmaFindMemoryTypeIndexForBufferInfo(vmaAllocator, &sampleAsBuf, &sampleAlloc, &asMemTypeIndex),
            "createAllocator", "vmaFindMemoryTypeIndexForBufferInfo(AS)");

        VmaPoolCreateInfo poolInfo{};
        poolInfo.memoryTypeIndex = asMemTypeIndex;
        poolInfo.minAllocationAlignment = 256u;
        LYNN_CHECK_VULKAN(
            vmaCreatePool(vmaAllocator, &poolInfo, &vmaAsStoragePool),
            "createAllocator", "vmaCreatePool(AS)");

        #ifdef LYNN_DEBUG
        LYNN_LOGI("Allocator", "created", "VMA (BDA + thread-safe + isolated AS pool)");
        #endif
    }

    void destroyAllocator() {
        if (vmaAsStoragePool != VK_NULL_HANDLE) {
            vmaDestroyPool(vmaAllocator, vmaAsStoragePool);
            vmaAsStoragePool = VK_NULL_HANDLE;
        }
        if (vmaAllocator != VK_NULL_HANDLE) {
            #ifdef LYNN_DEBUG
            const VramStats stats = getVramStats();
            if (stats.allocationCount > 0) {
                LYNN_LOGW("Allocator", "destroyAllocator",
                    "Leaked VMA allocations: count=" + std::to_string(stats.allocationCount) +
                    " bytes=" + std::to_string(stats.allocationBytes));
            }
            #endif
            vmaDestroyAllocator(vmaAllocator);
            vmaAllocator = VK_NULL_HANDLE;
        }
    }

    VramStats getVramStats() {
        VramStats out{};
        if (vmaAllocator == VK_NULL_HANDLE) return out;
        VmaTotalStatistics total{};
        vmaCalculateStatistics(vmaAllocator, &total);
        out.allocationCount = total.total.statistics.allocationCount;
        out.allocationBytes = total.total.statistics.allocationBytes;
        out.blockCount      = total.total.statistics.blockCount;
        out.blockBytes      = total.total.statistics.blockBytes;
        return out;
    }

} // namespace Lynn::Core
