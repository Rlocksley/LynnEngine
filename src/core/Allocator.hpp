#pragma once

#include "Global.hpp"
#include "vma/vk_mem_alloc.h"

namespace Lynn::Core {

    struct VramStats {
        uint32_t allocationCount{0u};
        uint64_t allocationBytes{0u};
        uint32_t blockCount{0u};
        uint64_t blockBytes{0u};
    };

    struct VramBudgetInfo {
        uint64_t deviceLocalBudgetBytes{0u};
        uint64_t deviceLocalUsageBytes{0u};
        uint64_t deviceLocalHeapSizeBytes{0u};
        bool     exactOsBudget{false};
    };

    inline VmaAllocator vmaAllocator{VK_NULL_HANDLE};
    inline VmaPool      vmaAsStoragePool{VK_NULL_HANDLE}; // Isolated VMA pool for CLAS/PTLAS storage buffers

    void           createAllocator();
    void           destroyAllocator();
    VramStats      getVramStats();
    VramBudgetInfo getDeviceLocalVramBudget();

} // namespace Lynn::Core
