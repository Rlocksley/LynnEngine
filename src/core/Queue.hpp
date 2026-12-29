#pragma once

#include "Global.hpp"

namespace Lynn::Core {
    inline VkQueue    vkQueue{VK_NULL_HANDLE};
    inline std::mutex vkQueueMutex{}; // Dual-World ready queue submission guard

    void getQueue();
}
