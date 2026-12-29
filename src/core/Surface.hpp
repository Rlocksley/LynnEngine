#pragma once

#include "Global.hpp"

namespace Lynn::Core {
    inline VkSurfaceKHR vkSurfaceKHR{VK_NULL_HANDLE};

    void createSurface();
    void destroySurface();
}
