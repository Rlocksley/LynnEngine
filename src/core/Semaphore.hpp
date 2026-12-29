#pragma once

#include "Global.hpp"

namespace Lynn::Core {
    VkSemaphore createSemaphore();
    void destroySemaphore(VkSemaphore semaphore);
}
