#pragma once

#include "Global.hpp"

namespace Lynn::Core {
    VkFence createFence(VkFenceCreateFlags flags = 0);
    void destroyFence(VkFence fence);
}
