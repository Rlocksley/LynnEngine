#include "Queue.hpp"
#include "Device.hpp"
#include "PhysicalDevice.hpp"

namespace Lynn::Core {
    void getQueue() {
        vkGetDeviceQueue(vkDevice, queueFamilyIndex, 0u, &vkQueue);
        LYNN_ASSERT(vkQueue != VK_NULL_HANDLE, "Queue", "getQueue", "vkGetDeviceQueue returned null.");
    }
}
