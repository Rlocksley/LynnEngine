#include "Surface.hpp"
#include "Instance.hpp"
#include "Window.hpp"

namespace Lynn::Core {
    void createSurface() {
        LYNN_CHECK_VULKAN(
            glfwCreateWindowSurface(vkInstance, pGLFWwindow, nullptr, &vkSurfaceKHR),
            "createSurface", "glfwCreateWindowSurface");
    }

    void destroySurface() {
        if (vkSurfaceKHR != VK_NULL_HANDLE) {
            vkDestroySurfaceKHR(vkInstance, vkSurfaceKHR, nullptr);
            vkSurfaceKHR = VK_NULL_HANDLE;
        }
    }
}
