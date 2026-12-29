#include "Core.hpp"

namespace Lynn::Core {

    void createCore() {
        createWindow();
        Time::createTime();
        Input::createInput();

        createInstance();
        createSurface();
        pickPhysicalDevice();
        createDevice();
        getQueue();
        createAllocator();
        createSwapchain();
    }

    void destroyCore() {
        if (vkDevice != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(vkDevice);
        }
        destroySwapchain();
        destroyAllocator();
        destroyDevice();
        destroySurface();
        destroyInstance();
        destroyWindow();
    }

    bool updateCore() {
        glfwPollEvents();
        Time::updateTime();
        return !glfwWindowShouldClose(pGLFWwindow);
    }

    void recreateSwapchain() {
        int width = 0, height = 0;
        glfwGetFramebufferSize(pGLFWwindow, &width, &height);
        while (width == 0 || height == 0) {
            glfwWaitEvents();
            glfwGetFramebufferSize(pGLFWwindow, &width, &height);
            if (glfwWindowShouldClose(pGLFWwindow)) {
                return;
            }
        }

        windowWidth  = static_cast<uint32_t>(width);
        windowHeight = static_cast<uint32_t>(height);

        LYNN_CHECK_VULKAN(vkDeviceWaitIdle(vkDevice), "recreateSwapchain", "vkDeviceWaitIdle");
        destroySwapchain();
        refreshSurfaceState();
        createSwapchain();
        framebufferResized.store(false, std::memory_order_release);
    }

} // namespace Lynn::Core
