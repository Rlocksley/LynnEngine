#include "Window.hpp"

namespace Lynn::Core {

    namespace {
        void framebufferResizeCallback(GLFWwindow*, int, int) {
            framebufferResized.store(true, std::memory_order_release);
        }
    }

    void createWindow() {
        LYNN_ASSERT(glfwInit() == GLFW_TRUE, "Window", "createWindow", "glfwInit failed.");
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);

        if (fullscreen) {
            GLFWmonitor* monitor = glfwGetPrimaryMonitor();
            const GLFWvidmode* mode = monitor ? glfwGetVideoMode(monitor) : nullptr;
            LYNN_ASSERT(mode != nullptr, "Window", "createWindow", "Failed to get primary monitor video mode.");
            windowWidth  = static_cast<uint32_t>(mode->width);
            windowHeight = static_cast<uint32_t>(mode->height);
            pGLFWwindow = glfwCreateWindow(mode->width, mode->height, windowTitle.c_str(), monitor, nullptr);
        } else {
            glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);
            pGLFWwindow = glfwCreateWindow(
                static_cast<int>(windowWidth),
                static_cast<int>(windowHeight),
                windowTitle.c_str(),
                nullptr,
                nullptr);
        }

        LYNN_ASSERT(pGLFWwindow != nullptr, "Window", "createWindow", "glfwCreateWindow failed.");

        glfwSetFramebufferSizeCallback(pGLFWwindow, framebufferResizeCallback);
        glfwShowWindow(pGLFWwindow);
        glfwFocusWindow(pGLFWwindow);
        glfwSetInputMode(pGLFWwindow, GLFW_STICKY_KEYS, GLFW_TRUE);

        #ifdef LYNN_DEBUG
        LYNN_LOGI("Window", "created", std::to_string(windowWidth) + "x" + std::to_string(windowHeight));
        #endif
    }

    void destroyWindow() {
        if (pGLFWwindow != nullptr) {
            glfwDestroyWindow(pGLFWwindow);
            pGLFWwindow = nullptr;
        }
        glfwTerminate();
    }

} // namespace Lynn::Core
