#pragma once

#include "Global.hpp"

namespace Lynn::Core {
    inline std::string windowTitle{"LynnEngine"};
    inline uint32_t    windowWidth{1280u};
    inline uint32_t    windowHeight{800u};
    inline bool        fullscreen{false};
    inline GLFWwindow* pGLFWwindow{nullptr};
    inline std::atomic<bool> framebufferResized{false};

    void createWindow();
    void destroyWindow();
}
