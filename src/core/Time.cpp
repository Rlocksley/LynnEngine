#include "Time.hpp"

namespace Lynn::Time {
    void createTime() {
        lastFrameTime = glfwGetTime();
        time = 0.0f;
        deltaTime = 0.0f;
    }

    void updateTime() {
        const double now = glfwGetTime();
        deltaTime = static_cast<float>(std::clamp(now - lastFrameTime, 0.0, 0.1));
        lastFrameTime = now;
        time += deltaTime;
    }
}
