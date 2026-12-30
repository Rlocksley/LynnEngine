#pragma once

#include "Global.hpp"

namespace Lynn {
    struct CameraData {
        glm::vec3 position{0.0f, 0.0f, 5.0f};
        glm::vec3 direction{0.0f, 0.0f, -1.0f};
        float fov{glm::radians(70.0f)};
        float nearClip{0.1f};
        float farClip{1000.0f};
        glm::vec3 up{0.0f, 1.0f, 0.0f};
    };
}
