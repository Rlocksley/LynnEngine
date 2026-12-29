#pragma once

#include "Global.hpp"

namespace Lynn {

    enum class LightType : uint32_t {
        Point       = 0u,
        Spot        = 1u,
        Directional = 2u
    };

    namespace Component {
        struct Light {
            LightType type{LightType::Point};
            glm::vec3 color{1.0f, 1.0f, 1.0f};
            float intensity{1.0f};
            float range{25.0f};
            float innerConeCos{0.9f};
            float outerConeCos{0.8f};
            float sourceRadius{0.0f};
            bool  castShadows{true};
        };

        struct LightGpuDirty {};
    }

} // namespace Lynn
