#pragma once

#include "Global.hpp"
#include "component/Light.hpp"

namespace Lynn::Core {

    struct Light {
        glm::vec4 colorIntensity{1.0f, 1.0f, 1.0f, 1.0f};
        glm::vec4 params{25.0f, 0.9f, 0.8f, 0.0f}; // x=range, y=cosInner, z=cosOuter, w=sourceRadius
        uint32_t  type{0u};                        // 0=Point, 1=Spot, 2=Directional
        uint32_t  transformId{0u};
        uint32_t  flags{1u};                       // BIT0=castShadows
        uint32_t  _pad0{0u};

        Light() = default;
        Light(const Component::Light& l, uint32_t tId)
            : colorIntensity(l.color, l.intensity),
              params(l.range, l.innerConeCos, l.outerConeCos, l.sourceRadius),
              type(static_cast<uint32_t>(l.type)),
              transformId(tId),
              flags(l.castShadows ? 1u : 0u) {}
    };

    static_assert(sizeof(Light) == 48);

} // namespace Lynn::Core
