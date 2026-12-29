#pragma once

#include "Global.hpp"
#include "flecs.h"
#include "component/Transform.hpp"

namespace Lynn::Core {

    struct Transform {
        glm::mat4 model{1.0f};
        glm::mat4 normal{1.0f};
        glm::vec4 scale{1.0f};
        glm::vec4 rotation{0.0f, 0.0f, 0.0f, 1.0f};
        glm::vec4 position{0.0f, 0.0f, 0.0f, 1.0f};

        Transform() = default;

        explicit Transform(const Component::Transform& comp)
            : model(comp.getMatrix()),
              scale(glm::vec4(comp.scale, 1.0f)),
              rotation(comp.rotation.x, comp.rotation.y, comp.rotation.z, comp.rotation.w),
              position(glm::vec4(comp.position, 1.0f)) {
            normal = glm::transpose(glm::inverse(model));
        }
    };

    using TransformId     = uint32_t;
    using TransformEntity = flecs::entity_t;

    struct TransformInstance {
        Transform transform{};
        TransformId id{0u};
        uint32_t _pad[3]{0u, 0u, 0u};

        TransformInstance() = default;
        TransformInstance(const Transform& t, TransformId slotId) : transform(t), id(slotId) {}
    };

    static_assert(sizeof(Transform) == 176);
    static_assert(offsetof(TransformInstance, id) == 176);
    static_assert(sizeof(TransformInstance) == 192);

} // namespace Lynn::Core
