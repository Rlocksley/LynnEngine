#pragma once

#include "Global.hpp"
#include "Static.hpp"

namespace Lynn::Component {

    struct Transform {
        glm::vec3 position{0.0f, 0.0f, 0.0f};
        glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
        glm::vec3 scale{1.0f, 1.0f, 1.0f};

        static Transform fromAxisAngle(const glm::vec3& inPosition, float angleRadians, const glm::vec3& axis, const glm::vec3& inScale = glm::vec3(1.0f)) {
            return Transform{inPosition, glm::angleAxis(angleRadians, glm::normalize(axis)), inScale};
        }

        static Transform fromEuler(const glm::vec3& inPosition, const glm::vec3& eulerRadians, const glm::vec3& inScale = glm::vec3(1.0f)) {
            return Transform{inPosition, glm::quat(eulerRadians), inScale};
        }

        glm::mat4 getMatrix() const {
            const glm::mat4 t = glm::translate(glm::mat4(1.0f), position);
            const glm::mat4 r = glm::toMat4(rotation);
            const glm::mat4 s = glm::scale(glm::mat4(1.0f), scale);
            return t * r * s;
        }

        Transform operator*(const Transform& other) const {
            Transform result;
            result.scale = scale * other.scale;
            result.rotation = rotation * other.rotation;
            result.position = position + (rotation * (scale * other.position));
            return result;
        }
    };

    struct WorldTransform : Transform {
        using Transform::Transform;
        WorldTransform() = default;
        WorldTransform(const Transform& other) : Transform(other) {}
    };

    struct MeshTransform : Transform {
        using Transform::Transform;
        MeshTransform() = default;
        MeshTransform(const Transform& other) : Transform(other) {}
    };

} // namespace Lynn::Component
