#pragma once

#include "Global.hpp"
#include "WorldRenderBridge.hpp"
#include "component/Transform.hpp"
#include "component/InputState.hpp"

namespace Lynn {
    namespace Component {
        struct FlyingCamera {
            glm::vec3 position{0.0f, 0.0f, 5.0f};
            glm::vec2 angle{0.0f, 0.0f}; // x = yaw, y = pitch (radians)
            float speed{5.0f};
            float rotationSpeed{0.005f};
            float fov{glm::radians(70.0f)};
            float nearClip{0.1f};
            float farClip{1000.0f};
            glm::vec3 direction{0.0f, 0.0f, -1.0f};

            void update(Component::Transform& transform, const Component::InputState& input,
                        float deltaTime, Channel* channel = nullptr) {
                if (input.isMouseButtonDown(MouseButton::mouseRight)) {
                    const glm::vec2 d = input.getCursorDeltaPosition();
                    angle.x += d.x * rotationSpeed;
                    angle.y -= d.y * rotationSpeed; // mouse down -> pitch down in Right-Handed Y-Up
                    constexpr float kMaxPitch = glm::radians(89.0f);
                    angle.y = std::clamp(angle.y, -kMaxPitch, kMaxPitch);
                }

                // Right-Handed Y-Up: yaw around -Y (positive yaw turns right), pitch around +X (positive pitch looks up)
                const glm::quat q =
                    glm::angleAxis(angle.x, glm::vec3(0.0f, -1.0f, 0.0f)) *
                    glm::angleAxis(angle.y, glm::vec3(1.0f, 0.0f, 0.0f));
                direction = glm::normalize(q * glm::vec3(0.0f, 0.0f, -1.0f));
                const glm::vec3 right = glm::normalize(glm::cross(direction, glm::vec3(0.0f, 1.0f, 0.0f)));
                const glm::vec3 up    = glm::vec3(0.0f, 1.0f, 0.0f);

                glm::vec3 move(0.0f);
                move += direction * static_cast<float>(input.isKeyDown(KeyCode::keyW) - input.isKeyDown(KeyCode::keyS));
                move += right     * static_cast<float>(input.isKeyDown(KeyCode::keyD) - input.isKeyDown(KeyCode::keyA));
                move += up        * static_cast<float>(input.isKeyDown(KeyCode::keyE) - input.isKeyDown(KeyCode::keyQ));

                const float len = glm::length(move);
                if (len > 1e-4f) {
                    const float mult = input.isKeyDown(KeyCode::keyShift) ? 2.5f : 1.0f;
                    position += (move / len) * speed * mult * deltaTime;
                }

                transform.position = position;
                transform.rotation = q;

                (channel ? *channel : GetChannel()).send(EcsRequest::UpdateCamera{
                    CameraData{
                        .position  = transform.position,
                        .direction = direction,
                        .fov       = fov,
                        .nearClip  = nearClip,
                        .farClip   = farClip
                    }
                });
            }

            static glm::vec2 lookAt(const glm::vec3& pos, const glm::vec3& target) {
                const glm::vec3 dir = glm::normalize(target - pos);
                const float yaw = std::atan2(dir.x, -dir.z);
                const float horiz = std::sqrt(dir.x * dir.x + dir.z * dir.z);
                const float pitch = std::atan2(dir.y, horiz);
                return glm::vec2(yaw, pitch);
            }
        };
    }

    namespace Module {
        struct FlyingCamera {
            explicit FlyingCamera(flecs::world& world) {
                world.component<Component::FlyingCamera>();

                world.system<Component::FlyingCamera, Component::Transform, const Component::InputState>("Flying Camera Update")
                    .each([](flecs::iter& it, size_t,
                             Component::FlyingCamera& cam,
                             Component::Transform& transform,
                             const Component::InputState& input) {
                        cam.update(transform, input, it.delta_time(), &GetChannel(it.world()));
                    });
            }
        };
    }
} // namespace Lynn
