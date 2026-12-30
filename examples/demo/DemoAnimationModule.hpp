#pragma once

#include "DemoComponents.hpp"
#include <cmath>

namespace LynnDemo {

    // Pure Flecs ECS animation systems driving all kinetic world motion at 240 Hz.
    // Runs continuously in BOTH Free-Fly and Clip modes so the 3D world is always alive around you!
    struct DemoAnimationModule {
        explicit DemoAnimationModule(flecs::world& world) {
            world.component<SpinMotion>();
            world.component<OrbitMotion>();
            world.component<LevitateMotion>();
            world.component<IrisBlade>();
            world.component<PulseScale>();

            // 1. Multi-axis gyroscope / ring / core spin
            world.system<Lynn::Component::Transform, const SpinMotion>("Demo SpinMotion")
                .each([](flecs::iter& it, size_t,
                         Lynn::Component::Transform& tr,
                         const SpinMotion& s) {
                    const float t = it.world().get<CameraDirectorState>().worldTime;
                    glm::quat q = s.baseRotation;
                    if (std::abs(s.speedA) > 1e-5f) {
                        q = glm::angleAxis(t * s.speedA + s.phase, glm::normalize(s.axisA)) * q;
                    }
                    if (std::abs(s.speedB) > 1e-5f) {
                        q = glm::angleAxis(t * s.speedB + s.phase * 1.37f, glm::normalize(s.axisB)) * q;
                    }
                    tr.rotation = glm::normalize(q);
                });

            // 2. Orbital crystal prisms, polyhedra, and chromatic sentinel lights
            world.system<Lynn::Component::Transform, const OrbitMotion>("Demo OrbitMotion")
                .each([](flecs::iter& it, size_t,
                         Lynn::Component::Transform& tr,
                         const OrbitMotion& o) {
                    const float t = it.world().get<CameraDirectorState>().worldTime;
                    const float ang = t * o.speed + o.phase;
                    const float bob = std::sin(t * o.bobFreq + o.phase * 1.5f) * o.bobAmplitude;

                    glm::vec3 local(std::cos(ang) * o.radius, bob, std::sin(ang) * o.radius);
                    if (std::abs(o.tiltX) > 1e-4f || std::abs(o.tiltZ) > 1e-4f) {
                        const glm::quat tilt =
                            glm::angleAxis(o.tiltX, glm::vec3(1.0f, 0.0f, 0.0f)) *
                            glm::angleAxis(o.tiltZ, glm::vec3(0.0f, 0.0f, 1.0f));
                        local = tilt * local;
                    }
                    tr.position = o.center + local;

                    if (std::abs(o.selfSpinSpeed) > 1e-4f) {
                        tr.rotation = glm::normalize(
                            glm::angleAxis(t * o.selfSpinSpeed + o.phase, glm::normalize(o.selfSpinAxis)));
                    }
                });

            // 3. Levitating obelisks, beacons, and spire core crystals
            world.system<Lynn::Component::Transform, const LevitateMotion>("Demo LevitateMotion")
                .each([](flecs::iter& it, size_t,
                         Lynn::Component::Transform& tr,
                         const LevitateMotion& lev) {
                    const float t = it.world().get<CameraDirectorState>().worldTime;
                    const float offset = std::sin(t * lev.frequency + lev.phase) * lev.amplitude;
                    tr.position = lev.basePosition + lev.axis * offset;
                    if (std::abs(lev.spinSpeed) > 1e-4f) {
                        tr.rotation = glm::normalize(
                            glm::angleAxis(t * lev.spinSpeed + lev.phase, glm::vec3(0.0f, 1.0f, 0.0f)));
                    }
                });

            // 4. 12-Blade Mechanical Iris Portal synchronized with CameraDirectorState::irisOpenFactor
            world.system<Lynn::Component::Transform, const IrisBlade>("Demo IrisPortal Blades")
                .each([](flecs::iter& it, size_t,
                         Lynn::Component::Transform& tr,
                         const IrisBlade& b) {
                    const float openFactor = it.world().get<CameraDirectorState>().irisOpenFactor;
                    const float swing = glm::mix(b.closedSwingRad, b.openSwingRad, openFactor);

                    const glm::vec3 mountOffset(
                        std::cos(b.baseAngleRad) * b.mountRadius,
                        std::sin(b.baseAngleRad) * b.mountRadius,
                        b.zOffset);
                    tr.position = b.portalCenter + mountOffset;
                    // Blade extends along local -X from its hinge; rotating by baseAngleRad points it toward center,
                    // and adding +swing swings it cleanly outward into the outer gold portal housing!
                    tr.rotation = glm::normalize(
                        glm::angleAxis(b.baseAngleRad + swing, glm::vec3(0.0f, 0.0f, 1.0f)));
                });

            // 5. Rhythmic plasma heart breathing scale
            world.system<Lynn::Component::Transform, const PulseScale>("Demo PulseScale")
                .each([](flecs::iter& it, size_t,
                         Lynn::Component::Transform& tr,
                         const PulseScale& p) {
                    const float t = it.world().get<CameraDirectorState>().worldTime;
                    const float f = 1.0f + std::sin(t * p.frequency + p.phase) * p.amplitude;
                    tr.scale = p.baseScale * f;
                });
        }
    };

} // namespace LynnDemo
