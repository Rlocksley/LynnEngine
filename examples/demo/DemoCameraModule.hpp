#pragma once

#include "DemoComponents.hpp"
#include "DemoChoreography.hpp"
#include <iostream>

namespace LynnDemo {

    // Dual-mode camera controller:
    // - Free-Fly mode (default on launch): WASD + Q/E + Shift + RMB drag while the entire 3D world animates.
    // - SPACE smoothly blends into (or pauses/resumes/restarts) the choreographed 40s 6-Act flying action clip!
    // - F toggles Free-Fly anytime, R rewinds to Act 1, L toggles seamless looping, 1-6 jump to Acts 1-6, ESC exits.
    struct DemoCameraModule {
        explicit DemoCameraModule(flecs::world& world) {
            world.component<DemoOptions>().add(flecs::Singleton);
            world.component<CameraDirectorState>().add(flecs::Singleton);
            world.component<Lynn::Component::FlyingCamera>();

            const DemoOptions opts = world.has<DemoOptions>() ? world.get<DemoOptions>() : DemoOptions{};

            const CameraPose initialPose = DemoChoreography::evaluate(opts.startTime);
            const glm::vec2 initialAngle = Lynn::Component::FlyingCamera::lookAt(
                initialPose.position, initialPose.position + initialPose.direction * 10.0f);

            CameraDirectorState initState{};
            initState.mode       = opts.autoplay ? CameraMode::ClipPlaying : CameraMode::FreeFly;
            initState.clipTime   = opts.startTime;
            initState.worldTime  = opts.startTime;
            initState.loopClip   = opts.loopClip;
            initState.currentAct = initialPose.actIndex;
            initState.irisOpenFactor = DemoChoreography::evaluateIrisOpenFactor(
                initState.mode, initState.clipTime, initState.worldTime);
            initState.cameraPos = initialPose.position;
            world.set<CameraDirectorState>(initState);

            // Spawn the main demo camera entity
            world.entity("DemoCamera")
                .set<Lynn::Component::Transform>({.position = initialPose.position})
                .set<Lynn::Component::FlyingCamera>({
                    .position      = initialPose.position,
                    .angle         = initialAngle,
                    .speed         = 14.0f,
                    .rotationSpeed = 0.0045f,
                    .fov           = initialPose.fovRad,
                    .nearClip      = 0.12f,
                    .farClip       = 800.0f,
                    .direction     = initialPose.direction
                });

            std::cout << "\n======================================================================\n"
                      << "  LynnEngine Flagship Demo — THE ASTRAL TESSERACT (Hardware RT)\n"
                      << "======================================================================\n"
                      << "  [SPACE]     Start / Pause / Resume 40s 6-Act Flying Action Clip\n"
                      << "  [F]         Toggle Free-Fly Mode (WASD + Q/E + Shift + RMB Look)\n"
                      << "  [R]         Rewind Clip to Act 1 & Play\n"
                      << "  [L]         Toggle Seamless Loop (currently " << (opts.loopClip ? "ON" : "OFF") << ")\n"
                      << "  [1] - [6]   Jump Directly to Act 1..6\n"
                      << "  [T]         Toggle Analytical vs ProcTex FP16 HDR Sky Dome\n"
                      << "  [V]         Cycle 5 Debug Views (PBR -> DAG LOD -> Meshlets -> Mip -> Rate)\n"
                      << "  [ESC]       Exit\n"
                      << "======================================================================\n";
            if (opts.autoplay) {
                std::cout << "[DemoCamera] Autoplay active -> " << DemoChoreography::actTitle(initialPose.actIndex) << "\n";
            } else {
                std::cout << "[DemoCamera] Free-Fly active. The 3D world is alive around you — press [SPACE] to launch the clip!\n";
            }

            world.system<Lynn::Component::FlyingCamera, Lynn::Component::Transform, const Lynn::Component::InputState>(
                    "DemoCamera Director")
                .each([](flecs::iter& it, size_t,
                         Lynn::Component::FlyingCamera& flyCam,
                         Lynn::Component::Transform& transform,
                         const Lynn::Component::InputState& input) {
                    const float dt = std::min(it.delta_time(), 0.05f);
                    auto& dir = it.world().get_mut<CameraDirectorState>();
                    dir.worldTime += dt;

                    // ESC -> graceful shutdown
                    if (input.wasKeyPressedThisFrame(Lynn::KeyCode::keyEsc)) {
                        Lynn::Core::isRunning.store(false, std::memory_order_release);
                        return;
                    }

                    // T -> toggle between Analytical Eclipse Sky and ProcTex FP16 HDR Sky Dome
                    if (input.wasKeyPressedThisFrame(Lynn::KeyCode::keyT)) {
                        if (auto* sky = it.world().try_get_mut<DemoSkyToggle>(); sky && sky->hdrSkyEntity.is_valid()) {
                            sky->usingTexture = !sky->usingTexture;
                            if (sky->usingTexture) {
                                Lynn::Assets::setSkyTexture(it.world(), sky->hdrSkyEntity, 0.0f, 1.0f);
                                std::cout << "[DemoCamera] Sky: ProcTex FP16 HDR Astral Eclipse Panorama\n";
                            } else {
                                Lynn::Assets::clearSkyTexture(it.world());
                                std::cout << "[DemoCamera] Sky: Analytical Animated Astral Eclipse\n";
                            }
                        }
                    }

                    // V -> cycle Unified RT LOD Debug Heatmap (Off -> Geometry LOD -> Ray-Cone Mip)
                    if (input.wasKeyPressedThisFrame(Lynn::KeyCode::keyV)) {
                        if (auto* st = it.world().try_get_mut<DemoSkyToggle>()) {
                            const uint32_t next = (static_cast<uint32_t>(st->rtCfg.lodDebugMode) + 1u) % 5u;
                            st->rtCfg.lodDebugMode = static_cast<Lynn::LodDebugMode>(next);
                            Lynn::Assets::updateRayTracingConfig(it.world(), st->rtCfg);
                            static constexpr const char* kNames[5] = {
                                "OFF (PBR)", "Cluster-DAG LOD Heatmap", "Cluster-ID Meshlets", "Ray-Cone Mip Heatmap", "Skeleton Update Rate"
                            };
                            std::cout << "[DemoCamera] LOD Debug -> " << kNames[next] << "\n";
                        }
                    }

                    // L -> toggle seamless clip looping
                    if (input.wasKeyPressedThisFrame(Lynn::KeyCode::keyL)) {
                        dir.loopClip = !dir.loopClip;
                        std::cout << "[DemoCamera] Seamless Loop: " << (dir.loopClip ? "ON" : "OFF") << "\n";
                    }

                    // 1..6 -> direct Act jump
                    const Lynn::KeyCode actKeys[6] = {
                        Lynn::KeyCode::key1, Lynn::KeyCode::key2, Lynn::KeyCode::key3,
                        Lynn::KeyCode::key4, Lynn::KeyCode::key5, Lynn::KeyCode::key6
                    };
                    for (uint32_t k = 0u; k < 6u; ++k) {
                        if (input.wasKeyPressedThisFrame(actKeys[k])) {
                            dir.clipTime   = DemoChoreography::ACT_START_TIMES[k];
                            dir.mode       = CameraMode::ClipPlaying;
                            dir.currentAct = k + 1u;
                            std::cout << "[DemoCamera] Jumped to " << DemoChoreography::actTitle(dir.currentAct) << "\n";
                        }
                    }

                    // R -> rewind to Act 1 & play
                    if (input.wasKeyPressedThisFrame(Lynn::KeyCode::keyR)) {
                        dir.clipTime   = 0.0f;
                        dir.mode       = CameraMode::ClipPlaying;
                        dir.currentAct = 1u;
                        std::cout << "[DemoCamera] Rewound -> " << DemoChoreography::actTitle(1u) << "\n";
                    }

                    // F -> toggle Free-Fly seamlessly from current camera position
                    if (input.wasKeyPressedThisFrame(Lynn::KeyCode::keyF)) {
                        if (dir.mode != CameraMode::FreeFly) {
                            const CameraPose p = DemoChoreography::evaluate(dir.clipTime);
                            flyCam.position  = p.position;
                            flyCam.direction = p.direction;
                            flyCam.angle     = Lynn::Component::FlyingCamera::lookAt(
                                p.position, p.position + p.direction * 10.0f);
                            flyCam.fov       = glm::radians(65.0f);
                            dir.mode         = CameraMode::FreeFly;
                            std::cout << "[DemoCamera] Switched to Free-Fly (WASD + Q/E + RMB). Press [SPACE] to resume clip.\n";
                        } else {
                            dir.blendStartPos = flyCam.position;
                            dir.blendStartDir = flyCam.direction;
                            dir.blendStartUp  = glm::vec3(0.0f, 1.0f, 0.0f);
                            dir.blendStartFov = flyCam.fov;
                            dir.blendElapsed  = 0.0f;
                            dir.mode          = CameraMode::ClipBlending;
                            std::cout << "[DemoCamera] Blending into Flying Clip...\n";
                        }
                    }

                    // SPACE -> flagship action clip trigger (blend from Free-Fly, pause/resume, or replay)
                    if (input.wasKeyPressedThisFrame(Lynn::KeyCode::keySpace)) {
                        switch (dir.mode) {
                            case CameraMode::FreeFly:
                                dir.blendStartPos = flyCam.position;
                                dir.blendStartDir = flyCam.direction;
                                dir.blendStartUp  = glm::vec3(0.0f, 1.0f, 0.0f);
                                dir.blendStartFov = flyCam.fov;
                                dir.blendElapsed  = 0.0f;
                                dir.mode          = CameraMode::ClipBlending;
                                std::cout << "[DemoCamera] Launching Flying Clip -> "
                                          << DemoChoreography::actTitle(DemoChoreography::actForTime(dir.clipTime)) << "\n";
                                break;
                            case CameraMode::ClipBlending:
                            case CameraMode::ClipPlaying:
                                dir.mode = CameraMode::ClipPaused;
                                std::cout << "[DemoCamera] Clip PAUSED at t=" << dir.clipTime
                                          << "s (world still animating). Press [SPACE] to resume or [F] for Free-Fly.\n";
                                break;
                            case CameraMode::ClipPaused:
                                dir.mode = CameraMode::ClipPlaying;
                                std::cout << "[DemoCamera] Clip RESUMED at t=" << dir.clipTime << "s\n";
                                break;
                            case CameraMode::ClipFinished:
                                dir.clipTime   = 0.0f;
                                dir.currentAct = 1u;
                                dir.mode       = CameraMode::ClipPlaying;
                                std::cout << "[DemoCamera] Replaying Clip from Act 1!\n";
                                break;
                        }
                    }

                    // Update synchronized Iris Portal aperture factor
                    dir.irisOpenFactor = DemoChoreography::evaluateIrisOpenFactor(
                        dir.mode, dir.clipTime, dir.worldTime);

                    // Compute final camera pose and stream UpdateCamera to Renderer
                    if (dir.mode == CameraMode::FreeFly) {
                        flyCam.update(transform, input, dt, &Lynn::GetChannel(it.world()));
                        dir.cameraPos = flyCam.position;
                        return;
                    }

                    if (dir.mode == CameraMode::ClipPlaying) {
                        dir.clipTime += dt;
                        if (dir.clipTime >= DemoChoreography::CLIP_DURATION) {
                            if (dir.loopClip) {
                                dir.clipTime = std::fmod(dir.clipTime, DemoChoreography::CLIP_DURATION);
                            } else {
                                dir.clipTime = DemoChoreography::CLIP_DURATION;
                                dir.mode     = CameraMode::ClipFinished;
                                std::cout << "[DemoCamera] Clip finished. Press [SPACE] to replay or [F] for Free-Fly.\n";
                            }
                        }
                    }

                    const CameraPose targetPose = DemoChoreography::evaluate(dir.clipTime);
                    if (targetPose.actIndex != dir.currentAct && dir.mode == CameraMode::ClipPlaying) {
                        dir.currentAct = targetPose.actIndex;
                        std::cout << "[DemoCamera] -> " << DemoChoreography::actTitle(dir.currentAct) << "\n";
                    }

                    glm::vec3 outPos = targetPose.position;
                    glm::vec3 outDir = targetPose.direction;
                    glm::vec3 outUp  = targetPose.up;
                    float     outFov = targetPose.fovRad;

                    if (dir.mode == CameraMode::ClipBlending) {
                        dir.blendElapsed += dt;
                        const float u = std::clamp(dir.blendElapsed / std::max(dir.blendDuration, 0.05f), 0.0f, 1.0f);
                        const float s = u * u * (3.0f - 2.0f * u); // smoothstep ease-in-out
                        outPos = glm::mix(dir.blendStartPos, targetPose.position, s);
                        outDir = glm::normalize(glm::mix(dir.blendStartDir, targetPose.direction, s));
                        outUp  = glm::normalize(glm::mix(dir.blendStartUp,  targetPose.up,        s));
                        outFov = glm::mix(dir.blendStartFov, targetPose.fovRad, s);
                        if (u >= 1.0f) {
                            dir.mode = CameraMode::ClipPlaying;
                        }
                    }

                    // Keep FlyingCamera & Transform synchronized for instant F-key handoff + character proximity awareness!
                    flyCam.position    = outPos;
                    flyCam.direction   = outDir;
                    flyCam.fov         = outFov;
                    transform.position = outPos;
                    dir.cameraPos      = outPos;

                    Lynn::GetChannel(it.world()).send(Lynn::EcsRequest::UpdateCamera{
                        Lynn::CameraData{
                            .position  = outPos,
                            .direction = outDir,
                            .fov       = outFov,
                            .nearClip  = flyCam.nearClip,
                            .farClip   = flyCam.farClip,
                            .up        = outUp
                        }
                    });
                });
        }
    };

} // namespace LynnDemo
