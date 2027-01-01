#pragma once

#include "DemoComponents.hpp"
#include <cmath>
#include <algorithm>

namespace LynnDemo {

    namespace AnimDetail {
        inline float wrapAngleRad(float a) {
            constexpr float kPi    = 3.14159265359f;
            constexpr float kTwoPi = 6.28318530718f;
            a = std::fmod(a + kPi, kTwoPi);
            if (a < 0.0f) a += kTwoPi;
            return a - kPi;
        }

        inline float lerpAngleExp(float current, float target, float rate, float dt) {
            const float diff  = wrapAngleRad(target - current);
            const float alpha = 1.0f - std::exp(-rate * dt);
            return wrapAngleRad(current + diff * alpha);
        }

        inline float nextRand01(uint32_t& state) {
            state = state * 1664525u + 1013904223u;
            return static_cast<float>((state >> 8u) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
        }

        // Picks a non-repeating action index from [minIdx, maxIdxExclusive) so actors NEVER repeat the same move!
        inline Lynn::Core::StateId pickFreshAction(
            WalkPatrol& p, uint32_t minIdx, uint32_t maxIdxExclusive) {
            const uint32_t cap = std::min(maxIdxExclusive, p.fullActionCount);
            if (minIdx >= cap) return Lynn::Core::kNoState;
            const uint32_t span = cap - minIdx;
            uint32_t chosen = minIdx + (static_cast<uint32_t>(nextRand01(p.rngState) * static_cast<float>(span)) % span);
            if (span > 1u && chosen == p.lastPoseIdx) {
                chosen = minIdx + ((chosen - minIdx + 1u) % span);
            }
            p.lastPoseIdx = chosen;
            return p.fullActions[chosen];
        }

        // Seamlessly triggers a Locomotion-based LayerNode with ZERO discontinuity:
        //  * If currently in Locomotion: setState(layer) starts at blendIn=0 -> exact current Locomotion pose!
        //  * If currently in another active layer: smooth crossFade(layer, 0.25s) avoids any pose snap!
        inline void triggerSmoothLayer(
            Lynn::Component::AnimationStateMachine& anim,
            const WalkPatrol& p,
            Lynn::Core::StateId targetLayer) {
            if (targetLayer == Lynn::Core::kNoState) return;
            if (anim.activeState() == targetLayer) return;
            if (anim.current == p.locomotionState && !anim.isFading()) {
                anim.setState(targetLayer, true);
            } else {
                anim.crossFade(targetLayer, 0.26f, true);
            }
        }
    } // namespace AnimDetail

    // Pure Flecs ECS animation systems driving all kinetic world motion, 5 living character roles,
    // zero-snap multi-layer animation transitions, and reactive elemental particle vortices at 240 Hz.
    struct DemoAnimationModule {
        explicit DemoAnimationModule(flecs::world& world) {
            world.component<SpinMotion>();
            world.component<OrbitMotion>();
            world.component<LevitateMotion>();
            world.component<IrisBlade>();
            world.component<PulseScale>();
            world.component<WalkPatrol>();
            world.component<ElementalParticle>();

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

            // 6. Living, Natural, Camera-Reactive Elemental Actors (5 distinct roles + zero-snap multi-layer blending!)
            world.system<Lynn::Component::Transform, Lynn::Component::AnimationStateMachine, WalkPatrol>("Demo WalkPatrol")
                .multi_threaded()
                .each([](flecs::iter& it, size_t,
                         Lynn::Component::Transform& tr,
                         Lynn::Component::AnimationStateMachine& anim,
                         WalkPatrol& p) {
                    const float dt = std::min(it.delta_time(), 0.05f);
                    const auto& dirState = it.world().get<CameraDirectorState>();

                    // Check live camera proximity (both SPACE flying clip AND Free-Fly exploration!)
                    const glm::vec3 toCam = dirState.cameraPos - tr.position;
                    const float horizDist = std::sqrt(toCam.x * toCam.x + toCam.z * toCam.z);
                    const bool cameraNear = (horizDist < p.noticeRadius) && (dirState.cameraPos.y < 8.5f);

                    p.reactCooldown = std::max(0.0f, p.reactCooldown - dt);

                    // --- Camera-Notice Special Reaction! ---
                    if (cameraNear && p.reactTimer <= 0.0f && p.reactCooldown <= 0.0f) {
                        p.reactTimer    = 2.6f + 0.6f * AnimDetail::nextRand01(p.rngState);
                        p.reactCooldown = 6.8f + 1.8f * AnimDetail::nextRand01(p.rngState);

                        // Choose a rich, non-repeating signature greeting / spell / flourish tailored to the actor's role!
                        Lynn::Core::StateId pose = Lynn::Core::kNoState;
                        if (p.role == ActorRole::PortalGatekeeper) {
                            // Gatekeepers perform dramatic blade salute or wave
                            pose = AnimDetail::pickFreshAction(p, 0u, 2u); // HeroSalute / HeroSlash
                        } else if (p.role == ActorRole::SanctuaryDuelist) {
                            // Duelists break off sparring with dramatic combat flourish / high spell!
                            pose = AnimDetail::pickFreshAction(p, 0u, 4u);
                        } else {
                            // Hosts, Pilgrims & Ritualists draw from full 5-move expressive repertoire
                            pose = AnimDetail::pickFreshAction(p, 0u, 5u);
                        }
                        AnimDetail::triggerSmoothLayer(anim, p, pose);
                    }

                    const bool isReacting = (p.reactTimer > 0.0f);
                    if (isReacting) {
                        p.reactTimer = std::max(0.0f, p.reactTimer - dt);
                    }

                    // Smoothly compute target linear movement, facing yaw, and natural ambient actions per ActorRole
                    float desiredSpeedNorm = 0.0f;
                    float targetYaw        = p.currentYaw;
                    const bool inLocomotion = (anim.current == p.locomotionState && !anim.isFading());

                    if (isReacting) {
                        // Smoothly settle stride to a heroic grounded stance and face the gliding camera!
                        desiredSpeedNorm = 0.0f;
                        if (horizDist > 0.35f) {
                            targetYaw = std::atan2(toCam.x, toCam.z);
                        }
                    } else if (p.role == ActorRole::PortalGatekeeper) {
                        // Regal vigil beside the Iris Portal: stands poised, occasionally flourishes or inspects
                        desiredSpeedNorm = 0.0f;
                        const glm::vec3 look = p.lookTarget - tr.position;
                        if (glm::dot(look, look) > 1e-4f) targetYaw = std::atan2(look.x, look.z);
                        p.ambientGestureTimer -= dt;
                        if (p.ambientGestureTimer <= 0.0f && inLocomotion) {
                            p.ambientGestureTimer = 4.8f + 3.5f * AnimDetail::nextRand01(p.rngState);
                            AnimDetail::triggerSmoothLayer(anim, p, AnimDetail::pickFreshAction(p, 0u, 3u));
                        }
                    } else if (p.role == ActorRole::SanctuaryDuelist) {
                        // Living Elemental Sparring Pair: circle each other organically & exchange varied combat/spell combos!
                        p.stateTimer -= dt;
                        if (p.stateTimer <= 0.0f) {
                            p.isPausedObserving = !p.isPausedObserving;
                            p.stateTimer = p.isPausedObserving
                                ? (1.4f + 1.4f * AnimDetail::nextRand01(p.rngState))
                                : (2.6f + 2.4f * AnimDetail::nextRand01(p.rngState));
                            if (AnimDetail::nextRand01(p.rngState) < 0.35f) p.orbitDir = -p.orbitDir;
                        }

                        const float angSpeed = p.isPausedObserving ? 0.0f : (0.58f * p.orbitDir);
                        p.orbitAngle = AnimDetail::wrapAngleRad(p.orbitAngle + dt * angSpeed);
                        const glm::vec3 desiredPos = p.homePos + glm::vec3(
                            std::cos(p.orbitAngle) * p.orbitRadius, 0.0f, std::sin(p.orbitAngle) * p.orbitRadius);
                        const glm::vec3 delta = desiredPos - tr.position;
                        const float dist = glm::length(delta);
                        if (dist > 1e-4f) {
                            const float step = std::min(dist, p.baseWalkSpeed * 1.15f * dt);
                            tr.position += (delta / dist) * step;
                            desiredSpeedNorm = std::clamp((step / std::max(dt, 1e-4f)) / 2.6f, 0.0f, 0.65f);
                        }

                        // Always keep eyes locked on sparring partner (or duel center)!
                        glm::vec3 oppPos = p.homePos;
                        if (p.partner.is_valid() && p.partner.has<Lynn::Component::Transform>()) {
                            oppPos = p.partner.get<Lynn::Component::Transform>().position;
                        }
                        const glm::vec3 toOpp = oppPos - tr.position;
                        if (glm::dot(toOpp, toOpp) > 1e-4f) targetYaw = std::atan2(toOpp.x, toOpp.z);

                        // Exchange varied combos (Slash, Kick, Punch, Roll / Spell1, Spell2, Staff, Roll)!
                        p.ambientGestureTimer -= dt;
                        if (p.ambientGestureTimer <= 0.0f && inLocomotion) {
                            p.ambientGestureTimer = 2.6f + 2.4f * AnimDetail::nextRand01(p.rngState);
                            AnimDetail::triggerSmoothLayer(anim, p, AnimDetail::pickFreshAction(p, 1u, 6u));
                        }
                    } else if (p.role == ActorRole::SpireRitualist) {
                        // Spire Ritualists: alternate between pacing the obsidian rune ring and pausing inward to channel power!
                        p.stateTimer -= dt;
                        if (p.stateTimer <= 0.0f) {
                            p.isPausedObserving = !p.isPausedObserving;
                            p.stateTimer = p.isPausedObserving
                                ? (2.8f + 2.2f * AnimDetail::nextRand01(p.rngState))
                                : (3.2f + 2.6f * AnimDetail::nextRand01(p.rngState));
                            if (p.isPausedObserving && inLocomotion) {
                                // Channel a spell / rune pickup / salute toward the Double-Helix Spire!
                                AnimDetail::triggerSmoothLayer(anim, p, AnimDetail::pickFreshAction(p, 0u, 4u));
                            }
                        }

                        if (!p.isPausedObserving) {
                            const float angSpd = (p.baseWalkSpeed / std::max(p.orbitRadius, 1.0f)) * p.orbitDir;
                            p.orbitAngle = AnimDetail::wrapAngleRad(p.orbitAngle + dt * angSpd);
                            const glm::vec3 nextPos = p.homePos + glm::vec3(
                                std::cos(p.orbitAngle) * p.orbitRadius, 0.0f, std::sin(p.orbitAngle) * p.orbitRadius);
                            const glm::vec3 move = nextPos - tr.position;
                            const float d = glm::length(move);
                            if (d > 1e-4f) {
                                const float step = std::min(d, p.baseWalkSpeed * dt);
                                tr.position += (move / d) * step;
                                targetYaw = std::atan2(move.x, move.z);
                                desiredSpeedNorm = 0.48f;
                            }
                        } else {
                            // Face inward toward the glowing Double-Helix Crystal Spire while channeling!
                            const glm::vec3 toSpire = p.homePos - tr.position;
                            if (glm::dot(toSpire, toSpire) > 1e-4f) targetYaw = std::atan2(toSpire.x, toSpire.z);
                            desiredSpeedNorm = 0.0f;
                        }
                    } else {
                        // CausewayHost & FreePilgrim: Natural multi-waypoint wandering (Stroll -> Pause & Observe -> Jog!)
                        if (p.isPausedObserving) {
                            desiredSpeedNorm = 0.0f;
                            // Look naturally toward sanctuary focal point or nearby landmark while paused
                            const glm::vec3 toFocus = p.lookTarget - tr.position;
                            if (glm::dot(toFocus, toFocus) > 0.25f) {
                                targetYaw = std::atan2(toFocus.x, toFocus.z);
                            }
                            p.stateTimer -= dt;
                            if (p.stateTimer <= 0.0f) {
                                p.isPausedObserving = false;
                                // Pick a fresh waypoint & natural walking vs brisk jogging pace!
                                if (p.waypointCount > 1u) {
                                    p.waypointIdx = (p.waypointIdx + 1u + (AnimDetail::nextRand01(p.rngState) > 0.65f ? 1u : 0u)) % p.waypointCount;
                                }
                                p.isJogging = (p.role == ActorRole::FreePilgrim) && (AnimDetail::nextRand01(p.rngState) < 0.34f);
                                p.stateTimer = 4.0f + 4.5f * AnimDetail::nextRand01(p.rngState);
                            }
                        } else if (p.waypointCount > 0u) {
                            const glm::vec3 goal = p.waypoints[p.waypointIdx % p.waypointCount];
                            const glm::vec3 toGoal = goal - tr.position;
                            const float dist = std::sqrt(toGoal.x * toGoal.x + toGoal.z * toGoal.z);

                            if (dist < 0.45f) {
                                // Arrived cleanly -> pause naturally to admire the cathedral, inspect runes, or cast!
                                p.isPausedObserving = true;
                                p.isJogging = false;
                                p.stateTimer = 2.0f + 2.8f * AnimDetail::nextRand01(p.rngState);
                                if (inLocomotion && AnimDetail::nextRand01(p.rngState) < 0.72f) {
                                    // Pick varied idle-pause gesture (PickUp / Interact / Wave / Spell1 / Spell2)
                                    AnimDetail::triggerSmoothLayer(anim, p, AnimDetail::pickFreshAction(p, 0u, 4u));
                                }
                            } else {
                                const float maxSpd = p.baseWalkSpeed * (p.isJogging ? 1.55f : 1.0f);
                                // Gently decelerate as approaching waypoint for natural foot-planting!
                                const float arrivalMul = std::clamp(dist / 1.4f, 0.35f, 1.0f);
                                const float spd = maxSpd * arrivalMul;
                                const glm::vec3 dir = glm::vec3(toGoal.x, 0.0f, toGoal.z) / dist;
                                tr.position += dir * (spd * dt);
                                targetYaw = std::atan2(dir.x, dir.z);
                                desiredSpeedNorm = std::clamp(spd / 2.65f, 0.25f, 0.96f);

                                // Occasional masked UpperBody / RightArm gesture WHILE smoothly striding!
                                p.ambientGestureTimer -= dt;
                                if (p.ambientGestureTimer <= 0.0f && inLocomotion) {
                                    p.ambientGestureTimer = 3.8f + 4.0f * AnimDetail::nextRand01(p.rngState);
                                    const auto masked = (AnimDetail::nextRand01(p.rngState) < 0.5f) ? p.walkMaskA : p.walkMaskB;
                                    AnimDetail::triggerSmoothLayer(anim, p, masked);
                                }
                            }
                        }
                    }

                    // Exponentially smooth both BlendSpace1D speed and facing yaw -> silky natural momentum, zero snaps!
                    const float spdAlpha = 1.0f - std::exp(-5.2f * dt);
                    p.smoothSpeed += (desiredSpeedNorm - p.smoothSpeed) * spdAlpha;
                    anim.setParam(p.speedParam, std::clamp(p.smoothSpeed, 0.0f, 1.0f));

                    p.currentYaw = AnimDetail::lerpAngleExp(p.currentYaw, targetYaw, isReacting ? 7.5f : 4.2f, dt);
                    tr.rotation  = glm::normalize(glm::angleAxis(p.currentYaw, glm::vec3(0.0f, 1.0f, 0.0f)));

                    // Surge elemental particle aura during camera greetings OR dramatic duels/casts!
                    const bool isCastingOrPosing = (anim.activeState() != p.locomotionState);
                    const float targetBurst = isReacting ? 1.0f : (isCastingOrPosing ? 0.55f : (cameraNear ? 0.35f : 0.0f));
                    p.auraBurst += (targetBurst - p.auraBurst) * (1.0f - std::exp(-4.8f * dt));
                });

            // 7. Pure-ECS Elemental Particle Systems (Component::Mesh + shared GPU-deformed FlameWisp)
            //    Smoothly time-integrated orbit & rise phase -> zero phase jumps during auraBurst surges!
            world.system<Lynn::Component::Transform, ElementalParticle>("Demo ElementalParticles")
                .multi_threaded()
                .each([](flecs::iter& it, size_t,
                         Lynn::Component::Transform& tr,
                         ElementalParticle& ep) {
                    if (!ep.anchor.is_valid() || !ep.anchor.has<Lynn::Component::Transform>()) return;
                    const float dt = std::min(it.delta_time(), 0.05f);
                    const glm::vec3 anchorPos = ep.anchor.get<Lynn::Component::Transform>().position;
                    const float burst = ep.anchor.has<WalkPatrol>()
                        ? ep.anchor.get<WalkPatrol>().auraBurst
                        : 0.0f;
                    const float t = it.world().get<CameraDirectorState>().worldTime;

                    const float effOrbitSpeed = ep.orbitSpeed * (1.0f + 0.70f * burst);
                    ep.orbitAngle = AnimDetail::wrapAngleRad(ep.orbitAngle + dt * effOrbitSpeed);

                    float envScale = 1.0f;
                    float yLocal   = ep.baseHeight;
                    float rLocal   = ep.orbitRadius * (1.0f + 0.42f * burst);

                    if (ep.riseSpeed > 1e-4f && ep.heightSpan > 1e-4f) {
                        const float effRise = ep.riseSpeed * (1.0f + 0.60f * burst);
                        ep.riseProgress = std::fmod(ep.riseProgress + dt * effRise, 1.0f);
                        const float u   = ep.riseProgress;
                        yLocal = ep.baseHeight + u * ep.heightSpan * (1.0f + 0.25f * burst);
                        rLocal += std::sin(u * 3.14159265f) * ep.radialExpand * (1.0f + 0.65f * burst);

                        const float fadeIn  = std::clamp(u / 0.18f, 0.0f, 1.0f);
                        const float fadeOut = std::clamp((1.0f - u) / 0.28f, 0.0f, 1.0f);
                        const float sIn     = fadeIn * fadeIn * (3.0f - 2.0f * fadeIn);
                        const float sOut    = fadeOut * fadeOut * (3.0f - 2.0f * fadeOut);
                        envScale = 0.04f + 0.96f * (sIn * sOut);
                    } else {
                        yLocal = ep.baseHeight + std::sin(t * 2.3f + ep.phase * 1.7f) * (0.18f + 0.14f * burst);
                        envScale = 0.85f + 0.22f * std::sin(t * 3.4f + ep.phase * 2.3f);
                    }

                    envScale *= (1.0f + 0.36f * burst);
                    const float ang = ep.orbitAngle;

                    glm::vec3 offset(std::cos(ang) * rLocal, 0.0f, std::sin(ang) * rLocal);
                    if (std::abs(ep.tiltAngle) > 1e-4f) {
                        const glm::quat tilt = glm::angleAxis(
                            ep.tiltAngle * (1.0f + 0.35f * burst),
                            glm::normalize(glm::vec3(std::cos(ep.phase), 0.0f, std::sin(ep.phase))));
                        offset = tilt * offset;
                    }
                    offset.y += yLocal;

                    tr.position = anchorPos + offset;
                    tr.scale    = ep.baseScale * envScale;

                    if (ep.alignUpright) {
                        const float yaw = std::atan2(-std::sin(ang) * effOrbitSpeed, std::cos(ang) * effOrbitSpeed);
                        tr.rotation = glm::normalize(
                            glm::angleAxis(yaw, glm::vec3(0.0f, 1.0f, 0.0f)) *
                            glm::angleAxis(0.18f + 0.14f * burst, glm::vec3(1.0f, 0.0f, 0.0f)));
                    } else {
                        tr.rotation = glm::normalize(
                            glm::angleAxis(t * ep.spinSpeed + ep.orbitAngle * 0.5f, glm::normalize(ep.spinAxis)));
                    }
                });
        }
    };

} // namespace LynnDemo
