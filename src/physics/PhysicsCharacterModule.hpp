#pragma once

#include "PhysicsCore.hpp"
#include "component/Transform.hpp"

#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>

namespace Lynn::Physics {

    inline Component::CharacterGroundState toCharacterGroundState(::JPH::CharacterBase::EGroundState gs) {
        using E = ::JPH::CharacterBase::EGroundState;
        switch (gs) {
            case E::OnGround:      return Component::CharacterGroundState::OnGround;
            case E::OnSteepGround: return Component::CharacterGroundState::OnSteepGround;
            case E::NotSupported:  return Component::CharacterGroundState::NotSupported;
            case E::InAir:
            default:               return Component::CharacterGroundState::InAir;
        }
    }

    inline ::JPH::ShapeRefC makeFeetOriginCapsule(float radius, float halfHeight) {
        const float r = std::max(radius, 0.05f);
        const float h = std::max(halfHeight, 0.01f);
        ::JPH::RefConst<::JPH::Shape> cap = new ::JPH::CapsuleShape(h, r);
        auto res = ::JPH::RotatedTranslatedShapeSettings(
            ::JPH::Vec3(0.0f, h + r, 0.0f), ::JPH::Quat::sIdentity(), cap).Create();
        return res.HasError() ? nullptr : res.Get();
    }

    inline glm::vec3 computeCharacterSubstepVelocity(
        Component::CharacterInput& in,
        const Component::CharacterTuning& tuning,
        Component::CharacterState& st,
        bool isGrounded,
        const glm::vec3& groundVel,
        const glm::vec3& gravity,
        float dt) {
        const float inputLen = glm::length(glm::vec3(in.moveDirection.x, 0.0f, in.moveDirection.z));
        const bool hasInput  = inputLen > 1e-4f;
        const glm::vec3 dir  = hasInput ? glm::vec3(in.moveDirection.x, 0.0f, in.moveDirection.z) / inputLen : glm::vec3(0.0f);

        if (tuning.faceMoveDirection && hasInput) {
            const float targetYaw = std::atan2(dir.x, dir.z);
            const float delta     = std::remainder(targetYaw - in.yaw, 6.28318530718f);
            const float maxStep   = tuning.turnSpeed * dt;
            in.yaw += std::clamp(delta, -maxStep, maxStep);
        }
        st.yaw = in.yaw;

        if (isGrounded) st.coyoteTimer = tuning.coyoteTime;
        else            st.coyoteTimer = std::max(0.0f, st.coyoteTimer - dt);

        if (in.wantsJump) {
            st.jumpBufferTimer = tuning.jumpBufferTime;
            in.wantsJump = false;
        } else {
            st.jumpBufferTimer = std::max(0.0f, st.jumpBufferTimer - dt);
        }

        st.isRunning = hasInput && in.wantsRun && !st.isCrouching;
        const float maxSpd = st.isCrouching
            ? tuning.crouchSpeed
            : (st.isRunning ? tuning.maxRunSpeed : tuning.maxWalkSpeed);
        const float targetSpeed = hasInput ? maxSpd * std::min(inputLen, 1.0f) : 0.0f;
        const float accelRate   = (targetSpeed > st.moveSpeed ? tuning.acceleration : tuning.deceleration)
                                * (isGrounded ? 1.0f : tuning.airControl);
        if (st.moveSpeed < targetSpeed) st.moveSpeed = std::min(st.moveSpeed + accelRate * dt, targetSpeed);
        else                            st.moveSpeed = std::max(st.moveSpeed - accelRate * dt, targetSpeed);

        glm::vec3 horizDir = hasInput ? dir : in.forward();
        if (!hasInput && st.moveSpeed < 1e-3f) horizDir = glm::vec3(0.0f);

        glm::vec3 vel(horizDir.x * st.moveSpeed, st.verticalSpeed, horizDir.z * st.moveSpeed);
        if (isGrounded) {
            vel.x += groundVel.x;
            vel.z += groundVel.z;
            vel.y  = std::max(0.0f, groundVel.y);
        } else {
            vel.y += gravity.y * dt;
        }

        if (st.jumpBufferTimer > 0.0f && st.coyoteTimer > 0.0f) {
            vel.y              = tuning.jumpSpeed;
            st.jumpBufferTimer = 0.0f;
            st.coyoteTimer     = 0.0f;
        }

        if (glm::dot(in.pendingImpulse, in.pendingImpulse) > 1e-8f) {
            vel += in.pendingImpulse;
            in.pendingImpulse = glm::vec3(0.0f);
        }

        st.verticalSpeed = vel.y;
        return vel;
    }

} // namespace Lynn::Physics

namespace Lynn::Module {

    namespace CharacterDetail {

        class CharacterSubstepHook final : public Physics::IPhysicsSubstepHook {
        public:
            int32_t priority() const override { return 0; }

            void onPreSubstep(flecs::world& world, Physics::PhysicsRuntime& rt, float fixedDt, uint32_t) override {
                const auto& cfg = world.ensure<Component::PhysicsSimulationConfig>();
                // 1. Pre-step CharacterRigidBody (JPH::Character)
                world.query_builder<Component::CharacterRigidBody, Component::CharacterInput,
                                    Component::CharacterState, Component::PhysicsPose>()
                    .with<Component::PhysicsActive>()
                    .build()
                    .each([&](flecs::entity e, Component::CharacterRigidBody& ch,
                              Component::CharacterInput& in, Component::CharacterState& st,
                              Component::PhysicsPose& pose) {
                    if (!ch.character) return;
                    const Component::CharacterTuning tuning = e.has<Component::CharacterTuning>()
                        ? *e.try_get<Component::CharacterTuning>() : Component::CharacterTuning{};

                    const glm::vec3 curPos = Physics::toGlmVec3(ch.character->GetPosition());
                    const glm::quat curRot = glm::angleAxis(st.yaw, glm::vec3(0.0f, 1.0f, 0.0f));
                    pose.prevPosition = pose.initialized ? pose.currPosition : curPos;
                    pose.prevRotation = pose.initialized ? pose.currRotation : curRot;

                    if (in.hasTeleport) {
                        ch.character->SetPositionAndRotation(
                            Physics::toJoltRVec3(in.teleportTarget),
                            Physics::toJoltQuat(glm::angleAxis(in.yaw, glm::vec3(0.0f, 1.0f, 0.0f))));
                        ch.character->SetLinearVelocity(::JPH::Vec3::sZero());
                        st.verticalSpeed = 0.0f;
                        in.hasTeleport   = false;
                    }

                    if (in.wantsCrouch != ch.isCrouching && ch.crouchingShape && ch.standingShape) {
                        const ::JPH::ShapeRefC target = in.wantsCrouch ? ch.crouchingShape : ch.standingShape;
                        if (ch.character->SetShape(target.GetPtr(), 0.05f, true)) {
                            ch.isCrouching = in.wantsCrouch;
                            st.isCrouching = ch.isCrouching;
                        }
                    }

                    const bool grounded = (ch.character->GetGroundState() == ::JPH::CharacterBase::EGroundState::OnGround);
                    const glm::vec3 gVel = Physics::toGlmVec3(ch.character->GetGroundVelocity());
                    st.verticalSpeed = ch.character->GetLinearVelocity().GetY();
                    const glm::vec3 newVel = Physics::computeCharacterSubstepVelocity(
                        in, tuning, st, grounded, gVel, cfg.gravity, fixedDt);
                    ch.character->SetLinearVelocity(Physics::toJoltVec3(newVel));
                });

                // 2. Capture prevPose for CharacterVirtual before post-step ExtendedUpdate
                world.query_builder<Component::CharacterVirtual, const Component::CharacterState, Component::PhysicsPose>()
                    .with<Component::PhysicsActive>()
                    .build()
                    .each([&](Component::CharacterVirtual& cv, const Component::CharacterState& st,
                              Component::PhysicsPose& pose) {
                    if (!cv.character) return;
                    const glm::vec3 curPos = Physics::toGlmVec3(cv.character->GetPosition());
                    const glm::quat curRot = glm::angleAxis(st.yaw, glm::vec3(0.0f, 1.0f, 0.0f));
                    pose.prevPosition = pose.initialized ? pose.currPosition : curPos;
                    pose.prevRotation = pose.initialized ? pose.currRotation : curRot;
                });
            }

            void onPostSubstep(flecs::world& world, Physics::PhysicsRuntime& rt, float fixedDt, uint32_t) override {
                const auto& cfg = world.ensure<Component::PhysicsSimulationConfig>();
                const auto& reg = world.ensure<Component::PhysicsLayerRegistry>();
                auto& ps = rt.getPhysicsSystem();

                // 1. PostSimulation for CharacterRigidBody (JPH::Character)
                world.query_builder<Component::CharacterRigidBody, const Component::CharacterRigidBodyDesc,
                                    Component::CharacterState, Component::PhysicsPose>()
                    .with<Component::PhysicsActive>()
                    .build()
                    .each([&](flecs::entity e, Component::CharacterRigidBody& ch,
                              const Component::CharacterRigidBodyDesc& desc,
                              Component::CharacterState& st, Component::PhysicsPose& pose) {
                    if (!ch.character) return;
                    ch.character->PostSimulation(desc.maxSeparationDistance);
                    st.groundState    = Physics::toCharacterGroundState(ch.character->GetGroundState());
                    st.onGround       = (st.groundState == Component::CharacterGroundState::OnGround);
                    st.groundNormal   = Physics::toGlmVec3(ch.character->GetGroundNormal());
                    st.groundVelocity = Physics::toGlmVec3(ch.character->GetGroundVelocity());
                    st.groundEntity   = rt.getBodyTable().get(ch.character->GetGroundBodyID());
                    st.velocity       = Physics::toGlmVec3(ch.character->GetLinearVelocity());
                    st.verticalSpeed  = st.velocity.y;
                    pose.currPosition = Physics::toGlmVec3(ch.character->GetPosition());
                    pose.currRotation = glm::angleAxis(st.yaw, glm::vec3(0.0f, 1.0f, 0.0f));
                    pose.initialized  = true;
                });

                // 2. ExtendedUpdate for CharacterVirtual (JPH::CharacterVirtual) inside the exact fixed-dt substep!
                world.query_builder<Component::CharacterVirtual, const Component::CharacterVirtualDesc,
                                    Component::CharacterInput, Component::CharacterState, Component::PhysicsPose>()
                    .with<Component::PhysicsActive>()
                    .build()
                    .each([&](flecs::entity e, Component::CharacterVirtual& cv,
                              const Component::CharacterVirtualDesc& desc,
                              Component::CharacterInput& in, Component::CharacterState& st,
                              Component::PhysicsPose& pose) {
                    if (!cv.character) return;
                    const Component::CharacterTuning tuning = e.has<Component::CharacterTuning>()
                        ? *e.try_get<Component::CharacterTuning>() : Component::CharacterTuning{};

                    if (in.hasTeleport) {
                        cv.character->SetPosition(Physics::toJoltRVec3(in.teleportTarget));
                        cv.character->SetLinearVelocity(::JPH::Vec3::sZero());
                        st.verticalSpeed = 0.0f;
                        in.hasTeleport   = false;
                    }

                    const PhysicsLayer layer = desc.layer.isValid() ? desc.layer : reg.defaultDynamicLayer();
                    const auto bpFilter  = ps.GetDefaultBroadPhaseLayerFilter(static_cast<::JPH::ObjectLayer>(layer));
                    const auto objFilter = ps.GetDefaultLayerFilter(static_cast<::JPH::ObjectLayer>(layer));
                    ::JPH::BodyFilter bodyFilter;
                    ::JPH::ShapeFilter shapeFilter;

                    if (in.wantsCrouch != cv.isCrouching && cv.crouchingShape && cv.standingShape) {
                        const ::JPH::ShapeRefC target = in.wantsCrouch ? cv.crouchingShape : cv.standingShape;
                        if (cv.character->SetShape(target.GetPtr(), 0.05f, bpFilter, objFilter,
                                                   bodyFilter, shapeFilter, *rt.getTempAllocator())) {
                            cv.isCrouching = in.wantsCrouch;
                            st.isCrouching = cv.isCrouching;
                        }
                    }

                    const bool grounded = (cv.character->GetGroundState() == ::JPH::CharacterBase::EGroundState::OnGround);
                    const glm::vec3 gVel = Physics::toGlmVec3(cv.character->GetGroundVelocity());
                    st.verticalSpeed = cv.character->GetLinearVelocity().GetY();
                    const glm::vec3 newVel = Physics::computeCharacterSubstepVelocity(
                        in, tuning, st, grounded, gVel, cfg.gravity, fixedDt);
                    cv.character->SetLinearVelocity(Physics::toJoltVec3(newVel));

                    ::JPH::CharacterVirtual::ExtendedUpdateSettings ext{};
                    ext.mStickToFloorStepDown   = ::JPH::Vec3(0.0f, -desc.stickToFloorDistance, 0.0f);
                    ext.mWalkStairsStepUp       = ::JPH::Vec3(0.0f,  desc.stepUpHeight, 0.0f);
                    cv.character->ExtendedUpdate(
                        fixedDt, Physics::toJoltVec3(cfg.gravity), ext,
                        bpFilter, objFilter, bodyFilter, shapeFilter, *rt.getTempAllocator());

                    st.groundState    = Physics::toCharacterGroundState(cv.character->GetGroundState());
                    st.onGround       = (st.groundState == Component::CharacterGroundState::OnGround);
                    st.groundNormal   = Physics::toGlmVec3(cv.character->GetGroundNormal());
                    st.groundVelocity = Physics::toGlmVec3(cv.character->GetGroundVelocity());
                    st.groundEntity   = rt.getBodyTable().get(cv.character->GetGroundBodyID());
                    st.velocity       = Physics::toGlmVec3(cv.character->GetLinearVelocity());
                    st.verticalSpeed  = st.velocity.y;
                    pose.currPosition = Physics::toGlmVec3(cv.character->GetPosition());
                    pose.currRotation = glm::angleAxis(st.yaw, glm::vec3(0.0f, 1.0f, 0.0f));
                    pose.initialized  = true;
                });
            }
        };

    } // namespace CharacterDetail

    struct PhysicsCharacterModule {
        explicit PhysicsCharacterModule(flecs::world& world) {
            using namespace Component;
            using Transform = Component::Transform;
            world.import<PhysicsCore>();

            world.component<CharacterInput>();
            world.component<CharacterTuning>();
            world.component<CharacterState>();
            world.component<CharacterRigidBodyDesc>();
            world.component<CharacterRigidBody>();
            world.component<CharacterVirtualDesc>();
            world.component<CharacterVirtual>();
            world.component<CharacterDirty>();

            Physics::getRuntime(world).addSubstepHook(std::make_shared<CharacterDetail::CharacterSubstepHook>());

            const flecs::entity pSyncIn  = world.lookup("::Lynn::PhysicsPhase::SyncIn");
            const flecs::entity pSyncOut = world.lookup("::Lynn::PhysicsPhase::SyncOut");
            const flecs::entity pQueries = world.lookup("::Lynn::PhysicsPhase::Queries");

            world.observer<const CharacterRigidBodyDesc>().with<Transform>().filter()
                .event(flecs::OnAdd).event(flecs::OnSet)
                .each([](flecs::entity e, const CharacterRigidBodyDesc&) {
                    if (!e.has<CharacterRigidBody>()) e.add<CharacterDirty>();
                });
            world.observer<const CharacterVirtualDesc>().with<Transform>().filter()
                .event(flecs::OnAdd).event(flecs::OnSet)
                .each([](flecs::entity e, const CharacterVirtualDesc&) {
                    if (!e.has<CharacterVirtual>()) e.add<CharacterDirty>();
                });

            // Clean teardown for both character types
            world.observer<const CharacterRigidBody>().event(flecs::OnRemove)
                .each([](flecs::entity e, const CharacterRigidBody& ch) {
                    if (!ch.character) return;
                    Physics::cleanupEntityContacts(e, true);
                    if (auto* rt = Physics::tryGetRuntime(e.world()); rt && rt->isInitialized()) {
                        const ::JPH::BodyID bid = ch.character->GetBodyID();
                        ch.character->RemoveFromPhysicsSystem();
                        rt->unregisterExternalBody(bid);
                    }
                });

            world.observer<const CharacterVirtual>().event(flecs::OnRemove)
                .each([](flecs::entity e, const CharacterVirtual& cv) {
                    if (!cv.character) return;
                    Physics::cleanupEntityContacts(e, true);
                    if (auto* rt = Physics::tryGetRuntime(e.world()); rt && rt->isInitialized()) {
                        rt->getCharVsChar().Remove(cv.character.GetPtr());
                        if (!cv.innerBodyId.IsInvalid()) rt->unregisterExternalBody(cv.innerBodyId);
                    }
                });

            // 1. Build Characters in PhysicsSyncIn
            world.system("Lynn::Physics::BuildCharacters")
                .kind(pSyncIn)
                .immediate()
                .run([](flecs::iter& it) {
                    while (it.next()) {}
                    flecs::world w = it.world();
                    auto& rt = Physics::getRuntime(w);
                    if (!rt.isInitialized()) return;
                    const auto& reg = w.ensure<PhysicsLayerRegistry>();

                    std::vector<flecs::entity_t> dirty;
                    w.query_builder<const Transform>().with<CharacterDirty>().build()
                        .each([&](flecs::entity e, const Transform&) { dirty.push_back(e.id()); });

                    for (flecs::entity_t eid : dirty) {
                        flecs::entity e(w, eid);
                        if (!e.is_alive()) continue;
                        e.remove<CharacterDirty>();
                        const auto* tfPtr = e.try_get<Transform>();
                        if (!tfPtr) continue;
                        const Transform tfCopy = *tfPtr;

                        if (const auto* dPtr = e.try_get<CharacterRigidBodyDesc>(); dPtr && !e.has<CharacterRigidBody>()) {
                            const CharacterRigidBodyDesc d = *dPtr;
                            auto stand = Physics::makeFeetOriginCapsule(d.standingRadius, d.standingHalfHeight);
                            auto crouch = Physics::makeFeetOriginCapsule(d.standingRadius, d.crouchingHalfHeight);
                            if (stand) {
                                ::JPH::CharacterSettings cs;
                                cs.mShape         = stand;
                                cs.mMaxSlopeAngle = glm::radians(d.maxSlopeDegrees);
                                cs.mLayer         = static_cast<::JPH::ObjectLayer>(d.layer.isValid() ? d.layer : reg.defaultDynamicLayer());
                                cs.mMass          = d.mass;
                                cs.mFriction      = d.friction;
                                cs.mGravityFactor = d.gravityFactor;
                                cs.mSupportingVolume = ::JPH::Plane(::JPH::Vec3::sAxisY(), -d.standingRadius);

                                auto ch = ::JPH::Ref<::JPH::Character>(new ::JPH::Character(
                                    &cs, Physics::toJoltRVec3(tfCopy.position), ::JPH::Quat::sIdentity(),
                                    static_cast<::JPH::uint64>(eid), &rt.getPhysicsSystem()));
                                if (!e.has<PhysicsInactive>() && !e.has<PhysicsFrozenByTerrain>()) {
                                    ch->AddToPhysicsSystem(::JPH::EActivation::Activate);
                                    e.add<PhysicsActive>();
                                }
                                rt.registerExternalBody(ch->GetBodyID(), eid, false, true);
                                e.set<CharacterRigidBody>({ch, stand, crouch, false});
                                if (!e.has<CharacterInput>()) e.set<CharacterInput>({});
                                if (!e.has<CharacterState>()) e.set<CharacterState>({});
                                e.set<PhysicsPose>({tfCopy.position, tfCopy.rotation, tfCopy.position, tfCopy.rotation, true});
                            }
                        }

                        if (const auto* dPtr = e.try_get<CharacterVirtualDesc>(); dPtr && !e.has<CharacterVirtual>()) {
                            const CharacterVirtualDesc d = *dPtr;
                            auto stand = Physics::makeFeetOriginCapsule(d.standingRadius, d.standingHalfHeight);
                            auto crouch = Physics::makeFeetOriginCapsule(d.standingRadius, d.crouchingHalfHeight);
                            if (stand) {
                                ::JPH::CharacterVirtualSettings vs;
                                vs.mShape                     = stand;
                                vs.mMaxSlopeAngle             = glm::radians(d.maxSlopeDegrees);
                                vs.mMass                      = d.mass;
                                vs.mMaxStrength               = d.maxStrength;
                                vs.mPredictiveContactDistance = d.predictiveContactDistance;
                                vs.mSupportingVolume          = ::JPH::Plane(::JPH::Vec3::sAxisY(), -d.standingRadius);
                                if (d.enableInnerBody) {
                                    vs.mInnerBodyShape = stand;
                                    vs.mInnerBodyLayer = static_cast<::JPH::ObjectLayer>(d.layer.isValid() ? d.layer : reg.defaultDynamicLayer());
                                }

                                auto cv = ::JPH::Ref<::JPH::CharacterVirtual>(new ::JPH::CharacterVirtual(
                                    &vs, Physics::toJoltRVec3(tfCopy.position), ::JPH::Quat::sIdentity(),
                                    static_cast<::JPH::uint64>(eid), &rt.getPhysicsSystem()));
                                cv->SetListener(rt.getCharacterListener());
                                cv->SetCharacterVsCharacterCollision(&rt.getCharVsChar());
                                rt.getCharVsChar().Add(cv.GetPtr());

                                ::JPH::BodyID innerId = cv->GetInnerBodyID();
                                if (!innerId.IsInvalid()) {
                                    rt.getBodyInterface().SetUserData(innerId, static_cast<::JPH::uint64>(eid));
                                    rt.registerExternalBody(innerId, eid, false, true);
                                }
                                if (!e.has<PhysicsInactive>() && !e.has<PhysicsFrozenByTerrain>()) {
                                    e.add<PhysicsActive>();
                                }
                                e.set<CharacterVirtual>({cv, stand, crouch, innerId, false});
                                if (!e.has<CharacterInput>()) e.set<CharacterInput>({});
                                if (!e.has<CharacterState>()) e.set<CharacterState>({});
                                e.set<PhysicsPose>({tfCopy.position, tfCopy.rotation, tfCopy.position, tfCopy.rotation, true});
                            }
                        }
                    }
                });

            // 2. Interpolate Character Poses -> Transform in PhysicsSyncOut
            world.system("Lynn::Physics::InterpolateCharacters")
                .kind(pSyncOut)
                .immediate()
                .run([](flecs::iter& it) {
                    while (it.next()) {}
                    flecs::world w = it.world();
                    auto& rt = Physics::getRuntime(w);
                    if (!rt.isInitialized()) return;
                    const float alpha = rt.getInterpolationAlpha();

                    w.query_builder<Transform, const PhysicsPose, const CharacterRigidBody>()
                        .with<PhysicsActive>().build()
                        .each([&](Transform& tf, const PhysicsPose& pose, const CharacterRigidBody&) {
                        if (!pose.initialized) return;
                        tf.position = glm::mix(pose.prevPosition, pose.currPosition, alpha);
                        tf.rotation = glm::normalize(glm::slerp(pose.prevRotation, pose.currRotation, alpha));
                    });
                    w.query_builder<Transform, const PhysicsPose, const CharacterVirtual>()
                        .with<PhysicsActive>().build()
                        .each([&](Transform& tf, const PhysicsPose& pose, const CharacterVirtual&) {
                        if (!pose.initialized) return;
                        tf.position = glm::mix(pose.prevPosition, pose.currPosition, alpha);
                        tf.rotation = glm::normalize(glm::slerp(pose.prevRotation, pose.currRotation, alpha));
                    });
                });

            world.system("Lynn::Physics::UpdateCharacterStats")
                .kind(pQueries)
                .immediate()
                .run([](flecs::iter& it) {
                    while (it.next()) {}
                    flecs::world w = it.world();
                    uint32_t count = 0u;
                    w.query_builder<const CharacterRigidBody>().with<PhysicsActive>().build()
                        .each([&](const CharacterRigidBody&) { ++count; });
                    w.query_builder<const CharacterVirtual>().with<PhysicsActive>().build()
                        .each([&](const CharacterVirtual&) { ++count; });
                    w.ensure<PhysicsStats>().activeCharacters = count;
                });
        }
    };

} // namespace Lynn::Module
