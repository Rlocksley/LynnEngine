#pragma once

#include "PhysicsCore.hpp"
#include "PhysicsShapes.hpp"
#include "component/Transform.hpp"

namespace Lynn::Module {

    namespace RigidBodyDetail {

        inline ::JPH::EMotionType toJoltMotion(Component::BodyKind k) {
            switch (k) {
                case Component::BodyKind::Static:    return ::JPH::EMotionType::Static;
                case Component::BodyKind::Kinematic: return ::JPH::EMotionType::Kinematic;
                case Component::BodyKind::Dynamic:
                default:                             return ::JPH::EMotionType::Dynamic;
            }
        }

        inline ::JPH::EMotionQuality toJoltQuality(Component::MotionQuality q) {
            return (q == Component::MotionQuality::LinearCast)
                ? ::JPH::EMotionQuality::LinearCast
                : ::JPH::EMotionQuality::Discrete;
        }

        inline PhysicsLayer resolveLayer(const Component::PhysicsLayerRegistry& reg, const Component::RigidBodyDesc& d) {
            if (d.layer.isValid()) return d.layer;
            if (d.isSensor) return reg.defaultSensorLayer();
            if (d.kind == Component::BodyKind::Static) return reg.defaultStaticLayer();
            return reg.defaultDynamicLayer();
        }

        // Fixed-timestep substep hook for Kinematic Sweep interpolation + prevPose capture!
        class RigidBodySubstepHook final : public Physics::IPhysicsSubstepHook {
        public:
            int32_t priority() const override { return -10; } // Run before Jolt step & characters

            void onPreSubstep(flecs::world& world, Physics::PhysicsRuntime& rt, float fixedDt, uint32_t /*stepIdx*/) override {
                auto& bi = rt.getBodyInterface();
                // Capture prevPose before this substep for smooth render-frame interpolation
                world.query_builder<const Component::PhysicsBody, Component::PhysicsPose>()
                    .with<Component::PhysicsActive>()
                    .build()
                    .each([&](const Component::PhysicsBody& b, Component::PhysicsPose& pose) {
                    if (b.id.IsInvalid() || !rt.isInWorld(b.id)) return;
                    if (pose.initialized) {
                        pose.prevPosition = pose.currPosition;
                        pose.prevRotation = pose.currRotation;
                    } else {
                        ::JPH::RVec3 p; ::JPH::Quat q;
                        bi.GetPositionAndRotation(b.id, p, q);
                        pose.prevPosition = pose.currPosition = Physics::toGlmVec3(p);
                        pose.prevRotation = pose.currRotation = Physics::toGlmQuat(q);
                        pose.initialized  = true;
                    }
                });

                // Drive Kinematic bodies via MoveKinematic (Sweep) or SetPositionAndRotation (Teleport)
                world.query_builder<const Component::Transform, const Component::RigidBodyDesc, const Component::PhysicsBody>()
                    .with<Component::PhysicsKinematic>()
                    .with<Component::PhysicsActive>()
                    .build()
                    .each([&](const Component::Transform& tf, const Component::RigidBodyDesc& d,
                              const Component::PhysicsBody& b) {
                    if (b.id.IsInvalid() || !rt.isInWorld(b.id)) return;
                    if (d.kinematicMode == Component::KinematicMoveMode::Teleport) {
                        bi.SetPositionAndRotation(b.id, Physics::toJoltRVec3(tf.position), Physics::toJoltQuat(tf.rotation),
                                                  ::JPH::EActivation::Activate);
                    } else {
                        bi.MoveKinematic(b.id, Physics::toJoltRVec3(tf.position), Physics::toJoltQuat(tf.rotation), fixedDt);
                    }
                });
            }

            void onPostSubstep(flecs::world& world, Physics::PhysicsRuntime& rt, float /*fixedDt*/, uint32_t /*stepIdx*/) override {
                auto& bi = rt.getBodyInterface();
                world.query_builder<const Component::PhysicsBody, Component::PhysicsPose>()
                    .with<Component::PhysicsDynamic>()
                    .with<Component::PhysicsActive>()
                    .build()
                    .each([&](const Component::PhysicsBody& b, Component::PhysicsPose& pose) {
                    if (b.id.IsInvalid() || !rt.isInWorld(b.id)) return;
                    ::JPH::RVec3 p; ::JPH::Quat q;
                    bi.GetPositionAndRotation(b.id, p, q);
                    pose.currPosition = Physics::toGlmVec3(p);
                    pose.currRotation = Physics::toGlmQuat(q);
                    if (!pose.initialized) {
                        pose.prevPosition = pose.currPosition;
                        pose.prevRotation = pose.currRotation;
                        pose.initialized  = true;
                    }
                });
            }
        };

    } // namespace RigidBodyDetail

    // Composable AAA Rigid Body Feature Module:
    //   - Order-independent dirty-tag observers + batched AddBodiesPrepare/Finalize
    //   - Shared PhysicsShapeCache + AsyncShapeBaker off-thread baking
    //   - Forces, Impulses, Velocity sync, Teleports, Sleep/Wake, Live Mutation, Pose Interpolation
    struct PhysicsRigidBody {
        explicit PhysicsRigidBody(flecs::world& world) {
            using namespace Component;
            using Transform = Component::Transform;
            world.import<PhysicsCore>();

            world.component<RigidBodyDesc>();
            world.component<PhysicsForce>();
            world.component<PhysicsImpulse>();
            world.component<PhysicsVelocity>();
            world.component<PhysicsTeleport>();
            world.component<PhysicsWake>();
            world.component<PhysicsSleep>();

            Physics::getRuntime(world).addSubstepHook(std::make_shared<RigidBodyDetail::RigidBodySubstepHook>());

            const flecs::entity pSyncIn  = world.lookup("::Lynn::PhysicsPhase::SyncIn");
            const flecs::entity pPreSub  = world.lookup("::Lynn::PhysicsPhase::PreSubstep");
            const flecs::entity pSyncOut = world.lookup("::Lynn::PhysicsPhase::SyncOut");

            // Order-independent observer pair for RigidBodyDesc + Transform
            world.observer<const RigidBodyDesc>()
                .with<Transform>().filter()
                .event(flecs::OnAdd).event(flecs::OnSet)
                .each([](flecs::entity e, const RigidBodyDesc&) {
                    if (e.has<PhysicsBody>()) e.add<PhysicsConfigDirty>();
                    else e.add<PhysicsBodyDirty>();
                });

            world.observer<const Transform>()
                .with<RigidBodyDesc>().filter()
                .event(flecs::OnAdd)
                .each([](flecs::entity e, const Transform&) {
                    if (!e.has<PhysicsBody>()) e.add<PhysicsBodyDirty>();
                });

            world.observer().with<PhysicsActive>().with<PhysicsBody>().event(flecs::OnAdd)
                .each([](flecs::entity e) { e.add<PhysicsActivationDirty>(); });
            world.observer().with<PhysicsInactive>().with<PhysicsBody>().event(flecs::OnAdd)
                .each([](flecs::entity e) { e.add<PhysicsActivationDirty>(); });

            // 1. Batched RigidBody creation + AsyncShapeBaker drain + live mutation (PhysicsSyncIn)
            world.system("Lynn::Physics::BuildRigidBodies")
                .kind(pSyncIn)
                .immediate()
                .run([](flecs::iter& it) {
                    while (it.next()) {}
                    flecs::world w = it.world();
                    auto& rt = Physics::getRuntime(w);
                    if (!rt.isInitialized()) return;

                    const auto& reg   = w.ensure<PhysicsLayerRegistry>();
                    auto& shapeSys    = w.ensure<Physics::PhysicsShapeSystemRef>();

                    // Helper to instantiate a Jolt body from a ready JPH::ShapeRefC
                    std::vector<::JPH::BodyID> toAddActive;
                    std::vector<::JPH::BodyID> toAddAsleep;
                    bool addedAnyStatic = false;

                    auto finalizeBody = [&](flecs::entity e, const RigidBodyDesc d, const Transform tf, ::JPH::ShapeRefC shape) {
                        if (!shape) return;
                        const PhysicsLayer layer = RigidBodyDetail::resolveLayer(reg, d);
                        ::JPH::BodyCreationSettings bcs(
                            shape.GetPtr(),
                            Physics::toJoltRVec3(tf.position),
                            Physics::toJoltQuat(tf.rotation),
                            RigidBodyDetail::toJoltMotion(d.kind),
                            static_cast<::JPH::ObjectLayer>(layer));

                        bcs.mFriction          = d.friction;
                        bcs.mRestitution       = d.restitution;
                        bcs.mIsSensor          = d.isSensor;
                        bcs.mMotionQuality     = RigidBodyDetail::toJoltQuality(d.motionQuality);
                        bcs.mAllowedDOFs       = static_cast<::JPH::EAllowedDOFs>(d.allowedDOFs);
                        bcs.mGravityFactor     = d.gravityFactor;
                        bcs.mLinearDamping     = d.linearDamping;
                        bcs.mAngularDamping    = d.angularDamping;
                        bcs.mMaxLinearVelocity = d.maxLinearVelocity;
                        bcs.mMaxAngularVelocity = d.maxAngularVelocity;
                        bcs.mAllowSleeping     = d.allowSleeping;
                        bcs.mLinearVelocity    = Physics::toJoltVec3(d.linearVelocity);
                        if (d.isSensor && d.kind != BodyKind::Dynamic) {
                            bcs.mCollideKinematicVsNonDynamic = true;
                        }
                        if (d.kind == BodyKind::Dynamic && d.mass > 0.0f) {
                            bcs.mOverrideMassProperties = ::JPH::EOverrideMassProperties::CalculateInertia;
                            bcs.mMassPropertiesOverride.mMass = d.mass;
                        }

                        const ::JPH::BodyID id = rt.createBody(bcs, e.id());
                        if (id.IsInvalid()) return;

                        e.set<PhysicsBody>({id});
                        e.set<PhysicsPose>({tf.position, tf.rotation, tf.position, tf.rotation, true});
                        if (d.kind == BodyKind::Dynamic) e.add<PhysicsDynamic>();
                        else if (d.kind == BodyKind::Kinematic) e.add<PhysicsKinematic>();

                        const bool startInactive = e.has<PhysicsInactive>() || e.has<PhysicsFrozenByTerrain>();
                        if (!startInactive) {
                            e.add<PhysicsActive>();
                            if (d.startAsleep && d.kind == BodyKind::Dynamic) toAddAsleep.push_back(id);
                            else toAddActive.push_back(id);
                            if (d.kind == BodyKind::Static) addedAnyStatic = true;
                        }
                    };

                    // A. Drain completed off-thread async baked shapes
                    std::vector<Physics::AsyncShapeBaker::ReadyShape> ready;
                    shapeSys.baker->drainCompleted(ready);
                    for (auto& rs : ready) {
                        if (rs.isTerrain || !w.is_alive(rs.entity)) continue;
                        flecs::entity e(w, rs.entity);
                        e.remove<PhysicsShapeBaking>();
                        if (e.has<PhysicsBody>()) continue;
                        const auto* dPtr  = e.try_get<RigidBodyDesc>();
                        const auto* tfPtr = e.try_get<Transform>();
                        if (dPtr && tfPtr) {
                            const RigidBodyDesc dCopy = *dPtr;
                            const Transform tfCopy = *tfPtr;
                            finalizeBody(e, dCopy, tfCopy, rs.shape);
                        }
                    }

                    // B. Process newly dirty RigidBodyDesc entities
                    std::vector<flecs::entity_t> dirtyIds;
                    w.query_builder<const RigidBodyDesc, const Transform>()
                        .with<PhysicsBodyDirty>()
                        .without<PhysicsBody>()
                        .without<PhysicsShapeBaking>()
                        .build()
                        .each([&](flecs::entity e, const RigidBodyDesc&, const Transform&) {
                            dirtyIds.push_back(e.id());
                        });

                    for (flecs::entity_t eid : dirtyIds) {
                        flecs::entity e(w, eid);
                        if (!e.is_alive()) continue;
                        e.remove<PhysicsBodyDirty>();
                        const auto* dPtr  = e.try_get<RigidBodyDesc>();
                        const auto* tfPtr = e.try_get<Transform>();
                        if (!dPtr || !tfPtr) continue;
                        const RigidBodyDesc dCopy = *dPtr;
                        const Transform tfCopy = *tfPtr;

                        if (dCopy.asyncBakeShape &&
                            (dCopy.shape == ShapeKind::TriangleMesh || dCopy.shape == ShapeKind::ConvexHull) &&
                            dCopy.meshAsset != 0u && w.is_alive(dCopy.meshAsset)) {
                            if (const auto* cpuGeo = flecs::entity(w, dCopy.meshAsset).try_get<CpuMeshGeometry>()) {
                                e.add<PhysicsShapeBaking>();
                                shapeSys.baker->submitMeshShapeAsync(
                                    eid, dCopy.shape, *cpuGeo, dCopy.meshScale,
                                    dCopy.localOffset, dCopy.localRotation, dCopy.centerOfMassOffset);
                                continue;
                            }
                        }

                        ::JPH::ShapeRefC shape = Physics::buildShapeCached(
                            w, *shapeSys.cache, dCopy.shape, dCopy.halfExtents, dCopy.localOffset,
                            dCopy.localRotation, dCopy.centerOfMassOffset, dCopy.meshAsset,
                            dCopy.meshScale, dCopy.convexPoints, dCopy.subShapes);
                        finalizeBody(e, dCopy, tfCopy, std::move(shape));
                    }

                    if (!toAddActive.empty()) rt.addBodies(toAddActive, /*activate=*/true);
                    if (!toAddAsleep.empty()) rt.addBodies(toAddAsleep, /*activate=*/false);
                    if (addedAnyStatic) rt.markBroadPhaseDirty();

                    // C. Live property mutation on existing PhysicsBody (PhysicsConfigDirty)
                    std::vector<flecs::entity_t> mutatedIds;
                    w.query_builder<const RigidBodyDesc, const PhysicsBody>()
                        .with<PhysicsConfigDirty>()
                        .build()
                        .each([&](flecs::entity e, const RigidBodyDesc&, const PhysicsBody&) {
                            mutatedIds.push_back(e.id());
                        });
                    auto& bi = rt.getBodyInterface();
                    for (flecs::entity_t eid : mutatedIds) {
                        flecs::entity e(w, eid);
                        if (!e.is_alive()) continue;
                        e.remove<PhysicsConfigDirty>();
                        const auto* d = e.try_get<RigidBodyDesc>();
                        const auto* b = e.try_get<PhysicsBody>();
                        if (!d || !b || b->id.IsInvalid()) continue;

                        bi.SetFriction(b->id, d->friction);
                        bi.SetRestitution(b->id, d->restitution);
                        bi.SetGravityFactor(b->id, d->gravityFactor);
                        const PhysicsLayer layer = RigidBodyDetail::resolveLayer(reg, *d);
                        bi.SetObjectLayer(b->id, static_cast<::JPH::ObjectLayer>(layer));
                        bi.SetMotionType(b->id, RigidBodyDetail::toJoltMotion(d->kind), ::JPH::EActivation::Activate);
                        if (d->kind == BodyKind::Dynamic) { e.add<PhysicsDynamic>(); e.remove<PhysicsKinematic>(); }
                        else if (d->kind == BodyKind::Kinematic) { e.add<PhysicsKinematic>(); e.remove<PhysicsDynamic>(); }
                        else { e.remove<PhysicsDynamic>(); e.remove<PhysicsKinematic>(); }
                    }

                    // D. Manual Activation / Deactivation tag sync
                    std::vector<flecs::entity_t> actDirty;
                    w.query_builder<const PhysicsBody>().with<PhysicsActivationDirty>().build()
                        .each([&](flecs::entity e, const PhysicsBody&) { actDirty.push_back(e.id()); });
                    std::vector<::JPH::BodyID> batchAdd, batchRem;
                    for (flecs::entity_t eid : actDirty) {
                        flecs::entity e(w, eid);
                        if (!e.is_alive()) continue;
                        e.remove<PhysicsActivationDirty>();
                        const auto* b = e.try_get<PhysicsBody>();
                        if (!b || b->id.IsInvalid()) continue;
                        if (e.has<PhysicsInactive>() && rt.isInWorld(b->id)) {
                            batchRem.push_back(b->id);
                        } else if (e.has<PhysicsActive>() && !e.has<PhysicsInactive>() && !rt.isInWorld(b->id)) {
                            batchAdd.push_back(b->id);
                        }
                    }
                    if (!batchRem.empty()) rt.removeBodies(batchRem);
                    if (!batchAdd.empty()) rt.addBodies(batchAdd, true);
                });

            // 2. Apply one-shot Forces, Impulses, Velocity overrides, Teleports, Sleep/Wake (PhysicsPreSubstep)
            world.system("Lynn::Physics::ApplyCommands")
                .kind(pPreSub)
                .immediate()
                .run([](flecs::iter& it) {
                    while (it.next()) {}
                    flecs::world w = it.world();
                    auto& rt = Physics::getRuntime(w);
                    if (!rt.isInitialized()) return;
                    auto& bi = rt.getBodyInterface();

                    std::vector<flecs::entity_t> forces, impulses, teleports, wakes, sleeps;

                    w.each([&](flecs::entity e, const PhysicsBody& b, const PhysicsForce& f) {
                        if (!b.id.IsInvalid() && rt.isInWorld(b.id)) {
                            if (glm::dot(f.force, f.force) > 1e-10f) {
                                if (f.atCenter) bi.AddForce(b.id, Physics::toJoltVec3(f.force));
                                else bi.AddForce(b.id, Physics::toJoltVec3(f.force), Physics::toJoltRVec3(f.point));
                            }
                            if (glm::dot(f.torque, f.torque) > 1e-10f) {
                                bi.AddTorque(b.id, Physics::toJoltVec3(f.torque));
                            }
                        }
                        forces.push_back(e.id());
                    });
                    for (auto id : forces) { flecs::entity e(w, id); if (e.is_alive()) e.remove<PhysicsForce>(); }

                    w.each([&](flecs::entity e, const PhysicsBody& b, const PhysicsImpulse& imp) {
                        if (!b.id.IsInvalid() && rt.isInWorld(b.id)) {
                            if (glm::dot(imp.impulse, imp.impulse) > 1e-10f) {
                                if (imp.atCenter) bi.AddImpulse(b.id, Physics::toJoltVec3(imp.impulse));
                                else bi.AddImpulse(b.id, Physics::toJoltVec3(imp.impulse), Physics::toJoltRVec3(imp.point));
                            }
                            if (glm::dot(imp.angularImpulse, imp.angularImpulse) > 1e-10f) {
                                bi.AddAngularImpulse(b.id, Physics::toJoltVec3(imp.angularImpulse));
                            }
                        }
                        impulses.push_back(e.id());
                    });
                    for (auto id : impulses) { flecs::entity e(w, id); if (e.is_alive()) e.remove<PhysicsImpulse>(); }

                    w.each([&](const PhysicsBody& b, PhysicsVelocity& vel) {
                        if (b.id.IsInvalid() || !rt.isInWorld(b.id)) return;
                        if (vel.applyLinear)  { bi.SetLinearVelocity(b.id, Physics::toJoltVec3(vel.linear)); vel.applyLinear = false; }
                        if (vel.applyAngular) { bi.SetAngularVelocity(b.id, Physics::toJoltVec3(vel.angular)); vel.applyAngular = false; }
                    });

                    w.each([&](flecs::entity e, const PhysicsBody& b, const PhysicsTeleport& tp) {
                        if (!b.id.IsInvalid()) {
                            const ::JPH::Quat rot = tp.useRotation ? Physics::toJoltQuat(tp.rotation) : bi.GetRotation(b.id);
                            bi.SetPositionAndRotation(b.id, Physics::toJoltRVec3(tp.position), rot, ::JPH::EActivation::Activate);
                            if (tp.resetVelocity) bi.SetLinearAndAngularVelocity(b.id, ::JPH::Vec3::sZero(), ::JPH::Vec3::sZero());
                            if (auto* tf = e.try_get_mut<Transform>()) {
                                tf->position = tp.position;
                                if (tp.useRotation) tf->rotation = tp.rotation;
                            }
                            if (auto* pose = e.try_get_mut<PhysicsPose>()) {
                                pose->prevPosition = pose->currPosition = tp.position;
                                if (tp.useRotation) pose->prevRotation = pose->currRotation = tp.rotation;
                                pose->initialized = true;
                            }
                        }
                        teleports.push_back(e.id());
                    });
                    for (auto id : teleports) { flecs::entity e(w, id); if (e.is_alive()) e.remove<PhysicsTeleport>(); }

                    w.query_builder<const PhysicsBody>().with<PhysicsWake>().build()
                        .each([&](flecs::entity e, const PhysicsBody& b) {
                        if (!b.id.IsInvalid() && rt.isInWorld(b.id)) bi.ActivateBody(b.id);
                        wakes.push_back(e.id());
                    });
                    for (auto id : wakes) { flecs::entity e(w, id); if (e.is_alive()) e.remove<PhysicsWake>(); }

                    w.query_builder<const PhysicsBody>().with<PhysicsSleep>().build()
                        .each([&](flecs::entity e, const PhysicsBody& b) {
                        if (!b.id.IsInvalid() && rt.isInWorld(b.id)) bi.DeactivateBody(b.id);
                        sleeps.push_back(e.id());
                    });
                    for (auto id : sleeps) { flecs::entity e(w, id); if (e.is_alive()) e.remove<PhysicsSleep>(); }
                });

            // 3. Interpolate PhysicsPose -> Transform, sync PhysicsVelocity & PhysicsSleeping tag (PhysicsSyncOut)
            world.system("Lynn::Physics::PullAndInterpolate")
                .kind(pSyncOut)
                .immediate()
                .run([](flecs::iter& it) {
                    while (it.next()) {}
                    flecs::world w = it.world();
                    auto& rt = Physics::getRuntime(w);
                    if (!rt.isInitialized()) return;

                    const float alpha = rt.getInterpolationAlpha();
                    auto& bi = rt.getBodyInterface();

                    std::vector<flecs::entity_t> addSleep, remSleep;
                    w.query_builder<Transform, const PhysicsBody, const PhysicsPose>()
                        .with<PhysicsDynamic>()
                        .with<PhysicsActive>()
                        .build()
                        .each([&](flecs::entity e, Transform& tf, const PhysicsBody& b, const PhysicsPose& pose) {
                        if (b.id.IsInvalid() || !rt.isInWorld(b.id)) return;
                        if (pose.initialized) {
                            tf.position = glm::mix(pose.prevPosition, pose.currPosition, alpha);
                            tf.rotation = glm::normalize(glm::slerp(pose.prevRotation, pose.currRotation, alpha));
                        }
                        if (auto* vel = e.try_get_mut<PhysicsVelocity>()) {
                            vel->linear  = Physics::toGlmVec3(bi.GetLinearVelocity(b.id));
                            vel->angular = Physics::toGlmVec3(bi.GetAngularVelocity(b.id));
                        }
                        const bool isActive = bi.IsActive(b.id);
                        const bool hasSleepTag = e.has<PhysicsSleeping>();
                        if (!isActive && !hasSleepTag) addSleep.push_back(e.id());
                        else if (isActive && hasSleepTag) remSleep.push_back(e.id());
                    });
                    for (auto id : addSleep) { flecs::entity e(w, id); if (e.is_alive()) e.add<PhysicsSleeping>(); }
                    for (auto id : remSleep) { flecs::entity e(w, id); if (e.is_alive()) e.remove<PhysicsSleeping>(); }
                });
        }
    };

} // namespace Lynn::Module
