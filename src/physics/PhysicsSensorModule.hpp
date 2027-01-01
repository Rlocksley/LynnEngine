#pragma once

#include "PhysicsCore.hpp"
#include "PhysicsShapes.hpp"
#include "component/Transform.hpp"

#include <Jolt/Physics/Collision/CollideShape.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>

namespace Lynn::Module {

    namespace SensorDetail {

        class SensorSubstepHook final : public Physics::IPhysicsSubstepHook {
        public:
            int32_t priority() const override { return -9; }
            void onPreSubstep(flecs::world& world, Physics::PhysicsRuntime& rt, float fixedDt, uint32_t) override {
                auto& bi = rt.getBodyInterface();
                world.query_builder<const Component::Transform, const Component::PhysicsSensor, const Component::PhysicsBody>()
                    .with<Component::PhysicsActive>()
                    .build()
                    .each([&](const Component::Transform& tf, const Component::PhysicsSensor& s,
                              const Component::PhysicsBody& b) {
                    if (s.motionKind != 1u || b.id.IsInvalid() || !rt.isInWorld(b.id)) return;
                    bi.MoveKinematic(b.id, Physics::toJoltRVec3(tf.position), Physics::toJoltQuat(tf.rotation), fixedDt);
                });
            }
        };

    } // namespace SensorDetail

    // Dedicated Sensor & Overlap Volume Feature Module:
    //   - Solves Jolt's static-sensor-vs-kinematic blind spot via mCollideKinematicVsNonDynamic = true
    //   - Evaluates one-shot & continuous PhysicsOverlapQuery AoE volumes via NarrowPhaseQuery::CollideShape
    struct PhysicsSensorModule {
        explicit PhysicsSensorModule(flecs::world& world) {
            using namespace Component;
            using Transform = Component::Transform;
            world.import<PhysicsCore>();

            world.component<PhysicsSensor>();
            world.component<PhysicsOverlapQuery>();
            world.component<PhysicsOverlapResult>();

            Physics::getRuntime(world).addSubstepHook(std::make_shared<SensorDetail::SensorSubstepHook>());

            const flecs::entity pSyncIn  = world.lookup("::Lynn::PhysicsPhase::SyncIn");
            const flecs::entity pQueries = world.lookup("::Lynn::PhysicsPhase::Queries");

            world.observer<const PhysicsSensor>()
                .with<Transform>().filter()
                .event(flecs::OnAdd).event(flecs::OnSet)
                .each([](flecs::entity e, const PhysicsSensor&) {
                    if (!e.has<PhysicsBody>()) e.add<PhysicsBodyDirty>();
                });

            world.observer<const Transform>()
                .with<PhysicsSensor>().filter()
                .event(flecs::OnAdd)
                .each([](flecs::entity e, const Transform&) {
                    if (!e.has<PhysicsBody>()) e.add<PhysicsBodyDirty>();
                });

            // 1. Batched PhysicsSensor creation in PhysicsSyncIn
            world.system("Lynn::Physics::BuildSensors")
                .kind(pSyncIn)
                .immediate()
                .run([](flecs::iter& it) {
                    while (it.next()) {}
                    flecs::world w = it.world();
                    auto& rt = Physics::getRuntime(w);
                    if (!rt.isInitialized()) return;

                    const auto& reg  = w.ensure<PhysicsLayerRegistry>();
                    auto& shapeSys   = w.ensure<Physics::PhysicsShapeSystemRef>();

                    std::vector<flecs::entity_t> dirtyIds;
                    w.query_builder<const PhysicsSensor, const Transform>()
                        .with<PhysicsBodyDirty>()
                        .without<PhysicsBody>()
                        .build()
                        .each([&](flecs::entity e, const PhysicsSensor&, const Transform&) {
                            dirtyIds.push_back(e.id());
                        });

                    std::vector<::JPH::BodyID> batchAdd;
                    bool addedStatic = false;
                    for (flecs::entity_t eid : dirtyIds) {
                        flecs::entity e(w, eid);
                        if (!e.is_alive()) continue;
                        e.remove<PhysicsBodyDirty>();
                        const auto* s  = e.try_get<PhysicsSensor>();
                        const auto* tf = e.try_get<Transform>();
                        if (!s || !tf) continue;

                        ::JPH::ShapeRefC shape = Physics::buildShapeCached(
                            w, *shapeSys.cache, s->shape, s->halfExtents, s->localOffset,
                            s->localRotation, glm::vec3(0.0f), s->meshAsset, s->meshScale,
                            s->convexPoints, s->subShapes);
                        if (!shape) continue;

                        const ::JPH::EMotionType mt =
                            (s->motionKind == 1u) ? ::JPH::EMotionType::Kinematic :
                            (s->motionKind == 2u) ? ::JPH::EMotionType::Dynamic :
                                                    ::JPH::EMotionType::Static;
                        const PhysicsLayer layer = s->layer.isValid() ? s->layer : reg.defaultSensorLayer();

                        ::JPH::BodyCreationSettings bcs(
                            shape.GetPtr(),
                            Physics::toJoltRVec3(tf->position),
                            Physics::toJoltQuat(tf->rotation),
                            mt,
                            static_cast<::JPH::ObjectLayer>(layer));
                        bcs.mIsSensor = true;
                        if (mt != ::JPH::EMotionType::Dynamic && (s->filter.detectKinematic || s->filter.detectCharacters)) {
                            bcs.mCollideKinematicVsNonDynamic = true;
                        }
                        if (mt == ::JPH::EMotionType::Dynamic) {
                            bcs.mGravityFactor = 0.0f;
                        }

                        const ::JPH::BodyID id = rt.createBody(bcs, eid);
                        if (id.IsInvalid()) continue;

                        e.set<PhysicsBody>({id});
                        if (!e.has<PhysicsInactive>() && !e.has<PhysicsFrozenByTerrain>()) {
                            e.add<PhysicsActive>();
                            batchAdd.push_back(id);
                            if (mt == ::JPH::EMotionType::Static) addedStatic = true;
                        }
                    }

                    if (!batchAdd.empty()) rt.addBodies(batchAdd, true);
                    if (addedStatic) rt.markBroadPhaseDirty();
                });

            // 2. One-shot & continuous AoE PhysicsOverlapQuery evaluation (PhysicsQueries)
            world.system("Lynn::Physics::EvaluateOverlapQueries")
                .kind(pQueries)
                .immediate()
                .run([](flecs::iter& it) {
                    while (it.next()) {}
                    flecs::world w = it.world();
                    auto& rt = Physics::getRuntime(w);
                    if (!rt.isInitialized()) return;

                    auto& shapeSys = w.ensure<Physics::PhysicsShapeSystemRef>();
                    const auto& npq = rt.getPhysicsSystem().GetNarrowPhaseQuery();

                    std::vector<flecs::entity_t> queryIds;
                    w.each([&](flecs::entity e, const PhysicsOverlapQuery&) { queryIds.push_back(e.id()); });

                    for (flecs::entity_t eid : queryIds) {
                        flecs::entity e(w, eid);
                        if (!e.is_alive()) continue;
                        const auto* q = e.try_get<PhysicsOverlapQuery>();
                        if (!q) continue;

                        ::JPH::ShapeRefC shape = Physics::buildShapeCached(
                            w, *shapeSys.cache, q->shape, q->halfExtents, glm::vec3(0.0f),
                            glm::quat(1.0f, 0.0f, 0.0f, 0.0f), glm::vec3(0.0f), 0u, glm::vec3(1.0f), {}, {});
                        PhysicsOverlapResult res{};
                        if (shape) {
                            ::JPH::AllHitCollisionCollector<::JPH::CollideShapeCollector> collector;
                            ::JPH::CollideShapeSettings settings;
                            const ::JPH::RMat44 com = ::JPH::RMat44::sRotationTranslation(
                                Physics::toJoltQuat(q->rotation), Physics::toJoltRVec3(q->position));

                            ::JPH::BroadPhaseLayerFilter bpFilter;
                            Physics::LayerMaskObjectFilter objFilter(q->layerMask);
                            Physics::QueryBodyFilter bodyFilter(q->ignoreEntity, !q->includeSensors);

                            npq.CollideShape(shape.GetPtr(), ::JPH::Vec3::sReplicate(1.0f), com,
                                             settings, ::JPH::RVec3::sZero(), collector,
                                             bpFilter, objFilter, bodyFilter);

                            std::unordered_set<flecs::entity_t> seen;
                            for (const auto& hit : collector.mHits) {
                                const flecs::entity_t hitEnt = rt.getBodyTable().get(hit.mBodyID2);
                                if (hitEnt != 0u && hitEnt != q->ignoreEntity && seen.insert(hitEnt).second) {
                                    res.entities.push_back(hitEnt);
                                }
                            }
                        }
                        const bool isOneShot = q->oneShot;
                        e.set<PhysicsOverlapResult>(std::move(res));
                        if (isOneShot) e.remove<PhysicsOverlapQuery>();
                    }
                });
        }
    };

} // namespace Lynn::Module
