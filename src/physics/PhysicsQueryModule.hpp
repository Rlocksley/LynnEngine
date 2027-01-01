#pragma once

#include "PhysicsCore.hpp"
#include "PhysicsShapes.hpp"

#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/ShapeCast.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/CollidePointResult.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Body/BodyLock.h>

namespace Lynn::Module {

    struct PhysicsQueryModule {
        explicit PhysicsQueryModule(flecs::world& world) {
            using namespace Component;
            world.import<PhysicsCore>();

            world.component<PhysicsRay>();
            world.component<PhysicsRayCast>();
            world.component<PhysicsRayHit>();
            world.component<PhysicsRayAllHits>();
            world.component<PhysicsShapeCast>();
            world.component<PhysicsShapeCastHit>();
            world.component<PhysicsPointQuery>();
            world.component<PhysicsPointQueryResult>();

            const flecs::entity pQueries = world.lookup("::Lynn::PhysicsPhase::Queries");

            world.system("Lynn::Physics::SpatialQueries")
                .kind(pQueries)
                .immediate()
                .run([](flecs::iter& it) {
                    while (it.next()) {}
                    flecs::world w = it.world();
                    auto& rt = Physics::getRuntime(w);
                    if (!rt.isInitialized()) return;

                    auto& shapeSys  = w.ensure<Physics::PhysicsShapeSystemRef>();
                    const auto& npq = rt.getPhysicsSystem().GetNarrowPhaseQuery();
                    const auto& bli = rt.getPhysicsSystem().GetBodyLockInterface();

                    // 1. Single-hit & All-hits RayCasts
                    std::vector<flecs::entity_t> rayIds;
                    w.each([&](flecs::entity e, const PhysicsRay&) { rayIds.push_back(e.id()); });

                    for (flecs::entity_t eid : rayIds) {
                        flecs::entity e(w, eid);
                        if (!e.is_alive()) continue;
                        const auto* ray = e.try_get<PhysicsRay>();
                        if (!ray) continue;

                        const float dirLen = glm::length(ray->direction);
                        const glm::vec3 dir = (dirLen > 1e-6f) ? (ray->direction / dirLen) : glm::vec3(0.0f, 0.0f, -1.0f);
                        const float maxD = std::max(ray->maxDistance, 1e-4f);
                        const ::JPH::RRayCast jRay(Physics::toJoltRVec3(ray->origin), Physics::toJoltVec3(dir * maxD));

                        ::JPH::RayCastSettings settings;
                        settings.mBackFaceModeTriangles = ray->hitBackFaces
                            ? ::JPH::EBackFaceMode::CollideWithBackFaces
                            : ::JPH::EBackFaceMode::IgnoreBackFaces;
                        settings.mBackFaceModeConvex = settings.mBackFaceModeTriangles;

                        ::JPH::BroadPhaseLayerFilter bpFilter;
                        Physics::LayerMaskObjectFilter objFilter(ray->layerMask);
                        Physics::QueryBodyFilter bodyFilter(ray->ignoreEntity, ray->ignoreSensors);

                        if (e.has<PhysicsRayAllHits>()) {
                            ::JPH::AllHitCollisionCollector<::JPH::CastRayCollector> collector;
                            npq.CastRay(jRay, settings, collector, bpFilter, objFilter, bodyFilter);
                            collector.Sort();

                            PhysicsRayAllHits allOut{};
                            allOut.hits.reserve(collector.mHits.size());
                            for (const auto& h : collector.mHits) {
                                const ::JPH::RVec3 pt = jRay.GetPointOnRay(h.mFraction);
                                glm::vec3 normal(0.0f, 1.0f, 0.0f);
                                {
                                    ::JPH::BodyLockRead lock(bli, h.mBodyID);
                                    if (lock.Succeeded()) {
                                        normal = Physics::toGlmVec3(lock.GetBody().GetWorldSpaceSurfaceNormal(h.mSubShapeID2, pt));
                                    }
                                }
                                allOut.hits.push_back({
                                    rt.getBodyTable().get(h.mBodyID),
                                    h.mBodyID,
                                    h.mFraction * maxD,
                                    Physics::toGlmVec3(pt),
                                    normal,
                                    rt.getBodyTable().isSensor(h.mBodyID)
                                });
                            }
                            e.set<PhysicsRayAllHits>(std::move(allOut));
                        } else {
                            ::JPH::ClosestHitCollisionCollector<::JPH::CastRayCollector> collector;
                            npq.CastRay(jRay, settings, collector, bpFilter, objFilter, bodyFilter);
                            PhysicsRayHit hit{};
                            if (collector.HadHit()) {
                                const auto& h = collector.mHit;
                                const ::JPH::RVec3 pt = jRay.GetPointOnRay(h.mFraction);
                                glm::vec3 normal(0.0f, 1.0f, 0.0f);
                                {
                                    ::JPH::BodyLockRead lock(bli, h.mBodyID);
                                    if (lock.Succeeded()) {
                                        normal = Physics::toGlmVec3(lock.GetBody().GetWorldSpaceSurfaceNormal(h.mSubShapeID2, pt));
                                    }
                                }
                                hit.hit      = true;
                                hit.entity   = rt.getBodyTable().get(h.mBodyID);
                                hit.bodyId   = h.mBodyID;
                                hit.distance = h.mFraction * maxD;
                                hit.point    = Physics::toGlmVec3(pt);
                                hit.normal   = normal;
                            }
                            e.set<PhysicsRayHit>(hit);
                        }
                    }

                    // 2. ShapeCasts (Sphere / Box / Capsule / Cylinder sweeps)
                    std::vector<flecs::entity_t> scIds;
                    w.each([&](flecs::entity e, const PhysicsShapeCast&) { scIds.push_back(e.id()); });
                    for (flecs::entity_t eid : scIds) {
                        flecs::entity e(w, eid);
                        if (!e.is_alive()) continue;
                        const auto* sc = e.try_get<PhysicsShapeCast>();
                        if (!sc) continue;

                        ::JPH::ShapeRefC shape = Physics::buildShapeCached(
                            w, *shapeSys.cache, sc->shape, sc->halfExtents, glm::vec3(0.0f),
                            glm::quat(1.0f, 0.0f, 0.0f, 0.0f), glm::vec3(0.0f), 0u, glm::vec3(1.0f), {}, {});
                        PhysicsShapeCastHit out{};
                        if (shape) {
                            const float dirLen = glm::length(sc->direction);
                            const glm::vec3 dir = (dirLen > 1e-6f) ? (sc->direction / dirLen) : glm::vec3(0.0f, 0.0f, -1.0f);
                            const float maxD = std::max(sc->maxDistance, 1e-4f);
                            const ::JPH::RMat44 start = ::JPH::RMat44::sRotationTranslation(
                                Physics::toJoltQuat(sc->rotation), Physics::toJoltRVec3(sc->origin));
                            const ::JPH::RShapeCast cast = ::JPH::RShapeCast::sFromWorldTransform(
                                shape.GetPtr(), ::JPH::Vec3::sReplicate(1.0f), start, Physics::toJoltVec3(dir * maxD));

                            ::JPH::ShapeCastSettings settings;
                            ::JPH::ClosestHitCollisionCollector<::JPH::CastShapeCollector> collector;
                            ::JPH::BroadPhaseLayerFilter bpFilter;
                            Physics::LayerMaskObjectFilter objFilter(sc->layerMask);
                            Physics::QueryBodyFilter bodyFilter(sc->ignoreEntity, sc->ignoreSensors);

                            npq.CastShape(cast, settings, ::JPH::RVec3::sZero(), collector, bpFilter, objFilter, bodyFilter);
                            if (collector.HadHit()) {
                                const auto& h = collector.mHit;
                                out.hit              = true;
                                out.entity           = rt.getBodyTable().get(h.mBodyID2);
                                out.bodyId           = h.mBodyID2;
                                out.distance         = h.mFraction * maxD;
                                out.point            = Physics::toGlmVec3(h.mContactPointOn2);
                                const glm::vec3 pa   = Physics::toGlmVec3(h.mPenetrationAxis);
                                out.normal           = (glm::length(pa) > 1e-5f) ? glm::normalize(-pa) : glm::vec3(0.0f, 1.0f, 0.0f);
                                out.penetrationDepth = h.mPenetrationDepth;
                            }
                        }
                        e.set<PhysicsShapeCastHit>(out);
                    }

                    // 3. Point Queries
                    std::vector<flecs::entity_t> ptIds;
                    w.each([&](flecs::entity e, const PhysicsPointQuery&) { ptIds.push_back(e.id()); });
                    for (flecs::entity_t eid : ptIds) {
                        flecs::entity e(w, eid);
                        if (!e.is_alive()) continue;
                        const auto* pq = e.try_get<PhysicsPointQuery>();
                        if (!pq) continue;

                        ::JPH::AllHitCollisionCollector<::JPH::CollidePointCollector> collector;
                        ::JPH::BroadPhaseLayerFilter bpFilter;
                        Physics::LayerMaskObjectFilter objFilter(pq->layerMask);
                        Physics::QueryBodyFilter bodyFilter(pq->ignoreEntity, pq->ignoreSensors);
                        npq.CollidePoint(Physics::toJoltRVec3(pq->point), collector, bpFilter, objFilter, bodyFilter);

                        PhysicsPointQueryResult res{};
                        std::unordered_set<flecs::entity_t> seen;
                        for (const auto& h : collector.mHits) {
                            const flecs::entity_t hitEnt = rt.getBodyTable().get(h.mBodyID);
                            if (hitEnt != 0u && hitEnt != pq->ignoreEntity && seen.insert(hitEnt).second) {
                                res.entities.push_back(hitEnt);
                            }
                        }
                        e.set<PhysicsPointQueryResult>(std::move(res));
                    }
                });
        }
    };

} // namespace Lynn::Module
