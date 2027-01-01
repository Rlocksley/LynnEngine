#pragma once

#include "PhysicsCore.hpp"

#include <Jolt/Physics/Constraints/FixedConstraint.h>
#include <Jolt/Physics/Constraints/PointConstraint.h>
#include <Jolt/Physics/Constraints/HingeConstraint.h>
#include <Jolt/Physics/Constraints/SliderConstraint.h>
#include <Jolt/Physics/Constraints/DistanceConstraint.h>
#include <Jolt/Physics/Body/BodyLock.h>
#include <Jolt/Physics/Body/BodyLockMulti.h>

namespace Lynn::Physics {

    // AAA Live Constraint Adjacency Graph:
    // Enables O(island_size) BFS discovery of coupled bodies so PhysicsStreamingModule freezes
    // and thaws entire constraint islands atomically across cell borders without tearing joints!
    class ConstraintGraph {
    public:
        struct Edge {
            flecs::entity_t constraintEntity{0u};
            flecs::entity_t otherBody{0u};
        };

        void registerEdge(flecs::entity_t constraintEntity, flecs::entity_t bodyA, flecs::entity_t bodyB) {
            unregisterConstraint(constraintEntity);
            constraintBodies_[constraintEntity] = {bodyA, bodyB};
            if (bodyA != 0u) adj_[bodyA].push_back({constraintEntity, bodyB});
            if (bodyB != 0u && bodyB != bodyA) adj_[bodyB].push_back({constraintEntity, bodyA});
        }

        void unregisterConstraint(flecs::entity_t constraintEntity) {
            auto it = constraintBodies_.find(constraintEntity);
            if (it == constraintBodies_.end()) return;
            const auto [a, b] = it->second;
            auto eraseFrom = [&](flecs::entity_t body) {
                auto ait = adj_.find(body);
                if (ait == adj_.end()) return;
                std::erase_if(ait->second, [&](const Edge& e) { return e.constraintEntity == constraintEntity; });
                if (ait->second.empty()) adj_.erase(ait);
            };
            if (a != 0u) eraseFrom(a);
            if (b != 0u) eraseFrom(b);
            constraintBodies_.erase(it);
        }

        // Collects all connected dynamic/kinematic bodies & constraints in the same island as `seedBody`.
        void collectConnectedIsland(
            const flecs::world& world,
            flecs::entity_t seedBody,
            std::vector<flecs::entity_t>& outBodies,
            std::vector<flecs::entity_t>& outConstraints) const {
            outBodies.clear();
            outConstraints.clear();
            if (seedBody == 0u) return;

            std::unordered_set<flecs::entity_t> visitedBodies;
            std::unordered_set<flecs::entity_t> visitedConstraints;
            std::deque<flecs::entity_t> queue;

            visitedBodies.insert(seedBody);
            queue.push_back(seedBody);

            while (!queue.empty()) {
                const flecs::entity_t cur = queue.front();
                queue.pop_front();
                outBodies.push_back(cur);

                auto ait = adj_.find(cur);
                if (ait == adj_.end()) continue;
                for (const Edge& edge : ait->second) {
                    if (visitedConstraints.insert(edge.constraintEntity).second) {
                        outConstraints.push_back(edge.constraintEntity);
                    }
                    if (edge.otherBody != 0u && world.is_alive(edge.otherBody)) {
                        flecs::entity peer(world, edge.otherBody);
                        // Do not pull static world anchors or PhysicsAlwaysActive into a dynamic freeze island
                        const auto* rb = peer.try_get<Component::RigidBodyDesc>();
                        const bool isStaticAnchor = (rb && rb->kind == Component::BodyKind::Static) ||
                                                    peer.has<Component::PhysicsAlwaysActive>() ||
                                                    peer.has<Component::PhysicsFocus>();
                        if (!isStaticAnchor && visitedBodies.insert(edge.otherBody).second) {
                            queue.push_back(edge.otherBody);
                        }
                    }
                }
            }
        }

        void pruneDead(const flecs::world& world) {
            std::vector<flecs::entity_t> dead;
            for (const auto& [cid, _] : constraintBodies_) {
                if (!world.is_alive(cid)) dead.push_back(cid);
            }
            for (auto cid : dead) unregisterConstraint(cid);
        }

        size_t activeConstraintCount() const { return constraintBodies_.size(); }

    private:
        std::unordered_map<flecs::entity_t, std::pair<flecs::entity_t, flecs::entity_t>> constraintBodies_;
        std::unordered_map<flecs::entity_t, std::vector<Edge>>                           adj_;
    };

    struct ConstraintGraphRef {
        std::shared_ptr<ConstraintGraph> graph{std::make_shared<ConstraintGraph>()};
    };

    inline ::JPH::Ref<::JPH::Constraint> createJoltConstraint(
        PhysicsRuntime& rt,
        const Component::PhysicsConstraint& c,
        ::JPH::BodyID idA,
        ::JPH::BodyID idB) {
        if (!rt.isInitialized() || idA.IsInvalid()) return nullptr;

        auto buildFromBodies = [&](::JPH::Body& b1, ::JPH::Body& b2) -> ::JPH::Ref<::JPH::Constraint> {
            const glm::vec3 axis = glm::length(c.axisA) > 1e-5f
                ? glm::normalize(c.axisA)
                : glm::vec3(0.0f, 1.0f, 0.0f);

            glm::vec3 norm = glm::length(c.normalAxis) > 1e-5f
                ? glm::normalize(c.normalAxis)
                : glm::vec3(1.0f, 0.0f, 0.0f);
            if (std::abs(glm::dot(axis, norm)) > 0.99f) {
                norm = (std::abs(axis.x) < 0.9f) ? glm::vec3(1.0f, 0.0f, 0.0f) : glm::vec3(0.0f, 0.0f, 1.0f);
            }
            norm = glm::normalize(norm - axis * glm::dot(norm, axis));

            switch (c.kind) {
                case Component::ConstraintKind::Fixed: {
                    ::JPH::FixedConstraintSettings s;
                    s.mSpace = ::JPH::EConstraintSpace::WorldSpace;
                    s.mAutoDetectPoint = c.autoDetectPoint;
                    if (!c.autoDetectPoint) {
                        s.mPoint1 = toJoltRVec3(c.pivotA);
                        s.mPoint2 = toJoltRVec3(c.pivotA);
                    }
                    return s.Create(b1, b2);
                }
                case Component::ConstraintKind::Point: {
                    ::JPH::PointConstraintSettings s;
                    s.mSpace = ::JPH::EConstraintSpace::WorldSpace;
                    s.mPoint1 = toJoltRVec3(c.pivotA);
                    s.mPoint2 = toJoltRVec3(c.pivotA);
                    return s.Create(b1, b2);
                }
                case Component::ConstraintKind::Hinge: {
                    ::JPH::HingeConstraintSettings s;
                    s.mSpace = ::JPH::EConstraintSpace::WorldSpace;
                    s.mPoint1 = toJoltRVec3(c.pivotA);
                    s.mPoint2 = toJoltRVec3(c.pivotA);
                    s.mHingeAxis1 = toJoltVec3(axis);
                    s.mHingeAxis2 = toJoltVec3(axis);
                    s.mNormalAxis1 = toJoltVec3(norm);
                    s.mNormalAxis2 = toJoltVec3(norm);
                    if (c.useLimits) { s.mLimitsMin = c.minLimit; s.mLimitsMax = c.maxLimit; }
                    if (c.enableMotor) { s.mMotorSettings.SetTorqueLimit(c.maxMotorForce); }
                    auto* hinge = static_cast<::JPH::HingeConstraint*>(s.Create(b1, b2));
                    if (hinge && c.enableMotor) {
                        hinge->SetMotorState(::JPH::EMotorState::Velocity);
                        hinge->SetTargetAngularVelocity(c.motorVelocity);
                    }
                    return hinge;
                }
                case Component::ConstraintKind::Slider: {
                    ::JPH::SliderConstraintSettings s;
                    s.mSpace = ::JPH::EConstraintSpace::WorldSpace;
                    s.mAutoDetectPoint = c.autoDetectPoint;
                    if (!c.autoDetectPoint) {
                        s.mPoint1 = toJoltRVec3(c.pivotA);
                        s.mPoint2 = toJoltRVec3(c.pivotA);
                    }
                    s.SetSliderAxis(toJoltVec3(axis));
                    if (c.useLimits) { s.mLimitsMin = c.minLimit; s.mLimitsMax = c.maxLimit; }
                    if (c.enableMotor) { s.mMotorSettings.SetForceLimit(c.maxMotorForce); }
                    auto* slider = static_cast<::JPH::SliderConstraint*>(s.Create(b1, b2));
                    if (slider && c.enableMotor) {
                        slider->SetMotorState(::JPH::EMotorState::Velocity);
                        slider->SetTargetVelocity(c.motorVelocity);
                    }
                    return slider;
                }
                case Component::ConstraintKind::Distance: {
                    ::JPH::DistanceConstraintSettings s;
                    s.mSpace = ::JPH::EConstraintSpace::WorldSpace;
                    s.mPoint1 = toJoltRVec3(c.pivotA);
                    s.mPoint2 = toJoltRVec3(c.pivotB);
                    s.mMinDistance = c.minDistance;
                    s.mMaxDistance = c.maxDistance;
                    if (c.frequency > 0.0f) {
                        s.mLimitsSpringSettings.mMode      = ::JPH::ESpringMode::FrequencyAndDamping;
                        s.mLimitsSpringSettings.mFrequency = c.frequency;
                        s.mLimitsSpringSettings.mDamping   = c.damping;
                    }
                    return s.Create(b1, b2);
                }
            }
            return nullptr;
        };

        ::JPH::Ref<::JPH::Constraint> created;
        auto& lockIf = rt.getPhysicsSystem().GetBodyLockInterface();
        if (idB.IsInvalid()) {
            ::JPH::BodyLockWrite lockA(lockIf, idA);
            if (lockA.Succeeded()) {
                created = buildFromBodies(lockA.GetBody(), ::JPH::Body::sFixedToWorld);
            }
        } else {
            ::JPH::BodyID ids[2] = {idA, idB};
            ::JPH::BodyLockMultiWrite lock(lockIf, ids, 2);
            ::JPH::Body* b1 = lock.GetBody(0);
            ::JPH::Body* b2 = lock.GetBody(1);
            if (b1 && b2) created = buildFromBodies(*b1, *b2);
        }

        if (created) rt.getPhysicsSystem().AddConstraint(created.GetPtr());
        return created;
    }

} // namespace Lynn::Physics

namespace Lynn::Module {

    struct PhysicsConstraintModule {
        explicit PhysicsConstraintModule(flecs::world& world) {
            using namespace Component;
            world.import<PhysicsCore>();

            world.component<PhysicsConstraint>();
            world.component<PhysicsConstraintHandle>();
            world.component<PhysicsConstraintDirty>();
            world.component<Physics::ConstraintGraphRef>();
            world.ensure<Physics::ConstraintGraphRef>();

            const flecs::entity pSyncIn  = world.lookup("::Lynn::PhysicsPhase::SyncIn");
            const flecs::entity pQueries = world.lookup("::Lynn::PhysicsPhase::Queries");

            world.observer<const PhysicsConstraint>()
                .event(flecs::OnAdd).event(flecs::OnSet)
                .each([](flecs::entity e, const PhysicsConstraint&) {
                    e.add<PhysicsConstraintDirty>();
                });

            world.observer<const PhysicsConstraintHandle>()
                .event(flecs::OnRemove)
                .each([](flecs::entity e, const PhysicsConstraintHandle& h) {
                    if (auto* gRef = e.world().try_get_mut<Physics::ConstraintGraphRef>(); gRef && gRef->graph) {
                        gRef->graph->unregisterConstraint(e.id());
                    }
                    if (h.constraint) {
                        if (auto* rt = Physics::tryGetRuntime(e.world()); rt && rt->isInitialized()) {
                            rt->getPhysicsSystem().RemoveConstraint(h.constraint.GetPtr());
                        }
                    }
                });

            world.system("Lynn::Physics::BuildConstraints")
                .kind(pSyncIn)
                .immediate()
                .run([](flecs::iter& it) {
                    while (it.next()) {}
                    flecs::world w = it.world();
                    auto& rt = Physics::getRuntime(w);
                    if (!rt.isInitialized()) return;
                    auto& graph = *w.ensure<Physics::ConstraintGraphRef>().graph;

                    std::vector<flecs::entity_t> dirty;
                    w.query_builder<const PhysicsConstraint>().with<PhysicsConstraintDirty>().build()
                        .each([&](flecs::entity e, const PhysicsConstraint&) { dirty.push_back(e.id()); });

                    for (flecs::entity_t eid : dirty) {
                        flecs::entity e(w, eid);
                        if (!e.is_alive()) continue;
                        const auto* c = e.try_get<PhysicsConstraint>();
                        if (!c || c->bodyA == 0u || !w.is_alive(c->bodyA)) continue;

                        const auto* bodyA = flecs::entity(w, c->bodyA).try_get<PhysicsBody>();
                        if (!bodyA || bodyA->id.IsInvalid()) continue; // Retry next tick once bodyA finishes building

                        ::JPH::BodyID idB{};
                        if (c->bodyB != 0u) {
                            if (!w.is_alive(c->bodyB)) continue;
                            const auto* bodyB = flecs::entity(w, c->bodyB).try_get<PhysicsBody>();
                            if (!bodyB || bodyB->id.IsInvalid()) continue;
                            idB = bodyB->id;
                        }

                        // Remove any prior handle cleanly
                        if (const auto* old = e.try_get<PhysicsConstraintHandle>(); old && old->constraint) {
                            rt.getPhysicsSystem().RemoveConstraint(old->constraint.GetPtr());
                        }

                        auto jc = Physics::createJoltConstraint(rt, *c, bodyA->id, idB);
                        if (jc) {
                            e.set<PhysicsConstraintHandle>({std::move(jc)});
                            graph.registerEdge(eid, c->bodyA, c->bodyB);
                            e.remove<PhysicsConstraintDirty>();
                        }
                    }
                });

            world.system("Lynn::Physics::UpdateConstraintStats")
                .kind(pQueries)
                .immediate()
                .run([](flecs::iter& it) {
                    while (it.next()) {}
                    flecs::world w = it.world();
                    auto& graph = *w.ensure<Physics::ConstraintGraphRef>().graph;
                    w.ensure<PhysicsStats>().activeConstraints = static_cast<uint32_t>(graph.activeConstraintCount());
                });
        }
    };

} // namespace Lynn::Module
