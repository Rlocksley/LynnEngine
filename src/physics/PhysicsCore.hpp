#pragma once

#include "Global.hpp"
#include "PhysicsLayers.hpp"
#include "PhysicsComponents.hpp"
#include "flecs.h"

#include <Jolt/Jolt.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/PhysicsStepListener.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Collision/ContactListener.h>
#include <Jolt/Physics/Collision/PhysicsMaterialSimple.h>
#include <Jolt/Physics/Character/CharacterVirtual.h>
#include <Jolt/Physics/StateRecorderImpl.h>

#include <span>

namespace Lynn::Physics {

    // ---- GLM <-> Jolt Conversion Helpers ----
    inline ::JPH::Vec3 toJoltVec3(const glm::vec3& v) { return ::JPH::Vec3(v.x, v.y, v.z); }
    inline ::JPH::RVec3 toJoltRVec3(const glm::vec3& v) { return ::JPH::RVec3(v.x, v.y, v.z); }
    inline glm::vec3 toGlmVec3(::JPH::RVec3Arg v) {
        return glm::vec3(static_cast<float>(v.GetX()), static_cast<float>(v.GetY()), static_cast<float>(v.GetZ()));
    }
    inline ::JPH::Quat toJoltQuat(const glm::quat& q) {
        const glm::quat n = glm::normalize(q);
        return ::JPH::Quat(n.x, n.y, n.z, n.w);
    }
    inline glm::quat toGlmQuat(const ::JPH::Quat& q) {
        return glm::quat(q.GetW(), q.GetX(), q.GetY(), q.GetZ());
    }

    // ---- Per-Cell Terrain Physics Material (zero-RTTI safe under /GR-) ----
    class TerrainPhysicsMaterial final : public ::JPH::PhysicsMaterialSimple {
    public:
        TerrainPhysicsMaterial(const std::string& name, uint32_t surfaceId, float friction, float restitution)
            : ::JPH::PhysicsMaterialSimple(name.c_str(), ::JPH::Color::sGrey),
              surfaceId_(surfaceId), friction_(friction), restitution_(restitution) {}
        uint32_t surfaceId() const { return surfaceId_; }
        float    friction() const { return friction_; }
        float    restitution() const { return restitution_; }
    private:
        uint32_t surfaceId_{0u};
        float    friction_{0.6f};
        float    restitution_{0.0f};
    };

    // ---- Raw Contact Events Produced Lock-Free on Jolt Worker Threads ----
    struct CollisionEvent {
        enum class Type : uint8_t { Begin, End, CharacterHit };
        Type            type{Type::Begin};
        flecs::entity_t entity1{0u};
        flecs::entity_t entity2{0u};
        glm::vec3       point{0.0f};
        glm::vec3       normal{0.0f};
        bool            sensor{false};
    };

    // AAA Zero-Contention Per-Worker Contact Arena:
    // Each Jolt worker thread appends directly to its own cache-line-aligned bucket with ZERO mutex locks!
    class ThreadLocalContactArena {
    public:
        static constexpr uint32_t kMaxBuckets = 64u;

        ThreadLocalContactArena() : arenaId_(nextArenaId_.fetch_add(1u, std::memory_order_relaxed)) {}

        void push(const CollisionEvent& ev) {
            thread_local uint64_t cachedArena = 0u;
            thread_local uint32_t cachedSlot  = UINT32_MAX;
            if (cachedArena != arenaId_ || cachedSlot >= kMaxBuckets) {
                cachedArena = arenaId_;
                cachedSlot  = nextSlot_.fetch_add(1u, std::memory_order_relaxed) % kMaxBuckets;
            }
            auto& b = buckets_[cachedSlot];
            // Only contends if >64 distinct OS threads simultaneously share the same arena
            while (b.busy.test_and_set(std::memory_order_acquire)) {}
            b.events.push_back(ev);
            b.busy.clear(std::memory_order_release);
        }

        // Single-threaded merge on ECS thread after JPH::PhysicsSystem::Update() completes (zero allocs after warmup)
        void drainMerged(std::vector<CollisionEvent>& out) {
            out.clear();
            for (auto& b : buckets_) {
                if (!b.events.empty()) {
                    out.insert(out.end(), b.events.begin(), b.events.end());
                    b.events.clear();
                }
            }
        }

        void clear() {
            for (auto& b : buckets_) b.events.clear();
        }

        void pruneDead(const flecs::world& world) {
            for (auto& b : buckets_) {
                std::erase_if(b.events, [&](const CollisionEvent& e) {
                    return !world.is_alive(e.entity1) || !world.is_alive(e.entity2);
                });
            }
        }

    private:
        struct alignas(64) WorkerBucket {
            std::atomic_flag           busy = ATOMIC_FLAG_INIT;
            std::vector<CollisionEvent> events;
        };

        uint64_t                              arenaId_{0u};
        std::atomic<uint32_t>                 nextSlot_{0u};
        std::array<WorkerBucket, kMaxBuckets> buckets_{};
        inline static std::atomic<uint64_t>   nextArenaId_{1u};
    };

    // ---- O(1) Lock-Free BodyID -> Entity Table with Sequence Validation ----
    class BodyEntityTable {
    public:
        struct Entry {
            flecs::entity_t entity{0u};
            uint8_t         sequence{0u};
            bool            isSensor{false};
            bool            isCharacterInner{false};
        };

        void init(size_t maxBodies) {
            entries_.assign(maxBodies, Entry{});
            activeCount_ = 0u;
        }

        void set(::JPH::BodyID id, flecs::entity_t e, bool isSensor = false, bool isCharInner = false) {
            if (id.IsInvalid()) return;
            const uint32_t idx = id.GetIndex();
            if (idx >= entries_.size()) return;
            if (entries_[idx].entity == 0u && e != 0u) ++activeCount_;
            else if (entries_[idx].entity != 0u && e == 0u && activeCount_ > 0u) --activeCount_;
            entries_[idx] = Entry{e, id.GetSequenceNumber(), isSensor, isCharInner};
        }

        void erase(::JPH::BodyID id) {
            if (id.IsInvalid()) return;
            const uint32_t idx = id.GetIndex();
            if (idx >= entries_.size()) return;
            if (entries_[idx].entity != 0u && entries_[idx].sequence == id.GetSequenceNumber()) {
                entries_[idx] = Entry{};
                if (activeCount_ > 0u) --activeCount_;
            }
        }

        void clear() {
            std::fill(entries_.begin(), entries_.end(), Entry{});
            activeCount_ = 0u;
        }

        flecs::entity_t get(::JPH::BodyID id) const {
            if (id.IsInvalid()) return 0u;
            const uint32_t idx = id.GetIndex();
            if (idx >= entries_.size()) return 0u;
            const Entry& e = entries_[idx];
            return (e.entity != 0u && e.sequence == id.GetSequenceNumber()) ? e.entity : 0u;
        }

        bool isSensor(::JPH::BodyID id) const {
            if (id.IsInvalid()) return false;
            const uint32_t idx = id.GetIndex();
            if (idx >= entries_.size()) return false;
            const Entry& e = entries_[idx];
            return (e.entity != 0u && e.sequence == id.GetSequenceNumber()) ? e.isSensor : false;
        }

        size_t activeCount() const { return activeCount_; }

    private:
        std::vector<Entry> entries_;
        size_t             activeCount_{0u};
    };

    class PhysicsRuntime;

    // ---- AAA Pluggable Extension Seams (Zero Edits to PhysicsCore for Future Jolt Subsystems!) ----

    // 1. Substep hook executed inside the exact fixed-dt substep loop (Characters, Kinematics, Vehicles, Buoyancy, SoftBodies)
    struct IPhysicsSubstepHook {
        virtual ~IPhysicsSubstepHook() = default;
        virtual int32_t priority() const { return 0; }
        virtual void onPreSubstep(flecs::world& world, PhysicsRuntime& rt, float fixedDt, uint32_t stepIdx) {}
        virtual void onPostSubstep(flecs::world& world, PhysicsRuntime& rt, float fixedDt, uint32_t stepIdx) {}
    };

    // 2. Lifecycle hook notified on body create / freeze / thaw / destroy (ConstraintGraph, Sensors, Ragdolls)
    struct IBodyLifecycleHook {
        virtual ~IBodyLifecycleHook() = default;
        virtual void onBodyCreated(flecs::entity_t entity, ::JPH::BodyID id) {}
        virtual void onBodyFrozen(flecs::entity_t entity, ::JPH::BodyID id) {}
        virtual void onBodyThawed(flecs::entity_t entity, ::JPH::BodyID id) {}
        virtual void onBodyDestroyed(flecs::entity_t entity, ::JPH::BodyID id) {}
    };

    // 3. Deterministic State Snapshot / Rollback IO (wraps JPH::StateRecorderImpl for saves/replays/networking)
    struct PhysicsSnapshotIO {
        static bool save(const PhysicsRuntime& rt, std::vector<uint8_t>& outBytes);
        static bool restore(PhysicsRuntime& rt, std::span<const uint8_t> inBytes);
    };

    // ---- Jolt Contact Listeners Using Lock-Free Arena ----
    class FlecsContactListener final : public ::JPH::ContactListener {
    public:
        FlecsContactListener(const BodyEntityTable& table, ThreadLocalContactArena& arena)
            : table_(table), arena_(arena) {}

        void OnContactAdded(const ::JPH::Body& b1, const ::JPH::Body& b2,
                            const ::JPH::ContactManifold& m, ::JPH::ContactSettings&) override {
            const auto e1 = static_cast<flecs::entity_t>(b1.GetUserData());
            const auto e2 = static_cast<flecs::entity_t>(b2.GetUserData());
            if (!e1 || !e2) return;
            arena_.push({CollisionEvent::Type::Begin, e1, e2,
                         toGlmVec3(m.GetWorldSpaceContactPointOn2(0)),
                         toGlmVec3(m.mWorldSpaceNormal),
                         b1.IsSensor() || b2.IsSensor()});
        }

        void OnContactRemoved(const ::JPH::SubShapeIDPair& p) override {
            const auto e1 = table_.get(p.GetBody1ID());
            const auto e2 = table_.get(p.GetBody2ID());
            if (!e1 || !e2) return;
            const bool sensor = table_.isSensor(p.GetBody1ID()) || table_.isSensor(p.GetBody2ID());
            arena_.push({CollisionEvent::Type::End, e1, e2, glm::vec3(0.0f), glm::vec3(0.0f), sensor});
        }

    private:
        const BodyEntityTable&   table_;
        ThreadLocalContactArena& arena_;
    };

    class FlecsCharacterContactListener final : public ::JPH::CharacterContactListener {
    public:
        FlecsCharacterContactListener(const BodyEntityTable& table, ThreadLocalContactArena& arena)
            : table_(table), arena_(arena) {}

        void OnContactAdded(const ::JPH::CharacterVirtual* character,
                            const ::JPH::CharacterContact& contact,
                            ::JPH::CharacterContactSettings&) override {
            const auto e1 = static_cast<flecs::entity_t>(character->GetUserData());
            const auto e2 = table_.get(contact.mBodyB);
            if (!e1 || !e2) return;
            const glm::vec3 pt = toGlmVec3(contact.mPosition);
            const glm::vec3 nm = toGlmVec3(contact.mContactNormal);
            arena_.push({CollisionEvent::Type::CharacterHit, e1, e2, pt, nm, contact.mIsSensorB});
            if (contact.mIsSensorB) {
                arena_.push({CollisionEvent::Type::Begin, e1, e2, pt, nm, true});
            }
        }

        void OnContactRemoved(const ::JPH::CharacterVirtual* character,
                              const ::JPH::BodyID& inBodyID2,
                              const ::JPH::SubShapeID&) override {
            const auto e1 = static_cast<flecs::entity_t>(character->GetUserData());
            const auto e2 = table_.get(inBodyID2);
            if (!e1 || !e2) return;
            if (table_.isSensor(inBodyID2)) {
                arena_.push({CollisionEvent::Type::End, e1, e2, glm::vec3(0.0f), glm::vec3(0.0f), true});
            }
        }

    private:
        const BodyEntityTable&   table_;
        ThreadLocalContactArena& arena_;
    };

    // ---- World-Scoped AAA Jolt Physics Runtime (Owned as Flecs World Singleton) ----
    class PhysicsRuntime {
    public:
        PhysicsRuntime();
        ~PhysicsRuntime();
        PhysicsRuntime(const PhysicsRuntime&) = delete;
        PhysicsRuntime& operator=(const PhysicsRuntime&) = delete;

        void init(const Component::PhysicsLayerRegistry& finalizedRegistry,
                  const Component::PhysicsSimulationConfig& cfg);
        void shutdown();
        bool isInitialized() const { return physicsSystem_ != nullptr; }

        ::JPH::PhysicsSystem&            getPhysicsSystem() { return *physicsSystem_; }
        const ::JPH::PhysicsSystem&      getPhysicsSystem() const { return *physicsSystem_; }
        ::JPH::JobSystemThreadPool&      getJobSystem() { return *jobSystem_; }
        ::JPH::TempAllocator*            getTempAllocator() { return tempAllocator_.get(); }
        ::JPH::BodyInterface&            getBodyInterface() { return physicsSystem_->GetBodyInterface(); }
        const ::JPH::BodyInterface&      getBodyInterface() const { return physicsSystem_->GetBodyInterface(); }
        const BodyEntityTable&           getBodyTable() const { return bodyTable_; }
        ThreadLocalContactArena&         getContactArena() { return contactArena_; }
        ::JPH::CharacterContactListener* getCharacterListener() { return characterContactListener_.get(); }
        ::JPH::CharacterVsCharacterCollisionSimple& getCharVsChar() { return *charVsChar_; }

        // Body lifecycle & batching (notifies IBodyLifecycleHooks!)
        ::JPH::BodyID createBody(const ::JPH::BodyCreationSettings& settings, flecs::entity_t owner);
        void addBody(::JPH::BodyID id, bool activate = true);
        void addBodies(std::span<::JPH::BodyID> ids, bool activate = true);
        void removeBody(::JPH::BodyID id);
        void removeBodies(std::span<::JPH::BodyID> ids);
        void destroyBody(::JPH::BodyID id, flecs::entity_t owner = 0u);
        void destroyBodies(std::span<::JPH::BodyID> ids);
        bool isInWorld(::JPH::BodyID id) const;

        void registerExternalBody(::JPH::BodyID id, flecs::entity_t owner, bool isSensor = false, bool isCharInner = false) {
            if (!id.IsInvalid()) bodyTable_.set(id, owner, isSensor, isCharInner);
        }
        void unregisterExternalBody(::JPH::BodyID id) {
            if (!id.IsInvalid()) bodyTable_.erase(id);
        }

        // Broadphase & Gravity
        void markBroadPhaseDirty() { broadPhaseDirty_ = true; }
        void optimizeBroadPhaseIfDirty();
        void optimizeBroadPhase();
        void setGravity(const glm::vec3& g);

        // Fixed-timestep accumulator & substep execution
        void resetAccumulator() { accumulator_ = 0.0f; }
        float getInterpolationAlpha() const { return interpolationAlpha_; }
        uint64_t getTotalSubSteps() const { return totalSubSteps_; }
        uint32_t stepSimulation(flecs::world& world, const Component::PhysicsSimulationConfig& cfg, float deltaTime);

        // Pluggable Hook Registration (Vehicles, Characters, Ragdolls, SoftBodies, Buoyancy, Constraints)
        void addSubstepHook(std::shared_ptr<IPhysicsSubstepHook> hook);
        void addLifecycleHook(std::shared_ptr<IBodyLifecycleHook> hook);
        void addStepListener(::JPH::PhysicsStepListener* listener);
        void removeStepListener(::JPH::PhysicsStepListener* listener);

        void notifyBodyFrozen(flecs::entity_t e, ::JPH::BodyID id);
        void notifyBodyThawed(flecs::entity_t e, ::JPH::BodyID id);

        // Level-Transition Hygiene: preserves surviving persistent entities/bodies while pruning dead refs
        void pruneDeadState(const flecs::world& world, bool optimizeBroadPhaseAfter = true);

    private:
        std::unique_ptr<::JPH::TempAllocatorImpl>             tempAllocator_;
        std::unique_ptr<::JPH::JobSystemThreadPool>           jobSystem_;
        std::unique_ptr<RegistryBroadPhaseLayerInterface>     broadPhaseInterface_;
        std::unique_ptr<RegistryObjectVsBroadPhaseFilter>     objectVsBroadPhaseFilter_;
        std::unique_ptr<RegistryObjectLayerPairFilter>        objectLayerPairFilter_;
        std::unique_ptr<FlecsContactListener>                 contactListener_;
        std::unique_ptr<FlecsCharacterContactListener>        characterContactListener_;
        std::unique_ptr<::JPH::CharacterVsCharacterCollisionSimple> charVsChar_;
        std::unique_ptr<::JPH::PhysicsSystem>                 physicsSystem_;

        BodyEntityTable                                       bodyTable_;
        ThreadLocalContactArena                               contactArena_;
        std::vector<std::shared_ptr<IPhysicsSubstepHook>>     substepHooks_;
        std::vector<std::shared_ptr<IBodyLifecycleHook>>      lifecycleHooks_;
        std::vector<::JPH::PhysicsStepListener*>              stepListeners_;

        bool      broadPhaseDirty_{false};
        float     accumulator_{0.0f};
        float     interpolationAlpha_{1.0f};
        uint64_t  totalSubSteps_{0u};
        glm::vec3 appliedGravity_{0.0f, -9.81f, 0.0f};
    };

    // World-scoped Flecs singleton holding the PhysicsRuntime pointer
    struct PhysicsRuntimeRef {
        std::shared_ptr<PhysicsRuntime> runtime{std::make_shared<PhysicsRuntime>()};
        std::vector<CollisionEvent>     scratchEvents;
    };

    inline PhysicsRuntime* tryGetRuntime(const flecs::world& world) {
        if (auto* ref = world.try_get_mut<PhysicsRuntimeRef>()) return ref->runtime.get();
        return nullptr;
    }

    inline PhysicsRuntime& getRuntime(flecs::world& world) {
        return *world.ensure<PhysicsRuntimeRef>().runtime;
    }

    // Reconciles and cleans up reciprocal (Touching, *), (Overlapping, *), (ContactInfo, *) pairs
    void cleanupEntityContacts(flecs::entity entity, bool emitSensorExit = true);

    // Level-transition helper preserving surviving persistent bodies while pruning dead state
    void pruneDeadState(flecs::world& world, bool optimizeBroadPhaseAfter = true);

} // namespace Lynn::Physics

namespace Lynn::Module {

    // Registers the deterministic Flecs 4.1 Physics Phase DAG & Core Runtime (Init, Substep, Events, Cleanup).
    // All feature modules (RigidBody, Sensor, Constraint, Character, Streaming, Query, and future
    // Vehicle/Ragdoll/SoftBody/Buoyancy) import PhysicsCore and schedule systems into its phases!
    struct PhysicsCore {
        explicit PhysicsCore(flecs::world& world);
    };

} // namespace Lynn::Module
