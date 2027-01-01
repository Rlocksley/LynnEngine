#include "PhysicsCore.hpp"
#include "PhysicsShapes.hpp"
#include "component/Transform.hpp"

#include <Jolt/RegisterTypes.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/Memory.h>

namespace Lynn::Physics {

    namespace {
        std::mutex& joltInitMutex() {
            static std::mutex m;
            return m;
        }
        int& joltRefCount() {
            static int c = 0;
            return c;
        }

        void acquireJolt() {
            std::lock_guard<std::mutex> lock(joltInitMutex());
            if (joltRefCount() == 0 && !::JPH::Factory::sInstance) {
                ::JPH::RegisterDefaultAllocator();
                ::JPH::Factory::sInstance = new ::JPH::Factory();
                ::JPH::RegisterTypes();
            }
            ++joltRefCount();
        }

        void releaseJolt() {
            std::lock_guard<std::mutex> lock(joltInitMutex());
            if (joltRefCount() <= 0) return;
            --joltRefCount();
            if (joltRefCount() == 0 && ::JPH::Factory::sInstance) {
                ::JPH::UnregisterTypes();
                delete ::JPH::Factory::sInstance;
                ::JPH::Factory::sInstance = nullptr;
            }
        }
    } // namespace

    PhysicsRuntime::PhysicsRuntime() = default;

    PhysicsRuntime::~PhysicsRuntime() {
        shutdown();
    }

    void PhysicsRuntime::init(const Component::PhysicsLayerRegistry& finalizedRegistry,
                              const Component::PhysicsSimulationConfig& cfg) {
        if (isInitialized()) return;

        acquireJolt();
        charVsChar_ = std::make_unique<::JPH::CharacterVsCharacterCollisionSimple>();

        Component::PhysicsLayerRegistry snap = finalizedRegistry;
        snap.finalize();

        const uint32_t maxBodies = std::max(1024u, cfg.maxBodies);
        bodyTable_.init(maxBodies);

        tempAllocator_ = std::make_unique<::JPH::TempAllocatorImpl>(std::max(1024u * 1024u, cfg.tempAllocatorBytes));
        const uint32_t hw = std::max(1u, std::thread::hardware_concurrency());
        jobSystem_ = std::make_unique<::JPH::JobSystemThreadPool>(
            ::JPH::cMaxPhysicsJobs, ::JPH::cMaxPhysicsBarriers, static_cast<int>(std::max(1u, hw - 1u)));

        broadPhaseInterface_      = std::make_unique<RegistryBroadPhaseLayerInterface>(snap);
        objectVsBroadPhaseFilter_ = std::make_unique<RegistryObjectVsBroadPhaseFilter>(snap);
        objectLayerPairFilter_    = std::make_unique<RegistryObjectLayerPairFilter>(snap);

        physicsSystem_ = std::make_unique<::JPH::PhysicsSystem>();
        physicsSystem_->Init(
            maxBodies,
            0u, // default body mutex count
            std::max(1024u, cfg.maxBodyPairs),
            std::max(1024u, cfg.maxContactConstraints),
            *broadPhaseInterface_,
            *objectVsBroadPhaseFilter_,
            *objectLayerPairFilter_);

        contactListener_          = std::make_unique<FlecsContactListener>(bodyTable_, contactArena_);
        characterContactListener_ = std::make_unique<FlecsCharacterContactListener>(bodyTable_, contactArena_);
        physicsSystem_->SetContactListener(contactListener_.get());

        // Per-cell HeightFieldShape material combine hooks (zero-RTTI safe even if Jolt is built with /GR-)
        physicsSystem_->SetCombineFriction([](const ::JPH::Body& b1, const ::JPH::SubShapeID& s1,
                                              const ::JPH::Body& b2, const ::JPH::SubShapeID& s2) -> float {
            float f1 = b1.GetFriction();
            float f2 = b2.GetFriction();
            if (b1.GetShape()->GetSubType() == ::JPH::EShapeSubType::HeightField) {
                const ::JPH::PhysicsMaterial* m1 = b1.GetShape()->GetMaterial(s1);
                if (m1 && m1 != ::JPH::PhysicsMaterial::sDefault.GetPtr()) {
                    f1 = static_cast<const TerrainPhysicsMaterial*>(m1)->friction();
                }
            }
            if (b2.GetShape()->GetSubType() == ::JPH::EShapeSubType::HeightField) {
                const ::JPH::PhysicsMaterial* m2 = b2.GetShape()->GetMaterial(s2);
                if (m2 && m2 != ::JPH::PhysicsMaterial::sDefault.GetPtr()) {
                    f2 = static_cast<const TerrainPhysicsMaterial*>(m2)->friction();
                }
            }
            return std::sqrt(std::max(0.0f, f1 * f2));
        });
        physicsSystem_->SetCombineRestitution([](const ::JPH::Body& b1, const ::JPH::SubShapeID& s1,
                                                 const ::JPH::Body& b2, const ::JPH::SubShapeID& s2) -> float {
            float r1 = b1.GetRestitution();
            float r2 = b2.GetRestitution();
            if (b1.GetShape()->GetSubType() == ::JPH::EShapeSubType::HeightField) {
                const ::JPH::PhysicsMaterial* m1 = b1.GetShape()->GetMaterial(s1);
                if (m1 && m1 != ::JPH::PhysicsMaterial::sDefault.GetPtr()) {
                    r1 = static_cast<const TerrainPhysicsMaterial*>(m1)->restitution();
                }
            }
            if (b2.GetShape()->GetSubType() == ::JPH::EShapeSubType::HeightField) {
                const ::JPH::PhysicsMaterial* m2 = b2.GetShape()->GetMaterial(s2);
                if (m2 && m2 != ::JPH::PhysicsMaterial::sDefault.GetPtr()) {
                    r2 = static_cast<const TerrainPhysicsMaterial*>(m2)->restitution();
                }
            }
            return std::max(r1, r2);
        });

        for (auto* listener : stepListeners_) {
            if (listener) physicsSystem_->AddStepListener(listener);
        }

        setGravity(cfg.gravity);
        broadPhaseDirty_ = false;
    }

    void PhysicsRuntime::shutdown() {
        if (!isInitialized()) return;
        for (auto* listener : stepListeners_) {
            if (listener) physicsSystem_->RemoveStepListener(listener);
        }
        stepListeners_.clear();
        substepHooks_.clear();
        lifecycleHooks_.clear();
        physicsSystem_.reset();
        charVsChar_.reset();
        contactListener_.reset();
        characterContactListener_.reset();
        jobSystem_.reset();
        tempAllocator_.reset();
        objectLayerPairFilter_.reset();
        objectVsBroadPhaseFilter_.reset();
        broadPhaseInterface_.reset();
        bodyTable_.clear();
        contactArena_.clear();
        accumulator_ = 0.0f;
        broadPhaseDirty_ = false;
        releaseJolt();
    }

    ::JPH::BodyID PhysicsRuntime::createBody(const ::JPH::BodyCreationSettings& settings, flecs::entity_t owner) {
        if (!physicsSystem_) return ::JPH::BodyID();
        ::JPH::Body* body = getBodyInterface().CreateBody(settings);
        if (!body) return ::JPH::BodyID();
        body->SetUserData(static_cast<::JPH::uint64>(owner));
        const ::JPH::BodyID id = body->GetID();
        bodyTable_.set(id, owner, settings.mIsSensor);
        for (auto& hook : lifecycleHooks_) {
            if (hook) hook->onBodyCreated(owner, id);
        }
        return id;
    }

    bool PhysicsRuntime::isInWorld(::JPH::BodyID id) const {
        return physicsSystem_ && !id.IsInvalid() && physicsSystem_->GetBodyInterface().IsAdded(id);
    }

    void PhysicsRuntime::addBody(::JPH::BodyID id, bool activate) {
        if (!physicsSystem_ || id.IsInvalid() || isInWorld(id)) return;
        getBodyInterface().AddBody(id, activate ? ::JPH::EActivation::Activate : ::JPH::EActivation::DontActivate);
    }

    void PhysicsRuntime::addBodies(std::span<::JPH::BodyID> ids, bool activate) {
        if (!physicsSystem_ || ids.empty()) return;
        std::vector<::JPH::BodyID> toAdd;
        toAdd.reserve(ids.size());
        auto& bi = getBodyInterface();
        for (const auto& id : ids) {
            if (!id.IsInvalid() && !bi.IsAdded(id)) toAdd.push_back(id);
        }
        if (toAdd.empty()) return;
        const auto mode = activate ? ::JPH::EActivation::Activate : ::JPH::EActivation::DontActivate;
        if (toAdd.size() == 1u) {
            bi.AddBody(toAdd[0], mode);
            return;
        }
        auto handle = bi.AddBodiesPrepare(toAdd.data(), static_cast<int>(toAdd.size()));
        bi.AddBodiesFinalize(toAdd.data(), static_cast<int>(toAdd.size()), handle, mode);
    }

    void PhysicsRuntime::removeBody(::JPH::BodyID id) {
        if (!isInWorld(id)) return;
        getBodyInterface().RemoveBody(id);
    }

    void PhysicsRuntime::removeBodies(std::span<::JPH::BodyID> ids) {
        if (!physicsSystem_ || ids.empty()) return;
        std::vector<::JPH::BodyID> toRemove;
        toRemove.reserve(ids.size());
        auto& bi = getBodyInterface();
        for (const auto& id : ids) {
            if (!id.IsInvalid() && bi.IsAdded(id)) toRemove.push_back(id);
        }
        if (toRemove.empty()) return;
        if (toRemove.size() == 1u) {
            bi.RemoveBody(toRemove[0]);
            return;
        }
        bi.RemoveBodies(toRemove.data(), static_cast<int>(toRemove.size()));
    }

    void PhysicsRuntime::destroyBody(::JPH::BodyID id, flecs::entity_t owner) {
        if (!physicsSystem_ || id.IsInvalid()) return;
        const flecs::entity_t resolvedOwner = (owner != 0u) ? owner : bodyTable_.get(id);
        removeBody(id);
        getBodyInterface().DestroyBody(id);
        bodyTable_.erase(id);
        if (resolvedOwner != 0u) {
            for (auto& hook : lifecycleHooks_) {
                if (hook) hook->onBodyDestroyed(resolvedOwner, id);
            }
        }
    }

    void PhysicsRuntime::destroyBodies(std::span<::JPH::BodyID> ids) {
        if (!physicsSystem_ || ids.empty()) return;
        std::vector<::JPH::BodyID> valid;
        std::vector<flecs::entity_t> owners;
        valid.reserve(ids.size());
        owners.reserve(ids.size());
        for (const auto& id : ids) {
            if (!id.IsInvalid()) {
                valid.push_back(id);
                owners.push_back(bodyTable_.get(id));
            }
        }
        if (valid.empty()) return;
        removeBodies(valid);
        auto& bi = getBodyInterface();
        if (valid.size() == 1u) {
            bi.DestroyBody(valid[0]);
        } else {
            bi.DestroyBodies(valid.data(), static_cast<int>(valid.size()));
        }
        for (size_t i = 0; i < valid.size(); ++i) {
            bodyTable_.erase(valid[i]);
            if (owners[i] != 0u) {
                for (auto& hook : lifecycleHooks_) {
                    if (hook) hook->onBodyDestroyed(owners[i], valid[i]);
                }
            }
        }
    }

    void PhysicsRuntime::optimizeBroadPhaseIfDirty() {
        if (!broadPhaseDirty_ || !physicsSystem_) return;
        physicsSystem_->OptimizeBroadPhase();
        broadPhaseDirty_ = false;
    }

    void PhysicsRuntime::optimizeBroadPhase() {
        if (!physicsSystem_) return;
        physicsSystem_->OptimizeBroadPhase();
        broadPhaseDirty_ = false;
    }

    void PhysicsRuntime::setGravity(const glm::vec3& g) {
        appliedGravity_ = g;
        if (physicsSystem_) {
            physicsSystem_->SetGravity(toJoltVec3(g));
        }
    }

    void PhysicsRuntime::addSubstepHook(std::shared_ptr<IPhysicsSubstepHook> hook) {
        if (!hook) return;
        substepHooks_.push_back(std::move(hook));
        std::stable_sort(substepHooks_.begin(), substepHooks_.end(),
            [](const auto& a, const auto& b) { return a->priority() < b->priority(); });
    }

    void PhysicsRuntime::addLifecycleHook(std::shared_ptr<IBodyLifecycleHook> hook) {
        if (!hook) return;
        lifecycleHooks_.push_back(std::move(hook));
    }

    void PhysicsRuntime::addStepListener(::JPH::PhysicsStepListener* listener) {
        if (!listener) return;
        stepListeners_.push_back(listener);
        if (physicsSystem_) physicsSystem_->AddStepListener(listener);
    }

    void PhysicsRuntime::removeStepListener(::JPH::PhysicsStepListener* listener) {
        if (!listener) return;
        stepListeners_.erase(std::remove(stepListeners_.begin(), stepListeners_.end(), listener), stepListeners_.end());
        if (physicsSystem_) physicsSystem_->RemoveStepListener(listener);
    }

    void PhysicsRuntime::notifyBodyFrozen(flecs::entity_t e, ::JPH::BodyID id) {
        for (auto& hook : lifecycleHooks_) {
            if (hook) hook->onBodyFrozen(e, id);
        }
    }

    void PhysicsRuntime::notifyBodyThawed(flecs::entity_t e, ::JPH::BodyID id) {
        for (auto& hook : lifecycleHooks_) {
            if (hook) hook->onBodyThawed(e, id);
        }
    }

    uint32_t PhysicsRuntime::stepSimulation(flecs::world& world, const Component::PhysicsSimulationConfig& cfg, float deltaTime) {
        if (!physicsSystem_ || cfg.paused || cfg.timeScale <= 0.0f) {
            interpolationAlpha_ = 1.0f;
            return 0u;
        }
        if (glm::dot(cfg.gravity - appliedGravity_, cfg.gravity - appliedGravity_) > 1e-8f) {
            setGravity(cfg.gravity);
        }

        const float fixedDt = std::max(cfg.fixedTimeStep, 1.0f / 240.0f);
        const int   maxSteps = std::max(1, cfg.maxSubSteps);
        accumulator_ = std::min(accumulator_ + std::max(0.0f, deltaTime) * cfg.timeScale, fixedDt * static_cast<float>(maxSteps));

        uint32_t stepsRun = 0u;
        while (accumulator_ >= fixedDt && static_cast<int>(stepsRun) < maxSteps) {
            for (auto& hook : substepHooks_) {
                if (hook) hook->onPreSubstep(world, *this, fixedDt, stepsRun);
            }

            physicsSystem_->Update(fixedDt, 1, tempAllocator_.get(), jobSystem_.get());

            for (auto& hook : substepHooks_) {
                if (hook) hook->onPostSubstep(world, *this, fixedDt, stepsRun);
            }

            accumulator_ -= fixedDt;
            ++stepsRun;
            ++totalSubSteps_;
        }

        interpolationAlpha_ = cfg.enableInterpolation
            ? std::clamp(accumulator_ / fixedDt, 0.0f, 1.0f)
            : 1.0f;
        return stepsRun;
    }

    void PhysicsRuntime::pruneDeadState(const flecs::world& world, bool optimizeBroadPhaseAfter) {
        contactArena_.pruneDead(world);
        resetAccumulator();
        if (optimizeBroadPhaseAfter && isInitialized()) {
            optimizeBroadPhase();
        }
    }

    bool PhysicsSnapshotIO::save(const PhysicsRuntime& rt, std::vector<uint8_t>& outBytes) {
        if (!rt.isInitialized()) return false;
        ::JPH::StateRecorderImpl recorder;
        rt.getPhysicsSystem().SaveState(recorder);
        const std::string data = recorder.GetData();
        outBytes.assign(data.begin(), data.end());
        return true;
    }

    bool PhysicsSnapshotIO::restore(PhysicsRuntime& rt, std::span<const uint8_t> inBytes) {
        if (!rt.isInitialized() || inBytes.empty()) return false;
        ::JPH::StateRecorderImpl recorder;
        recorder.WriteBytes(inBytes.data(), inBytes.size());
        return rt.getPhysicsSystem().RestoreState(recorder);
    }

    void cleanupEntityContacts(flecs::entity entity, bool emitSensorExit) {
        if (!entity.is_valid() || !entity.is_alive()) return;
        std::vector<flecs::entity> touchingPeers;
        std::vector<flecs::entity> overlappingPeers;

        entity.each<Component::Touching>([&](flecs::entity other) {
            touchingPeers.push_back(other);
        });
        entity.each<Component::Overlapping>([&](flecs::entity other) {
            overlappingPeers.push_back(other);
        });

        for (auto& other : touchingPeers) {
            entity.remove<Component::Touching>(other);
            entity.remove<Component::ContactInfo>(other);
            if (other.is_alive()) {
                other.remove<Component::Touching>(entity);
                other.remove<Component::ContactInfo>(entity);
            }
        }
        for (auto& other : overlappingPeers) {
            entity.remove<Component::Overlapping>(other);
            entity.remove<Component::ContactInfo>(other);
            if (other.is_alive()) {
                other.remove<Component::Overlapping>(entity);
                other.remove<Component::ContactInfo>(entity);
                if (emitSensorExit) {
                    other.add<Component::SensorExit>(entity);
                }
            }
        }
    }

    void pruneDeadState(flecs::world& world, bool optimizeBroadPhaseAfter) {
        if (auto* rt = tryGetRuntime(world)) {
            rt->pruneDeadState(world, optimizeBroadPhaseAfter);
        }
    }

} // namespace Lynn::Physics

namespace Lynn::Module {

    PhysicsCore::PhysicsCore(flecs::world& world) {
        using namespace Component;

        // Register all core physics components & singletons
        world.component<PhysicsSimulationConfig>();
        world.component<PhysicsLayerRegistry>();
        world.component<PhysicsBody>();
        world.component<PhysicsPose>();
        world.component<PhysicsBodyDirty>();
        world.component<PhysicsActivationDirty>();
        world.component<PhysicsConfigDirty>();
        world.component<PhysicsShapeBaking>();
        world.component<PhysicsActive>();
        world.component<PhysicsInactive>();
        world.component<PhysicsFocus>();
        world.component<PhysicsAlwaysActive>();
        world.component<PhysicsFrozenByTerrain>();
        world.component<PhysicsDynamic>();
        world.component<PhysicsKinematic>();
        world.component<PhysicsSleeping>();
        world.component<Touching>();
        world.component<Overlapping>();
        world.component<ContactInfo>();
        world.component<SensorEnter>();
        world.component<SensorExit>();
        world.component<CharacterHitInfo>();
        world.component<PhysicsStats>();
        world.component<Physics::PhysicsRuntimeRef>();
        world.component<Physics::PhysicsShapeSystemRef>();

        world.ensure<PhysicsSimulationConfig>();
        world.ensure<PhysicsLayerRegistry>();
        world.ensure<PhysicsStats>();
        world.ensure<Physics::PhysicsRuntimeRef>();
        world.ensure<Physics::PhysicsShapeSystemRef>();

        // Deterministic Flecs 4.1 Physics Sub-Phase DAG (all before OnUpdate, cleanup in PostFrame):
        // PreUpdate -> PhysicsInit -> PhysicsSyncIn -> PhysicsStream -> PhysicsPreSubstep ->
        // PhysicsSubstep -> PhysicsPostSubstep -> PhysicsSyncOut -> PhysicsEvents -> PhysicsQueries -> OnUpdate
        flecs::entity pInit    = world.entity("::Lynn::PhysicsPhase::Init").add(flecs::Phase).depends_on(flecs::PreUpdate);
        flecs::entity pSyncIn  = world.entity("::Lynn::PhysicsPhase::SyncIn").add(flecs::Phase).depends_on(pInit);
        flecs::entity pStream  = world.entity("::Lynn::PhysicsPhase::Stream").add(flecs::Phase).depends_on(pSyncIn);
        flecs::entity pPreSub  = world.entity("::Lynn::PhysicsPhase::PreSubstep").add(flecs::Phase).depends_on(pStream);
        flecs::entity pSub     = world.entity("::Lynn::PhysicsPhase::Substep").add(flecs::Phase).depends_on(pPreSub);
        flecs::entity pPostSub = world.entity("::Lynn::PhysicsPhase::PostSubstep").add(flecs::Phase).depends_on(pSub);
        flecs::entity pSyncOut = world.entity("::Lynn::PhysicsPhase::SyncOut").add(flecs::Phase).depends_on(pPostSub);
        flecs::entity pEvents  = world.entity("::Lynn::PhysicsPhase::Events").add(flecs::Phase).depends_on(pSyncOut);
        flecs::entity pQueries = world.entity("::Lynn::PhysicsPhase::Queries").add(flecs::Phase).depends_on(pEvents);
        world.entity(flecs::OnUpdate).depends_on(pQueries);

        flecs::entity pCleanup = world.entity("::Lynn::PhysicsPhase::Cleanup").add(flecs::Phase).depends_on(flecs::PostFrame);

        // 0. Lazy one-time initialization (allows game modules imported AFTER PhysicsCore to define custom hit layers!)
        world.system("Lynn::Physics::FinalizeInit")
            .kind(pInit)
            .immediate()
            .run([](flecs::iter& it) {
                while (it.next()) {}
                flecs::world w = it.world();
                auto& rt = Physics::getRuntime(w);
                if (!rt.isInitialized()) {
                    auto& reg = w.ensure<PhysicsLayerRegistry>();
                    const auto& cfg = w.ensure<PhysicsSimulationConfig>();
                    reg.finalize();
                    rt.init(reg, cfg);
                }
            });

        // 1. Flush any deferred OptimizeBroadPhase() right before stepping
        world.system("Lynn::Physics::OptimizeBroadPhase")
            .kind(pPreSub)
            .immediate()
            .run([](flecs::iter& it) {
                while (it.next()) {}
                flecs::world w = it.world();
                auto& rt = Physics::getRuntime(w);
                rt.optimizeBroadPhaseIfDirty();
            });

        // 2. Fixed-timestep parallel Jolt substep loop (executes all registered IPhysicsSubstepHooks)
        world.system("Lynn::Physics::Step")
            .kind(pSub)
            .immediate()
            .run([](flecs::iter& it) {
                const float dt = it.delta_time();
                while (it.next()) {}
                flecs::world w = it.world();
                auto& rt = Physics::getRuntime(w);
                const auto& cfg = w.ensure<PhysicsSimulationConfig>();
                rt.stepSimulation(w, cfg, dt);
            });

        // 3. Zero-allocation lock-free contact arena merge -> Touching / Overlapping / SensorEnter / SensorExit
        world.system("Lynn::Physics::DispatchContacts")
            .kind(pEvents)
            .immediate()
            .run([](flecs::iter& it) {
                while (it.next()) {}
                flecs::world w = it.world();
                auto& ref = w.ensure<Physics::PhysicsRuntimeRef>();
                auto& rt  = *ref.runtime;
                if (!rt.isInitialized()) return;

                rt.getContactArena().drainMerged(ref.scratchEvents);
                if (ref.scratchEvents.empty()) return;

                auto sensorAccepts = [&](flecs::entity sensorEnt, flecs::entity otherEnt) -> bool {
                    const auto* s = sensorEnt.try_get<PhysicsSensor>();
                    if (!s) return true; // Legacy RigidBodyDesc::isSensor accepts all allowed layers
                    const auto& f = s->filter;
                    if (f.requiredTag != 0u && !otherEnt.has(f.requiredTag)) return false;
                    if (const auto* otherBody = otherEnt.try_get<PhysicsBody>(); otherBody && !otherBody->id.IsInvalid()) {
                        const auto& bi = rt.getBodyInterface();
                        const ::JPH::ObjectLayer layer = bi.GetObjectLayer(otherBody->id);
                        if (!f.targetLayerMask.contains(PhysicsLayer{layer})) return false;
                        if (otherEnt.has<PhysicsSensor>() && !f.detectOtherSensors) return false;
                        if (otherEnt.has<CharacterRigidBody>() || otherEnt.has<CharacterVirtual>()) {
                            return f.detectCharacters;
                        }
                        const auto mt = bi.GetMotionType(otherBody->id);
                        if (mt == ::JPH::EMotionType::Dynamic   && !f.detectDynamic)   return false;
                        if (mt == ::JPH::EMotionType::Kinematic && !f.detectKinematic) return false;
                        if (mt == ::JPH::EMotionType::Static    && !f.detectStatic)    return false;
                    } else if (otherEnt.has<CharacterVirtual>()) {
                        return f.detectCharacters;
                    }
                    return true;
                };

                for (const auto& ev : ref.scratchEvents) {
                    if (!w.is_alive(ev.entity1) || !w.is_alive(ev.entity2)) continue;
                    flecs::entity e1(w, ev.entity1);
                    flecs::entity e2(w, ev.entity2);

                    if (ev.type == Physics::CollisionEvent::Type::CharacterHit) {
                        e1.set<CharacterHitInfo>({ev.point, ev.normal});
                        continue;
                    }

                    if (ev.sensor) {
                        if (e1.has<PhysicsSensor>() && !sensorAccepts(e1, e2)) continue;
                        if (e2.has<PhysicsSensor>() && !sensorAccepts(e2, e1)) continue;
                    }

                    if (ev.type == Physics::CollisionEvent::Type::Begin) {
                        auto* ci1 = e1.try_get_mut<ContactInfo>(e2);
                        const bool firstOverlap = (!ci1 || ci1->count <= 0);
                        const int nextCount = ci1 ? (ci1->count + 1) : 1;
                        e1.set<ContactInfo>(e2, {ev.point, ev.normal, nextCount, ev.sensor});
                        e2.set<ContactInfo>(e1, {ev.point, -ev.normal, nextCount, ev.sensor});
                        if (ev.sensor) {
                            e1.add<Overlapping>(e2);
                            e2.add<Overlapping>(e1);
                            if (firstOverlap) {
                                e1.add<SensorEnter>(e2);
                                e2.add<SensorEnter>(e1);
                            }
                        } else {
                            e1.add<Touching>(e2);
                            e2.add<Touching>(e1);
                        }
                    } else if (ev.type == Physics::CollisionEvent::Type::End) {
                        auto* ci1 = e1.try_get_mut<ContactInfo>(e2);
                        const int nextCount = ci1 ? (ci1->count - 1) : 0;
                        if (nextCount > 0) {
                            ci1->count = nextCount;
                            if (auto* ci2 = e2.try_get_mut<ContactInfo>(e1)) ci2->count = nextCount;
                        } else {
                            const bool wasSensor = ev.sensor || (ci1 && ci1->sensor);
                            e1.remove<ContactInfo>(e2);
                            e2.remove<ContactInfo>(e1);
                            if (wasSensor) {
                                e1.remove<Overlapping>(e2);
                                e2.remove<Overlapping>(e1);
                                e1.add<SensorExit>(e2);
                                e2.add<SensorExit>(e1);
                            } else {
                                e1.remove<Touching>(e2);
                                e2.remove<Touching>(e1);
                            }
                        }
                    }
                }
            });

        // 4. Refresh live PhysicsStats telemetry
        world.system("Lynn::Physics::UpdateStats")
            .kind(pQueries)
            .immediate()
            .run([](flecs::iter& it) {
                while (it.next()) {}
                flecs::world w = it.world();
                auto& rt    = Physics::getRuntime(w);
                auto& stats = w.ensure<PhysicsStats>();
                auto& shapes = w.ensure<Physics::PhysicsShapeSystemRef>();
                if (rt.isInitialized()) {
                    stats.activeBodies  = rt.getPhysicsSystem().GetNumActiveBodies(::JPH::EBodyType::RigidBody);
                    stats.totalBodies   = rt.getPhysicsSystem().GetNumBodies();
                }
                stats.totalSubSteps    = rt.getTotalSubSteps();
                stats.shapeCacheHits   = shapes.cache->hits();
                stats.shapeCacheMisses = shapes.cache->misses();
                stats.asyncShapesBaked = shapes.baker->totalBaked();
            });

        // 5. PostFrame 1-frame event cleanup (SensorEnter, SensorExit, CharacterHitInfo)
        world.system("Lynn::Physics::CleanupFrameEvents")
            .kind(pCleanup)
            .immediate()
            .run([](flecs::iter& it) {
                while (it.next()) {}
                flecs::world w = it.world();

                std::vector<std::pair<flecs::entity_t, flecs::entity_t>> enters, exits;
                w.query_builder().with<SensorEnter>(flecs::Wildcard).build().each([&](flecs::entity e) {
                    e.each<SensorEnter>([&](flecs::entity target) { enters.emplace_back(e.id(), target.id()); });
                });
                for (auto [a, b] : enters) {
                    flecs::entity ea(w, a);
                    if (ea.is_alive()) ea.remove<SensorEnter>(flecs::entity(w, b));
                }

                w.query_builder().with<SensorExit>(flecs::Wildcard).build().each([&](flecs::entity e) {
                    e.each<SensorExit>([&](flecs::entity target) { exits.emplace_back(e.id(), target.id()); });
                });
                for (auto [a, b] : exits) {
                    flecs::entity ea(w, a);
                    if (ea.is_alive()) ea.remove<SensorExit>(flecs::entity(w, b));
                }

                std::vector<flecs::entity_t> hits;
                w.each([&](flecs::entity e, const CharacterHitInfo&) { hits.push_back(e.id()); });
                for (auto id : hits) {
                    flecs::entity e(w, id);
                    if (e.is_alive()) e.remove<CharacterHitInfo>();
                }
            });

        // 6. Leak-free PhysicsBody OnRemove teardown hook
        world.observer<const PhysicsBody>("Lynn::Physics::OnRemoveBody")
            .event(flecs::OnRemove)
            .each([](flecs::entity e, const PhysicsBody& b) {
                if (b.id.IsInvalid()) return;
                Physics::cleanupEntityContacts(e, /*emitSensorExit=*/true);
                if (auto* rt = Physics::tryGetRuntime(e.world())) {
                    if (rt->isInitialized()) {
                        rt->destroyBody(b.id, e.id());
                    }
                }
            });
    }

} // namespace Lynn::Module
