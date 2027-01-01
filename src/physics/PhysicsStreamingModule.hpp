#pragma once

#include "PhysicsCore.hpp"
#include "PhysicsShapes.hpp"
#include "PhysicsConstraintModule.hpp"
#include "streaming/WorldStreaming.hpp"
#include "component/Transform.hpp"

#include <Jolt/Physics/Collision/BroadPhase/BroadPhaseQuery.h>
#include <Jolt/Geometry/AABox.h>

namespace Lynn::Physics {

    struct ChunkFootprint {
        int32_t x0{0}, z0{0};
        int32_t x1{0}, z1{0};
        bool operator==(const ChunkFootprint&) const = default;

        void expandWith(const ChunkFootprint& o) noexcept {
            x0 = std::min(x0, o.x0);
            z0 = std::min(z0, o.z0);
            x1 = std::max(x1, o.x1);
            z1 = std::max(z1, o.z1);
        }
    };

    inline int64_t cellKey(glm::ivec2 c) noexcept {
        return (static_cast<int64_t>(c.x) << 32) ^ static_cast<int64_t>(static_cast<uint32_t>(c.y));
    }

    // Deduplicated, chunk-bucketed registry of entities & constraint islands frozen by spatial streaming.
    // Supports O(K) thaw checks per activating cell, preserves exact velocities, and keeps
    // border-spanning constraint islands synchronized atomically!
    class FrozenCellRegistry {
    public:
        struct FrozenEntry {
            ChunkFootprint               footprint{};
            glm::vec3                    linearVelocity{0.0f};
            glm::vec3                    angularVelocity{0.0f};
            bool                         hasSavedVelocity{false};
            std::vector<flecs::entity_t> frozenConstraints;
        };

        bool contains(flecs::entity_t id) const { return frozenEntities_.find(id) != frozenEntities_.end(); }
        size_t count() const { return frozenEntities_.size(); }

        const FrozenEntry* findEntry(flecs::entity_t id) const {
            auto it = frozenEntities_.find(id);
            return (it != frozenEntities_.end()) ? &it->second : nullptr;
        }

        void insertOrUpdate(flecs::entity_t id,
                            const ChunkFootprint& fp,
                            const glm::vec3& linVel = glm::vec3(0.0f),
                            const glm::vec3& angVel = glm::vec3(0.0f),
                            bool saveVel = false,
                            std::vector<flecs::entity_t> constraints = {}) {
            auto it = frozenEntities_.find(id);
            if (it != frozenEntities_.end()) {
                if (saveVel) {
                    it->second.linearVelocity   = linVel;
                    it->second.angularVelocity  = angVel;
                    it->second.hasSavedVelocity = true;
                }
                for (auto cid : constraints) {
                    if (std::find(it->second.frozenConstraints.begin(), it->second.frozenConstraints.end(), cid) ==
                        it->second.frozenConstraints.end()) {
                        it->second.frozenConstraints.push_back(cid);
                    }
                }
                if (it->second.footprint == fp) return;
                removeFromBuckets(id, it->second.footprint);
                it->second.footprint = fp;
            } else {
                frozenEntities_.emplace(id, FrozenEntry{fp, linVel, angVel, saveVel, std::move(constraints)});
            }
            addToBuckets(id, fp);
        }

        void erase(flecs::entity_t id) {
            auto it = frozenEntities_.find(id);
            if (it == frozenEntities_.end()) return;
            removeFromBuckets(id, it->second.footprint);
            frozenEntities_.erase(it);
        }

        void collectBucketCandidates(glm::ivec2 coord, std::vector<flecs::entity_t>& out) const {
            auto it = buckets_.find(cellKey(coord));
            if (it == buckets_.end()) return;
            out.insert(out.end(), it->second.begin(), it->second.end());
        }

        void pruneDead(const flecs::world& world) {
            std::vector<flecs::entity_t> dead;
            for (const auto& [id, _] : frozenEntities_) {
                if (!world.is_alive(id)) dead.push_back(id);
            }
            for (auto id : dead) erase(id);
        }

        void clear() {
            frozenEntities_.clear();
            buckets_.clear();
        }

    private:
        void addToBuckets(flecs::entity_t id, const ChunkFootprint& fp) {
            for (int32_t x = fp.x0; x <= fp.x1; ++x) {
                for (int32_t z = fp.z0; z <= fp.z1; ++z) {
                    auto& b = buckets_[cellKey({x, z})];
                    if (std::find(b.begin(), b.end(), id) == b.end()) b.push_back(id);
                }
            }
        }

        void removeFromBuckets(flecs::entity_t id, const ChunkFootprint& fp) {
            for (int32_t x = fp.x0; x <= fp.x1; ++x) {
                for (int32_t z = fp.z0; z <= fp.z1; ++z) {
                    const int64_t k = cellKey({x, z});
                    auto it = buckets_.find(k);
                    if (it == buckets_.end()) continue;
                    auto& b = it->second;
                    std::erase(b, id);
                    if (b.empty()) buckets_.erase(it);
                }
            }
        }

        std::unordered_map<flecs::entity_t, FrozenEntry>         frozenEntities_;
        std::unordered_map<int64_t, std::vector<flecs::entity_t>> buckets_;
    };

    // World-scoped physics streaming index + WorldStreaming adapter state
    struct PhysicsStreamingState {
        std::unordered_map<int64_t, flecs::entity_t>              terrainChunks;
        std::unordered_map<int64_t, std::vector<flecs::entity_t>> staticCellEntities;
        std::unordered_set<int64_t>                               activeCellKeys;
        std::vector<glm::ivec2>                                   pendingWorldStreamActivations;
        std::vector<glm::ivec2>                                   pendingWorldStreamDeactivations;
        FrozenCellRegistry                                        frozenRegistry;
        float                                                     evalAccumulator{0.0f};
        bool                                                      listenerAttached{false};

        void pruneDead(const flecs::world& world) {
            frozenRegistry.pruneDead(world);
            for (auto it = terrainChunks.begin(); it != terrainChunks.end(); ) {
                if (!world.is_alive(it->second)) it = terrainChunks.erase(it);
                else ++it;
            }
            for (auto it = staticCellEntities.begin(); it != staticCellEntities.end(); ) {
                std::erase_if(it->second, [&](flecs::entity_t id) { return !world.is_alive(id); });
                if (it->second.empty()) it = staticCellEntities.erase(it);
                else ++it;
            }
        }
    };

    struct PhysicsStreamingStateRef {
        std::shared_ptr<PhysicsStreamingState> state{std::make_shared<PhysicsStreamingState>()};
    };

    inline void pruneDeadStreamingState(flecs::world& world) {
        if (auto* ref = world.try_get_mut<PhysicsStreamingStateRef>(); ref && ref->state) {
            ref->state->pruneDead(world);
        }
        if (auto* gRef = world.try_get_mut<ConstraintGraphRef>(); gRef && gRef->graph) {
            gRef->graph->pruneDead(world);
        }
    }

} // namespace Lynn::Physics

namespace Lynn::Module {

    namespace StreamingDetail {

        struct WorldStreamingPhysicsBridge final : public Core::IPhysicsCellStreamListener {
            std::weak_ptr<Physics::PhysicsStreamingState> stateWeak;
            explicit WorldStreamingPhysicsBridge(std::shared_ptr<Physics::PhysicsStreamingState> st)
                : stateWeak(std::move(st)) {}

            void onPhysicsCellStateChanged(
                flecs::world& /*world*/,
                const glm::ivec2& coord,
                Component::PhysicsCellState prevState,
                Component::PhysicsCellState nextState) override {
                auto st = stateWeak.lock();
                if (!st) return;
                if (nextState == Component::PhysicsCellState::Active && prevState != Component::PhysicsCellState::Active) {
                    st->pendingWorldStreamActivations.push_back(coord);
                } else if (nextState == Component::PhysicsCellState::Unloaded && prevState != Component::PhysicsCellState::Unloaded) {
                    st->pendingWorldStreamDeactivations.push_back(coord);
                }
            }
        };

        struct BridgeHolder {
            std::shared_ptr<WorldStreamingPhysicsBridge> bridge;
        };

        struct BodyIdCollector final : ::JPH::CollideShapeBodyCollector {
            std::vector<::JPH::BodyID> ids;
            void AddHit(const ::JPH::BodyID& id) override { ids.push_back(id); }
        };

        inline bool isStreamableEntity(flecs::entity e) {
            using namespace Component;
            if (!e.is_alive() || e.has<TerrainChunk>() || e.has<PhysicsStaticCellMember>() ||
                e.has<PhysicsFocus>() || e.has<PhysicsAlwaysActive>()) {
                return false;
            }
            if (const auto* s = e.try_get<PhysicsSensor>()) return s->streamWithTerrain;
            if (const auto* rb = e.try_get<RigidBodyDesc>()) return rb->kind != BodyKind::Static || rb->isSensor;
            if (e.has<CharacterRigidBody>() || e.has<CharacterVirtual>()) return true;
            return false;
        }

        inline Physics::ChunkFootprint computeBodyFootprint(
            const ::JPH::BodyInterface& bi,
            ::JPH::BodyID id,
            const Component::PhysicsStreamingConfig& cfg) {
            const float cs  = std::max(cfg.chunkWorldSize, 1.0f);
            const float pad = std::max(cfg.seamPadding, 0.0f);
            const ::JPH::AABox box = bi.GetTransformedShape(id).GetWorldSpaceBounds();
            const float minX = static_cast<float>(box.mMin.GetX()) - pad - cfg.gridOriginXZ.x;
            const float maxX = static_cast<float>(box.mMax.GetX()) + pad - cfg.gridOriginXZ.x;
            const float minZ = static_cast<float>(box.mMin.GetZ()) - pad - cfg.gridOriginXZ.y;
            const float maxZ = static_cast<float>(box.mMax.GetZ()) + pad - cfg.gridOriginXZ.y;
            return Physics::ChunkFootprint{
                static_cast<int32_t>(std::floor(minX / cs)),
                static_cast<int32_t>(std::floor(minZ / cs)),
                static_cast<int32_t>(std::floor(maxX / cs)),
                static_cast<int32_t>(std::floor(maxZ / cs))
            };
        }

        inline bool isCellRegistered(const Physics::PhysicsStreamingState& st, glm::ivec2 c) {
            const int64_t k = Physics::cellKey(c);
            return st.terrainChunks.contains(k) || st.staticCellEntities.contains(k);
        }

        inline bool areFootprintCellsActive(const Physics::PhysicsStreamingState& st,
                                            const Component::PhysicsStreamingConfig& cfg,
                                            const Physics::ChunkFootprint& fp) {
            if (st.terrainChunks.empty() && st.staticCellEntities.empty()) return true;
            bool anyExisting = false;
            for (int32_t x = fp.x0; x <= fp.x1; ++x) {
                for (int32_t z = fp.z0; z <= fp.z1; ++z) {
                    const glm::ivec2 coord(x, z);
                    const int64_t k = Physics::cellKey(coord);
                    if (!isCellRegistered(st, coord)) {
                        if (cfg.boundaryPolicy == Component::WorldBoundaryPolicy::RequireAllChunks) return false;
                        continue;
                    }
                    anyExisting = true;
                    if (!st.activeCellKeys.contains(k)) return false;
                }
            }
            return anyExisting || (cfg.boundaryPolicy == Component::WorldBoundaryPolicy::IgnoreOutsideWorldBounds);
        }

        inline void computeCellQueryBounds(
            flecs::world& w,
            const Physics::PhysicsStreamingState& st,
            const Component::PhysicsStreamingConfig& cfg,
            glm::ivec2 coord,
            glm::vec3& outLo,
            glm::vec3& outHi) {
            const float pad = std::max(cfg.seamPadding, 0.0f);
            const float cs  = std::max(cfg.chunkWorldSize, 1.0f);
            const int64_t k = Physics::cellKey(coord);

            auto tit = st.terrainChunks.find(k);
            if (tit != st.terrainChunks.end() && w.is_alive(tit->second)) {
                if (const auto* c = flecs::entity(w, tit->second).try_get<Component::TerrainChunk>(); c && !c->heights.empty()) {
                    float minH = FLT_MAX, maxH = -FLT_MAX;
                    for (float h : c->heights) {
                        if (h == Component::TerrainChunk::kHoleValue) continue;
                        const float wy = h * c->heightScale;
                        minH = std::min(minH, wy);
                        maxH = std::max(maxH, wy);
                    }
                    if (minH > maxH) { minH = 0.0f; maxH = 0.0f; }
                    const float s = c->worldSize();
                    outLo = glm::vec3(c->origin.x - pad, c->origin.y + minH - cfg.freezeBelowTerrain, c->origin.z - pad);
                    outHi = glm::vec3(c->origin.x + s + pad, c->origin.y + maxH + cfg.freezeAboveTerrain, c->origin.z + s + pad);
                    return;
                }
            }
            const float ox = cfg.gridOriginXZ.x + static_cast<float>(coord.x) * cs;
            const float oz = cfg.gridOriginXZ.y + static_cast<float>(coord.y) * cs;
            outLo = glm::vec3(ox - pad, -cfg.freezeBelowTerrain, oz - pad);
            outHi = glm::vec3(ox + cs + pad, cfg.freezeAboveTerrain, oz + cs + pad);
        }

    } // namespace StreamingDetail

    // AAA Unified-but-Decoupled Spatial Physics Streaming Module:
    //   - Streams BOTH TerrainChunk heightfields (holes, per-cell materials, runtime SetHeights)
    //     AND PhysicsStaticCellMember static TriangleMesh/Compound architecture colliders!
    //   - Mathematically airtight 2-cell edge, 4-cell corner, AND atomic Constraint-Island freeze/thaw!
    //   - Auto-bridges to WorldStreamingModule when imported, and works 100% standalone via PhysicsFocus!
    struct PhysicsStreamingModule {
        explicit PhysicsStreamingModule(flecs::world& world) {
            using namespace Component;
            world.import<PhysicsCore>();
            world.import<PhysicsConstraintModule>();

            world.component<PhysicsStreamingConfig>();
            world.component<TerrainChunk>();
            world.component<TerrainChunkDirtyRegion>();
            world.component<PhysicsStaticCellMember>();
            world.component<Physics::PhysicsStreamingStateRef>();
            world.component<StreamingDetail::BridgeHolder>();

            world.ensure<PhysicsStreamingConfig>();
            auto& stRef = world.ensure<Physics::PhysicsStreamingStateRef>();
            auto bridge = std::make_shared<StreamingDetail::WorldStreamingPhysicsBridge>(stRef.state);
            world.set<StreamingDetail::BridgeHolder>({bridge});

            const flecs::entity pSyncIn  = world.lookup("::Lynn::PhysicsPhase::SyncIn");
            const flecs::entity pStream  = world.lookup("::Lynn::PhysicsPhase::Stream");
            const flecs::entity pQueries = world.lookup("::Lynn::PhysicsPhase::Queries");

            // Track static cell members & terrain chunks automatically
            world.observer<const TerrainChunk>()
                .event(flecs::OnAdd).event(flecs::OnSet)
                .each([](flecs::entity e, const TerrainChunk&) {
                    if (!e.has<PhysicsBody>()) e.add<PhysicsBodyDirty>();
                });

            world.observer<const PhysicsStaticCellMember>()
                .event(flecs::OnAdd).event(flecs::OnSet)
                .each([](flecs::entity e, const PhysicsStaticCellMember& m) {
                    auto& st = *e.world().ensure<Physics::PhysicsStreamingStateRef>().state;
                    auto& vec = st.staticCellEntities[Physics::cellKey(m.coord)];
                    if (std::find(vec.begin(), vec.end(), e.id()) == vec.end()) vec.push_back(e.id());
                });

            // 1. Build TerrainChunk heightfields + handle runtime TerrainChunkDirtyRegion deformation (PhysicsSyncIn)
            world.system("Lynn::Physics::BuildTerrainChunks")
                .kind(pSyncIn)
                .immediate()
                .run([](flecs::iter& it) {
                    while (it.next()) {}
                    flecs::world w = it.world();
                    auto& rt = Physics::getRuntime(w);
                    if (!rt.isInitialized()) return;

                    const auto& reg = w.ensure<PhysicsLayerRegistry>();
                    auto& st        = *w.ensure<Physics::PhysicsStreamingStateRef>().state;

                    std::vector<flecs::entity_t> dirtyChunks;
                    w.query_builder<const TerrainChunk>()
                        .with<PhysicsBodyDirty>()
                        .without<PhysicsBody>()
                        .build()
                        .each([&](flecs::entity e, const TerrainChunk&) { dirtyChunks.push_back(e.id()); });

                    for (flecs::entity_t eid : dirtyChunks) {
                        flecs::entity e(w, eid);
                        if (!e.is_alive()) continue;
                        e.remove<PhysicsBodyDirty>();
                        const auto* c = e.try_get<TerrainChunk>();
                        if (!c || !c->isValidForJolt()) continue;

                        ::JPH::ShapeRefC shape = Physics::ShapeDetail::buildHeightFieldShape(*c);
                        if (!shape) continue;

                        const PhysicsLayer layer = c->layer.isValid() ? c->layer : reg.defaultStaticLayer();
                        ::JPH::BodyCreationSettings bcs(
                            shape.GetPtr(), ::JPH::RVec3::sZero(), ::JPH::Quat::sIdentity(),
                            ::JPH::EMotionType::Static, static_cast<::JPH::ObjectLayer>(layer));

                        const ::JPH::BodyID id = rt.createBody(bcs, eid);
                        if (id.IsInvalid()) continue;

                        e.set<PhysicsBody>({id});
                        e.add<PhysicsInactive>(); // Streaming pass decides active vs inactive cleanly
                        st.terrainChunks[Physics::cellKey(c->coord)] = eid;
                    }

                    // Runtime heightfield crater/deformation updates via JPH::HeightFieldShape::SetHeights()
                    std::vector<flecs::entity_t> deformed;
                    w.query_builder<const TerrainChunk, const PhysicsBody, const TerrainChunkDirtyRegion>().build()
                        .each([&](flecs::entity e, const TerrainChunk&, const PhysicsBody&, const TerrainChunkDirtyRegion&) {
                            deformed.push_back(e.id());
                        });

                    auto& bli = rt.getPhysicsSystem().GetBodyLockInterface();
                    for (flecs::entity_t eid : deformed) {
                        flecs::entity e(w, eid);
                        if (!e.is_alive()) continue;
                        const auto* c  = e.try_get<TerrainChunk>();
                        const auto* b  = e.try_get<PhysicsBody>();
                        const auto* dr = e.try_get<TerrainChunkDirtyRegion>();
                        if (c && b && dr && !b->id.IsInvalid()) {
                            const uint32_t sx = std::min(dr->minSampleX, c->sampleCount - 1u);
                            const uint32_t sz = std::min(dr->minSampleZ, c->sampleCount - 1u);
                            const uint32_t cx = (dr->countX == 0u) ? (c->sampleCount - sx) : std::min(dr->countX, c->sampleCount - sx);
                            const uint32_t cz = (dr->countZ == 0u) ? (c->sampleCount - sz) : std::min(dr->countZ, c->sampleCount - sz);
                            if (cx > 0u && cz > 0u) {
                                ::JPH::BodyLockWrite lock(bli, b->id);
                                if (lock.Succeeded() && lock.GetBody().GetShape()->GetSubType() == ::JPH::EShapeSubType::HeightField) {
                                    auto* hf = const_cast<::JPH::HeightFieldShape*>(
                                        static_cast<const ::JPH::HeightFieldShape*>(lock.GetBody().GetShape()));
                                    hf->SetHeights(sx, sz, cx, cz,
                                                   c->heights.data() + static_cast<size_t>(sz) * c->sampleCount + sx,
                                                   static_cast<int>(c->sampleCount),
                                                   *rt.getTempAllocator());
                                }
                                // Wake sleeping bodies above the modified crater AABB
                                const glm::vec3 lo(c->origin.x + sx * c->cellSize - 1.0f, c->origin.y - 50.0f,
                                                   c->origin.z + sz * c->cellSize - 1.0f);
                                const glm::vec3 hi(c->origin.x + (sx + cx) * c->cellSize + 1.0f, c->origin.y + 100.0f,
                                                   c->origin.z + (sz + cz) * c->cellSize + 1.0f);
                                rt.getBodyInterface().ActivateBodiesInAABox(
                                    ::JPH::AABox(Physics::toJoltVec3(lo), Physics::toJoltVec3(hi)),
                                    ::JPH::BroadPhaseLayerFilter(), ::JPH::ObjectLayerFilter());
                            }
                        }
                        e.remove<TerrainChunkDirtyRegion>();
                    }
                });

            // 2. Unified-or-Standalone Spatial Cell Activation/Deactivation + Edge/Corner/Island Freeze & Thaw (PhysicsStream)
            world.system("Lynn::Physics::SpatialStreaming")
                .kind(pStream)
                .immediate()
                .run([](flecs::iter& it) {
                    const float dt = std::max(it.delta_time(), 0.0f);
                    while (it.next()) {}

                    flecs::world w = it.world();
                    auto& rt = Physics::getRuntime(w);
                    if (!rt.isInitialized()) return;

                    const auto& cfg = w.ensure<PhysicsStreamingConfig>();
                    auto& st        = *w.ensure<Physics::PhysicsStreamingStateRef>().state;
                    auto& graph     = *w.ensure<Physics::ConstraintGraphRef>().graph;
                    auto& bi        = rt.getBodyInterface();

                    // Auto-attach WorldStreaming listener if WorldStreamingModule is present in this world
                    if (cfg.preferWorldStreamingCells && !st.listenerAttached) {
                        if (auto* wsReg = w.try_get_mut<Core::WorldStreamingRegistry>()) {
                            if (const auto* bh = w.try_get<StreamingDetail::BridgeHolder>(); bh && bh->bridge) {
                                wsReg->addPhysicsListener(bh->bridge.get());
                                st.listenerAttached = true;
                            }
                        }
                    }

                    // Spawn-on-inactive-cell guard for newly built active bodies sitting over an inactive cell
                    if (!st.terrainChunks.empty() || !st.staticCellEntities.empty()) {
                        std::vector<flecs::entity_t> spawnFreezeCandidates;
                        w.query_builder<const PhysicsBody>()
                            .with<PhysicsActive>()
                            .without<PhysicsFrozenByTerrain>()
                            .without<TerrainChunk>()
                            .without<PhysicsStaticCellMember>()
                            .without<PhysicsFocus>()
                            .without<PhysicsAlwaysActive>()
                            .build()
                            .each([&](flecs::entity e, const PhysicsBody& b) {
                                if (!StreamingDetail::isStreamableEntity(e) || b.id.IsInvalid() || !rt.isInWorld(b.id)) return;
                                const auto fp = StreamingDetail::computeBodyFootprint(bi, b.id, cfg);
                                if (!StreamingDetail::areFootprintCellsActive(st, cfg, fp)) {
                                    spawnFreezeCandidates.push_back(e.id());
                                }
                            });
                        if (!spawnFreezeCandidates.empty()) {
                            std::vector<::JPH::BodyID> toRem;
                            for (flecs::entity_t eid : spawnFreezeCandidates) {
                                flecs::entity e(w, eid);
                                if (!e.is_alive() || st.frozenRegistry.contains(eid)) continue;
                                const auto* b = e.try_get<PhysicsBody>();
                                if (!b || b->id.IsInvalid()) continue;
                                const auto fp = StreamingDetail::computeBodyFootprint(bi, b->id, cfg);
                                const glm::vec3 lv = Physics::toGlmVec3(bi.GetLinearVelocity(b->id));
                                const glm::vec3 av = Physics::toGlmVec3(bi.GetAngularVelocity(b->id));
                                st.frozenRegistry.insertOrUpdate(eid, fp, lv, av, true);
                                toRem.push_back(b->id);
                                e.remove<PhysicsActive>();
                                e.add<PhysicsInactive>();
                                e.add<PhysicsFrozenByTerrain>();
                                rt.notifyBodyFrozen(eid, b->id);
                            }
                            if (!toRem.empty()) rt.removeBodies(toRem);
                        }
                    }

                    // Determine cells to activate & deactivate (either driven by WorldStreamingModule OR standalone PhysicsFocus!)
                    std::vector<glm::ivec2> toActivate;
                    std::vector<glm::ivec2> toDeactivate;

                    if (st.listenerAttached &&
                        (!st.pendingWorldStreamActivations.empty() || !st.pendingWorldStreamDeactivations.empty())) {
                        toActivate.swap(st.pendingWorldStreamActivations);
                        toDeactivate.swap(st.pendingWorldStreamDeactivations);
                    } else if (!st.listenerAttached && (!st.terrainChunks.empty() || !st.staticCellEntities.empty())) {
                        st.evalAccumulator += dt;
                        if (cfg.updateInterval > 0.0f && st.evalAccumulator < cfg.updateInterval) return;
                        st.evalAccumulator = 0.0f;

                        std::vector<glm::vec3> foci;
                        w.query_builder<const Component::Transform>().with<PhysicsFocus>().build()
                            .each([&](const Component::Transform& tf) { foci.push_back(tf.position); });
                        if (foci.empty()) return;

                        std::unordered_set<int64_t> allCoords;
                        for (const auto& [k, _] : st.terrainChunks) allCoords.insert(k);
                        for (const auto& [k, _] : st.staticCellEntities) allCoords.insert(k);

                        struct ScoredCell { glm::ivec2 coord; float dist; bool active; };
                        std::vector<ScoredCell> scored;
                        scored.reserve(allCoords.size());

                        for (int64_t k : allCoords) {
                            const glm::ivec2 coord(static_cast<int32_t>(k >> 32), static_cast<int32_t>(static_cast<uint32_t>(k)));
                            glm::vec3 lo, hi;
                            StreamingDetail::computeCellQueryBounds(w, st, cfg, coord, lo, hi);
                            float minD = FLT_MAX;
                            for (const auto& fp : foci) {
                                const float dx = std::max({lo.x - fp.x, 0.0f, fp.x - hi.x});
                                const float dz = std::max({lo.z - fp.z, 0.0f, fp.z - hi.z});
                                minD = std::min(minD, std::sqrt(dx * dx + dz * dz));
                            }
                            scored.push_back({coord, minD, st.activeCellKeys.contains(k)});
                        }

                        std::sort(scored.begin(), scored.end(), [](const ScoredCell& a, const ScoredCell& b) {
                            return a.dist < b.dist;
                        });
                        for (const auto& sc : scored) {
                            if (!sc.active && sc.dist <= cfg.activateRadius &&
                                toActivate.size() < cfg.maxChunkActivationsPerFrame) {
                                toActivate.push_back(sc.coord);
                            }
                        }
                        for (auto rit = scored.rbegin(); rit != scored.rend(); ++rit) {
                            if (rit->active && rit->dist > cfg.deactivateRadius &&
                                toDeactivate.size() < cfg.maxChunkDeactivationsPerFrame) {
                                toDeactivate.push_back(rit->coord);
                            }
                        }
                    }

                    if (toActivate.empty() && toDeactivate.empty()) return;

                    // ---- PHASE A: DEACTIVATE CELLS (Freeze overlapping bodies, sensors & atomic constraint islands FIRST!) ----
                    if (!toDeactivate.empty()) {
                        std::unordered_set<flecs::entity_t> hitSeeds;
                        for (const glm::ivec2& coord : toDeactivate) {
                            glm::vec3 lo, hi;
                            StreamingDetail::computeCellQueryBounds(w, st, cfg, coord, lo, hi);
                            StreamingDetail::BodyIdCollector hits;
                            rt.getPhysicsSystem().GetBroadPhaseQuery().CollideAABox(
                                ::JPH::AABox(Physics::toJoltVec3(lo), Physics::toJoltVec3(hi)), hits);
                            for (const ::JPH::BodyID& bid : hits.ids) {
                                const flecs::entity_t entId = rt.getBodyTable().get(bid);
                                if (entId != 0u) hitSeeds.insert(entId);
                            }
                        }

                        // Expand each streamable hit into its full connected Constraint Island!
                        std::unordered_set<flecs::entity_t> processedBodies;
                        std::vector<::JPH::BodyID> bodiesToRemove;

                        for (flecs::entity_t seedId : hitSeeds) {
                            if (!w.is_alive(seedId) || processedBodies.contains(seedId) || st.frozenRegistry.contains(seedId)) continue;
                            flecs::entity seedEnt(w, seedId);
                            if (!StreamingDetail::isStreamableEntity(seedEnt)) continue;

                            std::vector<flecs::entity_t> islandBodies;
                            std::vector<flecs::entity_t> islandConstraints;
                            graph.collectConnectedIsland(w, seedId, islandBodies, islandConstraints);

                            // Compute the UNION XZ footprint across the ENTIRE connected constraint island!
                            bool hasFootprint = false;
                            Physics::ChunkFootprint unionFp{};
                            for (flecs::entity_t memberId : islandBodies) {
                                if (!w.is_alive(memberId)) continue;
                                flecs::entity me(w, memberId);
                                if (const auto* b = me.try_get<PhysicsBody>(); b && !b->id.IsInvalid()) {
                                    const auto mfp = StreamingDetail::computeBodyFootprint(bi, b->id, cfg);
                                    if (!hasFootprint) { unionFp = mfp; hasFootprint = true; }
                                    else unionFp.expandWith(mfp);
                                }
                            }
                            if (!hasFootprint) continue;

                            // Disable all constraints in the island cleanly before removing their bodies
                            for (flecs::entity_t cid : islandConstraints) {
                                if (!w.is_alive(cid)) continue;
                                if (auto* ch = flecs::entity(w, cid).try_get_mut<PhysicsConstraintHandle>(); ch && ch->constraint) {
                                    ch->constraint->SetEnabled(false);
                                }
                            }

                            // Freeze every member of the island atomically with the shared Union ChunkFootprint
                            for (flecs::entity_t memberId : islandBodies) {
                                if (!w.is_alive(memberId) || !processedBodies.insert(memberId).second) continue;
                                flecs::entity me(w, memberId);
                                const auto* b = me.try_get<PhysicsBody>();
                                if (!b || b->id.IsInvalid()) continue;

                                const glm::vec3 lv = Physics::toGlmVec3(bi.GetLinearVelocity(b->id));
                                const glm::vec3 av = Physics::toGlmVec3(bi.GetAngularVelocity(b->id));
                                st.frozenRegistry.insertOrUpdate(memberId, unionFp, lv, av, true, islandConstraints);
                                bodiesToRemove.push_back(b->id);

                                const auto* sens = me.try_get<PhysicsSensor>();
                                const bool emitExit = !sens || (sens->freezePolicy == SensorFreezePolicy::EmitExitOnFreeze);
                                Physics::cleanupEntityContacts(me, emitExit);

                                me.remove<PhysicsActive>();
                                me.add<PhysicsInactive>();
                                me.add<PhysicsFrozenByTerrain>();
                                rt.notifyBodyFrozen(memberId, b->id);
                            }
                        }

                        // Remove deactivating terrain chunks & static cell architecture colliders
                        for (const glm::ivec2& coord : toDeactivate) {
                            const int64_t k = Physics::cellKey(coord);
                            st.activeCellKeys.erase(k);
                            if (auto tit = st.terrainChunks.find(k); tit != st.terrainChunks.end() && w.is_alive(tit->second)) {
                                flecs::entity ce(w, tit->second);
                                if (const auto* b = ce.try_get<PhysicsBody>(); b && !b->id.IsInvalid()) {
                                    bodiesToRemove.push_back(b->id);
                                }
                                ce.remove<PhysicsActive>();
                                ce.add<PhysicsInactive>();
                            }
                            if (auto sit = st.staticCellEntities.find(k); sit != st.staticCellEntities.end()) {
                                for (flecs::entity_t sid : sit->second) {
                                    if (!w.is_alive(sid)) continue;
                                    flecs::entity se(w, sid);
                                    if (const auto* b = se.try_get<PhysicsBody>(); b && !b->id.IsInvalid()) {
                                        bodiesToRemove.push_back(b->id);
                                    }
                                    se.remove<PhysicsActive>();
                                    se.add<PhysicsInactive>();
                                }
                            }
                        }

                        if (!bodiesToRemove.empty()) {
                            rt.removeBodies(bodiesToRemove);
                            rt.markBroadPhaseDirty();
                        }
                    }

                    // ---- PHASE B: ACTIVATE CELLS (Add solid terrain/static ground FIRST, then thaw eligible frozen islands!) ----
                    if (!toActivate.empty()) {
                        std::vector<::JPH::BodyID> cellBodiesToAdd;
                        for (const glm::ivec2& coord : toActivate) {
                            const int64_t k = Physics::cellKey(coord);
                            st.activeCellKeys.insert(k);
                            if (auto tit = st.terrainChunks.find(k); tit != st.terrainChunks.end() && w.is_alive(tit->second)) {
                                flecs::entity ce(w, tit->second);
                                if (const auto* b = ce.try_get<PhysicsBody>(); b && !b->id.IsInvalid()) {
                                    cellBodiesToAdd.push_back(b->id);
                                }
                                ce.remove<PhysicsInactive>();
                                ce.add<PhysicsActive>();
                            }
                            if (auto sit = st.staticCellEntities.find(k); sit != st.staticCellEntities.end()) {
                                for (flecs::entity_t sid : sit->second) {
                                    if (!w.is_alive(sid)) continue;
                                    flecs::entity se(w, sid);
                                    if (const auto* b = se.try_get<PhysicsBody>(); b && !b->id.IsInvalid()) {
                                        cellBodiesToAdd.push_back(b->id);
                                    }
                                    se.remove<PhysicsInactive>();
                                    se.add<PhysicsActive>();
                                }
                            }
                        }
                        if (!cellBodiesToAdd.empty()) {
                            rt.addBodies(cellBodiesToAdd, /*activate=*/false);
                            rt.markBroadPhaseDirty();
                        }

                        // O(K) bucketed thaw candidate collection ONLY from cells that activated this frame!
                        std::vector<flecs::entity_t> candidates;
                        for (const glm::ivec2& coord : toActivate) {
                            st.frozenRegistry.collectBucketCandidates(coord, candidates);
                        }
                        std::sort(candidates.begin(), candidates.end());
                        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());

                        std::vector<::JPH::BodyID> thawedBodies;
                        std::vector<flecs::entity_t> constraintsToReenable;
                        struct VelocityRestore { ::JPH::BodyID id; glm::vec3 lv; glm::vec3 av; };
                        std::vector<VelocityRestore> velRestores;

                        for (flecs::entity_t eid : candidates) {
                            if (!w.is_alive(eid)) { st.frozenRegistry.erase(eid); continue; }
                            flecs::entity e(w, eid);
                            if (!e.has<PhysicsFrozenByTerrain>()) { st.frozenRegistry.erase(eid); continue; }

                            const auto* entry = st.frozenRegistry.findEntry(eid);
                            if (!entry) continue;
                            if (!StreamingDetail::areFootprintCellsActive(st, cfg, entry->footprint)) continue;

                            const auto* b = e.try_get<PhysicsBody>();
                            if (b && !b->id.IsInvalid()) {
                                thawedBodies.push_back(b->id);
                                if (entry->hasSavedVelocity) {
                                    velRestores.push_back({b->id, entry->linearVelocity, entry->angularVelocity});
                                }
                                rt.notifyBodyThawed(eid, b->id);
                            }
                            for (flecs::entity_t cid : entry->frozenConstraints) {
                                constraintsToReenable.push_back(cid);
                            }

                            st.frozenRegistry.erase(eid);
                            e.remove<PhysicsFrozenByTerrain>();
                            e.remove<PhysicsInactive>();
                            e.add<PhysicsActive>();
                        }

                        if (!thawedBodies.empty()) {
                            rt.addBodies(thawedBodies, /*activate=*/true);
                            for (const auto& vr : velRestores) {
                                bi.SetLinearAndAngularVelocity(vr.id, Physics::toJoltVec3(vr.lv), Physics::toJoltVec3(vr.av));
                            }
                        }

                        // Re-enable island constraints ONLY when BOTH endpoints are active in world!
                        std::sort(constraintsToReenable.begin(), constraintsToReenable.end());
                        constraintsToReenable.erase(std::unique(constraintsToReenable.begin(), constraintsToReenable.end()), constraintsToReenable.end());
                        for (flecs::entity_t cid : constraintsToReenable) {
                            if (!w.is_alive(cid)) continue;
                            flecs::entity ce(w, cid);
                            const auto* c  = ce.try_get<PhysicsConstraint>();
                            auto*       ch = ce.try_get_mut<PhysicsConstraintHandle>();
                            if (!c || !ch || !ch->constraint) continue;
                            const bool aReady = (c->bodyA != 0u && w.is_alive(c->bodyA) && !flecs::entity(w, c->bodyA).has<PhysicsFrozenByTerrain>());
                            const bool bReady = (c->bodyB == 0u || (w.is_alive(c->bodyB) && !flecs::entity(w, c->bodyB).has<PhysicsFrozenByTerrain>()));
                            if (aReady && bReady) {
                                ch->constraint->SetEnabled(true);
                            }
                        }
                    }
                });

            world.system("Lynn::Physics::UpdateStreamingStats")
                .kind(pQueries)
                .immediate()
                .run([](flecs::iter& it) {
                    while (it.next()) {}
                    flecs::world w = it.world();
                    const auto& st = *w.ensure<Physics::PhysicsStreamingStateRef>().state;
                    auto& stats    = w.ensure<PhysicsStats>();
                    stats.activeTerrainChunks = static_cast<uint32_t>(st.activeCellKeys.size());
                    stats.frozenEntities      = static_cast<uint32_t>(st.frozenRegistry.count());
                });
        }
    };

} // namespace Lynn::Module
