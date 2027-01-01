#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "StreamingBatchQueue.hpp"
#include "component/Transform.hpp"
#include "component/StreamVisibilityTypes.hpp"
#include "component/FlyingCamera.hpp"
#include "flecs.h"

namespace Lynn {

    namespace Component {

        enum class CellStreamState : uint8_t {
            Unloaded    = 0,
            HlodOnly    = 1,
            Prefetching = 2,
            Active      = 3
        };

        enum class PhysicsCellState : uint8_t {
            Unloaded   = 0,
            Preloading = 1,
            Active     = 2
        };

        // Attach to Camera, Player, or Teleport Pre-Warm Anchors to drive Tier 2 Spatial Cell
        // Streaming (and Unified Physics Cell Streaming). Supports multiple simultaneous foci!
        struct StreamingFocus {
            float     velocityLookaheadSec{0.75f};
            float     maxLookaheadDist{48.0f};
            float     priorityWeight{1.0f};
            glm::vec3 lastPosition{0.0f};
            glm::vec3 estimatedVelocity{0.0f};
            bool      initialized{false};
        };

        // World-scoped configuration with independent Render/HLOD vs Physics hysteresis rings.
        struct WorldStreamingConfig {
            float     cellSize{64.0f};
            glm::vec2 gridOriginXZ{0.0f, 0.0f};

            // Independent Rendering / HLOD hysteresis rings
            float     hlodLoadRadius{520.0f};
            float     hlodUnloadRadius{600.0f};
            float     renderPrefetchRadius{280.0f};
            float     renderLoadRadius{220.0f};
            float     renderUnloadRadius{265.0f};

            // Independent Physics hysteresis rings (consumed by PhysicsStreamingModule when imported)
            float     physicsPreloadRadius{175.0f};
            float     physicsLoadRadius{135.0f};
            float     physicsUnloadRadius{170.0f};

            // Evaluation cadence & per-tick streaming budgets
            float     updateIntervalSec{0.04f};
            uint32_t  maxRenderCellLoadsPerTick{4u};
            uint32_t  maxRenderCellUnloadsPerTick{4u};
            uint32_t  maxPhysicsCellLoadsPerTick{4u};
            uint32_t  maxPhysicsCellUnloadsPerTick{4u};
            bool      enableHlod{true};
            bool      useWarmHideForStaticCells{false}; // If true, hides cellRoot via MeshHidden instead of destroying
        };

        struct SpatialCell {
            glm::ivec2       coord{0, 0};
            glm::vec3        boundsMin{0.0f};
            glm::vec3        boundsMax{0.0f};
            uint32_t         ptlasPartition{0u};
            CellStreamState  renderState{CellStreamState::Unloaded};
            PhysicsCellState physicsState{PhysicsCellState::Unloaded};
            flecs::entity    contentRoot{};
            flecs::entity    hlodEntity{};
            bool             contentSpawned{false};

            std::function<void(flecs::world&, flecs::entity cellRoot, const glm::ivec2& coord, uint32_t ptlasPartition)> onLoadRender;
            std::function<void(flecs::world&, flecs::entity cellRoot, const glm::ivec2& coord)> onUnloadRender;
            std::function<void(flecs::world&, const glm::ivec2& coord)> onPrefetchRender;
        };

        struct CellMember {
            glm::ivec2 coord{0, 0};
        };

        struct WorldStreamingStats {
            uint32_t totalCells{0u};
            uint32_t renderActiveCells{0u};
            uint32_t renderHlodCells{0u};
            uint32_t renderPrefetchingCells{0u};
            uint32_t physicsActiveCells{0u};
            uint32_t physicsPreloadingCells{0u};
            uint64_t totalRenderLoads{0u};
            uint64_t totalRenderUnloads{0u};
            uint64_t totalPhysicsLoads{0u};
            uint64_t totalPhysicsUnloads{0u};
        };

    } // namespace Component

    namespace Core {

        // Decoupled observer interface allowing PhysicsStreamingModule (or Audio/AI/Nav)
        // to subscribe to SpatialCell physics-ring transitions with zero circular dependencies!
        struct IPhysicsCellStreamListener {
            virtual ~IPhysicsCellStreamListener() = default;
            virtual void onPhysicsCellStateChanged(
                flecs::world& world,
                const glm::ivec2& coord,
                Component::PhysicsCellState prevState,
                Component::PhysicsCellState nextState) = 0;
        };

        struct WorldStreamingRegistry {
            std::unordered_map<int64_t, flecs::entity_t> cells;
            std::vector<IPhysicsCellStreamListener*>     physicsListeners;
            float                                        accumulatorSec{0.0f};

            static int64_t key(glm::ivec2 c) noexcept {
                return (static_cast<int64_t>(c.x) << 32) ^ static_cast<int64_t>(static_cast<uint32_t>(c.y));
            }

            void addPhysicsListener(IPhysicsCellStreamListener* listener) {
                if (!listener) return;
                if (std::find(physicsListeners.begin(), physicsListeners.end(), listener) == physicsListeners.end()) {
                    physicsListeners.push_back(listener);
                }
            }

            void removePhysicsListener(IPhysicsCellStreamListener* listener) {
                physicsListeners.erase(
                    std::remove(physicsListeners.begin(), physicsListeners.end(), listener),
                    physicsListeners.end());
            }

            flecs::entity findCell(const flecs::world& world, glm::ivec2 coord) const {
                auto it = cells.find(key(coord));
                if (it == cells.end()) return flecs::entity();
                flecs::entity e(world, it->second);
                return e.is_alive() ? e : flecs::entity();
            }

            void pruneDead(const flecs::world& world) {
                for (auto it = cells.begin(); it != cells.end(); ) {
                    if (!world.is_alive(it->second)) it = cells.erase(it);
                    else ++it;
                }
            }
        };

    } // namespace Core

    namespace Streaming {

        inline float distanceToCellXZ(const glm::vec3& pt, const glm::vec3& bMin, const glm::vec3& bMax) noexcept {
            const float dx = std::max({bMin.x - pt.x, 0.0f, pt.x - bMax.x});
            const float dz = std::max({bMin.z - pt.z, 0.0f, pt.z - bMax.z});
            return std::sqrt(dx * dx + dz * dz);
        }

        inline void setEntityHierarchyHidden(flecs::entity root, bool hidden) {
            if (!root.is_valid() || !root.is_alive()) return;
            if (hidden) {
                if (!root.has<Component::MeshHidden>()) root.add<Component::MeshHidden>();
            } else {
                if (root.has<Component::MeshHidden>()) root.remove<Component::MeshHidden>();
            }
            root.children([hidden](flecs::entity child) {
                if (hidden) {
                    if (!child.has<Component::MeshHidden>()) child.add<Component::MeshHidden>();
                } else {
                    if (child.has<Component::MeshHidden>()) child.remove<Component::MeshHidden>();
                }
            });
        }

        // Registers a SpatialCell into the world's WorldStreamingRegistry with deterministic
        // 16x16 torus PTLAS spatial partition assignment!
        inline flecs::entity registerSpatialCell(
            flecs::world& world,
            glm::ivec2 coord,
            float minY,
            float maxY,
            std::function<void(flecs::world&, flecs::entity cellRoot, const glm::ivec2&, uint32_t)> onLoadRender,
            std::function<void(flecs::world&, flecs::entity cellRoot, const glm::ivec2&)> onUnloadRender = {},
            flecs::entity hlodEntity = {},
            std::function<void(flecs::world&, const glm::ivec2&)> onPrefetchRender = {}) {
            const auto& cfg = world.ensure<Component::WorldStreamingConfig>();
            auto& reg       = world.ensure<Core::WorldStreamingRegistry>();

            const float s = std::max(1.0f, cfg.cellSize);
            const glm::vec3 bMin(cfg.gridOriginXZ.x + static_cast<float>(coord.x) * s, minY,
                                 cfg.gridOriginXZ.y + static_cast<float>(coord.y) * s);
            const glm::vec3 bMax(bMin.x + s, maxY, bMin.z + s);
            const uint32_t ptlasPart = Core::hashSpatialCellToPtlasPartition(coord.x, coord.y);

            const std::string cellName = "SpatialCell_" + std::to_string(coord.x) + "_" + std::to_string(coord.y);
            flecs::entity cellEnt = world.entity(cellName.c_str());

            Component::SpatialCell cell{};
            cell.coord            = coord;
            cell.boundsMin        = bMin;
            cell.boundsMax        = bMax;
            cell.ptlasPartition   = ptlasPart;
            cell.renderState      = Component::CellStreamState::Unloaded;
            cell.physicsState     = Component::PhysicsCellState::Unloaded;
            cell.hlodEntity       = hlodEntity;
            cell.onLoadRender     = std::move(onLoadRender);
            cell.onUnloadRender   = std::move(onUnloadRender);
            cell.onPrefetchRender = std::move(onPrefetchRender);

            if (hlodEntity.is_valid() && hlodEntity.is_alive()) {
                hlodEntity.set<Component::SpatialPartitionHint>(
                    Component::SpatialPartitionHint::fromCell(coord.x, coord.y, /*hlod=*/true));
                setEntityHierarchyHidden(hlodEntity, true);
            }

            cellEnt.set<Component::SpatialCell>(std::move(cell));
            reg.cells[Core::WorldStreamingRegistry::key(coord)] = cellEnt.id();
            return cellEnt;
        }

    } // namespace Streaming

    namespace Module {

        struct WorldStreaming {
            explicit WorldStreaming(flecs::world& world) {
                world.component<Component::StreamingFocus>();
                world.component<Component::WorldStreamingConfig>();
                world.component<Component::SpatialCell>();
                world.component<Component::CellMember>();
                world.component<Component::WorldStreamingStats>();
                world.component<Core::WorldStreamingRegistry>();

                world.ensure<Component::WorldStreamingConfig>();
                world.ensure<Component::WorldStreamingStats>();
                world.ensure<Core::WorldStreamingRegistry>();

                world.system("Lynn::WorldStreaming::Evaluate")
                    .kind(flecs::PreUpdate)
                    .immediate()
                    .run([](flecs::iter& it) {
                        const float dt = std::max(it.delta_time(), 0.0f);
                        while (it.next()) {}

                        flecs::world w = it.world();
                        auto& cfg   = w.ensure<Component::WorldStreamingConfig>();
                        auto& reg   = w.ensure<Core::WorldStreamingRegistry>();
                        auto& stats = w.ensure<Component::WorldStreamingStats>();

                        reg.accumulatorSec += dt;
                        if (cfg.updateIntervalSec > 0.0f && reg.accumulatorSec < cfg.updateIntervalSec) {
                            return;
                        }
                        const float evalDt = std::max(reg.accumulatorSec, 0.0001f);
                        reg.accumulatorSec = 0.0f;

                        // 1. Collect all StreamingFocus positions + velocity-predicted lookahead positions
                        struct FocusSample {
                            glm::vec3 pos;
                            glm::vec3 predicted;
                            float     weight;
                        };
                        std::vector<FocusSample> foci;
                        w.each([&](flecs::entity e, Component::StreamingFocus& f) {
                            glm::vec3 p(0.0f);
                            bool hasPos = false;
                            if (const auto* wt = e.try_get<Component::WorldTransform>()) {
                                p = wt->position;
                                hasPos = true;
                            } else if (const auto* t = e.try_get<Component::Transform>()) {
                                p = t->position;
                                hasPos = true;
                            } else if (const auto* cam = e.try_get<Component::FlyingCamera>()) {
                                p = cam->position;
                                hasPos = true;
                            }
                            if (!hasPos) return;

                            if (!f.initialized) {
                                f.lastPosition      = p;
                                f.estimatedVelocity = glm::vec3(0.0f);
                                f.initialized       = true;
                            } else {
                                const glm::vec3 instVel = (p - f.lastPosition) / evalDt;
                                f.estimatedVelocity = glm::mix(f.estimatedVelocity, instVel, 0.35f);
                                f.lastPosition      = p;
                            }
                            glm::vec3 lead = f.estimatedVelocity * std::max(0.0f, f.velocityLookaheadSec);
                            const float leadLen = glm::length(lead);
                            if (leadLen > f.maxLookaheadDist && leadLen > 1e-4f) {
                                lead *= (f.maxLookaheadDist / leadLen);
                            }
                            foci.push_back({p, p + lead, std::max(0.01f, f.priorityWeight)});
                        });

                        if (foci.empty()) return;

                        // 2. Score every registered SpatialCell by minimum distance (min of current & predicted focus)
                        struct CellEval {
                            flecs::entity_t id;
                            float           dist;
                            float           predDist;
                        };
                        std::vector<CellEval> evals;
                        evals.reserve(reg.cells.size());

                        reg.pruneDead(w);
                        for (const auto& [k, entId] : reg.cells) {
                            flecs::entity e(w, entId);
                            const auto* c = e.try_get<Component::SpatialCell>();
                            if (!c) continue;
                            float minD = std::numeric_limits<float>::max();
                            float minPredD = std::numeric_limits<float>::max();
                            for (const auto& f : foci) {
                                minD     = std::min(minD, Streaming::distanceToCellXZ(f.pos, c->boundsMin, c->boundsMax));
                                minPredD = std::min(minPredD, Streaming::distanceToCellXZ(f.predicted, c->boundsMin, c->boundsMax));
                            }
                            evals.push_back({entId, minD, std::min(minD, minPredD)});
                        }

                        // Prioritize closest cells for loading, farthest cells for unloading
                        std::sort(evals.begin(), evals.end(), [](const CellEval& a, const CellEval& b) {
                            return a.predDist < b.predDist;
                        });

                        uint32_t renderLoads = 0u, renderUnloads = 0u;
                        uint32_t physLoads   = 0u, physUnloads   = 0u;

                        // 3A. Activation & Prefetch pass (closest first)
                        for (const auto& ev : evals) {
                            flecs::entity cellEnt(w, ev.id);
                            auto* cell = cellEnt.try_get_mut<Component::SpatialCell>();
                            if (!cell) continue;

                            // ---- Render Tier 2 Transitions (Load / Prefetch / HLOD) ----
                            if (ev.predDist <= cfg.renderLoadRadius) {
                                if (cell->renderState != Component::CellStreamState::Active &&
                                    renderLoads < cfg.maxRenderCellLoadsPerTick) {
                                    if (cfg.useWarmHideForStaticCells && cell->contentSpawned &&
                                        cell->contentRoot.is_valid() && cell->contentRoot.is_alive()) {
                                        Streaming::setEntityHierarchyHidden(cell->contentRoot, false);
                                    } else {
                                        if (!cell->contentRoot.is_valid() || !cell->contentRoot.is_alive()) {
                                            const std::string rootName = "CellContent_" +
                                                std::to_string(cell->coord.x) + "_" + std::to_string(cell->coord.y);
                                            cell->contentRoot = w.entity(rootName.c_str());
                                        }
                                        if (cell->onLoadRender) {
                                            cell->onLoadRender(w, cell->contentRoot, cell->coord, cell->ptlasPartition);
                                        }
                                        cell->contentSpawned = true;
                                    }
                                    if (cell->hlodEntity.is_valid() && cell->hlodEntity.is_alive()) {
                                        Streaming::setEntityHierarchyHidden(cell->hlodEntity, true);
                                    }
                                    cell->renderState = Component::CellStreamState::Active;
                                    ++renderLoads;
                                    ++stats.totalRenderLoads;
                                }
                            } else if (ev.predDist <= cfg.renderPrefetchRadius) {
                                if (cell->renderState == Component::CellStreamState::Unloaded ||
                                    cell->renderState == Component::CellStreamState::HlodOnly) {
                                    if (cell->onPrefetchRender) {
                                        cell->onPrefetchRender(w, cell->coord);
                                    }
                                    if (cfg.enableHlod && cell->hlodEntity.is_valid() && cell->hlodEntity.is_alive()) {
                                        Streaming::setEntityHierarchyHidden(cell->hlodEntity, false);
                                    }
                                    cell->renderState = Component::CellStreamState::Prefetching;
                                }
                            } else if (cfg.enableHlod && ev.predDist <= cfg.hlodLoadRadius) {
                                if (cell->renderState == Component::CellStreamState::Unloaded) {
                                    if (cell->hlodEntity.is_valid() && cell->hlodEntity.is_alive()) {
                                        Streaming::setEntityHierarchyHidden(cell->hlodEntity, false);
                                    }
                                    cell->renderState = Component::CellStreamState::HlodOnly;
                                }
                            }

                            // ---- Physics Ring Transitions (Preload / Active) ----
                            const auto prevPhys = cell->physicsState;
                            auto nextPhys = prevPhys;
                            if (ev.predDist <= cfg.physicsLoadRadius) {
                                if (prevPhys != Component::PhysicsCellState::Active &&
                                    physLoads < cfg.maxPhysicsCellLoadsPerTick) {
                                    nextPhys = Component::PhysicsCellState::Active;
                                    ++physLoads;
                                    ++stats.totalPhysicsLoads;
                                }
                            } else if (ev.predDist <= cfg.physicsPreloadRadius) {
                                if (prevPhys == Component::PhysicsCellState::Unloaded) {
                                    nextPhys = Component::PhysicsCellState::Preloading;
                                }
                            }
                            if (nextPhys != prevPhys) {
                                cell->physicsState = nextPhys;
                                for (auto* listener : reg.physicsListeners) {
                                    listener->onPhysicsCellStateChanged(w, cell->coord, prevPhys, nextPhys);
                                }
                            }
                        }

                        // 3B. Unload pass (farthest first with hysteresis!)
                        for (auto itRev = evals.rbegin(); itRev != evals.rend(); ++itRev) {
                            flecs::entity cellEnt(w, itRev->id);
                            auto* cell = cellEnt.try_get_mut<Component::SpatialCell>();
                            if (!cell) continue;

                            if (cell->renderState == Component::CellStreamState::Active &&
                                itRev->predDist > cfg.renderUnloadRadius &&
                                renderUnloads < cfg.maxRenderCellUnloadsPerTick) {
                                if (cfg.useWarmHideForStaticCells &&
                                    cell->contentRoot.is_valid() && cell->contentRoot.is_alive()) {
                                    Streaming::setEntityHierarchyHidden(cell->contentRoot, true);
                                } else {
                                    if (cell->onUnloadRender && cell->contentRoot.is_valid()) {
                                        cell->onUnloadRender(w, cell->contentRoot, cell->coord);
                                    }
                                    if (cell->contentRoot.is_valid() && cell->contentRoot.is_alive()) {
                                        cell->contentRoot.destruct();
                                    }
                                    cell->contentRoot = flecs::entity();
                                    cell->contentSpawned = false;
                                }

                                if (cfg.enableHlod && itRev->dist <= cfg.hlodUnloadRadius &&
                                    cell->hlodEntity.is_valid() && cell->hlodEntity.is_alive()) {
                                    Streaming::setEntityHierarchyHidden(cell->hlodEntity, false);
                                    cell->renderState = Component::CellStreamState::HlodOnly;
                                } else {
                                    cell->renderState = Component::CellStreamState::Unloaded;
                                }
                                ++renderUnloads;
                                ++stats.totalRenderUnloads;
                            } else if ((cell->renderState == Component::CellStreamState::HlodOnly ||
                                        cell->renderState == Component::CellStreamState::Prefetching) &&
                                       itRev->predDist > cfg.hlodUnloadRadius) {
                                if (cell->hlodEntity.is_valid() && cell->hlodEntity.is_alive()) {
                                    Streaming::setEntityHierarchyHidden(cell->hlodEntity, true);
                                }
                                cell->renderState = Component::CellStreamState::Unloaded;
                            }

                            if (cell->physicsState != Component::PhysicsCellState::Unloaded &&
                                itRev->predDist > cfg.physicsUnloadRadius &&
                                physUnloads < cfg.maxPhysicsCellUnloadsPerTick) {
                                const auto prevPhys = cell->physicsState;
                                cell->physicsState = Component::PhysicsCellState::Unloaded;
                                ++physUnloads;
                                ++stats.totalPhysicsUnloads;
                                for (auto* listener : reg.physicsListeners) {
                                    listener->onPhysicsCellStateChanged(w, cell->coord, prevPhys, Component::PhysicsCellState::Unloaded);
                                }
                            }
                        }

                        // 4. Refresh live stats
                        stats.totalCells             = static_cast<uint32_t>(evals.size());
                        stats.renderActiveCells      = 0u;
                        stats.renderHlodCells        = 0u;
                        stats.renderPrefetchingCells = 0u;
                        stats.physicsActiveCells     = 0u;
                        stats.physicsPreloadingCells = 0u;
                        for (const auto& ev : evals) {
                            flecs::entity cellEnt(w, ev.id);
                            const auto* cell = cellEnt.try_get<Component::SpatialCell>();
                            if (!cell) continue;
                            if (cell->renderState == Component::CellStreamState::Active) ++stats.renderActiveCells;
                            else if (cell->renderState == Component::CellStreamState::HlodOnly) ++stats.renderHlodCells;
                            else if (cell->renderState == Component::CellStreamState::Prefetching) ++stats.renderPrefetchingCells;
                            if (cell->physicsState == Component::PhysicsCellState::Active) ++stats.physicsActiveCells;
                            else if (cell->physicsState == Component::PhysicsCellState::Preloading) ++stats.physicsPreloadingCells;
                        }
                    });
            }
        };

    } // namespace Module

} // namespace Lynn
