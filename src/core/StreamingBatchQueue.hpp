#pragma once

#include "Global.hpp"
#include "flecs.h"

namespace Lynn {

    namespace Component {

        // World-scoped per-tick CPU budget for Tier 3 frame-budgeted on-the-fly streaming ops
        // (prevents ECS / GPU frame spikes when spawning or destroying thousands of entities).
        struct StreamingBatchBudget {
            uint32_t maxOpsPerTick{512u};
            float    maxBudgetMs{1.5f};
            uint64_t totalExecutedOps{0u};
            uint32_t lastTickOps{0u};
            float    lastTickMs{0.0f};
        };

    } // namespace Component

    namespace Core {

        // World-scoped priority queue of incremental ECS spawn/destroy/stream mutations.
        struct StreamingBatchQueue {
            struct Op {
                uint8_t priority{1u}; // 0 = high (destroy/near), 1 = normal (spawn), 2 = low (prefetch)
                std::function<void(flecs::world&)> fn;
            };

            void enqueue(std::function<void(flecs::world&)> fn, uint8_t priority = 1u) {
                if (!fn) return;
                const uint8_t p = std::min<uint8_t>(priority, 2u);
                queues_[p].push_back(std::move(fn));
            }

            void enqueueDestroy(flecs::entity e, uint8_t priority = 0u) {
                const flecs::entity_t id = e.id();
                enqueue([id](flecs::world& w) {
                    flecs::entity ent(w, id);
                    if (ent.is_alive()) ent.destruct();
                }, priority);
            }

            size_t pendingCount() const {
                return queues_[0].size() + queues_[1].size() + queues_[2].size();
            }

            void clear() {
                for (auto& q : queues_) q.clear();
            }

            uint32_t drainBudgeted(flecs::world& world, Component::StreamingBatchBudget& budget) {
                using Clock = std::chrono::steady_clock;
                const auto t0 = Clock::now();
                const double maxSec = static_cast<double>(std::max(0.1f, budget.maxBudgetMs)) * 0.001;

                uint32_t executed = 0u;
                while (executed < budget.maxOpsPerTick) {
                    std::function<void(flecs::world&)> fn;
                    for (auto& q : queues_) {
                        if (!q.empty()) {
                            fn = std::move(q.front());
                            q.pop_front();
                            break;
                        }
                    }
                    if (!fn) break;

                    fn(world);
                    ++executed;

                    if ((executed & 15u) == 0u) {
                        const double elapsed = std::chrono::duration<double>(Clock::now() - t0).count();
                        if (elapsed >= maxSec) break;
                    }
                }

                budget.lastTickOps = executed;
                budget.lastTickMs  = std::chrono::duration<float, std::milli>(Clock::now() - t0).count();
                budget.totalExecutedOps += executed;
                return executed;
            }

        private:
            std::array<std::deque<std::function<void(flecs::world&)>>, 3u> queues_;
        };

    } // namespace Core

    inline Core::StreamingBatchQueue& GetStreamingBatchQueue(flecs::world& world) {
        return world.ensure<Core::StreamingBatchQueue>();
    }

    namespace Module {

        struct StreamingBatch {
            explicit StreamingBatch(flecs::world& world) {
                world.component<Component::StreamingBatchBudget>();
                world.component<Core::StreamingBatchQueue>();
                world.ensure<Component::StreamingBatchBudget>();
                world.ensure<Core::StreamingBatchQueue>();

                world.system("Lynn::StreamingBatch::Drain")
                    .kind(flecs::PreUpdate)
                    .immediate()
                    .run([](flecs::iter& it) {
                        while (it.next()) {}
                        flecs::world w = it.world();
                        auto& q      = w.ensure<Core::StreamingBatchQueue>();
                        auto& budget = w.ensure<Component::StreamingBatchBudget>();
                        if (q.pendingCount() > 0u) {
                            q.drainBudgeted(w, budget);
                        } else {
                            budget.lastTickOps = 0u;
                            budget.lastTickMs  = 0.0f;
                        }
                    });
            }
        };

    } // namespace Module

} // namespace Lynn
