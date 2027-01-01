#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "Channel.hpp"
#include "TripleBuffer.hpp"
#include "InputChannel.hpp"
#include "AnimationLibrary.hpp"
#include "flecs.h"

namespace Lynn {

    enum class RenderMode : uint8_t {
        Game = 0,
        Loading = 1
    };

    inline std::atomic<RenderMode>& GetRenderMode() {
        static std::atomic<RenderMode> mode{RenderMode::Game};
        return mode;
    }

    namespace Core {

        enum class WorldRole : uint8_t {
            Game = 0,
            Loading = 1
        };

        // Pre-allocated lock-free snapshot slot for parallel multi-threaded ECS pose evaluation!
        struct SkeletonPoseSnapshot {
            std::vector<EcsRequest::UpdateSkeletonPose> headers;
            std::vector<NodePose>                       poses;
            std::atomic<uint32_t>                       headerCursor{0u};
            std::atomic<uint32_t>                       poseCursor{0u};
            uint32_t                                    headerCount{0u};
            uint32_t                                    poseCount{0u};

            SkeletonPoseSnapshot()
                : headers(MAX_SKELETONS),
                  poses(MAX_SKELETON_POSES_PER_FRAME) {}

            SkeletonPoseSnapshot(const SkeletonPoseSnapshot&) = delete;
            SkeletonPoseSnapshot& operator=(const SkeletonPoseSnapshot&) = delete;
        };

        class WorldActionQueue {
        public:
            void push(std::function<void(flecs::world&)> fn) {
                if (!fn) return;
                std::lock_guard<std::mutex> lock(mutex_);
                actions_.push_back(std::move(fn));
            }

            bool empty() const {
                std::lock_guard<std::mutex> lock(mutex_);
                return actions_.empty();
            }

            size_t drainAndRun(flecs::world& world) {
                std::vector<std::function<void(flecs::world&)>> batch;
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    if (actions_.empty()) return 0u;
                    batch.swap(actions_);
                }
                for (auto& fn : batch) {
                    if (fn) fn(world);
                }
                return batch.size();
            }

        private:
            mutable std::mutex mutex_;
            std::vector<std::function<void(flecs::world&)>> actions_;
        };

        struct WorldRenderBridge {
            WorldRole role{WorldRole::Game};
            Channel channel{};
            TripleBuffer<std::vector<EcsRequest::UpdateTransform>> transformTripleBuffer{};
            TripleBuffer<std::vector<EcsRequest::UpdateMeshTransform>> meshTransformTripleBuffer{};
            TripleBuffer<SkeletonPoseSnapshot> skeletonPoseTripleBuffer{};
            AnimationLibrary animationLibrary{};
            InputChannel inputChannel{};
            WorldActionQueue worldActions{};

            explicit WorldRenderBridge(WorldRole r = WorldRole::Game) : role(r) {}
            WorldRenderBridge(const WorldRenderBridge&) = delete;
            WorldRenderBridge& operator=(const WorldRenderBridge&) = delete;
        };

        struct WorldBridgeRef {
            WorldRenderBridge* bridge{nullptr};
        };

        inline thread_local WorldRenderBridge* gThreadBridge{nullptr};

        inline WorldRenderBridge& GetDefaultBridge() {
            static WorldRenderBridge defaultBridge(WorldRole::Game);
            return defaultBridge;
        }

        struct InputRoutingState {
            std::atomic<WorldRenderBridge*> activeBridge{nullptr};
            std::atomic<WorldRenderBridge*> gameBridge{nullptr};
            std::atomic<WorldRenderBridge*> loadingBridge{nullptr};
        };

        inline InputRoutingState& GetInputRoutingState() {
            static InputRoutingState state;
            return state;
        }

        inline void SetThreadActiveBridge(WorldRenderBridge* bridge) {
            gThreadBridge           = bridge;
            gThreadChannel          = bridge ? &bridge->channel : nullptr;
            gThreadInputChannel     = bridge ? &bridge->inputChannel : nullptr;
            gThreadAnimationLibrary = bridge ? &bridge->animationLibrary : nullptr;
        }

        inline void SetActiveInputBridge(WorldRenderBridge* active) {
            auto& st = GetInputRoutingState();
            st.activeBridge.store(active, std::memory_order_release);
        }

        inline void SetInputRoutingBridges(WorldRenderBridge* game, WorldRenderBridge* loading = nullptr) {
            auto& st = GetInputRoutingState();
            st.gameBridge.store(game, std::memory_order_release);
            st.loadingBridge.store(loading, std::memory_order_release);
            st.activeBridge.store(game, std::memory_order_release);
            gDefaultChannel.store(game ? &game->channel : nullptr, std::memory_order_release);
            gDefaultInputChannel.store(game ? &game->inputChannel : nullptr, std::memory_order_release);
            gDefaultAnimationLibrary.store(game ? &game->animationLibrary : nullptr, std::memory_order_release);
        }

        inline InputChannel& GetActiveInputChannel() {
            const auto& st = GetInputRoutingState();
            if (WorldRenderBridge* explicitActive = st.activeBridge.load(std::memory_order_acquire)) {
                return explicitActive->inputChannel;
            }
            const RenderMode mode = GetRenderMode().load(std::memory_order_acquire);
            WorldRenderBridge* target = (mode == RenderMode::Loading)
                ? st.loadingBridge.load(std::memory_order_acquire)
                : st.gameBridge.load(std::memory_order_acquire);
            if (!target) target = st.gameBridge.load(std::memory_order_acquire);
            return target ? target->inputChannel : GetDefaultBridge().inputChannel;
        }

        inline void AttachWorldBridge(flecs::world& world, WorldRenderBridge& bridge) {
            world.set<WorldBridgeRef>({&bridge});
        }

        inline WorldRenderBridge& GetBridge(const flecs::world& world) {
            if (const auto* ref = world.try_get<WorldBridgeRef>(); ref && ref->bridge) {
                return *ref->bridge;
            }
            if (gThreadBridge) return *gThreadBridge;
            return GetDefaultBridge();
        }

        inline AnimationLibrary& GetAnimationLibrary(const flecs::world& world) {
            return GetBridge(world).animationLibrary;
        }

        inline InputChannel& GetInputChannel(const flecs::world& world) {
            return GetBridge(world).inputChannel;
        }

    } // namespace Core

    inline Channel& GetChannel(const flecs::world& world) {
        return Core::GetBridge(world).channel;
    }

    inline void DeferWorldAction(const flecs::world& world, std::function<void(flecs::world&)> fn) {
        Core::GetBridge(world).worldActions.push(std::move(fn));
    }

} // namespace Lynn
