#pragma once

#include "Global.hpp"
#include "WorldRenderBridge.hpp"
#include "TransitionState.hpp"
#include "LoadingProgress.hpp"
#include "Exit.hpp"

namespace Lynn {

    struct LevelTransitionOptions {
        // When true, automatically switches to targetSlot once GPU uploads & LoadingBarrier finish
        // (and minDisplaySeconds has elapsed). When false, the Loading World calls FinishLevelTransition().
        bool autoSwitchToGame{true};
        // Optional minimum display time for smooth visual pacing in the 3D RT Loading World.
        float minDisplaySeconds{0.0f};
        // Target world slot to switch to when ready (default: WORLD_SLOT_GAME).
        Core::WorldSlotId targetSlot{Core::WORLD_SLOT_GAME};
        // Loading world slot to show during the transition (default: WORLD_SLOT_LOADING).
        Core::WorldSlotId loadingSlot{Core::WORLD_SLOT_LOADING};
    };

    // Enqueues an out-of-ECS action on `world` and wakes parked world slots (e.g., Loading World).
    inline void DeferWorldActionAndWake(const flecs::world& world, std::function<void(flecs::world&)> fn) {
        Core::GetBridge(world).worldActions.push(std::move(fn));
        Core::GetTransitionState().notifyAllSlots();
    }

    // Runs 2 priming progress(0.0f) ticks on targetWorld so Transform/Mesh/Skeleton/Light observers
    // flush initial Create* requests and TripleBuffer snapshots, then sends a FIFO LoadingBarrier
    // so the Background Render Worker signals GPU readiness once all uploads & CLAS/PTLAS builds finish.
    inline void SignalLevelLoadReady(flecs::world& targetWorld, const LevelTransitionOptions& opts = {}) {
        auto& bridge = Core::GetBridge(targetWorld);
        auto& ts     = Core::GetTransitionState();

        // Prime 2 ticks with dt = 0 so hierarchical transforms, observers, and Create* batches flush cleanly.
        targetWorld.progress(0.0f);
        targetWorld.progress(0.0f);

        const uint64_t token = ts.allocateBarrierToken();
        ts.autoSwitchToGame.store(opts.autoSwitchToGame, std::memory_order_release);
        ts.autoSwitchTargetSlot.store(opts.targetSlot, std::memory_order_release);
        ts.pendingGameBarrierToken.store(token, std::memory_order_release);

        bridge.channel.send(EcsRequest::LoadingBarrier{token});
        bridge.channel.transfer();
    }

    // Initiates a full AAA Dual-World (or Multi-World) level transition from any ECS system or observer:
    //  1. Switches immediately to the 3D Ray-Traced Loading World (renders next frame at full FPS).
    //  2. On the Game ECS thread (outside progress()), waits for the frame-boundary handoff so
    //     gameScene belongs exclusively to the Background Render Worker.
    //  3. Executes `transitionAction(gameWorld)` (explicit unload/keep/import + StreamingJobPool work).
    //  4. Runs 2 priming ticks + LoadingBarrier handshake -> seamless zero-hitch switch back!
    inline void RequestLevelTransition(flecs::world& gameWorld,
                                       std::function<void(flecs::world&)> transitionAction,
                                       const LevelTransitionOptions& opts = {}) {
        auto& ts = Core::GetTransitionState();
        ts.autoSwitchToGame.store(opts.autoSwitchToGame, std::memory_order_release);
        ts.autoSwitchTargetSlot.store(opts.targetSlot, std::memory_order_release);
        ts.pendingGameBarrierToken.store(0u, std::memory_order_release);
        GetLoadingProgress().reset("Loading...");

        if (opts.minDisplaySeconds > 0.0f) {
            const auto deadline = std::chrono::steady_clock::now() +
                std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                    std::chrono::duration<double>(opts.minDisplaySeconds));
            ts.minSwitchTimeNs.store(
                std::chrono::duration_cast<std::chrono::nanoseconds>(deadline.time_since_epoch()).count(),
                std::memory_order_release);
        } else {
            ts.minSwitchTimeNs.store(0, std::memory_order_release);
        }

        // Flip immediately to Loading WorldSlot & wake the Loading ECS thread
        ts.requestedSlot.store(opts.loadingSlot, std::memory_order_release);
        GetRenderMode().store(RenderMode::Loading, std::memory_order_release);
        ts.notifyAllSlots();

        DeferWorldActionAndWake(gameWorld, [fn = std::move(transitionAction), opts](flecs::world& w) {
            auto& state = Core::GetTransitionState();
            while (Core::isRunning.load(std::memory_order_relaxed) &&
                   state.activeSlot.load(std::memory_order_acquire) != opts.loadingSlot) {
                std::this_thread::yield();
            }
            if (!Core::isRunning.load(std::memory_order_relaxed)) return;

            if (fn) {
                fn(w);
            }
            SignalLevelLoadReady(w, opts);
        });
    }

    // Switches directly to any registered WorldSlot (e.g. Game, Loading, Menu, Cutscene) at next frame boundary.
    inline void RequestActiveWorldSlot(Core::WorldSlotId slotId) {
        auto& ts = Core::GetTransitionState();
        ts.requestedSlot.store(slotId, std::memory_order_release);
        GetRenderMode().store(
            slotId == Core::WORLD_SLOT_LOADING ? RenderMode::Loading : RenderMode::Game,
            std::memory_order_release);
        ts.notifyAllSlots();
    }

    inline bool IsLevelLoadReady() {
        return Core::GetTransitionState().isGameReady();
    }

    inline void FinishLevelTransition(Core::WorldSlotId targetSlot = Core::WORLD_SLOT_GAME) {
        auto& ts = Core::GetTransitionState();
        ts.pendingGameBarrierToken.store(0u, std::memory_order_release);
        ts.requestedSlot.store(targetSlot, std::memory_order_release);
        GetRenderMode().store(
            targetSlot == Core::WORLD_SLOT_LOADING ? RenderMode::Loading : RenderMode::Game,
            std::memory_order_release);
        ts.notifyAllSlots();
    }

} // namespace Lynn
