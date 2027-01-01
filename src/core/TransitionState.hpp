#pragma once

#include "Global.hpp"
#include "WorldRenderBridge.hpp"

namespace Lynn::Core {

    using WorldSlotId = uint32_t;
    constexpr WorldSlotId WORLD_SLOT_GAME    = 0u;
    constexpr WorldSlotId WORLD_SLOT_LOADING = 1u;
    constexpr WorldSlotId WORLD_SLOT_INVALID = 0xFFFFFFFFu;

    // Shared synchronization & mode-handoff state across Active Render Thread,
    // Background Render/Streaming Worker, and N WorldSlot ECS threads.
    struct TransitionState {
        std::atomic<WorldSlotId> activeSlot{WORLD_SLOT_GAME};
        std::atomic<WorldSlotId> requestedSlot{WORLD_SLOT_GAME};
        std::atomic<WorldSlotId> autoSwitchTargetSlot{WORLD_SLOT_GAME};

        std::atomic<RenderMode>  activeRenderMode{RenderMode::Game};

        std::atomic<uint64_t>    nextBarrierToken{1u};
        std::atomic<uint64_t>    pendingGameBarrierToken{0u};
        std::atomic<uint64_t>    completedGameBarrierToken{0u};
        std::atomic<bool>        autoSwitchToGame{true};
        std::atomic<int64_t>     minSwitchTimeNs{0};
        std::atomic<uint64_t>    completedTransitions{0u};

        // Wake CV for parked ECS threads (e.g. Loading World sleeping at 0% CPU during gameplay)
        std::mutex               slotWakeMutex;
        std::condition_variable  slotWakeCv;

        uint64_t allocateBarrierToken() {
            return nextBarrierToken.fetch_add(1u, std::memory_order_acq_rel);
        }

        void notifyAllSlots() {
            slotWakeCv.notify_all();
        }

        void notifyLoadingEcs() {
            slotWakeCv.notify_all();
        }

        bool isGameReady() const {
            const uint64_t pending = pendingGameBarrierToken.load(std::memory_order_acquire);
            if (pending == 0u) return true;
            return completedGameBarrierToken.load(std::memory_order_acquire) >= pending;
        }

        bool isMinDisplayTimeElapsed() const {
            const int64_t deadlineNs = minSwitchTimeNs.load(std::memory_order_acquire);
            if (deadlineNs <= 0) return true;
            const int64_t nowNs = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            return nowNs >= deadlineNs;
        }

        void reset() {
            activeSlot.store(WORLD_SLOT_GAME, std::memory_order_release);
            requestedSlot.store(WORLD_SLOT_GAME, std::memory_order_release);
            autoSwitchTargetSlot.store(WORLD_SLOT_GAME, std::memory_order_release);
            activeRenderMode.store(RenderMode::Game, std::memory_order_release);
            pendingGameBarrierToken.store(0u, std::memory_order_release);
            completedGameBarrierToken.store(0u, std::memory_order_release);
            autoSwitchToGame.store(true, std::memory_order_release);
            minSwitchTimeNs.store(0, std::memory_order_release);
            GetRenderMode().store(RenderMode::Game, std::memory_order_release);
        }
    };

    inline TransitionState& GetTransitionState() {
        static TransitionState state{};
        return state;
    }

} // namespace Lynn::Core
