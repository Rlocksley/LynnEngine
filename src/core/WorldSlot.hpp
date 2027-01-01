#pragma once

#include "Global.hpp"
#include "RenderSceneConfig.hpp"
#include "WorldRenderBridge.hpp"
#include "TransitionState.hpp"
#include "flecs.h"

namespace Lynn::Core {

    struct WorldSlotConfig {
        std::string       name{"Game"};
        RenderSceneConfig sceneConfig{RenderSceneConfig::GameDefault()};
        double            targetEcsHz{240.0};
        bool              parkWhenInactive{false};
        WorldRole         role{WorldRole::Game};
    };

    // Self-contained ECS world + bridge + thread state for one slot in the extensible N-World runtime.
    // Default slots: [0] = Game, [1] = Loading (optional/created on demand), [2+] = Menu / Cutscene / Preload.
    struct WorldSlot {
        WorldSlotId                        id{WORLD_SLOT_INVALID};
        std::string                        name{"Game"};
        std::unique_ptr<WorldRenderBridge> bridge;
        flecs::world                       ecsWorld;
        double                             targetEcsHz{240.0};
        bool                               parkWhenInactive{false};
        std::thread                        ecsThread;

        WorldSlot(WorldSlotId slotId, const WorldSlotConfig& cfg)
            : id(slotId),
              name(cfg.name),
              bridge(std::make_unique<WorldRenderBridge>(cfg.role)),
              targetEcsHz(std::max(1.0, cfg.targetEcsHz)),
              parkWhenInactive(cfg.parkWhenInactive) {
            AttachWorldBridge(ecsWorld, *bridge);
        }

        ~WorldSlot() {
            if (ecsThread.joinable()) {
                ecsThread.join();
            }
            // Destroy ECS world while bridge is still alive so OnRemove observers enqueue cleanly
            ecsWorld = flecs::world();
        }

        WorldSlot(const WorldSlot&) = delete;
        WorldSlot& operator=(const WorldSlot&) = delete;
    };

} // namespace Lynn::Core
