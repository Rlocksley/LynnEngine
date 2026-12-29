#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "Core.hpp"
#include "Command.hpp"
#include "RenderScene.hpp"
#include "FramerateMonitor.hpp"
#include "Exit.hpp"

namespace Lynn::Core {

    class Renderer {
    public:
        Renderer(const RenderSceneConfig& sceneConfig, WorldRenderBridge& gameBridge);
        ~Renderer();

        Renderer(const Renderer&) = delete;
        Renderer& operator=(const Renderer&) = delete;

        // Runs the Vulkan render loop on the main thread until window close, isRunning == false,
        // or maxFrames > 0 is reached.
        void run(uint64_t maxFrames = 0u);

        void setFpsPrintEnabled(bool enabled) { framerateMonitor_.setPrintEnabled(enabled); }
        FramerateMonitor& getFramerateMonitor() { return framerateMonitor_; }
        RenderScene& getGameScene() { return *gameScene_; }
        uint64_t getTotalFramesRendered() const { return totalFramesRendered_; }

    private:
        void handleResize();

        std::array<std::unique_ptr<Command>, MAX_FRAMES_IN_FLIGHT> commands_;
        VkSemaphore frameTimelineSem_{VK_NULL_HANDLE};
        uint64_t    frameTimelineValue_{0u};
        std::unique_ptr<RenderScene> gameScene_;
        FramerateMonitor framerateMonitor_;
        uint32_t currentFrame_{0u};
        uint64_t totalFramesRendered_{0u};
    };

} // namespace Lynn::Core
