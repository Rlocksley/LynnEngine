#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "Core.hpp"
#include "Command.hpp"
#include "RenderScene.hpp"
#include "TransitionState.hpp"
#include "LoadingProgress.hpp"
#include "FramerateMonitor.hpp"
#include "Exit.hpp"

namespace Lynn::Core {

    // Extensible N-Slot Dual-Render-Thread Vulkan Ray Tracing Renderer:
    //  - Active Render Thread (Main/GLFW): renders scenes_[activeSlot_] to the swapchain at full FPS.
    //  - Background Render / Streaming Worker Thread: drains inactive RenderScene slots (e.g. Game World
    //    while 3D RT Loading World is active), submits recordUploadsOnly() + CLAS/PTLAS pre-builds,
    //    and publishes LoadingBarrier completion tokens with strict Single-Owner RenderScene isolation.
    class Renderer {
    public:
        Renderer(const RenderSceneConfig& gameSceneConfig, WorldRenderBridge& gameBridge);
        ~Renderer();

        Renderer(const Renderer&) = delete;
        Renderer& operator=(const Renderer&) = delete;

        // Registers an additional WorldSlot's RenderScene (e.g., Loading, Menu, Cutscene, Preload).
        // Must be called before run().
        WorldSlotId addScene(const RenderSceneConfig& sceneConfig, WorldRenderBridge& bridge);

        // Runs the Vulkan render loop on the main thread (plus Background Render Worker if >1 scene).
        void run(uint64_t maxFrames = 0u);

        void setFpsPrintEnabled(bool enabled) { framerateMonitor_.setPrintEnabled(enabled); }
        FramerateMonitor& getFramerateMonitor() { return framerateMonitor_; }

        RenderScene& getGameScene() { return *scenes_[WORLD_SLOT_GAME]; }
        RenderScene& getScene(WorldSlotId slotId) { return *scenes_.at(slotId); }
        uint32_t     getSceneCount() const { return static_cast<uint32_t>(scenes_.size()); }
        WorldSlotId  getActiveSlot() const { return activeSlot_; }
        uint64_t     getTotalFramesRendered() const { return totalFramesRendered_; }

        void setOverlayPass(WorldSlotId slotId, IPostToneMapOverlayPass* overlay) {
            if (slotId < scenes_.size() && scenes_[slotId]) {
                scenes_[slotId]->setOverlayPass(overlay);
            }
        }

    private:
        void handleResize();
        void startBackgroundWorker();
        void stopBackgroundWorker();
        void backgroundWorkerLoop();
        void pauseBackgroundWorker();
        void resumeBackgroundWorker();
        void checkAndPerformSlotHandoff();

        std::array<std::unique_ptr<Command>, MAX_FRAMES_IN_FLIGHT> commands_;
        std::unique_ptr<Command> bgUploadCommand_;
        VkSemaphore frameTimelineSem_{VK_NULL_HANDLE};
        uint64_t    frameTimelineValue_{0u};

        std::vector<std::unique_ptr<RenderScene>> scenes_;
        std::vector<WorldRenderBridge*>           slotBridges_;

        WorldSlotId activeSlot_{WORLD_SLOT_GAME};
        FramerateMonitor framerateMonitor_;
        uint32_t currentFrame_{0u};
        uint64_t totalFramesRendered_{0u};

        // Background Render Worker synchronization (Single-Owner RenderScene handoff)
        std::thread             bgWorkerThread_;
        std::atomic<bool>       bgRunning_{false};
        std::atomic<bool>       bgPauseRequested_{false};
        std::atomic<bool>       bgPaused_{false};
        std::mutex              handoffMutex_;
        std::condition_variable handoffCv_;
    };

} // namespace Lynn::Core
