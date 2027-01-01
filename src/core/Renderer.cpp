#include "Renderer.hpp"
#include "Semaphore.hpp"

namespace Lynn::Core {

    Renderer::Renderer(const RenderSceneConfig& gameSceneConfig, WorldRenderBridge& gameBridge) {
        createCore();
        for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
            commands_[i] = std::make_unique<Command>(QueueRole::Graphics);
        }
        bgUploadCommand_ = std::make_unique<Command>(QueueRole::Graphics);
        frameTimelineSem_ = createTimelineSemaphore(0u);

        GetTransitionState().reset();
        addScene(gameSceneConfig, gameBridge);
    }

    Renderer::~Renderer() {
        stopBackgroundWorker();
        if (vkDevice != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(vkDevice);
        }
        scenes_.clear();
        slotBridges_.clear();
        destroySemaphore(frameTimelineSem_);
        frameTimelineSem_ = VK_NULL_HANDLE;
        bgUploadCommand_.reset();
        for (auto& cmd : commands_) {
            cmd.reset();
        }
        destroyCore();
    }

    WorldSlotId Renderer::addScene(const RenderSceneConfig& sceneConfig, WorldRenderBridge& bridge) {
        const WorldSlotId id = static_cast<WorldSlotId>(scenes_.size());
        scenes_.push_back(std::make_unique<RenderScene>(sceneConfig, bridge));
        slotBridges_.push_back(&bridge);
        return id;
    }

    void Renderer::pauseBackgroundWorker() {
        if (!bgRunning_.load(std::memory_order_acquire)) return;
        {
            std::lock_guard<std::mutex> lock(handoffMutex_);
            bgPauseRequested_.store(true, std::memory_order_release);
        }
        handoffCv_.notify_all();
        std::unique_lock<std::mutex> lock(handoffMutex_);
        handoffCv_.wait(lock, [this]() {
            return bgPaused_.load(std::memory_order_acquire) || !bgRunning_.load(std::memory_order_acquire);
        });
    }

    void Renderer::resumeBackgroundWorker() {
        if (!bgRunning_.load(std::memory_order_acquire)) return;
        {
            std::lock_guard<std::mutex> lock(handoffMutex_);
            bgPauseRequested_.store(false, std::memory_order_release);
        }
        handoffCv_.notify_all();
    }

    void Renderer::startBackgroundWorker() {
        if (scenes_.size() <= 1u || bgRunning_.load(std::memory_order_acquire)) return;
        bgPauseRequested_.store(false, std::memory_order_release);
        bgPaused_.store(false, std::memory_order_release);
        bgRunning_.store(true, std::memory_order_release);
        bgWorkerThread_ = std::thread([this]() { backgroundWorkerLoop(); });
    }

    void Renderer::stopBackgroundWorker() {
        if (!bgRunning_.load(std::memory_order_acquire)) return;
        {
            std::lock_guard<std::mutex> lock(handoffMutex_);
            bgRunning_.store(false, std::memory_order_release);
            bgPauseRequested_.store(false, std::memory_order_release);
        }
        handoffCv_.notify_all();
        if (bgWorkerThread_.joinable()) {
            bgWorkerThread_.join();
        }
    }

    void Renderer::backgroundWorkerLoop() {
        uint32_t bgFrameIndex = 0u;
        while (bgRunning_.load(std::memory_order_acquire) && isRunning.load(std::memory_order_acquire)) {
            if (bgPauseRequested_.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lock(handoffMutex_);
                bgPaused_.store(true, std::memory_order_release);
                handoffCv_.notify_all();
                handoffCv_.wait(lock, [this]() {
                    return !bgPauseRequested_.load(std::memory_order_acquire) ||
                           !bgRunning_.load(std::memory_order_acquire);
                });
                bgPaused_.store(false, std::memory_order_release);
                if (!bgRunning_.load(std::memory_order_acquire)) break;
            }

            bool didAnyWork = false;
            const WorldSlotId currentActive = activeSlot_;

            for (WorldSlotId slot = 0u; slot < scenes_.size(); ++slot) {
                if (slot == currentActive) continue;
                if (bgPauseRequested_.load(std::memory_order_acquire) || !bgRunning_.load(std::memory_order_acquire)) {
                    break;
                }

                RenderScene& scene = *scenes_[slot];
                uint64_t barrierToken = 0u;
                const bool hasWork = scene.processEcsRequests(bgFrameIndex, 65536u, &barrierToken);

                if (hasWork || barrierToken > 0u) {
                    didAnyWork = true;

                    // When a LoadingBarrier arrives, execute MAX_FRAMES_IN_FLIGHT passes so BOTH
                    // double-buffered GPU slots (clasAddrBuffer_, singleBlasAddrBuffer_, PTLAS,
                    // MeshBuffer, TransformBuffer, descriptors) are 100% synchronized before Frame 0!
                    const uint32_t passes = (barrierToken > 0u) ? MAX_FRAMES_IN_FLIGHT : 1u;
                    for (uint32_t pass = 0u; pass < passes; ++pass) {
                        if (pass > 0u) {
                            uint64_t extraBarrier = 0u;
                            scene.processEcsRequests(bgFrameIndex, 65536u, &extraBarrier);
                            if (extraBarrier > barrierToken) barrierToken = extraBarrier;
                        }

                        bgUploadCommand_->waitForFence();
                        scene.flushDeletions(bgFrameIndex);

                        bgUploadCommand_->begin();
                        scene.recordUploadsOnly(bgFrameIndex, *bgUploadCommand_);
                        bgUploadCommand_->end();
                        bgUploadCommand_->submit();
                        bgUploadCommand_->waitForFence();

                        bgFrameIndex = (bgFrameIndex + 1u) % MAX_FRAMES_IN_FLIGHT;
                    }

                    // Flush any retired resources after the upload fence completed
                    scene.flushAllDeletions();

                    if (barrierToken > 0u) {
                        scene.publishCompletedBarrierToken(barrierToken);
                        if (slot == WORLD_SLOT_GAME) {
                            auto& ts = GetTransitionState();
                            uint64_t prev = ts.completedGameBarrierToken.load(std::memory_order_relaxed);
                            while (prev < barrierToken &&
                                   !ts.completedGameBarrierToken.compare_exchange_weak(
                                       prev, barrierToken, std::memory_order_release, std::memory_order_relaxed)) {
                            }
                            if (ts.isGameReady()) {
                                GetLoadingProgress().setReady(true);
                            }
                        }
                    }
                }
            }

            if (!didAnyWork) {
                std::unique_lock<std::mutex> lock(handoffMutex_);
                handoffCv_.wait_for(lock, std::chrono::milliseconds(1), [this]() {
                    return bgPauseRequested_.load(std::memory_order_acquire) ||
                           !bgRunning_.load(std::memory_order_acquire);
                });
            }
        }
        bgPaused_.store(true, std::memory_order_release);
        handoffCv_.notify_all();
    }

    void Renderer::checkAndPerformSlotHandoff() {
        if (scenes_.size() <= 1u) return;

        auto& ts = GetTransitionState();

        // Check automatic return from Loading World to target slot once LoadingBarrier + minDisplaySeconds complete
        const uint64_t pendingToken = ts.pendingGameBarrierToken.load(std::memory_order_acquire);
        if (activeSlot_ == WORLD_SLOT_LOADING &&
            pendingToken > 0u &&
            ts.autoSwitchToGame.load(std::memory_order_acquire) &&
            ts.isGameReady() &&
            ts.isMinDisplayTimeElapsed()) {
            const WorldSlotId target = ts.autoSwitchTargetSlot.load(std::memory_order_acquire);
            ts.pendingGameBarrierToken.store(0u, std::memory_order_release);
            ts.requestedSlot.store(target, std::memory_order_release);
            GetRenderMode().store(
                target == WORLD_SLOT_LOADING ? RenderMode::Loading : RenderMode::Game,
                std::memory_order_release);
            ts.completedTransitions.fetch_add(1u, std::memory_order_relaxed);
        }

        WorldSlotId targetSlot = ts.requestedSlot.load(std::memory_order_acquire);
        // Honor legacy GetRenderMode() flips too
        if (targetSlot == activeSlot_) {
            const RenderMode reqMode = GetRenderMode().load(std::memory_order_acquire);
            if (reqMode == RenderMode::Loading && activeSlot_ != WORLD_SLOT_LOADING && WORLD_SLOT_LOADING < scenes_.size()) {
                targetSlot = WORLD_SLOT_LOADING;
                ts.requestedSlot.store(targetSlot, std::memory_order_release);
            } else if (reqMode == RenderMode::Game && activeSlot_ == WORLD_SLOT_LOADING) {
                targetSlot = WORLD_SLOT_GAME;
                ts.requestedSlot.store(targetSlot, std::memory_order_release);
            }
        }

        if (targetSlot == activeSlot_ || targetSlot >= scenes_.size()) {
            return;
        }

        // Strict Single-Owner RenderScene Frame-Boundary Handoff:
        // 1. Pause Background Render Worker (waits for its active upload fence to finish)
        pauseBackgroundWorker();

        // 2. Wait on all in-flight Active Render Thread fences so outgoing scene is 100% GPU-idle
        for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
            commands_[i]->waitForFence();
        }
        scenes_[activeSlot_]->flushAllDeletions();

        // 3. Inject synthetic ResetAll into outgoing world's InputChannel so held keys never get stuck
        if (activeSlot_ < slotBridges_.size() && slotBridges_[activeSlot_]) {
            slotBridges_[activeSlot_]->inputChannel.pushResetAllEvent(glfwGetTime());
        }

        // 4. Flip active slot, route input to incoming slot, and publish active state
        activeSlot_ = targetSlot;
        if (activeSlot_ < slotBridges_.size() && slotBridges_[activeSlot_]) {
            SetActiveInputBridge(slotBridges_[activeSlot_]);
        }
        ts.activeSlot.store(activeSlot_, std::memory_order_release);
        ts.activeRenderMode.store(
            activeSlot_ == WORLD_SLOT_LOADING ? RenderMode::Loading : RenderMode::Game,
            std::memory_order_release);

        // 5. Resume Background Render Worker on the newly inactive slot(s) and wake newly active ECS slot
        resumeBackgroundWorker();
        ts.notifyAllSlots();
    }

    void Renderer::handleResize() {
        pauseBackgroundWorker();
        recreateSwapchain();
        for (auto& scene : scenes_) {
            if (scene) scene->onSwapchainRecreated();
        }
        resumeBackgroundWorker();
    }

    void Renderer::run(uint64_t maxFrames) {
        startBackgroundWorker();

        while (isRunning.load(std::memory_order_acquire)) {
            if (!updateCore()) {
                isRunning.store(false, std::memory_order_release);
                break;
            }

            if (framebufferResized) {
                handleResize();
                continue;
            }

            checkAndPerformSlotHandoff();

            RenderScene& activeScene = *scenes_[activeSlot_];

            Command& cmd = *commands_[currentFrame_];
            cmd.waitForFence();

            const VkResult acqRes = acquireSwapchainImage(currentFrame_);
            if (acqRes == VK_ERROR_OUT_OF_DATE_KHR) {
                handleResize();
                continue;
            }

            activeScene.flushDeletions(currentFrame_);
            activeScene.processEcsRequests(currentFrame_);

            cmd.begin();
            activeScene.recordFullFrame(currentFrame_, cmd);
            cmd.end();

            const uint64_t waitVal   = frameTimelineValue_;
            const uint64_t signalVal = ++frameTimelineValue_;
            cmd.submitGraphics(currentFrame_, frameTimelineSem_, waitVal, signalVal);

            const VkResult presRes = cmd.presentGraphics();
            if (presRes == VK_ERROR_OUT_OF_DATE_KHR || presRes == VK_SUBOPTIMAL_KHR || framebufferResized) {
                handleResize();
            }

            ++totalFramesRendered_;
            framerateMonitor_.recordRendererFrameAndPrint(activeScene.getProfilerSummary());

            currentFrame_ = (currentFrame_ + 1u) % MAX_FRAMES_IN_FLIGHT;

            if (maxFrames > 0u && totalFramesRendered_ >= maxFrames) {
                isRunning.store(false, std::memory_order_release);
                break;
            }
        }

        stopBackgroundWorker();

        if (vkDevice != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(vkDevice);
        }
    }

} // namespace Lynn::Core
