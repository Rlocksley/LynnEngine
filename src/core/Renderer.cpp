#include "Renderer.hpp"

namespace Lynn::Core {

    Renderer::Renderer(const RenderSceneConfig& sceneConfig, WorldRenderBridge& gameBridge) {
        createCore();
        for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
            commands_[i] = std::make_unique<Command>();
        }

        VkSemaphoreTypeCreateInfo typeInfo{};
        typeInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        typeInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        typeInfo.initialValue = 0u;
        VkSemaphoreCreateInfo semInfo{};
        semInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        semInfo.pNext = &typeInfo;
        LYNN_CHECK_VULKAN(
            vkCreateSemaphore(vkDevice, &semInfo, nullptr, &frameTimelineSem_),
            "Renderer::Renderer", "vkCreateSemaphore(timeline)");

        gameScene_ = std::make_unique<RenderScene>(sceneConfig, gameBridge);
    }

    Renderer::~Renderer() {
        if (vkDevice != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(vkDevice);
        }
        gameScene_.reset();
        if (frameTimelineSem_ != VK_NULL_HANDLE) {
            vkDestroySemaphore(vkDevice, frameTimelineSem_, nullptr);
            frameTimelineSem_ = VK_NULL_HANDLE;
        }
        for (auto& cmd : commands_) {
            cmd.reset();
        }
        destroyCore();
    }

    void Renderer::handleResize() {
        recreateSwapchain();
        gameScene_->onSwapchainRecreated();
    }

    void Renderer::run(uint64_t maxFrames) {
        while (isRunning.load(std::memory_order_acquire)) {
            if (!updateCore()) {
                isRunning.store(false, std::memory_order_release);
                break;
            }

            if (framebufferResized) {
                handleResize();
                continue;
            }

            Command& cmd = *commands_[currentFrame_];
            cmd.waitForFence();

            const VkResult acqRes = acquireSwapchainImage(currentFrame_);
            if (acqRes == VK_ERROR_OUT_OF_DATE_KHR) {
                handleResize();
                continue;
            }

            gameScene_->flushDeletions(currentFrame_);
            gameScene_->processEcsRequests(currentFrame_);

            cmd.begin();
            gameScene_->recordFullFrame(currentFrame_, cmd);
            cmd.end();

            const uint64_t waitVal   = frameTimelineValue_;
            const uint64_t signalVal = ++frameTimelineValue_;
            cmd.submitGraphics(currentFrame_, frameTimelineSem_, waitVal, signalVal);

            const VkResult presRes = cmd.presentGraphics();
            if (presRes == VK_ERROR_OUT_OF_DATE_KHR || presRes == VK_SUBOPTIMAL_KHR || framebufferResized) {
                handleResize();
            }

            ++totalFramesRendered_;
            framerateMonitor_.recordRendererFrameAndPrint(gameScene_->getProfilerSummary());

            currentFrame_ = (currentFrame_ + 1u) % MAX_FRAMES_IN_FLIGHT;

            if (maxFrames > 0u && totalFramesRendered_ >= maxFrames) {
                isRunning.store(false, std::memory_order_release);
                break;
            }
        }

        if (vkDevice != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(vkDevice);
        }
    }

} // namespace Lynn::Core
