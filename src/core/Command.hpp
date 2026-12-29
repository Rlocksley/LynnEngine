#pragma once

#include "Global.hpp"
#include "PhysicalDevice.hpp"
#include "Device.hpp"
#include "Queue.hpp"
#include "Swapchain.hpp"
#include "Fence.hpp"

namespace Lynn::Core {

    struct Command {
        VkCommandPool   vkCommandPool{VK_NULL_HANDLE};
        VkCommandBuffer vkCommandBuffer{VK_NULL_HANDLE};
        VkFence         vkFence{VK_NULL_HANDLE};

        Command() {
            VkCommandPoolCreateInfo poolInfo{};
            poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            poolInfo.queueFamilyIndex = queueFamilyIndex;

            LYNN_CHECK_VULKAN(
                vkCreateCommandPool(vkDevice, &poolInfo, nullptr, &vkCommandPool),
                "Command::Command", "vkCreateCommandPool");

            VkCommandBufferAllocateInfo allocInfo{};
            allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            allocInfo.commandPool = vkCommandPool;
            allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            allocInfo.commandBufferCount = 1u;

            LYNN_CHECK_VULKAN(
                vkAllocateCommandBuffers(vkDevice, &allocInfo, &vkCommandBuffer),
                "Command::Command", "vkAllocateCommandBuffers");

            vkFence = createFence(VK_FENCE_CREATE_SIGNALED_BIT);
        }

        ~Command() {
            destroyFence(vkFence);
            if (vkCommandPool != VK_NULL_HANDLE) {
                vkFreeCommandBuffers(vkDevice, vkCommandPool, 1u, &vkCommandBuffer);
                vkDestroyCommandPool(vkDevice, vkCommandPool, nullptr);
            }
        }

        Command(const Command&) = delete;
        Command& operator=(const Command&) = delete;

        void begin() const {
            VkCommandBufferBeginInfo beginInfo{};
            beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            LYNN_CHECK_VULKAN(
                vkBeginCommandBuffer(vkCommandBuffer, &beginInfo),
                "Command::begin", "vkBeginCommandBuffer");
        }

        void end() const {
            LYNN_CHECK_VULKAN(
                vkEndCommandBuffer(vkCommandBuffer),
                "Command::end", "vkEndCommandBuffer");
        }

        void submit() const {
            VkCommandBufferSubmitInfo cmdInfo{};
            cmdInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
            cmdInfo.commandBuffer = vkCommandBuffer;

            VkSubmitInfo2 submitInfo{};
            submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
            submitInfo.commandBufferInfoCount = 1u;
            submitInfo.pCommandBufferInfos = &cmdInfo;

            resetFence();
            {
                std::lock_guard<std::mutex> lock(vkQueueMutex);
                LYNN_CHECK_VULKAN(
                    vkQueueSubmit2(vkQueue, 1u, &submitInfo, vkFence),
                    "Command::submit", "vkQueueSubmit2");
            }
        }

        void submitGraphics(uint32_t frameIndex,
                            VkSemaphore timelineSem = VK_NULL_HANDLE,
                            uint64_t waitTimelineValue = 0u,
                            uint64_t signalTimelineValue = 0u) const {
            std::array<VkSemaphoreSubmitInfo, 2> waitSems{};
            uint32_t waitCount = 1u;
            waitSems[0].sType     = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
            waitSems[0].semaphore = swapchain.imageAvailableSemaphores[frameIndex];
            waitSems[0].stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;

            if (timelineSem != VK_NULL_HANDLE && waitTimelineValue > 0u) {
                waitSems[1].sType     = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
                waitSems[1].semaphore = timelineSem;
                waitSems[1].value     = waitTimelineValue;
                waitSems[1].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                waitCount = 2u;
            }

            VkCommandBufferSubmitInfo cmdInfo{};
            cmdInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
            cmdInfo.commandBuffer = vkCommandBuffer;

            std::array<VkSemaphoreSubmitInfo, 2> signalSems{};
            uint32_t signalCount = 1u;
            signalSems[0].sType     = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
            signalSems[0].semaphore = swapchain.renderFinishedSemaphores[swapchain.imageIndex];
            signalSems[0].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

            if (timelineSem != VK_NULL_HANDLE && signalTimelineValue > 0u) {
                signalSems[1].sType     = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
                signalSems[1].semaphore = timelineSem;
                signalSems[1].value     = signalTimelineValue;
                signalSems[1].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                signalCount = 2u;
            }

            VkSubmitInfo2 submitInfo{};
            submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
            submitInfo.waitSemaphoreInfoCount = waitCount;
            submitInfo.pWaitSemaphoreInfos = waitSems.data();
            submitInfo.commandBufferInfoCount = 1u;
            submitInfo.pCommandBufferInfos = &cmdInfo;
            submitInfo.signalSemaphoreInfoCount = signalCount;
            submitInfo.pSignalSemaphoreInfos = signalSems.data();

            resetFence();
            {
                std::lock_guard<std::mutex> lock(vkQueueMutex);
                LYNN_CHECK_VULKAN(
                    vkQueueSubmit2(vkQueue, 1u, &submitInfo, vkFence),
                    "Command::submitGraphics", "vkQueueSubmit2");
            }
        }

        VkResult presentGraphics() const {
            VkPresentInfoKHR presentInfo{};
            presentInfo.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
            presentInfo.waitSemaphoreCount = 1u;
            presentInfo.pWaitSemaphores = &swapchain.renderFinishedSemaphores[swapchain.imageIndex];
            presentInfo.swapchainCount = 1u;
            presentInfo.pSwapchains = &swapchain.vkSwapchainKHR;
            presentInfo.pImageIndices = &swapchain.imageIndex;

            VkResult result;
            {
                std::lock_guard<std::mutex> lock(vkQueueMutex);
                result = vkQueuePresentKHR(vkQueue, &presentInfo);
            }
            if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR && result != VK_ERROR_OUT_OF_DATE_KHR) {
                LYNN_CHECK_VULKAN(result, "Command::presentGraphics", "vkQueuePresentKHR");
            }
            return result;
        }

        void waitForFence() const {
            LYNN_CHECK_VULKAN(
                vkWaitForFences(vkDevice, 1u, &vkFence, VK_TRUE, UINT64_MAX),
                "Command::waitForFence", "vkWaitForFences");
        }

        void resetFence() const {
            LYNN_CHECK_VULKAN(
                vkResetFences(vkDevice, 1u, &vkFence),
                "Command::resetFence", "vkResetFences");
        }
    };

} // namespace Lynn::Core
