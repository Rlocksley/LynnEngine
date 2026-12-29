#pragma once

#include "Global.hpp"
#include "Constant.hpp"

namespace Lynn::Core {

    struct Swapchain {
        VkSwapchainKHR vkSwapchainKHR{VK_NULL_HANDLE};
        std::vector<VkImage> vkImages;
        std::vector<VkImageView> vkImageViews;
        std::array<VkSemaphore, MAX_FRAMES_IN_FLIGHT> imageAvailableSemaphores{};
        std::vector<VkSemaphore> renderFinishedSemaphores;
        uint32_t imageIndex{0u};
    };

    inline Swapchain swapchain{};

    void createSwapchain();
    void destroySwapchain();
    VkResult acquireSwapchainImage(uint32_t frameIndex);

} // namespace Lynn::Core
