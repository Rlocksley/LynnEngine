#include "Swapchain.hpp"
#include "Surface.hpp"
#include "PhysicalDevice.hpp"
#include "Device.hpp"
#include "Semaphore.hpp"

namespace Lynn::Core {

    void createSwapchain() {
        uint32_t minImageCount = vkSurfaceCapabilitiesKHR.minImageCount + 1u;
        if (vkSurfaceCapabilitiesKHR.maxImageCount > 0u &&
            minImageCount > vkSurfaceCapabilitiesKHR.maxImageCount) {
            minImageCount = vkSurfaceCapabilitiesKHR.maxImageCount;
        }

        VkSwapchainCreateInfoKHR ci{};
        ci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
        ci.surface = vkSurfaceKHR;
        ci.minImageCount = minImageCount;
        ci.imageFormat = vkSurfaceFormatKHR.format;
        ci.imageColorSpace = vkSurfaceFormatKHR.colorSpace;
        ci.imageExtent = vkExtent2D;
        ci.imageArrayLayers = 1u;
        ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.preTransform = vkSurfaceCapabilitiesKHR.currentTransform;
        ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        ci.presentMode = vkPresentModeKHR;
        ci.clipped = VK_TRUE;
        ci.oldSwapchain = VK_NULL_HANDLE;

        LYNN_CHECK_VULKAN(
            vkCreateSwapchainKHR(vkDevice, &ci, nullptr, &swapchain.vkSwapchainKHR),
            "createSwapchain", "vkCreateSwapchainKHR");

        uint32_t imageCount = 0u;
        LYNN_CHECK_VULKAN(
            vkGetSwapchainImagesKHR(vkDevice, swapchain.vkSwapchainKHR, &imageCount, nullptr),
            "createSwapchain", "vkGetSwapchainImagesKHR");
        LYNN_ASSERT(imageCount > 0u, "Swapchain", "createSwapchain", "Swapchain returned 0 images.");

        swapchain.vkImages.resize(imageCount);
        LYNN_CHECK_VULKAN(
            vkGetSwapchainImagesKHR(vkDevice, swapchain.vkSwapchainKHR, &imageCount, swapchain.vkImages.data()),
            "createSwapchain", "vkGetSwapchainImagesKHR");

        swapchain.vkImageViews.resize(imageCount);
        for (uint32_t i = 0; i < imageCount; ++i) {
            VkImageViewCreateInfo iv{};
            iv.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            iv.image = swapchain.vkImages[i];
            iv.viewType = VK_IMAGE_VIEW_TYPE_2D;
            iv.format = vkSurfaceFormatKHR.format;
            iv.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            iv.subresourceRange.baseMipLevel = 0u;
            iv.subresourceRange.levelCount = 1u;
            iv.subresourceRange.baseArrayLayer = 0u;
            iv.subresourceRange.layerCount = 1u;

            LYNN_CHECK_VULKAN(
                vkCreateImageView(vkDevice, &iv, nullptr, &swapchain.vkImageViews[i]),
                "createSwapchain", "vkCreateImageView");
        }

        for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
            swapchain.imageAvailableSemaphores[i] = createSemaphore();
        }
        swapchain.renderFinishedSemaphores.resize(imageCount);
        for (uint32_t i = 0; i < imageCount; ++i) {
            swapchain.renderFinishedSemaphores[i] = createSemaphore();
        }
    }

    void destroySwapchain() {
        for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
            destroySemaphore(swapchain.imageAvailableSemaphores[i]);
            swapchain.imageAvailableSemaphores[i] = VK_NULL_HANDLE;
        }
        for (VkSemaphore sem : swapchain.renderFinishedSemaphores) {
            destroySemaphore(sem);
        }
        swapchain.renderFinishedSemaphores.clear();

        for (VkImageView view : swapchain.vkImageViews) {
            if (view != VK_NULL_HANDLE) {
                vkDestroyImageView(vkDevice, view, nullptr);
            }
        }
        swapchain.vkImageViews.clear();
        swapchain.vkImages.clear();

        if (swapchain.vkSwapchainKHR != VK_NULL_HANDLE) {
            vkDestroySwapchainKHR(vkDevice, swapchain.vkSwapchainKHR, nullptr);
            swapchain.vkSwapchainKHR = VK_NULL_HANDLE;
        }
    }

    VkResult acquireSwapchainImage(uint32_t frameIndex) {
        const VkResult res = vkAcquireNextImageKHR(
            vkDevice,
            swapchain.vkSwapchainKHR,
            UINT64_MAX,
            swapchain.imageAvailableSemaphores[frameIndex],
            VK_NULL_HANDLE,
            &swapchain.imageIndex);

        if (res != VK_SUCCESS && res != VK_SUBOPTIMAL_KHR && res != VK_ERROR_OUT_OF_DATE_KHR) {
            LYNN_CHECK_VULKAN(res, "acquireSwapchainImage", "vkAcquireNextImageKHR");
        }
        return res;
    }

} // namespace Lynn::Core
