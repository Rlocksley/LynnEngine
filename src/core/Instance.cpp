#include "Instance.hpp"

namespace Lynn::Core {

#ifdef LYNN_DEBUG
    namespace {
        VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
            VkDebugUtilsMessageSeverityFlagBitsEXT severity,
            VkDebugUtilsMessageTypeFlagsEXT type,
            const VkDebugUtilsMessengerCallbackDataEXT* callbackData,
            void*) {
            if ((type & VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT) != 0) {
                if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0) {
                    validationErrorCount.fetch_add(1u, std::memory_order_relaxed);
                    std::cerr << "[Vulkan VALIDATION ERROR] " << callbackData->pMessage << std::endl;
                } else if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) != 0) {
                    validationWarningCount.fetch_add(1u, std::memory_order_relaxed);
                    std::cerr << "[Vulkan VALIDATION WARN] " << callbackData->pMessage << std::endl;
                }
            } else if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0) {
                std::cerr << "[Vulkan ERROR] " << callbackData->pMessage << std::endl;
            }
            return VK_FALSE;
        }

        bool hasValidationLayerSupport() {
            uint32_t layerCount = 0;
            LYNN_CHECK_VULKAN(
                vkEnumerateInstanceLayerProperties(&layerCount, nullptr),
                "hasValidationLayerSupport", "vkEnumerateInstanceLayerProperties");
            std::vector<VkLayerProperties> available(layerCount);
            LYNN_CHECK_VULKAN(
                vkEnumerateInstanceLayerProperties(&layerCount, available.data()),
                "hasValidationLayerSupport", "vkEnumerateInstanceLayerProperties");

            for (const char* requested : validationLayers) {
                bool found = false;
                for (const auto& layer : available) {
                    if (std::strcmp(requested, layer.layerName) == 0) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    return false;
                }
            }
            return true;
        }

        void createDebugMessenger() {
            auto func = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(vkInstance, "vkCreateDebugUtilsMessengerEXT"));
            LYNN_ASSERT(func != nullptr, "Instance", "createDebugMessenger", "vkCreateDebugUtilsMessengerEXT unavailable.");

            VkDebugUtilsMessengerCreateInfoEXT ci{};
            ci.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
            ci.messageSeverity =
                VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
            ci.messageType =
                VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
            ci.pfnUserCallback = debugCallback;

            LYNN_CHECK_VULKAN(
                func(vkInstance, &ci, nullptr, &vkDebugUtilsMessengerEXT),
                "createDebugMessenger", "vkCreateDebugUtilsMessengerEXT");
        }

        void destroyDebugMessenger() {
            if (vkDebugUtilsMessengerEXT == VK_NULL_HANDLE) return;
            auto func = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(vkInstance, "vkDestroyDebugUtilsMessengerEXT"));
            if (func) {
                func(vkInstance, vkDebugUtilsMessengerEXT, nullptr);
            }
            vkDebugUtilsMessengerEXT = VK_NULL_HANDLE;
        }
    }
#endif

    void createInstance() {
        validationErrorCount.store(0u, std::memory_order_relaxed);
        validationWarningCount.store(0u, std::memory_order_relaxed);

        VkApplicationInfo appInfo{};
        appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        appInfo.pApplicationName = applicationName.c_str();
        appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
        appInfo.pEngineName = "LynnEngine";
        appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
        appInfo.apiVersion = VK_API_VERSION_1_3;

        uint32_t glfwExtCount = 0;
        const char** glfwExts = glfwGetRequiredInstanceExtensions(&glfwExtCount);
        std::vector<const char*> extensions(glfwExts, glfwExts + glfwExtCount);

        VkInstanceCreateInfo createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        createInfo.pApplicationInfo = &appInfo;

#ifdef LYNN_DEBUG
        const bool useValidation = hasValidationLayerSupport();
        VkDebugUtilsMessengerCreateInfoEXT debugCreateInfo{};
        VkValidationFeaturesEXT validationFeatures{};
        std::array<VkValidationFeatureEnableEXT, 1> enabledValFeatures = {
            VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT
        };

        if (useValidation) {
            extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            createInfo.enabledLayerCount = static_cast<uint32_t>(validationLayers.size());
            createInfo.ppEnabledLayerNames = validationLayers.data();

            debugCreateInfo.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
            debugCreateInfo.messageSeverity =
                VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
            debugCreateInfo.messageType =
                VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
            debugCreateInfo.pfnUserCallback = debugCallback;

            if (enableSyncValidation) {
                validationFeatures.sType = VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT;
                validationFeatures.enabledValidationFeatureCount = static_cast<uint32_t>(enabledValFeatures.size());
                validationFeatures.pEnabledValidationFeatures = enabledValFeatures.data();
                validationFeatures.pNext = &debugCreateInfo;
                createInfo.pNext = &validationFeatures;
            } else {
                createInfo.pNext = &debugCreateInfo;
            }
        } else {
            LYNN_LOGW("Instance", "createInstance", "VK_LAYER_KHRONOS_validation not found; running without validation.");
        }
#endif

        createInfo.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
        createInfo.ppEnabledExtensionNames = extensions.data();

        LYNN_CHECK_VULKAN(
            vkCreateInstance(&createInfo, nullptr, &vkInstance),
            "createInstance", "vkCreateInstance");

#ifdef LYNN_DEBUG
        if (useValidation) {
            createDebugMessenger();
        }
        LYNN_LOGI("Instance", "created", useValidation ? "Vulkan 1.3 + Validation" : "Vulkan 1.3");
#endif
    }

    void destroyInstance() {
#ifdef LYNN_DEBUG
        destroyDebugMessenger();
#endif
        if (vkInstance != VK_NULL_HANDLE) {
            vkDestroyInstance(vkInstance, nullptr);
            vkInstance = VK_NULL_HANDLE;
        }
    }

} // namespace Lynn::Core
