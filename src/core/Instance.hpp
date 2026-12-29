#pragma once

#include "Global.hpp"

namespace Lynn::Core {
    inline std::string applicationName{"LynnEngine"};
    inline VkInstance  vkInstance{VK_NULL_HANDLE};

    inline std::atomic<uint32_t> validationErrorCount{0u};
    inline std::atomic<uint32_t> validationWarningCount{0u};
    inline bool enableSyncValidation{true};

    #ifdef LYNN_DEBUG
    inline VkDebugUtilsMessengerEXT vkDebugUtilsMessengerEXT{VK_NULL_HANDLE};
    inline const std::vector<const char*> validationLayers = {
        "VK_LAYER_KHRONOS_validation"
    };
    #endif

    void createInstance();
    void destroyInstance();
}
