#pragma once

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif

#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

#include <cstring>
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <ctime>

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <array>
#include <deque>
#include <queue>
#include <map>
#include <unordered_map>
#include <set>
#include <unordered_set>
#include <memory>
#include <optional>
#include <thread>
#include <mutex>
#include <shared_mutex>
#include <condition_variable>
#include <atomic>
#include <functional>
#include <algorithm>
#include <variant>
#include <chrono>
#include <limits>
#include <utility>
#include <filesystem>
#include <concepts>
#include <type_traits>

// Right-Handed Y-Up with Vulkan [0, 1] depth and unaligned standard GLM layout (matches GLSL scalar)
#define GLM_FORCE_RADIANS
#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/packing.hpp>

#define GLM_ENABLE_EXPERIMENTAL
#include <glm/gtx/quaternion.hpp>
#include <glm/gtx/matrix_decompose.hpp>

#define LYNN_LOGI(Class, Function, Message) \
    do { \
        std::cout << "Info@Lynn: " << (Class) << " :: " << (Function) << " :: " << (Message) << std::endl; \
    } while (0)

#define LYNN_LOGW(Class, Function, Message) \
    do { \
        std::cerr << "Warn@Lynn: " << (Class) << " :: " << (Function) << " :: " << (Message) << std::endl; \
    } while (0)

#define LYNN_LOGE(Class, Function, Message) \
    do { \
        std::cerr << "Error@Lynn: " << (Class) << " :: " << (Function) << " :: " << (Message) << std::endl; \
        std::exit(1); \
    } while (0)

#define LYNN_CHECK_VULKAN(VulkanExpression, Function, VulkanFunction) \
    do { \
        const VkResult lynnVkRes_ = (VulkanExpression); \
        if (lynnVkRes_ != VK_SUCCESS) { \
            std::cerr << "Error@Lynn: " << (Function) << " :: " << (VulkanFunction) \
                      << " (VkResult=" << lynnVkRes_ << ")" << std::endl; \
            std::exit(1); \
        } \
    } while (0)

#define LYNN_ASSERT(Expression, Class, Function, Message) \
    do { \
        if (!(Expression)) { \
            LYNN_LOGE((Class), (Function), (Message)); \
        } \
    } while (0)

template<class... Ts>
struct variant_match : Ts... { using Ts::operator()...; };
template<class... Ts>
variant_match(Ts...) -> variant_match<Ts...>;

namespace Lynn::Core {
    constexpr VkDeviceSize alignUp(VkDeviceSize value, VkDeviceSize alignment) noexcept {
        return alignment > 1 ? ((value + alignment - 1) & ~(alignment - 1)) : value;
    }
}
