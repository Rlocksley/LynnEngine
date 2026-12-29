#pragma once

#include "Global.hpp"

namespace Lynn::Core {
    struct Shader {
        std::vector<char> code;

        explicit Shader(const std::string& filePath);
        VkShaderModule createShaderModule() const;
    };
}
