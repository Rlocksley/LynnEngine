#pragma once

#include "Texture.hpp"

namespace Lynn::Core {
    struct TextureCpuInstance {
        TextureCpu texture;
        uint32_t id{0u};
    };
}
