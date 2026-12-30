#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "flecs.h"
#include <array>
#include <vector>

namespace Lynn::Core {

    // Channel-safe CPU description of one deformation pass (pure entity_t IDs, zero Vulkan/Flecs world refs)
    struct DeformPassDesc {
        flecs::entity_t                          pipe{0u};
        uint32_t                                 subrangeOffset{0u};
        uint32_t                                 subrangeCount{0u};
        flecs::entity_t                          maskTexture{0u};
        std::array<glm::vec4, MAX_DEFORM_PARAMS> params{};
        bool                                     recomputeNormals{false};
    };

    struct DeformerDesc {
        std::vector<DeformPassDesc> passes{};
        uint32_t                    auxSizeBytes{0u};
        glm::uvec2                  gridDims{0u, 0u};
        uint32_t                    rebuildInterval{0u};
        bool                        paused{false};
        bool                        enabled{true};
    };

} // namespace Lynn::Core
