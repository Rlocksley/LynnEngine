#pragma once

#include "Global.hpp"
#include "Constant.hpp"

namespace Lynn::Core {

    struct Material {
        glm::uvec4 textureIds{INVALID_INDEX, INVALID_INDEX, INVALID_INDEX, INVALID_INDEX};
        glm::vec4  albedo{1.0f, 1.0f, 1.0f, 1.0f};
        glm::vec4  ambient{0.0f, 0.0f, 0.0f, 1.0f};
        glm::vec4  emission{0.0f, 0.0f, 0.0f, 1.0f};
        float      roughness{0.5f};
        float      metallic{0.0f};
        uint32_t   emissionTextureId{INVALID_INDEX};
        uint32_t   rtParamsPacked{0u}; // glm::packHalf2x16(vec2(ior, reflectivity))

        Material() {
            rtParamsPacked = glm::packHalf2x16(glm::vec2(1.5f, 0.0f));
        }

        Material(const uint32_t texIds[5],
                 const glm::vec4& inAlbedo,
                 const glm::vec4& inAmbient,
                 const glm::vec4& inEmission,
                 float inRoughness,
                 float inMetallic,
                 float inIor,
                 float inReflectivity)
            : textureIds(texIds[0], texIds[1], texIds[2], texIds[3]),
              albedo(inAlbedo),
              ambient(inAmbient),
              emission(inEmission),
              roughness(inRoughness),
              metallic(inMetallic),
              emissionTextureId(texIds[4]),
              rtParamsPacked(glm::packHalf2x16(glm::vec2(inIor, inReflectivity))) {}
    };

    static_assert(sizeof(Material) == 80);

} // namespace Lynn::Core
