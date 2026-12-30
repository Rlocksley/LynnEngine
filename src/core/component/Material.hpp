#pragma once

#include "Global.hpp"
#include "flecs.h"

namespace Lynn {

    enum class MaterialTextureSlot : uint32_t {
        Albedo        = 0u, // sRGB Base Color + linear Opacity / Alpha Cutout
        Normal        = 1u, // Linear Tangent-Space Normal [-1, 1] -> [0, 1]
        Orm           = 2u, // Linear R=AO, G=Roughness, B=Metallic, A=Cavity (glTF 2.0 compatible)
        Specular      = 3u, // sRGB Specular F0 Tint + linear Specular Level (0.5 = 4% dielectric)
        Anisotropy    = 4u, // Linear RG=Tangent Flow Dir [-1, 1], B=Strength, A=Coherence
        SurfaceParams = 5u, // Linear R=Height, G=Clearcoat Weight, B=Clearcoat Roughness, A=Subsurface/Translucency
        Emission      = 6u, // sRGB or FP16 HDR Emissive Radiance + A=Pulse Phase / Mask
        Detail        = 7u, // Linear RG=Detail Normal XY (Z reconstructed), B=Blend Mask, A=Roughness Delta (0.5=0)
        Count         = 8u
    };

    namespace Component {
        struct Material {
            static constexpr uint32_t MAX_TEXTURES = static_cast<uint32_t>(MaterialTextureSlot::Count);

            // 0=Albedo, 1=Normal, 2=ORM, 3=Specular, 4=Anisotropy, 5=SurfaceParams, 6=Emission, 7=Detail
            flecs::entity textures[MAX_TEXTURES]{};

            glm::vec4 albedo{1.0f, 1.0f, 1.0f, 1.0f};        // RGB tint, A = opacity
            glm::vec4 ambient{0.0f, 0.0f, 0.0f, 1.0f};       // RGB ambient, A = aoStrength
            glm::vec4 emission{0.0f, 0.0f, 0.0f, 1.0f};      // RGB emission tint, A = emissionIntensity
            glm::vec4 specularColor{1.0f, 1.0f, 1.0f, 0.5f}; // RGB F0 tint, A = specularLevel

            float roughness{0.5f};
            float metallic{0.0f};
            float ior{1.5f};
            float reflectivity{0.0f};

            float clearcoat{0.0f};
            float clearcoatRoughness{0.1f};
            float anisotropy{0.0f};                          // [-1, 1] brushed / turned streak bias
            float subsurface{0.0f};                          // [0, 1] backlit translucency / SSS weight

            glm::vec2 uvScale{1.0f, 1.0f};
            float detailUvScale{4.0f};
            float normalStrength{1.0f};
        };
    }

    namespace Module {
        struct Material {
            explicit Material(flecs::world& world) {
                world.component<Component::Material>();
            }
        };
    }
} // namespace Lynn
