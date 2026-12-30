#pragma once

#include "Global.hpp"
#include "Constant.hpp"

namespace Lynn::Core {

    // 144-byte AAA PBR + Ray-Tracing GPU Material matching shader/lynn_rt_common.glsl (scalar layout).
    struct Material {
        glm::uvec4 texIds0{INVALID_INDEX, INVALID_INDEX, INVALID_INDEX, INVALID_INDEX}; // offset   0: Albedo, Normal, ORM, Specular
        glm::uvec4 texIds1{INVALID_INDEX, INVALID_INDEX, INVALID_INDEX, INVALID_INDEX}; // offset  16: Anisotropy, SurfaceParams, Emission, Detail
        glm::vec4  albedo{1.0f, 1.0f, 1.0f, 1.0f};                                      // offset  32: rgb=tint, a=opacity
        glm::vec4  ambient{0.0f, 0.0f, 0.0f, 1.0f};                                     // offset  48: rgb=ambient, a=aoStrength
        glm::vec4  emission{0.0f, 0.0f, 0.0f, 1.0f};                                    // offset  64: rgb=emissionTint, a=emissionIntensity
        glm::vec4  specularColor{1.0f, 1.0f, 1.0f, 0.5f};                               // offset  80: rgb=F0 tint, a=specularLevel
        glm::vec4  pbrParams{0.5f, 0.0f, 1.5f, 0.0f};                                   // offset  96: x=roughness, y=metallic, z=ior, w=reflectivity
        glm::vec4  coatAnisoSubsurf{0.0f, 0.1f, 0.0f, 0.0f};                            // offset 112: x=clearcoat, y=clearcoatRoughness, z=anisotropy, w=subsurface
        glm::vec4  uvDetailParams{1.0f, 1.0f, 4.0f, 1.0f};                              // offset 128: xy=uvScale, z=detailUvScale, w=normalStrength

        Material() = default;

        Material(const uint32_t texIds[8],
                 const glm::vec4& inAlbedo,
                 const glm::vec4& inAmbient,
                 const glm::vec4& inEmission,
                 const glm::vec4& inSpecularColor,
                 const glm::vec4& inPbrParams,
                 const glm::vec4& inCoatAnisoSubsurf,
                 const glm::vec4& inUvDetailParams)
            : texIds0(texIds[0], texIds[1], texIds[2], texIds[3]),
              texIds1(texIds[4], texIds[5], texIds[6], texIds[7]),
              albedo(inAlbedo),
              ambient(inAmbient),
              emission(inEmission),
              specularColor(inSpecularColor),
              pbrParams(inPbrParams),
              coatAnisoSubsurf(inCoatAnisoSubsurf),
              uvDetailParams(inUvDetailParams) {}
    };

    static_assert(offsetof(Material, texIds0)          ==   0);
    static_assert(offsetof(Material, texIds1)          ==  16);
    static_assert(offsetof(Material, albedo)           ==  32);
    static_assert(offsetof(Material, ambient)          ==  48);
    static_assert(offsetof(Material, emission)         ==  64);
    static_assert(offsetof(Material, specularColor)    ==  80);
    static_assert(offsetof(Material, pbrParams)        ==  96);
    static_assert(offsetof(Material, coatAnisoSubsurf) == 112);
    static_assert(offsetof(Material, uvDetailParams)   == 128);
    static_assert(sizeof(Material)                     == 144);

} // namespace Lynn::Core
