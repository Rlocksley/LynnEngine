#pragma once

#include "../ProcTexBuilder.hpp"

namespace Lynn::ProcTex::Character {

    // Human Skin (micro-pores, dermal melanin/hemoglobin mottling, Langer lines, warm SSS)
    inline MaterialMaps generateSkin(uint32_t size = 512u,
                                     glm::vec3 baseTone = {0.72f, 0.52f, 0.40f},
                                     uint32_t seed = 6101u) {
        return MaterialBuilder(size, seed)
            .baseSurface([baseTone, seed](float u, float v, MaterialSample& s) {
                const float mel  = Noise::periodicFbm(u, v, 4, 4, 4, seed + 11u);
                const float hemo = Noise::periodicFbm(u, v, 7, 7, 3, seed + 29u);
                const float gr   = Noise::periodicFbm(u, v, 24, 24, 3, seed + 53u);
                const auto pA    = Noise::periodicWorley(u, v, 36, 36, seed + 71u, 0.88f);
                const auto pB    = Noise::periodicWorley(u, v, 64, 64, seed + 97u, 0.85f);
                const float pore = Noise::smoothstep(0.0f, 0.34f, pA.f1) * 0.65f + Noise::smoothstep(0.0f, 0.38f, pB.f1) * 0.35f;
                const float crease = 0.5f * (Noise::periodicAnisotropicFibers(u, v, 28, 6, 2, seed + 131u, 1)
                                           + Noise::periodicAnisotropicFibers(u, v, 28, 6, 2, seed + 149u, -1));

                glm::vec3 col = baseTone * glm::mix(glm::vec3(0.92f, 0.90f, 0.89f), glm::vec3(1.06f, 1.03f, 1.01f), mel);
                col += glm::vec3(0.045f, -0.012f, -0.018f) * (hemo - 0.5f);
                col *= glm::mix(0.94f, 1.03f, gr) * glm::mix(0.93f, 1.0f, pore);

                s.albedo     = col;
                s.height     = std::clamp(0.45f + 0.32f * pore + 0.14f * crease + 0.09f * gr, 0.0f, 1.0f);
                s.roughness  = std::clamp(0.46f + 0.09f * (1.0f - mel) + 0.05f * (1.0f - pore), 0.36f, 0.68f);
                s.subsurface = 0.58f + 0.24f * hemo;
            })
            .bakeDerivedMaps({.normalStrength = 1.1f, .aoStrength = 0.32f, .aoBakeIntoAlbedo = 0.04f})
            .build();
    }

    // Anisotropic Hair Strands (Kajiya-Kay-like directional GGX streak highlight!)
    inline MaterialMaps generateHair(uint32_t size = 512u,
                                     glm::vec3 hairColor = {0.16f, 0.10f, 0.06f},
                                     uint32_t seed = 6203u) {
        return MaterialBuilder(size, seed)
            .baseSurface([hairColor, seed](float u, float v, MaterialSample& s) {
                const float wave   = (Noise::periodicFbm(u, v, 4, 8, 2, seed + 13u) - 0.5f) * 0.03f;
                const float strand = Noise::periodicAnisotropicFibers(u + wave, v, 140, 8, 3, seed + 37u, 0);
                const float clump  = Noise::periodicAnisotropicFibers(u + wave, v, 28, 4, 3, seed + 61u, 0);

                s.albedo             = hairColor * (0.62f + 0.72f * strand) * (0.82f + 0.30f * clump);
                s.height             = 0.25f + 0.50f * strand + 0.25f * clump;
                s.roughness          = std::clamp(0.28f + 0.18f * (1.0f - strand), 0.18f, 0.58f);
                s.specularColor      = glm::mix(glm::vec3(1.0f), hairColor * 2.2f, 0.45f);
                s.specularLevel      = 0.68f;
                s.anisotropyDir      = {0.0f, 1.0f};
                s.anisotropyStrength = 0.88f;
            })
            .bakeDerivedMaps({.normalStrength = 3.2f, .aoStrength = 0.55f, .aoBakeIntoAlbedo = 0.12f})
            .build();
    }

} // namespace Lynn::ProcTex::Character
