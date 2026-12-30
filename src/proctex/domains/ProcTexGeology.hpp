#pragma once

#include "../ProcTexBuilder.hpp"
#include <array>

namespace Lynn::ProcTex::Geology {

    // -------------------------------------------------------------------------
    // 1. General Voronoi-Free Stratified Geological Rock Family
    // -------------------------------------------------------------------------
    struct RockParams {
        glm::vec3 deepColor{0.052f, 0.054f, 0.058f};
        glm::vec3 midColor{0.125f, 0.122f, 0.118f};
        glm::vec3 ridgeColor{0.235f, 0.224f, 0.205f};
        int       strataSteps{7};         // Horizontal/warped geological bedding steps
        float     strataWeight{0.34f};
        float     cragWeight{0.34f};
        float     fissureStrength{0.52f};
        float     mossAmount{0.20f};
        float     wetness{0.0f};
        float     slopeBlurPx{3.2f};
        float     normalStrength{8.2f};
        int       lichenCount{48};
        uint32_t  seed{409u};
    };

    inline MaterialMaps generateStratifiedRock(uint32_t size, const RockParams& p) {
        const std::array<Noise::ColorStop, 4> ramp = {{
            {0.00f, p.deepColor},
            {0.36f, p.midColor},
            {0.72f, glm::mix(p.midColor, p.ridgeColor, 0.62f)},
            {1.00f, p.ridgeColor}
        }};

        MaterialBuilder b(size, p.seed);
        b.baseSurface([&](float u, float v, MaterialSample& s) {
            const glm::vec2 cw = Noise::periodicCurlWarp(u, v, 4, 4, 3, 0.062f, p.seed);
            const float bed    = Noise::periodicFbm(u + cw.x * 0.5f, v + cw.y * 0.35f, 3, 10, 4, p.seed + 19u);
            const float strata = Noise::terrace(bed, std::max(p.strataSteps, 2), 0.68f);
            const float crag   = Noise::periodicRidgedRotated(u + cw.x, v + cw.y, 8, 4, p.seed + 43u, 1.85f);
            const float chip   = Noise::periodicRidgedRotated(u - cw.x * 0.4f, v + cw.y * 0.4f, 24, 3, p.seed + 67u, 1.6f);
            const float grainA = Noise::periodicMicroGrain(u, v, 140, p.seed + 83u);
            const float grainB = Noise::periodicMicroGrain(u + 0.29f, v + 0.41f, 240, p.seed + 97u);
            const float grain  = 0.55f * grainA + 0.45f * grainB;
            const float crack  = Noise::periodicStressCrack(u, v, 5, 0.075f, 0.048f, 0.54f, p.seed + 109u) * p.fissureStrength;
            const float runoff = Noise::periodicErosionStreak(u, v, 12, 3, p.seed + 131u);

            const float rockH = std::clamp((p.strataWeight * strata + p.cragWeight * crag +
                                            0.18f * chip + 0.14f * grain) * (1.0f - 0.55f * crack), 0.0f, 1.0f);

            glm::vec3 stone = Noise::sampleColorRamp(std::clamp(rockH * 0.74f + bed * 0.26f, 0.0f, 1.0f), ramp);
            stone = Noise::applyNaturalColorShift(stone, (bed - 0.5f) * 0.55f, 0.78f + 0.44f * grain, 0.92f);
            const float quartz = Noise::smoothstep(0.75f, 0.91f, grainA);
            stone = glm::mix(stone, p.ridgeColor * 1.25f, quartz * 0.34f);
            stone *= (1.0f - 0.24f * runoff) * (1.0f - 0.42f * crack);

            float rough = 0.78f - 0.18f * quartz - 0.12f * runoff + 0.10f * crack;
            if (p.mossAmount > 0.01f) {
                const float mn = Noise::periodicFbmRotated(u, v, 6, 3, p.seed + 157u);
                const float cm = Noise::smoothstep(0.68f - p.mossAmount * 0.26f, 0.86f - p.mossAmount * 0.16f, mn + crack * 0.3f)
                               * (1.0f - Noise::smoothstep(0.42f, 0.74f, rockH));
                stone = glm::mix(stone, glm::vec3(0.052f, 0.094f, 0.034f), cm * p.mossAmount);
                rough = glm::mix(rough, 0.94f, cm * p.mossAmount);
            }

            s.albedo    = stone;
            s.height    = rockH;
            s.roughness = std::clamp(rough - p.wetness * 0.38f, 0.08f, 0.98f);
            s.clearcoat = p.wetness * 0.75f;
            s.clearcoatRoughness = 0.06f;
        });

        if (p.lichenCount > 0) {
            Ops::MicroScatterDesc lic{};
            lic.shape = Ops::MicroStampShape::LichenRosette;
            lic.count = p.lichenCount; lic.radiusMin = 0.008f; lic.radiusMax = 0.020f;
            lic.heightBoost = 0.045f; lic.embedBias = -0.30f;
            lic.colorA = {0.145f, 0.160f, 0.115f}; lic.colorB = {0.205f, 0.215f, 0.148f};
            lic.roughnessMin = 0.88f; lic.roughnessMax = 0.96f; lic.seed = p.seed + 709u;
            b.addMicroScatter(lic);
        }

        return b.applySlopeBlur(p.slopeBlurPx, Ops::SlopeBlurMode::Min, 0.58f)
                .bakeDerivedMaps({.normalStrength = p.normalStrength, .aoStrength = 0.78f, .aoBakeIntoAlbedo = 0.18f})
                .addWeathering({.edgeWearStrength = 0.10f, .edgeRoughnessDrop = 0.05f, .seed = p.seed})
                .build();
    }

    // -------------------------------------------------------------------------
    // 2. Veined Polished Marble (Subsurface + Glassy Clearcoat!)
    // -------------------------------------------------------------------------
    struct MarbleParams {
        glm::vec3 baseColor{0.78f, 0.76f, 0.73f};
        glm::vec3 veinColor{0.16f, 0.18f, 0.21f};
        glm::vec3 goldInlay{0.78f, 0.62f, 0.26f};
        float     goldVeinWeight{0.25f};
        float     polish{0.88f};
        uint32_t  seed{443u};
    };

    inline MaterialMaps generateVeinedMarble(uint32_t size, const MarbleParams& p) {
        return MaterialBuilder(size, p.seed)
            .baseSurface([&](float u, float v, MaterialSample& s) {
                const glm::vec2 w1 = Noise::periodicCurlWarp(u, v, 3, 3, 4, 0.18f, p.seed);
                const glm::vec2 w2 = Noise::domainWarp(u + w1.x, v + w1.y, 7, 7, 3, 0.06f, p.seed + 29u);
                const float raw    = Noise::periodicFbm(u + w1.x + w2.x, v + w1.y + w2.y, 3, 3, 4, p.seed + 53u);
                const float veinA  = 1.0f - Noise::smoothstep(0.0f, 0.085f, std::abs(raw - 0.5f));
                const float veinB  = 1.0f - Noise::smoothstep(0.0f, 0.032f, std::abs(Noise::periodicFbm(u - w2.y, v + w2.x, 6, 6, 3, p.seed + 83u) - 0.5f));
                const float cloud  = Noise::periodicFbmRotated(u, v, 5, 4, p.seed + 107u);

                glm::vec3 col = p.baseColor * (0.90f + 0.14f * cloud);
                col = glm::mix(col, p.veinColor, std::clamp(veinA * 0.85f + veinB * 0.45f, 0.0f, 1.0f));
                const float goldM = veinB * Noise::smoothstep(0.42f, 0.78f, cloud) * p.goldVeinWeight;
                col = glm::mix(col, p.goldInlay, goldM);

                s.albedo        = col;
                s.height        = 0.85f - 0.14f * veinA - 0.08f * veinB;
                s.roughness     = std::clamp(glm::mix(0.32f, 0.07f, p.polish) + 0.12f * veinA, 0.05f, 0.55f);
                s.metallic      = goldM * 0.92f;
                s.clearcoat     = p.polish * (1.0f - 0.45f * veinA);
                s.clearcoatRoughness = 0.05f;
                s.subsurface    = 0.28f * (1.0f - veinA);
            })
            .bakeDerivedMaps({.normalStrength = 1.6f, .aoStrength = 0.28f, .aoBakeIntoAlbedo = 0.05f})
            .build();
    }

    // -------------------------------------------------------------------------
    // 3. Volcanic Obsidian & Micro-Etched Optical Crystal Surface
    // -------------------------------------------------------------------------
    inline MaterialMaps generateVolcanicObsidian(uint32_t size = 1024u, uint32_t seed = 479u) {
        return MaterialBuilder(size, seed)
            .baseSurface([seed](float u, float v, MaterialSample& s) {
                const glm::vec2 w = Noise::periodicCurlWarp(u, v, 4, 4, 3, 0.08f, seed);
                const float conch = Noise::periodicOrientedWave(u + w.x, v + w.y, 4, 9, 0.85f, seed + 19u);
                const float frac  = Noise::periodicStressCrack(u, v, 5, 0.06f, 0.032f, 0.58f, seed + 47u);
                const float sheen = Noise::periodicFbmRotated(u, v, 8, 4, seed + 73u);

                s.height        = std::clamp(0.62f + 0.26f * conch - 0.42f * frac, 0.0f, 1.0f);
                s.albedo        = glm::mix(glm::vec3(0.015f, 0.018f, 0.026f), glm::vec3(0.042f, 0.048f, 0.066f), sheen);
                s.roughness     = std::clamp(0.06f + 0.08f * sheen + 0.24f * frac, 0.04f, 0.42f);
                s.specularColor = glm::mix(glm::vec3(0.85f, 0.92f, 1.0f), Noise::thinFilmSpectralRgb(440.0f + 160.0f * sheen), 0.28f);
                s.specularLevel = 0.78f;
                s.clearcoat     = 0.85f * (1.0f - frac);
                s.clearcoatRoughness = 0.04f;
            })
            .bakeDerivedMaps({.normalStrength = 3.2f, .aoStrength = 0.45f, .aoBakeIntoAlbedo = 0.08f})
            .build();
    }

    inline MaterialMaps generateCrystalSurface(uint32_t size = 512u,
                                               glm::vec3 tint = {0.58f, 0.90f, 1.0f},
                                               uint32_t seed = 491u) {
        return MaterialBuilder(size, seed)
            .baseSurface([tint, seed](float u, float v, MaterialSample& s) {
                const auto wor = Noise::periodicWorley(u, v, 7, 7, seed + 17u, 0.82f);
                const float striation = Noise::periodicAnisotropicFibers(u, v, 6, 48, 3, seed + 43u, 0);
                const float facetEdge = 1.0f - Noise::smoothstep(0.0f, 0.045f, wor.edge);

                s.height        = std::clamp(0.55f + 0.30f * wor.cellId + 0.10f * striation - 0.18f * facetEdge, 0.0f, 1.0f);
                s.albedo        = tint * (0.90f + 0.14f * wor.cellId);
                s.roughness     = std::clamp(0.045f + 0.06f * striation + 0.12f * facetEdge, 0.04f, 0.28f);
                s.specularColor = glm::mix(glm::vec3(1.0f), tint, 0.35f);
                s.specularLevel = 0.90f;
                s.clearcoat     = 0.92f;
                s.clearcoatRoughness = 0.04f;
                s.subsurface    = 0.55f;
            })
            .addDetailNoise(44, 1.2f, 0.03f)
            .bakeDerivedMaps({.normalStrength = 2.4f, .aoStrength = 0.25f, .aoBakeIntoAlbedo = 0.0f})
            .build();
    }

    // -------------------------------------------------------------------------
    // Curated Geological Presets
    // -------------------------------------------------------------------------
    inline MaterialMaps highlandCliffGranite(uint32_t size = 1024u, uint32_t seed = 409u) { return generateStratifiedRock(size, {.seed = seed}); }
    inline MaterialMaps stratifiedSandstone(uint32_t size = 1024u, uint32_t seed = 421u) {
        return generateStratifiedRock(size, {
            .deepColor = {0.145f, 0.072f, 0.038f}, .midColor = {0.285f, 0.155f, 0.082f},
            .ridgeColor = {0.425f, 0.275f, 0.158f}, .strataSteps = 12, .strataWeight = 0.52f,
            .cragWeight = 0.24f, .mossAmount = 0.0f, .lichenCount = 12, .seed = seed
        });
    }
    inline MaterialMaps alpineSlate(uint32_t size = 1024u, uint32_t seed = 433u) {
        return generateStratifiedRock(size, {
            .deepColor = {0.034f, 0.040f, 0.048f}, .midColor = {0.078f, 0.088f, 0.104f},
            .ridgeColor = {0.148f, 0.158f, 0.176f}, .strataSteps = 16, .strataWeight = 0.50f,
            .mossAmount = 0.12f, .wetness = 0.22f, .normalStrength = 8.8f, .seed = seed
        });
    }
    inline MaterialMaps wetRiverCobble(uint32_t size = 1024u, uint32_t seed = 457u) {
        return generateStratifiedRock(size, {
            .deepColor = {0.042f, 0.044f, 0.042f}, .midColor = {0.105f, 0.102f, 0.095f},
            .ridgeColor = {0.185f, 0.175f, 0.158f}, .strataSteps = 4, .mossAmount = 0.24f,
            .wetness = 0.72f, .slopeBlurPx = 1.6f, .normalStrength = 6.8f, .seed = seed
        });
    }
    inline MaterialMaps veinedMarbleWhite(uint32_t size = 1024u, uint32_t seed = 443u)   { return generateVeinedMarble(size, {.seed = seed}); }
    inline MaterialMaps veinedMarbleEmerald(uint32_t size = 1024u, uint32_t seed = 449u) {
        return generateVeinedMarble(size, {
            .baseColor = {0.045f, 0.145f, 0.105f}, .veinColor = {0.015f, 0.045f, 0.032f},
            .goldInlay = {0.92f, 0.74f, 0.30f}, .goldVeinWeight = 0.55f, .polish = 0.94f, .seed = seed
        });
    }

} // namespace Lynn::ProcTex::Geology
