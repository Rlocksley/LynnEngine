#pragma once

#include "../ProcTexBuilder.hpp"
#include <array>

namespace Lynn::ProcTex::Terrain {

    // -------------------------------------------------------------------------
    // 1. General Parameterized Turf / Moss Family
    // -------------------------------------------------------------------------
    struct TurfParams {
        glm::vec3 soilDark{0.036f, 0.028f, 0.019f};
        glm::vec3 soilLight{0.088f, 0.068f, 0.046f};
        glm::vec3 grassShadow{0.034f, 0.068f, 0.022f};
        glm::vec3 grassMid{0.064f, 0.118f, 0.032f};
        glm::vec3 grassSun{0.104f, 0.158f, 0.044f};
        glm::vec3 dryTip{0.168f, 0.155f, 0.062f};
        float     coverage{0.78f};
        float     mossiness{0.0f};      // >0 shifts from grass blades to plush billow moss
        int       strawCount{260};
        float     normalStrength{6.4f};
        uint32_t  seed{101u};
    };

    inline MaterialMaps generateTurf(uint32_t size, const TurfParams& p) {
        const std::array<Noise::ColorStop, 4> ramp = {{
            {0.00f, p.grassShadow}, {0.38f, p.grassMid}, {0.75f, p.grassSun}, {1.00f, p.dryTip}
        }};

        MaterialBuilder b(size, p.seed);
        b.baseSurface([&](float u, float v, MaterialSample& s) {
            const glm::vec2 w = Noise::periodicCurlWarp(u, v, 4, 4, 3, 0.045f, p.seed);
            const float macro    = Noise::periodicFbmRotated(u + w.x, v + w.y, 4, 4, p.seed + 11u);
            const float soilClod = Noise::periodicFbmRotated(u, v, 16, 4, p.seed + 23u);
            const float micro    = Noise::periodicMicroGrain(u, v, 140, p.seed + 31u);

            const float bladeA = Noise::periodicAnisotropicFibers(u + w.x * 0.4f, v, 72, 20, 3, p.seed + 37u, 1);
            const float bladeB = Noise::periodicAnisotropicFibers(u - w.x * 0.4f, v, 58, 24, 3, p.seed + 53u, -1);
            const float fluff  = Noise::periodicBillow(u, v, 36, 36, 4, p.seed + 67u);
            const float veg    = glm::mix(std::max(bladeA, bladeB), fluff, p.mossiness);

            const float soilH = 0.22f + 0.30f * soilClod + 0.10f * micro;
            const float vegH  = 0.36f + 0.56f * Noise::smoothstep(0.20f, 0.84f, veg);
            const float mask  = Noise::smoothstep(1.0f - p.coverage - 0.14f, 1.0f - p.coverage + 0.28f, macro + 0.18f * veg);
            const float blend = Ops::blendByHeight(soilH, vegH, mask, 0.20f);

            const glm::vec3 soilCol = glm::mix(p.soilDark, p.soilLight, soilClod * 0.65f + micro * 0.35f);
            glm::vec3 vegCol = Noise::sampleColorRamp(std::clamp(veg * 0.72f + macro * 0.28f, 0.0f, 1.0f), ramp);
            vegCol = Noise::applyNaturalColorShift(vegCol, (macro - 0.5f) * 0.45f, 0.88f + 0.24f * micro, 0.94f);

            s.albedo     = glm::mix(soilCol, vegCol, blend);
            s.height     = glm::mix(soilH, vegH, blend);
            s.roughness  = glm::mix(0.92f - 0.06f * soilClod, glm::mix(0.72f, 0.94f, p.mossiness) - 0.12f * veg, blend);
            s.subsurface = blend * 0.22f;
        });

        if (p.strawCount > 0) {
            Ops::MicroScatterDesc straw{};
            straw.shape = (p.mossiness > 0.5f) ? Ops::MicroStampShape::MossTuft : Ops::MicroStampShape::Needle;
            straw.count = p.strawCount;
            straw.radiusMin = (p.mossiness > 0.5f) ? 0.010f : 0.0022f;
            straw.radiusMax = (p.mossiness > 0.5f) ? 0.024f : 0.0038f;
            straw.aspectMin = (p.mossiness > 0.5f) ? 1.0f : 5.0f;
            straw.aspectMax = (p.mossiness > 0.5f) ? 1.3f : 10.0f;
            straw.heightBoost = 0.18f;
            straw.colorA = p.dryTip * 0.85f;
            straw.colorB = p.dryTip * 1.15f;
            straw.roughnessMin = 0.76f; straw.roughnessMax = 0.92f;
            straw.seed = p.seed + 701u;
            b.addMicroScatter(straw);
        }

        return b.bakeDerivedMaps({.normalStrength = p.normalStrength, .aoStrength = 0.74f, .aoBakeIntoAlbedo = 0.18f})
                .build();
    }

    // -------------------------------------------------------------------------
    // 2. General Parameterized Soil / Mud / Litter / Cracked Earth Family
    // -------------------------------------------------------------------------
    struct SoilParams {
        glm::vec3 darkColor{0.032f, 0.024f, 0.016f};
        glm::vec3 midColor{0.112f, 0.084f, 0.054f};
        glm::vec3 dryTopColor{0.168f, 0.134f, 0.092f};
        float     crackAmount{0.0f};      // >0 dried mud/clay cracks
        float     puddleLevel{0.0f};      // >0 glassy clearcoat rain puddles!
        int       pebbleCount{280};
        int       needleCount{0};
        int       leafCount{0};
        int       twigCount{0};
        float     normalStrength{7.4f};
        uint32_t  seed{307u};
    };

    inline MaterialMaps generateSoil(uint32_t size, const SoilParams& p) {
        MaterialBuilder b(size, p.seed);
        b.baseSurface([&](float u, float v, MaterialSample& s) {
            const glm::vec2 w = Noise::periodicCurlWarp(u, v, 4, 4, 3, 0.042f, p.seed);
            const float macro = Noise::periodicFbmRotated(u + w.x, v + w.y, 4, 4, p.seed + 13u);
            const float clod  = Noise::periodicFbmRotated(u, v, 18, 4, p.seed + 29u);
            const float grit  = 0.55f * Noise::periodicMicroGrain(u, v, 140, p.seed + 47u)
                              + 0.45f * Noise::periodicMicroGrain(u + 0.31f, v + 0.17f, 240, p.seed + 71u);

            float h = std::clamp(0.24f + 0.32f * macro + 0.28f * clod + 0.16f * grit, 0.0f, 1.0f);
            float crackMask = 0.0f;
            if (p.crackAmount > 0.01f) {
                const glm::vec2 cw = Noise::domainWarp(u, v, 5, 5, 3, 0.055f, p.seed + 97u);
                const auto wor = Noise::periodicWorley(u + cw.x, v + cw.y, 8, 8, p.seed + 127u, 0.92f);
                crackMask = (1.0f - Noise::smoothstep(0.015f, 0.075f, wor.edge)) * p.crackAmount;
                const float curl = Noise::smoothstep(0.06f, 0.24f, wor.edge);
                h = std::clamp(h * (1.0f - 0.72f * crackMask) + 0.14f * (1.0f - curl) * p.crackAmount, 0.0f, 1.0f);
            }

            const float dryT = Noise::smoothstep(0.18f, 0.80f, macro * 0.60f + clod * 0.40f);
            glm::vec3 col = glm::mix(p.darkColor, p.midColor, dryT);
            col = glm::mix(col, p.dryTopColor, Noise::smoothstep(0.58f, 0.90f, clod) * 0.48f);
            col *= (0.78f + 0.44f * grit) * (1.0f - 0.52f * crackMask);

            s.albedo    = col;
            s.height    = h;
            s.roughness = std::clamp(glm::mix(0.64f, 0.93f, dryT) - 0.06f * grit + 0.08f * crackMask, 0.18f, 0.98f);
        });

        if (p.pebbleCount > 0) {
            Ops::MicroScatterDesc peb{};
            peb.shape = Ops::MicroStampShape::Pebble;
            peb.count = p.pebbleCount; peb.radiusMin = 0.004f; peb.radiusMax = 0.018f;
            peb.heightBoost = 0.24f;
            peb.colorA = {0.085f, 0.080f, 0.074f}; peb.colorB = {0.215f, 0.200f, 0.175f};
            peb.roughnessMin = 0.54f; peb.roughnessMax = 0.78f; peb.seed = p.seed + 419u;
            b.addMicroScatter(peb);
        }
        if (p.needleCount > 0) {
            Ops::MicroScatterDesc nd{};
            nd.shape = Ops::MicroStampShape::Needle;
            nd.count = p.needleCount; nd.radiusMin = 0.0018f; nd.radiusMax = 0.0032f;
            nd.aspectMin = 7.0f; nd.aspectMax = 14.0f; nd.heightBoost = 0.18f;
            nd.colorA = {0.092f, 0.054f, 0.026f}; nd.colorB = {0.175f, 0.108f, 0.048f};
            nd.roughnessMin = 0.70f; nd.roughnessMax = 0.88f; nd.seed = p.seed + 503u;
            b.addMicroScatter(nd);
        }
        if (p.leafCount > 0) {
            Ops::MicroScatterDesc lf{};
            lf.shape = Ops::MicroStampShape::FallenLeaf;
            lf.count = p.leafCount; lf.radiusMin = 0.012f; lf.radiusMax = 0.026f;
            lf.aspectMin = 1.3f; lf.aspectMax = 1.9f; lf.heightBoost = 0.15f;
            lf.colorA = {0.115f, 0.058f, 0.024f}; lf.colorB = {0.210f, 0.125f, 0.042f};
            lf.roughnessMin = 0.66f; lf.roughnessMax = 0.86f; lf.seed = p.seed + 601u;
            b.addMicroScatter(lf);
        }
        if (p.twigCount > 0) {
            Ops::MicroScatterDesc tw{};
            tw.shape = Ops::MicroStampShape::Twig;
            tw.count = p.twigCount; tw.radiusMin = 0.004f; tw.radiusMax = 0.0075f;
            tw.aspectMin = 6.0f; tw.aspectMax = 12.0f; tw.heightBoost = 0.24f;
            tw.colorA = {0.062f, 0.046f, 0.032f}; tw.colorB = {0.118f, 0.092f, 0.064f};
            tw.roughnessMin = 0.82f; tw.roughnessMax = 0.94f; tw.seed = p.seed + 719u;
            b.addMicroScatter(tw);
        }

        b.applySlopeBlur(1.4f, Ops::SlopeBlurMode::Min, 0.45f)
         .bakeDerivedMaps({.normalStrength = p.normalStrength, .aoStrength = 0.76f, .aoBakeIntoAlbedo = 0.18f})
         .addWeathering({.edgeWearStrength = 0.06f, .edgeRoughnessDrop = 0.04f, .seed = p.seed});

        if (p.puddleLevel > 0.01f) {
            b.addWetPuddles(p.puddleLevel, 0.14f);
        }
        return b.build();
    }

    // -------------------------------------------------------------------------
    // 3. Snow Crust & Wind-Rippled Desert Sand
    // -------------------------------------------------------------------------
    inline MaterialMaps generateSnowCrust(uint32_t size = 1024u, uint32_t seed = 809u) {
        return MaterialBuilder(size, seed)
            .baseSurface([seed](float u, float v, MaterialSample& s) {
                const glm::vec2 w = Noise::periodicCurlWarp(u, v, 3, 3, 3, 0.055f, seed);
                const float drift = Noise::periodicFbm(u + w.x, v + w.y, 4, 8, 4, seed + 19u);
                const float crust = Noise::periodicRidgedRotated(u, v, 10, 3, seed + 37u, 1.4f);
                const float glint = Noise::periodicMicroGrain(u, v, 210, seed + 71u);
                const float sparkle = Noise::smoothstep(0.79f, 0.94f, glint);

                s.height        = std::clamp(0.32f + 0.44f * drift + 0.16f * crust + 0.08f * glint, 0.0f, 1.0f);
                s.albedo        = glm::mix(glm::vec3(0.62f, 0.70f, 0.80f), glm::vec3(0.86f, 0.90f, 0.95f), s.height);
                s.roughness     = std::clamp(0.56f - 0.36f * sparkle - 0.08f * crust, 0.12f, 0.78f);
                s.specularLevel = 0.55f + 0.35f * sparkle;
                s.clearcoat     = sparkle * 0.45f;
                s.clearcoatRoughness = 0.08f;
                s.subsurface    = 0.42f;
            })
            .bakeDerivedMaps({.normalStrength = 4.2f, .aoStrength = 0.42f, .aoBakeIntoAlbedo = 0.08f})
            .build();
    }

    inline MaterialMaps generateDesertSandRipples(uint32_t size = 1024u, uint32_t seed = 823u) {
        return MaterialBuilder(size, seed)
            .baseSurface([seed](float u, float v, MaterialSample& s) {
                const float macro = Noise::periodicFbmRotated(u, v, 3, 3, seed + 11u);
                const float ripple = Noise::periodicOrientedWave(u, v, 2, 18, 0.65f, seed + 29u);
                const float sharpR = std::pow(ripple, 1.35f);
                const float grain  = Noise::periodicMicroGrain(u, v, 220, seed + 61u);
                const float quartz = Noise::smoothstep(0.80f, 0.95f, grain);

                s.height        = std::clamp(0.24f + 0.52f * sharpR + 0.16f * macro + 0.08f * grain, 0.0f, 1.0f);
                s.albedo        = glm::mix(glm::vec3(0.28f, 0.20f, 0.11f), glm::vec3(0.46f, 0.35f, 0.20f), sharpR * 0.65f + macro * 0.35f);
                s.albedo       *= (0.90f + 0.20f * grain);
                s.roughness     = std::clamp(0.82f - 0.34f * quartz, 0.34f, 0.94f);
                s.specularLevel = 0.48f + 0.30f * quartz;
            })
            .bakeDerivedMaps({.normalStrength = 5.4f, .aoStrength = 0.52f, .aoBakeIntoAlbedo = 0.12f})
            .build();
    }

    // -------------------------------------------------------------------------
    // Curated Terrain Presets
    // -------------------------------------------------------------------------
    inline MaterialMaps meadowTurf(uint32_t size = 1024u, uint32_t seed = 101u)       { return generateTurf(size, {.seed = seed}); }
    inline MaterialMaps drySavannaTurf(uint32_t size = 1024u, uint32_t seed = 109u) {
        return generateTurf(size, {
            .soilDark = {0.065f, 0.046f, 0.026f}, .soilLight = {0.145f, 0.108f, 0.064f},
            .grassShadow = {0.085f, 0.072f, 0.028f}, .grassMid = {0.148f, 0.122f, 0.044f},
            .grassSun = {0.215f, 0.175f, 0.066f}, .dryTip = {0.285f, 0.238f, 0.098f},
            .coverage = 0.64f, .strawCount = 360, .seed = seed
        });
    }
    inline MaterialMaps deepVelvetMoss(uint32_t size = 1024u, uint32_t seed = 127u) {
        return generateTurf(size, {
            .grassShadow = {0.018f, 0.048f, 0.014f}, .grassMid = {0.042f, 0.096f, 0.024f},
            .grassSun = {0.082f, 0.145f, 0.036f}, .dryTip = {0.115f, 0.158f, 0.048f},
            .coverage = 0.94f, .mossiness = 0.92f, .strawCount = 120, .normalStrength = 7.4f, .seed = seed
        });
    }
    inline MaterialMaps dirtTrail(uint32_t size = 1024u, uint32_t seed = 307u)        { return generateSoil(size, {.pebbleCount = 420, .needleCount = 100, .seed = seed}); }
    inline MaterialMaps forestMossLitter(uint32_t size = 1024u, uint32_t seed = 203u) {
        return generateSoil(size, {
            .darkColor = {0.024f, 0.018f, 0.012f}, .midColor = {0.056f, 0.078f, 0.028f},
            .dryTopColor = {0.082f, 0.126f, 0.038f}, .pebbleCount = 60,
            .needleCount = 520, .leafCount = 44, .twigCount = 44, .seed = seed
        });
    }
    inline MaterialMaps wetMudPuddles(uint32_t size = 1024u, uint32_t seed = 331u) {
        return generateSoil(size, {
            .darkColor = {0.024f, 0.018f, 0.012f}, .midColor = {0.068f, 0.052f, 0.034f},
            .dryTopColor = {0.105f, 0.082f, 0.056f}, .puddleLevel = 0.44f,
            .pebbleCount = 160, .twigCount = 24, .normalStrength = 6.8f, .seed = seed
        });
    }
    inline MaterialMaps crackedDryEarth(uint32_t size = 1024u, uint32_t seed = 349u) {
        return generateSoil(size, {
            .darkColor = {0.062f, 0.044f, 0.028f}, .midColor = {0.165f, 0.126f, 0.084f},
            .dryTopColor = {0.228f, 0.184f, 0.128f}, .crackAmount = 0.92f,
            .pebbleCount = 90, .normalStrength = 8.4f, .seed = seed
        });
    }
    inline MaterialMaps volcanicAsh(uint32_t size = 1024u, uint32_t seed = 379u) {
        return generateSoil(size, {
            .darkColor = {0.016f, 0.017f, 0.020f}, .midColor = {0.042f, 0.044f, 0.048f},
            .dryTopColor = {0.075f, 0.076f, 0.082f}, .pebbleCount = 260,
            .normalStrength = 7.2f, .seed = seed
        });
    }

} // namespace Lynn::ProcTex::Terrain
