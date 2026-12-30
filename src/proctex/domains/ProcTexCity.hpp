#pragma once

#include "../ProcTexBuilder.hpp"
#include "../ProcTexPatterns.hpp"

namespace Lynn::ProcTex::City {

    // -------------------------------------------------------------------------
    // 1. General Parameterized Urban Asphalt & Wet Road Family
    // -------------------------------------------------------------------------
    struct RoadParams {
        glm::vec3 asphaltDark{0.032f, 0.034f, 0.038f};
        glm::vec3 asphaltLight{0.078f, 0.080f, 0.086f};
        float     crackAmount{0.45f};
        float     puddleLevel{0.36f};       // >0 adds glassy clearcoat rain puddles!
        bool      laneMarkings{false};
        glm::vec3 paintColor{0.82f, 0.64f, 0.14f};
        uint32_t  seed{2101u};
    };

    inline MaterialMaps generateRoadAsphalt(uint32_t size, const RoadParams& p) {
        MaterialBuilder b(size, p.seed);
        b.baseSurface([&](float u, float v, MaterialSample& s) {
            const float macro  = Noise::periodicFbmRotated(u, v, 5, 4, p.seed + 13u);
            const float aggA   = Noise::periodicMicroGrain(u, v, 150, p.seed + 37u);
            const float aggB   = Noise::periodicMicroGrain(u + 0.19f, v + 0.43f, 240, p.seed + 61u);
            const float agg    = 0.55f * aggA + 0.45f * aggB;
            const float crack  = Noise::periodicStressCrack(u, v, 5, 0.08f, 0.042f, 0.56f, p.seed + 97u) * p.crackAmount;

            glm::vec3 col = glm::mix(p.asphaltDark, p.asphaltLight, macro * 0.55f + agg * 0.45f);
            // Tiny pale quartz/granite road aggregate flecks
            col = glm::mix(col, glm::vec3(0.22f, 0.22f, 0.23f), Noise::smoothstep(0.76f, 0.92f, aggB) * 0.32f);
            col *= (1.0f - 0.55f * crack);

            float rough = std::clamp(0.84f - 0.12f * agg + 0.10f * crack, 0.52f, 0.96f);
            float h     = std::clamp((0.35f + 0.30f * macro + 0.35f * agg) * (1.0f - 0.62f * crack), 0.0f, 1.0f);

            if (p.laneMarkings) {
                const float stripe = (1.0f - Noise::smoothstep(0.032f, 0.042f, std::abs(u - 0.5f)))
                                   * Noise::smoothstep(0.15f, 0.20f, std::fmod(v * 2.0f, 1.0f))
                                   * (1.0f - Noise::smoothstep(0.75f, 0.80f, std::fmod(v * 2.0f, 1.0f)));
                const float wear = Noise::smoothstep(0.24f, 0.58f, macro * 0.6f + agg * 0.4f);
                const float pm = stripe * wear;
                col   = glm::mix(col, p.paintColor, pm * 0.92f);
                rough = glm::mix(rough, 0.58f, pm);
                h    += pm * 0.04f;
            }

            s.albedo    = col;
            s.height    = std::clamp(h, 0.0f, 1.0f);
            s.roughness = rough;
        });

        b.bakeDerivedMaps({.normalStrength = 6.2f, .aoStrength = 0.68f, .aoBakeIntoAlbedo = 0.14f});
        if (p.puddleLevel > 0.01f) {
            b.addWetPuddles(p.puddleLevel, 0.16f);
        }
        return b.build();
    }

    // -------------------------------------------------------------------------
    // 2. Architectural Cast Concrete & Sidewalk Slabs
    // -------------------------------------------------------------------------
    struct ConcreteParams {
        glm::vec3 baseColor{0.24f, 0.245f, 0.24f};
        int       panelCols{2};
        int       panelRows{4};
        bool      tieHoles{true};
        float     rainStreaks{0.35f};
        uint32_t  seed{2207u};
    };

    inline MaterialMaps generateConcrete(uint32_t size, const ConcreteParams& p) {
        return MaterialBuilder(size, p.seed)
            .baseSurface([&](float u, float v, MaterialSample& s) {
                const auto pat = Patterns::runningBond(u, v, p.panelCols, p.panelRows, 0.016f, 0.016f, 0.020f, 0.0f, p.seed);
                const float stain = Noise::periodicFbmRotated(u, v, 5, 4, p.seed + 19u);
                const float pore  = Noise::periodicMicroGrain(u, v, 140, p.seed + 43u);
                const float pit   = Noise::smoothstep(0.76f, 0.92f, pore);

                float tieHole = 0.0f;
                if (p.tieHoles) {
                    const float dx1 = std::hypot(pat.localUv.x - 0.20f, pat.localUv.y - 0.50f);
                    const float dx2 = std::hypot(pat.localUv.x - 0.80f, pat.localUv.y - 0.50f);
                    tieHole = 1.0f - Noise::smoothstep(0.026f, 0.038f, std::min(dx1, dx2));
                }

                glm::vec3 col = p.baseColor * (0.86f + 0.24f * pat.cellRand) * (0.84f + 0.30f * stain);
                col *= (1.0f - 0.22f * pit) * (1.0f - 0.45f * tieHole) * (0.62f + 0.38f * pat.mask);

                s.albedo    = col;
                s.height    = std::clamp(pat.height * (0.82f + 0.18f * stain) - 0.24f * pit - 0.42f * tieHole, 0.0f, 1.0f);
                s.roughness = std::clamp(0.82f + 0.12f * pit - 0.10f * stain, 0.58f, 0.96f);
            })
            .bakeDerivedMaps({.normalStrength = 5.4f, .aoStrength = 0.65f, .aoBakeIntoAlbedo = 0.14f})
            .addWeathering({.edgeWearStrength = 0.08f, .rainStreakStrength = p.rainStreaks, .seed = p.seed})
            .build();
    }

    // -------------------------------------------------------------------------
    // 3. Modern Skyscraper Glass Curtain Wall (HDR Lit Office Interiors!)
    // -------------------------------------------------------------------------
    struct FacadeParams {
        int       cols{6};
        int       rows{8};
        glm::vec3 mullionColor{0.14f, 0.16f, 0.19f};
        glm::vec3 glassTint{0.05f, 0.10f, 0.14f};
        glm::vec3 warmRoomColor{1.00f, 0.72f, 0.36f};
        glm::vec3 coolRoomColor{0.34f, 0.78f, 1.00f};
        float     litRoomRatio{0.48f};
        float     emissionStrength{2.4f};
        uint32_t  seed{2311u};
    };

    inline MaterialMaps generateGlassCurtainWall(uint32_t size, const FacadeParams& p) {
        return MaterialBuilder(size, p.seed)
            .baseSurface([&](float u, float v, MaterialSample& s) {
                const auto pan = Patterns::runningBond(u, v, p.cols, p.rows, 0.09f, 0.12f, 0.02f, 0.0f, p.seed);
                const bool isGlass = (pan.mask > 0.5f);
                const float roomRand = pan.cellRand;
                const float isLit = (roomRand < p.litRoomRatio) ? 1.0f : 0.0f;

                if (isGlass) {
                    const float blind = Noise::smoothstep(0.18f, 0.22f, pan.localUv.y + (roomRand - 0.5f) * 0.45f);
                    const float interiorGrad = 0.55f + 0.45f * (1.0f - pan.localUv.y);
                    const glm::vec3 roomCol = ((pan.cellX + pan.cellY * 3) % 3 == 0) ? p.coolRoomColor : p.warmRoomColor;

                    s.albedo             = p.glassTint * (0.85f + 0.30f * roomRand);
                    s.height             = 0.30f;
                    s.roughness          = 0.05f;
                    s.metallic           = 0.12f;
                    s.specularLevel      = 0.92f;
                    s.clearcoat          = 0.95f;
                    s.clearcoatRoughness = 0.04f;
                    s.emission           = roomCol * isLit * blind * interiorGrad * p.emissionStrength;
                } else {
                    const float brush = Noise::periodicAnisotropicFibers(u, v, 8, 96, 2, p.seed + 31u, 0);
                    s.albedo             = p.mullionColor * (0.88f + 0.24f * brush);
                    s.height             = 0.92f;
                    s.roughness          = 0.28f;
                    s.metallic           = 0.92f;
                    s.anisotropyDir      = {0.0f, 1.0f};
                    s.anisotropyStrength = 0.55f;
                }
            })
            .bakeDerivedMaps({.normalStrength = 4.5f, .aoStrength = 0.55f, .aoBakeIntoAlbedo = 0.10f})
            .build();
    }

    // -------------------------------------------------------------------------
    // 4. Industrial Metals (Diamond Plate, Corrugated Steel, Alpha-Cutout Grate)
    // -------------------------------------------------------------------------
    inline MaterialMaps diamondPlateSteel(uint32_t size = 1024u, uint32_t seed = 2411u) {
        return MaterialBuilder(size, seed)
            .baseSurface([seed](float u, float v, MaterialSample& s) {
                const auto dp = Patterns::diamondPlate(u, v, 14);
                const float grime = Noise::periodicFbmRotated(u, v, 8, 4, seed + 17u);
                const float scratch = Noise::periodicMicroGrain(u, v, 160, seed + 43u);

                s.albedo             = glm::mix(glm::vec3(0.22f, 0.24f, 0.27f), glm::vec3(0.56f, 0.59f, 0.63f), dp.mask * 0.65f + 0.35f * scratch) * (0.82f + 0.24f * grime);
                s.height             = dp.height;
                s.roughness          = std::clamp(glm::mix(0.46f, 0.24f, dp.mask) + 0.14f * (1.0f - grime), 0.14f, 0.72f);
                s.metallic           = 0.94f;
                s.anisotropyDir      = dp.flowDir;
                s.anisotropyStrength = 0.38f;
            })
            .bakeDerivedMaps({.normalStrength = 7.2f, .aoStrength = 0.68f, .aoBakeIntoAlbedo = 0.12f})
            .addWeathering({.edgeWearStrength = 0.14f, .edgeRoughnessDrop = 0.08f, .creviceGrimeColor = {0.06f, 0.04f, 0.025f}, .creviceGrimeWeight = 0.35f, .seed = seed})
            .build();
    }

    inline MaterialMaps steelGrateCutout(uint32_t size = 1024u, uint32_t seed = 2459u) {
        return MaterialBuilder(size, seed, /*tileable=*/true, /*alphaCutout=*/true)
            .baseSurface([seed](float u, float v, MaterialSample& s) {
                const auto gr = Patterns::steelGrate(u, v, 10, 10, 0.26f, false);
                const float rust = Noise::periodicFbmRotated(u, v, 10, 4, seed + 23u);
                const float rustM = Noise::smoothstep(0.62f, 0.84f, rust);

                s.albedo    = glm::mix(glm::vec3(0.28f, 0.30f, 0.34f), glm::vec3(0.22f, 0.09f, 0.04f), rustM * 0.55f);
                s.alpha     = gr.mask;
                s.height    = gr.height;
                s.roughness = glm::mix(0.30f, 0.78f, rustM);
                s.metallic  = glm::mix(0.92f, 0.20f, rustM);
            })
            .bakeDerivedMaps({.normalStrength = 6.0f, .aoStrength = 0.55f, .aoBakeIntoAlbedo = 0.10f})
            .dilateAlphaBleed(0.1f, 18)
            .build();
    }

    // Curated City Presets
    inline MaterialMaps wetRainAsphalt(uint32_t size = 1024u, uint32_t seed = 2101u)     { return generateRoadAsphalt(size, {.puddleLevel = 0.56f, .laneMarkings = true, .seed = seed}); }
    inline MaterialMaps dryAsphalt(uint32_t size = 1024u, uint32_t seed = 2129u)         { return generateRoadAsphalt(size, {.puddleLevel = 0.0f, .laneMarkings = false, .seed = seed}); }
    inline MaterialMaps formworkConcrete(uint32_t size = 1024u, uint32_t seed = 2207u)   { return generateConcrete(size, {.seed = seed}); }
    inline MaterialMaps skyscraperGlass(uint32_t size = 1024u, uint32_t seed = 2311u)    { return generateGlassCurtainWall(size, {.seed = seed}); }

} // namespace Lynn::ProcTex::City
