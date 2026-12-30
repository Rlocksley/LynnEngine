#pragma once

#include "../ProcTexBuilder.hpp"
#include "../ProcTexPatterns.hpp"
#include "ProcTexCraft.hpp"
#include "ProcTexGeometry.hpp"
#include "ProcTexGeology.hpp"

namespace Lynn::ProcTex::Stylized {

    // -------------------------------------------------------------------------
    // 1. General Composable Style Modifiers (plug into MaterialBuilder::applyStyle!)
    // -------------------------------------------------------------------------
    inline void applyAstralGilding(MaterialMaps& maps, float convexThreshold = 0.60f,
                                   glm::vec3 goldColor = {0.95f, 0.75f, 0.30f}) {
        const FloatImage1 curv = Ops::computeCurvatureMultiScale(maps.heightMap, maps.tileable);
        for (size_t i = 0; i < maps.albedo.data.size(); ++i) {
            const float g = Noise::smoothstep(convexThreshold, convexThreshold + 0.22f, curv.data[i]);
            if (g > 0.01f) {
                maps.albedo.data[i]    = glm::vec4(glm::mix(glm::vec3(maps.albedo.data[i]), goldColor, g * 0.85f), maps.albedo.data[i].a);
                maps.metallic.data[i]  = glm::mix(maps.metallic.data[i], 0.96f, g);
                maps.roughness.data[i] = glm::mix(maps.roughness.data[i], 0.14f, g);
            }
        }
    }

    inline void applyNeonCreviceVeins(MaterialMaps& maps, glm::vec3 hdrColor = {0.18f, 2.20f, 3.00f},
                                      float heightCutoff = 0.26f) {
        for (size_t i = 0; i < maps.heightMap.data.size(); ++i) {
            const float vein = 1.0f - Noise::smoothstep(heightCutoff * 0.5f, heightCutoff, maps.heightMap.data[i]);
            if (vein > 0.01f) {
                maps.emission.data[i] += glm::vec4(hdrColor * vein, 0.0f);
            }
        }
    }

    inline void applyPainterlyPosterize(MaterialMaps& maps, float steps = 6.0f, float satBoost = 1.25f) {
        for (auto& c : maps.albedo.data) {
            const float luma = c.r * 0.2126f + c.g * 0.7152f + c.b * 0.0722f;
            glm::vec3 rgb = glm::mix(glm::vec3(luma), glm::vec3(c), satBoost);
            rgb = glm::floor(glm::clamp(rgb, 0.0f, 1.0f) * steps + 0.5f) / steps;
            c.r = rgb.r; c.g = rgb.g; c.b = rgb.b;
        }
    }

    // -------------------------------------------------------------------------
    // 2. Bespoke lynn_demo ("The Astral Tesseract") AAA 8-Slot Material Suite
    // -------------------------------------------------------------------------

    // Volcanic obsidian hexagonal mirror floor with conchoidal micro-detail, glassy clearcoat,
    // dark sapphire-violet specular sheen, and crisp recessed HDR cyan-gold energy seams!
    inline MaterialMaps astralObsidianHex(uint32_t size = 1024u, uint32_t seed = 5101u) {
        return MaterialBuilder(size, seed)
            .baseSurface([seed](float u, float v, MaterialSample& s) {
                const auto hex = Patterns::hexGrid(u, v, 6, 0.052f, 0.055f, seed);
                const glm::vec2 cw = Noise::periodicCurlWarp(u, v, 4, 4, 3, 0.05f, seed + 19u);
                const float basalt = Noise::periodicFbmRotated(u + cw.x, v + cw.y, 8, 4, seed + 41u);
                const float frac   = Noise::periodicStressCrack(u, v, 5, 0.04f, 0.022f, 0.66f, seed + 79u);
                const float seam   = 1.0f - hex.mask;

                const glm::vec3 obsA(0.016f, 0.022f, 0.036f);
                const glm::vec3 obsB(0.040f, 0.050f, 0.074f);
                glm::vec3 col = glm::mix(obsA, obsB, hex.cellRand * 0.52f + basalt * 0.48f);
                col *= (1.0f - 0.28f * frac);

                s.albedo             = col;
                s.height             = std::clamp(hex.height * (0.90f + 0.10f * basalt) - 0.20f * frac * hex.mask, 0.0f, 1.0f);
                s.roughness          = std::clamp(glm::mix(0.06f, 0.14f, hex.cellRand) + 0.16f * frac + 0.28f * seam, 0.05f, 0.72f);
                s.metallic           = 0.26f * hex.mask;
                s.specularColor      = glm::mix(glm::vec3(0.76f, 0.90f, 1.00f), glm::vec3(1.00f, 0.84f, 0.56f), hex.cellRand * 0.40f);
                s.specularLevel      = 0.86f;
                s.clearcoat          = 0.94f * hex.mask * (1.0f - frac);
                s.clearcoatRoughness = 0.04f;
                const glm::vec3 seamCol = (hex.cellRand > 0.72f)
                    ? glm::vec3(2.15f, 1.38f, 0.36f) : glm::vec3(0.14f, 1.85f, 2.55f);
                s.emission           = seamCol * seam;
            })
            .addDetailNoise(48, 0.38f, 0.015f)
            .bakeDerivedMaps({.normalStrength = 2.8f, .aoStrength = 0.55f, .aoBakeIntoAlbedo = 0.08f})
            .build();
    }

    // Lathe-turned anisotropic antique gold with finely engraved astronomical dial markings!
    inline MaterialMaps astralTurnedGold(uint32_t size = 1024u, uint32_t seed = 5209u) {
        return MaterialBuilder(size, seed)
            .baseSurface([seed](float u, float v, MaterialSample& s) {
                const auto dial   = Patterns::astronomicalDial(u, v, 24, 96);
                const float brush = Noise::periodicAnisotropicFibers(u, v, 6, 110, 3, seed + 17u, 0);
                const float grain = Noise::periodicMicroGrain(u, v, 110, seed + 43u);

                const glm::vec3 brightGold(0.98f, 0.78f, 0.34f);
                const glm::vec3 darkGroove(0.28f, 0.19f, 0.065f);

                s.albedo             = glm::mix(darkGroove, brightGold * (0.91f + 0.14f * brush), dial.mask);
                s.height             = std::clamp(dial.height + (brush - 0.5f) * 0.04f + (grain - 0.5f) * 0.02f, 0.0f, 1.0f);
                s.roughness          = std::clamp(glm::mix(0.42f, 0.20f + (0.5f - brush) * 0.06f, dial.mask), 0.16f, 0.58f);
                s.metallic           = glm::mix(0.72f, 0.98f, dial.mask);
                s.anisotropyDir      = dial.flowDir;
                s.anisotropyStrength = 0.82f * dial.mask;
            })
            .addDetailNoise(52, 0.32f, 0.015f)
            .bakeDerivedMaps({.normalStrength = 3.0f, .aoStrength = 0.52f, .aoBakeIntoAlbedo = 0.08f})
            .addWeathering({.edgeWearStrength = 0.08f, .edgeRoughnessDrop = 0.03f, .seed = seed})
            .build();
    }

    // Forged Damascus obsidian-titanium with machined architectural seams & silky satin sheen (zero fireflies!)
    inline MaterialMaps astralDamascusTitanium(uint32_t size = 1024u, uint32_t seed = 5303u) {
        return MaterialBuilder(size, seed)
            .baseSurface([seed](float u, float v, MaterialSample& s) {
                const auto panel  = Patterns::runningBond(u, v, 2, 4, 0.018f, 0.018f, 0.032f, 0.0f, seed + 11u);
                const glm::vec2 cw = Noise::periodicCurlWarp(u, v, 3, 3, 3, 0.12f, seed + 29u);
                const float folds  = 0.5f + 0.5f * std::sin((u * 4.0f + cw.x * 8.0f + cw.y * 5.0f) * kTwoPi);
                const float etch   = Noise::smoothstep(0.28f, 0.74f, folds);
                const float grain  = Noise::periodicMicroGrain(u, v, 96, seed + 61u);

                const glm::vec3 darkTi(0.11f, 0.135f, 0.185f);
                const glm::vec3 sheenTi(0.30f, 0.34f, 0.42f);
                const glm::vec3 bronzeSeam(0.52f, 0.36f, 0.18f);

                glm::vec3 col = glm::mix(darkTi, sheenTi, etch * 0.78f + grain * 0.22f);
                col = glm::mix(bronzeSeam * 0.68f, col, panel.mask);

                s.albedo             = col;
                s.height             = std::clamp(panel.height * (0.82f + 0.14f * etch + 0.04f * grain), 0.0f, 1.0f);
                s.roughness          = std::clamp(glm::mix(0.48f, 0.24f + 0.14f * (1.0f - etch), panel.mask), 0.21f, 0.64f);
                s.metallic           = 0.94f;
                s.anisotropyDir      = glm::normalize(glm::vec2(0.85f + cw.x, 0.35f + cw.y));
                s.anisotropyStrength = 0.58f * panel.mask;
            })
            .addDetailNoise(48, 0.35f, 0.018f)
            .bakeDerivedMaps({.normalStrength = 3.1f, .aoStrength = 0.56f, .aoBakeIntoAlbedo = 0.10f})
            .addWeathering({.edgeWearStrength = 0.10f, .edgeRoughnessDrop = 0.03f, .creviceGrimeColor = {0.06f, 0.16f, 0.20f}, .creviceGrimeWeight = 0.20f, .seed = seed})
            .build();
    }

    // Ornate relief-carved antique gold Sacred Mandala alpha-cutout for lynn_demo filigree screens
    inline MaterialMaps astralMandalaFiligree(uint32_t size = 1024u, uint32_t seed = 5407u) {
        return Geometry::generateSacredMandala(size, {
            .petals = 6, .includeFrame = true,
            .metalColor = {0.96f, 0.76f, 0.34f}, .recessColor = {0.42f, 0.26f, 0.09f},
            .roughness = 0.16f, .metallic = 0.96f, .seed = seed
        });
    }

    // Pulsing HDR engraved runic energy conduit strip
    inline MaterialMaps astralRunicConduit(uint32_t size = 512u,
                                           glm::vec3 hdrGlow = {0.22f, 2.35f, 3.10f},
                                           uint32_t seed = 5501u) {
        return MaterialBuilder(size, seed)
            .baseSurface([hdrGlow, seed](float u, float v, MaterialSample& s) {
                const auto tr = Patterns::circuitTraces(u, v, 8, seed);
                const float band = Noise::smoothstep(0.16f, 0.28f, std::abs(u - 0.5f) * 2.0f);
                const float core = 1.0f - band;
                const float runePulse = 0.65f + 0.35f * std::sin(v * 8.0f * kTwoPi);
                const float glow = std::clamp(core * 0.85f + tr.mask * 0.65f, 0.0f, 1.0f) * runePulse;

                s.albedo    = glm::mix(glm::vec3(0.08f, 0.10f, 0.14f), glm::clamp(hdrGlow * 0.4f, 0.0f, 1.0f), glow);
                s.height    = 0.35f + 0.55f * (1.0f - glow);
                s.roughness = glm::mix(0.24f, 0.08f, glow);
                s.metallic  = glm::mix(0.88f, 0.20f, glow);
                s.emission  = hdrGlow * glow;
            })
            .bakeDerivedMaps({.normalStrength = 4.0f, .aoStrength = 0.50f, .aoBakeIntoAlbedo = 0.08f})
            .build();
    }

    // Stylized Cyber-Neon Clearcoat Grid
    inline MaterialMaps cyberNeonGrid(uint32_t size = 1024u, uint32_t seed = 5609u) {
        return Geometry::generateGeometricTiling(size, {
            .kind = Geometry::TilingKind::IslamicOctStar, .cells = 6,
            .tileColorA = {0.025f, 0.020f, 0.048f}, .tileColorB = {0.055f, 0.032f, 0.095f},
            .seamGlowColor = {2.65f, 0.32f, 2.20f}, .seamGlowIntensity = 1.15f,
            .roughness = 0.08f, .metallic = 0.35f, .clearcoat = 0.94f, .seed = seed
        });
    }

} // namespace Lynn::ProcTex::Stylized
