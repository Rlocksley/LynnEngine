#pragma once

#include "../ProcTexBuilder.hpp"
#include "../ProcTexPatterns.hpp"

namespace Lynn::ProcTex::Geometry {

    enum class TilingKind : uint8_t { HexGrid = 0, IslamicOctStar, TruchetConduit };

    struct TilingParams {
        TilingKind kind{TilingKind::HexGrid};
        int        cells{6};
        glm::vec3  tileColorA{0.04f, 0.05f, 0.075f};
        glm::vec3  tileColorB{0.08f, 0.10f, 0.14f};
        glm::vec3  seamGlowColor{0.15f, 1.85f, 2.55f};
        float      seamGlowIntensity{1.0f};
        float      roughness{0.12f};
        float      metallic{0.35f};
        float      clearcoat{0.75f};
        uint32_t   seed{4101u};
    };

    inline MaterialMaps generateGeometricTiling(uint32_t size, const TilingParams& p) {
        return MaterialBuilder(size, p.seed)
            .baseSurface([&](float u, float v, MaterialSample& s) {
                Patterns::PatternSample pat{};
                switch (p.kind) {
                    case TilingKind::HexGrid:
                        pat = Patterns::hexGrid(u, v, p.cells, 0.042f, 0.055f, p.seed); break;
                    case TilingKind::IslamicOctStar:
                        pat = Patterns::octagonalStarGrid(u, v, p.cells, 0.036f, p.seed); break;
                    case TilingKind::TruchetConduit:
                        pat = Patterns::truchetArcs(u, v, p.cells, 0.18f, p.seed); break;
                }
                const float micro = Noise::periodicMicroGrain(u, v, 140, p.seed + 37u);
                const float seam = 1.0f - pat.mask;

                s.albedo             = glm::mix(p.tileColorA, p.tileColorB, pat.cellRand * 0.7f + micro * 0.3f);
                s.height             = pat.height;
                s.roughness          = std::clamp(p.roughness + 0.18f * seam + (micro - 0.5f) * 0.05f, 0.04f, 0.90f);
                s.metallic           = glm::mix(p.metallic, 0.85f, (p.kind == TilingKind::TruchetConduit) ? pat.mask : 0.0f);
                s.clearcoat          = p.clearcoat * pat.mask;
                s.clearcoatRoughness = 0.04f;
                s.anisotropyDir      = pat.flowDir;
                s.anisotropyStrength = 0.45f * pat.mask;
                if (p.seamGlowIntensity > 0.01f) {
                    const float glowMask = (p.kind == TilingKind::TruchetConduit) ? pat.mask : seam;
                    s.emission = p.seamGlowColor * glowMask * p.seamGlowIntensity;
                }
            })
            .bakeDerivedMaps({.normalStrength = 6.2f, .aoStrength = 0.65f, .aoBakeIntoAlbedo = 0.10f})
            .build();
    }

    // High-resolution relief-carved alpha-cutout Sacred Geometry Mandala (casts crisp RT shadow lace!)
    struct MandalaParams {
        int       petals{6};
        bool      includeFrame{true};
        glm::vec3 metalColor{0.92f, 0.72f, 0.32f};
        glm::vec3 recessColor{0.42f, 0.28f, 0.10f};
        float     roughness{0.16f};
        float     metallic{0.96f};
        uint32_t  seed{4201u};
    };

    inline MaterialMaps generateSacredMandala(uint32_t size, const MandalaParams& p) {
        return MaterialBuilder(size, p.seed, /*tileable=*/false, /*alphaCutout=*/true)
            .baseSurface([&](float u, float v, MaterialSample& s) {
                const auto m = Patterns::sacredMandala(u, v, p.petals, p.includeFrame);
                const float brush = Noise::periodicMicroGrain(u, v, 150, p.seed + 19u);
                const float filigree = Noise::periodicFbmRotated(u, v, 24, 3, p.seed + 43u);

                s.albedo             = glm::mix(p.recessColor, p.metalColor, 0.35f + 0.65f * m.height) * (0.90f + 0.18f * brush);
                s.alpha              = m.mask;
                s.height             = m.height;
                s.roughness          = std::clamp(p.roughness + (1.0f - m.height) * 0.18f + (filigree - 0.5f) * 0.06f, 0.08f, 0.65f);
                s.metallic           = p.metallic;
                s.anisotropyDir      = m.flowDir;
                s.anisotropyStrength = 0.58f;
            })
            .bakeDerivedMaps({.normalStrength = 7.5f, .aoStrength = 0.72f, .aoBakeIntoAlbedo = 0.14f})
            .addWeathering({.edgeWearStrength = 0.14f, .edgeRoughnessDrop = 0.05f, .seed = p.seed})
            .dilateAlphaBleed(0.12f, 22)
            .build();
    }

    // Thin-film Airy interference dichroic metal (gold -> magenta -> cyan specular & albedo sweep!)
    inline MaterialMaps generateThinFilmMetal(uint32_t size = 1024u, float baseOpdNm = 520.0f, uint32_t seed = 4309u) {
        return MaterialBuilder(size, seed)
            .baseSurface([baseOpdNm, seed](float u, float v, MaterialSample& s) {
                const glm::vec2 cw = Noise::periodicCurlWarp(u, v, 4, 4, 3, 0.12f, seed);
                const float wave   = Noise::periodicFbmRotated(u + cw.x, v + cw.y, 5, 4, seed + 17u);
                const float facet  = Noise::periodicWorley(u, v, 10, 10, seed + 53u, 0.78f).cellId;
                const glm::vec3 irid = Noise::thinFilmSpectralRgb(baseOpdNm + 240.0f * wave + 110.0f * facet);

                s.albedo             = glm::mix(glm::vec3(0.62f, 0.72f, 0.88f), irid, 0.68f);
                s.specularColor      = irid;
                s.specularLevel      = 0.95f;
                s.height             = 0.45f + 0.35f * wave + 0.20f * facet;
                s.roughness          = std::clamp(0.08f + 0.10f * (1.0f - wave), 0.05f, 0.26f);
                s.metallic           = 0.96f;
                s.clearcoat          = 0.75f;
                s.clearcoatRoughness = 0.05f;
                s.anisotropyDir      = glm::normalize(glm::vec2(std::cos(wave * kTwoPi), std::sin(wave * kTwoPi)));
                s.anisotropyStrength = 0.62f;
            })
            .bakeDerivedMaps({.normalStrength = 2.6f, .aoStrength = 0.32f, .aoBakeIntoAlbedo = 0.05f})
            .build();
    }

    // Curated Geometry Presets
    inline MaterialMaps hexCircuitTiling(uint32_t size = 1024u, uint32_t seed = 4101u)  { return generateGeometricTiling(size, {.kind = TilingKind::HexGrid, .cells = 6, .seed = seed}); }
    inline MaterialMaps islamicStarTile(uint32_t size = 1024u, uint32_t seed = 4127u)   {
        return generateGeometricTiling(size, {
            .kind = TilingKind::IslamicOctStar, .cells = 4,
            .tileColorA = {0.06f, 0.16f, 0.26f}, .tileColorB = {0.86f, 0.68f, 0.28f},
            .seamGlowColor = {0.95f, 0.72f, 0.24f}, .seamGlowIntensity = 0.0f,
            .roughness = 0.18f, .metallic = 0.55f, .clearcoat = 0.85f, .seed = seed
        });
    }
    inline MaterialMaps truchetConduit(uint32_t size = 1024u, uint32_t seed = 4159u)    { return generateGeometricTiling(size, {.kind = TilingKind::TruchetConduit, .cells = 6, .seamGlowColor = {1.8f, 0.45f, 2.2f}, .seamGlowIntensity = 1.0f, .seed = seed}); }
    inline MaterialMaps sacredGoldMandala(uint32_t size = 1024u, uint32_t seed = 4201u) { return generateSacredMandala(size, {.seed = seed}); }

} // namespace Lynn::ProcTex::Geometry
