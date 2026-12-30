#pragma once

#include "../ProcTexBuilder.hpp"
#include "../ProcTexPatterns.hpp"

namespace Lynn::ProcTex::Craft {

    // -------------------------------------------------------------------------
    // 1. General Parameterized Masonry / Brick / Ashlar / Cobblestone Family
    // -------------------------------------------------------------------------
    struct MasonryParams {
        glm::vec3 stoneA{0.18f, 0.17f, 0.16f};
        glm::vec3 stoneB{0.28f, 0.26f, 0.23f};
        glm::vec3 mortarColor{0.08f, 0.078f, 0.072f};
        int       cols{4};
        int       rows{8};
        float     mortarX{0.045f};
        float     mortarY{0.065f};
        float     bevel{0.06f};
        float     slopeBlurPx{2.2f};
        uint32_t  seed{3101u};
    };

    inline MaterialMaps generateMasonry(uint32_t size, const MasonryParams& p) {
        return MaterialBuilder(size, p.seed)
            .baseSurface([&](float u, float v, MaterialSample& s) {
                const glm::vec2 w = Noise::domainWarp(u, v, 8, 8, 2, 0.008f, p.seed);
                const auto pat = Patterns::runningBond(u + w.x, v + w.y, p.cols, p.rows, p.mortarX, p.mortarY, p.bevel, 0.5f, p.seed + 11u);
                const float grain = Noise::periodicFbmRotated(u, v, 14, 4, p.seed + 31u);
                const float grit  = Noise::periodicMicroGrain(u, v, 140, p.seed + 59u);

                glm::vec3 st = glm::mix(p.stoneA, p.stoneB, pat.cellRand * 0.65f + grain * 0.35f);
                st = Noise::applyNaturalColorShift(st, (pat.cellRand - 0.5f) * 0.6f, 0.85f + 0.30f * grit, 0.94f);
                const glm::vec3 mort = p.mortarColor * (0.82f + 0.36f * grit);

                s.albedo    = glm::mix(mort, st, pat.mask);
                s.height    = std::clamp(pat.height * (0.76f + 0.24f * grain) + (grit - 0.5f) * 0.08f, 0.0f, 1.0f);
                s.roughness = glm::mix(0.94f, std::clamp(0.76f - 0.14f * grain, 0.52f, 0.92f), pat.mask);
            })
            .applySlopeBlur(p.slopeBlurPx, Ops::SlopeBlurMode::Min, 0.50f)
            .bakeDerivedMaps({.normalStrength = 7.6f, .aoStrength = 0.78f, .aoBakeIntoAlbedo = 0.18f})
            .addWeathering({.edgeWearStrength = 0.10f, .edgeRoughnessDrop = 0.05f, .seed = p.seed})
            .build();
    }

    // -------------------------------------------------------------------------
    // 2. General Wood Planks & Herringbone Parquet Family (Anisotropic Grain!)
    // -------------------------------------------------------------------------
    struct WoodParams {
        glm::vec3 lightWood{0.24f, 0.14f, 0.072f};
        glm::vec3 darkWood{0.095f, 0.052f, 0.026f};
        bool      herringbone{false};
        int       planksX{2};
        int       planksY{8};
        float     varnishClearcoat{0.25f};
        uint32_t  seed{3203u};
    };

    inline MaterialMaps generateWood(uint32_t size, const WoodParams& p) {
        return MaterialBuilder(size, p.seed)
            .baseSurface([&](float u, float v, MaterialSample& s) {
                const auto pat = p.herringbone
                    ? Patterns::herringbone(u, v, std::max(4, p.planksY), 0.035f, p.seed)
                    : Patterns::runningBond(u, v, p.planksX, p.planksY, 0.014f, 0.032f, 0.028f, 0.37f, p.seed);

                const float along  = (std::abs(pat.flowDir.x) > 0.5f) ? pat.localUv.x : pat.localUv.y;
                const float across = (std::abs(pat.flowDir.x) > 0.5f) ? pat.localUv.y : pat.localUv.x;
                const float warp   = Noise::periodicFbm(u + pat.cellRand, v + pat.cellRand * 0.7f, 6, 6, 3, p.seed + 29u);
                const float rings  = 0.5f + 0.5f * std::sin((across * 14.0f + warp * 4.5f + pat.cellRand * 10.0f) * kTwoPi);
                const float fibers = Noise::periodicAnisotropicFibers(along, across, 12, 96, 3, p.seed + 61u, 0);

                glm::vec3 col = glm::mix(p.darkWood, p.lightWood, rings * 0.58f + fibers * 0.42f);
                col = Noise::applyNaturalColorShift(col, (pat.cellRand - 0.5f) * 0.45f, 0.86f + 0.28f * pat.cellRand, 0.96f);
                col *= (0.28f + 0.72f * pat.mask);

                s.albedo             = col;
                s.height             = std::clamp(pat.height * (0.80f + 0.12f * rings + 0.08f * fibers), 0.0f, 1.0f);
                s.roughness          = glm::mix(0.88f, std::clamp(0.56f - 0.14f * rings - 0.22f * p.varnishClearcoat, 0.18f, 0.88f), pat.mask);
                s.clearcoat          = p.varnishClearcoat * pat.mask;
                s.clearcoatRoughness = 0.10f;
                s.anisotropyDir      = pat.flowDir;
                s.anisotropyStrength = 0.42f * pat.mask;
            })
            .bakeDerivedMaps({.normalStrength = 5.4f, .aoStrength = 0.70f, .aoBakeIntoAlbedo = 0.14f})
            .build();
    }

    // -------------------------------------------------------------------------
    // 3. General Textiles, Weaves & Anisotropic Carbon Fiber Family
    // -------------------------------------------------------------------------
    struct TextileParams {
        glm::vec3 warpColor{0.18f, 0.24f, 0.36f};
        glm::vec3 weftColor{0.14f, 0.18f, 0.28f};
        Patterns::WeaveStyle style{Patterns::WeaveStyle::Twill2x2};
        int       threadCount{48};
        float     metallic{0.0f};
        float     roughness{0.80f};
        float     anisotropy{0.55f};
        float     clearcoat{0.0f};
        uint32_t  seed{3301u};
    };

    inline MaterialMaps generateTextile(uint32_t size, const TextileParams& p) {
        return MaterialBuilder(size, p.seed)
            .baseSurface([&](float u, float v, MaterialSample& s) {
                const auto wv = Patterns::textileWeave(u, v, p.threadCount, p.threadCount, p.style, 0.06f);
                const float fuzz = Noise::periodicMicroGrain(u, v, 140, p.seed + 19u);
                const glm::vec3 base = (wv.cellRand < 0.5f) ? p.warpColor : p.weftColor;

                s.albedo             = base * (0.76f + 0.34f * wv.height) * (0.90f + 0.20f * fuzz);
                s.height             = wv.height;
                s.roughness          = std::clamp(p.roughness + (1.0f - wv.height) * 0.16f, 0.10f, 0.98f);
                s.metallic           = p.metallic;
                s.anisotropyDir      = wv.flowDir;
                s.anisotropyStrength = p.anisotropy;
                s.clearcoat          = p.clearcoat;
                s.clearcoatRoughness = 0.06f;
            })
            .bakeDerivedMaps({.normalStrength = 4.6f, .aoStrength = 0.62f, .aoBakeIntoAlbedo = 0.14f})
            .build();
    }

    // -------------------------------------------------------------------------
    // 4. General Machined, Turned, Brushed & Forged Anisotropic Metal Family
    // -------------------------------------------------------------------------
    enum class MetalFinish : uint8_t { LinearBrushed = 0, RadialTurned, ForgedDamascus, HammeredPatina };

    struct MetalParams {
        glm::vec3   baseColor{0.92f, 0.72f, 0.32f};
        glm::vec3   secondaryColor{0.58f, 0.44f, 0.20f};
        glm::vec3   patinaColor{0.12f, 0.42f, 0.36f};
        MetalFinish finish{MetalFinish::LinearBrushed};
        float       roughness{0.18f};
        float       anisotropy{0.78f};
        float       patinaAmount{0.0f};
        uint32_t    seed{3407u};
    };

    inline MaterialMaps generateMachinedMetal(uint32_t size, const MetalParams& p) {
        MaterialBuilder b(size, p.seed);
        b.baseSurface([&](float u, float v, MaterialSample& s) {
            float h = 0.5f, patM = 0.0f;
            glm::vec3 col = p.baseColor;
            float r = p.roughness;
            glm::vec2 flow(1.0f, 0.0f);

            switch (p.finish) {
                case MetalFinish::LinearBrushed: {
                    const float streak = Noise::periodicAnisotropicFibers(u, v, 10, 140, 3, p.seed + 13u, 0);
                    const float micro  = Noise::periodicMicroGrain(u, v, 180, p.seed + 41u);
                    h   = 0.40f + 0.45f * streak + 0.15f * micro;
                    col = glm::mix(p.secondaryColor, p.baseColor, 0.55f + 0.45f * streak);
                    r   = std::clamp(p.roughness + (0.5f - streak) * 0.10f, 0.06f, 0.65f);
                    flow = {1.0f, 0.0f};
                    break;
                }
                case MetalFinish::RadialTurned: {
                    const float dx = u - 0.5f, dy = v - 0.5f;
                    const float rad = std::sqrt(dx * dx + dy * dy);
                    const float rings = 0.5f + 0.5f * std::sin(rad * 260.0f + Noise::periodicFbmRotated(u, v, 8, 2, p.seed + 19u) * 3.0f);
                    const float fine  = Noise::periodicMicroGrain(u, v, 160, p.seed + 53u);
                    h   = 0.45f + 0.40f * rings + 0.15f * fine;
                    col = glm::mix(p.secondaryColor, p.baseColor, 0.60f + 0.40f * rings);
                    r   = std::clamp(p.roughness + (0.5f - rings) * 0.08f, 0.06f, 0.55f);
                    flow = (rad > 1e-4f) ? glm::vec2(-dy / rad, dx / rad) : glm::vec2(1.0f, 0.0f);
                    break;
                }
                case MetalFinish::ForgedDamascus: {
                    const glm::vec2 cw = Noise::periodicCurlWarp(u, v, 4, 4, 4, 0.16f, p.seed + 17u);
                    const float folds  = 0.5f + 0.5f * std::sin((u * 6.0f + cw.x * 14.0f + cw.y * 9.0f) * kTwoPi);
                    const float etch   = Noise::smoothstep(0.28f, 0.72f, folds);
                    const float grain  = Noise::periodicMicroGrain(u, v, 160, p.seed + 71u);
                    h    = 0.35f + 0.48f * etch + 0.17f * grain;
                    col  = glm::mix(p.secondaryColor, p.baseColor, etch);
                    r    = std::clamp(glm::mix(p.roughness + 0.16f, p.roughness, etch), 0.08f, 0.65f);
                    flow = glm::normalize(glm::vec2(0.8f + cw.x, 0.4f + cw.y));
                    break;
                }
                case MetalFinish::HammeredPatina: {
                    const auto w = Noise::periodicWorley(u, v, 14, 14, p.seed + 23u, 0.85f);
                    const float dent = Noise::smoothstep(0.05f, 0.65f, w.f1);
                    const float ox   = Noise::periodicFbmRotated(u, v, 7, 4, p.seed + 67u);
                    patM = Noise::smoothstep(0.68f - p.patinaAmount * 0.38f, 0.86f - p.patinaAmount * 0.22f, ox + (1.0f - dent) * 0.25f) * p.patinaAmount;
                    h    = 0.30f + 0.55f * dent + 0.15f * ox;
                    col  = glm::mix(p.baseColor * (0.85f + 0.25f * dent), p.patinaColor, patM);
                    r    = std::clamp(glm::mix(p.roughness + 0.12f * (1.0f - dent), 0.84f, patM), 0.10f, 0.94f);
                    break;
                }
            }

            s.albedo             = col;
            s.height             = h;
            s.roughness          = r;
            s.metallic           = glm::mix(0.96f, 0.14f, patM);
            s.anisotropyDir      = flow;
            s.anisotropyStrength = p.anisotropy * (1.0f - patM);
        });

        return b.bakeDerivedMaps({.normalStrength = (p.finish == MetalFinish::HammeredPatina) ? 5.2f : 2.2f,
                                  .aoStrength = 0.48f, .aoBakeIntoAlbedo = 0.08f})
                .build();
    }

    // -------------------------------------------------------------------------
    // 5. Electronic PCB Circuit Board
    // -------------------------------------------------------------------------
    inline MaterialMaps electronicPcb(uint32_t size = 1024u, bool glowingPulses = false, uint32_t seed = 3511u) {
        return MaterialBuilder(size, seed)
            .baseSurface([glowingPulses, seed](float u, float v, MaterialSample& s) {
                const auto tr = Patterns::circuitTraces(u, v, 14, seed);
                const float weave = Patterns::textileWeave(u, v, 64, 64, Patterns::WeaveStyle::Plain, 0.05f).height;
                const glm::vec3 maskCol(0.022f, 0.125f, 0.068f);
                const glm::vec3 goldTrace(0.88f, 0.68f, 0.26f);

                s.albedo             = glm::mix(maskCol * (0.86f + 0.26f * weave), goldTrace, tr.mask);
                s.height             = tr.height;
                s.roughness          = glm::mix(0.32f, 0.16f, tr.mask);
                s.metallic           = glm::mix(0.05f, 0.95f, tr.mask);
                s.clearcoat          = 0.65f * (1.0f - tr.mask);
                s.clearcoatRoughness = 0.08f;
                s.anisotropyDir      = tr.flowDir;
                s.anisotropyStrength = 0.55f * tr.mask;
                if (glowingPulses && tr.cellRand > 0.62f) {
                    s.emission = glm::vec3(0.15f, 1.95f, 2.65f) * tr.mask;
                }
            })
            .bakeDerivedMaps({.normalStrength = 4.2f, .aoStrength = 0.55f, .aoBakeIntoAlbedo = 0.10f})
            .build();
    }

    // Curated Craft Presets
    inline MaterialMaps urbanBrick(uint32_t size = 1024u, uint32_t seed = 3101u) {
        return generateMasonry(size, {
            .stoneA = {0.22f, 0.072f, 0.042f}, .stoneB = {0.36f, 0.125f, 0.068f},
            .mortarColor = {0.22f, 0.21f, 0.19f}, .cols = 4, .rows = 10, .seed = seed
        });
    }
    inline MaterialMaps castleAshlar(uint32_t size = 1024u, uint32_t seed = 3137u)      { return generateMasonry(size, {.cols = 3, .rows = 6, .seed = seed}); }
    inline MaterialMaps weatheredOakPlanks(uint32_t size = 1024u, uint32_t seed = 3203u){ return generateWood(size, {.seed = seed}); }
    inline MaterialMaps herringboneParquet(uint32_t size = 1024u, uint32_t seed = 3217u){ return generateWood(size, {.lightWood = {0.32f, 0.19f, 0.085f}, .darkWood = {0.14f, 0.075f, 0.032f}, .herringbone = true, .planksY = 6, .varnishClearcoat = 0.72f, .seed = seed}); }
    inline MaterialMaps carbonFiberTwill(uint32_t size = 1024u, uint32_t seed = 3313u)  {
        return generateTextile(size, {
            .warpColor = {0.065f, 0.070f, 0.080f}, .weftColor = {0.045f, 0.048f, 0.056f},
            .style = Patterns::WeaveStyle::Twill2x2, .threadCount = 36, .metallic = 0.35f,
            .roughness = 0.26f, .anisotropy = 0.85f, .clearcoat = 0.88f, .seed = seed
        });
    }
    inline MaterialMaps royalVelvet(uint32_t size = 1024u, uint32_t seed = 3329u)       { return generateTextile(size, {.warpColor = {0.34f, 0.045f, 0.085f}, .weftColor = {0.24f, 0.030f, 0.062f}, .style = Patterns::WeaveStyle::Plain, .threadCount = 72, .roughness = 0.90f, .anisotropy = 0.35f, .seed = seed}); }
    inline MaterialMaps turnedGold(uint32_t size = 1024u, uint32_t seed = 3407u)        { return generateMachinedMetal(size, {.finish = MetalFinish::RadialTurned, .roughness = 0.15f, .anisotropy = 0.88f, .seed = seed}); }
    inline MaterialMaps brushedTitanium(uint32_t size = 1024u, uint32_t seed = 3413u)   { return generateMachinedMetal(size, {.baseColor = {0.56f, 0.59f, 0.64f}, .secondaryColor = {0.36f, 0.39f, 0.44f}, .finish = MetalFinish::LinearBrushed, .roughness = 0.20f, .anisotropy = 0.84f, .seed = seed}); }
    inline MaterialMaps damascusSteel(uint32_t size = 1024u, uint32_t seed = 3433u)     { return generateMachinedMetal(size, {.baseColor = {0.48f, 0.50f, 0.55f}, .secondaryColor = {0.14f, 0.16f, 0.20f}, .finish = MetalFinish::ForgedDamascus, .roughness = 0.18f, .anisotropy = 0.72f, .seed = seed}); }
    inline MaterialMaps agedCopperPatina(uint32_t size = 1024u, uint32_t seed = 3449u)  { return generateMachinedMetal(size, {.baseColor = {0.78f, 0.38f, 0.22f}, .patinaColor = {0.14f, 0.46f, 0.38f}, .finish = MetalFinish::HammeredPatina, .roughness = 0.24f, .anisotropy = 0.25f, .patinaAmount = 0.68f, .seed = seed}); }

} // namespace Lynn::ProcTex::Craft
