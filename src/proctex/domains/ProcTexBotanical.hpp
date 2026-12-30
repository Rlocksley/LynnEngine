#pragma once

#include "../ProcTexBuilder.hpp"
#include <algorithm>
#include <cmath>

namespace Lynn::ProcTex::Botanical {

    // -------------------------------------------------------------------------
    // 1. General Parameterized Species-Accurate Tree Bark Family
    // -------------------------------------------------------------------------
    struct BarkParams {
        glm::vec3 creviceColor{0.020f, 0.014f, 0.010f};
        glm::vec3 innerColor{0.102f, 0.062f, 0.036f};
        glm::vec3 ridgeColor{0.155f, 0.125f, 0.095f};
        glm::vec3 mossColor{0.046f, 0.088f, 0.030f};
        int       ridgeFreqX{18};
        int       ridgeFreqY{4};
        float     crossCrackWeight{0.25f};
        bool      horizontalPapery{false};  // Birch / Cherry horizontal lenticels
        float     mossAmount{0.28f};
        int       lichenCount{32};
        float     normalStrength{8.4f};
        uint32_t  seed{509u};
    };

    inline MaterialMaps generateBark(uint32_t size, const BarkParams& p) {
        MaterialBuilder b(size, p.seed);
        b.baseSurface([&](float u, float v, MaterialSample& s) {
            if (p.horizontalPapery) {
                const float peelWarp  = (Noise::periodicFbm(u, v, 4, 8, 3, p.seed) - 0.5f) * 0.035f;
                const float paper     = Noise::periodicFbm(u, v + peelWarp, 6, 22, 4, p.seed + 23u);
                const float strip     = Noise::periodicAnisotropicFibers(u, v + peelWarp * 0.5f, 8, 96, 3, p.seed + 31u, 0);
                const float micro     = Noise::periodicMicroGrain(u, v, 152, p.seed + 37u);
                const float lentN     = Noise::periodicAnisotropicFibers(u, v + peelWarp * 0.6f, 8, 72, 3, p.seed + 47u, 0);
                const float lentGate  = Noise::periodicFbm(u, v, 6, 14, 2, p.seed + 59u);
                const float lenticel  = Noise::smoothstep(0.65f, 0.74f, lentN) * Noise::smoothstep(0.32f, 0.70f, lentGate);
                const float curlEdge  = Noise::smoothstep(0.63f, 0.72f, paper) * (1.0f - Noise::smoothstep(0.72f, 0.78f, paper));

                s.height    = std::clamp(0.70f + 0.14f * paper + 0.08f * strip + 0.08f * curlEdge - 0.44f * lenticel, 0.0f, 1.0f);
                glm::vec3 c = glm::mix(p.ridgeColor * 0.76f, p.ridgeColor, Noise::smoothstep(0.22f, 0.78f, paper * 0.65f + strip * 0.35f));
                c = glm::mix(c, p.innerColor, curlEdge * 0.72f);
                c = glm::mix(c, p.creviceColor, lenticel * 0.92f);
                s.albedo    = c * (0.88f + 0.22f * micro);
                s.roughness = std::clamp(0.64f + 0.24f * lenticel - 0.08f * paper, 0.50f, 0.96f);
                s.anisotropyDir = {1.0f, 0.0f};
                s.anisotropyStrength = 0.28f;
                return;
            }

            const glm::vec2 cw = Noise::periodicCurlWarp(u, v, 5, 3, 3, 0.048f, p.seed);
            const float ridgeA = Noise::periodicRidged(u + cw.x, v + cw.y * 0.35f, p.ridgeFreqX, p.ridgeFreqY, 4, p.seed + 17u, 2.0f);
            const float ridgeB = Noise::periodicRidged(u - cw.x * 0.5f, v + cw.y * 0.25f, p.ridgeFreqX * 2, p.ridgeFreqY * 2, 3, p.seed + 31u, 1.7f);
            const float cross  = Noise::periodicFbm(u + cw.x * 0.4f, v, 10, 26, 3, p.seed + 43u);
            const float notch  = (1.0f - Noise::smoothstep(0.0f, 0.09f, std::abs(cross - 0.5f))) * p.crossCrackWeight;
            const float fiber  = Noise::periodicAnisotropicFibers(u + cw.x * 0.3f, v, 88, 12, 3, p.seed + 53u, 0);
            const float micro  = Noise::periodicMicroGrain(u, v, 160, p.seed + 71u);

            const float h = std::clamp((0.50f * ridgeA + 0.28f * ridgeB + 0.16f * fiber + 0.06f * micro)
                                       * (1.0f - 0.40f * notch * Noise::smoothstep(0.35f, 0.72f, ridgeA)), 0.0f, 1.0f);
            glm::vec3 col = glm::mix(p.creviceColor, p.innerColor, Noise::smoothstep(0.10f, 0.48f, h));
            col = glm::mix(col, p.ridgeColor, Noise::smoothstep(0.48f, 0.86f, h));
            col *= (0.82f + 0.34f * micro) * (0.88f + 0.22f * fiber);

            if (p.mossAmount > 0.01f) {
                const float mField = Noise::periodicFbmRotated(u, v, 6, 3, p.seed + 89u) + (micro - 0.5f) * 0.18f;
                const float mMask  = Noise::smoothstep(0.68f - p.mossAmount * 0.32f, 0.86f - p.mossAmount * 0.22f, mField)
                                   * (1.0f - Noise::smoothstep(0.42f, 0.76f, h) * 0.55f);
                col = glm::mix(col, p.mossColor, mMask * p.mossAmount);
            }
            s.albedo    = col;
            s.height    = h;
            s.roughness = std::clamp(0.93f - 0.14f * h, 0.72f, 0.98f);
            s.anisotropyDir = {0.0f, 1.0f};
            s.anisotropyStrength = 0.22f;
        });

        if (p.lichenCount > 0) {
            Ops::MicroScatterDesc lic{};
            lic.shape = Ops::MicroStampShape::LichenRosette;
            lic.count = p.lichenCount; lic.radiusMin = 0.006f; lic.radiusMax = 0.016f;
            lic.heightBoost = 0.035f; lic.embedBias = -0.20f;
            lic.colorA = {0.135f, 0.152f, 0.112f}; lic.colorB = {0.188f, 0.196f, 0.142f};
            lic.roughnessMin = 0.88f; lic.roughnessMax = 0.96f; lic.seed = p.seed + 701u;
            b.addMicroScatter(lic);
        }

        return b.applySlopeBlur(1.8f, Ops::SlopeBlurMode::Min, 0.42f)
                .bakeDerivedMaps({.normalStrength = p.normalStrength, .aoStrength = 0.80f, .aoBakeIntoAlbedo = 0.20f})
                .addWeathering({.edgeWearStrength = 0.09f, .edgeRoughnessDrop = 0.04f, .seed = p.seed})
                .build();
    }

    // -------------------------------------------------------------------------
    // 2. General Alpha-Cutout 2x2 Botanical Foliage & Leaf Atlas Generator
    // -------------------------------------------------------------------------
    enum class LeafShape : uint8_t {
        OakLobed = 0, BirchSerrated, MaplePalmate, WillowLanceolate, FernPinna, PineNeedle, IvyTriLobed, TropicalSplit
    };

    struct FoliageParams {
        LeafShape shape{LeafShape::OakLobed};
        glm::vec3 leafBase{0.055f, 0.125f, 0.028f};
        glm::vec3 leafTip{0.115f, 0.205f, 0.045f};
        glm::vec3 veinColor{0.145f, 0.215f, 0.058f};
        glm::vec3 stemColor{0.068f, 0.048f, 0.028f};
        float     subsurfaceStrength{0.62f};
        float     roughness{0.46f};
        uint32_t  seed{601u};
    };

    namespace Detail {
        inline float evalLeafHalfWidth(LeafShape shape, float t, float seedPhase) {
            if (t <= 0.0f || t >= 1.0f) return 0.0f;
            switch (shape) {
                case LeafShape::OakLobed: {
                    const float env  = std::sin(std::pow(t, 0.70f) * kPi) * (0.44f + 0.56f * Noise::smoothstep(0.0f, 0.36f, t));
                    const float lobe = 0.68f + 0.32f * (0.5f + 0.5f * std::sin(t * 3.2f * kTwoPi - 1.15f + seedPhase));
                    return std::max(0.0f, env * lobe);
                }
                case LeafShape::BirchSerrated: {
                    const float env = (t < 0.34f) ? std::pow(t / 0.34f, 0.58f) : std::pow((1.0f - t) / 0.66f, 0.88f);
                    const float teeth = 1.0f - 0.10f * std::pow(std::abs(std::sin(t * 15.0f * kPi)), 0.7f);
                    return std::max(0.0f, env * teeth);
                }
                case LeafShape::MaplePalmate: {
                    const float bn = Noise::smoothstep(0.0f, 0.14f, t);
                    const float l1 = 0.96f * std::exp(-std::pow((t - 0.34f) / 0.18f, 2.0f));
                    const float l2 = 0.88f * std::exp(-std::pow((t - 0.64f) / 0.16f, 2.0f));
                    const float l3 = 0.52f * std::exp(-std::pow((t - 0.86f) / 0.11f, 2.0f));
                    const float teeth = 0.91f + 0.09f * std::sin(t * 18.0f * kPi);
                    return std::max(0.0f, bn * std::max({0.42f * std::sin(t * kPi), l1, l2, l3}) * teeth);
                }
                case LeafShape::WillowLanceolate:
                    return std::max(0.0f, std::sin(std::pow(t, 0.76f) * kPi) * (1.0f - 0.22f * t) * 0.42f);
                case LeafShape::FernPinna: {
                    const float env = std::pow(1.0f - t, 0.52f) * Noise::smoothstep(0.0f, 0.07f, t);
                    const float pin = 0.72f + 0.28f * std::pow(0.5f + 0.5f * std::sin(t * 12.0f * kTwoPi), 0.75f);
                    return std::max(0.0f, env * pin * 0.75f);
                }
                case LeafShape::PineNeedle:
                    return std::max(0.0f, (1.0f - t * t * 0.75f) * 0.14f);
                case LeafShape::IvyTriLobed: {
                    const float env = std::sin(std::pow(t, 0.68f) * kPi);
                    const float tri = 0.65f + 0.35f * std::exp(-std::pow((t - 0.38f) / 0.20f, 2.0f));
                    return std::max(0.0f, env * tri);
                }
                case LeafShape::TropicalSplit: {
                    const float env = std::sin(std::pow(t, 0.78f) * kPi);
                    const float split = 1.0f - 0.55f * Noise::smoothstep(0.82f, 0.96f, std::abs(std::sin(t * 7.0f * kPi)));
                    return std::max(0.0f, env * split * 0.92f);
                }
            }
            return 0.0f;
        }
    } // namespace Detail

    // Renders a crisp 2x2 multi-variant botanical sprig atlas with stems, clustered leaves, veins,
    // backlit subsurface translucency, multi-scale normals, and frontier alpha-bleed dilation!
    inline MaterialMaps generateFoliageAtlas2x2(uint32_t size, const FoliageParams& p) {
        MaterialMaps maps(size, size, /*isTileable=*/false, /*alphaCutout=*/true);
        for (auto& a : maps.albedo.data) a = glm::vec4(p.leafBase, 0.0f);
        for (auto& h : maps.heightMap.data) h = 0.0f;

        const uint32_t cellSize = size / 2u;
        const float invCell = 1.0f / static_cast<float>(std::max(1u, cellSize));

        auto stampLeaf = [&](uint32_t ox, uint32_t oy, glm::vec2 basePos, float angleRad,
                             float length, float halfW, float depthOrder, float tintShift, uint32_t lSeed) {
            const float cA = std::cos(angleRad), sA = std::sin(angleRad);
            const float pad = std::max(length, halfW * 2.0f) * 1.15f;
            const int x0 = std::max(0, static_cast<int>(std::floor((basePos.x - pad) * cellSize)));
            const int x1 = std::min(static_cast<int>(cellSize) - 1, static_cast<int>(std::ceil((basePos.x + pad) * cellSize)));
            const int y0 = std::max(0, static_cast<int>(std::floor((basePos.y - pad) * cellSize)));
            const int y1 = std::min(static_cast<int>(cellSize) - 1, static_cast<int>(std::ceil((basePos.y + pad) * cellSize)));
            const float phase = Noise::hash1(lSeed) * kTwoPi;

            for (int py = y0; py <= y1; ++py) {
                const float v = (static_cast<float>(py) + 0.5f) * invCell;
                for (int px = x0; px <= x1; ++px) {
                    const float u = (static_cast<float>(px) + 0.5f) * invCell;
                    const glm::vec2 d(u - basePos.x, v - basePos.y);
                    const float along =  d.x * cA + d.y * sA;
                    const float across = -d.x * sA + d.y * cA;
                    const float t = along / std::max(length, 1e-4f);
                    if (t <= 0.0f || t >= 1.0f) continue;

                    const float w = Detail::evalLeafHalfWidth(p.shape, t, phase) * halfW;
                    const float ad = std::abs(across);
                    if (ad >= w || w <= 1e-5f) continue;

                    const float normAcross = ad / w;
                    const float edgeAlpha = Noise::smoothstep(1.0f, 0.88f, normAcross);
                    // Midrib + angled lateral veins
                    const float midrib = 1.0f - Noise::smoothstep(0.0f, 0.075f, normAcross);
                    const float veinCoord = t * 10.0f - normAcross * 2.2f;
                    const float lateralVein = (1.0f - Noise::smoothstep(0.0f, 0.14f, std::abs(std::sin(veinCoord * kPi)))) * (1.0f - normAcross * 0.45f);
                    const float vein = std::max(midrib, lateralVein * 0.55f);

                    const float dome = std::sqrt(std::max(0.0f, 1.0f - normAcross * normAcross * 0.72f));
                    const float leafH = std::clamp(depthOrder * 0.45f + 0.35f * dome + 0.14f * vein, 0.05f, 1.0f);

                    const uint32_t gx = ox + static_cast<uint32_t>(px);
                    const uint32_t gy = oy + static_cast<uint32_t>(py);
                    if (leafH < maps.heightMap.at(gx, gy) && maps.albedo.at(gx, gy).a > 0.5f) continue;

                    glm::vec3 col = glm::mix(p.leafBase, p.leafTip, t * 0.75f + (1.0f - normAcross) * 0.25f);
                    col = Noise::applyNaturalColorShift(col, tintShift, 0.88f + 0.24f * dome, 0.96f);
                    col = glm::mix(col, p.veinColor, vein * 0.48f);

                    maps.albedo.at(gx, gy)     = glm::vec4(col, std::max(maps.albedo.at(gx, gy).a, edgeAlpha));
                    maps.heightMap.at(gx, gy)  = leafH;
                    maps.roughness.at(gx, gy)  = std::clamp(p.roughness + 0.12f * vein, 0.22f, 0.88f);
                    maps.subsurface.at(gx, gy) = p.subsurfaceStrength * (1.0f - 0.55f * midrib);
                }
            }
        };

        // Generate 4 unique botanical sprigs across the 2x2 atlas quadrants
        for (uint32_t qy = 0u; qy < 2u; ++qy) {
            for (uint32_t qx = 0u; qx < 2u; ++qx) {
                const uint32_t qSeed = p.seed + (qy * 2u + qx) * 317u;
                const uint32_t ox = qx * cellSize;
                const uint32_t oy = qy * cellSize;

                // Draw central woody twig stem from bottom center (0.5, 0.94) upward to (0.5, 0.14)
                for (uint32_t py = 0u; py < cellSize; ++py) {
                    const float v = (static_cast<float>(py) + 0.5f) * invCell;
                    if (v < 0.14f || v > 0.96f) continue;
                    const float stemX = 0.5f + 0.04f * std::sin(v * 5.0f + Noise::hash1(qSeed) * 6.0f);
                    const float halfThick = glm::mix(0.006f, 0.016f, v);
                    for (uint32_t px = 0u; px < cellSize; ++px) {
                        const float u = (static_cast<float>(px) + 0.5f) * invCell;
                        const float d = std::abs(u - stemX);
                        if (d < halfThick) {
                            const float prof = std::sqrt(std::max(0.0f, 1.0f - (d / halfThick) * (d / halfThick)));
                            maps.albedo.at(ox + px, oy + py)    = glm::vec4(p.stemColor * (0.75f + 0.45f * prof), 1.0f);
                            maps.heightMap.at(ox + px, oy + py) = 0.30f + 0.25f * prof;
                            maps.roughness.at(ox + px, oy + py) = 0.86f;
                        }
                    }
                }

                // Stamp iconic 5-lobed palmate maple leaves OR paired botanical leaves radiating along the stem
                if (p.shape == LeafShape::MaplePalmate) {
                    const std::array<glm::vec2, 3> leafCenters = {{{0.50f, 0.34f}, {0.34f, 0.62f}, {0.66f, 0.60f}}};
                    const std::array<float, 3>     leafScales  = {{0.34f, 0.27f, 0.27f}};
                    const std::array<float, 3>     leafAngles  = {{-kPi * 0.5f, -kPi * 0.68f, -kPi * 0.32f}};
                    for (int m = 0; m < 3; ++m) {
                        const uint32_t ms = qSeed + static_cast<uint32_t>(m * 73);
                        const float tint = (Noise::hash1(ms) - 0.5f) * 0.45f;
                        const float sc = leafScales[m];
                        const float baseA = leafAngles[m];
                        // 5 palmate radiating pointed maple lobes (center, two upper-side, two lower-side)
                        const std::array<float, 5> lobeOff = {{0.0f, -0.78f, 0.78f, -1.48f, 1.48f}};
                        const std::array<float, 5> lobeLen = {{1.00f, 0.86f, 0.86f, 0.52f, 0.52f}};
                        const std::array<float, 5> lobeHW  = {{0.36f, 0.32f, 0.32f, 0.24f, 0.24f}};
                        for (int lb = 0; lb < 5; ++lb) {
                            stampLeaf(ox, oy, leafCenters[m], baseA + lobeOff[lb], sc * lobeLen[lb], sc * lobeHW[lb],
                                      0.45f + 0.14f * static_cast<float>(m) + (lb == 0 ? 0.08f : 0.0f), tint, ms + static_cast<uint32_t>(lb * 19));
                        }
                    }
                } else {
                    const int pairs = (p.shape == LeafShape::PineNeedle) ? 16 : ((p.shape == LeafShape::FernPinna) ? 9 : 5);
                    for (int i = 0; i < pairs; ++i) {
                        const float frac = static_cast<float>(i) / static_cast<float>(std::max(pairs - 1, 1));
                        const float sy   = glm::mix(0.84f, 0.20f, frac);
                        const float sx   = 0.5f + 0.04f * std::sin(sy * 5.0f + Noise::hash1(qSeed) * 6.0f);
                        const float scale = (p.shape == LeafShape::PineNeedle)
                            ? 0.30f : (0.82f + 0.35f * std::sin(frac * kPi));

                        for (int side = -1; side <= 1; side += 2) {
                            const uint32_t ls = qSeed + static_cast<uint32_t>(i * 37 + (side > 0 ? 11 : 0));
                            const float jitter = (Noise::hash1(ls) - 0.5f) * 0.26f;
                            const float ang = -kPi * 0.5f + static_cast<float>(side) * (0.84f + jitter - 0.22f * frac);
                            const float len = ((p.shape == LeafShape::PineNeedle) ? 0.34f : 0.36f) * scale;
                            const float hw  = ((p.shape == LeafShape::PineNeedle) ? 0.14f : 0.20f) * scale;
                            const float tint = (Noise::hash1(ls + 7u) - 0.5f) * 0.55f;
                            stampLeaf(ox, oy, {sx, sy}, ang, len, hw, 0.35f + 0.65f * frac, tint, ls);
                        }
                    }
                    // Terminal apex leaf
                    stampLeaf(ox, oy, {0.5f, 0.20f}, -kPi * 0.5f, 0.24f, 0.14f, 0.95f, 0.15f, qSeed + 991u);
                }
            }
        }

        maps.normal = Ops::computeNormalMapMultiScale(maps.heightMap, 4.5f, false);
        maps.ao     = Ops::computeAmbientOcclusion(maps.heightMap, 0.58f, 6, false);
        Ops::dilateAlphaBleed(maps, 0.08f, 20);
        maps.detectFeatureFlags();
        return maps;
    }

    // -------------------------------------------------------------------------
    // Curated Botanical Presets
    // -------------------------------------------------------------------------
    inline MaterialMaps pineBark(uint32_t size = 1024u, uint32_t seed = 509u) {
        return generateBark(size, {
            .creviceColor = {0.020f, 0.012f, 0.008f}, .innerColor = {0.115f, 0.056f, 0.028f},
            .ridgeColor = {0.148f, 0.104f, 0.074f}, .ridgeFreqX = 20, .ridgeFreqY = 4,
            .crossCrackWeight = 0.42f, .mossAmount = 0.15f, .seed = seed
        });
    }
    inline MaterialMaps oakBark(uint32_t size = 1024u, uint32_t seed = 613u) {
        return generateBark(size, {
            .creviceColor = {0.020f, 0.017f, 0.014f}, .innerColor = {0.086f, 0.072f, 0.056f},
            .ridgeColor = {0.155f, 0.140f, 0.118f}, .ridgeFreqX = 18, .ridgeFreqY = 4,
            .mossAmount = 0.42f, .lichenCount = 44, .normalStrength = 9.0f, .seed = seed
        });
    }
    inline MaterialMaps birchBark(uint32_t size = 1024u, uint32_t seed = 719u) {
        return generateBark(size, {
            .creviceColor = {0.036f, 0.028f, 0.022f}, .innerColor = {0.24f, 0.145f, 0.080f},
            .ridgeColor = {0.49f, 0.47f, 0.42f}, .horizontalPapery = true,
            .mossAmount = 0.0f, .lichenCount = 8, .normalStrength = 6.2f, .seed = seed
        });
    }
    inline MaterialMaps redwoodBark(uint32_t size = 1024u, uint32_t seed = 733u) {
        return generateBark(size, {
            .creviceColor = {0.026f, 0.011f, 0.008f}, .innerColor = {0.142f, 0.054f, 0.028f},
            .ridgeColor = {0.195f, 0.082f, 0.044f}, .ridgeFreqX = 24, .ridgeFreqY = 3,
            .crossCrackWeight = 0.14f, .mossAmount = 0.12f, .seed = seed
        });
    }
    inline MaterialMaps oakLeaves(uint32_t size = 1024u, uint32_t seed = 601u)    { return generateFoliageAtlas2x2(size, {.shape = LeafShape::OakLobed, .seed = seed}); }
    inline MaterialMaps mapleAutumn(uint32_t size = 1024u, uint32_t seed = 617u)  {
        return generateFoliageAtlas2x2(size, {
            .shape = LeafShape::MaplePalmate,
            .leafBase = {0.28f, 0.065f, 0.018f}, .leafTip = {0.58f, 0.22f, 0.024f},
            .veinColor = {0.42f, 0.14f, 0.03f}, .subsurfaceStrength = 0.72f, .seed = seed
        });
    }
    inline MaterialMaps fernFrond(uint32_t size = 1024u, uint32_t seed = 631u)    { return generateFoliageAtlas2x2(size, {.shape = LeafShape::FernPinna, .leafBase = {0.042f, 0.135f, 0.026f}, .leafTip = {0.095f, 0.220f, 0.042f}, .seed = seed}); }
    inline MaterialMaps pineNeedles(uint32_t size = 1024u, uint32_t seed = 647u)  { return generateFoliageAtlas2x2(size, {.shape = LeafShape::PineNeedle, .leafBase = {0.028f, 0.072f, 0.022f}, .leafTip = {0.058f, 0.118f, 0.036f}, .seed = seed}); }
    inline MaterialMaps tropicalFrond(uint32_t size = 1024u, uint32_t seed = 659u){ return generateFoliageAtlas2x2(size, {.shape = LeafShape::TropicalSplit, .leafBase = {0.036f, 0.142f, 0.032f}, .leafTip = {0.105f, 0.245f, 0.055f}, .roughness = 0.34f, .seed = seed}); }

} // namespace Lynn::ProcTex::Botanical
