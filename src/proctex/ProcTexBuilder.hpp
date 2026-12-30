#pragma once

#include "ProcTexTypes.hpp"
#include "ProcTexNoise.hpp"
#include "ProcTexOps.hpp"

#include <algorithm>
#include <functional>

namespace Lynn::ProcTex {

    enum class LayerBlendMode : uint8_t {
        Height = 0,
        Alpha,
        AdditiveEmission
    };

    struct BakeDerivedOptions {
        float normalStrength{6.5f};
        float aoStrength{0.72f};
        float aoBakeIntoAlbedo{0.16f};
        float microRoughnessAmp{0.04f};
        bool  skipNormalFromHeight{false};
    };

    // Tier 2: Fluent Composable Material Layer Stack.
    // Author ANY AAA 8-slot PBR material by composing base fields, height-blended layers,
    // slope blur, weathering, wet clearcoat puddles, tangent flow anisotropy, scatter, detail & styles!
    class MaterialBuilder {
    public:
        explicit MaterialBuilder(uint32_t size, uint32_t seed = 101u,
                                 bool tileable = true, bool alphaCutout = false)
            : maps_(size, size, tileable, alphaCutout), seed_(seed) {}

        static MaterialBuilder rect(uint32_t width, uint32_t height, uint32_t seed = 101u,
                                    bool tileable = true, bool alphaCutout = false) {
            return MaterialBuilder(MaterialMaps(width, height, tileable, alphaCutout), seed);
        }

        // Start from an existing MaterialMaps (e.g. a domain preset) to layer custom weathering/styles on top!
        explicit MaterialBuilder(MaterialMaps existing, uint32_t seed = 101u)
            : maps_(std::move(existing)), seed_(seed) {}

        // Tile-parallel base surface evaluation (fills all 12 linear channels in one fast pass)
        template<typename EvalFn>
        MaterialBuilder& baseSurface(EvalFn&& evalFn) {
            const uint32_t W = maps_.width, H = maps_.height;
            const float invW = 1.0f / static_cast<float>(std::max(1u, W));
            const float invH = 1.0f / static_cast<float>(std::max(1u, H));

            parallelForRows(H, [&](uint32_t y0, uint32_t y1) {
                for (uint32_t y = y0; y < y1; ++y) {
                    const float v = (static_cast<float>(y) + 0.5f) * invH;
                    for (uint32_t x = 0u; x < W; ++x) {
                        const float u = (static_cast<float>(x) + 0.5f) * invW;
                        MaterialSample s{};
                        evalFn(u, v, s);
                        writeSample(x, y, s);
                    }
                }
            });
            return *this;
        }

        // Height-blended or alpha-blended composition of a second MaterialMaps over the current canvas
        template<typename MaskFn>
        MaterialBuilder& blendLayer(const MaterialMaps& top, MaskFn&& maskFn,
                                    LayerBlendMode mode = LayerBlendMode::Height,
                                    float heightContrast = 0.16f) {
            const uint32_t W = maps_.width, H = maps_.height;
            if (top.width != W || top.height != H) return *this;
            const float invW = 1.0f / static_cast<float>(std::max(1u, W));
            const float invH = 1.0f / static_cast<float>(std::max(1u, H));

            parallelForRows(H, [&](uint32_t y0, uint32_t y1) {
                for (uint32_t y = y0; y < y1; ++y) {
                    const float v = (static_cast<float>(y) + 0.5f) * invH;
                    for (uint32_t x = 0u; x < W; ++x) {
                        const float u = (static_cast<float>(x) + 0.5f) * invW;
                        const float rawMask = std::clamp(maskFn(u, v, maps_.heightMap.at(x, y)), 0.0f, 1.0f);
                        if (rawMask <= 0.001f) continue;

                        if (mode == LayerBlendMode::AdditiveEmission) {
                            maps_.emission.at(x, y) += top.emission.at(x, y) * rawMask;
                            continue;
                        }

                        const float w = (mode == LayerBlendMode::Height)
                            ? Ops::blendByHeight(maps_.heightMap.at(x, y), top.heightMap.at(x, y), rawMask, heightContrast)
                            : rawMask;
                        if (w <= 0.001f) continue;

                        maps_.albedo.at(x, y)     = glm::mix(maps_.albedo.at(x, y),     top.albedo.at(x, y),     w);
                        maps_.heightMap.at(x, y)  = glm::mix(maps_.heightMap.at(x, y),  top.heightMap.at(x, y),  w);
                        maps_.roughness.at(x, y)  = glm::mix(maps_.roughness.at(x, y),  top.roughness.at(x, y),  w);
                        maps_.metallic.at(x, y)   = glm::mix(maps_.metallic.at(x, y),   top.metallic.at(x, y),   w);
                        maps_.specular.at(x, y)   = glm::mix(maps_.specular.at(x, y),   top.specular.at(x, y),   w);
                        maps_.anisotropy.at(x, y) = glm::mix(maps_.anisotropy.at(x, y), top.anisotropy.at(x, y), w);
                        maps_.clearcoat.at(x, y)  = glm::mix(maps_.clearcoat.at(x, y),  top.clearcoat.at(x, y),  w);
                        maps_.subsurface.at(x, y) = glm::mix(maps_.subsurface.at(x, y), top.subsurface.at(x, y), w);
                        maps_.emission.at(x, y)   = glm::mix(maps_.emission.at(x, y),   top.emission.at(x, y),   w);
                    }
                }
            });
            return *this;
        }

        // Substance Slope Blur on heightfield to erode artificial vector smoothness
        MaterialBuilder& applySlopeBlur(float radiusPx = 2.4f,
                                        Ops::SlopeBlurMode mode = Ops::SlopeBlurMode::Min,
                                        float blend = 0.55f,
                                        int guideFreq = 8) {
            if (radiusPx <= 0.2f || blend <= 0.001f) return *this;
            FloatImage1 guide(maps_.width, maps_.height, 0.5f);
            const float invW = 1.0f / static_cast<float>(std::max(1u, maps_.width));
            const float invH = 1.0f / static_cast<float>(std::max(1u, maps_.height));
            parallelForRows(maps_.height, [&](uint32_t y0, uint32_t y1) {
                for (uint32_t y = y0; y < y1; ++y) {
                    const float v = static_cast<float>(y) * invH;
                    for (uint32_t x = 0u; x < maps_.width; ++x) {
                        guide.at(x, y) = Noise::periodicFbmRotated(static_cast<float>(x) * invW, v, guideFreq, 3, seed_ + 313u);
                    }
                }
            });
            const FloatImage1 sb = Ops::slopeBlur(maps_.heightMap, guide, radiusPx, 5, mode, maps_.tileable);
            for (size_t i = 0; i < maps_.heightMap.data.size(); ++i) {
                maps_.heightMap.data[i] = glm::mix(maps_.heightMap.data[i], sb.data[i], blend);
            }
            return *this;
        }

        MaterialBuilder& addMicroScatter(const Ops::MicroScatterDesc& desc) {
            Ops::scatterMicroElements(maps_, desc);
            return *this;
        }

        MaterialBuilder& addAnisotropyRadial(glm::vec2 center = {0.5f, 0.5f},
                                             float strength = 0.85f, float swirlRad = 0.0f) {
            Ops::computeTangentFlowRadial(maps_, center, strength, swirlRad);
            return *this;
        }

        MaterialBuilder& addAnisotropyDirectional(float angleRad = 0.0f, float strength = 0.75f, float warpAmp = 0.12f) {
            Ops::computeTangentFlowDirectional(maps_, angleRad, strength, warpAmp, seed_ + 557u);
            return *this;
        }

        MaterialBuilder& addAnisotropyFromHeight(float strength = 0.65f) {
            Ops::computeTangentFlowFromHeight(maps_, strength);
            return *this;
        }

        MaterialBuilder& addDetailNoise(int freq = 56, float normalStrength = 1.6f, float roughDeltaAmp = 0.06f) {
            Ops::generateDetailLayer(maps_, freq, normalStrength, roughDeltaAmp, seed_ + 773u);
            return *this;
        }

        MaterialBuilder& bakeDerivedMaps(const BakeDerivedOptions& opt = {}) {
            if (opt.microRoughnessAmp > 0.001f) {
                Ops::addMicroRoughnessDetail(maps_, opt.microRoughnessAmp, seed_ + 521u);
            }
            if (!opt.skipNormalFromHeight) {
                maps_.normal = Ops::computeNormalMapMultiScale(maps_.heightMap, opt.normalStrength, maps_.tileable);
            }
            maps_.ao = Ops::computeAmbientOcclusion(
                maps_.heightMap, opt.aoStrength,
                std::max(4, static_cast<int>(maps_.width / 96u)), maps_.tileable);
            if (opt.aoBakeIntoAlbedo > 0.0f) {
                Ops::bakeAoIntoAlbedo(maps_, opt.aoBakeIntoAlbedo);
            }
            return *this;
        }

        MaterialBuilder& addWeathering(const Ops::WeatheringDesc& desc) {
            Ops::applyWeathering(maps_, desc);
            return *this;
        }

        MaterialBuilder& addWetPuddles(float waterLevel = 0.34f, float dampBand = 0.14f) {
            Ops::applyWetPuddles(maps_, waterLevel, dampBand, seed_ + 911u);
            return *this;
        }

        MaterialBuilder& dilateAlphaBleed(float alphaThreshold = 0.05f, int iterations = 20) {
            Ops::dilateAlphaBleed(maps_, alphaThreshold, iterations);
            return *this;
        }

        template<typename StyleFn>
        MaterialBuilder& applyStyle(StyleFn&& styleFn) {
            styleFn(maps_);
            return *this;
        }

        MaterialMaps build() {
            maps_.detectFeatureFlags();
            return std::move(maps_);
        }

        MaterialMaps& mutableMaps() { return maps_; }

    private:
        void writeSample(uint32_t x, uint32_t y, const MaterialSample& s) {
            maps_.albedo.at(x, y)     = glm::vec4(glm::clamp(s.albedo, glm::vec3(0.0f), glm::vec3(1.0f)), std::clamp(s.alpha, 0.0f, 1.0f));
            maps_.heightMap.at(x, y)  = std::clamp(s.height, 0.0f, 1.0f);
            maps_.roughness.at(x, y)  = std::clamp(s.roughness, 0.04f, 0.99f);
            maps_.metallic.at(x, y)   = std::clamp(s.metallic, 0.0f, 1.0f);
            maps_.ao.at(x, y)         = std::clamp(s.ao, 0.0f, 1.0f);
            maps_.cavity.at(x, y)     = std::clamp(s.cavity, 0.0f, 1.0f);
            maps_.specular.at(x, y)   = glm::vec4(glm::clamp(s.specularColor, glm::vec3(0.0f), glm::vec3(1.0f)), std::clamp(s.specularLevel, 0.0f, 1.0f));
            maps_.anisotropy.at(x, y) = glm::vec4(s.anisotropyDir.x, s.anisotropyDir.y, std::clamp(s.anisotropyStrength, 0.0f, 1.0f), 1.0f);
            maps_.clearcoat.at(x, y)  = glm::vec2(std::clamp(s.clearcoat, 0.0f, 1.0f), std::clamp(s.clearcoatRoughness, 0.04f, 1.0f));
            maps_.subsurface.at(x, y) = std::clamp(s.subsurface, 0.0f, 1.0f);
            maps_.emission.at(x, y)   = glm::vec4(glm::max(s.emission, glm::vec3(0.0f)), std::clamp(s.emissionPhase, 0.0f, 1.0f));
        }

        MaterialMaps maps_{};
        uint32_t seed_{101u};
    };

} // namespace Lynn::ProcTex
