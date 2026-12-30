#pragma once

#include "ProcTexTypes.hpp"
#include "ProcTexNoise.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace Lynn::ProcTex::Ops {

    // -------------------------------------------------------------------------
    // Height-Weighted Material Layer Blend & Reoriented Normal Mapping (RNM)
    // -------------------------------------------------------------------------
    inline float blendByHeight(float heightA, float heightB, float maskB, float contrast = 0.16f) {
        const float m = std::clamp(maskB, 0.0f, 1.0f);
        if (m <= 0.001f) return 0.0f;
        if (m >= 0.999f) return 1.0f;
        const float a = heightA + (1.0f - m);
        const float b = heightB + m;
        const float ma = std::max(a, b) - std::max(contrast, 1e-4f);
        const float bA = std::max(a - ma, 0.0f);
        const float bB = std::max(b - ma, 0.0f);
        return bB / std::max(bA + bB, 1e-6f);
    }

    inline glm::vec3 blendNormalsRNM(const glm::vec3& baseN, const glm::vec3& detailN) {
        const glm::vec3 t = glm::normalize(baseN) + glm::vec3(0.0f, 0.0f, 1.0f);
        const glm::vec3 u = glm::normalize(detailN) * glm::vec3(-1.0f, -1.0f, 1.0f);
        glm::vec3 r = t * (glm::dot(t, u) / std::max(t.z, 1e-4f)) - u;
        if (r.z < 0.08f) r.z = 0.08f;
        return glm::normalize(r);
    }

    inline FloatImage3 blendNormalMapsRNM(const FloatImage3& baseMap,
                                          const FloatImage3& detailMap,
                                          float detailWeight = 1.0f) {
        FloatImage3 out(baseMap.width, baseMap.height);
        parallelForRows(baseMap.height, [&](uint32_t y0, uint32_t y1) {
            for (uint32_t y = y0; y < y1; ++y) {
                for (uint32_t x = 0u; x < baseMap.width; ++x) {
                    const glm::vec3 d = glm::normalize(
                        glm::mix(glm::vec3(0.0f, 0.0f, 1.0f), detailMap.at(x, y), detailWeight));
                    out.at(x, y) = blendNormalsRNM(baseMap.at(x, y), d);
                }
            }
        });
        return out;
    }

    // -------------------------------------------------------------------------
    // Levels & Histogram Scan (Substance Mask Shaping)
    // -------------------------------------------------------------------------
    inline float histogramScan(float x, float position, float contrast) {
        const float range = std::max(1.0f - std::clamp(contrast, 0.0f, 0.995f), 0.005f);
        const float lo = (1.0f - position) - range * 0.5f;
        const float hi = lo + range;
        return std::clamp((x - lo) / std::max(hi - lo, 1e-5f), 0.0f, 1.0f);
    }

    // -------------------------------------------------------------------------
    // Fast Separable Box Blur on FloatImage1
    // -------------------------------------------------------------------------
    inline FloatImage1 blurSeparable(const FloatImage1& src, int radiusPx, bool wrap = true) {
        const uint32_t W = src.width, H = src.height;
        const int r = std::max(1, radiusPx);
        FloatImage1 tmp(W, H, 0.0f), out(W, H, 0.0f);
        const float invSpan = 1.0f / static_cast<float>(2 * r + 1);

        parallelForRows(H, [&](uint32_t y0, uint32_t y1) {
            for (uint32_t y = y0; y < y1; ++y) {
                const int iy = static_cast<int>(y);
                float sum = 0.0f;
                for (int dx = -r; dx <= r; ++dx) sum += src.atWrapped(dx, iy, wrap);
                for (uint32_t x = 0u; x < W; ++x) {
                    tmp.at(x, y) = sum * invSpan;
                    const int ix = static_cast<int>(x);
                    sum += src.atWrapped(ix + r + 1, iy, wrap) - src.atWrapped(ix - r, iy, wrap);
                }
            }
        });

        for (uint32_t x = 0u; x < W; ++x) {
            const int ix = static_cast<int>(x);
            float sum = 0.0f;
            for (int dy = -r; dy <= r; ++dy) sum += tmp.atWrapped(ix, dy, wrap);
            for (uint32_t y = 0u; y < H; ++y) {
                out.at(x, y) = sum * invSpan;
                const int iy = static_cast<int>(y);
                sum += tmp.atWrapped(ix, iy + r + 1, wrap) - tmp.atWrapped(ix, iy - r, wrap);
            }
        }
        return out;
    }

    // -------------------------------------------------------------------------
    // Substance Designer Slope Blur & Directional Warp (Tile-Parallel!)
    // -------------------------------------------------------------------------
    enum class SlopeBlurMode : uint8_t { Min = 0, Max, Average };

    inline FloatImage1 slopeBlur(const FloatImage1& src,
                                 const FloatImage1& slopeGuide,
                                 float intensityPx = 3.0f,
                                 int samples = 5,
                                 SlopeBlurMode mode = SlopeBlurMode::Min,
                                 bool wrap = true) {
        const uint32_t W = src.width, H = src.height;
        if (W == 0u || H == 0u || slopeGuide.width != W || slopeGuide.height != H) return src;

        FloatImage1 out(W, H, 0.0f);
        const int steps = std::clamp(samples, 2, 10);
        const float stepPx = (intensityPx * (static_cast<float>(W) / 512.0f)) / static_cast<float>(steps);
        const float invW = 1.0f / static_cast<float>(W);
        const float invH = 1.0f / static_cast<float>(H);

        parallelForRows(H, [&](uint32_t y0, uint32_t y1) {
            for (uint32_t y = y0; y < y1; ++y) {
                const int iy = static_cast<int>(y);
                for (uint32_t x = 0u; x < W; ++x) {
                    const int ix = static_cast<int>(x);
                    const float gx = slopeGuide.atWrapped(ix + 1, iy, wrap) - slopeGuide.atWrapped(ix - 1, iy, wrap);
                    const float gy = slopeGuide.atWrapped(ix, iy + 1, wrap) - slopeGuide.atWrapped(ix, iy - 1, wrap);
                    const float gLen = std::sqrt(gx * gx + gy * gy);
                    const float dirX = (gLen > 1e-5f) ? (gx / gLen) : 0.0f;
                    const float dirY = (gLen > 1e-5f) ? (gy / gLen) : 0.0f;
                    const float slopeGain = std::min(gLen * 6.5f, 1.6f);

                    float accum = src.at(x, y);
                    float bestVal = accum;
                    float cu = (static_cast<float>(x) + 0.5f) * invW;
                    float cv = (static_cast<float>(y) + 0.5f) * invH;
                    const float du = dirX * stepPx * slopeGain * invW;
                    const float dv = dirY * stepPx * slopeGain * invH;

                    for (int s = 1; s <= steps; ++s) {
                        cu += du; cv += dv;
                        const float sv = src.sampleBilinear(cu, cv, wrap);
                        if (mode == SlopeBlurMode::Min)      bestVal = std::min(bestVal, sv);
                        else if (mode == SlopeBlurMode::Max) bestVal = std::max(bestVal, sv);
                        else                                 accum += sv;
                    }
                    out.at(x, y) = (mode == SlopeBlurMode::Average)
                        ? (accum / static_cast<float>(steps + 1)) : bestVal;
                }
            }
        });
        return out;
    }

    inline FloatImage1 directionalWarp(const FloatImage1& src,
                                       const FloatImage1& guide,
                                       float strengthPx = 6.0f,
                                       bool wrap = true) {
        const uint32_t W = src.width, H = src.height;
        if (W == 0u || H == 0u || guide.width != W || guide.height != H) return src;
        FloatImage1 out(W, H, 0.0f);
        const float pxScale = strengthPx * (static_cast<float>(W) / 512.0f);
        const float invW = 1.0f / static_cast<float>(W);
        const float invH = 1.0f / static_cast<float>(H);

        parallelForRows(H, [&](uint32_t y0, uint32_t y1) {
            for (uint32_t y = y0; y < y1; ++y) {
                const int iy = static_cast<int>(y);
                for (uint32_t x = 0u; x < W; ++x) {
                    const int ix = static_cast<int>(x);
                    const float gx = guide.atWrapped(ix + 1, iy, wrap) - guide.atWrapped(ix - 1, iy, wrap);
                    const float gy = guide.atWrapped(ix, iy + 1, wrap) - guide.atWrapped(ix, iy - 1, wrap);
                    const float su = (static_cast<float>(x) + 0.5f + gx * pxScale * 4.0f) * invW;
                    const float sv = (static_cast<float>(y) + 0.5f + gy * pxScale * 4.0f) * invH;
                    out.at(x, y) = src.sampleBilinear(su, sv, wrap);
                }
            }
        });
        return out;
    }

    // -------------------------------------------------------------------------
    // Multi-Scale Scharr Normal Map (RNM-blended Fine + Broad Relief)
    // -------------------------------------------------------------------------
    inline FloatImage3 computeNormalMapScharr(const FloatImage1& height, float strength, bool wrap = true) {
        const uint32_t W = height.width, H = height.height;
        FloatImage3 out(W, H, glm::vec3(0.0f, 0.0f, 1.0f));
        const float scale = strength * (static_cast<float>(W) / 512.0f) * (1.0f / 32.0f);

        parallelForRows(H, [&](uint32_t y0, uint32_t y1) {
            for (uint32_t y = y0; y < y1; ++y) {
                const int iy = static_cast<int>(y);
                for (uint32_t x = 0u; x < W; ++x) {
                    const int ix = static_cast<int>(x);
                    const float tl = height.atWrapped(ix - 1, iy - 1, wrap);
                    const float tc = height.atWrapped(ix,     iy - 1, wrap);
                    const float tr = height.atWrapped(ix + 1, iy - 1, wrap);
                    const float ml = height.atWrapped(ix - 1, iy,     wrap);
                    const float mr = height.atWrapped(ix + 1, iy,     wrap);
                    const float bl = height.atWrapped(ix - 1, iy + 1, wrap);
                    const float bc = height.atWrapped(ix,     iy + 1, wrap);
                    const float br = height.atWrapped(ix + 1, iy + 1, wrap);

                    const float dx = (3.0f * tl + 10.0f * ml + 3.0f * bl) - (3.0f * tr + 10.0f * mr + 3.0f * br);
                    const float dy = (3.0f * tl + 10.0f * tc + 3.0f * tr) - (3.0f * bl + 10.0f * bc + 3.0f * br);
                    const float sx = std::clamp(dx * scale, -2.4f, 2.4f);
                    const float sy = std::clamp(dy * scale, -2.4f, 2.4f);
                    out.at(x, y) = glm::normalize(glm::vec3(sx, sy, 1.0f));
                }
            }
        });
        return out;
    }

    inline FloatImage3 computeNormalMapMultiScale(const FloatImage1& height, float strength, bool wrap = true) {
        const uint32_t W = height.width, H = height.height;
        FloatImage3 fine = computeNormalMapScharr(height, strength * 0.62f, wrap);
        FloatImage3 broad(W, H, glm::vec3(0.0f, 0.0f, 1.0f));
        const int step = std::max(2, static_cast<int>(W / 160u));
        const float broadScale = (strength * 0.58f) * (static_cast<float>(W) / 512.0f) / (32.0f * static_cast<float>(step));

        parallelForRows(H, [&](uint32_t y0, uint32_t y1) {
            for (uint32_t y = y0; y < y1; ++y) {
                const int iy = static_cast<int>(y);
                for (uint32_t x = 0u; x < W; ++x) {
                    const int ix = static_cast<int>(x);
                    const float tl = height.atWrapped(ix - step, iy - step, wrap);
                    const float tc = height.atWrapped(ix,        iy - step, wrap);
                    const float tr = height.atWrapped(ix + step, iy - step, wrap);
                    const float ml = height.atWrapped(ix - step, iy,        wrap);
                    const float mr = height.atWrapped(ix + step, iy,        wrap);
                    const float bl = height.atWrapped(ix - step, iy + step, wrap);
                    const float bc = height.atWrapped(ix,        iy + step, wrap);
                    const float br = height.atWrapped(ix + step, iy + step, wrap);

                    const float dx = (3.0f * tl + 10.0f * ml + 3.0f * bl) - (3.0f * tr + 10.0f * mr + 3.0f * br);
                    const float dy = (3.0f * tl + 10.0f * tc + 3.0f * tr) - (3.0f * bl + 10.0f * bc + 3.0f * br);
                    broad.at(x, y) = glm::normalize(glm::vec3(
                        std::clamp(dx * broadScale, -2.0f, 2.0f),
                        std::clamp(dy * broadScale, -2.0f, 2.0f),
                        1.0f));
                }
            }
        });
        return blendNormalMapsRNM(broad, fine, 1.0f);
    }

    // -------------------------------------------------------------------------
    // Multi-Scale Curvature, Horizon Ambient Occlusion & Weathering
    // -------------------------------------------------------------------------
    inline FloatImage1 computeCurvature(const FloatImage1& height, int radiusPx = 2,
                                        float strength = 2.5f, bool wrap = true) {
        const uint32_t W = height.width, H = height.height;
        FloatImage1 out(W, H, 0.5f);
        const int r = std::max(1, radiusPx);
        parallelForRows(H, [&](uint32_t y0, uint32_t y1) {
            for (uint32_t y = y0; y < y1; ++y) {
                const int iy = static_cast<int>(y);
                for (uint32_t x = 0u; x < W; ++x) {
                    const int ix = static_cast<int>(x);
                    const float h0 = height.at(x, y);
                    const float avg = 0.25f * (
                        height.atWrapped(ix - r, iy, wrap) + height.atWrapped(ix + r, iy, wrap) +
                        height.atWrapped(ix, iy - r, wrap) + height.atWrapped(ix, iy + r, wrap));
                    out.at(x, y) = std::clamp(0.5f + (h0 - avg) * strength, 0.0f, 1.0f);
                }
            }
        });
        return out;
    }

    inline FloatImage1 computeCurvatureMultiScale(const FloatImage1& height, bool wrap = true) {
        const int rFine = std::max(1, static_cast<int>(height.width / 384u));
        const int rMed  = std::max(3, static_cast<int>(height.width / 96u));
        const FloatImage1 cFine = computeCurvature(height, rFine, 2.2f, wrap);
        const FloatImage1 cMed  = computeCurvature(height, rMed,  1.8f, wrap);
        FloatImage1 out(height.width, height.height, 0.5f);
        for (size_t i = 0; i < out.data.size(); ++i) {
            out.data[i] = std::clamp(0.45f * cFine.data[i] + 0.55f * cMed.data[i], 0.0f, 1.0f);
        }
        return out;
    }

    inline FloatImage1 computeAmbientOcclusion(const FloatImage1& height, float strength = 0.72f,
                                               int maxRadiusPx = 10, bool wrap = true) {
        const uint32_t W = height.width, H = height.height;
        FloatImage1 ao(W, H, 1.0f);
        static constexpr std::array<glm::ivec2, 8> kDirs = {{
            { 1,  0}, {-1,  0}, { 0,  1}, { 0, -1},
            { 1,  1}, {-1,  1}, { 1, -1}, {-1, -1}
        }};
        const std::array<int, 3> radii = {
            std::max(1, maxRadiusPx / 4),
            std::max(2, maxRadiusPx / 2),
            std::max(4, maxRadiusPx)
        };

        parallelForRows(H, [&](uint32_t y0, uint32_t y1) {
            for (uint32_t y = y0; y < y1; ++y) {
                const int iy = static_cast<int>(y);
                for (uint32_t x = 0u; x < W; ++x) {
                    const int ix = static_cast<int>(x);
                    const float h0 = height.at(x, y);
                    float occSum = 0.0f;
                    for (const auto& d : kDirs) {
                        const float dirLen = (d.x != 0 && d.y != 0) ? 1.41421356f : 1.0f;
                        float maxSlope = 0.0f;
                        for (int r : radii) {
                            const float dh = height.atWrapped(ix + d.x * r, iy + d.y * r, wrap) - h0;
                            if (dh > 0.0f) {
                                const float distNorm = static_cast<float>(r) * dirLen / static_cast<float>(radii[2]);
                                maxSlope = std::max(maxSlope, dh / (distNorm * 0.52f + 0.12f));
                            }
                        }
                        occSum += maxSlope / std::sqrt(1.0f + maxSlope * maxSlope);
                    }
                    const float occ = (occSum / static_cast<float>(kDirs.size())) * strength;
                    ao.at(x, y) = std::clamp(1.0f - occ, 0.28f, 1.0f);
                }
            }
        });
        return ao;
    }

    struct WeatheringDesc {
        float     edgeWearStrength{0.08f};
        float     edgeRoughnessDrop{0.05f};
        glm::vec3 creviceGrimeColor{0.02f, 0.02f, 0.02f};
        float     creviceGrimeWeight{0.0f};
        float     creviceRoughnessBoost{0.08f};
        float     rainStreakStrength{0.0f};
        uint32_t  seed{303u};
    };

    inline void applyWeathering(MaterialMaps& maps, const WeatheringDesc& w) {
        const FloatImage1 curv = computeCurvatureMultiScale(maps.heightMap, maps.tileable);
        const float invW = 1.0f / static_cast<float>(std::max(1u, maps.width));
        const float invH = 1.0f / static_cast<float>(std::max(1u, maps.height));

        parallelForRows(maps.height, [&](uint32_t y0, uint32_t y1) {
            for (uint32_t y = y0; y < y1; ++y) {
                const float v = static_cast<float>(y) * invH;
                for (uint32_t x = 0u; x < maps.width; ++x) {
                    const float u = static_cast<float>(x) * invW;
                    const float c = curv.at(x, y);
                    const float convex  = Noise::smoothstep(0.55f, 0.86f, c);
                    const float concave = Noise::smoothstep(0.45f, 0.16f, c);

                    auto& alb = maps.albedo.at(x, y);
                    float& rgh = maps.roughness.at(x, y);
                    float& cav = maps.cavity.at(x, y);
                    cav = std::clamp(1.0f - concave * 0.45f, 0.45f, 1.0f);

                    if (convex > 0.001f && w.edgeWearStrength > 0.001f) {
                        const float lift = 1.0f + convex * w.edgeWearStrength;
                        const float lum = alb.r * 0.2126f + alb.g * 0.7152f + alb.b * 0.0722f;
                        alb.r = std::clamp(glm::mix(alb.r, lum * 1.15f, convex * 0.22f) * lift, 0.0f, 1.0f);
                        alb.g = std::clamp(glm::mix(alb.g, lum * 1.14f, convex * 0.22f) * lift, 0.0f, 1.0f);
                        alb.b = std::clamp(glm::mix(alb.b, lum * 1.12f, convex * 0.22f) * lift, 0.0f, 1.0f);
                        rgh   = std::clamp(rgh - convex * w.edgeRoughnessDrop, 0.05f, 0.99f);
                    }
                    if (concave > 0.001f) {
                        if (w.creviceGrimeWeight > 0.001f) {
                            const float g = concave * w.creviceGrimeWeight;
                            alb = glm::vec4(glm::mix(glm::vec3(alb), w.creviceGrimeColor, g), alb.a);
                        }
                        rgh = std::clamp(rgh + concave * w.creviceRoughnessBoost, 0.05f, 0.99f);
                    }
                    if (w.rainStreakStrength > 0.001f) {
                        const float streak = Noise::periodicErosionStreak(u, v, 14, 3, w.seed) * w.rainStreakStrength;
                        alb.r *= (1.0f - streak * 0.28f);
                        alb.g *= (1.0f - streak * 0.28f);
                        alb.b *= (1.0f - streak * 0.26f);
                        rgh = std::clamp(rgh - streak * 0.14f, 0.06f, 0.99f);
                    }
                }
            }
        });
    }

    // -------------------------------------------------------------------------
    // AAA Ray-Tracing Ops: Tangent Flow Maps, Wet Puddles & Detail Normals
    // -------------------------------------------------------------------------
    inline void computeTangentFlowRadial(MaterialMaps& maps, glm::vec2 center = {0.5f, 0.5f},
                                         float strength = 0.85f, float swirlRad = 0.0f) {
        const float invW = 1.0f / static_cast<float>(std::max(1u, maps.width));
        const float invH = 1.0f / static_cast<float>(std::max(1u, maps.height));
        const float cs = std::cos(swirlRad), sn = std::sin(swirlRad);
        parallelForRows(maps.height, [&](uint32_t y0, uint32_t y1) {
            for (uint32_t y = y0; y < y1; ++y) {
                const float v = (static_cast<float>(y) + 0.5f) * invH - center.y;
                for (uint32_t x = 0u; x < maps.width; ++x) {
                    const float u = (static_cast<float>(x) + 0.5f) * invW - center.x;
                    const float len = std::sqrt(u * u + v * v);
                    glm::vec2 t = (len > 1e-4f) ? glm::vec2(-v / len, u / len) : glm::vec2(1.0f, 0.0f);
                    glm::vec2 rot(t.x * cs - t.y * sn, t.x * sn + t.y * cs);
                    maps.anisotropy.at(x, y) = glm::vec4(rot.x, rot.y, std::clamp(strength, 0.0f, 1.0f), 1.0f);
                }
            }
        });
    }

    inline void computeTangentFlowDirectional(MaterialMaps& maps, float angleRad,
                                              float strength = 0.75f, float warpAmp = 0.15f, uint32_t seed = 557u) {
        const float invW = 1.0f / static_cast<float>(std::max(1u, maps.width));
        const float invH = 1.0f / static_cast<float>(std::max(1u, maps.height));
        parallelForRows(maps.height, [&](uint32_t y0, uint32_t y1) {
            for (uint32_t y = y0; y < y1; ++y) {
                const float v = static_cast<float>(y) * invH;
                for (uint32_t x = 0u; x < maps.width; ++x) {
                    const float u = static_cast<float>(x) * invW;
                    const float n = (warpAmp > 1e-4f) ? (Noise::periodicFbmRotated(u, v, 6, 3, seed) - 0.5f) * warpAmp : 0.0f;
                    const float a = angleRad + n;
                    maps.anisotropy.at(x, y) = glm::vec4(std::cos(a), std::sin(a), std::clamp(strength, 0.0f, 1.0f), 1.0f);
                }
            }
        });
    }

    inline void computeTangentFlowFromHeight(MaterialMaps& maps, float strength = 0.65f) {
        parallelForRows(maps.height, [&](uint32_t y0, uint32_t y1) {
            for (uint32_t y = y0; y < y1; ++y) {
                const int iy = static_cast<int>(y);
                for (uint32_t x = 0u; x < maps.width; ++x) {
                    const int ix = static_cast<int>(x);
                    const float gx = maps.heightMap.atWrapped(ix + 1, iy, maps.tileable)
                                   - maps.heightMap.atWrapped(ix - 1, iy, maps.tileable);
                    const float gy = maps.heightMap.atWrapped(ix, iy + 1, maps.tileable)
                                   - maps.heightMap.atWrapped(ix, iy - 1, maps.tileable);
                    const float len = std::sqrt(gx * gx + gy * gy);
                    const glm::vec2 dir = (len > 1e-5f) ? glm::vec2(-gy / len, gx / len) : glm::vec2(1.0f, 0.0f);
                    maps.anisotropy.at(x, y) = glm::vec4(dir.x, dir.y, std::clamp(strength, 0.0f, 1.0f), 1.0f);
                }
            }
        });
    }

    // Wet clearcoat puddles in low-lying basins (flattens normals, darkens porous albedo, adds glassy clearcoat!)
    inline void applyWetPuddles(MaterialMaps& maps, float waterLevel = 0.34f, float dampBand = 0.14f, uint32_t seed = 911u) {
        const float invW = 1.0f / static_cast<float>(std::max(1u, maps.width));
        const float invH = 1.0f / static_cast<float>(std::max(1u, maps.height));
        parallelForRows(maps.height, [&](uint32_t y0, uint32_t y1) {
            for (uint32_t y = y0; y < y1; ++y) {
                const float v = static_cast<float>(y) * invH;
                for (uint32_t x = 0u; x < maps.width; ++x) {
                    const float u = static_cast<float>(x) * invW;
                    const float basin = Noise::periodicFbmRotated(u, v, 3, 3, seed);
                    const float localWater = waterLevel + (basin - 0.5f) * 0.22f;
                    const float h = maps.heightMap.at(x, y);
                    const float puddle = 1.0f - Noise::smoothstep(localWater - 0.025f, localWater + 0.025f, h);
                    const float damp   = 1.0f - Noise::smoothstep(localWater, localWater + dampBand, h);

                    if (damp > 0.001f) {
                        auto& alb = maps.albedo.at(x, y);
                        // Wet porous darkening (physical water film internal reflection)
                        const float darken = 1.0f - damp * 0.42f;
                        alb.r *= darken; alb.g *= darken; alb.b *= darken;
                        maps.roughness.at(x, y) = glm::mix(maps.roughness.at(x, y), 0.22f, damp * 0.65f);
                        maps.clearcoat.at(x, y).x = std::max(maps.clearcoat.at(x, y).x, damp * 0.45f);
                    }
                    if (puddle > 0.001f) {
                        maps.normal.at(x, y) = glm::normalize(glm::mix(maps.normal.at(x, y), glm::vec3(0.0f, 0.0f, 1.0f), puddle * 0.96f));
                        maps.roughness.at(x, y) = glm::mix(maps.roughness.at(x, y), 0.045f, puddle);
                        maps.clearcoat.at(x, y) = glm::vec2(std::max(maps.clearcoat.at(x, y).x, puddle), 0.04f);
                        maps.heightMap.at(x, y) = std::max(h, localWater);
                    }
                }
            }
        });
    }

    // Populates Slot 7 (Detail Normal XY + Mask + Roughness Delta) from high-frequency micro-relief
    inline void generateDetailLayer(MaterialMaps& maps, int freq = 48, float normalStrength = 1.8f,
                                    float roughDeltaAmp = 0.08f, uint32_t seed = 773u) {
        FloatImage1 microH(maps.width, maps.height, 0.5f);
        const float invW = 1.0f / static_cast<float>(std::max(1u, maps.width));
        const float invH = 1.0f / static_cast<float>(std::max(1u, maps.height));

        parallelForRows(maps.height, [&](uint32_t y0, uint32_t y1) {
            for (uint32_t y = y0; y < y1; ++y) {
                const float v = static_cast<float>(y) * invH;
                for (uint32_t x = 0u; x < maps.width; ++x) {
                    const float u = static_cast<float>(x) * invW;
                    microH.at(x, y) = Noise::periodicMicroGrain(u, v, freq, seed);
                }
            }
        });

        const FloatImage3 microN = computeNormalMapScharr(microH, normalStrength, maps.tileable);
        parallelForRows(maps.height, [&](uint32_t y0, uint32_t y1) {
            for (uint32_t y = y0; y < y1; ++y) {
                for (uint32_t x = 0u; x < maps.width; ++x) {
                    const glm::vec3& n = microN.at(x, y);
                    const float rd = (microH.at(x, y) - 0.5f) * 2.0f * roughDeltaAmp;
                    maps.detail.at(x, y) = glm::vec4(n.x, n.y, 0.85f, std::clamp(rd, -1.0f, 1.0f));
                }
            }
        });
    }

    // -------------------------------------------------------------------------
    // Tileable Height-Blended Micro-Element Scatter (Substance Tile Sampler)
    // -------------------------------------------------------------------------
    enum class MicroStampShape : uint8_t {
        Pebble = 0, Needle, FallenLeaf, Twig, LichenRosette, MossTuft, Rivet, CrystalShard
    };

    struct MicroScatterDesc {
        MicroStampShape shape{MicroStampShape::Pebble};
        int count{120};
        float radiusMin{0.008f};
        float radiusMax{0.022f};
        float aspectMin{1.0f};
        float aspectMax{1.6f};
        float heightBoost{0.22f};
        float embedBias{0.0f};
        float roughnessMin{0.62f};
        float roughnessMax{0.84f};
        float metallic{0.0f};
        glm::vec3 colorA{0.16f, 0.15f, 0.13f};
        glm::vec3 colorB{0.28f, 0.26f, 0.22f};
        uint32_t seed{701u};
    };

    inline void scatterMicroElements(MaterialMaps& maps, const MicroScatterDesc& desc) {
        const uint32_t W = maps.width, H = maps.height;
        if (W == 0u || H == 0u || desc.count <= 0) return;

        auto nextU32 = [](uint32_t& st) -> uint32_t {
            st ^= st << 13; st ^= st >> 17; st ^= st << 5;
            return st;
        };
        auto nextF = [&](uint32_t& st) -> float {
            return static_cast<float>(nextU32(st) & 0x00ffffffu) / static_cast<float>(0x01000000u);
        };

        uint32_t rng = desc.seed ? desc.seed : 0x9e3779b9u;
        const float invW = 1.0f / static_cast<float>(W);
        const float invH = 1.0f / static_cast<float>(H);

        for (int i = 0; i < desc.count; ++i) {
            const float cu = nextF(rng), cv = nextF(rng);
            const float baseHAtCenter = maps.heightMap.sampleBilinear(cu, cv, maps.tileable);
            if (desc.embedBias > 0.05f && baseHAtCenter > (1.0f - desc.embedBias * 0.65f)) continue;
            if (desc.embedBias < -0.05f && baseHAtCenter < (-desc.embedBias * 0.65f)) continue;

            const float rad    = glm::mix(desc.radiusMin, desc.radiusMax, nextF(rng));
            const float aspect = glm::mix(desc.aspectMin, desc.aspectMax, nextF(rng));
            const float angle  = nextF(rng) * kTwoPi;
            const float cA = std::cos(angle), sA = std::sin(angle);
            const float rough  = glm::mix(desc.roughnessMin, desc.roughnessMax, nextF(rng));
            const float hBoost = desc.heightBoost * (0.75f + 0.50f * nextF(rng));
            const float shapeSeed = nextF(rng) * 10.0f;
            const glm::vec3 stampCol = Noise::applyNaturalColorShift(
                glm::mix(desc.colorA, desc.colorB, nextF(rng)),
                (nextF(rng) - 0.5f) * 0.6f, 0.88f + 0.24f * nextF(rng), 0.95f);

            const float halfExtent = rad * std::max(aspect, 1.0f) * 1.15f;
            const int rx = std::max(2, static_cast<int>(std::ceil(halfExtent * static_cast<float>(W))));
            const int ry = std::max(2, static_cast<int>(std::ceil(halfExtent * static_cast<float>(H))));
            const int cxPx = static_cast<int>(std::floor(cu * static_cast<float>(W)));
            const int cyPx = static_cast<int>(std::floor(cv * static_cast<float>(H)));

            for (int dy = -ry; dy <= ry; ++dy) {
                const int py = maps.tileable ? wrapIndex(cyPx + dy, static_cast<int>(H)) : clampIndex(cyPx + dy, static_cast<int>(H));
                const float duvY = static_cast<float>(dy) * invH;
                for (int dx = -rx; dx <= rx; ++dx) {
                    const int px = maps.tileable ? wrapIndex(cxPx + dx, static_cast<int>(W)) : clampIndex(cxPx + dx, static_cast<int>(W));
                    const float duvX = static_cast<float>(dx) * invW;
                    const float lx = ( duvX * cA + duvY * sA) / std::max(rad * aspect, 1e-5f);
                    const float ly = (-duvX * sA + duvY * cA) / std::max(rad, 1e-5f);

                    float profile = 0.0f, mask = 0.0f;
                    switch (desc.shape) {
                        case MicroStampShape::Pebble: {
                            const float ang = std::atan2(ly, lx);
                            const float wobble = 1.0f + 0.14f * std::sin(ang * 3.0f + shapeSeed) + 0.08f * std::cos(ang * 5.0f - shapeSeed);
                            const float r = std::sqrt(lx * lx + ly * ly) / wobble;
                            if (r >= 1.0f) continue;
                            profile = std::sqrt(std::max(0.0f, 1.0f - r * r));
                            mask = Noise::smoothstep(1.0f, 0.72f, r);
                            break;
                        }
                        case MicroStampShape::Needle:
                        case MicroStampShape::Twig: {
                            const float ax = std::abs(lx);
                            if (ax >= 1.0f) continue;
                            const float wAtX = (desc.shape == MicroStampShape::Needle)
                                ? std::max(0.12f, 1.0f - ax * ax * 0.85f)
                                : (0.75f + 0.25f * std::sin(lx * 4.5f + shapeSeed));
                            const float ay = std::abs(ly) / wAtX;
                            if (ay >= 1.0f) continue;
                            profile = std::sqrt(std::max(0.0f, 1.0f - ay * ay)) * (1.0f - 0.25f * ax);
                            mask = Noise::smoothstep(1.0f, 0.45f, ay) * Noise::smoothstep(1.0f, 0.85f, ax);
                            break;
                        }
                        case MicroStampShape::FallenLeaf: {
                            const float t = lx * 0.5f + 0.5f;
                            if (t <= 0.0f || t >= 1.0f) continue;
                            const float env = std::sin(std::pow(t, 0.82f) * kPi);
                            const float ay = std::abs(ly) / std::max(env, 1e-4f);
                            if (ay >= 1.0f) continue;
                            const float midrib = 1.0f - Noise::smoothstep(0.0f, 0.18f, ay);
                            profile = 0.55f + 0.30f * (1.0f - ay * ay) + 0.15f * midrib;
                            mask = Noise::smoothstep(1.0f, 0.76f, ay);
                            break;
                        }
                        case MicroStampShape::LichenRosette:
                        case MicroStampShape::MossTuft: {
                            const float ang = std::atan2(ly, lx);
                            const float lobes = 0.76f + 0.24f * std::sin(ang * 5.0f + shapeSeed) * std::cos(ang * 3.0f - shapeSeed * 0.7f);
                            const float r = std::sqrt(lx * lx + ly * ly) / lobes;
                            if (r >= 1.0f) continue;
                            profile = (desc.shape == MicroStampShape::LichenRosette)
                                ? (0.35f + 0.45f * Noise::smoothstep(1.0f, 0.25f, r))
                                : std::pow(1.0f - r * r, 0.65f);
                            mask = Noise::smoothstep(1.0f, 0.55f, r);
                            break;
                        }
                        case MicroStampShape::Rivet: {
                            const float r = std::sqrt(lx * lx + ly * ly);
                            if (r >= 1.0f) continue;
                            profile = std::sqrt(std::max(0.0f, 1.0f - r * r * 0.85f));
                            mask = Noise::smoothstep(1.0f, 0.82f, r);
                            break;
                        }
                        case MicroStampShape::CrystalShard: {
                            const float d = std::abs(lx) + std::abs(ly) * 1.45f;
                            if (d >= 1.0f) continue;
                            profile = 1.0f - d;
                            mask = Noise::smoothstep(1.0f, 0.80f, d);
                            break;
                        }
                    }

                    const uint32_t ux = static_cast<uint32_t>(px);
                    const uint32_t uy = static_cast<uint32_t>(py);
                    const float curH = maps.heightMap.at(ux, uy);
                    const float targetH = std::clamp(baseHAtCenter + hBoost * profile + 0.03f, 0.0f, 1.0f);
                    const float hb = (desc.shape == MicroStampShape::LichenRosette || desc.shape == MicroStampShape::MossTuft)
                        ? std::clamp(mask * (0.58f + 0.42f * profile), 0.0f, 0.94f)
                        : blendByHeight(curH, targetH, mask * 0.96f, 0.06f);
                    if (hb <= 0.01f) continue;

                    const float rimShadow = (desc.shape == MicroStampShape::Pebble || desc.shape == MicroStampShape::Twig || desc.shape == MicroStampShape::Rivet)
                        ? (0.72f + 0.28f * Noise::smoothstep(0.0f, 0.35f, profile)) : 1.0f;
                    const glm::vec3 colLit = stampCol * (0.82f + 0.28f * profile) * rimShadow;
                    const glm::vec4 prev = maps.albedo.at(ux, uy);
                    maps.albedo.at(ux, uy)    = glm::vec4(glm::mix(glm::vec3(prev), colLit, hb), prev.a);
                    maps.heightMap.at(ux, uy) = std::max(curH, glm::mix(curH, targetH, hb));
                    maps.roughness.at(ux, uy) = glm::mix(maps.roughness.at(ux, uy), rough, hb);
                    if (desc.metallic > 0.01f) {
                        maps.metallic.at(ux, uy) = glm::mix(maps.metallic.at(ux, uy), desc.metallic, hb);
                    }
                }
            }
        }
    }

    inline void addMicroRoughnessDetail(MaterialMaps& maps, float amp = 0.05f, uint32_t seed = 919u) {
        const float invW = 1.0f / static_cast<float>(std::max(1u, maps.width));
        const float invH = 1.0f / static_cast<float>(std::max(1u, maps.height));
        parallelForRows(maps.height, [&](uint32_t y0, uint32_t y1) {
            for (uint32_t y = y0; y < y1; ++y) {
                const float v = static_cast<float>(y) * invH;
                for (uint32_t x = 0u; x < maps.width; ++x) {
                    const float u = static_cast<float>(x) * invW;
                    const float g = Noise::periodicMicroGrain(u, v, 48, seed) - 0.5f;
                    maps.roughness.at(x, y) = std::clamp(maps.roughness.at(x, y) + g * amp * 2.0f, 0.05f, 0.99f);
                }
            }
        });
    }

    inline void bakeAoIntoAlbedo(MaterialMaps& maps, float aoInfluence = 0.18f) {
        const size_t n = maps.albedo.data.size();
        for (size_t i = 0; i < n; ++i) {
            const float mul = glm::mix(1.0f, maps.ao.data[i], aoInfluence);
            maps.albedo.data[i].r *= mul;
            maps.albedo.data[i].g *= mul;
            maps.albedo.data[i].b *= mul;
        }
    }

    // Fast frontier-based alpha-bleed dilation (eliminates dark bilinear/mipmap fringes on leaf/filigree cutouts)
    inline void dilateAlphaBleed(MaterialMaps& maps, float alphaThreshold = 0.05f, int iterations = 20) {
        const uint32_t W = maps.width, H = maps.height;
        const size_t N = static_cast<size_t>(W) * H;
        if (N == 0u) return;

        std::vector<uint8_t> valid(N, 0u), inQueue(N, 0u);
        std::vector<uint32_t> frontier;
        frontier.reserve(N / 4u);

        for (size_t idx = 0; idx < N; ++idx) {
            if (maps.albedo.data[idx].a >= alphaThreshold) valid[idx] = 1u;
        }
        for (uint32_t y = 0u; y < H; ++y) {
            for (uint32_t x = 0u; x < W; ++x) {
                const size_t idx = static_cast<size_t>(y) * W + x;
                if (valid[idx]) continue;
                bool touches = false;
                for (int dy = -1; dy <= 1 && !touches; ++dy) {
                    const int ny = static_cast<int>(y) + dy;
                    if (ny < 0 || ny >= static_cast<int>(H)) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int nx = static_cast<int>(x) + dx;
                        if (nx < 0 || nx >= static_cast<int>(W)) continue;
                        if (valid[static_cast<size_t>(ny) * W + static_cast<size_t>(nx)]) { touches = true; break; }
                    }
                }
                if (touches) { inQueue[idx] = 1u; frontier.push_back(static_cast<uint32_t>(idx)); }
            }
        }

        struct PendingWrite { size_t idx; glm::vec3 rgb; glm::vec3 norm; float rough, metal, ao, sub; };
        std::vector<PendingWrite> writes;
        std::vector<uint32_t> nextFrontier;

        for (int iter = 0; iter < iterations && !frontier.empty(); ++iter) {
            writes.clear(); writes.reserve(frontier.size());
            nextFrontier.clear();

            for (uint32_t uIdx : frontier) {
                const size_t idx = static_cast<size_t>(uIdx);
                if (valid[idx]) continue;
                const uint32_t x = uIdx % W, y = uIdx / W;
                glm::vec3 rgbSum(0.0f), normSum(0.0f);
                float rSum = 0.0f, mSum = 0.0f, aSum = 0.0f, sSum = 0.0f;
                int cnt = 0;

                for (int dy = -1; dy <= 1; ++dy) {
                    const int ny = static_cast<int>(y) + dy;
                    if (ny < 0 || ny >= static_cast<int>(H)) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        const int nx = static_cast<int>(x) + dx;
                        if (nx < 0 || nx >= static_cast<int>(W)) continue;
                        const size_t nIdx = static_cast<size_t>(ny) * W + static_cast<size_t>(nx);
                        if (valid[nIdx]) {
                            rgbSum  += glm::vec3(maps.albedo.data[nIdx]);
                            normSum += maps.normal.data[nIdx];
                            rSum    += maps.roughness.data[nIdx];
                            mSum    += maps.metallic.data[nIdx];
                            aSum    += maps.ao.data[nIdx];
                            sSum    += maps.subsurface.data[nIdx];
                            ++cnt;
                        }
                    }
                }
                if (cnt > 0) {
                    const float inv = 1.0f / static_cast<float>(cnt);
                    const float nLen = glm::length(normSum);
                    writes.push_back({idx, rgbSum * inv, (nLen > 1e-4f) ? (normSum / nLen) : glm::vec3(0,0,1),
                                      rSum * inv, mSum * inv, aSum * inv, sSum * inv});
                }
            }

            for (const auto& w : writes) {
                maps.albedo.data[w.idx].r   = w.rgb.r;
                maps.albedo.data[w.idx].g   = w.rgb.g;
                maps.albedo.data[w.idx].b   = w.rgb.b;
                maps.normal.data[w.idx]     = w.norm;
                maps.roughness.data[w.idx]  = w.rough;
                maps.metallic.data[w.idx]   = w.metal;
                maps.ao.data[w.idx]         = w.ao;
                maps.subsurface.data[w.idx] = w.sub;
                valid[w.idx] = 1u;
            }
            for (const auto& w : writes) {
                const uint32_t x = static_cast<uint32_t>(w.idx % W);
                const uint32_t y = static_cast<uint32_t>(w.idx / W);
                for (int dy = -1; dy <= 1; ++dy) {
                    const int ny = static_cast<int>(y) + dy;
                    if (ny < 0 || ny >= static_cast<int>(H)) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int nx = static_cast<int>(x) + dx;
                        if (nx < 0 || nx >= static_cast<int>(W)) continue;
                        const size_t nIdx = static_cast<size_t>(ny) * W + static_cast<size_t>(nx);
                        if (!valid[nIdx] && !inQueue[nIdx]) {
                            inQueue[nIdx] = 1u;
                            nextFrontier.push_back(static_cast<uint32_t>(nIdx));
                        }
                    }
                }
            }
            frontier.swap(nextFrontier);
        }
    }

} // namespace Lynn::ProcTex::Ops
