#pragma once

#include "ProcTexTypes.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace Lynn::ProcTex::Noise {

    // -------------------------------------------------------------------------
    // Curve & Remapping Primitives
    // -------------------------------------------------------------------------
    inline float smoothstep(float e0, float e1, float x) {
        const float d = e1 - e0;
        if (std::abs(d) < 1e-6f) return (x >= e1) ? 1.0f : 0.0f;
        const float t = std::clamp((x - e0) / d, 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    }

    inline float smootherstep(float e0, float e1, float x) {
        const float d = e1 - e0;
        if (std::abs(d) < 1e-6f) return (x >= e1) ? 1.0f : 0.0f;
        const float t = std::clamp((x - e0) / d, 0.0f, 1.0f);
        return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
    }

    inline float quintic(float t) {
        return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
    }

    inline float remap(float v, float inLo, float inHi, float outLo = 0.0f, float outHi = 1.0f) {
        const float d = inHi - inLo;
        if (std::abs(d) < 1e-6f) return outLo;
        const float t = std::clamp((v - inLo) / d, 0.0f, 1.0f);
        return outLo + t * (outHi - outLo);
    }

    inline float bias(float x, float b) {
        const float cx = std::clamp(x, 0.0f, 1.0f);
        const float cb = std::clamp(b, 1e-4f, 1.0f - 1e-4f);
        return cx / (((1.0f / cb - 2.0f) * (1.0f - cx)) + 1.0f);
    }

    inline float gain(float x, float g) {
        const float cx = std::clamp(x, 0.0f, 1.0f);
        if (cx < 0.5f) return bias(cx * 2.0f, g) * 0.5f;
        return bias(cx * 2.0f - 1.0f, 1.0f - g) * 0.5f + 0.5f;
    }

    inline float terrace(float x, int steps, float sharpness = 0.5f) {
        const float s = static_cast<float>(std::max(steps, 1));
        const float v = std::clamp(x, 0.0f, 1.0f) * s;
        const float i = std::floor(v);
        const float f = v - i;
        const float k = std::clamp(sharpness, 0.01f, 0.99f);
        const float smoothed = smoothstep(0.5f - 0.5f * (1.0f - k), 0.5f + 0.5f * (1.0f - k), f);
        return std::clamp((i + smoothed) / s, 0.0f, 1.0f);
    }

    // -------------------------------------------------------------------------
    // Physically Calibrated Multi-Stop Color Ramps, Natural Shift & Thin-Film
    // -------------------------------------------------------------------------
    struct ColorStop {
        float t{0.0f};
        glm::vec3 color{0.5f};
    };

    inline glm::vec3 sampleColorRamp(float x, const ColorStop* stops, size_t count) {
        if (!stops || count == 0u) return glm::vec3(0.5f);
        const float cx = std::clamp(x, 0.0f, 1.0f);
        if (cx <= stops[0].t) return stops[0].color;
        for (size_t i = 1u; i < count; ++i) {
            if (cx <= stops[i].t) {
                const float f = smoothstep(stops[i - 1u].t, stops[i].t, cx);
                return glm::mix(stops[i - 1u].color, stops[i].color, f);
            }
        }
        return stops[count - 1u].color;
    }

    template <size_t N>
    inline glm::vec3 sampleColorRamp(float x, const std::array<ColorStop, N>& stops) {
        return sampleColorRamp(x, stops.data(), N);
    }

    inline glm::vec3 applyNaturalColorShift(const glm::vec3& rgb, float warmthShift, float lumaMul, float satMul = 1.0f) {
        const float luma = rgb.r * 0.2126f + rgb.g * 0.7152f + rgb.b * 0.0722f;
        glm::vec3 c = glm::mix(glm::vec3(luma), rgb, satMul);
        c.r *= (1.0f + warmthShift * 0.14f);
        c.g *= (1.0f + warmthShift * 0.04f);
        c.b *= (1.0f - warmthShift * 0.16f);
        return glm::clamp(c * lumaMul, glm::vec3(0.0f), glm::vec3(1.0f));
    }

    // Airy thin-film spectral interference RGB (oil slick, dichroic glass, astral prism metals)
    inline glm::vec3 thinFilmSpectralRgb(float opdNm, float phaseRad = 0.0f) {
        const glm::vec3 lambda(650.0f, 515.0f, 445.0f);
        const glm::vec3 phase = (kTwoPi * opdNm) / lambda + glm::vec3(phaseRad);
        return 0.5f + 0.5f * glm::vec3(std::cos(phase.r), std::cos(phase.g), std::cos(phase.b));
    }

    // -------------------------------------------------------------------------
    // Deterministic Periodic Integer Hashing + Gradient LUT
    // -------------------------------------------------------------------------
    inline uint32_t hashInt2Periodic(int ix, int iy, int periodX, int periodY, uint32_t seed) {
        const int wx = wrapIndex(ix, std::max(periodX, 1));
        const int wy = wrapIndex(iy, std::max(periodY, 1));
        uint32_t h = seed * 0x9e3779b9u
                   ^ (static_cast<uint32_t>(wx) * 0x85ebca6bu)
                   ^ (static_cast<uint32_t>(wy) * 0xc2b2ae35u);
        h ^= (h >> 16);
        h *= 0x7feb352du;
        h ^= (h >> 15);
        h *= 0x846ca68bu;
        h ^= (h >> 16);
        return h;
    }

    inline float hashFloatPeriodic(int ix, int iy, int periodX, int periodY, uint32_t seed) {
        return static_cast<float>(hashInt2Periodic(ix, iy, periodX, periodY, seed) & 0x00ffffffu)
             / static_cast<float>(0x01000000u);
    }

    inline float hash1(uint32_t x) {
        x ^= (x >> 16);
        x *= 0x7feb352du;
        x ^= (x >> 15);
        x *= 0x846ca68bu;
        x ^= (x >> 16);
        return static_cast<float>(x & 0x00ffffffu) / static_cast<float>(0x01000000u);
    }

    inline const std::array<glm::vec2, 256>& gradientTable256() {
        static const std::array<glm::vec2, 256> kTable = []() {
            std::array<glm::vec2, 256> t{};
            for (size_t i = 0; i < 256; ++i) {
                const float a = (static_cast<float>(i) / 256.0f) * kTwoPi;
                t[i] = glm::vec2(std::cos(a), std::sin(a));
            }
            return t;
        }();
        return kTable;
    }

    inline glm::vec2 grad2Periodic(int ix, int iy, int periodX, int periodY, uint32_t seed) {
        const uint32_t h = hashInt2Periodic(ix, iy, periodX, periodY, seed);
        return gradientTable256()[(h >> 16) & 255u];
    }

    // Strictly Tileable 2D Perlin Gradient Noise in [0, 1]
    inline float periodicPerlin(float u, float v, int periodX, int periodY, uint32_t seed) {
        const int px = std::max(periodX, 1);
        const int py = std::max(periodY, 1);
        const float fx = u * static_cast<float>(px);
        const float fy = v * static_cast<float>(py);
        const int ix = static_cast<int>(std::floor(fx));
        const int iy = static_cast<int>(std::floor(fy));
        const float tx = fx - static_cast<float>(ix);
        const float ty = fy - static_cast<float>(iy);

        const glm::vec2 g00 = grad2Periodic(ix,     iy,     px, py, seed);
        const glm::vec2 g10 = grad2Periodic(ix + 1, iy,     px, py, seed);
        const glm::vec2 g01 = grad2Periodic(ix,     iy + 1, px, py, seed);
        const glm::vec2 g11 = grad2Periodic(ix + 1, iy + 1, px, py, seed);

        const float n00 = g00.x * tx          + g00.y * ty;
        const float n10 = g10.x * (tx - 1.0f) + g10.y * ty;
        const float n01 = g01.x * tx          + g01.y * (ty - 1.0f);
        const float n11 = g11.x * (tx - 1.0f) + g11.y * (ty - 1.0f);

        const float ux = quintic(tx);
        const float uy = quintic(ty);
        const float val = glm::mix(glm::mix(n00, n10, ux), glm::mix(n01, n11, ux), uy);
        return std::clamp(val * 0.70710678f + 0.5f, 0.0f, 1.0f);
    }

    inline float periodicFbm(float u, float v, int basePX, int basePY,
                             int octaves, uint32_t seed, float gainVal = 0.5f) {
        float sum = 0.0f, amp = 1.0f, norm = 0.0f;
        int px = std::max(basePX, 1), py = std::max(basePY, 1);
        for (int i = 0; i < octaves; ++i) {
            sum += periodicPerlin(u, v, px, py, seed + static_cast<uint32_t>(i) * 101u) * amp;
            norm += amp;
            px *= 2; py *= 2; amp *= gainVal;
        }
        return sum / std::max(norm, 1e-6f);
    }

    // Integer-matrix rotated-octave fBm (eliminates grid alignment while staying 100% periodic!)
    inline float periodicFbmRotated(float u, float v, int baseP,
                                    int octaves, uint32_t seed, float gainVal = 0.5f) {
        float sum = 0.0f, amp = 1.0f, norm = 0.0f;
        int p = std::max(baseP, 1);
        float cu = u, cv = v;
        for (int i = 0; i < octaves; ++i) {
            sum += periodicPerlin(cu, cv, p, p, seed + static_cast<uint32_t>(i) * 131u) * amp;
            norm += amp;
            if ((i & 1) == 0) {
                const float nu = cu + cv, nv = -cu + cv;
                cu = nu; cv = nv;
                p = std::max(1, (p * 3) / 2);
            } else {
                const float nu = cu - cv, nv = cu + cv;
                cu = nu; cv = nv;
                p = std::max(1, (p * 4) / 3);
            }
            amp *= gainVal;
        }
        return sum / std::max(norm, 1e-6f);
    }

    inline float periodicRidged(float u, float v, int basePX, int basePY,
                                int octaves, uint32_t seed, float sharpness = 1.6f) {
        float sum = 0.0f, amp = 1.0f, norm = 0.0f, weight = 1.0f;
        int px = std::max(basePX, 1), py = std::max(basePY, 1);
        for (int i = 0; i < octaves; ++i) {
            const float n = periodicPerlin(u, v, px, py, seed + static_cast<uint32_t>(i) * 137u);
            float ridge = 1.0f - std::abs(n * 2.0f - 1.0f);
            ridge = std::pow(std::clamp(ridge, 0.0f, 1.0f), sharpness) * weight;
            weight = std::clamp(ridge * 1.6f, 0.2f, 1.0f);
            sum += ridge * amp;
            norm += amp;
            px *= 2; py *= 2; amp *= 0.5f;
        }
        return std::clamp(sum / std::max(norm, 1e-6f), 0.0f, 1.0f);
    }

    inline float periodicRidgedRotated(float u, float v, int baseP,
                                       int octaves, uint32_t seed, float sharpness = 1.7f) {
        float sum = 0.0f, amp = 1.0f, norm = 0.0f, weight = 1.0f;
        int p = std::max(baseP, 1);
        float cu = u, cv = v;
        for (int i = 0; i < octaves; ++i) {
            const float n = periodicPerlin(cu, cv, p, p, seed + static_cast<uint32_t>(i) * 179u);
            float ridge = 1.0f - std::abs(n * 2.0f - 1.0f);
            ridge = std::pow(std::clamp(ridge, 0.0f, 1.0f), sharpness) * weight;
            weight = std::clamp(ridge * 1.55f, 0.22f, 1.0f);
            sum += ridge * amp;
            norm += amp;
            const float nu = cu + cv, nv = -cu + cv;
            cu = nu; cv = nv;
            p = std::max(1, (p * 11) / 8);
            amp *= 0.52f;
        }
        return std::clamp(sum / std::max(norm, 1e-6f), 0.0f, 1.0f);
    }

    inline float periodicBillow(float u, float v, int basePX, int basePY, int octaves, uint32_t seed) {
        float sum = 0.0f, amp = 1.0f, norm = 0.0f;
        int px = std::max(basePX, 1), py = std::max(basePY, 1);
        for (int i = 0; i < octaves; ++i) {
            const float n = periodicPerlin(u, v, px, py, seed + static_cast<uint32_t>(i) * 163u);
            sum += std::abs(n * 2.0f - 1.0f) * amp;
            norm += amp;
            px *= 2; py *= 2; amp *= 0.5f;
        }
        return std::clamp(sum / std::max(norm, 1e-6f), 0.0f, 1.0f);
    }

    inline glm::vec2 domainWarp(float u, float v, int basePX, int basePY,
                                int octaves, float strength, uint32_t seed) {
        const float wx = (periodicFbm(u, v, basePX, basePY, octaves, seed) - 0.5f) * 2.0f * strength;
        const float wy = (periodicFbm(u, v, basePX, basePY, octaves, seed + 4099u) - 0.5f) * 2.0f * strength;
        return glm::vec2(wx, wy);
    }

    inline glm::vec2 periodicCurlWarp(float u, float v, int basePX, int basePY,
                                      int octaves, float strength, uint32_t seed) {
        constexpr float eps = 0.0025f;
        const float dpdv = (periodicFbm(u, v + eps, basePX, basePY, octaves, seed)
                          - periodicFbm(u, v - eps, basePX, basePY, octaves, seed)) / (2.0f * eps);
        const float dpdu = (periodicFbm(u + eps, v, basePX, basePY, octaves, seed)
                          - periodicFbm(u - eps, v, basePX, basePY, octaves, seed)) / (2.0f * eps);
        const float invFreq = 1.0f / static_cast<float>(std::max(basePX + basePY, 2));
        return glm::vec2(dpdv, -dpdu) * (strength * invFreq * 1.6f);
    }

    // -------------------------------------------------------------------------
    // Tileable 2D Worley / Voronoi (F1, F2, Edge, SmoothF1, CellId, Delta)
    // -------------------------------------------------------------------------
    struct WorleySample {
        float f1{1.0f};
        float f2{1.0f};
        float edge{1.0f};
        float smoothF1{1.0f};
        float cellId{0.0f};
        glm::vec2 toCenter{0.0f};
    };

    inline WorleySample periodicWorley(float u, float v, int cellsX, int cellsY,
                                       uint32_t seed, float jitter = 0.92f) {
        const int cxN = std::max(cellsX, 1);
        const int cyN = std::max(cellsY, 1);
        const float fx = u * static_cast<float>(cxN);
        const float fy = v * static_cast<float>(cyN);
        const int cx = static_cast<int>(std::floor(fx));
        const int cy = static_cast<int>(std::floor(fy));

        float f1 = 1e6f, f2 = 1e6f, bestId = 0.0f, smoothSum = 0.0f;
        glm::vec2 bestDelta(0.0f);
        constexpr float kSmoothK = 14.0f;

        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const int nx = cx + dx;
                const int ny = cy + dy;
                const uint32_t h1 = hashInt2Periodic(nx, ny, cxN, cyN, seed);
                const uint32_t h2 = hashInt2Periodic(nx, ny, cxN, cyN, seed + 7919u);

                const float ox = 0.5f + (static_cast<float>(h1 & 0xffffu) / 65536.0f - 0.5f) * jitter;
                const float oy = 0.5f + (static_cast<float>(h2 & 0xffffu) / 65536.0f - 0.5f) * jitter;
                const glm::vec2 delta(static_cast<float>(nx) + ox - fx, static_cast<float>(ny) + oy - fy);
                const float dist = std::sqrt(delta.x * delta.x + delta.y * delta.y);
                smoothSum += std::exp(-kSmoothK * dist);

                if (dist < f1) {
                    f2 = f1; f1 = dist;
                    bestDelta = delta;
                    bestId = static_cast<float>((h1 >> 16) & 0xffffu) / 65536.0f;
                } else if (dist < f2) {
                    f2 = dist;
                }
            }
        }

        const float smoothF1 = std::clamp(-std::log(std::max(smoothSum, 1e-6f)) / kSmoothK, 0.0f, 1.5f);
        return WorleySample{f1, f2, f2 - f1, smoothF1, bestId, bestDelta};
    }

    inline float periodicStressCrack(float u, float v, int baseCells, float warpAmp,
                                     float crackWidth, float stressThreshold, uint32_t seed) {
        const glm::vec2 w1 = domainWarp(u, v, std::max(baseCells, 2), std::max(baseCells, 2), 3, warpAmp, seed);
        const glm::vec2 w2 = domainWarp(u + w1.x * 0.5f, v + w1.y * 0.5f, baseCells * 3, baseCells * 3, 2, warpAmp * 0.28f, seed + 311u);
        const auto w = periodicWorley(u + w1.x + w2.x, v + w1.y + w2.y, baseCells, baseCells, seed + 619u, 0.96f);
        const float stressZone = periodicFbm(u, v, std::max(2, baseCells / 2), std::max(2, baseCells / 2), 3, seed + 907u);
        const float stressMask = smoothstep(stressThreshold, std::min(stressThreshold + 0.28f, 0.98f), stressZone);
        const float crack = 1.0f - smoothstep(0.0f, std::max(crackWidth, 0.01f), w.edge);
        return crack * stressMask;
    }

    inline float periodicMicroGrain(float u, float v, int freq, uint32_t seed) {
        const int f1 = std::max(freq, 8);
        const int f2 = f1 * 2;
        const float g1 = periodicPerlin(u, v, f1, f1, seed + 17u);
        const float g2 = periodicPerlin(u + v, -u + v, f1, f1, seed + 53u);
        const float g3 = periodicPerlin(u, v, f2, f2, seed + 97u);
        return std::clamp(0.45f * g1 + 0.30f * g2 + 0.25f * g3, 0.0f, 1.0f);
    }

    inline float periodicAnisotropicFibers(float u, float v, int freqAcross, int freqAlong,
                                           int octaves, uint32_t seed, int shearV = 0) {
        const float su = u + static_cast<float>(shearV) * v;
        return periodicFbm(su, v, std::max(freqAcross, 1), std::max(freqAlong, 1), octaves, seed, 0.52f);
    }

    inline float periodicErosionStreak(float u, float v, int acrossFreq, int alongFreq, uint32_t seed) {
        const float wiggle = (periodicFbm(u, v, acrossFreq, alongFreq * 2, 2, seed) - 0.5f) * 0.035f;
        const float base = periodicAnisotropicFibers(u + wiggle, v, acrossFreq, alongFreq, 3, seed + 41u, 0);
        const float breakUp = periodicFbm(u, v, acrossFreq / 2 + 1, alongFreq + 1, 3, seed + 83u);
        return smoothstep(0.48f, 0.80f, base * 0.72f + breakUp * 0.28f);
    }

    // Periodic oriented wave/Gabor-like brushed streaks (ideal for brushed steel, silk, ripples)
    inline float periodicOrientedWave(float u, float v, int freqX, int freqY, float warpAmp, uint32_t seed) {
        const float warp = (periodicFbm(u, v, std::max(2, freqX / 4), std::max(2, freqY / 4), 3, seed) - 0.5f) * warpAmp;
        const float phase = (u * static_cast<float>(freqX) + v * static_cast<float>(freqY) + warp) * kTwoPi;
        return 0.5f + 0.5f * std::sin(phase);
    }

} // namespace Lynn::ProcTex::Noise
