#pragma once

#include <glm/glm.hpp>
#include <glm/gtc/packing.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <vector>

namespace Lynn::ProcTex {

    constexpr float kPi    = 3.14159265358979323846f;
    constexpr float kTwoPi = 6.28318530717958647692f;

    // Tile-parallel row-band executor (implemented in ProcTex.cpp).
    // Automatically serializes nested calls to prevent thread oversubscription during batch synthesis.
    void parallelForRows(uint32_t height, const std::function<void(uint32_t yStart, uint32_t yEnd)>& fn);
    void setThreadInBatchWorker(bool active);

    inline int wrapIndex(int i, int n) {
        if (n <= 0) return 0;
        const int r = i % n;
        return r < 0 ? r + n : r;
    }

    inline int clampIndex(int i, int n) {
        return std::clamp(i, 0, std::max(0, n - 1));
    }

    inline float linearToSrgb(float v) {
        const float c = std::clamp(v, 0.0f, 1.0f);
        return (c <= 0.0031308f) ? (c * 12.92f)
                                 : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
    }

    inline float srgbToLinear(float s) {
        const float c = std::clamp(s, 0.0f, 1.0f);
        return (c <= 0.04045f) ? (c / 12.92f)
                               : std::pow((c + 0.055f) / 1.055f, 2.4f);
    }

    inline uint8_t linearToSrgbU8(float v) {
        return static_cast<uint8_t>(std::clamp(std::round(linearToSrgb(v) * 255.0f), 0.0f, 255.0f));
    }

    inline uint8_t linearToUnormU8(float v) {
        return static_cast<uint8_t>(std::clamp(std::round(std::clamp(v, 0.0f, 1.0f) * 255.0f), 0.0f, 255.0f));
    }

    // -------------------------------------------------------------------------
    // Generic Linear Floating-Point Image Buffers (1, 2, 3, 4 channels)
    // -------------------------------------------------------------------------
    struct FloatImage1 {
        uint32_t width{0u};
        uint32_t height{0u};
        std::vector<float> data{};

        FloatImage1() = default;
        FloatImage1(uint32_t w, uint32_t h, float fill = 0.0f)
            : width(w), height(h), data(static_cast<size_t>(w) * h, fill) {}

        bool empty() const { return width == 0u || height == 0u || data.empty(); }
        float& at(uint32_t x, uint32_t y) { return data[static_cast<size_t>(y) * width + x]; }
        float  at(uint32_t x, uint32_t y) const { return data[static_cast<size_t>(y) * width + x]; }

        float atWrapped(int x, int y, bool wrap = true) const {
            const int ix = wrap ? wrapIndex(x, static_cast<int>(width))  : clampIndex(x, static_cast<int>(width));
            const int iy = wrap ? wrapIndex(y, static_cast<int>(height)) : clampIndex(y, static_cast<int>(height));
            return data[static_cast<size_t>(iy) * width + static_cast<size_t>(ix)];
        }

        float sampleBilinear(float u, float v, bool wrap = true) const {
            const float fx = u * static_cast<float>(width)  - 0.5f;
            const float fy = v * static_cast<float>(height) - 0.5f;
            const int x0 = static_cast<int>(std::floor(fx));
            const int y0 = static_cast<int>(std::floor(fy));
            const float tx = fx - static_cast<float>(x0);
            const float ty = fy - static_cast<float>(y0);
            const float a = atWrapped(x0,     y0,     wrap);
            const float b = atWrapped(x0 + 1, y0,     wrap);
            const float c = atWrapped(x0,     y0 + 1, wrap);
            const float d = atWrapped(x0 + 1, y0 + 1, wrap);
            return glm::mix(glm::mix(a, b, tx), glm::mix(c, d, tx), ty);
        }

        void normalize(float outMin = 0.0f, float outMax = 1.0f) {
            if (data.empty()) return;
            float lo = data[0], hi = data[0];
            for (float v : data) { lo = std::min(lo, v); hi = std::max(hi, v); }
            const float span = std::max(hi - lo, 1e-6f);
            for (float& v : data) v = outMin + ((v - lo) / span) * (outMax - outMin);
        }
    };

    struct FloatImage2 {
        uint32_t width{0u};
        uint32_t height{0u};
        std::vector<glm::vec2> data{};

        FloatImage2() = default;
        FloatImage2(uint32_t w, uint32_t h, const glm::vec2& fill = glm::vec2(0.0f))
            : width(w), height(h), data(static_cast<size_t>(w) * h, fill) {}

        bool empty() const { return width == 0u || height == 0u || data.empty(); }
        glm::vec2&       at(uint32_t x, uint32_t y) { return data[static_cast<size_t>(y) * width + x]; }
        const glm::vec2& at(uint32_t x, uint32_t y) const { return data[static_cast<size_t>(y) * width + x]; }
    };

    struct FloatImage3 {
        uint32_t width{0u};
        uint32_t height{0u};
        std::vector<glm::vec3> data{};

        FloatImage3() = default;
        FloatImage3(uint32_t w, uint32_t h, const glm::vec3& fill = glm::vec3(0.0f, 0.0f, 1.0f))
            : width(w), height(h), data(static_cast<size_t>(w) * h, fill) {}

        bool empty() const { return width == 0u || height == 0u || data.empty(); }
        glm::vec3&       at(uint32_t x, uint32_t y) { return data[static_cast<size_t>(y) * width + x]; }
        const glm::vec3& at(uint32_t x, uint32_t y) const { return data[static_cast<size_t>(y) * width + x]; }

        const glm::vec3& atWrapped(int x, int y, bool wrap = true) const {
            const int ix = wrap ? wrapIndex(x, static_cast<int>(width))  : clampIndex(x, static_cast<int>(width));
            const int iy = wrap ? wrapIndex(y, static_cast<int>(height)) : clampIndex(y, static_cast<int>(height));
            return data[static_cast<size_t>(iy) * width + static_cast<size_t>(ix)];
        }
    };

    struct FloatImage4 {
        uint32_t width{0u};
        uint32_t height{0u};
        std::vector<glm::vec4> data{};

        FloatImage4() = default;
        FloatImage4(uint32_t w, uint32_t h, const glm::vec4& fill = glm::vec4(0.0f, 0.0f, 0.0f, 1.0f))
            : width(w), height(h), data(static_cast<size_t>(w) * h, fill) {}

        bool empty() const { return width == 0u || height == 0u || data.empty(); }
        glm::vec4&       at(uint32_t x, uint32_t y) { return data[static_cast<size_t>(y) * width + x]; }
        const glm::vec4& at(uint32_t x, uint32_t y) const { return data[static_cast<size_t>(y) * width + x]; }

        const glm::vec4& atWrapped(int x, int y, bool wrap = true) const {
            const int ix = wrap ? wrapIndex(x, static_cast<int>(width))  : clampIndex(x, static_cast<int>(width));
            const int iy = wrap ? wrapIndex(y, static_cast<int>(height)) : clampIndex(y, static_cast<int>(height));
            return data[static_cast<size_t>(iy) * width + static_cast<size_t>(ix)];
        }
    };

    // Per-pixel authoring sample passed to MaterialBuilder / domain evaluators.
    struct MaterialSample {
        glm::vec3 albedo{0.18f};
        float     alpha{1.0f};
        float     height{0.5f};
        float     roughness{0.75f};
        float     metallic{0.0f};
        float     ao{1.0f};
        float     cavity{1.0f};
        glm::vec3 specularColor{1.0f, 1.0f, 1.0f};
        float     specularLevel{0.5f};              // 0.5 -> standard 4% dielectric F0
        glm::vec2 anisotropyDir{1.0f, 0.0f};        // Tangent-space brushed/flow direction
        float     anisotropyStrength{0.0f};         // [0, 1]
        float     clearcoat{0.0f};                  // [0, 1]
        float     clearcoatRoughness{0.08f};        // [0.04, 1]
        float     subsurface{0.0f};                 // [0, 1]
        glm::vec3 emission{0.0f};                   // Linear HDR radiance (may exceed 1.0!)
        float     emissionPhase{0.0f};
    };

    // Complete 12-channel linear floating-point working canvas for AAA 8-slot PBR materials.
    struct MaterialMaps {
        uint32_t width{0u};
        uint32_t height{0u};

        FloatImage4 albedo{};       // Linear RGB + opacity/cutout in .a
        FloatImage3 normal{};       // Tangent-space unit normal in [-1, 1]
        FloatImage1 heightMap{};    // Height / displacement in [0, 1]
        FloatImage1 roughness{};    // Perceptual roughness in [0, 1]
        FloatImage1 metallic{};     // Metalness in [0, 1]
        FloatImage1 ao{};           // Ambient occlusion in [0, 1]
        FloatImage1 cavity{};       // Fine specular cavity occlusion in [0, 1]
        FloatImage4 specular{};     // RGB = specular F0 color tint, A = specular level (0.5 = 4%)
        FloatImage4 anisotropy{};   // RG = tangent flow dir [-1, 1], B = strength, A = coherence
        FloatImage2 clearcoat{};    // X = clearcoat weight, Y = clearcoat roughness
        FloatImage1 subsurface{};   // Subsurface / translucency mask in [0, 1]
        FloatImage4 emission{};     // Linear HDR RGB (unbounded [0, inf)) + A = pulse/mask
        FloatImage4 detail{};       // RG = detail normal XY [-1, 1], B = mask, A = rough delta [-1, 1]

        // Addressing & sparse upload feature flags
        bool tileable{true};
        bool isEquirectangular{false};
        bool hasAlphaCutout{false};
        bool hasMetallic{false};
        bool hasSpecular{false};
        bool hasAnisotropy{false};
        bool hasSurfaceParams{false};
        bool hasEmission{false};
        bool hasHdrEmission{false};
        bool hasDetail{false};
        bool isHdrSky{false};

        MaterialMaps() = default;
        MaterialMaps(uint32_t w, uint32_t h, bool isTileable = true, bool alphaCutout = false)
            : width(w),
              height(h),
              albedo(w, h, glm::vec4(0.5f, 0.5f, 0.5f, 1.0f)),
              normal(w, h, glm::vec3(0.0f, 0.0f, 1.0f)),
              heightMap(w, h, 0.5f),
              roughness(w, h, 0.75f),
              metallic(w, h, 0.0f),
              ao(w, h, 1.0f),
              cavity(w, h, 1.0f),
              specular(w, h, glm::vec4(1.0f, 1.0f, 1.0f, 0.5f)),
              anisotropy(w, h, glm::vec4(1.0f, 0.0f, 0.0f, 1.0f)),
              clearcoat(w, h, glm::vec2(0.0f, 0.10f)),
              subsurface(w, h, 0.0f),
              emission(w, h, glm::vec4(0.0f, 0.0f, 0.0f, 1.0f)),
              detail(w, h, glm::vec4(0.0f, 0.0f, 0.0f, 0.0f)),
              tileable(isTileable),
              hasAlphaCutout(alphaCutout) {}

        // Scans channels to determine sparse upload flags (skips uploading constant default maps!)
        void detectFeatureFlags() {
            const size_t n = albedo.data.size();
            hasMetallic      = false;
            hasSpecular      = false;
            hasAnisotropy    = false;
            hasSurfaceParams = false;
            hasEmission      = false;
            hasHdrEmission   = false;
            hasDetail        = false;

            for (size_t i = 0; i < n; ++i) {
                if (!hasAlphaCutout && albedo.data[i].a < 0.98f) hasAlphaCutout = true;
                if (!hasMetallic && metallic.data[i] > 0.01f) hasMetallic = true;

                const auto& sp = specular.data[i];
                if (!hasSpecular && (std::abs(sp.r - 1.0f) > 0.02f || std::abs(sp.g - 1.0f) > 0.02f ||
                                     std::abs(sp.b - 1.0f) > 0.02f || std::abs(sp.a - 0.5f) > 0.03f)) {
                    hasSpecular = true;
                }
                if (!hasAnisotropy && anisotropy.data[i].z > 0.015f) hasAnisotropy = true;
                if (!hasSurfaceParams && (clearcoat.data[i].x > 0.015f || subsurface.data[i] > 0.015f)) {
                    hasSurfaceParams = true;
                }
                const auto& em = emission.data[i];
                const float maxEm = std::max({em.r, em.g, em.b});
                if (maxEm > 0.005f) {
                    hasEmission = true;
                    if (maxEm > 1.05f) hasHdrEmission = true;
                }
                if (!hasDetail && detail.data[i].z > 0.01f) hasDetail = true;
            }
        }

        // Slot 0: sRGB Albedo + linear Alpha (VK_FORMAT_R8G8B8A8_SRGB)
        std::vector<uint8_t> packAlbedoRgbaSrgb() const {
            const size_t n = static_cast<size_t>(width) * height;
            std::vector<uint8_t> out(n * 4u);
            for (size_t i = 0; i < n; ++i) {
                const glm::vec4& c = albedo.data[i];
                out[i * 4u + 0u] = linearToSrgbU8(c.r);
                out[i * 4u + 1u] = linearToSrgbU8(c.g);
                out[i * 4u + 2u] = linearToSrgbU8(c.b);
                out[i * 4u + 3u] = linearToUnormU8(c.a);
            }
            return out;
        }

        // Slot 1: Tangent-space Normal (VK_FORMAT_R8G8B8A8_UNORM)
        std::vector<uint8_t> packNormalRgbaUnorm() const {
            const size_t n = static_cast<size_t>(width) * height;
            std::vector<uint8_t> out(n * 4u);
            for (size_t i = 0; i < n; ++i) {
                const glm::vec3 raw = normal.data[i];
                const float len = glm::length(raw);
                const glm::vec3 nrm = (len > 1e-5f) ? (raw / len) : glm::vec3(0.0f, 0.0f, 1.0f);
                out[i * 4u + 0u] = linearToUnormU8(nrm.x * 0.5f + 0.5f);
                out[i * 4u + 1u] = linearToUnormU8(nrm.y * 0.5f + 0.5f);
                out[i * 4u + 2u] = linearToUnormU8(nrm.z * 0.5f + 0.5f);
                out[i * 4u + 3u] = 255u;
            }
            return out;
        }

        // Slot 2: glTF 2.0 ORM + Cavity (R=AO, G=Roughness, B=Metallic, A=Cavity)
        std::vector<uint8_t> packOrmRgbaUnorm() const {
            const size_t n = static_cast<size_t>(width) * height;
            std::vector<uint8_t> out(n * 4u);
            for (size_t i = 0; i < n; ++i) {
                out[i * 4u + 0u] = linearToUnormU8(ao.data[i]);
                out[i * 4u + 1u] = linearToUnormU8(roughness.data[i]);
                out[i * 4u + 2u] = linearToUnormU8(metallic.data[i]);
                out[i * 4u + 3u] = linearToUnormU8(cavity.data[i]);
            }
            return out;
        }

        // Slot 3: Specular F0 Color Tint (sRGB) + Specular Level (linear [0,1] where 0.5=4%)
        std::vector<uint8_t> packSpecularRgbaSrgb() const {
            const size_t n = static_cast<size_t>(width) * height;
            std::vector<uint8_t> out(n * 4u);
            for (size_t i = 0; i < n; ++i) {
                const glm::vec4& s = specular.data[i];
                out[i * 4u + 0u] = linearToSrgbU8(s.r);
                out[i * 4u + 1u] = linearToSrgbU8(s.g);
                out[i * 4u + 2u] = linearToSrgbU8(s.b);
                out[i * 4u + 3u] = linearToUnormU8(s.a);
            }
            return out;
        }

        // Slot 4: Anisotropy / Tangent Flow (RG=dir [-1,1]->[0,1], B=strength, A=coherence)
        std::vector<uint8_t> packAnisotropyRgbaUnorm() const {
            const size_t n = static_cast<size_t>(width) * height;
            std::vector<uint8_t> out(n * 4u);
            for (size_t i = 0; i < n; ++i) {
                const glm::vec4& a = anisotropy.data[i];
                glm::vec2 dir(a.x, a.y);
                const float len = glm::length(dir);
                dir = (len > 1e-4f) ? (dir / len) : glm::vec2(1.0f, 0.0f);
                out[i * 4u + 0u] = linearToUnormU8(dir.x * 0.5f + 0.5f);
                out[i * 4u + 1u] = linearToUnormU8(dir.y * 0.5f + 0.5f);
                out[i * 4u + 2u] = linearToUnormU8(a.z);
                out[i * 4u + 3u] = linearToUnormU8(a.w);
            }
            return out;
        }

        // Slot 5: SurfaceParams (R=Height, G=Clearcoat Weight, B=Clearcoat Roughness, A=Subsurface)
        std::vector<uint8_t> packSurfaceParamsRgbaUnorm() const {
            const size_t n = static_cast<size_t>(width) * height;
            std::vector<uint8_t> out(n * 4u);
            for (size_t i = 0; i < n; ++i) {
                out[i * 4u + 0u] = linearToUnormU8(heightMap.data[i]);
                out[i * 4u + 1u] = linearToUnormU8(clearcoat.data[i].x);
                out[i * 4u + 2u] = linearToUnormU8(clearcoat.data[i].y);
                out[i * 4u + 3u] = linearToUnormU8(subsurface.data[i]);
            }
            return out;
        }

        // Slot 6 (LDR): sRGB Emissive + Phase (VK_FORMAT_R8G8B8A8_SRGB)
        std::vector<uint8_t> packEmissionRgbaSrgb() const {
            const size_t n = static_cast<size_t>(width) * height;
            std::vector<uint8_t> out(n * 4u);
            for (size_t i = 0; i < n; ++i) {
                const glm::vec4& e = emission.data[i];
                out[i * 4u + 0u] = linearToSrgbU8(e.r);
                out[i * 4u + 1u] = linearToSrgbU8(e.g);
                out[i * 4u + 2u] = linearToSrgbU8(e.b);
                out[i * 4u + 3u] = linearToUnormU8(e.a);
            }
            return out;
        }

        // Slot 6 (HDR) or HDR Sky Dome: IEEE-754 FP16 (VK_FORMAT_R16G16B16A16_SFLOAT, 8 bytes/px)
        std::vector<uint8_t> packEmissionRgbaFp16() const {
            const size_t n = static_cast<size_t>(width) * height;
            std::vector<uint8_t> out(n * 8u);
            auto* dst = reinterpret_cast<uint64_t*>(out.data());
            for (size_t i = 0; i < n; ++i) {
                const glm::vec4 e = glm::max(emission.data[i], glm::vec4(0.0f));
                dst[i] = glm::packHalf4x16(e);
            }
            return out;
        }

        // Slot 7: Detail Normal XY + Blend Mask + Roughness Delta (VK_FORMAT_R8G8B8A8_UNORM)
        std::vector<uint8_t> packDetailRgbaUnorm() const {
            const size_t n = static_cast<size_t>(width) * height;
            std::vector<uint8_t> out(n * 4u);
            for (size_t i = 0; i < n; ++i) {
                const glm::vec4& d = detail.data[i];
                out[i * 4u + 0u] = linearToUnormU8(d.x * 0.5f + 0.5f);
                out[i * 4u + 1u] = linearToUnormU8(d.y * 0.5f + 0.5f);
                out[i * 4u + 2u] = linearToUnormU8(d.z);
                out[i * 4u + 3u] = linearToUnormU8(d.w * 0.5f + 0.5f);
            }
            return out;
        }
    };

} // namespace Lynn::ProcTex
