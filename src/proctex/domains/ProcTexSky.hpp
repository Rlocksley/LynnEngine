#pragma once

#include "../ProcTexTypes.hpp"
#include "../ProcTexNoise.hpp"
#include <algorithm>
#include <cmath>

namespace Lynn::ProcTex::Sky {

    namespace Detail {
        inline float hash31(glm::vec3 p) {
            p = glm::fract(p * glm::vec3(443.8975f, 397.2973f, 491.1871f));
            const float d = glm::dot(p, glm::vec3(p.y, p.z, p.x) + glm::vec3(19.19f));
            p += glm::vec3(d);
            return glm::fract((p.x + p.y) * p.z);
        }

        // Smooth circular 3D-lattice pinpoint starfield (zero square-texel artifacts at any FOV!)
        inline glm::vec3 evalSphericalStars(const glm::vec3& dir, float densityScale, float threshold, float intensity) {
            const glm::vec3 scaled = dir * densityScale;
            const glm::vec3 cell   = glm::floor(scaled);
            const float h = hash31(cell);
            if (h <= threshold) return glm::vec3(0.0f);
            const glm::vec3 local = glm::fract(scaled) - glm::vec3(0.5f);
            const float dist = glm::length(local);
            const float star = Noise::smoothstep(0.24f, 0.02f, dist);
            if (star <= 0.001f) return glm::vec3(0.0f);
            const float mag = 0.65f + 1.85f * std::pow((h - threshold) / std::max(1.0f - threshold, 1e-4f), 2.0f);
            const glm::vec3 tint = glm::mix(glm::vec3(0.68f, 0.86f, 1.0f), glm::vec3(1.0f, 0.86f, 0.62f), glm::fract(h * 73.13f));
            return tint * (star * mag * intensity);
        }
    } // namespace Detail

    // -------------------------------------------------------------------------
    // 1. General Parameterized Atmospheric Equirectangular FP16 HDR Sky Dome
    // -------------------------------------------------------------------------
    struct AtmosphereParams {
        glm::vec3 zenithColor{0.08f, 0.22f, 0.58f};
        glm::vec3 midSkyColor{0.32f, 0.52f, 0.80f};
        glm::vec3 horizonColor{1.05f, 0.68f, 0.36f};
        glm::vec3 groundColor{0.10f, 0.11f, 0.14f};
        glm::vec3 sunColor{1.00f, 0.88f, 0.62f};
        float     sunIntensity{12.0f};      // Linear HDR luminance (>1 triggers Kawase bloom!)
        float     sunAzimuthU{0.25f};       // [0, 1] -> [0, 2pi]
        float     sunElevationRad{0.32f};   // Radians above horizon
        float     cloudCoverage{0.48f};
        float     starIntensity{0.0f};
        bool      mountainHorizon{true};
        uint32_t  seed{8101u};
    };

    inline MaterialMaps generateAtmosphereDome(uint32_t width, uint32_t height, const AtmosphereParams& p) {
        MaterialMaps maps(width, height, /*isTileable=*/true, /*alphaCutout=*/false);
        maps.isEquirectangular = true;
        maps.isHdrSky          = true;
        maps.hasEmission       = true;
        maps.hasHdrEmission    = true;

        const float invW = 1.0f / static_cast<float>(std::max(1u, width));
        const float invH = 1.0f / static_cast<float>(std::max(1u, height));

        const float sunTheta = (p.sunAzimuthU - 0.5f) * kTwoPi;
        const glm::vec3 sunDir = glm::normalize(glm::vec3(
            std::cos(p.sunElevationRad) * std::cos(sunTheta),
            std::sin(p.sunElevationRad),
            std::cos(p.sunElevationRad) * std::sin(sunTheta)));

        parallelForRows(height, [&](uint32_t y0, uint32_t y1) {
            for (uint32_t y = y0; y < y1; ++y) {
                const float v = (static_cast<float>(y) + 0.5f) * invH;
                const float phi = v * kPi; // 0 = +Y zenith, pi/2 = horizon, pi = -Y nadir
                const float sinP = std::sin(phi), cosP = std::cos(phi);

                for (uint32_t x = 0u; x < width; ++x) {
                    const float u = (static_cast<float>(x) + 0.5f) * invW;
                    const float theta = (u - 0.5f) * kTwoPi;
                    const glm::vec3 dir(sinP * std::cos(theta), cosP, sinP * std::sin(theta));
                    const float elev = dir.y;
                    const float sunDot = std::max(glm::dot(dir, sunDir), 0.0f);

                    glm::vec3 col;
                    if (elev >= 0.0f) {
                        const float hBand   = std::pow(1.0f - elev, 3.6f);
                        const float midBand = std::pow(1.0f - elev, 1.35f);
                        col = glm::mix(p.zenithColor, p.midSkyColor, midBand);
                        col = glm::mix(col, p.horizonColor, hBand);
                    } else {
                        col = glm::mix(p.horizonColor * 0.52f, p.groundColor, Noise::smoothstep(0.0f, -0.25f, elev));
                    }

                    // Forward Mie halo + blazing HDR sun disc
                    const float mie = std::pow(sunDot, 12.0f) * 0.45f + std::pow(sunDot, 96.0f) * 1.4f;
                    const float disc = Noise::smoothstep(0.9988f, 0.9996f, sunDot);
                    col += p.sunColor * (mie + disc * p.sunIntensity);

                    // Procedural layered cirrus & sunlit cumulus cloud deck in upper hemisphere
                    if (elev > 0.02f && p.cloudCoverage > 0.02f) {
                        const float proj = 0.28f / (elev + 0.18f);
                        const float cu = std::fmod(dir.x * proj * 0.45f + 10.0f, 1.0f);
                        const float cv = std::fmod(dir.z * proj * 0.45f + 10.0f, 1.0f);
                        const glm::vec2 cw = Noise::domainWarp(cu, cv, 6, 6, 2, 0.065f, p.seed + 17u);
                        const float fbm = Noise::periodicFbm(cu + cw.x, cv + cw.y, 8, 8, 5, p.seed + 41u);
                        const float bil = Noise::periodicBillow(cu * 2.0f, cv * 2.0f, 12, 12, 4, p.seed + 79u);
                        const float raw = fbm * 0.65f + bil * 0.35f;
                        const float fade = Noise::smoothstep(0.03f, 0.22f, elev) * Noise::smoothstep(0.98f, 0.70f, elev);
                        const float dens = Noise::smoothstep(0.94f - p.cloudCoverage * 0.85f, 0.90f, raw) * fade;
                        const glm::vec3 cLit  = glm::mix(glm::vec3(1.00f, 0.97f, 0.94f), p.sunColor * 1.65f, 0.35f + 0.65f * std::pow(sunDot, 3.0f));
                        const glm::vec3 cDark = glm::mix(p.midSkyColor * 0.52f, p.horizonColor * 0.42f, 0.45f);
                        const float rimLit = std::clamp(0.28f + 0.72f * raw + 0.25f * std::pow(sunDot, 4.0f), 0.0f, 1.0f);
                        col = glm::mix(col, glm::mix(cDark, cLit, rimLit), dens * 0.86f);
                    }

                    // Crisp circular pinpoint stars in dusk / night skies
                    if (elev > 0.05f && p.starIntensity > 0.01f) {
                        const float sFade = Noise::smoothstep(0.05f, 0.26f, elev);
                        col += Detail::evalSphericalStars(dir, 230.0f, 0.991f, p.starIntensity * 1.25f) * sFade;
                        col += Detail::evalSphericalStars(dir, 360.0f, 0.988f, p.starIntensity * 0.55f) * sFade;
                    }

                    // Crisp multi-ridge distant alpine horizon with atmospheric aerial perspective
                    if (p.mountainHorizon && elev > -0.01f && elev < 0.095f) {
                        const float farRidge  = 0.018f + 0.048f * Noise::periodicRidged(u, 0.22f, 14, 1, 5, p.seed + 113u, 1.9f);
                        const float nearRidge = 0.006f + 0.030f * Noise::periodicRidged(u + 0.37f, 0.61f, 20, 1, 5, p.seed + 229u, 2.1f);
                        if (elev < farRidge) {
                            const float mFar = Noise::smoothstep(farRidge, farRidge - 0.0022f, elev);
                            const glm::vec3 farCol = glm::mix(p.midSkyColor * 0.48f, p.horizonColor * 0.58f, 0.62f);
                            col = glm::mix(col, farCol, mFar * 0.72f);
                        }
                        if (elev < nearRidge) {
                            const float mNear = Noise::smoothstep(nearRidge, nearRidge - 0.0018f, elev);
                            const glm::vec3 nearCol = glm::mix(p.groundColor * 0.95f, p.horizonColor * 0.34f, Noise::smoothstep(0.0f, nearRidge, elev) * 0.7f);
                            col = glm::mix(col, nearCol, mNear);
                        }
                    }

                    maps.emission.at(x, y) = glm::vec4(glm::max(col, glm::vec3(0.0f)), 1.0f);
                    maps.albedo.at(x, y)   = glm::vec4(glm::clamp(col / (col + glm::vec3(1.0f)), glm::vec3(0.0f), glm::vec3(1.0f)), 1.0f);
                }
            }
        });
        return maps;
    }

    // -------------------------------------------------------------------------
    // 2. General Cosmic Nebula & Total Astral Eclipse FP16 HDR Panorama
    // -------------------------------------------------------------------------
    struct CosmicSkyParams {
        glm::vec3 zenithColor{0.004f, 0.006f, 0.022f};
        glm::vec3 horizonColor{0.030f, 0.070f, 0.138f};
        glm::vec3 nebulaColorA{0.06f, 0.42f, 0.64f};
        glm::vec3 nebulaColorB{0.42f, 0.12f, 0.66f};
        glm::vec3 eclipseDir{-0.24f, 0.25f, -0.94f};
        bool      enableEclipse{true};
        bool      enableOrbitalRings{true};
        float     nebulaIntensity{0.95f};
        uint32_t  seed{9101u};
    };

    inline MaterialMaps generateCosmicDome(uint32_t width, uint32_t height, const CosmicSkyParams& p) {
        MaterialMaps maps(width, height, /*isTileable=*/true, /*alphaCutout=*/false);
        maps.isEquirectangular = true;
        maps.isHdrSky          = true;
        maps.hasEmission       = true;
        maps.hasHdrEmission    = true;

        const float invW = 1.0f / static_cast<float>(std::max(1u, width));
        const float invH = 1.0f / static_cast<float>(std::max(1u, height));
        const glm::vec3 sunDir = glm::normalize(p.eclipseDir);
        const glm::vec3 sRight = glm::normalize(glm::cross(glm::vec3(0.0f, 1.0f, 0.0f), sunDir));
        const glm::vec3 sUp    = glm::cross(sunDir, sRight);

        parallelForRows(height, [&](uint32_t y0, uint32_t y1) {
            for (uint32_t y = y0; y < y1; ++y) {
                const float v = (static_cast<float>(y) + 0.5f) * invH;
                const float phi = v * kPi;
                const float sinP = std::sin(phi), cosP = std::cos(phi);

                for (uint32_t x = 0u; x < width; ++x) {
                    const float u = (static_cast<float>(x) + 0.5f) * invW;
                    const float theta = (u - 0.5f) * kTwoPi;
                    const glm::vec3 dir(sinP * std::cos(theta), cosP, sinP * std::sin(theta));

                    glm::vec3 col = (dir.y < 0.0f)
                        ? glm::mix(p.horizonColor * 0.55f, p.zenithColor * 0.7f, std::clamp(std::pow(-dir.y, 0.55f) * 1.6f, 0.0f, 1.0f))
                        : glm::mix(p.horizonColor, p.zenithColor, Noise::smoothstep(0.0f, 0.72f, dir.y));

                    // Tilted galactic nebula dust cloud bands
                    const float plane = std::exp(-std::abs(glm::dot(dir, glm::normalize(glm::vec3(0.32f, 0.76f, -0.56f)))) * 3.2f);
                    const glm::vec2 nw = Noise::domainWarp(u, v, 5, 4, 3, 0.09f, p.seed + 17u);
                    const float nebA = Noise::periodicFbm(u + nw.x, v + nw.y, 6, 4, 4, p.seed + 41u);
                    const float nebB = Noise::periodicRidged(u - nw.y * 0.5f, v + nw.x * 0.5f, 10, 6, 3, p.seed + 79u, 1.5f);
                    const glm::vec3 nebCol = glm::mix(p.nebulaColorA, p.nebulaColorB, nebA);
                    col += nebCol * std::pow(nebA * 0.65f + nebB * 0.35f, 2.2f) * plane * p.nebulaIntensity * Noise::smoothstep(-0.15f, 0.15f, dir.y);

                    // Orbital celestial rings
                    if (p.enableOrbitalRings && dir.y > -0.05f) {
                        const float fade = Noise::smoothstep(-0.02f, 0.18f, dir.y);
                        const float rA = std::exp(-std::pow(std::abs(glm::dot(dir, glm::normalize(glm::vec3(0.28f, 0.86f, 0.42f)))) * 160.0f, 2.0f));
                        const float rB = std::exp(-std::pow(std::abs(glm::dot(dir, glm::normalize(glm::vec3(-0.48f, 0.80f, -0.36f)))) * 195.0f, 2.0f));
                        col += glm::vec3(0.16f, 0.72f, 1.00f) * rA * 0.32f * fade;
                        col += glm::vec3(0.95f, 0.62f, 0.22f) * rB * 0.24f * fade;
                    }

                    // Crisp 2-tier circular pinpoint HDR starfield (zero square pixels!)
                    if (dir.y > 0.01f) {
                        const float sFade = Noise::smoothstep(0.01f, 0.16f, dir.y);
                        col += Detail::evalSphericalStars(dir, 260.0f, 0.9925f, 1.55f) * sFade;
                        col += Detail::evalSphericalStars(dir, 420.0f, 0.9890f, 0.68f) * sFade;
                    }

                    // Total Astral Eclipse HDR corona + diamond flare (anti-aliased limb!)
                    if (p.enableEclipse) {
                        const float ang = std::acos(std::clamp(glm::dot(dir, sunDir), -1.0f, 1.0f));
                        const float ePhi = std::atan2(glm::dot(dir, sUp), glm::dot(dir, sRight));
                        const float rays = 0.72f + 0.28f * std::sin(ePhi * 6.0f) * std::cos(ePhi * 10.0f);
                        constexpr float discR = 0.052f;
                        const float dOut = std::max(0.0f, ang - discR);

                        const float tight = std::exp(-dOut * 66.0f) * (6.2f + 3.0f * rays);
                        const float mid   = std::exp(-dOut * 15.0f) * (1.10f * rays);
                        const float wide  = std::exp(-dOut * 4.2f)  * 0.24f;
                        float dAng = std::abs(ePhi - 0.72f);
                        dAng = std::min(dAng, kTwoPi - dAng);
                        const float diamond = std::exp(-dOut * 95.0f) * std::exp(-dAng * 6.8f) * 7.8f;

                        const glm::vec3 coronaColor = glm::vec3(1.0f, 0.66f, 0.24f) * tight
                                                    + glm::vec3(0.95f, 0.42f, 0.15f) * mid
                                                    + glm::vec3(0.24f, 0.50f, 0.88f) * wide
                                                    + glm::vec3(1.0f, 0.94f, 0.82f)  * diamond;

                        const float rim = Noise::smoothstep(discR * 0.74f, discR, ang);
                        const glm::vec3 moonCol = glm::mix(glm::vec3(0.003f, 0.004f, 0.010f), glm::vec3(0.28f, 0.12f, 0.04f), rim * rim);
                        const float outsideMask = Noise::smoothstep(discR - 0.0022f, discR + 0.0014f, ang);
                        col = glm::mix(moonCol, col + coronaColor, outsideMask);
                    }

                    maps.emission.at(x, y) = glm::vec4(glm::max(col, glm::vec3(0.0f)), 1.0f);
                    maps.albedo.at(x, y)   = glm::vec4(glm::clamp(col / (col + glm::vec3(1.0f)), glm::vec3(0.0f), glm::vec3(1.0f)), 1.0f);
                }
            }
        });
        return maps;
    }

    // -------------------------------------------------------------------------
    // Curated HDR Sky Presets
    // -------------------------------------------------------------------------
    inline MaterialMaps goldenHour(uint32_t w = 2048u, uint32_t h = 1024u, uint32_t seed = 8101u)   { return generateAtmosphereDome(w, h, {.seed = seed}); }
    inline MaterialMaps alpineDusk(uint32_t w = 2048u, uint32_t h = 1024u, uint32_t seed = 8117u)   {
        return generateAtmosphereDome(w, h, {
            .zenithColor = {0.012f, 0.024f, 0.085f}, .midSkyColor = {0.065f, 0.095f, 0.24f},
            .horizonColor = {0.72f, 0.28f, 0.22f}, .groundColor = {0.025f, 0.028f, 0.042f},
            .sunColor = {1.0f, 0.58f, 0.34f}, .sunIntensity = 8.5f, .sunElevationRad = 0.12f,
            .cloudCoverage = 0.44f, .starIntensity = 1.15f, .seed = seed
        });
    }
    inline MaterialMaps cosmicNebula(uint32_t w = 2048u, uint32_t h = 1024u, uint32_t seed = 9101u) { return generateCosmicDome(w, h, {.enableEclipse = false, .nebulaIntensity = 1.35f, .seed = seed}); }
    inline MaterialMaps astralEclipseHdr(uint32_t w = 2048u, uint32_t h = 1024u, uint32_t seed = 9137u) { return generateCosmicDome(w, h, {.enableEclipse = true, .nebulaIntensity = 1.15f, .seed = seed}); }

} // namespace Lynn::ProcTex::Sky
