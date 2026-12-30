#pragma once

#include <app/App.hpp>
#include <algorithm>
#include <array>
#include <cmath>

namespace LynnDemo {

    struct CameraKeyframe {
        float     time;
        glm::vec3 position;
        glm::vec3 target;
        float     fovDeg;
        float     bankDeg; // Roll around forward axis (+ tilts right wing down)
    };

    struct CameraPose {
        glm::vec3 position{0.0f, 3.2f, 57.5f};
        glm::vec3 direction{0.0f, 0.0f, -1.0f};
        glm::vec3 up{0.0f, 1.0f, 0.0f};
        float     fovRad{glm::radians(62.0f)};
        uint32_t  actIndex{1u};
    };

    struct DemoChoreography {
        static constexpr float CLIP_DURATION = 40.0f;

        static constexpr std::array<float, 6> ACT_START_TIMES = {
            0.0f,   // Act 1: Mirror Causeway Reveal
            6.5f,   // Act 2: Iris Portal Breach & Banked Dive
            13.0f,  // Act 3: Astral Gyroscope & Refracting Tesseract Orbit
            20.5f,  // Act 4: Filigree Shadow Lace & Crystal Pass
            26.5f,  // Act 5: Double-Helix Crystal Spire Corkscrew Ascent
            33.5f   // Act 6: Astral Eclipse Grand Panorama & Loop Return
        };

        static const char* actTitle(uint32_t act) {
            switch (act) {
                case 1u: return "Act 1: Mirror Causeway Reveal";
                case 2u: return "Act 2: Iris Portal Breach";
                case 3u: return "Act 3: Astral Gyroscope & Tesseract";
                case 4u: return "Act 4: Filigree Shadow Lace & Prisms";
                case 5u: return "Act 5: Double-Helix Spire Ascent";
                case 6u: return "Act 6: Astral Eclipse Panorama";
                default: return "Astral Tesseract";
            }
        }

        static uint32_t actForTime(float t) {
            t = std::clamp(t, 0.0f, CLIP_DURATION);
            for (uint32_t i = 5u; i >= 1u; --i) {
                if (t >= ACT_START_TIMES[i]) return i + 1u;
            }
            return 1u;
        }

        // Collision-verified 17-keyframe closed loop through all 4 geometric-fantasy zones.
        static const std::array<CameraKeyframe, 17>& keyframes() {
            static const std::array<CameraKeyframe, 17> kFrames = {{
                // Act 1: Mirror Causeway Reveal (0.0 - 6.5s)
                { 0.0f, {  0.0f,  3.2f,  57.5f}, { 0.0f,  5.2f,  16.0f}, 62.0f,   0.0f},
                { 3.2f, { -1.6f,  2.2f,  48.0f}, { 0.0f,  5.0f,  14.0f}, 64.0f,   6.0f},
                { 6.5f, {  1.6f,  3.4f,  37.5f}, { 0.0f,  5.0f,  16.0f}, 68.0f, -10.0f},

                // Act 2: Iris Portal Breach & Banked Dive (6.5 - 13.0s)
                { 9.0f, {  0.4f,  4.6f,  29.5f}, { 0.0f,  5.6f,   4.0f}, 74.0f, -16.0f},
                {10.6f, {  0.0f,  4.8f,  24.0f}, { 0.0f,  7.8f,   0.0f}, 78.0f,  24.0f},
                {13.0f, { -6.5f,  5.8f,  15.0f}, { 0.0f,  8.2f,   0.0f}, 68.0f,  16.0f},

                // Act 3: Astral Gyroscope & Refracting Tesseract Orbit (13.0 - 20.5s)
                {15.5f, {-12.8f,  9.2f,   6.8f}, { 0.0f,  8.2f,   0.0f}, 58.0f,  10.0f},
                {18.0f, { -9.2f, 11.8f,  -9.0f}, { 0.0f,  8.2f,   0.0f}, 56.0f,   8.0f},
                {20.5f, {  7.8f,  9.8f, -10.2f}, { 0.0f,  8.2f,   0.0f}, 56.0f, -10.0f},

                // Act 4: Filigree Shadow Lace & Crystal Pass (20.5 - 26.5s)
                {23.2f, { 12.2f,  6.4f,  -2.2f}, { 0.0f,  8.2f, -14.0f}, 62.0f, -12.0f},
                {26.5f, {  8.4f,  6.8f, -16.5f}, { 0.0f, 12.4f, -26.0f}, 68.0f,  14.0f},

                // Act 5: Double-Helix Spire Corkscrew Ascent (26.5 - 33.5s)
                {29.0f, {  7.8f, 13.8f, -24.5f}, { 0.0f, 16.0f, -26.0f}, 72.0f,  18.0f},
                {31.2f, { -6.0f, 22.0f, -32.2f}, { 0.0f, 17.8f, -21.0f}, 74.0f,  14.0f},
                {33.5f, {-10.2f, 28.5f, -20.5f}, { 0.0f, 11.0f,  -6.0f}, 68.0f, -10.0f},

                // Act 6: Astral Eclipse Grand Panorama & Seamless Loop Return (33.5 - 40.0s)
                {36.2f, { 17.2f, 17.8f,  21.5f}, { 0.0f, 12.4f, -12.0f}, 64.0f,  -6.0f},
                {38.4f, { 10.8f, 11.5f,  47.0f}, { 0.0f,  5.6f,  10.0f}, 64.0f,  -4.0f},
                {40.0f, {  0.0f,  3.2f,  57.5f}, { 0.0f,  5.2f,  16.0f}, 62.0f,   0.0f}
            }};
            return kFrames;
        }

        // Uniform Catmull-Rom interpolation on a vector or scalar with tangent scaling for non-uniform dt.
        template<typename T>
        static T evalHermiteSegment(
            const T& p0, float t0,
            const T& p1, float t1,
            const T& p2, float t2,
            const T& p3, float t3,
            float t) {
            const float dt = std::max(t2 - t1, 1e-4f);
            const float u  = std::clamp((t - t1) / dt, 0.0f, 1.0f);

            // Finite-difference Catmull-Rom tangents scaled to segment interval [0, 1]
            const T m1 = (p2 - p0) * (dt / std::max(t2 - t0, 1e-4f));
            const T m2 = (p3 - p1) * (dt / std::max(t3 - t1, 1e-4f));

            const float u2 = u * u;
            const float u3 = u2 * u;
            const float h00 =  2.0f * u3 - 3.0f * u2 + 1.0f;
            const float h10 =         u3 - 2.0f * u2 + u;
            const float h01 = -2.0f * u3 + 3.0f * u2;
            const float h11 =         u3 -        u2;
            return p1 * h00 + m1 * h10 + p2 * h01 + m2 * h11;
        }

        static CameraPose evaluate(float rawTime) {
            float t = std::fmod(rawTime, CLIP_DURATION);
            if (t < 0.0f) t += CLIP_DURATION;

            const auto& kf = keyframes();
            const size_t nSeg = kf.size() - 1u; // 16 segments (index 0..15)

            size_t seg = 0u;
            for (size_t i = 0u; i < nSeg; ++i) {
                if (t >= kf[i].time && t <= kf[i + 1u].time) {
                    seg = i;
                    break;
                }
            }

            // Closed-loop neighbor indices with wrapped timestamps for seamless C1 continuity at t = 0 / 40s
            const size_t i1 = seg;
            const size_t i2 = seg + 1u;
            const size_t i0 = (seg == 0u) ? (nSeg - 1u) : (seg - 1u);
            const size_t i3 = (i2 == nSeg) ? 1u : (i2 + 1u);

            const float t0 = (seg == 0u) ? (kf[i0].time - CLIP_DURATION) : kf[i0].time;
            const float t1 = kf[i1].time;
            const float t2 = kf[i2].time;
            const float t3 = (i2 == nSeg) ? (kf[i3].time + CLIP_DURATION) : kf[i3].time;

            const glm::vec3 pos = evalHermiteSegment(
                kf[i0].position, t0, kf[i1].position, t1, kf[i2].position, t2, kf[i3].position, t3, t);
            const glm::vec3 target = evalHermiteSegment(
                kf[i0].target,   t0, kf[i1].target,   t1, kf[i2].target,   t2, kf[i3].target,   t3, t);
            const float fovDeg = evalHermiteSegment(
                kf[i0].fovDeg,   t0, kf[i1].fovDeg,   t1, kf[i2].fovDeg,   t2, kf[i3].fovDeg,   t3, t);
            const float bankDeg = evalHermiteSegment(
                kf[i0].bankDeg,  t0, kf[i1].bankDeg,  t1, kf[i2].bankDeg,  t2, kf[i3].bankDeg,  t3, t);

            glm::vec3 dir = target - pos;
            const float len = glm::length(dir);
            dir = (len > 1e-4f) ? (dir / len) : glm::vec3(0.0f, 0.0f, -1.0f);

            // Apply cinematic camera roll (bank) around the forward direction vector
            const glm::vec3 worldUp(0.0f, 1.0f, 0.0f);
            glm::vec3 right = glm::cross(dir, worldUp);
            if (glm::dot(right, right) < 1e-6f) right = glm::vec3(1.0f, 0.0f, 0.0f);
            right = glm::normalize(right);
            const glm::vec3 baseUp = glm::normalize(glm::cross(right, dir));

            const float bankRad = glm::radians(bankDeg);
            const glm::vec3 rolledUp = glm::normalize(
                baseUp * std::cos(bankRad) + right * std::sin(bankRad));

            return CameraPose{
                .position = pos,
                .direction = dir,
                .up = rolledUp,
                .fovRad = glm::radians(std::clamp(fovDeg, 35.0f, 95.0f)),
                .actIndex = actForTime(t)
            };
        }

        // Synchronized Iris Portal aperture curve: dramatic reveal & wide-open passage in Act 2!
        static float evaluateIrisOpenFactor(CameraMode mode, float clipTime, float worldTime) {
            if (mode == CameraMode::FreeFly) {
                // Smooth inviting breathing aperture when exploring freely
                return 0.72f + 0.28f * (0.5f + 0.5f * std::sin(worldTime * 0.65f));
            }
            float t = std::fmod(clipTime, CLIP_DURATION);
            if (t < 0.0f) t += CLIP_DURATION;

            auto smooth = [](float edge0, float edge1, float x) {
                const float u = std::clamp((x - edge0) / std::max(edge1 - edge0, 1e-4f), 0.0f, 1.0f);
                return u * u * (3.0f - 2.0f * u);
            };

            // 0..5.2s: cracks open slightly (0.14 -> 0.42) so cyan glow peeks through
            if (t < 5.2f) {
                return glm::mix(0.14f, 0.42f, smooth(0.5f, 5.2f, t));
            }
            // 5.2..9.0s: dramatic rapid opening to 1.0 well before camera passes at t = 10.6s
            if (t < 9.0f) {
                return glm::mix(0.42f, 1.0f, smooth(5.2f, 9.0f, t));
            }
            // 9.0..15.5s: locked 100% wide open while flying through and banking into Sanctuary
            if (t < 15.5f) {
                return 1.0f;
            }
            // 15.5..35.0s: graceful background mechanical cycle visible in reflections
            if (t < 35.0f) {
                return 0.52f + 0.48f * std::cos((t - 15.5f) * 0.36f);
            }
            // 35.0..40.0s: smoothly closes back down to 0.14 for seamless Act 1 loop restart
            return glm::mix(0.65f, 0.14f, smooth(35.0f, 40.0f, t));
        }
    };

} // namespace LynnDemo
