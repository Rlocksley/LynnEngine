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
        glm::vec3 position{0.0f, 1.25f, 56.5f};
        glm::vec3 direction{0.0f, 0.0f, -1.0f};
        glm::vec3 up{0.0f, 1.0f, 0.0f};
        float     fovRad{glm::radians(60.0f)};
        uint32_t  actIndex{1u};
    };

    struct DemoChoreography {
        static constexpr float CLIP_DURATION = 45.0f;

        static constexpr std::array<float, 6> ACT_START_TIMES = {
            0.0f,   // Act 1: Mirror-Skim Hero Portrait Weave (Causeway Hosts)
            9.0f,   // Act 2: Gatekeeper Salute & 26-deg Corkscrew Iris Breach
            15.0f,  // Act 3: Sanctuary Low-Angle Duelist Parallax & Conclave Tracking
            24.5f,  // Act 4: Vertical Crane Rise Into the Refracting Merkaba Heart
            31.0f,  // Act 5: Spire Ritualist Close Orbit & Banked Double-Helix Ascent
            39.0f   // Act 6: Astral Eclipse God's-Eye Panorama & Mirror-Sea Loop Dive
        };

        static const char* actTitle(uint32_t act) {
            switch (act) {
                case 1u: return "Act 1: Mirror-Skim Hero Weave";
                case 2u: return "Act 2: Gatekeeper Salute & Iris Breach";
                case 3u: return "Act 3: Sanctuary Duelist Parallax";
                case 4u: return "Act 4: Merkaba Crane Ascent";
                case 5u: return "Act 5: Spire Ritualists & Barrel-Roll Helix";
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

        // Creative, collision-verified 23-keyframe cinema showreel combining:
        //   * Ultra-low 1.2m obsidian mirror skims with telephoto 50-deg hero portraits
        //   * High-energy 82-deg FOV banked dive through the opening 12-blade Iris Portal
        //   * Low-angle parallax arcs weaving around live dueling Kings & Wizards
        //   * Vertical crane rise straight up into the counter-rotating Merkaba Gyroscope
        //   * Close Spire Ritualist pass launching into a sweeping banked Double-Helix corkscrew!
        static const std::array<CameraKeyframe, 23>& keyframes() {
            static const std::array<CameraKeyframe, 23> kFrames = {{
                // Act 1: Mirror-Skim Hero Portrait Weave (0.0 - 9.0s)
                { 0.0f, {  0.0f,  1.25f, 56.5f}, {  0.0f,  2.10f, 24.0f}, 60.0f,   0.0f}, // Dramatic mirror-skim opening
                { 2.3f, { -0.55f, 1.75f, 50.8f}, { -2.55f, 1.45f, 46.8f}, 50.0f,   7.5f}, // Intimate telephoto portrait: Astral Wizard!
                { 4.7f, {  0.75f, 1.80f, 45.2f}, {  2.65f, 1.45f, 41.2f}, 52.0f, -12.5f}, // Whip-bank right: Solar Fire Wizard!
                { 7.0f, { -0.80f, 1.90f, 38.6f}, { -1.60f, 1.65f, 33.8f}, 56.0f,  11.0f}, // Threading past Diamond King & Glacial Wizard!

                // Act 2: Gatekeeper Salute & Corkscrew Iris Breach (9.0 - 15.0s)
                { 9.2f, {  0.25f, 2.85f, 31.8f}, {  0.0f,  4.40f, 18.0f}, 66.0f, -15.0f}, // Between saluting Fire & Ice Gatekeepers!
                {11.4f, {  0.0f,  4.80f, 24.0f}, {  0.0f,  3.80f,  0.0f}, 82.0f,  26.0f}, // High-speed 26-deg banked Iris Portal breach!
                {13.4f, { -4.6f,  2.20f, 14.2f}, { -9.5f,  1.80f,  4.5f}, 66.0f,  14.0f}, // Plunge down to Sanctuary mirror sea!

                // Act 3: Sanctuary Low-Angle Duelist Parallax & Conclave Tracking (15.0 - 24.5s)
                {15.8f, { -8.6f,  1.75f,  7.4f}, {-11.4f,  1.90f, -0.8f}, 54.0f,   8.0f}, // Low hero angle framing West Duelist Pair!
                {18.3f, {-12.8f,  2.15f, -3.6f}, { -6.5f,  2.40f, -6.2f}, 56.0f,   6.0f}, // Sweeping parallax around West Duel + Merkaba behind!
                {20.6f, { -4.8f,  1.85f,-11.8f}, {  4.8f,  2.10f, -9.2f}, 60.0f,  -8.0f}, // Skimming low past wandering Conclave Pilgrims
                {22.8f, {  9.6f,  2.05f, -6.8f}, { 11.2f,  1.85f,  2.2f}, 54.0f, -11.0f}, // Close parallax pass around East Duelist Pair!

                // Act 4: Vertical Crane Rise Into the Refracting Merkaba Heart (24.5 - 31.0s)
                {25.2f, { 12.6f,  5.60f,  3.2f}, {  0.0f,  7.80f,  0.0f}, 58.0f, -10.0f}, // Crane rise from Conclave into Gyroscope
                {27.6f, {  8.8f, 10.60f, -8.8f}, {  0.0f,  7.40f,  0.0f}, 54.0f,  -6.0f}, // Peering through Merkaba crystal at heroes below!
                {29.6f, {  4.2f,  4.80f,-15.8f}, {  0.0f,  2.20f,-25.5f}, 68.0f,  14.0f}, // Accelerating dive down the North Bridge!

                // Act 5: Spire Ritualist Close Orbit & Banked Double-Helix Ascent (31.0 - 39.0s)
                {31.8f, {  5.2f,  2.10f,-21.4f}, { -1.8f,  1.85f,-26.8f}, 54.0f,  12.0f}, // Low intimate pass past Spire Ritualists!
                {33.6f, {  1.8f,  3.40f,-31.4f}, { -2.2f,  5.50f,-25.5f}, 62.0f,  18.0f}, // Wrapping behind Spire Ritualists + looking up Helix!
                {35.5f, {  7.6f, 12.80f,-24.6f}, {  0.0f, 16.50f,-26.0f}, 72.0f,  34.0f}, // Dramatic 34-deg banked Double-Helix corkscrew!
                {37.4f, { -6.4f, 22.80f,-31.8f}, {  0.0f, 17.50f,-20.0f}, 76.0f,  22.0f}, // Spiraling past upper crystal cores & halo rings
                {39.0f, {-10.6f, 28.60f,-19.8f}, {  0.0f, 10.20f, -4.0f}, 68.0f, -10.0f}, // Apex crest above the cathedral!

                // Act 6: Astral Eclipse God's-Eye Panorama & Mirror-Sea Loop Dive (39.0 - 45.0s)
                {41.2f, { 16.8f, 17.20f, 21.5f}, {  0.0f, 10.40f,-10.0f}, 64.0f,  -7.0f}, // Grand sweeping vista of all zones
                {43.1f, {  9.2f,  7.40f, 47.5f}, {  0.0f,  2.80f, 20.0f}, 62.0f,  -5.0f}, // Graceful curving descent back over Causeway
                {44.2f, {  2.8f,  2.40f, 54.8f}, {  0.0f,  2.20f, 24.0f}, 60.0f,  -2.0f}, // Settling smoothly onto obsidian mirror sea
                {45.0f, {  0.0f,  1.25f, 56.5f}, {  0.0f,  2.10f, 24.0f}, 60.0f,   0.0f}  // Exact C1 loop closure!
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
            const size_t nSeg = kf.size() - 1u;

            size_t seg = 0u;
            for (size_t i = 0u; i < nSeg; ++i) {
                if (t >= kf[i].time && t <= kf[i + 1u].time) {
                    seg = i;
                    break;
                }
            }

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

        // Synchronized Iris Portal aperture curve: dramatic reveal during Causeway weave, wide open before t=11.4s breach!
        static float evaluateIrisOpenFactor(CameraMode mode, float clipTime, float worldTime) {
            if (mode == CameraMode::FreeFly) {
                return 0.72f + 0.28f * (0.5f + 0.5f * std::sin(worldTime * 0.65f));
            }
            float t = std::fmod(clipTime, CLIP_DURATION);
            if (t < 0.0f) t += CLIP_DURATION;

            auto smooth = [](float edge0, float edge1, float x) {
                const float u = std::clamp((x - edge0) / std::max(edge1 - edge0, 1e-4f), 0.0f, 1.0f);
                return u * u * (3.0f - 2.0f * u);
            };

            if (t < 6.4f) {
                return glm::mix(0.14f, 0.45f, smooth(0.8f, 6.4f, t));
            }
            if (t < 9.8f) {
                return glm::mix(0.45f, 1.0f, smooth(6.4f, 9.8f, t));
            }
            if (t < 16.5f) {
                return 1.0f;
            }
            if (t < 39.5f) {
                return 0.52f + 0.48f * std::cos((t - 16.5f) * 0.30f);
            }
            return glm::mix(0.65f, 0.14f, smooth(39.5f, 45.0f, t));
        }
    };

} // namespace LynnDemo
