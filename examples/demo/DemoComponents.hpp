#pragma once

#include <app/App.hpp>

namespace LynnDemo {

    // CLI / startup options passed into the ECS world as a singleton before modules import.
    struct DemoOptions {
        bool     autoplay{false};
        bool     loopClip{true};
        float    startTime{0.0f};
        bool     bloomEnabled{true};
        bool     useSkyTexture{false};
        uint32_t texSize{512u};
        uint32_t lodDebugMode{0u};
        bool     enableLod{true};
    };

    // Holds the optional FP16 HDR Sky Dome entity & runtime RT config so 'T' and 'V' toggle live!
    struct DemoSkyToggle {
        flecs::entity          hdrSkyEntity{};
        bool                   usingTexture{false};
        Lynn::RayTracingConfig rtCfg{};
    };

    enum class CameraMode : uint8_t {
        FreeFly = 0,
        ClipBlending,
        ClipPlaying,
        ClipPaused,
        ClipFinished
    };

    // Global camera director state (singleton) shared between DemoCameraModule and DemoAnimationModule.
    struct CameraDirectorState {
        CameraMode mode{CameraMode::FreeFly};
        float      clipTime{0.0f};
        float      worldTime{0.0f};
        bool       loopClip{true};
        uint32_t   currentAct{1u};

        // Smooth handoff state when transitioning from FreeFly -> Clip via SPACE
        float      blendElapsed{0.0f};
        float      blendDuration{0.85f};
        glm::vec3  blendStartPos{0.0f, 3.2f, 57.5f};
        glm::vec3  blendStartDir{0.0f, 0.0f, -1.0f};
        glm::vec3  blendStartUp{0.0f, 1.0f, 0.0f};
        float      blendStartFov{glm::radians(62.0f)};

        // Synchronized Iris Portal aperture factor [0 = closed, 1 = wide open]
        float      irisOpenFactor{0.85f};
    };

    // Continuous multi-axis angular spin in radians/sec around local/world axes.
    struct SpinMotion {
        glm::vec3 axisA{0.0f, 1.0f, 0.0f};
        float     speedA{0.5f};
        glm::vec3 axisB{1.0f, 0.0f, 0.0f};
        float     speedB{0.0f};
        float     phase{0.0f};
        glm::quat baseRotation{1.0f, 0.0f, 0.0f, 0.0f};
    };

    // Circular / inclined orbital motion with optional self-spin.
    struct OrbitMotion {
        glm::vec3 center{0.0f, 8.2f, 0.0f};
        float     radius{10.0f};
        float     speed{0.35f};
        float     phase{0.0f};
        float     bobAmplitude{0.8f};
        float     bobFreq{1.1f};
        float     tiltX{0.0f};
        float     tiltZ{0.0f};
        glm::vec3 selfSpinAxis{0.3f, 1.0f, 0.2f};
        float     selfSpinSpeed{0.9f};
    };

    // Vertical levitation / breathing motion for monoliths, beacons, and crystal stacks.
    struct LevitateMotion {
        glm::vec3 basePosition{0.0f};
        glm::vec3 axis{0.0f, 1.0f, 0.0f};
        float     amplitude{0.35f};
        float     frequency{1.0f};
        float     phase{0.0f};
        float     spinSpeed{0.0f};
    };

    // One of the 12 mechanical aperture leaves mounted on the Iris Portal ring.
    struct IrisBlade {
        glm::vec3 portalCenter{0.0f, 4.8f, 24.0f};
        float     mountRadius{4.55f};
        float     baseAngleRad{0.0f};
        float     zOffset{0.0f};
        float     closedSwingRad{0.10f};
        float     openSwingRad{1.18f};
    };

    // Subtle scale/pulse animation for the Tesseract plasma core and ring beacons.
    struct PulseScale {
        glm::vec3 baseScale{1.0f};
        float     amplitude{0.06f};
        float     frequency{2.2f};
        float     phase{0.0f};
    };

} // namespace LynnDemo
