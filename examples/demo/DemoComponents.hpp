#pragma once

#include <app/App.hpp>
#include <array>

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
        uint32_t characterCount{22u}; // Walking Elemental Kings & Wizards (0 disables characters/particles)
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
        glm::vec3  blendStartPos{0.0f, 1.25f, 56.5f};
        glm::vec3  blendStartDir{0.0f, 0.0f, -1.0f};
        glm::vec3  blendStartUp{0.0f, 1.0f, 0.0f};
        float      blendStartFov{glm::radians(60.0f)};

        // Synchronized Iris Portal aperture factor [0 = closed, 1 = wide open]
        float      irisOpenFactor{0.85f};

        // Live camera world position published every frame so characters notice & react naturally!
        glm::vec3  cameraPos{0.0f, 1.25f, 56.5f};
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

    // -------------------------------------------------------------------------
    // Living Elemental Sovereigns (Kings), Archmages (Wizards) & Particle Auras
    // -------------------------------------------------------------------------
    enum class ElementalTheme : uint8_t {
        BrilliantDiamond = 0,
        SolarFire        = 1,
        GlacialIce       = 2,
        AstralNebula     = 3
    };

    enum class ActorRole : uint8_t {
        CausewayHost     = 0, // Greets approaching camera along Causeway with natural pause -> walk -> cast cycles
        PortalGatekeeper = 1, // Stands vigil beside Iris Portal & raises synchronized blade salute as portal opens
        SanctuaryDuelist = 2, // Exhibition elemental sparring pair circling & exchanging combos, turns to greet camera!
        FreePilgrim      = 3, // Multi-waypoint organic wanderer: strolls -> pauses to admire Merkaba/runes -> jogs
        SpireRitualist   = 4  // Channels power into the Double-Helix Spire, paces rune ring, greets Act 5 flyby!
    };

    // Rich organic behavior + smooth multi-layer animation driver (ZERO teleport / ZERO snap!)
    struct WalkPatrol {
        ActorRole      role{ActorRole::FreePilgrim};
        ElementalTheme theme{ElementalTheme::BrilliantDiamond};
        bool           isWizard{false};

        // Spatial movement state
        glm::vec3      homePos{0.0f, 0.0f, 0.0f};    // Anchor / duel center / spire center
        glm::vec3      lookTarget{0.0f, 0.0f, 0.0f}; // Natural gaze point when pausing/channeling (Merkaba, Spire, partner)
        std::array<glm::vec3, 6> waypoints{};        // Multi-waypoint organic tour for FreePilgrim / CausewayHost
        uint32_t       waypointCount{0u};
        uint32_t       waypointIdx{0u};
        flecs::entity  partner{};                    // Sparring partner entity for SanctuaryDuelist!

        float          orbitRadius{2.3f};            // Duel circling radius or Spire orbit radius
        float          orbitAngle{0.0f};
        float          orbitDir{1.0f};
        float          moveSpeed{1.55f};             // Current target linear speed (m/s)
        float          smoothSpeed{0.0f};            // Exponentially smoothed BlendSpace1D speed [0..1]
        float          currentYaw{0.0f};
        float          baseWalkSpeed{1.45f};

        // Organic behavioral pacing timers (stroll <-> pause/observe <-> jog <-> gesture)
        float          stateTimer{2.2f};             // Time remaining in current pause or stroll leg
        bool           isPausedObserving{false};
        bool           isJogging{false};
        float          ambientGestureTimer{2.4f};
        uint32_t       rngState{12345u};             // Deterministic fast LCG per actor for natural variety!

        // Live camera-proximity reaction state
        float          noticeRadius{9.5f};
        float          reactTimer{0.0f};
        float          reactCooldown{0.0f};
        float          auraBurst{0.0f};              // Smooth [0..1] particle vortex burst!
        uint32_t       lastPoseIdx{99u};             // Ensures character NEVER repeats the same pose twice in a row!

        // Cached AnimationStateMachine IDs (all layers share base == onFinish == Locomotion -> 0-delta transitions!)
        Lynn::Core::ParamId speedParam{0u};
        Lynn::Core::StateId locomotionState{Lynn::Core::kNoState};
        Lynn::Core::StateId walkMaskA{Lynn::Core::kNoState};   // Torso upper-body masked walk gesture
        Lynn::Core::StateId walkMaskB{Lynn::Core::kNoState};   // Shoulder.R right-arm masked flourish
        std::array<Lynn::Core::StateId, 6> fullActions{
            Lynn::Core::kNoState, Lynn::Core::kNoState, Lynn::Core::kNoState,
            Lynn::Core::kNoState, Lynn::Core::kNoState, Lynn::Core::kNoState
        };
        uint32_t       fullActionCount{0u};
    };

    // Pure-ECS particle driven via standard Component::Mesh (+ optional shared Component::Deformer)
    struct ElementalParticle {
        flecs::entity  anchor{};
        ElementalTheme theme{ElementalTheme::SolarFire};
        float          orbitRadius{0.85f};
        float          orbitSpeed{1.8f};
        float          phase{0.0f};
        float          orbitAngle{0.0f};            // Smoothly time-integrated angle (zero jump on auraBurst!)
        float          riseProgress{0.0f};          // Smoothly time-integrated rise cycle [0, 1)
        float          baseHeight{0.25f};
        float          heightSpan{1.95f};
        float          riseSpeed{0.42f};
        float          tiltAngle{0.0f};
        float          radialExpand{0.22f};
        glm::vec3      baseScale{0.08f};
        glm::vec3      spinAxis{0.2f, 1.0f, 0.1f};
        float          spinSpeed{2.5f};
        bool           alignUpright{false};
    };

} // namespace LynnDemo
