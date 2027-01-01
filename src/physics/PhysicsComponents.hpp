#pragma once

#include "Global.hpp"
#include "PhysicsLayers.hpp"
#include "flecs.h"
#include <Jolt/Jolt.h>
#include <Jolt/Physics/Body/BodyID.h>
#include <Jolt/Physics/Collision/Shape/Shape.h>
#include <Jolt/Physics/Constraints/Constraint.h>
#include <Jolt/Physics/Character/Character.h>
#include <Jolt/Physics/Character/CharacterVirtual.h>
#include <Jolt/Physics/Collision/Shape/HeightFieldShape.h>

namespace Lynn::Component {

    // ---- World-Scoped Simulation Config ----
    struct PhysicsSimulationConfig {
        float     fixedTimeStep{1.0f / 60.0f};
        int       maxSubSteps{4};
        float     timeScale{1.0f};
        bool      paused{false};
        bool      enableInterpolation{true};
        glm::vec3 gravity{0.0f, -9.81f, 0.0f};
        uint32_t  maxBodies{65536u};
        uint32_t  maxBodyPairs{65536u};
        uint32_t  maxContactConstraints{32768u};
        uint32_t  tempAllocatorBytes{16u * 1024u * 1024u};
    };

    // ---- Shape Definitions (Shared across RigidBody, Sensor, Query, Compound) ----
    enum class ShapeKind : uint8_t {
        Box,
        Sphere,
        Capsule,
        Cylinder,
        ConvexHull,
        TriangleMesh,
        Compound
    };

    struct PhysicsSubShape {
        ShapeKind              shape{ShapeKind::Box};
        glm::vec3              halfExtents{0.5f};
        glm::vec3              localOffset{0.0f};
        glm::quat              localRotation{1.0f, 0.0f, 0.0f, 0.0f};
        flecs::entity_t        meshAsset{0};
        glm::vec3              meshScale{1.0f};
        std::vector<glm::vec3> convexPoints;
    };

    // ---- Rigid Body Descriptions & Commands ----
    enum class BodyKind : uint8_t { Static, Kinematic, Dynamic };
    enum class MotionQuality : uint8_t { Discrete, LinearCast };
    enum class KinematicMoveMode : uint8_t { Sweep, Teleport };

    enum class AllowedDOFs : uint8_t {
        All             = 0x3F,
        TranslationOnly = 0x07,
        LockPitchRoll   = 0x17,
        PlaneXY         = 0x23,
        PlaneXZ         = 0x15,
    };

    struct RigidBodyDesc {
        ShapeKind         shape{ShapeKind::Box};
        BodyKind          kind{BodyKind::Dynamic};
        glm::vec3         halfExtents{0.5f};
        float             mass{1.0f};
        float             friction{0.5f};
        float             restitution{0.0f};
        bool              isSensor{false};
        PhysicsLayer      layer{PhysicsLayer::kInvalid};
        glm::vec3         linearVelocity{0.0f};

        MotionQuality     motionQuality{MotionQuality::Discrete};
        AllowedDOFs       allowedDOFs{AllowedDOFs::All};
        KinematicMoveMode kinematicMode{KinematicMoveMode::Sweep};
        float             gravityFactor{1.0f};
        float             linearDamping{0.05f};
        float             angularDamping{0.05f};
        float             maxLinearVelocity{500.0f};
        float             maxAngularVelocity{47.12389f};
        bool              allowSleeping{true};
        bool              startAsleep{false};

        glm::vec3         localOffset{0.0f};
        glm::quat         localRotation{1.0f, 0.0f, 0.0f, 0.0f};
        glm::vec3         centerOfMassOffset{0.0f};

        flecs::entity_t              meshAsset{0};
        glm::vec3                    meshScale{1.0f};
        std::vector<glm::vec3>       convexPoints;
        std::vector<PhysicsSubShape> subShapes;
        bool                         asyncBakeShape{false}; // Offload heavy TriangleMesh/ConvexHull baking to StreamingJobPool
    };

    struct PhysicsForce {
        glm::vec3 force{0.0f};
        glm::vec3 point{0.0f};
        bool      atCenter{true};
        glm::vec3 torque{0.0f};
    };

    struct PhysicsImpulse {
        glm::vec3 impulse{0.0f};
        glm::vec3 point{0.0f};
        bool      atCenter{true};
        glm::vec3 angularImpulse{0.0f};
    };

    struct PhysicsVelocity {
        glm::vec3 linear{0.0f};
        glm::vec3 angular{0.0f};
        bool      applyLinear{false};
        bool      applyAngular{false};
    };

    struct PhysicsTeleport {
        glm::vec3 position{0.0f};
        glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
        bool      useRotation{false};
        bool      resetVelocity{true};
    };

    struct PhysicsWake {};
    struct PhysicsSleep {};
    struct PhysicsSleeping {};

    // ---- Runtime Handles & Pose Interpolation ----
    struct PhysicsBody { ::JPH::BodyID id{}; };

    struct PhysicsPose {
        glm::vec3 prevPosition{0.0f};
        glm::quat prevRotation{1.0f, 0.0f, 0.0f, 0.0f};
        glm::vec3 currPosition{0.0f};
        glm::quat currRotation{1.0f, 0.0f, 0.0f, 0.0f};
        bool      initialized{false};
    };

    // ---- Flecs 4.1 Deferred-Safe Dirty & Lifecycle Tags ----
    struct PhysicsBodyDirty {};
    struct PhysicsActivationDirty {};
    struct PhysicsConfigDirty {};
    struct PhysicsShapeBaking {};
    struct PhysicsActive {};
    struct PhysicsInactive {};
    struct PhysicsFocus {};
    struct PhysicsAlwaysActive {};
    struct PhysicsFrozenByTerrain {};
    struct PhysicsDynamic {};
    struct PhysicsKinematic {};

    // ---- Dedicated Sensors & Overlap Queries ----
    struct SensorFilter {
        PhysicsLayerMask targetLayerMask{PhysicsLayerMask::all()};
        bool             detectDynamic{true};
        bool             detectKinematic{true};
        bool             detectStatic{false};
        bool             detectCharacters{true};
        bool             detectOtherSensors{false};
        flecs::entity_t  requiredTag{0};
    };

    enum class SensorFreezePolicy : uint8_t {
        EmitExitOnFreeze,
        SuspendSilently,
    };

    struct PhysicsSensor {
        ShapeKind                    shape{ShapeKind::Box};
        uint8_t                      motionKind{0}; // 0=Static, 1=Kinematic, 2=Dynamic
        glm::vec3                    halfExtents{0.5f};
        glm::vec3                    localOffset{0.0f};
        glm::quat                    localRotation{1.0f, 0.0f, 0.0f, 0.0f};
        flecs::entity_t              meshAsset{0};
        glm::vec3                    meshScale{1.0f};
        std::vector<glm::vec3>       convexPoints;
        std::vector<PhysicsSubShape> subShapes;
        PhysicsLayer                 layer{PhysicsLayer::kInvalid};
        SensorFilter                 filter{};
        bool                         streamWithTerrain{true};
        SensorFreezePolicy           freezePolicy{SensorFreezePolicy::EmitExitOnFreeze};
    };

    struct SensorEnter {};
    struct SensorExit {};

    struct PhysicsOverlapQuery {
        ShapeKind        shape{ShapeKind::Sphere};
        glm::vec3        halfExtents{1.0f};
        glm::vec3        position{0.0f};
        glm::quat        rotation{1.0f, 0.0f, 0.0f, 0.0f};
        PhysicsLayerMask layerMask{PhysicsLayerMask::all()};
        flecs::entity_t  ignoreEntity{0};
        bool             includeSensors{false};
        bool             oneShot{false};
    };

    struct PhysicsOverlapResult {
        std::vector<flecs::entity_t> entities;
    };

    // ---- Contacts & Relations ----
    struct Touching {};
    struct Overlapping {};
    struct ContactInfo {
        glm::vec3 point{0.0f};
        glm::vec3 normal{0.0f};
        int       count{0};
        bool      sensor{false};
    };
    struct CharacterHitInfo {
        glm::vec3 point{0.0f};
        glm::vec3 normal{0.0f};
    };

    // ---- Spatial Queries ----
    struct PhysicsRay {
        glm::vec3        origin{0.0f};
        glm::vec3        direction{0.0f, 0.0f, -1.0f};
        float            maxDistance{1000.0f};
        PhysicsLayerMask layerMask{PhysicsLayerMask::all()};
        flecs::entity_t  ignoreEntity{0};
        bool             ignoreSensors{false};
        bool             hitBackFaces{false};
    };
    struct PhysicsRayCast {};
    struct PhysicsRayHit {
        bool            hit{false};
        flecs::entity_t entity{0};
        ::JPH::BodyID   bodyId{};
        float           distance{0.0f};
        glm::vec3       point{0.0f};
        glm::vec3       normal{0.0f};
    };
    struct PhysicsRayAllHits {
        struct Entry {
            flecs::entity_t entity{0};
            ::JPH::BodyID   bodyId{};
            float           distance{0.0f};
            glm::vec3       point{0.0f};
            glm::vec3       normal{0.0f};
            bool            isSensor{false};
        };
        std::vector<Entry> hits;
    };
    struct PhysicsShapeCast {
        ShapeKind        shape{ShapeKind::Sphere};
        glm::vec3        halfExtents{0.5f};
        glm::vec3        origin{0.0f};
        glm::quat        rotation{1.0f, 0.0f, 0.0f, 0.0f};
        glm::vec3        direction{0.0f, 0.0f, -1.0f};
        float            maxDistance{10.0f};
        PhysicsLayerMask layerMask{PhysicsLayerMask::all()};
        flecs::entity_t  ignoreEntity{0};
        bool             ignoreSensors{true};
    };
    struct PhysicsShapeCastHit {
        bool            hit{false};
        flecs::entity_t entity{0};
        ::JPH::BodyID   bodyId{};
        float           distance{0.0f};
        glm::vec3       point{0.0f};
        glm::vec3       normal{0.0f};
        float           penetrationDepth{0.0f};
    };
    struct PhysicsPointQuery {
        glm::vec3        point{0.0f};
        PhysicsLayerMask layerMask{PhysicsLayerMask::all()};
        flecs::entity_t  ignoreEntity{0};
        bool             ignoreSensors{false};
    };
    struct PhysicsPointQueryResult {
        std::vector<flecs::entity_t> entities;
    };

    // ---- Constraints (Joints) ----
    enum class ConstraintKind : uint8_t { Fixed, Point, Hinge, Slider, Distance };

    struct PhysicsConstraint {
        ConstraintKind  kind{ConstraintKind::Fixed};
        flecs::entity_t bodyA{0};
        flecs::entity_t bodyB{0};
        glm::vec3       pivotA{0.0f};
        glm::vec3       pivotB{0.0f};
        glm::vec3       axisA{0.0f, 1.0f, 0.0f};
        glm::vec3       normalAxis{1.0f, 0.0f, 0.0f};
        bool            autoDetectPoint{false};
        bool            useLimits{false};
        float           minLimit{-3.14159265f};
        float           maxLimit{ 3.14159265f};
        float           minDistance{-1.0f};
        float           maxDistance{-1.0f};
        float           frequency{0.0f};
        float           damping{0.0f};
        bool            enableMotor{false};
        float           motorVelocity{0.0f};
        float           maxMotorForce{100.0f};
    };
    struct PhysicsConstraintHandle { ::JPH::Ref<::JPH::Constraint> constraint; };
    struct PhysicsConstraintDirty {};

    // ---- Characters (Shared Contract + RigidBody & Virtual Backends) ----
    enum class CharacterGroundState : uint8_t { OnGround = 0, OnSteepGround, NotSupported, InAir };

    struct CharacterInput {
        glm::vec3 moveDirection{0.0f};
        bool      wantsRun{false};
        bool      wantsJump{false};
        bool      wantsCrouch{false};
        float     yaw{0.0f};
        glm::vec3 teleportTarget{0.0f};
        bool      hasTeleport{false};
        glm::vec3 pendingImpulse{0.0f};

        void setMove(const glm::vec3& worldDir, bool run = false) {
            moveDirection = glm::vec3(worldDir.x, 0.0f, worldDir.z);
            wantsRun = run;
        }
        void stop() { moveDirection = glm::vec3(0.0f); wantsRun = false; }
        void turn(float radians) { yaw += radians; }
        void jump() { wantsJump = true; }
        void setCrouch(bool crouch) { wantsCrouch = crouch; }
        glm::vec3 forward() const { return glm::vec3(std::sin(yaw), 0.0f, std::cos(yaw)); }
        void moveForward(bool run = false) { setMove(forward(), run); }
        void teleport(const glm::vec3& feetPos) { teleportTarget = feetPos; hasTeleport = true; }
        void applyImpulse(const glm::vec3& deltaVel) { pendingImpulse += deltaVel; }
    };

    struct CharacterTuning {
        float maxWalkSpeed{2.5f};
        float maxRunSpeed{6.0f};
        float crouchSpeed{1.4f};
        float acceleration{16.0f};
        float deceleration{20.0f};
        float jumpSpeed{6.5f};
        float coyoteTime{0.12f};
        float jumpBufferTime{0.12f};
        float airControl{0.35f};
        float turnSpeed{8.0f};
        bool  faceMoveDirection{false};
        float maxSlopeDegrees{50.0f};
    };

    struct CharacterState {
        glm::vec3            velocity{0.0f};
        float                moveSpeed{0.0f};
        bool                 isRunning{false};
        bool                 isCrouching{false};
        CharacterGroundState groundState{CharacterGroundState::InAir};
        bool                 onGround{false};
        glm::vec3            groundNormal{0.0f, 1.0f, 0.0f};
        glm::vec3            groundVelocity{0.0f};
        flecs::entity_t      groundEntity{0};
        float                yaw{0.0f};
        float                coyoteTimer{0.0f};
        float                jumpBufferTimer{0.0f};
        float                verticalSpeed{0.0f};
    };

    struct CharacterRigidBodyDesc {
        float        standingRadius{0.35f};
        float        standingHalfHeight{0.55f};
        float        crouchingHalfHeight{0.22f};
        float        mass{70.0f};
        float        friction{0.5f};
        float        gravityFactor{1.0f};
        float        maxSlopeDegrees{50.0f};
        float        maxSeparationDistance{0.05f};
        PhysicsLayer layer{PhysicsLayer::kInvalid};
    };

    struct CharacterRigidBody {
        ::JPH::Ref<::JPH::Character> character;
        ::JPH::ShapeRefC             standingShape;
        ::JPH::ShapeRefC             crouchingShape;
        bool                         isCrouching{false};
    };

    struct CharacterVirtualDesc {
        float        standingRadius{0.35f};
        float        standingHalfHeight{0.55f};
        float        crouchingHalfHeight{0.22f};
        float        mass{70.0f};
        float        maxStrength{100.0f};
        float        maxSlopeDegrees{50.0f};
        float        stepUpHeight{0.4f};
        float        stickToFloorDistance{0.5f};
        float        predictiveContactDistance{0.1f};
        bool         enableInnerBody{true};
        PhysicsLayer layer{PhysicsLayer::kInvalid};
    };

    struct CharacterVirtual {
        ::JPH::Ref<::JPH::CharacterVirtual> character;
        ::JPH::ShapeRefC                    standingShape;
        ::JPH::ShapeRefC                    crouchingShape;
        ::JPH::BodyID                       innerBodyId{};
        bool                                isCrouching{false};
    };

    struct CharacterDirty {};

    // ---- Terrain & Unified Spatial Physics Streaming ----
    enum class WorldBoundaryPolicy : uint8_t {
        RequireAllChunks,
        IgnoreOutsideWorldBounds,
    };

    struct PhysicsStreamingConfig {
        float               chunkWorldSize{64.0f};
        glm::vec2           gridOriginXZ{0.0f, 0.0f};
        float               activateRadius{135.0f};
        float               deactivateRadius{170.0f};
        float               updateInterval{0.05f};
        float               freezeAboveTerrain{500.0f};
        float               freezeBelowTerrain{100.0f};
        float               seamPadding{0.05f};
        uint32_t            maxChunkActivationsPerFrame{8u};
        uint32_t            maxChunkDeactivationsPerFrame{8u};
        WorldBoundaryPolicy boundaryPolicy{WorldBoundaryPolicy::IgnoreOutsideWorldBounds};
        bool                preferWorldStreamingCells{true}; // Auto-syncs with WorldStreamingModule if imported!
    };

    struct TerrainMaterialDef {
        std::string name{"Default"};
        uint32_t    surfaceId{0u};
        float       friction{0.6f};
        float       restitution{0.0f};
    };

    struct TerrainChunk {
        static constexpr float kHoleValue = ::JPH::HeightFieldShapeConstants::cNoCollisionValue;

        glm::ivec2   coord{0, 0};
        glm::vec3    origin{0.0f};
        uint32_t     sampleCount{0u};
        float        cellSize{1.0f};
        float        heightScale{1.0f};
        PhysicsLayer layer{PhysicsLayer::kInvalid};
        std::vector<float>              heights;
        uint32_t                        blockSize{2u};
        uint32_t                        bitsPerSample{8u};
        float                           activeEdgeCosThresholdAngle{0.996195f};
        std::vector<uint8_t>            materialIndices;
        std::vector<TerrainMaterialDef> materials;

        float worldSize() const { return (sampleCount > 1u) ? static_cast<float>(sampleCount - 1u) * cellSize : 0.0f; }

        bool isValidForJolt() const {
            if (sampleCount < 2u || blockSize < 2u) return false;
            if (heights.size() != static_cast<size_t>(sampleCount) * sampleCount) return false;
            if (((sampleCount - 1u) % blockSize) != 0u) return false;
            return true;
        }

        bool validateSeamWith(const TerrainChunk& neighbor, float tolerance = 1e-4f) const {
            if (sampleCount != neighbor.sampleCount || sampleCount < 2u) return false;
            const glm::ivec2 d = neighbor.coord - coord;
            auto sampleEqual = [&](float a, float b) {
                if (a == kHoleValue && b == kHoleValue) return true;
                if (a == kHoleValue || b == kHoleValue) return false;
                return std::abs(a * heightScale + origin.y - (b * neighbor.heightScale + neighbor.origin.y)) <= tolerance;
            };
            if (d == glm::ivec2(1, 0)) {
                for (uint32_t z = 0u; z < sampleCount; ++z) {
                    if (!sampleEqual(heights[z * sampleCount + (sampleCount - 1u)],
                                     neighbor.heights[z * sampleCount + 0u])) return false;
                }
                return true;
            }
            if (d == glm::ivec2(0, 1)) {
                for (uint32_t x = 0u; x < sampleCount; ++x) {
                    if (!sampleEqual(heights[(sampleCount - 1u) * sampleCount + x],
                                     neighbor.heights[0u * sampleCount + x])) return false;
                }
                return true;
            }
            return false;
        }
    };

    struct TerrainChunkDirtyRegion {
        uint32_t minSampleX{0u};
        uint32_t minSampleZ{0u};
        uint32_t countX{0u};
        uint32_t countZ{0u};
    };

    // Tag static TriangleMesh / Compound architecture entities to stream in & out with spatial cell `coord`!
    struct PhysicsStaticCellMember {
        glm::ivec2 coord{0, 0};
    };

    struct PhysicsStats {
        uint32_t activeBodies{0u};
        uint32_t totalBodies{0u};
        uint32_t activeTerrainChunks{0u};
        uint32_t frozenEntities{0u};
        uint32_t activeConstraints{0u};
        uint32_t activeCharacters{0u};
        uint64_t totalSubSteps{0u};
        uint64_t shapeCacheHits{0u};
        uint64_t shapeCacheMisses{0u};
        uint64_t asyncShapesBaked{0u};
    };

} // namespace Lynn::Component
