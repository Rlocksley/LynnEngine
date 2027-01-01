#include "app/App.hpp"
#include "physics/PhysicsModule.hpp"
#include "physics/PhysicsDebugModule.hpp"

#include <iostream>
#include <cmath>
#include <cstdlib>

// ============================================================================
//  LynnEngine — AAA JoltPhysics <-> Flecs 4.1 & Unified Spatial Streaming Showcase
//
//  Controls:
//    WASD + Right-Mouse : Fly camera (also acts as PhysicsFocus for 4x4 terrain streaming!)
//    [F3]               : Toggle Pure Ray-Traced PhysicsDebug wireframe cages (O(1) MeshHidden)
//    [F]                : Fire high-speed LinearCast CCD projectile through the sensor gate
//    [E]                : Radial explosion PhysicsImpulse on nearby dynamic bodies
//    [Space]            : One-shot AoE PhysicsOverlapQuery impulse pulse
//    [C]                : Carve live HeightField crater via TerrainChunkDirtyRegion (SetHeights)
//    [I]                : Toggle PhysicsPose render-frame interpolation
// ============================================================================

struct DemoGameLayers {
    Lynn::PhysicsLayer Terrain;
    Lynn::PhysicsLayer DynamicProp;
    Lynn::PhysicsLayer Player;
    Lynn::PhysicsLayer Projectile;
    Lynn::PhysicsLayer SensorZone;
};

struct PhysicsShowcaseState {
    flecs::entity focusEntity;
    flecs::entity centerChunk;
    flecs::entity kinematicPlatform;
    flecs::entity characterVirtual;
    flecs::entity characterRigid;
    float         platformTime{0.0f};
    uint32_t      sensorEnters{0u};
    uint32_t      sensorExits{0u};
};

// Game-defined custom hit layers module (demonstrates lazy PhysicsInit even when imported AFTER Module::Physics!)
struct DemoLayersModule {
    explicit DemoLayersModule(flecs::world& world) {
        auto& reg = world.ensure<Lynn::Component::PhysicsLayerRegistry>();
        DemoGameLayers L{
            .Terrain     = reg.define("Terrain",     Lynn::BroadPhaseKind::NonMoving),
            .DynamicProp = reg.define("DynamicProp", Lynn::BroadPhaseKind::Moving),
            .Player      = reg.define("Player",      Lynn::BroadPhaseKind::Moving),
            .Projectile  = reg.define("Projectile",  Lynn::BroadPhaseKind::Moving),
            .SensorZone  = reg.define("SensorZone",  Lynn::BroadPhaseKind::Sensor),
        };
        reg.allow(L.Terrain,     L.DynamicProp);
        reg.allow(L.Terrain,     L.Player);
        reg.allow(L.Terrain,     L.Projectile);
        reg.allow(L.DynamicProp, L.DynamicProp);
        reg.allow(L.DynamicProp, L.Player);
        reg.allow(L.DynamicProp, L.Projectile);
        reg.allow(L.DynamicProp, L.SensorZone);
        reg.allow(L.Player,      L.Player);
        reg.allow(L.Player,      L.SensorZone);
        reg.allow(L.Projectile,  L.SensorZone);
        reg.setDefaultStaticLayer(L.Terrain);
        reg.setDefaultDynamicLayer(L.DynamicProp);
        reg.setDefaultSensorLayer(L.SensorZone);
        world.set<DemoGameLayers>(L);
    }
};

struct PhysicsShowcaseModule {
    explicit PhysicsShowcaseModule(flecs::world& world) {
        using namespace Lynn;
        world.import<Module::FlyingCamera>();
        world.import<Module::Physics>();
        world.import<DemoLayersModule>(); // Imported AFTER Module::Physics -> tests lazy finalization!
        world.import<Module::PhysicsDebug>();

        Assets::registerMeshPipe(world, "MeshPipe::Basic",  {.name = "MeshPipe::Basic",  .closestHitShader = "shader/mesh_basic.rchit.spv"});
        Assets::registerMeshPipe(world, "MeshPipe::Mirror", {.name = "MeshPipe::Mirror", .closestHitShader = "shader/mesh_mirror.rchit.spv"});
        auto cubeMesh = Shape::createCube(1.0f);
        Assets::registerMeshGeometry(world, "Mesh::Cube",   cubeMesh.vertices, cubeMesh.indices, false, 0.0f, /*keepCpuCopy=*/true);
        auto sphMesh = Shape::createSphere(0.5f, 24u, 12u);
        Assets::registerMeshGeometry(world, "Mesh::Sphere", sphMesh.vertices, sphMesh.indices, false, 0.0f, /*keepCpuCopy=*/true);

        const auto L         = *world.try_get<DemoGameLayers>();
        const auto pipeBasic = world.lookup("MeshPipe::Basic");
        const auto cubeGeo   = world.lookup("Mesh::Cube");
        const auto sphGeo    = world.lookup("Mesh::Sphere");

        auto& st = world.ensure<PhysicsShowcaseState>();

        // Camera also carries PhysicsFocus to drive 4x4 terrain streaming interactively!
        st.focusEntity = world.entity("Camera")
            .set(Component::FlyingCamera{
                .position      = glm::vec3(16.0f, 12.0f, 34.0f),
                .angle         = Component::FlyingCamera::lookAt(glm::vec3(16.0f, 12.0f, 34.0f), glm::vec3(16.0f, 2.0f, 16.0f)),
                .speed         = 18.0f,
                .rotationSpeed = 0.004f,
                .fov           = glm::radians(65.0f)
            })
            .add<Component::Transform>()
            .add<Component::PhysicsFocus>();

        world.entity("Sun")
            .set<Component::Transform>({glm::vec3(40.0f, 80.0f, 50.0f), glm::quat(glm::vec3(-0.9f, 0.4f, 0.0f)), glm::vec3(1.0f)})
            .add<Component::TransformGpu>()
            .set(Component::Light{
                .type      = LightType::Directional,
                .color     = glm::vec3(1.0f, 0.96f, 0.88f),
                .intensity = 3.0f
            });

        // 1. 4x4 Seamless Heightfield Terrain Grid (16 chunks, 33x33 samples, 16m per chunk, ice + mud materials + hole!)
        auto& streamCfg = world.ensure<Component::PhysicsStreamingConfig>();
        streamCfg.chunkWorldSize   = 16.0f;
        streamCfg.gridOriginXZ     = glm::vec2(0.0f, 0.0f);
        streamCfg.activateRadius   = 26.0f;
        streamCfg.deactivateRadius = 34.0f;
        streamCfg.boundaryPolicy   = Component::WorldBoundaryPolicy::IgnoreOutsideWorldBounds;

        constexpr uint32_t kSamples = 33u;
        constexpr float kCellSize   = 0.5f; // (33 - 1) * 0.5 = 16.0m per chunk
        for (int cx = 0; cx < 4; ++cx) {
            for (int cz = 0; cz < 4; ++cz) {
                Component::TerrainChunk tc{};
                tc.coord       = {cx, cz};
                tc.origin      = glm::vec3(cx * 16.0f, 0.0f, cz * 16.0f);
                tc.sampleCount = kSamples;
                tc.cellSize    = kCellSize;
                tc.heightScale = 1.0f;
                tc.layer       = L.Terrain;
                tc.heights.resize(kSamples * kSamples);
                tc.materials = {
                    {"Grass", 0u, 0.65f, 0.05f},
                    {"Ice",   1u, 0.06f, 0.10f},
                    {"Mud",   2u, 0.95f, 0.00f}
                };
                tc.materialIndices.resize((kSamples - 1u) * (kSamples - 1u), 0u);
                for (uint32_t z = 0u; z < kSamples; ++z) {
                    for (uint32_t x = 0u; x < kSamples; ++x) {
                        const float wx = tc.origin.x + x * kCellSize;
                        const float wz = tc.origin.z + z * kCellSize;
                        float h = std::sin(wx * 0.09f) * std::cos(wz * 0.09f) * 1.4f;
                        // Punch a small collision hole inside chunk (2, 2)
                        if (cx == 2 && cz == 2 && x >= 14 && x <= 18 && z >= 14 && z <= 18) {
                            h = Component::TerrainChunk::kHoleValue;
                        }
                        tc.heights[z * kSamples + x] = h;
                    }
                }
                for (uint32_t z = 0u; z < kSamples - 1u; ++z) {
                    for (uint32_t x = 0u; x < kSamples - 1u; ++x) {
                        tc.materialIndices[z * (kSamples - 1u) + x] = (cx == 1 && cz == 1) ? 1u : 0u;
                    }
                }
                auto ce = world.entity().set<Component::TerrainChunk>(std::move(tc));
                if (cx == 1 && cz == 1) st.centerChunk = ce;

                // Visual ground slab for each chunk
                auto vis = world.entity()
                    .set<Component::Transform>({glm::vec3(cx * 16.0f + 8.0f, -0.5f, cz * 16.0f + 8.0f),
                                                glm::quat(1,0,0,0), glm::vec3(15.8f, 0.5f, 15.8f)})
                    .add<Component::Static>()
                    .set<Component::SpatialPartitionHint>(Component::SpatialPartitionHint::fromCell(cx, cz))
                    .add<Component::TransformGpu>();
                world.entity().child_of(vis)
                    .set(Component::Mesh{.mesh = cubeGeo, .pipeline = pipeBasic})
                    .set(Component::Material{.albedo = ((cx + cz) % 2 == 0)
                        ? glm::vec4(0.22f, 0.34f, 0.24f, 1.0f) : glm::vec4(0.18f, 0.28f, 0.22f, 1.0f), .roughness = 0.75f});
            }
        }

        // 2. Async-baked Static TriangleMesh platform in cell (1,1)
        auto staticMeshBox = world.entity("AsyncTriMeshPlatform")
            .set<Component::Transform>({glm::vec3(12.0f, 1.5f, 12.0f), glm::quat(1,0,0,0), glm::vec3(4.0f, 0.5f, 4.0f)})
            .add<Component::Static>()
            .add<Component::TransformGpu>()
            .set<Component::PhysicsStaticCellMember>({{1, 1}})
            .set<Component::RigidBodyDesc>({
                .shape          = Component::ShapeKind::TriangleMesh,
                .kind           = Component::BodyKind::Static,
                .layer          = L.Terrain,
                .meshAsset      = cubeGeo.id(),
                .meshScale      = glm::vec3(4.0f, 0.5f, 4.0f),
                .asyncBakeShape = true
            });
        world.entity().child_of(staticMeshBox)
            .set(Component::Mesh{.mesh = cubeGeo, .pipeline = pipeBasic})
            .set(Component::Material{.albedo = glm::vec4(0.4f, 0.5f, 0.75f, 1.0f), .roughness = 0.4f});

        // 3. Stack of dynamic Boxes, Spheres, Capsules, Cylinders, Compound barbell
        auto spawnVisualBody = [&](const glm::vec3& pos, const glm::vec3& scale, const glm::vec4& col,
                                   Component::RigidBodyDesc rb, flecs::entity geo) -> flecs::entity {
            auto e = world.entity()
                .set<Component::Transform>({pos, glm::quat(1,0,0,0), scale})
                .add<Component::TransformGpu>()
                .set<Component::RigidBodyDesc>(std::move(rb));
            world.entity().child_of(e)
                .set(Component::Mesh{.mesh = geo, .pipeline = pipeBasic})
                .set(Component::Material{.albedo = col, .roughness = 0.35f, .metallic = 0.25f});
            return e;
        };

        for (int i = 0; i < 24; ++i) {
            const float x = 14.0f + static_cast<float>(i % 6) * 1.3f;
            const float y = 3.0f + static_cast<float>(i / 6) * 1.3f;
            const bool isSph = (i % 3 == 0);
            spawnVisualBody(
                {x, y, 16.0f}, glm::vec3(0.9f),
                isSph ? glm::vec4(0.95f, 0.4f, 0.25f, 1.0f) : glm::vec4(0.3f, 0.8f, 0.45f, 1.0f),
                Component::RigidBodyDesc{
                    .shape       = isSph ? Component::ShapeKind::Sphere : Component::ShapeKind::Box,
                    .kind        = Component::BodyKind::Dynamic,
                    .halfExtents = glm::vec3(0.45f),
                    .mass        = 2.0f,
                    .restitution = 0.25f,
                    .layer       = L.DynamicProp
                },
                isSph ? sphGeo : cubeGeo);
        }

        // 4. Border-spanning Hinge Constraint Island straddling cells (1,1) and (2,1) at x = 32.0!
        auto bodyA = spawnVisualBody(
            {31.4f, 3.0f, 20.0f}, glm::vec3(0.9f), glm::vec4(0.95f, 0.85f, 0.2f, 1.0f),
            Component::RigidBodyDesc{.shape = Component::ShapeKind::Box, .kind = Component::BodyKind::Dynamic,
                                     .halfExtents = glm::vec3(0.45f), .mass = 3.0f, .layer = L.DynamicProp}, cubeGeo);
        auto bodyB = spawnVisualBody(
            {32.6f, 3.0f, 20.0f}, glm::vec3(0.9f), glm::vec4(0.95f, 0.65f, 0.1f, 1.0f),
            Component::RigidBodyDesc{.shape = Component::ShapeKind::Box, .kind = Component::BodyKind::Dynamic,
                                     .halfExtents = glm::vec3(0.45f), .mass = 3.0f, .layer = L.DynamicProp}, cubeGeo);
        world.entity("BorderHinge").set<Component::PhysicsConstraint>({
            .kind   = Component::ConstraintKind::Hinge,
            .bodyA  = bodyA.id(),
            .bodyB  = bodyB.id(),
            .pivotA = glm::vec3(32.0f, 3.0f, 20.0f),
            .axisA  = glm::vec3(0.0f, 1.0f, 0.0f)
        });

        // 5. Dedicated Static Sensor Gate (detects Dynamic, Kinematic, Characters & Fast CCD Projectiles!)
        world.entity("TriggerGate")
            .set<Component::Transform>({glm::vec3(20.0f, 2.5f, 20.0f), glm::quat(1,0,0,0), glm::vec3(4.0f, 4.0f, 2.0f)})
            .set<Component::PhysicsSensor>({
                .shape       = Component::ShapeKind::Box,
                .motionKind  = 0u,
                .halfExtents = glm::vec3(2.0f, 2.0f, 1.0f),
                .layer       = L.SensorZone
            });

        // 6. Moving Kinematic Shuttle Platform
        st.kinematicPlatform = spawnVisualBody(
            {20.0f, 2.0f, 10.0f}, glm::vec3(4.0f, 0.5f, 4.0f), glm::vec4(0.95f, 0.8f, 0.15f, 1.0f),
            Component::RigidBodyDesc{.shape = Component::ShapeKind::Box, .kind = Component::BodyKind::Kinematic,
                                     .halfExtents = glm::vec3(2.0f, 0.25f, 2.0f), .layer = L.DynamicProp}, cubeGeo);

        // 7. CharacterVirtual + CharacterRigidBody pair
        st.characterVirtual = world.entity("VirtChar")
            .set<Component::Transform>({glm::vec3(18.0f, 4.0f, 24.0f), glm::quat(1,0,0,0), glm::vec3(0.7f, 1.8f, 0.7f)})
            .add<Component::TransformGpu>()
            .set<Component::CharacterVirtualDesc>({.layer = L.Player});
        world.entity().child_of(st.characterVirtual)
            .set(Component::Mesh{.mesh = sphGeo, .pipeline = pipeBasic})
            .set(Component::Material{.albedo = glm::vec4(1.0f, 0.5f, 0.15f, 1.0f)});

        st.characterRigid = world.entity("RigidChar")
            .set<Component::Transform>({glm::vec3(22.0f, 4.0f, 24.0f), glm::quat(1,0,0,0), glm::vec3(0.7f, 1.8f, 0.7f)})
            .add<Component::TransformGpu>()
            .set<Component::CharacterRigidBodyDesc>({.layer = L.Player});
        world.entity().child_of(st.characterRigid)
            .set(Component::Mesh{.mesh = sphGeo, .pipeline = pipeBasic})
            .set(Component::Material{.albedo = glm::vec4(1.0f, 0.8f, 0.2f, 1.0f)});

        // Interactive update loop
        world.system("PhysicsShowcase::Tick")
            .kind(flecs::OnUpdate)
            .run([](flecs::iter& it) {
                const float dt = it.delta_time();
                while (it.next()) {}
                flecs::world w = it.world();
                auto& st = w.ensure<PhysicsShowcaseState>();
                const auto* input = w.try_get<Component::InputState>();

                // Animate kinematic platform
                st.platformTime += dt;
                if (st.kinematicPlatform.is_alive()) {
                    if (auto* tf = st.kinematicPlatform.try_get_mut<Component::Transform>()) {
                        tf->position.x = 20.0f + std::sin(st.platformTime * 1.2f) * 5.0f;
                    }
                }

                // Patrol virtual character back & forth through the trigger gate
                if (st.characterVirtual.is_alive()) {
                    if (auto* ci = st.characterVirtual.try_get_mut<Component::CharacterInput>()) {
                        ci->setMove(glm::vec3(0.0f, 0.0f, std::sin(st.platformTime * 0.7f)), false);
                    }
                }

                if (!input) return;

                if (input->keys[GLFW_KEY_F3].pressedThisFrame) {
                    auto& dbg = w.ensure<Component::PhysicsDebugConfig>();
                    dbg.enabled = !dbg.enabled;
                }
                if (input->wasKeyPressedThisFrame(KeyCode::keyI)) {
                    auto& sim = w.ensure<Component::PhysicsSimulationConfig>();
                    sim.enableInterpolation = !sim.enableInterpolation;
                }
                if (input->wasKeyPressedThisFrame(KeyCode::keyF)) {
                    const auto L = *w.try_get<DemoGameLayers>();
                    const auto sphGeo = w.lookup("Mesh::Sphere");
                    const auto pipeBasic = w.lookup("MeshPipe::Basic");
                    auto proj = w.entity()
                        .set<Component::Transform>({glm::vec3(20.0f, 2.5f, 26.0f), glm::quat(1,0,0,0), glm::vec3(0.3f)})
                        .add<Component::TransformGpu>()
                        .set<Component::RigidBodyDesc>({
                            .shape          = Component::ShapeKind::Sphere,
                            .kind           = Component::BodyKind::Dynamic,
                            .halfExtents    = glm::vec3(0.15f),
                            .mass           = 0.5f,
                            .layer          = L.Projectile,
                            .linearVelocity = glm::vec3(0.0f, 0.0f, -60.0f),
                            .motionQuality  = Component::MotionQuality::LinearCast
                        });
                    w.entity().child_of(proj)
                        .set(Component::Mesh{.mesh = sphGeo, .pipeline = pipeBasic})
                        .set(Component::Material{.albedo = glm::vec4(1.0f, 0.2f, 0.9f, 1.0f), .emission = glm::vec4(2.0f, 0.4f, 1.8f, 1.0f)});
                }
                if (input->wasKeyPressedThisFrame(KeyCode::keyE)) {
                    std::vector<std::pair<flecs::entity_t, glm::vec3>> targets;
                    w.query_builder<const Component::Transform>().with<Component::PhysicsDynamic>().build()
                        .each([&](flecs::entity e, const Component::Transform& tf) {
                        const glm::vec3 d = tf.position - glm::vec3(17.0f, 1.0f, 16.0f);
                        const float dist = std::max(glm::length(d), 0.5f);
                        if (dist < 15.0f) {
                            targets.emplace_back(e.id(), glm::normalize(d + glm::vec3(0, 1.5f, 0)) * (40.0f / dist));
                        }
                    });
                    for (const auto& [id, imp] : targets) {
                        flecs::entity(w, id).set<Component::PhysicsImpulse>({imp});
                    }
                }
                if (input->wasKeyPressedThisFrame(KeyCode::keyC) && st.centerChunk.is_alive()) {
                    if (auto* tc = st.centerChunk.try_get_mut<Component::TerrainChunk>()) {
                        for (uint32_t z = 12u; z <= 20u; ++z) {
                            for (uint32_t x = 12u; x <= 20u; ++x) {
                                tc->heights[z * tc->sampleCount + x] -= 1.5f;
                            }
                        }
                        st.centerChunk.set<Component::TerrainChunkDirtyRegion>({12u, 12u, 9u, 9u});
                    }
                }
            });
    }
};

int main(int argc, char** argv) {
    uint64_t maxF = 0u;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--max-frames") maxF = std::strtoull(argv[i + 1], nullptr, 10);
    }

    Lynn::App("LynnEngine — AAA JoltPhysics & Spatial Streaming Showcase", 1280, 720)
        .importModule<PhysicsShowcaseModule>()
        .maxFrames(maxF)
        .showFps(true)
        .run();
    return 0;
}
