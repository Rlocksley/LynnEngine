// LynnEngine Example 2: Substituting the Hello World Cube with an Arbitrary Assimp Model (Ray Traced)
#include <app/App.hpp>

using namespace Lynn;

namespace {
    struct AssimpConfig {
        std::string modelPath{"asset/sample_crystal.obj"};
        bool singleMeshMode{false};
    };
    AssimpConfig gCfg{};
}

struct HelloAssimpScene {
    explicit HelloAssimpScene(flecs::world& world) {
        world.entity("Camera")
            .set<Component::Transform>({.position = {0.0f, 0.7f, 3.6f}})
            .set<Component::FlyingCamera>({
                .position = {0.0f, 0.7f, 3.6f},
                .angle    = Component::FlyingCamera::lookAt({0.0f, 0.7f, 3.6f}, {0.0f, 0.0f, 0.0f})
            });

        // Subtle reflective studio floor so ray-traced shadows and reflections shine
        auto floor = world.entity("StudioFloor")
            .add<Component::TransformGpu>()
            .add<Component::Static>()
            .set<Component::Transform>({.position = {0.0f, -1.05f, 0.0f}});
        floor.child()
            .set<Component::Mesh>({
                .mesh     = world.lookup("Mesh::Plane"),
                .pipeline = world.lookup("MeshPipe::Basic")
            })
            .set<Component::Material>({
                .albedo       = {0.22f, 0.24f, 0.28f, 1.0f},
                .roughness    = 0.22f,
                .metallic     = 0.15f,
                .reflectivity = 0.45f
            });

        // Key + rim lights
        auto keyLight = world.entity("KeyLight")
            .add<Component::TransformGpu>()
            .set<Component::Transform>({.position = {3.5f, 4.5f, 3.5f}});
        keyLight.child().set<Component::Light>({
            .type      = LightType::Point,
            .color     = {1.0f, 0.96f, 0.90f},
            .intensity = 45.0f,
            .range     = 30.0f
        });

        auto rimLight = world.entity("RimLight")
            .add<Component::TransformGpu>()
            .set<Component::Transform>({.position = {-3.5f, 2.5f, -3.0f}});
        rimLight.child().set<Component::Light>({
            .type      = LightType::Point,
            .color     = {0.35f, 0.65f, 1.0f},
            .intensity = 28.0f,
            .range     = 25.0f
        });

        if (gCfg.singleMeshMode) {
            // Mode A: 1-line substitution of Hello World's "Mesh::Cube" with flattened Assimp geometry!
            auto hero = world.entity("AssimpHero")
                .add<Component::TransformGpu>()
                .set<Component::Transform>({.position = {0.0f, 0.0f, 0.0f}});
            hero.child()
                .set<Component::Mesh>({
                    .mesh     = world.lookup("Mesh::CustomModel"),
                    .pipeline = world.lookup("MeshPipe::Basic")
                })
                .set<Component::Material>({
                    .albedo    = {0.85f, 0.72f, 0.42f, 1.0f},
                    .roughness = 0.25f,
                    .metallic  = 0.75f
                });
        } else {
            // Mode B: Full multi-mesh textured PBR Assimp Prefab instantiation
            auto hero = world.entity("AssimpHero")
                .is_a(world.lookup("Model::Hero"))
                .add<Component::TransformGpu>()
                .set<Component::Transform>({.position = {0.0f, 0.0f, 0.0f}});
            (void)hero;
        }

        world.system<Component::Transform>("RotateAssimpHero")
            .each([](flecs::iter& it, size_t i, Component::Transform& t) {
                if (it.entity(i).name() == "AssimpHero") {
                    t.rotation = glm::normalize(
                        glm::angleAxis(it.delta_time() * 0.8f, glm::vec3(0.0f, 1.0f, 0.0f)) *
                        t.rotation);
                }
            });
    }
};

int main(int argc, char** argv) {
    uint64_t maxFrames = 0u;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) {
            gCfg.modelPath = argv[++i];
        } else if (arg == "--single-mesh") {
            gCfg.singleMeshMode = true;
        } else if (arg == "--frames" && i + 1 < argc) {
            maxFrames = static_cast<uint64_t>(std::stoull(argv[++i]));
        }
    }

    std::cout << "[hello_assimp] Loading model: " << gCfg.modelPath
              << (gCfg.singleMeshMode ? " (single-mesh mode)" : " (multi-mesh PBR prefab mode)") << std::endl;

    App app("LynnEngine — Assimp Model (Ray Traced)", 1280, 800);
    app.registerMeshPipe("MeshPipe::Basic", {
            .closestHitShader = "shader/mesh_basic.rchit.spv"
        })
       .registerShape<Shape::Plane>("Mesh::Plane")
       .setRayTracingConfig({.maxBounces = 3u, .samplesPerPixel = 1u, .exposure = 1.0f});

    if (gCfg.singleMeshMode) {
        app.registerModelGeometry("Mesh::CustomModel", gCfg.modelPath, /*normalizeToUnitSize=*/true);
    } else {
        app.loadModel("Model::Hero", gCfg.modelPath, "MeshPipe::Basic", /*normalizeToUnitSize=*/true);
    }

    app.threads(4)
       .maxFrames(maxFrames)
       .importModule<Module::FlyingCamera>()
       .importModule<HelloAssimpScene>()
       .run();

    return (Core::validationErrorCount.load() == 0u) ? 0 : 1;
}
