// LynnEngine Example 1: Hello World (1:1 LuEngine README Example 1 parity, Hardware Ray Traced)
#include <app/App.hpp>

using namespace Lynn;

struct HelloWorld {
    explicit HelloWorld(flecs::world& world) {
        // 1. Spawn a FlyingCamera looking at the origin (WASD + Q/E + Right-Mouse drag)
        world.entity("Camera")
            .set<Component::Transform>({.position = {0.0f, 0.4f, 4.0f}})
            .set<Component::FlyingCamera>({
                .position = {0.0f, 0.4f, 4.0f},
                .angle    = Component::FlyingCamera::lookAt({0.0f, 0.4f, 4.0f}, {0.0f, 0.0f, 0.0f})
            });

        // 2. Spawn a rotating cyan cube using named Mesh + MeshPipe entities
        auto cube = world.entity("Cube")
            .add<Component::TransformGpu>()
            .set<Component::Transform>({.position = {0.0f, 0.0f, 0.0f}});

        cube.child()
            .set<Component::Mesh>({
                .mesh     = world.lookup("Mesh::Cube"),
                .pipeline = world.lookup("MeshPipe::Basic")
            })
            .set<Component::Material>({
                .albedo    = {0.2f, 0.8f, 1.0f, 1.0f},
                .roughness = 0.25f,
                .metallic  = 0.1f
            });

        // 3. Rotate the cube continuously in ECS
        world.system<Component::Transform>("RotateCube")
            .each([](flecs::iter& it, size_t i, Component::Transform& t) {
                if (it.entity(i).name() == "Cube") {
                    t.rotation = glm::normalize(
                        glm::angleAxis(it.delta_time() * 0.9f, glm::vec3(0.0f, 1.0f, 0.0f)) *
                        glm::angleAxis(it.delta_time() * 0.4f, glm::vec3(1.0f, 0.0f, 0.0f)) *
                        t.rotation);
                }
            });
    }
};

int main(int argc, char** argv) {
    uint64_t maxFrames = 0u;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--frames") {
            maxFrames = static_cast<uint64_t>(std::stoull(argv[++i]));
        }
    }

    App("LynnEngine — Hello World (Ray Traced)", 1280, 800)
        .registerMeshPipe("MeshPipe::Basic", {
            .closestHitShader = "shader/mesh_basic.rchit.spv"
        })
        .registerShape<Shape::Cube>("Mesh::Cube")
        .threads(4)
        .maxFrames(maxFrames)
        .importModule<Module::FlyingCamera>()
        .importModule<HelloWorld>()
        .run();

    return (Core::validationErrorCount.load() == 0u) ? 0 : 1;
}
