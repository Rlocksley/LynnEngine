// LynnEngine Example 3: Multi-MeshPipe Ray Tracing Showcase
// Demonstrates Basic PBR + Mirror Reflection + Alpha-Cutout MeshPipes simultaneously in one SBT,
// plus dynamic runtime MeshPipe registration/unregistration via DeferWorldAction!
#include <app/App.hpp>

using namespace Lynn;

namespace {
    // Procedural 64x64 alpha-cutout lattice texture (checks alpha-test any-hit + shadow rayQueryEXT!)
    Core::TextureCpu makeLatticeAlphaTexture() {
        constexpr uint32_t W = 64u, H = 64u;
        std::shared_ptr<uint8_t[]> px(new uint8_t[W * H * 4u]);
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                const bool border = (x % 16u < 4u) || (y % 16u < 4u);
                const size_t idx = (y * W + x) * 4u;
                px[idx + 0u] = border ? 235u : 0u;
                px[idx + 1u] = border ? 185u : 0u;
                px[idx + 2u] = border ? 75u  : 0u;
                px[idx + 3u] = border ? 255u : 0u;
            }
        }
        return Core::TextureCpu(W, H, std::move(px), VK_FORMAT_R8G8B8A8_SRGB);
    }
}

struct MultiPipeShowcase {
    explicit MultiPipeShowcase(flecs::world& world) {
        // Register procedural alpha texture cleanly from inside ECS module (no AssetManager!)
        auto latticeTex = Assets::registerTexture(world, "Texture::Lattice", makeLatticeAlphaTexture());

        world.entity("Camera")
            .set<Component::Transform>({.position = {0.0f, 1.8f, 6.0f}})
            .set<Component::FlyingCamera>({
                .position = {0.0f, 1.8f, 6.0f},
                .angle    = Component::FlyingCamera::lookAt({0.0f, 1.8f, 6.0f}, {0.0f, 0.3f, 0.0f})
            });

        // 1. Mirror Floor (MeshPipe::Mirror)
        auto floor = world.entity("MirrorFloor")
            .add<Component::TransformGpu>()
            .add<Component::Static>()
            .set<Component::Transform>({.position = {0.0f, -0.6f, 0.0f}, .scale = {1.6f, 1.0f, 1.6f}});
        floor.child()
            .set<Component::Mesh>({
                .mesh     = world.lookup("Mesh::Plane"),
                .pipeline = world.lookup("MeshPipe::Mirror")
            })
            .set<Component::Material>({
                .albedo       = {0.75f, 0.80f, 0.90f, 1.0f},
                .roughness    = 0.06f,
                .metallic     = 0.9f,
                .reflectivity = 0.72f
            });

        // 2. Central Chrome Mirror Sphere (MeshPipe::Mirror)
        auto mirrorSphere = world.entity("MirrorSphere")
            .add<Component::TransformGpu>()
            .set<Component::Transform>({.position = {0.0f, 0.55f, 0.0f}, .scale = {1.8f, 1.8f, 1.8f}});
        mirrorSphere.child()
            .set<Component::Mesh>({
                .mesh     = world.lookup("Mesh::Sphere"),
                .pipeline = world.lookup("MeshPipe::Mirror")
            })
            .set<Component::Material>({
                .albedo       = {0.96f, 0.94f, 0.90f, 1.0f},
                .roughness    = 0.04f,
                .metallic     = 1.0f,
                .reflectivity = 0.95f
            });

        // 3. Orbiting PBR Cubes (MeshPipe::Basic)
        const glm::vec4 colors[4] = {
            {0.95f, 0.25f, 0.20f, 1.0f},
            {0.20f, 0.85f, 0.45f, 1.0f},
            {0.20f, 0.60f, 0.98f, 1.0f},
            {0.98f, 0.78f, 0.18f, 1.0f}
        };
        for (int k = 0; k < 4; ++k) {
            const float angle = static_cast<float>(k) * glm::half_pi<float>();
            auto cube = world.entity(("OrbitCube_" + std::to_string(k)).c_str())
                .add<Component::TransformGpu>()
                .set<Component::Transform>({
                    .position = {std::cos(angle) * 2.3f, 0.35f, std::sin(angle) * 2.3f},
                    .scale    = {0.75f, 0.75f, 0.75f}
                });
            cube.child()
                .set<Component::Mesh>({
                    .mesh     = world.lookup("Mesh::Cube"),
                    .pipeline = world.lookup("MeshPipe::Basic")
                })
                .set<Component::Material>({
                    .albedo    = colors[k],
                    .roughness = 0.28f,
                    .metallic  = (k % 2 == 0) ? 0.15f : 0.75f
                });
        }

        // 4. Alpha-Cutout Golden Lattice Cube (MeshPipe::AlphaCutout -> invokes Any-Hit shader!)
        auto lattice = world.entity("AlphaLattice")
            .add<Component::TransformGpu>()
            .set<Component::Transform>({.position = {0.0f, 0.45f, 2.3f}, .scale = {1.1f, 1.1f, 1.1f}});
        lattice.child()
            .set<Component::Mesh>({
                .mesh        = world.lookup("Mesh::Cube"),
                .pipeline    = world.lookup("MeshPipe::AlphaCutout"),
                .castShadows = true,
                .alphaTested = true,
                .twoSided    = true
            })
            .set<Component::Material>({
                .textures  = {latticeTex, {}, {}, {}, {}},
                .albedo    = {1.0f, 1.0f, 1.0f, 1.0f},
                .roughness = 0.3f,
                .metallic  = 0.8f
            });

        // 5. Two Colored Orbiting Point Lights casting ray-traced shadows
        auto lightA = world.entity("WarmLight")
            .add<Component::TransformGpu>()
            .set<Component::Transform>({.position = {4.0f, 4.0f, 3.0f}});
        lightA.child().set<Component::Light>({
            .type      = LightType::Point,
            .color     = {1.0f, 0.85f, 0.65f},
            .intensity = 60.0f,
            .range     = 30.0f
        });

        auto lightB = world.entity("CoolLight")
            .add<Component::TransformGpu>()
            .set<Component::Transform>({.position = {-4.0f, 3.5f, -3.0f}});
        lightB.child().set<Component::Light>({
            .type      = LightType::Point,
            .color     = {0.45f, 0.75f, 1.0f},
            .intensity = 45.0f,
            .range     = 30.0f
        });

        // Animate orbiters & exercise live runtime MeshPipe hot-registration at tick 60
        struct SimState { float time{0.0f}; uint32_t ticks{0u}; bool dynamicSwapped{false}; flecs::entity orbitCube0{}; };
        world.set<SimState>({.orbitCube0 = world.lookup("OrbitCube_0")});

        world.system<Component::Transform>("AnimateMultiPipe")
            .each([](flecs::iter& it, size_t i, Component::Transform& t) {
                auto& sim = it.world().get_mut<SimState>();
                const auto name = it.entity(i).name();
                if (name == "MirrorSphere") {
                    sim.time += it.delta_time();
                    ++sim.ticks;
                    if (sim.ticks == 60u && !sim.dynamicSwapped) {
                        sim.dynamicSwapped = true;
                        const flecs::entity c0 = sim.orbitCube0;
                        DeferWorldAction(it.world(), [c0](flecs::world& w) {
                            auto dynPipe = Assets::registerMeshPipe(w, "MeshPipe::DynamicChrome", {
                                .closestHitShader = "shader/mesh_mirror.rchit.spv"
                            });
                            if (c0.is_valid()) {
                                c0.children([&](flecs::entity ch) {
                                    if (auto* m = ch.try_get_mut<Component::Mesh>()) {
                                        m->pipeline = dynPipe;
                                        ch.modified<Component::Mesh>();
                                    }
                                });
                            }
                        });
                    }
                } else if (name == "AlphaLattice") {
                    t.rotation = glm::normalize(
                        glm::angleAxis(it.delta_time() * 0.7f, glm::vec3(0.0f, 1.0f, 0.0f)) * t.rotation);
                } else if (name.size() > 10 && std::string(name.c_str()).rfind("OrbitCube_", 0) == 0) {
                    const int k = std::stoi(std::string(name.c_str()).substr(10));
                    const float a = sim.time * 0.85f + static_cast<float>(k) * glm::half_pi<float>();
                    t.position = {std::cos(a) * 2.4f, 0.4f + 0.25f * std::sin(sim.time * 2.0f + k), std::sin(a) * 2.4f};
                    t.rotation = glm::angleAxis(sim.time * 1.2f + k, glm::normalize(glm::vec3(0.3f, 1.0f, 0.2f)));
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

    App("LynnEngine — Multi-MeshPipe Ray Tracing", 1280, 800)
        .registerMeshPipe("MeshPipe::Basic", {
            .closestHitShader = "shader/mesh_basic.rchit.spv"
        })
        .registerMeshPipe("MeshPipe::Mirror", {
            .closestHitShader = "shader/mesh_mirror.rchit.spv"
        })
        .registerMeshPipe("MeshPipe::AlphaCutout", {
            .closestHitShader = "shader/mesh_basic.rchit.spv",
            .anyHitShader     = "shader/mesh_alpha.rahit.spv",
            .opaque           = false,
            .twoSided         = true
        })
        .setRayTracingConfig({.maxBounces = 4u, .samplesPerPixel = 1u, .exposure = 1.0f})
        .registerShape<Shape::Cube>("Mesh::Cube")
        .registerShape<Shape::Sphere>("Mesh::Sphere")
        .registerShape<Shape::Plane>("Mesh::Plane")
        .threads(4)
        .maxFrames(maxFrames)
        .importModule<Module::FlyingCamera>()
        .importModule<MultiPipeShowcase>()
        .run();

    return (Core::validationErrorCount.load() == 0u) ? 0 : 1;
}
