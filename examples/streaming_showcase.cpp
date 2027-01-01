#include "app/App.hpp"
#include "proctex/ProcTexBridge.hpp"
#include "proctex/domains/ProcTexGeology.hpp"
#include "proctex/domains/ProcTexCity.hpp"

#include <iostream>
#include <cmath>
#include <cstdlib>

// ============================================================================
//  LynnEngine — AAA 5-Tier Multi-Level Mesh & World Streaming Showcase
//
//  Controls:
//    WASD + Right-Mouse : Fly camera (drives Tier 2 Spatial Cell + HLOD StreamingFocus!)
//    [L]                : Trigger Tier 1 3D Ray-Traced Level Switch (Archipelago <-> Citadel)
//    [H]                : Tier 3 O(1) MeshHidden warm-slot toggle on all active cell props
//    [B]                : Tier 3 Frame-budgeted burst spawn of 2,000 meshes via StreamingBatchQueue
//    [T]                : Tier 5 Toggle strict vs generous Texture Mip Streaming VRAM budget
// ============================================================================

struct LoadingOrbTag { float phase{0.0f}; };
struct StreamDemoPropTag {};

struct ShowcaseState {
    int             currentLevel{1};
    bool            propsHidden{false};
    bool            tightTexBudget{false};
    bool            transitionPending{false};
    Lynn::LevelScope levelScope{};
    Lynn::Assets::AssetScope assetScope{};
    std::vector<flecs::entity> burstEntities;
    std::vector<flecs::entity> streamedTextures;
};

// ---- Pure 3D Ray-Traced Loading World (Tier 1, zero 2D UI dependencies!) ----
struct LoadingScreenModule {
    explicit LoadingScreenModule(flecs::world& world) {
        using namespace Lynn;
        world.import<Module::FlyingCamera>();

        Assets::registerMeshPipe(world, "MeshPipe::LoadBasic", {
            .name = "MeshPipe::LoadBasic",
            .closestHitShader = "shader/mesh_basic.rchit.spv"
        });
        Assets::registerMeshPipe(world, "MeshPipe::LoadMirror", {
            .name = "MeshPipe::LoadMirror",
            .closestHitShader = "shader/mesh_mirror.rchit.spv"
        });
        Assets::registerShape<Shape::Cube>(world, "Mesh::LoadCube");
        Assets::registerShape<Shape::Sphere>(world, "Mesh::LoadSphere");

        world.entity("LoadCamera")
            .set(Component::FlyingCamera{
                .position = glm::vec3(0.0f, 3.0f, 11.0f),
                .angle    = Component::FlyingCamera::lookAt(glm::vec3(0.0f, 3.0f, 11.0f), glm::vec3(0.0f, 0.5f, 0.0f)),
                .speed    = 0.0f,
                .fov      = glm::radians(60.0f)
            })
            .add<Component::Transform>();

        world.entity("LoadSun")
            .set<Component::Transform>({glm::vec3(6.0f, 12.0f, 8.0f), glm::quat(1,0,0,0), glm::vec3(1.0f)})
            .add<Component::TransformGpu>()
            .set(Component::Light{
                .type = LightType::Point,
                .color = glm::vec3(0.85f, 0.92f, 1.0f),
                .intensity = 180.0f,
                .range = 60.0f
            });

        // Reflective obsidian pedestal + orbiting emissive crystals representing live loading progress
        auto floor = world.entity("LoadFloor")
            .set<Component::Transform>({glm::vec3(0.0f, -2.0f, 0.0f), glm::quat(1,0,0,0), glm::vec3(24.0f, 0.25f, 24.0f)})
            .add<Component::Static>()
            .add<Component::TransformGpu>();
        world.entity().child_of(floor)
            .set(Component::Mesh{.mesh = world.lookup("Mesh::LoadCube"), .pipeline = world.lookup("MeshPipe::LoadMirror")})
            .set(Component::Material{.albedo = glm::vec4(0.12f, 0.14f, 0.22f, 1.0f), .roughness = 0.08f, .metallic = 0.9f, .reflectivity = 0.85f});

        for (int i = 0; i < 16; ++i) {
            const float a = static_cast<float>(i) * (6.2831853f / 16.0f);
            auto orb = world.entity()
                .set<LoadingOrbTag>({a})
                .set<Component::Transform>({glm::vec3(std::cos(a) * 4.0f, 0.5f, std::sin(a) * 4.0f), glm::quat(1,0,0,0), glm::vec3(0.55f)})
                .add<Component::TransformGpu>();
            world.entity().child_of(orb)
                .set(Component::Mesh{.mesh = world.lookup("Mesh::LoadSphere"), .pipeline = world.lookup("MeshPipe::LoadBasic")})
                .set(Component::Material{
                    .albedo   = glm::vec4(0.2f, 0.8f, 1.0f, 1.0f),
                    .emission = glm::vec4(0.3f, 1.2f, 2.0f, 1.0f),
                    .roughness = 0.15f,
                    .metallic  = 0.8f
                });
        }

        world.system<Component::Transform, const LoadingOrbTag>("AnimateLoadingOrbs")
            .each([](flecs::iter& it, size_t, Component::Transform& tf, const LoadingOrbTag& tag) {
                const float t = static_cast<float>(it.world().get_info()->world_time_total);
                const float p = GetLoadingProgress().getProgress();
                const float ang = tag.phase + t * 2.2f;
                const float r = 3.2f + 1.4f * (1.0f - p);
                tf.position = glm::vec3(std::cos(ang) * r, 0.6f + std::sin(ang * 2.0f + t * 3.0f) * 0.75f, std::sin(ang) * r);
                tf.scale    = glm::vec3(0.45f + 0.35f * p);
            });
    }
};

static void populateLevel(flecs::world& world, ShowcaseState& st, int levelIndex) {
    using namespace Lynn;
    GetLoadingProgress().set(0.15f, "Building Level " + std::to_string(levelIndex) + " Geometry & Textures...");

    st.levelScope = LevelScope::create(world, "Level_" + std::to_string(levelIndex));
    st.currentLevel = levelIndex;
    st.streamedTextures.clear();

    // Generate 8 high-res (512x512) Tier 5 Streamed Procedural Textures (instant 64x64 host_image_copy tail!)
    for (int i = 0; i < 8; ++i) {
        const std::string tName = "Tex::StreamLvl" + std::to_string(levelIndex) + "_" + std::to_string(i);
        constexpr uint32_t W = 512u, H = 512u;
        std::shared_ptr<uint8_t[]> rgba(new uint8_t[size_t(W) * H * 4u]);
        for (uint32_t y = 0u; y < H; ++y) {
            for (uint32_t x = 0u; x < W; ++x) {
                const uint32_t idx = (y * W + x) * 4u;
                const bool chk = (((x >> 5) ^ (y >> 5)) & 1u) != 0u;
                const float wave = 0.5f + 0.5f * std::sin(float(x + i * 29) * 0.04f) * std::cos(float(y + levelIndex * 37) * 0.04f);
                rgba[idx + 0u] = static_cast<uint8_t>((levelIndex == 1 ? 70.0f : 190.0f) + wave * 60.0f);
                rgba[idx + 1u] = static_cast<uint8_t>((chk ? 150.0f : 95.0f) + wave * 40.0f);
                rgba[idx + 2u] = static_cast<uint8_t>((levelIndex == 1 ? 200.0f : 80.0f) + ((i * 23) & 31));
                rgba[idx + 3u] = 255u;
            }
        }
        Core::TextureCpu cpu(W, H, std::move(rgba), VK_FORMAT_R8G8B8A8_SRGB);
        flecs::entity te = Assets::registerStreamedTexture(world, tName, std::move(cpu), 64u);
        st.assetScope.trackTexture(tName);
        st.streamedTextures.push_back(te);
        Assets::touchStreamedTexture(world, te, true);
    }

    GetLoadingProgress().set(0.45f, "Registering 64 Spatial Cells & HLOD Proxies...");

    const flecs::entity pipeBasic  = world.lookup("MeshPipe::Basic");
    const flecs::entity pipeMirror = world.lookup("MeshPipe::Mirror");
    const flecs::entity cubeGeo    = world.lookup("Mesh::Cube");
    const flecs::entity sphereGeo  = world.lookup("Mesh::Sphere");
    const flecs::entity heroPrefab = world.lookup("Skeleton::Hero");

    auto& wsCfg = world.ensure<Component::WorldStreamingConfig>();
    wsCfg.cellSize              = 28.0f;
    wsCfg.gridOriginXZ          = glm::vec2(-112.0f, -112.0f);
    wsCfg.hlodLoadRadius        = 260.0f;
    wsCfg.hlodUnloadRadius      = 290.0f;
    wsCfg.renderPrefetchRadius  = 115.0f;
    wsCfg.renderLoadRadius      = 95.0f;
    wsCfg.renderUnloadRadius    = 115.0f;
    wsCfg.updateIntervalSec     = 0.05f;
    wsCfg.maxRenderCellLoadsPerTick   = 6u;
    wsCfg.maxRenderCellUnloadsPerTick = 6u;

    const glm::vec4 themeCol = (levelIndex == 1)
        ? glm::vec4(0.28f, 0.72f, 0.96f, 1.0f)
        : glm::vec4(0.95f, 0.45f, 0.22f, 1.0f);

    // Register 8x8 = 64 Spatial Cells with HLOD proxies and deterministic 16x16 torus PTLAS partition mapping!
    for (int cx = 0; cx < 8; ++cx) {
        for (int cz = 0; cz < 8; ++cz) {
            const float wx = wsCfg.gridOriginXZ.x + (cx + 0.5f) * wsCfg.cellSize;
            const float wz = wsCfg.gridOriginXZ.y + (cz + 0.5f) * wsCfg.cellSize;
            const uint32_t texIdx = static_cast<uint32_t>((cx * 7 + cz * 3) % st.streamedTextures.size());
            const flecs::entity texEnt = st.streamedTextures[texIdx];

            // Distant HLOD monolith proxy (PTLAS_HLOD_PARTITION)
            flecs::entity hlod = world.entity()
                .child_of(st.levelScope.root())
                .set<Component::Transform>({glm::vec3(wx, 3.0f, wz), glm::quat(1,0,0,0), glm::vec3(18.0f, 6.0f, 18.0f)})
                .add<Component::Static>()
                .add<Component::TransformGpu>();
            world.entity().child_of(hlod)
                .set(Component::Mesh{.mesh = cubeGeo, .pipeline = pipeBasic})
                .set(Component::Material{.albedo = themeCol * 0.65f, .roughness = 0.7f});

            auto cellEnt = Streaming::registerSpatialCell(
                world, {cx, cz}, -4.0f, 24.0f,
                // OnLoadRender: spawns 128 static props + 2 animated skeletons inside this cell's PTLAS partition!
                [cubeGeo, sphereGeo, pipeBasic, pipeMirror, heroPrefab, texEnt, themeCol, wsCfg, levelIndex]
                (flecs::world& w, flecs::entity cellRoot, const glm::ivec2& coord, uint32_t ptlasPart) {
                    const float baseX = wsCfg.gridOriginXZ.x + coord.x * wsCfg.cellSize;
                    const float baseZ = wsCfg.gridOriginXZ.y + coord.y * wsCfg.cellSize;

                    // Ground tile
                    auto tile = w.entity().child_of(cellRoot)
                        .set<Component::Transform>({glm::vec3(baseX + wsCfg.cellSize * 0.5f, -0.5f, baseZ + wsCfg.cellSize * 0.5f),
                                                    glm::quat(1,0,0,0), glm::vec3(wsCfg.cellSize - 0.5f, 1.0f, wsCfg.cellSize - 0.5f)})
                        .add<Component::Static>()
                        .set<Component::SpatialPartitionHint>({ptlasPart, false})
                        .add<Component::TransformGpu>();
                    Component::Material tileMat{};
                    tileMat.albedo = glm::vec4(0.85f, 0.88f, 0.92f, 1.0f);
                    tileMat.roughness = (levelIndex == 1) ? 0.35f : 0.12f;
                    tileMat.metallic  = (levelIndex == 1) ? 0.15f : 0.75f;
                    tileMat.textures[0] = texEnt;
                    w.entity().child_of(tile)
                        .set(Component::Mesh{.mesh = cubeGeo, .pipeline = (levelIndex == 1) ? pipeBasic : pipeMirror})
                        .set(tileMat);

                    // 100 instanced pillars/crystals per cell (8x8 = up to 6,400+ spatial static props!)
                    for (int i = 0; i < 100; ++i) {
                        const int gx = i % 10;
                        const int gz = i / 10;
                        const float px = baseX + 2.0f + gx * 2.5f;
                        const float pz = baseZ + 2.0f + gz * 2.5f;
                        const float h  = 1.2f + static_cast<float>((coord.x * 13 + coord.y * 7 + i * 5) % 9) * 0.55f;
                        auto prop = w.entity().child_of(cellRoot)
                            .add<StreamDemoPropTag>()
                            .set<Component::Transform>({glm::vec3(px, h * 0.5f, pz), glm::quat(1,0,0,0), glm::vec3(0.75f, h, 0.75f)})
                            .add<Component::Static>()
                            .set<Component::SpatialPartitionHint>({ptlasPart, false})
                            .add<Component::TransformGpu>();
                        w.entity().child_of(prop)
                            .set(Component::Mesh{.mesh = (i % 5 == 0) ? sphereGeo : cubeGeo, .pipeline = pipeBasic})
                            .set(Component::Material{
                                .albedo    = glm::mix(themeCol, glm::vec4(0.95f, 0.95f, 1.0f, 1.0f), (i % 10) * 0.08f),
                                .roughness = 0.25f,
                                .metallic  = (i % 3 == 0) ? 0.7f : 0.1f
                            });
                    }

                    // 2 unique-pose animated skeletons per active cell
                    if (heroPrefab.is_valid() && heroPrefab.is_alive()) {
                        for (int s = 0; s < 2; ++s) {
                            auto sk = w.entity().child_of(cellRoot)
                                .is_a(heroPrefab)
                                .set<Component::Transform>({
                                    glm::vec3(baseX + 8.0f + s * 10.0f, 0.0f, baseZ + 14.0f),
                                    glm::angleAxis(static_cast<float>(coord.x + s), glm::vec3(0, 1, 0)),
                                    glm::vec3(1.1f)
                                })
                                .add<Component::TransformGpu>();
                            auto asmComp = Component::AnimationStateMachine::create(w, "HeroGraph");
                            asmComp.setState((s % 2 == 0) ? "Run" : "Idle");
                            sk.set<Component::AnimationStateMachine>(asmComp);
                        }
                    }
                },
                nullptr,
                hlod);
            cellEnt.child_of(st.levelScope.root());
        }
    }

    GetLoadingProgress().set(0.85f, "Uploading CLAS & PTLAS on Background Render Worker...");
}

struct StreamingShowcaseModule {
    explicit StreamingShowcaseModule(flecs::world& world) {
        using namespace Lynn;
        world.import<Module::FlyingCamera>();
        world.import<Module::WorldStreaming>();

        Assets::registerMeshPipe(world, "MeshPipe::Basic",  {.name = "MeshPipe::Basic",  .closestHitShader = "shader/mesh_basic.rchit.spv"});
        Assets::registerMeshPipe(world, "MeshPipe::Mirror", {.name = "MeshPipe::Mirror", .closestHitShader = "shader/mesh_mirror.rchit.spv"});
        Assets::registerSkeletonPipe(world, "SkeletonPipe::Simple", {.name = "SkeletonPipe::Simple", .closestHitShader = "shader/mesh_basic.rchit.spv"});
        Assets::registerShape<Shape::Cube>(world, "Mesh::Cube");
        Assets::registerShape<Shape::Sphere>(world, "Mesh::Sphere");
        Assets::loadSkeletonModel(world, "Hero", "asset/skeleton/Adventurer.gltf", "Skeleton::", "SkeletonPipe::Simple", 30.0f);
        AnimationGraphBuilder(world, "HeroGraph", "Hero")
            .clip("Idle", "Idle", true)
            .clip("Run",  "Run",  true)
            .start("Run")
            .build();

        // Persistent camera + sun (survives Tier 1 Level Switches!)
        world.entity("MainCamera")
            .set(Component::FlyingCamera{
                .position      = glm::vec3(0.0f, 18.0f, 38.0f),
                .angle         = Component::FlyingCamera::lookAt(glm::vec3(0.0f, 18.0f, 38.0f), glm::vec3(0.0f, 2.0f, 0.0f)),
                .speed         = 36.0f,
                .rotationSpeed = 0.004f,
                .fov           = glm::radians(68.0f),
                .nearClip      = 0.1f,
                .farClip       = 1000.0f
            })
            .set<Component::StreamingFocus>({.velocityLookaheadSec = 0.8f, .maxLookaheadDist = 48.0f})
            .add<Component::Transform>();

        world.entity("MainSun")
            .set<Component::Transform>({glm::vec3(60.0f, 120.0f, 80.0f), glm::quat(glm::vec3(-0.9f, 0.45f, 0.0f)), glm::vec3(1.0f)})
            .add<Component::TransformGpu>()
            .set(Component::Light{
                .type      = LightType::Directional,
                .color     = glm::vec3(1.0f, 0.96f, 0.90f),
                .intensity = 3.2f
            });

        world.component<ShowcaseState>();
        auto& st = world.ensure<ShowcaseState>();
        populateLevel(world, st, 1);

        // Interactive showcase controls
        world.system("StreamingShowcase::Controls")
            .kind(flecs::OnUpdate)
            .run([](flecs::iter& it) {
                while (it.next()) {}
                flecs::world w = it.world();
                const auto* input = w.try_get<Component::InputState>();
                if (!input) return;
                auto& st = w.ensure<ShowcaseState>();

                // [L] Tier 1 3D RT Level Switch
                if (input->wasKeyPressedThisFrame(KeyCode::keyL) && !st.transitionPending) {
                    st.transitionPending = true;
                    const int nextLvl = (st.currentLevel == 1) ? 2 : 1;
                    RequestLevelTransition(w, [nextLvl](flecs::world& gw) {
                        auto& state = gw.ensure<ShowcaseState>();
                        for (auto& e : state.burstEntities) { if (e.is_alive()) e.destruct(); }
                        state.burstEntities.clear();
                        state.levelScope.unload();
                        state.assetScope.unloadAll(gw);
                        gw.ensure<Core::WorldStreamingRegistry>().pruneDead(gw);
                        populateLevel(gw, state, nextLvl);
                        state.transitionPending = false;
                    }, {.autoSwitchToGame = true, .minDisplaySeconds = 0.6f});
                }

                // [H] Tier 3 O(1) Warm-Slot MeshHidden toggle on all StreamDemoPropTag entities
                if (input->wasKeyPressedThisFrame(KeyCode::keyH)) {
                    st.propsHidden = !st.propsHidden;
                    std::vector<flecs::entity_t> ids;
                    w.query_builder().with<StreamDemoPropTag>().build()
                        .each([&](flecs::entity e) { ids.push_back(e.id()); });
                    for (auto id : ids) {
                        flecs::entity e(w, id);
                        if (st.propsHidden) e.add<Component::MeshHidden>();
                        else e.remove<Component::MeshHidden>();
                    }
                    LYNN_LOGI("StreamingShowcase", "MeshHidden",
                        std::string(st.propsHidden ? "HIDDEN " : "SHOWN ") + std::to_string(ids.size()) + " warm-slot meshes!");
                }

                // [B] Tier 3 Frame-budgeted burst spawn of 2,000 meshes via StreamingBatchQueue
                if (input->wasKeyPressedThisFrame(KeyCode::keyB)) {
                    auto& bq = GetStreamingBatchQueue(w);
                    const flecs::entity cubeGeo   = w.lookup("Mesh::Cube");
                    const flecs::entity pipeBasic = w.lookup("MeshPipe::Basic");
                    for (int i = 0; i < 2000; ++i) {
                        bq.enqueue([i, cubeGeo, pipeBasic](flecs::world& gw) {
                            auto& state = gw.ensure<ShowcaseState>();
                            const float x = static_cast<float>((i % 50) - 25) * 1.4f;
                            const float z = static_cast<float>((i / 50) - 20) * 1.4f;
                            auto root = gw.entity()
                                .set<Component::Transform>({glm::vec3(x, 6.0f + (i % 7) * 0.6f, z), glm::quat(1,0,0,0), glm::vec3(0.45f)})
                                .add<Component::Static>()
                                .set<Component::SpatialPartitionHint>(Component::SpatialPartitionHint::fromCell(0, 0))
                                .add<Component::TransformGpu>();
                            gw.entity().child_of(root)
                                .set(Component::Mesh{.mesh = cubeGeo, .pipeline = pipeBasic})
                                .set(Component::Material{.albedo = glm::vec4(0.9f, 0.8f, 0.25f, 1.0f), .roughness = 0.25f});
                            state.burstEntities.push_back(root);
                        });
                    }
                    LYNN_LOGI("StreamingShowcase", "Burst", "Enqueued 2,000 meshes into frame-budgeted StreamingBatchQueue.");
                }

                // [T] Tier 5 Toggle Texture Mip Streaming VRAM budget (4 MB tight vs 512 MB generous)
                if (input->wasKeyPressedThisFrame(KeyCode::keyT)) {
                    st.tightTexBudget = !st.tightTexBudget;
                    const uint64_t bytes = st.tightTexBudget ? (4ull * 1024ull * 1024ull) : (512ull * 1024ull * 1024ull);
                    Assets::setStreamingVramBudgets(w, bytes);
                    for (auto te : st.streamedTextures) Assets::touchStreamedTexture(w, te, true);
                    LYNN_LOGI("StreamingShowcase", "Tier5TexBudget",
                        st.tightTexBudget ? "Squeezed texture budget -> 4 MB (LRU demotion active)" : "Expanded texture budget -> 512 MB");
                }
            });
    }
};

int main(int argc, char** argv) {
    uint64_t maxF = 0u;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--max-frames") maxF = std::strtoull(argv[i + 1], nullptr, 10);
    }

    Lynn::App("LynnEngine — 5-Tier AAA Ray-Traced Streaming Showcase", 1280, 720,
              Lynn::Core::RenderSceneConfig::OpenWorldPreset())
        .setLoadingSceneConfig(Lynn::Core::RenderSceneConfig::LoadingPreset())
        .importLoadingModule<LoadingScreenModule>()
        .importModule<StreamingShowcaseModule>()
        .maxFrames(maxF)
        .showFps(true)
        .run();
    return 0;
}
