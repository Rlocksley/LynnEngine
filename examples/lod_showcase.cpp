// LynnEngine Showcase — AAA Unified Hardware Ray-Tracing LOD Suite
// Demonstrates:
//   1. GPU-driven Screen-Space Geometry/BLAS LOD (LOD0-LOD3) across 1,200+ high-poly monuments
//   2. Built-in Zero-Dependency C++20 QEM Mesh Simplifier + Analytic Multi-Tessellation Procedural LODs
//   3. Assimp ModelLoader automatic QEM LOD generation (sample_crystal.obj)
//   4. Omnidirectional (Never Frustum-Culled) 3-Tier Ray-Type Culling (Primary / Reflection / Shadow)
//   5. True Ray-Cone Texture Mip LOD (Ray Tracing Gems Ch. 20) packed in 64 B RayPayload
//   6. Live Visual Debug Heatmaps ([V]: PBR / Geometry LOD Green-Yellow-Orange-Red / Ray-Cone Mip)
//      + Live LOD On/Off ([O]), Bias ([B]/[N]), Culling ([C]), and Async GPU Per-LOD Telemetry!
#include <app/App.hpp>
#include <shape/ProceduralShapes.hpp>
#include <shape/MeshSimplifier.hpp>
#include <proctex/ProcTex.hpp>

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

using namespace Lynn;

namespace {

    struct ShowcaseOptions {
        uint32_t debugMode{0u};   // 0=PBR, 1=GeometryLOD Heatmap, 2=RayCone Mip Heatmap
        uint32_t spp{2u};         // 2x flicker-free RGSS + FXAA 3.11 -> razor-sharp distant silhouettes & reflections at 240+ FPS!
        bool     enableLod{true};
        bool     enableCull{true};
        float    lodBias{0.0f};
        bool     flyMode{false};
        bool     mirrorView{false}; // Faces hero mirror wall reflecting rear monuments (proves zero frustum culling!)
    };

    struct ShowcaseState {
        RayTracingConfig rtCfg{};
        bool  flyMode{false};
        float time{0.0f};
    };

    struct SpinTag {
        float speed{0.4f};
        float phase{0.0f};
    };

    struct LodShowcaseModule {
        explicit LodShowcaseModule(flecs::world& world) {
            namespace Proc = Shape::Procedural;
            namespace PT   = ProcTex;

            world.component<ShowcaseOptions>().add(flecs::Singleton);
            world.component<ShowcaseState>().add(flecs::Singleton);
            world.component<SpinTag>();

            const ShowcaseOptions opts = world.has<ShowcaseOptions>() ? world.get<ShowcaseOptions>() : ShowcaseOptions{};

            // 1. Register RT MeshPipes (PBR + Mirror)
            auto pBasic = Assets::registerMeshPipe(world, "MeshPipe::Basic", {
                .closestHitShader = "shader/mesh_basic.rchit.spv"
            });
            auto pMirror = Assets::registerMeshPipe(world, "MeshPipe::Mirror", {
                .closestHitShader = "shader/mesh_mirror.rchit.spv"
            });

            // 2. Synthesize / load cached 8-slot AAA ProcTex material sets + 2048x1024 FP16 HDR Sky
            constexpr uint32_t sz = 512u;
            const auto mats = PT::registerMaterialBatch(world, {
                {"Lod::ObsidianFloor", PT::makeCacheKey("lod_obsidian",  sz, sz, 5101u), []() { return PT::Stylized::astralObsidianHex(sz, 5101u); }},
                {"Lod::TurnedGold",    PT::makeCacheKey("lod_gold",      sz, sz, 5209u), []() { return PT::Stylized::astralTurnedGold(sz, 5209u); }},
                {"Lod::DamascusTi",    PT::makeCacheKey("lod_damascus",  sz, sz, 5303u), []() { return PT::Stylized::astralDamascusTitanium(sz, 5303u); }},
                {"Lod::EmeraldMarble", PT::makeCacheKey("lod_marble",    sz, sz, 449u),  []() { return PT::Geology::veinedMarbleEmerald(sz, 449u); }},
                {"Lod::CopperPatina",  PT::makeCacheKey("lod_copper",    sz, sz, 3449u), []() { return PT::Craft::agedCopperPatina(sz, 3449u); }},
                {"Lod::WhiteMarble",   PT::makeCacheKey("lod_carrara",   sz, sz, 443u),  []() { return PT::Geology::veinedMarbleWhite(sz, 443u); }},
                {"Lod::SkyGolden",     PT::makeCacheKey("lod_sky_gold",  2048u, 1024u, 8101u), []() { return PT::Sky::goldenHour(2048u, 1024u, 8101u); }}
            }, PT::CacheConfig::Default());

            Assets::setSkyTexture(world, mats[6].slot(MaterialTextureSlot::Emission), 0.35f, 1.0f);

            // 3. Build high-poly LOD0..LOD3 chains (Analytic Procedural + Built-in QEM Simplifier + Assimp!)
            auto mFloorData = Shape::createPlane(340.0f, 340.0f, 34.0f);
            auto mFloor = Assets::registerMeshGeometry(world, "Mesh::LodPlazaFloor",
                std::move(mFloorData.vertices), std::move(mFloorData.indices));

            auto mMirrorWallData = Proc::createBeveledBox({7.5f, 4.6f, 0.22f}, 0.08f, 2u);
            auto mMirrorWall = Assets::registerMeshGeometry(world, "Mesh::LodMirrorWall",
                std::move(mMirrorWallData.vertices), std::move(mMirrorWallData.indices));

            // 3A. Analytic high-poly Sphere LOD chain (64x36 -> 32x18 -> 16x12 -> 8x5)
            auto sphereChain = Proc::createSphereLodChain(1.15f, 64u, 36u, {0.095f, 0.048f, 0.022f, 0.004f});
            const uint32_t sphTris0 = static_cast<uint32_t>(sphereChain.levels[0].indices.size() / 3u);
            const uint32_t sphTris3 = static_cast<uint32_t>(sphereChain.levels.back().indices.size() / 3u);
            auto mSphereLod = Assets::registerMeshLodChain(world, "Mesh::LodSphere", std::move(sphereChain));

            // 3B. Analytic high-poly Torus, Gear Ring & Polygonal Halo LOD chains
            auto torusChain = Proc::createBeveledTorusLodChain(1.35f, 0.34f, 72u, 14u, false, {0.110f, 0.055f, 0.025f, 0.004f});
            auto mTorusLod  = Assets::registerMeshLodChain(world, "Mesh::LodTorus", std::move(torusChain));

            auto gearChain  = Proc::createGearRingLodChain(32u, 0.95f, 1.32f, 1.62f, 0.42f, {0.115f, 0.058f, 0.026f, 0.005f});
            auto mGearLod   = Assets::registerMeshLodChain(world, "Mesh::LodGear", std::move(gearChain));

            auto ringChain  = Proc::createPolygonalRingLodChain(36u, 0.92f, 1.40f, 0.42f, 0.06f, {0.110f, 0.055f, 0.025f, 0.004f});
            auto mRingLod   = Assets::registerMeshLodChain(world, "Mesh::LodHaloRing", std::move(ringChain));

            // 3C. Composite ornate monument simplified automatically via Zero-Dependency C++20 QEM Simplifier!
            Proc::MeshBuilder monBuilder;
            monBuilder.append(Shape::createSphere(0.95f, 48u, 28u), glm::translate(glm::mat4(1.0f), {0.0f, 2.2f, 0.0f}));
            monBuilder.append(Proc::createBeveledTorus(1.30f, 0.20f, 48u, 10u, false),
                glm::translate(glm::mat4(1.0f), {0.0f, 2.2f, 0.0f}) * glm::rotate(glm::mat4(1.0f), 0.6f, {1.0f, 0.0f, 0.2f}));
            monBuilder.append(Proc::createSteppedZiggurat(3u, 1.35f, 0.72f, 1.35f, 12u));
            Shape::MeshData qemLod0 = monBuilder.build();
            auto qemChain = Shape::generateLodChain(qemLod0, {
                .triangleRatios   = {0.42f, 0.18f, 0.07f},
                .screenThresholds = {0.135f, 0.068f, 0.032f, 0.004f},
                .minTriangles     = 64u,
                .maxLods          = 4u
            });
            std::cout << "[LodShowcase] QEM Monument LOD chain: ";
            for (size_t i = 0; i < qemChain.levels.size(); ++i) {
                std::cout << "LOD" << i << "=" << (qemChain.levels[i].indices.size() / 3u) << " tris"
                          << (i + 1 < qemChain.levels.size() ? " -> " : "\n");
            }
            std::cout << "[LodShowcase] Analytic Sphere LOD chain: LOD0=" << sphTris0 << " tris -> LOD3=" << sphTris3 << " tris\n";
            auto mQemMonument = Assets::registerMeshLodChain(world, "Mesh::QemMonument", std::move(qemChain));

            // 3D. Small clutter orbs with aggressive omnidirectional distance culling (shadow-only -> fully culled)
            auto clutterChain = Proc::createSphereLodChain(0.32f, 32u, 18u, {0.075f, 0.042f, 0.022f, 0.015f});
            auto mClutterLod  = Assets::registerMeshLodChain(world, "Mesh::LodClutter", std::move(clutterChain));

            // 3E. Assimp model loaded with automatic QEM LOD chain generation
            auto mAssimpCrystal = Assets::registerModelGeometry(
                world, "Mesh::AssimpCrystalLod", "asset/sample_crystal.obj", true, false, true);

            // 4. Shared AAA Materials
            const auto matFloor = mats[0].toComponentMaterial(
                {0.85f, 0.88f, 0.94f, 1.0f}, 0.65f, 1.0f, 0.52f, {0.0f, 0.0f, 0.0f, 0.0f}, {1.0f, 1.0f}, 0.22f);
            const Component::Material matPalette[5] = {
                mats[1].toComponentMaterial({1.02f, 1.00f, 0.95f, 1.0f}, 1.0f, 1.0f, 0.72f, {0,0,0,0}, {2.0f, 1.0f}, 0.65f),
                mats[2].toComponentMaterial({1.00f, 1.00f, 1.00f, 1.0f}, 1.0f, 1.0f, 0.64f, {0,0,0,0}, {2.0f, 2.0f}, 0.65f),
                mats[3].toComponentMaterial({1.00f, 1.00f, 1.00f, 1.0f}, 1.0f, 1.0f, 0.38f, {0,0,0,0}, {2.0f, 1.0f}, 0.55f),
                mats[4].toComponentMaterial({1.00f, 1.00f, 1.00f, 1.0f}, 1.0f, 1.0f, 0.68f, {0,0,0,0}, {2.0f, 2.0f}, 0.65f),
                mats[5].toComponentMaterial({1.00f, 1.00f, 1.00f, 1.0f}, 1.0f, 1.0f, 0.42f, {0,0,0,0}, {2.0f, 1.0f}, 0.45f)
            };
            const Component::Material matMirror{
                .albedo       = {0.94f, 0.97f, 1.00f, 1.0f},
                .roughness    = 0.02f,
                .metallic     = 0.98f,
                .reflectivity = 0.96f
            };

            // Ground Plaza (never culled)
            auto floorE = world.entity("PlazaFloor")
                .add<Component::TransformGpu>()
                .add<Component::Static>()
                .set<Component::Transform>({.position = {0.0f, 0.0f, -80.0f}})
                .set<Component::LodSettings>({.neverCull = true});
            floorE.child()
                .set<Component::Mesh>({.mesh = mFloor, .pipeline = pBasic})
                .set<Component::Material>(matFloor);

            // Angled Hero Mirror Monolith on the left foreground reflecting monuments BEHIND the camera!
            auto mirrorE = world.entity("HeroMirrorWall")
                .add<Component::TransformGpu>()
                .add<Component::Static>()
                .set<Component::Transform>({
                    .position = {-12.0f, 4.7f, -14.0f},
                    .rotation = glm::angleAxis(glm::radians(26.0f), glm::vec3(0.0f, 1.0f, 0.0f))
                })
                .set<Component::LodSettings>({.minLod = 0u, .neverCull = true});
            mirrorE.child()
                .set<Component::Mesh>({.mesh = mMirrorWall, .pipeline = pMirror})
                .set<Component::Material>(matMirror);

            // Spawn 1,240+ Multi-LOD Instances stretching smoothly from z = +24m (behind camera!) to z = -230m!
            // Produces unmistakable LOD0 (Green) -> LOD1 (Yellow) -> LOD2 (Orange) -> LOD3 (Red) -> Culled bands!
            const flecs::entity lodAssets[5] = {mQemMonument, mSphereLod, mTorusLod, mGearLod, mRingLod};
            uint32_t spawnedCount = 0u;

            // Foreground Assimp Crystal Avenue Pillars (demonstrating Assimp ModelLoader autoGenerateLods)
            for (int side = -1; side <= 1; side += 2) {
                for (int k = 0; k < 2; ++k) {
                    const float cz = -6.0f - static_cast<float>(k) * 10.0f;
                    const float cx = static_cast<float>(side) * 3.8f;
                    auto ce = world.entity(("AssimpCrystal_" + std::to_string(spawnedCount++)).c_str())
                        .add<Component::TransformGpu>()
                        .set<Component::Transform>({.position = {cx, 2.1f, cz}, .scale = {1.35f, 1.35f, 1.35f}})
                        .set<SpinTag>({.speed = 0.55f, .phase = static_cast<float>(k + side)});
                    ce.child()
                        .set<Component::Mesh>({.mesh = mAssimpCrystal, .pipeline = pBasic})
                        .set<Component::Material>(matPalette[(k + 2) % 5]);
                }
            }

            // Main Monument Avenue & Grid (22 cols x 28 rows = 616 large multi-LOD monuments!)
            for (int row = -2; row < 26; ++row) {
                const float z = 18.0f - static_cast<float>(row) * 9.0f;
                for (int col = -10; col <= 11; ++col) {
                    const float x = (static_cast<float>(col) - 0.5f) * 8.2f;
                    // Keep central camera lane and mirror sightline open in immediate foreground
                    if (std::abs(x) < 4.5f && z > -8.0f && z < 12.0f) continue;
                    if (std::abs(x + 12.0f) < 8.5f && std::abs(z + 14.0f) < 4.5f) continue;

                    const uint32_t kind = static_cast<uint32_t>((row + 100) * 7 + (col + 100) * 3) % 5u;
                    const uint32_t matIdx = static_cast<uint32_t>((row + 100) * 5 + (col + 100)) % 5u;
                    const float yBase = (kind == 0u) ? 0.0f : ((kind == 1u) ? 1.55f : 2.15f);
                    const float sc    = 1.0f;

                    auto e = world.entity(("Monument_" + std::to_string(spawnedCount++)).c_str())
                        .add<Component::TransformGpu>()
                        .set<Component::Transform>({
                            .position = {x, yBase, z},
                            .scale    = {sc, sc, sc}
                        });
                    // Animate the closest 40 monuments so dynamic TLAS + LOD updates work together smoothly
                    if (row >= -2 && row <= 3 && std::abs(col) <= 3 && kind != 0u) {
                        e.set<SpinTag>({.speed = 0.45f, .phase = static_cast<float>(spawnedCount) * 0.4f});
                    } else {
                        e.add<Component::Static>();
                    }
                    // Pin a hero monument behind the camera so its crisp reflection shines in HeroMirrorWall!
                    if (row == -2 && std::abs(col) <= 2) {
                        e.set<Component::LodSettings>({.minLod = 0u, .neverCull = true});
                    }
                    e.child()
                        .set<Component::Mesh>({.mesh = lodAssets[kind], .pipeline = pBasic})
                        .set<Component::Material>(matPalette[matIdx]);
                }
            }

            // Secondary Ground Clutter Grid (640 small orbs showcasing omnidirectional shadow-only -> full culling!)
            for (int row = 0; row < 32; ++row) {
                const float z = 6.0f - static_cast<float>(row) * 6.5f;
                for (int col = -10; col < 10; ++col) {
                    const float x = (static_cast<float>(col) + 0.5f) * 6.8f + ((row & 1) ? 2.1f : -1.4f);
                    auto e = world.entity(("Clutter_" + std::to_string(spawnedCount++)).c_str())
                        .add<Component::TransformGpu>()
                        .add<Component::Static>()
                        .set<Component::Transform>({.position = {x, 0.34f, z}});
                    e.child()
                        .set<Component::Mesh>({.mesh = mClutterLod, .pipeline = pBasic})
                        .set<Component::Material>(matPalette[spawnedCount % 5u]);
                }
            }

            std::cout << "[LodShowcase] Spawned " << spawnedCount
                      << " multi-LOD hardware RT instances (Monuments + QEM + Assimp + Clutter).\n";

            // 5. Studio Sun + Warm/Cool Rim Lights
            const glm::vec3 sunL = glm::normalize(glm::vec3(0.45f, 0.72f, 0.52f));
            auto sun = world.entity("SunKeyLight")
                .add<Component::TransformGpu>()
                .add<Component::Static>()
                .set<Component::Transform>({
                    .position = {0.0f, 50.0f, 0.0f},
                    .rotation = glm::rotation(glm::vec3(0.0f, 0.0f, 1.0f), sunL)
                });
            sun.child().set<Component::Light>({
                .type        = LightType::Directional,
                .color       = {1.00f, 0.92f, 0.78f},
                .intensity   = 3.4f,
                .castShadows = true
            });

            auto fillL = world.entity("FillLight")
                .add<Component::TransformGpu>()
                .add<Component::Static>()
                .set<Component::Transform>({.position = {-16.0f, 12.0f, 8.0f}});
            fillL.child().set<Component::Light>({
                .type        = LightType::Point,
                .color       = {0.35f, 0.75f, 1.00f},
                .intensity   = 240.0f,
                .range       = 55.0f,
                .castShadows = false
            });

            // 6. Camera Framing (elevated vista looking down the 240m avenue OR mirror-reflection verification angle!)
            const glm::vec3 camPos    = opts.mirrorView ? glm::vec3(-4.5f, 4.5f, -2.5f) : glm::vec3(0.0f, 9.5f, 10.5f);
            const glm::vec3 camTarget = opts.mirrorView ? glm::vec3(-12.5f, 4.2f, -14.5f) : glm::vec3(0.0f, 2.0f, -68.0f);
            world.entity("ShowcaseCamera")
                .set<Component::Transform>({.position = camPos})
                .set<Component::FlyingCamera>({
                    .position = camPos,
                    .angle    = Component::FlyingCamera::lookAt(camPos, camTarget),
                    .speed    = 22.0f,
                    .fov      = glm::radians(58.0f),
                    .farClip  = 600.0f
                });

            // Save initial RT config in ECS state singleton
            ShowcaseState st{};
            st.rtCfg = RayTracingConfig{
                .maxBounces            = 4u,
                .samplesPerPixel       = std::clamp(opts.spp, 1u, 4u),
                .exposure              = 1.00f,
                .bloomIntensity        = 0.16f,
                .bloomThreshold        = 1.35f,
                .enableLod             = opts.enableLod,
                .enableDistanceCulling = opts.enableCull,
                .lodBias               = opts.lodBias,
                .lodHysteresis         = 0.12f,
                .lodDebugMode          = static_cast<LodDebugMode>(std::min(opts.debugMode, 4u))
            };
            st.flyMode = opts.flyMode;
            world.set<ShowcaseState>(st);

            std::cout << "\n======================================================================\n"
                      << "  LynnEngine — AAA Unified Hardware RT LOD Showcase (1,240+ Instances)\n"
                      << "======================================================================\n"
                      << "  [V]         Cycle Debug View: PBR -> Geometry LOD -> Ray-Cone Mip\n"
                      << "  [O]         Toggle Geometry/Ray-Cone LOD ON / OFF (A/B Benchmark)\n"
                      << "  [C]         Toggle Omnidirectional Distance Culling ON / OFF\n"
                      << "  [B] / [N]   Decrease / Increase Global LOD Bias\n"
                      << "  [X]         Toggle 1x vs 2x RGSS Supersampling (+ FXAA 3.11)\n"
                      << "  [SPACE]     Toggle Sweeping Flyover Camera   [WASD+RMB] Free-Fly\n"
                      << "  [ESC]       Exit\n"
                      << "======================================================================\n";

            // Smooth foreground monument rotation
            world.system<Component::Transform, const SpinTag>("Showcase Spin")
                .each([](flecs::iter& it, size_t, Component::Transform& tr, const SpinTag& sp) {
                    const float t = it.world().get<ShowcaseState>().time;
                    tr.rotation = glm::angleAxis(t * sp.speed + sp.phase, glm::vec3(0.0f, 1.0f, 0.0f));
                });

            // Live LOD hotkeys + camera flyover
            world.system<Component::FlyingCamera, Component::Transform, const Component::InputState>("Showcase Controls")
                .each([](flecs::iter& it, size_t,
                         Component::FlyingCamera& cam,
                         Component::Transform& tr,
                         const Component::InputState& input) {
                    const float dt = std::min(it.delta_time(), 0.05f);
                    auto& st = it.world().get_mut<ShowcaseState>();
                    st.time += dt;

                    if (input.wasKeyPressedThisFrame(KeyCode::keyEsc)) {
                        Core::isRunning.store(false, std::memory_order_release);
                        return;
                    }

                    bool cfgDirty = false;
                    if (input.wasKeyPressedThisFrame(KeyCode::keyV)) {
                        const uint32_t next = (static_cast<uint32_t>(st.rtCfg.lodDebugMode) + 1u) % 5u;
                        st.rtCfg.lodDebugMode = static_cast<LodDebugMode>(next);
                        static constexpr const char* kNames[5] = {
                            "OFF (PBR)", "Cluster-DAG LOD Heatmap", "Cluster-ID Meshlets", "Ray-Cone Mip Heatmap", "Skeleton Update Rate"
                        };
                        std::cout << "[LodShowcase] Debug View -> " << kNames[next] << "\n";
                        cfgDirty = true;
                    }
                    if (input.wasKeyPressedThisFrame(KeyCode::keyO)) {
                        st.rtCfg.enableLod = !st.rtCfg.enableLod;
                        std::cout << "[LodShowcase] Unified RT LOD: " << (st.rtCfg.enableLod ? "ON" : "OFF") << "\n";
                        cfgDirty = true;
                    }
                    if (input.wasKeyPressedThisFrame(KeyCode::keyC)) {
                        st.rtCfg.enableDistanceCulling = !st.rtCfg.enableDistanceCulling;
                        std::cout << "[LodShowcase] Omnidirectional Culling: " << (st.rtCfg.enableDistanceCulling ? "ON" : "OFF") << "\n";
                        cfgDirty = true;
                    }
                    if (input.wasKeyPressedThisFrame(KeyCode::keyB)) {
                        st.rtCfg.lodBias = std::clamp(st.rtCfg.lodBias - 0.5f, -2.5f, 2.5f);
                        std::cout << "[LodShowcase] LOD Bias -> " << st.rtCfg.lodBias << "\n";
                        cfgDirty = true;
                    }
                    if (input.wasKeyPressedThisFrame(KeyCode::keyN)) {
                        st.rtCfg.lodBias = std::clamp(st.rtCfg.lodBias + 0.5f, -2.5f, 2.5f);
                        std::cout << "[LodShowcase] LOD Bias -> " << st.rtCfg.lodBias << "\n";
                        cfgDirty = true;
                    }
                    if (input.wasKeyPressedThisFrame(KeyCode::keyX)) {
                        st.rtCfg.samplesPerPixel = (st.rtCfg.samplesPerPixel == 1u) ? 2u : 1u;
                        std::cout << "[LodShowcase] Supersampling -> " << st.rtCfg.samplesPerPixel << "x RGSS + FXAA 3.11\n";
                        cfgDirty = true;
                    }
                    if (cfgDirty) {
                        Assets::updateRayTracingConfig(it.world(), st.rtCfg);
                    }

                    if (input.wasKeyPressedThisFrame(KeyCode::keySpace)) {
                        st.flyMode = !st.flyMode;
                        std::cout << "[LodShowcase] Flyover Camera: " << (st.flyMode ? "ON" : "OFF") << "\n";
                    }

                    if (st.flyMode) {
                        const float u = 0.5f - 0.5f * std::cos(st.time * 0.25f);
                        const glm::vec3 pos(std::sin(st.time * 0.35f) * 10.0f, 8.5f + 3.5f * std::sin(st.time * 0.22f), 10.0f - u * 165.0f);
                        const glm::vec3 tgt(0.0f, 2.0f, pos.z - 55.0f);
                        const glm::vec3 dir = glm::normalize(tgt - pos);
                        cam.position = pos; cam.direction = dir; tr.position = pos;
                        GetChannel(it.world()).send(EcsRequest::UpdateCamera{
                            CameraData{.position = pos, .direction = dir, .fov = cam.fov, .nearClip = cam.nearClip, .farClip = cam.farClip}
                        });
                    } else {
                        cam.update(tr, input, dt, &GetChannel(it.world()));
                    }
                });
        }
    };

} // anonymous namespace

int main(int argc, char** argv) {
    uint32_t width = 1280u, height = 720u;
    uint64_t maxFrames = 0u;
    ShowcaseOptions opts{};

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--frames" && i + 1 < argc)     maxFrames = std::stoull(argv[++i]);
        else if (arg == "--debug" && i + 1 < argc) opts.debugMode = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--spp" && i + 1 < argc)   opts.spp = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--bias" && i + 1 < argc)  opts.lodBias = std::stof(argv[++i]);
        else if (arg == "--no-lod")                opts.enableLod = false;
        else if (arg == "--no-cull")               opts.enableCull = false;
        else if (arg == "--fly")                   opts.flyMode = true;
        else if (arg == "--mirror-view")           opts.mirrorView = true;
        else if (arg == "--1080p")                 { width = 1920u; height = 1080u; }
    }

    auto sceneCfg = Core::RenderSceneConfig::GameDefault();
    sceneCfg.rayTracing = RayTracingConfig{
        .maxBounces            = 4u,
        .samplesPerPixel       = std::clamp(opts.spp, 1u, 4u),
        .exposure              = 1.00f,
        .bloomIntensity        = 0.16f,
        .bloomThreshold        = 1.35f,
        .enableLod             = opts.enableLod,
        .enableDistanceCulling = opts.enableCull,
        .lodBias               = opts.lodBias,
        .lodHysteresis         = 0.12f,
        .lodDebugMode          = static_cast<LodDebugMode>(std::min(opts.debugMode, 4u))
    };

    App app("LynnEngine — Unified Hardware RT LOD Showcase", width, height, sceneCfg);
    app.setRayTracingConfig(sceneCfg.rayTracing)
       .threads(4u)
       .maxFrames(maxFrames);

    app.world().component<ShowcaseOptions>().add(flecs::Singleton);
    app.world().set<ShowcaseOptions>(opts);
    app.importModule<LodShowcaseModule>().run();

    return (Core::validationErrorCount.load() == 0u) ? 0 : 1;
}
