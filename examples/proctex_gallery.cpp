// LynnEngine Showcase — ProcTex 8-Domain AAA Material Gallery
// Showcases ALL 8 ProcTex domains (Terrain, Botanical, Geology, Sky, City, Craft, Geometry, Stylized)
// on curved beveled spheres, monolith plinths, and alpha-cutout foliage/mandala cards under hardware RT,
// exercising all 8 AAA texture slots (Albedo, Normal, ORM, Specular, Anisotropy, Clearcoat/SSS, HDR Emission, Detail)!
#include <app/App.hpp>
#include <shape/ProceduralShapes.hpp>
#include <proctex/ProcTex.hpp>

#include <iostream>
#include <string>
#include <vector>

using namespace Lynn;

namespace {

    struct GalleryOptions {
        uint32_t texSize{512u};
        uint32_t initialSky{1u}; // 1=GoldenHour, 2=AlpineDusk, 3=AstralEclipse, 4=DefaultAnalytical
        uint32_t camPreset{0u};  // 0=Panorama, 1=Metals+Mandala Closeup, 2=Nature+City Closeup
        bool     orbitCamera{false};
    };

    struct GalleryState {
        std::array<flecs::entity, 3> skyTextures{};
        uint32_t activeSky{1u};
        bool     orbitCamera{false};
        float    time{0.0f};
    };

    struct TurntableTag {
        float speed{0.35f};
        float phase{0.0f};
    };

    struct ProcTexGalleryModule {
        explicit ProcTexGalleryModule(flecs::world& world) {
            namespace Proc = Shape::Procedural;
            namespace PT   = ProcTex;

            world.component<GalleryOptions>().add(flecs::Singleton);
            world.component<GalleryState>().add(flecs::Singleton);
            world.component<TurntableTag>();

            const GalleryOptions opts = world.has<GalleryOptions>() ? world.get<GalleryOptions>() : GalleryOptions{};
            const uint32_t sz = std::clamp(opts.texSize, 256u, 1024u);

            // Register standard PBR + AlphaCutout RT MeshPipes
            auto pBasic = Assets::registerMeshPipe(world, "MeshPipe::Basic", {
                .closestHitShader = "shader/mesh_basic.rchit.spv"
            });
            auto pCutout = Assets::registerMeshPipe(world, "MeshPipe::AlphaCutout", {
                .closestHitShader = "shader/mesh_basic.rchit.spv",
                .anyHitShader     = "shader/mesh_alpha.rahit.spv",
                .opaque           = false,
                .twoSided         = true
            });

            // Procedural display geometry
            auto mFloorData = Proc::createOctagonalPlate(22.0f, 0.6f, 0.12f);
            auto mFloor  = Assets::registerMeshGeometry(world, "Mesh::GalleryFloor",
                std::move(mFloorData.vertices), std::move(mFloorData.indices));
            auto mSphereData = Shape::createSphere(1.05f, 48u, 28u);
            auto mSphere = Assets::registerMeshGeometry(world, "Mesh::GallerySphere",
                std::move(mSphereData.vertices), std::move(mSphereData.indices));
            auto mPlinthData = Proc::createBeveledBox({1.15f, 0.45f, 1.15f}, 0.08f, 2u);
            auto mPlinth = Assets::registerMeshGeometry(world, "Mesh::GalleryPlinth",
                std::move(mPlinthData.vertices), std::move(mPlinthData.indices));
            // Clean 4-vertex double-sided alpha-cutout card (exact [0,1] UVs, zero side-wall artifacts!)
            Shape::MeshData mCardData{};
            mCardData.vertices = {
                {{-1.18f, -1.18f, 0.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}, {1,1,1,1}, {0.0f, 1.0f}},
                {{ 1.18f, -1.18f, 0.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}, {1,1,1,1}, {1.0f, 1.0f}},
                {{ 1.18f,  1.18f, 0.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}, {1,1,1,1}, {1.0f, 0.0f}},
                {{-1.18f,  1.18f, 0.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}, {1,1,1,1}, {0.0f, 0.0f}}
            };
            mCardData.indices = {0u, 1u, 2u, 0u, 2u, 3u};
            auto mCard = Assets::registerMeshGeometry(world, "Mesh::GalleryCard",
                std::move(mCardData.vertices), std::move(mCardData.indices));

            // Parallel synthesis + parameter-hashed cache for ALL 8 domains (16 material sets + 3 FP16 HDR Sky Domes!)
            std::cout << "[ProcTexGallery] Synthesizing / loading 16 AAA 8-slot material sets + 3 FP16 HDR skies (" << sz << "px)...\n";
            const auto sets = PT::registerMaterialBatch(world, {
                // 0..7: Front Hero Row (one showcase material per domain)
                {"Gal::WetMud",         PT::makeCacheKey("gal_wet_mud",        sz, sz, 331u),  [sz]() { return PT::Terrain::wetMudPuddles(sz, 331u); }},
                {"Gal::OakBark",        PT::makeCacheKey("gal_oak_bark",       sz, sz, 613u),  [sz]() { return PT::Botanical::oakBark(sz, 613u); }},
                {"Gal::EmeraldMarble",  PT::makeCacheKey("gal_em_marble",      sz, sz, 449u),  [sz]() { return PT::Geology::veinedMarbleEmerald(sz, 449u); }},
                {"Gal::WetAsphalt",     PT::makeCacheKey("gal_wet_asphalt",    sz, sz, 2101u), [sz]() { return PT::City::wetRainAsphalt(sz, 2101u); }},
                {"Gal::TurnedGold",     PT::makeCacheKey("gal_turned_gold",    sz, sz, 3407u), [sz]() { return PT::Craft::turnedGold(sz, 3407u); }},
                {"Gal::CarbonFiber",    PT::makeCacheKey("gal_carbon_fiber",   sz, sz, 3313u), [sz]() { return PT::Craft::carbonFiberTwill(sz, 3313u); }},
                {"Gal::SacredMandala",  PT::makeCacheKey("gal_sacred_mandala", sz, sz, 4201u), [sz]() { return PT::Geometry::generateSacredMandala(sz, {.includeFrame = false, .seed = 4201u}); }},
                {"Gal::AstralObsidian", PT::makeCacheKey("gal_astral_obs",     sz, sz, 5101u), [sz]() { return PT::Stylized::astralObsidianHex(sz, 5101u); }},

                // 8..15: Rear Elevated Row (diverse second showcase per domain)
                {"Gal::MeadowTurf",     PT::makeCacheKey("gal_meadow_turf",    sz, sz, 101u),  [sz]() { return PT::Terrain::meadowTurf(sz, 101u); }},
                {"Gal::MapleAutumn",    PT::makeCacheKey("gal_maple_autumn",   sz, sz, 617u),  [sz]() { return PT::Botanical::mapleAutumn(sz, 617u); }},
                {"Gal::Sandstone",      PT::makeCacheKey("gal_sandstone",      sz, sz, 421u),  [sz]() { return PT::Geology::stratifiedSandstone(sz, 421u); }},
                {"Gal::SkyscraperGlass",PT::makeCacheKey("gal_skyscraper",     sz, sz, 2311u), [sz]() { return PT::City::skyscraperGlass(sz, 2311u); }},
                {"Gal::DamascusSteel",  PT::makeCacheKey("gal_damascus",       sz, sz, 3433u), [sz]() { return PT::Craft::damascusSteel(sz, 3433u); }},
                {"Gal::CopperPatina",   PT::makeCacheKey("gal_copper",         sz, sz, 3449u), [sz]() { return PT::Craft::agedCopperPatina(sz, 3449u); }},
                {"Gal::IslamicStar",    PT::makeCacheKey("gal_islamic_star",   sz, sz, 4127u), [sz]() { return PT::Geometry::islamicStarTile(sz, 4127u); }},
                {"Gal::CyberNeonGrid",  PT::makeCacheKey("gal_cyber_neon",     sz, sz, 5609u), [sz]() { return PT::Stylized::cyberNeonGrid(sz, 5609u); }},

                // 16: Gallery floor architectural concrete
                {"Gal::ConcreteFloor",  PT::makeCacheKey("gal_concrete",       sz, sz, 2207u), [sz]() { return PT::City::formworkConcrete(sz, 2207u); }},

                // 17..19: Crisp 2048x1024 FP16 HDR Equirectangular Sky Domes
                {"Gal::SkyGoldenHour",  PT::makeCacheKey("gal_sky_golden", 2048u, 1024u, 8101u), []() { return PT::Sky::goldenHour(2048u, 1024u, 8101u); }},
                {"Gal::SkyAlpineDusk",  PT::makeCacheKey("gal_sky_dusk",   2048u, 1024u, 8117u), []() { return PT::Sky::alpineDusk(2048u, 1024u, 8117u); }},
                {"Gal::SkyAstralHdr",   PT::makeCacheKey("gal_sky_astral", 2048u, 1024u, 9137u), []() { return PT::Sky::astralEclipseHdr(2048u, 1024u, 9137u); }}
            }, PT::CacheConfig::Default());

            // Bind initial FP16 HDR Sky Dome
            GalleryState st{};
            st.skyTextures = {
                sets[17].slot(MaterialTextureSlot::Emission),
                sets[18].slot(MaterialTextureSlot::Emission),
                sets[19].slot(MaterialTextureSlot::Emission)
            };
            st.activeSky   = std::clamp(opts.initialSky, 1u, 4u);
            st.orbitCamera = opts.orbitCamera;
            world.set<GalleryState>(st);

            if (st.activeSky >= 1u && st.activeSky <= 3u) {
                Assets::setSkyTexture(world, st.skyTextures[st.activeSky - 1u], 0.0f, 1.0f);
            }

            // Camera framing (0=Panorama, 1=Close-up Metals/Carbon/Mandala/Obsidian, 2=Close-up Mud/Bark/Marble/Asphalt/Maple)
            glm::vec3 camPos(0.0f, 5.4f, 13.8f);
            glm::vec3 camTarget(0.0f, 2.3f, -3.6f);
            float camFovDeg = 56.0f;
            if (opts.camPreset == 1u) {
                camPos    = {4.6f, 2.75f, 4.4f};
                camTarget = {4.8f, 2.35f, -2.6f};
                camFovDeg = 46.0f;
            } else if (opts.camPreset == 2u) {
                camPos    = {-5.2f, 2.85f, 4.6f};
                camTarget = {-5.4f, 2.35f, -2.6f};
                camFovDeg = 46.0f;
            }
            world.entity("GalleryCamera")
                .set<Component::Transform>({.position = camPos})
                .set<Component::FlyingCamera>({
                    .position = camPos,
                    .angle    = Component::FlyingCamera::lookAt(camPos, camTarget),
                    .speed    = 10.0f,
                    .fov      = glm::radians(camFovDeg)
                });

            // Gallery Floor (architectural cast concrete)
            auto floorMat = sets[16].toComponentMaterial({0.85f, 0.87f, 0.90f, 1.0f}, 0.72f, 1.0f, 0.16f, {0,0,0,1}, {4.0f, 4.0f}, 0.85f);
            floorMat.clearcoat = 0.25f;
            floorMat.clearcoatRoughness = 0.12f;
            auto floor = world.entity("GalleryFloor")
                .add<Component::TransformGpu>()
                .add<Component::Static>()
                .set<Component::Transform>({.position = {0.0f, 0.0f, -3.0f}});
            floor.child()
                .set<Component::Mesh>({.mesh = mFloor, .pipeline = pBasic})
                .set<Component::Material>(floorMat);

            // Spawn 16 Material Showcase Pedestals (2 rows x 8 columns)
            const Component::Material plinthMat = sets[16].toComponentMaterial({0.25f, 0.27f, 0.30f, 1.0f}, 0.45f, 0.2f, 0.12f);

            for (int row = 0; row < 2; ++row) {
                for (int col = 0; col < 8; ++col) {
                    const int idx = row * 8 + col;
                    const float x = (static_cast<float>(col) - 3.5f) * 3.15f;
                    const float z = (row == 0) ? -1.4f : -6.2f;
                    const float plinthTopY = (row == 0) ? 0.90f : 2.35f;

                    // Plinth base
                    auto plinth = world.entity(("Plinth_" + std::to_string(idx)).c_str())
                        .add<Component::TransformGpu>()
                        .add<Component::Static>()
                        .set<Component::Transform>({
                            .position = {x, plinthTopY * 0.5f, z},
                            .scale    = {1.0f, plinthTopY / 0.90f, 1.0f}
                        });
                    plinth.child()
                        .set<Component::Mesh>({.mesh = mPlinth, .pipeline = pBasic})
                        .set<Component::Material>(plinthMat);

                    // Specimen (alpha-cutout cards for Mandala & Autumn Maple; turntable spheres for all others!)
                    const bool isCard = (idx == 6 || idx == 9);
                    auto specMat = sets[idx].toComponentMaterial(
                        {1.0f, 1.0f, 1.0f, 1.0f},
                        1.0f, 1.0f,
                        (idx == 4 || idx == 5 || idx == 7 || idx == 11 || idx == 12 || idx == 14) ? 0.45f : 0.12f,
                        {1.0f, 1.0f, 1.0f, 1.0f},
                        isCard ? glm::vec2(1.0f, 1.0f) : glm::vec2(2.0f, 1.0f),
                        1.0f);

                    auto spec = world.entity(("Specimen_" + std::to_string(idx)).c_str())
                        .add<Component::TransformGpu>()
                        .set<Component::Transform>({
                            .position = {x, plinthTopY + 1.28f, z}
                        })
                        .set<TurntableTag>({.speed = isCard ? -0.35f : 0.45f, .phase = isCard ? 0.0f : static_cast<float>(idx) * 0.5f});

                    spec.child()
                        .set<Component::Mesh>({
                            .mesh        = isCard ? mCard : mSphere,
                            .pipeline    = isCard ? pCutout : pBasic,
                            .castShadows = true,
                            .alphaTested = isCard,
                            .twoSided    = isCard
                        })
                        .set<Component::Material>(specMat);
                }
            }

            // Studio 3-Point Hardware Ray-Traced Lighting Rig
            const glm::vec3 keyL = glm::normalize(glm::vec3(0.48f, 0.72f, 0.50f));
            auto keyLight = world.entity("StudioKeyLight")
                .add<Component::TransformGpu>()
                .add<Component::Static>()
                .set<Component::Transform>({
                    .position = {0.0f, 20.0f, 0.0f},
                    .rotation = glm::rotation(glm::vec3(0.0f, 0.0f, 1.0f), keyL)
                });
            keyLight.child().set<Component::Light>({
                .type        = LightType::Directional,
                .color       = {1.00f, 0.94f, 0.84f},
                .intensity   = 3.6f,
                .castShadows = true
            });

            auto rimLightA = world.entity("RimLightCyan")
                .add<Component::TransformGpu>()
                .add<Component::Static>()
                .set<Component::Transform>({.position = {-12.0f, 7.0f, -10.0f}});
            rimLightA.child().set<Component::Light>({
                .type        = LightType::Point,
                .color       = {0.42f, 0.78f, 1.00f},
                .intensity   = 180.0f,
                .range       = 40.0f,
                .castShadows = false
            });

            auto rimLightB = world.entity("RimLightWarm")
                .add<Component::TransformGpu>()
                .add<Component::Static>()
                .set<Component::Transform>({.position = {12.0f, 6.5f, 6.0f}});
            rimLightB.child().set<Component::Light>({
                .type        = LightType::Point,
                .color       = {1.00f, 0.74f, 0.42f},
                .intensity   = 160.0f,
                .range       = 38.0f,
                .castShadows = false
            });

            std::cout << "\n======================================================================\n"
                      << "  LynnEngine — ProcTex 8-Domain AAA Material Gallery\n"
                      << "======================================================================\n"
                      << "  [1] Golden Hour HDR Sky   [2] Alpine Dusk HDR Sky\n"
                      << "  [3] Astral Eclipse HDR    [4] Default Analytical Sky\n"
                      << "  [SPACE] Toggle Turntable Orbit   [WASD+Q/E+RMB] Free-Fly   [ESC] Exit\n"
                      << "======================================================================\n";

            // Turntable specimen rotation (alpha cards gently sway facing viewer; spheres spin smoothly)
            world.system<Component::Transform, const TurntableTag>("Gallery Turntable")
                .each([](flecs::iter& it, size_t, Component::Transform& tr, const TurntableTag& tt) {
                    const float t = it.world().get<GalleryState>().time;
                    const float angle = (tt.speed < 0.0f)
                        ? std::sin(t * (-tt.speed)) * 0.28f
                        : (t * tt.speed + tt.phase);
                    tr.rotation = glm::angleAxis(angle, glm::vec3(0.0f, 1.0f, 0.0f));
                });

            // Hotkeys & optional smooth camera orbit
            world.system<Component::FlyingCamera, Component::Transform, const Component::InputState>("Gallery Controls")
                .each([](flecs::iter& it, size_t,
                         Component::FlyingCamera& cam,
                         Component::Transform& tr,
                         const Component::InputState& input) {
                    const float dt = std::min(it.delta_time(), 0.05f);
                    auto& st = it.world().get_mut<GalleryState>();
                    st.time += dt;

                    if (input.wasKeyPressedThisFrame(KeyCode::keyEsc)) {
                        Core::isRunning.store(false, std::memory_order_release);
                        return;
                    }
                    if (input.wasKeyPressedThisFrame(KeyCode::keySpace)) {
                        st.orbitCamera = !st.orbitCamera;
                        std::cout << "[ProcTexGallery] Camera Orbit: " << (st.orbitCamera ? "ON" : "OFF") << "\n";
                    }
                    const KeyCode skyKeys[4] = {KeyCode::key1, KeyCode::key2, KeyCode::key3, KeyCode::key4};
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        if (input.wasKeyPressedThisFrame(skyKeys[k])) {
                            st.activeSky = k + 1u;
                            if (k < 3u) {
                                Assets::setSkyTexture(it.world(), st.skyTextures[k], 0.0f, 1.0f);
                            } else {
                                Assets::clearSkyTexture(it.world());
                            }
                            std::cout << "[ProcTexGallery] Switched Sky Dome -> #" << st.activeSky << "\n";
                        }
                    }

                    if (st.orbitCamera) {
                        const float ang = st.time * 0.22f;
                        const glm::vec3 pos(std::sin(ang) * 14.5f, 5.2f + 1.2f * std::sin(st.time * 0.35f), -3.5f + std::cos(ang) * 16.5f);
                        const glm::vec3 tgt(0.0f, 2.2f, -3.5f);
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
    GalleryOptions opts{};

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--frames" && i + 1 < argc)      maxFrames = std::stoull(argv[++i]);
        else if (arg == "--sky" && i + 1 < argc)    opts.initialSky = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--cam" && i + 1 < argc)    opts.camPreset = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--size" && i + 1 < argc)   opts.texSize = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--orbit")                  opts.orbitCamera = true;
        else if (arg == "--1080p")                  { width = 1920u; height = 1080u; }
    }

    auto sceneCfg = Core::RenderSceneConfig::GameDefault();
    sceneCfg.rayTracing = RayTracingConfig{
        .maxBounces      = 5u,
        .samplesPerPixel = 1u,
        .exposure        = 1.02f,
        .bloomIntensity  = 0.20f,
        .bloomThreshold  = 1.25f
    };

    App app("LynnEngine — ProcTex 8-Domain AAA Material Gallery", width, height, sceneCfg);
    app.setRayTracingConfig(sceneCfg.rayTracing)
       .threads(4u)
       .maxFrames(maxFrames);

    app.world().component<GalleryOptions>().add(flecs::Singleton);
    app.world().set<GalleryOptions>(opts);
    app.importModule<ProcTexGalleryModule>().run();

    return (Core::validationErrorCount.load() == 0u) ? 0 : 1;
}
