// LynnEngine Showcase — AAA GPU Compute Mesh Deformation & Hardware BLAS Refit Suite
// Demonstrates:
//   1. Shared-Asset 3D Hardware Ray-Traced Water Pool (160x160 LOD0 -> 80x80 -> 40x40) with 2 stacked passes:
//      - Pass 0: 6-Octave Gerstner Waves with exact analytical normals & tangents
//      - Pass 1: Stateful 2D Shallow-Water Wave Equation PDE in Auxiliary SSBO + live interactive splashes!
//      - Optical RT Water Shader: simultaneous Fresnel reflection + inline rayQueryEXT Snell refraction + Beer-Lambert + caustics!
//   2. Subrange Partial-Buffer Deformation + Unique Per-Instance BLAS Refits:
//      - 8 Flagpoles + Waving Cloth Banners sharing ONE immutable rest-pose mesh & index buffer;
//        compute dispatches ONLY on [deformVertexOffset, +deformVertexCount) while rigid poles stay 100% static!
//   3. Built-in Automatic GPU Normal & Tangent Recompute (recomputeNormals = true):
//      - Elevated ProcTex height-displaced undulating Gold & Dichroic Hero Sculpture reflecting on the 3D waves below!
#include <app/App.hpp>
#include <shape/ProceduralShapes.hpp>
#include <proctex/ProcTex.hpp>

#include <cmath>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace Lynn;

namespace {

    struct DeformShowcaseOptions {
        uint32_t preset{1u};       // 1=Ocean Swell+Ripples, 2=Calm Sanctuary Pool, 3=Interactive Wave-PDE Tank
        uint32_t debugMode{0u};    // 0=PBR, 1=GeometryLOD Heatmap, 2=RayCone Mip Heatmap
        uint32_t spp{1u};
        bool     startPaused{false};
        bool     autoSplash{false};
    };

    struct DeformShowcaseState {
        RayTracingConfig rtCfg{};
        flecs::entity waterGeo{};
        flecs::entity gerstnerPipe{};
        flecs::entity wavePdePipe{};
        flecs::entity heroOrbEntity{};
        std::vector<flecs::entity> bannerEntities{};
        std::vector<flecs::entity> bobbingSpheres{};
        uint32_t waterCols{161u};
        uint32_t waterRows{161u};
        uint32_t waterAuxBytes{0u};
        uint32_t preset{1u};
        bool     paused{false};
        bool     periodicRebuild{false};
        float    time{0.0f};
        float    nextSplashTimer{0.35f};
        uint32_t splashSeq{0u};
    };

    // Builds the 2-pass water Component::Deformer for presets 1 (Swell+Ripples), 2 (Calm Pool), 3 (Wave-PDE Tank)
    Component::Deformer makeWaterDeformer(
        const DeformShowcaseState& st,
        uint32_t preset,
        bool paused,
        uint32_t rebuildInterval,
        glm::vec2 orbitDropUv) {

        Component::DeformPass gerstner{};
        gerstner.pipe = st.gerstnerPipe;

        Component::DeformPass pde{};
        pde.pipe = st.wavePdePipe;
        pde.params[2] = {32.0f, 32.0f, 0.0f, 0.0f}; // world basin dimensions for exact finite-diff slope

        if (preset == 1u) {
            // Dynamic Ocean Swell + Interactive Ripples
            gerstner.params[0] = { 0.92f,  0.38f, 0.24f, 11.5f};
            gerstner.params[1] = { 0.35f,  0.94f, 0.18f,  6.8f};
            gerstner.params[2] = {-0.74f,  0.67f, 0.14f,  4.1f};
            gerstner.params[3] = {-0.28f, -0.96f, 0.10f,  2.4f};
            gerstner.params[4] = { 0.85f, -0.52f, 0.07f,  1.5f};
            gerstner.params[5] = {-0.94f, -0.34f, 0.05f,  1.05f};
            gerstner.params[6] = {1.05f, 0.95f, 0.055f, 2.8f};
            gerstner.params[7] = {0.0f, 0.0f, 4.5f, 0.0f};

            pde.params[0] = {0.20f, 0.993f, 0.95f, 0.85f};
            pde.params[1] = {orbitDropUv.x, orbitDropUv.y, 0.022f, 0.065f};
        } else if (preset == 2u) {
            // Calm Sanctuary Pool (gentle crystalline ripples showing underwater caustics & refraction!)
            gerstner.params[0] = { 0.86f,  0.50f, 0.07f, 10.0f};
            gerstner.params[1] = {-0.45f,  0.89f, 0.05f,  5.6f};
            gerstner.params[2] = { 0.62f, -0.78f, 0.04f,  3.1f};
            gerstner.params[3] = {-0.92f, -0.39f, 0.03f,  1.8f};
            gerstner.params[6] = {0.80f, 0.65f, 0.035f, 3.2f};
            gerstner.params[7] = {0.0f, 0.0f, 3.6f, 0.0f};

            pde.params[0] = {0.18f, 0.994f, 0.75f, 0.55f};
            pde.params[1] = {orbitDropUv.x, orbitDropUv.y, 0.018f, 0.035f};
        } else {
            // Pure Interactive Wave-PDE Tank (dramatic expanding concentric splash waves!)
            gerstner.params[0] = { 0.90f,  0.44f, 0.03f, 12.0f};
            gerstner.params[6] = {0.60f, 0.40f, 0.0f, 0.0f};

            pde.params[0] = {0.21f, 0.995f, 1.35f, 1.15f};
            pde.params[1] = {orbitDropUv.x, orbitDropUv.y, 0.026f, 0.12f};
        }

        return Component::Deformer{
            .passes          = {gerstner, pde},
            .auxSizeBytes    = st.waterAuxBytes,
            .gridDims        = {st.waterCols, st.waterRows},
            .rebuildInterval = rebuildInterval,
            .paused          = paused,
            .enabled         = true
        };
    }

    void injectWaterSplash(const flecs::world& world, flecs::entity waterGeo, float u, float v, float radiusUv, float strength) {
        const glm::vec4 impulse(u, v, radiusUv, strength);
        std::vector<uint8_t> bytes(sizeof(glm::vec4));
        std::memcpy(bytes.data(), &impulse, sizeof(glm::vec4));
        Assets::updateDeformAuxData(world, waterGeo, std::move(bytes), 0u);
    }

    struct DeformShowcaseModule {
        explicit DeformShowcaseModule(flecs::world& world) {
            namespace Proc = Shape::Procedural;
            namespace PT   = ProcTex;

            world.component<DeformShowcaseOptions>().add(flecs::Singleton);
            world.component<DeformShowcaseState>().add(flecs::Singleton);

            const DeformShowcaseOptions opts = world.has<DeformShowcaseOptions>()
                ? world.get<DeformShowcaseOptions>()
                : DeformShowcaseOptions{};

            // 1. Register RT MeshPipes (PBR Basic + Optical 3D Water!)
            auto pBasic = Assets::registerMeshPipe(world, "MeshPipe::Basic", {
                .closestHitShader = "shader/mesh_basic.rchit.spv"
            });
            auto pWater = Assets::registerMeshPipe(world, "MeshPipe::Water", {
                .closestHitShader = "shader/deform_water.rchit.spv",
                .twoSided         = true
            });

            // 2. Register Compute DeformPipes (just like MeshPipes!)
            auto dpGerstner = Assets::registerDeformPipe(world, "DeformPipe::GerstnerWater", {
                .computeShader    = "shader/deform_gerstner_water.comp.spv",
                .recomputeNormals = false
            });
            auto dpWavePde = Assets::registerDeformPipe(world, "DeformPipe::WavePde", {
                .computeShader    = "shader/deform_wave_pde.comp.spv",
                .recomputeNormals = false
            });
            auto dpCloth = Assets::registerDeformPipe(world, "DeformPipe::ClothWind", {
                .computeShader    = "shader/deform_cloth_wind.comp.spv",
                .recomputeNormals = true
            });
            auto dpDisplace = Assets::registerDeformPipe(world, "DeformPipe::ProcTexDisplace", {
                .computeShader    = "shader/deform_proctex_displace.comp.spv",
                .recomputeNormals = true
            });

            // 3. Synthesize / load cached 8-slot AAA ProcTex suites + Golden Hour FP16 HDR Sky
            constexpr uint32_t sz = 512u;
            const auto mats = PT::registerMaterialBatch(world, {
                {"Deform::CarraraRim",    PT::makeCacheKey("def_carrara",   sz, sz, 443u),  []() { return PT::Geology::veinedMarbleWhite(sz, 443u); }},
                {"Deform::EmeraldBasin",  PT::makeCacheKey("def_emerald",   sz, sz, 449u),  []() { return PT::Geology::veinedMarbleEmerald(sz, 449u); }},
                {"Deform::TurnedGold",    PT::makeCacheKey("def_gold",      sz, sz, 5209u), []() { return PT::Stylized::astralTurnedGold(sz, 5209u); }},
                {"Deform::DamascusTi",    PT::makeCacheKey("def_damascus",  sz, sz, 5303u), []() { return PT::Stylized::astralDamascusTitanium(sz, 5303u); }},
                {"Deform::CrimsonSilk",   PT::makeCacheKey("def_crimson_silk", sz, sz, 3331u), []() {
                    return PT::Craft::generateTextile(sz, {
                        .warpColor = {0.72f, 0.14f, 0.16f}, .weftColor = {0.92f, 0.68f, 0.26f},
                        .style = PT::Patterns::WeaveStyle::Twill2x2, .threadCount = 44,
                        .metallic = 0.22f, .roughness = 0.52f, .anisotropy = 0.45f, .seed = 3331u
                    });
                }},
                {"Deform::AzureSilk",     PT::makeCacheKey("def_azure_silk",   sz, sz, 3347u), []() {
                    return PT::Craft::generateTextile(sz, {
                        .warpColor = {0.10f, 0.44f, 0.82f}, .weftColor = {0.94f, 0.76f, 0.32f},
                        .style = PT::Patterns::WeaveStyle::Twill2x2, .threadCount = 44,
                        .metallic = 0.22f, .roughness = 0.50f, .anisotropy = 0.45f, .seed = 3347u
                    });
                }},
                {"Deform::DichroicMetal", PT::makeCacheKey("def_dichroic",  sz, sz, 4309u, 520.0f), []() { return PT::Geometry::generateThinFilmMetal(sz, 520.0f, 4309u); }},
                {"Deform::SkyGolden",     PT::makeCacheKey("def_sky_gold",  2048u, 1024u, 8101u), []() { return PT::Sky::goldenHour(2048u, 1024u, 8101u); }}
            }, PT::CacheConfig::Default());

            Assets::setSkyTexture(world, mats[7].slot(MaterialTextureSlot::Emission), 0.55f, 1.0f);

            // 4. Register Procedural Geometries (Water Grid + Basin + Subrange Pole+Banner + Hero Sculptures)
            constexpr uint32_t kWaterSegs = 160u;
            constexpr uint32_t kWaterCols = kWaterSegs + 1u;
            constexpr uint32_t kWaterRows = kWaterSegs + 1u;
            const uint32_t waterAuxBytes = (1u + 2u * kWaterCols * kWaterRows) * static_cast<uint32_t>(sizeof(glm::vec4));

            auto waterGrid = Proc::createSubdividedGrid(32.0f, 32.0f, kWaterSegs, kWaterSegs, 7.0f, 0.045f);
            auto mWater = Assets::registerMeshGeometry(
                world, "Mesh::DeformWaterGrid", std::move(waterGrid.vertices), std::move(waterGrid.indices), true);

            // Single combined Subrange mesh: rigid pole [0..rigidCount) + waving banner cloth [deformOffset..+deformCount)
            auto poleBannerData = Proc::createPoleAndBanner(5.8f, 0.09f, 2.85f, 1.55f, 34u, 16u);
            const uint32_t bannerSubOff = poleBannerData.deformVertexOffset;
            const uint32_t bannerSubCnt = poleBannerData.deformVertexCount;
            std::cout << "[DeformShowcase] Subrange Pole+Banner mesh: rigid=" << poleBannerData.rigidVertexCount
                      << " verts, cloth subrange=[" << bannerSubOff << " .. +" << bannerSubCnt << ")\n";
            auto mPoleBanner = Assets::registerMeshGeometry(
                world, "Mesh::PoleAndBanner", std::move(poleBannerData.mesh.vertices), std::move(poleBannerData.mesh.indices), true);

            // High-poly smooth torus & sphere for automatic GPU normal/tangent recompute hero!
            auto heroTorusData = Proc::createBeveledTorus(2.45f, 0.62f, 84u, 28u, false);
            auto mHeroTorus = Assets::registerMeshGeometry(
                world, "Mesh::MorphHeroTorus", std::move(heroTorusData.vertices), std::move(heroTorusData.indices), true);

            auto mOrb = Assets::registerMeshGeometry(
                world, "Mesh::OrbSphere", Shape::createSphere(0.72f, 36u, 22u).vertices, Shape::createSphere(0.72f, 36u, 22u).indices);

            auto basinFloorData = Shape::createPlane(34.0f, 34.0f, 9.0f);
            auto mBasinFloor = Assets::registerMeshGeometry(
                world, "Mesh::BasinFloor", std::move(basinFloorData.vertices), std::move(basinFloorData.indices));

            auto outerDeckData = Shape::createPlane(220.0f, 220.0f, 28.0f);
            auto mOuterDeck = Assets::registerMeshGeometry(
                world, "Mesh::OuterDeck", std::move(outerDeckData.vertices), std::move(outerDeckData.indices));

            auto rimLongData = Proc::createBeveledBox({17.6f, 1.55f, 1.15f}, 0.14f, 2u);
            auto mRimLong = Assets::registerMeshGeometry(
                world, "Mesh::BasinRimLong", std::move(rimLongData.vertices), std::move(rimLongData.indices));

            auto rimSideData = Proc::createBeveledBox({1.15f, 1.55f, 16.5f}, 0.14f, 2u);
            auto mRimSide = Assets::registerMeshGeometry(
                world, "Mesh::BasinRimSide", std::move(rimSideData.vertices), std::move(rimSideData.indices));

            auto plinthData = Proc::createSteppedZiggurat(3u, 1.75f, 1.05f, 1.35f, 8u);
            auto mPlinth = Assets::registerMeshGeometry(
                world, "Mesh::SubmergedPlinth", std::move(plinthData.vertices), std::move(plinthData.indices));

            // 5. Materials
            const auto matCarrara = mats[0].toComponentMaterial(
                {1.0f, 0.99f, 0.96f, 1.0f}, 1.0f, 1.0f, 0.35f, {0,0,0,0}, {2.0f, 2.0f}, 0.45f);
            const auto matEmerald = mats[1].toComponentMaterial(
                {1.0f, 1.0f, 1.0f, 1.0f}, 1.0f, 1.0f, 0.38f, {0,0,0,0}, {1.5f, 1.5f}, 0.45f);
            const auto matGold = mats[2].toComponentMaterial(
                {1.05f, 1.00f, 0.92f, 1.0f}, 1.0f, 1.0f, 0.80f, {0,0,0,0}, {2.0f, 1.0f}, 0.55f);
            const auto matDamascus = mats[3].toComponentMaterial(
                {0.92f, 0.96f, 1.02f, 1.0f}, 1.0f, 1.0f, 0.62f, {0,0,0,0}, {2.0f, 2.0f}, 0.45f);
            const auto matBannerA = mats[4].toComponentMaterial(
                {1.0f, 1.0f, 1.0f, 1.0f}, 1.0f, 1.0f, 0.22f, {0,0,0,0}, {2.0f, 1.2f}, 0.55f);
            const auto matBannerB = mats[5].toComponentMaterial(
                {1.0f, 1.0f, 1.0f, 1.0f}, 1.0f, 1.0f, 0.22f, {0,0,0,0}, {2.0f, 1.2f}, 0.55f);
            const auto matDichroic = mats[6].toComponentMaterial(
                {1.0f, 1.0f, 1.0f, 1.0f}, 1.0f, 1.0f, 0.90f, {0,0,0,0}, {2.0f, 1.0f}, 0.28f);

            Component::Material matWater{};
            matWater.textures[static_cast<uint32_t>(MaterialTextureSlot::Normal)] =
                mats[3].slot(MaterialTextureSlot::Normal); // Micro-ripple detail normal!
            matWater.albedo       = {0.26f, 0.82f, 0.86f, 1.0f}; // Luminous emerald-turquoise Beer-Lambert tint!
            matWater.roughness    = 0.035f;
            matWater.metallic     = 0.0f;
            matWater.ior          = 1.333f;
            matWater.reflectivity = 0.95f;
            matWater.uvScale      = {1.5f, 1.5f};

            // 6. Initialize Showcase State & Attach Shared-Asset Deformer to mWater!
            DeformShowcaseState st{};
            st.waterGeo      = mWater;
            st.gerstnerPipe  = dpGerstner;
            st.wavePdePipe   = dpWavePde;
            st.waterCols     = kWaterCols;
            st.waterRows     = kWaterRows;
            st.waterAuxBytes = waterAuxBytes;
            st.preset        = std::clamp(opts.preset, 1u, 3u);
            st.paused        = opts.startPaused;
            st.rtCfg = RayTracingConfig{
                .maxBounces            = 5u,
                .samplesPerPixel       = std::clamp(opts.spp, 1u, 4u),
                .exposure              = 1.02f,
                .bloomIntensity        = 0.18f,
                .bloomThreshold        = 1.30f,
                .enableLod             = true,
                .enableDistanceCulling = true,
                .lodBias               = 0.0f,
                .lodHysteresis         = 0.12f,
                .lodDebugMode          = static_cast<LodDebugMode>(std::min(opts.debugMode, 4u))
            };

            // MODE A — Shared Asset Deformer directly on GeometryEntity mWater!
            mWater.set<Component::Deformer>(makeWaterDeformer(st, st.preset, st.paused, 0u, {0.5f, 0.5f}));

            // Spawn the 3D Water Surface Entity
            auto waterEnt = world.entity("SanctuaryWaterSurface")
                .add<Component::TransformGpu>()
                .add<Component::Static>()
                .set<Component::Transform>({.position = {0.0f, 0.0f, 0.0f}})
                .set<Component::LodSettings>({.neverCull = true});
            waterEnt.child()
                .set<Component::Mesh>({.mesh = mWater, .pipeline = pWater, .castShadows = false, .twoSided = true})
                .set<Component::Material>(matWater);

            // Spawn Underwater Stone Basin Floor & Submerged Marble Plinths / Orbs (refracted through the 3D waves!)
            auto basinFloorE = world.entity("UnderwaterBasinFloor")
                .add<Component::TransformGpu>()
                .add<Component::Static>()
                .set<Component::Transform>({.position = {0.0f, -2.35f, 0.0f}})
                .set<Component::LodSettings>({.neverCull = true});
            basinFloorE.child()
                .set<Component::Mesh>({.mesh = mBasinFloor, .pipeline = pBasic})
                .set<Component::Material>(matCarrara);

            auto outerDeckE = world.entity("OuterPlazaDeck")
                .add<Component::TransformGpu>()
                .add<Component::Static>()
                .set<Component::Transform>({.position = {0.0f, -2.42f, 0.0f}})
                .set<Component::LodSettings>({.neverCull = true});
            outerDeckE.child()
                .set<Component::Mesh>({.mesh = mOuterDeck, .pipeline = pBasic})
                .set<Component::Material>(matDamascus);

            // Stepped Marble Basin Rim Walls enclosing the 32x32m water pool
            const glm::vec3 rimLongPos[2] = {{0.0f, -0.82f, -16.8f}, {0.0f, -0.82f, 16.8f}};
            for (int i = 0; i < 2; ++i) {
                auto r = world.entity(("BasinRimLong_" + std::to_string(i)).c_str())
                    .add<Component::TransformGpu>()
                    .add<Component::Static>()
                    .set<Component::Transform>({.position = rimLongPos[i]});
                r.child().set<Component::Mesh>({.mesh = mRimLong, .pipeline = pBasic}).set<Component::Material>(matCarrara);
            }
            const glm::vec3 rimSidePos[2] = {{-16.8f, -0.82f, 0.0f}, {16.8f, -0.82f, 0.0f}};
            for (int i = 0; i < 2; ++i) {
                auto r = world.entity(("BasinRimSide_" + std::to_string(i)).c_str())
                    .add<Component::TransformGpu>()
                    .add<Component::Static>()
                    .set<Component::Transform>({.position = rimSidePos[i]});
                r.child().set<Component::Mesh>({.mesh = mRimSide, .pipeline = pBasic}).set<Component::Material>(matCarrara);
            }

            // Submerged plinths & half-submerged metallic orbs showing physical refraction + shoreline intersection!
            const glm::vec3 plinthCoords[4] = {
                {-6.2f, -2.35f, -4.5f}, {6.2f, -2.35f, -4.5f},
                {-5.4f, -2.35f,  5.5f}, {5.4f, -2.35f,  5.5f}
            };
            for (int i = 0; i < 4; ++i) {
                auto pl = world.entity(("SubmergedPlinth_" + std::to_string(i)).c_str())
                    .add<Component::TransformGpu>()
                    .add<Component::Static>()
                    .set<Component::Transform>({.position = plinthCoords[i]});
                pl.child().set<Component::Mesh>({.mesh = mPlinth, .pipeline = pBasic})
                          .set<Component::Material>((i & 1) ? matEmerald : matGold);
            }

            // Two orbiting bobbing golden orbs skimming the water surface to drive live Wave-PDE wakes!
            for (int i = 0; i < 2; ++i) {
                auto orb = world.entity(("BobbingWakeOrb_" + std::to_string(i)).c_str())
                    .add<Component::TransformGpu>()
                    .set<Component::Transform>({.position = {i == 0 ? 5.0f : -5.0f, 0.15f, 0.0f}});
                orb.child()
                    .set<Component::Mesh>({.mesh = mOrb, .pipeline = pBasic})
                    .set<Component::Material>(i == 0 ? matGold : matEmerald);
                st.bobbingSpheres.push_back(orb);
            }

            // MODE B — 8 Unique Per-Instance Subrange-Deformed Flagpoles & Banners sharing ONE rest-pose mesh!
            for (int side = 0; side < 2; ++side) {
                for (int k = 0; k < 4; ++k) {
                    const float x = (side == 0) ? -16.8f : 16.8f;
                    const float z = 10.5f - static_cast<float>(k) * 7.0f;
                    const float yaw = (side == 0) ? glm::radians(-20.0f) : glm::radians(200.0f);
                    const uint32_t idx = static_cast<uint32_t>(side * 4 + k);

                    auto bannerRoot = world.entity(("FlagBanner_" + std::to_string(idx)).c_str())
                        .add<Component::TransformGpu>()
                        .add<Component::Static>()
                        .set<Component::Transform>({
                            .position = {x, 0.72f, z},
                            .rotation = glm::angleAxis(yaw, glm::vec3(0.0f, 1.0f, 0.0f))
                        });

                    Component::DeformPass clothPass{};
                    clothPass.pipe             = dpCloth;
                    clothPass.subrangeOffset   = bannerSubOff; // ONLY deform cloth vertices! Rigid pole stays untouched!
                    clothPass.subrangeCount    = bannerSubCnt;
                    clothPass.recomputeNormals = true;
                    clothPass.params[0]        = {3.0f + 0.25f * static_cast<float>(k), 0.36f + 0.04f * static_cast<float>(k & 1),
                                                  static_cast<float>(idx) * 1.15f, 1.85f + 0.15f * static_cast<float>(side)};
                    clothPass.params[1]        = {1.0f, 0.0f, 0.2f, 0.22f};

                    auto bannerChild = bannerRoot.child()
                        .set<Component::Mesh>({.mesh = mPoleBanner, .pipeline = pBasic, .twoSided = true})
                        .set<Component::Material>((idx & 1u) ? matBannerB : matBannerA)
                        .set<Component::Deformer>({
                            .passes          = {clothPass},
                            .rebuildInterval = 90u,
                            .paused          = st.paused,
                            .enabled         = true
                        });
                    st.bannerEntities.push_back(bannerChild);
                }
            }

            // MODE C — Automatic GPU Normal/Tangent Recompute Hero: ProcTex-Displaced Morphing Dichroic Torus!
            auto heroRoot = world.entity("MorphHeroSculpture")
                .add<Component::TransformGpu>()
                .add<Component::Static>()
                .set<Component::Transform>({
                    .position = {0.0f, 4.35f, -12.5f},
                    .rotation = glm::angleAxis(glm::radians(28.0f), glm::vec3(1.0f, 0.2f, 0.0f))
                });
            Component::DeformPass dispPass{};
            dispPass.pipe             = dpDisplace;
            dispPass.maskTexture      = mats[6].slot(MaterialTextureSlot::SurfaceParams); // Bindless ProcTex height!
            dispPass.recomputeNormals = true; // Auto-computes watertight smooth normals & tangents!
            dispPass.params[0]        = {0.22f, 0.22f, 1.65f, 0.0f};
            dispPass.params[1]        = {0.05f, 0.03f, 1.85f, 0.0f};

            st.heroOrbEntity = heroRoot.child()
                .set<Component::Mesh>({.mesh = mHeroTorus, .pipeline = pBasic})
                .set<Component::Material>(matDichroic)
                .set<Component::Deformer>({
                    .passes          = {dispPass},
                    .rebuildInterval = 60u,
                    .paused          = st.paused,
                    .enabled         = true
                });

            // 7. Directional Golden Sun (front-right illuminating banners, ripples & underwater caustics!) + Cool Sky Fill
            const glm::vec3 sunL = glm::normalize(glm::vec3(0.55f, 0.68f, 0.48f));
            auto sun = world.entity("SunKeyLight")
                .add<Component::TransformGpu>()
                .add<Component::Static>()
                .set<Component::Transform>({
                    .position = {40.0f, 45.0f, 35.0f},
                    .rotation = glm::rotation(glm::vec3(0.0f, 0.0f, 1.0f), sunL)
                });
            sun.child().set<Component::Light>({
                .type        = LightType::Directional,
                .color       = {1.00f, 0.91f, 0.76f},
                .intensity   = 3.5f,
                .castShadows = true
            });

            auto fillL = world.entity("PoolFillLight")
                .add<Component::TransformGpu>()
                .add<Component::Static>()
                .set<Component::Transform>({.position = {0.0f, 9.5f, 12.0f}});
            fillL.child().set<Component::Light>({
                .type        = LightType::Point,
                .color       = {0.42f, 0.80f, 1.00f},
                .intensity   = 180.0f,
                .range       = 52.0f,
                .castShadows = false
            });

            // 8. Elevated Camera Framing the Water Pool, Submerged Plinths, 8 Subrange Banners & Morphing Hero Torus!
            const glm::vec3 camPos(0.0f, 7.6f, 22.8f);
            const glm::vec3 camTarget(0.0f, 0.8f, -4.5f);
            world.entity("DeformCamera")
                .set<Component::Transform>({.position = camPos})
                .set<Component::FlyingCamera>({
                    .position = camPos,
                    .angle    = Component::FlyingCamera::lookAt(camPos, camTarget),
                    .speed    = 18.0f,
                    .fov      = glm::radians(56.0f),
                    .farClip  = 450.0f
                });

            if (opts.autoSplash) {
                injectWaterSplash(world, mWater, 0.50f, 0.52f, 0.045f, 0.75f);
            }

            world.set<DeformShowcaseState>(st);

            std::cout << "\n========================================================================\n"
                      << "  LynnEngine — AAA GPU Compute Deformation & BLAS Refit Showcase\n"
                      << "========================================================================\n"
                      << "  [SPACE]     Drop Real-Time 2D Wave-PDE Splash Impulse into Pool\n"
                      << "  [1]/[2]/[3] Water Preset: Ocean Swell / Calm Pool / Wave-PDE Tank\n"
                      << "  [P]         Pause / Resume All GPU Deformers (verify 0.00ms Def/BLAS)\n"
                      << "  [R]         Toggle Pure BLAS Refit vs Periodic Full BLAS Rebuild\n"
                      << "  [V]         Cycle Debug View: PBR -> Geometry LOD -> Ray-Cone Mip\n"
                      << "  [WASD+RMB]  Free-Fly Camera    [ESC] Exit\n"
                      << "========================================================================\n";

            // 9. Live Animation, Interactive Wave-PDE Driver & Hotkey System
            world.system<Component::FlyingCamera, Component::Transform, const Component::InputState>("DeformShowcase Controls")
                .each([](flecs::iter& it, size_t,
                         Component::FlyingCamera& cam,
                         Component::Transform& tr,
                         const Component::InputState& input) {
                    const float dt = std::min(it.delta_time(), 0.05f);
                    auto& st = it.world().get_mut<DeformShowcaseState>();
                    if (!st.paused) {
                        st.time += dt;
                    }

                    if (input.wasKeyPressedThisFrame(KeyCode::keyEsc)) {
                        Core::isRunning.store(false, std::memory_order_release);
                        return;
                    }

                    bool waterDirty = false;
                    bool pauseToggled = false;
                    bool rtDirty = false;

                    if (input.wasKeyPressedThisFrame(KeyCode::keySpace)) {
                        const float ang = static_cast<float>(st.splashSeq++) * 1.9f;
                        const float u = 0.50f + 0.16f * std::cos(ang);
                        const float v = 0.50f + 0.16f * std::sin(ang);
                        injectWaterSplash(it.world(), st.waterGeo, u, v, 0.042f, 0.72f);
                        std::cout << "[DeformShowcase] Splash impulse injected at UV=(" << u << ", " << v << ")\n";
                    }
                    if (input.wasKeyPressedThisFrame(KeyCode::key1)) { st.preset = 1u; waterDirty = true; std::cout << "[DeformShowcase] Water -> Preset 1 (Ocean Swell + Ripples)\n"; }
                    if (input.wasKeyPressedThisFrame(KeyCode::key2)) { st.preset = 2u; waterDirty = true; std::cout << "[DeformShowcase] Water -> Preset 2 (Calm Sanctuary Pool)\n"; }
                    if (input.wasKeyPressedThisFrame(KeyCode::key3)) { st.preset = 3u; waterDirty = true; std::cout << "[DeformShowcase] Water -> Preset 3 (Interactive Wave-PDE Tank)\n"; }
                    if (input.wasKeyPressedThisFrame(KeyCode::keyP)) {
                        st.paused = !st.paused;
                        pauseToggled = true;
                        waterDirty = true;
                        std::cout << "[DeformShowcase] GPU Deformation: " << (st.paused ? "PAUSED" : "ACTIVE") << "\n";
                    }
                    if (input.wasKeyPressedThisFrame(KeyCode::keyR)) {
                        st.periodicRebuild = !st.periodicRebuild;
                        waterDirty = true;
                        std::cout << "[DeformShowcase] Water BLAS Mode: "
                                  << (st.periodicRebuild ? "Periodic Full Rebuild (every 60f)" : "Pure MODE_UPDATE_KHR Refit") << "\n";
                    }
                    if (input.wasKeyPressedThisFrame(KeyCode::keyV)) {
                        const uint32_t next = (static_cast<uint32_t>(st.rtCfg.lodDebugMode) + 1u) % 5u;
                        st.rtCfg.lodDebugMode = static_cast<LodDebugMode>(next);
                        static constexpr const char* kNames[5] = {
                            "OFF (PBR)", "Cluster-DAG LOD Heatmap", "Cluster-ID Meshlets", "Ray-Cone Mip Heatmap", "Skeleton Update Rate"
                        };
                        std::cout << "[DeformShowcase] Debug View -> " << kNames[next] << "\n";
                        rtDirty = true;
                    }
                    if (rtDirty) {
                        Assets::updateRayTracingConfig(it.world(), st.rtCfg);
                    }

                    // Orbit the 2 bobbing wake orbs smoothly across the pool and feed orb 0's position into the Wave-PDE!
                    const float orbAng = st.time * 0.72f;
                    const float orbR   = 7.2f;
                    const glm::vec3 p0(std::cos(orbAng) * orbR, 0.08f + 0.14f * std::sin(st.time * 3.1f), std::sin(orbAng) * orbR);
                    const glm::vec3 p1(-p0.x * 0.75f, 0.08f + 0.14f * std::cos(st.time * 2.7f), -p0.z * 0.75f);
                    if (st.bobbingSpheres.size() >= 2u) {
                        st.bobbingSpheres[0].set<Component::Transform>({.position = p0});
                        st.bobbingSpheres[1].set<Component::Transform>({.position = p1});
                    }

                    const glm::vec2 dropUv(std::clamp((p0.x + 16.0f) / 32.0f, 0.08f, 0.92f),
                                           std::clamp((p0.z + 16.0f) / 32.0f, 0.08f, 0.92f));

                    // Periodically inject crisp splash pulses so the Wave-PDE ripples stay visibly alive even unattended!
                    if (!st.paused) {
                        st.nextSplashTimer -= dt;
                        if (st.nextSplashTimer <= 0.0f) {
                            st.nextSplashTimer = 1.6f;
                            const float sa = static_cast<float>(st.splashSeq++) * 2.15f;
                            const float su = 0.50f + 0.14f * std::cos(sa);
                            const float sv = 0.50f + 0.14f * std::sin(sa);
                            injectWaterSplash(it.world(), st.waterGeo, su, sv, 0.036f, 0.52f);
                        }
                    }

                    // Keep Wave-PDE orb wake tracking orb 0 smoothly (zero-allocation live Deformer param update!)
                    if (!st.paused || waterDirty) {
                        st.waterGeo.set<Component::Deformer>(
                            makeWaterDeformer(st, st.preset, st.paused, st.periodicRebuild ? 60u : 0u, dropUv));
                    }

                    if (pauseToggled) {
                        for (auto b : st.bannerEntities) {
                            if (b.is_valid() && b.has<Component::Deformer>()) {
                                auto d = b.get<Component::Deformer>();
                                d.paused = st.paused;
                                b.set<Component::Deformer>(d);
                            }
                        }
                        if (st.heroOrbEntity.is_valid() && st.heroOrbEntity.has<Component::Deformer>()) {
                            auto d = st.heroOrbEntity.get<Component::Deformer>();
                            d.paused = st.paused;
                            st.heroOrbEntity.set<Component::Deformer>(d);
                        }
                    }

                    cam.update(tr, input, dt, &GetChannel(it.world()));
                });
        }
    };

} // anonymous namespace

int main(int argc, char** argv) {
    uint32_t width = 1280u, height = 720u;
    uint64_t maxFrames = 0u;
    DeformShowcaseOptions opts{};

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--frames" && i + 1 < argc)     maxFrames = std::stoull(argv[++i]);
        else if (arg == "--preset" && i + 1 < argc) opts.preset = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--debug" && i + 1 < argc)  opts.debugMode = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--spp" && i + 1 < argc)    opts.spp = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (arg == "--paused")                 opts.startPaused = true;
        else if (arg == "--splash")                 opts.autoSplash = true;
        else if (arg == "--1080p")                  { width = 1920u; height = 1080u; }
    }

    auto sceneCfg = Core::RenderSceneConfig::GameDefault();
    sceneCfg.rayTracing = RayTracingConfig{
        .maxBounces            = 5u,
        .samplesPerPixel       = std::clamp(opts.spp, 1u, 4u),
        .exposure              = 1.02f,
        .bloomIntensity        = 0.18f,
        .bloomThreshold        = 1.30f,
        .enableLod             = true,
        .enableDistanceCulling = true,
        .lodBias               = 0.0f,
        .lodHysteresis         = 0.12f,
        .lodDebugMode          = static_cast<LodDebugMode>(std::min(opts.debugMode, 4u))
    };

    App app("LynnEngine — GPU Compute Mesh Deformation & BLAS Refit Showcase", width, height, sceneCfg);
    app.setRayTracingConfig(sceneCfg.rayTracing)
       .threads(4u)
       .maxFrames(maxFrames);

    app.world().component<DeformShowcaseOptions>().add(flecs::Singleton);
    app.world().set<DeformShowcaseOptions>(opts);
    app.importModule<DeformShowcaseModule>().run();

    return (Core::validationErrorCount.load() == 0u) ? 0 : 1;
}
