#pragma once

#include "DemoComponents.hpp"
#include <shape/ProceduralShapes.hpp>
#include <proctex/ProcTex.hpp>
#include <cmath>
#include <string>

namespace LynnDemo {

    namespace Detail {
        inline flecs::entity registerProcMesh(
            flecs::world& world,
            const std::string& name,
            Lynn::Shape::MeshData&& data) {
            return Lynn::Assets::registerMeshGeometry(
                world, name, std::move(data.vertices), std::move(data.indices), false);
        }

        inline flecs::entity registerProcLodMesh(
            flecs::world& world,
            const std::string& name,
            Lynn::Shape::MeshLodChain&& chain) {
            return Lynn::Assets::registerMeshLodChain(world, name, std::move(chain), false);
        }
    } // namespace Detail

    // Builds the entire "Astral Tesseract" geometric-fantasy ray-traced world using
    // pure procedural geometry (src/shape/ProceduralShapes), 8-slot AAA procedural PBR
    // materials (src/proctex/), and pure Flecs ECS entities.
    struct DemoWorldModule {
        explicit DemoWorldModule(flecs::world& world) {
            using namespace Lynn;
            namespace Proc = Lynn::Shape::Procedural;
            namespace PT   = Lynn::ProcTex;
            constexpr float PI = 3.14159265359f;

            const DemoOptions opts = world.has<DemoOptions>() ? world.get<DemoOptions>() : DemoOptions{};
            const uint32_t texSz   = std::clamp(opts.texSize, 256u, 2048u);

            // -----------------------------------------------------------------
            // 1. Register Custom Ray-Tracing MeshPipes & Batch-Synthesize AAA ProcTex Suites
            // -----------------------------------------------------------------
            auto pObsidian   = Assets::registerMeshPipe(world, "MeshPipe::ObsidianFloor", {
                .closestHitShader = "shader/demo_obsidian_floor.rchit.spv"
            });
            auto pMetal      = Assets::registerMeshPipe(world, "MeshPipe::BrushedMetal", {
                .closestHitShader = "shader/demo_brushed_metal.rchit.spv"
            });
            auto pGlass      = Assets::registerMeshPipe(world, "MeshPipe::CrystalGlass", {
                .closestHitShader = "shader/demo_glass.rchit.spv",
                .twoSided         = true
            });
            auto pIridescent = Assets::registerMeshPipe(world, "MeshPipe::Iridescent", {
                .closestHitShader = "shader/demo_iridescent.rchit.spv"
            });
            auto pEmissive   = Assets::registerMeshPipe(world, "MeshPipe::EmissiveRune", {
                .closestHitShader = "shader/demo_emissive_rune.rchit.spv"
            });
            auto pFiligree   = Assets::registerMeshPipe(world, "MeshPipe::Filigree", {
                .closestHitShader = "shader/demo_brushed_metal.rchit.spv",
                .anyHitShader     = "shader/mesh_alpha.rahit.spv",
                .opaque           = false,
                .twoSided         = true
            });

            // Parallel synthesis + parameter-hashed disk caching for all Astral AAA 8-slot materials!
            const uint32_t filSz = std::max(texSz, 512u);
            const uint32_t crySz = std::min(texSz, 512u);
            const auto astralSets = PT::registerMaterialBatch(world, {
                {"Astral::ObsidianHex",     PT::makeCacheKey("astral_obsidian_hex",     texSz, texSz, 5101u), [texSz]() { return PT::Stylized::astralObsidianHex(texSz, 5101u); }},
                {"Astral::TurnedGold",      PT::makeCacheKey("astral_turned_gold",      texSz, texSz, 5209u), [texSz]() { return PT::Stylized::astralTurnedGold(texSz, 5209u); }},
                {"Astral::DamascusTi",      PT::makeCacheKey("astral_damascus_ti",      texSz, texSz, 5303u), [texSz]() { return PT::Stylized::astralDamascusTitanium(texSz, 5303u); }},
                {"Astral::CopperPatina",    PT::makeCacheKey("astral_copper_patina",    texSz, texSz, 3449u), [texSz]() { return PT::Craft::agedCopperPatina(texSz, 3449u); }},
                {"Astral::DichroicMetal",   PT::makeCacheKey("astral_dichroic",         texSz, texSz, 4309u, 520.0f), [texSz]() { return PT::Geometry::generateThinFilmMetal(texSz, 520.0f, 4309u); }},
                {"Astral::MandalaFiligree", PT::makeCacheKey("astral_mandala_filigree", filSz, filSz, 5407u), [filSz]() { return PT::Stylized::astralMandalaFiligree(filSz, 5407u); }},
                {"Astral::CrystalDetail",   PT::makeCacheKey("astral_crystal_detail",   crySz, crySz, 491u),  [crySz]() { return PT::Geology::generateCrystalSurface(crySz, {0.65f, 0.92f, 1.0f}, 491u); }},
                {"Astral::SkyEclipseHdr",   PT::makeCacheKey("astral_sky_eclipse",      2048u, 1024u, 9137u), []()      { return PT::Sky::astralEclipseHdr(2048u, 1024u, 9137u); }}
            }, PT::CacheConfig::Default());

            // Wire optional FP16 HDR Sky Dome toggle ('T' key or --sky-tex) & live LOD debug toggle ('V')
            const flecs::entity hdrSkyTex = astralSets[7].slot(MaterialTextureSlot::Emission);
            world.component<DemoSkyToggle>().add(flecs::Singleton);
            RayTracingConfig demoRtCfg{
                .maxBounces            = 7u,
                .samplesPerPixel       = 1u,
                .exposure              = 1.04f,
                .bloomIntensity        = opts.bloomEnabled ? 0.22f : 0.0f,
                .bloomThreshold        = 1.28f,
                .enableLod             = opts.enableLod,
                .enableDistanceCulling = true,
                .lodBias               = 0.0f,
                .lodHysteresis         = 0.12f,
                .lodDebugMode          = static_cast<LodDebugMode>(std::min(opts.lodDebugMode, 2u))
            };
            world.set<DemoSkyToggle>({.hdrSkyEntity = hdrSkyTex, .usingTexture = opts.useSkyTexture, .rtCfg = demoRtCfg});
            if (opts.useSkyTexture && hdrSkyTex.is_valid()) {
                Assets::setSkyTexture(world, hdrSkyTex, 0.0f, 1.0f);
            }

            // Register all procedural meshes (curved architectural & kinetic meshes use 4-tier analytic BLAS LOD chains!)
            auto mSanctuaryFloor = Detail::registerProcMesh(world, "Mesh::SanctuaryFloor",
                Proc::createOctagonalPlate(26.5f, 0.85f, 0.16f));
            auto mCausewayFloor  = Detail::registerProcMesh(world, "Mesh::CausewayFloor",
                Proc::createBeveledBox({6.2f, 0.42f, 22.5f}, 0.08f, 1u));
            auto mNorthBridge    = Detail::registerProcMesh(world, "Mesh::NorthBridge",
                Proc::createBeveledBox({4.2f, 0.40f, 11.0f}, 0.08f, 1u));
            auto mArchGate       = Detail::registerProcLodMesh(world, "Mesh::ArchGate",
                Proc::createArchGateLodChain(10.6f, 10.4f, 1.15f, 0.85f, 22u, {0.26f, 0.12f, 0.05f, 0.0f}));
            auto mArchTrim       = Detail::registerProcMesh(world, "Mesh::ArchTrim",
                Proc::createBeveledBox({0.14f, 3.2f, 0.18f}, 0.03f, 1u));
            auto mObelisk        = Detail::registerProcMesh(world, "Mesh::Obelisk",
                Proc::createObelisk(1.15f, 0.62f, 6.8f, 1.45f));
            auto mColossalObelisk = Detail::registerProcMesh(world, "Mesh::ColossalObelisk",
                Proc::createObelisk(2.1f, 1.1f, 13.5f, 2.8f));
            auto mZiggurat       = Detail::registerProcMesh(world, "Mesh::Ziggurat",
                Proc::createSteppedZiggurat(4u, 6.2f, 2.7f, 2.15f, 8u));
            auto mPortalRing     = Detail::registerProcLodMesh(world, "Mesh::PortalRing",
                Proc::createPolygonalRingLodChain(32u, 4.60f, 5.75f, 1.10f, 0.12f, {0.26f, 0.12f, 0.05f, 0.0f}));
            auto mPortalGear     = Detail::registerProcLodMesh(world, "Mesh::PortalGear",
                Proc::createGearRingLodChain(32u, 5.65f, 6.10f, 6.65f, 0.46f, {0.28f, 0.13f, 0.05f, 0.0f}));
            auto mPortalGlowRing = Detail::registerProcLodMesh(world, "Mesh::PortalGlowRing",
                Proc::createPolygonalRingLodChain(32u, 4.44f, 4.64f, 0.24f, 0.03f, {0.24f, 0.11f, 0.045f, 0.0f}));
            auto mIrisBlade      = Detail::registerProcMesh(world, "Mesh::IrisBlade",
                Proc::createIrisBlade(0.35f, 4.55f, 0.22f, 0.56f));
            auto mGyroOuter      = Detail::registerProcLodMesh(world, "Mesh::GyroOuter",
                Proc::createGearRingLodChain(36u, 6.35f, 6.82f, 7.25f, 0.42f, {0.28f, 0.13f, 0.05f, 0.0f}));
            auto mGyroMid        = Detail::registerProcLodMesh(world, "Mesh::GyroMid",
                Proc::createBeveledTorusLodChain(5.20f, 0.28f, 64u, 8u, true, {0.26f, 0.12f, 0.05f, 0.0f}));
            auto mGyroInner      = Detail::registerProcLodMesh(world, "Mesh::GyroInner",
                Proc::createPolygonalRingLodChain(24u, 3.68f, 3.98f, 0.28f, 0.04f, {0.24f, 0.11f, 0.045f, 0.0f}));
            auto mGeodesicCage   = Detail::registerProcLodMesh(world, "Mesh::GeodesicCage",
                Proc::createGeodesicFrameLodChain(2.92f, 0.075f, 1u, {0.24f, 0.11f, 0.045f, 0.0f}));
            auto mMerkaba        = Detail::registerProcMesh(world, "Mesh::Merkaba",
                Proc::createStellatedOctahedron(1.92f, 1.0f));
            auto mDodecahedron   = Detail::registerProcMesh(world, "Mesh::Dodecahedron",
                Proc::createDodecahedron(0.76f, true));
            auto mOctahedron     = Detail::registerProcMesh(world, "Mesh::Octahedron",
                Proc::createOctahedron(0.95f, true));
            auto mIcosahedron    = Detail::registerProcMesh(world, "Mesh::Icosahedron",
                Proc::createIcosahedron(0.82f, 0u, true));
            auto mCrystalPrism   = Detail::registerProcMesh(world, "Mesh::CrystalPrism",
                Proc::createCrystalPrism(6u, 0.58f, 2.3f, 0.85f));
            auto mHelixRibbon    = Detail::registerProcLodMesh(world, "Mesh::HelixRibbon",
                Proc::createTwistedRibbonLodChain(3.35f, 25.5f, 2.5f, 0.58f, 0.16f, 112u, {0.28f, 0.14f, 0.06f, 0.0f}));
            auto mCrownHalo      = Detail::registerProcLodMesh(world, "Mesh::CrownHalo",
                Proc::createBeveledTorusLodChain(5.8f, 0.22f, 64u, 8u, true, {0.24f, 0.11f, 0.045f, 0.0f}));
            auto mAltarGlowRing  = Detail::registerProcLodMesh(world, "Mesh::AltarGlowRing",
                Proc::createPolygonalRingLodChain(16u, 2.45f, 2.75f, 0.16f, 0.02f, {0.22f, 0.10f, 0.04f, 0.0f}));
            auto mFiligreePanel  = Detail::registerProcMesh(world, "Mesh::FiligreePanel",
                Proc::createBeveledBox({2.65f, 4.35f, 0.025f}, 0.0f, 1u));
            auto mBeaconCrystal  = Detail::registerProcMesh(world, "Mesh::BeaconCrystal",
                Proc::createOctahedron(0.32f, true));

            // Shared AAA 8-slot ProcTex material presets (calibrated normalStrength & roughness for zero specular fireflies!)
            const Component::Material matObsidian = astralSets[0].toComponentMaterial(
                {1.0f, 1.0f, 1.0f, 1.0f}, 1.0f, 1.0f, 0.88f, {0.0f, 0.0f, 0.0f, 0.0f}, {2.0f, 2.0f}, 0.35f);

            const Component::Material matAntiqueGold = astralSets[1].toComponentMaterial(
                {1.05f, 1.02f, 0.96f, 1.0f}, 1.0f, 1.0f, 0.86f, {0.0f, 0.0f, 0.0f, 1.0f}, {2.0f, 1.0f}, 0.52f);

            const Component::Material matDarkTitanium = astralSets[2].toComponentMaterial(
                {1.0f, 1.0f, 1.0f, 1.0f}, 1.0f, 1.0f, 0.72f, {0.0f, 0.0f, 0.0f, 1.0f}, {2.0f, 2.0f}, 0.55f);

            const Component::Material matCopperBronze = astralSets[3].toComponentMaterial(
                {1.0f, 1.0f, 1.0f, 1.0f}, 1.0f, 1.0f, 0.76f, {0.0f, 0.0f, 0.0f, 1.0f}, {2.0f, 2.0f}, 0.60f);

            const Component::Material matIridescent = astralSets[4].toComponentMaterial(
                {1.0f, 1.0f, 1.0f, 1.0f}, 1.0f, 1.0f, 0.90f, {0.0f, 0.0f, 0.0f, 1.0f}, {2.0f, 2.0f}, 0.45f);

            Component::Material matSapphireGlass{};
            matSapphireGlass.textures[static_cast<uint32_t>(MaterialTextureSlot::Detail)] =
                astralSets[6].slot(MaterialTextureSlot::Detail);
            matSapphireGlass.albedo       = {0.56f, 0.90f, 1.00f, 1.0f};
            matSapphireGlass.roughness    = 0.04f;
            matSapphireGlass.metallic     = 0.0f;
            matSapphireGlass.ior          = 1.68f;
            matSapphireGlass.reflectivity = 0.95f;
            matSapphireGlass.detailUvScale = 2.0f;

            Component::Material matAmethystGlass = matSapphireGlass;
            matAmethystGlass.albedo = {0.88f, 0.56f, 1.00f, 1.0f};
            matAmethystGlass.ior    = 1.62f;

            const Component::Material matCyanRune{
                .albedo       = {0.12f, 0.88f, 1.00f, 1.0f},
                .emission     = {0.18f, 1.95f, 2.55f, 1.0f},
                .roughness    = 0.14f,
                .metallic     = 0.6f,
                .reflectivity = 0.35f
            };
            const Component::Material matGoldRune{
                .albedo       = {1.00f, 0.76f, 0.24f, 1.0f},
                .emission     = {2.95f, 1.72f, 0.38f, 1.0f},
                .roughness    = 0.12f,
                .metallic     = 0.5f,
                .reflectivity = 0.30f
            };
            const Component::Material matMagentaRune{
                .albedo       = {1.00f, 0.28f, 0.82f, 1.0f},
                .emission     = {2.25f, 0.38f, 2.05f, 1.0f},
                .roughness    = 0.14f,
                .metallic     = 0.5f,
                .reflectivity = 0.35f
            };
            const Component::Material matFiligree = astralSets[5].toComponentMaterial(
                {1.0f, 1.0f, 1.0f, 1.0f}, 1.0f, 1.0f, 0.80f, {0.0f, 0.0f, 0.0f, 1.0f}, {1.0f, 1.0f}, 1.0f);

            // Helper to spawn a GPU renderable entity with one child Mesh
            auto spawnPiece = [&](const std::string& name,
                                  const Component::Transform& xf,
                                  flecs::entity meshAsset,
                                  flecs::entity pipeAsset,
                                  const Component::Material& mat,
                                  bool isStatic,
                                  bool alphaTested = false,
                                  bool twoSided = false,
                                  bool castShadows = true) -> flecs::entity {
                auto e = world.entity(name.c_str())
                    .add<Component::TransformGpu>()
                    .set<Component::Transform>(xf);
                if (isStatic) e.add<Component::Static>();

                e.child()
                    .set<Component::Mesh>({
                        .mesh        = meshAsset,
                        .pipeline    = pipeAsset,
                        .castShadows = castShadows,
                        .alphaTested = alphaTested,
                        .twoSided    = twoSided
                    })
                    .set<Component::Material>(mat);
                return e;
            };

            // -----------------------------------------------------------------
            // 2. Obsidian Mirror Floor, Causeway & North Spire Platform
            // -----------------------------------------------------------------
            spawnPiece("SanctuaryFloor", {.position = {0.0f, 0.0f, 0.0f}},
                mSanctuaryFloor, pObsidian, matObsidian, true);

            // Top surface flush at y = 0 (halfY = 0.42 -> center y = -0.42)
            spawnPiece("CausewayFloor", {.position = {0.0f, -0.42f, 45.5f}},
                mCausewayFloor, pObsidian, matObsidian, true);

            spawnPiece("NorthBridge", {.position = {0.0f, -0.40f, -24.0f}},
                mNorthBridge, pObsidian, matObsidian, true);

            spawnPiece("SpirePlatform", {.position = {0.0f, 0.0f, -26.0f}, .scale = {0.38f, 1.0f, 0.38f}},
                mSanctuaryFloor, pObsidian, matObsidian, true);

            // -----------------------------------------------------------------
            // 3. Zone A: Mirror Causeway Arches, Levitating Obelisks & Beacons
            // -----------------------------------------------------------------
            for (int k = 0; k < 5; ++k) {
                const float z = 54.0f - static_cast<float>(k) * 6.0f;
                const auto& archMat = (k % 2 == 0) ? matDarkTitanium : matAntiqueGold;
                spawnPiece("CausewayArch_" + std::to_string(k),
                    {.position = {0.0f, 0.0f, z}},
                    mArchGate, pMetal, archMat, true);

                // Glowing vertical rune inlays flanking each arch pillar
                const auto& trimMat = (k % 2 == 0) ? matCyanRune : matGoldRune;
                spawnPiece("ArchTrimL_" + std::to_string(k),
                    {.position = {-4.45f, 3.6f, z}},
                    mArchTrim, pEmissive, trimMat, true, false, false, false);
                spawnPiece("ArchTrimR_" + std::to_string(k),
                    {.position = { 4.45f, 3.6f, z}},
                    mArchTrim, pEmissive, trimMat, true, false, false, false);
            }

            // 6 pairs of levitating kinetic obelisks + hovering refracting crystal finials
            for (int k = 0; k < 6; ++k) {
                const float z = 57.0f - static_cast<float>(k) * 6.0f;
                for (int side = -1; side <= 1; side += 2) {
                    const float x = static_cast<float>(side) * 7.4f;
                    const std::string tag = std::to_string(k) + (side < 0 ? "_L" : "_R");
                    const float phase = static_cast<float>(k) * 0.7f + (side < 0 ? 0.0f : PI);

                    spawnPiece("CausewayObelisk_" + tag,
                        {.position = {x, 0.35f, z}},
                        mObelisk, pMetal, (k % 2 == 0) ? matDarkTitanium : matCopperBronze, false)
                        .set<LevitateMotion>({
                            .basePosition = {x, 0.35f, z},
                            .amplitude    = 0.28f,
                            .frequency    = 0.9f,
                            .phase        = phase,
                            .spinSpeed    = 0.0f
                        });

                    spawnPiece("ObeliskCrystal_" + tag,
                        {.position = {x, 9.55f, z}, .scale = {0.72f, 0.95f, 0.72f}},
                        mOctahedron, (k % 2 == 0) ? pGlass : pIridescent,
                        (k % 2 == 0) ? matSapphireGlass : matIridescent,
                        false, false, true)
                        .set<LevitateMotion>({
                            .basePosition = {x, 9.55f, z},
                            .amplitude    = 0.42f,
                            .frequency    = 1.25f,
                            .phase        = phase + 0.6f,
                            .spinSpeed    = 1.15f * static_cast<float>(side)
                        });

                    // Low hover beacons along causeway edge
                    spawnPiece("CausewayBeacon_" + tag,
                        {.position = {static_cast<float>(side) * 4.55f, 0.95f, z - 1.5f}},
                        mBeaconCrystal, pEmissive,
                        ((k + (side > 0 ? 1 : 0)) % 2 == 0) ? matCyanRune : matGoldRune,
                        false, false, false, false)
                        .set<LevitateMotion>({
                            .basePosition = {static_cast<float>(side) * 4.55f, 0.95f, z - 1.5f},
                            .amplitude    = 0.16f,
                            .frequency    = 2.1f,
                            .phase        = phase,
                            .spinSpeed    = 1.8f
                        });
                }
            }

            // -----------------------------------------------------------------
            // 4. Zone B: The 12-Blade Mechanical Iris Portal at (0, 4.8, 24.0)
            // -----------------------------------------------------------------
            const glm::vec3 portalCenter(0.0f, 4.8f, 24.0f);
            const glm::quat faceZ = glm::angleAxis(PI * 0.5f, glm::vec3(1.0f, 0.0f, 0.0f));

            spawnPiece("PortalOuterHousing",
                {.position = portalCenter, .rotation = faceZ},
                mPortalRing, pMetal, matAntiqueGold, true);

            spawnPiece("PortalInnerGlow",
                {.position = portalCenter, .rotation = faceZ},
                mPortalGlowRing, pEmissive, matCyanRune, true, false, false, false);

            // Counter-rotating dichroic outer gear collar around the Iris Portal
            spawnPiece("PortalGearRing",
                {.position = portalCenter, .rotation = faceZ},
                mPortalGear, pIridescent, matIridescent, false)
                .set<SpinMotion>({
                    .axisA        = {0.0f, 0.0f, 1.0f},
                    .speedA       = 0.42f,
                    .baseRotation = faceZ
                });

            // 12 overlapping mechanical aperture blades (alternate subtle Z stagger to prevent coplanar Z-fighting!)
            for (int b = 0; b < 12; ++b) {
                const float ang = (2.0f * PI * static_cast<float>(b)) / 12.0f;
                const float zOff = (b % 2 == 0) ? -0.14f : 0.14f;
                spawnPiece("IrisBlade_" + std::to_string(b),
                    {.position = portalCenter + glm::vec3(std::cos(ang) * 4.55f, std::sin(ang) * 4.55f, zOff)},
                    mIrisBlade, pMetal, (b % 3 == 0) ? matAntiqueGold : matDarkTitanium, false)
                    .set<IrisBlade>({
                        .portalCenter   = portalCenter,
                        .mountRadius    = 4.55f,
                        .baseAngleRad   = ang,
                        .zOffset        = zOff,
                        .closedSwingRad = 0.08f,
                        .openSwingRad   = 1.18f
                    });
            }

            // -----------------------------------------------------------------
            // 5. Zone C: Central Sanctuary, Astral Gyroscope & Refracting Heart
            // -----------------------------------------------------------------
            spawnPiece("SanctuaryZiggurat", {.position = {0.0f, 0.0f, 0.0f}},
                mZiggurat, pMetal, matDarkTitanium, true);

            spawnPiece("AltarGlowRing", {.position = {0.0f, 2.24f, 0.0f}},
                mAltarGlowRing, pEmissive, matCyanRune, true, false, false, false);

            const glm::vec3 gyroCenter(0.0f, 8.2f, 0.0f);

            // Outer Gold Astrolabe Gear Ring (r = 7.25)
            spawnPiece("GyroOuterGear", {.position = gyroCenter},
                mGyroOuter, pMetal, matAntiqueGold, false)
                .set<SpinMotion>({
                    .axisA  = {0.0f, 1.0f, 0.0f}, .speedA =  0.38f,
                    .axisB  = {1.0f, 0.0f, 0.3f}, .speedB =  0.26f
                });

            // Middle Dichroic Iridescent Gimbal Ring (r = 5.20)
            spawnPiece("GyroMidIridescent", {.position = gyroCenter},
                mGyroMid, pIridescent, matIridescent, false)
                .set<SpinMotion>({
                    .axisA  = {0.0f, 0.0f, 1.0f}, .speedA = -0.62f,
                    .axisB  = {0.0f, 1.0f, 0.0f}, .speedB =  0.44f,
                    .phase  = 0.8f
                });

            // Inner Glowing Energy Conduit Ring (r = 3.98)
            spawnPiece("GyroInnerRune", {.position = gyroCenter},
                mGyroInner, pEmissive, matCyanRune, false, false, false, false)
                .set<SpinMotion>({
                    .axisA  = {1.0f, 0.2f, 0.0f}, .speedA =  0.95f,
                    .axisB  = {0.0f, 1.0f, 0.2f}, .speedB = -0.52f,
                    .phase  = 1.6f
                });

            // Open Geodesic Gold Cage (r = 2.92) — rays pass right through triangular windows!
            spawnPiece("GyroGeodesicCage", {.position = gyroCenter},
                mGeodesicCage, pMetal, matAntiqueGold, false)
                .set<SpinMotion>({
                    .axisA  = {0.2f, 1.0f, -0.15f}, .speedA = -0.34f,
                    .axisB  = {1.0f, 0.0f,  0.35f}, .speedB =  0.22f
                });

            // Hero Optical Refracting Crystal Merkaba (Snell + Beer-Lambert + TIR!)
            spawnPiece("AstralMerkabaCore", {.position = gyroCenter},
                mMerkaba, pGlass, matSapphireGlass, false, false, true)
                .set<SpinMotion>({
                    .axisA  = {0.0f, 1.0f, 0.0f}, .speedA = 0.72f,
                    .axisB  = {0.4f, 0.0f, 0.9f}, .speedB = 0.45f
                });

            // Molten Gold Pulsing Inner Plasma Core visible REFRACTED inside the Merkaba!
            spawnPiece("AstralPlasmaHeart", {.position = gyroCenter},
                mDodecahedron, pEmissive, matGoldRune, false, false, false, false)
                .set<SpinMotion>({
                    .axisA  = {0.3f, 1.0f, 0.2f}, .speedA = -1.35f
                })
                .set<PulseScale>({
                    .baseScale = {1.0f, 1.0f, 1.0f},
                    .amplitude = 0.10f,
                    .frequency = 2.8f
                });

            // 12 Orbiting Optical Crystal Prisms & Dichroic Icosahedra around the Gyroscope
            for (int i = 0; i < 12; ++i) {
                const float phase = (2.0f * PI * static_cast<float>(i)) / 12.0f;
                const bool isPrism = (i % 2 == 0);
                const bool isSapphire = (i % 4 == 0);
                const float r = isPrism ? 8.3f : 9.4f;

                spawnPiece("OrbitCrystal_" + std::to_string(i),
                    {.position = gyroCenter + glm::vec3(std::cos(phase) * r, 0.0f, std::sin(phase) * r)},
                    isPrism ? mCrystalPrism : mIcosahedron,
                    isPrism ? pGlass : pIridescent,
                    isPrism ? (isSapphire ? matSapphireGlass : matAmethystGlass) : matIridescent,
                    false, false, isPrism)
                    .set<OrbitMotion>({
                        .center        = {0.0f, isPrism ? 8.0f : 9.4f, 0.0f},
                        .radius        = r,
                        .speed         = isPrism ? 0.34f : -0.26f,
                        .phase         = phase,
                        .bobAmplitude  = isPrism ? 1.45f : 1.95f,
                        .bobFreq       = isPrism ? 0.85f : 1.15f,
                        .tiltX         = isPrism ? 0.18f : -0.24f,
                        .tiltZ         = isPrism ? -0.14f : 0.20f,
                        .selfSpinAxis  = glm::normalize(glm::vec3(0.35f, 1.0f, (i % 3 == 0) ? 0.4f : -0.35f)),
                        .selfSpinSpeed = isPrism ? 0.85f : 1.25f
                    });
            }

            // 6 Sacred-Geometry Alpha-Cutout Filigree Screens around Sanctuary (r = 18.2, clears camera path!)
            const float filigreeAnglesDeg[6] = {42.0f, 90.0f, 138.0f, -138.0f, -90.0f, -42.0f};
            for (int f = 0; f < 6; ++f) {
                const float rad = glm::radians(filigreeAnglesDeg[f]);
                const float r = 18.2f;
                const glm::vec3 pos(std::sin(rad) * r, 4.6f, std::cos(rad) * r);
                const glm::quat rot = glm::angleAxis(rad, glm::vec3(0.0f, 1.0f, 0.0f));

                spawnPiece("FiligreeScreen_" + std::to_string(f),
                    {.position = pos, .rotation = rot},
                    mFiligreePanel, pFiligree, matFiligree, true, true, true, true);
            }

            // 6 Colossal Perimeter Sanctuary Obelisks framing the outer octagon (r = 23.0)
            const float monolithAnglesDeg[6] = {55.0f, 102.0f, 148.0f, -148.0f, -102.0f, -55.0f};
            for (int m = 0; m < 6; ++m) {
                const float rad = glm::radians(monolithAnglesDeg[m]);
                const float r = 23.2f;
                const glm::vec3 pos(std::sin(rad) * r, 0.0f, std::cos(rad) * r);
                // Slight dramatic inward lean
                const glm::quat rot = glm::angleAxis(rad, glm::vec3(0.0f, 1.0f, 0.0f))
                                    * glm::angleAxis(glm::radians(-5.0f), glm::vec3(1.0f, 0.0f, 0.0f));
                spawnPiece("SanctuaryMonolith_" + std::to_string(m),
                    {.position = pos, .rotation = rot},
                    mColossalObelisk, pMetal, (m % 2 == 0) ? matDarkTitanium : matAntiqueGold, true);
            }

            // -----------------------------------------------------------------
            // 6. Zone D: The Double-Helix Crystal Spire & Crown at (0, 0, -26)
            // -----------------------------------------------------------------
            const glm::vec3 spireBase(0.0f, 0.4f, -26.0f);

            // Intertwined Twin Helical Ribbons (Gold Metal + Glowing Cyan-Magenta Energy)
            spawnPiece("SpireHelixGold", {.position = spireBase},
                mHelixRibbon, pMetal, matAntiqueGold, false)
                .set<SpinMotion>({
                    .axisA  = {0.0f, 1.0f, 0.0f}, .speedA = 0.28f
                });

            spawnPiece("SpireHelixEnergy",
                {.position = spireBase, .rotation = glm::angleAxis(PI, glm::vec3(0.0f, 1.0f, 0.0f))},
                mHelixRibbon, pEmissive, matMagentaRune, false, false, false, false)
                .set<SpinMotion>({
                    .axisA        = {0.0f, 1.0f, 0.0f},
                    .speedA       = 0.28f,
                    .baseRotation = glm::angleAxis(PI, glm::vec3(0.0f, 1.0f, 0.0f))
                });

            // 5 Levitating Refracting Crystal Core Segments rising inside the Double-Helix
            for (int c = 0; c < 5; ++c) {
                const float y = 4.2f + static_cast<float>(c) * 4.8f;
                const bool isGlass = (c % 2 == 0);
                const float s = 1.25f - static_cast<float>(c) * 0.08f;
                spawnPiece("SpireCrystal_" + std::to_string(c),
                    {.position = {0.0f, y, -26.0f}, .scale = {s, s * 1.15f, s}},
                    isGlass ? mCrystalPrism : mMerkaba,
                    isGlass ? pGlass : pIridescent,
                    isGlass ? ((c == 2) ? matAmethystGlass : matSapphireGlass) : matIridescent,
                    false, false, isGlass)
                    .set<LevitateMotion>({
                        .basePosition = {0.0f, y, -26.0f},
                        .amplitude    = 0.55f,
                        .frequency    = 1.1f + 0.15f * static_cast<float>(c),
                        .phase        = static_cast<float>(c) * 1.1f,
                        .spinSpeed    = (c % 2 == 0 ? 0.9f : -1.1f)
                    });
            }

            // Crown Halo Rings at top of Spire framing the Astral Eclipse
            const glm::vec3 crownCenter(0.0f, 26.2f, -26.0f);
            spawnPiece("SpireCrownOuter", {.position = crownCenter},
                mCrownHalo, pIridescent, matIridescent, false)
                .set<SpinMotion>({
                    .axisA = {0.25f, 1.0f, 0.15f}, .speedA = 0.48f,
                    .axisB = {1.0f, 0.0f, 0.0f},   .speedB = 0.22f
                });

            spawnPiece("SpireCrownInner", {.position = crownCenter, .scale = {0.72f, 0.72f, 0.72f}},
                mGyroInner, pEmissive, matGoldRune, false, false, false, false)
                .set<SpinMotion>({
                    .axisA = {-0.2f, 1.0f, 0.3f}, .speedA = -0.82f
                });

            // Distant Outer Astral Archipelago: 10 floating monolith spires & tilted cosmic rings
            // suspended across the abyss horizon for cinematic scale and parallax depth!
            for (int h = 0; h < 10; ++h) {
                const float ang = (2.0f * PI * static_cast<float>(h)) / 10.0f + 0.22f;
                const float dist = (h % 2 == 0) ? 54.0f : 68.0f;
                const float yBase = (h % 3 == 0) ? -4.0f : ((h % 3 == 1) ? 4.5f : -9.5f);
                const float sc = (h % 2 == 0) ? 1.55f : 2.15f;
                const glm::vec3 pos(std::sin(ang) * dist, yBase, std::cos(ang) * dist - 8.0f);
                const glm::quat lean = glm::angleAxis(ang, glm::vec3(0.0f, 1.0f, 0.0f))
                                     * glm::angleAxis(glm::radians((h % 2 == 0) ? -8.0f : 11.0f), glm::vec3(1.0f, 0.0f, 0.0f));

                spawnPiece("HorizonMonolith_" + std::to_string(h),
                    {.position = pos, .rotation = lean, .scale = {sc, sc * 1.25f, sc}},
                    mColossalObelisk, pMetal, (h % 2 == 0) ? matDarkTitanium : matAntiqueGold, true);

                if (h % 2 == 0) {
                    const glm::vec3 haloPos = pos + glm::vec3(0.0f, 18.0f * sc * 0.72f, 0.0f);
                    spawnPiece("HorizonHalo_" + std::to_string(h),
                        {.position = haloPos, .scale = {1.35f, 1.35f, 1.35f}},
                        mCrownHalo, (h % 4 == 0) ? pIridescent : pEmissive,
                        (h % 4 == 0) ? matIridescent : matCyanRune, false, false, false, false)
                        .set<SpinMotion>({
                            .axisA = {0.3f, 1.0f, -0.2f}, .speedA = (h % 4 == 0 ? 0.18f : -0.22f),
                            .phase = static_cast<float>(h) * 0.9f
                        });
                }
            }

            // -----------------------------------------------------------------
            // 7. Cinematic 7-Light Hardware Ray-Traced Lighting Rig
            // -----------------------------------------------------------------
            // 7.1 Directional Astral Eclipse Key Light (aligned with demo_sky.rmiss eclipse!)
            // Directional lights shine along transform -Z (so L toward light is +Z).
            const glm::vec3 eclipseL = glm::normalize(glm::vec3(-0.24f, 0.25f, -0.94f));
            const glm::quat eclipseRot = glm::rotation(glm::vec3(0.0f, 0.0f, 1.0f), eclipseL);
            auto sunLight = world.entity("EclipseKeyLight")
                .add<Component::TransformGpu>()
                .add<Component::Static>()
                .set<Component::Transform>({.position = {0.0f, 40.0f, 0.0f}, .rotation = eclipseRot});
            sunLight.child().set<Component::Light>({
                .type        = LightType::Directional,
                .color       = {1.00f, 0.78f, 0.48f},
                .intensity   = 3.4f,
                .castShadows = true
            });

            // 7.2 Tesseract Heart Point Light (casts radial geodesic & filigree shadows!)
            auto coreLight = world.entity("TesseractCoreLight")
                .add<Component::TransformGpu>()
                .add<Component::Static>()
                .set<Component::Transform>({.position = gyroCenter});
            coreLight.child().set<Component::Light>({
                .type        = LightType::Point,
                .color       = {1.00f, 0.80f, 0.42f},
                .intensity   = 230.0f,
                .range       = 46.0f,
                .castShadows = true
            });

            // 7.3 Iris Portal Electric Cyan Light (shines through opening blades onto Mirror Causeway!)
            auto portalLight = world.entity("IrisPortalLight")
                .add<Component::TransformGpu>()
                .add<Component::Static>()
                .set<Component::Transform>({.position = {0.0f, 5.2f, 22.8f}});
            portalLight.child().set<Component::Light>({
                .type        = LightType::Point,
                .color       = {0.22f, 0.86f, 1.00f},
                .intensity   = 175.0f,
                .range       = 42.0f,
                .castShadows = true
            });

            // 7.4 Causeway Warm Architectural Fill
            auto causewayLight = world.entity("CausewayWarmLight")
                .add<Component::TransformGpu>()
                .add<Component::Static>()
                .set<Component::Transform>({.position = {0.0f, 8.2f, 43.0f}});
            causewayLight.child().set<Component::Light>({
                .type        = LightType::Point,
                .color       = {1.00f, 0.72f, 0.36f},
                .intensity   = 105.0f,
                .range       = 40.0f,
                .castShadows = false
            });

            // 7.5 Double-Helix Spire Violet-Cyan Crown Light
            auto spireLight = world.entity("SpireCrownLight")
                .add<Component::TransformGpu>()
                .add<Component::Static>()
                .set<Component::Transform>({.position = {0.0f, 21.0f, -26.0f}});
            spireLight.child().set<Component::Light>({
                .type        = LightType::Point,
                .color       = {0.65f, 0.46f, 1.00f},
                .intensity   = 280.0f,
                .range       = 52.0f,
                .castShadows = true
            });

            // 7.6 & 7.7 Orbiting Dynamic Chromatic Sentinel Lights (sweep live highlights!)
            auto sentA = world.entity("SentinelLightCyan")
                .add<Component::TransformGpu>()
                .set<Component::Transform>({.position = {12.5f, 11.0f, 0.0f}})
                .set<OrbitMotion>({
                    .center       = {0.0f, 11.2f, 0.0f},
                    .radius       = 12.6f,
                    .speed        = 0.48f,
                    .phase        = 0.0f,
                    .bobAmplitude = 2.2f,
                    .bobFreq      = 0.9f
                });
            sentA.child().set<Component::Light>({
                .type        = LightType::Point,
                .color       = {0.18f, 0.88f, 1.00f},
                .intensity   = 145.0f,
                .range       = 38.0f,
                .castShadows = false
            });

            auto sentB = world.entity("SentinelLightMagenta")
                .add<Component::TransformGpu>()
                .set<Component::Transform>({.position = {-12.5f, 5.5f, 0.0f}})
                .set<OrbitMotion>({
                    .center       = {0.0f, 5.8f, 0.0f},
                    .radius       = 12.6f,
                    .speed        = 0.48f,
                    .phase        = PI,
                    .bobAmplitude = 1.6f,
                    .bobFreq      = 1.1f
                });
            sentB.child().set<Component::Light>({
                .type        = LightType::Point,
                .color       = {1.00f, 0.36f, 0.72f},
                .intensity   = 135.0f,
                .range       = 36.0f,
                .castShadows = false
            });
        }
    };

} // namespace LynnDemo
