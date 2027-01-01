#pragma once

#include "DemoComponents.hpp"
#include <shape/ProceduralShapes.hpp>
#include <proctex/ProcTex.hpp>
#include <cmath>
#include <functional>
#include <iostream>
#include <random>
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

        // Rigidly transforms a sculpted MeshData (pure rotation + translation, det=+1) to align cleanly with a bone grip!
        inline Lynn::Shape::MeshData transformSculptMesh(Lynn::Shape::MeshData mesh, const glm::mat4& xform) {
            const glm::mat3 rot(xform);
            for (auto& v : mesh.vertices) {
                v.position = glm::vec3(xform * glm::vec4(v.position, 1.0f));
                v.normal   = glm::normalize(rot * v.normal);
                const glm::vec3 t = glm::normalize(rot * glm::vec3(v.tangent));
                v.tangent  = glm::vec4(t, v.tangent.w);
            }
            return mesh;
        }

        // Generates a smooth tapered 6-sided flame/arcane wisp mesh (y in [0, height], uv.y = h in [0, 1])
        // designed for shared-asset GPU compute deformation via DeformPipe::FlameWisp!
        inline Lynn::Shape::MeshData createFlameWispMesh(float maxRadius = 0.068f, float height = 0.56f) {
            constexpr uint32_t kRings = 9u;
            constexpr uint32_t kSides = 6u;
            constexpr float kTwoPi = 6.28318530718f;

            Lynn::Shape::MeshData out{};
            out.vertices.reserve((kRings + 1u) * kSides + 2u);
            out.indices.reserve(kRings * kSides * 6u + kSides * 6u);

            // Bottom pole at y = 0
            Lynn::Vertex::Mesh bot{};
            bot.position = {0.0f, 0.0f, 0.0f};
            bot.normal   = {0.0f, -1.0f, 0.0f};
            bot.tangent  = {1.0f, 0.0f, 0.0f, 1.0f};
            bot.color    = {1.0f, 1.0f, 1.0f, 1.0f};
            bot.texCoord = {0.5f, 0.0f};
            const uint32_t botIdx = 0u;
            out.vertices.push_back(bot);

            for (uint32_t r = 1u; r < kRings; ++r) {
                const float h = static_cast<float>(r) / static_cast<float>(kRings);
                // Teardrop flame profile: swells quickly near base, tapers gracefully to sharp tongue tip
                const float profile = std::sin(std::pow(h, 0.62f) * 3.14159265f);
                const float rad = std::max(maxRadius * profile, 0.004f);
                const float y = h * height;

                for (uint32_t s = 0u; s < kSides; ++s) {
                    const float a = (kTwoPi * static_cast<float>(s)) / static_cast<float>(kSides);
                    const float ca = std::cos(a);
                    const float sa = std::sin(a);
                    Lynn::Vertex::Mesh v{};
                    v.position = {ca * rad, y, sa * rad};
                    v.normal   = glm::normalize(glm::vec3(ca, 0.15f, sa));
                    v.tangent  = {-sa, 0.0f, ca, 1.0f};
                    v.color    = {1.0f, 1.0f, 1.0f, 1.0f};
                    v.texCoord = {static_cast<float>(s) / static_cast<float>(kSides), h};
                    out.vertices.push_back(v);
                }
            }

            // Top flame tip at y = height
            Lynn::Vertex::Mesh top{};
            top.position = {0.0f, height, 0.0f};
            top.normal   = {0.0f, 1.0f, 0.0f};
            top.tangent  = {1.0f, 0.0f, 0.0f, 1.0f};
            top.color    = {1.0f, 1.0f, 1.0f, 1.0f};
            top.texCoord = {0.5f, 1.0f};
            const uint32_t topIdx = static_cast<uint32_t>(out.vertices.size());
            out.vertices.push_back(top);

            auto ringIdx = [&](uint32_t r, uint32_t s) -> uint32_t {
                return 1u + (r - 1u) * kSides + (s % kSides);
            };

            // Bottom cap (outward CCW)
            for (uint32_t s = 0u; s < kSides; ++s) {
                out.indices.push_back(botIdx);
                out.indices.push_back(ringIdx(1u, s));
                out.indices.push_back(ringIdx(1u, s + 1u));
            }
            // Side quads
            for (uint32_t r = 1u; r + 1u < kRings; ++r) {
                for (uint32_t s = 0u; s < kSides; ++s) {
                    const uint32_t i00 = ringIdx(r,      s);
                    const uint32_t i10 = ringIdx(r,      s + 1u);
                    const uint32_t i01 = ringIdx(r + 1u, s);
                    const uint32_t i11 = ringIdx(r + 1u, s + 1u);
                    out.indices.push_back(i00);
                    out.indices.push_back(i01);
                    out.indices.push_back(i10);
                    out.indices.push_back(i10);
                    out.indices.push_back(i01);
                    out.indices.push_back(i11);
                }
            }
            // Top cap (outward CCW)
            for (uint32_t s = 0u; s < kSides; ++s) {
                out.indices.push_back(ringIdx(kRings - 1u, s));
                out.indices.push_back(topIdx);
                out.indices.push_back(ringIdx(kRings - 1u, s + 1u));
            }
            return out;
        }

        // Clones a loaded Skeleton prefab with ZERO duplicate GPU geometry or animation VRAM,
        // allowing each elemental variant to override per-submesh SkeletonMesh pipelines & Materials!
        inline flecs::entity cloneThemedSkeletonPrefab(
            flecs::world& world,
            flecs::entity basePrefab,
            const std::string& variantPrefabName,
            const std::function<void(uint32_t, const std::string&, Lynn::Component::SkeletonMesh&, Lynn::Component::Material&)>& styleFn) {
            Lynn::Assets::ScopedRootScope root(world);
            flecs::entity variant = world.entity(variantPrefabName.c_str())
                .add(flecs::Prefab)
                .add<Lynn::Component::TransformGpu>()
                .set<Lynn::Component::Skeleton>(basePrefab.get<Lynn::Component::Skeleton>());

            uint32_t subIdx = 0u;
            basePrefab.children([&](flecs::entity child) {
                if (!child.has<Lynn::Component::SkeletonMesh>() || !child.has<Lynn::Component::Material>()) return;
                Lynn::Component::SkeletonMesh sm  = child.get<Lynn::Component::SkeletonMesh>();
                Lynn::Component::Material     mat = child.get<Lynn::Component::Material>();
                const std::string cname = child.name().c_str();
                styleFn(subIdx, cname, sm, mat);

                const std::string dstName = variantPrefabName + "::Sub_" + std::to_string(subIdx);
                world.entity(dstName.c_str())
                    .child_of(variant)
                    .set<Lynn::Component::SkeletonMesh>(sm)
                    .set<Lynn::Component::Material>(mat);
                ++subIdx;
            });
            return variant;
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
                .maxBounces                     = 7u,
                .samplesPerPixel                = 1u,
                .exposure                       = 1.04f,
                .bloomIntensity                 = opts.bloomEnabled ? 0.22f : 0.0f,
                .bloomThreshold                 = 1.28f,
                .enableLod                      = opts.enableLod,
                .enableDistanceCulling          = true,
                .enableStaggeredSkeletonUpdates = false,
                .lodBias                        = 0.0f,
                .lodErrorPixels                 = 1.5f,
                .lodHysteresis                  = 0.12f,
                .lodDebugMode                   = static_cast<LodDebugMode>(std::min(opts.lodDebugMode, 4u))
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

            // -----------------------------------------------------------------
            // 8. Walking Elemental Sovereigns (Kings), Archmages (Wizards) &
            //    Pure-ECS Particle Systems (Component::Mesh + Shared Deformer!)
            // -----------------------------------------------------------------
            if (opts.characterCount > 0u) {
                // 8.1 Register 4 Spectacular Elemental SkeletonPipes + 2 Fast Particle MeshPipes + 1 Shared FlameWisp DeformPipe
                auto pDiamond = Assets::registerSkeletonPipe(world, "SkeletonPipe::BrilliantDiamond", {
                    .closestHitShader = "shader/demo_brilliant_diamond.rchit.spv",
                    .twoSided         = true
                });
                auto pSolarFire = Assets::registerSkeletonPipe(world, "SkeletonPipe::SolarFire", {
                    .closestHitShader = "shader/demo_solar_fire.rchit.spv"
                });
                auto pGlacialIce = Assets::registerSkeletonPipe(world, "SkeletonPipe::GlacialIce", {
                    .closestHitShader = "shader/demo_glacial_ice.rchit.spv",
                    .twoSided         = true
                });
                auto pAstralNebula = Assets::registerSkeletonPipe(world, "SkeletonPipe::AstralNebula", {
                    .closestHitShader = "shader/demo_astral_nebula.rchit.spv"
                });
                auto pParticleEmber = Assets::registerMeshPipe(world, "MeshPipe::ParticleEmber", {
                    .closestHitShader = "shader/demo_particle_ember.rchit.spv"
                });
                auto pParticleCrystal = Assets::registerMeshPipe(world, "MeshPipe::ParticleCrystal", {
                    .closestHitShader = "shader/demo_particle_crystal.rchit.spv",
                    .twoSided         = true
                });
                auto dpFlameWisp = Assets::registerDeformPipe(world, "DeformPipe::FlameWisp", {
                    .computeShader    = "shader/demo_deform_wisp.comp.spv",
                    .recomputeNormals = true
                });

                // 8.2 Register compact particle & rigid bone-prop procedural geometries
                auto wispMesh = Detail::createFlameWispMesh(0.072f, 0.62f);
                auto mFlameWisp = Assets::registerMeshGeometry(
                    world, "Mesh::FlameWisp", std::move(wispMesh.vertices), std::move(wispMesh.indices), true);
                {
                    Component::DeformPass wispPass{};
                    wispPass.pipe = dpFlameWisp;
                    wispPass.params[0] = {0.095f, 2.8f, 4.8f, 0.24f};
                    wispPass.params[1] = {0.060f, 6.8f, 0.0f, 0.0f};
                    mFlameWisp.set<Component::Deformer>({
                        .passes  = {wispPass},
                        .enabled = true
                    });
                }

                auto mSparkOcta   = Detail::registerProcMesh(world, "Mesh::SparkOcta",
                    Proc::createOctahedron(1.0f, true));
                auto mIceShard    = Detail::registerProcMesh(world, "Mesh::IceShard",
                    Proc::createCrystalPrism(6u, 0.34f, 0.95f, 0.65f));
                auto mDiamondMote = Detail::registerProcMesh(world, "Mesh::DiamondMote",
                    Proc::createStellatedOctahedron(0.85f, 1.0f));

                // Sculpted Royal Weapons & Off-Hand Regalia aligned precisely to King.gltf Wrist.R & Wrist.L bone frames!
                // Wrist.R: +Y = down into palm, -X = straight forward out of closed fist -> rotate(+90 deg Z) + palm offset!
                // Wrist.L: +Y = down along fingers, +Z = outward left normal -> rotate(180 deg Z) aligns shield/orb upright!
                const glm::mat4 kingRightHandXf =
                    glm::translate(glm::mat4(1.0f), {0.0f, 0.105f, 0.0f}) *
                    glm::rotate(glm::mat4(1.0f), PI * 0.5f, {0.0f, 0.0f, 1.0f});
                const glm::mat4 kingLeftShieldXf =
                    glm::translate(glm::mat4(1.0f), {0.0f, 0.045f, 0.068f}) *
                    glm::rotate(glm::mat4(1.0f), PI, {0.0f, 0.0f, 1.0f});
                const glm::mat4 kingLeftOrbXf =
                    glm::translate(glm::mat4(1.0f), {0.0f, 0.115f, 0.055f}) *
                    glm::rotate(glm::mat4(1.0f), PI, {0.0f, 0.0f, 1.0f});

                auto mKingGreatsword = Detail::registerProcMesh(world, "Mesh::KingRoyalGreatsword",
                    Detail::transformSculptMesh(Proc::createRoyalGreatsword(0.88f), kingRightHandXf));
                auto mKingWarhammer  = Detail::registerProcMesh(world, "Mesh::KingSolarWarhammer",
                    Detail::transformSculptMesh(Proc::createSolarWarhammer(0.88f), kingRightHandXf));
                auto mKingBattleAxe  = Detail::registerProcMesh(world, "Mesh::KingGlacialBattleAxe",
                    Detail::transformSculptMesh(Proc::createGlacialBattleAxe(0.88f), kingRightHandXf));
                auto mKingScepter    = Detail::registerProcMesh(world, "Mesh::KingAstralScepter",
                    Detail::transformSculptMesh(Proc::createAstralScepter(0.90f), kingRightHandXf));
                auto mKingKiteShield = Detail::registerProcMesh(world, "Mesh::KingRoyalKiteShield",
                    Detail::transformSculptMesh(Proc::createRoyalKiteShield(0.92f), kingLeftShieldXf));
                auto mKingRoyalOrb   = Detail::registerProcMesh(world, "Mesh::KingRoyalOrb",
                    Detail::transformSculptMesh(Proc::createRoyalOrb(0.88f), kingLeftOrbXf));

                // 8.3 Load King.gltf and Wizard.glb ONCE each (shared SkeletonAsset & Cluster-DAG VRAM!)
                auto pfBaseKing = Assets::loadSkeletonModel(
                    world, "DemoKing", "asset/skeleton/King.gltf", "DemoSkel::", "SkeletonPipe::BrilliantDiamond", 30.0f);
                auto pfBaseWiz = Assets::loadSkeletonModel(
                    world, "DemoWizard", "asset/skeleton/Wizard.glb", "DemoSkel::", "SkeletonPipe::AstralNebula", 30.0f);

                // Build Ultra-Smooth Multi-Layer AnimationGraphs:
                // Every layer uses base == "Locomotion" AND onFinish == "Locomotion" with generous blendIn/blendOut!
                // Result: exact 0.000-degree pose continuity on BOTH entry and exit — ZERO end-of-clip jump!
                auto& animLib = Core::GetAnimationLibrary(world);
                animLib.createMaskFromNode("DemoKing::UpperBody",   "DemoKing",   "Torso");
                animLib.createMaskFromNode("DemoKing::RightArm",    "DemoKing",   "Shoulder.R");
                animLib.createMaskFromNode("DemoWizard::UpperBody", "DemoWizard", "Torso");
                animLib.createMaskFromNode("DemoWizard::RightArm",  "DemoWizard", "Shoulder.R");

                // 15-state King graph (<= MAX_ANIMATION_STATES=16)
                AnimationGraphBuilder(world, "DemoKingGraph", "DemoKing")
                    .blend1D("Locomotion", "speed", {{"Idle_Sword", 0.0f}, {"Walk", 0.48f}, {"Run", 1.0f}})
                    .clip("Clip_Slash",    "Sword_Slash", false)
                    .clip("Clip_Wave",     "Wave",        false)
                    .clip("Clip_Interact", "Interact",    false)
                    .clip("Clip_Kick",     "Kick_Right",  false)
                    .clip("Clip_Punch",    "Punch_Right", false)
                    .clip("Clip_Roll",     "Roll",        false)
                    .layer("WalkSlash",    "Clip_Slash",    "Locomotion", "DemoKing::UpperBody", 0.20f, 0.26f, "Locomotion")
                    .layer("WalkWave",     "Clip_Wave",     "Locomotion", "DemoKing::RightArm",  0.22f, 0.28f, "Locomotion")
                    .layer("HeroSalute",   "Clip_Wave",     "Locomotion", "",                    0.26f, 0.36f, "Locomotion")
                    .layer("HeroSlash",    "Clip_Slash",    "Locomotion", "",                    0.22f, 0.32f, "Locomotion")
                    .layer("HeroInteract", "Clip_Interact", "Locomotion", "",                    0.24f, 0.32f, "Locomotion")
                    .layer("HeroKick",     "Clip_Kick",     "Locomotion", "",                    0.20f, 0.30f, "Locomotion")
                    .layer("HeroPunch",    "Clip_Punch",    "Locomotion", "",                    0.18f, 0.28f, "Locomotion")
                    .layer("HeroRoll",     "Clip_Roll",     "Locomotion", "",                    0.20f, 0.32f, "Locomotion")
                    .start("Locomotion")
                    .build();

                // 15-state Wizard graph (<= MAX_ANIMATION_STATES=16)
                AnimationGraphBuilder(world, "DemoWizardGraph", "DemoWizard")
                    .blend1D("Locomotion", "speed", {{"Idle_Weapon", 0.0f}, {"Walk", 0.48f}, {"Run_Weapon", 1.0f}})
                    .clip("Clip_Spell1",   "Spell1",       false)
                    .clip("Clip_Spell2",   "Spell2",       false)
                    .clip("Clip_StaffAtk", "Staff_Attack", false)
                    .clip("Clip_PickUp",   "PickUp",       false)
                    .clip("Clip_Punch",    "Punch",        false)
                    .clip("Clip_Roll",     "Roll",         false)
                    .layer("WalkSpell1",   "Clip_Spell1",   "Locomotion", "DemoWizard::UpperBody", 0.22f, 0.28f, "Locomotion")
                    .layer("WalkStaff",    "Clip_StaffAtk", "Locomotion", "DemoWizard::RightArm",  0.18f, 0.24f, "Locomotion")
                    .layer("HeroSpell2",   "Clip_Spell2",   "Locomotion", "",                      0.26f, 0.36f, "Locomotion")
                    .layer("HeroSpell1",   "Clip_Spell1",   "Locomotion", "",                      0.24f, 0.34f, "Locomotion")
                    .layer("HeroStaff",    "Clip_StaffAtk", "Locomotion", "",                      0.18f, 0.28f, "Locomotion")
                    .layer("HeroPickUp",   "Clip_PickUp",   "Locomotion", "",                      0.24f, 0.32f, "Locomotion")
                    .layer("HeroPunch",    "Clip_Punch",    "Locomotion", "",                      0.18f, 0.26f, "Locomotion")
                    .layer("HeroRoll",     "Clip_Roll",     "Locomotion", "",                      0.20f, 0.30f, "Locomotion")
                    .start("Locomotion")
                    .build();

                const uint32_t kingWristR = Assets::skeletonNode(world, "DemoKing",   "Wrist.R");
                const uint32_t kingWristL = Assets::skeletonNode(world, "DemoKing",   "Wrist.L");
                const uint32_t wizFace    = Assets::skeletonNode(world, "DemoWizard", "Face");
                const uint32_t wizStaff   = Assets::skeletonNode(world, "DemoWizard", "Wizard_Staff");
                const uint32_t wizPadL    = Assets::skeletonNode(world, "DemoWizard", "ShoulderPad.L");
                const uint32_t wizPadR    = Assets::skeletonNode(world, "DemoWizard", "ShoulderPad.R");
                const uint32_t wizPouch   = Assets::skeletonNode(world, "DemoWizard", "Pouch");

                // 8.4 Curated Elemental Materials for each Theme
                Component::Material matWhiteDiamond{};
                matWhiteDiamond.albedo       = {0.94f, 0.98f, 1.00f, 1.0f};
                matWhiteDiamond.roughness    = 0.03f;
                matWhiteDiamond.metallic     = 0.0f;
                matWhiteDiamond.ior          = 2.417f;
                matWhiteDiamond.reflectivity = 0.98f;

                Component::Material matSapphireDiamond = matWhiteDiamond;
                matSapphireDiamond.albedo = {0.52f, 0.84f, 1.00f, 1.0f};
                matSapphireDiamond.ior    = 2.38f;

                Component::Material matMagmaArmor{};
                matMagmaArmor.albedo       = {1.00f, 0.72f, 0.32f, 1.0f};
                matMagmaArmor.roughness    = 0.18f;
                matMagmaArmor.metallic     = 0.85f; // >= 0.45 selects Molten Obsidian Armor mode in demo_solar_fire.rchit!
                matMagmaArmor.reflectivity = 0.75f;

                Component::Material matInfernoRobe{};
                matInfernoRobe.albedo       = {1.00f, 0.82f, 0.45f, 1.0f};
                matInfernoRobe.roughness    = 0.35f;
                matInfernoRobe.metallic     = 0.12f; // < 0.45 selects Living Inferno Flame Robe mode!
                matInfernoRobe.reflectivity = 0.25f;

                Component::Material matGlacialIce{};
                matGlacialIce.albedo       = {0.62f, 0.94f, 1.00f, 1.0f};
                matGlacialIce.roughness    = 0.07f;
                matGlacialIce.metallic     = 0.0f;
                matGlacialIce.ior          = 1.31f;
                matGlacialIce.reflectivity = 0.92f;

                Component::Material matDeepIce = matGlacialIce;
                matDeepIce.albedo = {0.38f, 0.80f, 1.00f, 1.0f};

                Component::Material matAstralCloak{};
                matAstralCloak.albedo       = {0.32f, 0.65f, 1.00f, 1.0f};
                matAstralCloak.roughness    = 0.22f;
                matAstralCloak.metallic     = 0.45f;
                matAstralCloak.reflectivity = 0.72f;

                Component::Material matFireRune = matGoldRune;
                matFireRune.albedo   = {1.00f, 0.46f, 0.12f, 1.0f};
                matFireRune.emission = {3.80f, 1.25f, 0.18f, 1.0f};

                Component::Material matIceRune = matCyanRune;
                matIceRune.albedo   = {0.45f, 0.95f, 1.00f, 1.0f};
                matIceRune.emission = {0.42f, 2.35f, 3.10f, 1.0f};

                Component::Material matDiamondRune{};
                matDiamondRune.albedo   = {0.96f, 0.98f, 1.00f, 1.0f};
                matDiamondRune.emission = {2.55f, 2.75f, 3.20f, 1.0f};

                // Particle HDR & crystal materials
                Component::Material matEmberFire{};
                matEmberFire.albedo   = {1.00f, 0.55f, 0.10f, 1.0f};
                matEmberFire.emission = {4.60f, 1.55f, 0.22f, 1.0f};

                Component::Material matEmberGold{};
                matEmberGold.albedo   = {1.00f, 0.85f, 0.35f, 1.0f};
                matEmberGold.emission = {3.80f, 2.65f, 0.65f, 1.0f};

                Component::Material matEmberFrost{};
                matEmberFrost.albedo   = {0.42f, 0.95f, 1.00f, 1.0f};
                matEmberFrost.emission = {0.55f, 2.85f, 3.90f, 1.0f};

                Component::Material matEmberAstralCyan{};
                matEmberAstralCyan.albedo   = {0.20f, 0.92f, 1.00f, 1.0f};
                matEmberAstralCyan.emission = {0.35f, 2.95f, 4.10f, 1.0f};

                Component::Material matEmberAstralMag{};
                matEmberAstralMag.albedo   = {1.00f, 0.32f, 0.88f, 1.0f};
                matEmberAstralMag.emission = {3.40f, 0.55f, 3.60f, 1.0f};

                Component::Material matShardIce{};
                matShardIce.albedo   = {0.58f, 0.94f, 1.00f, 1.0f};
                matShardIce.emission = {0.14f, 0.45f, 0.72f, 1.0f};
                matShardIce.ior      = 1.31f;

                Component::Material matShardDiamond{};
                matShardDiamond.albedo   = {0.95f, 0.98f, 1.00f, 1.0f};
                matShardDiamond.emission = {0.28f, 0.32f, 0.40f, 1.0f};
                matShardDiamond.ior      = 2.42f;

                // 8.5 Create 4 Themed Wizard Prefabs & 4 Themed King Prefabs (ZERO duplicate VRAM!)
                auto makeWizardVariant = [&](const std::string& name, ElementalTheme theme) -> flecs::entity {
                    return Detail::cloneThemedSkeletonPrefab(world, pfBaseWiz, name,
                        [&](uint32_t, const std::string&, Component::SkeletonMesh& sm, Component::Material& mat) {
                            // Clear untextured default indices so custom RT shaders drive every surface cleanly
                            mat = Component::Material{};
                            if (sm.nodeIndex == UINT32_MAX) {
                                // Main hooded wizard robe (skinned!)
                                switch (theme) {
                                    case ElementalTheme::BrilliantDiamond:
                                        sm.pipeline = pDiamond; sm.twoSided = true; mat = matWhiteDiamond; break;
                                    case ElementalTheme::SolarFire:
                                        sm.pipeline = pSolarFire; sm.twoSided = false; mat = matInfernoRobe; break;
                                    case ElementalTheme::GlacialIce:
                                        sm.pipeline = pGlacialIce; sm.twoSided = true; mat = matGlacialIce; break;
                                    case ElementalTheme::AstralNebula:
                                        sm.pipeline = pAstralNebula; sm.twoSided = false; mat = matAstralCloak; break;
                                }
                            } else if (sm.nodeIndex == wizFace) {
                                // Sculpted elemental visage (crisp form + specular/optical shading without flat bloom washout!)
                                switch (theme) {
                                    case ElementalTheme::BrilliantDiamond:
                                        sm.pipeline = pDiamond; sm.twoSided = true; mat = matSapphireDiamond; break;
                                    case ElementalTheme::SolarFire:
                                        sm.pipeline = pSolarFire; mat = matMagmaArmor; break;
                                    case ElementalTheme::GlacialIce:
                                        sm.pipeline = pGlacialIce; sm.twoSided = true; mat = matDeepIce; break;
                                    case ElementalTheme::AstralNebula:
                                        sm.pipeline = pIridescent; mat = matIridescent; break;
                                }
                            } else if (sm.nodeIndex == wizStaff) {
                                // Elemental Power Staff!
                                switch (theme) {
                                    case ElementalTheme::BrilliantDiamond:
                                        sm.pipeline = pDiamond; sm.twoSided = true; mat = matSapphireDiamond; break;
                                    case ElementalTheme::SolarFire:
                                        sm.pipeline = pEmissive; mat = matFireRune; break;
                                    case ElementalTheme::GlacialIce:
                                        sm.pipeline = pGlacialIce; sm.twoSided = true; mat = matDeepIce; break;
                                    case ElementalTheme::AstralNebula:
                                        sm.pipeline = pEmissive; mat = matMagentaRune; break;
                                }
                            } else if (sm.nodeIndex == wizPadL || sm.nodeIndex == wizPadR) {
                                // Pauldrons in high-contrast iridescent / diamond / gold trim
                                switch (theme) {
                                    case ElementalTheme::BrilliantDiamond: sm.pipeline = pIridescent; mat = matIridescent;   break;
                                    case ElementalTheme::SolarFire:        sm.pipeline = pMetal;      mat = matAntiqueGold;  break;
                                    case ElementalTheme::GlacialIce:       sm.pipeline = pDiamond; sm.twoSided = true; mat = matSapphireDiamond; break;
                                    case ElementalTheme::AstralNebula:     sm.pipeline = pIridescent; mat = matIridescent;   break;
                                }
                            } else if (sm.nodeIndex == wizPouch) {
                                sm.pipeline = pMetal;
                                mat = matAntiqueGold;
                            } else {
                                sm.pipeline = pIridescent;
                                mat = matIridescent;
                            }
                        });
                };

                auto makeKingVariant = [&](const std::string& name, ElementalTheme theme) -> flecs::entity {
                    return Detail::cloneThemedSkeletonPrefab(world, pfBaseKing, name,
                        [&](uint32_t, const std::string&, Component::SkeletonMesh& sm, Component::Material& mat) {
                            // Identify King submesh role by its parsed glTF baseColor
                            const glm::vec3 c = glm::vec3(mat.albedo);
                            const bool isCrownGold = (c.r > 0.22f && c.g > 0.13f && c.b < 0.07f);
                            const bool isRoyalBlue = (c.b > c.r && c.b > c.g && c.b > 0.07f);
                            const bool isSkin      = (c.r > 0.50f && c.g > 0.34f && c.b > 0.18f && c.r > c.b * 1.8f);
                            const bool isHairWhite = (c.r > 0.45f && c.g > 0.45f && c.b > 0.45f);
                            const bool isEye       = (c.r < 0.05f && c.g < 0.03f && c.b < 0.02f);

                            if (isCrownGold) {
                                // Every King wears a blazing royal crown matching their element!
                                switch (theme) {
                                    case ElementalTheme::BrilliantDiamond:
                                        sm.pipeline = pDiamond; sm.twoSided = true; mat = matWhiteDiamond; break;
                                    case ElementalTheme::SolarFire:
                                        sm.pipeline = pEmissive; mat = matFireRune; break;
                                    case ElementalTheme::GlacialIce:
                                        sm.pipeline = pEmissive; mat = matIceRune; break;
                                    case ElementalTheme::AstralNebula:
                                        sm.pipeline = pMetal; mat = matAntiqueGold; break;
                                }
                            } else if (isEye) {
                                sm.pipeline = pEmissive;
                                mat = (theme == ElementalTheme::SolarFire) ? matFireRune : matCyanRune;
                            } else if (isRoyalBlue) {
                                // Royal mantle/tunic in high-contrast optical or cosmic shader!
                                switch (theme) {
                                    case ElementalTheme::BrilliantDiamond:
                                        sm.pipeline = pGlass; sm.twoSided = true; mat = matSapphireGlass; break;
                                    case ElementalTheme::SolarFire:
                                        sm.pipeline = pSolarFire; mat = matInfernoRobe; break;
                                    case ElementalTheme::GlacialIce:
                                        sm.pipeline = pGlacialIce; sm.twoSided = true; mat = matDeepIce; break;
                                    case ElementalTheme::AstralNebula:
                                        sm.pipeline = pAstralNebula; mat = matAstralCloak; break;
                                }
                            } else if (isSkin || isHairWhite) {
                                // Elemental Sovereign visage (diamond statue / glacial frost / molten ember / obsidian-gold)
                                switch (theme) {
                                    case ElementalTheme::BrilliantDiamond:
                                        sm.pipeline = pDiamond; sm.twoSided = true; mat = isHairWhite ? matWhiteDiamond : matSapphireDiamond; break;
                                    case ElementalTheme::SolarFire:
                                        sm.pipeline = pSolarFire; mat = isHairWhite ? matInfernoRobe : matMagmaArmor; break;
                                    case ElementalTheme::GlacialIce:
                                        sm.pipeline = pGlacialIce; sm.twoSided = true; mat = matGlacialIce; break;
                                    case ElementalTheme::AstralNebula:
                                        sm.pipeline = isHairWhite ? pEmissive : pIridescent;
                                        mat = isHairWhite ? matCyanRune : matIridescent;
                                        break;
                                }
                            } else {
                                // Plate Armor, Greaves, Belt & Trim -> Hero Elemental Shader!
                                switch (theme) {
                                    case ElementalTheme::BrilliantDiamond:
                                        sm.pipeline = pDiamond; sm.twoSided = true; mat = matWhiteDiamond; break;
                                    case ElementalTheme::SolarFire:
                                        sm.pipeline = pSolarFire; mat = matMagmaArmor; break;
                                    case ElementalTheme::GlacialIce:
                                        sm.pipeline = pGlacialIce; sm.twoSided = true; mat = matGlacialIce; break;
                                    case ElementalTheme::AstralNebula:
                                        sm.pipeline = pIridescent; mat = matIridescent; break;
                                }
                            }
                        });
                };

                const flecs::entity wizPrefabs[4] = {
                    makeWizardVariant("DemoSkel::Wizard_Diamond", ElementalTheme::BrilliantDiamond),
                    makeWizardVariant("DemoSkel::Wizard_Fire",    ElementalTheme::SolarFire),
                    makeWizardVariant("DemoSkel::Wizard_Ice",     ElementalTheme::GlacialIce),
                    makeWizardVariant("DemoSkel::Wizard_Nebula",  ElementalTheme::AstralNebula)
                };
                const flecs::entity kingPrefabs[4] = {
                    makeKingVariant("DemoSkel::King_Diamond", ElementalTheme::BrilliantDiamond),
                    makeKingVariant("DemoSkel::King_Fire",    ElementalTheme::SolarFire),
                    makeKingVariant("DemoSkel::King_Ice",     ElementalTheme::GlacialIce),
                    makeKingVariant("DemoSkel::King_Nebula",  ElementalTheme::AstralNebula)
                };

                // Pre-resolve AnimationStateMachine param & full multi-layer state palettes (6 unique full actions each!)
                auto probeKing = Component::AnimationStateMachine::create(world, "DemoKingGraph");
                auto probeWiz  = Component::AnimationStateMachine::create(world, "DemoWizardGraph");
                const Core::ParamId kingSpeedParam = probeKing.findParam("speed");
                const Core::StateId kingLoco       = probeKing.findState("Locomotion");
                const Core::StateId kingWalkA      = probeKing.findState("WalkSlash");
                const Core::StateId kingWalkB      = probeKing.findState("WalkWave");
                const std::array<Core::StateId, 6> kingFullActions = {
                    probeKing.findState("HeroSalute"),
                    probeKing.findState("HeroSlash"),
                    probeKing.findState("HeroInteract"),
                    probeKing.findState("HeroKick"),
                    probeKing.findState("HeroPunch"),
                    probeKing.findState("HeroRoll")
                };

                const Core::ParamId wizSpeedParam  = probeWiz.findParam("speed");
                const Core::StateId wizLoco        = probeWiz.findState("Locomotion");
                const Core::StateId wizWalkA       = probeWiz.findState("WalkSpell1");
                const Core::StateId wizWalkB       = probeWiz.findState("WalkStaff");
                const std::array<Core::StateId, 6> wizFullActions = {
                    probeWiz.findState("HeroSpell2"),
                    probeWiz.findState("HeroSpell1"),
                    probeWiz.findState("HeroStaff"),
                    probeWiz.findState("HeroPickUp"),
                    probeWiz.findState("HeroPunch"),
                    probeWiz.findState("HeroRoll")
                };

                std::mt19937 rng(20270455u);
                std::uniform_real_distribution<float> u01(0.0f, 1.0f);

                // Helper: spawns a rich multi-layered pure-ECS particle aura around a walking character!
                uint32_t totalParticlesSpawned = 0u;
                auto spawnParticleAura = [&](flecs::entity anchor, ElementalTheme theme, bool isWizard, uint32_t charId) {
                    const uint32_t count = isWizard ? 16u : 10u;
                    for (uint32_t p = 0u; p < count; ++p) {
                        const float frac = static_cast<float>(p) / static_cast<float>(count);
                        const float ph   = frac * 2.0f * PI + u01(rng) * 0.45f;

                        flecs::entity pMesh = mSparkOcta;
                        flecs::entity pPipe = pParticleEmber;
                        Component::Material pMat = matEmberFire;
                        bool twoSided = false;

                        ElementalParticle ep{};
                        ep.anchor       = anchor;
                        ep.theme        = theme;
                        ep.phase        = ph;
                        ep.orbitAngle   = ph;
                        ep.riseProgress = frac;
                        ep.spinAxis = glm::normalize(glm::vec3(u01(rng) - 0.5f, 1.0f, u01(rng) - 0.5f));
                        ep.spinSpeed = 1.8f + 2.6f * u01(rng);

                        if (theme == ElementalTheme::SolarFire) {
                            // GPU-deformed undulating Flame Wisps + rising incandescent HDR Embers!
                            const uint32_t wispCount = isWizard ? 4u : 2u;
                            if (p < wispCount) {
                                pMesh = mFlameWisp;
                                pPipe = pSolarFire;
                                pMat  = matInfernoRobe;
                                ep.orbitRadius  = 0.72f + 0.22f * u01(rng);
                                ep.orbitSpeed   = (p & 1u) ? 2.15f : -1.85f;
                                ep.baseHeight   = 0.25f;
                                ep.heightSpan   = 2.15f;
                                ep.riseSpeed    = 0.42f + 0.14f * u01(rng);
                                ep.radialExpand = 0.28f;
                                ep.baseScale    = glm::vec3(0.75f + 0.28f * u01(rng));
                                ep.alignUpright = true;
                            } else {
                                pMesh = mSparkOcta;
                                pPipe = pParticleEmber;
                                pMat  = (p % 3u == 0u) ? matEmberGold : matEmberFire;
                                ep.orbitRadius  = 0.58f + 0.55f * u01(rng);
                                ep.orbitSpeed   = 1.6f + 1.4f * u01(rng);
                                ep.baseHeight   = 0.15f;
                                ep.heightSpan   = 2.65f;
                                ep.riseSpeed    = 0.48f + 0.35f * u01(rng);
                                ep.radialExpand = 0.36f;
                                ep.baseScale    = glm::vec3(0.042f + 0.036f * u01(rng));
                            }
                        } else if (theme == ElementalTheme::GlacialIce) {
                            // Twin tilted rings of sparkling faceted Ice Shards + drifting glacier frost motes!
                            if (p < count / 2u) {
                                pMesh = mIceShard;
                                pPipe = pParticleCrystal;
                                pMat  = matShardIce;
                                twoSided = true;
                                ep.orbitRadius  = 0.92f + 0.26f * u01(rng);
                                ep.orbitSpeed   = (p & 1u) ? 1.45f : -1.20f;
                                ep.baseHeight   = 1.15f + (u01(rng) - 0.5f) * 0.55f;
                                ep.heightSpan   = 0.0f; // crisp tilted cryo halo ring!
                                ep.riseSpeed    = 0.0f;
                                ep.tiltAngle    = (p & 1u) ? 0.38f : -0.34f;
                                ep.baseScale    = glm::vec3(0.14f + 0.08f * u01(rng));
                            } else {
                                pMesh = mSparkOcta;
                                pPipe = pParticleEmber;
                                pMat  = matEmberFrost;
                                ep.orbitRadius  = 0.65f + 0.55f * u01(rng);
                                ep.orbitSpeed   = -1.10f - 0.85f * u01(rng);
                                ep.baseHeight   = 0.20f;
                                ep.heightSpan   = 2.30f;
                                ep.riseSpeed    = 0.32f + 0.22f * u01(rng);
                                ep.radialExpand = 0.25f;
                                ep.baseScale    = glm::vec3(0.038f + 0.028f * u01(rng));
                            }
                        } else if (theme == ElementalTheme::BrilliantDiamond) {
                            // Counter-rotating constellation of sparkling faceted Merkaba Diamonds + golden stardust!
                            if (p < count / 2u) {
                                pMesh = mDiamondMote;
                                pPipe = pParticleCrystal;
                                pMat  = matShardDiamond;
                                twoSided = true;
                                ep.orbitRadius  = 0.96f + 0.28f * u01(rng);
                                ep.orbitSpeed   = (p & 1u) ? 1.35f : -1.55f;
                                ep.baseHeight   = 1.25f + (u01(rng) - 0.5f) * 0.65f;
                                ep.heightSpan   = 0.0f;
                                ep.riseSpeed    = 0.0f;
                                ep.tiltAngle    = (p & 1u) ? 0.44f : -0.44f;
                                ep.baseScale    = glm::vec3(0.11f + 0.06f * u01(rng));
                            } else {
                                pMesh = mSparkOcta;
                                pPipe = pParticleEmber;
                                pMat  = (p % 2u == 0u) ? matDiamondRune : matEmberGold;
                                ep.orbitRadius  = 0.62f + 0.52f * u01(rng);
                                ep.orbitSpeed   = 1.8f + 1.1f * u01(rng);
                                ep.baseHeight   = 0.25f;
                                ep.heightSpan   = 2.40f;
                                ep.riseSpeed    = 0.36f + 0.24f * u01(rng);
                                ep.radialExpand = 0.24f;
                                ep.baseScale    = glm::vec3(0.036f + 0.026f * u01(rng));
                            }
                        } else {
                            // Astral Nebula: GPU-deformed cosmic plasma wisps + orbiting star-shards + cyan/magenta stardust!
                            const uint32_t wispCount = isWizard ? 4u : 2u;
                            if (p < wispCount) {
                                pMesh = mFlameWisp;
                                pPipe = pParticleEmber;
                                pMat  = (p & 1u) ? matEmberAstralCyan : matEmberAstralMag;
                                ep.orbitRadius  = 0.80f + 0.22f * u01(rng);
                                ep.orbitSpeed   = (p & 1u) ? 1.95f : -1.75f;
                                ep.baseHeight   = 0.30f;
                                ep.heightSpan   = 2.25f;
                                ep.riseSpeed    = 0.38f + 0.14f * u01(rng);
                                ep.radialExpand = 0.30f;
                                ep.baseScale    = glm::vec3(0.68f + 0.24f * u01(rng));
                                ep.alignUpright = true;
                            } else if (p < wispCount + 4u) {
                                pMesh = mDiamondMote;
                                pPipe = pParticleCrystal;
                                pMat  = matShardDiamond;
                                twoSided = true;
                                ep.orbitRadius  = 1.05f + 0.20f * u01(rng);
                                ep.orbitSpeed   = -1.45f;
                                ep.baseHeight   = 1.35f + (u01(rng) - 0.5f) * 0.45f;
                                ep.tiltAngle    = 0.48f;
                                ep.baseScale    = glm::vec3(0.095f + 0.045f * u01(rng));
                            } else {
                                pMesh = mSparkOcta;
                                pPipe = pParticleEmber;
                                pMat  = (p % 2u == 0u) ? matEmberAstralCyan : matEmberAstralMag;
                                ep.orbitRadius  = 0.60f + 0.58f * u01(rng);
                                ep.orbitSpeed   = 2.0f + 1.2f * u01(rng);
                                ep.baseHeight   = 0.20f;
                                ep.heightSpan   = 2.55f;
                                ep.riseSpeed    = 0.40f + 0.28f * u01(rng);
                                ep.radialExpand = 0.32f;
                                ep.baseScale    = glm::vec3(0.036f + 0.028f * u01(rng));
                            }
                        }

                        const std::string pName = "ElemParticle_" + std::to_string(charId) + "_" + std::to_string(p);
                        auto pe = world.entity(pName.c_str())
                            .add<Component::TransformGpu>()
                            .set<Component::Transform>({.position = {0.0f, -20.0f, 0.0f}, .scale = ep.baseScale})
                            .set<ElementalParticle>(ep);
                        pe.child()
                            .set<Component::Mesh>({
                                .mesh        = pMesh,
                                .pipeline    = pPipe,
                                .castShadows = false,
                                .twoSided    = twoSided
                            })
                            .set<Component::Material>(pMat);
                        ++totalParticlesSpawned;
                    }
                };

                // 8.6 Curated Living Cast (5 distinct ActorRoles — zero robotic clone circles!)
                struct ActorBlueprint {
                    bool           isWizard;
                    ElementalTheme theme;
                    ActorRole      role;
                    glm::vec3      startPos;
                    glm::vec3      homePos;
                    glm::vec3      lookTarget;
                    float          orbitRadius{2.3f};
                    float          orbitAngle{0.0f};
                    float          orbitDir{1.0f};
                    float          baseWalkSpeed{1.45f};
                    float          noticeRadius{9.5f};
                    int            partnerSlot{-1};
                    std::array<glm::vec3, 6> waypoints{};
                    uint32_t       waypointCount{0u};
                };

                std::vector<ActorBlueprint> cast;
                cast.reserve(std::max<uint32_t>(opts.characterCount, 22u));

                // --- Zone A (Act 1-2): 4 Causeway Hosts (natural strolling / rune-inspecting / camera-greeting!) ---
                {
                    ActorBlueprint a{true, ElementalTheme::AstralNebula, ActorRole::CausewayHost,
                        {-2.65f, 0.0f, 47.4f}, {-2.65f, 0.0f, 47.4f}, {0.0f, 0.0f, 49.0f}, 0.0f, 0.0f, 1.0f, 1.25f, 8.8f};
                    a.waypoints = {glm::vec3(-2.75f,0,48.5f), glm::vec3(-2.35f,0,45.6f), glm::vec3(-3.05f,0,46.8f)};
                    a.waypointCount = 3u;
                    cast.push_back(a);
                }
                {
                    ActorBlueprint a{true, ElementalTheme::SolarFire, ActorRole::CausewayHost,
                        {2.65f, 0.0f, 41.8f}, {2.65f, 0.0f, 41.8f}, {0.0f, 0.0f, 43.0f}, 0.0f, 0.0f, 1.0f, 1.55f, 8.8f};
                    a.waypoints = {glm::vec3(2.85f,0,43.5f), glm::vec3(2.40f,0,39.8f), glm::vec3(3.10f,0,41.6f)};
                    a.waypointCount = 3u;
                    cast.push_back(a);
                }
                {
                    ActorBlueprint a{false, ElementalTheme::BrilliantDiamond, ActorRole::CausewayHost,
                        {-2.65f, 0.0f, 35.6f}, {-2.65f, 0.0f, 35.6f}, {2.5f, 0.0f, 34.8f}, 0.0f, 0.0f, 1.0f, 1.40f, 9.0f};
                    a.waypoints = {glm::vec3(-2.85f,0,36.8f), glm::vec3(-2.25f,0,33.8f), glm::vec3(-3.00f,0,35.2f)};
                    a.waypointCount = 3u;
                    cast.push_back(a);
                }
                {
                    ActorBlueprint a{true, ElementalTheme::GlacialIce, ActorRole::CausewayHost,
                        {2.65f, 0.0f, 34.6f}, {2.65f, 0.0f, 34.6f}, {-2.5f, 0.0f, 35.4f}, 0.0f, 0.0f, 1.0f, 1.35f, 9.0f};
                    a.waypoints = {glm::vec3(2.85f,0,36.0f), glm::vec3(2.30f,0,33.0f), glm::vec3(3.05f,0,34.4f)};
                    a.waypointCount = 3u;
                    cast.push_back(a);
                }

                // --- Zone B (Act 2): 2 Iris Portal Gatekeepers (regal vigil -> synchronized blade salute!) ---
                cast.push_back({false, ElementalTheme::SolarFire, ActorRole::PortalGatekeeper,
                    {-3.05f, 0.0f, 28.4f}, {-3.05f, 0.0f, 28.4f}, {0.0f, 0.0f, 34.0f}, 0.0f, 0.0f, 1.0f, 1.1f, 9.6f});
                cast.push_back({false, ElementalTheme::GlacialIce, ActorRole::PortalGatekeeper,
                    { 3.05f, 0.0f, 28.4f}, { 3.05f, 0.0f, 28.4f}, {0.0f, 0.0f, 34.0f}, 0.0f, 0.0f, 1.0f, 1.1f, 9.6f});

                // --- Zone C (Act 3): 2 Live Elemental Exhibition Sparring Pairs (4 SanctuaryDuelists!) ---
                // West Plaza Duel: Brilliant Diamond King vs Solar Fire Archmage around (-10.8, 0, -0.5)
                const int westDuelA = static_cast<int>(cast.size());
                cast.push_back({false, ElementalTheme::BrilliantDiamond, ActorRole::SanctuaryDuelist,
                    {-10.8f - 2.3f, 0.0f, -0.5f}, {-10.8f, 0.0f, -0.5f}, {-10.8f, 0.0f, -0.5f}, 2.3f, PI, 1.0f, 1.45f, 9.8f, westDuelA + 1});
                cast.push_back({true,  ElementalTheme::SolarFire,        ActorRole::SanctuaryDuelist,
                    {-10.8f + 2.3f, 0.0f, -0.5f}, {-10.8f, 0.0f, -0.5f}, {-10.8f, 0.0f, -0.5f}, 2.3f, 0.0f, 1.0f, 1.45f, 9.8f, westDuelA});

                // East Plaza Duel: Glacial Ice King vs Astral Nebula Archmage around (+10.8, 0, +0.5)
                const int eastDuelA = static_cast<int>(cast.size());
                cast.push_back({false, ElementalTheme::GlacialIce,       ActorRole::SanctuaryDuelist,
                    { 10.8f - 2.3f, 0.0f,  0.5f}, { 10.8f, 0.0f,  0.5f}, { 10.8f, 0.0f,  0.5f}, 2.3f, PI, -1.0f, 1.45f, 9.8f, eastDuelA + 1});
                cast.push_back({true,  ElementalTheme::AstralNebula,     ActorRole::SanctuaryDuelist,
                    { 10.8f + 2.3f, 0.0f,  0.5f}, { 10.8f, 0.0f,  0.5f}, { 10.8f, 0.0f,  0.5f}, 2.3f, 0.0f, -1.0f, 1.45f, 9.8f, eastDuelA});

                // --- Zone C (Act 3-4): 8 Free-Wandering Sanctuary Pilgrims (organic multi-waypoint tours!) ---
                for (int k = 0; k < 8; ++k) {
                    const bool isWiz = (k % 3 != 0);
                    const auto th = static_cast<ElementalTheme>((k + 2) % 4);
                    ActorBlueprint p{isWiz, th, ActorRole::FreePilgrim,
                        {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f},
                        0.0f, 0.0f, (k & 1) ? 1.0f : -1.0f, 1.35f + 0.35f * (k % 3), 10.2f};
                    // 6 distinct curved Sanctuary landmarks clearing Ziggurat (r>8.4) & Filigree (r<16.2)
                    const float baseAng = (2.0f * PI * static_cast<float>(k)) / 8.0f + 0.25f;
                    const float dir     = (k & 1) ? 1.0f : -1.0f;
                    for (uint32_t w = 0u; w < 6u; ++w) {
                        const float a = baseAng + dir * (static_cast<float>(w) * 1.0471975f + 0.18f * std::sin(static_cast<float>(k + w)));
                        const float r = ((w + k) % 2 == 0) ? 9.2f : 14.6f;
                        p.waypoints[w] = {std::cos(a) * r, 0.0f, std::sin(a) * r};
                    }
                    p.waypointCount = 6u;
                    p.startPos = p.waypoints[0];
                    cast.push_back(p);
                }

                // --- Zone D (Act 5): 4 Double-Helix Spire Ritualists around (0, 0, -26) ---
                for (int k = 0; k < 4; ++k) {
                    const float ang = (2.0f * PI * static_cast<float>(k)) / 4.0f + 0.45f;
                    const glm::vec3 sp(std::cos(ang) * 5.8f, 0.0f, -26.0f + std::sin(ang) * 5.8f);
                    cast.push_back({(k % 2 == 0), static_cast<ElementalTheme>(k), ActorRole::SpireRitualist,
                        sp, {0.0f, 0.0f, -26.0f}, {0.0f, 0.0f, -26.0f}, 5.8f, ang, (k & 1) ? 1.0f : -1.0f, 1.30f, 10.5f});
                }

                // Extra characters if user passes --characters > 22
                for (uint32_t extra = 22u; extra < opts.characterCount; ++extra) {
                    const uint32_t idx = extra - 22u;
                    const uint32_t rem = opts.characterCount - 22u;
                    const float baseAng = (2.0f * PI * static_cast<float>(idx)) / static_cast<float>(std::max(rem, 1u));
                    ActorBlueprint p{(extra % 2u == 0u), static_cast<ElementalTheme>(extra % 4u), ActorRole::FreePilgrim,
                        {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, 0.0f, 0.0f, 1.0f, 1.50f, 9.5f};
                    for (uint32_t w = 0u; w < 6u; ++w) {
                        const float a = baseAng + static_cast<float>(w) * 1.0471975f;
                        const float r = (w % 2u == 0u) ? 15.8f : 11.2f;
                        p.waypoints[w] = {std::cos(a) * r, 0.0f, std::sin(a) * r};
                    }
                    p.waypointCount = 6u;
                    p.startPos = p.waypoints[0];
                    cast.push_back(p);
                }

                const uint32_t spawnN = std::min<uint32_t>(opts.characterCount, static_cast<uint32_t>(cast.size()));
                std::vector<flecs::entity> spawnedHeroes(spawnN);

                for (uint32_t i = 0u; i < spawnN; ++i) {
                    const auto& bp = cast[i];
                    const uint32_t thIdx = static_cast<uint32_t>(bp.theme);
                    const flecs::entity prefab = bp.isWizard ? wizPrefabs[thIdx] : kingPrefabs[thIdx];
                    const float charScale = bp.isWizard ? 0.58f : 0.98f;

                    auto anim = Component::AnimationStateMachine::create(
                        world, bp.isWizard ? "DemoWizardGraph" : "DemoKingGraph");
                    const float initBlendSpd = (bp.role == ActorRole::PortalGatekeeper) ? 0.0f : 0.45f;
                    anim.setParam(bp.isWizard ? wizSpeedParam : kingSpeedParam, initBlendSpd);
                    anim.speed = 0.90f + 0.20f * u01(rng);
                    anim.runtime[anim.current].time = u01(rng); // 100% unique stride phase on frame 0!

                    const glm::vec3 toLook = bp.lookTarget - bp.startPos;
                    const float initYaw = (glm::dot(toLook, toLook) > 1e-4f)
                        ? std::atan2(toLook.x, toLook.z)
                        : 0.0f;

                    WalkPatrol wp{};
                    wp.role                = bp.role;
                    wp.theme               = bp.theme;
                    wp.isWizard            = bp.isWizard;
                    wp.homePos             = bp.homePos;
                    wp.lookTarget          = bp.lookTarget;
                    wp.waypoints           = bp.waypoints;
                    wp.waypointCount       = bp.waypointCount;
                    wp.waypointIdx         = (bp.waypointCount > 1u) ? 1u : 0u;
                    wp.orbitRadius         = bp.orbitRadius;
                    wp.orbitAngle          = bp.orbitAngle;
                    wp.orbitDir            = bp.orbitDir;
                    wp.moveSpeed           = bp.baseWalkSpeed;
                    wp.smoothSpeed         = initBlendSpd;
                    wp.currentYaw          = initYaw;
                    wp.baseWalkSpeed       = bp.baseWalkSpeed;
                    wp.stateTimer          = 1.4f + 3.2f * u01(rng);
                    wp.isPausedObserving   = (bp.role == ActorRole::PortalGatekeeper) || (bp.role == ActorRole::CausewayHost && i == 0u);
                    wp.ambientGestureTimer = 1.6f + 3.8f * u01(rng);
                    wp.rngState            = 918273u + i * 7919u;
                    wp.noticeRadius        = bp.noticeRadius;
                    wp.speedParam          = bp.isWizard ? wizSpeedParam : kingSpeedParam;
                    wp.locomotionState     = bp.isWizard ? wizLoco       : kingLoco;
                    wp.walkMaskA           = bp.isWizard ? wizWalkA      : kingWalkA;
                    wp.walkMaskB           = bp.isWizard ? wizWalkB      : kingWalkB;
                    wp.fullActions         = bp.isWizard ? wizFullActions : kingFullActions;
                    wp.fullActionCount     = 6u;

                    const std::string eName = (bp.isWizard ? "Archmage_" : "Sovereign_") + std::to_string(i);
                    auto hero = world.entity(eName.c_str())
                        .is_a(prefab)
                        .set<Component::Transform>({
                            .position = bp.startPos,
                            .rotation = glm::angleAxis(initYaw, glm::vec3(0.0f, 1.0f, 0.0f)),
                            .scale    = glm::vec3(charScale)
                        })
                        .set<Component::AnimationStateMachine>(anim)
                        .set<WalkPatrol>(wp);

                    spawnedHeroes[i] = hero;

                    // Equip every King with a bespoke sculpted Royal Weapon (Wrist.R) + matching Off-Hand Regalia (Wrist.L)!
                    if (!bp.isWizard) {
                        flecs::entity mainMesh = mKingGreatsword;
                        flecs::entity mainPipe = pDiamond;
                        Component::Material mainMat = matWhiteDiamond;
                        bool mainTwoSided = true;

                        flecs::entity offMesh = mKingKiteShield;
                        flecs::entity offPipe = pDiamond;
                        Component::Material offMat = matSapphireDiamond;
                        bool offTwoSided = true;

                        switch (bp.theme) {
                            case ElementalTheme::BrilliantDiamond:
                                // Winged Royal Greatsword (Diamond) + Faceted Heraldic Kite Shield (Sapphire Diamond)
                                mainMesh = mKingGreatsword; mainPipe = pDiamond;    mainMat = matWhiteDiamond;    mainTwoSided = true;
                                offMesh  = mKingKiteShield; offPipe  = pDiamond;    offMat  = matSapphireDiamond; offTwoSided  = true;
                                break;
                            case ElementalTheme::SolarFire:
                                // Fluted Twin-Faced Solar Warhammer (Molten Magma) + Blazing Royal Globus Orb
                                mainMesh = mKingWarhammer;  mainPipe = pSolarFire;  mainMat = matMagmaArmor;      mainTwoSided = false;
                                offMesh  = mKingRoyalOrb;   offPipe  = pSolarFire;  offMat  = matInfernoRobe;     offTwoSided  = false;
                                break;
                            case ElementalTheme::GlacialIce:
                                // Swept Double-Crescent Frost Battle-Axe (Glacial Ice) + Frosted Kite Shield
                                mainMesh = mKingBattleAxe;  mainPipe = pGlacialIce; mainMat = matGlacialIce;      mainTwoSided = true;
                                offMesh  = mKingKiteShield; offPipe  = pGlacialIce; offMat  = matDeepIce;         offTwoSided  = true;
                                break;
                            case ElementalTheme::AstralNebula:
                                // Crowned Astral Scepter-Halberd (Iridescent) + Brilliant Armillary Orb
                                mainMesh = mKingScepter;    mainPipe = pIridescent; mainMat = matIridescent;      mainTwoSided = false;
                                offMesh  = mKingRoyalOrb;   offPipe  = pDiamond;    offMat  = matWhiteDiamond;    offTwoSided  = true;
                                break;
                        }
                        hero.child()
                            .set<Component::SkeletonMesh>({
                                .mesh      = mainMesh,
                                .pipeline  = mainPipe,
                                .nodeIndex = kingWristR,
                                .twoSided  = mainTwoSided
                            })
                            .set<Component::Material>(mainMat);

                        hero.child()
                            .set<Component::SkeletonMesh>({
                                .mesh      = offMesh,
                                .pipeline  = offPipe,
                                .nodeIndex = kingWristL,
                                .twoSided  = offTwoSided
                            })
                            .set<Component::Material>(offMat);
                    }

                    // Wreath every Wizard & King in a live pure-ECS Elemental Particle Aura!
                    spawnParticleAura(hero, bp.theme, bp.isWizard, i);
                }

                // Wire up SanctuaryDuelist sparring partner entity handles!
                for (uint32_t i = 0u; i < spawnN; ++i) {
                    if (cast[i].partnerSlot >= 0 && static_cast<uint32_t>(cast[i].partnerSlot) < spawnN) {
                        spawnedHeroes[i].get_mut<WalkPatrol>().partner = spawnedHeroes[static_cast<uint32_t>(cast[i].partnerSlot)];
                    }
                }

                std::cout << "[DemoWorld] Spawned " << spawnN
                          << " living Elemental Sovereigns & Archmages (Hosts, Gatekeepers, Duelists, Pilgrims, Ritualists)"
                          << " + " << totalParticlesSpawned << " pure-ECS Mesh/Deformer elemental particles.\n";
            }
        }
    };

} // namespace LynnDemo
