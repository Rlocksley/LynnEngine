// LynnEngine AAA Flagship Showcase: RTX Mega Geometry Skinned Crowd (300-500+ Unique-Pose Skeletons)
// Demonstrates 1:1 LuEngine Skeleton/Animation API Parity + 100% Unified CLAS + PTLAS + SER:
//   1. registerSkeletonPipe / loadSkeletonModel / AnimationLibrary / AnimationGraphBuilder / AnimationStateMachine
//   2. 300+ unique-pose animated skeletons (Adventurer, King, Wizard) with blend1D locomotion + masked upper-body actions
//   3. Zero-skinning rigid bone attachments via Assets::skeletonNode() ("Wrist.R", "Head")
//   4. Pre-skinning Cluster-DAG LOD cut + omnidirectional 3-tier cull + distance-adaptive staggered updates (1f / 2f / 4f)
//   5. Interactive 5-mode [V] heatmap: PBR -> Cluster-DAG LOD -> Cluster-ID Meshlets -> Ray-Cone Mip -> Update Rate
#include <app/App.hpp>
#include <proctex/ProcTex.hpp>
#include <shape/ProceduralShapes.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace Lynn;
namespace PT   = Lynn::ProcTex;
namespace Proc = Lynn::Shape::Procedural;

namespace {
    struct ShowcaseOptions {
        uint64_t maxFrames{0u};
        uint32_t debugMode{0u};
        uint32_t crowdCount{300u};
        bool     flyover{true};
    };

    ShowcaseOptions gOpts{};

    struct CrowdAgent {
        glm::vec3 anchorPos{0.0f};
        float     orbitRadius{0.0f};
        float     orbitSpeed{0.0f};
        float     phase{0.0f};
        float     baseYaw{0.0f};
        float     actionTimer{2.0f};
        float     actionInterval{4.0f};
        Core::ParamId speedParam{0u};
        Core::StateId actionState{Core::kNoState};
    };

    struct SkeletonShowcaseState {
        RayTracingConfig rtCfg{};
        bool             flyover{true};
        float            flyTime{0.0f};
    };
}

struct SkeletonShowcaseModule {
    explicit SkeletonShowcaseModule(flecs::world& world) {
        auto& opts = gOpts;

        // 1. Register unified RT MeshPipes & SkeletonPipe (1-arg LuEngine-parity overload!)
        auto pBasic  = Assets::registerMeshPipe(world, "MeshPipe::Basic");
        auto pMirror = Assets::registerMeshPipe(world, "MeshPipe::Mirror", {
            .closestHitShader = "shader/mesh_mirror.rchit.spv"
        });
        Assets::registerSkeletonPipe(world, "SkeletonPipe::Simple");

        // 2. Synthesize AAA Procedural PBR Plaza Materials & Golden Hour HDR Sky Dome
        constexpr uint32_t sz = 512u;
        const auto mats = PT::registerMaterialBatch(world, {
            {"Skel::PlazaMarble",  PT::makeCacheKey("skel_marble",   sz, sz, 4201u), []() { return PT::Geology::veinedMarbleWhite(sz, 4201u); }},
            {"Skel::ColDamascus",  PT::makeCacheKey("skel_damascus", sz, sz, 4202u), []() { return PT::Stylized::astralDamascusTitanium(sz, 4202u); }},
            {"Skel::HeroGold",     PT::makeCacheKey("skel_gold",     sz, sz, 4203u), []() { return PT::Stylized::astralTurnedGold(sz, 4203u); }},
            {"Skel::SkyGolden",    PT::makeCacheKey("skel_sky_gold", 2048u, 1024u, 4204u), []() { return PT::Sky::goldenHour(2048u, 1024u, 4204u); }}
        }, PT::CacheConfig::Default());

        Assets::setSkyTexture(world, mats[3].slot(MaterialTextureSlot::Emission), 0.35f, 1.05f);

        const auto matPlaza = mats[0].toComponentMaterial(
            {0.92f, 0.94f, 0.98f, 1.0f}, 1.0f, 1.0f, 0.42f, {0, 0, 0, 0}, {22.0f, 22.0f}, 0.30f);
        const auto matColumn = mats[1].toComponentMaterial(
            {0.82f, 0.86f, 0.94f, 1.0f}, 1.0f, 1.0f, 0.65f, {0, 0, 0, 0}, {2.0f, 4.0f}, 0.50f);
        const auto matGold = mats[2].toComponentMaterial(
            {1.05f, 0.98f, 0.86f, 1.0f}, 1.0f, 1.0f, 0.85f, {0, 0, 0, 0}, {2.0f, 2.0f}, 0.40f);

        Component::Material matMirror{};
        matMirror.albedo       = {0.96f, 0.98f, 1.00f, 1.0f};
        matMirror.roughness    = 0.02f;
        matMirror.metallic     = 1.00f;
        matMirror.reflectivity = 1.00f;

        Component::Material matRuneBlade{};
        matRuneBlade.albedo       = {0.35f, 0.88f, 1.00f, 1.0f};
        matRuneBlade.emission     = {0.25f, 0.85f, 1.00f, 3.2f};
        matRuneBlade.roughness    = 0.14f;
        matRuneBlade.metallic     = 0.92f;
        matRuneBlade.reflectivity = 0.85f;

        // 3. Static Environment & Rigid Bone-Attached Prop Geometries
        auto floorData  = Shape::createPlane(240.0f, 240.0f, 1.0f);
        auto mFloor     = Assets::registerMeshGeometry(world, "Mesh::GrandPlazaFloor", std::move(floorData.vertices), std::move(floorData.indices));
        auto mirrorData = Proc::createBeveledBox({7.2f, 3.4f, 0.24f}, 0.06f, 2u);
        auto mMirror    = Assets::registerMeshGeometry(world, "Mesh::HeroMirrorWall", std::move(mirrorData.vertices), std::move(mirrorData.indices));
        auto colData    = Proc::createSteppedZiggurat(3u, 1.5f, 1.0f, 6.2f, 8u);
        auto mColumn    = Assets::registerMeshGeometry(world, "Mesh::PlazaColumn", std::move(colData.vertices), std::move(colData.indices));

        // Rigid bone-attached sculpted Royal Greatsword & Halo Crown (ZERO skinning compute!)
        auto bladeData  = Proc::createRoyalGreatsword(0.78f);
        {
            const glm::mat4 handXf =
                glm::translate(glm::mat4(1.0f), {0.0f, 0.10f, 0.0f}) *
                glm::rotate(glm::mat4(1.0f), 1.5707963f, {0.0f, 0.0f, 1.0f});
            const glm::mat3 rot(handXf);
            for (auto& v : bladeData.vertices) {
                v.position = glm::vec3(handXf * glm::vec4(v.position, 1.0f));
                v.normal   = glm::normalize(rot * v.normal);
                v.tangent  = glm::vec4(glm::normalize(rot * glm::vec3(v.tangent)), v.tangent.w);
            }
        }
        auto mBlade     = Assets::registerMeshGeometry(world, "Mesh::AttachedRuneBlade", std::move(bladeData.vertices), std::move(bladeData.indices));
        auto crownData  = Proc::createBeveledTorus(0.16f, 0.028f, 24u, 12u, false);
        for (auto& v : crownData.vertices) {
            v.position.y += 0.28f; // float crisply above Head bone
        }
        auto mCrown     = Assets::registerMeshGeometry(world, "Mesh::AttachedHaloCrown", std::move(crownData.vertices), std::move(crownData.indices));

        // 4. Load 3 Rigged Animated Models via 1:1 LuEngine loadSkeletonModel API!
        auto pfAdv  = Assets::loadSkeletonModel(world, "Adventurer", "asset/skeleton/Adventurer.gltf", "Skeleton::", "SkeletonPipe::Simple", 30.0f);
        auto pfKing = Assets::loadSkeletonModel(world, "King",       "asset/skeleton/King.gltf",       "Skeleton::", "SkeletonPipe::Simple", 30.0f);
        auto pfWiz  = Assets::loadSkeletonModel(world, "Wizard",     "asset/skeleton/Wizard.glb",      "Skeleton::", "SkeletonPipe::Simple", 30.0f);

        // Wizard.glb ships with untextured base materials (images=0); style its prefab submeshes with rich royal astral indigo & gold PBR!
        Component::Material matWizRobe{};
        matWizRobe.albedo       = {0.16f, 0.22f, 0.56f, 1.0f};
        matWizRobe.roughness    = 0.42f;
        matWizRobe.metallic     = 0.15f;
        matWizRobe.reflectivity = 0.22f;
        Component::Material matWizStaff{};
        matWizStaff.albedo      = {0.92f, 0.74f, 0.28f, 1.0f};
        matWizStaff.emission    = {0.35f, 0.75f, 1.00f, 0.85f};
        matWizStaff.roughness   = 0.22f;
        matWizStaff.metallic    = 0.85f;
        pfWiz.children([&](flecs::entity child) {
            if (!child.has<Component::Material>()) return;
            const std::string cname = child.name().c_str();
            if (cname.find("Staff") != std::string::npos || cname.find("staff") != std::string::npos) {
                child.set<Component::Material>(matWizStaff);
            } else {
                child.set<Component::Material>(matWizRobe);
            }
        });

        // 5. Build Shared AnimationGraphs (BlendSpace1D Locomotion + Masked Upper-Body Action Layers)
        auto& animLib = Core::GetAnimationLibrary(world);
        animLib.createMaskFromNode("Adventurer::UpperBody", "Adventurer", "Torso");
        animLib.createMaskFromNode("King::UpperBody",       "King",       "Torso");
        animLib.createMaskFromNode("Wizard::UpperBody",     "Wizard",     "Torso");

        AnimationGraphBuilder(world, "AdventurerGraph", "Adventurer")
            .clip("Idle",  "Idle")
            .clip("Walk",  "Walk")
            .clip("Run",   "Run")
            .blend1D("Locomotion", "speed", {{"Idle", 0.0f}, {"Walk", 0.5f}, {"Run", 1.0f}})
            .clip("Slash", "Sword_Slash", /*looping*/ false)
            .layer("Action", "Slash", "Locomotion", "Adventurer::UpperBody", 0.10f, 0.15f, "Locomotion")
            .start("Locomotion")
            .build();

        AnimationGraphBuilder(world, "KingGraph", "King")
            .clip("Idle", "Idle")
            .clip("Walk", "Walk")
            .clip("Run",  "Run")
            .blend1D("Locomotion", "speed", {{"Idle", 0.0f}, {"Walk", 0.5f}, {"Run", 1.0f}})
            .clip("Wave", "Wave", /*looping*/ false)
            .layer("Action", "Wave", "Locomotion", "King::UpperBody", 0.10f, 0.15f, "Locomotion")
            .start("Locomotion")
            .build();

        AnimationGraphBuilder(world, "WizardGraph", "Wizard")
            .clip("Idle",  "Idle")
            .clip("Walk",  "Walk")
            .clip("Run",   "Run")
            .blend1D("Locomotion", "speed", {{"Idle", 0.0f}, {"Walk", 0.5f}, {"Run", 1.0f}})
            .clip("Spell", "Spell1", /*looping*/ false)
            .layer("Action", "Spell", "Locomotion", "Wizard::UpperBody", 0.12f, 0.18f, "Locomotion")
            .start("Locomotion")
            .build();

        const uint32_t advWristR  = Assets::skeletonNode(world, "Adventurer", "Wrist.R");
        const uint32_t kingWristR = Assets::skeletonNode(world, "King",       "Wrist.R");
        const uint32_t kingHead   = Assets::skeletonNode(world, "King",       "Head");
        const uint32_t wizHead    = Assets::skeletonNode(world, "Wizard",     "Head");

        // 6. Spawn Static Architectural Plaza & Hero Mirror Wall
        auto floorE = world.entity("GrandPlazaFloor")
            .add<Component::TransformGpu>()
            .add<Component::Static>()
            .set<Component::Transform>({.position = {0.0f, 0.0f, 0.0f}})
            .set<Component::LodSettings>({.neverCull = true});
        floorE.child()
            .set<Component::Mesh>({.mesh = mFloor, .pipeline = pBasic})
            .set<Component::Material>(matPlaza);

        // Angled hero mirror wall on the front-left facing the crowd & camera so animated heroes reflect crisply!
        auto mirrorE = world.entity("HeroMirrorWall")
            .add<Component::TransformGpu>()
            .add<Component::Static>()
            .set<Component::Transform>({
                .position = {-10.8f, 2.2f, 5.2f},
                .rotation = glm::angleAxis(glm::radians(-24.0f), glm::vec3(0.0f, 1.0f, 0.0f))
            })
            .set<Component::LodSettings>({.minLod = 0u, .neverCull = true});
        mirrorE.child()
            .set<Component::Mesh>({.mesh = mMirror, .pipeline = pMirror})
            .set<Component::Material>(matMirror);

        // Flanking colonnade monoliths framing the crowd boulevard
        for (int side = 0; side < 2; ++side) {
            const float x = (side == 0) ? -28.0f : 28.0f;
            for (int r = 0; r < 6; ++r) {
                const float z = 14.0f - static_cast<float>(r) * 14.0f;
                auto colE = world.entity(("PlazaCol_" + std::to_string(side) + "_" + std::to_string(r)).c_str())
                    .add<Component::TransformGpu>()
                    .add<Component::Static>()
                    .set<Component::Transform>({.position = {x, 0.0f, z}});
                colE.child()
                    .set<Component::Mesh>({.mesh = mColumn, .pipeline = pBasic})
                    .set<Component::Material>((r & 1) ? matGold : matColumn);
            }
        }

        // 7. Spawn 300-500+ Unique-Pose Animated Skeletons across Near, Mid, and Far Plaza Ranks!
        const uint32_t totalCount = std::max(12u, opts.crowdCount);
        const flecs::entity prefabs[3] = {pfAdv, pfKing, pfWiz};
        const char* graphNames[3]      = {"AdventurerGraph", "KingGraph", "WizardGraph"};
        const float modelScales[3]     = {0.95f, 0.95f, 0.56f};

        // Pre-resolve graph state & param IDs once
        Core::ParamId speedParams[3]{};
        Core::StateId actionStates[3]{};
        for (int k = 0; k < 3; ++k) {
            auto probe = Component::AnimationStateMachine::create(world, graphNames[k]);
            speedParams[k]  = probe.findParam("speed");
            actionStates[k] = probe.findState("Action");
        }

        auto pSkelSimple = world.lookup("SkeletonPipe::Simple");
        std::mt19937 rng(20270101u);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);

        const uint32_t cols = static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<float>(totalCount) * 1.35f)));
        const float spacingX = 2.65f;
        const float spacingZ = 2.85f;
        const float startX   = -0.5f * static_cast<float>(cols - 1u) * spacingX;

        uint32_t rigidAttachedCount = 0u;

        for (uint32_t i = 0u; i < totalCount; ++i) {
            const uint32_t row = i / cols;
            const uint32_t col = i % cols;
            const uint32_t archetype = (i + row) % 3u;

            // Place front 2 rows cleanly near camera/mirror, then expand into deep dramatic crowd vista!
            const float jitterX = (u01(rng) - 0.5f) * 0.75f;
            const float jitterZ = (u01(rng) - 0.5f) * 0.75f;
            const glm::vec3 anchor(
                startX + static_cast<float>(col) * spacingX + jitterX,
                0.0f,
                10.0f - static_cast<float>(row) * spacingZ + jitterZ);

            auto anim = Component::AnimationStateMachine::create(world, graphNames[archetype]);
            const float gaitSpeed = (i % 5u == 0u) ? 0.0f : ((i % 2u == 0u) ? 0.52f : 0.96f);
            anim.setParam(speedParams[archetype], gaitSpeed);
            anim.speed = 0.85f + 0.35f * u01(rng);
            // Randomize initial phase so EVERY SINGLE skeleton has a 100% unique live pose on frame 0!
            anim.runtime[anim.current].time = u01(rng);

            const bool patrolCircle = (gaitSpeed > 0.1f);
            const float orbitR   = patrolCircle ? (0.55f + 0.45f * u01(rng)) : 0.0f;
            const float orbitSpd = patrolCircle ? ((gaitSpeed > 0.75f ? 1.4f : 0.85f) * ((i & 1u) ? 1.0f : -1.0f)) : 0.0f;
            const float phase    = u01(rng) * 6.2831853f;
            const float baseYaw  = (u01(rng) - 0.5f) * 0.9f;

            const glm::vec3 initPos = anchor + glm::vec3(std::cos(phase) * orbitR, 0.0f, std::sin(phase) * orbitR);

            auto hero = world.entity(("SkeletonAgent_" + std::to_string(i)).c_str())
                .is_a(prefabs[archetype])
                .set<Component::Transform>({
                    .position = initPos,
                    .rotation = glm::angleAxis(baseYaw, glm::vec3(0.0f, 1.0f, 0.0f)),
                    .scale    = glm::vec3(modelScales[archetype])
                })
                .set<Component::AnimationStateMachine>(anim)
                .set<CrowdAgent>({
                    .anchorPos      = anchor,
                    .orbitRadius    = orbitR,
                    .orbitSpeed     = orbitSpd,
                    .phase          = phase,
                    .baseYaw        = baseYaw,
                    .actionTimer    = 0.5f + 4.5f * u01(rng),
                    .actionInterval = 3.0f + 4.0f * u01(rng),
                    .speedParam     = speedParams[archetype],
                    .actionState    = actionStates[archetype]
                });

            // Attach rigid zero-skinning props (glowing rune blades & golden halo crowns) to front & officer ranks!
            if (row < 4u || (i % 4u == 0u)) {
                if (archetype == 0u) {
                    hero.child()
                        .set<Component::SkeletonMesh>({
                            .mesh      = mBlade,
                            .pipeline  = pSkelSimple,
                            .nodeIndex = advWristR
                        })
                        .set<Component::Material>(matRuneBlade);
                    ++rigidAttachedCount;
                } else if (archetype == 1u) {
                    hero.child()
                        .set<Component::SkeletonMesh>({
                            .mesh      = mBlade,
                            .pipeline  = pSkelSimple,
                            .nodeIndex = kingWristR
                        })
                        .set<Component::Material>(matGold);
                    hero.child()
                        .set<Component::SkeletonMesh>({
                            .mesh      = mCrown,
                            .pipeline  = pSkelSimple,
                            .nodeIndex = kingHead
                        })
                        .set<Component::Material>(matGold);
                    rigidAttachedCount += 2u;
                } else {
                    hero.child()
                        .set<Component::SkeletonMesh>({
                            .mesh      = mCrown,
                            .pipeline  = pSkelSimple,
                            .nodeIndex = wizHead
                        })
                        .set<Component::Material>(matRuneBlade);
                    ++rigidAttachedCount;
                }
            }
        }

        // 8. Lighting: Warm Directional Sun + Cyan Rim Fill
        const glm::vec3 sunDir = glm::normalize(glm::vec3(0.48f, 0.72f, 0.50f));
        auto sun = world.entity("SunKeyLight")
            .add<Component::TransformGpu>()
            .add<Component::Static>()
            .set<Component::Transform>({
                .position = {45.0f, 55.0f, 40.0f},
                .rotation = glm::rotation(glm::vec3(0.0f, 0.0f, 1.0f), sunDir)
            });
        sun.child().set<Component::Light>({
            .type        = LightType::Directional,
            .color       = {1.00f, 0.92f, 0.78f},
            .intensity   = 3.4f,
            .castShadows = true
        });

        auto rimLight = world.entity("PlazaRimLight")
            .add<Component::TransformGpu>()
            .add<Component::Static>()
            .set<Component::Transform>({.position = {0.0f, 14.0f, -24.0f}});
        rimLight.child().set<Component::Light>({
            .type        = LightType::Point,
            .color       = {0.40f, 0.78f, 1.00f},
            .intensity   = 280.0f,
            .range       = 85.0f,
            .castShadows = false
        });

        // 9. Elevated Camera framing Front-Rank Heroes, Mirror Reflection, and Deep Animated Crowd!
        const glm::vec3 camPos(0.0f, 5.4f, 19.5f);
        const glm::vec3 camTarget(0.0f, 1.6f, -6.0f);
        world.entity("ShowcaseCamera")
            .set<Component::Transform>({.position = camPos})
            .set<Component::FlyingCamera>({
                .position = camPos,
                .angle    = Component::FlyingCamera::lookAt(camPos, camTarget),
                .speed    = 14.0f,
                .fov      = glm::radians(56.0f),
                .farClip  = 350.0f
            });

        // 10. Global State & Controls
        world.component<SkeletonShowcaseState>();
        world.set<SkeletonShowcaseState>({
            .rtCfg = RayTracingConfig{
                .maxBounces                     = 2u,
                .samplesPerPixel                = 1u,
                .exposure                       = 1.05f,
                .bloomIntensity                 = 0.08f,
                .bloomThreshold                 = 1.35f,
                .enableLod                      = true,
                .enableDistanceCulling          = true,
                .enableStaggeredSkeletonUpdates = true,
                .lodBias                        = 0.0f,
                .lodErrorPixels                 = 1.5f,
                .lodDebugMode                   = static_cast<LodDebugMode>(std::min(opts.debugMode, 4u))
            },
            .flyover = opts.flyover
        });

        std::cout << "[SkeletonShowcase] Spawned " << totalCount
                  << " unique-pose animated skeletons (Adventurer + King + Wizard) + "
                  << rigidAttachedCount << " zero-skinning rigid bone attachments.\n"
                  << "==============================================================================\n"
                  << "  LynnEngine — RTX Mega Geometry Skinned Crowd Showcase (" << totalCount << " Skeletons)\n"
                  << "==============================================================================\n"
                  << "  [V]         Cycle 5 Debug Views: PBR -> DAG LOD -> Meshlets -> Mip -> Rate\n"
                  << "  [O]         Toggle Cluster-DAG LOD ON / OFF (A/B Benchmark)\n"
                  << "  [U]         Toggle Staggered Skeleton Update Rates (1f/2f/4f vs 1f-all)\n"
                  << "  [C]         Toggle Omnidirectional Distance Culling ON / OFF\n"
                  << "  [B] / [N]   Decrease / Increase Global LOD Bias\n"
                  << "  [SPACE]     Toggle Sweeping Flyover Camera   [WASD+RMB] Free-Fly   [ESC] Exit\n"
                  << "==============================================================================\n";

        // 11. Parallel Crowd AI / Patrol & Upper-Body Action Trigger System
        world.system<Component::Transform, Component::AnimationStateMachine, CrowdAgent>("CrowdAgentTick")
            .multi_threaded()
            .each([](flecs::iter& it, size_t,
                     Component::Transform& tr,
                     Component::AnimationStateMachine& anim,
                     CrowdAgent& ag) {
                const float dt = std::min(it.delta_time(), 0.05f);
                if (ag.orbitRadius > 0.01f) {
                    ag.phase += ag.orbitSpeed * dt;
                    const float c = std::cos(ag.phase);
                    const float s = std::sin(ag.phase);
                    tr.position = ag.anchorPos + glm::vec3(c * ag.orbitRadius, 0.0f, s * ag.orbitRadius);
                    // Face tangent of patrol circle
                    const float dirX = -s * ag.orbitSpeed;
                    const float dirZ =  c * ag.orbitSpeed;
                    const float yaw  = std::atan2(dirX, dirZ);
                    tr.rotation = glm::angleAxis(yaw, glm::vec3(0.0f, 1.0f, 0.0f));
                }
                ag.actionTimer -= dt;
                if (ag.actionTimer <= 0.0f && ag.actionState != Core::kNoState) {
                    ag.actionTimer = ag.actionInterval;
                    if (anim.activeState() != ag.actionState) {
                        anim.setState(ag.actionState);
                    }
                }
            });

        // 12. Interactive Controls & Sweeping Flyover Camera System
        world.system<Component::FlyingCamera, Component::Transform, const Component::InputState>("SkeletonShowcase Controls")
            .each([](flecs::iter& it, size_t,
                     Component::FlyingCamera& cam,
                     Component::Transform& tr,
                     const Component::InputState& input) {
                const float dt = std::min(it.delta_time(), 0.05f);
                auto& st = it.world().get_mut<SkeletonShowcaseState>();

                if (input.wasKeyPressedThisFrame(KeyCode::keyEsc)) {
                    Core::isRunning.store(false, std::memory_order_release);
                    return;
                }

                bool rtDirty = false;
                if (input.wasKeyPressedThisFrame(KeyCode::keyV)) {
                    const uint32_t next = (static_cast<uint32_t>(st.rtCfg.lodDebugMode) + 1u) % 5u;
                    st.rtCfg.lodDebugMode = static_cast<LodDebugMode>(next);
                    static constexpr const char* kNames[5] = {
                        "OFF (PBR)",
                        "Cluster-DAG LOD Level Heatmap",
                        "Cluster-ID Meshlet Visualization",
                        "Ray-Cone Texture Mip Heatmap",
                        "Skeleton Update Rate Heatmap (1f=Green, 2f=Yellow, 4f=Blue)"
                    };
                    std::cout << "[SkeletonShowcase] Debug View -> " << kNames[next] << "\n";
                    rtDirty = true;
                }
                if (input.wasKeyPressedThisFrame(KeyCode::keyO)) {
                    st.rtCfg.enableLod = !st.rtCfg.enableLod;
                    std::cout << "[SkeletonShowcase] Cluster-DAG LOD: " << (st.rtCfg.enableLod ? "ON" : "OFF") << "\n";
                    rtDirty = true;
                }
                if (input.wasKeyPressedThisFrame(KeyCode::keyU)) {
                    st.rtCfg.enableStaggeredSkeletonUpdates = !st.rtCfg.enableStaggeredSkeletonUpdates;
                    std::cout << "[SkeletonShowcase] Staggered Skeleton Update Rates: "
                              << (st.rtCfg.enableStaggeredSkeletonUpdates ? "ON (1f/2f/4f)" : "OFF (1f all)") << "\n";
                    rtDirty = true;
                }
                if (input.wasKeyPressedThisFrame(KeyCode::keyC)) {
                    st.rtCfg.enableDistanceCulling = !st.rtCfg.enableDistanceCulling;
                    std::cout << "[SkeletonShowcase] Omnidirectional Distance Culling: "
                              << (st.rtCfg.enableDistanceCulling ? "ON" : "OFF") << "\n";
                    rtDirty = true;
                }
                if (input.wasKeyPressedThisFrame(KeyCode::keyB)) {
                    st.rtCfg.lodBias = std::max(st.rtCfg.lodBias - 0.5f, -3.0f);
                    std::cout << "[SkeletonShowcase] LOD Bias -> " << st.rtCfg.lodBias << "\n";
                    rtDirty = true;
                }
                if (input.wasKeyPressedThisFrame(KeyCode::keyN)) {
                    st.rtCfg.lodBias = std::min(st.rtCfg.lodBias + 0.5f, 3.0f);
                    std::cout << "[SkeletonShowcase] LOD Bias -> " << st.rtCfg.lodBias << "\n";
                    rtDirty = true;
                }
                if (input.wasKeyPressedThisFrame(KeyCode::keySpace)) {
                    st.flyover = !st.flyover;
                    std::cout << "[SkeletonShowcase] Sweeping Flyover: " << (st.flyover ? "ON" : "OFF") << "\n";
                }

                if (rtDirty) {
                    Assets::updateRayTracingConfig(it.world(), st.rtCfg);
                }

                if (st.flyover) {
                    st.flyTime += dt;
                    const float a = st.flyTime * 0.22f;
                    const glm::vec3 pos(
                        std::sin(a) * 10.5f,
                        5.2f + 1.8f * std::sin(a * 0.7f),
                        19.5f - 6.0f * (0.5f - 0.5f * std::cos(a)));
                    const glm::vec3 tgt(0.0f, 1.5f, -6.0f);
                    cam.position = pos;
                    cam.angle    = Component::FlyingCamera::lookAt(pos, tgt);
                    tr.position  = pos;
                }
            });
    }
};

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--frames" && i + 1 < argc) {
            gOpts.maxFrames = static_cast<uint64_t>(std::stoull(argv[++i]));
        } else if (arg == "--debug" && i + 1 < argc) {
            gOpts.debugMode = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--count" && i + 1 < argc) {
            gOpts.crowdCount = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--static-cam") {
            gOpts.flyover = false;
        }
    }

    Core::RenderSceneConfig cfg = Core::RenderSceneConfig::GameDefault();
    cfg.rayTracing = RayTracingConfig{
        .maxBounces                     = 2u,
        .samplesPerPixel                = 1u,
        .exposure                       = 1.05f,
        .bloomIntensity                 = 0.08f,
        .bloomThreshold                 = 1.35f,
        .enableLod                      = true,
        .enableDistanceCulling          = true,
        .enableStaggeredSkeletonUpdates = true,
        .lodBias                        = 0.0f,
        .lodErrorPixels                 = 1.5f,
        .lodDebugMode                   = static_cast<LodDebugMode>(std::min(gOpts.debugMode, 4u))
    };

    App("LynnEngine — RTX Mega Geometry Skinned Crowd Showcase", 1280, 720, cfg)
        .threads(4)
        .maxFrames(gOpts.maxFrames)
        .showFps(true)
        .importModule<Module::FlyingCamera>()
        .importModule<SkeletonShowcaseModule>()
        .run();

    return (Core::validationErrorCount.load() == 0u) ? 0 : 1;
}
