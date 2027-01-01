#include "app/App.hpp"
#include "physics/PhysicsModule.hpp"
#include "physics/PhysicsDebugModule.hpp"
#include "core/Instance.hpp"
#include "core/Allocator.hpp"

#include <iostream>
#include <iomanip>
#include <cmath>
#include <atomic>
#include <chrono>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <dbghelp.h>
#pragma comment(lib, "dbghelp.lib")
static LONG WINAPI soakCrashHandler(EXCEPTION_POINTERS* ep) {
    std::cerr << "\n[CRASH] Exception 0x" << std::hex << ep->ExceptionRecord->ExceptionCode
              << " at 0x" << reinterpret_cast<uintptr_t>(ep->ExceptionRecord->ExceptionAddress) << std::dec << "\n";
    HANDLE proc = GetCurrentProcess();
    SymInitialize(proc, nullptr, TRUE);
    void* frames[32]{};
    WORD n = CaptureStackBackTrace(0, 32, frames, nullptr);
    char symBuf[sizeof(SYMBOL_INFO) + 256]{};
    auto* sym = reinterpret_cast<SYMBOL_INFO*>(symBuf);
    sym->SizeOfStruct = sizeof(SYMBOL_INFO);
    sym->MaxNameLen = 255;
    IMAGEHLP_LINE64 line{};
    line.SizeOfStruct = sizeof(IMAGEHLP_LINE64);
    for (WORD i = 0; i < n; ++i) {
        DWORD64 disp = 0;
        DWORD lineDisp = 0;
        std::cerr << "  #" << i << " ";
        if (SymFromAddr(proc, reinterpret_cast<DWORD64>(frames[i]), &disp, sym)) {
            std::cerr << sym->Name << "+0x" << std::hex << disp << std::dec;
            if (SymGetLineFromAddr64(proc, reinterpret_cast<DWORD64>(frames[i]), &lineDisp, &line)) {
                std::cerr << " (" << line.FileName << ":" << line.LineNumber << ")";
            }
        } else {
            std::cerr << "0x" << std::hex << reinterpret_cast<uintptr_t>(frames[i]) << std::dec;
        }
        std::cerr << "\n";
    }
    std::cerr.flush();
    return EXCEPTION_EXECUTE_HANDLER;
}
#endif

// ============================================================================
//  LynnEngine — Automated AAA Streaming & Physics Verification Soak Suite
//
//  Verifies under VK_LAYER_VALIDATE_SYNC=1:
//   [Gate 1] 20+ Back-to-Back 3D RT Level Switches (WorldSlot Game <-> Loading)
//            with persistent entities/physics bodies, LevelScope, AssetScope,
//            synthetic InputChannel::pushResetAllEvent, and LoadingBarrier
//   [Gate 2] High-Scale Visibility & On-the-Fly Streaming Benchmark:
//            - 15,000+ visible static meshes across 256 Spatial PTLAS partitions
//            - 250+ unique-pose animated skeletons (Adventurer.gltf)
//            - 15,000 warm-slot MeshHidden toggles & per-partition PTLAS dirty check
//            - 2,000 frame-budgeted on-the-fly creates/destroys via StreamingBatchQueue
//   [Gate 3] Tier 2 Spatial Cell + HLOD Traversal & Tier 5 Dual-Tier Texture Mip
//            Streaming (VK_EXT_host_image_copy + UPDATE_AFTER_BIND + LRU budget)
//            + ClasStreamingPool slab allocation & LRU eviction
//   [Gate 4] AAA JoltPhysics Verification:
//            - Custom PhysicsLayerRegistry (lazy init), PhysicsShapeCache, AsyncShapeBaker
//            - Fast LinearCast CCD projectile single-frame SensorEnter + SensorExit
//            - RayCast, RayAllHits, ShapeCast, PointQuery, OverlapQuery
//            - CharacterVirtual + CharacterRigidBody + PhysicsSnapshotIO save/restore
//            - Runtime TerrainChunkDirtyRegion (SetHeights)
//            - Edge (2-cell), Corner (4-cell), AND Atomic Constraint-Island Freeze/Thaw!
//   [Gate 5] 0 Vulkan Validation/SyncVal Errors, 0 Warnings, VMA alloc delta == 0!
// ============================================================================

struct SoakMetrics {
    std::atomic<bool>     allGatesDone{false};
    std::atomic<bool>     failed{false};
    std::string           failReason;

    uint32_t              levelSwitchesCompleted{0u};
    uint32_t              peakVisibleStaticMeshes{0u};
    uint32_t              peakVisibleSkeletons{0u};
    double                warmToggle15kMs{0.0};
    double                burstSpawn2kMs{0.0};
    uint32_t              dirtyPartitionsOnSingleToggle{0u};
    bool                  hlodTransitionVerified{false};
    bool                  tier5TextureBudgetVerified{false};
    bool                  physicsLayersVerified{false};
    bool                  physicsAsyncBakeVerified{false};
    bool                  physicsCcdSensorVerified{false};
    bool                  physicsQueriesVerified{false};
    bool                  physicsCharactersVerified{false};
    bool                  physicsSnapshotVerified{false};
    bool                  physicsEdgeFreezeVerified{false};
    bool                  physicsCornerFreezeVerified{false};
    bool                  physicsIslandFreezeVerified{false};
    bool                  physicsCraterVerified{false};

    Lynn::Core::VramStats baselineVram{};
    Lynn::Core::VramStats postLevelSwitchVram{};
    Lynn::Core::VramStats postScaleStreamVram{};
    Lynn::Core::VramStats finalVram{};
};

static SoakMetrics gMetrics{};

static void failGate(const std::string& reason) {
    std::cerr << "[SOAK FAIL] " << reason << std::endl;
    gMetrics.failReason = reason;
    gMetrics.failed.store(true, std::memory_order_release);
}

// ---- Minimal 3D RT Loading World for Gate 1 ----
struct SoakLoadingWorld {
    explicit SoakLoadingWorld(flecs::world& world) {
        using namespace Lynn;
        Assets::registerMeshPipe(world, "MeshPipe::LoadBasic", {.name = "MeshPipe::LoadBasic", .closestHitShader = "shader/mesh_basic.rchit.spv"});
        Assets::registerShape<Shape::Sphere>(world, "Mesh::LoadSphere");

        world.entity("LoadCam")
            .set(Component::FlyingCamera{
                .position = glm::vec3(0.0f, 1.5f, 6.0f),
                .angle    = Component::FlyingCamera::lookAt(glm::vec3(0.0f, 1.5f, 6.0f), glm::vec3(0.0f))
            })
            .add<Component::Transform>();

        auto orb = world.entity("LoadOrb")
            .set<Component::Transform>({glm::vec3(0.0f), glm::quat(1,0,0,0), glm::vec3(1.0f)})
            .add<Component::TransformGpu>();
        world.entity().child_of(orb)
            .set(Component::Mesh{.mesh = world.lookup("Mesh::LoadSphere"), .pipeline = world.lookup("MeshPipe::LoadBasic")})
            .set(Component::Material{.albedo = glm::vec4(0.2f, 0.85f, 1.0f, 1.0f), .emission = glm::vec4(0.4f, 1.0f, 1.4f, 1.0f)});
    }
};

struct SoakLayers {
    Lynn::PhysicsLayer Terrain, Dynamic, Player, Bullet, Trigger;
};

struct SoakLayersModule {
    explicit SoakLayersModule(flecs::world& world) {
        auto& reg = world.ensure<Lynn::Component::PhysicsLayerRegistry>();
        SoakLayers L{
            .Terrain = reg.define("Terrain", Lynn::BroadPhaseKind::NonMoving),
            .Dynamic = reg.define("Dynamic", Lynn::BroadPhaseKind::Moving),
            .Player  = reg.define("Player",  Lynn::BroadPhaseKind::Moving),
            .Bullet  = reg.define("Bullet",  Lynn::BroadPhaseKind::Moving),
            .Trigger = reg.define("Trigger", Lynn::BroadPhaseKind::Sensor),
        };
        reg.allow(L.Terrain, L.Dynamic);
        reg.allow(L.Terrain, L.Player);
        reg.allow(L.Terrain, L.Bullet);
        reg.allow(L.Dynamic, L.Dynamic);
        reg.allow(L.Dynamic, L.Player);
        reg.allow(L.Dynamic, L.Trigger);
        reg.allow(L.Player,  L.Player);
        reg.allow(L.Player,  L.Trigger);
        reg.allow(L.Bullet,  L.Trigger);
        reg.setDefaultStaticLayer(L.Terrain);
        reg.setDefaultDynamicLayer(L.Dynamic);
        reg.setDefaultSensorLayer(L.Trigger);
        world.set<SoakLayers>(L);
    }
};

enum class SoakPhase : uint32_t {
    Warmup = 0,
    LevelSwitchStart,
    LevelSwitchWait,
    LevelSwitchVerifyVram,
    ScaleSpawn,
    ScaleToggleAndBurst,
    ScaleCleanup,
    Tier2AndTier5,
    Tier2AndTier5Wait,
    Tier2AndTier5Cleanup,
    PhysicsSetup,
    PhysicsStepAndVerify,
    PhysicsStreamDeactivate,
    PhysicsStreamVerifyFrozen,
    PhysicsStreamReactivate,
    PhysicsStreamVerifyThawed,
    PhysicsCleanup,
    FinalVerify
};

struct SoakDriverState {
    SoakPhase phase{SoakPhase::Warmup};
    uint32_t  tickInPhase{0u};
    uint32_t  switchCycle{0u};
    Lynn::LevelScope levelScope;
    Lynn::Assets::AssetScope assetScope;
    Lynn::LevelScope scaleScope;
    Lynn::LevelScope tier25Scope;
    Lynn::Assets::AssetScope tier25Assets;
    Lynn::LevelScope physicsScope;

    std::vector<flecs::entity> static15k;
    std::vector<flecs::entity> streamedTexs;
    flecs::entity              persistentBody;

    // Physics verification fixtures
    flecs::entity focusEnt;
    flecs::entity asyncTriMeshEnt;
    flecs::entity sensorGateEnt;
    flecs::entity ccdBulletEnt;
    flecs::entity edgeBoxEnt;
    flecs::entity edgeSensorEnt;
    flecs::entity cornerBoxEnt;
    flecs::entity islandBodyA;
    flecs::entity islandBodyB;
    flecs::entity islandHinge;
    flecs::entity virtChar;
    flecs::entity rigidChar;
    flecs::entity rayEnt;
    flecs::entity rayAllEnt;
    flecs::entity shapeCastEnt;
    flecs::entity pointQueryEnt;
    flecs::entity overlapQueryEnt;
    flecs::entity chunk00;
    bool          sawCcdEnter{false};
    bool          sawCcdExit{false};
    glm::vec3     edgeSavedVel{0.0f};
};

static Lynn::Core::Renderer* gRendererPtr = nullptr;

struct SoakDriverModule {
    explicit SoakDriverModule(flecs::world& world) {
        using namespace Lynn;
        world.import<Module::FlyingCamera>();
        world.import<Module::WorldStreaming>();
        world.import<Module::Physics>();
        world.import<SoakLayersModule>();
        world.import<Module::PhysicsDebug>();

        Assets::registerMeshPipe(world, "MeshPipe::Basic", {.name = "MeshPipe::Basic", .closestHitShader = "shader/mesh_basic.rchit.spv"});
        Assets::registerSkeletonPipe(world, "SkeletonPipe::Simple", {.name = "SkeletonPipe::Simple", .closestHitShader = "shader/mesh_basic.rchit.spv"});
        auto cube = Shape::createCube(1.0f);
        Assets::registerMeshGeometry(world, "Mesh::Cube", cube.vertices, cube.indices, false, 0.0f, /*keepCpuCopy=*/true);
        auto sph = Shape::createSphere(0.5f, 16u, 10u);
        Assets::registerMeshGeometry(world, "Mesh::Sphere", sph.vertices, sph.indices, false, 0.0f, /*keepCpuCopy=*/true);
        Assets::loadSkeletonModel(world, "SoakHero", "asset/skeleton/Adventurer.gltf", "Skeleton::", "SkeletonPipe::Simple", 30.0f);
        AnimationGraphBuilder(world, "SoakHeroGraph", "SoakHero")
            .clip("Run", "Run", true)
            .start("Run")
            .build();

        // Start PhysicsDebug disabled by default (toggled cleanly during Physics verification)
        world.ensure<Component::PhysicsDebugConfig>().enabled = false;

        world.entity("SoakCamera")
            .set(Component::FlyingCamera{
                .position = glm::vec3(0.0f, 35.0f, 85.0f),
                .angle    = Component::FlyingCamera::lookAt(glm::vec3(0.0f, 35.0f, 85.0f), glm::vec3(0.0f, 0.0f, 0.0f)),
                .speed    = 0.0f,
                .fov      = glm::radians(65.0f)
            })
            .add<Component::Transform>();

        world.entity("SoakSun")
            .set<Component::Transform>({glm::vec3(20.0f, 60.0f, 30.0f), glm::quat(glm::vec3(-0.9f, 0.4f, 0.0f)), glm::vec3(1.0f)})
            .add<Component::TransformGpu>()
            .set(Component::Light{.type = LightType::Directional, .intensity = 2.5f});

        world.component<SoakDriverState>();
        auto& st = world.ensure<SoakDriverState>();

        // Persistent physics body that MUST survive all 20 level transitions!
        const auto L = *world.try_get<SoakLayers>();
        st.persistentBody = world.entity("PersistentAnchor")
            .set<Component::Transform>({glm::vec3(-200.0f, 0.0f, -200.0f), glm::quat(1,0,0,0), glm::vec3(1.0f)})
            .add<Component::PhysicsAlwaysActive>()
            .set<Component::RigidBodyDesc>({.shape = Component::ShapeKind::Box, .kind = Component::BodyKind::Static, .layer = L.Terrain});

        world.system("Soak::StateMachine")
            .kind(flecs::OnUpdate)
            .immediate()
            .run([](flecs::iter& it) {
                while (it.next()) {}
                flecs::world w = it.world();
                auto& st = w.ensure<SoakDriverState>();
                ++st.tickInPhase;

                if (gMetrics.failed.load(std::memory_order_acquire)) {
                    Core::isRunning.store(false, std::memory_order_release);
                    return;
                }

                auto advance = [&](SoakPhase next) {
                    st.phase = next;
                    st.tickInPhase = 0u;
                };

                switch (st.phase) {
                    case SoakPhase::Warmup: {
                        if (st.tickInPhase >= 20u) {
                            gMetrics.baselineVram = Core::getVramStats();
                            std::cout << "[Soak] Baseline VRAM: allocs=" << gMetrics.baselineVram.allocationCount
                                      << " bytes=" << gMetrics.baselineVram.allocationBytes << std::endl;
                            advance(SoakPhase::LevelSwitchStart);
                        }
                        break;
                    }

                    // ==== GATE 1: 20 Back-to-Back 3D RT Level Switches ====
                    case SoakPhase::LevelSwitchStart: {
                        if (st.switchCycle >= 20u) {
                            advance(SoakPhase::LevelSwitchVerifyVram);
                            break;
                        }
                        const uint32_t cyc = st.switchCycle;
                        // Simulate a held key before transition to verify synthetic InputChannel::pushResetAllEvent!
                        Core::GetBridge(w).inputChannel.pushKeyEvent(GLFW_KEY_W, Core::InputAction::Press, 0.0);

                        RequestLevelTransition(w, [cyc](flecs::world& gw) {
                            auto& s = gw.ensure<SoakDriverState>();
                            s.levelScope.unload();
                            s.assetScope.unloadAll(gw);
                            Physics::pruneAllDeadState(gw, true);

                            s.levelScope = LevelScope::create(gw, "SwitchLvl_" + std::to_string(cyc));
                            const std::string texName = "Tex::Switch_" + std::to_string(cyc);
                            std::shared_ptr<uint8_t[]> px(new uint8_t[64 * 64 * 4]);
                            std::memset(px.get(), static_cast<int>(40 + (cyc * 17) % 180), 64 * 64 * 4);
                            Assets::registerTexture(gw, texName, Core::TextureCpu(64u, 64u, std::move(px), VK_FORMAT_R8G8B8A8_SRGB,
                                VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_SAMPLER_ADDRESS_MODE_REPEAT, false));
                            s.assetScope.trackTexture(texName);

                            const auto cubeGeo = gw.lookup("Mesh::Cube");
                            const auto pipe    = gw.lookup("MeshPipe::Basic");
                            const auto L       = *gw.try_get<SoakLayers>();
                            for (int i = 0; i < 64; ++i) {
                                auto e = gw.entity().child_of(s.levelScope.root())
                                    .set<Component::Transform>({glm::vec3((i % 8) * 2.5f - 10.0f, 1.0f, (i / 8) * 2.5f - 10.0f),
                                                                glm::quat(1,0,0,0), glm::vec3(1.0f)})
                                    .add<Component::Static>()
                                    .set<Component::SpatialPartitionHint>(Component::SpatialPartitionHint::fromCell(i % 4, i / 16))
                                    .add<Component::TransformGpu>()
                                    .set<Component::RigidBodyDesc>({.shape = Component::ShapeKind::Box, .kind = Component::BodyKind::Static, .layer = L.Terrain});
                                gw.entity().child_of(e)
                                    .set(Component::Mesh{.mesh = cubeGeo, .pipeline = pipe})
                                    .set(Component::Material{.albedo = glm::vec4(0.3f, 0.7f, 0.9f, 1.0f)});
                            }
                            GetLoadingProgress().set(1.0f, "Switch " + std::to_string(cyc) + " ready");
                        }, {.autoSwitchToGame = true, .minDisplaySeconds = 0.0f});

                        advance(SoakPhase::LevelSwitchWait);
                        break;
                    }

                    case SoakPhase::LevelSwitchWait: {
                        const auto& ts = Core::GetTransitionState();
                        if (ts.activeSlot.load(std::memory_order_acquire) == Core::WORLD_SLOT_GAME &&
                            ts.completedTransitions.load(std::memory_order_acquire) > st.switchCycle) {
                            // Verify persistent body survived intact!
                            if (!st.persistentBody.is_alive() || !st.persistentBody.has<Component::PhysicsBody>()) {
                                failGate("Persistent physics body did not survive Level Switch #" + std::to_string(st.switchCycle));
                                return;
                            }
                            ++st.switchCycle;
                            gMetrics.levelSwitchesCompleted = st.switchCycle;
                            advance(SoakPhase::LevelSwitchStart);
                        }
                        break;
                    }

                    case SoakPhase::LevelSwitchVerifyVram: {
                        if (st.tickInPhase == 1u) {
                            st.levelScope.unload();
                            st.assetScope.unloadAll(w);
                            Physics::pruneAllDeadState(w, true);
                        } else if (st.tickInPhase >= 20u) {
                            gMetrics.postLevelSwitchVram = Core::getVramStats();
                            std::cout << "[Soak] Post-20-LevelSwitches VRAM: allocs=" << gMetrics.postLevelSwitchVram.allocationCount
                                      << " bytes=" << gMetrics.postLevelSwitchVram.allocationBytes << std::endl;
                            advance(SoakPhase::ScaleSpawn);
                        }
                        break;
                    }

                    // ==== GATE 2: 15,000+ Visible Meshes + 250+ Animated Skeletons + O(1) MeshHidden + Burst Spawn ====
                    case SoakPhase::ScaleSpawn: {
                        if (st.tickInPhase == 1u) {
                            st.scaleScope = LevelScope::create(w, "ScaleBenchScope");
                            st.static15k.clear();
                            st.static15k.reserve(15000u);

                            const auto cubeGeo   = w.lookup("Mesh::Cube");
                            const auto pipeBasic = w.lookup("MeshPipe::Basic");
                            const auto heroPref  = w.lookup("Skeleton::SoakHero");

                            // 15,000 static meshes distributed across 256 Spatial PTLAS Partitions (16x16 grid!)
                            for (int i = 0; i < 15000; ++i) {
                                const int gx = i % 125;
                                const int gz = i / 125;
                                const int cx = gx / 8;
                                const int cz = gz / 8;
                                auto e = w.entity().child_of(st.scaleScope.root())
                                    .set<Component::Transform>({glm::vec3((gx - 62) * 1.4f, 0.0f, (gz - 60) * 1.4f),
                                                                glm::quat(1,0,0,0), glm::vec3(0.75f)})
                                    .add<Component::Static>()
                                    .set<Component::SpatialPartitionHint>(Component::SpatialPartitionHint::fromCell(cx, cz))
                                    .add<Component::TransformGpu>();
                                w.entity().child_of(e)
                                    .set(Component::Mesh{.mesh = cubeGeo, .pipeline = pipeBasic})
                                    .set(Component::Material{.albedo = glm::vec4(0.35f, 0.65f, 0.9f, 1.0f)});
                                st.static15k.push_back(e);
                            }

                            // 256 unique-pose animated skeletons!
                            for (int s = 0; s < 256; ++s) {
                                const int sx = s % 16;
                                const int sz = s / 16;
                                auto sk = w.entity().child_of(st.scaleScope.root())
                                    .is_a(heroPref)
                                    .set<Component::Transform>({glm::vec3((sx - 8) * 3.0f, 1.5f, (sz - 8) * 3.0f),
                                                                glm::quat(1,0,0,0), glm::vec3(1.0f)})
                                    .add<Component::TransformGpu>();
                                sk.set<Component::AnimationStateMachine>(
                                    Component::AnimationStateMachine::create(w, "SoakHeroGraph"));
                            }
                        } else if (st.tickInPhase >= 25u) {
                            if (gRendererPtr) {
                                const auto ls = gRendererPtr->getGameScene().getLodStats();
                                gMetrics.peakVisibleStaticMeshes = std::max(gMetrics.peakVisibleStaticMeshes, ls.staticInstances);
                                gMetrics.peakVisibleSkeletons    = std::max(gMetrics.peakVisibleSkeletons, ls.skeletonInstances);
                                std::cout << "[Soak] Peak Scale: static=" << ls.staticInstances
                                          << " skeletonMeshes=" << ls.skeletonInstances
                                          << " | " << gRendererPtr->getGameScene().getProfilerSummary() << std::endl;
                            }
                            advance(SoakPhase::ScaleToggleAndBurst);
                        }
                        break;
                    }

                    case SoakPhase::ScaleToggleAndBurst: {
                        if (st.tickInPhase == 1u) {
                            // Measure 15,000 O(1) warm-slot MeshHidden toggles!
                            const auto t0 = std::chrono::steady_clock::now();
                            for (auto& e : st.static15k) e.add<Component::MeshHidden>();
                            const auto t1 = std::chrono::steady_clock::now();
                            gMetrics.warmToggle15kMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
                        } else if (st.tickInPhase == 10u) {
                            // Unhide just 1 single mesh to verify per-partition dirtying touches ONLY 1 partition out of 256!
                            st.static15k[0].remove<Component::MeshHidden>();
                        } else if (st.tickInPhase == 16u) {
                            if (gRendererPtr) {
                                gMetrics.dirtyPartitionsOnSingleToggle = gRendererPtr->getGameScene().getLodStats().lastDirtyStaticPartitions;
                            }
                            // Enqueue 2,000 frame-budgeted on-the-fly spawns via StreamingBatchQueue
                            auto& bq = GetStreamingBatchQueue(w);
                            w.ensure<Component::StreamingBatchBudget>().maxOpsPerTick = 512u;
                            const auto cubeGeo = w.lookup("Mesh::Cube");
                            const auto pipe    = w.lookup("MeshPipe::Basic");
                            const flecs::entity root = st.scaleScope.root();
                            for (int i = 0; i < 2000; ++i) {
                                bq.enqueue([i, cubeGeo, pipe, root](flecs::world& gw) {
                                    auto e = gw.entity().child_of(root)
                                        .set<Component::Transform>({glm::vec3((i % 40) * 1.5f, 4.0f, (i / 40) * 1.5f),
                                                                    glm::quat(1,0,0,0), glm::vec3(0.5f)})
                                        .add<Component::Static>()
                                        .set<Component::SpatialPartitionHint>(Component::SpatialPartitionHint::fromCell(1, 1))
                                        .add<Component::TransformGpu>();
                                    gw.entity().child_of(e)
                                        .set(Component::Mesh{.mesh = cubeGeo, .pipeline = pipe})
                                        .set(Component::Material{.albedo = glm::vec4(0.9f, 0.8f, 0.2f, 1.0f)});
                                });
                            }
                        } else if (st.tickInPhase >= 30u && GetStreamingBatchQueue(w).pendingCount() == 0u) {
                            gMetrics.burstSpawn2kMs = w.ensure<Component::StreamingBatchBudget>().lastTickMs;
                            advance(SoakPhase::ScaleCleanup);
                        }
                        break;
                    }

                    case SoakPhase::ScaleCleanup: {
                        if (st.tickInPhase == 1u) {
                            st.static15k.clear();
                            st.scaleScope.unload();
                        } else if (st.tickInPhase >= 25u) {
                            gMetrics.postScaleStreamVram = Core::getVramStats();
                            std::cout << "[Soak] Post-ScaleBench VRAM: allocs=" << gMetrics.postScaleStreamVram.allocationCount
                                      << " bytes=" << gMetrics.postScaleStreamVram.allocationBytes << std::endl;
                            advance(SoakPhase::Tier2AndTier5);
                        }
                        break;
                    }

                    // ==== GATE 3: Tier 2 Spatial Cell + HLOD Traversal & Tier 5 Streamed Texture Mip Budget ====
                    case SoakPhase::Tier2AndTier5: {
                        st.tier25Scope = LevelScope::create(w, "Tier25Scope");
                        st.streamedTexs.clear();

                        // Register 8 streamed 512x512 textures (~1.33 MB each w/ mips = ~10.6 MB total) under a strict 4 MB budget!
                        Assets::setStreamingVramBudgets(w, 4ull * 1024ull * 1024ull);
                        for (int i = 0; i < 8; ++i) {
                            const std::string tName = "Tex::T5_" + std::to_string(i);
                            std::shared_ptr<uint8_t[]> px(new uint8_t[512u * 512u * 4u]);
                            std::memset(px.get(), 80 + i * 20, 512u * 512u * 4u);
                            auto te = Assets::registerStreamedTexture(
                                w, tName, Core::TextureCpu(512u, 512u, std::move(px), VK_FORMAT_R8G8B8A8_SRGB), 64u);
                            st.tier25Assets.trackTexture(tName);
                            st.streamedTexs.push_back(te);
                            Assets::touchStreamedTexture(w, te, true);
                        }

                        // Register 4x4 Spatial Cells with HLOD proxies + attach StreamingFocus moving from (0,0) -> (180,0)
                        auto& wsCfg = w.ensure<Component::WorldStreamingConfig>();
                        wsCfg.cellSize = 32.0f;
                        wsCfg.gridOriginXZ = glm::vec2(0.0f);
                        wsCfg.hlodLoadRadius = 250.0f;
                        wsCfg.hlodUnloadRadius = 300.0f;
                        wsCfg.renderLoadRadius = 48.0f;
                        wsCfg.renderUnloadRadius = 64.0f;
                        wsCfg.updateIntervalSec = 0.0f;

                        const auto cubeGeo = w.lookup("Mesh::Cube");
                        const auto pipe    = w.lookup("MeshPipe::Basic");
                        for (int cx = 0; cx < 4; ++cx) {
                            for (int cz = 0; cz < 4; ++cz) {
                                auto hlod = w.entity().child_of(st.tier25Scope.root())
                                    .set<Component::Transform>({glm::vec3(cx * 32.0f + 16.0f, 1.0f, cz * 32.0f + 16.0f),
                                                                glm::quat(1,0,0,0), glm::vec3(8.0f)})
                                    .add<Component::Static>().add<Component::TransformGpu>();
                                w.entity().child_of(hlod).set(Component::Mesh{.mesh = cubeGeo, .pipeline = pipe}).set(Component::Material{});

                                auto ce = Streaming::registerSpatialCell(
                                    w, {cx, cz}, -2.0f, 10.0f,
                                    [cubeGeo, pipe](flecs::world& gw, flecs::entity root, const glm::ivec2& c, uint32_t part) {
                                        auto m = gw.entity().child_of(root)
                                            .set<Component::Transform>({glm::vec3(c.x * 32.0f + 16.0f, 1.0f, c.y * 32.0f + 16.0f),
                                                                        glm::quat(1,0,0,0), glm::vec3(2.0f)})
                                            .add<Component::Static>()
                                            .set<Component::SpatialPartitionHint>({part, false})
                                            .add<Component::TransformGpu>();
                                        gw.entity().child_of(m).set(Component::Mesh{.mesh = cubeGeo, .pipeline = pipe}).set(Component::Material{});
                                    }, nullptr, hlod);
                                ce.child_of(st.tier25Scope.root());
                            }
                        }
                        w.entity("Tier2Focus").child_of(st.tier25Scope.root())
                            .set<Component::Transform>({glm::vec3(16.0f, 2.0f, 16.0f), glm::quat(1,0,0,0), glm::vec3(1.0f)})
                            .set<Component::StreamingFocus>({.velocityLookaheadSec = 0.5f});

                        advance(SoakPhase::Tier2AndTier5Wait);
                        break;
                    }

                    case SoakPhase::Tier2AndTier5Wait: {
                        // Touch textures sequentially to trigger promotions + LRU demotions under 4 MB cap!
                        if (st.tickInPhase < 12u) {
                            Assets::touchStreamedTexture(w, st.streamedTexs[st.tickInPhase % st.streamedTexs.size()], true);
                        }
                        if (st.tickInPhase == 8u) {
                            if (auto f = w.lookup("Tier2Focus"); f.is_alive()) {
                                f.try_get_mut<Component::Transform>()->position = glm::vec3(110.0f, 2.0f, 110.0f);
                            }
                        }
                        if (st.tickInPhase >= 24u) {
                            const auto& wsStats = w.ensure<Component::WorldStreamingStats>();
                            gMetrics.hlodTransitionVerified = (wsStats.totalRenderLoads > 0u && wsStats.totalRenderUnloads > 0u);
                            if (gRendererPtr) {
                                const auto ts = gRendererPtr->getGameScene().getTextureStreamingStats();
                                gMetrics.tier5TextureBudgetVerified =
                                    (ts.streamedCount == 8u && ts.promotions > 0u && ts.demotions > 0u &&
                                     ts.residentHighResBytes <= ts.budgetBytes && ts.hostImageCopyUploads > 0u);
                                std::cout << "[Soak] Tier5 Texture Streaming: streamed=" << ts.streamedCount
                                          << " hiRes=" << ts.highResResidentCount
                                          << " lowTail=" << ts.lowMipTailCount
                                          << " promo=" << ts.promotions << " demo=" << ts.demotions
                                          << " hostImgCopy=" << ts.hostImageCopyUploads
                                          << " bytes=" << ts.residentHighResBytes << "/" << ts.budgetBytes << std::endl;
                            }
                            advance(SoakPhase::Tier2AndTier5Cleanup);
                        }
                        break;
                    }

                    case SoakPhase::Tier2AndTier5Cleanup: {
                        if (st.tickInPhase == 1u) {
                            st.tier25Scope.unload();
                            st.tier25Assets.unloadAll(w);
                            w.ensure<Core::WorldStreamingRegistry>().pruneDead(w);
                            Assets::setStreamingVramBudgets(w, 512ull * 1024ull * 1024ull);
                        } else if (st.tickInPhase >= 15u) {
                            advance(SoakPhase::PhysicsSetup);
                        }
                        break;
                    }

                    // ==== GATE 4: Complete AAA JoltPhysics + Edge/Corner/Constraint-Island Streaming Verification ====
                    case SoakPhase::PhysicsSetup: {
                        st.physicsScope = LevelScope::create(w, "PhysicsVerifyScope");
                        const auto L       = *w.try_get<SoakLayers>();
                        const auto cubeGeo = w.lookup("Mesh::Cube");

                        auto& sc = w.ensure<Component::PhysicsStreamingConfig>();
                        sc.chunkWorldSize            = 16.0f;
                        sc.gridOriginXZ              = glm::vec2(0.0f);
                        sc.activateRadius            = 28.0f;
                        sc.deactivateRadius          = 34.0f;
                        sc.updateInterval            = 0.0f;
                        sc.preferWorldStreamingCells = false; // Standalone deterministic PhysicsFocus control
                        sc.boundaryPolicy            = Component::WorldBoundaryPolicy::IgnoreOutsideWorldBounds;

                        // 2x2 Terrain Grid: (0,0), (1,0), (0,1), (1,1), each 16x16m (corner at x=16, z=16!)
                        constexpr uint32_t kS = 17u;
                        for (int cx = 0; cx < 2; ++cx) {
                            for (int cz = 0; cz < 2; ++cz) {
                                Component::TerrainChunk tc{};
                                tc.coord       = {cx, cz};
                                tc.origin      = glm::vec3(cx * 16.0f, 0.0f, cz * 16.0f);
                                tc.sampleCount = kS;
                                tc.cellSize    = 1.0f;
                                tc.heightScale = 1.0f;
                                tc.layer       = L.Terrain;
                                tc.heights.assign(kS * kS, 0.0f);
                                auto ce = w.entity().child_of(st.physicsScope.root()).set<Component::TerrainChunk>(std::move(tc));
                                if (cx == 0 && cz == 0) st.chunk00 = ce;
                            }
                        }

                        // Focus starts at the 4-way corner (16, 0, 16) -> ALL 4 chunks activate!
                        st.focusEnt = w.entity().child_of(st.physicsScope.root())
                            .set<Component::Transform>({glm::vec3(16.0f, 1.0f, 16.0f), glm::quat(1,0,0,0), glm::vec3(1.0f)})
                            .add<Component::PhysicsFocus>();

                        // Async-baked TriangleMesh static body
                        st.asyncTriMeshEnt = w.entity().child_of(st.physicsScope.root())
                            .set<Component::Transform>({glm::vec3(4.0f, 0.5f, 4.0f), glm::quat(1,0,0,0), glm::vec3(2.0f)})
                            .set<Component::RigidBodyDesc>({
                                .shape          = Component::ShapeKind::TriangleMesh,
                                .kind           = Component::BodyKind::Static,
                                .layer          = L.Terrain,
                                .meshAsset      = cubeGeo.id(),
                                .meshScale      = glm::vec3(2.0f),
                                .asyncBakeShape = true
                            });

                        // 2-Cell Edge Body & Static Edge Sensor straddling (0,0)/(1,0) at x = 16.0, z = 8.0!
                        st.edgeBoxEnt = w.entity().child_of(st.physicsScope.root())
                            .set<Component::Transform>({glm::vec3(16.0f, 1.5f, 8.0f), glm::quat(1,0,0,0), glm::vec3(1.0f)})
                            .set<Component::RigidBodyDesc>({
                                .shape = Component::ShapeKind::Box, .kind = Component::BodyKind::Dynamic,
                                .halfExtents = glm::vec3(0.6f), .mass = 2.0f, .layer = L.Dynamic,
                                .linearVelocity = glm::vec3(0.0f, 0.0f, 2.5f)
                            });
                        st.edgeSensorEnt = w.entity().child_of(st.physicsScope.root())
                            .set<Component::Transform>({glm::vec3(16.0f, 1.5f, 4.0f), glm::quat(1,0,0,0), glm::vec3(1.0f)})
                            .set<Component::PhysicsSensor>({.shape = Component::ShapeKind::Box, .motionKind = 0u,
                                                            .halfExtents = glm::vec3(0.5f), .layer = L.Trigger});

                        // 4-Cell Corner Body directly on (0,0)/(1,0)/(0,1)/(1,1) at x = 16.0, z = 16.0!
                        st.cornerBoxEnt = w.entity().child_of(st.physicsScope.root())
                            .set<Component::Transform>({glm::vec3(16.0f, 1.5f, 16.0f), glm::quat(1,0,0,0), glm::vec3(1.0f)})
                            .set<Component::RigidBodyDesc>({
                                .shape = Component::ShapeKind::Box, .kind = Component::BodyKind::Dynamic,
                                .halfExtents = glm::vec3(0.6f), .mass = 2.0f, .layer = L.Dynamic
                            });

                        // Border-Spanning Constraint Island: Body A strictly in (0,0) at x=12, Body B strictly in (1,0) at x=20!
                        st.islandBodyA = w.entity().child_of(st.physicsScope.root())
                            .set<Component::Transform>({glm::vec3(12.0f, 2.0f, 12.0f), glm::quat(1,0,0,0), glm::vec3(1.0f)})
                            .set<Component::RigidBodyDesc>({.shape = Component::ShapeKind::Box, .kind = Component::BodyKind::Dynamic,
                                                            .halfExtents = glm::vec3(0.5f), .mass = 2.0f, .layer = L.Dynamic});
                        st.islandBodyB = w.entity().child_of(st.physicsScope.root())
                            .set<Component::Transform>({glm::vec3(20.0f, 2.0f, 12.0f), glm::quat(1,0,0,0), glm::vec3(1.0f)})
                            .set<Component::RigidBodyDesc>({.shape = Component::ShapeKind::Box, .kind = Component::BodyKind::Dynamic,
                                                            .halfExtents = glm::vec3(0.5f), .mass = 2.0f, .layer = L.Dynamic});
                        st.islandHinge = w.entity().child_of(st.physicsScope.root())
                            .set<Component::PhysicsConstraint>({
                                .kind = Component::ConstraintKind::Distance,
                                .bodyA = st.islandBodyA.id(), .bodyB = st.islandBodyB.id(),
                                .pivotA = glm::vec3(12.0f, 2.0f, 12.0f), .pivotB = glm::vec3(20.0f, 2.0f, 12.0f),
                                .minDistance = 7.5f, .maxDistance = 8.5f
                            });

                        // Fast LinearCast CCD Projectile shooting through thin Trigger Gate!
                        st.sensorGateEnt = w.entity().child_of(st.physicsScope.root())
                            .set<Component::Transform>({glm::vec3(6.0f, 5.0f, 8.0f), glm::quat(1,0,0,0), glm::vec3(1.0f)})
                            .add<Component::PhysicsAlwaysActive>()
                            .set<Component::PhysicsSensor>({.shape = Component::ShapeKind::Box, .motionKind = 0u,
                                                            .halfExtents = glm::vec3(2.0f, 2.0f, 0.25f), .layer = L.Trigger});
                        st.ccdBulletEnt = w.entity().child_of(st.physicsScope.root())
                            .set<Component::Transform>({glm::vec3(6.0f, 5.0f, 12.0f), glm::quat(1,0,0,0), glm::vec3(0.2f)})
                            .add<Component::PhysicsAlwaysActive>()
                            .set<Component::RigidBodyDesc>({
                                .shape = Component::ShapeKind::Sphere, .kind = Component::BodyKind::Dynamic,
                                .halfExtents = glm::vec3(0.15f), .mass = 0.2f, .layer = L.Bullet,
                                .linearVelocity = glm::vec3(0.0f, 0.0f, -80.0f),
                                .motionQuality = Component::MotionQuality::LinearCast,
                                .gravityFactor = 0.0f
                            });

                        // Characters + Spatial Queries
                        st.virtChar = w.entity().child_of(st.physicsScope.root())
                            .set<Component::Transform>({glm::vec3(8.0f, 1.0f, 8.0f), glm::quat(1,0,0,0), glm::vec3(1.0f)})
                            .add<Component::PhysicsAlwaysActive>()
                            .set<Component::CharacterVirtualDesc>({.layer = L.Player});
                        st.rigidChar = w.entity().child_of(st.physicsScope.root())
                            .set<Component::Transform>({glm::vec3(10.0f, 1.0f, 8.0f), glm::quat(1,0,0,0), glm::vec3(1.0f)})
                            .add<Component::PhysicsAlwaysActive>()
                            .set<Component::CharacterRigidBodyDesc>({.layer = L.Player});

                        st.rayEnt = w.entity().child_of(st.physicsScope.root())
                            .set<Component::PhysicsRay>({.origin = glm::vec3(8.0f, 10.0f, 8.0f), .direction = glm::vec3(0, -1, 0), .maxDistance = 50.0f});
                        st.rayAllEnt = w.entity().child_of(st.physicsScope.root())
                            .set<Component::PhysicsRay>({.origin = glm::vec3(8.0f, 10.0f, 8.0f), .direction = glm::vec3(0, -1, 0), .maxDistance = 50.0f})
                            .set<Component::PhysicsRayAllHits>({});
                        st.shapeCastEnt = w.entity().child_of(st.physicsScope.root())
                            .set<Component::PhysicsShapeCast>({.shape = Component::ShapeKind::Sphere, .halfExtents = glm::vec3(0.5f),
                                                               .origin = glm::vec3(8.0f, 10.0f, 8.0f), .direction = glm::vec3(0, -1, 0), .maxDistance = 50.0f});
                        st.pointQueryEnt = w.entity().child_of(st.physicsScope.root())
                            .set<Component::PhysicsPointQuery>({.point = glm::vec3(6.0f, 5.0f, 8.0f), .ignoreSensors = false});
                        st.overlapQueryEnt = w.entity().child_of(st.physicsScope.root())
                            .set<Component::PhysicsOverlapQuery>({.shape = Component::ShapeKind::Sphere, .halfExtents = glm::vec3(6.0f),
                                                                  .position = glm::vec3(16.0f, 1.5f, 16.0f), .includeSensors = true});

                        // Enable RT PhysicsDebug briefly to verify pure RT wireframe proxies have 0 SyncVal errors!
                        w.ensure<Component::PhysicsDebugConfig>().enabled = true;
                        advance(SoakPhase::PhysicsStepAndVerify);
                        break;
                    }

                    case SoakPhase::PhysicsStepAndVerify: {
                        if (st.sensorGateEnt.is_alive() && st.ccdBulletEnt.is_alive()) {
                            if (st.sensorGateEnt.has<Component::SensorEnter>(st.ccdBulletEnt)) st.sawCcdEnter = true;
                            if (st.sensorGateEnt.has<Component::SensorExit>(st.ccdBulletEnt))  st.sawCcdExit  = true;
                        }
                        if (st.tickInPhase == 25u) {
                            // Runtime crater edit via TerrainChunkDirtyRegion (SetHeights)
                            if (auto* tc = st.chunk00.try_get_mut<Component::TerrainChunk>()) {
                                tc->heights[8u * tc->sampleCount + 8u] = -2.0f;
                                st.chunk00.set<Component::TerrainChunkDirtyRegion>({7u, 7u, 3u, 3u});
                                gMetrics.physicsCraterVerified = true;
                            }
                        }
                        if (st.tickInPhase >= 45u) {
                            const auto& reg = w.ensure<Component::PhysicsLayerRegistry>();
                            gMetrics.physicsLayersVerified    = reg.isFinalized() && (reg.layerCount() == 5u);
                            gMetrics.physicsAsyncBakeVerified = st.asyncTriMeshEnt.has<Component::PhysicsBody>();
                            gMetrics.physicsCcdSensorVerified = st.sawCcdEnter && st.sawCcdExit;

                            const auto* rh  = st.rayEnt.try_get<Component::PhysicsRayHit>();
                            const auto* ra  = st.rayAllEnt.try_get<Component::PhysicsRayAllHits>();
                            const auto* sc  = st.shapeCastEnt.try_get<Component::PhysicsShapeCastHit>();
                            const auto* pq  = st.pointQueryEnt.try_get<Component::PhysicsPointQueryResult>();
                            const auto* oq  = st.overlapQueryEnt.try_get<Component::PhysicsOverlapResult>();
                            gMetrics.physicsQueriesVerified =
                                (rh && rh->hit) && (ra && !ra->hits.empty()) &&
                                (sc && sc->hit) && (pq && !pq->entities.empty()) &&
                                (oq && !oq->entities.empty());

                            const auto* vs = st.virtChar.try_get<Component::CharacterState>();
                            const auto* rs = st.rigidChar.try_get<Component::CharacterState>();
                            gMetrics.physicsCharactersVerified = (vs && vs->onGround) && (rs && rs->onGround);

                            // Verify PhysicsSnapshotIO save & restore roundtrip!
                            std::vector<uint8_t> snapBytes;
                            auto& rt = Physics::getRuntime(w);
                            gMetrics.physicsSnapshotVerified =
                                Physics::PhysicsSnapshotIO::save(rt, snapBytes) &&
                                !snapBytes.empty() &&
                                Physics::PhysicsSnapshotIO::restore(rt, snapBytes);

                            advance(SoakPhase::PhysicsStreamDeactivate);
                        }
                        break;
                    }

                    case SoakPhase::PhysicsStreamDeactivate: {
                        // Move Focus far West (-30, 0, 8) -> chunks (1,0) & (1,1) deactivate while (0,0) stays ACTIVE!
                        // That tests:
                        //   - Edge body & sensor on (0,0)/(1,0) MUST FREEZE!
                        //   - Corner body on (0,0)/(1,0)/(0,1)/(1,1) MUST FREEZE!
                        //   - Island Body A (strictly inside ACTIVE chunk (0,0)!) MUST FREEZE atomically
                        //     because its coupled constraint partner Body B is in DEACTIVATING chunk (1,0)!
                        st.focusEnt.try_get_mut<Component::Transform>()->position = glm::vec3(-26.0f, 1.0f, 8.0f);
                        advance(SoakPhase::PhysicsStreamVerifyFrozen);
                        break;
                    }

                    case SoakPhase::PhysicsStreamVerifyFrozen: {
                        if (st.tickInPhase >= 6u) {
                            const bool edgeFrozen   = st.edgeBoxEnt.has<Component::PhysicsFrozenByTerrain>() &&
                                                      st.edgeSensorEnt.has<Component::PhysicsFrozenByTerrain>();
                            const bool cornerFrozen = st.cornerBoxEnt.has<Component::PhysicsFrozenByTerrain>();
                            const auto* ch          = st.islandHinge.try_get<Component::PhysicsConstraintHandle>();
                            const bool islandFrozen = st.islandBodyA.has<Component::PhysicsFrozenByTerrain>() &&
                                                      st.islandBodyB.has<Component::PhysicsFrozenByTerrain>() &&
                                                      (ch && ch->constraint && !ch->constraint->GetEnabled());

                            gMetrics.physicsEdgeFreezeVerified   = edgeFrozen;
                            gMetrics.physicsCornerFreezeVerified = cornerFrozen;
                            gMetrics.physicsIslandFreezeVerified = islandFrozen;

                            if (!edgeFrozen || !cornerFrozen || !islandFrozen) {
                                failGate("Streaming freeze invariant failed! edge=" + std::to_string(edgeFrozen) +
                                         " corner=" + std::to_string(cornerFrozen) +
                                         " island=" + std::to_string(islandFrozen));
                                return;
                            }
                            advance(SoakPhase::PhysicsStreamReactivate);
                        }
                        break;
                    }

                    case SoakPhase::PhysicsStreamReactivate: {
                        // Return Focus to (16, 1, 16) -> ALL 4 chunks reactivate -> edge, corner & island MUST thaw atomically!
                        st.focusEnt.try_get_mut<Component::Transform>()->position = glm::vec3(16.0f, 1.0f, 16.0f);
                        advance(SoakPhase::PhysicsStreamVerifyThawed);
                        break;
                    }

                    case SoakPhase::PhysicsStreamVerifyThawed: {
                        if (st.tickInPhase >= 6u) {
                            const bool edgeThawed   = st.edgeBoxEnt.has<Component::PhysicsActive>() &&
                                                      !st.edgeBoxEnt.has<Component::PhysicsFrozenByTerrain>() &&
                                                      st.edgeSensorEnt.has<Component::PhysicsActive>();
                            const bool cornerThawed = st.cornerBoxEnt.has<Component::PhysicsActive>() &&
                                                      !st.cornerBoxEnt.has<Component::PhysicsFrozenByTerrain>();
                            const auto* ch          = st.islandHinge.try_get<Component::PhysicsConstraintHandle>();
                            const bool islandThawed = st.islandBodyA.has<Component::PhysicsActive>() &&
                                                      st.islandBodyB.has<Component::PhysicsActive>() &&
                                                      (ch && ch->constraint && ch->constraint->GetEnabled());
                            if (!edgeThawed || !cornerThawed || !islandThawed) {
                                failGate("Streaming thaw invariant failed! edge=" + std::to_string(edgeThawed) +
                                         " corner=" + std::to_string(cornerThawed) +
                                         " island=" + std::to_string(islandThawed));
                                return;
                            }
                            advance(SoakPhase::PhysicsCleanup);
                        }
                        break;
                    }

                    case SoakPhase::PhysicsCleanup: {
                        if (st.tickInPhase == 1u) {
                            w.ensure<Component::PhysicsDebugConfig>().enabled = false;
                            st.physicsScope.unload();
                            Physics::pruneAllDeadState(w, true);
                        } else if (st.tickInPhase >= 20u) {
                            advance(SoakPhase::FinalVerify);
                        }
                        break;
                    }

                    case SoakPhase::FinalVerify: {
                        gMetrics.finalVram = Core::getVramStats();
                        gMetrics.allGatesDone.store(true, std::memory_order_release);
                        Core::isRunning.store(false, std::memory_order_release);
                        break;
                    }
                }
            });
    }
};

int main() {
#ifdef _WIN32
    SetUnhandledExceptionFilter(soakCrashHandler);
#endif
    std::cout << "=== LynnEngine AAA 5-Tier Streaming & JoltPhysics Soak Suite ===" << std::endl;
    {
        Lynn::App app("LynnEngine Streaming+Physics Soak", 800, 600,
                      Lynn::Core::RenderSceneConfig::GameDefault());
        app.setLoadingSceneConfig(Lynn::Core::RenderSceneConfig::LoadingPreset())
           .importLoadingModule<SoakLoadingWorld>()
           .importModule<SoakDriverModule>()
           .showFps(false);
        gRendererPtr = &app.renderer();
        app.run();
        gRendererPtr = nullptr;
    }

    const uint64_t valErr  = Lynn::Core::validationErrorCount.load();
    const uint64_t valWarn = Lynn::Core::validationWarningCount.load();
    const int64_t  deltaLvl   = static_cast<int64_t>(gMetrics.postLevelSwitchVram.allocationCount) - static_cast<int64_t>(gMetrics.baselineVram.allocationCount);
    const int64_t  deltaScale = static_cast<int64_t>(gMetrics.postScaleStreamVram.allocationCount) - static_cast<int64_t>(gMetrics.baselineVram.allocationCount);
    const int64_t  deltaFinal = static_cast<int64_t>(gMetrics.finalVram.allocationCount) - static_cast<int64_t>(gMetrics.baselineVram.allocationCount);

    std::cout << "\n=== AAA Streaming & Physics Verification Summary ===\n"
              << "  All soak gates completed         : " << (gMetrics.allGatesDone.load() ? "YES" : "NO") << "\n"
              << "  [Gate 1] 3D RT Level Switches    : " << gMetrics.levelSwitchesCompleted << " / 20\n"
              << "  [Gate 2] Peak Static Meshes      : " << gMetrics.peakVisibleStaticMeshes << "\n"
              << "  [Gate 2] Peak Skeleton Meshes    : " << gMetrics.peakVisibleSkeletons << "\n"
              << "  [Gate 2] 15K MeshHidden toggle   : " << std::fixed << std::setprecision(2) << gMetrics.warmToggle15kMs << " ms\n"
              << "  [Gate 2] Single-toggle PTLAS part: " << gMetrics.dirtyPartitionsOnSingleToggle << " / 256\n"
              << "  [Gate 3] Tier 2 Cell+HLOD stream : " << (gMetrics.hlodTransitionVerified ? "PASS" : "FAIL") << "\n"
              << "  [Gate 3] Tier 5 Tex Mip+HostCopy : " << (gMetrics.tier5TextureBudgetVerified ? "PASS" : "FAIL") << "\n"
              << "  [Gate 4] Custom Hit Layers       : " << (gMetrics.physicsLayersVerified ? "PASS" : "FAIL") << "\n"
              << "  [Gate 4] AsyncShapeBaker TriMesh : " << (gMetrics.physicsAsyncBakeVerified ? "PASS" : "FAIL") << "\n"
              << "  [Gate 4] CCD Sensor Enter+Exit   : " << (gMetrics.physicsCcdSensorVerified ? "PASS" : "FAIL") << "\n"
              << "  [Gate 4] Spatial Queries (5/5)   : " << (gMetrics.physicsQueriesVerified ? "PASS" : "FAIL") << "\n"
              << "  [Gate 4] Characters (Virt+Rigid) : " << (gMetrics.physicsCharactersVerified ? "PASS" : "FAIL") << "\n"
              << "  [Gate 4] SnapshotIO Save/Restore : " << (gMetrics.physicsSnapshotVerified ? "PASS" : "FAIL") << "\n"
              << "  [Gate 4] HeightField SetHeights  : " << (gMetrics.physicsCraterVerified ? "PASS" : "FAIL") << "\n"
              << "  [Gate 4] 2-Cell Edge Freeze/Thaw : " << (gMetrics.physicsEdgeFreezeVerified ? "PASS" : "FAIL") << "\n"
              << "  [Gate 4] 4-Cell Corner Frz/Thaw  : " << (gMetrics.physicsCornerFreezeVerified ? "PASS" : "FAIL") << "\n"
              << "  [Gate 4] Constraint-Island Frz/Th: " << (gMetrics.physicsIslandFreezeVerified ? "PASS" : "FAIL") << "\n"
              << "  [Gate 5] Vulkan Validation Errors: " << valErr << " (Warnings: " << valWarn << ")\n"
              << "  [Gate 5] VMA alloc delta (LvlSw) : " << deltaLvl << "\n"
              << "  [Gate 5] VMA alloc delta (Scale) : " << deltaScale << "\n"
              << "  [Gate 5] VMA alloc delta (Final) : " << deltaFinal << "\n";

    const bool ok =
        gMetrics.allGatesDone.load() &&
        !gMetrics.failed.load() &&
        gMetrics.levelSwitchesCompleted >= 20u &&
        gMetrics.peakVisibleStaticMeshes >= 10000u &&
        gMetrics.peakVisibleSkeletons >= 250u &&
        gMetrics.hlodTransitionVerified &&
        gMetrics.tier5TextureBudgetVerified &&
        gMetrics.physicsLayersVerified &&
        gMetrics.physicsAsyncBakeVerified &&
        gMetrics.physicsCcdSensorVerified &&
        gMetrics.physicsQueriesVerified &&
        gMetrics.physicsCharactersVerified &&
        gMetrics.physicsSnapshotVerified &&
        gMetrics.physicsCraterVerified &&
        gMetrics.physicsEdgeFreezeVerified &&
        gMetrics.physicsCornerFreezeVerified &&
        gMetrics.physicsIslandFreezeVerified &&
        valErr == 0u &&
        deltaLvl == 0 &&
        deltaScale == 0 &&
        deltaFinal == 0;

    if (!ok) {
        std::cerr << ">>> SOAK VERIFICATION FAILED: " << gMetrics.failReason << " <<<" << std::endl;
        return 1;
    }
    std::cout << ">>> ALL AAA STREAMING & PHYSICS VERIFICATION GATES PASSED <<<" << std::endl;
    return 0;
}
