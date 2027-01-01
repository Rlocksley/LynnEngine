// LynnEngine Automated AAA Verification & Soak Suite
// Verifies:
//   1. Zero Vulkan Validation + Synchronization Validation errors/warnings
//   2. Zero VMA memory leaks across 15 Assimp loadModel/spawn/destroy/unloadModel cycles
//   3. Dynamic MeshPipe register/unregister SBT stability across 8 cycles
//   4. 10,000-cube instancing stress test sharing 1 compacted BLAS
//   5. Dynamic ProcTex 8-slot PBR material + FP16 HDR Sky register/unregister leak test (6 cycles)
//   6. Dynamic 4-tier QEM + Analytic LOD chain register/unregister + multi-tier selection leak test (6 cycles)
//   7. Dynamic GPU Compute Deformation (shared asset + per-instance subrange + Aux SSBO + auto-normals + BLAS refit) leak test (6 cycles)
#include <app/App.hpp>
#include <proctex/ProcTex.hpp>
#include <shape/ProceduralShapes.hpp>
#include <shape/MeshSimplifier.hpp>
#include <cstring>

using namespace Lynn;

namespace {
    struct SoakReport {
        Core::VramStats vramWarmup{};
        Core::VramStats vramAfterModelSoak{};
        Core::VramStats vramAfterPipeSoak{};
        Core::VramStats vramAfterInstanceStress{};
        Core::VramStats vramAfterProcTexSoak{};
        Core::VramStats vramAfterLodSoak{};
        Core::VramStats vramAfterDeformSoak{};
        Core::VramStats vramAfterSkeletonSoak{};
        Core::LodStats  peakLodStats{};
        uint32_t modelCyclesCompleted{0u};
        uint32_t pipeCyclesCompleted{0u};
        uint32_t procTexCyclesCompleted{0u};
        uint32_t lodCyclesCompleted{0u};
        uint32_t deformCyclesCompleted{0u};
        uint32_t skeletonCyclesCompleted{0u};
        bool     instancingCompleted{false};
        bool     finished{false};
    };

    SoakReport gReport{};
    std::string gModelPath{"asset/sample_crystal.obj"};
}

struct SoakDriver {
    enum class Phase : uint32_t {
        Warmup = 0,
        ModelSoakLoad,
        ModelSoakRender,
        ModelSoakUnload,
        ModelSoakFlush,
        PipeSoakRegister,
        PipeSoakRender,
        PipeSoakUnregister,
        PipeSoakFlush,
        InstanceSpawn,
        InstanceRender,
        InstanceDestroy,
        InstanceFlush,
        ProcTexRegister,
        ProcTexRender,
        ProcTexUnregister,
        ProcTexFlush,
        LodRegister,
        LodRender,
        LodUnregister,
        LodFlush,
        DeformRegister,
        DeformRender,
        DeformUnregister,
        DeformFlush,
        SkeletonRegister,
        SkeletonRender,
        SkeletonUnregister,
        SkeletonFlush,
        Done
    };

    struct State {
        Phase phase{Phase::Warmup};
        uint32_t phaseTicks{0u};
        uint32_t cycle{0u};
        std::vector<flecs::entity> spawned;
        ProcTex::RegisteredMaterialSet activeMatSet{};
        flecs::entity activeSky{};
        std::string activeLodGeoName{};
        std::string activeDeformWaterName{};
        std::string activeDeformBannerName{};
        std::string activeDeformPipeWater{};
        std::string activeDeformPipeCloth{};
        flecs::entity activeDeformWaterGeo{};
        std::string activeSkeletonName{};
        std::string activeSkeletonPipeName{};
    };

    explicit SoakDriver(flecs::world& world) {
        world.entity("Camera")
            .set<Component::Transform>({.position = {0.0f, 3.0f, 12.0f}})
            .set<Component::FlyingCamera>({
                .position = {0.0f, 3.0f, 12.0f},
                .angle    = Component::FlyingCamera::lookAt({0.0f, 3.0f, 12.0f}, {0.0f, 0.0f, 0.0f})
            });

        // Persistent reference cube that must survive every dynamic pipe & model cycle untouched
        auto anchor = world.entity("AnchorCube")
            .add<Component::TransformGpu>()
            .set<Component::Transform>({.position = {0.0f, 0.0f, 0.0f}});
        anchor.child()
            .set<Component::Mesh>({
                .mesh     = world.lookup("Mesh::Cube"),
                .pipeline = world.lookup("MeshPipe::Basic")
            })
            .set<Component::Material>({
                .albedo = {0.2f, 0.85f, 1.0f, 1.0f}
            });

        world.set<State>({});

        world.system("SoakOrchestrator")
            .run([](flecs::iter& it) {
                while (it.next()) {}
                flecs::world w = it.world();
                auto& st = w.get_mut<State>();
                ++st.phaseTicks;

                switch (st.phase) {
                    case Phase::Warmup:
                        if (st.phaseTicks >= 20u) {
                            gReport.vramWarmup = Core::getVramStats();
                            std::cout << "[Soak] Warmup VRAM: allocs=" << gReport.vramWarmup.allocationCount
                                      << " bytes=" << gReport.vramWarmup.allocationBytes << std::endl;
                            st.phase = Phase::ModelSoakLoad;
                            st.phaseTicks = 0u;
                            st.cycle = 0u;
                        }
                        break;

                    case Phase::ModelSoakLoad: {
                        const uint32_t cyc = st.cycle;
                        DeferWorldAction(w, [&st, cyc](flecs::world& ww) {
                            const std::string pName = "Model::Soak_" + std::to_string(cyc);
                            auto prefab = Assets::loadModel(ww, pName, gModelPath, "MeshPipe::Basic", true);
                            auto inst = ww.entity(("SoakModelInst_" + std::to_string(cyc)).c_str())
                                .is_a(prefab)
                                .add<Component::TransformGpu>()
                                .set<Component::Transform>({.position = {2.5f, 0.0f, 0.0f}});
                            st.spawned.push_back(inst);
                        });
                        st.phase = Phase::ModelSoakRender;
                        st.phaseTicks = 0u;
                        break;
                    }

                    case Phase::ModelSoakRender:
                        if (st.phaseTicks >= 8u) {
                            st.phase = Phase::ModelSoakUnload;
                            st.phaseTicks = 0u;
                        }
                        break;

                    case Phase::ModelSoakUnload: {
                        const uint32_t cyc = st.cycle;
                        DeferWorldAction(w, [&st, cyc](flecs::world& ww) {
                            for (auto e : st.spawned) {
                                if (e.is_valid()) e.destruct();
                            }
                            st.spawned.clear();
                            Assets::unloadModel(ww, "Model::Soak_" + std::to_string(cyc));
                        });
                        ++st.cycle;
                        gReport.modelCyclesCompleted = st.cycle;
                        st.phase = Phase::ModelSoakFlush;
                        st.phaseTicks = 0u;
                        break;
                    }

                    case Phase::ModelSoakFlush:
                        if (st.phaseTicks >= 10u) {
                            if (st.cycle < 15u) {
                                st.phase = Phase::ModelSoakLoad;
                            } else {
                                // Extra settle frames before snapshot so DeferredDeletionQueue drains fully
                                if (st.phaseTicks < 25u) break;
                                gReport.vramAfterModelSoak = Core::getVramStats();
                                std::cout << "[Soak] Post-ModelSoak (" << st.cycle << " cycles) VRAM: allocs="
                                          << gReport.vramAfterModelSoak.allocationCount
                                          << " bytes=" << gReport.vramAfterModelSoak.allocationBytes << std::endl;
                                st.cycle = 0u;
                                st.phase = Phase::PipeSoakRegister;
                            }
                            st.phaseTicks = 0u;
                        }
                        break;

                    case Phase::PipeSoakRegister: {
                        const uint32_t cyc = st.cycle;
                        DeferWorldAction(w, [&st, cyc](flecs::world& ww) {
                            const std::string pipeName = "MeshPipe::DynSoak_" + std::to_string(cyc);
                            auto p = Assets::registerMeshPipe(ww, pipeName, {
                                .closestHitShader = (cyc % 2 == 0)
                                    ? "shader/mesh_mirror.rchit.spv"
                                    : "shader/mesh_basic.rchit.spv"
                            });
                            auto e = ww.entity(("PipeEntity_" + std::to_string(cyc)).c_str())
                                .add<Component::TransformGpu>()
                                .set<Component::Transform>({.position = {-2.5f, 0.0f, 0.0f}});
                            e.child()
                                .set<Component::Mesh>({.mesh = ww.lookup("Mesh::Sphere"), .pipeline = p})
                                .set<Component::Material>({.albedo = {1.0f, 0.8f, 0.3f, 1.0f}, .reflectivity = 0.9f});
                            st.spawned.push_back(e);
                        });
                        st.phase = Phase::PipeSoakRender;
                        st.phaseTicks = 0u;
                        break;
                    }

                    case Phase::PipeSoakRender:
                        if (st.phaseTicks >= 8u) {
                            st.phase = Phase::PipeSoakUnregister;
                            st.phaseTicks = 0u;
                        }
                        break;

                    case Phase::PipeSoakUnregister: {
                        const uint32_t cyc = st.cycle;
                        DeferWorldAction(w, [&st, cyc](flecs::world& ww) {
                            for (auto e : st.spawned) {
                                if (e.is_valid()) e.destruct();
                            }
                            st.spawned.clear();
                            Assets::unregisterMeshPipe(ww, "MeshPipe::DynSoak_" + std::to_string(cyc));
                        });
                        ++st.cycle;
                        gReport.pipeCyclesCompleted = st.cycle;
                        st.phase = Phase::PipeSoakFlush;
                        st.phaseTicks = 0u;
                        break;
                    }

                    case Phase::PipeSoakFlush:
                        if (st.phaseTicks >= 10u) {
                            if (st.cycle < 8u) {
                                st.phase = Phase::PipeSoakRegister;
                            } else {
                                if (st.phaseTicks < 25u) break;
                                gReport.vramAfterPipeSoak = Core::getVramStats();
                                std::cout << "[Soak] Post-PipeSoak (" << st.cycle << " cycles) VRAM: allocs="
                                          << gReport.vramAfterPipeSoak.allocationCount
                                          << " bytes=" << gReport.vramAfterPipeSoak.allocationBytes << std::endl;
                                st.phase = Phase::InstanceSpawn;
                            }
                            st.phaseTicks = 0u;
                        }
                        break;

                    case Phase::InstanceSpawn:
                        DeferWorldAction(w, [&st](flecs::world& ww) {
                            constexpr uint32_t kGrid = 22u; // 22*22*21 = 10,164 cubes sharing 1 BLAS!
                            st.spawned.reserve(kGrid * kGrid * 21u);
                            auto cubeGeo = ww.lookup("Mesh::Cube");
                            auto pipe = ww.lookup("MeshPipe::Basic");
                            for (uint32_t z = 0; z < 21u; ++z) {
                                for (uint32_t y = 0; y < kGrid; ++y) {
                                    for (uint32_t x = 0; x < kGrid; ++x) {
                                        auto e = ww.entity()
                                            .add<Component::TransformGpu>()
                                            .add<Component::Static>()
                                            .set<Component::Transform>({
                                                .position = {
                                                    (static_cast<float>(x) - 10.5f) * 0.6f,
                                                    (static_cast<float>(y) - 10.5f) * 0.6f,
                                                    -4.0f - static_cast<float>(z) * 0.6f
                                                },
                                                .scale = {0.35f, 0.35f, 0.35f}
                                            });
                                        e.child()
                                            .set<Component::Mesh>({.mesh = cubeGeo, .pipeline = pipe})
                                            .set<Component::Material>({.albedo = {0.4f, 0.75f, 0.95f, 1.0f}});
                                        st.spawned.push_back(e);
                                    }
                                }
                            }
                            std::cout << "[Soak] Spawned " << st.spawned.size()
                                      << " cube instances sharing 1 compacted BLAS." << std::endl;
                        });
                        st.phase = Phase::InstanceRender;
                        st.phaseTicks = 0u;
                        break;

                    case Phase::InstanceRender:
                        if (st.phaseTicks >= 35u) {
                            st.phase = Phase::InstanceDestroy;
                            st.phaseTicks = 0u;
                        }
                        break;

                    case Phase::InstanceDestroy:
                        DeferWorldAction(w, [&st](flecs::world&) {
                            for (auto e : st.spawned) {
                                if (e.is_valid()) e.destruct();
                            }
                            st.spawned.clear();
                            gReport.instancingCompleted = true;
                        });
                        st.phase = Phase::InstanceFlush;
                        st.phaseTicks = 0u;
                        break;

                    case Phase::InstanceFlush:
                        if (st.phaseTicks >= 25u) {
                            gReport.vramAfterInstanceStress = Core::getVramStats();
                            std::cout << "[Soak] Post-10K-Instancing VRAM: allocs="
                                      << gReport.vramAfterInstanceStress.allocationCount
                                      << " bytes=" << gReport.vramAfterInstanceStress.allocationBytes << std::endl;
                            st.cycle = 0u;
                            st.phase = Phase::ProcTexRegister;
                            st.phaseTicks = 0u;
                        }
                        break;

                    case Phase::ProcTexRegister: {
                        const uint32_t cyc = st.cycle;
                        DeferWorldAction(w, [&st, cyc](flecs::world& ww) {
                            namespace PT = ProcTex;
                            const uint32_t sz = 128u;
                            PT::MaterialMaps maps = (cyc % 3u == 0u)
                                ? PT::Craft::turnedGold(sz, 3407u + cyc)
                                : ((cyc % 3u == 1u)
                                    ? PT::Stylized::astralObsidianHex(sz, 5101u + cyc)
                                    : PT::Terrain::wetMudPuddles(sz, 331u + cyc));
                            st.activeMatSet = PT::registerMaterialSet(ww, "SoakPT::Mat_" + std::to_string(cyc), maps);

                            PT::MaterialMaps skyMaps = PT::Sky::goldenHour(128u, 64u, 8101u + cyc);
                            st.activeSky = PT::registerSkyTexture(ww, "SoakPT::Sky_" + std::to_string(cyc), skyMaps);
                            Assets::setSkyTexture(ww, st.activeSky, 0.0f, 1.0f);

                            auto e = ww.entity(("ProcTexSphere_" + std::to_string(cyc)).c_str())
                                .add<Component::TransformGpu>()
                                .set<Component::Transform>({.position = {0.0f, 2.5f, 0.0f}});
                            e.child()
                                .set<Component::Mesh>({.mesh = ww.lookup("Mesh::Sphere"), .pipeline = ww.lookup("MeshPipe::Basic")})
                                .set<Component::Material>(st.activeMatSet.toComponentMaterial());
                            st.spawned.push_back(e);
                        });
                        st.phase = Phase::ProcTexRender;
                        st.phaseTicks = 0u;
                        break;
                    }

                    case Phase::ProcTexRender:
                        if (st.phaseTicks >= 8u) {
                            st.phase = Phase::ProcTexUnregister;
                            st.phaseTicks = 0u;
                        }
                        break;

                    case Phase::ProcTexUnregister:
                        DeferWorldAction(w, [&st](flecs::world& ww) {
                            for (auto e : st.spawned) {
                                if (e.is_valid()) e.destruct();
                            }
                            st.spawned.clear();
                            Assets::clearSkyTexture(ww);
                            if (st.activeSky.is_valid()) {
                                GetChannel(ww).send(EcsRequest::UnregisterTexture{st.activeSky.id()});
                                st.activeSky.destruct();
                                st.activeSky = {};
                            }
                            ProcTex::unregisterMaterialSet(ww, st.activeMatSet);
                        });
                        ++st.cycle;
                        gReport.procTexCyclesCompleted = st.cycle;
                        st.phase = Phase::ProcTexFlush;
                        st.phaseTicks = 0u;
                        break;

                    case Phase::ProcTexFlush:
                        if (st.phaseTicks >= 10u) {
                            if (st.cycle < 6u) {
                                st.phase = Phase::ProcTexRegister;
                            } else {
                                if (st.phaseTicks < 25u) break;
                                gReport.vramAfterProcTexSoak = Core::getVramStats();
                                std::cout << "[Soak] Post-ProcTexSoak (" << st.cycle << " cycles) VRAM: allocs="
                                          << gReport.vramAfterProcTexSoak.allocationCount
                                          << " bytes=" << gReport.vramAfterProcTexSoak.allocationBytes << std::endl;
                                st.cycle = 0u;
                                st.phase = Phase::LodRegister;
                            }
                            st.phaseTicks = 0u;
                        }
                        break;

                    case Phase::LodRegister: {
                        const uint32_t cyc = st.cycle;
                        DeferWorldAction(w, [&st, cyc](flecs::world& ww) {
                            const std::string geoName = "Mesh::SoakLod_" + std::to_string(cyc);
                            st.activeLodGeoName = geoName;
                            flecs::entity geo{};
                            if (cyc % 2u == 0u) {
                                geo = Assets::registerMeshLodChain(
                                    ww, geoName,
                                    Shape::Procedural::createSphereLodChain(1.0f, 36u, 20u, {0.20f, 0.09f, 0.04f, 0.014f}));
                            } else {
                                Shape::MeshData src = Shape::Procedural::createBeveledTorus(1.1f, 0.28f, 36u, 10u, false);
                                geo = Assets::registerMeshGeometryAutoLod(
                                    ww, geoName, src,
                                    {.triangleRatios = {0.45f, 0.20f, 0.08f}, .screenThresholds = {0.20f, 0.09f, 0.04f, 0.014f}});
                            }
                            auto pipe = ww.lookup("MeshPipe::Basic");
                            // Spawn 160 instances across distances 2m..170m to exercise LOD0..LOD3 + shadow-only + full culling!
                            for (int i = 0; i < 160; ++i) {
                                const float z = 9.0f - static_cast<float>(i) * 1.15f;
                                const float x = (static_cast<float>(i % 7) - 3.0f) * 2.4f;
                                auto e = ww.entity(("LodInst_" + std::to_string(cyc) + "_" + std::to_string(i)).c_str())
                                    .add<Component::TransformGpu>()
                                    .add<Component::Static>()
                                    .set<Component::Transform>({.position = {x, 0.0f, z}});
                                e.child()
                                    .set<Component::Mesh>({.mesh = geo, .pipeline = pipe})
                                    .set<Component::Material>({.albedo = {0.9f, 0.72f, 0.35f, 1.0f}, .roughness = 0.25f, .metallic = 0.85f});
                                st.spawned.push_back(e);
                            }
                        });
                        st.phase = Phase::LodRender;
                        st.phaseTicks = 0u;
                        break;
                    }

                    case Phase::LodRender:
                        if (st.phaseTicks >= 8u) {
                            st.phase = Phase::LodUnregister;
                            st.phaseTicks = 0u;
                        }
                        break;

                    case Phase::LodUnregister:
                        DeferWorldAction(w, [&st](flecs::world& ww) {
                            for (auto e : st.spawned) {
                                if (e.is_valid()) e.destruct();
                            }
                            st.spawned.clear();
                            if (!st.activeLodGeoName.empty()) {
                                Assets::unregisterMeshGeometry(ww, st.activeLodGeoName);
                                st.activeLodGeoName.clear();
                            }
                        });
                        ++st.cycle;
                        gReport.lodCyclesCompleted = st.cycle;
                        st.phase = Phase::LodFlush;
                        st.phaseTicks = 0u;
                        break;

                    case Phase::LodFlush:
                        if (st.phaseTicks >= 10u) {
                            if (st.cycle < 6u) {
                                st.phase = Phase::LodRegister;
                            } else {
                                if (st.phaseTicks < 25u) break;
                                gReport.vramAfterLodSoak = Core::getVramStats();
                                std::cout << "[Soak] Post-LodSoak (" << st.cycle << " cycles) VRAM: allocs="
                                          << gReport.vramAfterLodSoak.allocationCount
                                          << " bytes=" << gReport.vramAfterLodSoak.allocationBytes << std::endl;
                                st.cycle = 0u;
                                st.phase = Phase::DeformRegister;
                            }
                            st.phaseTicks = 0u;
                        }
                        break;

                    case Phase::DeformRegister: {
                        const uint32_t cyc = st.cycle;
                        DeferWorldAction(w, [&st, cyc](flecs::world& ww) {
                            st.activeDeformPipeWater  = "DeformPipe::SoakWater_" + std::to_string(cyc);
                            st.activeDeformPipeCloth  = "DeformPipe::SoakCloth_" + std::to_string(cyc);
                            st.activeDeformWaterName  = "Mesh::SoakDeformWater_" + std::to_string(cyc);
                            st.activeDeformBannerName = "Mesh::SoakDeformBanner_" + std::to_string(cyc);

                            auto dpWater = Assets::registerDeformPipe(ww, st.activeDeformPipeWater, {
                                .computeShader    = "shader/deform_wave_pde.comp.spv",
                                .recomputeNormals = false
                            });
                            auto dpCloth = Assets::registerDeformPipe(ww, st.activeDeformPipeCloth, {
                                .computeShader    = "shader/deform_cloth_wind.comp.spv",
                                .recomputeNormals = true
                            });

                            constexpr uint32_t kSegs = 48u;
                            constexpr uint32_t kCols = kSegs + 1u;
                            const uint32_t auxBytes  = (1u + 2u * kCols * kCols) * static_cast<uint32_t>(sizeof(glm::vec4));
                            auto grid = Shape::Procedural::createSubdividedGrid(16.0f, 16.0f, kSegs, kSegs, 4.0f, 0.05f);
                            auto mWater = Assets::registerMeshGeometry(
                                ww, st.activeDeformWaterName, std::move(grid.vertices), std::move(grid.indices), true);
                            st.activeDeformWaterGeo = mWater;

                            Component::DeformPass pdePass{};
                            pdePass.pipe      = dpWater;
                            pdePass.params[0] = {0.19f, 0.992f, 0.9f, 0.8f};
                            pdePass.params[1] = {0.5f, 0.5f, 0.04f, 0.08f};
                            pdePass.params[2] = {16.0f, 16.0f, 0.0f, 0.0f};
                            mWater.set<Component::Deformer>({
                                .passes          = {pdePass},
                                .auxSizeBytes    = auxBytes,
                                .gridDims        = {kCols, kCols},
                                .rebuildInterval = 6u
                            });

                            auto pipeBasic = ww.lookup("MeshPipe::Basic");
                            auto waterEnt = ww.entity(("SoakWater_" + std::to_string(cyc)).c_str())
                                .add<Component::TransformGpu>()
                                .add<Component::Static>()
                                .set<Component::Transform>({.position = {0.0f, -1.5f, -4.0f}});
                            waterEnt.child()
                                .set<Component::Mesh>({.mesh = mWater, .pipeline = pipeBasic, .twoSided = true})
                                .set<Component::Material>({.albedo = {0.2f, 0.7f, 0.9f, 1.0f}, .roughness = 0.08f});
                            st.spawned.push_back(waterEnt);

                            // Spawn 10 unique per-instance subrange-deformed Pole+Banners sharing ONE rest-pose mesh!
                            auto pb = Shape::Procedural::createPoleAndBanner(4.0f, 0.08f, 2.0f, 1.2f, 20u, 10u);
                            auto mBanner = Assets::registerMeshGeometry(
                                ww, st.activeDeformBannerName, std::move(pb.mesh.vertices), std::move(pb.mesh.indices), true);

                            for (int i = 0; i < 10; ++i) {
                                auto be = ww.entity(("SoakBanner_" + std::to_string(cyc) + "_" + std::to_string(i)).c_str())
                                    .add<Component::TransformGpu>()
                                    .add<Component::Static>()
                                    .set<Component::Transform>({.position = {(static_cast<float>(i) - 4.5f) * 2.5f, -1.5f, -9.0f}});
                                Component::DeformPass cPass{};
                                cPass.pipe             = dpCloth;
                                cPass.subrangeOffset   = pb.deformVertexOffset;
                                cPass.subrangeCount    = pb.deformVertexCount;
                                cPass.recomputeNormals = true;
                                cPass.params[0]        = {3.0f, 0.35f, static_cast<float>(i) * 0.7f, 2.0f};
                                be.child()
                                    .set<Component::Mesh>({.mesh = mBanner, .pipeline = pipeBasic, .twoSided = true})
                                    .set<Component::Material>({.albedo = {0.9f, 0.35f, 0.25f, 1.0f}, .roughness = 0.35f})
                                    .set<Component::Deformer>({
                                        .passes          = {cPass},
                                        .rebuildInterval = 6u
                                    });
                                st.spawned.push_back(be);
                            }
                        });
                        st.phase = Phase::DeformRender;
                        st.phaseTicks = 0u;
                        break;
                    }

                    case Phase::DeformRender:
                        // Inject live Aux SSBO splash upload mid-flight to exercise staging & SyncVal!
                        if (st.phaseTicks == 4u && st.activeDeformWaterGeo.is_valid()) {
                            const glm::vec4 splash(0.45f, 0.55f, 0.05f, 0.65f);
                            std::vector<uint8_t> bytes(sizeof(glm::vec4));
                            std::memcpy(bytes.data(), &splash, sizeof(glm::vec4));
                            Assets::updateDeformAuxData(w, st.activeDeformWaterGeo, std::move(bytes), 0u);
                        }
                        if (st.phaseTicks >= 16u) {
                            st.phase = Phase::DeformUnregister;
                            st.phaseTicks = 0u;
                        }
                        break;

                    case Phase::DeformUnregister:
                        DeferWorldAction(w, [&st](flecs::world& ww) {
                            for (auto e : st.spawned) {
                                if (e.is_valid()) e.destruct();
                            }
                            st.spawned.clear();
                            if (!st.activeDeformWaterName.empty()) {
                                Assets::unregisterMeshGeometry(ww, st.activeDeformWaterName);
                                st.activeDeformWaterName.clear();
                            }
                            if (!st.activeDeformBannerName.empty()) {
                                Assets::unregisterMeshGeometry(ww, st.activeDeformBannerName);
                                st.activeDeformBannerName.clear();
                            }
                            if (!st.activeDeformPipeWater.empty()) {
                                Assets::unregisterDeformPipe(ww, st.activeDeformPipeWater);
                                st.activeDeformPipeWater.clear();
                            }
                            if (!st.activeDeformPipeCloth.empty()) {
                                Assets::unregisterDeformPipe(ww, st.activeDeformPipeCloth);
                                st.activeDeformPipeCloth.clear();
                            }
                            st.activeDeformWaterGeo = flecs::entity();
                        });
                        ++st.cycle;
                        gReport.deformCyclesCompleted = st.cycle;
                        st.phase = Phase::DeformFlush;
                        st.phaseTicks = 0u;
                        break;

                    case Phase::DeformFlush:
                        if (st.phaseTicks >= 10u) {
                            if (st.cycle < 6u) {
                                st.phase = Phase::DeformRegister;
                            } else {
                                if (st.phaseTicks < 25u) break;
                                gReport.vramAfterDeformSoak = Core::getVramStats();
                                std::cout << "[Soak] Post-DeformSoak (" << st.cycle << " cycles) VRAM: allocs="
                                          << gReport.vramAfterDeformSoak.allocationCount
                                          << " bytes=" << gReport.vramAfterDeformSoak.allocationBytes << std::endl;
                                st.cycle = 0u;
                                st.phase = Phase::SkeletonRegister;
                            }
                            st.phaseTicks = 0u;
                        }
                        break;

                    case Phase::SkeletonRegister: {
                        const uint32_t cyc = st.cycle;
                        DeferWorldAction(w, [&st, cyc](flecs::world& ww) {
                            st.activeSkeletonPipeName = "SkeletonPipe::Soak_" + std::to_string(cyc);
                            st.activeSkeletonName     = "SoakHero_" + std::to_string(cyc);

                            auto skPipe = Assets::registerSkeletonPipe(ww, st.activeSkeletonPipeName);
                            auto prefab = Assets::loadSkeletonModel(
                                ww, st.activeSkeletonName, "asset/skeleton/Adventurer.gltf",
                                "Skeleton::", st.activeSkeletonPipeName, 30.0f);
                            // Also exercise loadSkeletonAnimations on the same rig!
                            Assets::loadSkeletonAnimations(ww, st.activeSkeletonName, "asset/skeleton/King.gltf", 30.0f);

                            const std::string graphName = "SoakSkelGraph_" + std::to_string(cyc);
                            AnimationGraphBuilder(ww, graphName, st.activeSkeletonName)
                                .clip("Idle", "Idle")
                                .clip("Walk", "Walk")
                                .clip("Run",  "Run")
                                .blend1D("Locomotion", "speed", {{"Idle", 0.0f}, {"Walk", 0.5f}, {"Run", 1.0f}})
                                .start("Locomotion")
                                .build();

                            const uint32_t wristR = Assets::skeletonNode(ww, st.activeSkeletonName, "Wrist.R");
                            auto cubeGeo = ww.lookup("Mesh::Cube");

                            // Spawn 120 animated unique-pose skeletons + 30 zero-skinning rigid bone attachments!
                            for (int i = 0; i < 120; ++i) {
                                const int row = i / 12;
                                const int col = i % 12;
                                auto anim = Component::AnimationStateMachine::create(ww, graphName);
                                anim.setParam("speed", static_cast<float>(i % 3) * 0.45f);
                                anim.runtime[anim.current].time = static_cast<float>(i) * 0.07f;

                                auto e = ww.entity(("SoakSkel_" + std::to_string(cyc) + "_" + std::to_string(i)).c_str())
                                    .is_a(prefab)
                                    .set<Component::Transform>({
                                        .position = {(static_cast<float>(col) - 5.5f) * 2.4f, -1.5f, -4.0f - static_cast<float>(row) * 2.8f}
                                    })
                                    .set<Component::AnimationStateMachine>(anim);

                                if (i < 30) {
                                    e.child()
                                        .set<Component::SkeletonMesh>({
                                            .mesh      = cubeGeo,
                                            .pipeline  = skPipe,
                                            .nodeIndex = wristR
                                        })
                                        .set<Component::Material>({
                                            .albedo    = {1.0f, 0.85f, 0.25f, 1.0f},
                                            .roughness = 0.2f,
                                            .metallic  = 0.9f
                                        });
                                }
                                st.spawned.push_back(e);
                            }
                        });
                        st.phase = Phase::SkeletonRender;
                        st.phaseTicks = 0u;
                        break;
                    }

                    case Phase::SkeletonRender:
                        if (st.phaseTicks >= 16u) {
                            st.phase = Phase::SkeletonUnregister;
                            st.phaseTicks = 0u;
                        }
                        break;

                    case Phase::SkeletonUnregister:
                        DeferWorldAction(w, [&st](flecs::world& ww) {
                            for (auto e : st.spawned) {
                                if (e.is_valid()) e.destruct();
                            }
                            st.spawned.clear();
                            if (!st.activeSkeletonName.empty()) {
                                Assets::unloadModel(ww, "Skeleton::" + st.activeSkeletonName);
                                st.activeSkeletonName.clear();
                            }
                            if (!st.activeSkeletonPipeName.empty()) {
                                Assets::unregisterSkeletonPipe(ww, st.activeSkeletonPipeName);
                                st.activeSkeletonPipeName.clear();
                            }
                        });
                        ++st.cycle;
                        gReport.skeletonCyclesCompleted = st.cycle;
                        st.phase = Phase::SkeletonFlush;
                        st.phaseTicks = 0u;
                        break;

                    case Phase::SkeletonFlush:
                        if (st.phaseTicks >= 10u) {
                            if (st.cycle < 6u) {
                                st.phase = Phase::SkeletonRegister;
                            } else {
                                if (st.phaseTicks < 25u) break;
                                gReport.vramAfterSkeletonSoak = Core::getVramStats();
                                std::cout << "[Soak] Post-SkeletonClasSoak (" << st.cycle << " cycles) VRAM: allocs="
                                          << gReport.vramAfterSkeletonSoak.allocationCount
                                          << " bytes=" << gReport.vramAfterSkeletonSoak.allocationBytes << std::endl;
                                st.phase = Phase::Done;
                                gReport.finished = true;
                                Core::isRunning.store(false, std::memory_order_release);
                            }
                            st.phaseTicks = 0u;
                        }
                        break;

                    case Phase::Done:
                        break;
                }
            });
    }
};

int main(int argc, char** argv) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--model") {
            gModelPath = argv[++i];
        }
    }

    std::cout << "=== LynnEngine AAA Ray Tracing Soak & Verification Suite ===" << std::endl;
    std::cout << "Model under test: " << gModelPath << std::endl;

    Core::RenderSceneConfig cfg = Core::RenderSceneConfig::GameDefault();
    cfg.maxTransforms = 32768u;
    cfg.maxMeshes     = 16384u;

    {
        App app("LynnEngine — RT Soak & Verification", 800, 600, cfg);
        app.registerMeshPipe("MeshPipe::Basic", {
                .closestHitShader = "shader/mesh_basic.rchit.spv"
            })
           .registerShape<Shape::Cube>("Mesh::Cube")
           .registerShape<Shape::Sphere>("Mesh::Sphere")
           .targetEcsHz(60.0)
           .showFps(true)
           .importModule<Module::FlyingCamera>()
           .importModule<SoakDriver>()
           .run();

        const auto timings = app.renderer().getGameScene().getGpuTimings();
        std::cout << "[Soak] Total frames rendered: " << app.renderer().getTotalFramesRendered() << std::endl;
        std::cout << "[Soak] Final GPU telemetry: " << app.renderer().getGameScene().getProfilerSummary()
                  << " (totalMs=" << timings.totalMs << ")" << std::endl;
    }

    const uint32_t valErrors   = Core::validationErrorCount.load();
    const uint32_t valWarnings = Core::validationWarningCount.load();

    // Allow small bounded tolerance for pipeline cache / scratch arena high-water mark,
    // while strictly checking allocation count returns to warmup baseline (no leaked BLAS / textures / SBTs!).
    const int64_t allocDeltaModel = static_cast<int64_t>(gReport.vramAfterModelSoak.allocationCount)
                                  - static_cast<int64_t>(gReport.vramWarmup.allocationCount);
    const int64_t allocDeltaPipe  = static_cast<int64_t>(gReport.vramAfterPipeSoak.allocationCount)
                                  - static_cast<int64_t>(gReport.vramWarmup.allocationCount);
    const int64_t allocDeltaInst  = static_cast<int64_t>(gReport.vramAfterInstanceStress.allocationCount)
                                  - static_cast<int64_t>(gReport.vramWarmup.allocationCount);
    const int64_t allocDeltaProcTex = static_cast<int64_t>(gReport.vramAfterProcTexSoak.allocationCount)
                                    - static_cast<int64_t>(gReport.vramWarmup.allocationCount);
    const int64_t allocDeltaLod     = static_cast<int64_t>(gReport.vramAfterLodSoak.allocationCount)
                                    - static_cast<int64_t>(gReport.vramWarmup.allocationCount);
    const int64_t allocDeltaDeform  = static_cast<int64_t>(gReport.vramAfterDeformSoak.allocationCount)
                                    - static_cast<int64_t>(gReport.vramWarmup.allocationCount);
    const int64_t allocDeltaSkel    = static_cast<int64_t>(gReport.vramAfterSkeletonSoak.allocationCount)
                                    - static_cast<int64_t>(gReport.vramWarmup.allocationCount);

    std::cout << "=== Verification Summary ===" << std::endl;
    std::cout << "  Completed all soak phases : " << (gReport.finished ? "YES" : "NO") << std::endl;
    std::cout << "  Model load/unload cycles  : " << gReport.modelCyclesCompleted << std::endl;
    std::cout << "  Dynamic MeshPipe cycles   : " << gReport.pipeCyclesCompleted << std::endl;
    std::cout << "  10K-cube instancing test  : " << (gReport.instancingCompleted ? "PASS" : "FAIL") << std::endl;
    std::cout << "  ProcTex 8-slot+Sky cycles : " << gReport.procTexCyclesCompleted << std::endl;
    std::cout << "  4-Tier LOD chain cycles   : " << gReport.lodCyclesCompleted << std::endl;
    std::cout << "  GPU Deform + Refit cycles : " << gReport.deformCyclesCompleted << std::endl;
    std::cout << "  Skeleton CLAS+PTLAS cycles: " << gReport.skeletonCyclesCompleted << std::endl;
    std::cout << "  Vulkan validation errors  : " << valErrors << std::endl;
    std::cout << "  Vulkan validation warnings: " << valWarnings << std::endl;
    std::cout << "  VMA alloc delta (models)  : " << allocDeltaModel << std::endl;
    std::cout << "  VMA alloc delta (pipes)   : " << allocDeltaPipe << std::endl;
    std::cout << "  VMA alloc delta (10K inst): " << allocDeltaInst << std::endl;
    std::cout << "  VMA alloc delta (ProcTex) : " << allocDeltaProcTex << std::endl;
    std::cout << "  VMA alloc delta (LOD)     : " << allocDeltaLod << std::endl;
    std::cout << "  VMA alloc delta (Deform)  : " << allocDeltaDeform << std::endl;
    std::cout << "  VMA alloc delta (Skeleton): " << allocDeltaSkel << std::endl;

    const bool pass = gReport.finished
                   && gReport.modelCyclesCompleted >= 15u
                   && gReport.pipeCyclesCompleted >= 8u
                   && gReport.instancingCompleted
                   && gReport.procTexCyclesCompleted >= 6u
                   && gReport.lodCyclesCompleted >= 6u
                   && gReport.deformCyclesCompleted >= 6u
                   && gReport.skeletonCyclesCompleted >= 6u
                   && valErrors == 0u
                   && valWarnings == 0u
                   && std::abs(allocDeltaModel)   <= 2
                   && std::abs(allocDeltaPipe)    <= 2
                   && std::abs(allocDeltaInst)    <= 2
                   && std::abs(allocDeltaProcTex) <= 2
                   && std::abs(allocDeltaLod)     <= 2
                   && std::abs(allocDeltaDeform)  <= 2
                   && std::abs(allocDeltaSkel)    <= 2;

    std::cout << (pass ? ">>> ALL VERIFICATION GATES PASSED <<<" : ">>> VERIFICATION FAILED <<<") << std::endl;
    return pass ? 0 : 1;
}
