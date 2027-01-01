#include "App.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace Lynn {

    App::App(const std::string& name, uint32_t width, uint32_t height, Core::RenderSceneConfig sceneConfig) {
        Core::applicationName = name;
        Core::windowTitle     = name;
        Core::windowWidth     = width;
        Core::windowHeight    = height;
        Core::vkExtent2D      = {width, height};
        Core::isRunning.store(true, std::memory_order_release);

        Core::WorldSlotConfig gameCfg{};
        gameCfg.name             = "Game";
        gameCfg.sceneConfig      = sceneConfig;
        gameCfg.targetEcsHz      = targetEcsHz_;
        gameCfg.parkWhenInactive = false;
        gameCfg.role             = Core::WorldRole::Game;

        slots_.push_back(std::make_unique<Core::WorldSlot>(Core::WORLD_SLOT_GAME, gameCfg));
        auto& gameSlot = *slots_[Core::WORLD_SLOT_GAME];

        Core::SetInputRoutingBridges(gameSlot.bridge.get(), nullptr);
        Core::SetThreadActiveBridge(gameSlot.bridge.get());

        renderer_ = std::make_unique<Core::Renderer>(sceneConfig, *gameSlot.bridge);
        initCoreModules(gameSlot.ecsWorld);
    }

    App::~App() {
        Core::isRunning.store(false, std::memory_order_release);
        Core::GetTransitionState().notifyAllSlots();

        // Join all ECS threads first, then destroy ECS worlds while bridges & renderer are still alive
        for (auto& slot : slots_) {
            if (slot && slot->ecsThread.joinable()) {
                slot->ecsThread.join();
            }
        }
        for (auto& slot : slots_) {
            if (slot) {
                Core::SetThreadActiveBridge(slot->bridge.get());
                slot->ecsWorld = flecs::world();
            }
        }
        renderer_.reset();
        slots_.clear();
        Core::SetThreadActiveBridge(nullptr);
        Core::SetInputRoutingBridges(nullptr, nullptr);
    }

    void App::initCoreModules(flecs::world& targetWorld) {
        targetWorld.import<Module::EcsRequestPhases>();
        targetWorld.component<Component::Static>();
        targetWorld.import<Module::Transform>();
        targetWorld.import<Module::TransformGpu>();
        targetWorld.import<Module::Material>();
        targetWorld.import<Module::Light>();
        targetWorld.import<Module::Mesh>();
        targetWorld.import<Module::Skeleton>();
        targetWorld.import<Module::AnimationStateMachine>();
        targetWorld.import<Module::StreamVisibility>();
        targetWorld.import<Module::StreamingBatch>();
        targetWorld.import<Module::InputState>();

        // Atomic end-of-tick ECS -> Renderer channel transfer
        targetWorld.system("EcsRequest::Transfer")
            .kind(targetWorld.lookup("Lynn::Module::EcsRequestPhases::EcsRequestTransfer"))
            .run([](flecs::iter& it) {
                GetChannel(it.world()).transfer();
            });
    }

    App& App::setLoadingSceneConfig(const Core::RenderSceneConfig& config) {
        loadingSceneConfig_ = config;
        return *this;
    }

    Core::WorldSlotId App::ensureLoadingSlot() {
        if (slots_.size() > Core::WORLD_SLOT_LOADING && slots_[Core::WORLD_SLOT_LOADING]) {
            return Core::WORLD_SLOT_LOADING;
        }
        Core::WorldSlotConfig loadCfg{};
        loadCfg.name             = "Loading";
        loadCfg.sceneConfig      = loadingSceneConfig_;
        loadCfg.targetEcsHz      = targetEcsHz_;
        loadCfg.parkWhenInactive = true; // 0% CPU usage during normal gameplay!
        loadCfg.role             = Core::WorldRole::Loading;

        const Core::WorldSlotId id = addWorldSlot(loadCfg);
        Core::SetInputRoutingBridges(
            slots_[Core::WORLD_SLOT_GAME]->bridge.get(),
            slots_[id]->bridge.get());
        return id;
    }

    Core::WorldSlotId App::addWorldSlot(const Core::WorldSlotConfig& config) {
        const Core::WorldSlotId id = static_cast<Core::WorldSlotId>(slots_.size());
        auto slot = std::make_unique<Core::WorldSlot>(id, config);
        const Core::WorldSlotId sceneId = renderer_->addScene(config.sceneConfig, *slot->bridge);
        LYNN_ASSERT(sceneId == id, "App", "addWorldSlot", "WorldSlotId mismatch with Renderer scene index.");

        Core::SetThreadActiveBridge(slot->bridge.get());
        initCoreModules(slot->ecsWorld);
        Core::SetThreadActiveBridge(slots_[Core::WORLD_SLOT_GAME]->bridge.get());

        slots_.push_back(std::move(slot));
        return id;
    }

    App& App::setOverlayPass(Core::WorldSlotId slotId, Core::IPostToneMapOverlayPass* overlay) {
        renderer_->setOverlayPass(slotId, overlay);
        return *this;
    }

    App& App::registerMeshPipe(const std::string& name, const RayTracingMeshPipelineConfig& config) {
        Assets::registerMeshPipe(world(), name, config);
        return *this;
    }

    App& App::unregisterMeshPipe(const std::string& name) {
        Assets::unregisterMeshPipe(world(), name);
        return *this;
    }

    App& App::registerSkeletonPipe(const std::string& name, const RayTracingMeshPipelineConfig& config) {
        Assets::registerSkeletonPipe(world(), name, config);
        return *this;
    }

    App& App::unregisterSkeletonPipe(const std::string& name) {
        Assets::unregisterSkeletonPipe(world(), name);
        return *this;
    }

    App& App::registerDeformPipe(const std::string& name, const DeformPipeConfig& config) {
        Assets::registerDeformPipe(world(), name, config);
        return *this;
    }

    App& App::unregisterDeformPipe(const std::string& name) {
        Assets::unregisterDeformPipe(world(), name);
        return *this;
    }

    App& App::setRayGenShader(const std::string& shaderPath) {
        Assets::setRayGenShader(world(), shaderPath);
        return *this;
    }

    App& App::setMissShader(uint32_t rayType, const std::string& shaderPath) {
        Assets::setMissShader(world(), rayType, shaderPath);
        return *this;
    }

    App& App::setRayTracingConfig(const RayTracingConfig& config) {
        Assets::updateRayTracingConfig(world(), config);
        return *this;
    }

    App& App::registerMesh(const std::string& name,
                           std::vector<Vertex::Mesh> vertices,
                           std::vector<uint32_t> indices,
                           bool allowBlasUpdate) {
        Assets::registerMeshGeometry(world(), name, std::move(vertices), std::move(indices), allowBlasUpdate);
        return *this;
    }

    App& App::registerTexture(const std::string& name, const std::string& filePath, VkFormat format) {
        Assets::registerTexture(world(), name, filePath, format);
        return *this;
    }

    App& App::loadModel(const std::string& prefabName,
                        const std::string& modelPath,
                        const std::string& defaultPipeName,
                        bool normalizeToUnitSize,
                        bool autoGenerateLods) {
        Assets::loadModel(world(), prefabName, modelPath, defaultPipeName, normalizeToUnitSize, autoGenerateLods);
        return *this;
    }

    App& App::loadSkeletonModel(const std::string& name,
                                const std::string& filePath,
                                const std::string& prefix,
                                const std::string& pipelineName,
                                float bakeFrameRate) {
        Assets::loadSkeletonModel(world(), name, filePath, prefix, pipelineName, bakeFrameRate);
        return *this;
    }

    App& App::loadSkeletonAnimations(const std::string& skeletonName,
                                     const std::string& filePath,
                                     float bakeFrameRate) {
        Assets::loadSkeletonAnimations(world(), skeletonName, filePath, bakeFrameRate);
        return *this;
    }

    uint32_t App::skeletonNode(const std::string& skeletonName, const std::string& nodeName) const {
        return Assets::skeletonNode(world(), skeletonName, nodeName);
    }

    App& App::registerModelGeometry(const std::string& geometryName,
                                    const std::string& modelPath,
                                    bool normalizeToUnitSize,
                                    bool allowBlasUpdate,
                                    bool autoGenerateLods) {
        Assets::registerModelGeometry(world(), geometryName, modelPath, normalizeToUnitSize, allowBlasUpdate, autoGenerateLods);
        return *this;
    }

    App& App::threads(uint32_t count) {
        if (count > 1u) {
            world().set_threads(static_cast<int32_t>(count));
        }
        return *this;
    }

    App& App::targetEcsHz(double hz) {
        targetEcsHz_ = std::max(1.0, hz);
        for (auto& slot : slots_) {
            if (slot) slot->targetEcsHz = targetEcsHz_;
        }
        return *this;
    }

    App& App::maxFrames(uint64_t frames) {
        maxFrames_ = frames;
        return *this;
    }

    App& App::showFps(bool enabled) {
        renderer_->setFpsPrintEnabled(enabled);
        return *this;
    }

    void App::runSlotEcsLoop(Core::WorldSlot& slot) {
        Core::SetThreadActiveBridge(slot.bridge.get());
        auto& ts = Core::GetTransitionState();

        const double targetDtSec = 1.0 / std::max(1.0, slot.targetEcsHz);
        using Clock = std::chrono::steady_clock;
        auto prev = Clock::now();

        #ifdef _WIN32
        HANDLE hTimer = CreateWaitableTimerExW(
            nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
        #endif

        while (Core::isRunning.load(std::memory_order_acquire)) {
            // Park inactive secondary slots (e.g., Loading World during gameplay) at ~0% CPU
            if (slot.parkWhenInactive &&
                ts.activeSlot.load(std::memory_order_acquire) != slot.id &&
                ts.requestedSlot.load(std::memory_order_acquire) != slot.id &&
                slot.bridge->worldActions.empty()) {
                std::unique_lock<std::mutex> lock(ts.slotWakeMutex);
                ts.slotWakeCv.wait_for(lock, std::chrono::milliseconds(16), [&]() {
                    return !Core::isRunning.load(std::memory_order_acquire) ||
                           ts.activeSlot.load(std::memory_order_acquire) == slot.id ||
                           ts.requestedSlot.load(std::memory_order_acquire) == slot.id ||
                           !slot.bridge->worldActions.empty();
                });
                prev = Clock::now();
                continue;
            }

            const auto frameStart = Clock::now();
            const float dt = std::clamp(
                std::chrono::duration<float>(frameStart - prev).count(),
                0.0001f, 0.05f);
            prev = frameStart;

            // Execute deferred out-of-ECS actions (level transitions, module imports/unloads, async callbacks)
            slot.bridge->worldActions.drainAndRun(slot.ecsWorld);

            // Pause Game ECS ticking while Game World is actively transitioning in Loading mode
            const bool isGameSlot = (slot.id == Core::WORLD_SLOT_GAME);
            const bool isTransitioning = isGameSlot &&
                (ts.activeSlot.load(std::memory_order_acquire) == Core::WORLD_SLOT_LOADING ||
                 ts.requestedSlot.load(std::memory_order_acquire) == Core::WORLD_SLOT_LOADING);

            if (!isTransitioning) {
                if (!slot.ecsWorld.progress(dt)) {
                    Core::isRunning.store(false, std::memory_order_release);
                    break;
                }
                if (ts.activeSlot.load(std::memory_order_acquire) == slot.id) {
                    renderer_->getFramerateMonitor().recordEcsFrame();
                }
            }

            const auto frameEnd = Clock::now();
            const double elapsedSec = std::chrono::duration<double>(frameEnd - frameStart).count();
            const double remainingSec = targetDtSec - elapsedSec;
            if (remainingSec > 0.0002) {
                #ifdef _WIN32
                if (hTimer != nullptr) {
                    LARGE_INTEGER dueTime{};
                    dueTime.QuadPart = -static_cast<LONGLONG>(remainingSec * 10'000'000.0);
                    SetWaitableTimer(hTimer, &dueTime, 0, nullptr, nullptr, FALSE);
                    WaitForSingleObject(hTimer, INFINITE);
                } else {
                    std::this_thread::sleep_for(std::chrono::duration<double>(remainingSec));
                }
                #else
                std::this_thread::sleep_for(std::chrono::duration<double>(remainingSec));
                #endif
            }
        }

        #ifdef _WIN32
        if (hTimer != nullptr) CloseHandle(hTimer);
        #endif
        Core::SetThreadActiveBridge(nullptr);
    }

    void App::run() {
        // Flush all setup-time asset/pipeline registrations for every WorldSlot before frame 0
        for (auto& slot : slots_) {
            if (slot) {
                slot->bridge->channel.transfer();
            }
        }

        // Launch one dedicated ECS thread per registered WorldSlot (default: Game + Loading if imported)
        for (auto& slot : slots_) {
            if (slot) {
                Core::WorldSlot* ptr = slot.get();
                slot->ecsThread = std::thread([this, ptr]() { runSlotEcsLoop(*ptr); });
            }
        }

        renderer_->run(maxFrames_);

        Core::isRunning.store(false, std::memory_order_release);
        Core::GetTransitionState().notifyAllSlots();

        for (auto& slot : slots_) {
            if (slot && slot->ecsThread.joinable()) {
                slot->ecsThread.join();
            }
        }
    }

} // namespace Lynn
