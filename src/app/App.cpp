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

        Core::SetInputRoutingBridges(&gameBridge_, nullptr);
        Core::SetThreadActiveBridge(&gameBridge_);
        Core::AttachWorldBridge(gameWorld_, gameBridge_);

        renderer_ = std::make_unique<Core::Renderer>(sceneConfig, gameBridge_);
        initCoreModules();
    }

    App::~App() {
        Core::isRunning.store(false, std::memory_order_release);
        // Destroy ECS world first while bridge & renderer are still alive so OnRemove observers cleanly enqueue,
        // then destroy Renderer (which waits idle and destroys Vulkan core).
        gameWorld_ = flecs::world();
        renderer_.reset();
        Core::SetThreadActiveBridge(nullptr);
        Core::SetInputRoutingBridges(nullptr, nullptr);
    }

    void App::initCoreModules() {
        gameWorld_.import<Module::EcsRequestPhases>();
        gameWorld_.component<Component::Static>();
        gameWorld_.import<Module::Transform>();
        gameWorld_.import<Module::TransformGpu>();
        gameWorld_.import<Module::Material>();
        gameWorld_.import<Module::Light>();
        gameWorld_.import<Module::Mesh>();
        gameWorld_.import<Module::Skeleton>();
        gameWorld_.import<Module::AnimationStateMachine>();
        gameWorld_.import<Module::InputState>();

        // Atomic end-of-tick ECS -> Renderer channel transfer
        gameWorld_.system("EcsRequest::Transfer")
            .kind(gameWorld_.lookup("Lynn::Module::EcsRequestPhases::EcsRequestTransfer"))
            .run([](flecs::iter& it) {
                GetChannel(it.world()).transfer();
            });
    }

    App& App::registerMeshPipe(const std::string& name, const RayTracingMeshPipelineConfig& config) {
        Assets::registerMeshPipe(gameWorld_, name, config);
        return *this;
    }

    App& App::unregisterMeshPipe(const std::string& name) {
        Assets::unregisterMeshPipe(gameWorld_, name);
        return *this;
    }

    App& App::registerSkeletonPipe(const std::string& name, const RayTracingMeshPipelineConfig& config) {
        Assets::registerSkeletonPipe(gameWorld_, name, config);
        return *this;
    }

    App& App::unregisterSkeletonPipe(const std::string& name) {
        Assets::unregisterSkeletonPipe(gameWorld_, name);
        return *this;
    }

    App& App::registerDeformPipe(const std::string& name, const DeformPipeConfig& config) {
        Assets::registerDeformPipe(gameWorld_, name, config);
        return *this;
    }

    App& App::unregisterDeformPipe(const std::string& name) {
        Assets::unregisterDeformPipe(gameWorld_, name);
        return *this;
    }

    App& App::setRayGenShader(const std::string& shaderPath) {
        Assets::setRayGenShader(gameWorld_, shaderPath);
        return *this;
    }

    App& App::setMissShader(uint32_t rayType, const std::string& shaderPath) {
        Assets::setMissShader(gameWorld_, rayType, shaderPath);
        return *this;
    }

    App& App::setRayTracingConfig(const RayTracingConfig& config) {
        Assets::updateRayTracingConfig(gameWorld_, config);
        return *this;
    }

    App& App::registerMesh(const std::string& name,
                           std::vector<Vertex::Mesh> vertices,
                           std::vector<uint32_t> indices,
                           bool allowBlasUpdate) {
        Assets::registerMeshGeometry(gameWorld_, name, std::move(vertices), std::move(indices), allowBlasUpdate);
        return *this;
    }

    App& App::registerTexture(const std::string& name, const std::string& filePath, VkFormat format) {
        Assets::registerTexture(gameWorld_, name, filePath, format);
        return *this;
    }

    App& App::loadModel(const std::string& prefabName,
                        const std::string& modelPath,
                        const std::string& defaultPipeName,
                        bool normalizeToUnitSize,
                        bool autoGenerateLods) {
        Assets::loadModel(gameWorld_, prefabName, modelPath, defaultPipeName, normalizeToUnitSize, autoGenerateLods);
        return *this;
    }

    App& App::loadSkeletonModel(const std::string& name,
                                const std::string& filePath,
                                const std::string& prefix,
                                const std::string& pipelineName,
                                float bakeFrameRate) {
        Assets::loadSkeletonModel(gameWorld_, name, filePath, prefix, pipelineName, bakeFrameRate);
        return *this;
    }

    App& App::loadSkeletonAnimations(const std::string& skeletonName,
                                     const std::string& filePath,
                                     float bakeFrameRate) {
        Assets::loadSkeletonAnimations(gameWorld_, skeletonName, filePath, bakeFrameRate);
        return *this;
    }

    uint32_t App::skeletonNode(const std::string& skeletonName, const std::string& nodeName) const {
        return Assets::skeletonNode(gameWorld_, skeletonName, nodeName);
    }

    App& App::registerModelGeometry(const std::string& geometryName,
                                    const std::string& modelPath,
                                    bool normalizeToUnitSize,
                                    bool allowBlasUpdate,
                                    bool autoGenerateLods) {
        Assets::registerModelGeometry(gameWorld_, geometryName, modelPath, normalizeToUnitSize, allowBlasUpdate, autoGenerateLods);
        return *this;
    }

    App& App::threads(uint32_t count) {
        if (count > 1u) {
            gameWorld_.set_threads(static_cast<int32_t>(count));
        }
        return *this;
    }

    App& App::targetEcsHz(double hz) {
        targetEcsHz_ = std::max(1.0, hz);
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

    void App::run() {
        // Flush all setup-time asset/pipeline registrations before frame 0
        gameBridge_.channel.transfer();

        std::thread ecsThread([this]() {
            Core::SetThreadActiveBridge(&gameBridge_);

            const double targetDtSec = 1.0 / targetEcsHz_;
            using Clock = std::chrono::steady_clock;
            auto prev = Clock::now();

            #ifdef _WIN32
            HANDLE hTimer = CreateWaitableTimerExW(
                nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
            #endif

            while (Core::isRunning.load(std::memory_order_acquire)) {
                const auto frameStart = Clock::now();
                const float dt = std::clamp(
                    std::chrono::duration<float>(frameStart - prev).count(),
                    0.0001f, 0.05f);
                prev = frameStart;

                // Execute deferred structural mutations (e.g. dynamic MeshPipe/Model load/unload) outside flecs::iter
                gameBridge_.worldActions.drainAndRun(gameWorld_);

                if (!gameWorld_.progress(dt)) {
                    Core::isRunning.store(false, std::memory_order_release);
                    break;
                }

                renderer_->getFramerateMonitor().recordEcsFrame();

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
        });

        renderer_->run(maxFrames_);

        Core::isRunning.store(false, std::memory_order_release);
        if (ecsThread.joinable()) {
            ecsThread.join();
        }
    }

} // namespace Lynn
