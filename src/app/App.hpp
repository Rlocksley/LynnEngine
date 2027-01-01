#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "Renderer.hpp"
#include "RenderSceneConfig.hpp"
#include "WorldRenderBridge.hpp"
#include "WorldSlot.hpp"
#include "TransitionState.hpp"
#include "LoadingProgress.hpp"
#include "LevelScope.hpp"
#include "LevelTransition.hpp"
#include "StreamingJobPool.hpp"
#include "ResourceHelpers.hpp"
#include "ModelLoader.hpp"
#include "PipelineConfig.hpp"
#include "Exit.hpp"

// Core ECS Components & Modules
#include "component/Static.hpp"
#include "component/Transform.hpp"
#include "component/TransformGpu.hpp"
#include "component/Material.hpp"
#include "component/Light.hpp"
#include "component/Mesh.hpp"
#include "component/Skeleton.hpp"
#include "component/AnimationStateMachine.hpp"
#include "component/LodSettings.hpp"
#include "component/Deformer.hpp"
#include "component/StreamVisibility.hpp"
#include "StreamingBatchQueue.hpp"
#include "streaming/WorldStreaming.hpp"
#include "component/InputState.hpp"
#include "modul/EcsRequestPhaseModule.hpp"
#include "modul/TransformModule.hpp"
#include "modul/TransformGpuModule.hpp"
#include "modul/LightModule.hpp"

// Optional Built-in Components & Shapes
#include "component/FlyingCamera.hpp"
#include "shape/Shape.hpp"

namespace Lynn {

    class App {
    public:
        explicit App(const std::string& name = "LynnEngine",
                     uint32_t width = 1280u,
                     uint32_t height = 800u,
                     Core::RenderSceneConfig sceneConfig = Core::RenderSceneConfig::GameDefault());
        ~App();

        App(const App&) = delete;
        App& operator=(const App&) = delete;

        // ---- Extensible N-Slot Dual/Multi-World API (Default: Game + Optional Loading, Extensible to Menu/Cutscene) ----
        App& setLoadingSceneConfig(const Core::RenderSceneConfig& config);
        Core::WorldSlotId ensureLoadingSlot();
        Core::WorldSlotId addWorldSlot(const Core::WorldSlotConfig& config);

        template<typename ModuleT>
        App& importLoadingModule() {
            const Core::WorldSlotId slotId = ensureLoadingSlot();
            auto& slot = *slots_[slotId];
            Core::SetThreadActiveBridge(slot.bridge.get());
            slot.ecsWorld.import<ModuleT>();
            Core::SetThreadActiveBridge(slots_[Core::WORLD_SLOT_GAME]->bridge.get());
            return *this;
        }

        template<typename ModuleT>
        App& importSlotModule(Core::WorldSlotId slotId) {
            auto& slot = *slots_.at(slotId);
            Core::SetThreadActiveBridge(slot.bridge.get());
            slot.ecsWorld.import<ModuleT>();
            Core::SetThreadActiveBridge(slots_[Core::WORLD_SLOT_GAME]->bridge.get());
            return *this;
        }

        App& setOverlayPass(Core::WorldSlotId slotId, Core::IPostToneMapOverlayPass* overlay);

        // ---- LuEngine-parity MeshPipe, SkeletonPipe & DeformPipe registration ----
        App& registerMeshPipe(const std::string& name,
                              const RayTracingMeshPipelineConfig& config = {.closestHitShader = "shader/mesh_basic.rchit.spv"});
        App& unregisterMeshPipe(const std::string& name);

        App& registerSkeletonPipe(const std::string& name,
                                  const RayTracingMeshPipelineConfig& config = {.closestHitShader = "shader/mesh_basic.rchit.spv"});
        App& unregisterSkeletonPipe(const std::string& name);

        App& registerDeformPipe(const std::string& name, const DeformPipeConfig& config);
        App& unregisterDeformPipe(const std::string& name);

        // ---- Ray Tracing global shaders & config ----
        App& setRayGenShader(const std::string& shaderPath);
        App& setMissShader(uint32_t rayType, const std::string& shaderPath);
        App& setRayTracingConfig(const RayTracingConfig& config);

        // ---- Geometry, Texture, Assimp Model & Skeleton Model registration ----
        template<typename ShapeT>
        App& registerShape(const std::string& name, bool allowBlasUpdate = false) {
            Assets::registerShape<ShapeT>(world(), name, allowBlasUpdate);
            return *this;
        }

        App& registerMesh(const std::string& name,
                          std::vector<Vertex::Mesh> vertices,
                          std::vector<uint32_t> indices,
                          bool allowBlasUpdate = false);

        App& registerTexture(const std::string& name,
                             const std::string& filePath,
                             VkFormat format = VK_FORMAT_R8G8B8A8_SRGB);

        App& loadModel(const std::string& prefabName,
                       const std::string& modelPath,
                       const std::string& defaultPipeName = "MeshPipe::Basic",
                       bool normalizeToUnitSize = false,
                       bool autoGenerateLods = false);

        App& loadSkeletonModel(const std::string& name,
                               const std::string& filePath,
                               const std::string& prefix = "Skeleton::",
                               const std::string& pipelineName = "SkeletonPipe::Simple",
                               float bakeFrameRate = 30.0f);

        App& loadSkeletonAnimations(const std::string& skeletonName,
                                    const std::string& filePath,
                                    float bakeFrameRate = 30.0f);

        uint32_t skeletonNode(const std::string& skeletonName, const std::string& nodeName) const;

        App& registerModelGeometry(const std::string& geometryName,
                                   const std::string& modelPath,
                                   bool normalizeToUnitSize = false,
                                   bool allowBlasUpdate = false,
                                   bool autoGenerateLods = false);

        // ---- ECS Configuration ----
        App& threads(uint32_t count);
        App& targetEcsHz(double hz);
        App& maxFrames(uint64_t frames);
        App& showFps(bool enabled);

        template<typename ModuleT>
        App& importModule() {
            world().import<ModuleT>();
            return *this;
        }

        flecs::world& world() { return slots_[Core::WORLD_SLOT_GAME]->ecsWorld; }
        const flecs::world& world() const { return slots_[Core::WORLD_SLOT_GAME]->ecsWorld; }
        flecs::world& loadingWorld() { return slots_[ensureLoadingSlot()]->ecsWorld; }
        flecs::world& world(Core::WorldSlotId slotId) { return slots_.at(slotId)->ecsWorld; }
        Core::Renderer& renderer() { return *renderer_; }

        // Starts all registered WorldSlot ECS threads + Background Render Worker + Active Render Thread.
        void run();

    private:
        void initCoreModules(flecs::world& targetWorld);
        void runSlotEcsLoop(Core::WorldSlot& slot);

        std::vector<std::unique_ptr<Core::WorldSlot>> slots_;
        Core::RenderSceneConfig loadingSceneConfig_{Core::RenderSceneConfig::LoadingPreset()};
        std::unique_ptr<Core::Renderer> renderer_;

        double targetEcsHz_{240.0};
        uint64_t maxFrames_{0u};
    };

} // namespace Lynn
