#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "Renderer.hpp"
#include "RenderSceneConfig.hpp"
#include "WorldRenderBridge.hpp"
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
#include "component/LodSettings.hpp"
#include "component/Deformer.hpp"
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

        // ---- LuEngine-parity MeshPipe & DeformPipe registration ----
        App& registerMeshPipe(const std::string& name, const RayTracingMeshPipelineConfig& config);
        App& unregisterMeshPipe(const std::string& name);
        App& registerDeformPipe(const std::string& name, const DeformPipeConfig& config);
        App& unregisterDeformPipe(const std::string& name);

        // ---- Ray Tracing global shaders & config ----
        App& setRayGenShader(const std::string& shaderPath);
        App& setMissShader(uint32_t rayType, const std::string& shaderPath);
        App& setRayTracingConfig(const RayTracingConfig& config);

        // ---- Geometry, Texture & Assimp Model asset registration ----
        template<typename ShapeT>
        App& registerShape(const std::string& name, bool allowBlasUpdate = false) {
            Assets::registerShape<ShapeT>(gameWorld_, name, allowBlasUpdate);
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
            gameWorld_.import<ModuleT>();
            return *this;
        }

        flecs::world& world() { return gameWorld_; }
        Core::Renderer& renderer() { return *renderer_; }

        // Starts the 240 Hz ECS thread and runs the Vulkan Ray Tracing Renderer on the main thread.
        void run();

    private:
        void initCoreModules();

        Core::WorldRenderBridge gameBridge_{Core::WorldRole::Game};
        flecs::world gameWorld_;
        std::unique_ptr<Core::Renderer> renderer_;

        double targetEcsHz_{240.0};
        uint64_t maxFrames_{0u};
    };

} // namespace Lynn
