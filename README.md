# LynnEngine

**LynnEngine** is a C++20, Vulkan 1.3+ Khronos Hardware Ray Tracing engine built around the ECS-first architecture of **LuEngine** (Flecs 4.1 modules, 2-thread `Render Thread` + `ECS Thread` runtime, lock-free `TripleBuffer` transform streaming, and typed `std::variant<EcsRequest::...>` channel commands).

Every pixel casts at least one hardware ray (`VK_KHR_ray_tracing_pipeline` + `VK_KHR_acceleration_structure` + `VK_KHR_ray_query`) with iterative multi-bounce reflections, inline ray-query shadows (with alpha-cutout support), linear HDR (`R16G16B16A16_SFLOAT`) output, and `VK_KHR_dynamic_rendering` ACES Filmic tone-mapping. Strictly **zero `VK_NV_*` vendor extensions** are used.

---

## Key Architectural Highlights

- **Strict ECS / Renderer Isolation:** No `AssetManager` or `Renderer*` ever appears in ECS code. All geometry, textures, Assimp models, and `MeshPipe` shaders are registered via named Flecs entities + `EcsRequest` commands (`Lynn::Assets::*` or fluent `Lynn::App`).
- **LuEngine-Style `MeshPipe` over a Unified Ray Tracing SBT:** Register any number of named `MeshPipe` entities (`MeshPipe::Basic`, `MeshPipe::Mirror`, `MeshPipe::AlphaCutout`, …) sharing one standardized GLSL template (`#include "lynn_rt_common.glsl"`). Each `MeshPipe` receives a stable `pipeId` compiled via `VK_KHR_pipeline_library` (with monolithic fallback + `pipeline_cache.bin`), mapped into an O(pipelines) Shader Binding Table (`instanceShaderBindingTableRecordOffset = pipeId * 2`, `instanceCustomIndex = meshId`).
- **GPU-Driven Acceleration Structures:** Asynchronous BLAS builds with compaction queries (`VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR`), GPU compute TLAS instance builder (`tlas_build_instances.comp`), double-buffered TLAS, isolated VMA AS storage pool + dedicated SBT memory allocation, and `DeferredDeletionQueue` safe destruction.
- **Dual-World Ready:** Built around `WorldRenderBridge`, `RenderScene`, `SceneDescriptorPool`, `vkQueueMutex`, `recordUploadsOnly()`, and `LoadingBarrier` so LuEngine's 4-thread Game + Loading runtime can be added cleanly on top.

---

## Example 1 — Hello World (Ray Traced)

1:1 parity with LuEngine's `HelloWorld`, rendered with hardware ray tracing:

```cpp
#include <app/App.hpp>
using namespace Lynn;

struct HelloWorld {
    explicit HelloWorld(flecs::world& world) {
        world.entity("Camera")
            .set<Component::Transform>({.position = {0.0f, 0.4f, 4.0f}})
            .set<Component::FlyingCamera>({
                .position = {0.0f, 0.4f, 4.0f},
                .angle    = Component::FlyingCamera::lookAt({0.0f, 0.4f, 4.0f}, {0.0f, 0.0f, 0.0f})
            });

        auto cube = world.entity("Cube")
            .add<Component::TransformGpu>()
            .set<Component::Transform>({.position = {0.0f, 0.0f, 0.0f}});

        cube.child()
            .set<Component::Mesh>({
                .mesh     = world.lookup("Mesh::Cube"),
                .pipeline = world.lookup("MeshPipe::Basic")
            })
            .set<Component::Material>({
                .albedo    = {0.2f, 0.8f, 1.0f, 1.0f},
                .roughness = 0.25f,
                .metallic  = 0.1f
            });

        world.system<Component::Transform>("RotateCube")
            .each([](flecs::iter& it, size_t i, Component::Transform& t) {
                if (it.entity(i).name() == "Cube") {
                    t.rotation = glm::normalize(
                        glm::angleAxis(it.delta_time() * 0.9f, glm::vec3(0.0f, 1.0f, 0.0f)) *
                        t.rotation);
                }
            });
    }
};

int main() {
    App("LynnEngine — Hello World", 1280, 800)
        .registerMeshPipe("MeshPipe::Basic", {.closestHitShader = "shader/mesh_basic.rchit.spv"})
        .registerShape<Shape::Cube>("Mesh::Cube")
        .threads(4)
        .importModule<Module::FlyingCamera>()
        .importModule<HelloWorld>()
        .run();
}
```

### Substituting the Cube with Any Assimp Model

- **1-Line Single-Geometry Substitution:** replace `.registerShape<Shape::Cube>("Mesh::Cube")` with `.registerModelGeometry("Mesh::CustomModel", "path/to/model.glb", /*normalizeToUnitSize=*/true)` and reference `world.lookup("Mesh::CustomModel")`.
- **Full Multi-Mesh PBR Prefab:** call `.loadModel("Model::Hero", "path/to/model.glb", "MeshPipe::Basic", true)` and instantiate anywhere via `world.entity("Hero").is_a(world.lookup("Model::Hero")).add<Component::TransformGpu>().set<Component::Transform>(...)`. Unload cleanly with `Assets::unloadModel(world, "Model::Hero")`.

---

## Building & Running (Windows / MSVC + vcpkg + Vulkan SDK 1.3+)

1. **Compile GLSL 4.60 shaders to Vulkan 1.3 SPIR-V:**
   ```bat
   shader\compile.bat
   ```
2. **Configure & build with CMake:**
   ```bat
   cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_TOOLCHAIN_FILE=<path-to-vcpkg>/scripts/buildsystems/vcpkg.cmake
   cmake --build build --config RelWithDebInfo --parallel
   ```
3. **Run the examples** (from `build\examples\RelWithDebInfo`):
   - `hello_world.exe` — Rotating cyan cube + `FlyingCamera` (WASD + Q/E + Right-Mouse drag)
   - `hello_assimp.exe [--model path/to/model.glb] [--single-mesh]` — Rotating Assimp model with ray-traced studio lighting & shadows
   - `multi_pipe_rt.exe` — Simultaneous `MeshPipe::Basic`, `MeshPipe::Mirror`, `MeshPipe::AlphaCutout` + live runtime `MeshPipe` registration
   - `rt_soak_test.exe [--model path/to/model.glb]` — Automated verification suite (15 Assimp load/unload cycles, 8 dynamic `MeshPipe` cycles, 10,164-cube instancing, 0 Vulkan validation errors, 0 VMA leaks)

See [LynnStrategy.md](LynnStrategy.md) for the complete architecture specification.
