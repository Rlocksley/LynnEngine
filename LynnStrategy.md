# LynnEngine Architectural Strategy & Implementation Blueprint (`LynnStrategy.md`)

**LynnEngine** (`namespace Lynn`) is a C++20, Vulkan 1.3+ **Hardware Ray Tracing Engine** built directly on the architectural DNA of **LuEngine** — Flecs 4.1 ECS-first design, decoupled `ECS Thread -> Render Thread` `std::variant<EcsRequest::...>` + lock-free `TripleBuffer` communication, pure `EcsRequest`-driven asset registration, and a fluent `App` builder — while elevating the hardware ray-tracing paradigm explored in **loci** (*every pixel casts at least one ray, plus optional secondary rays for shadows, reflections, refractions, or multi-bounce shading*) to **AAA production Vulkan Ray Tracing standards**.

This document is the complete, implementation-ready architectural specification and 8-phase engineering plan for taking `LynnEngine` from an empty repository to a rock-solid **2-thread (`Render Thread` + `ECS Thread`)** AAA Vulkan Ray Tracing foundation capable of running **LuEngine `README.md` Example 1 (Hello World rotating cube)**, **Assimp-loaded multi-mesh/textured model substitution**, and **multiple custom ray-tracing `MeshPipe` shaders sharing one uniform shader template** — while preserving clean architectural seams to later scale up to LuEngine's **4-thread Dual-World (Game + Loading)** runtime and full engine feature set without rewriting core code.

---

## 1. Architectural Vision & Core Invariants

### 1.1 Design Philosophy: LuEngine Core + AAA `loci`-Style Ray Tracing
- **LuEngine is the primary architecture, not `loci`.** Everything about how game code is written — Flecs modules, components, observers, systems, phase ordering, `Transform`/`WorldTransform`/`TransformGpu`, `Mesh`/`Material`, `FlyingCamera`, `InputState`, `App` fluent setup, and pure `EcsRequest` GPU resource registration — follows LuEngine's proven model.
- **Ray Tracing replaces Rasterization at the GPU backend.** Every pixel executes at least one primary hardware ray via `vkCmdTraceRaysKHR` (`VK_KHR_ray_tracing_pipeline` + `VK_KHR_acceleration_structure`). After hitting a surface, the surface's registered `MeshPipe` shader may cast additional rays (shadow rays via `VK_KHR_ray_query` or `traceRayEXT`, mirror/glossy reflection bounces, refraction rays, ambient occlusion rays, or custom secondary rays).
- **Zero Rasterization Baggage in Core 3D:** No shadow maps/VSM atlases, no depth prepass, no frustum draw culling, no WBOIT, no MSAA swapchain attachments. Instead: unified BDA mega-buffers, batched & hardware-compacted BLASes, GPU-driven double-buffered TLAS construction, an O(pipelines) Shader Binding Table (SBT), linear HDR `R16G16B16A16_SFLOAT` ray output, and a `VK_KHR_dynamic_rendering` ACES Filmic tone-mapping & present pass.

### 1.2 Non-Negotiable Engineering Invariants
1. **Strict ECS-to-Renderer Isolation (Zero `AssetManager`, Zero `Renderer*` in ECS):** Neither game code, Flecs modules, observers, systems, nor `Lynn::Assets::*` helpers ever hold a `Renderer*` or touch Vulkan handles. **100%** of mutations flow through `WorldRenderBridge` (`Channel` of `std::variant<EcsRequest::...>` + lock-free `TripleBuffer`s).
2. **Flecs Modules Are Everything:** All engine behavior (transform hierarchy propagation, GPU transform/mesh/light syncing, input draining, flying camera, game logic) lives inside composable Flecs 4.1 modules. Adding, setting, modifying, or removing core components triggers Flecs observers that schedule `EcsRequest`s.
3. **Pure `EcsRequest` Asset & Pipeline Registration:** `App::registerMeshPipe`, `App::registerShape`, `App::registerMesh`, `App::registerTexture`, and `App::loadModel` are thin wrappers forwarding to stateless `Lynn::Assets::*` free functions that emit `EcsRequest::Register*` onto `GetChannel(world)`. The exact same calls work inside any Flecs module constructor, system, observer, or `DeferWorldAction` lambda.
4. **O(Pipelines) Shader Binding Table (SBT) + Uniform Shader Template:** Registering a `MeshPipe` adds its hit group to the unified RT pipeline's SBT at a stable `MeshPipeId` slot (`instanceShaderBindingTableRecordOffset = pipeId * NUM_RAY_TYPES`), while per-instance mesh/material data lives in GPU SSBOs indexed by `gl_InstanceCustomIndexEXT` (`= MeshId`). Every registered `MeshPipe` `.rchit` shader shares one standardized template (`#include "lynn_rt_common.glsl"`).
5. **100% Portable Khronos Vulkan 1.3+ (Zero `VK_NV_*` Vendor Extensions):** Built strictly on Vulkan 1.3 core + `VK_KHR_*` / `VK_EXT_*` extensions (VMA for all allocations, `VK_KHR_synchronization2` barriers, `VK_KHR_dynamic_rendering` present pass). Runs identically on NVIDIA RTX, AMD RDNA 2/3/4, and Intel Arc.
6. **Zero Per-Frame Stalls & Deferred GPU Destruction:** Full `MAX_FRAMES_IN_FLIGHT = 2` CPU/GPU pipelining. No `vkQueueWaitIdle` or blocking single-command fence waits during gameplay or asset streaming. All destroyed Vulkan objects (`VkPipeline`, SBT buffers, BLAS, TLAS, textures) pass through `DeferredDeletionQueue` and are freed only after the frame slot's fence signals.
7. **Dual-World Ready by Construction:** Even though this plan details the **2-thread (`Render Thread` + `ECS Thread`)** engine, all per-world CPU bridge state lives inside `WorldRenderBridge` (attached via Flecs singleton `WorldBridgeRef`) and all per-scene GPU state lives inside `RenderScene` (with its own `SceneDescriptorPool`, `DeferredDeletionQueue`, and `recordUploadsOnly()` / `recordFullFrame()` split). Scaling to LuEngine's 4-thread Game + Loading architecture later requires **zero rewrites** of ECS modules or GPU packages.

### 1.3 High-Level Architecture Overview (2-Thread Core + Future 4-Thread Extension Seam)

```mermaid
flowchart LR
    subgraph ECS_Thread ["Thread 2: ECS Thread (240 Hz High-Res Timer)"]
        WAQ["WorldActionQueue\n(OutOfEcsLambdas)"]
        FW["flecs::world::progress()\nModules / Systems / Observers\nAssets::register* & loadModel"]
        PH["EcsRequestPhases DAG\nWorldTransform -> Update/Create\n-> Objects3D -> EcsRequestTransfer"]
        WAQ --> FW --> PH
    end

    subgraph Bridge ["WorldRenderBridge (Attached via WorldBridgeRef Singleton)"]
        CH["Channel\nstd::variant<EcsRequest::...>\n(Frame-Atomic transfer -> drain)"]
        TB["TripleBuffers (Wait-Free SPSC)\nWorldTransform & MeshTransform"]
        IC["InputChannel\n(GLFW -> ECS InputState)"]
    end

    subgraph Render_Thread ["Thread 1: Render Thread (Main / GLFW + Vulkan 1.3 KHR RT)"]
        GLFW["GLFW Window + Swapchain\nPoll Input -> InputChannel"]
        RS["RenderScene (Self-Contained GPU World)\nSceneDescriptorPool + DeferredDeletionQueue\nCamera | Transform | Mesh | Light | Texture\nGeometry(BDA) | AccelStruct(BLAS/TLAS) | RTPipeline+SBT"]
        FG["Frame Graph (Sync2)\n1. Staging Copies -> 2. Compute Transfers\n3. Batched BLAS Build/Compact -> 4. GPU TLAS Build\n5. vkCmdTraceRaysKHR (HDR RGBA16F)\n6. Dynamic-Rendering ACES ToneMap -> Present"]
        GLFW --> RS --> FG
    end

    subgraph Future_Ext ["Future Extension Seam (Zero Core Rewrite)"]
        LW["Loading ECS Thread\n+ loadingBridge\n+ loadingScene"]
        BW["Background Render Worker\nrecordUploadsOnly() + LoadingBarrier"]
    end

    PH -->|"Atomic PostFrame Batch"| CH
    PH -->|"Latest Snapshot"| TB
    GLFW -->|"OS Events"| IC
    IC -->|"OnLoad Drain"| FW
    CH -->|"drain(maxRequests)"| RS
    TB -->|"update()"| RS
    LW -.->|"Optional Phase 9+"| BW
    BW -.->|"vkQueueMutex"| FG
```

---

## 2. Target User Experience: Hello World Example 1 & Assimp Extension

### 2.1 Example 1A: Minimal Hello World (1:1 Parity with LuEngine `README.md` Example 1)
Every component, module name, entity relationship, and fluent `App` call mirrors LuEngine's Hello World Example 1, replacing only the rasterization vertex/fragment pipeline config with a ray-tracing `RayTracingMeshPipelineConfig`:

```cpp
#include "App.hpp"
#include "Shape.hpp"
#include "FlyingCamera.hpp"
#include "component/Material.hpp"
#include "component/Mesh.hpp"
#include "component/Transform.hpp"
#include "component/TransformGpu.hpp"

struct HelloCubeTag {};

struct HelloWorldModule {
    explicit HelloWorldModule(flecs::world& world) {
        world.import<Lynn::Module::FlyingCamera>();

        world.entity("Camera")
            .set(Lynn::Component::FlyingCamera{
                .position      = glm::vec3(0.0f, 0.0f, 5.0f),
                .angle         = Lynn::Component::FlyingCamera::lookAt(
                                     glm::vec3(0.0f, 0.0f, 5.0f), glm::vec3(0.0f)),
                .speed         = 5.0f,
                .rotationSpeed = 0.005f,
                .fov           = glm::radians(70.0f),
                .nearClip      = 0.1f,
                .farClip       = 100.0f
            })
            .add<Lynn::Component::Transform>();

        world.system<Lynn::Component::Transform>("RotateCube")
            .with<HelloCubeTag>()
            .each([](flecs::iter& it, size_t, Lynn::Component::Transform& transform) {
                const float angle = glm::radians(45.0f) * it.delta_time();
                transform.rotation = glm::angleAxis(angle, glm::vec3(0.0f, 1.0f, 0.0f))
                                   * transform.rotation;
            });

        const auto cube = world.entity("Cube")
            .add<HelloCubeTag>()
            .set<Lynn::Component::Transform>({
                glm::vec3(0.0f), 0.0f, glm::vec3(0.0f, 1.0f, 0.0f), glm::vec3(1.0f)
            })
            .add<Lynn::Component::TransformGpu>();

        world.entity("CubeMesh")
            .child_of(cube)
            .set(Lynn::Component::Mesh{
                .mesh     = world.lookup("Mesh::Cube"),
                .pipeline = world.lookup("MeshPipe::Basic")
            })
            .set(Lynn::Component::Material{
                .albedo  = glm::vec4(0.25f, 0.7f, 0.95f, 1.0f),
                .ambient = glm::vec4(0.12f, 0.12f, 0.12f, 1.0f)
            });
    }
};

int main() {
    Lynn::App("LynnEngine Hello World", false, 1280, 800)
        .registerMeshPipe(Lynn::RayTracingMeshPipelineConfig{
            .name             = "MeshPipe::Basic",
            .closestHitShader = "shader/mesh_basic.rchit.spv"
        })
        .registerShape(
            "Mesh::Cube",
            Lynn::Shape::Cube{
                .halfSize = glm::vec3(0.5f),
                .offset   = glm::vec3(0.0f),
                .color    = glm::vec4(1.0f)
            })
        .importModule<HelloWorldModule>()
        .run();
}
```

### 2.2 Example 1B: Substituting the Cube with an Assimp-Loaded Mesh (Both Patterns Supported)
LynnEngine supports substituting the rotating cube with an Assimp model in **both** idioms:

1. **Full Multi-Mesh + PBR Texture Prefab (`loadModel`, identical to LuEngine Example 3):**
   ```cpp
   // Registered on App OR inside any Flecs module constructor via Lynn::Assets::loadModel(world, ...):
   Lynn::App("LynnEngine Assimp Showcase", false, 1280, 800)
       .registerMeshPipe({
           .name             = "MeshPipe::Basic",
           .closestHitShader = "shader/mesh_basic.rchit.spv"
       })
       .registerMeshPipe({
           .name             = "MeshPipe::Mirror",
           .closestHitShader = "shader/mesh_mirror.rchit.spv"
       })
       .loadModel("HeroProp", "asset/models/damaged_helmet.glb", "Mesh::", "MeshPipe::Basic")
       .importModule<AssimpHelloModule>()
       .run();

   // Inside AssimpHelloModule (replaces Cube + CubeMesh directly):
   world.entity("HeroPropInstance")
       .is_a(world.lookup("Mesh::HeroProp"))
       .add<HelloCubeTag>()
       .set<Lynn::Component::Transform>({
           glm::vec3(0.0f), 0.0f, glm::vec3(0.0f, 1.0f, 0.0f), glm::vec3(1.0f)
       });
   ```
2. **Direct Single-Geometry Substitution (`registerModelGeometry` — drop-in replacement for `registerShape`):**
   ```cpp
   // Loads & merges/extracts geometry into a single named geometry entity "Mesh::Suzanne":
   app.registerModelGeometry("Mesh::Suzanne", "asset/models/suzanne.obj");

   // Inside module: ONLY change "Mesh::Cube" -> "Mesh::Suzanne"!
   world.entity("ModelMesh")
       .child_of(cube)
       .set(Lynn::Component::Mesh{
           .mesh     = world.lookup("Mesh::Suzanne"),
           .pipeline = world.lookup("MeshPipe::Mirror")
       })
       .set(Lynn::Component::Material{
           .albedo    = glm::vec4(0.95f, 0.85f, 0.65f, 1.0f),
           .roughness = 0.15f,
           .metallic  = 0.9f
       });
   ```
3. **Pure In-Module / Runtime Asset Registration (LuEngine `LevelTransition.md` Style):**
   ```cpp
   // Inside any Flecs module constructor, system, or DeferWorldAction(world, ...):
   Lynn::Assets::registerMeshPipe(world, {
       .name             = "MeshPipe::Basic",
       .closestHitShader = "shader/mesh_basic.rchit.spv"
   });
   Lynn::Assets::registerTexture(world, "Tex::Checker", "asset/textures/checker.png");
   Lynn::Assets::loadModel(world, "Helmet", "asset/models/helmet.glb", "Mesh::", "MeshPipe::Basic");
   ```
   Zero `App::register*` calls are strictly required in `main()`; `App::register*` simply delegates to `Lynn::Assets::*`.

### 2.3 Minimal Complete Component & Module Surface for Milestone 1 & 2

| Category | Type / Module | Purpose |
| :--- | :--- | :--- |
| **Transforms** | `Component::Transform`, `Component::WorldTransform`, `Component::MeshTransform`, `Component::TransformGpu`, `Component::Static` + `Module::Transform`, `Module::TransformGpu` | Local/hierarchical transforms, automatic `WorldTransform` propagation, GPU slot creation/destruction via `Channel`, dynamic per-frame sync via `TripleBuffer`. |
| **Renderable Meshes** | `Component::Mesh` (`mesh`, `pipeline`, `castShadows`, `alphaTested`, `twoSided`, `visibilityMask`) + `Component::Material` (`textures[5]`, `albedo`, `ambient`, `emission`, `roughness`, `metallic`, `ior`, `reflectivity`) + `Module::Mesh`, `Module::Material` | Binds a named geometry entity (`Mesh::*`) and named RT pipeline entity (`MeshPipe::*`) to a parent with `Transform` + `TransformGpu`. |
| **Camera & Input** | `Component::InputState` (singleton), `Component::FlyingCamera` + `Module::InputState`, `Module::FlyingCamera` | Lock-free GLFW -> ECS input queue and WASD + right-click mouse-look camera sending `EcsRequest::UpdateCamera`. |
| **Lighting (Optional in Example 1, Ready Out of the Box)** | `Component::Light` (`Point`, `Spot`, `Directional`, `color`, `intensity`, `range`, `radius`, `innerCone`, `outerCone`) + `Module::Light` | Optional light entities attached under `Transform` + `TransformGpu`; `mesh_basic.rchit` falls back to a default key+hemisphere light when `lightCount == 0` so Example 1 illuminates immediately, and switches to real ray-traced shadows when lights exist. |
| **Phase Ordering** | `Module::EcsRequestPhases` | Deterministic Flecs 4.1 post-frame DAG ensuring transforms exist before meshes and all requests flush atomically in `EcsRequestTransfer`. |
| **Assets & Shapes** | `Shape::Cube`, `Shape::Sphere`, `Shape::Plane` + `Assets::registerMeshPipe`, `registerShape`, `registerMeshGeometry`, `registerModelGeometry`, `registerTexture`, `loadModel`, `unloadModel` | Procedural shapes and Assimp importer emitting `EcsRequest::Register*` / `Unregister*` with `ModelAssetManifest` tracking. |

---

## 3. LuEngine-to-LynnEngine Feature Translation Strategy & `loci` Audit

### 3.1 Translating Every Feature from LuEngine to LynnEngine

| LuEngine Subsystem / Concept | Category | LynnEngine Strategy | Implementation Scope in This Plan |
| :--- | :--- | :--- | :--- |
| **`App` Fluent Builder** | Core API | Retain exact fluent API (`registerMeshPipe`, `registerShape`, `registerMesh`, `registerTexture`, `loadModel`, `importModule`, `threads`, `run`) + add `setRayGenShader`, `setMissShader`, `setRayTracingConfig`, `registerModelGeometry`. | **Detailed (Phases 1, 6, 7)** |
| **Flecs 4.1 Modules, Observers, `EcsRequestPhases`** | ECS Spine | Direct 1:1 translation including dirty-tag observer pairs, batched `EcsRequestObjects3D` systems, `ScopedRootScope`, and Flecs 4.1 deferred-mode safety rules. | **Detailed (Phases 1, 2, 6)** |
| **`Channel` (`std::variant`), `TripleBuffer`, `WorldRenderBridge`, `WorldActionQueue`, `InputChannel`** | Threading & Sync | Direct 1:1 translation. Single `WorldRenderBridge` active in 2-thread runtime, structurally identical to LuEngine so a second `loadingBridge` plugs right in later. | **Detailed (Phase 1)** |
| **`Transform`, `WorldTransform`, `MeshTransform`, `TransformGpu`, `Static`, `TransformPackage`** | Transforms | Direct 1:1 translation (`Transform` 176 B SSBO + `transform_transfer.comp` + identity slot 0). Consumed by GPU `tlas_build_instances.comp` instead of vertex shader. | **Detailed (Phases 2, 3)** |
| **`CameraData`, `FlyingCamera`, `CameraPackage`** | Camera | Adapted to clean Right-Handed Y-Up ray generation (`camPos`, `camForward`, `camRight`, `camUp`, `view`, `projection`, `invView`, `invProj`, `fov`, `screenSize`, `frameIndex`). Drops LuEngine's `createXMatrix()` Y/Z-flip hack. | **Detailed (Phase 2)** |
| **`GeometryPackage<Vertex::Mesh>`** | Geometry | Upgraded: 64-byte cache-line-aligned `Vertex::Mesh` (adds `vec4 tangent` for normal mapping without `dFdx`/`dFdy`), `BufferRanges` mega-buffers with `SHADER_DEVICE_ADDRESS_BIT` + `ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR`, coupled with BLAS build & compaction. | **Detailed (Phase 3)** |
| **`TexturePackage` (Bindless Array)** | Textures | Upgraded: `VK_EXT_descriptor_indexing` (`UPDATE_AFTER_BIND | PARTIALLY_BOUND`), mipmap generation, sRGB vs linear `VkFormat`, free-list slot reuse, `DeferredDeletionQueue`. | **Detailed (Phase 2)** |
| **`MeshPackage` + `GraphicsPipeline` per `MeshPipe`** | **Raster -> RT** | **Replaced by `MeshPackage` (SSBO + `mesh_transfer.comp`) + `RayTracingPipelinePackage` (Unified RT `VkPipeline` + O(pipelines) SBT) + `AccelerationStructurePackage` (BLAS + GPU-built TLAS).** | **Detailed (Phases 3, 4, 5, 6)** |
| **Depth Prepass, `DepthMaps`, `ShadowPackage` (VSM/Atlas)** | **Raster -> RT** | **Eliminated.** Replaced natively by hardware ray traversal + inline `rayQueryEXT` (or `RAY_TYPE_SHADOW`) ray-traced hard/soft shadows. | **Replaced natively (Phase 5)** |
| **Tiled Forward Light Culling (`LightIndicesBuffer`)** | **Raster -> RT** | **Replaced.** `LightPackage` uploads compact `LightBuffer` SSBO read directly in `.rchit` (future extension: Light BVH / ReSTIR DI for 1,000+ dynamic lights). | **Detailed (Phases 2, 5)** |
| **WBOIT Transparency (`OitPackage`)** | **Raster -> RT** | **Eliminated.** Replaced natively by Any-Hit shaders (`.rahit`) for alpha cutouts and transmission/refraction rays in `.rchit` for glass/water. | **Template ready (Phase 5)** |
| **MSAA Framebuffers & `PostProcessPackage`** | **Raster -> RT** | **Replaced.** Trace into `R16G16B16A16_SFLOAT` HDR storage image -> `VK_KHR_dynamic_rendering` ACES Filmic tone-mapping & sRGB encode pass directly onto swapchain. | **Detailed (Phase 5)** |
| **Assimp `ModelLoader` (`loadModel` / `unloadModel`)** | Assets | Direct adaptation with Right-Handed Y-Up flags (`aiProcess_FlipUVs` + `aiProcess_CalcTangentSpace`, no `ConvertToLeftHanded`), embedded & external texture deduplication, `ModelAssetManifest`. | **Detailed (Phase 7)** |
| **4-Thread Dual-World (Game + Loading `RenderScene` + `Background Render Worker`)** | Level Streaming | **Architecture-ready seam only.** `WorldRenderBridge`, `RenderScene`, `RenderSceneConfig`, `SceneDescriptorPool`, `vkQueueMutex`, `LoadingBarrier`, `recordUploadsOnly()` built in from Day 1; second world/threads deferred to post-MVP extension. | **Extension Seam (Section 4.5 & Appendix A)** |
| **MultiMesh, Skeletons, 2D SDF UI, Physics (Jolt), Navigation (Recast), AI, ML** | Extended Engine | Pure-ECS modules (`Physics`, `Navigation`, `AI`) port **100% unchanged**. GPU features map cleanly: `MultiMesh` -> GPU-driven TLAS instance arrays; `Skeletons` -> compute vertex skinning + per-instance BLAS refit; `2D UI / Text` -> `VK_KHR_dynamic_rendering` overlay pass after tone-mapping. | **Extension Roadmap (Appendix B)** |

### 3.2 `loci` Post-Mortem Audit -> LynnEngine AAA Upgrades

Inspecting `loci` (`loci_shaderTables.c`, `loci_pipeline.c`, `loci_acceleration.c`, `loci_descriptorSet.c`, `loci_scene.c`, `src/shaders/*`) revealed the exact structural flaws that LynnEngine eliminates by design:

| # | `loci` Limitation / Bug (Observed in Code) | Why It Hurts Stability / Performance | LynnEngine AAA Solution |
| :--- | :--- | :--- | :--- |
| **1** | **Broken SBT Packing & Hardcoded Group Count** (`loci_shaderTables.c:12-51`): hardcodes `groupCount = 7`, aligns only to `shaderGroupHandleAlignment`, ignores `shaderGroupBaseAlignment`, and indexes raw tightly-packed handles using `handleSizeAligned` instead of `handleSize`. | Triggers Vulkan validation errors (`VUID-vkCmdTraceRaysKHR-*`) and reads garbage shader handles whenever `handleSize != handleAlignment` or pipeline counts change. | Dedicated `ShaderBindingTable` builder computing exact `alignUp(handleSize + dataSize, handleAlignment)` stride and `alignUp(..., baseAlignment)` region offsets, reading raw handles at exact `handleSize` stride, with `rgen.size == rgen.stride`. |
| **2** | **Monolithic Hardcoded Shaders in `loci_scene.c`** (`instanceShaderBindingTableRecordOffset = 0` everywhere). | Impossible to assign different shaders per mesh/material entity; all objects run one hardcoded `chitShader.rchit`. | LuEngine-style `MeshPipe` registry: each registered `MeshPipe` owns `pipeId * NUM_RAY_TYPES` in the SBT, selected per mesh via `Component::Mesh::pipeline`. |
| **3** | **Off-by-One `maxVertex` & Per-Mesh Permanent Scratch Buffers** (`loci_acceleration.c:232,292`). | Passing `maxVertex = vertexCount` instead of `vertexCount - 1` violates the Vulkan spec; keeping one scratch buffer per BLAS wastes hundreds of MB of VRAM; `submitSingleCommand` + `waitForFence` stalls the GPU on every mesh load. | Correct `maxVertex = vertexCount - 1`, shared aligned scratch arena, batched in-frame BLAS builds, and async two-stage BLAS compaction (`40–60%` VRAM reduction + faster traversal). |
| **4** | **Single Frame-in-Flight + Blocking `loci_waitForFence()` + CPU Instance Loop** (`loci_scene.c:367-453,745`). | CPU and GPU execute serially (0% overlap); CPU iterates Flecs queries on the render thread and writes host-visible `instanceBuffer` & `objectBuffer` every frame. | `MAX_FRAMES_IN_FLIGHT = 2`, dedicated ECS thread + `TripleBuffer` transforms, GPU compute `tlas_build_instances.comp` writing device-local `tlasInstanceBuffer[frameIndex]`, double-buffered `tlas[frameIndex]`. |
| **5** | **Full Descriptor Set Destruction & Recreation on Spawn** (`loci_descriptorSet.c:131-164`). | Destroying/reallocating active descriptor sets risks use-after-free validation errors and stalls descriptor caches. | Persistent per-frame descriptor sets with `VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | PARTIALLY_BOUND_BIT` bindless texture array and deferred batched writes. |
| **6** | **Overly Broad `VK_PIPELINE_STAGE_ALL_COMMANDS_BIT` Barriers & 4 Separate Barriers** (`loci_scene.c:692-732`). | Flushes the entire GPU pipeline 4 times per frame, killing compute/RT/transfer overlap. | Tight, batched `VK_KHR_synchronization2` (`vkCmdPipelineBarrier2`) transitions with exact stage & access masks. |
| **7** | **Naive Shadow/Reflection Rays & Self-Intersection Acne** (`chitShader.rchit:120,132`, `chitShadowShader.rchit:66`). | Traces shadow rays with full closest-hit shader + manual distance compare, traces from raw `hitPosition` with `tMin = 0.01`, and uses deep recursion for every bounce. | Inline `rayQueryEXT` with `RAY_FLAG_TERMINATE_ON_FIRST_HIT` for shadows, Wächter-Binder integer ULP `lynnOffsetRayOrigin()` along geometric normal, and iterative bounce loop in `.rgen` (plus optional secondary `traceRayEXT`). |
| **8** | **Raw `rgba8` Copy to Swapchain Without HDR / Tone Mapping** (`loci_scene.c:708`). | Highlights clip harshly at 1.0, linear vs sRGB gamma is wrong, and `STORAGE_BIT` assumptions fail on many sRGB swapchains. | Linear HDR `VK_FORMAT_R16G16B16A16_SFLOAT` trace image -> `VK_KHR_dynamic_rendering` ACES Filmic tone-mapping pass directly onto `VK_FORMAT_B8G8R8A8_SRGB` swapchain. |
| **9** | **Manual `vkAllocateMemory` Per Buffer/Image (`loci_buffer.c`)**. | Quickly hits Vulkan's `maxMemoryAllocationCount` (often 4096) on real multi-mesh scenes. | **VMA (`vk_mem_alloc.h`)** with `VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT`, mega-buffer sub-allocation (`BufferRanges`), and VRAM leak telemetry (`vmaCalculateStatistics`). |

---

## 4. Threading, Communication & Dual-World Extensibility

### 4.1 The 2-Thread Runtime Model (Detailed Plan Scope)

| Thread | Ownership | Main Loop |
| :--- | :--- | :--- |
| **Thread 1 — Render Thread (Main / GLFW Thread)** | `GLFWwindow`, Vulkan `Instance`/`Surface`/`Device`/`Swapchain`, `Renderer`, `RenderScene`, `Command[MAX_FRAMES_IN_FLIGHT]` | `waitForFence(frameIndex)` -> `acquireNextImage` -> `glfwPollEvents()` (pushes to `InputChannel`) -> `flushDeletions(frameIndex)` -> `processEcsRequests(frameIndex)` -> `recordFullFrame(frameIndex, cmd)` -> `submitGraphics` -> `presentGraphics`. |
| **Thread 2 — ECS Thread** | `flecs::world`, all game & engine Flecs modules, Assimp/stb CPU loading, `FramerateMonitor` ECS counter | Fixed high-rate tick loop (`MAX_FRAMES_PER_SECOND_ECS = 240 Hz`) using Windows `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION` (with 600 µs spin margin, matching `LuEngine/src/app/App.hpp:466-532`): `bridge.worldActions.drainAndRun(world)` -> `world.progress()` -> sleep/yield to deadline. |

**Clean Shutdown Sequence:**
1. Window close (or `world.quit()`) sets `Core::isRunning.store(false, std::memory_order_relaxed)`.
2. Render thread exits its frame loop and returns from `renderer->run()`.
3. `App::run()` joins `ecsThread`.
4. `~App()` destroys `flecs::world`, calls `vkDeviceWaitIdle(vkDevice)` inside `~Renderer()`, flushes all `DeferredDeletionQueue` entries, destroys `RenderScene`, destroys `WorldRenderBridge`, and runs `Core::destroyCore()`.

### 4.2 `WorldRenderBridge`: Zero-Singleton Per-World Communication Hub
Directly mirroring `LuEngine/src/core/WorldRenderBridge.hpp`, **all** ECS <-> Renderer communication passes through a `WorldRenderBridge` instance attached to the `flecs::world` as a singleton (`WorldBridgeRef`):

```cpp
namespace Lynn::Core {

    enum class WorldRole : uint8_t { Game = 0, Loading = 1 };

    class WorldActionQueue {
    public:
        void push(std::function<void(flecs::world&)> fn);
        bool empty() const;
        size_t drainAndRun(flecs::world& world); // swaps into local vector so actions can enqueue actions
    private:
        mutable std::mutex mutex_;
        std::vector<std::function<void(flecs::world&)>> actions_;
    };

    struct WorldRenderBridge {
        WorldRole role{WorldRole::Game};
        Channel channel{};
        TripleBuffer<std::vector<EcsRequest::UpdateTransform>> transformTripleBuffer{};
        TripleBuffer<std::vector<EcsRequest::UpdateMeshTransform>> meshTransformTripleBuffer{};
        InputChannel inputChannel{};
        WorldActionQueue worldActions{};

        explicit WorldRenderBridge(WorldRole r = WorldRole::Game) : role(r) {}
        WorldRenderBridge(const WorldRenderBridge&) = delete;
        WorldRenderBridge& operator=(const WorldRenderBridge&) = delete;
    };

    struct WorldBridgeRef { WorldRenderBridge* bridge{nullptr}; };
}

namespace Lynn {
    inline Channel& GetChannel(const flecs::world& world);
    inline void DeferWorldAction(const flecs::world& world, std::function<void(flecs::world&)> fn);
}
```

**Why `Channel` + `TripleBuffer` (Two Complementary Channels):**
- **`Channel` (`std::vector<EcsRequest::EcsRequest>` with `requestQueue` -> `transferredRequests`):**
  - **Lossless, strict FIFO ordering.** Every creation, destruction, asset registration, and pipeline update is guaranteed to arrive in exact causal order (e.g., `RegisterMeshGeometry` -> `RegisterMeshPipe` -> `CreateTransform` -> `CreateMesh`).
  - **Frame-atomic publication:** Systems/observers push into `requestQueue` during `world.progress()`. Only when the final `EcsRequestTransfer` system runs at the end of the ECS frame does `channel.transfer()` move the entire batch into `transferredRequests` so the Render Thread never observes half-constructed entities or a `CreateMesh` before its parent's `CreateTransform`!
- **`TripleBuffer<T>` (Lock-Free, Wait-Free SPSC):**
  - **Latest-value semantics** for high-frequency per-frame dynamic transforms (`UpdateTransform`, `UpdateMeshTransform`). If ECS runs at 240 Hz and the GPU renders at 90 FPS, intermediate stale transforms are dropped automatically at zero lock cost and zero memory allocation after steady-state warmup.

### 4.3 Complete `std::variant<EcsRequest::...>` Catalog

```cpp
namespace Lynn::EcsRequest {

    // ---- Transforms --------------------------------------------------------
    struct CreateTransform      { flecs::entity_t entity; Component::WorldTransform transform; };
    struct UpdateTransform      { flecs::entity_t entity; Component::WorldTransform transform; }; // TripleBuffer
    struct DestroyTransform     { flecs::entity_t entity; };

    struct CreateMeshTransform  { flecs::entity_t entity; Component::MeshTransform transform; };
    struct UpdateMeshTransform  { flecs::entity_t entity; Component::MeshTransform transform; }; // TripleBuffer
    struct DestroyMeshTransform { flecs::entity_t entity; };

    // ---- Renderable Meshes & Materials -------------------------------------
    struct MaterialData {
        flecs::entity_t textures[5]{}; // 0:albedo, 1:normal, 2:roughness, 3:metallic, 4:emission
        glm::vec4 albedo{1.f, 1.f, 1.f, 1.f};
        glm::vec4 ambient{0.f, 0.f, 0.f, 1.f};
        glm::vec4 emission{0.f, 0.f, 0.f, 0.f};
        float roughness{0.5f};
        float metallic{0.0f};
        float ior{1.5f};
        float reflectivity{0.0f};
    };

    struct CreateMesh { // Upsert semantics: creates or updates material/pipeline/mesh/flags
        flecs::entity_t parent;
        flecs::entity_t entity;
        flecs::entity_t mesh;       // Geometry entity (e.g. "Mesh::Cube")
        flecs::entity_t pipe;       // RT MeshPipe entity (e.g. "MeshPipe::Basic")
        MaterialData    material;
        uint32_t        flags{1u};  // BIT0=CastShadow, BIT1=IsStatic, BIT2=AlphaTested, BIT3=TwoSided
        uint8_t         visibilityMask{0xFFu};
    };
    struct DestroyMesh { flecs::entity_t entity; };

    // ---- Lights & Camera ---------------------------------------------------
    struct CreateLight  { flecs::entity_t parent; flecs::entity_t entity; Component::Light light; };
    struct DestroyLight { flecs::entity_t entity; };
    struct UpdateCamera { CameraData cameraData; };

    // ---- Asset & Pipeline Registration / Unregistration --------------------
    struct RegisterMeshGeometry {
        flecs::entity_t entity;
        std::vector<Vertex::Mesh> vertices;
        std::vector<uint32_t> indices;
        bool allowBlasUpdate{false}; // false -> PREFER_FAST_TRACE | ALLOW_COMPACTION
    };
    struct UnregisterMeshGeometry { flecs::entity_t entity; };

    struct RegisterTexture {
        flecs::entity_t entity;
        Core::TextureCpu texture;    // Decoded on ECS thread (stbi_load never stalls Render Thread)
    };
    struct UnregisterTexture { flecs::entity_t entity; };

    struct RegisterMeshPipe {
        flecs::entity_t entity;
        RayTracingMeshPipelineConfig config;
    };
    struct UnregisterMeshPipe { flecs::entity_t entity; };

    struct SetRayGenShader { std::string shaderPath; };
    struct SetMissShader   { uint32_t rayType; std::string shaderPath; };
    struct UpdateRayTracingConfig { RayTracingConfig config; };

    // ---- Future Dual-World Synchronization Hook (Reserved, Trivial to Process) --
    struct LoadingBarrier { uint64_t token{0}; };

    using EcsRequest = std::variant<
        CreateTransform, DestroyTransform,
        CreateMeshTransform, DestroyMeshTransform,
        CreateMesh, DestroyMesh,
        CreateLight, DestroyLight,
        UpdateCamera,
        RegisterMeshGeometry, UnregisterMeshGeometry,
        RegisterTexture, UnregisterTexture,
        RegisterMeshPipe, UnregisterMeshPipe,
        SetRayGenShader, SetMissShader,
        UpdateRayTracingConfig,
        LoadingBarrier>;
}
```

### 4.4 Flecs 4.1 Phase Ordering (`EcsRequestPhases`) & Mandatory Safety Rules

```mermaid
flowchart LR
    OL["flecs::OnLoad\n(InputState drain)"]
    OU["flecs::OnUpdate\n(Game Logic, RotateCube,\nFlyingCamera -> UpdateCamera)"]
    PF["flecs::PostFrame"]
    WT["EcsWorldTransform3D\n(TransformHierarchy cascade)"]
    UT["EcsUpdateTransform3D\n(Dynamic WorldTransform -> TripleBuffer)"]
    CT["EcsRequestTransform3D\n(TransformGpuDirty -> CreateTransform)"]
    CMT["EcsRequestMeshTransform3D\n(MeshTransformGpuDirty -> CreateMeshTransform)"]
    UMT["EcsUpdateMeshTransform3D\n(Dynamic MeshTransform -> TripleBuffer)"]
    OBJ["EcsRequestObjects3D\n(MeshGpuDirty -> CreateMesh,\nLightGpuDirty -> CreateLight)"]
    XFER["EcsRequestTransfer\n(channel.transfer() — Atomic Commit)"]

    OL --> OU --> PF --> WT --> UT --> CT --> CMT --> UMT --> OBJ --> XFER
```

**Mandatory Flecs 4.1 Rules (Directly Inherited from LuEngine Production Experience):**
1. **Order-Independent Dirty-Tag Observers + Batched PostFrame Systems:**
   - Never emit `CreateMesh` directly inside an `OnAdd`/`OnSet` observer! Instead:
     - `observer<const Mesh, const Material>().with<Transform>().filter().with<TransformGpu>().filter().term_at(2).up().term_at(3).up().event(OnAdd).event(OnSet)` -> adds `Component::MeshGpuDirty`.
     - Companion observer watching `Transform` + `TransformGpu` `OnAdd` on the parent (with `Mesh` + `Material` `.filter()`) -> adds `Component::MeshGpuDirty`.
     - Batched system in `EcsRequestObjects3D` collects all entities with `MeshGpuDirty`, packs `CreateMesh` into one `std::vector<EcsRequest>`, sends once, and removes `MeshGpuDirty`.
   - **Why:** Guarantees strict ordering (`CreateTransform` always precedes `CreateMesh` in the same frame), deduplicates multiple `.set()` calls in one tick, and prevents reading unwritten `OnAdd` payloads during Flecs deferred batching.
2. **Idempotent `OnRemove` Teardown:** `observer<const Mesh, const Material>().with<Transform>().with<TransformGpu>().term_at(2).up().term_at(3).up().event(OnRemove)` emits `DestroyMesh{e.id()}`. The renderer's `destroyMesh()` is safely idempotent if called more than once.
3. **`ScopedRootScope` for Named Assets:** Every `Lynn::Assets::register*` / `loadModel` temporarily switches Flecs' scope to root (`0`) via RAII so `world.lookup("MeshPipe::Basic")` and `world.lookup("Mesh::Cube")` resolve identically whether registered from `main()` or from inside a Flecs module constructor.
4. **Zero Read-After-Write in Observers:** Never call `.get<T>()` on a newly mutated component inside the same observer; use `DeferWorldAction(world, ...)` for dynamic runtime `world.import<M>()` or structural module teardown outside `world.progress()`.

### 4.5 Built-In Extension Seam for Future 4-Thread Dual-World (Game + Loading) Architecture
To guarantee LuEngine's `LevelTransition.md` 4-thread architecture (Game ECS + Loading ECS + Active Render Thread + Background Render Worker Thread) can be added later with **zero refactoring of existing modules or packages**, LynnEngine enforces these 6 lightweight structural rules from Day 1:

1. **No Process-Wide Channel/Bridge Singletons:** Every module calls `GetChannel(world)` and `Core::GetBridge(world)` (backed by `WorldBridgeRef` singleton on each `flecs::world`).
2. **`RenderScene` Encapsulation Inside `Renderer`:** `Renderer` owns `RenderScene gameScene` (and later simply adds `RenderScene loadingScene` + `Command backgroundUploadCommand` + `std::thread bgWorkerThread`). `RenderScene` owns its own `SceneDescriptorPool` (never a global `VkDescriptorPool`), `DeferredDeletionQueue`, and all GPU packages.
3. **`RenderSceneConfig` Parameterization:** Buffer capacities (`maxMeshVertices`, `maxMeshIndices`, `maxTransforms`, `maxMeshes`, `maxTextures`, `maxLights`, `maxMeshPipelines`, descriptor pool sizes) live in `RenderSceneConfig` (`GameDefault()` now; `LoadingPreset()` later).
4. **Split `recordUploadsOnly()` vs `recordFullFrame()`:** `RenderScene::recordUploadsOnly(frameIndex, cmd)` executes Stages 1–5 (staging copies, compute transfers, BLAS builds/compaction, TLAS build) touching **zero** swapchain/window images — immediately reusable by a future Background Render Worker Thread!
5. **`vkQueueMutex` Guard on Queue Submissions:** Wrap `vkQueueSubmit2` and `vkQueuePresentKHR` with `Core::vkQueueMutex` (zero contention in 2-thread mode; instant thread-safety when Background Render Worker starts submitting uploads!). Also keep VMA thread-safe (do NOT set `VMA_ALLOCATOR_CREATE_EXTERNALLY_SYNCHRONIZED_BIT`).
6. **`EcsRequest::LoadingBarrier` Reserved in Variant:** A 5-line no-op/token-store handler in `RenderScene::processEcsRequests` ready for deterministic level-load GPU handshakes later.

---

## 5. Deep Dive: AAA `MeshPipe` Architecture & Shader Binding Table (SBT)

This is the single biggest architectural difference between a rasterizer (`LuEngine`) and a hardware ray tracer (`LynnEngine`).

### 5.1 Demystifying the Shader Binding Table (SBT)

In **LuEngine (Rasterization)**, the CPU loops over `pipeId = 0 .. N-1`, calls `vkCmdBindPipeline(meshPipes[pipeId])`, and issues `vkCmdDrawIndexedIndirectCount` for all meshes belonging to that pipeline.

In **LynnEngine (Hardware Ray Tracing)**, the CPU calls `vkCmdTraceRaysKHR` **once** for the entire screen. Any ray (or bounce!) can hit *any* mesh in the scene in arbitrary order. Therefore:
1. All active raygen, miss, and `MeshPipe` hit-group shaders are linked into **one active Vulkan Ray Tracing `VkPipeline`**.
2. The **Shader Binding Table (SBT)** is simply a **GPU virtual dispatch table (vtable)** stored in VRAM. Each entry ("record") holds an opaque driver-generated `shaderGroupHandle` (typically 32 bytes) followed by optional inline bytes (`shaderRecordEXT`).
3. `vkCmdTraceRaysKHR` takes **4 `VkStridedDeviceAddressRegionKHR` pointers** into the SBT buffer:
   - **RayGen Region** (1 active entry; Vulkan spec requires `size == stride`)
   - **Miss Region** (`NUM_RAY_TYPES` entries: e.g., `0 = Radiance/Sky Miss`, `1 = Shadow Miss`)
   - **Hit Group Region** (`pipeHighWater * NUM_RAY_TYPES` entries: **2 contiguous records per registered `MeshPipeId`**)
   - **Callable Region** (empty initially; reserved for future procedural material/light callables)

#### The Exact Hardware Hit-Group Indexing Formula (Vulkan KHR Spec)
When a ray launched via `traceRayEXT(tlas, rayFlags, cullMask, sbtRecordOffset, sbtRecordStride, missIndex, origin, tMin, dir, tMax, payloadLoc)` intersects a triangle in a TLAS instance, the GPU RT core computes:

$$\text{hitRecordIndex} = \text{instance.instanceShaderBindingTableRecordOffset} + \text{geometryIndex} \times \text{sbtRecordStride} + \text{sbtRecordOffset}$$

$$\text{hitRecordAddress} = \text{hitRegion.deviceAddress} + \text{hitRecordIndex} \times \text{hitRegion.stride}$$

**How LynnEngine Maps `Component::Mesh` Directly Into This Formula:**
- Set `NUM_RAY_TYPES = 2`:
  - `RAY_TYPE_RADIANCE = 0` (primary camera rays, reflections, refractions, GI bounces)
  - `RAY_TYPE_SHADOW   = 1` (optional shadow `traceRayEXT` rays, e.g., when a mesh requires alpha-tested shadow `.rahit`)
- Every single-geometry BLAS has `geometryIndex = 0`.
- Every registered `MeshPipe` gets a dense `MeshPipeId pipeId` (`0, 1, 2, ..., MAX_MESH_PIPELINES - 1`).
- In the Hit Group SBT region, `pipeId` owns slots `[pipeId * 2 + 0]` (Radiance Hit Group) and `[pipeId * 2 + 1]` (Shadow Hit Group).
- Every live `Component::Mesh` entity gets a dense `MeshId meshId` (`0 .. MAX_MESHES - 1`) in `MeshBuffer` SSBO.
- On the GPU, `tlas_build_instances.comp` writes for each active mesh:
  - `instance.instanceCustomIndex = meshId` *(24-bit -> up to 16.7M live meshes! Read in shader as `gl_InstanceCustomIndexEXT`)*
  - `instance.instanceShaderBindingTableRecordOffset = pipeId * NUM_RAY_TYPES` *(24-bit -> selects the exact `MeshPipe`'s hit group block!)*
- Therefore, when a radiance ray (`sbtRecordOffset = 0, sbtRecordStride = 2`) hits ANY mesh:
  $$\text{hitRecordIndex} = (\text{pipeId} \times 2) + (0 \times 2) + 0 = \text{pipeId} \times 2 + 0$$
  The RT hardware automatically jumps straight into **that mesh's registered `MeshPipe` closest-hit (and optional any-hit) shader**, and inside the shader `meshes.data[gl_InstanceCustomIndexEXT]` fetches **that exact mesh's `Material`, `TransformId`, `GeometryInfoId`, and flags**!

```text
+---------------------------------------------------------------------------------------------------+
|                         UNIFIED SBT BUFFER IN DEVICE-LOCAL VRAM (Single Allocation)               |
+---------------------------------------------------------------------------------------------------+
| [0] RayGen Region  (offset = 0, aligned to shaderGroupBaseAlignment = 64 B)                       |
|   +-----------------------------------------------------+                                         |
|   | Handle[0]: raygen_default.rgen (32 B) | pad (32 B)  |  stride = 64 B, size = 64 B             |
|   +-----------------------------------------------------+                                         |
|                                                                                                   |
| [1] Miss Region    (offset = alignUp(rgenEnd, baseAlign))                                         |
|   +-----------------------------------------------------+                                         |
|   | Handle[1]: miss_radiance.rmiss (32 B)               |  missIndex = 0 (sky / environment)      |
|   | Handle[2]: miss_shadow.rmiss   (32 B)               |  missIndex = 1 (unoccluded shadow)      |
|   +-----------------------------------------------------+  stride = 32 B, size = 64 B             |
|                                                                                                   |
| [2] Hit Group Region (offset = alignUp(missEnd, baseAlign)) — 2 records per MeshPipeId!           |
|   +-----------------------------------------------------------------------+                       |
|   | pipeId = 0 ("MeshPipe::Basic")  -> instanceSbtOffset = 0              |                       |
|   |   Record 0 (offset +0): Handle[3] (mesh_basic.rchit + opt .rahit)     |  RAY_TYPE_RADIANCE    |
|   |   Record 1 (offset +1): Handle[4] (shadow .rahit / unused .rchit)     |  RAY_TYPE_SHADOW      |
|   +-----------------------------------------------------------------------+                       |
|   | pipeId = 1 ("MeshPipe::Mirror") -> instanceSbtOffset = 2              |                       |
|   |   Record 2 (offset +2): Handle[5] (mesh_mirror.rchit)                 |  RAY_TYPE_RADIANCE    |
|   |   Record 3 (offset +3): Handle[6] (shadow group)                      |  RAY_TYPE_SHADOW      |
|   +-----------------------------------------------------------------------+                       |
|   | pipeId = 2 (UNREGISTERED / FREED SLOT) -> fallback_error.rchit        |  Slot stays stable!   |
|   |   Record 4 (offset +4): Handle[7] (fallback_error.rchit)              |  Other pipeIds never  |
|   |   Record 5 (offset +5): Handle[8] (fallback shadow)                   |  shift!               |
|   +-----------------------------------------------------------------------+                       |
|   | pipeId = 3 ("MeshPipe::Foliage") -> instanceSbtOffset = 6             |                       |
|   |   Record 6 (offset +6): Handle[9]  (foliage.rchit + alpha.rahit)      |  RAY_TYPE_RADIANCE    |
|   |   Record 7 (offset +7): Handle[10] (unused .rchit + alpha.rahit)      |  RAY_TYPE_SHADOW      |
|   +-----------------------------------------------------------------------+                       |
|   Total Hit Region size for 64 pipelines: 128 records * 32..64 B = 4–8 KB (fits 100% in L1!)      |
+---------------------------------------------------------------------------------------------------+
```

#### Exact Byte Alignment Math (Bug-Free Vulkan Spec Compliance)
Query `VkPhysicalDeviceRayTracingPipelinePropertiesKHR props`:
```cpp
constexpr VkDeviceSize alignUp(VkDeviceSize value, VkDeviceSize alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

const VkDeviceSize handleSize      = props.shaderGroupHandleSize;      // e.g. 32 B
const VkDeviceSize handleAlignment = props.shaderGroupHandleAlignment; // e.g. 32 B
const VkDeviceSize baseAlignment   = props.shaderGroupBaseAlignment;   // e.g. 64 B

// 1. Fetch ALL group handles tightly packed at `handleSize` stride (NOT handleSizeAligned!):
const uint32_t totalGroupCount = 1u + NUM_RAY_TYPES + pipeHighWater * NUM_RAY_TYPES;
std::vector<uint8_t> rawHandles(totalGroupCount * handleSize);
vkGetRayTracingShaderGroupHandlesKHR(
    vkDevice, rtPipeline, 0, totalGroupCount, rawHandles.size(), rawHandles.data());

// 2. Compute per-region strides & base-aligned offsets:
const VkDeviceSize rgenStride = alignUp(handleSize, baseAlignment); // VUID: rgen.size == rgen.stride
const VkDeviceSize rgenSize   = rgenStride;

const VkDeviceSize missStride = alignUp(handleSize, handleAlignment);
const VkDeviceSize missSize   = alignUp(NUM_RAY_TYPES * missStride, baseAlignment);

const VkDeviceSize hitStride  = alignUp(handleSize + sizeof(SbtHitRecordData), handleAlignment);
const VkDeviceSize hitSize    = alignUp((pipeHighWater * NUM_RAY_TYPES) * hitStride, baseAlignment);

const VkDeviceSize rgenOffset = 0;
const VkDeviceSize missOffset = alignUp(rgenOffset + rgenSize, baseAlignment);
const VkDeviceSize hitOffset  = alignUp(missOffset + missSize, baseAlignment);
const VkDeviceSize totalBytes = hitOffset + hitSize;

// Edge case (e.g., Frame 0 before any MeshPipe is registered): if pipeHighWater == 0, pass an
// empty hitRegion {0, 0, 0} (or keep 1 internal fallback slot) so VUID-vkCmdTraceRaysKHR-* holds.

// 3. Copy each handle individually from `rawHandles[groupIdx * handleSize]` into `staging[regionOffset + i * stride]`:
//    (NEVER memcpy the entire rawHandles block blindly — that was loci's exact bug!)
```

#### Why O(Pipelines) SBT + SSBO Beats O(Instances) SBT
- **Tiny footprint:** 64 `MeshPipe`s = 128 hit records = **4–8 KB** total SBT, staying hot in L1/constant cache.
- **Zero SBT churn at runtime:** Spawning 10,000 cubes, rotating them, or mutating `Component::Material` never touches the SBT or RT pipeline — it only updates `TransformBuffer` / `MeshBuffer` + GPU TLAS.
- **100% LuEngine mental model:** `Mesh mesh = meshes.data[gl_InstanceCustomIndexEXT]` works identically to `Mesh mesh = meshes.meshes[gl_InstanceIndex]` in LuEngine.
- Optional tiny `SbtHitRecordData` (e.g. `uint32_t pipeId; uint32_t pipeFlags;` = 8–16 B) can still be appended per hit record for zero-indirection pipeline constants if desired.

### 5.2 Dynamic `MeshPipe` Registration, Slot Stability & `VK_KHR_pipeline_library`

#### `RayTracingMeshPipelineConfig` (User-Facing Config Struct)
```cpp
namespace Lynn {
    struct RayTracingMeshPipelineConfig {
        std::string name;                        // Named Flecs entity, e.g. "MeshPipe::Basic"
        std::string closestHitShader;            // Required: path to compiled .rchit.spv
        std::string anyHitShader{};              // Optional: alpha-cutout / custom rejection .rahit.spv
        std::string shadowClosestHitShader{};    // Optional: usually empty (skip closest-hit on shadow rays)
        std::string shadowAnyHitShader{};        // Optional: alpha-cutout shadow .rahit.spv (defaults to anyHitShader if alphaTested)
        bool        opaque{true};                // true -> sets VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR when no anyHitShader!
        bool        twoSided{false};             // true -> sets VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR
        uint8_t     defaultVisibilityMask{0xFF}; // 8-bit TLAS instance ray mask
    };

    struct RayTracingConfig {
        uint32_t maxBounces{3};                  // Iterative bounce loop budget in raygen (0 = primary + direct/shadows only)
        uint32_t maxRecursionDepth{2};           // Hardware vkCreateRayTracingPipelinesKHR recursion depth (clamped to device limit)
        uint32_t samplesPerPixel{1};             // >= 1 primary ray per pixel (every pixel casts at least 1 ray)
        float    exposure{1.0f};                 // Tone-mapping exposure multiplier
    };
}
```
> **Performance Note on `opaque = true`:** When a `MeshPipe` has no `anyHitShader` and `opaque == true`, `tlas_build_instances.comp` sets `VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR` on its TLAS instances. Hardware RT cores then execute the entire BVH + triangle intersection inside fixed-function silicon without ever exiting to programmable shader cores for any-hit checks (up to 2× faster traversal!).

#### Lifecycle of `registerMeshPipe` / `unregisterMeshPipe`
1. **Batched Dirty-Flagged Linking (`pipelineDirty`):**
   - `RayTracingPipelinePackage::registerMeshPipe(entity, config)` allocates a `MeshPipeId` (from `freePipeIds` or `pipeHighWater++`), loads the SPIR-V bytecode, stores it in `pipeSlots[pipeId]`, uploads `RtPipeInfo{ flags, defaultVisibilityMask }` to `pipeInfoBuffer`, and sets `pipelineDirty = true`.
   - At the end of `RenderScene::processEcsRequests()`, if `pipelineDirty == true`, **one** link + SBT rebuild happens for all pipes registered in that frame/startup batch (never N rebuilds for N pipes!).
2. **Slot Stability on `unregisterMeshPipe`:**
   - Unregistering `pipeId` returns `pipeId` to `freePipeIds` and points slot `pipeId`'s hit group to an engine-internal `fallback_error.rchit` (bright magenta checkerboard in debug builds).
   - **No other `MeshPipeId` ever shifts**, so live meshes belonging to other pipelines never require TLAS SBT offset rewrites!
3. **Zero-Stall Hot-Swap via `DeferredDeletionQueue`:**
   - The newly linked `VkPipeline` and newly built device-local SBT buffer replace the active handles; the previous `VkPipeline` and SBT buffer are pushed into `deletionQueue.enqueue(frameIndex, ...)` and destroyed safely after `MAX_FRAMES_IN_FLIGHT` fences pass.
4. **AAA Fast Incremental Compilation (`VK_KHR_pipeline_library` + `VkPipelineCache`):**
   - Maintain a persistent `VkPipelineCache` (optionally serialized to disk on shutdown / reloaded on startup).
   - When `VK_KHR_pipeline_library` is supported by the GPU (NVIDIA RTX, AMD RDNA 2+, Intel Arc):
     - Compile the engine RayGen+Miss group once into a reusable library (`VK_PIPELINE_CREATE_LIBRARY_BIT_KHR`) with a fixed `VkRayTracingPipelineInterfaceCreateInfoKHR { maxPipelineRayPayloadSize = sizeof(RayPayload), maxPipelineRayHitAttributeSize = sizeof(glm::vec2) }`.
     - Compile each registered `MeshPipe` independently into its own tiny 2-group hit-group library `VkPipeline`. *(Do **not** set `VK_PIPELINE_CREATE_RAY_TRACING_NO_NULL_CLOSEST_HIT_SHADERS_BIT_KHR`, because shadow hit groups intentionally leave `closestHitShader = VK_SHADER_UNUSED_KHR`.)*
     - On `pipelineDirty`, `vkCreateRayTracingPipelinesKHR` simply **links** the precompiled library handles via `VkPipelineLibraryCreateInfoKHR` — adding a 20th `MeshPipe` at runtime only compiles the 1 new shader instead of recompiling all 20!
   - When `VK_KHR_pipeline_library` is not available: fall back transparently to monolithic `vkCreateRayTracingPipelinesKHR` using the exact same `VkPipelineCache` and exact same SBT packing code.

### 5.3 Unified Descriptor Set 0 & Shader ABI (`lynn_rt_common.glsl`)

All stages (`.rgen`, `.rmiss`, `.rchit`, `.rahit`) bind **one shared `VkPipelineLayout`** (Descriptor Set 0 + 32-byte Push Constants):

| Binding | Descriptor Type | GLSL Name | Stages | Backing Resource |
| :---: | :--- | :--- | :--- | :--- |
| `0` | `ACCELERATION_STRUCTURE_KHR` | `topLevelAS` | `RGEN \| RCHIT \| RAHIT` | Double-buffered `tlas[frameIndex]` |
| `1` | `STORAGE_IMAGE` (`rgba16f`) | `hdrOutputImage` | `RGEN` | HDR linear ray-traced output target |
| `2` | `UNIFORM_BUFFER` | `camera` | `RGEN \| RMISS \| RCHIT \| RAHIT` | Per-frame `CameraPackage` UBO |
| `3` | `STORAGE_BUFFER` | `transforms` | `RCHIT` | `TransformPackage` `SlotBuffer<Transform>` |
| `4` | `STORAGE_BUFFER` | `meshes` | `RCHIT \| RAHIT` | `MeshPackage` `SlotBuffer<Mesh>` (indexed by `gl_InstanceCustomIndexEXT`) |
| `5` | `STORAGE_BUFFER` | `geometries` | `RCHIT \| RAHIT` | `GeometryPackage` `BufferGpuIndexed<GeometryInfo>` (BDA vertex/index ptrs) |
| `6` | `STORAGE_BUFFER` | `lights` | `RGEN \| RMISS \| RCHIT` | `LightPackage` dense compacted `DualBuffer<Light>` (`0 .. pc.lightCount - 1`, zero holes) |
| `7` | `COMBINED_IMAGE_SAMPLER[]` | `textureArray[]` | `RGEN \| RMISS \| RCHIT \| RAHIT` | `TexturePackage` fixed-cap `MAX_TEXTURES` bindless array (`UPDATE_AFTER_BIND \| PARTIALLY_BOUND`) |

#### Standard Shared Header: `shader/lynn_rt_common.glsl`
Every user-written `MeshPipe` shader includes this single file and never has to redeclare descriptor bindings, BDA pointers, barycentric math, or self-intersection offsetting:

```glsl
#ifndef LYNN_RT_COMMON_GLSL
#define LYNN_RT_COMMON_GLSL

#extension GL_EXT_ray_tracing : require
#extension GL_EXT_ray_query : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

// ---- Ray Types & Visibility Masks (Matches C++ Core Constants) -------------
#define LYNN_RAY_TYPE_RADIANCE  0u
#define LYNN_RAY_TYPE_SHADOW    1u
#define LYNN_MASK_PRIMARY       0x01u
#define LYNN_MASK_SHADOW_CASTER 0x02u
#define LYNN_INVALID_INDEX      0xFFFFFFFFu

// ---- Compact Ray Payload (64 bytes — maximizes GPU warp occupancy!) --------
struct RayPayload {
    vec3  radiance;        // Direct lighting + emission contributed by this hit
    uint  depth;           // Current bounce index (0 = primary ray)
    vec3  attenuation;     // Throughput multiplier for next iterative bounce
    uint  flags;           // BIT0 = continueBounce, BIT1 = hitOccurred
    vec3  nextOrigin;      // Offset origin for next bounce ray (if continueBounce)
    float hitT;            // Distance to hit (-1.0 on miss)
    vec3  nextDirection;   // Normalized direction for next bounce ray
    uint  rngState;        // Per-pixel PCG RNG seed (ready for soft shadows / GI)
};

// ---- GPU Structs (Exact 1:1 ABI with C++ static_asserts) -------------------
struct Vertex {            // 64 B (exact cache line)
    vec3 position;         // offset 0
    vec3 normal;           // offset 12
    vec4 tangent;          // offset 24 (xyz = tangent, w = bitangent sign)
    vec4 color;            // offset 40
    vec2 texCoord;         // offset 56
};

struct Transform {         // 176 B (identical to LuEngine)
    mat4 model;
    mat4 normal;
    vec4 scale;
    vec4 rotation;
    vec4 position;
};

struct Material {          // 80 B (LuEngine-compatible + RT ior/reflectivity)
    uvec4 textureIds;      // x=albedo, y=normal, z=roughness, w=metallic
    vec4  albedo;
    vec4  ambient;
    vec4  emission;
    float roughness;
    float metallic;
    uint  emissionTextureId;
    uint  rtParamsPacked;  // packHalf2x16(vec2(ior, reflectivity))
};

struct Mesh {              // 112 B (identical stride to LuEngine)
    Material material;
    uint transformId;
    uint pipelineId;
    uint geometryInfoId;
    uint valid;
    uint localTransformId; // 0 = identity slot
    uint flags;            // BIT0=CastShadow, BIT1=Static, BIT2=AlphaTested, BIT3=TwoSided
    uint visibilityMask;
    uint _pad0;
};

struct GeometryInfo {      // 64 B (naturally aligned in C++, std430, AND scalar!)
    vec4     boundingSphere; // offset 0:  xyz = local center, w = radius
    uint64_t vertexAddress;  // offset 16
    uint64_t indexAddress;   // offset 24
    uint64_t blasAddress;    // offset 32
    uint     vertexCount;    // offset 40
    uint     indexCount;     // offset 44
    uint     flags;          // offset 48
    uint     _pad0;          // offset 52
    uint     _pad1;          // offset 56
    uint     _pad2;          // offset 60
};

struct Light {             // 48 B
    vec4  colorIntensity;  // rgb = color, a = intensity
    vec4  params;          // x = range, y = cosInner, z = cosOuter, w = sourceRadius
    uint  type;            // 0 = Point, 1 = Spot, 2 = Directional
    uint  transformId;
    uint  flags;           // BIT0 = castShadows
    uint  _pad0;
};

layout(buffer_reference, scalar) readonly buffer VertexBuffer { Vertex v[]; };
layout(buffer_reference, scalar) readonly buffer IndexBuffer  { uvec3  i[]; };

// ---- Unified Descriptor Set 0 ----------------------------------------------
layout(set = 0, binding = 0) uniform accelerationStructureEXT topLevelAS;
layout(set = 0, binding = 1, rgba16f) uniform image2D hdrOutputImage;

layout(set = 0, binding = 2) uniform CameraBuffer {
    mat4  view;
    mat4  projection;
    mat4  invView;
    mat4  invProjection;
    vec4  camPos;          // xyz = world position, w = fovRadians
    vec4  camForward;      // xyz = normalized forward, w = nearClip
    vec4  camRight;        // xyz = normalized right,   w = farClip
    vec4  camUp;           // xyz = normalized up,      w = aspect
    vec2  screenSize;
    float deltaTime;
    float time;
    uint  frameIndex;
    uint  _pad0;
    uint  _pad1;
    uint  _pad2;
} camera;

layout(set = 0, binding = 3, scalar) readonly buffer TransformBuffer    { Transform    data[]; } transforms;
layout(set = 0, binding = 4, scalar) readonly buffer MeshBuffer         { Mesh         data[]; } meshes;
layout(set = 0, binding = 5, scalar) readonly buffer GeometryInfoBuffer { GeometryInfo data[]; } geometries;
layout(set = 0, binding = 6, scalar) readonly buffer LightBuffer        { Light        data[]; } lights;
layout(set = 0, binding = 7)         uniform sampler2D textureArray[];

layout(push_constant) uniform RtPushConstants {
    uint  frameIndex;
    uint  maxBounces;
    uint  samplesPerPixel;
    uint  lightCount;
    float exposure;
    uint  flags;
    uint  _pad0;
    uint  _pad1;
} pc;

// ---- Self-Intersection Avoidance (Ray Tracing Gems, Ch. 6: Wachter/Binder) -
vec3 lynnOffsetRayOrigin(vec3 p, vec3 geomNormal) {
    const float origin      = 1.0 / 32.0;
    const float floatScale  = 1.0 / 65536.0;
    const float intScale    = 256.0;
    ivec3 ofI = ivec3(intScale * geomNormal.x, intScale * geomNormal.y, intScale * geomNormal.z);
    vec3 pI = vec3(
        intBitsToFloat(floatBitsToInt(p.x) + ((p.x < 0.0) ? -ofI.x : ofI.x)),
        intBitsToFloat(floatBitsToInt(p.y) + ((p.y < 0.0) ? -ofI.y : ofI.y)),
        intBitsToFloat(floatBitsToInt(p.z) + ((p.z < 0.0) ? -ofI.z : ofI.z))
    );
    return vec3(
        abs(p.x) < origin ? p.x + floatScale * geomNormal.x : pI.x,
        abs(p.y) < origin ? p.y + floatScale * geomNormal.y : pI.y,
        abs(p.z) < origin ? p.z + floatScale * geomNormal.z : pI.z
    );
}

// ---- Inline Hardware Shadow Ray (0 Recursion Cost, 0 SBT Cost!) ------------
// Opaque instances (VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR) commit directly in RT silicon.
// Non-opaque (alpha-tested) instances run the candidate cutout check cleanly.
// Returns 1.0 if unoccluded (lit), 0.0 if shadowed.
float lynnTraceShadowVisibility(vec3 origin, vec3 dir, float maxDist) {
    rayQueryEXT rq;
    rayQueryInitializeEXT(
        rq, topLevelAS,
        gl_RayFlagsTerminateOnFirstHitEXT,
        LYNN_MASK_SHADOW_CASTER, origin, 0.0, dir, maxDist
    );
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
            uint instId = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
            Mesh m = meshes.data[instId];
            if (m.material.textureIds.x != LYNN_INVALID_INDEX) {
                GeometryInfo geo = geometries.data[m.geometryInfoId];
                uvec3 tri = IndexBuffer(geo.indexAddress).i[rayQueryGetIntersectionPrimitiveIndexEXT(rq, false)];
                VertexBuffer vb = VertexBuffer(geo.vertexAddress);
                vec2 bc = rayQueryGetIntersectionBarycentricsEXT(rq, false);
                vec2 uv = vb.v[tri.x].texCoord * (1.0 - bc.x - bc.y)
                        + vb.v[tri.y].texCoord * bc.x
                        + vb.v[tri.z].texCoord * bc.y;
                float alpha = textureLod(textureArray[nonuniformEXT(m.material.textureIds.x)], uv, 0.0).a * m.material.albedo.a;
                if (alpha >= 0.5) {
                    rayQueryConfirmIntersectionEXT(rq);
                }
            } else {
                rayQueryConfirmIntersectionEXT(rq);
            }
        }
    }
    return (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) ? 1.0 : 0.0;
}

// ---- Closest-Hit / Any-Hit Surface Fetching Helper -------------------------
#if defined(LYNN_STAGE_CLOSEST_HIT) || defined(LYNN_STAGE_ANY_HIT)
hitAttributeEXT vec2 lynnBaryCoords;

struct HitSurface {
    Mesh     mesh;
    Material material;
    vec3     worldPos;
    vec3     geomNormal;     // True triangle normal facing the incoming ray (use for ray offsets!)
    vec3     shadingNormal;  // Interpolated & normal-mapped world normal
    vec4     vertexColor;
    vec2     uv;
    vec4     baseColor;      // vertexColor * material.albedo * albedoTexture
    float    roughness;
    float    metallic;
    vec3     emission;
    float    ior;
    float    reflectivity;
    bool     frontFace;
};

HitSurface lynnFetchHitSurface() {
    HitSurface s;
    s.mesh     = meshes.data[gl_InstanceCustomIndexEXT];
    s.material = s.mesh.material;

    GeometryInfo geo = geometries.data[s.mesh.geometryInfoId];
    VertexBuffer vb  = VertexBuffer(geo.vertexAddress);
    IndexBuffer  ib  = IndexBuffer(geo.indexAddress);

    uvec3 tri = ib.i[gl_PrimitiveID];
    Vertex v0 = vb.v[tri.x];
    Vertex v1 = vb.v[tri.y];
    Vertex v2 = vb.v[tri.z];

    vec3 b = vec3(1.0 - lynnBaryCoords.x - lynnBaryCoords.y, lynnBaryCoords.x, lynnBaryCoords.y);

    vec3 objPos = v0.position * b.x + v1.position * b.y + v2.position * b.z;
    s.worldPos  = vec3(gl_ObjectToWorldEXT * vec4(objPos, 1.0));

    // Geometric face normal in world space (exact inverse-transpose via row-vector * gl_WorldToObjectEXT)
    vec3 objGeomN = cross(v1.position - v0.position, v2.position - v0.position);
    s.geomNormal  = normalize(vec3(objGeomN * gl_WorldToObjectEXT));
    s.frontFace   = (gl_HitKindEXT == gl_HitKindFrontFacingTriangleEXT);
    if (!s.frontFace) {
        s.geomNormal = -s.geomNormal;
    }

    vec3 objN = normalize(v0.normal * b.x + v1.normal * b.y + v2.normal * b.z);
    s.shadingNormal = normalize(vec3(objN * gl_WorldToObjectEXT));
    if (dot(s.shadingNormal, s.geomNormal) < 0.0) {
        s.shadingNormal = -s.shadingNormal;
    }

    s.uv          = v0.texCoord * b.x + v1.texCoord * b.y + v2.texCoord * b.z;
    s.vertexColor = v0.color    * b.x + v1.color    * b.y + v2.color    * b.z;

    // Optional tangent-space normal map (no dFdx/dFdy needed; safely skips degenerate tangents)
    if (s.material.textureIds.y != LYNN_INVALID_INDEX) {
        vec4 objT = v0.tangent * b.x + v1.tangent * b.y + v2.tangent * b.z;
        if (dot(objT.xyz, objT.xyz) > 1e-6) {
            vec3 T = normalize(mat3(gl_ObjectToWorldEXT) * objT.xyz);
            T = T - s.shadingNormal * dot(s.shadingNormal, T);
            if (dot(T, T) > 1e-6) {
                T = normalize(T);
                vec3 B = cross(s.shadingNormal, T) * (objT.w >= 0.0 ? 1.0 : -1.0);
                vec3 mapN = textureLod(textureArray[nonuniformEXT(s.material.textureIds.y)], s.uv, 0.0).xyz * 2.0 - 1.0;
                s.shadingNormal = normalize(mat3(T, B, s.shadingNormal) * mapN);
            }
        }
    }

    s.baseColor = s.vertexColor * s.material.albedo;
    if (s.material.textureIds.x != LYNN_INVALID_INDEX) {
        s.baseColor *= textureLod(textureArray[nonuniformEXT(s.material.textureIds.x)], s.uv, 0.0);
    }

    s.roughness = s.material.roughness;
    if (s.material.textureIds.z != LYNN_INVALID_INDEX) {
        s.roughness *= textureLod(textureArray[nonuniformEXT(s.material.textureIds.z)], s.uv, 0.0).g; // glTF G=roughness
    }
    s.metallic = s.material.metallic;
    if (s.material.textureIds.w != LYNN_INVALID_INDEX) {
        s.metallic *= textureLod(textureArray[nonuniformEXT(s.material.textureIds.w)], s.uv, 0.0).b; // glTF B=metallic
    }

    s.emission = s.material.emission.rgb;
    if (s.material.emissionTextureId != LYNN_INVALID_INDEX) {
        s.emission *= textureLod(textureArray[nonuniformEXT(s.material.emissionTextureId)], s.uv, 0.0).rgb;
    }

    vec2 rtParams = unpackHalf2x16(s.material.rtParamsPacked);
    s.ior          = rtParams.x;
    s.reflectivity = rtParams.y;
    return s;
}
#endif
#endif // LYNN_RT_COMMON_GLSL
```

### 5.4 Default Engine RayGen, Miss & Uniform User `MeshPipe` Templates

#### Engine Default RayGen (`shader/raygen_default.rgen`)
Guarantees **at least 1 primary ray per pixel**, and drives an **O(1)-stack iterative multi-bounce loop** whenever a hit `MeshPipe` shader requests a reflection/refraction/GI bounce (`payload.flags & 1u`):

```glsl
#version 460
#extension GL_GOOGLE_include_directive : require
#include "lynn_rt_common.glsl"

layout(location = 0) rayPayloadEXT RayPayload payload;

void main() {
    const ivec2 pixel = ivec2(gl_LaunchIDEXT.xy);
    const vec2  uv    = (vec2(pixel) + vec2(0.5)) / vec2(gl_LaunchSizeEXT.xy);
    // Right-Handed Y-Up: Vulkan image y=0 is top -> ndc.y = +1
    const vec2  ndc   = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);

    const float tanHalfFov = tan(camera.camPos.w * 0.5);
    const float aspect     = camera.camUp.w;

    vec3 rayOrigin = camera.camPos.xyz;
    vec3 rayDir    = normalize(
        camera.camForward.xyz
      + ndc.x * aspect * tanHalfFov * camera.camRight.xyz
      + ndc.y * tanHalfFov          * camera.camUp.xyz
    );

    vec3 totalColor = vec3(0.0);
    vec3 throughput = vec3(1.0);
    float tMin = camera.camForward.w;
    float tMax = camera.camRight.w;

    for (uint bounce = 0u; bounce <= pc.maxBounces; ++bounce) {
        payload.radiance      = vec3(0.0);
        payload.attenuation   = vec3(0.0);
        payload.depth         = bounce;
        payload.flags         = 0u;
        payload.hitT          = -1.0;

        traceRayEXT(
            topLevelAS,
            gl_RayFlagsNoneEXT,
            0xFFu,
            LYNN_RAY_TYPE_RADIANCE, // sbtRecordOffset = 0
            2u,                     // sbtRecordStride = NUM_RAY_TYPES
            LYNN_RAY_TYPE_RADIANCE, // missIndex = 0
            rayOrigin,
            (bounce == 0u) ? tMin : 0.0,
            rayDir,
            tMax,
            0                       // payload location 0
        );

        totalColor += throughput * payload.radiance;

        // Continue bouncing only if the MeshPipe shader requested a continuation ray
        if ((payload.flags & 1u) == 0u) {
            break;
        }
        throughput *= payload.attenuation;
        if (max(throughput.r, max(throughput.g, throughput.b)) < 1e-3) {
            break;
        }
        rayOrigin = payload.nextOrigin;
        rayDir    = payload.nextDirection;
    }

    imageStore(hdrOutputImage, pixel, vec4(totalColor, 1.0));
}
```

#### Engine Default Miss (`shader/miss_default.rmiss`)
```glsl
#version 460
#extension GL_GOOGLE_include_directive : require
#include "lynn_rt_common.glsl"

layout(location = 0) rayPayloadInEXT RayPayload payload;

void main() {
    float t = clamp(gl_WorldRayDirectionEXT.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 horizon = vec3(0.55, 0.68, 0.85);
    vec3 zenith  = vec3(0.08, 0.16, 0.36);
    payload.radiance = mix(horizon, zenith, pow(t, 0.65));
    payload.flags    = 0u; // Stop bouncing on sky hit
}
```

#### Uniform User `MeshPipe` Template #1 (`shader/mesh_basic.rchit` — Hello World + Assimp PBR-Lite + RT Shadows)
```glsl
#version 460
#extension GL_GOOGLE_include_directive : require
#define LYNN_STAGE_CLOSEST_HIT
#include "lynn_rt_common.glsl"

layout(location = 0) rayPayloadInEXT RayPayload payload;

void main() {
    HitSurface surf = lynnFetchHitSurface();
    vec3 N = surf.shadingNormal;
    vec3 V = normalize(-gl_WorldRayDirectionEXT);
    vec3 shadowOrigin = lynnOffsetRayOrigin(surf.worldPos, surf.geomNormal);

    vec3 directLight = surf.material.ambient.rgb;

    if (pc.lightCount == 0u) {
        // Built-in studio key + hemisphere fallback so Hello World Example 1 works with 0 Light entities!
        vec3 sunDir = normalize(vec3(0.55, 0.80, 0.45));
        float vis   = lynnTraceShadowVisibility(shadowOrigin, sunDir, 10000.0);
        float NdotL = max(dot(N, sunDir), 0.0);
        vec3  H     = normalize(sunDir + V);
        float spec  = pow(max(dot(N, H), 0.0), mix(128.0, 8.0, clamp(surf.roughness, 0.0, 1.0))) * 0.25;
        float hemi  = 0.15 + 0.20 * (N.y * 0.5 + 0.5);
        directLight += vec3(hemi) + (NdotL + spec) * vis * vec3(1.15, 1.12, 1.05);
    } else {
        for (uint i = 0u; i < pc.lightCount; ++i) {
            Light l = lights.data[i];
            Transform lt = transforms.data[l.transformId];
            vec3 toLight;
            float maxDist = 10000.0;
            float atten = 1.0;

            if (l.type == 2u) { // Directional
                toLight = normalize(-(lt.model * vec4(0.0, 0.0, -1.0, 0.0)).xyz);
            } else {
                vec3 delta = lt.position.xyz - surf.worldPos;
                maxDist = length(delta);
                if (maxDist >= l.params.x || maxDist < 1e-4) continue;
                toLight = delta / maxDist;
                float falloff = clamp(1.0 - maxDist / l.params.x, 0.0, 1.0);
                atten = (falloff * falloff) / (1.0 + 0.09 * maxDist + 0.032 * maxDist * maxDist);
                if (l.type == 1u) { // Spot light cone
                    vec3 spotDir = normalize((lt.model * vec4(0.0, 0.0, -1.0, 0.0)).xyz);
                    atten *= smoothstep(l.params.z, l.params.y, dot(-toLight, spotDir));
                }
            }

            float NdotL = max(dot(N, toLight), 0.0);
            if (NdotL <= 0.0) continue;

            float vis = ((l.flags & 1u) != 0u)
                ? lynnTraceShadowVisibility(shadowOrigin, toLight, maxDist)
                : 1.0;
            vec3 H = normalize(toLight + V);
            float spec = pow(max(dot(N, H), 0.0), mix(128.0, 8.0, clamp(surf.roughness, 0.0, 1.0))) * 0.25;
            directLight += (NdotL + spec) * vis * atten * l.colorIntensity.rgb * l.colorIntensity.a;
        }
    }

    payload.radiance = surf.baseColor.rgb * directLight + surf.emission;
    payload.hitT     = gl_HitTEXT;
    payload.flags    = 2u; // Hit occurred, no continuation bounce needed
}
```

#### Uniform User `MeshPipe` Template #2 (`shader/mesh_mirror.rchit` — Proving Multi-Bounce Custom Shaders)
```glsl
#version 460
#extension GL_GOOGLE_include_directive : require
#define LYNN_STAGE_CLOSEST_HIT
#include "lynn_rt_common.glsl"

layout(location = 0) rayPayloadInEXT RayPayload payload;

void main() {
    HitSurface surf = lynnFetchHitSurface();
    vec3 N = surf.shadingNormal;
    vec3 I = normalize(gl_WorldRayDirectionEXT);

    // Schlick Fresnel reflection tint
    float cosTheta = clamp(dot(-I, N), 0.0, 1.0);
    vec3 F0 = mix(vec3(0.04), surf.baseColor.rgb, surf.metallic);
    vec3 fresnel = F0 + (1.0 - F0) * pow(1.0 - cosTheta, 5.0);
    float refl = max(surf.reflectivity, max(fresnel.r, max(fresnel.g, fresnel.b)));

    payload.radiance      = surf.emission + surf.baseColor.rgb * surf.material.ambient.rgb * (1.0 - refl);
    payload.attenuation   = mix(vec3(refl), fresnel, surf.metallic);
    payload.nextOrigin    = lynnOffsetRayOrigin(surf.worldPos, surf.geomNormal);
    payload.nextDirection = normalize(reflect(I, N));
    payload.hitT          = gl_HitTEXT;
    payload.flags         = 3u; // BIT0=continueBounce | BIT1=hitOccurred (raygen continues bounce!)
}
```

#### Optional Alpha-Cutout Any-Hit Template (`shader/mesh_alpha.rahit` — Foliage / Masked Materials)
```glsl
#version 460
#extension GL_GOOGLE_include_directive : require
#define LYNN_STAGE_ANY_HIT
#include "lynn_rt_common.glsl"

void main() {
    HitSurface surf = lynnFetchHitSurface();
    if (surf.baseColor.a < 0.5) {
        ignoreIntersectionEXT;
    }
}
```
> **Note on Split-Ray Recursive Shaders (e.g., Whitted Glass):** Because `maxPipelineRayRecursionDepth >= 2`, a custom `.rchit` shader that needs *both* reflection and refraction simultaneously at one hit can still invoke `traceRayEXT(...)` directly using a secondary `rayPayloadEXT` slot (at `location = 1`) — supporting both O(1)-stack iterative multi-bounce tracing AND direct recursive `loci`-style secondary rays!

---

## 6. AAA Vulkan 1.3+ RT Backend, Acceleration Structures & Frame Graph

### 6.1 Vulkan 1.3+ Device Features & Extensions (Zero Vendor Extensions)

| Required Extensions | Required Core / Extension Features | Optional Extensions (Auto-Probed) |
| :--- | :--- | :--- |
| `VK_KHR_swapchain` | Vulkan 1.3: `dynamicRendering`, `synchronization2`, `maintenance4` | `VK_KHR_pipeline_library` (incremental RT hit-group linking) |
| `VK_KHR_deferred_host_operations` | Vulkan 1.2: `bufferDeviceAddress`, `descriptorIndexing`, `runtimeDescriptorArray`, `shaderSampledImageArrayNonUniformIndexing`, `descriptorBindingSampledImageUpdateAfterBind`, `descriptorBindingPartiallyBound`, `scalarBlockLayout`, `timelineSemaphore` | `VK_KHR_ray_tracing_maintenance1` |
| `VK_KHR_acceleration_structure` | Vulkan 1.0: `shaderInt64`, `samplerAnisotropy` | `VK_KHR_ray_tracing_position_fetch` |
| `VK_KHR_ray_tracing_pipeline` | `VkPhysicalDeviceAccelerationStructureFeaturesKHR::accelerationStructure` | — |
| `VK_KHR_ray_query` | `VkPhysicalDeviceRayTracingPipelineFeaturesKHR::rayTracingPipeline` | — |
| `VK_KHR_spirv_1_4` + `VK_KHR_shader_float_controls` | `VkPhysicalDeviceRayQueryFeaturesKHR::rayQuery` | — |

**Physical Device Properties Cached at Startup (`PhysicalDevice.cpp`):**
- `VkPhysicalDeviceRayTracingPipelinePropertiesKHR`: `shaderGroupHandleSize`, `shaderGroupHandleAlignment`, `shaderGroupBaseAlignment`, `maxRayRecursionDepth`, `maxShaderGroupStride`.
- `VkPhysicalDeviceAccelerationStructurePropertiesKHR`: `minAccelerationStructureScratchOffsetAlignment`, `maxGeometryCount`, `maxInstanceCount`, `maxPrimitiveCount`.
- **Device Proc Loader (`Core::rtProcs`):** Load `vkCreateAccelerationStructureKHR`, `vkDestroyAccelerationStructureKHR`, `vkGetAccelerationStructureBuildSizesKHR`, `vkGetAccelerationStructureDeviceAddressKHR`, `vkCmdBuildAccelerationStructuresKHR`, `vkCmdCopyAccelerationStructureKHR`, `vkCmdWriteAccelerationStructuresPropertiesKHR`, `vkCreateRayTracingPipelinesKHR`, `vkGetRayTracingShaderGroupHandlesKHR`, `vkCmdTraceRaysKHR` via `vkGetDeviceProcAddr`.
- **VMA Configuration:** `VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT` enabled; `VMA_ALLOCATOR_CREATE_EXTERNALLY_SYNCHRONIZED_BIT` **omitted** (thread-safe by default).

### 6.2 `GeometryPackage` + `AccelerationStructurePackage` (BLAS Pool + Async Compaction + GPU TLAS)

#### A. Unified BDA Geometry Mega-Buffers (`GeometryPackage<Vertex::Mesh>`)
- `vertexBuffer`: `BufferRanges<Vertex::Mesh>` with `VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR`.
- `indexBuffer`: `BufferRanges<uint32_t>` with the same flags.
- `infoBuffer`: `BufferGpuIndexed<GeometryInfo>` (`sizeof(GeometryInfo) == 64`).
- Because `sizeof(Vertex::Mesh) == 64` and `sizeof(uint32_t) == 4`, every sub-allocated range yields exact 64-byte-aligned vertex device addresses and 4-byte-aligned index device addresses:
  - `info.vertexAddress = vertexBuffer.address + vertexRange.offset * sizeof(Vertex::Mesh)`
  - `info.indexAddress  = indexBuffer.address  + indexRange.offset  * sizeof(uint32_t)`
  - `maxVertex = vertexRange.size - 1` *(fixes `loci`'s off-by-one spec violation!)*

#### B. Batched BLAS Building & Two-Stage Async Compaction
1. **CPU Object Creation & Immediate `blasAddress` Resolution (`processEcsRequests`):**
   - When `RegisterMeshGeometry` arrives, `AccelerationStructurePackage` queries `vkGetAccelerationStructureBuildSizesKHR`, allocates 256-byte-aligned backing storage, calls `vkCreateAccelerationStructureKHR`, and **immediately queries `vkGetAccelerationStructureDeviceAddressKHR` on the CPU** (valid immediately after creation, before the GPU build command executes!).
   - It writes `info.blasAddress` into `GeometryInfo` right away so Stage 1 (`geometry.copy`) uploads the final `GeometryInfo` and Stage 4 (`tlas_build_instances.comp`) sees the valid `blasAddress` in the **very same command buffer** — making every newly registered mesh renderable on Frame 0!
2. **Budgeted Batched Build (Stage 3 of `recordUploadsOnly`):**
   - Sub-allocate aligned scratch slices (`alignUp(buildScratchSize, minAccelerationStructureScratchOffsetAlignment)`) from a single reusable device-local `blasScratchArena` (e.g., 32 MB ring/bump arena).
   - Build all queued BLASes that fit within the per-frame scratch budget in **one** batched `vkCmdBuildAccelerationStructuresKHR` call!
   - Static meshes build with `VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR`.
   - Record `vkCmdWriteAccelerationStructuresPropertiesKHR(..., VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, compactionQueryPool[frameIndex], slot)` immediately after a `AS_BUILD_WRITE -> AS_BUILD_READ` barrier.
3. **Zero-Stall Compaction Readback (`MAX_FRAMES_IN_FLIGHT` frames later):**
   - Once `command[frameIndex].waitForFence()` signals, `vkGetQueryPoolResults` reads the exact compacted sizes with zero CPU stall.
   - On CPU (`processEcsRequests`), allocate compact BLAS backing storage (256-byte aligned!), create the compact `VkAccelerationStructureKHR`, read its `compactedBlasAddress`, update `GeometryInfo::blasAddress` (marking `infoId` dirty so Stage 1 uploads it) and mark TLAS dirty.
   - In Stage 3, record `vkCmdCopyAccelerationStructureKHR(..., VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR)`, and enqueue the uncompacted BLAS into `DeferredDeletionQueue`.
   - **Result:** 40–60% lower BLAS VRAM and noticeably faster BVH traversal on large Assimp scenes, with zero CPU stalls and zero invalid intermediate frames.

#### C. GPU Compute TLAS Instance Builder (`shader/tlas_build_instances.comp`) + Double-Buffered TLAS
Instead of `loci`'s slow CPU loop writing host-visible `VkAccelerationStructureInstanceKHR` structs:
- `AccelerationStructurePackage` owns per-frame (`MAX_FRAMES_IN_FLIGHT = 2`):
  - `tlasInstanceBuffer[frameIndex]` (`Buffer<VkAccelerationStructureInstanceKHR>`, `STORAGE_BUFFER | SHADER_DEVICE_ADDRESS | ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY`)
  - `tlasBuffer[frameIndex]` & `tlas[frameIndex]` (`VkAccelerationStructureKHR`, pre-sized to `config.maxMeshes` and dynamically grown if needed)
  - `tlasScratchBuffer[frameIndex]` (aligned to `minAccelerationStructureScratchOffsetAlignment`)
- **`tlas_build_instances.comp` (`local_size_x = 64`):**
  For each `meshId` in `0 .. meshBufferHighWater - 1`:
  1. Read `Mesh m = meshes.data[meshId]`.
  2. If `m.valid == 0` or `geometries.data[m.geometryInfoId].blasAddress == 0`: write `accelerationStructureReference = 0` (Vulkan spec treats `0` as an inactive/skipped instance!) and return.
  3. Compute `mat4 fullModel = transforms.data[m.transformId].model * transforms.data[m.localTransformId].model`.
  4. Transpose top 3 rows into row-major `float transform[3][4]`.
  5. Read `RtPipeInfo pipe = pipeInfos.data[m.pipelineId]`.
  6. Compute `uint instanceFlags`:
     - `VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR` if `(m.flags & MESH_FLAG_TWO_SIDED) || (pipe.flags & PIPE_FLAG_TWO_SIDED)`
     - `VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR` if `(pipe.flags & PIPE_FLAG_FORCE_OPAQUE) && !(m.flags & MESH_FLAG_ALPHA_TESTED)`
  7. Write 64-byte `VkAccelerationStructureInstanceKHR`:
     - `uint effectiveMask = m.visibilityMask; if ((m.flags & MESH_FLAG_CAST_SHADOW) == 0u) effectiveMask &= ~LYNN_MASK_SHADOW_CASTER;`
     - `customIndexAndMask = (effectiveMask << 24) | (meshId & 0x00FFFFFFu)`
     - `sbtOffsetAndFlags  = (instanceFlags << 24) | ((m.pipelineId * 2u) & 0x00FFFFFFu)`
     - `accelerationStructureReference = geometries.data[m.geometryInfoId].blasAddress`
- **TLAS Rebuild Policy & Dirty Skipping:**
  - If any transform moved, any mesh was created/updated/destroyed, or any BLAS built/compacted, set `tlasDirtyFrames = MAX_FRAMES_IN_FLIGHT`.
  - When `tlasDirtyFrames > 0`, dispatch `tlas_build_instances.comp` + `vkCmdBuildAccelerationStructuresKHR` (`MODE_BUILD`, `PREFER_FAST_TRACE_BIT_KHR`, `primitiveCount = meshBufferHighWater`) into `tlas[frameIndex]`, and decrement `tlasDirtyFrames`.
  - If the scene is completely static (`tlasDirtyFrames == 0`), **skip TLAS build completely** (0.00 ms)!
  - **0-Instance Edge Case:** When `meshBufferHighWater == 0`, build a valid empty TLAS (`primitiveCount = 0`) once on initialization so `traceRayEXT` cleanly invokes `miss_default.rmiss` (rendering the sky gradient on Frame 0 before entities spawn!).

### 6.3 Complete Frame Execution Graph (`VK_KHR_synchronization2`)

```text
RenderScene::recordUploadsOnly(frameIndex, cmd)          <-- Shared by Active Render & future Background Worker!
  [1] Staging Copies (VK_PIPELINE_STAGE_2_COPY_BIT)
      - camera.copy, geometry.copy, texture.copy (+ mipmaps), transform.copy, mesh.copy, lights.copy (dense DualBuffer), rtPipeline.copySbt
      ── Barrier2: COPY_WRITE -> COMPUTE_SHADER_READ | ACCELERATION_STRUCTURE_BUILD_READ
  [2] Compute Transfers (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT)
      - transform.transfer (transform_transfer.comp)
      - mesh.transfer      (mesh_transfer.comp)
  [3] BLAS Build & Compaction (VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | COPY_BIT)
      - Batched vkCmdBuildAccelerationStructuresKHR for new geometries + compaction size queries
      - vkCmdCopyAccelerationStructureKHR (COMPACT) for BLASes ready from MAX_FRAMES_IN_FLIGHT ago
      ── Barrier2: COMPUTE_WRITE | AS_BUILD_WRITE | AS_COPY_WRITE -> COMPUTE_SHADER_READ
  [4] GPU TLAS Instance Generation (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT)
      - tlas_build_instances.comp -> tlasInstanceBuffer[frameIndex]
      ── Barrier2: COMPUTE_STORAGE_WRITE -> AS_BUILD_READ
  [5] TLAS Build (VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR)
      - vkCmdBuildAccelerationStructuresKHR -> tlas[frameIndex] (skipped if tlasDirtyFrames == 0)

RenderScene::recordFullFrame(frameIndex, cmd)            <-- Active Render Thread only (adds RT + ToneMap + Present)
  - Calls recordUploadsOnly(frameIndex, cmd)
      ── Barrier2: AS_BUILD_WRITE | TRANSFER_WRITE -> RAY_TRACING_SHADER_READ
      ── ImageBarrier2: hdrOutputImage -> VK_IMAGE_LAYOUT_GENERAL (RAY_TRACING_SHADER_STORAGE_WRITE)
  [6] Hardware Ray Tracing Dispatch (VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR)
      - vkCmdBindPipeline(VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, rtPipeline.getActivePipeline())
      - vkCmdBindDescriptorSets(set 0 = rtDescriptorSet[frameIndex])
      - vkCmdPushConstants(RtPushConstants)
      - vkCmdTraceRaysKHR(cmd, &rgenRegion, &missRegion, &hitRegion, &callableRegion, width, height, 1)
      ── ImageBarrier2: hdrOutputImage GENERAL (RT_STORAGE_WRITE) -> SHADER_READ_ONLY_OPTIMAL (FRAGMENT_SAMPLED_READ)
      ── ImageBarrier2: swapchainImage UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL (COLOR_ATTACHMENT_WRITE)
  [7] HDR Tone-Mapping & Present Pass (VK_KHR_dynamic_rendering — Fullscreen Triangle, 0 Vertex Buffer)
      - vkCmdBeginRendering(colorAttachment = swapchainImageViews[imageIndex], loadOp = DONT_CARE, storeOp = STORE)
      - Fullscreen triangle shader samples hdrOutputImage (R16G16B16A16_SFLOAT), applies exposure + ACES Filmic
        tone mapping, writes linear RGB -> VK_FORMAT_B8G8R8A8_SRGB hardware sRGB encode!
      - [Future Hook: 2D SDF UI / Text / Debug Overlay draws right here before vkCmdEndRendering!]
      - vkCmdEndRendering()
      ── ImageBarrier2: swapchainImage COLOR_ATTACHMENT_OPTIMAL -> PRESENT_SRC_KHR
  [8] GPU Timestamps (Optional / Debug Overlay)
      - vkCmdWriteTimestamp2 around stages [1..5], [6], [7] -> live ms telemetry per pass!
```

---

## 7. Asset Pipeline & Assimp Model Loader (`Lynn::Assets`)

All asset APIs live in `src/core/ResourceHelpers.hpp` and `src/core/ModelLoader.hpp` as stateless free functions operating purely on `flecs::world&` + `GetChannel(world)` (zero `Renderer*` dependencies!).

### 7.1 Assimp Import Pipeline (`Assets::loadModel` & `Assets::registerModelGeometry`)
1. **Right-Handed Y-Up Import Flags:**
   ```cpp
   const unsigned int flags =
       aiProcess_Triangulate |
       aiProcess_GenSmoothNormals |
       aiProcess_CalcTangentSpace |
       aiProcess_JoinIdenticalVertices |
       aiProcess_ImproveCacheLocality |
       aiProcess_SortByPType |
       aiProcess_FlipUVs; // Aligns UVs to Vulkan top-left (0,0) matching stbi_load!
   ```
   *(Unlike LuEngine, we intentionally omit `aiProcess_ConvertToLeftHanded` because LynnEngine's camera and world space are natively Right-Handed Y-Up.)*
2. **Node Hierarchy Flattening & Negative-Scale Handling:**
   - Traverse `scene->mRootNode` accumulating `nodeTransform = parentTransform * node->mTransformation`.
   - Transform vertex positions by `nodeTransform`, normals by `transpose(inverse(mat3(nodeTransform)))`, and tangents by `mat3(nodeTransform)` (re-orthogonalized via Gram-Schmidt).
   - If `determinant(mat3(nodeTransform)) < 0.0f` (mirrored submesh in glTF/FBX), swap triangle indices `(i1, i2)` and flip `tangent.w` so front-face winding remains consistent!
3. **Deduplicated Texture Decoding on the ECS Thread:**
   - Supports both **embedded textures** (`.glb` compressed PNG/JPG via `stbi_load_from_memory`, or raw `aiTexel` BGRA/RGBA) and **external relative paths** (`stbi_load`).
   - Exact Vulkan format tagging:
     - `albedo` (`BASE_COLOR` / `DIFFUSE`) & `emission` (`EMISSIVE`) -> `VK_FORMAT_R8G8B8A8_SRGB`
     - `normal` (`NORMALS`), `roughness` (`DIFFUSE_ROUGHNESS`), `metallic` (`METALNESS`) -> `VK_FORMAT_R8G8B8A8_UNORM` (linear!)
   - Caches by `canonicalPath + "#srgb" / "#linear"` to prevent duplicate GPU uploads.
   - Emits `EcsRequest::RegisterTexture{ textureEntity.id(), std::move(cpuTexture) }` — all disk I/O and PNG/JPG decoding happens on the ECS thread so the Render Thread never stalls!
4. **Prefab Creation & Leak-Free Unloading (`ModelAssetManifest`):**
   - `Assets::loadModel(world, name, filePath, prefix, pipelineName)` creates a Flecs prefab `Mesh::<name>` with `Component::TransformGpu` and one child entity per submesh carrying `Component::Mesh` + `Component::Material` (pointing to the registered geometry entities, textures, and `pipelineName`).
   - Attaches `ModelAssetManifest { meshGeometries, textures }` to the prefab so `Assets::unloadModel(world, "Mesh::<name>")` emits symmetric `UnregisterMeshGeometry` + `UnregisterTexture` requests and destructs the prefab with zero VRAM leaks.
   - `Assets::registerModelGeometry(world, "Mesh::MyMesh", filePath)` provides a one-call convenience helper that merges all submeshes of an Assimp file into one named geometry entity so Example 1 users can swap `"Mesh::Cube"` -> `"Mesh::MyMesh"` in a single line!

---

## 8. Project Structure, Build System & Dependencies

Mirroring LuEngine's clean modular layout (`C++20`, CMake + vcpkg + Vulkan SDK 1.3/1.4):

```text
LynnEngine/
├── CMakeLists.txt                       # C++20, Vulkan, glfw3, glm, flecs, assimp
├── LynnStrategy.md                      # This architectural blueprint
├── LICENSE
├── shader/
│   ├── compile.bat / compile.sh         # glslc --target-env=vulkan1.3 -> *.spv
│   ├── lynn_rt_common.glsl              # Unified Set 0, BDA helpers, HitSurface, RayPayload
│   ├── raygen_default.rgen              # Primary ray + iterative multi-bounce loop
│   ├── miss_default.rmiss               # Procedural sky gradient
│   ├── miss_shadow.rmiss                # Shadow miss (for optional traceRayEXT shadows)
│   ├── fallback_error.rchit             # Slot-stability fallback for unregistered MeshPipes
│   ├── mesh_basic.rchit                 # Example 1 & Assimp default MeshPipe template
│   ├── mesh_mirror.rchit                # Multi-bounce metallic/mirror MeshPipe example
│   ├── mesh_alpha.rahit                 # Optional alpha-cutout Any-Hit template
│   ├── transform_transfer.comp          # Dirty Transform scatter (identical to LuEngine)
│   ├── mesh_transfer.comp               # Dirty Mesh scatter
│   ├── tlas_build_instances.comp        # GPU VkAccelerationStructureInstanceKHR builder
│   ├── post_tonemap.vert                # Fullscreen triangle (no vertex buffer)
│   └── post_tonemap.frag                # Exposure + ACES Filmic tone mapping -> sRGB
├── src/
│   ├── core/
│   │   ├── CMakeLists.txt
│   │   ├── Global.hpp / Constant.hpp / Exit.hpp / Time.hpp / FramerateMonitor.hpp
│   │   ├── Window.hpp/.cpp / Input.hpp/.cpp / InputChannel.hpp
│   │   ├── Instance.hpp/.cpp / Surface.hpp/.cpp / PhysicalDevice.hpp/.cpp / Device.hpp/.cpp
│   │   ├── Queue.hpp/.cpp / Allocator.hpp/.cpp / Swapchain.hpp/.cpp
│   │   ├── Command.hpp/.cpp / Fence.hpp/.cpp / Semaphore.hpp/.cpp
│   │   ├── Buffer.hpp / Image.hpp/.cpp / Texture.hpp/.cpp / ComputePipeline.hpp/.cpp
│   │   ├── DescriptorPool.hpp/.cpp / DescriptorSet.hpp/.cpp / DeferredDeletionQueue.hpp
│   │   ├── DirtyTracker.hpp / PagedSparseMap.hpp / TripleBuffer.hpp
│   │   ├── Channel.hpp / WorldRenderBridge.hpp / RenderSceneConfig.hpp
│   │   ├── Vertex.hpp / CameraData.hpp / PipelineConfig.hpp
│   │   ├── CameraPackage.hpp/.cpp / TransformPackage.hpp / TexturePackage.hpp
│   │   ├── LightPackage.hpp / GeometryPackage.hpp / MeshPackage.hpp
│   │   ├── AccelerationStructurePackage.hpp/.cpp   # BLAS pool + compaction + GPU TLAS
│   │   ├── RayTracingPipelinePackage.hpp/.cpp      # Unified RT pipeline + SBT + pipeline_library
│   │   ├── PostProcessPackage.hpp/.cpp             # HDR storage image + dynamic-rendering ACES pass
│   │   ├── RenderScene.hpp/.cpp / Renderer.hpp/.cpp / Core.hpp/.cpp
│   │   ├── ResourceHelpers.hpp / ModelLoader.hpp
│   │   ├── component/ (Transform.hpp, TransformGpu.hpp, Static.hpp, Mesh.hpp, Material.hpp, Light.hpp, InputState.hpp)
│   │   ├── instance/  (TransformInstance.hpp, MeshInstance.hpp, MaterialInstance.hpp, LightInstance.hpp, TextureInstance.hpp)
│   │   ├── modul/     (EcsRequestPhaseModule.hpp, TransformHierarchy.hpp, TransformModule.hpp, TransformGpuModule.hpp, LightModule.hpp)
│   │   ├── stb/       (stb_image.h)
│   │   └── vma/       (vk_mem_alloc.h)
│   ├── component/
│   │   ├── CMakeLists.txt
│   │   └── FlyingCamera.hpp
│   ├── shape/
│   │   ├── CMakeLists.txt
│   │   └── Shape.hpp/.cpp               # Cube, Sphere, Plane (with exact tangents & UVs)
│   └── app/
│       ├── CMakeLists.txt
│       └── App.hpp/.cpp                 # Fluent App class + 2-thread runtime
└── examples/
    ├── CMakeLists.txt
    ├── hello_world.cpp                  # Milestone 1: LuEngine README Example 1 (Rotating Cube)
    ├── hello_assimp.cpp                 # Milestone 2: Rotating Assimp PBR Model
    └── multi_pipe_rt.cpp                # Milestone 2B: Multi-MeshPipe (Basic + Mirror + Alpha + Lights)
```

**vcpkg Dependencies (Minimal Core):**
`vcpkg install glfw3 glm flecs assimp` *(Vulkan SDK 1.3/1.4 provides headers, loader, validation layers, and `glslc`; VMA and `stb_image.h` are vendored header-only just like LuEngine).*

---

## 9. Detailed 8-Phase Implementation Roadmap

Every phase is self-contained, builds cleanly with zero warnings, and ships with a concrete verification milestone before moving on.

---

### Phase 0: Project Skeleton & Vulkan 1.3 KHR Ray Tracing Core Bootstrap
**Goal:** Stand up the CMake/vcpkg build system, GLFW window, Vulkan 1.3+ instance/device with all required KHR Ray Tracing extensions & function pointers, VMA allocator (BDA-enabled), swapchain, `Command` / `Fence` / `Semaphore` (`synchronization2`), and a clean black/clear dynamic-rendering present loop.

- **Key Files:** `CMakeLists.txt`, `src/core/{Global,Constant,Exit,Time,Window,Input,Instance,Surface,PhysicalDevice,Device,Queue,Allocator,Swapchain,Command,Fence,Semaphore,Buffer,Image,Core}.hpp/.cpp`, `shader/compile.bat`
- **Concrete Tasks:**
  1. Configure `CMakeLists.txt` for C++20, `Vulkan`, `glfw3`, `glm`, `flecs`, `assimp` and debug validation macro `LYNN_DEBUG`.
  2. Implement `PhysicalDevice` selection verifying required Vulkan 1.3 + `VK_KHR_acceleration_structure` + `VK_KHR_ray_tracing_pipeline` + `VK_KHR_ray_query` + `VK_KHR_deferred_host_operations` features, enforcing strictly zero `VK_NV_*` extensions, probing optional `VK_KHR_pipeline_library`, and caching `VkPhysicalDeviceRayTracingPipelinePropertiesKHR` + `VkPhysicalDeviceAccelerationStructurePropertiesKHR`.
  3. Implement `Device` creation and load all 10 KHR RT/AS device function pointers (`Core::rtProcs`).
  4. Initialize VMA with `VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT` (thread-safe, no `EXTERNALLY_SYNCHRONIZED_BIT`) and `Queue.hpp` with `vkQueueMutex` guarding `vkQueueSubmit2` and `vkQueuePresentKHR`.
  5. Port LuEngine's RAII `Buffer<T>`, `BufferRanges<T>`, `BufferInterface<T>`, `DualBuffer<T>`, `SlotBuffer<T>`, `BufferGpu<T>`, `BufferGpuIndexed<T>` — ensuring `Buffer<T>` automatically queries `vkGetBufferDeviceAddress` whenever `VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT` is set.
  6. Implement `Swapchain` preferring `VK_FORMAT_B8G8R8A8_SRGB` + `VK_PRESENT_MODE_MAILBOX_KHR` (fallback `FIFO`), with resize handling (`recreateSwapchain()`).
- **Exit Criteria:** A minimal test binary opens a 1280×800 window, logs picked RT GPU name + `shaderGroupHandleSize` / `shaderGroupHandleAlignment` / `shaderGroupBaseAlignment` / `minAccelerationStructureScratchOffsetAlignment`, resizes smoothly, and exits with **0 Vulkan validation errors** and **0 VMA leaks**.

---

### Phase 1: Concurrency Spine (`WorldRenderBridge`, `Channel`, `TripleBuffer`) & 2-Thread `App`
**Goal:** Establish LuEngine's exact 2-thread (`Render Thread` + `ECS Thread`) runtime, `std::variant<EcsRequest::...>` channel, lock-free `TripleBuffer`, `InputChannel`, `WorldActionQueue`, `DeferredDeletionQueue`, `EcsRequestPhases`, and the `RenderScene` encapsulation seam.

- **Key Files:** `src/core/{Channel,TripleBuffer,InputChannel,WorldRenderBridge,DeferredDeletionQueue,DirtyTracker,PagedSparseMap,RenderSceneConfig,RenderScene,Renderer,FramerateMonitor}.hpp/.cpp`, `src/core/modul/EcsRequestPhaseModule.hpp`, `src/app/App.hpp`
- **Concrete Tasks:**
  1. Port `TripleBuffer<T>`, `DirtyTracker<Id>`, `PagedSparseMap<K,V>`, `DeferredDeletionQueue`, `InputChannel`, and `FramerateMonitor` from LuEngine.
  2. Define `EcsRequest::EcsRequest` `std::variant` (Section 4.3) and frame-atomic `Channel` (`send`, `transfer`, `drain`).
  3. Implement `WorldRenderBridge` + `WorldBridgeRef` singleton attachment (`AttachWorldBridge`, `GetBridge(world)`, `GetChannel(world)`, `DeferWorldAction(world, fn)`).
  4. Implement `Module::EcsRequestPhases` with the exact DAG from Section 4.4.
  5. Implement `RenderScene` owning its own `SceneDescriptorPool` (allocated with `VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT`), `DeferredDeletionQueue`, `RenderSceneConfig`, `processEcsRequests()`, `recordUploadsOnly()`, and `recordFullFrame()`.
  6. Implement `Lynn::App` constructor/destructor, `importModule<T>()`, `threads(int)`, and `run()` launching `ecsThread` (240 Hz high-res waitable timer running `worldActions.drainAndRun` -> `world.progress()`) while the main thread runs `renderer->run()`.
- **Exit Criteria:** Smoke test spawns a dummy Flecs module sending `UpdateCamera` and `LoadingBarrier` requests at 240 Hz while Render Thread drains them cleanly at display refresh rate, prints ECS + Render FPS, and shuts down with zero deadlocks or leaks.

---

### Phase 2: Core ECS Modules & Non-RT GPU Packages (Transforms, Camera, Input, Textures, Lights)
**Goal:** Port all LuEngine non-rasterization ECS modules and GPU data packages (`Transform`, `TransformGpu`, `InputState`, `FlyingCamera`, `CameraPackage`, `TexturePackage`, `LightModule`/`LightPackage`) with clean Right-Handed Y-Up camera math and bindless `UPDATE_AFTER_BIND` textures.

- **Key Files:** `src/core/component/{Transform,TransformGpu,Static,Light,InputState}.hpp`, `src/core/modul/{TransformHierarchy,TransformModule,TransformGpuModule,LightModule}.hpp`, `src/component/FlyingCamera.hpp`, `src/core/{CameraData,CameraPackage,TransformPackage,TexturePackage,LightPackage}.hpp/.cpp`, `shader/transform_transfer.comp`
- **Concrete Tasks:**
  1. Port `Component::Transform`, `WorldTransform`, `MeshTransform`, `TransformGpu`, `Static`, `Module::Transform`, and `Module::TransformGpu` (writing dynamic transforms into `WorldRenderBridge::transformTripleBuffer` & `meshTransformTripleBuffer`).
  2. Implement `TransformPackage` (slot 0 = identity, `DirtyTracker`, `transform_transfer.comp` scattering dirty `TransformInstance`s into `SlotBuffer<Transform>`).
  3. Port `InputState` module and `FlyingCamera` (Right-Handed Y-Up: forward `-Z`, up `+Y`, right `+X`, `lookAt()` helper, WASD + right-drag mouse look emitting `EcsRequest::UpdateCamera`).
  4. Implement `CameraPackage` filling `CameraBuffer` UBO with `view`, `projection`, `invView`, `invProjection`, `camPos`+`fov`, `camForward`+`nearClip`, `camRight`+`farClip`, `camUp`+`aspect`, `screenSize`, `deltaTime`, `time`, `frameIndex`.
  5. Upgrade `TexturePackage` to use `VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | PARTIALLY_BOUND_BIT`, 1×1 white fallback texture in unoccupied slots, automatic mipmap generation via `vkCmdBlitImage`, anisotropic sampler, free-list `TextureId` reuse, and `DeferredDeletionQueue` destruction.
  6. Implement `Component::Light`, `Module::Light`, and `LightPackage` (dense compacted `DualBuffer<Light>` with swap-remove on destroy so `.rchit` iterates `0 .. pc.lightCount - 1` with zero holes and zero compute scatter pass).
- **Exit Criteria:** Moving camera with WASD/mouse updates `CameraBuffer` live, hierarchical parent/child transforms propagate into `TransformBuffer`, and dynamic textures upload & unregister cleanly with 0 validation errors.

---

### Phase 3: BDA `GeometryPackage` & `AccelerationStructurePackage` (BLAS + Compaction + GPU TLAS)
**Goal:** Build the AAA geometry & acceleration structure engine: 64-byte `Vertex::Mesh` BDA mega-buffers, batched budgeted BLAS builds with async two-stage compaction, and GPU-driven double-buffered TLAS construction (`tlas_build_instances.comp`).

- **Key Files:** `src/core/{Vertex,GeometryPackage,MeshPackage,AccelerationStructurePackage}.hpp/.cpp`, `shader/{mesh_transfer,tlas_build_instances}.comp`
- **Concrete Tasks:**
  1. Define 64-byte `Vertex::Mesh` (`position`, `normal`, `tangent`, `color`, `texCoord`; keep standard unaligned GLM — do **not** define `GLM_FORCE_DEFAULT_ALIGNED_GENTYPES` — and enforce `static_assert(offsetof(Vertex::Mesh, tangent) == 24 && sizeof(Vertex::Mesh) == 64)`) and 64-byte naturally aligned `GeometryInfo` (`boundingSphere` at offset 0, `vertexAddress`, `indexAddress`, `blasAddress`, `vertexCount`, `indexCount`, `flags`, `_pad[3]`) with `static_assert`s.
  2. Implement `GeometryPackage<Vertex::Mesh>` using `BufferRanges` with `SHADER_DEVICE_ADDRESS | ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY | STORAGE_BUFFER | TRANSFER_DST` and `removeGeometry()` with `DeferredDeletionQueue` safety.
  3. Implement `AccelerationStructurePackage`:
     - Aligned BLAS backing pool (256-byte offset alignment) and reusable device-local `blasScratchArena` (aligned to `minAccelerationStructureScratchOffsetAlignment`).
     - Batched `vkCmdBuildAccelerationStructuresKHR` for pending geometries (using `maxVertex = vertexCount - 1`), writing `VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR` queries.
     - Zero-stall readback after fence completion + `vkCmdCopyAccelerationStructureKHR(COMPACT)` + deferred deletion of uncompacted BLASes.
     - Double-buffered `tlas[MAX_FRAMES_IN_FLIGHT]` + `tlasInstanceBuffer[frameIndex]` + `tlasScratchBuffer[frameIndex]`, handling `primitiveCount == 0` gracefully.
  4. Implement `MeshPackage` (`SlotBuffer<Mesh>` + `mesh_transfer.comp` + `MeshEntity <-> MeshId` mapping + `meshHighWater` tracking) and `tlas_build_instances.comp` computing `VkAccelerationStructureInstanceKHR` (row-major 3×4 `world * local`, `instanceCustomIndex = meshId`, `instanceShaderBindingTableRecordOffset = pipeId * 2`, `flags`, `mask`, `blasAddress`) completely on the GPU.
- **Exit Criteria:** Registering a cube geometry builds & compacts its BLAS, `tlas_build_instances.comp` populates `tlasInstanceBuffer`, and `tlas[frameIndex]` builds cleanly across rotating transforms with **0 Vulkan validation errors** (verified under Vulkan Synchronization Validation!).

---

### Phase 4: `RayTracingPipelinePackage` & Shader Binding Table (SBT) Engine
**Goal:** Deliver the LuEngine-like `MeshPipe` registration experience on top of Vulkan's unified RT Pipeline and Shader Binding Table, with rock-solid alignment, slot stability, dirty-batched linking, `VkPipelineCache`, and optional `VK_KHR_pipeline_library`.

- **Key Files:** `src/core/{PipelineConfig,RayTracingPipelinePackage}.hpp/.cpp`
- **Concrete Tasks:**
  1. Define `RayTracingMeshPipelineConfig`, `RayTracingConfig`, `RtPushConstants`, and `RtPipeInfo` GPU buffer (`flags`, `defaultVisibilityMask`).
  2. Build unified Descriptor Set 0 (`rtDescriptorSet[MAX_FRAMES_IN_FLIGHT]`) matching Section 5.3 (`binding 0..7`) + shared `VkPipelineLayout`.
  3. Implement `registerMeshPipe(entity, config)` and `unregisterMeshPipe(entity, frameIndex, deletionQueue)`:
     - Dense `MeshPipeId` allocation with `freePipeIds` reuse and `fallback_error.rchit` slot-stability sentinel.
     - Sets `pipelineDirty = true` (batched rebuild once at end of `processEcsRequests()`).
  4. Implement RT pipeline builder:
     - **Fast Path (`VK_KHR_pipeline_library`):** Compile RayGen+Miss library once and each registered `MeshPipe` hit-group library independently; link final executable pipeline via `VkPipelineLibraryCreateInfoKHR` + `VkPipelineCache`.
     - **Fallback Path:** Monolithic `vkCreateRayTracingPipelinesKHR` backed by `VkPipelineCache`.
  5. Implement `ShaderBindingTable` packer strictly following Section 5.1:
     - Fetches tightly packed `handleSize` handles via `vkGetRayTracingShaderGroupHandlesKHR`.
     - Packs `rgen` (`size == stride`, aligned to `baseAlignment`), `miss`, and `hit` (`pipeHighWater * 2` entries) into staging -> device-local SBT buffer (`SHADER_BINDING_TABLE_BIT_KHR | SHADER_DEVICE_ADDRESS_BIT`), deferring old pipeline + SBT deletion via `DeferredDeletionQueue`.
  6. Support `SetRayGenShader` and `SetMissShader` requests with automatic defaults (`raygen_default.rgen`, `miss_default.rmiss`, `miss_shadow.rmiss`).
- **Exit Criteria:** Registering 1, 5, and then unregistering/re-registering `MeshPipe`s at runtime produces valid SBT device address regions passing all Vulkan validation VUIDs with zero stalls and zero leaks.

---

### Phase 5: Unified GLSL Shader Suite & HDR Dynamic-Rendering Tone-Map Pass
**Goal:** Author the standardized `lynn_rt_common.glsl` shader template, engine default RayGen/Miss/Fallback shaders, sample `MeshPipe` shaders (`mesh_basic.rchit`, `mesh_mirror.rchit`, `mesh_alpha.rahit`), and the `PostProcessPackage` HDR -> ACES Filmic sRGB present pass.

- **Key Files:** `shader/{lynn_rt_common.glsl,raygen_default.rgen,miss_default.rmiss,miss_shadow.rmiss,fallback_error.rchit,mesh_basic.rchit,mesh_mirror.rchit,mesh_alpha.rahit,post_tonemap.vert,post_tonemap.frag}`, `src/core/PostProcessPackage.hpp/.cpp`
- **Concrete Tasks:**
  1. Write `shader/lynn_rt_common.glsl` (exact struct ABI matching C++ `static_assert`s, `lynnOffsetRayOrigin()`, `lynnTraceShadowVisibility()` using `rayQueryEXT`, and `lynnFetchHitSurface()` with BDA vertex/index fetch + tangent-space normal mapping).
  2. Write `raygen_default.rgen`, `miss_default.rmiss`, `miss_shadow.rmiss`, `fallback_error.rchit`, `mesh_basic.rchit`, `mesh_mirror.rchit`, and `mesh_alpha.rahit`; compile all to SPIR-V (`--target-env=vulkan1.3`) via `shader/compile.bat` / `compile.sh`.
  3. Implement `PostProcessPackage`:
     - Allocates `hdrOutputImage` (`VK_FORMAT_R16G16B16A16_SFLOAT`, `STORAGE | SAMPLED`, recreated automatically inside `onSwapchainRecreated()` and re-bound to `rtDescriptorSet` binding 1).
     - Builds a lightweight `VK_KHR_dynamic_rendering` graphics pipeline (3-vertex fullscreen triangle, zero vertex buffers, targeting `vkSurfaceFormatKHR.format`) executing exposure + ACES Filmic tone mapping.
  4. Wire Stages 1–7 in `RenderScene::recordFullFrame()` with exact `vkCmdPipelineBarrier2` synchronization and `vkCmdTraceRaysKHR`.
- **Exit Criteria:** Launching with 0 meshes displays the smooth procedural sky gradient via `miss_default.rmiss`, resizes cleanly without validation errors, and verifies `hdrOutputImage` -> ACES tone-mapping end to end.

---

### Phase 6: `Mesh` / `Material` ECS Modules, `Shape` Primitives, `Assets` Helpers & Milestone 1 (Hello World!)
**Goal:** Complete the user-facing ECS components, observers, procedural shapes, `Assets::*` pure-`EcsRequest` helpers, and `App` fluent methods — delivering **Milestone 1: LuEngine Hello World Example 1 running on hardware ray tracing**.

- **Key Files:** `src/core/component/{Mesh,Material}.hpp`, `src/core/ResourceHelpers.hpp`, `src/shape/Shape.hpp/.cpp`, `src/app/App.hpp`, `examples/hello_world.cpp`
- **Concrete Tasks:**
  1. Implement `Component::Material`, `Module::Material`, `Component::Mesh`, and `Module::Mesh` (order-independent dirty-tag observer pair + `MeshTransform` observer + `Static` observer + `EcsRequestObjects3D` batched system + `OnRemove` teardown).
  2. Implement `Shape::Cube`, `Shape::Sphere`, and `Shape::Plane` generating 64-byte `Vertex::Mesh` with exact normals, UVs, and tangents (`tangent.w = ±1`).
  3. Implement stateless `Lynn::Assets::registerMeshPipe`, `unregisterMeshPipe`, `registerMeshGeometry`, `registerShape`, `unregisterMeshGeometry`, `registerTexture`, `unregisterTexture` (using `ScopedRootScope` and `GetChannel(world)`).
  4. Wire thin forwarding methods on `Lynn::App` (`registerMeshPipe`, `registerShape`, `registerMesh`, `registerTexture`, `setRayGenShader`, `setMissShader`, `setRayTracingConfig`).
  5. Implement `examples/hello_world.cpp` matching Section 2.1 verbatim.
- **Exit Criteria (Milestone 1):** `examples/hello_world.cpp` compiles and renders a smooth, crisp, ray-traced cyan rotating cube against a sky gradient with WASD + mouse-look `FlyingCamera` at high FPS, 0 validation errors, and 0 memory leaks.

---

### Phase 7: Assimp `ModelLoader` & Milestone 2 (Assimp Substitution + Multi-`MeshPipe` Showcase)
**Goal:** Implement full Assimp `.glb`/`.gltf`/`.obj`/`.fbx` model loading (both multi-mesh prefab `loadModel` and single-geometry `registerModelGeometry`) with PBR textures & normal mapping, proving seamless cube-to-Assimp substitution and multi-shader SBT dispatch.

- **Key Files:** `src/core/ModelLoader.hpp`, `src/app/App.hpp`, `examples/hello_assimp.cpp`, `examples/multi_pipe_rt.cpp`
- **Concrete Tasks:**
  1. Implement `Lynn::Assets::loadModel`, `Assets::unloadModel`, and `Assets::registerModelGeometry` per Section 7.1 (Right-Handed Y-Up flags, `aiProcess_CalcTangentSpace`, `aiProcess_FlipUVs`, negative-scale winding correction, embedded/external sRGB & linear texture deduplication, `ModelAssetManifest`).
  2. Expose `App::loadModel(...)` and `App::registerModelGeometry(...)` forwarding helpers.
  3. Create `examples/hello_assimp.cpp`: exact Hello World Example 1 with the rotating cube substituted by an Assimp-loaded textured PBR mesh (demonstrating both `loadModel` prefab instantiation and `registerModelGeometry` swap).
  4. Create `examples/multi_pipe_rt.cpp`: scene combining **3 simultaneously registered `MeshPipe`s** (`MeshPipe::Basic`, `MeshPipe::Mirror`, `MeshPipe::AlphaCutout`) on Assimp models + ground plane + moving `Component::Light`s casting crisp ray-traced shadows and real-time multi-bounce reflections — PLUS a hotkey that dynamically registers/unregisters a 4th `MeshPipe` at runtime via `DeferWorldAction`!
- **Exit Criteria (Milestone 2):** Assimp glTF/OBJ/FBX models render with accurate albedo/normal/roughness/metallic/emission maps, crisp ray-traced shadows, real multi-bounce mirror reflections between distinct `MeshPipe`s, and zero-hitch runtime `MeshPipe` addition/removal.

---

### Phase 8: AAA Hardening, GPU Telemetry, Validation & Soak Verification
**Goal:** Prove production stability, Vulkan specification compliance, memory hygiene, and real hardware performance.

- **Key Files:** `src/core/GpuProfiler.hpp`, `examples/rt_soak_test.cpp`
- **Concrete Tasks:**
  1. **GPU Timestamp Profiling (`vkCmdWriteTimestamp2`):** Measure per-stage GPU frame time (`Transfer`, `BLAS Build/Compact`, `TLAS Build`, `TraceRays`, `ToneMap`) and print/expose rolling averages alongside ECS/Render FPS.
  2. **Vulkan Validation & Synchronization Validation:** Run all examples with `VK_LAYER_KHRONOS_validation` + **Synchronization Validation** enabled — enforce **0 errors and 0 warnings**.
  3. **Dynamic Register/Unregister Soak Test (`rt_soak_test`):** Run 50+ cycles of loading Assimp models (`loadModel` -> spawn instances -> render frames -> destroy instances -> `unloadModel`), dynamically registering/unregistering `MeshPipe`s, and resizing the window repeatedly — assert VMA `vmaCalculateStatistics` returns identically to warm baseline (0 bytes leaked, 0 orphaned BLAS/TLAS/SBT/Texture allocations).
  4. **Stress Benchmark:** Verify performance scaling with 10,000+ instanced cubes sharing 1 compacted BLAS (matching `loci` Example 1 scale!) running effortlessly at 120+ FPS on RTX 2060 Super+ hardware thanks to GPU TLAS instancing, `FORCE_OPAQUE`, and compacted BVHs.
- **Exit Criteria:** All 3 examples + soak test pass with 0 validation errors, 0 synchronization hazards, flat VRAM over 50+ load/unload cycles, and verified GPU pass timings.

---

## Appendix A: Future Extension Path — 4-Thread Dual-World (Game + Loading) Architecture

Because Phases 0–8 enforce `WorldRenderBridge`, `RenderScene`, `RenderSceneConfig`, `SceneDescriptorPool`, `DeferredDeletionQueue`, `vkQueueMutex`, `recordUploadsOnly()`, and `LoadingBarrier`, upgrading LynnEngine to LuEngine's full 4-thread `LevelTransition.md` architecture later is a clean additive Phase 9 with **zero rewrites**:

1. Instantiate `loadingBridge` + `loadingWorld` in `App` and `loadingScene(loadingBridge, RenderSceneConfig::LoadingPreset())` + `backgroundUploadCommand` + `bgWorkerThread` in `Renderer`.
2. `bgWorkerThread` drains the inactive scene's `Channel`, executes `inactiveScene->recordUploadsOnly()` (uploading textures/geometries, building & compacting BLASes, linking `MeshPipe`s & SBTs, and building the initial TLAS completely in the background while the Loading World ray-traces at full FPS!), waits on its upload fence, and publishes `LoadingBarrier`.
3. Frame-boundary atomic mode handoff (`performModeHandoff`) pauses `bgWorkerThread`, drains `MAX_FRAMES_IN_FLIGHT` active fences, resets stuck input via `InputChannel::pushResetAllEvent`, flips `activeMode`, and swaps the active/background scenes in microseconds.

## Appendix B: Future Extension Path — Full LuEngine Feature Parity & Next-Gen RT

| Future Feature | How It Integrates Cleanly Into LynnEngine |
| :--- | :--- |
| **`MultiMesh` (100k Foliage / Particles)** | GPU compute shader writes `VkAccelerationStructureInstanceKHR` arrays directly into `tlasInstanceBuffer` (instancing 1 compacted BLAS per geometry — minimal VRAM, full RT shadows & reflections). |
| **Skinned `Skeleton` Animation** | Port LuEngine's `AnimationLibrary` + `AnimationStateMachine` 1:1; run a GPU compute skinning pass into per-instance deformed vertex buffers followed by batched `VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR` (BLAS refit) before Stage 4 TLAS build. |
| **2D `Mesh2D`, `Text2D` & Full `UIModule` (Analytical SDF UI)** | Port LuEngine's `UIModule`, `FontMetricsRegistry`, `Mesh2DPackage`, `TextPackage`, and `Transparent2DPackage` directly into Stage 7's `VK_KHR_dynamic_rendering` pass right after ACES tone mapping — crisp 2D/UI over a 100% ray-traced 3D world! |
| **Physics (Jolt), Navigation (Recast/Detour), Game AI** | Pure ECS/CPU modules from LuEngine (`PhysicsModule`, `NavMeshModule`, `NavAgentModule`, `AIModule`) drop into `Lynn::App` virtually unchanged! |
| **AAA RT Rendering Upgrades** | **Ray Cones** for mipmapped texture filtering in `.rchit`; **Temporal Accumulation + ReSTIR DI/GI + SVGF/NRD Denoising** using motion vectors written by `.rgen` into a companion G-buffer image; **Callable Shaders** in the 4th SBT region for procedural materials/lights; **Mesh-Specific Procedural Intersection Shaders (`.rint`)** for analytical SDFs & volumetrics. |
