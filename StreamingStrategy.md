# LynnEngine — AAA 5-Tier Multi-Level Mesh & World Streaming Blueprint (`StreamingStrategy.md`)

> **Status:** Approved Design Blueprint (Resolved via `/grill-me`)  
> **Hardware Target:** NVIDIA-First RTX Vulkan 1.3 / 1.4 (`RTX 2060 SUPER`+, Driver `610.88`+, Vulkan SDK `1.4.357.0`)  
> **Scope:** Complete 5-Tier AAA Open-World Hardware Ray-Tracing Streaming Architecture built directly on `LynnEngine`'s unified **RTX Mega Geometry (`VK_NV_cluster_acceleration_structure`)** + **Partitioned TLAS (`VK_NV_partitioned_acceleration_structure`)** + **SER (`VK_NV_ray_tracing_invocation_reorder`)** backend — featuring an extensible **N-Slot `WorldSlot` Runtime** (default 4 main threads: Active Render, Background Render/Streaming Worker, Game ECS, Loading ECS) + **Async CPU Asset/Cluster-DAG Worker Pool**, **Dedicated Async Transfer DMA & Async Compute Queues** with `VK_KHR_timeline_semaphore`, **Spatial Cell-to-PTLAS Partition Streaming**, **Warm-Slot `MeshHidden` / Fast Batched On-the-Fly Spawn/Destroy**, **GPU-Feedback Watertight CLAS Page Streaming (`MOVE_OBJECTS_NV` compaction)**, **Dual-Tier Texture Mip Streaming (`UPDATE_AFTER_BIND` + `VK_EXT_host_image_copy`)**, **Pure 3D Ray-Traced Loading World** (with a clean `IPostToneMapOverlayPass` seam for future LuEngine-inspired 2D UI), `streaming_showcase.exe`, and `streaming_physics_soak.exe`.

---

## 1. Confirmed Architectural Decisions

1. **5-Tier AAA Open-World Streaming Hierarchy:**
   - **Tier 1 — Macro Level Switch (Extensible `WorldSlot` Dual/Multi-World):** Full level transitions with an animated **3D Ray-Traced Loading World** (`RenderSceneConfig::LoadingPreset()`), explicit `LevelScope` + `Assets::AssetScope` teardown/keep/import, out-of-ECS `WorldActionQueue`, 2-tick priming, and deterministic `LoadingBarrier` GPU handshake.
   - **Tier 2 — Meso Spatial Cell Streaming (Unified World Partitioning + Spatial PTLAS):** Shared `WorldStreamingModule` (2D XZ / optional 3D cells, multiple `StreamingFocus` entities with velocity lookahead, hysteresis rings, priority queues, per-frame time/count budgets) driving **both** Rendering cells and Jolt Physics cells at independent radii. Maps world cells directly onto **Spatial PTLAS Partitions** so loading, unloading, or mutating a cell updates **only** its assigned partition(s), plus optional **Cell HLOD proxies** for distant horizons.
   - **Tier 3 — Micro On-the-Fly Instance & Visibility Streaming:** Dual high-throughput path:
     1. **Warm-Slot Visibility Toggling (`Component::MeshHidden` / `Component::StreamVisibility`):** Default-visible backward compatibility with all existing examples; adding `MeshHidden` keeps GPU `MeshId`/`TransformId` slots warm, sends a compact **8-byte** `SetMeshVisibility` request, immediately clears the instance in its single PTLAS partition, and skips skeleton skinning & compute deformation at **0.00 ms** cost.
     2. **Frame-Budgeted Batched Create/Destroy (`Component::Mesh` / `Component::SkeletonMesh` / full entities):** O(1) GPU freelist slot reuse + per-partition `uint64_t[4]` PTLAS dirty bitmask (eliminating full 64-partition static rebuilds on single mesh edits).
   - **Tier 4 — Sub-Instance Continuous LOD & Omnidirectional Culling (Already Shipped, Integrated):** Watertight `meshoptimizer 1.3` Cluster-DAG cuts (`clas_cut_static.comp`, `skeleton_lod_cut.comp`), omnidirectional 360° Primary/Reflection/Shadow culling, and distance-adaptive staggered skeleton skinning (`stride = 1/2/4`).
   - **Tier 5 — GPU VRAM Residency Paging (CLAS Cluster Pages + Dual-Tier Texture Mips):**
     - **CLAS Geometry Paging:** Every Cluster-DAG keeps a tiny **Resident Root Tail** (coarsest 1–2 DAG levels) permanently resident while registered (guaranteeing zero pop-in holes), while fine leaf clusters live in fixed-size **Cluster Pages** streamed on demand via **GPU Visibility Feedback** into a fixed VRAM CLAS Pool managed by an LRU evictor and compacted with **`VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_MOVE_OBJECTS_NV`**.
     - **Texture Mip Paging:** Instant resident low-res mip tail (≤ 64×64) with async high-res mip promotion/eviction via **Async Transfer DMA** / **`VK_EXT_host_image_copy`** and atomic bindless descriptor swaps (`UPDATE_AFTER_BIND` + `DeferredDeletionQueue`).
2. **Full Async Multi-Queue + Verified RTX 2060 SUPER Streaming Extensions:**
   - **3 Hardware Queues:** Graphics/Compute/Present Queue (`Family 0`), Dedicated Async Transfer DMA Queue (`Family 1`), and Dedicated Async Compute Queue (`Family 2`), synchronized strictly via **Vulkan 1.2 Timeline Semaphores** (`VkSemaphoreSubmitInfo` + `vkQueueSubmit2`) with zero per-frame CPU fence stalls.
   - **Verified Device Extensions Enabled:** `VK_EXT_memory_budget`, `VK_EXT_memory_priority`, `VK_EXT_pageable_device_local_memory`, `VK_KHR_pipeline_library`, `VK_EXT_pipeline_library_group_handles`, `VK_KHR_copy_memory_indirect`, `VK_EXT_host_image_copy`, alongside existing `VK_NV_cluster_acceleration_structure`, `VK_NV_partitioned_acceleration_structure`, `VK_NV_ray_tracing_invocation_reorder`, `VK_KHR_ray_tracing_position_fetch`, and `VK_KHR_ray_tracing_maintenance1`.
3. **Extensible `WorldSlot` Threading + Async CPU Worker Pool:**
   - Default 4 main threads (`Active Render`, `Background Render/Streaming Worker`, `Game ECS`, `Loading ECS`) generalized behind a `WorldSlotRegistry` so adding `Menu`, `Cutscene`, or `PreloadNextLevel` worlds requires zero `Renderer`/`App` rewrites.
   - Dedicated **Async CPU Streaming Worker Pool** (`StreamingJobPool`, `2–4` threads) handles Assimp parsing, `meshoptimizer` Cluster-DAG building, `stbi` image decoding, and physics shape baking off the 240 Hz ECS thread and off the Render Thread.
4. **Pure 3D Ray-Traced Loading World + Future 2D UI Extension Seam:**
   - Zero 2D raster/UI dependencies in this milestone. `PostProcessPackage` exposes a clean `IPostToneMapOverlayPass` registration seam so a future LuEngine-inspired 2D SDF UI library can render overlays onto Game, Loading, and Menu worlds without touching the RT pipeline.

---

## 2. Multi-Queue Vulkan 1.3/1.4 Device & Extension Architecture

### 2.1 Verified Hardware Queue Topology (`src/core/PhysicalDevice.cpp`, `Device.cpp`, `Queue.hpp`)
Queried directly on the target `NVIDIA GeForce RTX 2060 SUPER` (Driver `610.88`, Vulkan `1.4.341`):

| Queue Role | Family Capabilities | Dedicated Usage in LynnEngine | Synchronization Primitive |
| :--- | :--- | :--- | :--- |
| **`vkGraphicsQueue`** (`graphicsFamily`) | `GRAPHICS \| COMPUTE \| TRANSFER \| SPARSE` | Active scene frame rendering (`recordFullFrame`: per-frame transforms/meshes, skeleton/deform dynamic ring, PTLAS build, `vkCmdTraceRaysKHR`, tone-map, `vkQueuePresentKHR`) | `frameTimelineSem_` + swapchain binary semaphores |
| **`vkTransferQueue`** (`transferFamily`, fallback to `graphicsFamily`) | `TRANSFER \| SPARSE` (Dedicated DMA copy engine) | Async CPU→GPU staging uploads: Cluster-DAG vertex/index pages, texture mip chains, inactive-world level loads (`recordTransferOnly`), zero graphics-pipeline stalls | `transferTimelineSem_` (monotonically increasing `uint64_t`) |
| **`vkAsyncComputeQueue`** (`computeFamily`, fallback to `graphicsFamily`) | `COMPUTE \| TRANSFER \| SPARSE` | Background Triangle-CLAS & Cluster-Template builds (`BUILD_TRIANGLE_CLUSTER_NV`), CLAS VRAM pool defragmentation (`MOVE_OBJECTS_NV`), inactive-world PTLAS pre-builds | `computeTimelineSem_` (waits on `transferTimelineSem_`, signals before `vkGraphicsQueue` reads) |

> **Queue Family Ownership Transfer Rule (Zero SyncVal Errors):**
> - All buffers/images shared across `vkTransferQueue`, `vkAsyncComputeQueue`, and `vkGraphicsQueue` (geometry mega-buffers, CLAS VRAM pool, texture pool, `RenderScene` staging/device buffers) use **`VK_SHARING_MODE_EXCLUSIVE`** with explicit `srcQueueFamilyIndex` → `dstQueueFamilyIndex` release/acquire `VkBufferMemoryBarrier2` / `VkImageMemoryBarrier2` transitions **OR** `VK_SHARING_MODE_CONCURRENT` for tiny always-shared descriptor-indexed SSBOs (`clasAddrBuffer_`, `clusterPageResidentBuffer_`).
> - Specifically:
>   - **Large VRAM Pools** (Geometry Vertex/Index buffers, CLAS Page Pool, Texture Images): **`VK_SHARING_MODE_EXCLUSIVE`** with explicit release barrier on `vkTransferQueue` → acquire barrier on `vkAsyncComputeQueue` (for CLAS build) → release on `vkAsyncComputeQueue` → acquire on `vkGraphicsQueue` (for RT traversal). Preserves full GPU DCC/delta-color compression on NVIDIA hardware!
>   - **Small Metadata/Indirect Buffers** (`clasAddrBuffer_`, residency tables): **`VK_SHARING_MODE_CONCURRENT`** across `{graphicsFamily, computeFamily}` (only 2 distinct families, zero compression loss, eliminates complex release/acquire bookkeeping for atomic/random-access tables).

### 2.2 Streaming Extensions & Feature Activation Matrix

| Extension | Role in 5-Tier Streaming | Fallback if Absent |
| :--- | :--- | :--- |
| **`VK_NV_partitioned_acceleration_structure`** | Maps spatial world cells to **256 spatial static partitions** (`0..255`, clamped to `ptlasProps.maxPartitionCount - 4`) + dedicated dynamic (`256`), skeleton (`257`), and HLOD (`258`) partitions. Per-partition dirty bitmask rebuilds ONLY touched cells! | Required (already mandatory) |
| **`VK_NV_cluster_acceleration_structure`** | Supports resident root-tail CLAS + paged fine-cluster CLAS + **`MOVE_OBJECTS_NV`** live VRAM pool compaction when fragmentation exceeds 25%. | Required (already mandatory) |
| **`VK_EXT_memory_budget`** | Queries live `VkPhysicalDeviceMemoryBudgetPropertiesEXT` (`heapBudget` & `heapUsage`) each second via `vmaGetHeapBudgets()` to auto-tune Tier 5 CLAS & Texture VRAM ceilings cleanly under Windows DWM/OS pressure. | Soft fallback to configured `RenderSceneConfig` MB ceiling |
| **`VK_EXT_memory_priority`** & **`VK_EXT_pageable_device_local_memory`** | Pins core active-frame buffers (PTLAS, RT output, dynamic ring, resident root tails) at `priority = 1.0f` while marking paged CLAS/high-mip pools at `priority = 0.5f` and inactive `LoadingScene` buffers at `priority = 0.25f`. | Optional (gracefully omitted if unsupported) |
| **`VK_KHR_pipeline_library`** & **`VK_EXT_pipeline_library_group_handles`** | Pre-compiles RayGen/Miss library + per-`MeshPipe` HitGroup pipeline libraries once; registering a new `MeshPipe` during on-the-fly streaming or level switch **links** libraries (`VK_PIPELINE_CREATE_LINK_TIME_OPTIMIZATION_BIT_EXT` off for fast link) in **< 1 ms** instead of recompiling all shaders! | Falls back to full `vkCreateRayTracingPipelinesKHR` |
| **`VK_EXT_host_image_copy`** | Direct CPU→VRAM tiled upload (`vkCopyMemoryToImageEXT`) for small/medium texture mip tails (≤ 64×64) and streamed mip pages without consuming staging ring memory or stalling the DMA queue. | Falls back to `vkTransferQueue` staging copy |
| **`VK_KHR_copy_memory_indirect`** | Optional GPU-driven scatter/pack copy for batched cluster page defragmentation and multi-chunk vertex uploads. | Falls back to `vkCmdCopyBuffer2` / compute copy |

---

## 3. Extensible `WorldSlot` Runtime & 4+ Thread Architecture

### 3.1 Generalized `WorldSlot` (Replacing Hardcoded Game/Loading Pairs)
Instead of hardcoding `gameWorld` + `loadingWorld` across `App` and `Renderer`, `LynnEngine` introduces a clean **`WorldSlot`** abstraction:

```cpp
// src/core/WorldSlot.hpp
namespace Lynn::Core {

    using WorldSlotId = uint32_t;
    constexpr WorldSlotId WORLD_SLOT_GAME    = 0u;
    constexpr WorldSlotId WORLD_SLOT_LOADING = 1u;
    constexpr WorldSlotId WORLD_SLOT_INVALID = 0xFFFFFFFFu;

    enum class WorldLifecycleMode : uint8_t {
        Active,      // Currently presented on Active Render Thread; ECS runs at targetHz
        Background,  // Inactive on screen; Background Render Worker drains uploads/CLAS/PTLAS
        Parked       // Zero GPU/CPU activity; ECS thread sleeps on CV (0% CPU usage!)
    };

    struct WorldSlotDesc {
        std::string       name{"Game"};
        RenderSceneConfig sceneConfig{RenderSceneConfig::GameDefault()};
        double            targetEcsHz{240.0};
        bool              importPhysics{false};
        bool              startParked{false};
    };

    struct WorldSlot {
        WorldSlotId                        id{WORLD_SLOT_INVALID};
        std::string                        name;
        std::unique_ptr<WorldRenderBridge> bridge;
        std::unique_ptr<flecs::world>      ecsWorld;
        std::unique_ptr<RenderScene>       renderScene;
        std::atomic<WorldLifecycleMode>    mode{WorldLifecycleMode::Parked};
        std::mutex                         wakeMutex;
        std::condition_variable            wakeCv;
        std::thread                        ecsThread;
        double                             targetEcsHz{240.0};
    };
}
```

- **Default Configuration (4 Main Threads — 1:1 with LuEngine, AAA-Upgraded):**
  1. **Thread 1 — Active Render Thread (Main/GLFW):** Owns swapchain, input polling (`InputChannel` routed to `activeSlot`), `vkGraphicsQueue`, renders `slots[activeSlot].renderScene->recordFullFrame(...)`, and executes frame-boundary slot handoffs.
  2. **Thread 2 — Background Render / Streaming Worker Thread:** Dual duty:
     - **During Level Switch (`activeSlot == LOADING`):** Drains `slots[GAME]`'s channel, executes async DMA transfers on `vkTransferQueue` + async CLAS/PTLAS builds on `vkAsyncComputeQueue`, and advances `completedBarrierToken` once timeline semaphores retire.
     - **During Live Gameplay (`activeSlot == GAME`):** Continuously serves **Tier 2 (Spatial Cell asset uploads)** and **Tier 5 (GPU-feedback CLAS cluster pages + high-res texture mip promotions + `MOVE_OBJECTS_NV` pool defrag)** on `vkTransferQueue` + `vkAsyncComputeQueue`, publishing ready pages via a lock-free `ReadyPageQueue` that the Active Render Thread adopts at frame start with **zero stall**!
  3. **Thread 3 — Game ECS Thread:** High-res waitable-timer loop (240 Hz) executing `worldActions.drainAndRun(*ecsWorld)` + `ecsWorld->progress()`.
  4. **Thread 4 — Loading ECS Thread:** Runs at 240 Hz while `activeSlot == LOADING` (animating 3D RT loading scenes, characters, shaders, reading `LoadingProgress`), and parks on `wakeCv` (**0% CPU**) when `activeSlot == GAME`.
- **Trivial N-World Extensibility:** Calling `app.addWorldSlot("MainMenu", desc)` or `app.addWorldSlot("PreloadLevel", desc)` spawns another `WorldSlot` with its own isolated `flecs::world`, `WorldRenderBridge`, and `RenderScene` — zero changes to `Renderer` or any ECS module!
- **Thread Pool 5 — `StreamingJobPool` (Async CPU Asset & DAG Worker Pool, default `2–4` threads):**
  - Priority-queued lock-free/mutex work queue (`Priority::Critical` for Level Switch, `Priority::High` for near Spatial Cells, `Priority::Normal` for Tier 5 fine pages, `Priority::Low` for distant prefetch).
  - Runs **Assimp model import**, **`meshoptimizer 1.3` Cluster-DAG construction** (moved off the Render Thread!), **`stbi` image decoding + mip chain generation**, and **Jolt `MeshShape`/`HeightField`/`ConvexHull` baking** completely off the ECS and Render threads!
  - Posts completed CPU payloads back to the owning world's `WorldActionQueue` (or directly into `StreamingAssetStore` for Tier 5 page fulfillment).

### 3.2 Pure 3D Ray-Traced Loading World & Future 2D UI Hook
- Loading World uses `RenderSceneConfig::LoadingPreset()` (compact ~48–64 MB VRAM footprint) with full 3D ray tracing, animated skeletons, procedural textures, and dynamic lights — **zero 2D dependencies**.
- `PostProcessPackage` exposes an optional extension interface:
  ```cpp
  // src/core/PostProcessPackage.hpp
  struct IPostToneMapOverlayPass {
      virtual ~IPostToneMapOverlayPass() = default;
      virtual void onSwapchainRecreated(VkExtent2D extent, VkFormat swapchainFormat) = 0;
      virtual void recordOverlay(uint32_t frameIndex, VkCommandBuffer cmd,
                                 VkImageView swapchainView, VkExtent2D extent) = 0;
  };
  ```
  `PostProcessPackage::setOverlayPass(IPostToneMapOverlayPass*)` inserts the hook cleanly right after tone-mapping/FXAA (before `VK_IMAGE_LAYOUT_PRESENT_SRC_KHR`), allowing a future LuEngine-inspired 2D SDF UI module to attach to Game, Loading, and Menu worlds seamlessly.

---

## 4. Deep Dive Into All 5 Streaming Tiers

### 4.1 Tier 1 — Macro Level Switch (Zero-Hitch Dual-World Transitions)
Direct AAA evolution of LuEngine's `LevelTransition.hpp` + `LevelScope.hpp` + `LoadingProgress.hpp`:
- **Explicit Lifecycle Helpers (`src/core/LevelScope.hpp`, `src/core/LevelTransition.hpp`, `src/core/LoadingProgress.hpp`):**
  - `LevelScope` (parent entity scope — `.destruct()` fires all `OnRemove` observers cleanly), `Assets::AssetScope` (tracks every registered mesh/skeleton/texture/pipe/model for atomic `unloadAll(world)`), and `UnloadModuleScope(world, moduleEntity)`.
  - `RequestLevelTransition(world, transitionLambda, opts)`:
    1. Switches `requestedActiveSlot = WORLD_SLOT_LOADING`, wakes Loading ECS thread, resets `LoadingProgress`.
    2. Waits for Active Render Thread frame-boundary handoff (guaranteed single-owner `RenderScene` invariant; synthetic `InputChannel::pushResetAllEvent()` clears held keys on the outgoing world).
    3. Runs `transitionLambda(gameWorld)` on Game ECS thread (fanning heavy Assimp/Cluster-DAG/Texture/Jolt-shape work out across `StreamingJobPool` in parallel!).
    4. Runs **2 priming ticks** (`gameWorld.progress(0.0f)`) with physics/gameplay simulation gated (`PhysicsSimulationConfig::paused` or `StreamingMode::Priming`), emitting all initial transforms, meshes, skeletons, and `LoadingBarrier{token}`.
    5. Background Render Worker finishes all DMA transfers + Async Compute static CLAS/Template/PTLAS builds, waits on `computeTimelineSem_`, and publishes `completedBarrierToken >= token`.
    6. Switches `activeSlot = WORLD_SLOT_GAME` atomically at frame boundary (auto-switch or manual `FinishLevelTransition()` after `minDisplaySeconds`).

### 4.2 Tier 2 — Meso Spatial Cell Streaming & Spatial PTLAS Partitioning
Replaces `LynnEngine`'s current hash-based `r.entity % 64` PTLAS assignment with true **Spatial World Partitioning**:

```text
World XZ Grid (cellSize = e.g. 64m)
  Cell (cx, cz) ──► Spatial PTLAS Partition Index = spatialHash(cx, cz) ∈ [0 .. PTLAS_SPATIAL_PARTITIONS - 1]
                    (256 spatial static partitions on RTX 2060 SUPER; queried vs maxPartitionCount!)

Special Fixed Partitions:
  [0   .. 255] : Static Spatial World Partitions (mapped deterministically by world cell (cx, cz))
  [256]        : PTLAS_HLOD_PARTITION     (merged distant cell HLOD proxies)
  [257]        : PTLAS_DYNAMIC_PARTITION  (dynamic Mesh + DeformPackage instances)
  [258]        : PTLAS_SKELETON_PARTITION (skinned + rigid-attached SkeletonMesh instances)
  Total = 259 partitions (tiny overhead; static partition rebuilds ONLY touch dirty bitmask cells!)
```

- **Shared, Physics-Agnostic `WorldStreamingModule` (`src/core/streaming/WorldStreaming.hpp`):**
  - Components:
    - `Component::StreamingFocus { float velocityLookaheadSec{0.75f}; float priorityWeight{1.0f}; }` (attach to Camera, Player, or Teleport Pre-warm Anchor; supports multiple simultaneous foci!).
    - `Component::SpatialCell { glm::ivec2 coord; glm::vec3 boundsMin, boundsMax; uint32_t ptlasPartition; CellState renderState; CellState physicsState; }`
    - `Component::StreamingBounds { glm::vec3 localMin, localMax; }` / `Component::CellMember { glm::ivec2 coord; }`
    - `Component::CellHlodProxy { glm::ivec2 coord; flecs::entity hlodMeshEntity; }` (automatically shown when cell is in `HlodOnly` ring, atomically hidden the exact frame the cell's full meshes finish uploading — zero gap, zero overlap!).
  - **Independent Ring Radii & Hysteresis (per Subsystem!):**
    - `HlodRadius` (e.g., `600 m` load / `680 m` unload)
    - `RenderPrefetchRadius` (e.g., `320 m` — starts async CPU Assimp/DAG + DMA upload)
    - `RenderActiveRadius` (e.g., `240 m` load / `280 m` unload — spawns/activates cell meshes & skeletons)
    - `PhysicsPreloadRadius` (e.g., `180 m` — kicks off async Jolt `HeightField`/`MeshShape` baking on `StreamingJobPool`)
    - `PhysicsActiveRadius` (e.g., `140 m` load / `175 m` unload — activates terrain/static colliders & thaws bodies/islands)
  - **Velocity Lookahead & Frame Budgets:**
    - Predicts focus position `p_pred = pos + clamp(vel * lookaheadSec, maxLookaheadDist)` so fast flying cameras or vehicles pre-warm cells ahead of arrival.
    - Hard per-frame budgets (`maxCellSpawnsPerFrame`, `maxCellUnloadsPerFrame`, `maxEcsStreamOpsPerFrame`, `maxGpuUploadBytesPerFrame`) prevent frame-time spikes even during instant teleports!

### 4.3 Tier 3 — Micro On-the-Fly Instance & Visibility Streaming (Zero-Hitch High Throughput)
Directly addresses **visible mesh/skeleton count** and **create/destroy/stream speed without dropping framerate**:

1. **Warm-Slot Visibility Toggling (`Component::MeshHidden` & `Component::StreamVisibility`):**
   - **Backward-Compatible Default:** Every entity with `Component::Mesh` or `Component::SkeletonMesh` is visible by default (100% compatibility with existing examples).
   - **Instant O(1) Hide/Show:** Adding/removing `Component::MeshHidden` (or mutating `Component::StreamVisibility{ bool visible; uint8_t maskOverride; }` for zero-archetype-churn bulk toggling of 10,000+ entities!) emits a compact **8-byte** `EcsRequest::SetMeshVisibility { flecs::entity_t entity; uint8_t visible; uint8_t maskOverride; }` — **NOT** a full 224-byte `CreateMesh` or `DestroyMesh`!
   - **GPU Path:**
     - `MeshPackage::setMeshVisibility(entity, visible)` flips bit `MESH_FLAG_HIDDEN` (`1u << 6`) on `meshes_[id].flags`, marks **only** that mesh's `ptlasPartition` bit in `dirtyStaticPartitions_[4]`, and uploads a single 224 B scatter entry (or dedicated 8 B bitset update in `uMeshVisibleBits[]`!).
     - Even faster: Maintain a compact **`uMeshVisibleBits[]` SSBO (1 bit per mesh = 16 KB for 131,072 meshes!)** uploaded via `vkCmdUpdateBuffer` / staging DMA!
       - `ptlas_build_instances.comp` checks `(uMeshVisibleBits[idx >> 5] & (1u << (idx & 31))) == 0u` → emits `makeEmptyWrite(idx, partIdx)` in that single partition!
       - `skeleton_lod_cut.comp` and `DeformPackage` check the same bit → **0.00 ms** skinning/deform/CLAS cost while hidden!
       - **Throughput:** Toggling **50,000 meshes/skeletons** takes **< 0.05 ms CPU + < 0.05 ms GPU** with **zero** VMA allocations, **zero** map erasures, and **zero** material re-uploads!
2. **Per-Partition PTLAS Dirty Tracking (64×–256× Faster Static Spawn/Destroy):**
   - Fix current `RenderScene.cpp:129` (`markPtlasDirty(true)` which rebuilds ALL 64 static partitions when 1 mesh is destroyed!).
   - Replace `bool staticPtlasDirty` with a **256-bit `std::array<uint64_t, 4> dirtyStaticPartitions_[MAX_FRAMES_IN_FLIGHT]`** bitmask!
   - Pass the `uvec4 dirtyPartitionMask[2]` (256 bits = 32 B UBO/push data) into `ptlas_build_instances.comp`:
     - Static threads check `if (!isPartitionDirty(partIdx)) return;` — **only instances belonging to dirty spatial partitions emit `VkPtlasWriteInstance` writes**, and `VK_NV_partitioned_acceleration_structure` preserves every clean spatial partition untouched in hardware!
   - **Result:** Spawning or destroying 1,000 static meshes inside Cell `(3, -2)` rebuilds **only partition `hash(3, -2)`** (`~0.04 ms`), leaving 255 other partitions (50,000+ visible meshes) completely untouched!
3. **Frame-Budgeted ECS Streaming Spawner/Despawner (`StreamingBatchQueue`):**
   - Bulk entity spawns/destroys pushed into `StreamingBatchQueue` drain across frames within a configurable CPU budget (e.g., `<= 1.0 ms/frame` or `<= 512` creates/destroys per tick), guaranteeing flat 60–144 FPS frametimes even when spawning 20,000 entities on the fly.

### 4.4 Tier 4 — Sub-Instance Cluster-DAG Continuous LOD & Staggered Skeletons (Integrated)
Builds directly on `LynnEngine`'s existing `SkeletonClasStrategy.md` implementation, enhanced with:
- **Scaled Capacities (`RenderSceneConfig::OpenWorldPreset()`):**
  - `maxMeshes = 131072u` (up from 65K), `maxTransforms = 131072u`, `maxSkeletons = 4096u` (up from 2K), `kMaxDynClustersPerFrame = 32768u`, `kMaxDynBlasPerFrame = 16384u`, `PTLAS_SPATIAL_PARTITIONS = 256u`.
- **Residency-Aware DAG Cut:** `clas_cut_static.comp` and `skeleton_lod_cut.comp` integrate seamlessly with Tier 5's `uClusterPageResident[]` bitmask (Section 4.5).

### 4.5 Tier 5 — GPU-Feedback Watertight CLAS Page Streaming & Dual-Tier Texture Mip Paging

#### A. Watertight CLAS Cluster Page Streaming (`ClasStreamingPool`)
Every Cluster-DAG asset with `clusterCount > 8` is automatically partitioned during off-thread `ClusterDagBuilder` execution into:
- **Page 0 (`Resident Root Tail`):** The coarsest `1..2` DAG levels (`<= 8` clusters). Uploaded immediately on asset registration and **pinned** (`pinCount > 0`) for the lifetime of the asset. Guarantees every spawned mesh is immediately ray-traceable on Frame 0 with zero pop-in holes!
- **Pages `1 .. P-1` (`Streamable Fine Pages`):** Remaining DAG clusters grouped by spatial/LOD locality (target `32–64` clusters per page, ~128–512 KB per page) stored in CPU `StreamingAssetStore` (memory-mapped or compressed RAM store).

**Zero-Crack Watertight Clamping Rule in GLSL (`clas_cut_static.comp` & `skeleton_lod_cut.comp`):**
Because `ClusterDagNodeGpu::flags` has 28 unused upper bits, we pack `pageId` (20 bits → up to 1,048,576 cluster pages!) directly into `ClusterDagNodeGpu` (**zero struct size growth**, stays `80 B`!):
```glsl
// Each cluster C knows its own pageId AND its parent group's pageId (or parent always <= own level,
// and parent page is guaranteed resident whenever child page is resident — strict Top-Down Residency Invariant!).
bool ownResident    = isPageResident(c.pageId);
bool parentResident = isPageResident(c.parentPageId);

// Desired watertight cut test:
bool wantOwn        = (ownErrPx <= errorThreshPx);
bool wantChildren   = (parentErrPx > errorThreshPx); // i.e., parent alone is too coarse

// Residency-clamped watertight cut (100% crack-free!):
// 1. If our page is NOT resident, we cannot be emitted; record GPU feedback request if our parent IS wanted!
if (!ownResident) {
    if (parentResident && wantChildren) {
        recordPageFeedback(c.pageId, priorityFromError(parentErrPx));
    }
    return false;
}
// 2. If our page IS resident, check if our children's pages are resident (bit per cluster group in uChildPagesResident[]):
//    - Normally emit C when (ownErrPx <= thresh && parentErrPx > thresh).
//    - If C's children are NOT yet resident, clamp C to stay active (treat ownErrPx as 0!) and request child pages!
bool childrenResident = areChildrenPagesResident(c);
bool activeInCut = (parentErrPx > errorThreshPx) && (wantOwn || !childrenResident);
if (activeInCut && !wantOwn && !childrenResident) {
    requestChildPagesFeedback(c, priorityFromError(ownErrPx));
}
```
> **Why this is mathematically crack-free:** Enforcing the **Top-Down Residency Invariant** (*a child page is only marked resident after its parent page is resident, and a parent page is only evicted after all its child pages are evicted*) guarantees that at every boundary between a fine resident group and a coarse non-resident group, the clamped ancestor shares the exact locked boundary vertices with its neighbors!

**Fixed VRAM CLAS Pool + `MOVE_OBJECTS_NV` Defragmentation:**
- `ClasStreamingPool` allocates a fixed-budget VMA device-local buffer (e.g., `256–512 MB` configurable, auto-clamped via `VK_EXT_memory_budget`) managed by a fast slab/free-list allocator.
- **Page-In Pipeline (100% Async, Zero Main-Thread Stall):**
  1. Active Render Thread reads back previous frame's **GPU Feedback Buffer** (tiny 64 KB ring of `(pageId, maxPriority)` pairs, read after `frameTimelineSem_` signals — zero stall!).
  2. Background Worker sorts requested pages by priority, checks VRAM budget, and if needed **evicts LRU leaf pages** (marking `uClusterPageResident[page] = 0` first, waiting `MAX_FRAMES_IN_FLIGHT` frames via `DeferredDeletionQueue`, then freeing slab ranges).
  3. Background Worker uploads page vertex/index slices on **`vkTransferQueue`**, builds Triangle-CLAS/Templates on **`vkAsyncComputeQueue`** (`BUILD_TRIANGLE_CLUSTER_NV` / `BUILD_TRIANGLE_CLUSTER_TEMPLATE_NV`), patches `clasAddrBuffer_`, and sets `uClusterPageResident[page] = 1` once `computeTimelineSem_` retires!
- **Live Compaction (`VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_MOVE_OBJECTS_NV`):**
  - When free-space fragmentation exceeds 25% (or during idle frames), `vkAsyncComputeQueue` issues a budgeted batch (`<= 4 MB/frame`) of `MOVE_OBJECTS_NV` moves to slide live CLAS blocks tightly together, atomically updating `clasAddrBuffer_` for the next frame and reclaiming contiguous VRAM slabs with zero rebuild cost!

#### B. Dual-Tier Texture Mip Streaming (`TextureStreamingPool`)
- Every registered texture (file-backed or `ProcTex`-generated) splits cleanly into:
  1. **Base Mip Tail (≤ 64×64, ~5.5 KB RGBA8):** Uploaded immediately via **`VK_EXT_host_image_copy`** (or `vkTransferQueue`), bound into the bindless `uTextures[texId]` slot immediately on registration → **zero pink/missing textures ever!**
  2. **High-Res Full Mip Chain (up to 4K):** Kept in CPU/disk cache; promoted asynchronously on `vkTransferQueue` when `TextureMipFeedback` (written lazily by `.rchit` ray-cone LODs on a sparse 1-in-64 pixel hash!) or Spatial Cell proximity demands higher resolution, and atomically swapped into `uTextures[texId]` via `VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT` (old image retired through `DeferredDeletionQueue`).
  3. When `VK_EXT_memory_budget` usage approaches the configured texture budget, LRU cold high-res textures seamlessly demote back to their 64×64 mip tail (`~98%` VRAM freed per demoted 2K texture!).

---

## 5. Exact GPU Struct & ABI Contracts (Minimal Footprint)

All structs remain `scalar`-aligned and `static_assert`-verified in C++ and GLSL:

| Struct | Current Size | Upgraded Size | Exact Changes |
| :--- | :---: | :---: | :--- |
| **`Core::Mesh`** | `208 B` | **`208 B` (0 B growth!)** | Uses `_pad0` → `uint32_t spatialCellHash` (or `streamGroupId`); `_pad1` → `uint32_t streamFlags` (`MESH_FLAG_HIDDEN = 1<<6`, `MESH_FLAG_HLOD = 1<<7`). `ptlasPartition` range expands to `[0..258]`. |
| **`Core::ClusterDagNodeGpu`** | `80 B` | **`80 B` (0 B growth!)** | Packs `pageId` (20 bits) + `parentPageIndexOffset` into upper bits of `flags` (`bits[4..31]`). |
| **`Core::ClusterPageFeedbackGpu`** | *New* | **`8 B`** | `{ uint32_t pageId; uint32_t priorityFixed16; }` — atomic max into 4,096-slot hash table (32 KB per frame-in-flight). |
| **`Core::PtlasDirtyMaskUbo`** | *New* | **`32 B`** | `uint64_t dirtyStaticPartitions[4]` (256-bit mask of spatial static partitions needing update this frame). |
| **`Core::MeshVisibleBits`** | *New* | **`16 KB` (`131,072` meshes)** | Dense 1-bit-per-mesh visibility bitset (`uint32_t bits[maxMeshes / 32]`) enabling O(1) 50,000+ mesh/skeleton toggles per frame. |

---

## 6. Phased Implementation Plan (`StreamingStrategy`)

| Phase | Milestone | Key Files & Deliverables | Exit Criteria |
| :--- | :--- | :--- | :--- |
| **Phase S1** | **Multi-Queue Vulkan + Streaming Extensions** | `PhysicalDevice.cpp`, `Device.cpp`, `Queue.hpp/.cpp`, `Command.hpp`, `Allocator.hpp/.cpp` — dedicated `vkTransferQueue` & `vkAsyncComputeQueue`, Timeline Semaphores, `VK_EXT_memory_budget`/`priority`, `VK_KHR_pipeline_library`, `VK_EXT_host_image_copy`. | All existing 9 examples + `rt_soak_test.exe` pass with **0 Validation/SyncVal errors**. |
| **Phase S2** | **Extensible `WorldSlot` Runtime + 3D RT Loading Screen (Tier 1)** | `WorldSlot.hpp`, `TransitionState.hpp`, `LevelTransition.hpp`, `LevelScope.hpp`, `LoadingProgress.hpp`, `StreamingJobPool.hpp`, `PostProcessPackage` (`IPostToneMapOverlayPass` hook), `Renderer.cpp`, `App.hpp/.cpp` — 4 main threads by default, extensible to N worlds, off-thread `ClusterDagBuilder` + Assimp + `stbi`. | Ping-pong 3D RT Level 1 ↔ Loading World ↔ Level 2 transitions with **0 frame drops**, **0 SyncVal errors**, **0 VMA leaks**. |
| **Phase S3** | **Spatial PTLAS Partitions (256 cells) + Warm-Slot `MeshHidden` & Fast Batched Spawn/Destroy (Tier 3)** | `Constant.hpp`, `MeshInstance.hpp`, `MeshPackage.hpp`, `ClasPtlasPackage.hpp/.cpp`, `ptlas_build_instances.comp`, `skeleton_lod_cut.comp`, `component/StreamVisibility.hpp`, `StreamingBatchQueue.hpp`. | Per-partition PTLAS dirty bitmask verified; **10,000+ `MeshHidden` toggles/frame < 0.2 ms**; **2,000+ mesh/skeleton creates/destroys per second** with flat frametime. |
| **Phase S4** | **Unified `WorldStreamingModule` & Spatial Cell + HLOD Streaming (Tier 2)** | `src/core/streaming/WorldStreaming.hpp`, `SpatialCell`, `StreamingFocus` (velocity lookahead), `CellHlodProxy`, independent Render & Physics radii, frame-budgeted cell scheduler. | Seamless open-world traversal across 64+ spatial cells with HLOD ↔ full-detail zero-gap handoff. |
| **Phase S5** | **GPU-Feedback CLAS Page Streaming (`MOVE_OBJECTS_NV`) + Dual-Tier Texture Mip Paging (Tier 5)** | `ClasStreamingPool.hpp/.cpp`, `TextureStreamingPool.hpp/.cpp`, `clas_cut_static.comp`, `skeleton_lod_cut.comp`, `lynn_rt_common.glsl` sparse ray-cone mip feedback, LRU evictor + `MOVE_OBJECTS_NV` compaction. | Hard VRAM cap enforced cleanly under stress (streaming 4× more geometry/texture data than VRAM budget with zero cracks, zero hitches, zero leaks). |
| **Phase S6** | **Interactive Showcase & Soak Benchmark (`streaming_showcase.exe`, `streaming_physics_soak.exe`)** | Interactive open-world multi-tier streaming showcase with live telemetry (visible static meshes, visible skeletons, active PTLAS partitions rebuilt/frame, CLAS pool residency %, texture mip residency %, 99th-percentile frame time) + automated CI soak/benchmark suite. | **10k–50k visible static meshes**, **250–1,000 unique-pose skeletons**, **20+ level switches**, **0 SyncVal errors**, **VMA alloc delta == 0**. |

---

## 7. Performance & Quality Verification Targets (RTX 2060 SUPER, 1080p)

| Metric | AAA Target | Measurement Method |
| :--- | :--- | :--- |
| **Visible Static Meshes (Simultaneous)** | **25,000 – 50,000+** across 256 spatial PTLAS partitions | `streaming_showcase` / `streaming_physics_soak` GPU `LodStats` |
| **Visible Unique-Pose Skeletons** | **250 – 1,000+** (LOD-driven pre-skinning + staggered `1/2/4` stride) | `streaming_showcase` / `streaming_physics_soak` |
| **Warm-Slot Visibility Toggling (`MeshHidden`)** | **≥ 10,000 toggles/frame** in **< 0.25 ms** GPU + CPU | `streaming_physics_soak` micro-benchmark |
| **On-the-Fly Spawn/Destroy Rate** | **≥ 2,000 meshes/sec** sustained with **99th-percentile frame spike < 2.0 ms** | `streaming_physics_soak` continuous streaming stress |
| **Level Switch Frame Pacing** | **Loading World maintains ≥ 60 FPS** while Game World unloads/reloads heavy Assimp + CLAS + Jolt assets | Frame-time histogram during 20 back-to-back transitions |
| **Validation & Memory Hygiene** | **0 Vulkan Validation / `VK_LAYER_VALIDATE_SYNC=1` errors**, **`VMA alloc delta == 0`** | Automated assertions in `streaming_physics_soak.exe` |
