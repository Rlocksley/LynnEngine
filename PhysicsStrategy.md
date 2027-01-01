# LynnEngine & General Engine — AAA JoltPhysics ↔ Flecs 4.1 Architecture & Unified Spatial Streaming Blueprint (`PhysicsStrategy.md`)

> **Status:** Approved Design Blueprint (Resolved via `/grill-me`)  
> **Scope:** Complete AAA port and architectural elevation of `LuEngine`'s JoltPhysics extension (`src/physics/`) into `LynnEngine` — designed as a **general, engine-agnostic, modular AAA JoltPhysics ↔ Flecs 4.1 integration** (usable identically in `LynnEngine`, `LuEngine`, or any Flecs 4.1 engine). Implements 100% of `LuEngine`'s current JoltPhysics feature set (custom hit layers, rigid bodies, shared shape cache, sensors, characters, constraints, spatial queries, and edge/corner-safe terrain streaming), upgrades it to **AAA production architecture** (modular `PhysicsCore` + pluggable Feature Modules, lock-free per-worker contact queues, async off-thread shape baking, unified-but-decoupled Spatial Cell Streaming covering heightfields + static `TriangleMesh` architecture + atomic constraint-island freeze/thaw, and pure ray-traced `MeshPipe::PhysicsDebug` proxies), and builds clean extension seams so every remaining JoltPhysics feature (Vehicles, Ragdolls, SoftBodies, Buoyancy/Water coupling, Networking `StateRecorder`) drops in with **zero edits to `PhysicsCore`**.

---

## 1. Confirmed Architectural Decisions & Audit of `LuEngine/src/physics/`

### 1.1 Elevating `LuEngine`'s Upgraded `src/physics/` to True AAA Architecture
`LuEngine`'s recent `src/physics/` refactor already solved many foundational issues (world-scoped `PhysicsWorldContext`, generic `PhysicsLayerRegistry`, O(1) `BodyEntityTable`, `PhysicsShapeCache`, dedicated `PhysicsSensor`, edge/corner `FrozenChunkRegistry`, `CharacterRigidBody` + `CharacterVirtual`, and `PhysicsConstraint`). However, auditing the live code revealed **7 concrete AAA gaps** that this architecture eliminates cleanly:

| # | Observed Limitation in `LuEngine/src/physics/` | Why It Limits AAA Scale / Extensibility | LynnEngine AAA Architecture Solution |
| :--- | :--- | :--- | :--- |
| **1** | **Monolithic 2,291-Line `PhysicsModule.hpp`** | RigidBodies, Sensors, Terrain Streaming, Characters, Constraints, Queries, and Step Loop are all hard-wired in one header. Adding Jolt Vehicles, Ragdolls, SoftBodies, or Buoyancy requires modifying core internals. | **Modular `PhysicsCoreModule` + Pluggable Feature Modules** (`RigidBody`, `Sensor`, `TerrainStreaming`, `Character`, `Constraint`, `Query`) wired via deterministic Flecs sub-phases and `IPhysicsSubstepHook` / `IBodyLifecycleHook` registries. |
| **2** | **`std::mutex` Contention in `CollisionQueue::push()`** (`Physics.hpp:45`) | Jolt runs narrowphase & contact callbacks in parallel across `JobSystemThreadPool` worker threads; every single contact acquires one global mutex! | **Lock-Free Per-Worker Thread-Local Contact Buffers** (`ThreadLocalContactArena`) merged once on the ECS thread in `PhysicsEvents` — **zero lock contention** during Jolt's parallel solver! |
| **3** | **Synchronous On-Thread Heavy Shape Baking** (`PhysicsShapes.hpp`) | Building Jolt `MeshShapeSettings` (complex static buildings/props), `HeightFieldShapeSettings` (`129×129+`), or `ConvexHullShapeSettings` stalls the ECS thread during open-world streaming. | **Async Off-Thread `PhysicsShapeBaker`** running on `StreamingJobPool` (or standalone worker thread) returning immutable `JPH::ShapeRefC` handles (`PhysicsShapeReady` handoff in `PhysicsSyncIn`) with **0 ms ECS hitch**. |
| **4** | **Heightfield-Only Streaming & Broken Constraint Islands** (`PhysicsTerrain.hpp` / `PhysicsModule.hpp`) | Only `TerrainChunk` heightfields stream; static `TriangleMesh` architecture chunks don't stream; freezing 1 body of a `Hinge`/`Fixed`/`Distance` constraint pair without freezing its partner tears or explodes the joint! | **Unified-but-Decoupled Spatial Cell Streaming** streaming **both** `TerrainChunk` heightfields AND static `TriangleMesh`/compound cells + **Atomic Constraint-Island Freeze/Thaw** (Union-Find / BFS over active constraints ensures coupled bodies freeze and thaw together!). |
| **5** | **Global Fallback Pointers (`SetActivePhysics`, `GetStreamingConfig`)** | Leftover static globals risk cross-world contamination in multi-world `WorldSlot` runtimes (e.g., Game + Loading + Cutscene + Headless Tests). | **100% Pure World-Scoped Singletons** on `flecs::world` — zero mutable process-global physics state (only reference-counted one-time `JPH::Factory` / `RegisterTypes` init). |
| **6** | **Raster `LINE_LIST` `PhysicsDebugModule`** | Depends on raster `VK_PRIMITIVE_TOPOLOGY_LINE_LIST` pipelines, which do not exist in RT-only `LynnEngine`. | **Pure Ray-Traced `PhysicsDebugModule`** using dedicated `MeshPipe::PhysicsDebug` (barycentric edge-wireframe + translucent X-ray `.rchit` shader, `MASK_PRIMARY`-only, `castShadows = false`) — zero raster passes, zero shadow/reflection pollution! |
| **7** | **No Extension Seams for Remaining Jolt Subsystems** | No `JPH::PhysicsStepListener` bridge, no `JPH::StateRecorder` snapshot hook, no `IBuoyancyVolumeProvider`, no decoupled `WorldStreaming` adapter. | First-class extension interfaces baked into `PhysicsCore` so `VehicleModule`, `RagdollModule`, `SoftBodyModule`, `BuoyancyModule` (`DeformPackage` water coupling!), and `NetPhysicsModule` plug straight in! |

---

## 2. Target Directory Layout & Engine-Agnostic Separation (`src/physics/`)

```text
src/physics/
├── CMakeLists.txt                       # Links Jolt::Jolt + flecs + glm; optional engine adapter target
├── PhysicsCore.hpp / .cpp               # Process-once JPH::Factory refcount, PhysicsRuntime, BodyEntityTable,
│                                        # Lock-free ThreadLocalContactArena, PhysicsPhases, IPhysicsSubstepHook
├── PhysicsLayers.hpp                    # Generic per-game PhysicsLayer, PhysicsLayerMask, PhysicsLayerRegistry
├── PhysicsComponents.hpp                # Core tags (PhysicsActive/Inactive/Frozen/Sleeping/AlwaysActive),
│                                        # PhysicsBody, PhysicsPose (prev/curr interpolation), SimulationConfig
├── PhysicsShapes.hpp / .cpp             # PhysicsShapeDesc, PhysicsShapeCache, AsyncShapeBaker (off-thread baking),
│                                        # Box/Sphere/Capsule/Cylinder/ConvexHull/TriangleMesh/Static&MutableCompound
├── PhysicsRigidBodyModule.hpp / .cpp    # RigidBodyDesc, Forces/Impulses/Velocity/Teleport, CCD, DOFs, Live Mutation
├── PhysicsSensorModule.hpp / .cpp       # PhysicsSensor, SensorFilter, SensorEnter/Exit, Overlapping, OverlapQuery
├── PhysicsConstraintModule.hpp / .cpp   # Fixed, Point, Hinge, Slider, Distance + ConstraintGraph (island queries!)
├── PhysicsCharacterModule.hpp / .cpp    # Shared CharacterInput/State, CharacterRigidBody (JPH::Character) +
│                                        # CharacterVirtual (inner body, C-vs-C, unified sensor bridging)
├── PhysicsStreamingModule.hpp / .cpp    # Unified-but-Decoupled Spatial Cell Streaming: TerrainChunk heightfields
│                                        # (holes, per-cell materials, runtime SetHeights) + Static Cell Colliders +
│                                        # Edge/Corner & Constraint-Island FrozenCellRegistry + WorldStreaming adapter
├── PhysicsQueryModule.hpp / .cpp        # PhysicsRay, PhysicsRayAllHits, PhysicsShapeCast, PhysicsPointQuery
├── PhysicsModule.hpp                    # Convenience umbrella module importing Core + all 6 standard feature modules
└── PhysicsDebugModule.hpp               # Pure Ray-Traced Debug Proxies (MeshPipe::PhysicsDebug .rchit shader)
```

> **Engine-Agnostic Portability Rule:**
> - **100% of `PhysicsCore` through `PhysicsQueryModule`** depend ONLY on **`Jolt::Jolt`**, **`flecs`**, **`glm`**, and a tiny **`PhysicsEngineAdapter.hpp`** trait header (`Component::Transform`, `Component::CpuMeshGeometry`, optional `StreamingJobPool`, optional `WorldStreamingModule`).
> - Only `PhysicsDebugModule.hpp` touches engine-specific rendering (`Lynn::Component::Mesh` + `MeshPipe::PhysicsDebug`).
> - Consequently, the exact same `src/physics/` library works drop-in in `LynnEngine`, `LuEngine`, or headless unit tests!

---

## 3. Core Architecture: Phases, Lock-Free Events & Extension Seams

### 3.1 Deterministic Flecs 4.1 Phase Pipeline (`PhysicsPhases`)
Every feature module (current AND future) schedules its systems into these exact phases registered by `PhysicsCoreModule`:

```mermaid
flowchart LR
    P0["PhysicsInit\n(Lazy LayerRegistry freeze\n+ JPH::PhysicsSystem::Init)"]
    P1["PhysicsSyncIn\n(Drain AsyncShapeBaker\n+ Batch Create/Update/Destroy\n+ Live Mutation)"]
    P2["PhysicsStream\n(SpatialCell / Focus eval\n+ Terrain & Static Cell load\n+ Edge/Corner/Island Freeze & Thaw)"]
    P3["PhysicsPreSubstep\n(Apply Forces/Impulses/Teleport\n+ Prepare Kinematic Sweeps\n+ CharacterInput + Future Vehicles)"]
    P4["PhysicsSubstep\n(Fixed-dt Loop 0..maxSubSteps:\nKinematic -> SubstepHooks ->\nJPH::PhysicsSystem::Update ->\nCharVirtual -> PostSubstepHooks)"]
    P5["PhysicsSyncOut\n(prev/curr Pose Interpolation\n-> Transform, Sleep tags,\nFuture Ragdoll/SoftBody pull)"]
    P6["PhysicsEvents\n(Merge Lock-Free Worker Arenas\n-> Touching / Overlapping /\nSensorEnter / SensorExit)"]
    P7["PhysicsQueries\n(RayCast / RayAll / ShapeCast /\nPointQuery / OverlapQuery)"]
    P8["OnUpdate\n(Gameplay / AI / Anim / Camera)"]
    P9["EcsWorldTransform3D\n(Transform -> GPU Render)"]
    P10["PhysicsCleanup\n(PostFrame: Clear 1-frame\nSensorEnter/Exit & Hit tags)"]

    P0 --> P1 --> P2 --> P3 --> P4 --> P5 --> P6 --> P7 --> P8 --> P9 --> P10
```

- **Synchronous-Phase Parallel Jolt Execution:** Inside `PhysicsSubstep`, `JPH::PhysicsSystem::Update(fixedDt, collisionSteps, tempAllocator, jobSystem)` fans out broadphase, narrowphase, contact constraints, and island solving across Jolt's `JobSystemThreadPool` worker threads. Because it completes cleanly before `PhysicsSyncOut`, gameplay systems enjoy **0-frame input latency**, deterministic ordering, and zero ECS data races!
- **Optional Future Async-Overlap Seam:** Because `PhysicsSyncIn`/`PhysicsPreSubstep` write purely into Jolt state and `PhysicsSyncOut` reads purely from Jolt state, flipping to overlapped async stepping later only requires splitting `PhysicsSubstep` into `PhysicsStepKick` + `PhysicsStepJoin` with zero changes to any feature module!

### 3.2 First-Class Extension Seams for Future Jolt Subsystems
`PhysicsRuntime` exposes clean, zero-overhead hooks so **every remaining JoltPhysics capability** integrates cleanly without touching `PhysicsCore`:

```cpp
// src/physics/PhysicsCore.hpp
namespace Lynn::Physics {

    // 1. Fixed-Timestep Substep Hooks (executed inside the exact fixed-dt substep loop!)
    //    Used now by: CharacterVirtual::ExtendedUpdate, CharacterRigidBody::PostSimulation, Kinematic Sweep
    //    Ready for:   JPH::VehicleConstraint (Wheeled/Tracked/Motorcycle), Buoyancy water impulses,
    //                 SoftBody vertex pinning, Custom aerofoil/thruster controllers!
    struct IPhysicsSubstepHook {
        virtual ~IPhysicsSubstepHook() = default;
        virtual int32_t priority() const { return 0; }
        virtual void onPreSubstep(flecs::world& world, PhysicsRuntime& rt, float fixedDt, uint32_t stepIdx) {}
        virtual void onPostSubstep(flecs::world& world, PhysicsRuntime& rt, float fixedDt, uint32_t stepIdx) {}
    };

    // 2. Native JPH::PhysicsStepListener Bridge
    //    Allows Jolt-native step listeners (VehicleConstraint, Ragdoll drives, custom force fields)
    //    to register cleanly with world-scoped automatic cleanup on world teardown.

    // 3. Body Lifecycle & Streaming Hooks
    //    Notifies feature modules whenever a BodyID is created, frozen by streaming, thawed, or destroyed
    //    (e.g., ConstraintModule tracks island topology; RagdollModule freezes whole multi-body skeletons!).
    struct IBodyLifecycleHook {
        virtual ~IBodyLifecycleHook() = default;
        virtual void onBodyCreated(flecs::entity_t entity, ::JPH::BodyID id) {}
        virtual void onBodyFrozen(flecs::entity_t entity, ::JPH::BodyID id) {}
        virtual void onBodyThawed(flecs::entity_t entity, ::JPH::BodyID id) {}
        virtual void onBodyDestroyed(flecs::entity_t entity, ::JPH::BodyID id) {}
    };

    // 4. Deterministic Snapshot / Rollback Seam (wraps JPH::StateRecorderImpl)
    //    Enables savegames, replays, and networked client prediction/reconciliation without redesigning Core.
    struct PhysicsSnapshotIO {
        void save(const PhysicsRuntime& rt, std::vector<uint8_t>& outBytes) const;
        bool restore(PhysicsRuntime& rt, std::span<const uint8_t> inBytes);
    };
}
```

### 3.3 Lock-Free Per-Worker `ThreadLocalContactArena` (Zero Worker Contention)
Replaces LuEngine's mutex-locked `CollisionQueue::push`:
- `PhysicsRuntime` owns a fixed array of `kMaxWorkerSlots = 64` cache-line-aligned (`alignas(64)`) `WorkerEventBucket` vectors (`std::vector<CollisionEvent>`).
- Each Jolt worker thread acquires a lock-free slot index once via `thread_local uint32_t tlsSlot = nextSlot.fetch_add(1)` (modulo `kMaxWorkerSlots`, with atomic spin fallback only if > 64 distinct OS threads ever register).
- During `JPH::PhysicsSystem::Update`, `FlecsContactListener::OnContactAdded`/`OnContactRemoved` and `FlecsCharacterContactListener` append directly to their own thread's `WorkerEventBucket` with **zero mutex locks** and **zero false sharing**!
- In `PhysicsEvents` (after `PhysicsSystem::Update` finishes), the ECS thread linearly merges all non-empty buckets into a single reusable `mergedEvents_` buffer (zero per-frame heap allocations!) and dispatches `(Touching, other)`, `(Overlapping, other)`, `(ContactInfo, other)`, `(SensorEnter, other)`, `(SensorExit, other)`, and `CharacterHitInfo`.
- Preserves LuEngine's exact **fast-projectile single-frame `Begin + End` guarantee**: even if a fast `LinearCast` CCD bullet enters and exits a thin sensor in one physics tick, both `SensorEnter` and `SensorExit` fire reliably!

---

## 4. Complete Feature Parity (100% of LuEngine Jolt Features, AAA-Refactored)

| Module | Components & Capabilities (1:1 LuEngine Parity + AAA Upgrades) |
| :--- | :--- |
| **`PhysicsLayers`** | Engine-owned BroadPhase buckets (`NonMoving`, `Moving`, `Sensor`); per-game `PhysicsLayer` handles + 64-bit `PhysicsLayerMask`; automatic symmetric pair table + auto-derived `ObjectVsBroadPhaseLayerFilter`; lazy finalization on first `PhysicsInit` tick (so game modules imported after `PhysicsModule` still register layers cleanly). |
| **`PhysicsShapes` + `AsyncShapeBaker`** | `Box`, `Sphere`, `Capsule`, `Cylinder`, `ConvexHull` (from `CpuMeshGeometry` or point cloud), `TriangleMesh` (from `CpuMeshGeometry`, Right-Handed CCW winding preserved natively for `LynnEngine` — note: `LynnEngine` is already Right-Handed Y-Up CCW, unlike `LuEngine`'s CW winding flip!), `StaticCompound`, `MutableCompound`, `localOffset`/`localRotation` (`RotatedTranslatedShape`), `centerOfMassOffset` (`OffsetCenterOfMassShape`), shared `PhysicsShapeCache`, plus **off-thread `AsyncShapeBaker`** for heavy `TriangleMesh`/`HeightField`/`ConvexHull` shapes. |
| **`PhysicsRigidBodyModule`** | `RigidBodyDesc` (`Static`/`Kinematic`/`Dynamic`, `Discrete`/`LinearCast` CCD, `allowedDOFs`, `gravityFactor`, damping, max velocities, sleep control, physics material), batched `AddBodiesPrepare/Finalize` & `RemoveBodies`/`DestroyBodies`, deferred single `OptimizeBroadPhase()`, runtime mutation (`PhysicsConfigDirty` → in-place `SetShape`/`SetFriction`/`SetObjectLayer`), `PhysicsForce`, `PhysicsImpulse`, `PhysicsVelocity`, `PhysicsTeleport`, `KinematicMoveMode::Sweep`/`Teleport`, `PhysicsSleeping`/`PhysicsWake`/`PhysicsSleep`, and `PhysicsPose` smooth render-frame interpolation. |
| **`PhysicsSensorModule`** | Dedicated `PhysicsSensor` (`Static`/`Kinematic`/`Dynamic`), `mCollideKinematicVsNonDynamic = true` solving static-sensor-vs-kinematic blind spot, `SensorFilter` (layer mask + motion flags + optional ECS `requiredTag`, coarse validation in `OnContactValidate` on worker threads), dual persistent `(Overlapping, other)` + 1-frame `(SensorEnter/Exit, other)` events, unified CharacterVirtual sensor bridging, `SensorFreezePolicy` (`EmitExitOnFreeze` vs `SuspendSilently`), and one-shot `PhysicsOverlapQuery` / `PhysicsOverlapResult`. |
| **`PhysicsCharacterModule`** | Unified `CharacterInput` + `CharacterState` contract backing **both** `CharacterRigidBody` (`JPH::Character`) and `CharacterVirtual` (`JPH::CharacterVirtual` with `mInnerBodyShape`, character-vs-character collision via `JPH::CharacterVsCharacterCollisionSimple`, moving-platform carry, slope/step/stair handling, and sensor bridging) — stepped cleanly inside `PhysicsSubstep` via `IPhysicsSubstepHook`! |
| **`PhysicsConstraintModule`** | `PhysicsConstraint` supporting `Fixed`, `Point`, `Hinge` (limits + motor), `Slider` (limits + motor), and `Distance` (frequency/damping spring/rope), optional breakable force/torque threshold, dirty-tag creation + leak-free `on_remove`, AND live adjacency tracking in **`ConstraintGraph`** for atomic streaming island freeze/thaw! |
| **`PhysicsQueryModule`** | Filtered `PhysicsRay` (`layerMask`, `ignoreEntity`, `ignoreSensors`, `hitBackFaces`), `PhysicsRayAllHits`, `PhysicsShapeCast` (`Sphere`/`Box`/`Capsule` sweep), `PhysicsPointQuery`, and `PhysicsOverlapQuery` — with optional **batch-parallel query execution** via Jolt's `JobSystemThreadPool` when > 32 queries are queued in one frame! |

---

## 5. AAA Unified-but-Decoupled Spatial Physics Streaming (`PhysicsStreamingModule`)

Elevates LuEngine's heightfield streaming to true AAA open-world quality while maintaining **100% standalone usability** (works with OR without `WorldStreamingModule`):

### 5.1 Dual Operating Modes
1. **Unified Mode (when `WorldStreamingModule` is imported):**
   - Subscribes to `WorldStreamingModule`'s `SpatialCell` transitions (`PhysicsPreload` → async bake `HeightFieldShape` & static cell `MeshShape`s on `StreamingJobPool`; `PhysicsActive` → batch-add cell colliders + thaw eligible frozen bodies/islands; `PhysicsInactive` → freeze overlapping bodies/islands + batch-remove cell colliders).
   - Automatically benefits from **velocity lookahead**, multi-focus tracking, and independent **Render Radius (e.g., 240–600 m)** vs **Physics Radius (e.g., 140–180 m)**!
2. **Standalone Mode (without `WorldStreamingModule`):**
   - Uses `Component::PhysicsFocus` + `Component::PhysicsStreamingConfig` (exact 1:1 parity with `LuEngine`!) with hysteresis (`activateRadius < deactivateRadius`) and per-frame activation/deactivation budgets.

### 5.2 Streaming BOTH Terrain Heightfields AND Static Architecture Cells
- **`Component::TerrainChunk`:** Full LuEngine parity — `sampleCount` / `blockSize` validation, `bitsPerSample` (up to 16), `activeEdgeCosThresholdAngle` (`cos(5°)`), `validateSeamWith(neighbor)`, collision holes (`cNoCollisionValue`), per-cell `TerrainMaterialDef` (`Grass`/`Mud`/`Ice`/`Rock` friction/restitution/surfaceId combine hooks), and runtime in-place deformation via `Component::TerrainChunkDirtyRegion` (`JPH::HeightFieldShape::SetHeights` + wake overlapping bodies).
- **`Component::PhysicsStaticCell` (New AAA Capability):** Any static `TriangleMesh` / `Compound` architecture collider (buildings, bridges, dungeons, cliffs) tagged with `PhysicsCellMember{ coord }` streams in and out alongside its cell — baked off-thread via `AsyncShapeBaker` and batch-added/removed with the cell's `TerrainChunk`!

### 5.3 Edge-, Corner- & Constraint-Island-Safe Freeze/Thaw (`FrozenCellRegistry`)

```text
          Cell (0, 0) [ACTIVE]   │   Cell (1, 0) [INACTIVE]
        ─────────────────────────┼─────────────────────────
                                 │
              ┌──────┐  Hinge    │   ┌──────┐
              │Body A├───────────┼───┤Body B│   <-- Constraint Island spanning border!
              └──────┘           │   └──────┘       Both A & B freeze atomically when (1,0)
                                 │                  deactivates; both thaw together ONLY when
                    ┌────────────┼───┐              BOTH (0,0) and (1,0) are active!
                    │ 4-Corner   │   │
        ────────────┼────────────┼───┼─────────────────────
                    │ Body/Sensor│   │
                    └────────────┼───┘
          Cell (0, 1) [ACTIVE]   │   Cell (1, 1) [ACTIVE]
```

- **Exact Outward-Padded Footprint (`seamPadding = 0.05f`):** Captures 1-cell interior, 2-cell edge, and 4-cell corner bodies & streamable static/dynamic sensors with zero seam blind spots.
- **Atomic Constraint-Island Expansion (New AAA Upgrade):**
  - When entity `E` is marked for freeze, `ConstraintGraph::collectConnectedIsland(E)` traverses all active `PhysicsConstraint` edges to gather the entire coupled island `{E, E_2, ..., E_k}` (excluding `Static` / `PhysicsAlwaysActive` anchors).
  - The island's **Union `ChunkFootprint`** (`min(x0), min(z0), max(x1), max(z1)`) is registered for every member of the island in `FrozenCellRegistry`:
    - Every body in the island is batch-removed together (`RemoveBodies`), preserving exact linear & angular velocities, and constraints referencing the island are cleanly disabled (`Constraint::SetEnabled(false)`) while frozen — **zero exploding joints or phantom tension on thaw**!
    - The entire island thaws atomically ONLY when every required cell in the Union `ChunkFootprint` is `PhysicsActive` (honoring `WorldBoundaryPolicy::RequireAllChunks` vs `IgnoreOutsideWorldBounds`)!
- **Spawn-on-Inactive-Cell Guard & Frozen-Teleport Reconciliation:** Preserved and extended across both terrain chunks and static architecture cells.
- **Level-Transition Safety (`Physics::pruneDeadState(world)`):** Preserves persistent entities/bodies across Tier 1 level switches while pruning dead `flecs::entity_t` entries from `FrozenCellRegistry`, `ConstraintGraph`, and contact arenas, then running a single `OptimizeBroadPhase()`.

---

## 6. Pure Ray-Traced Physics & Streaming Debug Visualization (`PhysicsDebugModule`)

Because `LynnEngine` is strictly 100% Hardware Ray Tracing (no raster line-list pipelines), `PhysicsDebugModule` renders debug colliders and streaming bounds as **first-class ray-traced proxies** using a dedicated **`MeshPipe::PhysicsDebug`**:

- **Dedicated Shader (`shader/physics_debug.rchit` + `shader/physics_debug.rahit`):**
  - Computes exact screen-space-consistent **barycentric wireframe edges** (`bary = vec3(1 - attr.x - attr.y, attr.x, attr.y)`) inside `.rchit` / `.rahit`:
    - Along triangle edges: emits bright, crisp color-coded wireframe lines (**Blue** = Static, **Green** = Awake Dynamic, **Dark Green** = Sleeping, **Cyan** = Frozen by Streaming, **Yellow** = Kinematic, **Magenta** = Sensor, **Orange** = Character, **Emerald/Gray** = Active/Inactive Terrain & Spatial Cell bounds).
    - Inside triangle interiors: uses `.rahit` (`ignoreIntersectionEXT`) for pure open wireframe cages OR subtle 12% X-ray translucent fill — zero solid occlusion of the real scene underneath!
- **Zero Lighting/Reflection Contamination:**
  - Every debug proxy spawns with `Component::Mesh{ .castShadows = false, .visibilityMask = Core::MASK_PRIMARY }` so debug cages NEVER cast shadows, NEVER appear in mirror/water reflections, and NEVER distort indirect bounces!
  - Uses `Component::MeshHidden` (Tier 3 warm-slot toggle!) so pressing a hotkey (`[F3]`) toggles 10,000+ physics & streaming debug proxies on/off in **< 0.1 ms** with zero entity destruction!
- **`Component::CpuMeshGeometry` Support (`src/core/component/CpuMeshGeometry.hpp`):**
  - Added to `LynnEngine` (matching `LuEngine` 1:1) so `Assets::registerMesh(..., keepCpuCopy = true)` and `Assets::loadModel(..., keepCpuCopy = true)` automatically retain lightweight CPU vertex/index buffers for `ShapeKind::TriangleMesh`, `ShapeKind::ConvexHull`, and debug proxies!

---

## 7. Phased Implementation Plan (`PhysicsStrategy`)

| Phase | Milestone | Key Files & Deliverables | Exit Criteria |
| :--- | :--- | :--- | :--- |
| **Phase P1** | **CMake Jolt Integration + `PhysicsCore` + `PhysicsLayers` + Lock-Free Contact Arena** | `CMakeLists.txt` (`find_package(Jolt REQUIRED)`), `src/core/component/CpuMeshGeometry.hpp`, `src/physics/PhysicsCore.hpp/.cpp`, `PhysicsLayers.hpp`, `PhysicsComponents.hpp` — world-scoped `PhysicsRuntime`, Flecs phases, `BodyEntityTable`, `ThreadLocalContactArena`, `IPhysicsSubstepHook`, `IBodyLifecycleHook`, `PhysicsSnapshotIO`. | Custom per-game layers, 100% world-scoped isolation across `WorldSlot`s, zero-mutex contact capture verified. |
| **Phase P2** | **Shapes, `AsyncShapeBaker` & `PhysicsRigidBodyModule`** | `PhysicsShapes.hpp/.cpp`, `PhysicsRigidBodyModule.hpp/.cpp` — all 7 shape kinds, `PhysicsShapeCache`, off-thread baking on `StreamingJobPool`, batched `AddBodies`/`RemoveBodies`, CCD, DOFs, forces/impulses/velocity/teleport, live mutation, fixed-dt + `PhysicsPose` interpolation. | 2,000+ dynamic bodies + static `TriangleMesh` arena running smoothly with interpolation toggle & zero ECS hitches on shape bake. |
| **Phase P3** | **`PhysicsSensorModule`, `PhysicsConstraintModule` & `PhysicsQueryModule`** | `PhysicsSensorModule.hpp/.cpp`, `PhysicsConstraintModule.hpp/.cpp` (with `ConstraintGraph`), `PhysicsQueryModule.hpp/.cpp` — dedicated sensors with static-vs-kinematic fix, `SensorEnter`/`Exit`/`Overlapping`, fast-projectile single-frame trigger, all 5 joints, filtered Ray/AllHits/ShapeCast/Point/Overlap queries. | All sensor, constraint, and spatial query scenarios verified with 0 dangling pairs on bulk destroy. |
| **Phase P4** | **`PhysicsCharacterModule`** | `PhysicsCharacterModule.hpp/.cpp` — shared `CharacterInput`/`CharacterState`, `CharacterRigidBody` (`JPH::Character`) + `CharacterVirtual` (`mInnerBodyShape`, C-vs-C, sensor bridging) plugged in via `IPhysicsSubstepHook`. | Both character types walk slopes/stairs, ride kinematic platforms, collide with each other, and trigger sensors identically. |
| **Phase P5** | **AAA `PhysicsStreamingModule` (Unified + Standalone) & RT `PhysicsDebugModule`** | `PhysicsStreamingModule.hpp/.cpp`, `PhysicsDebugModule.hpp`, `shader/physics_debug.rchit/.rahit` — `TerrainChunk` (holes, per-cell materials, `SetHeights`), `PhysicsStaticCell`, edge/corner + **atomic constraint-island** `FrozenCellRegistry`, `WorldStreamingModule` adapter, and pure RT wireframe debug proxies. | Edge (2-cell), corner (4-cell), and border-spanning hinge/distance constraint islands freeze & thaw cleanly with exact velocity preservation; `[F3]` toggles RT debug proxies cleanly. |
| **Phase P6** | **Showcases & Combined Streaming+Physics Soak (`physics_showcase.exe`, `streaming_physics_soak.exe`)** | Interactive `physics_showcase.exe` (all shapes, CCD, sensors, both characters, joints, craters, 4×4 terrain + static building cell streaming, `[F3]` RT debug) + combined `streaming_physics_soak.exe` (20+ level switches + open-world mesh & physics streaming + `pruneDeadState`). | **0 Vulkan Validation/SyncVal errors**, **`VMA alloc delta == 0`**, **0 leaked Jolt bodies/constraints/relations**, flat 60+ FPS frametime. |
