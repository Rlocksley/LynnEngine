# LynnEngine — AAA Unified Hardware Ray-Tracing LOD Strategy (`LodStrategy.md`)

> **Status:** Design Blueprint (Approved Requirements via `/grill-me`)  
> **Scope:** Full Unified Ray-Tracing LOD Architecture — GPU-driven Geometry/BLAS LOD (`LOD0`–`LOD3`), Omnidirectional Screen-Space & Ray-Type Culling, True Ray-Cone Texture & Shading LOD (zero `RayPayload` ABI growth), Zero-Dependency C++20 QEM Mesh Simplifier + Analytic Procedural LOD Builders, Live Debug Heatmaps & Async GPU Telemetry Counters, `lod_showcase.exe`, `lynn_demo.exe` integration, and `rt_soak_test.exe` zero-leak verification.

---

## 1. Executive Summary & Design Goals

In hardware ray tracing (`VK_KHR_ray_tracing_pipeline` + `VK_KHR_ray_query`), Level of Detail serves fundamentally different goals than in traditional rasterization:

| Dimension | Rasterization LOD | LynnEngine AAA Hardware RT LOD |
|---|---|---|
| **Visibility / Culling** | View-frustum culling drops objects behind the camera | **360° Omnidirectional** screen-size culling ONLY (objects behind the camera must remain visible to mirror reflections & directional shadow rays!) |
| **Geometry / BLAS LOD** | Per-draw vertex shading cost (`O(N)`) | BVH traversal scales `O(log N)`, so Geometry LOD reduces **BLAS VRAM**, **L1/L2 vertex/index cache thrashing**, **BVH leaf over-intersection**, and **sub-pixel triangle aliasing** on dense meshes & large worlds |
| **BLAS ↔ Shader Sync** | Bound per draw call | **Strict GPU Invariant:** The exact `GeometryInfoId` selected for `VkAccelerationStructureInstanceKHR.accelerationStructureReference` MUST match the `VertexBufferRef` / `IndexBufferRef` read in `.rchit` / `.rahit` / `rayQueryEXT`! |
| **Texture Mip Selection** | Hardware `2x2` pixel quad `dFdx/dFdy` derivatives | **No hardware quads in RT!** Solved with **True Ray Cones** (Akenine-Möller, *Ray Tracing Gems* Ch. 20) packed into the existing 64-byte `RayPayload` |
| **Popping Prevention** | Screen-door dither or fade | **GPU Hysteresis Deadband** (`±12%` per-instance state) + **conservative mirror/shadow protection** |

### Confirmed Architectural Decisions
1. **Full Unified RT LOD Scope:** GPU-driven Geometry/BLAS LOD (`LOD0`–`LOD3`) + Omnidirectional Ray-Type Culling + True Ray-Cone Texture/Shading LOD + Live Visual Debug Heatmaps & GPU Telemetry.
2. **Asset-Level LOD Chains + Optional Per-Instance Override:** A named geometry asset (e.g., `"Mesh::HeroStatue"`, `"Model::Temple::SubMesh_0"`) owns its entire `LOD0`–`LOD3` BLAS chain automatically. Any spawned entity can optionally attach `Component::LodSettings` (`lodBias`, `minLod`, `maxLod`, `cullScreenRadius`, `shadowCullScale`, `disableLod`) without cluttering `Component::Mesh`.
3. **Screen-Space Projected Bounding-Sphere Metric + Hysteresis:** Scale- and FOV-invariant projected vertical screen fraction computed on GPU inside `tlas_build_instances.comp`, stabilized by a double-buffered per-instance hysteresis state SSBO, triggered whenever transforms/meshes change OR the camera translates/zooms past a small threshold.
4. **Omnidirectional Ray-Type Culling + Zero-Growth Ray Cones:** Never frustum-culls behind the camera; uses Vulkan 8-bit instance visibility masks (`Primary`, `Reflection`, `Shadow`) so distant clutter fades from reflections/primary rays before dropping shadows; upgrades `RayPayload` (still strictly `64 B`) to propagate true `(coneWidth, coneSpread)` across all bounces.
5. **Zero-Dependency Built-In C++20 QEM Simplifier + Analytic Procedural Builders:** Garland-Heckbert Quadric Error Metric edge-collapse simplifier preserving UV seams, normals, tangents, and boundaries (`src/shape/MeshSimplifier.hpp/.cpp`), paired with exact analytic parametric LOD builders in `src/shape/ProceduralShapes`.
6. **Live Debug Suite & Showcases:** Runtime `RayTracingConfig` controls (`lodBias`, `lodHysteresis`, `lodDebugMode`, `enableLod`), Geometry LOD Heatmap (`Green / Yellow / Orange / Red`), Ray-Cone Mip Heatmap, async zero-stall GPU atomic LOD counters (`LOD:[L0/L1/L2/L3 C:Culled]`), new `lod_showcase.exe`, upgraded `lynn_demo.exe`, and extended `rt_soak_test.exe`.

---

## 2. Core GPU Data Layouts & Strict ABI Contracts

All GPU structs use `scalar` block layout (`GL_EXT_scalar_block_layout`) with compile-time `static_assert` verification in C++ matching `shader/lynn_rt_common.glsl`, `shader/mesh_transfer.comp`, and `shader/tlas_build_instances.comp`.

### 2.1 `Core::GeometryInfo` (`64 B` → `96 B`, 16-byte aligned)
Each `LOD0` geometry descriptor directly embeds the IDs and screen-height diameter thresholds of its `LOD0`–`LOD3` chain. Child `LOD1`–`LOD3` entries are first-class `GeometryInfo` slots with their own compacted `BlasEntry`, vertex range, and index range.

```cpp
// src/core/GeometryPackage.hpp
constexpr uint32_t MAX_GEOMETRY_LODS = 4u;

struct GeometryInfo {
    glm::vec4 boundingSphere{0.0f};                 // offset  0 (16 B): xyz=local center, w=local radius
    uint64_t  vertexAddress{0u};                    // offset 16 ( 8 B): BDA -> Vertex[]
    uint64_t  indexAddress{0u};                     // offset 24 ( 8 B): BDA -> uint32_t[]
    uint64_t  blasAddress{0u};                      // offset 32 ( 8 B): VkDeviceAddress of compacted BLAS
    uint32_t  vertexCount{0u};                      // offset 40 ( 4 B)
    uint32_t  indexCount{0u};                       // offset 44 ( 4 B)
    uint32_t  flags{0u};                            // offset 48 ( 4 B)
    uint32_t  lodCount{1u};                         // offset 52 ( 4 B): 1..4 (1 = single-LOD mesh)
    uint32_t  lodGeometryIds[MAX_GEOMETRY_LODS]{    // offset 56 (16 B): [0]=self, [1..3]=LOD1..3 infoIds
        INVALID_INDEX, INVALID_INDEX, INVALID_INDEX, INVALID_INDEX
    };
    glm::vec4 lodThresholds{0.18f, 0.08f, 0.03f, 0.004f}; // offset 72 (16 B): x=0->1, y=1->2, z=2->3, w=cull
    uint32_t  lodLevel{0u};                         // offset 88 ( 4 B): 0..3 (tier index for debug heatmap)
    uint32_t  _pad0{0u};                            // offset 92 ( 4 B)
};
static_assert(sizeof(GeometryInfo) == 96);
```

- **Backward Compatibility:** Single-LOD calls (`registerMeshGeometry`) set `lodCount = 1`, `lodGeometryIds[0] = selfId`, `lodThresholds.w = 0.0f` (never auto-culled unless the entity explicitly sets `Component::LodSettings::cullScreenRadius > 0`), and `lodLevel = 0`. Zero behavioral change for existing examples!
- **Atomic Cleanup (Zero VMA Leaks):** `GeometryPackage` stores `std::vector<GeometryInfoId> childLodIds` in its `GeometryAlloc` record for the parent `GeometryEntity`. Calling `UnregisterMeshGeometry{entity}` automatically frees ALL `1..4` vertex ranges, index ranges, `GeometryInfo` slots, and `BlasEntry` allocations in `AccelerationStructurePackage` via `DeferredDeletionQueue`!

### 2.2 `Core::Mesh` (`176 B` → `192 B`) & `Core::MeshInstance` (`192 B` → `208 B`)
Appends 16 bytes of per-instance LOD override parameters populated from optional `Component::LodSettings` (defaults preserve asset thresholds cleanly):

```cpp
// src/core/instance/MeshInstance.hpp
constexpr uint32_t MESH_LOD_FLAG_DISABLE_LOD  = 1u << 0; // Pin strictly to LOD0 (or minLod)
constexpr uint32_t MESH_LOD_FLAG_NEVER_CULL   = 1u << 1; // Never distance-cull (hero architecture/mirrors)

struct Mesh {
    Material material{};                      // offset   0 (144 B)
    uint32_t transformId{0u};                 // offset 144 (  4 B)
    uint32_t pipelineId{0u};                  // offset 148 (  4 B)
    uint32_t geometryInfoId{0u};              // offset 152 (  4 B): Canonical LOD0 GeometryInfoId (immutable!)
    uint32_t valid{0u};                       // offset 156 (  4 B)
    uint32_t localTransformId{0u};            // offset 160 (  4 B)
    uint32_t flags{MESH_FLAG_CAST_SHADOW};    // offset 164 (  4 B)
    uint32_t visibilityMask{0xFFu};           // offset 168 (  4 B)
    uint32_t lodClampAndFlags{0x00000300u};   // offset 172 (  4 B): b0=minLod(0), b1=maxLod(3), b2=lodFlags
    float    lodBias{0.0f};                   // offset 176 (  4 B): log2-like scale bias (0=neutral, >0 sharper, <0 coarser)
    float    cullScreenRadius{-1.0f};         // offset 180 (  4 B): <0 inherit asset, 0 never cull, >0 override
    float    shadowCullScale{0.35f};          // offset 184 (  4 B): shadow rays persist down to 35% of primary cull size
    float    _lodPad{0.0f};                   // offset 188 (  4 B)
};
static_assert(sizeof(Mesh) == 192);
static_assert(sizeof(MeshInstance) == 208); // Mesh (192 B) + id (4 B) + _pad[3] (12 B)
```

### 2.3 Per-Frame GPU Runtime LOD Table (`MeshLodRuntime`, `8 B` / mesh) — Zero SyncVal Races!
To guarantee **100% lock-step agreement** between the BLAS written into `tlas_[frameIndex]` and the vertex/index buffers read by RT shaders — WITHOUT racing between concurrent frames in flight — `AccelerationStructurePackage` owns double-buffered per-frame `MeshLodRuntime` buffers:

```cpp
struct MeshLodRuntime {
    uint32_t activeGeometryInfoId{INVALID_INDEX}; // Selected LOD GeometryInfoId for this frame's TLAS
    uint32_t packedState{0u};                     // bits[0..1]=prevLod(0..3), bits[2..3]=prevCullTier(0=vis,1=shadowOnly,2=culled), bit4=initialized
};
static_assert(sizeof(MeshLodRuntime) == 8);
```

- **Per-Frame Isolation:**
  - `std::array<BufferGpu<VkAccelerationStructureInstanceKHR>, MAX_FRAMES_IN_FLIGHT> tlasInstanceBuffers_;`
  - `std::array<BufferGpu<MeshLodRuntime>, MAX_FRAMES_IN_FLIGHT> meshLodRuntimeBuffers_;`
  - `std::array<BufferInterface<uint32_t>, MAX_FRAMES_IN_FLIGHT> lodCountersBuffers_;` (8 `uint32_t`s each, HOST_VISIBLE + STORAGE_BUFFER: `[0]=LOD0, [1]=LOD1, [2]=LOD2, [3]=LOD3, [4]=ShadowOnly, [5]=FullyCulled, [6]=TotalActive, [7]=reserved`).
- **Zero-Hazard Hysteresis:** On `frameIndex`, `inFlightFences[frameIndex]` has already signaled, so `meshLodRuntimeBuffers_[frameIndex]` (written 2 frames ago) is 100% GPU-idle! `tlas_build_instances.comp` reads previous LOD state from `meshLodRuntimeBuffers_[frameIndex]`, applies hysteresis, and writes the new `activeGeometryInfoId` + `packedState` back to `meshLodRuntimeBuffers_[frameIndex]` before Barrier 4 (`COMPUTE_SHADER_WRITE -> RAY_TRACING_SHADER_READ`).
- **Descriptor Binding:** Bound into Global RT Set 0 at **`binding = 8`** (`uMeshLodRuntime`, per-frame `BufferGpu` indexed by `frameIndex`, just like `uTlas` at `binding = 0` and `uCamera` at `binding = 2`!).
  - Every closest-hit (`lynnFetchHitSurface`), any-hit (`mesh_alpha.rahit`), and shadow ray query (`lynnTraceShadowVisibility`) fetches:
    ```glsl
    uint geoId = uMeshLodRuntime.entries[meshId].activeGeometryInfoId;
    ```
    guaranteeing that `gl_PrimitiveID` ALWAYS indexes the exact LOD BLAS's vertex/index BDA buffer!

### 2.4 `RayPayload` (`64 B` — Zero ABI Growth!) & `RtPushConstants` (`32 B` → `48 B`)
- **`RayPayload` (strictly `64 B`):** Replaces the unused `float hitT` slot at offset 12 with `uint rayConePacked = packHalf2x16(vec2(coneWidth, coneSpread))`! Every existing field (`radiance`, `nextOrigin`, `flags`, `nextDir`, `rngState`, `attenuation`, `bounceDepth`) stays at its exact byte offset.
- **`RtPushConstants` (`32 B` → `48 B`, well under Vulkan's 128 B minimum guarantee):**
  ```cpp
  struct RtPushConstants {
      uint32_t frameIndex{0u};          //  0
      uint32_t maxBounces{3u};          //  4
      uint32_t samplesPerPixel{1u};     //  8
      uint32_t lightCount{0u};          // 12
      float    exposure{1.0f};          // 16
      uint32_t flags{0u};               // 20 (bit0=enableRayCones)
      uint32_t skyTextureId{INVALID_INDEX}; // 24
      uint32_t skyParamsPacked{0u};     // 28
      float    lodTexBias{0.0f};        // 32: texture mip bias (from RayTracingConfig::lodBias)
      uint32_t lodDebugMode{0u};        // 36: 0=Off, 1=Geometry LOD Heatmap, 2=Ray-Cone Mip Heatmap
      uint32_t _pad0{0u};               // 40
      uint32_t _pad1{0u};               // 44 -> 48 B
  };
  static_assert(sizeof(RtPushConstants) == 48);
  ```

---

## 3. GPU-Driven Selection, Hysteresis & Ray-Type Culling (`tlas_build_instances.comp`)

### 3.1 Push Constants for `tlas_build_instances.comp` (`48 B`)
```glsl
layout(push_constant) uniform TlasBuildPush {
    vec4  camPosAndFovTan;    // xyz = camera world pos, w = 2.0 * tan(fovY * 0.5)
    uint  meshHighWater;      // active mesh upper bound
    float globalLodBias;      // multiplicative scale factor = exp2(RayTracingConfig.lodBias)
    float hysteresis;         // e.g. 0.12 (±12% deadband)
    uint  flags;              // bit0 = enableLod, bit1 = enableCulling
} pc;
```

### 3.2 Exact Screen-Space Projected Bounding-Sphere Formula
For each valid `Mesh m = meshes[idx]`:
1. Compute world transform `mat4 model = transforms[m.transformId].model * transforms[m.localTransformId].model;`.
2. Extract conservative uniform world scale from the 3 basis columns of `model`:
   ```glsl
   float maxScale = max(length(model[0].xyz), max(length(model[1].xyz), length(model[2].xyz)));
   ```
3. Transform `LOD0`'s local bounding sphere `(center, radius)` into world space:
   ```glsl
   GeometryInfo baseGeo = infos[m.geometryInfoId];
   vec3  worldCenter = (model * vec4(baseGeo.boundingSphere.xyz, 1.0)).xyz;
   float worldRadius = max(baseGeo.boundingSphere.w * maxScale, 1e-4);
   float dist        = max(length(worldCenter - pc.camPosAndFovTan.xyz), 1e-3);
   ```
4. Projected vertical screen-height diameter fraction (360° omnidirectional — NEVER frustum-culled!):
   ```glsl
   // screenFrac == 1.0 means the object's bounding sphere diameter spans 100% of screen height.
   float rawScreenFrac = (2.0 * worldRadius) / (dist * max(pc.camPosAndFovTan.w, 0.1));
   // Apply global + per-entity LOD bias (positive bias -> larger effective screenFrac -> higher detail!)
   float effScreenFrac = rawScreenFrac * pc.globalLodBias * exp2(m.lodBias);
   ```

### 3.3 Hysteresis State Machine (Anti-Popping)
Let `prevLod` be the previous tier (`0..lodCount-1`) from `lodRuntime[idx].packedState`, and `h = clamp(pc.hysteresis, 0.0, 0.35)`:
- If `prevState` is uninitialized (`bit4 == 0`), pick directly from thresholds `T = baseGeo.lodThresholds` (`T.x > T.y > T.z`):
  - `effScreenFrac >= T.x` → `LOD0`
  - `effScreenFrac >= T.y` → `LOD1`
  - `effScreenFrac >= T.z` → `LOD2`
  - else → `LOD3`
- If initialized (`bit4 == 1`):
  - **Step down (coarser, `k -> k+1`)** only if `effScreenFrac < T[k] * (1.0 - h)`.
  - **Step up (finer, `k -> k-1`)** only if `effScreenFrac > T[k-1] * (1.0 + h)`.
- Clamp to `[minLod, min(maxLod, baseGeo.lodCount - 1u)]`. If `(lodFlags & MESH_LOD_FLAG_DISABLE_LOD) != 0` or `(pc.flags & 1u) == 0u`, force `chosenLod = minLod`.
- **Safe BLAS Fallback:** If the chosen `LODk`'s BLAS has not yet finished building (`infos[chosenGeoId].blasAddress == 0`), gracefully fall back toward `LOD0` until the BLAS is ready!

### 3.4 Omnidirectional Ray-Type Visibility Masks & Tiered Culling
Semantic 8-bit Vulkan `VkAccelerationStructureInstanceKHR.mask` constants (backward compatible with default `0xFF`):

| Bit | Constant | Meaning |
|---|---|---|
| `0x01` | `LYNN_VIS_PRIMARY` | Primary camera rays (`bounce == 0`) |
| `0x02` | `LYNN_VIS_REFLECTION` | Secondary reflection & optical refraction rays (`bounce >= 1`) |
| `0x04` | `LYNN_VIS_SHADOW` | Inline `rayQueryEXT` shadow rays |
| `0xF8` | `LYNN_VIS_USER_BITS` | Preserved for gameplay / custom ray categories |

- **Effective Cull Threshold:**
  - `cullT = (m.cullScreenRadius >= 0.0) ? m.cullScreenRadius : baseGeo.lodThresholds.w;`
  - If `(lodFlags & MESH_LOD_FLAG_NEVER_CULL) != 0` or `(pc.flags & 2u) == 0u`, `cullT = 0.0`.
- **3-Tier Omnidirectional Culling (with hysteresis `h`):**
  1. **Fully Visible (`effScreenFrac >= cullT`):** All requested ray bits (`PRIMARY | REFLECTION | SHADOW`) active.
  2. **Shadow-Only Tier (`cullT * shadowCullScale <= effScreenFrac < cullT`):** Clears `LYNN_VIS_PRIMARY | LYNN_VIS_REFLECTION`, keeps `LYNN_VIS_SHADOW` so distant towers/trees still cast real sunlight shadows without popping shadows out prematurely!
  3. **Fully Culled (`effScreenFrac < cullT * shadowCullScale`):** Emits `accelerationStructureReference = 0` so hardware RT cores skip the instance entirely!
- **Per-LOD Atomic Telemetry:** Increments `lodCounters.counts[tier]` (`0..3` for `LOD0..3`, `4` for shadow-only, `5` for fully culled, `6` for total active instances).

### 3.5 Camera-Motion TLAS Rebuild Policy (`RenderScene.cpp`)
In `RenderScene::processEcsRequests`:
- Track `lastLodEvalCamPos_` and `lastLodEvalFov_` on `AccelerationStructurePackage`.
- Mark TLAS dirty automatically whenever **any** LOD-capable geometry exists in the scene AND:
  - `glm::distance(camPos, lastLodEvalCamPos_) > 0.12f` OR
  - `std::abs(fov - lastLodEvalFov_) > 0.008f` OR
  - `RayTracingConfig` LOD settings changed (`lodBias`, `lodHysteresis`, `enableLod`).
- Because `tlas_build_instances.comp` + TLAS build runs in `0.07–0.13 ms` on RTX 2060 SUPER, smooth camera flight incurs negligible overhead while static camera frames still pay **0.00 ms** TLAS cost!

---

## 4. True Ray-Cone Texture & Shading LOD (`shader/lynn_rt_common.glsl`)

Upgrades the current heuristic LOD to physically grounded **Ray Cones** (Akenine-Möller et al., *Ray Tracing Gems* Ch. 20) packed into the existing 64-byte `RayPayload`:

1. **Primary Ray Cone Initialization (`raygen_default.rgen`):**
   ```glsl
   float pixelSpread = atan(2.0 * tan(uCamera.camPos.w * 0.5) / max(uCamera.screenSize.y, 1.0));
   float coneWidth   = 0.0;
   float coneSpread  = pixelSpread;
   payload.rayConePacked = packHalf2x16(vec2(coneWidth, coneSpread));
   ```
2. **Surface Footprint & Exact Mip LOD (`lynnFetchHitSurface`):**
   - Unpack `vec2 cone = unpackHalf2x16(payload.rayConePacked);`
   - Propagate cone width to the hit point: `float hitConeW = cone.x + cone.y * gl_HitTEXT;`
   - Compute exact triangle UV-to-world area ratio using the already-loaded triangle vertices (`v0, v1, v2`):
     ```glsl
     vec3 w0 = vec3(gl_ObjectToWorldEXT * vec4(v0.position, 1.0));
     vec3 w1 = vec3(gl_ObjectToWorldEXT * vec4(v1.position, 1.0));
     vec3 w2 = vec3(gl_ObjectToWorldEXT * vec4(v2.position, 1.0));
     float worldArea2 = max(length(cross(w1 - w0, w2 - w0)), 1e-8); // 2 * world triangle area
     vec2 duv1 = (v1.texCoord - v0.texCoord) * mat.uvDetailParams.xy;
     vec2 duv2 = (v2.texCoord - v0.texCoord) * mat.uvDetailParams.xy;
     float uvArea2 = max(abs(duv1.x * duv2.y - duv2.x * duv1.y), 1e-10); // 2 * UV area
     float triLodOffset = 0.5 * log2(uvArea2 / worldArea2);
     ```
   - Project cone onto surface accounting for grazing angle `|dot(Ngeo, D)|`:
     ```glsl
     float cosHit = max(abs(dot(s.geomNormal, gl_WorldRayDirectionEXT)), 0.14);
     float baseConeLod = triLodOffset + log2(max(hitConeW / cosHit, 1e-5)) + pc.lodTexBias;
     ```
   - For each bound texture slot, compute its exact per-texture mip level using `textureSize(uTextures[nonuniformEXT(texId)], 0)`:
     ```glsl
     ivec2 ts = textureSize(uTextures[nonuniformEXT(texId)], 0);
     float mip = clamp(baseConeLod + 0.5 * log2(float(ts.x) * float(ts.y)), 0.0, 10.0);
     ```
   - **Bounce Propagation:** Before returning a continuing bounce ray (`LYNN_PAYLOAD_CONTINUE`), widen the cone spread proportionally to surface roughness (`roughSpread = roughness * roughness * 0.35` on glossy/metallic reflection, `+0.04` on crystal refraction) and store `payload.rayConePacked = packHalf2x16(vec2(hitConeW, cone.y + roughSpread));`.
   - **Shading Tier Coupling:** Keep the proven bounce-tiered PBR culling (`bounce == 0` full 8-slot Aniso+Clearcoat+SSS+RNM Detail; `bounce == 1` core 5-slot isotropic GGX + shadows; `bounce >= 2` fast 3-slot + no shadows), AND additionally skip `Detail` normal slot 7 on primary hits whenever `baseConeLod + 9.0 > 2.2` (sub-pixel detail already filtered out by mip level -> extra primary-ray speedup!).

---

## 5. Zero-Dependency Built-In C++20 QEM Mesh Simplifier & Procedural LOD Builders

### 5.1 `src/shape/MeshSimplifier.hpp` & `src/shape/MeshSimplifier.cpp`
A self-contained, production-grade **Garland & Heckbert Quadric Error Metric (QEM)** simplifier designed specifically for `Lynn::Vertex::Mesh` (64 B):

- **Input / Output API:**
  ```cpp
  namespace Lynn::Shape {
      struct SimplifyParams {
          float targetTriangleRatio{0.5f};   // e.g. 0.50 -> 50% of original triangles
          uint32_t minTriangles{12u};        // never collapse below a valid closed proxy
          float maxGeometricError{0.05f};    // normalized to bounding-sphere radius
          float boundaryWeight{25.0f};       // strong penalty plane on open mesh boundaries
          float uvSeamWeight{10.0f};         // preserves texture seam edges (no UV stretching)
          bool  recomputeTangents{true};     // re-orthogonalizes tangent frames post-collapse
      };

      struct LodChainConfig {
          std::array<float, 3> triangleRatios{0.45f, 0.20f, 0.08f};
          std::array<float, 4> screenThresholds{0.18f, 0.08f, 0.03f, 0.004f};
          uint32_t minTriangles{16u};
          uint32_t maxLods{4u};              // auto-clamped if mesh is already tiny (< 64 tris -> 1 LOD)
      };

      struct MeshLodChain {
          std::vector<MeshData> levels;      // levels[0] = LOD0 .. levels[N-1]
          glm::vec4 screenThresholds{0.18f, 0.08f, 0.03f, 0.004f};
      };

      MeshData simplifyMesh(const MeshData& src, const SimplifyParams& params);
      MeshLodChain generateLodChain(const MeshData& lod0, const LodChainConfig& cfg = {});
  }
  ```
- **Core Algorithmic Guarantees:**
  1. **Spatial Welding Map (Topology Analysis):** Welds coincident positions (`1e-5` epsilon) into topological vertices while tracking per-corner UV/normal discontinuities as **seam vertices** (`isSeam = true`) so hard-edge cubes, beveled boxes, and UV seams never crack or smear!
  2. **Symmetric 4x4 Double-Precision Quadrics:** Stores 10 unique upper-triangular entries per vertex (`a00..a33`), accumulates normalized plane equations `ax + by + cz + d = 0` weighted by triangle area, plus perpendicular penalty planes along open boundary edges (`boundaryWeight`) and UV seam edges (`uvSeamWeight`).
  3. **Edge-Collapse Priority Queue:** Computes optimal collapse point `v* = -Q_3x3^-1 * q_3` (falling back to best of `v0`, `v1`, midpoint if singular), rejects collapses that flip any adjacent triangle normal (`dot(n_old, n_new) < 0.25`) or exceed `maxGeometricError * radius^2`, and interpolates `normal`, `texCoord`, `color`, and `tangent` cleanly by barycentric projection along `(v0, v1)`.
  4. **Fast Compaction & Tangent Rebuild:** Strips collapsed/degenerate triangles (`i0 == i1 || i1 == i2 || i2 == i0`), compacts unreferenced vertices, and runs `computeMeshTangents()` so normal maps and anisotropic tangent flow stay seamless across ALL 4 LOD tiers!

### 5.2 Analytic Multi-Tessellation Procedural LOD Builders (`src/shape/ProceduralShapes.hpp/.cpp`)
For curved parametric procedural shapes, reducing segment counts directly produces cleaner silhouettes and even smaller BLASes than post-hoc simplification:
- `createSphereLodChain(radius, {48, 28, 16, 10})`
- `createBeveledTorusLodChain(majorR, minorR, ...)`
- `createPolygonalRingLodChain(sides, ...)`
- `createGearRingLodChain(teeth, ...)` (keeps tooth silhouette on LOD0–LOD1, smooth polygonal collar on LOD2–LOD3)
- `createArchGateLodChain(width, height, ...)`
- `createTwistedRibbonLodChain(radius, height, ...)`
- `createGeodesicFrameLodChain(radius, tubeRadius, ...)`
- Any other shape (e.g., Assimp `.obj`/`.gltf`/`.glb`, `createObelisk`, `createCrystalPrism`) uses `Shape::generateLodChain(lod0, cfg)`!

---

## 6. Pure Flecs ECS API & Asset Bridge

Strict adherence to `LynnEngine`'s ECS-only architecture — **zero `Renderer*` or `AssetManager*` exposure to game/module code!**

### 6.1 Optional Per-Entity Override Component (`src/core/component/LodSettings.hpp`)
```cpp
namespace Lynn::Component {
    struct LodSettings {
        float    lodBias{0.0f};            // 0 = neutral, +1 = 2x sharper, -1 = 2x coarser
        uint8_t  minLod{0u};               // 0..3 (pin hero objects near mirrors to 0!)
        uint8_t  maxLod{3u};               // 0..3
        float    cullScreenRadius{-1.0f};  // <0 inherit asset, 0 never cull, >0 override fraction
        float    shadowCullScale{0.35f};   // shadow ray retention multiplier
        bool     disableLod{false};
        bool     neverCull{false};
    };
}
```
- `Module::Mesh` observes `Component::LodSettings` (`OnAdd` / `OnSet` / `OnRemove`) identically to `Component::Static` and marks `Component::MeshGpuDirty`, forwarding the override inside `EcsRequest::CreateMesh` — **zero new ECS request variants needed for per-entity overrides!**

### 6.2 Asset Registration & Assimp Integration (`ResourceHelpers.hpp` & `ModelLoader.hpp`)
- **Explicit / Procedural LOD Chain Registration:**
  ```cpp
  // Registers LOD0..LOD3 atomically under ONE named Flecs entity ("Mesh::HeroTorus")!
  flecs::entity Assets::registerMeshGeometryLod(
      flecs::world& world,
      const std::string& name,
      std::vector<Shape::MeshData> lodLevels, // 1..4 levels
      glm::vec4 screenThresholds = {0.18f, 0.08f, 0.03f, 0.004f},
      bool allowBlasUpdate = false);
  ```
- **Automatic QEM LOD Registration (1-liner for ANY mesh):**
  ```cpp
  flecs::entity Assets::registerMeshGeometryAutoLod(
      flecs::world& world,
      const std::string& name,
      const Shape::MeshData& lod0,
      const Shape::LodChainConfig& cfg = {},
      bool allowBlasUpdate = false);
  ```
- **Assimp `loadModel` & `registerModelGeometry` Extension (100% backward compatible):**
  - Add optional `bool autoGenerateLods = false` (or `const Shape::LodChainConfig* lodCfg = nullptr`) parameter to `Assets::loadModel(...)` and `Assets::registerModelGeometry(...)`.
  - When enabled, every submesh with `>= 64` triangles automatically synthesizes `LOD0`–`LOD3` via `Shape::generateLodChain` and registers them under the single submesh geometry entity — `Assets::unloadModel` destroys ALL LOD BLASes automatically with zero changes!

### 6.3 Runtime Controls & Debug Visualization (`PipelineConfig.hpp`)
```cpp
enum class LodDebugMode : uint32_t {
    Off              = 0, // Normal PBR + Ray Tracing
    GeometryLodColor = 1, // Solid-shaded tint overlay: LOD0=Green, LOD1=Yellow, LOD2=Orange, LOD3=Red
    RayConeMipLevel  = 2  // Mip-level heatmap: Mip0=Blue -> Mip2=Green -> Mip4=Yellow -> Mip6+=Red
};

struct RayTracingConfig {
    uint32_t     maxBounces{3u};
    uint32_t     maxRecursionDepth{2u};
    uint32_t     samplesPerPixel{1u};
    float        exposure{1.0f};
    float        bloomIntensity{0.0f};
    float        bloomThreshold{1.15f};
    // Unified RT LOD controls:
    bool         enableLod{true};
    bool         enableDistanceCulling{true};
    float        lodBias{0.0f};           // Global bias (-2.0 .. +2.0)
    float        lodHysteresis{0.12f};    // Anti-popping deadband (0.0 .. 0.30)
    LodDebugMode lodDebugMode{LodDebugMode::Off};
};
```
- **Async GPU LOD Telemetry:** `RenderScene::getLodStats()` reads the retired `lodCountersBuffers_[frameIndex]` (zero stall!) and appends `| LOD:[L0/L1/L2/L3 S:n C:n]` to the live FPS telemetry line whenever LOD assets are active!

---

## 7. Phased Implementation Plan

### Phase 1: Core GPU ABI, Per-Frame `MeshLodRuntime`, & Ray-Type Masks
- Expand `Core::GeometryInfo` (`64 B` → `96 B`), `Core::Mesh` (`176 B` → `192 B`), `Core::MeshInstance` (`192 B` → `208 B`), and `RtPushConstants` (`32 B` → `48 B`) with strict `static_assert`s.
- Add `EcsRequest::RegisterMeshGeometryLod` (vector of `1..4` LOD vertex/index arrays + `glm::vec4 screenThresholds`) and multi-LOD ownership/cleanup in `GeometryPackage` + `AccelerationStructurePackage`.
- Make `tlasInstanceBuffers_`, `meshLodRuntimeBuffers_`, and `lodCountersBuffers_` per-frame (`MAX_FRAMES_IN_FLIGHT`) in `AccelerationStructurePackage`; add binding 8 (`uMeshLodRuntime`) to Global RT Set 0.
- Upgrade `shader/tlas_build_instances.comp` with screen-space projected bounding-sphere math, hysteresis state machine, omnidirectional 3-tier ray-type culling (`PRIMARY / REFLECTION / SHADOW`), and atomic LOD counters.
- Add camera-motion TLAS dirty detection + async `LodStats` readback in `RenderScene.cpp`.
- Add `Component::LodSettings` and wire it cleanly into `Module::Mesh`.

### Phase 2: True Ray-Cone Texture LOD & Debug Heatmaps
- Replace unused `RayPayload.hitT` with `uint rayConePacked` (preserving exact `64 B` `RayPayloadAbi`).
- Initialize primary pixel ray-cone spread in `shader/raygen_default.rgen` and pass semantic `LYNN_VIS_PRIMARY` / `LYNN_VIS_REFLECTION` ray masks (`LYNN_VIS_SHADOW` in `lynnTraceShadowVisibility`).
- Implement exact triangle UV-area / world-area Ray-Cone mip calculation + bounce roughness spread propagation in `shader/lynn_rt_common.glsl`.
- Add `LodDebugMode::GeometryLodColor` (Green/Yellow/Orange/Red) and `LodDebugMode::RayConeMipLevel` visualization overlays cleanly in `lynn_rt_common.glsl` / closest-hit shaders, plus `RayTracingConfig` runtime updates.
- Compile all 20 shaders (`shader/compile.bat`) with 0 errors.

### Phase 3: Zero-Dependency C++20 QEM Mesh Simplifier & Analytic Procedural LODs
- Implement `src/shape/MeshSimplifier.hpp` & `src/shape/MeshSimplifier.cpp` (Garland-Heckbert QEM with boundary + UV-seam preservation, normal-flip rejection, attribute interpolation, tangent rebuild).
- Add analytic multi-tessellation LOD chain builders in `src/shape/ProceduralShapes.hpp/.cpp` (`createSphereLodChain`, `createBeveledTorusLodChain`, `createPolygonalRingLodChain`, `createGearRingLodChain`, `createArchGateLodChain`, `createTwistedRibbonLodChain`, `createGeodesicFrameLodChain`).
- Expose `Assets::registerMeshGeometryLod`, `Assets::registerMeshGeometryAutoLod`, and optional `autoGenerateLods` in `Assets::loadModel` / `Assets::registerModelGeometry`.

### Phase 4: Showcases, `lynn_demo` Upgrade & Zero-Leak Soak Verification
- **New `examples/lod_showcase.cpp` (`lod_showcase.exe`):**
  - Vast reflective obsidian plaza populated with **1,200+ multi-LOD monuments & curved geometric sculptures** (high-poly `LOD0` ~8k–20k tris stepping smoothly down through `LOD1` → `LOD2` → `LOD3` + distant clutter culling + hero mirror-pinned centerpiece + Assimp `sample_crystal.obj` QEM LODs) under a `ProcTex::Sky` FP16 HDR dome.
  - Interactive live keys: **`[V]`** cycles Debug Heatmap (`Off` → `Geometry LOD` → `Ray-Cone Mip`), **`[O]`** toggles LOD On/Off for instant FPS/telemetry A/B comparison, **`[B]` / `[N]`** adjusts live `lodBias`, **`[SPACE]`** toggles sweeping fly-over camera, plus CLI flags `--debug <0|1|2>`, `--no-lod`, `--frames <N>`.
- **Upgrade `examples/demo/DemoWorldModule.hpp` & `DemoCameraModule.hpp` (`lynn_demo.exe`):**
  - Switch curved hero meshes (`ArchGate`, `PortalRing`, `PortalGear`, `GyroOuter`, `GyroMid`, `GyroInner`, `GeodesicCage`, `HelixRibbon`, `CrownHalo`) to analytic LOD chains (`LOD0`–`LOD3`), pin centerpiece hero pieces with `Component::LodSettings{.minLod = 0, .neverCull = true}`, and bind **`[V]`** to toggle the live LOD / Ray-Cone Heatmap!
- **Extend `examples/rt_soak_test.cpp`:**
  - Add a **5th automated soak phase (`LodSoak`)**: 6 cycles of registering 4-tier QEM + analytic LOD chains, spawning 200 instances across distances `2m..150m`, verifying GPU `LodStats` confirms hits across multiple LOD tiers & culling, unregistering all LOD geometries, and asserting **0 Vulkan Validation/SyncVal errors and `VMA alloc delta == 0`!**

---

## 8. Verification & Acceptance Criteria

| Gate | Target |
|---|---|
| **Build & Shaders** | All 20 SPIR-V shaders + all 7 executables (`hello_world`, `hello_assimp`, `multi_pipe_rt`, `rt_soak_test`, `proctex_gallery`, `lynn_demo`, `lod_showcase`) compile cleanly with **0 errors / 0 warnings** |
| **Vulkan SyncVal** | `VK_LAYER_VALIDATE_SYNC=1` reports **0 validation errors, 0 sync hazards, 0 warnings** on every executable (especially per-frame `MeshLodRuntime` + `lodCountersBuffers_` + TLAS rebuilds) |
| **VMA Zero-Leak Soak** | `rt_soak_test` passes all 5 soak phases (Models, MeshPipes, 10K Cubes, ProcTex+Sky, **4-tier LOD chains**) with `VMA alloc delta == 0` |
| **Visual Verification (`VK_LAYER_LUNARG_screenshot`)** | Inspect screenshots of `lod_showcase` (Normal PBR, Geometry LOD Heatmap showing crisp Green→Yellow→Orange→Red distance bands, Ray-Cone Mip Heatmap showing grazing/distance mip gradients, and reflection mirror verifying hero silhouettes behind camera are NEVER frustum-culled!) AND upgraded `lynn_demo` (Normal + Heatmap) |
| **Performance** | `lynn_demo` sustains **≥ 150 FPS** (`< 6.7 ms` GPU on RTX 2060 SUPER) with zero visual degradation; `lod_showcase` with 1,200+ high-poly instances shows measurable GPU speedup & dramatic active-triangle reduction with LOD enabled vs `--no-lod` |
