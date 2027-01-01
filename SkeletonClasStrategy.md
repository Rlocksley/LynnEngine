# LynnEngine — RTX Mega Geometry (`CLAS` + `PTLAS`) & High-Performance Skeleton Architecture (`SkeletonClasStrategy.md`)

> **Status:** Design Blueprint (Approved Requirements via `/grill-me`)  
> **Hardware Target:** NVIDIA-first RTX Vulkan 1.3/1.4 (`RTX 2060 SUPER`+, Vulkan SDK `1.4.357.0`, Driver `610.88`+)  
> **Scope:** 100% Unified **RTX Mega Geometry (`VK_NV_cluster_acceleration_structure`)** + **Partitioned TLAS (`VK_NV_partitioned_acceleration_structure`)** + **Shader Execution Reordering (`VK_NV_ray_tracing_invocation_reorder`)** + **Position Fetch (`VK_KHR_ray_tracing_position_fetch`)** + **`VK_KHR_ray_tracing_maintenance1`** replacing all legacy `VK_KHR` BLAS/TLAS code across Static `MeshComponent`, Compute-Deformed `DeformPackage` (water/cloth), and Skinned/Rigid-Attached `SkeletonMesh` — paired with 1:1 **LuEngine Skeleton & Animation API parity**, `meshoptimizer 1.3` watertight Cluster-DAG continuous LOD, unique-pose crowd scaling (LOD-driven pre-skinning + distance-adaptive staggered update rates), upgraded Cluster/LOD/Update-Rate debug heatmaps, `skeleton_showcase.exe`, upgraded existing showcases, and `rt_soak_test.exe` Phase 7 zero-leak verification.

---

## 1. Confirmed Architectural Decisions

1. **NVIDIA-First Extension Policy (Zero Legacy KHR BLAS Fallback):**
   - Relax the former `"zero VK_NV_*"` assertion in `src/core/Device.cpp` and require the fastest combination of RT extensions **verified supported and testable on RTX 2060 SUPER**:
     - `VK_NV_cluster_acceleration_structure` (rev 4 — RTX Mega Geometry CLAS + Cluster Templates + Cluster-BLAS)
     - `VK_NV_partitioned_acceleration_structure` (rev 1 — PTLAS static vs. dynamic/skeleton partitions)
     - `VK_NV_ray_tracing_invocation_reorder` (rev 1 — SER via `GL_NV_shader_invocation_reorder`, zero-cost on Turing / hardware-reordered on Ada/Blackwell+)
     - `VK_KHR_ray_tracing_position_fetch` (rev 1 — direct RT-core vertex position fetch in `.rchit` / inline shadow `rayQueryEXT`)
     - `VK_KHR_ray_tracing_maintenance1` (rev 1 — RT traversal/maintenance optimizations)
   - **Explicitly excluded:** `VK_NV_ray_tracing_motion_blur` and any other extension not exposed by the local RTX 2060 SUPER driver (no untested optional runtime-detected stubs).
2. **100% Unified CLAS + Cluster-DAG + PTLAS Backend (Zero KHR BLAS Left):**
   - **Static `MeshComponent` & Rigid Bone-Attached `SkeletonMesh`:** `meshoptimizer 1.3` builds a watertight hierarchical **Cluster-DAG** (≤ 64 vertices / ≤ 64 triangles per meshlet, 8-bit micro-indices). Each DAG cluster compiles once to a static Triangle-CLAS (`BUILD_TRIANGLE_CLUSTER_NV`). Per-frame GPU compute walks the DAG per instance using screen-space error + `Component::LodSettings` and builds a compact Cluster-BLAS (`BUILD_CLUSTERS_BOTTOM_LEVEL_NV`) referencing the shared static Triangle-CLAS pool (with automatic sharing for single-cluster or static-cut meshes).
   - **Compute-Deformed `DeformPackage` (Water / Cloth):** Migrated 100% onto **CLAS Cluster Templates** (`BUILD_TRIANGLE_CLUSTER_TEMPLATE_NV` built once per DAG cluster → compute `DeformPipe` + optional auto-normals deforms active vertices → `INSTANTIATE_TRIANGLE_CLUSTER_NV` + `BUILD_CLUSTERS_BOTTOM_LEVEL_NV`).
   - **Skinned `SkeletonMesh`:** Built onto **CLAS Cluster Templates** with **LOD-driven pre-skinning** (GPU evaluates Cluster-DAG cut *before* skinning so compute only skins vertices belonging to active clusters, then runs `INSTANTIATE_TRIANGLE_CLUSTER_NV` + `BUILD_CLUSTERS_BOTTOM_LEVEL_NV`).
   - **Top-Level Scene Hierarchy:** 100% **`VK_NV_partitioned_acceleration_structure` (PTLAS)** separating static world partitions from dynamic `Mesh`/`DeformPackage` and `SkeletonMesh` partitions so static world geometry never rebuilds during character animation.
3. **Unique-Pose Crowd Scaling (Hundreds of Independent Animated Characters):**
   - Every skeleton keeps its own 100% independent pose (no shared pose buckets).
   - **LOD-Driven Pre-Skinning & Cull-Skip:** Active Cluster-DAG cut runs *before* vertex skinning; distant characters skin only 5–15% of vertices (2–8 clusters), and omnidirectionally culled characters cost **0.00 ms** compute and **0.00 ms** CLAS/BLAS build.
   - **Distance-Adaptive Staggered Update Rates:** Nearby skeletons update every frame (`stride = 1`), mid-range every 2 frames (`stride = 2`), far every 4 frames (`stride = 4`), staggered deterministically by `(skeletonSlot & (stride - 1)) == (frameCounter & (stride - 1))`. On skipped frames, the skeleton's last built persistent Cluster-BLAS and skinned vertex slice remain valid in PTLAS with zero flicker and zero SyncVal races.
   - **Zero-Skinning Rigid Bone Attachments (`nodeIndex != UINT32_MAX`):** Swords, shields, helmets, and non-skinned child meshes reuse their static Cluster-DAG BLAS directly and compute `Transform * MeshTransform * skeleton.node[nodeIndex]` inside GPU PTLAS instance generation.
4. **1:1 LuEngine Core Skeleton & Animation API Parity (+ `loadSkeletonAnimations`):**
   - Full parity with LuEngine: `App::registerSkeletonPipe` / `Assets::registerSkeletonPipe` / `unregisterSkeletonPipe` (reusing LynnEngine's unified RT pipeline & SBT so any `.rchit` shader works seamlessly on both `Mesh` and `SkeletonMesh`), `App::loadSkeletonModel` / `Assets::loadSkeletonModel`, `Assets::unloadModel` (extended for skeletons), `Assets::skeletonNode`, `Component::Skeleton`, `Component::SkeletonMesh`, `Component::AnimationStateMachine`, `AnimationGraphBuilder`, `Core::AnimationLibrary` (per-world on `WorldRenderBridge`), `Module::Skeleton`, `Module::AnimationStateMachine`, and `EcsRequestSkeleton3D`.
   - Plus `App::loadSkeletonAnimations` / `Assets::loadSkeletonAnimations` to load extra animation clips from separate `.gltf`/`.glb`/`.fbx` files onto an already-loaded skeleton asset.
5. **`meshoptimizer 1.3` Integration:**
   - Add `find_package(meshoptimizer CONFIG REQUIRED)` to `LynnEngine/CMakeLists.txt` (already installed in vcpkg for `LuEngine`) and use `meshopt_buildMeshletsSpatial`, `meshopt_partitionClusters`, `meshopt_computeMeshletBounds`, `meshopt_computeSphereBounds`, `meshopt_optimizeMeshletLevel`, and `meshopt_simplifyWithAttributes` for watertight Cluster-DAG construction and bone-weight-preserving skeleton simplification.
6. **Full Verification & Showcase Suite:**
   - Copy rigged models (`Adventurer.gltf`, `King.gltf`, `Imp.glb`, `Puglin.glb`) from `LuEngine/asset` into `LynnEngine/asset`.
   - Build `skeleton_showcase.exe` (250–500+ animated skeletons with `AnimationStateMachine` graphs, rigid bone-attached props, interactive `[V]` Cluster-ID / Cluster-DAG LOD / Ray-Cone Mip / Skeleton Update-Rate debug heatmaps).
   - Migrate `lod_showcase.exe`, `deform_showcase.exe`, `lynn_demo.exe`, and all existing examples onto the unified CLAS + PTLAS backend.
   - Add Phase 7 `SkeletonClasSoak` to `rt_soak_test.exe` asserting **0 Vulkan Validation/SyncVal errors** under `VK_LAYER_VALIDATE_SYNC=1` and **`VMA alloc delta == 0`**.

---

## 2. RTX-Native Vulkan 1.3/1.4 Device & Pipeline Setup

### 2.1 Required Device Extensions & Features (`src/core/PhysicalDevice.cpp`, `Device.cpp`)
Replace the zero-`VK_NV_*` check in `Device.cpp` with mandatory detection & enabling of:

| Extension | Feature / Property Struct | Usage in LynnEngine |
|---|---|---|
| `VK_KHR_acceleration_structure` | `accelerationStructure = VK_TRUE` | Base AS types, `VkAccelerationStructureBuildSizesInfoKHR`, sync flags |
| `VK_KHR_ray_tracing_pipeline` | `rayTracingPipeline = VK_TRUE` | Unified RT pipeline + O(pipelines) SBT |
| `VK_KHR_ray_query` | `rayQuery = VK_TRUE` | Inline shadow `rayQueryEXT` with alpha-test & position fetch |
| `VK_KHR_ray_tracing_maintenance1` | `rayTracingMaintenance1 = VK_TRUE` | Modern RT maintenance & indirect dispatch improvements |
| `VK_KHR_ray_tracing_position_fetch` | `rayTracingPositionFetch = VK_TRUE` | `gl_HitTriangleVertexPositionsEXT` & `rayQueryGetIntersectionTriangleVertexPositionsEXT` |
| `VK_NV_cluster_acceleration_structure` | `clusterAccelerationStructure = VK_TRUE` + `VkPhysicalDeviceClusterAccelerationStructurePropertiesNV` | 100% of geometry (Static CLAS, Deform/Skeleton Cluster Templates, Cluster-BLAS) |
| `VK_NV_partitioned_acceleration_structure` | `partitionedAccelerationStructure = VK_TRUE` + `VkPhysicalDevicePartitionedAccelerationStructurePropertiesNV` | 100% of TLAS (static world partitions + dynamic/deform + skeleton partitions) |
| `VK_NV_ray_tracing_invocation_reorder` | `rayTracingInvocationReorder = VK_TRUE` + `VkPhysicalDeviceRayTracingInvocationReorderPropertiesNV` | SER (`hitObjectNV` / `reorderThreadNV` in `.rgen`) |
| `VK_KHR_deferred_host_operations` | — | Dependency of `VK_KHR_acceleration_structure` |
| `VK_KHR_pipeline_library` *(optional)* | — | Fast incremental RT pipeline linking if available |

### 2.2 Loaded Device Function Pointers (`RtProcs` in `src/core/Global.hpp`)
- **Keep:** `vkCreateRayTracingPipelinesKHR`, `vkGetRayTracingShaderGroupHandlesKHR`, `vkCmdTraceRaysKHR`.
- **Add (RTX Mega Geometry & PTLAS):**
  - `PFN_vkGetClusterAccelerationStructureBuildSizesNV` (`vkGetClusterAccelerationStructureBuildSizesNV`)
  - `PFN_vkCmdBuildClusterAccelerationStructureIndirectNV` (`vkCmdBuildClusterAccelerationStructureIndirectNV`)
  - `PFN_vkGetPartitionedAccelerationStructuresBuildSizesNV` (`vkGetPartitionedAccelerationStructuresBuildSizesNV`)
  - `PFN_vkCmdBuildPartitionedAccelerationStructuresNV` (`vkCmdBuildPartitionedAccelerationStructuresNV`)
- **Remove (Zero Legacy KHR BLAS/TLAS):** `vkCreateAccelerationStructureKHR`, `vkDestroyAccelerationStructureKHR`, `vkGetAccelerationStructureBuildSizesKHR`, `vkGetAccelerationStructureDeviceAddressKHR`, `vkCmdBuildAccelerationStructuresKHR`, `vkCmdCopyAccelerationStructureKHR`, `vkCmdWriteAccelerationStructuresPropertiesKHR`! *(CLAS and PTLAS live directly in VMA `VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT` buffers addressed strictly by `VkDeviceAddress` — zero per-mesh `VkAccelerationStructureKHR` handle objects!)*

### 2.3 Mandatory RT Pipeline & Descriptor Wiring
1. **RT Pipeline (`RayTracingPipelinePackage.cpp`):**
   Chain `VkRayTracingPipelineClusterAccelerationStructureCreateInfoNV` into `VkRayTracingPipelineCreateInfoKHR::pNext`:
   ```cpp
   VkRayTracingPipelineClusterAccelerationStructureCreateInfoNV clasPipeInfo{};
   clasPipeInfo.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CLUSTER_ACCELERATION_STRUCTURE_CREATE_INFO_NV;
   clasPipeInfo.allowClusterAccelerationStructure = VK_TRUE;
   ```
   And set `VK_PIPELINE_CREATE_RAY_TRACING_ALLOW_MOTION_BIT_NV` = **not set** (no motion blur).
2. **PTLAS Descriptor Binding (Set 0, Binding 0 — `DescriptorSet.cpp` & `DescriptorPool.cpp`):**
   - Pool adds `VK_DESCRIPTOR_TYPE_PARTITIONED_ACCELERATION_STRUCTURE_NV` (capacity `16`).
   - Binding 0 uses `descriptorType = VK_DESCRIPTOR_TYPE_PARTITIONED_ACCELERATION_STRUCTURE_NV` in `VkDescriptorSetLayoutBinding`.
   - `vkUpdateDescriptorSets` chains `VkWriteDescriptorSetPartitionedAccelerationStructureNV`:
     ```cpp
     VkWriteDescriptorSetPartitionedAccelerationStructureNV ptlasWrite{};
     ptlasWrite.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_PARTITIONED_ACCELERATION_STRUCTURE_NV;
     ptlasWrite.accelerationStructureCount = 1u;
     ptlasWrite.pAccelerationStructures = &ptlasAddress[frameIndex]; // VkDeviceAddress!
     ```
   - In GLSL (`shader/lynn_rt_common.glsl`), binding 0 remains `layout(set = 0, binding = 0) uniform accelerationStructureEXT uTlas;` — zero GLSL syntax change for `traceRayEXT`, `hitObjectTraceRayNV`, or `rayQueryInitializeEXT`!
3. **Shader Compilation (`shader/compile.bat`):**
   Compile all RT/compute shaders with `--target-env=vulkan1.3 --target-spv=spv1.6` (verified working with `shaderc v2026.3` for `GL_NV_cluster_acceleration_structure`, `GL_EXT_ray_tracing_position_fetch`, and `GL_NV_shader_invocation_reorder`).

---

## 3. Watertight Cluster-DAG Builder (`meshoptimizer 1.3`)

### 3.1 Target Cluster Constants (`src/core/Constant.hpp`)
- `CLUSTER_MAX_VERTICES = 64u` (clamped at runtime to `min(64u, clasProps.maxVerticesPerCluster)`)
- `CLUSTER_MAX_TRIANGLES = 64u` (clamped at runtime to `min(64u, clasProps.maxTrianglesPerCluster)`)
- `CLUSTER_MIN_TRIANGLES = 32u`
- `CLUSTER_GROUP_TARGET_SIZE = 4u` (clusters merged per DAG group)
- `MAX_CLUSTER_DAG_LEVELS = 8u`
- **Index format:** `VK_CLUSTER_ACCELERATION_STRUCTURE_INDEX_FORMAT_8BIT_NV` (1 byte per triangle corner since `vertexCount <= 64 <= 255` -> **75% smaller index buffers** than 32-bit indices, and optimal hardware CLAS encoding!).

### 3.2 Watertight Bottom-Up Cluster-DAG Algorithm (`src/shape/ClusterDagBuilder.hpp/.cpp`)
Handles **both** `Vertex::Mesh` (64 B) and `Vertex::Skeleton` (96 B) via a single templated/traits-based builder:

```text
Input: LOD0 vertices (Vertex::Mesh or Vertex::Skeleton) + uint32_t[] indices
1. Spatial Leaf Meshlets (Level 0):
   - Run meshopt_buildMeshletsSpatial(max_verts=64, min_tris=32, max_tris=64, fill_weight=0.5f)
   - Optimize each meshlet with meshopt_optimizeMeshletLevel(..., level=3)
   - Each leaf cluster starts with:
       ownGroupSphere  = meshopt_computeMeshletBounds(...)
       ownGroupError   = 0.0f
       parentGroupError = FLT_MAX (patched if merged upward)
   - If leafClusterCount == 1 (cubes, quads, tiny props): DONE! 1-cluster DAG (zero overhead).

2. Bottom-Up DAG Reduction Loop (level = 0 .. MAX_CLUSTER_DAG_LEVELS - 1):
   While currentLevelClusters.size() > 1:
   a) Group Partitioning:
      - Call meshopt_partitionClusters(..., target_partition_size = 4) using cluster vertex indices
        and positions so adjacent / vertex-sharing clusters form cohesive groups of ~4 clusters.
   b) Positional Boundary Locking (Watertight Seam Guarantee!):
      - Compute meshopt_generatePositionRemap() once on the mesh so coincident split-UV/hard-normal
        positions share a canonical position ID.
      - Count how many distinct groups reference each canonical position ID.
      - For every group G: any vertex whose canonical position is shared with another group G' != G
        gets vertex_lock[v] = 1 (locked in place during simplification -> ZERO cracks between adjacent
        clusters even when neighboring groups pick different LOD levels!).
   c) Attribute- & Bone-Preserving Group Simplification:
      - Merge triangles of group G -> target ~50% triangle count (at least 1 triangle, target <= 2 * 64 tris).
      - Pack attributes:
        * Static/Deform Mesh: normal (3, w=0.5) + texCoord (2, w=0.5) -> 5 floats.
        * Skeleton Mesh: normal (3, w=0.5) + texCoord (2, w=0.5) + dominant bone weights (4, w=1.0)
          AND lock vertices on extreme skin-weight discontinuities (where top-1 bone differs across an edge)
          so limb joints never collapse across separate bones!
      - Run meshopt_simplifyWithAttributes(..., meshopt_SimplifyLockBorder, &relError).
      - Fallback if locked boundary prevented sufficient reduction (< 15% drop): retry with relaxed
        targetError; if still stuck and group has >1 cluster, emit unsimplified merged/parent stop cleanly.
   d) Parent Cluster Splitting & Monotonic Error Bounds:
      - Split simplified group triangles into 1..2 parent clusters via meshopt_buildMeshletsSpatial.
      - Compute unified group bounding sphere S_G via meshopt_computeSphereBounds() over all child
        cluster spheres in G (guaranteed to enclose both child and parent clusters!).
      - Compute strictly monotonic object-space error:
          E_G = max(maxChildOwnError in G, relError * meshScale) + 1e-4f * meshScale
      - Patch EVERY child cluster in G:
          child.parentGroupSphere = S_G
          child.parentGroupError  = E_G
      - Assign EVERY newly created parent cluster:
          parent.ownGroupSphere   = S_G
          parent.ownGroupError    = E_G
          parent.parentGroupError = FLT_MAX  (until next iteration!)
   e) Advance currentLevelClusters = nextLevelClusters.

3. Packing Compact Per-Cluster Geometry Streams:
   - Each cluster in the DAG stores its local compacted vertex slice (<= 64 vertices) and 8-bit
     micro-indices (<= 64 * 3 bytes, padded to 4-byte alignment):
     * Static/Deform: local Vertex::Mesh[] directly!
     * Skeleton: local Vertex::Skeleton[] (rest pose + 4 bones + 4 weights) directly!
   - Why store per-cluster local vertices?
     * Enables direct 8-bit local micro-indices (`0..63`) required by CLAS for minimum VRAM & peak build speed.
     * Enables 1-workgroup-per-cluster (`local_size_x = 64`) coalesced GPU skinning with ZERO scattered
       indirection reads!
     * For DeformPackage subrange deformation: each cluster vertex records `uint32_t sourceVertexIndex`
       (mapping back to the user's original vertex index so `subrangeOffset`/`subrangeCount`, `gridDims`,
       and `Aux` heightfield PDE buffers work **100% identically** to before!).
```

### 3.3 Exact Watertight GPU Cut Formula (`clas_dag_cut_common.glsl`)
Given world transform `model`, conservative scale `maxScale`, camera position `camPos`, `fovTan = 2 * tan(fovY * 0.5)`, and effective pixel error threshold `errorThreshPx = baseErrorPx / (globalLodScale * exp2(mesh.lodBias))`:

```glsl
// Projects an object-space error sphere (center, radius, objError) into omnidirectional screen pixels.
// NEVER frustum-culled behind camera (mirrors & directional shadows remain 100% watertight!).
float projectGroupErrorPx(vec4 sphere, float objError, mat4 model, float maxScale,
                          vec3 camPos, float fovTan, float screenHeight) {
    if (objError <= 0.0) return 0.0;
    if (isinf(objError) || objError > 1e20) return 1e30;
    vec3  wCenter = (model * vec4(sphere.xyz, 1.0)).xyz;
    float wRadius = sphere.w * maxScale;
    // Closest point on bounding sphere to camera (conservative & safe when camera is inside sphere)
    float dist    = max(length(wCenter - camPos) - wRadius, 1e-3);
    float wErr    = objError * maxScale;
    return (wErr / (dist * max(fovTan, 0.1))) * screenHeight;
}

// A DAG cluster C is ACTIVE in the cut iff:
//   1. Its own creation error is acceptable:      ownErrPx    <= errorThreshPx
//   2. Its parent replacement error is TOO large: parentErrPx >  errorThreshPx
// Because every sibling in a group shares the EXACT SAME (parentSphere, parentError) and every
// parent shares the EXACT SAME (ownSphere, ownError), this test is 100% mathematically watertight!
bool isClusterInCut(ClusterDagNode c, mat4 model, float maxScale,
                    vec3 camPos, float fovTan, float screenHeight, float errorThreshPx) {
    float ownPx    = projectGroupErrorPx(c.ownGroupSphere,    c.ownGroupError,    model, maxScale, camPos, fovTan, screenHeight);
    float parentPx = projectGroupErrorPx(c.parentGroupSphere, c.parentGroupError, model, maxScale, camPos, fovTan, screenHeight);
    return (ownPx <= errorThreshPx) && (parentPx > errorThreshPx);
}
```
- **Per-entity `Component::LodSettings` support:**
  - `disableLod == true` (or `minLod == 0 && maxLod == 0`) → force `lodLevel == 0` (leaf clusters only!).
  - `minLod` / `maxLod` → clamp cut level range cleanly (`c.lodLevel >= minLod && c.lodLevel <= maxLod`, or root if `maxLevel < minLod`).
  - `lodBias` → scales `errorThreshPx` exponentially (`errorThreshPx *= exp2(-lodBias)`).
  - `neverCull`, `cullScreenRadius`, `shadowCullScale` → exact same 3-tier omnidirectional culling (`Visible` / `ShadowOnly` / `FullyCulled`) as before!

---

## 4. Core GPU Data Layouts & Strict ABI Contracts

All structs use Vulkan `scalar` block layout (`GL_EXT_scalar_block_layout`) with C++ `static_assert` verification.

### 4.1 `Vertex::Skeleton` (`96 B`, `src/core/Vertex.hpp`)
Extends LynnEngine's 64-byte `Vertex::Mesh` with 4 bone indices + 4 normalized bone weights:
```cpp
namespace Lynn::Vertex {
    struct Skeleton {
        glm::vec3  position{0.0f};                  // offset  0 (12 B)
        glm::vec3  normal{0.0f, 1.0f, 0.0f};        // offset 12 (12 B)
        glm::vec4  tangent{1.0f, 0.0f, 0.0f, 1.0f}; // offset 24 (16 B)
        glm::vec4  color{1.0f};                     // offset 40 (16 B)
        glm::vec2  texCoord{0.0f};                  // offset 56 ( 8 B)
        glm::ivec4 bones{0, 0, 0, 0};               // offset 64 (16 B)
        glm::vec4  weights{0.0f, 0.0f, 0.0f, 0.0f}; // offset 80 (16 B)
    };
    static_assert(offsetof(Skeleton, bones)   == 64);
    static_assert(offsetof(Skeleton, weights) == 80);
    static_assert(sizeof(Skeleton)            == 96);
}
```
- **Output of GPU Skinning:** Standard 64-byte `Vertex::Mesh`! Therefore **every `.rchit` / `.rahit` shader is 100% shared** between static meshes, deformed meshes, and skinned skeletons!

### 4.2 `ClusterDagNodeGpu` (`80 B`) — Immutable Per-Cluster Metadata
Stored in a global `ClusterDagNodeBuffer` SSBO (`uClusterNodes`, bound to compute cut + skinning + RT Set 0):
```cpp
struct ClusterDagNodeGpu {
    glm::vec4 ownGroupSphere{0.0f};      // offset  0 (16 B): xyz=center, w=radius
    glm::vec4 parentGroupSphere{0.0f};   // offset 16 (16 B): xyz=center, w=radius
    float     ownGroupError{0.0f};       // offset 32 ( 4 B): 0.0 for leaf clusters
    float     parentGroupError{1e30f};   // offset 36 ( 4 B): FLT_MAX for root cluster
    uint64_t  vertexAddress{0u};         // offset 40 ( 8 B): BDA -> Vertex::Mesh[] or Vertex::Skeleton[] (local 0..63)
    uint64_t  indexAddress{0u};          // offset 48 ( 8 B): BDA -> uint8_t[] micro-indices (3 * triCount)
    uint64_t  clasOrTemplateAddr{0u};    // offset 56 ( 8 B): Static Triangle-CLAS addr OR Cluster Template addr!
    uint32_t  vertexCount{0u};           // offset 64 ( 4 B): 1..64
    uint32_t  triangleCount{0u};         // offset 68 ( 4 B): 1..64
    uint32_t  lodLevel{0u};              // offset 72 ( 4 B): 0..7 (for Cluster-DAG LOD heatmap!)
    uint32_t  sourceVertMapOffset{INVALID_INDEX}; // offset 76 (4 B): optional mapping -> original vertex idx (for DeformPackage!)
};
static_assert(sizeof(ClusterDagNodeGpu) == 80);
```

### 4.3 `DynamicClusterHeaderGpu` (`24 B`) — Live RT Shader Lookup for Skinned & Deformed Clusters
How `.rchit` / `.rahit` / `rayQueryEXT` resolves ANY hit in **O(1)** via `gl_ClusterIDNV` with ZERO branching across static, deformed, and skinned meshes:
- **Static `MeshComponent` & Rigid Bone-Attached `SkeletonMesh`:**
  `VkClusterAccelerationStructureBuildTriangleClusterInfoNV::clusterID = globalDagClusterId` (bit 31 = `0`).
  In `.rchit`: reads `uClusterNodes.nodes[clusterId]` directly (`vertexAddress` + `indexAddress`)!
- **Dynamic Skinned `SkeletonMesh` & Deformed `DeformPackage`:**
  Template has `clusterID = 0`; during `INSTANTIATE_TRIANGLE_CLUSTER_NV`, GPU sets `clusterIdOffset = 0x80000000u | dynamicClusterSlot` (bit 31 = `1`)!
  In `.rchit`:
  ```glsl
  uint rawClusterId = uint(gl_ClusterIDNV);
  uint64_t vAddr;
  uint64_t iAddr;
  uint clusterLodLevel;
  if ((rawClusterId & 0x80000000u) == 0u) {
      ClusterDagNode cn = uClusterNodes.nodes[rawClusterId];
      vAddr = cn.vertexAddress;
      iAddr = cn.indexAddress;
      clusterLodLevel = cn.lodLevel;
  } else {
      DynamicClusterHeader dh = uDynamicClusters.headers[rawClusterId & 0x7FFFFFFFu];
      vAddr = dh.vertexAddress;   // Skinned or Deformed Frame Vertex::Mesh[0..63] BDA!
      iAddr = dh.indexAddress;    // Immutable 8-bit micro-indices BDA!
      clusterLodLevel = dh.lodLevel;
  }
  ```
- **8-Bit Micro-Index Fetch + `VK_KHR_ray_tracing_position_fetch`:**
  - Read 3 packed bytes from `IndexByteRef(iAddr)` for `gl_PrimitiveID` → `i0, i1, i2 ∈ [0..63]`.
  - Read `gl_HitTriangleVertexPositionsEXT[0..2]` directly from RT hardware for `worldPos`, geometric normal, and Ray-Cone triangle world area — skipping 36 bytes of `v0/v1/v2.position` memory fetches!
  - In inline shadow `rayQueryEXT` (`lynnTraceShadowVisibility`), alpha-tested shadow rays resolve `rayQueryGetIntersectionClusterIdNV(rq, false)` (or `clusterId` via `GL_NV_cluster_acceleration_structure` ray-query built-in) to sample exact UVs from the active cluster's micro-indices!

### 4.4 `GeometryInfo` (`64 B` — Slimmer & Cleaner Than Before!)
```cpp
constexpr uint32_t GEO_FLAG_HAS_TEMPLATE    = 1u << 0; // Built with Cluster Templates (Deformable / Skeleton)
constexpr uint32_t GEO_FLAG_SKELETON_SKINNED = 1u << 1; // Vertex stream is Vertex::Skeleton (96 B)

struct GeometryInfo {
    glm::vec4 boundingSphere{0.0f};      // offset  0 (16 B): xyz=local center, w=local radius
    uint32_t  clusterOffset{0u};         // offset 16 ( 4 B): First ClusterDagNodeGpu in uClusterNodes[]
    uint32_t  clusterCount{0u};          // offset 20 ( 4 B): Total clusters across all DAG levels
    uint32_t  leafClusterCount{0u};      // offset 24 ( 4 B): Clusters at level 0
    uint32_t  maxDagLevel{0u};           // offset 28 ( 4 B): 0 for single-cluster meshes
    uint64_t  staticSingleBlasAddr{0u};  // offset 32 ( 8 B): Pre-built Cluster-BLAS for 1-level/tiny static meshes!
    uint32_t  flags{0u};                 // offset 40 ( 4 B): GEO_FLAG_*
    uint32_t  sourceVertexCount{0u};     // offset 44 ( 4 B): Original un-split vertex count (for DeformPackage)
    uint32_t  sourceIndexCount{0u};      // offset 48 ( 4 B)
    float     cullScreenRadius{0.0f};    // offset 52 ( 4 B): Asset-level cull fraction (0 = never auto-cull)
    float     lodErrorBias{1.0f};        // offset 56 ( 4 B): Asset-level screen-pixel error threshold multiplier
    uint32_t  _pad0{0u};                 // offset 60 ( 4 B)
};
static_assert(sizeof(GeometryInfo) == 64);
```

### 4.5 Unified Renderable Instance Table (`Mesh`, `208 B` — Covers `Mesh` AND `SkeletonMesh`!)
By adding just `skeletonId` and `nodeIndex` (16 bytes) to `Core::Mesh`, **BOTH `Component::Mesh` AND `Component::SkeletonMesh` share one unified RT Set 0 binding (`uMeshes`), one SBT, one `Material`, one `LodSettings`, and one `.rchit` shader path!**

```cpp
constexpr uint32_t MESH_FLAG_CAST_SHADOW  = 1u << 0;
constexpr uint32_t MESH_FLAG_STATIC       = 1u << 1;
constexpr uint32_t MESH_FLAG_ALPHA_TESTED = 1u << 2;
constexpr uint32_t MESH_FLAG_TWO_SIDED    = 1u << 3;
constexpr uint32_t MESH_FLAG_IS_SKELETON  = 1u << 4; // Owned by Component::SkeletonMesh
constexpr uint32_t MESH_FLAG_DEFORMABLE   = 1u << 5; // Driven by DeformPackage

struct Mesh {
    Material material{};                      // offset   0 (144 B)
    uint32_t transformId{0u};                 // offset 144 (  4 B)
    uint32_t pipelineId{0u};                  // offset 148 (  4 B)
    uint32_t geometryInfoId{0u};              // offset 152 (  4 B)
    uint32_t valid{0u};                       // offset 156 (  4 B)
    uint32_t localTransformId{0u};            // offset 160 (  4 B): MeshTransform slot (0 = identity)
    uint32_t flags{MESH_FLAG_CAST_SHADOW};    // offset 164 (  4 B)
    uint32_t visibilityMask{0xFFu};           // offset 168 (  4 B)
    uint32_t lodClampAndFlags{0x00000700u};   // offset 172 (  4 B): b0=minLod, b1=maxLod(7), b2=lodFlags
    float    lodBias{0.0f};                   // offset 176 (  4 B)
    float    cullScreenRadius{-1.0f};         // offset 180 (  4 B)
    float    shadowCullScale{0.35f};          // offset 184 (  4 B)
    uint32_t skeletonSlot{INVALID_INDEX};     // offset 188 (  4 B): SkeletonBuffer slot (INVALID_INDEX for non-skeleton)
    uint32_t boneNodeIndex{INVALID_INDEX};    // offset 192 (  4 B): UINT32_MAX = skinned, else rigid bone attachment!
    uint32_t ptlasPartition{0u};              // offset 196 (  4 B): Assigned PTLAS partition index
    uint32_t _pad0{0u};                       // offset 200 (  4 B)
    uint32_t _pad1{0u};                       // offset 204 (  4 B)
};
static_assert(sizeof(Mesh) == 208);
```
- **Skeleton GPU Buffers (1:1 Parity with LuEngine `SkeletonInstance.hpp`):**
  - `NodePose` (`48 B`: `quat rotation`, `vec4 position`, `vec4 scale`) — identical CPU/TripleBuffer/GPU layout.
  - `SkeletonNodeGpu` (`80 B`: `mat4 inverseBind`, `int32_t parent`, `uint32_t isBone`, `pad[2]`) — uploaded once per `SkeletonAsset`.
  - `SkeletonUpload` (`16 B`: `slot`, `assetId`, `nodeCount`, `firstPose`).
  - `SkeletonInstance` (`2 * MAX_BONES_PER_SKELETON * sizeof(mat4)` = `16 KB` for `MAX_BONES_PER_SKELETON = 128u`):
    - `[0 .. 127]` = `skin[i] = nodeGlobal[i] * inverseBind[i]` (consumed by `skeleton_skin_clusters.comp`)
    - `[128 .. 255]` = `node[i] = nodeGlobal[i]` (consumed by GPU PTLAS instance build for rigid `nodeIndex != UINT32_MAX` attachments!)
  - `MAX_SKELETONS = 2048u`, `MAX_SKELETON_ASSETS = 128u`, `MAX_SKELETON_POSES_PER_FRAME = MAX_SKELETONS * 64u`.

---

## 5. CLAS Execution Pipeline: Static, Deformable & Skinned Crowd Scaling

### 5.1 Static `MeshComponent` & Rigid Bone Attachments (`ClasPackage`)
1. **Asset Registration (Batched Async GPU Build in Stage 3A):**
   - `ClusterDagBuilder` runs on the ECS/loader thread (zero Render Thread stall!) and sends `EcsRequest::RegisterClusterGeometry`.
   - Stage 3A builds all DAG clusters' **Static Triangle-CLAS** in a single indirect call (`OP_TYPE_BUILD_TRIANGLE_CLUSTER_NV`, `OP_MODE_IMPLICIT_DESTINATIONS_NV` into a VMA-backed CLAS pool arena, or `COMPUTE_SIZES` + compact sub-allocation via `BufferRanges<uint8_t>` aligned to `clasProps.clusterByteAlignment`!).
   - For single-level / tiny meshes (`maxDagLevel == 0`, e.g., cubes, quads, low-poly props), Stage 3A immediately builds ONE permanent shared Cluster-BLAS (`staticSingleBlasAddr`) — **0.00 ms** per-frame Cluster-BLAS cost forever!
2. **Per-Frame / On-Camera-Move Cluster-DAG Cut (Stage 4A):**
   - For multi-level static `MeshComponent` instances (whenever camera moves/zooms past threshold OR mesh/transform changes):
     - `clas_cut_static.comp` evaluates `isClusterInCut()` across the instance's DAG clusters, appends active pre-built static Triangle-CLAS `VkDeviceAddress`es into a flat per-frame cluster-reference buffer, and writes one `VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV` entry per visible multi-level instance.
     - One single `vkCmdBuildClusterAccelerationStructureIndirectNV` (`OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV`, `OP_MODE_IMPLICIT_DESTINATIONS_NV`) builds **ALL** active static Cluster-BLASes in parallel on the GPU in microseconds!
   - **Static Camera Fast Path:** When the camera is stationary and no static meshes changed, Stage 4A skips completely (`0.00 ms`!) and PTLAS keeps its existing static partitions untouched!

### 5.2 Migrating `DeformPackage` (Water & Cloth) 100% to CLAS Cluster Templates
All KHR BLAS code in `DeformPackage` and `AccelerationStructurePackage` is replaced by **CLAS Templates**:
1. **At `AttachDeformer`:**
   - Ensure the target geometry's DAG clusters have **Cluster Templates** built once (`OP_TYPE_BUILD_TRIANGLE_CLUSTER_TEMPLATE_NV`).
   - Allocate double-buffered deformed vertex slices (`outVertexBuffers_[frameIndex]`) matching the original source vertex count (so `DeformPipe` shaders, `subrangeOffset`, `subrangeCount`, `gridDims`, `auxBuffer`, and `deform_normals_accum/finish` work **100% unchanged**!).
2. **Per Frame (Stage 2 → Stage 3B):**
   - Stage 2 runs `DeformPipe` passes + optional auto-normals exactly as today into `outVertexBuffers_[frameIndex]`.
   - A tiny compute scatter (`deform_gather_clusters.comp`) runs the Cluster-DAG cut on the deformable mesh, gathers each active cluster's `<= 64` deformed `Vertex::Mesh`es using `sourceVertMap` into the per-frame dynamic cluster vertex arena, writes `DynamicClusterHeaderGpu` + `VkClusterAccelerationStructureInstantiateClusterInfoNV` (setting `clusterIdOffset = 0x80000000u | dynClusterSlot`).
   - Stage 3B executes **one batched `INSTANTIATE_TRIANGLE_CLUSTER_NV`** + **one batched `BUILD_CLUSTERS_BOTTOM_LEVEL_NV`** (shared with Skinned Skeletons!).
   - **Result:** `deform_showcase.exe` keeps 100% of its Gerstner water, Wave-PDE ripples, subrange banners, and auto-normals, while gaining continuous Cluster-DAG LOD and eliminating 100% of KHR BLAS refit code!

### 5.3 High-Performance Skinned `SkeletonMesh` Pipeline (Unique-Pose Crowd Scaling)

```mermaid
flowchart TD
    ECS["ECS Thread (Multi-Threaded Flecs)\nAnimationStateMachine::update() -> TripleBuffer<SkeletonPoseSnapshot>"]
    S0["Stage 0: Staging Uploads\nUpload SkeletonUpload[] + NodePose[] (only animated/dirty skeletons)"]
    S1["Stage 1: GPU Pose Compute (skeleton_pose.comp)\n1 workgroup (128 threads) per updated skeleton\nComputes skin[0..127] and node[0..127] in SkeletonBuffer[frameIndex]"]
    S2A["Stage 2A: Pre-Skinning Cluster-DAG Cut & Staggered Rate Scheduler\n(skeleton_lod_cut.comp)\n- Omnidirectional screen-space diameter + 3-tier cull (Visible/ShadowOnly/Culled)\n- Distance-adaptive update stride: Near=1, Mid=2, Far=4 frames\n  (skips skinning & CLAS on culled or staggered-off frames!)\n- For updating skeletons: walks Cluster-DAG & appends ONLY active clusters\n  to SkinWorklist[] + InstantiateClusterInfo[] + ClusterBlasInfo[]"]
    S2B["Stage 2B: Indirect GPU Cluster Skinning (skeleton_skin_clusters.comp)\nvkCmdDispatchIndirect (1 workgroup of 64 threads per ACTIVE cluster!)\n- Skins position, normal, tangent via 4-bone LBS from SkeletonBuffer\n- Writes compact 64B Vertex::Mesh into PersistentSkinnedArena[slotPing]\n- Writes DynamicClusterHeaderGpu (bit31 | dynClusterSlot)"]
    S3B["Stage 3B: Batched Indirect CLAS Instantiate + Cluster-BLAS Build\n1. vkCmdBuildClusterAccelerationStructureIndirectNV (INSTANTIATE_TRIANGLE_CLUSTER_NV)\n2. Barrier (ACCEL_WRITE -> ACCEL_READ)\n3. vkCmdBuildClusterAccelerationStructureIndirectNV (BUILD_CLUSTERS_BOTTOM_LEVEL_NV)\n   (writes persistent Cluster-BLAS addr into SkeletonMeshRuntime[id].activeBlasAddr)"]
    S4["Stage 4: GPU PTLAS Build (VK_NV_partitioned_acceleration_structure)\n- Static partitions: untouched unless static mesh/cut changed!\n- Dynamic/Deform + Skeleton partitions: WRITE_INSTANCE_NV\n  * Skinned SkeletonMesh -> activeBlasAddr (reused cleanly on staggered-off frames!)\n  * Rigid nodeIndex != UINT32_MAX -> staticSingleBlasAddr * skeleton.node[nodeIndex]"]
    S5["Stage 5: vkCmdTraceRaysKHR (SER + gl_ClusterIDNV + Position Fetch + Ray Cones)"]

    ECS --> S0 --> S1 --> S2A --> S2B --> S3B --> S4 --> S5
```

#### Zero-Race Staggered Update Buffer Management (SyncVal-Proof!)
Why staggered updates (`stride = 1 / 2 / 4` frames) need careful double-buffered slot ownership:
- Suppose Skeleton `S` updates on Frame 0 (writing into its **Bank A** skinned vertices + **Bank A** Cluster-BLAS), skips Frame 1, and skips Frame 2.
- On Frame 1, Frame 0 may still be reading **Bank A** in RT — and Frame 1 ALSO reads **Bank A** in RT (`READ` + `READ` = **zero hazard!**).
- On Frame 4 (next scheduled update for `S`), `S` toggles to **Bank B** (`bank = 1 - prevBank`). Because `S` last wrote **Bank B** at least `>= 2` frames ago (and `inFlightFences[frameIndex]` has signaled!), **Bank B** is guaranteed 100% GPU-idle before compute writes to it!
- **Pool Sizing (Zero Fragmentation, Predictable VRAM):**
  - Each live skinned `SkeletonMesh` slot owns a lightweight `SkeletonClasState` record (`prevBank`, `bankBlasAddr[2]`, `bankDynClusterBase[2]`, `lastUpdateStride`, `lastLodLevel`).
  - Dynamic skinned vertices & dynamic CLAS outputs live in **3-bank ring-buffered arenas** (or **2 persistent banks per active slot sized to its actual active cluster budget**; Wait: **4-frame ring arena** with `stride <= 4` is even simpler and dramatically more VRAM-efficient!):
    - Let's verify the **N-ring arena invariant** (`kSkinnedRingFrames = 5`, matching `maxStride (4) + MAX_FRAMES_IN_FLIGHT (2) - 1 = 5`):
      - Every frame `frameCounter`, ALL active updating skeletons allocate sequentially via atomic GPU counters from **Ring Slot `r = frameCounter % 5`** (skinned vertex arena, dynamic CLAS arena, dynamic Cluster-BLAS arena, and `DynamicClusterHeader` slice)!
      - Any skeleton updating at `stride = 1, 2, or 4` frames keeps pointing its `activeBlasAddr` and `DynamicClusterHeader` indices at the Ring Slot where it last updated — which is guaranteed to be **at most 3 frames old** while the GPU is executing `frameCounter` (and at most 4 frames old before `inFlightFences` retires `frameCounter - 1`)!
      - Because Ring Slot `(frameCounter % 5)` was last written **5 frames ago**, NO live skeleton (`maxStride = 4`) and NO in-flight RT frame (`MAX_FRAMES_IN_FLIGHT = 2`) can possibly still reference it!
      - **Result:**
        - **100% GPU-driven atomic bump allocation** (zero CPU free-list fragmentation, zero per-skeleton worst-case LOD0 over-allocation!).
        - **500 animated characters** averaging ~1,000 active skinned vertices each = only `~32 MB` per ring slot (`~160 MB` total across 5 ring slots on an 8 GB RTX 2060 SUPER!), scaling effortlessly to 500–1,000+ animated skeletons!
        - **Mathematically 100% SyncVal-clean!**

---

## 6. 100% `VK_NV_partitioned_acceleration_structure` (PTLAS) Design

Replaces the legacy `VkAccelerationStructureKHR` TLAS completely:
- **Partition Layout:**
  - `kStaticPartitionCount = 64u` (`Partitions 0 .. 63`): Static `Component::Mesh` (`Component::Static`) assigned spatially by world-position hash `(floor(x / cellSize), floor(z / cellSize)) & 63` (or balanced bucket).
    - When static geometry is added/removed or camera movement triggers a static Cluster-DAG cut change in partition `p`, ONLY dirty static partitions emit `VK_PARTITIONED_ACCELERATION_STRUCTURE_OP_TYPE_WRITE_INSTANCE_NV` commands! Unchanged static partitions are preserved verbatim by `vkCmdBuildPartitionedAccelerationStructuresNV` (`srcAccelerationStructureData -> dstAccelerationStructureData`)!
  - `kDynamicMeshPartition = 64u`: Dynamic non-static `Component::Mesh` & `DeformPackage` instances.
  - `kSkeletonPartition = 65u`: All `Component::SkeletonMesh` instances (both skinned Cluster-BLASes AND rigid bone-attached static Cluster-BLASes).
  - Total `partitionCount = 66u` (well within `ptlasProps.maxPartitionCount`).
- **Double-Buffered PTLAS Storage (`MAX_FRAMES_IN_FLIGHT = 2`):**
  - `ptlasBuffers_[0]` and `ptlasBuffers_[1]` (`VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT`), plus per-frame `ptlasScratch_[frameIndex]` and indirect op buffers (`VkBuildPartitionedAccelerationStructureIndirectCommandNV` + `VkPartitionedAccelerationStructureWriteInstanceDataNV[]`).
  - On Frame `f`, `srcAccelerationStructureData = ptlasInitialized_[1 - f] ? ptlasBuffers_[1 - f].address : 0` and `dstAccelerationStructureData = ptlasBuffers_[f].address`, preceded by an `ACCEL_BUILD_WRITE -> ACCEL_BUILD_READ` barrier on the single graphics queue so Frame `f`'s PTLAS inherits all unchanged static partitions from Frame `1 - f` cleanly with zero SyncVal hazards!
- **Instance Custom Index & Visibility Masks:**
  - `instanceID` = `meshId` (24-bit index into unified `uMeshes[]`, read in `.rchit` as `gl_InstanceCustomIndexEXT`).
  - `instanceContributionToHitGroupIndex` = `pipeId * NUM_RAY_TYPES` (selects registered `MeshPipe` or `SkeletonPipe` hit group in unified SBT!).
  - `instanceMask` = 8-bit omnidirectional visibility mask (`LYNN_VIS_PRIMARY | LYNN_VIS_REFLECTION | LYNN_VIS_SHADOW`, updated for Shadow-Only / Culled tiers!).
  - **Rigid Bone Attachment in `ptlas_build_instances.comp`:**
    ```glsl
    mat4 model = transforms[m.transformId].model * transforms[m.localTransformId].model;
    if ((m.flags & MESH_FLAG_IS_SKELETON) != 0u && m.boneNodeIndex != INVALID_INDEX) {
        uint nodeBase = m.skeletonSlot * 2u * MAX_BONES + MAX_BONES;
        model = model * uSkeletons.mats[nodeBase + m.boneNodeIndex];
    }
    ```
    Zero skinning, zero dynamic CLAS, full 240 Hz bone-accurate sword/helmet tracking!

---

## 7. 1:1 LuEngine Skeleton & Animation API Parity

Strict adherence to LynnEngine's ECS-only architecture (zero `Renderer*` or `AssetManager*` in game/module code; 100% `WorldRenderBridge` + `Channel` + `TripleBuffer`).

### 7.1 `App` & `Lynn::Assets` Registration Surface (`App.hpp`, `ResourceHelpers.hpp`, `ModelLoader.hpp`)
- **Pipelines (Unified SBT — works with any `.rchit` shader, e.g. `shader/mesh_basic.rchit.spv`):**
  ```cpp
  // Both 1-arg (LuEngine parity) and 2-arg (LynnEngine style) overloads on App & Lynn::Assets!
  App& registerSkeletonPipe(const RayTracingMeshPipelineConfig& config);
  App& registerSkeletonPipe(const std::string& name, const RayTracingMeshPipelineConfig& config);
  App& unregisterSkeletonPipe(const std::string& name);
  // Also add 1-arg registerMeshPipe(const RayTracingMeshPipelineConfig& config) for 1:1 LuEngine ergonomics!
  ```
- **Model & Animation Loading (Right-Handed Y-Up, `aiProcess_FlipUVs | aiProcess_CalcTangentSpace | aiProcess_LimitBoneWeights`):**
  ```cpp
  // Exact LuEngine signature + defaults:
  flecs::entity Assets::loadSkeletonModel(
      flecs::world& world,
      const std::string& name,
      const std::string& filePath,
      const std::string& prefix = "Skeleton::",
      const std::string& pipelineName = "SkeletonPipe::Simple",
      float bakeFrameRate = 30.0f);

  // Extra convenience for separate animation-only files (e.g., Mixamo / split glTF clips):
  uint32_t Assets::loadSkeletonAnimations(
      flecs::world& world,
      const std::string& skeletonName,
      const std::string& filePath,
      float bakeFrameRate = 30.0f,
      const std::string& clipPrefix = "");

  // Node lookup for rigid bone attachments (swords, helmets, shields):
  uint32_t Assets::skeletonNode(
      const flecs::world& world,
      const std::string& skeletonName,
      const std::string& nodeName);

  // Extended Assets::unloadModel(world, prefabName) cleans up meshGeometries, skeletonGeometries,
  // textures, AND skeletonAsset with 0 VMA leaks!
  ```
  Corresponding fluent `App::loadSkeletonModel(...)` and `App::loadSkeletonAnimations(...)` methods forward directly to `Lynn::Assets::*`.

### 7.2 Components & Flecs Modules (Exact LuEngine Semantics)
- **`src/core/component/Skeleton.hpp`:**
  - `Component::Skeleton { flecs::entity asset; }`
  - `Component::SkeletonMesh`:
    ```cpp
    struct SkeletonMesh {
        flecs::entity mesh{};
        flecs::entity pipeline{};
        uint32_t      nodeIndex{UINT32_MAX}; // UINT32_MAX = skinned, else rigid bone attachment
        bool          castShadows{true};
        bool          alphaTested{false};
        bool          twoSided{false};
        uint8_t       visibilityMask{0xFFu};
    };
    ```
    *(Aggregate-compatible with LuEngine `{geometry, pipeline, nodeIndex}` and designated initializers!)*
  - `Module::Skeleton`: order-independent Flecs 4.1 dirty-tag observers (`SkeletonGpuDirty`, `SkeletonMeshGpuDirty`), observes `Transform`, `TransformGpu`, `MeshTransform`, `Static`, AND `Component::LodSettings` (on either parent `Skeleton` or child `SkeletonMesh`!), flushes `CreateSkeleton` in `EcsRequestSkeleton3D` (strictly before `EcsRequestObjects3D`!), flushes `CreateSkeletonMesh` in `EcsRequestObjects3D`, idempotent `OnRemove` emits `DestroySkeleton` / `DestroySkeletonMesh`.
- **`src/core/AnimationLibrary.hpp` & `src/core/component/AnimationStateMachine.hpp`:**
  - Direct port of LuEngine's lock-free `AnimationLibrary` (owned per-world inside `WorldRenderBridge` so future Dual-World Loading stays isolated!), `SkeletonAsset`, baked `AnimationClip`, `AnimationMask` (`createMaskFromNode`), `AnimationGraph`, `AnimationGraphBuilder` (`clip`, `blend1D`, `layer`, `start`, `build`), `Component::AnimationStateMachine` (`create`, `findState`, `findParam`, `setParam`, `setState`, `crossFade`, `activeState`, `isFading`, `isFinished`, `stateTime`, `update`), and `Module::AnimationStateMachine` (`SkeletonPoseBegin` → multi-threaded `AnimationStateMachineUpdate` → `SkeletonPosePublish` into `TripleBuffer<SkeletonPoseSnapshot>`!).
- **`src/core/modul/EcsRequestPhaseModule.hpp`:**
  Insert `EcsRequestSkeleton3D` right after `EcsUpdateMeshTransform3D` and before `EcsRequestObjects3D` (identical to LuEngine!).
- **`src/core/Channel.hpp`:**
  Add `RegisterClusterGeometry` (unifies static & skeleton Cluster-DAG registration), `RegisterSkeletonAsset`, `UnregisterSkeletonAsset`, `CreateSkeleton`, `DestroySkeleton`, `CreateSkeletonMesh`, `DestroySkeletonMesh` (`RegisterSkeletonPipe` / `UnregisterSkeletonPipe` reuse `RegisterMeshPipe` / `UnregisterMeshPipe` seamlessly!).

---

## 8. Shader Upgrades: SER, Position Fetch, `gl_ClusterIDNV` & Debug Heatmaps

1. **`shader/raygen_default.rgen` (`GL_NV_shader_invocation_reorder`):**
   - Replace direct `traceRayEXT(...)` with:
     ```glsl
     hitObjectNV hObj;
     hitObjectTraceRayNV(hObj, uTlas, gl_RayFlagsNoneEXT, rayMask,
                         LYNN_RAY_TYPE_RADIANCE, LYNN_NUM_RAY_TYPES, LYNN_RAY_TYPE_RADIANCE,
                         rayOrigin, 0.001, rayDir, uCamera.camRight.w, 0);
     // Coherence hint: group rays by (hit/miss, pipeId, isSkinned) for Ada/Blackwell+ HW SER (zero-cost on Turing)
     uint hint = hitObjectIsHitNV(hObj)
         ? ((hitObjectGetShaderBindingTableRecordIndexNV(hObj) & 0x3Fu) | ((hitObjectGetInstanceCustomIndexNV(hObj) & 1u) << 6u))
         : 0xFFu;
     reorderThreadNV(hObj, hint, 8u);
     hitObjectExecuteShaderNV(hObj, 0);
     ```
2. **`shader/lynn_rt_common.glsl` (`GL_NV_cluster_acceleration_structure` + `GL_EXT_ray_tracing_position_fetch`):**
   - Fetch exact triangle vertices via `gl_ClusterIDNV` (bit 31 selects static `uClusterNodes[]` vs dynamic `uDynamicClusters[]`) + 8-bit micro-index lookup.
   - Fetch local triangle positions directly from RT cores via `gl_HitTriangleVertexPositionsEXT[0..2]` (eliminating 36 B of vertex-buffer position reads per hit!).
   - Keep 100% of existing 16× Anisotropic Ray-Cone UV gradients, 8-slot `ProcTex` PBR BRDF, and `64 B` `RayPayload` unchanged!
3. **Upgraded `LodDebugMode` (`PipelineConfig.hpp` & `lynn_rt_common.glsl`):**

| Mode | Name | Visual Meaning |
|---|---|---|
| `0` | `Off` | Normal PBR + Hardware Ray Tracing |
| `1` | `ClusterDagLodLevel` | Continuous per-cluster DAG depth gradient across the *same* mesh (`Level 0 = Emerald Green` → `L1 = Yellow` → `L2 = Orange` → `L3 = Red` → `L4+ = Magenta`) |
| `2` | `ClusterIdColor` | Deterministic vivid hash color per `gl_ClusterIDNV` visualizing individual ≤64-tri RTX Mega Geometry meshlets |
| `3` | `RayConeMipLevel` | Ray-Cone texture mip heatmap (`Mip 0 = Blue` → `Green` → `Yellow` → `Mip 6+ = Red`) |
| `4` | `SkeletonUpdateRate` | Live crowd scaling visualizer: `1-frame = Green`, `2-frame = Yellow`, `4-frame = Orange`, `Rigid Bone-Attached = Cyan`, `Static/Non-Skeleton = Neutral Gray` |

4. **Expanded Async GPU Telemetry (`ClasLodStats`):**
   Zero-stall readback from retired per-frame atomic counter buffer printing:
   `CLAS:[Clust:N StaticB:N SkelSkin:N (1f/2f/4f:a/b/c) S:n C:n]` alongside `GPU: X.XXms (Up:.. Pose:.. Def:.. Skin:.. CLAS:.. PTLAS:.. RT:.. Tone:..)`.

---

## 9. Frame Graph, Exact Sync2 Barriers & SyncVal Proof

| Stage | GPU Work | Output Barrier (`vkCmdPipelineBarrier2`) |
|---|---|---|
| **Stage 0** | Staging uploads: Transforms, Meshes, Cluster-DAG geometry chunks, Textures, `DeformTargetGpu`/Aux, `SkeletonUpload` + `NodePose` | `TRANSFER_WRITE → COMPUTE_READ \| COMPUTE_WRITE \| ACCEL_BUILD_READ` |
| **Stage 1** | Compute transfers: `transform_transfer.comp`, `mesh_transfer.comp`, **`skeleton_pose.comp`** | `COMPUTE_WRITE → COMPUTE_READ` |
| **Stage 2A** | Compute Deformation (`DeformPipe` + auto-normals) + **Pre-Skinning `skeleton_lod_cut.comp`** + **`deform_gather_clusters.comp`** | `COMPUTE_WRITE → COMPUTE_READ \| DRAW_INDIRECT_READ` |
| **Stage 2B** | Indirect GPU Cluster Skinning (**`skeleton_skin_clusters.comp`** via `vkCmdDispatchIndirect`) + Static Cluster-DAG Cut (`clas_cut_static.comp`) | `COMPUTE_WRITE → ACCEL_BUILD_READ \| RT_SHADER_READ \| DRAW_INDIRECT_READ` |
| **Stage 3A** | Static Asset CLAS & Template Builds (`BUILD_TRIANGLE_CLUSTER_NV` / `BUILD_TRIANGLE_CLUSTER_TEMPLATE_NV` + 1-level static Cluster-BLASes) | `ACCEL_BUILD_WRITE → ACCEL_BUILD_READ` |
| **Stage 3B** | Dynamic CLAS Instantiation (`INSTANTIATE_TRIANGLE_CLUSTER_NV` for Skinned + Deformed) → barrier → Batched Cluster-BLAS Build (`BUILD_CLUSTERS_BOTTOM_LEVEL_NV` for Static DAG Cuts + Skinned + Deformed) | `ACCEL_BUILD_WRITE → ACCEL_BUILD_READ \| COMPUTE_READ` |
| **Stage 4** | **`ptlas_build_instances.comp`** (static dirty partitions + dynamic/deform + skinned & rigid-attached skeletons) → **`vkCmdBuildPartitionedAccelerationStructuresNV`** | `ACCEL_BUILD_WRITE \| COMPUTE_WRITE → RT_SHADER_READ \| HOST_READ` |
| **Stage 5** | **`vkCmdTraceRaysKHR`** (SER + `gl_ClusterIDNV` + Position Fetch + Ray Cones + inline shadows) | `RT_SHADER_WRITE → COMPUTE_READ \| FRAGMENT_READ` |
| **Stage 6** | Bloom + ACES ToneMap + FXAA 3.11 + Swapchain Present | Present |

### SyncVal Hazard Proof Checklist
1. **Static CLAS & Templates:** Written once in Stage 3A before any PTLAS instance references them; never mutated afterward; freed only via `DeferredDeletionQueue` after `MAX_FRAMES_IN_FLIGHT` fence waits.
2. **Skinned / Deformed Ring Arenas (`kSkinnedRingFrames = 5`):** With `maxUpdateStride = 4` and `MAX_FRAMES_IN_FLIGHT = 2`, a ring slot written on `frameCounter` is never reused until `frameCounter + 5`, strictly after both the max-stride stagger lifetime and fence retirement. **Zero WAR/WAW hazards.**
3. **Double-Buffered `SkeletonBuffer[frameIndex]` & `PTLAS[frameIndex]`:** Frame `f` waits on `inFlightFences[f]` before writing; Frame `f`'s PTLAS read from `PTLAS[1 - f]` (`srcAccelerationStructureData`) is ordered after Frame `1 - f`'s PTLAS build via single-queue `ACCEL_BUILD_WRITE → ACCEL_BUILD_READ` and concurrent only with Frame `1 - f`'s RT read (`READ + READ` = zero hazard).
4. **Indirect Dispatch & Indirect CLAS Count Buffers:** Strictly per-frame (`[MAX_FRAMES_IN_FLIGHT]`) with `COMPUTE_WRITE → DRAW_INDIRECT_READ | ACCEL_BUILD_READ`.

---

## 10. Phased Implementation & Verification Plan

| Phase | Scope & Key Files | Exit Gate |
|---|---|---|
| **Phase 1: RTX-Native Device, `meshoptimizer` & Core CLAS/PTLAS Primitives** | Update `CMakeLists.txt` (`meshoptimizer`), `PhysicalDevice.cpp`, `Device.cpp` (enable CLAS, PTLAS, SER, PositionFetch, Maintenance1; remove legacy KHR AS procs), `DescriptorPool.cpp` / `DescriptorSet.cpp` (`VK_DESCRIPTOR_TYPE_PARTITIONED_ACCELERATION_STRUCTURE_NV`), `RayTracingPipelinePackage.cpp` (`allowClusterAccelerationStructure = VK_TRUE`), `shader/compile.bat` (`spv1.6`). | Core compiles cleanly; device initializes all 5 required extensions and logs exact `clasProps` & `ptlasProps` on RTX 2060 SUPER. |
| **Phase 2: Watertight Cluster-DAG Builder (`meshoptimizer 1.3`)** | Implement `src/shape/ClusterDagBuilder.hpp/.cpp` supporting both `Vertex::Mesh` (64 B) and `Vertex::Skeleton` (96 B) with spatial meshlets (`≤64v / ≤64t`, 8-bit micro-indices), `meshopt_partitionClusters`, position-welded boundary locks, attribute/bone-weight-preserving simplification, and monotonic group spheres/errors. | Unit/smoke check verifies watertight Cluster-DAGs on procedural shapes, `sample_crystal.obj`, and rigged `Adventurer.gltf` / `King.gltf` / `Imp.glb` / `Puglin.glb`. |
| **Phase 3: Unified `ClasPackage` + `PtlasPackage` + Shader Migration** | Replace `AccelerationStructurePackage` & legacy BLAS/TLAS with `ClasPackage` (static CLAS pool, template pool, per-frame Cluster-BLAS builder, 5-slot dynamic ring arena) + `PtlasPackage` (66-partition PTLAS); upgrade `GeometryPackage` (64 B `GeometryInfo`), `MeshPackage` (208 B `Mesh`), `lynn_rt_common.glsl` (`gl_ClusterIDNV`, `gl_HitTriangleVertexPositionsEXT`, 5 `LodDebugMode`s), and `raygen_default.rgen` (SER). | `hello_world`, `hello_assimp`, `multi_pipe_rt`, `proctex_gallery`, `lynn_demo`, and `lod_showcase` all render on 100% CLAS + PTLAS with 0 SyncVal errors and live Cluster-ID / Cluster-DAG heatmaps! |
| **Phase 4: Migrate `DeformPackage` 100% onto CLAS Cluster Templates** | Switch `DeformPackage` from KHR BLAS refit to Cluster Templates + `deform_gather_clusters.comp` + batched `INSTANTIATE_TRIANGLE_CLUSTER_NV` / `BUILD_CLUSTERS_BOTTOM_LEVEL_NV`. Remove all residual KHR BLAS code. | `deform_showcase.exe` passes visual screenshot inspection & `VK_LAYER_VALIDATE_SYNC=1` with 0 hazards and high FPS on RTX 2060 SUPER. |
| **Phase 5: LuEngine Skeleton & Animation ECS/Asset Parity** | Port `AnimationLibrary.hpp`, `component/Skeleton.hpp`, `component/AnimationStateMachine.hpp`, `SkeletonInstance.hpp`, `EcsRequestSkeleton3D`, `TripleBuffer<SkeletonPoseSnapshot>`, `App/Assets::registerSkeletonPipe`, `loadSkeletonModel`, `loadSkeletonAnimations`, `skeletonNode`, extended `unloadModel`. | Compiles cleanly; LuEngine-style `registerSkeletonPipe` + `loadSkeletonModel` + `AnimationGraphBuilder` + `AnimationStateMachine` code builds verbatim. |
| **Phase 6: GPU Skeleton Pose, Pre-Skinning Cluster-DAG Cut, Staggered Skinning & Rigid Attachments** | Implement `SkeletonPackage` (`skeleton_pose.comp`, `skeleton_lod_cut.comp`, `skeleton_skin_clusters.comp`), integrate Stage 1 / 2A / 2B / 3B / 4 into `RenderScene.cpp`, add `Pose` & `Skin` & `CLAS` & `PTLAS` GPU profiler timestamps and `ClasLodStats` telemetry. | Animated rigged models render with smooth skinning, reflections, shadows, continuous per-cluster LOD, staggered update rates, and rigid bone-attached swords/props. |
| **Phase 7: `skeleton_showcase.exe`, Asset Copy & `rt_soak_test` Phase 7 (`SkeletonClasSoak`)** | Copy `Adventurer.gltf`, `King.gltf`, `Imp.glb`, `Puglin.glb` into `LynnEngine/asset`; build `examples/skeleton_showcase.cpp` (250–500+ animated skeletons, multi-state `AnimationStateMachine` graphs, rigid bone-attached props, interactive `[V]` 5-mode heatmap, `[O]` LOD toggle, `[U]` stagger toggle); add Phase 7 `SkeletonClasSoak` to `rt_soak_test.cpp`; run full `VK_LAYER_VALIDATE_SYNC=1` + screenshot audit across ALL executables! | **0 validation errors, 0 SyncVal hazards, 0 warnings, `VMA alloc delta == 0` across all 7 soak phases, visually verified screenshots of normal + Cluster-ID + Cluster-DAG + Update-Rate heatmaps, and sustained high FPS with 250–500+ animated skeletons on RTX 2060 SUPER!** |
