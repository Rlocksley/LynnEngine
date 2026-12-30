# LynnEngine Procedural Texture & AAA Material Strategy (`ProcTexStrategy.md`)

> **Goal:** Design a general-purpose, AAA-grade procedural texture & PBR material library (`lynn_proctex`) for **LynnEngine** — inspired by `LuEngine/src/proctex/`, upgraded for **hardware ray tracing**, **full AAA material channels** (8 smart channel-packed texture slots including Anisotropy/Tangent Flow, Clearcoat, Specular, AO, Height, Subsurface, HDR Emission, and Detail Normals), **composable authoring** (3-tier C++ API), **8 specialized + general world domains**, and **bespoke stylized packs** that elevate `lynn_demo` ("The Astral Tesseract") to studio-grade fidelity.

---

## 1. Executive Summary & Approved Architectural Decisions

| Decision Axis | Approved Architecture |
|---|---|
| **AAA Material Texture Slots** | **8 smart channel-packed PBR slots** (`Albedo+Alpha`, `Normal`, `ORM [AO/Rough/Metal/Cavity]`, `SpecularColor+Level`, `Anisotropy/TangentFlow`, `SurfaceParams [Height/Clearcoat/Subsurface]`, `Emission [sRGB or FP16 HDR]`, `Detail [NormalXY/Mask/RoughDelta]`) in a **144-byte** cache-aligned GPU `Material` struct (`Mesh = 176 B`, `MeshInstance = 192 B` = exact `3 × 64 B` cache lines). |
| **General Authoring API** | **3-Tier Layered C++20 API**: Tier 1 (Primitives, Noise, SDF Patterns, Substance-grade Image Ops) → Tier 2 (Fluent `MaterialBuilder` Layer Stack with height-blending, weathering, scatter, flow & post-ops) → Tier 3 (Parameterized Domain Family Builders & Curated Presets). |
| **Execution, Precision & Cache** | **Multithreaded tile-parallel CPU synthesis** + **parameter-hashed disk cache** under `asset/texture/proctex/` (PNG for 8-bit maps, compact FP16 binary for HDR sky/emission/height) + **FP16 (`R16G16B16A16_SFLOAT`) support** in `Lynn::Core::TexturePackage` + clean backend seam for future Vulkan Compute generators. |
| **Domain Taxonomy** | **8 Modular Domain Libraries** (`Terrain`, `Botanical`, `Geology`, `Sky`, `City`, `Craft`, `Geometry`, `Stylized`) + optional `Character` module (LuEngine parity), each offering general parameterized family builders alongside specialized presets. |
| **Ray Tracing & `lynn_demo` Integration** | Upgrade `lynn_rt_common.glsl` with **Anisotropic GGX**, **Clearcoat**, **KHR Specular F0 tint**, **RNM Detail Normals**, **Micro-AO**, **Subsurface back-lighting**, and **optional HDR equirectangular Sky texture** via `RtPushConstants`; upgrade `lynn_demo` with bespoke `Stylized::Astral` material suites + add a dedicated `proctex_gallery` showcase executable. |
| **Packaging & ECS Ownership** | Standalone CMake library `lynn_proctex` in `src/proctex/` (pure C++20 synthesis core + thin `ProcTexBridge.hpp` ECS helper registering/unregistering `RegisteredMaterialSet` via `Assets::registerTexture`, `LoadingBarrier`-compatible), default `1024px` (configurable `256–2048px`), optional in-memory-only mode. |

---

## 2. Core Engine Upgrades: 8-Slot AAA Material & FP16 HDR Texture Pipeline

Currently, `Lynn::Component::Material` exposes 5 texture slots (`albedo`, `normal`, `roughness`, `metallic`, `emission`), `Core::Material` is 80 bytes, and `TexturePackage` assumes 4 bytes/pixel (`RGBA8`). To support full AAA PBR + ray-traced shading cleanly without fragmenting descriptor bindings (all textures already live in one bindless `uTextures[]` array), we upgrade the material ABI and texture uploader as follows.

### 2.1 The 8-Slot Smart Channel-Packed Texture Convention

```cpp
namespace Lynn {
    enum class MaterialTextureSlot : uint32_t {
        Albedo        = 0, // VK_FORMAT_R8G8B8A8_SRGB   | RGB = Base Color, A = Opacity / Alpha Cutout
        Normal        = 1, // VK_FORMAT_R8G8B8A8_UNORM  | RGB = Tangent-Space Normal [-1, 1] -> [0, 1]
        Orm           = 2, // VK_FORMAT_R8G8B8A8_UNORM  | R = AO, G = Roughness, B = Metallic, A = Cavity (glTF 2.0 compatible!)
        Specular      = 3, // VK_FORMAT_R8G8B8A8_SRGB   | RGB = Specular F0 Color Tint, A = Specular Level (0.5 = 4% dielectric)
        Anisotropy    = 4, // VK_FORMAT_R8G8B8A8_UNORM  | RG = Tangent-Space Flow Dir [-1, 1], B = Anisotropy Strength, A = Coherence
        SurfaceParams = 5, // VK_FORMAT_R8G8B8A8_UNORM  | R = Height, G = Clearcoat Weight, B = Clearcoat Roughness, A = Subsurface/Translucency
        Emission      = 6, // R8G8B8A8_SRGB or R16G16B16A16_SFLOAT | RGB = Emissive Radiance, A = Pulse Phase / Mask
        Detail        = 7, // VK_FORMAT_R8G8B8A8_UNORM  | RG = Detail Normal XY (Z reconstructed), B = Detail Blend Mask, A = Roughness Delta (0.5 = 0)
        Count         = 8
    };
}
```

> [!TIP]
> **glTF 2.0 & Assimp Zero-Friction Compatibility:** Because Slot 2 (`Orm`) preserves `R = AO, G = Roughness, B = Metallic`, every existing glTF/Assimp metallic-roughness texture loaded by `ModelLoader` works out-of-the-box with zero swizzling! Every slot defaults to `INVALID_INDEX` and gracefully falls back to clean scalar values in `Component::Material` when unbound.

### 2.2 ECS `Component::Material` (`src/core/component/Material.hpp`)

```cpp
namespace Lynn::Component {
    struct Material {
        static constexpr uint32_t MAX_TEXTURES = 8u;

        // 0=Albedo, 1=Normal, 2=ORM, 3=Specular, 4=Anisotropy, 5=SurfaceParams, 6=Emission, 7=Detail
        flecs::entity textures[MAX_TEXTURES]{};

        glm::vec4 albedo{1.0f, 1.0f, 1.0f, 1.0f};        // RGB tint, A = opacity
        glm::vec4 ambient{0.0f, 0.0f, 0.0f, 1.0f};       // RGB ambient, A = aoStrength
        glm::vec4 emission{0.0f, 0.0f, 0.0f, 1.0f};      // RGB emission tint, A = emissionIntensity
        glm::vec4 specularColor{1.0f, 1.0f, 1.0f, 0.5f}; // RGB F0 tint, A = specularLevel (0.5 -> 0.04)

        float roughness{0.5f};
        float metallic{0.0f};
        float ior{1.5f};
        float reflectivity{0.0f};

        float clearcoat{0.0f};
        float clearcoatRoughness{0.1f};
        float anisotropy{0.0f};                          // [-1, 1] brushed / turned streak bias
        float subsurface{0.0f};                          // [0, 1] backlit translucency / SSS weight

        glm::vec2 uvScale{1.0f, 1.0f};
        float detailUvScale{4.0f};
        float normalStrength{1.0f};
    };
}
```

**Backward Compatibility Note:** Existing designated initializers (`hello_world`, `hello_assimp`, `multi_pipe_rt`, `lynn_demo`) setting `.textures`, `.albedo`, `.ambient`, `.emission`, `.roughness`, `.metallic`, `.ior`, `.reflectivity` continue to compile unchanged (with `ModelLoader` simply routing metallic/roughness into slot 2 `Orm` and emission into slot 6 `Emission`).

### 2.3 Exact Binary GPU Structs (`static_assert` Locked, Scalar Block Layout)

- **`Core::Material` (`src/core/instance/MaterialInstance.hpp`) — 144 bytes:**
  ```cpp
  struct Material {
      glm::uvec4 texIds0;          // offset   0 (16 B): [0]=Albedo, [1]=Normal, [2]=ORM, [3]=Specular
      glm::uvec4 texIds1;          // offset  16 (16 B): [4]=Anisotropy, [5]=SurfaceParams, [6]=Emission, [7]=Detail
      glm::vec4  albedo;           // offset  32 (16 B): rgb=tint, a=opacity
      glm::vec4  ambient;          // offset  48 (16 B): rgb=ambient, a=aoStrength
      glm::vec4  emission;         // offset  64 (16 B): rgb=emissionTint, a=emissionIntensity
      glm::vec4  specularColor;    // offset  80 (16 B): rgb=F0 tint, a=specularLevel
      glm::vec4  pbrParams;        // offset  96 (16 B): x=roughness, y=metallic, z=ior, w=reflectivity
      glm::vec4  coatAnisoSubsurf; // offset 112 (16 B): x=clearcoat, y=clearcoatRoughness, z=anisotropy, w=subsurface
      glm::vec4  uvDetailParams;   // offset 128 (16 B): xy=uvScale, z=detailUvScale, w=normalStrength
  };
  static_assert(sizeof(Material) == 144);
  ```
- **`Core::Mesh` (`src/core/instance/MeshInstance.hpp`) — 176 bytes:**
  `material` (0..143), `transformId` (144), `pipelineId` (148), `geometryInfoId` (152), `valid` (156), `localTransformId` (160), `flags` (164), `visibilityMask` (168), `_pad0` (172).
- **`Core::MeshInstance` — 192 bytes (`3 × 64 B` cache lines!):**
  `mesh` (0..175), `id` (176), `_pad[3]` (180..191).
- Mirror the exact same struct definitions in `shader/lynn_rt_common.glsl`, `shader/mesh_transfer.comp`, and `shader/tlas_build_instances.comp`, locked with `static_assert(offsetof(...))` in C++.

### 2.4 `TextureCpu` & `TexturePackage` FP16 HDR & Sampler Upgrades

1. **Multi-Format Byte Stride (`src/core/Texture.hpp` / `TexturePackage.hpp`):**
   - Replace hardcoded `width * height * 4u` with `TextureCpu::bytesPerPixel(VkFormat)`:
     - `VK_FORMAT_R8G8B8A8_SRGB` / `VK_FORMAT_R8G8B8A8_UNORM` → **4 bytes/pixel**
     - `VK_FORMAT_R16G16B16A16_SFLOAT` → **8 bytes/pixel** (for HDR equirectangular skies, HDR emission maps, and 16-bit displacement/height maps)
   - Add `TextureCpu::fromFloatRgba(w, h, const glm::vec4* linearPixels)` packing IEEE-754 half-floats via `glm::packHalf4x16`.
   - Before enabling `generateMipmaps` on FP16 images, query `vkGetPhysicalDeviceFormatProperties` for `VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT` (supported natively on RTX/RDNA; safely disables mip-blit if unavailable).
2. **Per-Texture Addressing Mode (`TextureCpu::clampV` / `addressMode`):**
   - Tileable PBR textures default to `VK_SAMPLER_ADDRESS_MODE_REPEAT` on `(U, V)`.
   - Alpha foliage cards (`!tileable`) use `CLAMP_TO_EDGE` on `(U, V)`.
   - Equirectangular sky domes use `REPEAT` on `U` (360° azimuth wrap) and `CLAMP_TO_EDGE` on `V` (prevents zenith/nadir seam bleeding!).
3. **Zero-Descriptor-Change HDR Sky Dome Binding (`RtPushConstants`):**
   - `RtPushConstants` currently has two unused 32-bit padding slots (`_pad0`, `_pad1`).
   - Repurpose them as `uint skyTextureId` (default `LYNN_INVALID_INDEX` = procedural sky) and `uint skyParamsPacked` (`packHalf2x16(vec2(skyRotationRad, skyIntensity))`).
   - Add `EcsRequest::SetSkyTexture{ flecs::entity_t textureEntity; float rotationRad; float intensity; }` + `Assets::setSkyTexture(world, texEntity, ...)`.
   - In `RenderScene`, resolve `skyTextureId = p.textures.getTextureId(r.textureEntity)` — the miss shader simply samples `uTextures[nonuniformEXT(pc.skyTextureId)]` using equirectangular `(u, v)` projection!

---

## 3. AAA Ray-Tracing Shading Model (`shader/lynn_rt_common.glsl`)

Upgrading `lynnFetchHitSurface()` and `lynnEvalDirectLighting()` automatically gives **every** `MeshPipe` (including `mesh_basic.rchit`, `mesh_mirror.rchit`, and all `demo_*.rchit` shaders) full AAA material response:

1. **UV Scaling & RNM Detail Normal Blending:**
   - Primary UV: `vec2 uv = rawUv * m.uvDetailParams.xy;`
   - Sample Slot 1 (`Normal`), scale XY by `m.uvDetailParams.w` (`normalStrength`).
   - If Slot 7 (`Detail`) is valid, sample at `uv * m.uvDetailParams.z` (`detailUvScale`), reconstruct `detailN = vec3(d.xy * 2.0 - 1.0, sqrt(max(1.0 - dot(nxy, nxy), 0.01)))`, and combine via **Reoriented Normal Mapping (`lynnBlendNormalsRNM`)** weighted by `d.b` (detail mask); modulate roughness by `(d.a - 0.5) * 0.4`.
2. **Anisotropic GGX BRDF (Slot 4 — Tangent Flow Map):**
   - Build world-space orthonormal `(T, B, N)` from vertex tangent (guaranteed orthogonal by `ProceduralShapes` and `ModelLoader`).
   - If Slot 4 (`Anisotropy`) is valid, decode flow direction `vec2 flow = normalize(anisoTex.rg * 2.0 - 1.0)` and rotate `(T, B)` in the tangent plane:
     - `T_aniso = normalize(T * flow.x + B * flow.y)`
     - `B_aniso = normalize(cross(N, T_aniso))`
     - `anisoStrength = clamp(m.coatAnisoSubsurf.z * anisoTex.b, -0.95, 0.95)`
   - Compute Burley/Filament anisotropic roughness pair:
     - `alphaT = max(roughness * roughness * (1.0 + anisoStrength), 0.002)`
     - `alphaB = max(roughness * roughness * (1.0 - anisoStrength), 0.002)`
   - Evaluate anisotropic GGX NDF $D_{\text{aniso}}(H)$ and correlated Smith-GGX visibility $V_{\text{aniso}}(V, L)$ when `abs(anisoStrength) > 0.01`, seamlessly collapsing to isotropic GGX when `anisoStrength == 0`.
3. **KHR Specular F0 Tinting (Slot 3):**
   - `vec3 dielectricF0 = min(0.08 * specLevel * specColor, vec3(1.0));`
   - `vec3 F0 = mix(dielectricF0, baseColor, metallic);`
4. **Dual-Lobe Clearcoat (Slot 5 `.gb`):**
   - Independent isotropic GGX top-coat lobe (`F0_coat = 0.04`, `roughness_coat = clearcoatRoughness`) attenuated by `clearcoatWeight`, darkening the underlying base layer by `(1.0 - clearcoatWeight * F_coat)` for energy conservation. Ideal for lacquered obsidian, wet city asphalt, car paint, polished marble, and enameled gold!
5. **Micro-AO & Cavity Specular Occlusion (Slot 2 `.ra`):**
   - Modulate hemisphere/ambient fill by `mix(1.0, ao, aoStrength)` and apply Lagarde specular occlusion (`clamp(pow(NdotV + ao, exp2(-16.0 * rough - 1.0)) - 1.0 + ao, 0.0, 1.0)`) so deep crevices never shimmer artificially.
6. **Subsurface / Backlit Translucency (Slot 5 `.a`):**
   - For foliage cards, marble, skin, and frosted crystals (`subsurface > 0.01`): add wrap-diffuse + view-dependent backlit transmission `pow(clamp(dot(V, -L + N * 0.35), 0.0, 1.0), 3.0) * subsurface * baseColor * lightColor * attenuation`.
7. **HDR Emission (Slot 6):**
   - `s.emission = m.emission.rgb * m.emission.a * lynnSampleTexture(texIds1.z, uv, vec4(1.0)).rgb;` (supports both sRGB textures and linear FP16 HDR radiance maps > 1.0 directly feeding LynnEngine's 4-mip Compute Kawase Bloom!).

---

## 4. The 3-Tier General Procedural Texture API (`src/proctex/`)

The library is compiled as a standalone static CMake library **`lynn_proctex`** in `src/proctex/` linked into `lynn_app`. The synthesis core (`Tier 1–3`) depends **only on C++20 STL + GLM** (zero Vulkan/Flecs dependencies), while `ProcTexBridge.hpp` connects it cleanly to LynnEngine's ECS `Assets::registerTexture` pipeline.

### 4.1 Directory & Module Map

```text
src/proctex/
├── CMakeLists.txt               # Static library `lynn_proctex` (C++20, links glm; bridge uses lynn_core)
├── ProcTex.hpp                  # Umbrella include for all 3 tiers + bridge
├── ProcTexTypes.hpp             # FloatImage1/2/3/4, MaterialMaps (12-channel canvas), packing & FP16 helpers
├── ProcTexNoise.hpp             # Periodic/aperiodic FBM, Curl Warp, Ridged, Billow, Worley/Voronoi, Gabor, Cracks, Color Ramps
├── ProcTexPatterns.hpp          # General geometric/architectural SDFs: masonry, hex/tri/Cairo/Truchet, weaves, mandalas, circuits, runes, wood rings
├── ProcTexOps.hpp               # Substance-grade image ops: SlopeBlur, DirectionalWarp, RNM Normal, Multi-Scale Scharr, Horizon AO, Curvature, TangentFlow, TileScatter, Levels, AlphaBleed
├── ProcTexBuilder.hpp           # Tier 2 Fluent MaterialBuilder / Layer Stack + tile-parallel executor
├── ProcTexCache.hpp             # Parameter-hashed FNV-1a disk cache (PNG RGBA8 + compact .lynn_fp16 HDR)
├── ProcTexBridge.hpp            # ECS RegisteredMaterialSet, register/unregister via Assets::registerTexture, makeComponentMaterial(), LoadingBarrier helper
├── domains/
│   ├── ProcTexTerrain.hpp       # Domain 1: Ground, soil, turf, moss, mud, sand, snow, ash
│   ├── ProcTexBotanical.hpp     # Domain 2: Tree barks (9 species) + 2x2 alpha-cutout leaf/needle/fern/grass/petal atlases
│   ├── ProcTexGeology.hpp       # Domain 3: Voronoi-free rocks, slate, basalt, sandstone, marble, obsidian, etched crystals
│   ├── ProcTexSky.hpp           # Domain 4: FP16 HDR equirectangular sky domes (day, golden hour, dusk, clouds, nebula, Astral Eclipse)
│   ├── ProcTexCity.hpp          # Domain 5: Urban asphalt, wet roads, concrete, urban brick, glass facades, metal grates, signage
│   ├── ProcTexCraft.hpp         # Domain 6: Architecture, wood/parquet, textiles/weaves, leather, ceramics, brushed/turned/Damascus metals, PCB circuits
│   ├── ProcTexGeometry.hpp      # Domain 7: General SDF tilings, sacred mandalas, filigree lattices, runic strips, thin-film masks
│   ├── ProcTexStylized.hpp      # Domain 8: Artistic style modifiers + bespoke lynn_demo "Astral Tesseract" material suite
│   └── ProcTexCharacter.hpp     # Optional Domain 9 (LuEngine parity): Skin, eye/iris, anisotropic hair, tunic cloth, leather, armor metals
└── ProcTex.cpp                  # Thread pool, PNG/FP16 I/O, compiled non-inline heavy ops for fast incremental builds
```

### 4.2 Tier 1 — Core Canvas, Primitives, Patterns & Substance Ops

1. **`MaterialMaps` (Full 12-Channel Linear Working Canvas in `ProcTexTypes.hpp`):**
   - `FloatImage4 albedo` (linear RGB + opacity/cutout in `.a`)
   - `FloatImage3 normal` (tangent-space unit vector `[-1, 1]`)
   - `FloatImage1 height`, `roughness`, `metallic`, `ao`, `cavity`
   - `FloatImage4 specular` (linear F0 tint `.rgb` + specular level `.a`)
   - `FloatImage4 anisotropy` (tangent flow dir `.rg`, strength `.b`, coherence `.a`)
   - `FloatImage2 clearcoat` (weight `.x`, roughness `.y`)
   - `FloatImage1 subsurface` (translucency / thickness mask)
   - `FloatImage4 emission` (linear HDR RGB — unbounded `[0, ∞)` — + pulse/mask `.a`)
   - `FloatImage4 detail` (high-freq detail normal `.rg`, blend mask `.b`, rough delta `.a`)
   - Metadata flags: `tileable`, `isEquirectangular`, `hasAlphaCutout`, `hasMetallic`, `hasSpecular`, `hasAnisotropy`, `hasSurfaceParams`, `hasEmission`, `hasHdrEmission`, `hasDetail`.
   - **Smart Sparse Packing:** `detectFeatureFlags()` automatically determines which of the 8 GPU slots carry non-default data so simple opaque matte stone only uploads 3 textures (`Albedo`, `Normal`, `ORM`), whereas anisotropic clearcoat obsidian with runes uploads all needed slots — zero wasted VRAM!

2. **General Noise & Field Library (`ProcTexNoise.hpp`):**
   - All periodic noises tile seamlessly at arbitrary integer `(periodX, periodY)` (upgrading `LuEngine`'s periodic hash/gradient LUT):
     - `periodicPerlin`, `periodicFbmRotated` (domain-rotated octaves eliminate grid alignment!), `periodicRidgedRotated`, `periodicBillow`
     - `periodicCurlWarp` & `domainWarp` (2-stage organic distortion)
     - `periodicWorley` (returns `{f1, f2, edgeDist = f2 - f1, cellId, cellCenter}`) + smooth-minimum Voronoi
     - `periodicAnisotropicFibers` & `gaborNoise` (wood grain, brushed steel, cloth threads, hair, grass blades)
     - `periodicStressCrack`, `periodicErosionStreak`, `periodicMicroGrain`
     - `thinFilmSpectralRgb(opdNm)` (Airy interference LUT for iridescent/dichroic albedo & specular tint maps!)

3. **General Pattern & SDF Library (`ProcTexPatterns.hpp`):**
   - Every pattern evaluator returns a rich `PatternSample { float mask, edgeDist, height, cellId, cellRand; glm::vec2 localUv, flowDir; }` so ANY pattern immediately drives height, normals, bevels, mortar/grout masks, per-tile color variation, AND tangent flow direction!
   - Built-in general pattern families:
     - **Masonry & Courses:** `runningBond`, `ashlarStone`, `herringboneBrick`, `cobblestone`, `roofShingles`, `parquetPlanks`
     - **Geometric Tilings:** `hexGrid`, `triangularGrid`, `octagonalStarGrid`, `cairoPentagon`, `truchetArcs`, `voronoiMosaic`, `diamondPlate`, `perforatedGrate`
     - **Textiles & Craft:** `plainWeave`, `twillWeave`, `carbonFiber`, `chainmail`, `quiltedLeather`, `woodRings`
     - **Sacred / Technical:** `sacredMandala(symmetry, rings, petals, starOrder)`, `circuitBoardTraces`, `runicGlyphBand`, `astronomicalDial`

4. **Substance-Grade Image Operations (`ProcTexOps.hpp`):**
   - Port & upgrade all proven LuEngine ops: `blendByHeight`, `blendNormalsRNM`, `blurSeparable`, `slopeBlur(Min/Max/Avg)`, `directionalWarp`, `computeNormalMapMultiScale`, `computeCurvatureMultiScale`, `computeAmbientOcclusion` (multi-radius horizon), `scatterMicroElements` (expanded with `Rivet`, `Bolt`, `CrackShard`, `SparkRune`, `CrystalFacet` stamps alongside `Pebble`, `Needle`, `FallenLeaf`, `Twig`, `LichenRosette`, `MossTuft`), `dilateAlphaBleed`.
   - **New AAA Ray-Tracing Ops:**
     - `computeTangentFlowRadial(center, swirlAngle)` — turned/lathed concentric gold rings, iris housings, gears!
     - `computeTangentFlowDirectional(angleRad, warpGuide, warpStrength)` — brushed titanium, silk, wood, hair!
     - `computeTangentFlowFromHeight(heightMap)` — contour-aligned flow vectors perpendicular to height gradients!
     - `computeClearcoatPuddleMask(heightMap, waterLevel, edgeSoftness)` — flattens normal to `(0,0,1)`, drops roughness, sets `clearcoat = 1.0`, darkens wet porous albedo!
     - `histogramScan(field, position, contrast)` & `levels(field, inLo, inHi, gamma, outLo, outHi)` — crisp Substance-style mask shaping!
     - `extractDetailLayer(highFreqHeight, strength)` — packs high-frequency micro-normals into Slot 7 (`Detail`) for multi-scale close-up crispness!

### 4.3 Tier 2 — Fluent Composable `MaterialBuilder` Layer Stack (`ProcTexBuilder.hpp`)

Users can construct ANY bespoke AAA material in ~15 readable lines without manually writing pixel loops or managing normal/AO/packing boilerplate:

```cpp
using namespace Lynn::ProcTex;

// Example: Custom wet volcanic hex-obsidian floor with glowing cyan circuits & gold inlay
MaterialMaps maps = MaterialBuilder(1024u, /*seed=*/42u)
    .baseSurface([](float u, float v, MaterialSample& s) {
        auto hex = Patterns::hexGrid(u * 6.0f, v * 6.0f, /*bevel=*/0.055f);
        float basalt = Noise::periodicFbmRotated(u, v, 12, 4, 42u);
        s.albedo        = glm::mix(glm::vec3(0.025f, 0.032f, 0.048f), glm::vec3(0.055f, 0.068f, 0.092f), hex.cellRand * 0.6f + basalt * 0.4f);
        s.height        = hex.height * (0.85f + 0.15f * basalt);
        s.roughness     = glm::mix(0.06f, 0.16f, hex.cellRand);
        s.metallic      = 0.18f;
        s.clearcoat     = 0.85f * hex.mask;
        s.clearcoatRough= 0.04f;
        s.specularLevel = 0.72f;
        // Glowing HDR cyan circuits recessed inside hex bevel seams
        float grout     = 1.0f - hex.mask;
        s.emission      = glm::vec3(0.12f, 2.20f, 3.10f) * grout;
    })
    .applySlopeBlur(/*radiusPx=*/1.4f, Ops::SlopeBlurMode::Min, /*blend=*/0.35f)
    .addWeathering({
        .edgeWearStrength   = 0.12f,
        .edgeRoughnessDrop  = 0.04f,
        .creviceGrimeColor  = {0.015f, 0.020f, 0.030f},
        .creviceGrimeWeight = 0.30f
    })
    .addDetailNoise(/*scale=*/64, /*normalStrength=*/1.8f, /*roughDelta=*/0.06f)
    .bakeDerivedMaps({.normalStrength = 6.5f, .aoStrength = 0.70f, .aoBakeAlbedo = 0.12f})
    .build();
```

**Core `MaterialBuilder` Capabilities:**
- **Tile-Parallel Execution:** `build()` splits the `W × H` canvas into horizontal row bands dispatched across a lightweight worker thread pool so even a `2048×2048` multi-layer material synthesizes in milliseconds.
- **Composable Layer Stacking:** `.blendLayer(const MaterialMaps& top, MaskFn mask, BlendMode::Height | Alpha | Add | Multiply, float heightContrast)` lets any domain generator be combined with another (e.g., `City::asphalt()` + `Terrain::moss()` in cracks + `Ops::wetPuddles()`!).
- **Style Modifiers:** `.applyStyle(StyleModifier)` (e.g., `Stylized::handPaintedBrush`, `Stylized::astralGoldTrim`, `Stylized::neonCircuitOverlay`, `Stylized::celQuantize`) can restyle ANY realistic domain texture into a stylized variant with one call!

---

## 5. Tier 3 — The 8 Modular Domain Libraries (+ Optional Character Module)

Every domain exposes **(A) General Parameterized Family Builders** (infinite variation via clean `*Params` structs) and **(B) Curated Named Presets** (one-line ready-to-use AAA materials).

| # | Domain Namespace & Header | General Parameterized Family Builders | Curated Presets (Representative Suite) | Key AAA Channels Exercised |
|---|---|---|---|---|
| **1** | `Terrain` (`ProcTexTerrain.hpp`) | `generateSoil(SoilParams)`, `generateTurf(TurfParams)`, `generateSnowIce(SnowParams)`, `generateWetGround(WetParams)` | Meadow Turf, Forest Moss & Needle Litter, Dirt Trail, Dry Savanna, Deep Velvet Moss, Wet Mud Puddles, Forest Leaf Litter, Cracked Dry Earth, Sandy Loam, Alpine Snow Crust, Desert Sand Ripples, Volcanic Ash | Height-blended micro-scatter, Wet Clearcoat puddles, Micro-AO, Detail normals |
| **2** | `Botanical` (`ProcTexBotanical.hpp`) | `generateBark(BarkParams)`, `generateFoliageAtlas2x2(LeafParams)`, `generateGrassSheet(GrassParams)` | **9 Barks:** Pine, Oak, Birch, Redwood, Beech, Willow, Spruce, Driftwood, Mossy Log · **10 Alpha-Cutout 2×2 Atlases:** Oak, Birch, Maple, Autumn Maple, Willow, Pine Needles, Spruce Bough, Fern Frond, Ivy Vine, Tropical Frond, Grass Detail, Flower Petals | Alpha-cutout + frontier alpha-bleed, Subsurface/Translucency vein maps, Anisotropic bark fibers |
| **3** | `Geology` (`ProcTexGeology.hpp`) | `generateStratifiedRock(RockParams)`, `generateVeinedStone(MarbleParams)`, `generateCrystalSurface(CrystalParams)` | Highland Cliff Granite, Mossy Granite Boulder, Stratified Sandstone, Alpine Slate, Columnar Basalt, Karst Limestone, Wet River Cobble, Volcanic Scoria, Veined Polished Marble, Volcanic Obsidian Glass, Etched Amethyst/Sapphire Crystal | Voronoi-free slope-blurred strata, Clearcoat + Subsurface marble, Specular quartz sparkle, Crystal micro-facets |
| **4** | `Sky` (`ProcTexSky.hpp`) | `generateEquirectSky(SkyParams)`, `generateCosmicDome(CosmicParams)`, `generateCloudLayer(CloudParams)` | Golden Hour Horizon, Alpine Dusk, Overcast Cumulus Layer, Starry Night, Deep Cosmic Nebula, **Astral Eclipse HDR Panorama** (FP16) | `R16G16B16A16_SFLOAT` HDR > 1.0 corona & sun disc, U-wrap / V-clamp equirectangular, direct `miss` shader sampling |
| **5** | `City` (`ProcTexCity.hpp`) | `generateRoadAsphalt(RoadParams)`, `generateConcrete(ConcreteParams)`, `generateFacade(FacadeParams)`, `generateIndustrialMetal(MetalParams)` | Cracked Asphalt, Wet Rain-Slick Asphalt (puddles + lane markings!), Sidewalk Concrete Slabs, Formwork Cast Concrete, Urban Weathered Brick, Modern Glass Curtain Wall (lit/dark HDR office windows!), Corrugated Sheet Metal, Steel Grate (alpha-cutout!), Diamond Plate, Manhole/Drain Tile | Clearcoat rain puddles, Emissive HDR window interiors, Alpha-cutout grates, Metallic/Roughness grime variation |
| **6** | `Craft` (`ProcTexCraft.hpp`) | `generateMasonry(MasonryParams)`, `generateWoodPlanks(WoodParams)`, `generateTextile(WeaveParams)`, `generateMachinedMetal(MetalParams)`, `generateCeramicTile(TileParams)` | Ashlar Stone, Fortress Wall, Dry Stone Wall, Timber-Frame Plaster, Lime Stucco, Oak Planks, Herringbone Parquet, Charred Timber, Slate/Terracotta/Thatch Roofs, Linen/Velvet/Banner Cloth, Stitched Leather, Carbon Fiber Twill, Turned Radial Gold, Brushed Titanium, Damascus Forged Steel, Wrought Iron, Verdigris Copper Patina, Leaded Stained Glass, Electronic PCB Circuit | **Anisotropic GGX tangent flow** (turned gold, brushed steel, carbon fiber, satin cloth), Metallic patina masks, Clearcoat lacquer/glaze |
| **7** | `Geometry` (`ProcTexGeometry.hpp`) | `generateGeometricTiling(TilingParams)`, `generateSacredMandala(MandalaParams)`, `generateRunicStrip(RuneParams)`, `generateThinFilmMask(FilmParams)` | Hex Circuit Grid, Islamic 8/12-Fold Star Tessellation, Cairo Pentagon Tile, Truchet Conduit Weave, Voronoi Crystal Lattice, Procedural Sacred Mandala Filigree (alpha-cutout + relief!), Engraved Runic Strip (HDR emission), Moiré Dichroic Thin-Film Map | Exact SDF bevels, Alpha-cutout + shadow-ray filigree, HDR glowing seams, Thin-film specular tint |
| **8** | `Stylized` (`ProcTexStylized.hpp`) | `applyPainterlyBrush(...)`, `applyCelRamp(...)`, `applyAstralGilding(...)`, `generateAstralSuite(size, seed)` | **Bespoke `lynn_demo` Astral Pack:** (1) Volcanic Obsidian Hex-Circuit Floor, (2) Turned Anisotropic Astronomical Gold, (3) Hammered Damascus Dark Titanium, (4) Ornate Gold Sacred Mandala Filigree, (5) Micro-Etched Optical Crystal Normal/Detail, (6) Pulsing Runic Energy Conduit, (7) Dichroic Prism Thin-Film Metal, (8) Astral Eclipse Cosmic Nebula HDR Sky · Plus Hand-Painted Fantasy Stone & Neon Cyber-Grid presets | Exercises **ALL 8 AAA slots simultaneously** in real-time hardware ray tracing! |
| *(9)* | `Character` (`ProcTexCharacter.hpp`, optional) | `generateSkin(...)`, `generateIris(...)`, `generateHair(...)`, `generatePalette(CharacterMaterialStyle)` | Human Skin (pores + Langer lines + SSS), Detailed Eye Iris, Anisotropic Hair Strands, Tunic/Cape Wool, Scuffed Leather, Forged Steel & Gilded Armor | LuEngine parity for future character/humanoid demos (SSS skin + anisotropic hair) |

---

## 6. Parameter-Hashed Disk Cache, ECS Bridge & Future GPU Compute Seam

### 6.1 Deterministic Parameter-Hashed Disk Cache (`ProcTexCache.hpp`)
- Every generator invocation computes a 64-bit FNV-1a key from:
  `(kCacheSchemaVersion, domainId, presetOrBuilderName, width, height, seed, rawParamBytes)`.
- Cache directory: `asset/texture/proctex/<name>_<hash16>/`:
  - `manifest.txt` — bitmask of present slots, resolution, `tileable`, `isEquirectangular`, `hasHdrEmission`.
  - 8-bit maps (`albedo.png`, `normal.png`, `orm.png`, `specular.png`, `anisotropy.png`, `surface.png`, `emission.png`, `detail.png`) written with fast deflate/stored PNG writer.
  - FP16 HDR maps (`emission.lynn_fp16`, `sky.lynn_fp16`) written with a tiny 16-byte header (`magic "LF16"`, `width`, `height`, `VkFormat`) + raw half-float payload for near-instant zero-parse mmap/readback on subsequent launches!
- **Automatic Invalidation:** Tweaking ANY seed, resolution, color, or parameter changes the hash suffix automatically — stale caches never silently linger.
- **In-Memory Mode:** Pass `CachePolicy::MemoryOnly` (or call `registerMaterialSet(world, name, maps)`) for zero disk I/O in tests/headless runs.

### 6.2 Strict LynnEngine ECS Isolation (`ProcTexBridge.hpp`)
Zero `AssetManager` or `Renderer*` touches in ECS modules — everything flows through `Lynn::Assets::registerTexture` and `EcsRequest::RegisterTexture`:

```cpp
namespace Lynn::ProcTex {
    struct RegisteredMaterialSet {
        std::array<flecs::entity, 8> slots{}; // indexed by MaterialTextureSlot
        bool hasAlphaCutout{false};
        bool hasHdrEmission{false};

        // Builds a ready-to-set Lynn::Component::Material with sensible scalar defaults
        Lynn::Component::Material toComponentMaterial(
            const glm::vec4& albedoTint = {1,1,1,1},
            const glm::vec4& emissionTint = {1,1,1,1},
            float emissionIntensity = 1.0f) const;
    };

    // Synthesizes (or loads from parameter-hashed cache) in parallel across worker threads,
    // then registers all active texture slots as root-scoped Flecs entities.
    std::vector<RegisteredMaterialSet> registerBatch(
        flecs::world& world,
        const std::vector<MaterialRequest>& requests,
        const CacheConfig& cache = CacheConfig::Default());

    // Cleanly unregisters all texture entities (deferred safely through DeferredDeletionQueue)
    void unregisterMaterialSet(flecs::world& world, const RegisteredMaterialSet& set);
}
```

- **Dual-World Loading Ready:** Because `registerBatch` only emits standard `EcsRequest::RegisterTexture` messages on the world's `Channel`, it works seamlessly inside a future background `Loading` world paired with `EcsRequest::LoadingBarrier`!

### 6.3 Clean Backend Extension Seam (`ISynthesisBackend`)
- Tier 1/2 operations run through a lightweight `SynthExecutor` (default: tile-parallel CPU thread pool).
- Keeping `MaterialMaps` + `MaterialRecipe` decoupled from the executor lets us plug in an optional **Vulkan Compute synthesis backend** later (for real-time animated procedural textures or sub-5ms 4K baking) with zero changes to Tier 2/3 callers.

---

## 7. Upgrading `lynn_demo` & Adding `proctex_gallery`

### 7.1 Elevating `lynn_demo` ("The Astral Tesseract")
Replacing purely analytic surface math with bespoke `ProcTex::Stylized::Astral` 8-map texture suites makes close-up camera passes (especially Acts 1, 2, 3, and 5) dramatically richer while **staying > 100 FPS** on RTX 2060 SUPER:

1. **Obsidian Hex-Circuit Mirror Floor (`MeshPipe::ObsidianFloor`):**
   - Backed by a `1024px` `ProcTex::Stylized::astralObsidianHex` suite: volcanic micro-fractures in `Normal` + `Detail`, subtle wet clearcoat sheen in `SurfaceParams`, per-tile obsidian specular tint in `Specular`, and crisp recessed HDR cyan/gold circuit channels in `Emission` (layered with live animated radial wave modulation in the shader!).
2. **Astral Gyroscope Rings, Portal Housing & Arches (`MeshPipe::BrushedMetal`):**
   - **Turned Anisotropic Astronomical Gold:** Radial tangent flow map (`Slot 4`) produces genuine sweeping anisotropic star-like specular streaks across the rotating gear ring and iris portal housing, plus finely engraved concentric astrolabe dial ticks in `Normal` + `ORM`!
   - **Hammered Damascus Dark Titanium:** Layered forged flow grain + weathered micro-pits + subtle copper/verdigris crevice patina on the monumental causeway arches, ziggurat, and obelisks!
3. **Sacred-Geometry Mandala Filigree Screens (`MeshPipe::Filigree`):**
   - Upgraded from flat binary alpha cutout to a `1024px` `ProcTex::Geometry::sacredMandala` suite with real **beveled 3D normal relief**, **metallic gold edge wear**, **cavity AO**, and **alpha-bleed dilation** — casting crisp shadow lace while gleaming like hand-carved temple gold up close!
4. **Refracting Optical Crystals (`MeshPipe::CrystalGlass`):**
   - Adds a delicate `512px` micro-etched crystal facet `Detail` normal + subtle internal `Subsurface` thickness variation so close-up prisms catch delicate micro-glints alongside Snell refraction and TIR.
5. **Optional HDR Cosmic Sky Switch (`demo_sky.rmiss`):**
   - Supports toggling between the live analytical `Astral Eclipse` sky and a `2048×1024` FP16 HDR `ProcTex::Sky::astralEclipseNebula` equirectangular panorama (via key `T` or `--sky-tex`), showcasing `TexturePackage`'s FP16 HDR pipeline!

### 7.2 New `proctex_gallery` Showcase Example (`examples/proctex_gallery.cpp`)
A clean, self-contained ray-traced material museum displaying **all 8 ProcTex domains** on curved beveled spheres, crystal prisms, architectural plinths, and foliage alpha cards under controllable lighting:
- 8 organized showroom bays (`Terrain`, `Botanical`, `Geology`, `Sky`, `City`, `Craft`, `Geometry`, `Stylized`) with live sky-dome cycling (`[1]–[4]`: Golden Hour, Alpine Dusk, Cosmic Nebula, Astral Eclipse) and turntable inspection.
- Doubles as our automated visual regression harness to inspect every domain's albedo, normal relief, roughness, anisotropy streaks, clearcoat reflections, subsurface scattering, alpha cutouts, and HDR bloom in one screenshot sweep!

---

## 8. Phased Implementation Roadmap & Verification Gates

| Phase | Deliverables | Key Files | Acceptance Gate |
|---|---|---|---|
| **Phase 1: Core AAA Material & FP16 Texture Upgrade** | Expand `Component::Material` (8 slots), `Core::Material` (144 B), `Core::Mesh` (176 B), `MeshInstance` (192 B); add FP16 support + sampler modes to `Texture`/`TexturePackage`; wire `skyTextureId` into `RtPushConstants`; upgrade `lynn_rt_common.glsl` (Aniso GGX, Clearcoat, Specular, RNM Detail, AO, SSS, HDR Sky). | `Material.hpp`, `MaterialInstance.hpp`, `MeshInstance.hpp`, `Texture.hpp/.cpp`, `TexturePackage.hpp`, `RenderScene.cpp`, `lynn_rt_common.glsl`, `mesh_transfer.comp`, `tlas_build_instances.comp` | `static_assert` ABI locks pass; all 20+ shaders compile; `hello_world`, `hello_assimp`, `multi_pipe_rt`, `rt_soak_test`, `lynn_demo` pass with **0 Validation / SyncVal errors & 0 VMA leaks**. |
| **Phase 2: Tier 1 & Tier 2 `lynn_proctex` Core** | Create `src/proctex/` CMake target; implement `ProcTexTypes`, `ProcTexNoise`, `ProcTexPatterns`, `ProcTexOps` (incl. Tangent Flow & Clearcoat Puddles), `ProcTexBuilder` (tile-parallel Fluent Layer Stack), `ProcTexCache` (FNV-1a PNG + FP16), and `ProcTexBridge` (ECS batch register/unregister). | `src/proctex/CMakeLists.txt`, `ProcTexTypes.hpp`, `ProcTexNoise.hpp`, `ProcTexPatterns.hpp`, `ProcTexOps.hpp`, `ProcTexBuilder.hpp`, `ProcTexCache.hpp`, `ProcTexBridge.hpp`, `ProcTex.cpp` | Unit/smoke test synthesizes a multi-layer 8-map material at `1024px`, verifies tiling continuity, cache hit/invalidation, FP16 round-trip, and zero VMA leaks on register/unregister cycles. |
| **Phase 3: Nature Domains (`Terrain`, `Botanical`, `Geology`, `Sky`)** | Implement Domains 1–4 with general parameterized family builders + full preset suites (porting & upgrading LuEngine's Megascans-calibrated ramps, Voronoi-free geology, 2×2 botanical atlases, and FP16 HDR equirectangular sky domes). | `domains/ProcTexTerrain.hpp`, `ProcTexBotanical.hpp`, `ProcTexGeology.hpp`, `ProcTexSky.hpp` | All nature presets bake cleanly in parallel, tile seamlessly, and exhibit realistic normal/AO/subsurface/sky HDR lighting under RT. |
| **Phase 4: Urban, Craft, Geometry & Optional Character Domains** | Implement `City` (wet asphalt, concrete, brick, glass curtain wall, steel grates), `Craft` (masonry, wood, textiles, leather, carbon fiber, turned/brushed/Damascus metals, PCB), `Geometry` (SDF tilings, sacred mandalas, runes, thin-film masks), and optional `Character`. | `domains/ProcTexCity.hpp`, `ProcTexCraft.hpp`, `ProcTexGeometry.hpp`, `ProcTexCharacter.hpp` | Anisotropic GGX highlights sweep accurately on turned gold/brushed steel/carbon fiber; clearcoat puddles mirror sky on wet asphalt; alpha cutouts cast crisp RT shadows. |
| **Phase 5: `Stylized` Domain, `lynn_demo` Upgrade & `proctex_gallery`** | Build `domains/ProcTexStylized.hpp` (including bespoke Astral Tesseract suite + artistic modifiers); upgrade `lynn_demo` materials + optional FP16 sky toggle; create `examples/proctex_gallery.cpp`. | `domains/ProcTexStylized.hpp`, `examples/demo/DemoWorldModule.hpp`, `shader/demo_*.rchit`, `examples/proctex_gallery.cpp` | Visual inspection via `VK_LAYER_LUNARG_screenshot` of all 8 `proctex_gallery` bays + all 6 Acts of upgraded `lynn_demo`; `lynn_demo` sustains > 100 FPS with 0 Validation/SyncVal errors and 0 VMA leaks. |

---

## 9. Risk Mitigations & Engineering Guardrails

1. **VRAM Budget Control:** At `1024×1024`, a full 8-slot material is ~32–40 MB with mipmaps, so **sparse feature-flag registration** is mandatory (`detectFeatureFlags()` skips uploading flat constant maps and relies on scalar GPU fields, cutting typical per-material VRAM by 40–60%). Also bump `RenderSceneConfig::GameDefault().maxTextures` (currently `MAX_BINDLESS_TEXTURES`) as needed and support `512px` / `1024px` / `2048px` per-material resolution selection.
2. **Cold-Start Speed:** Even on a cold cache, tile-parallel synthesis across all CPU cores + batching all `lynn_demo` materials in parallel keeps cold startup around ~1–2 seconds; on warm runs the parameter-hashed PNG/FP16 disk cache loads in < 150 ms.
3. **Zero GPU ABI Drift:** Every field offset of `Core::Material` (144 B), `Core::Mesh` (176 B), and `Core::MeshInstance` (192 B) is locked with compile-time `static_assert`s mirrored 1:1 in GLSL `scalar` structs.
4. **No Vendor Lock-In:** Strictly portable Vulkan 1.3 + Khronos KHR ray tracing; zero `VK_NV_*` extensions; zero `AssetManager`/`Renderer*` leakage into ECS modules.
