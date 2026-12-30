# DemoStrategy.md — `lynn_demo` ("The Astral Tesseract")

A real-time hardware ray-traced flying/moving/rotating camera showcase built on **LynnEngine** (C++20, Vulkan 1.3+, Khronos KHR Ray Tracing, Flecs 4.1 ECS), engineered for a spectacular `r/aigamedev` video clip while remaining strictly under 10,000 lines of clean, modular ECS, procedural geometry, and GLSL shader code.

---

## 1. Creative & Technical Vision

**"The Astral Tesseract"** is a monumental geometric-fantasy cathedral engineered specifically to showcase visual effects where **hardware ray tracing crushes rasterization**:

- **Infinite Obsidian Mirror Sea (`DemoObsidianFloor`):** World-space hexagonal/chamfered obsidian tile floor with inlaid pulsing cyan/gold energy conduits and razor-sharp multi-bounce mirror reflections.
- **True Optical Glass & Dichroic Crystals (`DemoGlass`):** Snell's-law refraction (`frontFace` entry `1/ior` vs exit `ior`), Total Internal Reflection (TIR), Schlick Fresnel reflection/transmission branching, and Beer-Lambert tinted internal absorption (`exp(-sigma * gl_HitTEXT)`).
- **Thin-Film Iridescent Prism Metals (`DemoIridescent`):** Physically inspired angle-dependent Airy thin-film spectral interference shifting cyan → gold → magenta → violet as rings and polyhedra rotate, reflected accurately in mirrors and crystals.
- **Animated HDR Energy Conduits (`DemoEmissiveRune`) + 4-Mip Compute Kawase HDR Bloom:** Traveling geometric light pulses (`> 3.0` linear HDR radiance) blooming softly through a 4-level half-resolution compute bloom chain before ACES Filmic tone-mapping.
- **Infinite-Detail Filigree Shadow Lace (`DemoFiligree`):** High-resolution procedural sacred-geometry mandala alpha-cutout screens (`opaque = false, twoSided = true`) casting intricate moving ray-traced shadow patterns via inline `rayQueryEXT`.
- **Astral Eclipse Void Sky (`demo_sky.rmiss`):** Deep obsidian-indigo horizon, twin eclipsing geometric solar rings in the zenith, subtle aurora ribbons, and crisp procedural starfield reflected across every chrome and crystal surface.

---

## 2. Dual-Mode Camera & `SPACE`-Triggered Action Clip

When `lynn_demo` launches, the **entire 3D ray-traced world is already alive, spinning, orbiting, and pulsing around you**:

| Control | Behavior |
|---|---|
| **`SPACE`** | Launch the 40-second 6-Act flying/rotating action clip (smooth 0.6s Hermite blend from your current camera pose onto the flight spline), or **Pause / Resume** mid-flight, or **Restart** after finishing |
| **`F`** | Toggle immediately between Free-Fly (`FlyingCamera`) and Cinematic Action Clip |
| **`R`** | Rewind to Act 1 (`t = 0.0s`) at the hero establishing vantage point |
| **`L`** | Toggle seamless loop mode (`ON` by default for infinite Reddit-friendly looping) |
| **`1` – `6`** | Jump straight to Act 1 – Act 6 |
| **`WASD` + `Q/E` + `Shift` + RMB** | Full 6-DOF free-fly camera exploration at any time |
| **`ESC`** | Clean exit |

### 40-Second 6-Act Storyboard
1. **Act 1 (0–5s) — *Hero Reveal & Iris Opening*:** Perched above the infinite obsidian mirror floor looking down the glowing monolith colonnade toward the colossal Astral Gyroscope; slow accelerating push-in as the 12-blade **Mechanical Iris Portal** spirals open directly ahead.
2. **Act 2 (5–12s) — *The Iris Dive & Mirror Corridor Slalom*:** High-speed banked dive (`22°` roll, FOV widening `68° → 82°`) straight through the opening Iris Portal, skimming low over the mirror floor between floating refractive crystal prisms and pulsing obsidian arches.
3. **Act 3 (12–19s) — *Astral Gyroscope & Refractive Crystal Orbit*:** Sweeps into the counter-rotating nested gimbal rings to orbit the central **Refractive Merkaba Diamond Core**, revealing the inverted cathedral inside the glass crystal and mirrored infinitely below.
4. **Act 4 (19–26s) — *Double-Helix Spire Ascent*:** Pitches upward into a banked corkscrew spiral climbing through twin ascending chrome & neon helical ribbons surrounded by orbiting polyhedra and sweeping shadow lace.
5. **Act 5 (26–33s) — *Apex Panorama & 360° Barrel-Roll Plunge*:** Crests above the entire geometric complex for a sweeping God's-eye vista, then plunges back through the concentric upper halo rings in a smooth **360° banked barrel roll**.
6. **Act 6 (33–40s) — *Mirror Basin Finale & Seamless Loop*:** Levels out over the obsidian mirror sea in a grand sweeping pull-back arc, seamlessly realigning with the opening vantage point.

---

## 3. Architecture & File Layout

```text
LynnEngine/
├── DemoStrategy.md                    # This architectural & production strategy
├── src/core/
│   ├── CameraData.hpp                 # + optional glm::vec3 up (banked roll / barrel rolls)
│   ├── CameraPackage.cpp              # Orthonormal camera basis honoring CameraData::up
│   ├── PipelineConfig.hpp             # + RayTracingConfig::bloomIntensity & bloomThreshold
│   ├── PostProcessPackage.hpp/.cpp    # 4-mip half-res compute Kawase HDR Bloom + ACES ToneMap
│   └── RenderScene.cpp                # Passes bloom config into Stage 7 post-process
├── src/shape/
│   ├── ProceduralShapes.hpp/.cpp      # Reusable procedural geometric mesh library + MeshBuilder
│   └── CMakeLists.txt
├── shader/
│   ├── lynn_rt_common.glsl            # + HitSurface::frontFace for optical refraction
│   ├── demo_sky.rmiss                 # Astral eclipse void dome + starfield
│   ├── demo_obsidian_floor.rchit      # Hexagonal chamfered mirror floor + glowing seams
│   ├── demo_brushed_metal.rchit       # Obsidian & brushed gold architectural monoliths
│   ├── demo_glass.rchit               # Snell's-law refraction + TIR + Beer-Lambert crystal
│   ├── demo_iridescent.rchit          # Thin-film dichroic spectral metal
│   ├── demo_emissive_rune.rchit       # Animated HDR energy conduits & pulse waves
│   ├── bloom_downsample.comp          # Karis bright-pass + 13-tap downsample
│   ├── bloom_upsample.comp            # 9-tap tent additive upsample
│   └── post_tonemap.frag              # HDR bloom composite + ACES Filmic + subtle vignette
└── examples/
    ├── lynn_demo.cpp                  # Entry point, MeshPipe/shape registration, CLI flags
    └── demo/
        ├── DemoComponents.hpp         # Pure ECS kinetic & camera state POD components
        ├── DemoChoreography.hpp       # 6-Act centripetal Catmull-Rom spline + Iris timing
        ├── DemoCameraModule.hpp       # SPACE-triggered dual-mode Free-Fly ⇄ Action Clip
        ├── DemoWorldModule.hpp        # 5-Zone Astral Tesseract world construction (~500 entities)
        └── DemoAnimationModule.hpp    # 240 Hz ECS kinetic motion & orbital lighting systems
```

---

## 4. Procedural Geometry Library (`Lynn::Shape::Procedural`)

All generators produce closed-manifold, Right-Handed Y-Up CCW, 64-byte `Vertex::Mesh` geometry with valid normals, orthogonal tangents (`tangent.w = ±1`), and clean UVs:

- **Combiner:** `MeshBuilder` (`append`, `appendRadialArray`, `recomputeFlatNormals`, `recomputeTangents`, `build`)
- **Sacred Polyhedra & Crystals:** `createOctahedron`, `createIcosahedron`, `createDodecahedron`, `createStellatedOctahedron` (Merkaba), `createCrystalPrism`, `createBeveledBox`
- **Monumental Architecture:** `createBeveledTorus`, `createPolygonalRing`, `createGearRing`, `createArchGate`, `createSteppedZiggurat`, `createObelisk`, `createIrisBlade`, `createOctagonalPlate`
- **Hollow & Sculptural Forms:** `createGeodesicFrame` (3D strut cage), `createTwistedRibbon` (helical spire ribbon)

---

## 5. Recording & Verification Playbook

- **Shader compile:** `shader\compile.bat` (0 errors/warnings, Vulkan 1.3 SPIR-V).
- **Build:** `cmake --build build --config RelWithDebInfo --parallel` (0 errors, 0 warnings).
- **Capture for `r/aigamedev`:**
  - Interactive: `lynn_demo.exe` (1280×720, 16:9) or `lynn_demo.exe --1080p` (1920×1080, 16:9).
  - Scout in Free-Fly, start OBS/ShadowPlay recording, press **`SPACE`** to launch the 40-second action flight clip cleanly!
- **Automated Verification:**
  - Validation + Sync Validation: `0` errors, `0` warnings.
  - VMA leak check: `0` leaked allocations on shutdown.
  - Visual screenshot verification across all 6 Acts via `VK_LAYER_LUNARG_screenshot` (`--autoplay --start-time <t>`).
