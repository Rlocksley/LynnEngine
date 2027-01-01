# DemoStrategy.md — `lynn_demo` ("The Astral Tesseract")

A real-time hardware ray-traced flying/moving/rotating camera showcase built on **LynnEngine** (C++20, Vulkan 1.3+, unified **RTX Mega Geometry CLAS + Cluster-DAG + 66-Partition PTLAS + SER**, Flecs 4.1 ECS), engineered for a spectacular `r/aigamedev` video clip while keeping clean, modular ECS, procedural geometry, animated skinned characters, and custom GLSL ray-tracing shaders.

---

## 1. Creative & Technical Vision

**"The Astral Tesseract"** is a monumental geometric-fantasy cathedral engineered specifically to showcase visual effects where **hardware ray tracing crushes rasterization** — combining living architectural geometry, GPU-deformed organic wisps, and walking elemental Sovereigns & Archmages in a single 7-bounce ray-traced world:

- **Infinite Obsidian Mirror Sea (`DemoObsidianFloor`):** World-space hexagonal/chamfered obsidian tile floor with inlaid pulsing cyan/gold energy conduits and razor-sharp multi-bounce mirror reflections of every spinning ring, walking Sovereign, casting Archmage, and glowing particle.
- **True Optical Glass & Dichroic Crystals (`DemoGlass`):** Snell's-law refraction (`frontFace` entry `1/ior` vs exit `ior`), Total Internal Reflection (TIR), Schlick Fresnel reflection/transmission branching, and Beer-Lambert tinted internal absorption (`exp(-sigma * gl_HitTEXT)`).
- **Thin-Film Iridescent Prism Metals (`DemoIridescent`):** Physically inspired angle-dependent Airy thin-film spectral interference shifting cyan → gold → magenta → violet as rings and polyhedra rotate, reflected accurately in mirrors and crystals.
- **Animated HDR Energy Conduits (`DemoEmissiveRune`) + 4-Mip Compute Kawase HDR Bloom:** Traveling geometric light pulses (`> 3.0` linear HDR radiance) blooming softly through a 4-level half-resolution compute bloom chain before ACES Filmic tone-mapping.
- **Infinite-Detail Filigree Shadow Lace (`DemoFiligree`):** High-resolution procedural sacred-geometry mandala alpha-cutout screens (`opaque = false, twoSided = true`) casting intricate moving ray-traced shadow patterns via inline `rayQueryEXT`.
- **Astral Eclipse Void Sky (`demo_sky.rmiss`):** Deep obsidian-indigo horizon, twin eclipsing geometric solar rings in the zenith, subtle aurora ribbons, and crisp procedural starfield reflected across every chrome, diamond, and crystal surface.
- **Walking Elemental Sovereigns & Archmages (`King.gltf` & `Wizard.glb` via `SkeletonPackage` + CLAS):**
  22 animated, walking Kings and Wizards patrolling the Mirror Causeway, circling the Central Sanctuary Ziggurat, and guarding the Double-Helix Spire with **multi-layer `AnimationStateMachine` graphs** (continuous `BlendSpace1D` `Idle` ↔ `Walk` ↔ `Run` locomotion, dual bone-masked `Torso` upper-body & `Shoulder.R` right-arm walking gestures, and **live camera-proximity awareness** where characters notice the approaching camera in both Clip & Free-Fly modes, slow their stride, smoothly turn to face the lens, `crossFade` into dramatic full-body `HeroSalute`/`HeroSlash`/`HeroSpell1`/`HeroSpell2`/`HeroStaff` poses, and surge their elemental particle auras!), plus zero-skinning rigid bone-attached elemental greatswords and **4 bespoke custom hardware RT surface shaders**:
  - **Chromatic Brilliant-Cut Diamond (`demo_brilliant_diamond.rchit`, `twoSided = true`):** High-IOR (`2.417`) optical diamond with procedural faceted micro-normals, Cauchy wavelength-dispersive rainbow "diamond fire" refraction, Total Internal Reflection internal sparkle, and HDR spectral star glints.
  - **Living Solar Inferno & Molten Magma (`demo_solar_fire.rchit`):** Animated 3D domain-warped FBM plasma rivers and rising flame tongues across charred obsidian armor and glowing pyromancer robes, mapped through a blackbody HDR temperature ramp (`crimson → molten orange → blazing gold → white-hot core`) with flickering Fresnel fire corona.
  - **Refractive Glacial Ice & Crystalline Frost (`demo_glacial_ice.rchit`, `twoSided = true`):** Optical ice (`IOR = 1.31`) with internal 3D Voronoi frost fractures sampled along the refracted ray, turquoise-sapphire Beer-Lambert depth absorption, wrap subsurface glow, and glittering hoarfrost rims.
  - **Astral Starlight Void & Cosmic Nebula (`demo_astral_nebula.rchit`):** Designed especially for untextured Wizards — a view-ray parallax deep-space portal inside the cloak revealing swirling cosmic nebula clouds and a twinkling multi-layer starfield beneath animated gold/cyan arcane rune bands and glossy clearcoat sheen.
- **Pure-ECS Elemental Particle Systems (Zero Engine Core Changes):**
  Every Archmage (and hero Sovereign) is wreathed in a multi-layered orbital & rising particle aura built **strictly from existing engine primitives** (`Component::Mesh` + shared-asset GPU `Component::Deformer` + custom particle `.rchit` shaders):
  - **GPU-Deformed Undulating Flame & Arcane Wisps (`demo_deform_wisp.comp`):** A single shared procedural wisp geometry deformed once per frame on the GPU via `DeformPackage` and instanced across fiery and astral characters at near-zero compute cost.
  - **HDR Embers & Starlight Motes (`demo_particle_ember.rchit`):** Flickering blackbody embers and cyan/violet arcane sparks blooming softly through Kawase HDR Bloom and casting vivid colored trails in the mirror floor.
  - **Sparkling Frost Shards & Diamond Dust (`demo_particle_crystal.rchit`):** Tumbling low-poly octahedra and crystal prisms flashing high-IOR Fresnel glints around Glacial and Brilliant characters.

---

## 2. Dual-Mode Camera & `SPACE`-Triggered Action Clip

When `lynn_demo` launches, the **entire 3D ray-traced world — architecture, walking Elemental Kings & Wizards, casting gestures, and swirling particle systems — is already alive around you**:

| Control | Behavior |
|---|---|
| **`SPACE`** | Launch the 40-second 6-Act flying/rotating action clip (smooth 0.85s Hermite blend from your current camera pose onto the flight spline), or **Pause / Resume** mid-flight, or **Restart** after finishing |
| **`F`** | Toggle immediately between Free-Fly (`FlyingCamera`) and Cinematic Action Clip |
| **`R`** | Rewind to Act 1 (`t = 0.0s`) at the hero establishing vantage point |
| **`L`** | Toggle seamless loop mode (`ON` by default for infinite Reddit-friendly looping) |
| **`1` – `6`** | Jump straight to Act 1 – Act 6 |
| **`T`** | Toggle Analytical Eclipse Sky vs ProcTex FP16 HDR Sky Dome |
| **`V`** | Cycle 5 Live RT Debug Heatmaps: `PBR → Cluster-DAG LOD → Cluster-ID Meshlets → Ray-Cone Mip → Skeleton Update Rate` |
| **`WASD` + `Q/E` + `Shift` + RMB** | Full 6-DOF free-fly camera exploration at any time |
| **`ESC`** | Clean exit |

### 45-Second 6-Act Storyboard (Living Actor Roles & Creative Cinema Camera)
1. **Act 1 (0–9.0s) — *Mirror-Skim Hero Portrait Weave*:** Opens dramatically low (`y = 1.25 m`) skimming inches above the hexagonal obsidian mirror sea, then rises into an intimate telephoto (`50°` FOV) S-curve weaving close past the **Astral Nebula Host**, **Solar Fire Host**, **Brilliant Diamond Sovereign**, and **Glacial Ice Archmage** as each notices the lens, turns smoothly, casts a unique non-repeating pose, and surges their GPU-deformed wisps.
2. **Act 2 (9.0–15.0s) — *Gatekeeper Salute & 26° Corkscrew Iris Breach*:** Sweeps between the Fire & Ice Portal Gatekeepers as they raise a synchronized blade salute, widens FOV to `82°` for a thrilling `26°` banked dive straight through the opening 12-blade Iris Portal, and plunges low over the Sanctuary floor.
3. **Act 3 (15.0–24.5s) — *Sanctuary Low-Angle Duelist Parallax & Wandering Conclave*:** Glides low (`y = 1.75–2.15 m`) in a sweeping parallax arc around two live **Elemental Exhibition Sparring Pairs** (Diamond King vs Solar Fire Wizard on the West Plaza; Glacial Ice King vs Astral Wizard on the East Plaza) and 8 organically wandering **Free Pilgrims** (strolling, pausing to inspect floor runes, jogging, and reacting uniquely as the camera passes).
4. **Act 4 (24.5–31.0s) — *Vertical Crane Rise Into the Refracting Merkaba Heart*:** Smooth vertical crane ascent (`y = 3.2 → 10.6 m`) into the counter-rotating gimbal rings to peer through the refractive Merkaba crystal at the living plaza below before diving down the North Bridge.
5. **Act 5 (31.0–39.0s) — *Spire Ritualist Close Orbit & Banked Double-Helix Ascent*:** Wraps low (`y = 2.1 m`) around the channeling **Spire Ritualists**, then pitches skyward into a dramatic `34°` banked corkscrew ascent through the twin gold & neon helical ribbons.
6. **Act 6 (39.0–45.0s) — *Astral Eclipse God's-Eye Panorama & Mirror-Sea Loop Dive*:** Sweeps high over the entire glowing cathedral and living elemental cast before diving smoothly back down onto the Causeway mirror sea (`y = 1.25 m`) with exact C1 loop closure.

---

## 3. Architecture & File Layout

```text
LynnEngine/
├── DemoStrategy.md                    # This architectural & production strategy
├── asset/skeleton/
│   ├── King.gltf                      # 13-submesh rigged Sovereign (24 clips)
│   └── Wizard.glb                     # 6-submesh rigged Archmage (15 clips, styled via custom RT shaders)
├── src/core/                          # Existing unified CLAS + PTLAS + Deform + Skeleton engine (zero core changes for particles!)
│   ├── CameraData.hpp                 # + optional glm::vec3 up (banked roll / barrel rolls)
│   ├── CameraPackage.cpp              # Orthonormal camera basis honoring CameraData::up
│   ├── ClasPtlasPackage.hpp/.cpp      # Unified RTX Mega Geometry CLAS + 66-partition PTLAS
│   ├── SkeletonPackage.hpp/.cpp       # GPU pose blending, Cluster-DAG LOD cut, indirect skinning
│   ├── DeformPackage.hpp/.cpp         # Shared-asset GPU compute mesh deformation (FlameWisp particles)
│   ├── PostProcessPackage.hpp/.cpp    # 4-mip half-res compute Kawase HDR Bloom + ACES ToneMap
│   └── RenderScene.cpp                # Unified 7-stage GPU-driven RT frame pipeline
├── src/shape/
│   ├── ProceduralShapes.hpp/.cpp      # Reusable procedural geometric mesh library + MeshBuilder
│   └── CMakeLists.txt
├── shader/
│   ├── lynn_rt_common.glsl            # Unified CLAS fetch, Position Fetch, SER, HitSurface::frontFace
│   ├── demo_sky.rmiss                 # Astral eclipse void dome + starfield
│   ├── demo_obsidian_floor.rchit      # Hexagonal chamfered mirror floor + glowing seams
│   ├── demo_brushed_metal.rchit       # Obsidian & brushed gold architectural monoliths
│   ├── demo_glass.rchit               # Snell's-law refraction + TIR + Beer-Lambert crystal
│   ├── demo_iridescent.rchit          # Thin-film dichroic spectral metal
│   ├── demo_emissive_rune.rchit       # Animated HDR energy conduits & pulse waves
│   ├── demo_brilliant_diamond.rchit   # Chromatic brilliant-cut diamond (IOR 2.42 + dispersion fire + TIR)
│   ├── demo_solar_fire.rchit          # 3D FBM molten magma & rising HDR blackbody fire shader
│   ├── demo_glacial_ice.rchit         # Optical glacial ice (IOR 1.31 + Voronoi internal frost veins + SSS)
│   ├── demo_astral_nebula.rchit       # Parallax deep-space starfield & swirling nebula + arcane runes
│   ├── demo_particle_ember.rchit      # Flickering HDR ember, plasma spark & arcane mote particle shader
│   ├── demo_particle_crystal.rchit    # Sparkling tumbling ice shard & brilliant diamond dust shader
│   ├── demo_deform_wisp.comp          # Shared-asset GPU compute deformer for undulating flame/arcane wisps
│   ├── bloom_downsample.comp          # Karis bright-pass + 13-tap downsample
│   ├── bloom_upsample.comp            # 9-tap tent additive upsample
│   └── post_tonemap.frag              # HDR bloom composite + ACES Filmic + subtle vignette
└── examples/
    ├── lynn_demo.cpp                  # Entry point, CLI flags (--characters, --autoplay, --debug, --1080p)
    └── demo/
        ├── DemoComponents.hpp         # Pure ECS kinetic, WalkPatrol, ElementalParticle & camera PODs
        ├── DemoChoreography.hpp       # 6-Act centripetal Catmull-Rom spline + Iris timing
        ├── DemoCameraModule.hpp       # SPACE-triggered dual-mode Free-Fly ⇄ Action Clip + [V]/[T] toggles
        ├── DemoWorldModule.hpp        # 5-Zone Astral Tesseract + Elemental Kings/Wizards + Particle Auras
        └── DemoAnimationModule.hpp    # Multi-threaded ECS kinetic, WalkPatrol & ElementalParticle systems
```

---

## 4. Procedural Geometry Library (`Lynn::Shape::Procedural`)

All generators produce closed-manifold, Right-Handed Y-Up CCW, 64-byte `Vertex::Mesh` geometry with valid normals, orthogonal tangents (`tangent.w = ±1`), and clean UVs:

- **Combiner:** `MeshBuilder` (`append`, `appendRadialArray`, `recomputeFlatNormals`, `recomputeTangents`, `build`)
- **Sacred Polyhedra, Relics & Particles:** `createOctahedron`, `createIcosahedron`, `createDodecahedron`, `createStellatedOctahedron` (Merkaba), `createCrystalPrism`, `createBeveledBox`, plus slender tapered flame-wisp ribbons & rigid bone-attached blades/staff finials
- **Monumental Architecture:** `createBeveledTorus`, `createPolygonalRing`, `createGearRing`, `createArchGate`, `createSteppedZiggurat`, `createObelisk`, `createIrisBlade`, `createOctagonalPlate`
- **Hollow & Sculptural Forms:** `createGeodesicFrame` (3D strut cage), `createTwistedRibbon` (helical spire ribbon & deformable wisp strands)

---

## 5. Recording & Verification Playbook

- **Shader compile:** `shader\compile.bat` (0 errors/warnings, Vulkan 1.3 SPIR-V 1.6).
- **Build:** `cmake --build build --config RelWithDebInfo --parallel` (0 errors, 0 warnings).
- **Capture for `r/aigamedev`:**
  - Interactive: `lynn_demo.exe` (1280×720, 16:9), `lynn_demo.exe --1080p` (1920×1080, 16:9), or customize crowd density with `--characters <N>` (default `22`).
  - Scout in Free-Fly up close to the Diamond, Fire, Ice, and Astral Wizards/Kings, start OBS/ShadowPlay recording, and press **`SPACE`** to launch the 40-second action flight clip cleanly!
- **Automated Verification:**
  - Validation + Sync Validation (`VK_LAYER_VALIDATE_SYNC=1`): `0` errors, `0` SyncVal hazards, `0` warnings across `lynn_demo`, `skeleton_showcase`, and `deform_showcase`.
  - VMA leak check: `0` leaked allocations on shutdown.
  - Visual screenshot verification via `VK_LAYER_LUNARG_screenshot` across Act 1 (Causeway Procession), Act 3 (Sanctuary Conclave & Merkaba), close-up Elemental Wizard/King inspection, and `[V]` live Cluster-DAG / Meshlet / Update-Rate heatmaps.
