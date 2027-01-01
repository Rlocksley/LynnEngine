#pragma once

#include "Shape.hpp"
#include "MeshSimplifier.hpp"

namespace Lynn::Shape::Procedural {

    // Composable procedural mesh builder emitting closed-manifold Lynn::Vertex::Mesh (64 B)
    // geometry with guaranteed Right-Handed Y-Up outward CCW winding, unit normals, and tangents.
    class MeshBuilder {
    public:
        MeshBuilder& append(
            const MeshData& mesh,
            const glm::mat4& xform = glm::mat4(1.0f),
            const glm::vec4& colorTint = glm::vec4(1.0f));

        MeshBuilder& appendRadialArray(
            const MeshData& mesh,
            uint32_t count,
            float radius,
            float startAngleRad = 0.0f,
            const glm::vec3& axis = {0.0f, 1.0f, 0.0f},
            bool orientOutward = true);

        MeshBuilder& recomputeFlatNormals();
        MeshBuilder& recomputeSmoothNormals();
        MeshBuilder& recomputeTangents();

        MeshData build() const;

        bool empty() const { return vertices_.empty() || indices_.empty(); }
        uint32_t vertexCount() const { return static_cast<uint32_t>(vertices_.size()); }
        uint32_t indexCount()  const { return static_cast<uint32_t>(indices_.size()); }

    private:
        std::vector<Vertex::Mesh> vertices_;
        std::vector<uint32_t>     indices_;
    };

    // --- Platonic & Crystalline Polyhedra ---
    MeshData createOctahedron(float radius = 1.0f, bool flatShaded = true);
    MeshData createIcosahedron(float radius = 1.0f, uint32_t subdivisions = 0u, bool flatShaded = true);
    MeshData createDodecahedron(float radius = 1.0f, bool flatShaded = true);
    MeshData createStellatedOctahedron(float radius = 1.0f, float spikeScale = 1.0f);
    MeshData createCrystalPrism(
        uint32_t sides = 6u,
        float radius = 0.5f,
        float bodyHeight = 2.0f,
        float tipHeight = 0.8f);

    // --- Architectural & Mechanical Primitives ---
    MeshData createBeveledBox(
        const glm::vec3& halfExtents = {0.5f, 0.5f, 0.5f},
        float bevel = 0.06f,
        uint32_t segments = 2u);

    MeshData createBeveledTorus(
        float majorRadius = 2.0f,
        float minorRadius = 0.25f,
        uint32_t majorSegs = 64u,
        uint32_t minorSegs = 8u,
        bool flatMinor = true);

    MeshData createPolygonalRing(
        uint32_t sides = 12u,
        float innerRadius = 1.5f,
        float outerRadius = 2.0f,
        float height = 0.4f,
        float bevel = 0.05f);

    MeshData createGearRing(
        uint32_t teeth = 24u,
        float innerRadius = 1.5f,
        float rootRadius = 1.9f,
        float tipRadius = 2.25f,
        float height = 0.35f);

    MeshData createArchGate(
        float spanWidth = 6.0f,
        float height = 7.0f,
        float depth = 1.2f,
        float thickness = 0.75f,
        uint32_t archSegs = 20u);

    MeshData createSteppedZiggurat(
        uint32_t tiers = 4u,
        float baseRadius = 4.0f,
        float topRadius = 1.4f,
        float totalHeight = 3.0f,
        uint32_t sides = 8u);

    MeshData createObelisk(
        float baseWidth = 1.0f,
        float topWidth = 0.55f,
        float shaftHeight = 7.0f,
        float pyramidHeight = 1.4f);

    // Pivot sits at local origin (0,0,0) on the outer mount ring; rotates around +Z to open/close.
    MeshData createIrisBlade(
        float innerRadius = 0.6f,
        float outerRadius = 4.2f,
        float thickness = 0.24f,
        float arcAngleRad = 0.62f);

    MeshData createGeodesicFrame(
        float radius = 3.0f,
        float strutRadius = 0.08f,
        uint32_t subdivisions = 1u);

    MeshData createTwistedRibbon(
        float radius = 2.0f,
        float height = 16.0f,
        float turns = 2.0f,
        float ribbonWidth = 0.45f,
        float thickness = 0.12f,
        uint32_t steps = 96u);

    // Top face sits flush at y = 0, extruding down to y = -thickness.
    MeshData createOctagonalPlate(
        float radius = 12.0f,
        float thickness = 0.6f,
        float bevel = 0.12f);

    // --- Exact Analytic Multi-Tessellation LOD Chains (LOD0..LOD3) ---
    MeshLodChain createSphereLodChain(
        float radius = 1.0f,
        uint32_t sectorsLod0 = 64u,
        uint32_t stacksLod0 = 36u,
        const glm::vec4& screenThresholds = {0.20f, 0.09f, 0.035f, 0.004f});

    MeshLodChain createBeveledTorusLodChain(
        float majorRadius = 2.0f,
        float minorRadius = 0.25f,
        uint32_t majorSegsLod0 = 72u,
        uint32_t minorSegsLod0 = 12u,
        bool flatMinor = true,
        const glm::vec4& screenThresholds = {0.22f, 0.10f, 0.040f, 0.004f});

    MeshLodChain createPolygonalRingLodChain(
        uint32_t sidesLod0 = 32u,
        float innerRadius = 1.5f,
        float outerRadius = 2.0f,
        float height = 0.4f,
        float bevel = 0.05f,
        const glm::vec4& screenThresholds = {0.22f, 0.10f, 0.040f, 0.004f});

    MeshLodChain createGearRingLodChain(
        uint32_t teethLod0 = 32u,
        float innerRadius = 1.5f,
        float rootRadius = 1.9f,
        float tipRadius = 2.25f,
        float height = 0.35f,
        const glm::vec4& screenThresholds = {0.24f, 0.11f, 0.045f, 0.004f});

    MeshLodChain createArchGateLodChain(
        float spanWidth = 6.0f,
        float height = 7.0f,
        float depth = 1.2f,
        float thickness = 0.75f,
        uint32_t archSegsLod0 = 24u,
        const glm::vec4& screenThresholds = {0.25f, 0.12f, 0.050f, 0.003f});

    MeshLodChain createTwistedRibbonLodChain(
        float radius = 2.0f,
        float height = 16.0f,
        float turns = 2.0f,
        float ribbonWidth = 0.45f,
        float thickness = 0.12f,
        uint32_t stepsLod0 = 112u,
        const glm::vec4& screenThresholds = {0.25f, 0.12f, 0.050f, 0.003f});

    MeshLodChain createGeodesicFrameLodChain(
        float radius = 3.0f,
        float strutRadius = 0.08f,
        uint32_t subdivisionsLod0 = 1u,
        const glm::vec4& screenThresholds = {0.22f, 0.10f, 0.040f, 0.003f});

    // =========================================================================
    // Deformable 2D Surface Grids & Subrange Combined Meshes (Water / Cloth / Terrain)
    // =========================================================================

    // Subdivided XZ plane grid with smooth edge feathering in vertex.color.a (0 at rim, 1 inside) for water / PDE waves!
    MeshData createSubdividedGrid(
        float width = 32.0f,
        float depth = 32.0f,
        uint32_t segsX = 128u,
        uint32_t segsZ = 128u,
        float uvRepeat = 6.0f,
        float edgeFadeFraction = 0.06f);

    // 3-tier LOD subdivided grid chain (dense waves near camera, lighter grid at distance)
    MeshLodChain createSubdividedGridLodChain(
        float width = 32.0f,
        float depth = 32.0f,
        uint32_t segsXLod0 = 160u,
        uint32_t segsZLod0 = 160u,
        float uvRepeat = 6.0f,
        float edgeFadeFraction = 0.06f,
        const glm::vec4& screenThresholds = {0.65f, 0.28f, 0.08f, 0.0f});

    // Combined mesh carrying exact subrange metadata for partial-buffer GPU deformation!
    struct SubrangeMeshData {
        MeshData mesh{};
        uint32_t rigidVertexCount{0u};
        uint32_t deformVertexOffset{0u};
        uint32_t deformVertexCount{0u};
    };

    // Single mesh combining a rigid vertical flagpole + finial ([0..rigidVertexCount)) with a subdivided waving banner
    // cloth ([deformVertexOffset..+deformVertexCount)), pinned smoothly via vertex.color.a (0 at pole -> 1 at tail)!
    SubrangeMeshData createPoleAndBanner(
        float poleHeight = 5.4f,
        float poleRadius = 0.085f,
        float bannerWidth = 2.6f,
        float bannerHeight = 1.45f,
        uint32_t clothSegsX = 36u,
        uint32_t clothSegsY = 18u);

    // =========================================================================
    // Sculptural Primitives & Handcrafted Royal Weapons / Regalia
    // (Grip centered at origin, weapon axis along +Y; shield outward normal +Z)
    // =========================================================================

    // Revolves an open (radius, y) profile around Y with exact polar caps when radius == 0.
    MeshData createLatheSurface(
        const std::vector<glm::vec2>& profile,
        uint32_t sides = 16u,
        bool flatShaded = false);

    // Lofts an ordered sequence of equal-vertex-count closed 3D cross-section rings into a watertight mesh.
    MeshData createLoftedRings(
        const std::vector<std::vector<glm::vec3>>& rings,
        bool closeCaps = true,
        bool flatShaded = true);

    // Sculpted winged-crossguard royal greatsword with diamond-section fuller blade & faceted pommel gem.
    MeshData createRoyalGreatsword(float scale = 1.0f);

    // Sculpted twin-faced chamfered forge warhammer with fluted haft, collar rings & top war-spike.
    MeshData createSolarWarhammer(float scale = 1.0f);

    // Sculpted double-bladed crescent battle-axe with lofted razor bevels & crystal spear finial.
    MeshData createGlacialBattleAxe(float scale = 1.0f);

    // Sculpted sovereign astral scepter with 4 arched prongs cradling a Merkaba star-crystal core.
    MeshData createAstralScepter(float scale = 1.0f);

    // Sculpted convex heraldic kite shield with beveled rim molding, raised boss & embossed cross ribs (+Z outward).
    MeshData createRoyalKiteShield(float scale = 1.0f);

    // Sculpted Globus Cruciger / Armillary royal orb with twin tilted rings, faceted crystal core & royal cross finial.
    MeshData createRoyalOrb(float scale = 1.0f);

} // namespace Lynn::Shape::Procedural
